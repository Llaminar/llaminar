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

#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"
#include <cuda_fp16.h>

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

    inline constexpr unsigned kQ8Rows = 8;        ///< Max scalar DP4A Q8_0 multi-row width.
    inline constexpr unsigned kQ8MmaRows = 16;    ///< Tensor-core m16n8k32.s8 Q8_0 row tile width (rows >= 5).

    /** @brief Slim 4.5 KB CTA scratch for exact ordered split-K Q8_0 tiles (0 global RMWs, 0 extra SMEM for MMA). */
    union Q8PartialScratch
    {
        struct Ordered
        {
            float partials[kQ8Rows][kWarps][16];
            float tot[kQ8Rows][16];
        } ordered;
        struct MmaOrdered
        {
            float partials[kQ8MmaRows][kWarps][8];
            float tot[kQ8MmaRows][8];
        } mma;
        float narrow[kRows][256];
    };
    static_assert(sizeof(Q8PartialScratch) == 4608u);

    /** @return Whether a Q8_0 projection is narrow with high split-K (e.g. HC mixer N=24, kb=256). */
    [[nodiscard]] __host__ __device__ constexpr bool isQ8NarrowHighK(const wave::ResidentProjection &p)
    {
        return p.kind == wave::ResidentProjectionEncoding::Packed && p.packed.orderedReducer &&
            p.packed.serial.count >= 64 && p.columns <= 64u;
    }

    /** @return Whether a floating projection is narrow with high K (e.g. HC mixer 16384x24 F32/BF16). */
    [[nodiscard]] __host__ __device__ constexpr bool isFloatNarrowHighK(const wave::ResidentProjection &p, unsigned reduction)
    {
        return p.kind != wave::ResidentProjectionEncoding::Packed && p.columns <= 64u &&
            reduction >= 4096u && (reduction % (2u * kLeaves)) == 0u;
    }

    /** @return Whether a floating matrix (BF16/F16/F32) fits the vectorized 256-leaf warp tile. */
    [[nodiscard]] __host__ __device__ inline bool fitsFloat(const float *x, const void *w, unsigned reduction,
        wave::ResidentProjectionEncoding kind)
    {
        if (!x || !w || !reduction || reduction % (2u * kLeaves) != 0u ||
            reinterpret_cast<std::uintptr_t>(x) % 8u != 0u) return false;
        if (kind == wave::ResidentProjectionEncoding::F32)
            return reinterpret_cast<std::uintptr_t>(w) % 8u == 0u;
        if (kind == wave::ResidentProjectionEncoding::BF16 || kind == wave::ResidentProjectionEncoding::F16)
            return reinterpret_cast<std::uintptr_t>(w) % 4u == 0u;
        return false;
    }

    /** @return Whether a packed projection is an aligned Q8_0 matrix eligible for the inline multi-row tile. */
    [[nodiscard]] __host__ __device__ inline bool fitsQ8(const wave::ResidentProjection &p, unsigned reduction)
    {
        if (p.kind != wave::ResidentProjectionEncoding::Packed || !p.output || !p.columns) return false;
        const auto &w = p.packed.weights;
        return wave::bk::canUseResidentQ8Tile(w) && w.scales != nullptr &&
            w.n == static_cast<int>(p.columns) && w.k == static_cast<int>(reduction) &&
            reduction > 0u && reduction % 32u == 0u && w.blocks_per_row == reduction / 32u &&
            p.packed.serial.count > 0 && p.packed.serial.blocks_per_partition > 0;
    }

    /** @return Whether every projection in @p w is an aligned Q8_0 matrix (no floating tiles needed). */
    template<class Wave>
    [[nodiscard]] inline bool admitsQ8Only(const Wave &w)
    {
        if (!w.count || !w.input || w.fixedKDouble) return false;
        for (unsigned i = 0u; i < w.count; ++i)
            if (!fitsQ8(w.projections[i], w.reduction)) return false;
        return true;
    }

    /** @return Whether every projection in @p w can run through the inline zero-ABI Q8_0 / floating row tiles. */
    template<class Wave>
    [[nodiscard]] inline bool admitsQ8OrFloat(const Wave &w)
    {
        if (!w.count || !w.input || w.fixedKDouble) return false;
        for (unsigned i = 0u; i < w.count; ++i)
        {
            const auto &p = w.projections[i];
            if (p.kind == wave::ResidentProjectionEncoding::Packed)
            {
                if (!fitsQ8(p, w.reduction)) return false;
            }
            else if (!p.floating || !p.output || !p.columns || !fitsFloat(w.input, p.floating, w.reduction, p.kind))
                return false;
        }
        return true;
    }

    /** @return Peak useful CTA count of @p w for @p rows live rows under the inline Q8_0 / floating tiles. */
    template<class Wave>
    [[nodiscard]] __host__ __device__ inline unsigned q8OrFloatWork(const Wave &w, unsigned rows)
    {
        const unsigned floatPasses = (rows + kRows - 1u) / kRows;
        const unsigned q8Passes = rows == 1u ? 1u : (rows + kQ8MmaRows - 1u) / kQ8MmaRows;
        const unsigned q8TileCols = rows == 1u ? 16u : 8u;
        unsigned ctaTasks = 0u;
        unsigned warpTasks = 0u;
        for (unsigned i = 0u; i < w.count; ++i)
        {
            const auto &p = w.projections[i];
            if (p.kind == wave::ResidentProjectionEncoding::Packed)
            {
                if (isQ8NarrowHighK(p))
                    ctaTasks += p.columns * floatPasses;
                else
                {
                    const unsigned colTiles = (p.columns + q8TileCols - 1u) / q8TileCols;
                    if (p.packed.orderedReducer && p.packed.serial.count > 1)
                        ctaTasks += colTiles * q8Passes;
                    else
                        warpTasks += colTiles * q8Passes;
                }
            }
            else if (isFloatNarrowHighK(p, w.reduction))
            {
                ctaTasks += p.columns * floatPasses;
            }
            else
            {
                warpTasks += p.columns * floatPasses;
            }
        }
        // Warp-independent tasks spread across blockIdx.x first so narrow matrices saturate distinct SMs.
        const unsigned packCTAs = w.packs ? wave::bk::residentBK64Tiles(rows * (w.reduction / 32u), kWarps) : 0u;
        unsigned peak = ctaTasks > warpTasks ? ctaTasks : warpTasks;
        return peak > packCTAs ? peak : packCTAs;
    }

    /** @brief Exact 256-leaf ascending-K warp tile for BF16, F16, or F32 weights (1..4 rows sharing every weight read). */
    template<wave::ResidentProjectionEncoding Kind, class Emit>
    __device__ __forceinline__ void projectColumnFloat(const float *x, const void *wPtr, unsigned reduction,
        unsigned live, Emit emit)
    {
        constexpr unsigned kPairs = 4;
        const unsigned lane = threadIdx.x & 31u;
        float even0[kPairs] = {}, even1[kPairs] = {}, even2[kPairs] = {}, even3[kPairs] = {};
        float odd0[kPairs] = {}, odd1[kPairs] = {}, odd2[kPairs] = {}, odd3[kPairs] = {};
        const auto *x0 = x;
        const auto *x1 = x + static_cast<std::size_t>(reduction);
        const auto *x2 = x + static_cast<std::size_t>(2u) * reduction;
        const auto *x3 = x + static_cast<std::size_t>(3u) * reduction;
#pragma unroll 1
        for (unsigned base = 2u * lane; base < reduction; base += kAhead * kLeaves)
        {
#pragma unroll
            for (unsigned s = 0u; s < kAhead; ++s)
            {
#pragma unroll
                for (unsigned j = 0u; j < kPairs; ++j)
                {
                    const unsigned k = base + s * kLeaves + 64u * j;
                    float lo = 0.0f, hi = 0.0f;
                    if constexpr (Kind == wave::ResidentProjectionEncoding::BF16)
                    {
                        unsigned word;
                        asm volatile("ld.global.u32 %0,[%1];" : "=r"(word) : "l"(static_cast<const std::uint16_t *>(wPtr) + k));
                        lo = __uint_as_float(word << 16u);
                        hi = __uint_as_float(word & 0xffff0000u);
                    }
                    else if constexpr (Kind == wave::ResidentProjectionEncoding::F16)
                    {
                        unsigned word;
                        asm volatile("ld.global.u32 %0,[%1];" : "=r"(word) : "l"(static_cast<const std::uint16_t *>(wPtr) + k));
                        const __half2 h2 = *reinterpret_cast<const __half2 *>(&word);
                        lo = __half2float(__low2half(h2));
                        hi = __half2float(__high2half(h2));
                    }
                    else
                    {
                        asm volatile("ld.global.v2.f32 {%0,%1},[%2];" : "=f"(lo), "=f"(hi) : "l"(static_cast<const float *>(wPtr) + k));
                    }
                    float a0 = 0.0f, b0 = 0.0f;
                    asm volatile("ld.global.v2.f32 {%0,%1},[%2];" : "=f"(a0), "=f"(b0) : "l"(x0 + k));
                    even0[j] = fmaf(a0, lo, even0[j]);
                    odd0[j] = fmaf(b0, hi, odd0[j]);
                    if (live > 1u)
                    {
                        float a1 = 0.0f, b1 = 0.0f;
                        asm volatile("ld.global.v2.f32 {%0,%1},[%2];" : "=f"(a1), "=f"(b1) : "l"(x1 + k));
                        even1[j] = fmaf(a1, lo, even1[j]);
                        odd1[j] = fmaf(b1, hi, odd1[j]);
                    }
                    if (live > 2u)
                    {
                        float a2 = 0.0f, b2 = 0.0f;
                        asm volatile("ld.global.v2.f32 {%0,%1},[%2];" : "=f"(a2), "=f"(b2) : "l"(x2 + k));
                        even2[j] = fmaf(a2, lo, even2[j]);
                        odd2[j] = fmaf(b2, hi, odd2[j]);
                    }
                    if (live > 3u)
                    {
                        float a3 = 0.0f, b3 = 0.0f;
                        asm volatile("ld.global.v2.f32 {%0,%1},[%2];" : "=f"(a3), "=f"(b3) : "l"(x3 + k));
                        even3[j] = fmaf(a3, lo, even3[j]);
                        odd3[j] = fmaf(b3, hi, odd3[j]);
                    }
                }
            }
        }
        const auto finish = [&](unsigned r, const float (&ev)[kPairs], const float (&od)[kPairs]) {
            float lo = (ev[0] + ev[2]) + (ev[1] + ev[3]);
            float hi = (od[0] + od[2]) + (od[1] + od[3]);
#pragma unroll
            for (int d = 16; d; d >>= 1)
            {
                lo += __shfl_down_sync(0xffffffffu, lo, d);
                hi += __shfl_down_sync(0xffffffffu, hi, d);
            }
            if (!lane) emit(r, lo + hi);
        };
        finish(0u, even0, odd0);
        if (live > 1u) finish(1u, even1, odd1);
        if (live > 2u) finish(2u, even2, odd2);
        if (live > 3u) finish(3u, even3, odd3);
    }

    /**
     * @brief Exact 0-ULP 256-thread CTA split-K floating tile for narrow high-K mixers (e.g. hc_ffn_fn 16384x24 F32).
     * @details Thread tid owns leaf tid of the canonical 256-leaf ascending-K tree (k = tid, tid+256, ...),
     *          issuing 4-step coalesced streaming loads per thread, then folds strides 128, 64, 32..1 in warp 0.
     *          Bit-for-bit identical to projectColumnFloat with 8x more threads/column (~50 us -> ~3.5 us).
     */
    template<wave::ResidentProjectionEncoding Kind>
    __device__ __forceinline__ void publishFloatNarrowHighK(const float *x, const void *wPtr, unsigned reduction,
        unsigned live, float *out, unsigned outStride, Q8PartialScratch &scratch)
    {
        const unsigned tid = threadIdx.x;
        const auto loadW = [&](unsigned k) __attribute__((always_inline)) -> float {
            if constexpr (Kind == wave::ResidentProjectionEncoding::F32)
            {
                float v;
                asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(static_cast<const float *>(wPtr) + k));
                return v;
            }
            else if constexpr (Kind == wave::ResidentProjectionEncoding::BF16)
            {
                unsigned short bits;
                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(bits) : "l"(static_cast<const std::uint16_t *>(wPtr) + k));
                return __uint_as_float(static_cast<unsigned>(bits) << 16u);
            }
            else
            {
                unsigned short bits;
                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(bits) : "l"(static_cast<const std::uint16_t *>(wPtr) + k));
                return __half2float(__ushort_as_half(bits));
            }
        };
        const auto *x0 = x;
        const auto *x1 = x + static_cast<std::size_t>(reduction);
        const auto *x2 = x + static_cast<std::size_t>(2u) * reduction;
        const auto *x3 = x + static_cast<std::size_t>(3u) * reduction;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        unsigned k = tid;
#pragma unroll 1
        for (; k + 3u * 256u < reduction; k += 4u * 256u)
        {
            const float w0 = loadW(k);
            const float w1 = loadW(k + 256u);
            const float w2 = loadW(k + 512u);
            const float w3 = loadW(k + 768u);
            const auto stepRow = [&](const float *xr, float &acc) __attribute__((always_inline)) {
                const float a0 = __ldg(xr + k);
                const float a1 = __ldg(xr + k + 256u);
                const float a2 = __ldg(xr + k + 512u);
                const float a3 = __ldg(xr + k + 768u);
                acc = fmaf(a0, w0, acc);
                acc = fmaf(a1, w1, acc);
                acc = fmaf(a2, w2, acc);
                acc = fmaf(a3, w3, acc);
            };
            stepRow(x0, acc0);
            if (live > 1u) stepRow(x1, acc1);
            if (live > 2u) stepRow(x2, acc2);
            if (live > 3u) stepRow(x3, acc3);
        }
#pragma unroll 1
        for (; k < reduction; k += 256u)
        {
            const float wv = loadW(k);
            acc0 = fmaf(__ldg(x0 + k), wv, acc0);
            if (live > 1u) acc1 = fmaf(__ldg(x1 + k), wv, acc1);
            if (live > 2u) acc2 = fmaf(__ldg(x2 + k), wv, acc2);
            if (live > 3u) acc3 = fmaf(__ldg(x3 + k), wv, acc3);
        }
        scratch.narrow[0][tid] = acc0;
        if (live > 1u) scratch.narrow[1][tid] = acc1;
        if (live > 2u) scratch.narrow[2][tid] = acc2;
        if (live > 3u) scratch.narrow[3][tid] = acc3;
        __syncthreads();
        if (tid < 32u)
        {
            const unsigned e = 2u * tid;
            const unsigned o = e + 1u;
            const auto foldRow = [&](unsigned r) __attribute__((always_inline)) {
                float lo = (scratch.narrow[r][e] + scratch.narrow[r][e + 128u]) +
                           (scratch.narrow[r][e + 64u] + scratch.narrow[r][e + 192u]);
                float hi = (scratch.narrow[r][o] + scratch.narrow[r][o + 128u]) +
                           (scratch.narrow[r][o + 64u] + scratch.narrow[r][o + 192u]);
#pragma unroll
                for (int d = 16; d; d >>= 1)
                {
                    lo += __shfl_down_sync(0xffffffffu, lo, d);
                    hi += __shfl_down_sync(0xffffffffu, hi, d);
                }
                if (tid == 0u) out[static_cast<std::size_t>(r) * outStride] = lo + hi;
            };
            foldRow(0u);
            if (live > 1u) foldRow(1u);
            if (live > 2u) foldRow(2u);
            if (live > 3u) foldRow(3u);
        }
        __syncthreads();
    }

    /**
     * @brief Exact 0-ULP ordered split-K Q8_0 tile for narrow high-K matrices (1 CTA per column x 1..4 rows).
     * @details All 256 threads run 256 partitions in parallel (1 barrier for kb <= 256 instead of 64 barriers on 2 CTAs),
     *          and live rows fold partitions in parallel in strict ascending `__fadd_rn(..., __fmul_rn(1.0f, ...))` order.
     */
    __device__ __forceinline__ void publishQ8NarrowHighK(const wave::bk::ResidentBK64Projection &p,
        const std::int8_t *codes, const float *scales, unsigned firstRow, unsigned live, unsigned col,
        Q8PartialScratch &scratch)
    {
        const auto &w = p.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned k = static_cast<unsigned>(w.k);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const auto *w_scales = static_cast<const std::uint16_t *>(w.scales);
        const unsigned tid = threadIdx.x;
        const unsigned kb = static_cast<unsigned>(p.serial.count);
        const unsigned bps = static_cast<unsigned>(p.serial.blocks_per_partition);
        const auto *cBase = codes + static_cast<std::size_t>(firstRow) * k;
        const auto *sBase = scales + static_cast<std::size_t>(firstRow) * blocks;

        float tot = 0.0f;
#pragma unroll 1
        for (unsigned p_base = 0u; p_base < kb; p_base += 256u)
        {
            const unsigned part = p_base + tid;
            const unsigned blk_begin = part * bps;
            const unsigned blk_end = blk_begin < blocks ? (blk_begin + bps < blocks ? blk_begin + bps : blocks) : blk_begin;
            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
            if (part < kb && blk_begin < blk_end)
            {
                std::size_t elem = static_cast<std::size_t>(blk_begin) * n + col;
#pragma unroll 1
                for (unsigned b = blk_begin; b < blk_end; ++b)
                {
                    const auto *wp = reinterpret_cast<const int4 *>(w.payload + elem * 32u);
                    const int4 w0 = wp[0], w1 = wp[1];
                    const float ws = __half2float(__ushort_as_half(w_scales[elem]));
                    const auto accRow = [&](unsigned r, float &acc) {
                        const auto *ap = reinterpret_cast<const int4 *>(cBase + static_cast<std::size_t>(r) * k + static_cast<std::size_t>(b) * 32u);
                        const int4 a0 = ap[0], a1 = ap[1];
                        int d = __dp4a(w0.x, a0.x, 0);
                        d = __dp4a(w0.y, a0.y, d);
                        d = __dp4a(w0.z, a0.z, d);
                        d = __dp4a(w0.w, a0.w, d);
                        d = __dp4a(w1.x, a1.x, d);
                        d = __dp4a(w1.y, a1.y, d);
                        d = __dp4a(w1.z, a1.z, d);
                        d = __dp4a(w1.w, a1.w, d);
                        acc = __fadd_rn(acc, device_native_quantised_contract::singleScaleBlock(
                            d, ws, sBase[static_cast<std::size_t>(r) * blocks + b]));
                    };
                    accRow(0u, sum0);
                    if (live > 1u) accRow(1u, sum1);
                    if (live > 2u) accRow(2u, sum2);
                    if (live > 3u) accRow(3u, sum3);
                    elem += n;
                }
            }
            scratch.narrow[0][tid] = sum0;
            if (live > 1u) scratch.narrow[1][tid] = sum1;
            if (live > 2u) scratch.narrow[2][tid] = sum2;
            if (live > 3u) scratch.narrow[3][tid] = sum3;
            __syncthreads();
            if (tid < live)
            {
                const unsigned count = (kb - p_base) < 256u ? (kb - p_base) : 256u;
#pragma unroll 1
                for (unsigned dp = 0u; dp < count; ++dp)
                {
                    if ((p_base + dp) * bps >= blocks) break;
                    tot = __fadd_rn(tot, __fmul_rn(1.0f, scratch.narrow[tid][dp]));
                }
            }
            __syncthreads();
        }
        if (tid < live)
            p.output[static_cast<std::size_t>(firstRow + tid) * n + col] = tot;
    }

    /**
     * @brief Exact 0-ULP bit-equivalent multi-row Q8_0 tile (16 columns x 1..PassRows rows, 512 B/warp LDG.E.128).
     * @details Coalesced L2-cached loads (`ld.global.cg`) with 1-block prefetch, warp-collaborative `__shfl_sync`
     *          activation broadcast, SMEM `tot` (zero global RMWs), and `live == 1` vs `live <= PassRows` specialization.
     */
    template<unsigned PassRows = kQ8Rows>
    __device__ __forceinline__ void publishQ8OrderedTile16(const wave::bk::ResidentBK64Projection &p,
        const std::int8_t *codes, const float *scales, unsigned firstRow, unsigned live, unsigned col0,
        Q8PartialScratch &scratch)
    {
        static_assert(PassRows == 1u || PassRows == 4u || PassRows == 8u);
        const auto &w = p.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned k = static_cast<unsigned>(w.k);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const auto *w_scales = static_cast<const std::uint16_t *>(w.scales);
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5u;
        const unsigned col_in_sub = lane >> 1u;
        const unsigned half_part = lane & 1u;
        const unsigned col = col0 + col_in_sub;
        const bool valid_col = col < n;
        const unsigned kb = static_cast<unsigned>(p.serial.count);
        const unsigned bps = static_cast<unsigned>(p.serial.blocks_per_partition);
        const auto *cBase = codes + static_cast<std::size_t>(firstRow) * k;
        const auto *sBase = scales + static_cast<std::size_t>(firstRow) * blocks;

        auto loadW = [&](std::size_t elem) __attribute__((always_inline)) -> int4 {
            if (!valid_col) return make_int4(0, 0, 0, 0);
            const auto *ptr = reinterpret_cast<const int4 *>(w.payload + elem * 32u) + half_part;
            int4 v;
            asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
            return v;
        };

        auto loadWS = [&](std::size_t elem) __attribute__((always_inline)) -> std::uint16_t {
            if (half_part != 0u || !valid_col) return 0u;
            unsigned short v;
            asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(w_scales + elem));
            return v;
        };

        auto runPass = [&](auto maxRTag) __attribute__((always_inline)) {
            constexpr unsigned kMaxR = maxRTag.value;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += kWarps)
            {
                const unsigned part = p_base + warp;
                const unsigned blk_begin = part * bps;
                const unsigned blk_end = blk_begin < blocks ? (blk_begin + bps < blocks ? blk_begin + bps : blocks) : blk_begin;
                float sum[kMaxR];
#pragma unroll
                for (unsigned r = 0u; r < kMaxR; ++r) sum[r] = 0.0f;
                if (part < kb && blk_begin < blk_end)
                {
                    std::size_t elem = static_cast<std::size_t>(blk_begin) * n + col;
                    int4 w_cur = loadW(elem);
                    std::uint16_t ws_cur = loadWS(elem);
#pragma unroll 1
                    for (unsigned b = blk_begin; b < blk_end; ++b)
                    {
                        const int4 wv = w_cur;
                        const float ws = (half_part == 0u && valid_col) ? __half2float(__ushort_as_half(ws_cur)) : 0.0f;
                        const std::size_t next_elem = elem + n;
                        if (b + 1u < blk_end)
                        {
                            w_cur = loadW(next_elem);
                            ws_cur = loadWS(next_elem);
                        }
#pragma unroll
                        for (unsigned r = 0u; r < kMaxR; ++r)
                        {
                            if (kMaxR > 1u && r >= live) break;
                            const int4 a4 = __ldg(reinterpret_cast<const int4 *>(
                                cBase + static_cast<std::size_t>(r) * k + static_cast<std::size_t>(b) * 32u) + half_part);
                            int d = __dp4a(wv.x, a4.x, 0);
                            d = __dp4a(wv.y, a4.y, d);
                            d = __dp4a(wv.z, a4.z, d);
                            d = __dp4a(wv.w, a4.w, d);
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            if (half_part == 0u && valid_col)
                                sum[r] = __fadd_rn(sum[r], device_native_quantised_contract::singleScaleBlock(
                                    d, ws, __ldg(sBase + static_cast<std::size_t>(r) * blocks + b)));
                        }
                        elem = next_elem;
                    }
                }
                if (half_part == 0u)
                {
#pragma unroll
                    for (unsigned r = 0u; r < kMaxR; ++r)
                        if (kMaxR == 1u || r < live) scratch.ordered.partials[r][warp][col_in_sub] = sum[r];
                }
                __syncthreads();
                const bool isLast = (p_base + kWarps >= kb);
                if (warp == 0u && lane < 16u && (col0 + lane) < n)
                {
                    const unsigned count = (kb - p_base) < kWarps ? (kb - p_base) : kWarps;
#pragma unroll
                    for (unsigned r = 0u; r < kMaxR; ++r)
                    {
                        if (kMaxR > 1u && r >= live) break;
                        float acc = (p_base == 0u) ? 0.0f : scratch.ordered.tot[r][lane];
#pragma unroll 1
                        for (unsigned dp = 0u; dp < count; ++dp)
                        {
                            if ((p_base + dp) * bps >= blocks) break;
                            acc = __fadd_rn(acc, __fmul_rn(1.0f, scratch.ordered.partials[r][dp][lane]));
                        }
                        if (isLast)
                            p.output[static_cast<std::size_t>(firstRow + r) * n + col0 + lane] = acc;
                        else
                            scratch.ordered.tot[r][lane] = acc;
                    }
                }
                __syncthreads();
            }
        };

        if constexpr (PassRows == 1u) runPass(std::integral_constant<unsigned, 1u>{});
        else if (live == 1u) runPass(std::integral_constant<unsigned, 1u>{});
        else runPass(std::integral_constant<unsigned, PassRows>{});
    }

    /** @brief Exact single-partition Q8_0 warp tile (16 columns x 1..PassRows rows, 1-block prefetch, zero CTA barriers). */
    template<unsigned PassRows = kQ8Rows>
    __device__ __forceinline__ void publishQ8SinglePartitionWarp16(const wave::bk::ResidentBK64Projection &p,
        const std::int8_t *codes, const float *scales, unsigned firstRow, unsigned live, unsigned col0)
    {
        static_assert(PassRows == 1u || PassRows == 4u || PassRows == 8u);
        const auto &w = p.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned k = static_cast<unsigned>(w.k);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const auto *w_scales = static_cast<const std::uint16_t *>(w.scales);
        const unsigned lane = threadIdx.x & 31u;
        const unsigned col_in_sub = lane >> 1u;
        const unsigned half_part = lane & 1u;
        const unsigned col = col0 + col_in_sub;
        const bool valid_col = col < n;
        const auto *cBase = codes + static_cast<std::size_t>(firstRow) * k;
        const auto *sBase = scales + static_cast<std::size_t>(firstRow) * blocks;

        auto loadW = [&](std::size_t elem) __attribute__((always_inline)) -> int4 {
            if (!valid_col) return make_int4(0, 0, 0, 0);
            const auto *ptr = reinterpret_cast<const int4 *>(w.payload + elem * 32u) + half_part;
            int4 v;
            asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
            return v;
        };
        auto loadWS = [&](std::size_t elem) __attribute__((always_inline)) -> std::uint16_t {
            if (half_part != 0u || !valid_col) return 0u;
            unsigned short v;
            asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(w_scales + elem));
            return v;
        };

        auto runPass = [&](auto maxRTag) __attribute__((always_inline)) {
            constexpr unsigned kMaxR = maxRTag.value;
            float sum[kMaxR];
#pragma unroll
            for (unsigned r = 0u; r < kMaxR; ++r) sum[r] = 0.0f;
            if (blocks > 0u)
            {
                std::size_t elem = col;
                int4 w_cur = loadW(elem);
                std::uint16_t ws_cur = loadWS(elem);
#pragma unroll 1
                for (unsigned b = 0u; b < blocks; ++b)
                {
                    const int4 wv = w_cur;
                    const float ws = (half_part == 0u && valid_col) ? __half2float(__ushort_as_half(ws_cur)) : 0.0f;
                    const std::size_t next_elem = elem + n;
                    if (b + 1u < blocks)
                    {
                        w_cur = loadW(next_elem);
                        ws_cur = loadWS(next_elem);
                    }
#pragma unroll
                    for (unsigned r = 0u; r < kMaxR; ++r)
                    {
                        if (kMaxR > 1u && r >= live) break;
                        const int4 a4 = __ldg(reinterpret_cast<const int4 *>(
                            cBase + static_cast<std::size_t>(r) * k + static_cast<std::size_t>(b) * 32u) + half_part);
                        int d = __dp4a(wv.x, a4.x, 0);
                        d = __dp4a(wv.y, a4.y, d);
                        d = __dp4a(wv.z, a4.z, d);
                        d = __dp4a(wv.w, a4.w, d);
                        d += __shfl_xor_sync(0xffffffffu, d, 1);
                        if (half_part == 0u && valid_col)
                            sum[r] = __fadd_rn(sum[r], device_native_quantised_contract::singleScaleBlock(
                                d, ws, __ldg(sBase + static_cast<std::size_t>(r) * blocks + b)));
                    }
                    elem = next_elem;
                }
            }
            if (half_part == 0u && valid_col)
            {
                const bool ordered = p.orderedReducer != 0;
                const auto finalize = [&](float v) { return ordered ? __fadd_rn(0.0f, __fmul_rn(1.0f, v)) : v; };
#pragma unroll
                for (unsigned r = 0u; r < kMaxR; ++r)
                    if (kMaxR == 1u || r < live) p.output[static_cast<std::size_t>(firstRow + r) * n + col] = finalize(sum[r]);
            }
        };

        if constexpr (PassRows == 1u) runPass(std::integral_constant<unsigned, 1u>{});
        else if (live == 1u) runPass(std::integral_constant<unsigned, 1u>{});
        else runPass(std::integral_constant<unsigned, PassRows>{});
    }

    /**
     * @brief Exact 0-ULP tensor-core `mma.sync.m16n8k32.s8` ordered split-K Q8_0 tile (8 cols x 2..16 rows/CTA).
     * @details Computes 16 rows x 8 cols x 32 K in ONE MMA instruction (zero scalar DP4A scaling bottleneck),
     *          1-block-ahead L2-cached `ld.global.cg` weight prefetch, only 4 accumulator regs/lane, 4.5 KB SMEM,
     *          and 128-thread parallel partition reduction in strict ascending `kb` order (0-ULP exact with serial M=1).
     */
    __device__ __forceinline__ void publishQ8OrderedMma16x8(const wave::bk::ResidentBK64Projection &p,
        const std::int8_t *codes, const float *scales, unsigned firstRow, unsigned live, unsigned col0,
        Q8PartialScratch &scratch)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const auto &w = p.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned k = static_cast<unsigned>(w.k);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const auto *w_scales = static_cast<const std::uint16_t *>(w.scales);
        const unsigned tid = threadIdx.x;
        const unsigned lane = tid & 31u;
        const unsigned warp = tid >> 5u;
        const unsigned lane_row = lane >> 2u;
        const unsigned kword = lane & 3u;
        const unsigned c_lo = kword * 2u;
        const unsigned c_hi = c_lo + 1u;
        const unsigned src_col = col0 + lane_row;
        const bool v_src = src_col < n;
        const bool v_lane8 = (lane < 8u) && ((col0 + lane) < n);
        const bool has_hi = (live > 8u);
        const unsigned kb = static_cast<unsigned>(p.serial.count);
        const unsigned bps = static_cast<unsigned>(p.serial.blocks_per_partition);
        const unsigned row0 = lane_row < live ? lane_row : (live - 1u);
        const unsigned row1 = (lane_row + 8u) < live ? (lane_row + 8u) : (live - 1u);
        const auto *act_w = reinterpret_cast<const std::uint32_t *>(codes + static_cast<std::size_t>(firstRow) * k);
        const auto *sBase = scales + static_cast<std::size_t>(firstRow) * blocks;
        const std::size_t ab0 = static_cast<std::size_t>(row0) * (blocks * 8u) + kword;
        const std::size_t ab1 = static_cast<std::size_t>(row1) * (blocks * 8u) + kword;
        const std::size_t sb0 = static_cast<std::size_t>(row0) * blocks;
        const std::size_t sb1 = static_cast<std::size_t>(row1) * blocks;

        auto loadB = [&](unsigned blk, std::uint32_t &b0, std::uint32_t &b1, std::uint16_t &wsRaw) __attribute__((always_inline)) {
            const std::size_t row_b = static_cast<std::size_t>(blk) * n;
            if (v_src)
            {
                const auto *wt = reinterpret_cast<const std::uint32_t *>(w.payload) + (row_b + src_col) * 8u + kword;
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(b0) : "l"(wt));
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(b1) : "l"(wt + 4u));
            }
            else
            {
                b0 = 0u;
                b1 = 0u;
            }
            if (v_lane8)
                asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(wsRaw) : "l"(w_scales + row_b + col0 + lane));
            else
                wsRaw = 0u;
        };

#pragma unroll 1
        for (unsigned p_base = 0u; p_base < kb; p_base += kWarps)
        {
            const unsigned part = p_base + warp;
            const unsigned blk_begin = part * bps;
            const unsigned blk_end = blk_begin < blocks ? (blk_begin + bps < blocks ? blk_begin + bps : blocks) : blk_begin;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (part < kb && blk_begin < blk_end)
            {
                std::uint32_t b0 = 0u, b1 = 0u;
                std::uint16_t wsRaw = 0u;
                loadB(blk_begin, b0, b1, wsRaw);
#pragma unroll 1
                for (unsigned b = blk_begin; b < blk_end; ++b)
                {
                    const std::uint32_t cur_b0 = b0, cur_b1 = b1;
                    const float my_ws = v_lane8 ? __half2float(__ushort_as_half(wsRaw)) : 0.0f;
                    if (b + 1u < blk_end) loadB(b + 1u, b0, b1, wsRaw);

                    const unsigned a_off = b * 8u;
                    const std::uint32_t a0 = __ldg(act_w + ab0 + a_off);
                    const std::uint32_t a1 = has_hi ? __ldg(act_w + ab1 + a_off) : 0u;
                    const std::uint32_t a2 = __ldg(act_w + ab0 + a_off + 4u);
                    const std::uint32_t a3 = has_hi ? __ldg(act_w + ab1 + a_off + 4u) : 0u;

                    int32_t dot[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+r"(dot[0]), "+r"(dot[1]), "+r"(dot[2]), "+r"(dot[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(cur_b0), "r"(cur_b1));

                    const float ws0 = __shfl_sync(0xffffffffu, my_ws, static_cast<int>(c_lo));
                    const float ws1 = __shfl_sync(0xffffffffu, my_ws, static_cast<int>(c_hi));
                    const float sc0 = __ldg(sBase + sb0 + b);
                    sum[0] = __fadd_rn(sum[0], device_native_quantised_contract::singleScaleBlock(dot[0], ws0, sc0));
                    sum[1] = __fadd_rn(sum[1], device_native_quantised_contract::singleScaleBlock(dot[1], ws1, sc0));
                    if (has_hi)
                    {
                        const float sc1 = __ldg(sBase + sb1 + b);
                        sum[2] = __fadd_rn(sum[2], device_native_quantised_contract::singleScaleBlock(dot[2], ws0, sc1));
                        sum[3] = __fadd_rn(sum[3], device_native_quantised_contract::singleScaleBlock(dot[3], ws1, sc1));
                    }
                }
            }
            if (lane_row < live)
            {
                scratch.mma.partials[lane_row][warp][c_lo] = sum[0];
                scratch.mma.partials[lane_row][warp][c_hi] = sum[1];
            }
            if (has_hi && (lane_row + 8u) < live)
            {
                scratch.mma.partials[lane_row + 8u][warp][c_lo] = sum[2];
                scratch.mma.partials[lane_row + 8u][warp][c_hi] = sum[3];
            }
            __syncthreads();
            const bool isLast = (p_base + kWarps >= kb);
            if (tid < 128u)
            {
                const unsigned r = tid >> 3u;
                const unsigned c = tid & 7u;
                if (r < live && (col0 + c) < n)
                {
                    const unsigned count = (kb - p_base) < kWarps ? (kb - p_base) : kWarps;
                    float acc = (p_base == 0u) ? 0.0f : scratch.mma.tot[r][c];
#pragma unroll 1
                    for (unsigned dp = 0u; dp < count; ++dp)
                    {
                        if ((p_base + dp) * bps >= blocks) break;
                        acc = __fadd_rn(acc, __fmul_rn(1.0f, scratch.mma.partials[r][dp][c]));
                    }
                    if (isLast)
                        p.output[static_cast<std::size_t>(firstRow + r) * n + col0 + c] = acc;
                    else
                        scratch.mma.tot[r][c] = acc;
                }
            }
            __syncthreads();
        }
#else
        (void)p; (void)codes; (void)scales; (void)firstRow; (void)live; (void)col0; (void)scratch;
        __trap();
#endif
    }

    /** @brief Exact 0-ULP single-partition `mma.sync.m16n8k32.s8` warp tile (8 cols x 2..16 rows/warp, 0 SMEM, 0 CTA syncs). */
    __device__ __forceinline__ void publishQ8SinglePartitionMma16x8(const wave::bk::ResidentBK64Projection &p,
        const std::int8_t *codes, const float *scales, unsigned firstRow, unsigned live, unsigned col0)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const auto &w = p.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned k = static_cast<unsigned>(w.k);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const auto *w_scales = static_cast<const std::uint16_t *>(w.scales);
        const unsigned lane = threadIdx.x & 31u;
        const unsigned lane_row = lane >> 2u;
        const unsigned kword = lane & 3u;
        const unsigned c_lo = kword * 2u;
        const unsigned c_hi = c_lo + 1u;
        const unsigned src_col = col0 + lane_row;
        const bool v_src = src_col < n;
        const bool v_lane8 = (lane < 8u) && ((col0 + lane) < n);
        const bool v_c0 = (col0 + c_lo) < n;
        const bool v_c1 = (col0 + c_hi) < n;
        const bool has_hi = (live > 8u);
        const unsigned row0 = lane_row < live ? lane_row : (live - 1u);
        const unsigned row1 = (lane_row + 8u) < live ? (lane_row + 8u) : (live - 1u);
        const auto *act_w = reinterpret_cast<const std::uint32_t *>(codes + static_cast<std::size_t>(firstRow) * k);
        const auto *sBase = scales + static_cast<std::size_t>(firstRow) * blocks;
        const std::size_t ab0 = static_cast<std::size_t>(row0) * (blocks * 8u) + kword;
        const std::size_t ab1 = static_cast<std::size_t>(row1) * (blocks * 8u) + kword;
        const std::size_t sb0 = static_cast<std::size_t>(row0) * blocks;
        const std::size_t sb1 = static_cast<std::size_t>(row1) * blocks;

        auto loadB = [&](unsigned blk, std::uint32_t &b0, std::uint32_t &b1, std::uint16_t &wsRaw) __attribute__((always_inline)) {
            const std::size_t row_b = static_cast<std::size_t>(blk) * n;
            if (v_src)
            {
                const auto *wt = reinterpret_cast<const std::uint32_t *>(w.payload) + (row_b + src_col) * 8u + kword;
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(b0) : "l"(wt));
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(b1) : "l"(wt + 4u));
            }
            else
            {
                b0 = 0u;
                b1 = 0u;
            }
            if (v_lane8)
                asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(wsRaw) : "l"(w_scales + row_b + col0 + lane));
            else
                wsRaw = 0u;
        };

        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (blocks > 0u)
        {
            std::uint32_t b0 = 0u, b1 = 0u;
            std::uint16_t wsRaw = 0u;
            loadB(0u, b0, b1, wsRaw);
#pragma unroll 1
            for (unsigned b = 0u; b < blocks; ++b)
            {
                const std::uint32_t cur_b0 = b0, cur_b1 = b1;
                const float my_ws = v_lane8 ? __half2float(__ushort_as_half(wsRaw)) : 0.0f;
                if (b + 1u < blocks) loadB(b + 1u, b0, b1, wsRaw);

                const unsigned a_off = b * 8u;
                const std::uint32_t a0 = __ldg(act_w + ab0 + a_off);
                const std::uint32_t a1 = has_hi ? __ldg(act_w + ab1 + a_off) : 0u;
                const std::uint32_t a2 = __ldg(act_w + ab0 + a_off + 4u);
                const std::uint32_t a3 = has_hi ? __ldg(act_w + ab1 + a_off + 4u) : 0u;

                int32_t dot[4] = {0, 0, 0, 0};
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+r"(dot[0]), "+r"(dot[1]), "+r"(dot[2]), "+r"(dot[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(cur_b0), "r"(cur_b1));

                const float ws0 = __shfl_sync(0xffffffffu, my_ws, static_cast<int>(c_lo));
                const float ws1 = __shfl_sync(0xffffffffu, my_ws, static_cast<int>(c_hi));
                const float sc0 = __ldg(sBase + sb0 + b);
                sum[0] = __fadd_rn(sum[0], device_native_quantised_contract::singleScaleBlock(dot[0], ws0, sc0));
                sum[1] = __fadd_rn(sum[1], device_native_quantised_contract::singleScaleBlock(dot[1], ws1, sc0));
                if (has_hi)
                {
                    const float sc1 = __ldg(sBase + sb1 + b);
                    sum[2] = __fadd_rn(sum[2], device_native_quantised_contract::singleScaleBlock(dot[2], ws0, sc1));
                    sum[3] = __fadd_rn(sum[3], device_native_quantised_contract::singleScaleBlock(dot[3], ws1, sc1));
                }
            }
        }
        const bool ordered = p.orderedReducer != 0;
        const auto finalize = [&](float v) { return ordered ? __fadd_rn(0.0f, __fmul_rn(1.0f, v)) : v; };
        if (lane_row < live)
        {
            const std::size_t out_r = static_cast<std::size_t>(firstRow + lane_row) * n + col0;
            if (v_c0) p.output[out_r + c_lo] = finalize(sum[0]);
            if (v_c1) p.output[out_r + c_hi] = finalize(sum[1]);
        }
        if (has_hi && (lane_row + 8u) < live)
        {
            const std::size_t out_r = static_cast<std::size_t>(firstRow + lane_row + 8u) * n + col0;
            if (v_c0) p.output[out_r + c_lo] = finalize(sum[2]);
            if (v_c1) p.output[out_r + c_hi] = finalize(sum[3]);
        }
#else
        (void)p; (void)codes; (void)scales; (void)firstRow; (void)live; (void)col0;
        __trap();
#endif
    }

    /**
     * @brief Publish all projections of an admitted Q8_0 / floating wave for @p rows live rows, ending with a grid join.
     * @tparam AllowFloat When false, omits BF16/F16/F32 tile instantiation for pure-Q8 models (lower regs & .text).
     * @details Zero external device calls, zero private memory, and 4 KB CTA scratch; bit-exact with serial M=1 decode.
     */
    template<bool AllowFloat = true, bool PackInput = true, class Wave>
    __device__ __forceinline__ void publishQ8OrFloat(const Wave &w, wave::ResidentDenseK32Bank bank, unsigned rows,
        Q8PartialScratch &scratch, cooperative_groups::grid_group grid)
    {
        if constexpr (PackInput)
            if (w.packs) wave::publishResidentDenseK32(w.input, w.reduction, rows, bank, grid);
        const unsigned floatPasses = (rows + kRows - 1u) / kRows;
        const unsigned q8Passes = rows == 1u ? 1u : (rows + kQ8MmaRows - 1u) / kQ8MmaRows;
        const unsigned q8TileCols = rows == 1u ? 16u : 8u;
        // 1) CTA-cooperative projections (multi-partition Q8_0 + narrow high-K F32/BF16/F16 mixers).
        unsigned ctaBase = 0u;
#pragma unroll 1
        for (unsigned i = 0u; i < w.count; ++i)
        {
            const auto &p = w.projections[i];
            if (p.kind == wave::ResidentProjectionEncoding::Packed)
            {
                if (!p.packed.orderedReducer || p.packed.serial.count <= 1) continue;
                if (isQ8NarrowHighK(p))
                {
                    const unsigned tasks = p.columns * floatPasses;
                    const unsigned lead = ctaBase % gridDim.x;
                    const unsigned first = blockIdx.x >= lead ? blockIdx.x - lead : blockIdx.x + gridDim.x - lead;
#pragma unroll 1
                    for (unsigned task = first; task < tasks; task += gridDim.x)
                    {
                        const unsigned col = task / floatPasses;
                        const unsigned firstRow = (task % floatPasses) * kRows;
                        const unsigned left = rows - firstRow;
                        publishQ8NarrowHighK(p.packed, bank.codes, bank.scales, firstRow, left < kRows ? left : kRows, col, scratch);
                    }
                    ctaBase += tasks;
                }
                else
                {
                    const unsigned colTiles = (p.columns + q8TileCols - 1u) / q8TileCols;
                    const unsigned tasks = colTiles * q8Passes;
                    const unsigned lead = ctaBase % gridDim.x;
                    const unsigned first = blockIdx.x >= lead ? blockIdx.x - lead : blockIdx.x + gridDim.x - lead;
#pragma unroll 1
                    for (unsigned task = first; task < tasks; task += gridDim.x)
                    {
                        const unsigned col0 = (task / q8Passes) * q8TileCols;
                        if (rows == 1u)
                            publishQ8OrderedTile16<1u>(p.packed, bank.codes, bank.scales, 0u, 1u, col0, scratch);
                        else
                        {
                            const unsigned firstRow = (task % q8Passes) * kQ8MmaRows;
                            const unsigned left = rows - firstRow;
                            const unsigned live = left < kQ8MmaRows ? left : kQ8MmaRows;
                            publishQ8OrderedMma16x8(p.packed, bank.codes, bank.scales, firstRow, live, col0, scratch);
                        }
                    }
                    ctaBase += tasks;
                }
            }
            else if constexpr (AllowFloat)
            {
                if (!isFloatNarrowHighK(p, w.reduction)) continue;
                const unsigned tasks = p.columns * floatPasses;
                const unsigned lead = ctaBase % gridDim.x;
                const unsigned first = blockIdx.x >= lead ? blockIdx.x - lead : blockIdx.x + gridDim.x - lead;
#pragma unroll 1
                for (unsigned task = first; task < tasks; task += gridDim.x)
                {
                    const unsigned column = task / floatPasses;
                    const unsigned firstRow = (task % floatPasses) * kRows;
                    const unsigned left = rows - firstRow;
                    const unsigned live = left < kRows ? left : kRows;
                    const float *const x = w.input + static_cast<std::size_t>(firstRow) * w.reduction;
                    float *const out = p.output + static_cast<std::size_t>(firstRow) * p.columns + column;
                    if (p.kind == wave::ResidentProjectionEncoding::BF16)
                        publishFloatNarrowHighK<wave::ResidentProjectionEncoding::BF16>(x,
                            static_cast<const std::uint16_t *>(p.floating) + static_cast<std::size_t>(column) * w.reduction,
                            w.reduction, live, out, p.columns, scratch);
                    else if (p.kind == wave::ResidentProjectionEncoding::F16)
                        publishFloatNarrowHighK<wave::ResidentProjectionEncoding::F16>(x,
                            static_cast<const std::uint16_t *>(p.floating) + static_cast<std::size_t>(column) * w.reduction,
                            w.reduction, live, out, p.columns, scratch);
                    else
                        publishFloatNarrowHighK<wave::ResidentProjectionEncoding::F32>(x,
                            static_cast<const float *>(p.floating) + static_cast<std::size_t>(column) * w.reduction,
                            w.reduction, live, out, p.columns, scratch);
                }
                ctaBase += tasks;
            }
        }
        // 2) Warp-independent projections (single-partition Q8_0 + optional non-narrow BF16/F16/F32).
        const unsigned warpSmFirst = (threadIdx.x >> 5u) * gridDim.x + blockIdx.x;
        const unsigned warpContig = blockIdx.x * kWarps + (threadIdx.x >> 5u);
        const unsigned warpStride = gridDim.x * kWarps;
        unsigned warpBase = 0u;
#pragma unroll 1
        for (unsigned i = 0u; i < w.count; ++i)
        {
            const auto &p = w.projections[i];
            if (p.kind == wave::ResidentProjectionEncoding::Packed)
            {
                if (p.packed.orderedReducer && p.packed.serial.count > 1) continue;
                const unsigned colTiles = (p.columns + q8TileCols - 1u) / q8TileCols;
                const unsigned tasks = colTiles * q8Passes;
                const unsigned mine = tasks < gridDim.x * 2u ? warpSmFirst : warpContig;
                const unsigned lead = warpBase % warpStride;
                const unsigned first = mine >= lead ? mine - lead : mine + warpStride - lead;
#pragma unroll 1
                for (unsigned task = first; task < tasks; task += warpStride)
                {
                    const unsigned col0 = (task / q8Passes) * q8TileCols;
                    if (rows == 1u)
                        publishQ8SinglePartitionWarp16<1u>(p.packed, bank.codes, bank.scales, 0u, 1u, col0);
                    else
                    {
                        const unsigned firstRow = (task % q8Passes) * kQ8MmaRows;
                        const unsigned left = rows - firstRow;
                        publishQ8SinglePartitionMma16x8(p.packed, bank.codes, bank.scales, firstRow, left < kQ8MmaRows ? left : kQ8MmaRows, col0);
                    }
                }
                warpBase += tasks;
            }
            else if constexpr (AllowFloat)
            {
                if (isFloatNarrowHighK(p, w.reduction)) continue;
                const unsigned tasks = p.columns * floatPasses;
                const unsigned lead = warpBase % warpStride;
                const unsigned first = warpSmFirst >= lead ? warpSmFirst - lead : warpSmFirst + warpStride - lead;
#pragma unroll 1
                for (unsigned task = first; task < tasks; task += warpStride)
                {
                    const unsigned column = task / floatPasses;
                    const unsigned firstRow = (task % floatPasses) * kRows;
                    const unsigned left = rows - firstRow;
                    const unsigned live = left < kRows ? left : kRows;
                    const float *const x = w.input + static_cast<std::size_t>(firstRow) * w.reduction;
                    float *const out = p.output + static_cast<std::size_t>(firstRow) * p.columns + column;
                    const auto emit = [&](unsigned r, float v) { out[static_cast<std::size_t>(r) * p.columns] = v; };
                    if (p.kind == wave::ResidentProjectionEncoding::BF16)
                        projectColumnFloat<wave::ResidentProjectionEncoding::BF16>(x,
                            static_cast<const std::uint16_t *>(p.floating) + static_cast<std::size_t>(column) * w.reduction,
                            w.reduction, live, emit);
                    else if (p.kind == wave::ResidentProjectionEncoding::F16)
                        projectColumnFloat<wave::ResidentProjectionEncoding::F16>(x,
                            static_cast<const std::uint16_t *>(p.floating) + static_cast<std::size_t>(column) * w.reduction,
                            w.reduction, live, emit);
                    else
                        projectColumnFloat<wave::ResidentProjectionEncoding::F32>(x,
                            static_cast<const float *>(p.floating) + static_cast<std::size_t>(column) * w.reduction,
                            w.reduction, live, emit);
                }
                warpBase += tasks;
            }
            else
            {
                __trap();
            }
        }
        grid.sync();
    }
} // namespace llaminar2::deepseek4::cuda::verifier_rows
