/**
 * @file CUDADeepSeekV4PrefillQ8Mma32.cuh
 * @brief Zero-bank-conflict CTA-staged Tensor-Core Q8_0 MMA (16x128 / 32x256) and 8-row narrow high-K prefill tiles.
 *
 * Included only by counted prefill ingress and counted prefill post-attention so hot decode TUs stay untouched.
 * Every tile preserves strict 0-ULP bitwise M=1 equivalence with serial decode:
 *  - All 256 threads cooperatively stage 8 K-blocks of activations into XOR-swizzled SMEM (0 bank conflicts on both
 *    STS.128 and LDS.32), eliminating L1/TEX uncoalesced activation wavefront saturation;
 *  - Weights stream via L2-cached `ld.global.cg.v4.u32` (3.38 TB/s on H100 L2) into XOR-swizzled warp-private SMEM
 *    with continuous 1-block software prefetch across chunk boundaries;
 *  - Ordered split-K (`serial.count > 1`) folds each partition in strict ascending order in registers with zero
 *    CTA reduction barriers and zero partials SMEM.
 */
#pragma once

#include "CUDADeepSeekV4VerifierRowTile.cuh"

namespace llaminar2::deepseek4::cuda::prefill_q8
{
    namespace wave = ::llaminar2::cuda::resident_projection;
    namespace vr = ::llaminar2::deepseek4::cuda::verifier_rows;

    inline constexpr unsigned kNarrow8Rows = 8u;
    inline constexpr unsigned kKbChunk = 8u;

    /** @brief Zero-bank-conflict SMEM staging for one CTA-cooperative Q8_0 MMA tile (`M_TILE x (8 * N_WARP)`). */
    template<unsigned M_TILE, unsigned N_WARP>
    struct alignas(16) Q8MmaCtaTileScratch
    {
        alignas(16) std::uint32_t s_a[kKbChunk][M_TILE][8];
        alignas(16) float         s_as[kKbChunk][M_TILE];
        alignas(16) std::uint32_t s_b[vr::kWarps][N_WARP][8];
    };

    /** @brief Extended 16x256 CTA scratch adding 16 KB split-K fold spill (`29.2 KB` total, frees 16 acc regs -> 0 spills!). */
    struct alignas(16) Q8Mma16x256SplitScratch
    {
        Q8MmaCtaTileScratch<16u, 32u> tile;
        alignas(16) float tSpill[vr::kWarps][16][32]; // 16,384 B: off-loop split-K fold accumulators (touched only at partition end!)
    };

    /** @brief Parameterized CTA scratch for Wave 7 Q8_0 MMA (`12.8 KB` for 16x256, `29.2 KB` with split-K spill, `8.7 KB` for 16x128), small-M 16x8, & narrow mixers. */
    template<unsigned MaxM = 32u, unsigned MaxNWarp = 32u>
    union alignas(16) Q8MmaCtaScratch
    {
        Q8MmaCtaTileScratch<MaxM, MaxNWarp> mmaMax;
        Q8MmaCtaTileScratch<16u, 16u> mma16x128;
        vr::Q8PartialScratch q8Small;
        float narrow8[kNarrow8Rows][256]; // 8,192 B
    };
    static_assert(sizeof(Q8MmaCtaScratch<32u, 32u>) == 17408u);
    static_assert(sizeof(Q8MmaCtaScratch<16u, 32u>) == 12800u);
    static_assert(sizeof(Q8MmaCtaScratch<16u, 16u>) == 8704u);

    __device__ __forceinline__ uint4 ldGlobalCgV4(const uint4 *ptr)
    {
        uint4 v;
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    }

    __device__ __forceinline__ std::uint16_t ldGlobalCgU16(const std::uint16_t *ptr)
    {
        std::uint16_t v;
        asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
        return v;
    }

    /** @return Peak useful CTA count of @p w for @p rows live rows under CTA-staged Q8_0 MMA / small-M 16x8 / narrow tiles. */
    template<bool AllowWide32x256, class Wave>
    [[nodiscard]] __host__ __device__ inline unsigned q8CtaWork(const Wave &w, unsigned rows)
    {
        const unsigned narrowPasses = (rows + kNarrow8Rows - 1u) / kNarrow8Rows;
        const unsigned narrow4Passes = (rows + 3u) / 4u;
        const unsigned passes16 = (rows + 15u) / 16u;
        unsigned ctaTasks = 0u;
        unsigned warpTasks = 0u;
        for (unsigned i = 0u; i < w.count; ++i)
        {
            const auto &p = w.projections[i];
            if (p.kind == wave::ResidentProjectionEncoding::Packed)
            {
                if (vr::isQ8NarrowHighK(p))
                    ctaTasks += p.columns * narrowPasses;
                else if (rows <= 32u)
                {
                    const unsigned tiles8 = (p.columns + 7u) / 8u;
                    if (p.packed.orderedReducer && p.packed.serial.count > 1)
                        ctaTasks += tiles8 * passes16;
                    else
                        warpTasks += tiles8 * passes16;
                }
                else if (AllowWide32x256 && p.columns >= 4096u && (!p.packed.orderedReducer || p.packed.serial.count <= 1))
                    ctaTasks += ((p.columns + 255u) / 256u) * passes16;
                else
                    ctaTasks += ((p.columns + 127u) / 128u) * passes16;
            }
            else if (vr::isFloatNarrowHighK(p, w.reduction))
            {
                if ((p.columns >= 4u) && ((p.columns & 3u) == 0u))
                    ctaTasks += (p.columns >> 2u) * narrow4Passes;
                else
                    ctaTasks += p.columns * narrowPasses;
            }
            else
            {
                warpTasks += p.columns * narrowPasses;
            }
        }
        const unsigned packCTAs = w.packs ? wave::bk::residentBK64Tiles(rows * (w.reduction / 32u), vr::kWarps) : 0u;
        const unsigned warpCTAs = (warpTasks + vr::kWarps - 1u) / vr::kWarps;
        const unsigned peak = ctaTasks > warpCTAs ? ctaTasks : warpCTAs;
        return peak > packCTAs ? peak : packCTAs;
    }

    /**
     * @brief Exact 0-ULP 4-row x 4-column CTA split-K floating tile for narrow high-K mixers (4x less x bandwidth).
     * @details Accumulates 4 columns simultaneously per input load in the exact 256-lane order as publishFloatNarrowHighK8,
     *          and folds all 16 outputs via 2 waves of 8 warps reusing the existing 8 KB `scratch.narrow8` bank (0 extra SMEM).
     */
    template<wave::ResidentProjectionEncoding Kind, unsigned MaxM, unsigned MaxNWarp>
    __device__ __forceinline__ void publishFloatNarrowHighK4x4(const float *x, const void *wBase, unsigned reduction,
        unsigned live, float *out, unsigned outStride, Q8MmaCtaScratch<MaxM, MaxNWarp> &scratch)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5u;
        const unsigned lane = tid & 31u;
        const auto loadW = [&](unsigned c, unsigned k) __attribute__((always_inline)) -> float {
            const std::size_t off = static_cast<std::size_t>(c) * reduction + k;
            if constexpr (Kind == wave::ResidentProjectionEncoding::F32)
            {
                float v;
                asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(static_cast<const float *>(wBase) + off));
                return v;
            }
            else if constexpr (Kind == wave::ResidentProjectionEncoding::BF16)
            {
                std::uint16_t bits;
                asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(bits) : "l"(static_cast<const std::uint16_t *>(wBase) + off));
                return __uint_as_float(static_cast<unsigned>(bits) << 16u);
            }
            else
            {
                std::uint16_t bits;
                asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(bits) : "l"(static_cast<const std::uint16_t *>(wBase) + off));
                return __half2float(__ushort_as_half(bits));
            }
        };
        float acc[4][4] = {};
#pragma unroll 1
        for (unsigned k = tid; k < reduction; k += 256u)
        {
            float xv[4];
#pragma unroll
            for (unsigned r = 0u; r < 4u; ++r)
                xv[r] = (r < live) ? __ldg(x + static_cast<std::size_t>(r) * reduction + k) : 0.0f;
#pragma unroll
            for (unsigned c = 0u; c < 4u; ++c)
            {
                const float wv = loadW(c, k);
#pragma unroll
                for (unsigned r = 0u; r < 4u; ++r)
                    acc[c][r] = fmaf(xv[r], wv, acc[c][r]);
            }
        }
#pragma unroll
        for (unsigned cBase = 0u; cBase < 4u; cBase += 2u)
        {
#pragma unroll
            for (unsigned dc = 0u; dc < 2u; ++dc)
#pragma unroll
                for (unsigned r = 0u; r < 4u; ++r)
                    if (r < live) scratch.narrow8[dc * 4u + r][tid] = acc[cBase + dc][r];
            __syncthreads();
            const unsigned dc = warp >> 2u;
            const unsigned r = warp & 3u;
            if (r < live)
            {
                const unsigned e = 2u * lane;
                const unsigned o = e + 1u;
                float lo = (scratch.narrow8[warp][e] + scratch.narrow8[warp][e + 128u]) +
                           (scratch.narrow8[warp][e + 64u] + scratch.narrow8[warp][e + 192u]);
                float hi = (scratch.narrow8[warp][o] + scratch.narrow8[warp][o + 128u]) +
                           (scratch.narrow8[warp][o + 64u] + scratch.narrow8[warp][o + 192u]);
#pragma unroll
                for (int d = 16; d; d >>= 1)
                {
                    lo += __shfl_down_sync(0xffffffffu, lo, d);
                    hi += __shfl_down_sync(0xffffffffu, hi, d);
                }
                if (lane == 0u) out[static_cast<std::size_t>(r) * outStride + (cBase + dc)] = lo + hi;
            }
            __syncthreads();
        }
    }

    /** @brief Exact 0-ULP 8-row CTA split-K floating tile for narrow high-K mixers (8 warps fold 8 rows in parallel). */
    template<wave::ResidentProjectionEncoding Kind, unsigned MaxM, unsigned MaxNWarp>
    __device__ __forceinline__ void publishFloatNarrowHighK8(const float *x, const void *wPtr, unsigned reduction,
        unsigned live, float *out, unsigned outStride, Q8MmaCtaScratch<MaxM, MaxNWarp> &scratch)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5u;
        const unsigned lane = tid & 31u;
        const auto loadW = [&](unsigned k) __attribute__((always_inline)) -> float {
            if constexpr (Kind == wave::ResidentProjectionEncoding::F32)
            {
                float v;
                asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(static_cast<const float *>(wPtr) + k));
                return v;
            }
            else if constexpr (Kind == wave::ResidentProjectionEncoding::BF16)
            {
                std::uint16_t bits;
                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(bits) : "l"(static_cast<const std::uint16_t *>(wPtr) + k));
                return __uint_as_float(static_cast<unsigned>(bits) << 16u);
            }
            else
            {
                std::uint16_t bits;
                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(bits) : "l"(static_cast<const std::uint16_t *>(wPtr) + k));
                return __half2float(__ushort_as_half(bits));
            }
        };
        float acc[kNarrow8Rows] = {};
        unsigned k = tid;
#pragma unroll 1
        for (; k + 3u * 256u < reduction; k += 4u * 256u)
        {
            const float w0 = loadW(k);
            const float w1 = loadW(k + 256u);
            const float w2 = loadW(k + 512u);
            const float w3 = loadW(k + 768u);
#pragma unroll
            for (unsigned r = 0u; r < kNarrow8Rows; ++r)
            {
                if (r >= live) break;
                const float *xr = x + static_cast<std::size_t>(r) * reduction;
                acc[r] = fmaf(__ldg(xr + k), w0, acc[r]);
                acc[r] = fmaf(__ldg(xr + k + 256u), w1, acc[r]);
                acc[r] = fmaf(__ldg(xr + k + 512u), w2, acc[r]);
                acc[r] = fmaf(__ldg(xr + k + 768u), w3, acc[r]);
            }
        }
#pragma unroll 1
        for (; k < reduction; k += 256u)
        {
            const float wv = loadW(k);
#pragma unroll
            for (unsigned r = 0u; r < kNarrow8Rows; ++r)
            {
                if (r >= live) break;
                acc[r] = fmaf(__ldg(x + static_cast<std::size_t>(r) * reduction + k), wv, acc[r]);
            }
        }
#pragma unroll
        for (unsigned r = 0u; r < kNarrow8Rows; ++r)
            if (r < live) scratch.narrow8[r][tid] = acc[r];
        __syncthreads();
        if (warp < live)
        {
            const unsigned e = 2u * lane;
            const unsigned o = e + 1u;
            float lo = (scratch.narrow8[warp][e] + scratch.narrow8[warp][e + 128u]) +
                       (scratch.narrow8[warp][e + 64u] + scratch.narrow8[warp][e + 192u]);
            float hi = (scratch.narrow8[warp][o] + scratch.narrow8[warp][o + 128u]) +
                       (scratch.narrow8[warp][o + 64u] + scratch.narrow8[warp][o + 192u]);
#pragma unroll
            for (int d = 16; d; d >>= 1)
            {
                lo += __shfl_down_sync(0xffffffffu, lo, d);
                hi += __shfl_down_sync(0xffffffffu, hi, d);
            }
            if (lane == 0u) out[static_cast<std::size_t>(warp) * outStride] = lo + hi;
        }
        __syncthreads();
    }

    /** @brief Exact 0-ULP 8-row ordered split-K Q8_0 tile for narrow high-K mixers (8 acc regs, 0 spills). */
    template<unsigned MaxM, unsigned MaxNWarp>
    __device__ __forceinline__ void publishQ8NarrowHighK8(const wave::bk::ResidentBK64Projection &p,
        const std::int8_t *codes, const float *scales, unsigned firstRow, unsigned live, unsigned col,
        Q8MmaCtaScratch<MaxM, MaxNWarp> &scratch)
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
            float sum[kNarrow8Rows] = {};
            if (part < kb && blk_begin < blk_end)
            {
                std::size_t elem = static_cast<std::size_t>(blk_begin) * n + col;
#pragma unroll 1
                for (unsigned b = blk_begin; b < blk_end; ++b)
                {
                    const auto *wp = reinterpret_cast<const int4 *>(w.payload + elem * 32u);
                    const int4 w0 = __ldg(wp), w1 = __ldg(wp + 1);
                    const float ws = __half2float(__ushort_as_half(__ldg(w_scales + elem)));
#pragma unroll
                    for (unsigned r = 0u; r < kNarrow8Rows; ++r)
                    {
                        if (r >= live) break;
                        const auto *ap = reinterpret_cast<const int4 *>(cBase + static_cast<std::size_t>(r) * k + static_cast<std::size_t>(b) * 32u);
                        const int4 a0 = __ldg(ap), a1 = __ldg(ap + 1);
                        int d = __dp4a(w0.x, a0.x, 0);
                        d = __dp4a(w0.y, a0.y, d);
                        d = __dp4a(w0.z, a0.z, d);
                        d = __dp4a(w0.w, a0.w, d);
                        d = __dp4a(w1.x, a1.x, d);
                        d = __dp4a(w1.y, a1.y, d);
                        d = __dp4a(w1.z, a1.z, d);
                        d = __dp4a(w1.w, a1.w, d);
                        sum[r] = __fadd_rn(sum[r], device_native_quantised_contract::singleScaleBlock(
                            d, ws, __ldg(sBase + static_cast<std::size_t>(r) * blocks + b)));
                    }
                    elem += n;
                }
            }
#pragma unroll
            for (unsigned r = 0u; r < kNarrow8Rows; ++r)
                if (r < live) scratch.narrow8[r][tid] = sum[r];
            __syncthreads();
            if (tid < live)
            {
                const unsigned count = (kb - p_base) < 256u ? (kb - p_base) : 256u;
#pragma unroll 1
                for (unsigned dp = 0u; dp < count; ++dp)
                {
                    if ((p_base + dp) * bps >= blocks) break;
                    tot = __fadd_rn(tot, __fmul_rn(1.0f, scratch.narrow8[tid][dp]));
                }
            }
            __syncthreads();
        }
        if (tid < live)
            p.output[static_cast<std::size_t>(firstRow + tid) * n + col] = tot;
    }

    /**
     * @brief Exact 0-ULP CTA-cooperative SMEM-staged Tensor-Core `mma.sync.m16n8k32.s8` Q8_0 tile.
     * @tparam M_TILE 16 or 32 rows per CTA pass.
     * @tparam N_WARP 16 or 32 columns per warp (`N_CTA = 8 * N_WARP` = 128 or 256 cols/CTA).
     * @details Handles both ordered split-K (`serial.count > 1`) and single-partition projections in one body with
     *          zero CTA reduction barriers, 0-bank-conflict XOR-swizzled `s_a` and `s_b`, L2-cached `ld.global.cg`
     *          weight streaming, and coalesced `float2` stores.
     */
    template<unsigned M_TILE, unsigned N_WARP, bool AllowSplit = true, bool SpillSplit = false>
    __device__ __forceinline__ void publishQ8CtaMma(const wave::bk::ResidentBK64Projection &p,
        const std::int8_t *codes, const float *scales, unsigned firstRow, unsigned live, unsigned ctaCol0,
        Q8MmaCtaTileScratch<M_TILE, N_WARP> &sc, float (*tSpillWarp)[32] = nullptr)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static_assert(M_TILE == 16u || M_TILE == 32u);
        static_assert(N_WARP == 16u || N_WARP == 32u);
        static_assert(!SpillSplit || (AllowSplit && M_TILE == 16u && N_WARP == 32u));
        constexpr unsigned NT = N_WARP / 8u;
        constexpr bool HAS_T1 = (M_TILE == 32u);
        constexpr unsigned B_VECS = (N_WARP * 2u + 31u) / 32u;

        const auto &w = p.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned k = static_cast<unsigned>(w.k);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const auto *w_pay = reinterpret_cast<const std::uint32_t *>(w.payload);
        const auto *w_scales = static_cast<const std::uint16_t *>(w.scales);
        const auto *act_w = reinterpret_cast<const std::uint32_t *>(codes + static_cast<std::size_t>(firstRow) * k);
        const auto *act_s = scales + static_cast<std::size_t>(firstRow) * blocks;

        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5u;
        const unsigned lane = tid & 31u;
        const unsigned lane_row = lane >> 2u;
        const unsigned kword = lane & 3u;
        const unsigned kSwiz0 = kword ^ (lane_row & 4u);
        const unsigned kSwiz1 = (kword + 4u) ^ (lane_row & 4u);
        const unsigned col0 = ctaCol0 + warp * N_WARP;
        const std::size_t rowWords = static_cast<std::size_t>(blocks) * 8u;

        const bool has_hi0 = (live > 8u);
        const bool has_t1 = HAS_T1 && (live > 16u);
        const bool has_hi1 = HAS_T1 && (live > 24u);
        const unsigned r00 = lane_row < live ? lane_row : (live - 1u);
        const unsigned r01 = (lane_row + 8u) < live ? (lane_row + 8u) : (live - 1u);
        const unsigned r10 = HAS_T1 ? ((lane_row + 16u) < live ? (lane_row + 16u) : (live - 1u)) : 0u;
        const unsigned r11 = HAS_T1 ? ((lane_row + 24u) < live ? (lane_row + 24u) : (live - 1u)) : 0u;

        const bool useSplit = AllowSplit && (p.orderedReducer != 0) && (p.serial.count > 1);
        const unsigned bps = useSplit ? static_cast<unsigned>(p.serial.blocks_per_partition) : blocks;

        constexpr unsigned TN = (AllowSplit && !SpillSplit) ? NT : 1u;
        float t00[TN] = {}, t01[TN] = {}, t02[TN] = {}, t03[TN] = {};
        float t10[(AllowSplit && !SpillSplit && HAS_T1) ? NT : 1] = {};
        float t11[(AllowSplit && !SpillSplit && HAS_T1) ? NT : 1] = {};
        float t12[(AllowSplit && !SpillSplit && HAS_T1) ? NT : 1] = {};
        float t13[(AllowSplit && !SpillSplit && HAS_T1) ? NT : 1] = {};
        if constexpr (!AllowSplit || SpillSplit) { (void)t00; (void)t01; (void)t02; (void)t03; }
        if constexpr (!(AllowSplit && !SpillSplit && HAS_T1)) { (void)t10; (void)t11; (void)t12; (void)t13; }
        if constexpr (SpillSplit)
        {
            if (useSplit)
            {
#pragma unroll
                for (unsigned idx = 0u; idx < 16u; ++idx)
                    tSpillWarp[idx][lane] = 0.0f;
            }
        }
        else
        {
            (void)tSpillWarp;
        }
        float s00[NT] = {}, s01[NT] = {}, s02[NT] = {}, s03[NT] = {};
        float s10[HAS_T1 ? NT : 1] = {}, s11[HAS_T1 ? NT : 1] = {}, s12[HAS_T1 ? NT : 1] = {}, s13[HAS_T1 ? NT : 1] = {};
        if constexpr (!HAS_T1) { (void)s10; (void)s11; (void)s12; (void)s13; }

        const bool v_laneN = (lane < N_WARP) && ((col0 + lane) < n);
        auto fetchSB = [&](unsigned blk, uint4 (&nb)[B_VECS], std::uint16_t &nws) __attribute__((always_inline)) {
            const std::size_t row_b = static_cast<std::size_t>(blk) * n;
#pragma unroll
            for (unsigned v = 0u; v < B_VECS; ++v)
            {
                const unsigned idx = v * 32u + lane;
                const unsigned bc = idx >> 1u;
                nb[v] = (idx < N_WARP * 2u && (col0 + bc) < n)
                    ? ldGlobalCgV4(reinterpret_cast<const uint4 *>(w_pay + (row_b + col0) * 8u) + idx)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            nws = v_laneN ? ldGlobalCgU16(w_scales + row_b + col0 + lane) : 0u;
        };

        if (blocks > 0u)
        {
            uint4 nextB[B_VECS];
            std::uint16_t nextWs = 0u;
            fetchSB(0u, nextB, nextWs);
            unsigned nextFold = bps;

#pragma unroll 1
            for (unsigned b0 = 0u; b0 < blocks; b0 += kKbChunk)
            {
                constexpr unsigned totalVec4 = M_TILE * kKbChunk * 2u;
#pragma unroll
                for (unsigned vi = tid; vi < totalVec4; vi += 256u)
                {
                    const unsigned rr = vi / (kKbChunk * 2u);
                    const unsigned rem = vi % (kKbChunk * 2u);
                    const unsigned bk = rem >> 1u;
                    const unsigned h = rem & 1u;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (rr < live && (b0 + bk) < blocks)
                    {
                        const uint4 *ptr = reinterpret_cast<const uint4 *>(
                            act_w + static_cast<std::size_t>(rr) * rowWords + static_cast<std::size_t>(b0 + bk) * 8u) + h;
                        v = __ldg(ptr);
                    }
                    const unsigned rrS = rr ^ (bk & 3u);
                    const unsigned hS = h ^ (((rr >> 2u) ^ (bk >> 2u)) & 1u);
                    reinterpret_cast<uint4 *>(sc.s_a[bk][rrS])[hS] = v;
                }
                if (tid < M_TILE * kKbChunk)
                {
                    const unsigned rr = tid / kKbChunk;
                    const unsigned bk = tid % kKbChunk;
                    sc.s_as[bk][rr] = (rr < live && (b0 + bk) < blocks)
                        ? __ldg(act_s + static_cast<std::size_t>(rr) * blocks + (b0 + bk))
                        : 0.0f;
                }
                __syncthreads();

                const unsigned bEnd = (blocks - b0) < kKbChunk ? (blocks - b0) : kKbChunk;
#pragma unroll 1
                for (unsigned bk = 0u; bk < bEnd; ++bk)
                {
#pragma unroll
                    for (unsigned v = 0u; v < B_VECS; ++v)
                    {
                        const unsigned idx = v * 32u + lane;
                        if (idx < N_WARP * 2u)
                        {
                            const unsigned bc = idx >> 1u;
                            const unsigned bh = (idx & 1u) ^ ((bc >> 2u) & 1u);
                            reinterpret_cast<uint4 *>(sc.s_b[warp][bc])[bh] = nextB[v];
                        }
                    }
                    const std::uint16_t curWs = nextWs;
                    __syncwarp();
                    if (b0 + bk + 1u < blocks)
                        fetchSB(b0 + bk + 1u, nextB, nextWs);

                    const unsigned bkLo = bk & 3u;
                    const unsigned bkHi = (bk >> 2u) & 1u;
                    const unsigned k00_0 = kword ^ ((((r00 >> 2u) ^ bkHi) & 1u) << 2u);
                    const unsigned k01_0 = kword ^ ((((r01 >> 2u) ^ bkHi) & 1u) << 2u);
                    const std::uint32_t a0 = sc.s_a[bk][r00 ^ bkLo][k00_0];
                    const std::uint32_t a2 = sc.s_a[bk][r00 ^ bkLo][k00_0 ^ 4u];
                    const std::uint32_t a1 = has_hi0 ? sc.s_a[bk][r01 ^ bkLo][k01_0] : 0u;
                    const std::uint32_t a3 = has_hi0 ? sc.s_a[bk][r01 ^ bkLo][k01_0 ^ 4u] : 0u;
                    const float sc0 = sc.s_as[bk][r00];
                    const float sc1 = has_hi0 ? sc.s_as[bk][r01] : 0.0f;

                    std::uint32_t ba0 = 0u, ba1 = 0u, ba2 = 0u, ba3 = 0u;
                    float sc10 = 0.0f, sc11 = 0.0f;
                    if constexpr (HAS_T1)
                    {
                        if (has_t1)
                        {
                            const unsigned k10_0 = kword ^ ((((r10 >> 2u) ^ bkHi) & 1u) << 2u);
                            const unsigned k11_0 = kword ^ ((((r11 >> 2u) ^ bkHi) & 1u) << 2u);
                            ba0 = sc.s_a[bk][r10 ^ bkLo][k10_0];
                            ba2 = sc.s_a[bk][r10 ^ bkLo][k10_0 ^ 4u];
                            ba1 = has_hi1 ? sc.s_a[bk][r11 ^ bkLo][k11_0] : 0u;
                            ba3 = has_hi1 ? sc.s_a[bk][r11 ^ bkLo][k11_0 ^ 4u] : 0u;
                            sc10 = sc.s_as[bk][r10];
                            sc11 = has_hi1 ? sc.s_as[bk][r11] : 0.0f;
                        }
                    }

                    const float my_ws = v_laneN ? __half2float(__ushort_as_half(curWs)) : 0.0f;
#pragma unroll
                    for (unsigned t = 0u; t < NT; ++t)
                    {
                        const std::uint32_t cb0 = sc.s_b[warp][t * 8u + lane_row][kSwiz0];
                        const std::uint32_t cb1 = sc.s_b[warp][t * 8u + lane_row][kSwiz1];
                        const float ws0 = __shfl_sync(0xffffffffu, my_ws, static_cast<int>(t * 8u + kword * 2u));
                        const float ws1 = __shfl_sync(0xffffffffu, my_ws, static_cast<int>(t * 8u + kword * 2u + 1u));
                        int32_t d0[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+r"(d0[0]), "+r"(d0[1]), "+r"(d0[2]), "+r"(d0[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(cb0), "r"(cb1));
                        s00[t] = __fadd_rn(s00[t], device_native_quantised_contract::singleScaleBlock(d0[0], ws0, sc0));
                        s01[t] = __fadd_rn(s01[t], device_native_quantised_contract::singleScaleBlock(d0[1], ws1, sc0));
                        if (has_hi0)
                        {
                            s02[t] = __fadd_rn(s02[t], device_native_quantised_contract::singleScaleBlock(d0[2], ws0, sc1));
                            s03[t] = __fadd_rn(s03[t], device_native_quantised_contract::singleScaleBlock(d0[3], ws1, sc1));
                        }
                        if constexpr (HAS_T1)
                        {
                            if (has_t1)
                            {
                                int32_t d1[4] = {0, 0, 0, 0};
                                asm volatile(
                                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                    : "+r"(d1[0]), "+r"(d1[1]), "+r"(d1[2]), "+r"(d1[3])
                                    : "r"(ba0), "r"(ba1), "r"(ba2), "r"(ba3), "r"(cb0), "r"(cb1));
                                s10[t] = __fadd_rn(s10[t], device_native_quantised_contract::singleScaleBlock(d1[0], ws0, sc10));
                                s11[t] = __fadd_rn(s11[t], device_native_quantised_contract::singleScaleBlock(d1[1], ws1, sc10));
                                if (has_hi1)
                                {
                                    s12[t] = __fadd_rn(s12[t], device_native_quantised_contract::singleScaleBlock(d1[2], ws0, sc11));
                                    s13[t] = __fadd_rn(s13[t], device_native_quantised_contract::singleScaleBlock(d1[3], ws1, sc11));
                                }
                            }
                        }
                    }
                    __syncwarp();
                    if constexpr (AllowSplit)
                    {
                        if (useSplit && (b0 + bk + 1u == nextFold || b0 + bk + 1u == blocks))
                        {
#pragma unroll
                            for (unsigned t = 0u; t < NT; ++t)
                            {
                                if constexpr (SpillSplit)
                                {
                                    tSpillWarp[t * 4u + 0u][lane] = __fadd_rn(tSpillWarp[t * 4u + 0u][lane], __fmul_rn(1.0f, s00[t])); s00[t] = 0.0f;
                                    tSpillWarp[t * 4u + 1u][lane] = __fadd_rn(tSpillWarp[t * 4u + 1u][lane], __fmul_rn(1.0f, s01[t])); s01[t] = 0.0f;
                                    if (has_hi0)
                                    {
                                        tSpillWarp[t * 4u + 2u][lane] = __fadd_rn(tSpillWarp[t * 4u + 2u][lane], __fmul_rn(1.0f, s02[t])); s02[t] = 0.0f;
                                        tSpillWarp[t * 4u + 3u][lane] = __fadd_rn(tSpillWarp[t * 4u + 3u][lane], __fmul_rn(1.0f, s03[t])); s03[t] = 0.0f;
                                    }
                                }
                                else
                                {
                                    t00[t] = __fadd_rn(t00[t], __fmul_rn(1.0f, s00[t])); s00[t] = 0.0f;
                                    t01[t] = __fadd_rn(t01[t], __fmul_rn(1.0f, s01[t])); s01[t] = 0.0f;
                                    if (has_hi0)
                                    {
                                        t02[t] = __fadd_rn(t02[t], __fmul_rn(1.0f, s02[t])); s02[t] = 0.0f;
                                        t03[t] = __fadd_rn(t03[t], __fmul_rn(1.0f, s03[t])); s03[t] = 0.0f;
                                    }
                                    if constexpr (HAS_T1)
                                    {
                                        if (has_t1)
                                        {
                                            t10[t] = __fadd_rn(t10[t], __fmul_rn(1.0f, s10[t])); s10[t] = 0.0f;
                                            t11[t] = __fadd_rn(t11[t], __fmul_rn(1.0f, s11[t])); s11[t] = 0.0f;
                                            if (has_hi1)
                                            {
                                                t12[t] = __fadd_rn(t12[t], __fmul_rn(1.0f, s12[t])); s12[t] = 0.0f;
                                                t13[t] = __fadd_rn(t13[t], __fmul_rn(1.0f, s13[t])); s13[t] = 0.0f;
                                            }
                                        }
                                    }
                                }
                            }
                            nextFold += bps;
                        }
                    }
                }
                __syncthreads();
            }
        }

        const unsigned c_lo = kword * 2u;
        const bool orderedSingle = !useSplit && (p.orderedReducer != 0);
        const auto pick = [&](float tv, float sv) __attribute__((always_inline)) -> float {
            return useSplit ? tv : (orderedSingle ? __fadd_rn(0.0f, __fmul_rn(1.0f, sv)) : sv);
        };
        const bool alignedPair = ((n & 1u) == 0u) && ((reinterpret_cast<std::uintptr_t>(p.output) & 7u) == 0u);
        auto storePair = [&](unsigned rowIdx, unsigned baseC, float v0, float v1) __attribute__((always_inline)) {
            float *dst = p.output + static_cast<std::size_t>(rowIdx) * n + baseC + c_lo;
            if (alignedPair && (baseC + c_lo + 1u) < n)
            {
                *reinterpret_cast<float2 *>(dst) = make_float2(v0, v1);
            }
            else
            {
                if ((baseC + c_lo) < n) dst[0] = v0;
                if ((baseC + c_lo + 1u) < n) dst[1] = v1;
            }
        };

#pragma unroll
        for (unsigned t = 0u; t < NT; ++t)
        {
            const unsigned baseC = col0 + t * 8u;
            if (baseC >= n) continue;
            constexpr unsigned ti = (AllowSplit && !SpillSplit) ? 1u : 0u;
            const float tv0 = SpillSplit ? (useSplit ? tSpillWarp[t * 4u + 0u][lane] : 0.0f) : t00[ti ? t : 0u];
            const float tv1 = SpillSplit ? (useSplit ? tSpillWarp[t * 4u + 1u][lane] : 0.0f) : t01[ti ? t : 0u];
            const float tv2 = SpillSplit ? (useSplit ? tSpillWarp[t * 4u + 2u][lane] : 0.0f) : t02[ti ? t : 0u];
            const float tv3 = SpillSplit ? (useSplit ? tSpillWarp[t * 4u + 3u][lane] : 0.0f) : t03[ti ? t : 0u];
            if (lane_row < live)
                storePair(firstRow + lane_row, baseC, pick(tv0, s00[t]), pick(tv1, s01[t]));
            if (has_hi0 && (lane_row + 8u) < live)
                storePair(firstRow + lane_row + 8u, baseC, pick(tv2, s02[t]), pick(tv3, s03[t]));
            if constexpr (HAS_T1)
            {
                if (has_t1)
                {
                    if ((lane_row + 16u) < live)
                        storePair(firstRow + lane_row + 16u, baseC, pick(t10[ti ? t : 0u], s10[t]), pick(t11[ti ? t : 0u], s11[t]));
                    if (has_hi1 && (lane_row + 24u) < live)
                        storePair(firstRow + lane_row + 24u, baseC, pick(t12[ti ? t : 0u], s12[t]), pick(t13[ti ? t : 0u], s13[t]));
                }
            }
        }
#else
        (void)p; (void)codes; (void)scales; (void)firstRow; (void)live; (void)ctaCol0; (void)sc; (void)tSpillWarp;
        __trap();
#endif
    }
} // namespace llaminar2::deepseek4::cuda::prefill_q8
