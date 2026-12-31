/**
 * @file CUDADeepSeekV4DraftPostAttention.inc
 * @brief Retained exact-width output, static experts and final HC publication for a DSpark draft block.
 *
 * Include after the original packed post binder: both use the same prepared
 * projection, distributed expert tiles and ordered route/HC arithmetic. Only
 * ownership differs: the draft has no runtime placement or demand publisher.
 */
#include "CUDADeepSeekV4OrderedLocalRouted.cuh"
#include "kernels/cuda/moe/CUDAMoEBatchInvariantPolicy.h"
#include "kernels/cuda/moe/CUDAMoENativeQuantisedDecodeHelpers.cuh"
#include "kernels/cuda/moe/CUDAOriginalBF16RouterLogits.cuh"
#include "kernels/cuda/moe/CUDAStaticExpertRouteGrouping.cuh"
#include "tensors/MXFP4Format.h"
#include "tensors/NativeQuantisedFormatInfo.h"

namespace llaminar2::deepseek4::cuda
{
namespace
{
    namespace post = post_attention;
    namespace moe = ::llaminar2::cuda::moe;
    using DraftBoundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    struct NativeDraftPost
    {
        post::PrefillOutputTiles attention;
        GroupedProjectionArgs mix;
        HCReadArgs read;
        post::ScoredPostAttentionRoutes routes;
        const __nv_bfloat16 *routerBf16;
        const float *routerFp32;
        moe::StaticExpertRoutePlanes plan;
        post::NativeGroupedPostExperts routed;
        post::NativeDenseSharedPrefill shared;
        post::PreweightedFFNCommit commit;
        PeerPushBinding routedSum;
        std::int8_t *hiddenCodes;
        float *hiddenScales;
        unsigned rows;
    };

    /** @brief Coalesced FP32 router tiles, maintaining the original increasing-K FMA accumulator. */
    struct DraftFP32RouterScratch { float hidden[16][8]; float gate[16][32]; };
    union DraftPostScratch
    {
        post::NativePostAttentionScratch<1024,16> layer;
        moe::ResidentExpertDecodeScratch ordered;
        DraftFP32RouterScratch fp32Router;
        float bf16Router[moe::kBF16RouterRowTile][32];
        device_integer_scan::Scratch<cuda_detail::kThreads> grouping;
    };

    /** @brief Original draft BF16 geometry, independent of the counted prefill router. */
    __device__ __host__ unsigned bf16DraftRouterTiles(unsigned rows, unsigned experts)
    { return post::groupedTilesFor(rows, moe::kBF16RouterRowTile) * experts; }

    /** @brief Physical resident work for the original FP32 router dots; no empty output tiles. */
    __device__ __host__ unsigned fp32RouterTiles(unsigned rows, unsigned experts)
    { return post::groupedTilesFor(rows, 8u) * post::groupedTilesFor(experts, 32u); }

    /** @brief Materialize the precise same FP32 logits as the original tiled prefill router. */
    __device__ __forceinline__ void publishDraftFP32Router(const NativeDraftPost &a, DraftFP32RouterScratch &scratch,
        cooperative_groups::grid_group grid)
    {
        const auto experts = static_cast<unsigned>(a.plan.experts);
        const auto width = static_cast<unsigned>(a.read.hidden);
        const auto expertTiles = post::groupedTilesFor(experts, 32u);
        const auto work = fp32RouterTiles(a.rows, experts);
        const auto tid = threadIdx.x;
        for (auto block = blockIdx.x; block < work; block += gridDim.x)
        {
            const auto firstRow = (block / expertTiles) * 8u;
            const auto firstExpert = (block % expertTiles) * 32u;
            const auto row = firstRow + tid / 32u;
            const auto expert = firstExpert + tid % 32u;
            float value = 0.f;
            for (auto firstK = 0u; firstK < width; firstK += 16u)
            {
                if (tid < 8u * 16u)
                {
                    const auto srcRow = firstRow + tid / 16u;
                    scratch.hidden[tid % 16u][tid / 16u] = srcRow < a.rows
                        ? a.read.output[std::size_t(srcRow) * width + firstK + tid % 16u] : 0.f;
                }
                for (auto part = tid; part < 32u * 16u; part += blockDim.x)
                {
                    const auto srcExpert = firstExpert + part / 16u;
                    scratch.gate[part % 16u][part / 16u] = srcExpert < experts
                        ? a.routerFp32[std::size_t(srcExpert) * width + firstK + part % 16u] : 0.f;
                }
                __syncthreads();
                if (row < a.rows && expert < experts)
#pragma unroll
                    for (int k = 0; k < 16; ++k)
                        value = __fmaf_rn(scratch.hidden[k][tid / 32u], scratch.gate[k][tid % 32u], value);
                __syncthreads();
            }
            if (row < a.rows && expert < experts) a.routes.logits[std::size_t(row) * experts + expert] = value;
            __syncthreads();
        }
        grid.sync();
    }

    /** @brief Largest known live work phase; resident CTAs never size from slot capacity. */
    template<bool Imma>
    __device__ __host__ unsigned draftPostGrid(const NativeDraftPost &a, unsigned resident)
    {
        const auto output = post::prefillOutputWork(a.attention, a.rows);
        const auto mix = cuda_detail::mixerWarpBlocks(a.mix, a.rows);
        const auto router = a.routerFp32 ? fp32RouterTiles(a.rows, a.plan.experts) : bf16DraftRouterTiles(a.rows, static_cast<unsigned>(a.plan.experts));
        auto work = output > mix ? output : mix;
        if (router > work) work = router;
        const auto gateUp = post::wave::residentProjectionWavePeak(a.shared.gateUp, a.rows);
        const auto sharedDown = post::wave::residentProjectionWavePeak(a.shared.down, a.rows);
        if (gateUp > work) work = gateUp;
        if (sharedDown > work) work = sharedDown;
        if constexpr (!Imma)
        {
            const auto width = a.routed.down.columns > a.routed.gateUp.columns ? a.routed.down.columns : a.routed.gateUp.columns;
            const auto expert = a.rows * a.plan.topK * (static_cast<unsigned>(width) / moe::kResidentExpertDecodeColumns);
            if (expert > work) work = expert;
        }
        return work < resident ? work : resident;
    }

    /** @brief Slim 10.1 KB CTA scratch for high-occupancy (2 CTAs/SM, 0 ABI, 0 spills) DSpark Q8_0 + MXFP4 draft post. */
    struct alignas(16) DraftLowRankScratch
    {
        alignas(16) float x[8][256];
        alignas(16) std::uint32_t w[8][68];
    };
    static_assert(sizeof(DraftLowRankScratch) == 10368u);

    union DraftPostFastScratch
    {
        DraftLowRankScratch lowRank;
        verifier_rows::Q8PartialScratch q8;
        cuda_detail::HCReadScratch ffnRead;
        prefill_router::FoldBank<4u, 2u> router;
        post::ScoredPostAttentionScratch<1024, 16, cuda_detail::kThreads> routing;
        device_integer_scan::Scratch<cuda_detail::kThreads> grouping;
        union GateUp
        {
            struct
            {
                float gate[4][8][32];
                float up[4][8][32];
            } multi;
            struct
            {
                float gate[16][32];
                float up[16][32];
            } single;
        } gateUp;
        struct Down
        {
            float vals4x32[4][16][32];
        } down;
    };
    static_assert(alignof(DraftPostFastScratch) <= 16 && sizeof(DraftPostFastScratch) <= 24u * 1024u);

    __device__ __forceinline__ uint4 draftLdCgV4(const uint4 *ptr)
    {
        uint4 v;
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    }

    __device__ __forceinline__ uint4 draftLdCsV4(const uint4 *ptr)
    {
        uint4 v;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    }

    __device__ __forceinline__ std::uint8_t draftLdCsU8(const std::uint8_t *ptr)
    {
        unsigned short v;
        asm volatile("ld.global.cs.u8 %0, [%1];" : "=h"(v) : "l"(ptr));
        return static_cast<std::uint8_t>(v);
    }

    /** @brief SMEM-staged float4, hardware __half2float, L2-swizzled Q8_0 wo_a for draft post (100% 0-ULP bit-exact). */
    __device__ __forceinline__ void publishDraftLowRankQ8Fast(const GroupedProjectionArgs &a, unsigned rows,
        DraftLowRankScratch &scratch, cooperative_groups::grid_group grid)
    {
        constexpr unsigned kMaxRows = 8u;
        const unsigned groups = static_cast<unsigned>(a.groups);
        const unsigned rank = static_cast<unsigned>(a.rank);
        const unsigned groupWidth = static_cast<unsigned>(a.groupWidth);
        const unsigned totalOutputs = groups * rank;
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5u;
        const unsigned lane = tid & 31u;
        const std::size_t xRowStride = static_cast<std::size_t>(groups) * groupWidth;
        const unsigned passes = (rows + kMaxRows - 1u) / kMaxRows;
        const std::size_t rowStrideBytes = static_cast<std::size_t>(groupWidth / 32u) * math::kQ8BlockBytes;
        const unsigned colBlocks = totalOutputs / cuda_detail::kWarps;
        const unsigned totalBlockTasks = colBlocks * passes;
        auto *wBuf4 = reinterpret_cast<uint4 *>(scratch.w[warp]);
        const auto *wb = reinterpret_cast<const std::uint8_t *>(scratch.w[warp]);

        auto runRows = [&](auto maxRTag, unsigned out, unsigned firstRow, unsigned live,
                           const float *xGroupBase, const std::uint8_t *wRow) __attribute__((always_inline)) {
            constexpr unsigned kMaxR = maxRTag.value;
            float acc[kMaxR];
#pragma unroll
            for (unsigned r = 0u; r < kMaxR; ++r) acc[r] = 0.0f;

            uint4 wNext{};
            if (lane < 17u) wNext = draftLdCgV4(reinterpret_cast<const uint4 *>(wRow) + lane);

#pragma unroll 1
            for (unsigned k0 = 0u; k0 < groupWidth; k0 += 256u)
            {
                if (lane < 17u) wBuf4[lane] = wNext;
                if constexpr (kMaxR == 4u)
                {
                    const unsigned xr = tid >> 6u;
                    const unsigned xc4 = tid & 63u;
                    if (xr < live)
                        reinterpret_cast<float4 *>(scratch.x[xr])[xc4] = __ldg(reinterpret_cast<const float4 *>(
                            xGroupBase + static_cast<std::size_t>(xr) * xRowStride + k0) + xc4);
                }
                else
                {
                    const unsigned xr0 = tid >> 6u;
                    const unsigned xc4 = tid & 63u;
                    reinterpret_cast<float4 *>(scratch.x[xr0])[xc4] = __ldg(reinterpret_cast<const float4 *>(
                        xGroupBase + static_cast<std::size_t>(xr0) * xRowStride + k0) + xc4);
                    const unsigned xr1 = xr0 + 4u;
                    if (xr1 < live)
                        reinterpret_cast<float4 *>(scratch.x[xr1])[xc4] = __ldg(reinterpret_cast<const float4 *>(
                            xGroupBase + static_cast<std::size_t>(xr1) * xRowStride + k0) + xc4);
                }
                __syncthreads();

                const unsigned kNext = k0 + 256u;
                if (kNext < groupWidth && lane < 17u)
                {
                    const std::size_t nextOff = static_cast<std::size_t>(kNext / 32u) * math::kQ8BlockBytes;
                    wNext = draftLdCgV4(reinterpret_cast<const uint4 *>(wRow + nextOff) + lane);
                }

#pragma unroll 1
                for (unsigned blk = 0u; blk < 8u; ++blk)
                {
                    const std::uint8_t *b = wb + blk * math::kQ8BlockBytes;
                    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t *>(b)));
                    const float q = static_cast<float>(static_cast<std::int8_t>(b[2u + lane]));
                    const unsigned xOff = blk * 32u + lane;
#pragma unroll
                    for (unsigned r = 0u; r < kMaxR; ++r)
                    {
                        if (kMaxR > 1u && r >= live) break;
                        acc[r] = fmaf(d, q * scratch.x[r][xOff], acc[r]);
                    }
                }
                __syncthreads();
            }

#pragma unroll
            for (unsigned r = 0u; r < kMaxR; ++r)
            {
                if (kMaxR > 1u && r >= live) break;
                const float sum = cuda_detail::warpSum(acc[r]);
                if (lane == 0u)
                    a.output[static_cast<std::size_t>(firstRow + r) * totalOutputs + out] = sum;
            }
        };

#pragma unroll 1
        for (unsigned task = blockIdx.x; task < totalBlockTasks; task += gridDim.x)
        {
            const unsigned colBlock = task / passes;
            const unsigned pass = task % passes;
            const unsigned out = colBlock * cuda_detail::kWarps + warp;
            const unsigned g = out / rank;
            const unsigned firstRow = pass * kMaxRows;
            const unsigned left = rows - firstRow;
            const unsigned live = left < kMaxRows ? left : kMaxRows;
            const float *xGroupBase = a.input + (static_cast<std::size_t>(firstRow) * groups + g) * groupWidth;
            const std::uint8_t *wRow = static_cast<const std::uint8_t *>(a.weight) + static_cast<std::size_t>(out) * rowStrideBytes;
            if (live <= 4u)
                runRows(std::integral_constant<unsigned, 4u>{}, out, firstRow, live, xGroupBase, wRow);
            else
                runRows(std::integral_constant<unsigned, kMaxRows>{}, out, firstRow, live, xGroupBase, wRow);
        }
        grid.sync();
    }

    /** @brief Exact 0-ULP 4-row weight-reusing FP32 mixer (identical 32-lane k=lane+32*i fmaf chain as publishMixerWarps). */
    __device__ __forceinline__ void publishDraftPostMixerWarps4(const GroupedProjectionArgs &a, unsigned rows)
    {
        const unsigned rank = static_cast<unsigned>(a.rank);
        const unsigned width = static_cast<unsigned>(a.groupWidth);
        const unsigned lane = threadIdx.x & 31u;
        const unsigned passes = (rows + 3u) / 4u;
        const unsigned total = rank * passes;
        const unsigned mine = blockIdx.x * cuda_detail::kWarps + (threadIdx.x >> 5u);
        const unsigned stride = gridDim.x * cuda_detail::kWarps;
#pragma unroll 1
        for (unsigned task = mine; task < total; task += stride)
        {
            const unsigned output = task / passes;
            const unsigned firstRow = (task % passes) * 4u;
            const unsigned live = min(rows - firstRow, 4u);
            const float *wRow = static_cast<const float *>(a.weight) + static_cast<std::size_t>(output) * width;
            const float *x0 = a.input + static_cast<std::size_t>(firstRow) * width;
            const float *x1 = x0 + width;
            const float *x2 = x1 + width;
            const float *x3 = x2 + width;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            constexpr unsigned kAhead = 4u;
            unsigned k0 = 0u;
#pragma unroll 1
            for (; k0 + kAhead * 32u <= width; k0 += kAhead * 32u)
            {
                float w[kAhead];
#pragma unroll
                for (unsigned i = 0u; i < kAhead; ++i)
                    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(w[i]) : "l"(wRow + k0 + i * 32u + lane));
#pragma unroll
                for (unsigned i = 0u; i < kAhead; ++i)
                {
                    const unsigned c = k0 + i * 32u + lane;
                    s0 = fmaf(w[i], __ldg(x0 + c), s0);
                    if (live > 1u) s1 = fmaf(w[i], __ldg(x1 + c), s1);
                    if (live > 2u) s2 = fmaf(w[i], __ldg(x2 + c), s2);
                    if (live > 3u) s3 = fmaf(w[i], __ldg(x3 + c), s3);
                }
            }
            for (; k0 < width; k0 += 32u)
            {
                const unsigned c = k0 + lane;
                if (c < width)
                {
                    const float w = wRow[c];
                    s0 = fmaf(w, x0[c], s0);
                    if (live > 1u) s1 = fmaf(w, x1[c], s1);
                    if (live > 2u) s2 = fmaf(w, x2[c], s2);
                    if (live > 3u) s3 = fmaf(w, x3[c], s3);
                }
            }
            const float o0 = cuda_detail::warpSum(s0);
            const float o1 = live > 1u ? cuda_detail::warpSum(s1) : 0.0f;
            const float o2 = live > 2u ? cuda_detail::warpSum(s2) : 0.0f;
            const float o3 = live > 3u ? cuda_detail::warpSum(s3) : 0.0f;
            if (!lane)
            {
                a.output[static_cast<std::size_t>(firstRow) * rank + output] = o0;
                if (live > 1u) a.output[static_cast<std::size_t>(firstRow + 1u) * rank + output] = o1;
                if (live > 2u) a.output[static_cast<std::size_t>(firstRow + 2u) * rank + output] = o2;
                if (live > 3u) a.output[static_cast<std::size_t>(firstRow + 3u) * rank + output] = o3;
            }
        }
    }

    /** @brief Compact Tensor-Core Q8_0 wave (no narrow/scalar bloat -> L1I-fit, ~95 regs, 100% 0-ULP for rows >= 1). */
    template<bool PackInput = true, class Wave>
    __device__ __forceinline__ void publishDraftPostQ8Mma(const Wave &w, post::wave::ResidentDenseK32Bank bank,
        unsigned rows, verifier_rows::Q8PartialScratch &scratch, cooperative_groups::grid_group grid)
    {
        if constexpr (PackInput)
            if (w.packs) post::wave::publishResidentDenseK32(w.input, w.reduction, rows, bank, grid);
        const unsigned q8Passes = (rows + verifier_rows::kQ8MmaRows - 1u) / verifier_rows::kQ8MmaRows;
        unsigned ctaBase = 0u;
#pragma unroll 1
        for (unsigned i = 0u; i < w.count; ++i)
        {
            const auto &p = w.projections[i];
            if (!p.packed.orderedReducer || p.packed.serial.count <= 1) continue;
            const unsigned colTiles = (p.columns + 7u) / 8u;
            const unsigned tasks = colTiles * q8Passes;
            const unsigned lead = ctaBase % gridDim.x;
            const unsigned first = blockIdx.x >= lead ? blockIdx.x - lead : blockIdx.x + gridDim.x - lead;
#pragma unroll 1
            for (unsigned task = first; task < tasks; task += gridDim.x)
            {
                const unsigned col0 = (task / q8Passes) * 8u;
                const unsigned firstRow = (task % q8Passes) * verifier_rows::kQ8MmaRows;
                const unsigned left = rows - firstRow;
                verifier_rows::publishQ8OrderedMma16x8(p.packed, bank.codes, bank.scales, firstRow,
                    left < verifier_rows::kQ8MmaRows ? left : verifier_rows::kQ8MmaRows, col0, scratch);
            }
            ctaBase += tasks;
        }
        const unsigned warpContig = blockIdx.x * verifier_rows::kWarps + (threadIdx.x >> 5u);
        const unsigned warpStride = gridDim.x * verifier_rows::kWarps;
        unsigned warpBase = 0u;
#pragma unroll 1
        for (unsigned i = 0u; i < w.count; ++i)
        {
            const auto &p = w.projections[i];
            if (p.packed.orderedReducer && p.packed.serial.count > 1) continue;
            const unsigned colTiles = (p.columns + 7u) / 8u;
            const unsigned tasks = colTiles * q8Passes;
            const unsigned lead = warpBase % warpStride;
            const unsigned first = warpContig >= lead ? warpContig - lead : warpContig + warpStride - lead;
#pragma unroll 1
            for (unsigned task = first; task < tasks; task += warpStride)
            {
                const unsigned col0 = (task / q8Passes) * 8u;
                const unsigned firstRow = (task % q8Passes) * verifier_rows::kQ8MmaRows;
                const unsigned left = rows - firstRow;
                verifier_rows::publishQ8SinglePartitionMma16x8(p.packed, bank.codes, bank.scales, firstRow,
                    left < verifier_rows::kQ8MmaRows ? left : verifier_rows::kQ8MmaRows, col0);
            }
            warpBase += tasks;
        }
        grid.sync();
    }

    /** @brief Inline zero-ABI coalesced uint4 4-packet-batch 1..4-row MXFP4 Gate/Up + SwiGLU K32 tile (32 cols/CTA). */
    __device__ __forceinline__ void runDraftMXFP4GateUpTile32(
        const DeviceNativeQuantisedMatrixDesc &gateDesc,
        const DeviceNativeQuantisedMatrixDesc &upDesc,
        const std::int8_t *hiddenCodes,
        const float *hiddenScales,
        unsigned reduction,
        unsigned columns,
        unsigned firstCol,
        float operandLimit,
        unsigned r0, unsigned r1, unsigned r2, unsigned r3,
        unsigned g0, unsigned live,
        std::int8_t *swigluCodes,
        float *swigluScales,
        DraftPostFastScratch::GateUp &scratch)
    {
        namespace nqf = ::llaminar2::native_quantised_formats;
        constexpr int parts = CUDAMoEBatchInvariantPolicy::gate_up_k_partitions;
        static_assert(parts == 16);
        if (!native_quantised_desc_shape_ok<nqf::MXFP4.codebook_id>(gateDesc, static_cast<int>(columns), static_cast<int>(reduction)) ||
            !native_quantised_desc_shape_ok<nqf::MXFP4.codebook_id>(upDesc, static_cast<int>(columns), static_cast<int>(reduction)))
            __trap();
        const unsigned packets = reduction / 32u;
        const int width = static_cast<int>((packets + static_cast<unsigned>(parts) - 1u) / static_cast<unsigned>(parts));
        const unsigned warp = threadIdx.x >> 5u;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned col = firstCol + lane;
        const std::size_t rowStrideCodes = static_cast<std::size_t>(reduction);
        const std::size_t rowStrideScales = static_cast<std::size_t>(packets);

        // Fast 1-barrier 4-packet-batch path for live == 1 (70-95% of active draft experts; 2 KB/warp = 32 KB/SM in flight!).
        if (live == 1u)
        {
            const std::size_t r0CodeBase = static_cast<std::size_t>(r0) * rowStrideCodes;
            const std::size_t r0ScaleBase = static_cast<std::size_t>(r0) * rowStrideScales;
            const auto runSingleBranch = [&](const DeviceNativeQuantisedMatrixDesc &desc,
                                             float (&dst)[16][32]) __attribute__((always_inline)) {
                const auto *wScales = static_cast<const std::uint8_t *>(desc.scales);
                const auto *wPay = reinterpret_cast<const uint4 *>(desc.payload);
#pragma unroll 1
                for (unsigned wave = 0u; wave < 2u; ++wave)
                {
                    const unsigned part = wave * 8u + warp;
                    const int firstPkt = static_cast<int>(part) * width;
                    const int lastPkt = min(static_cast<int>(packets), firstPkt + width);
                    float acc = 0.0f;
                    int pkt = firstPkt;
                    if (pkt + 2 <= lastPkt)
                    {
#pragma unroll 1
                        for (; pkt + 2 <= lastPkt; pkt += 2)
                        {
                            const std::size_t e0 = static_cast<std::size_t>(pkt) * static_cast<std::size_t>(columns) + col;
                            const uint4 pk0 = draftLdCsV4(wPay + e0);
                            const uint4 pk1 = draftLdCsV4(wPay + e0 + columns);
                            const std::uint8_t s0 = draftLdCsU8(wScales + e0);
                            const std::uint8_t s1 = draftLdCsU8(wScales + e0 + columns);
                            const auto step = [&](int pIdx, const uint4 &pk, std::uint8_t sb) __attribute__((always_inline)) {
                                std::uint32_t w[8];
                                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(pk.x, w[0], w[4]);
                                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(pk.y, w[1], w[5]);
                                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(pk.z, w[2], w[6]);
                                ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(pk.w, w[3], w[7]);
                                const auto *ap = reinterpret_cast<const int4 *>(hiddenCodes + r0CodeBase + static_cast<std::size_t>(pIdx) * 32u);
                                const int4 lo = __ldg(ap), hi = __ldg(ap + 1);
                                const float sa = __ldg(hiddenScales + r0ScaleBase + static_cast<std::size_t>(pIdx));
                                const float ws = native_quantised_scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(sb));
                                int d = __dp4a(lo.x, static_cast<int>(w[0]), 0);
                                d = __dp4a(lo.y, static_cast<int>(w[1]), d);
                                d = __dp4a(lo.z, static_cast<int>(w[2]), d);
                                d = __dp4a(lo.w, static_cast<int>(w[3]), d);
                                d = __dp4a(hi.x, static_cast<int>(w[4]), d);
                                d = __dp4a(hi.y, static_cast<int>(w[5]), d);
                                d = __dp4a(hi.z, static_cast<int>(w[6]), d);
                                d = __dp4a(hi.w, static_cast<int>(w[7]), d);
                                acc = __fadd_rn(acc, device_native_quantised_contract::singleScaleBlock(d, ws, sa));
                            };
                            step(pkt, pk0, s0);
                            step(pkt + 1, pk1, s1);
                        }
                    }
                    for (; pkt < lastPkt; ++pkt)
                    {
                        const std::size_t elem = static_cast<std::size_t>(pkt) * static_cast<std::size_t>(columns) + col;
                        const uint4 pk = draftLdCsV4(wPay + elem);
                        const float ws = native_quantised_scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(draftLdCsU8(wScales + elem)));
                        std::uint32_t w[8];
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(pk.x, w[0], w[4]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(pk.y, w[1], w[5]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(pk.z, w[2], w[6]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(pk.w, w[3], w[7]);
                        const auto *ap = reinterpret_cast<const int4 *>(hiddenCodes + r0CodeBase + static_cast<std::size_t>(pkt) * 32u);
                        const int4 lo = __ldg(ap), hi = __ldg(ap + 1);
                        const float sa = __ldg(hiddenScales + r0ScaleBase + static_cast<std::size_t>(pkt));
                        int d = __dp4a(lo.x, static_cast<int>(w[0]), 0);
                        d = __dp4a(lo.y, static_cast<int>(w[1]), d);
                        d = __dp4a(lo.z, static_cast<int>(w[2]), d);
                        d = __dp4a(lo.w, static_cast<int>(w[3]), d);
                        d = __dp4a(hi.x, static_cast<int>(w[4]), d);
                        d = __dp4a(hi.y, static_cast<int>(w[5]), d);
                        d = __dp4a(hi.z, static_cast<int>(w[6]), d);
                        d = __dp4a(hi.w, static_cast<int>(w[7]), d);
                        acc = __fadd_rn(acc, device_native_quantised_contract::singleScaleBlock(d, ws, sa));
                    }
                    dst[part][lane] = acc;
                }
            };
            runSingleBranch(gateDesc, scratch.single.gate);
            runSingleBranch(upDesc, scratch.single.up);
            __syncthreads();
            if (warp == 0u)
            {
                float gSum = 0.0f, uSum = 0.0f;
#pragma unroll
                for (int p = 0; p < 16; ++p)
                {
                    gSum = moe_accumulate_rn(gSum, scratch.single.gate[p][lane]);
                    uSum = moe_accumulate_rn(uSum, scratch.single.up[p][lane]);
                }
                const std::size_t outOff = static_cast<std::size_t>(g0) * static_cast<std::size_t>(columns) + firstCol;
                moe::publishExpertDecodeSwiGLUK32(gSum, uSum,
                    swigluCodes + outOff, swigluScales + outOff / 32u, lane, operandLimit);
            }
            __syncthreads();
            return;
        }

        float gSum = 0.0f, uSum = 0.0f;
#pragma unroll 1
        for (int base = 0; base < parts; base += 8)
        {
            const int part = base + static_cast<int>(warp);
            const int firstPkt = part * width;
            const int lastPkt = min(static_cast<int>(packets), firstPkt + width);
            const auto runBranch = [&](const DeviceNativeQuantisedMatrixDesc &desc,
                                       float (&dst)[4][8][32]) __attribute__((always_inline)) {
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                if (part < parts && firstPkt < lastPkt)
                {
                    const auto *wScales = static_cast<const std::uint8_t *>(desc.scales);
                    std::size_t elem = static_cast<std::size_t>(firstPkt) * static_cast<std::size_t>(columns) + col;
                    uint4 pkNext = draftLdCsV4(reinterpret_cast<const uint4 *>(desc.payload) + elem);
                    std::uint8_t sNext = draftLdCsU8(wScales + elem);
#pragma unroll 1
                    for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                    {
                        const uint4 pk = pkNext;
                        const float ws = native_quantised_scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(sNext));
                        const std::size_t nextElem = elem + columns;
                        if (pkt + 1 < lastPkt)
                        {
                            pkNext = draftLdCsV4(reinterpret_cast<const uint4 *>(desc.payload) + nextElem);
                            sNext = draftLdCsU8(wScales + nextElem);
                        }
                        std::uint32_t w[8];
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(pk.x, w[0], w[4]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(pk.y, w[1], w[5]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(pk.z, w[2], w[6]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(pk.w, w[3], w[7]);
                        const auto dotRow = [&](unsigned rowIdx, float &acc) __attribute__((always_inline)) {
                            const auto *p = reinterpret_cast<const int4 *>(
                                hiddenCodes + static_cast<std::size_t>(rowIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u);
                            const int4 lo = __ldg(p), hi = __ldg(p + 1);
                            const float sa = __ldg(hiddenScales + static_cast<std::size_t>(rowIdx) * rowStrideScales + static_cast<std::size_t>(pkt));
                            int d = __dp4a(lo.x, static_cast<int>(w[0]), 0);
                            d = __dp4a(lo.y, static_cast<int>(w[1]), d);
                            d = __dp4a(lo.z, static_cast<int>(w[2]), d);
                            d = __dp4a(lo.w, static_cast<int>(w[3]), d);
                            d = __dp4a(hi.x, static_cast<int>(w[4]), d);
                            d = __dp4a(hi.y, static_cast<int>(w[5]), d);
                            d = __dp4a(hi.z, static_cast<int>(w[6]), d);
                            d = __dp4a(hi.w, static_cast<int>(w[7]), d);
                            acc = __fadd_rn(acc, device_native_quantised_contract::singleScaleBlock(d, ws, sa));
                        };
                        dotRow(r0, p0);
                        dotRow(r1, p1);
                        if (live > 2u) dotRow(r2, p2);
                        if (live > 3u) dotRow(r3, p3);
                        elem = nextElem;
                    }
                }
                dst[0][warp][lane] = p0;
                dst[1][warp][lane] = p1;
                dst[2][warp][lane] = p2;
                dst[3][warp][lane] = p3;
            };
            runBranch(gateDesc, scratch.multi.gate);
            runBranch(upDesc, scratch.multi.up);
            __syncthreads();
            if (warp < live)
            {
                const int count = min(parts - base, 8);
#pragma unroll 1
                for (int p = 0; p < count; ++p)
                {
                    gSum = moe_accumulate_rn(gSum, scratch.multi.gate[warp][p][lane]);
                    uSum = moe_accumulate_rn(uSum, scratch.multi.up[warp][p][lane]);
                }
            }
            __syncthreads();
        }
        if (warp < live)
        {
            const std::size_t gIdx = static_cast<std::size_t>(g0 + warp);
            const std::size_t outOff = gIdx * static_cast<std::size_t>(columns) + firstCol;
            moe::publishExpertDecodeSwiGLUK32(gSum, uSum,
                swigluCodes + outOff, swigluScales + outOff / 32u, lane, operandLimit);
        }
        __syncthreads();
    }

    /** @brief Inline zero-ABI coalesced uint4 4-packet-batch 1..4-row MXFP4 Down tile (32 cols/CTA, 1 barrier/tile). */
    __device__ __forceinline__ void runDraftMXFP4DownTile32(
        const DeviceNativeQuantisedMatrixDesc &downDesc,
        const std::int8_t *swigluCodes,
        const float *swigluScales,
        const float *weights,
        float *output,
        unsigned reduction,
        unsigned columns,
        unsigned firstCol,
        unsigned g0, unsigned live,
        DraftPostFastScratch::Down &scratch)
    {
        namespace nqf = ::llaminar2::native_quantised_formats;
        constexpr int parts = CUDAMoEBatchInvariantPolicy::down_k_partitions;
        static_assert(parts == 16);
        if (!native_quantised_desc_shape_ok<nqf::MXFP4.codebook_id>(downDesc, static_cast<int>(columns), static_cast<int>(reduction)))
            __trap();
        const unsigned packets = reduction / 32u;
        const int width = static_cast<int>((packets + static_cast<unsigned>(parts) - 1u) / static_cast<unsigned>(parts));
        const std::size_t rowStrideCodes = static_cast<std::size_t>(reduction);
        const std::size_t rowStrideScales = static_cast<std::size_t>(packets);
        const unsigned warp = threadIdx.x >> 5u;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned col = firstCol + lane;
        const auto *dScales = static_cast<const std::uint8_t *>(downDesc.scales);
        const auto *dPay = reinterpret_cast<const uint4 *>(downDesc.payload);

        // Fast 4-packet-batch path for live == 1 (all 4 packets issued simultaneously: 2 KB/warp = 32 KB/SM!).
        if (live == 1u)
        {
            const std::size_t g0CodeBase = static_cast<std::size_t>(g0) * rowStrideCodes;
            const std::size_t g0ScaleBase = static_cast<std::size_t>(g0) * rowStrideScales;
#pragma unroll 1
            for (unsigned wave = 0u; wave < 2u; ++wave)
            {
                const unsigned part = wave * 8u + warp;
                const int firstPkt = static_cast<int>(part) * width;
                const int lastPkt = min(static_cast<int>(packets), firstPkt + width);
                float p0 = 0.0f;
                int pkt = firstPkt;
                if (pkt + 2 <= lastPkt)
                {
#pragma unroll 1
                    for (; pkt + 2 <= lastPkt; pkt += 2)
                    {
                        const std::size_t e0 = static_cast<std::size_t>(pkt) * static_cast<std::size_t>(columns) + col;
                        const uint4 dp0 = draftLdCsV4(dPay + e0);
                        const uint4 dp1 = draftLdCsV4(dPay + e0 + columns);
                        const std::uint8_t s0 = draftLdCsU8(dScales + e0);
                        const std::uint8_t s1 = draftLdCsU8(dScales + e0 + columns);
                        const auto step = [&](int pIdx, const uint4 &dp, std::uint8_t sb) __attribute__((always_inline)) {
                            std::uint32_t dw[8];
                            ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(dp.x, dw[0], dw[4]);
                            ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(dp.y, dw[1], dw[5]);
                            ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(dp.z, dw[2], dw[6]);
                            ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(dp.w, dw[3], dw[7]);
                            const auto *ap = reinterpret_cast<const int4 *>(swigluCodes + g0CodeBase + static_cast<std::size_t>(pIdx) * 32u);
                            const int4 lo = __ldg(ap), hi = __ldg(ap + 1);
                            const float sa = __ldg(swigluScales + g0ScaleBase + static_cast<std::size_t>(pIdx));
                            const float dws = native_quantised_scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(sb));
                            int d = __dp4a(lo.x, static_cast<int>(dw[0]), 0);
                            d = __dp4a(lo.y, static_cast<int>(dw[1]), d);
                            d = __dp4a(lo.z, static_cast<int>(dw[2]), d);
                            d = __dp4a(lo.w, static_cast<int>(dw[3]), d);
                            d = __dp4a(hi.x, static_cast<int>(dw[4]), d);
                            d = __dp4a(hi.y, static_cast<int>(dw[5]), d);
                            d = __dp4a(hi.z, static_cast<int>(dw[6]), d);
                            d = __dp4a(hi.w, static_cast<int>(dw[7]), d);
                            p0 = __fadd_rn(p0, device_native_quantised_contract::singleScaleBlock(d, dws, sa));
                        };
                        step(pkt, dp0, s0);
                        step(pkt + 1, dp1, s1);
                    }
                }
                for (; pkt < lastPkt; ++pkt)
                {
                    const std::size_t elem = static_cast<std::size_t>(pkt) * static_cast<std::size_t>(columns) + col;
                    const uint4 dp = draftLdCsV4(dPay + elem);
                    const float dws = native_quantised_scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(draftLdCsU8(dScales + elem)));
                    std::uint32_t dw[8];
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(dp.x, dw[0], dw[4]);
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(dp.y, dw[1], dw[5]);
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(dp.z, dw[2], dw[6]);
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(dp.w, dw[3], dw[7]);
                    const auto *ap = reinterpret_cast<const int4 *>(swigluCodes + g0CodeBase + static_cast<std::size_t>(pkt) * 32u);
                    const int4 lo = __ldg(ap), hi = __ldg(ap + 1);
                    const float sa = __ldg(swigluScales + g0ScaleBase + static_cast<std::size_t>(pkt));
                    int d = __dp4a(lo.x, static_cast<int>(dw[0]), 0);
                    d = __dp4a(lo.y, static_cast<int>(dw[1]), d);
                    d = __dp4a(lo.z, static_cast<int>(dw[2]), d);
                    d = __dp4a(lo.w, static_cast<int>(dw[3]), d);
                    d = __dp4a(hi.x, static_cast<int>(dw[4]), d);
                    d = __dp4a(hi.y, static_cast<int>(dw[5]), d);
                    d = __dp4a(hi.z, static_cast<int>(dw[6]), d);
                    d = __dp4a(hi.w, static_cast<int>(dw[7]), d);
                    p0 = __fadd_rn(p0, device_native_quantised_contract::singleScaleBlock(d, dws, sa));
                }
                scratch.vals4x32[0][part][lane] = p0;
            }
            __syncthreads();
            if (warp == 0u)
            {
                float val = 0.0f;
#pragma unroll
                for (int p = 0; p < 16; ++p)
                    val = moe_accumulate_rn(val, scratch.vals4x32[0][p][lane]);
                output[static_cast<std::size_t>(g0) * static_cast<std::size_t>(columns) + col] =
                    moe_weight_route_rn(weights[g0], val);
            }
            __syncthreads();
            return;
        }

#pragma unroll 1
        for (unsigned wave = 0u; wave < 2u; ++wave)
        {
            const unsigned part = wave * 8u + warp;
            const int firstPkt = static_cast<int>(part) * width;
            const int lastPkt = min(static_cast<int>(packets), firstPkt + width);
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            if (firstPkt < lastPkt)
            {
                std::size_t elem = static_cast<std::size_t>(firstPkt) * static_cast<std::size_t>(columns) + col;
                uint4 dpNext = draftLdCsV4(dPay + elem);
                std::uint8_t dsNext = draftLdCsU8(dScales + elem);
#pragma unroll 1
                for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                {
                    const uint4 dp = dpNext;
                    const float dws = native_quantised_scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(dsNext));
                    const std::size_t nextElem = elem + columns;
                    if (pkt + 1 < lastPkt)
                    {
                        dpNext = draftLdCsV4(dPay + nextElem);
                        dsNext = draftLdCsU8(dScales + nextElem);
                    }
                    std::uint32_t dw[8];
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(dp.x, dw[0], dw[4]);
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(dp.y, dw[1], dw[5]);
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(dp.z, dw[2], dw[6]);
                    ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(dp.w, dw[3], dw[7]);
                    const auto accD = [&](unsigned gIdx, float &acc) __attribute__((always_inline)) {
                        const auto *p = reinterpret_cast<const int4 *>(
                            swigluCodes + static_cast<std::size_t>(gIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u);
                        const int4 lo = __ldg(p), hi = __ldg(p + 1);
                        const float sa = __ldg(swigluScales + static_cast<std::size_t>(gIdx) * rowStrideScales + static_cast<std::size_t>(pkt));
                        int d = __dp4a(lo.x, static_cast<int>(dw[0]), 0);
                        d = __dp4a(lo.y, static_cast<int>(dw[1]), d);
                        d = __dp4a(lo.z, static_cast<int>(dw[2]), d);
                        d = __dp4a(lo.w, static_cast<int>(dw[3]), d);
                        d = __dp4a(hi.x, static_cast<int>(dw[4]), d);
                        d = __dp4a(hi.y, static_cast<int>(dw[5]), d);
                        d = __dp4a(hi.z, static_cast<int>(dw[6]), d);
                        d = __dp4a(hi.w, static_cast<int>(dw[7]), d);
                        acc = __fadd_rn(acc, device_native_quantised_contract::singleScaleBlock(d, dws, sa));
                    };
                    accD(g0, p0);
                    accD(g0 + 1u, p1);
                    if (live > 2u) accD(g0 + 2u, p2);
                    if (live > 3u) accD(g0 + 3u, p3);
                    elem = nextElem;
                }
            }
            scratch.vals4x32[0][part][lane] = p0;
            scratch.vals4x32[1][part][lane] = p1;
            scratch.vals4x32[2][part][lane] = p2;
            scratch.vals4x32[3][part][lane] = p3;
        }
        __syncthreads();
        if (warp < live)
        {
            float val = 0.0f;
#pragma unroll
            for (int p = 0; p < 16; ++p)
                val = moe_accumulate_rn(val, scratch.vals4x32[warp][p][lane]);
            const std::size_t gIdx = static_cast<std::size_t>(g0 + warp);
            output[gIdx * static_cast<std::size_t>(columns) + col] = moe_weight_route_rn(weights[gIdx], val);
        }
        __syncthreads();
    }

    /** @brief Peak useful CTA count for slim-SMEM Q8_0 + MXFP4 draft post, bounded by compiled residency. */
    __device__ __host__ unsigned draftPostFastGrid(const NativeDraftPost &a, unsigned resident)
    {
        const auto &lo = a.attention.projection.lowRank;
        const unsigned loWork = (static_cast<unsigned>(lo.groups) * static_cast<unsigned>(lo.rank) / cuda_detail::kWarps) *
            ((a.rows + 7u) / 8u);
        const unsigned woBWork = verifier_rows::q8OrFloatWork(a.attention.projection.output, a.rows);
        const unsigned mixWork = cuda_detail::mixerWarpBlocks(a.mix, a.rows);
        const unsigned routerWork = post::tiles::residentBK64Tiles(a.rows, 4u) *
            post::tiles::residentBK64Tiles(static_cast<unsigned>(a.plan.experts), 2u);
        const unsigned shGU = verifier_rows::q8OrFloatWork(a.shared.gateUp, a.rows);
        const unsigned shDn = verifier_rows::q8OrFloatWork(a.shared.down, a.rows);
        const unsigned width = a.routed.down.columns > a.routed.gateUp.columns
            ? static_cast<unsigned>(a.routed.down.columns) : static_cast<unsigned>(a.routed.gateUp.columns);
        const unsigned routedWork = a.rows * static_cast<unsigned>(a.plan.topK) * (width / 32u);
        unsigned work = loWork > woBWork ? loWork : woBWork;
        if (mixWork > work) work = mixWork;
        if (routerWork > work) work = routerWork;
        if (shGU > work) work = shGU;
        if (shDn > work) work = shDn;
        if (routedWork > work) work = routedWork;
        return work < resident ? work : resident;
    }

    /**
     * @brief Slim-SMEM (10.1 KB, 2 CTAs/SM = 264 CTAs on H100) zero-ABI Q8_0 + MXFP4 DSpark draft post megakernel.
     * @details 100% 0-ULP bit-exact with nativeDraftPostKernel; publishes every observable draft activation bank.
     */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    __global__ __launch_bounds__(cuda_detail::kThreads, 2) void draftPostFastMXFP4Kernel(
#else
    __global__ __launch_bounds__(cuda_detail::kThreads) void draftPostFastMXFP4Kernel(
#endif
        const __grid_constant__ NativeDraftPost a, unsigned resident)
    {
        __shared__ DraftPostFastScratch scratch;
        if (gridDim.x != draftPostFastGrid(a, resident)) __trap();
        const auto grid = cooperative_groups::this_grid();

        // 1) Attention output wo_a (SMEM-staged float4 Q8_0) + wo_b (Tensor-Core m16n8k32 Q8_0) + HC write.
        publishDraftLowRankQ8Fast(a.attention.projection.lowRank, a.rows, scratch.lowRank, grid);
        publishDraftPostQ8Mma<true>(a.attention.projection.output, a.attention.projection.bank,
            a.rows, scratch.q8, grid);
        post::publishResidentAttentionHC(a.attention.trunk, a.rows, grid);

        // 2) FFN HC mixer + parallel cell-Sinkhorn HC read + 4x2 BF16 router + scored top-k selection.
        publishDraftPostMixerWarps4(a.mix, a.rows);
        grid.sync();
        for (unsigned row = blockIdx.x; row < a.rows; row += gridDim.x)
        {
            cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                cuda_detail::HCReadSchedule::DecodeIngress>(a.read, static_cast<int>(row), scratch.ffnRead);
            __syncthreads();
        }
        grid.sync();
        {
            const unsigned experts = static_cast<unsigned>(a.plan.experts);
            const unsigned hidden = static_cast<unsigned>(a.read.hidden);
            const unsigned routerCols = post::tiles::residentBK64Tiles(experts, 2u);
            const unsigned routerWork = post::tiles::residentBK64Tiles(a.rows, 4u) * routerCols;
            for (unsigned task = blockIdx.x; task < routerWork; task += gridDim.x)
            {
                const unsigned row = (task / routerCols) * 4u;
                const unsigned exp = (task % routerCols) * 2u;
                prefill_router::publish<4u, 2u>(
                    a.read.output + static_cast<std::size_t>(row) * hidden,
                    a.routerBf16 + static_cast<std::size_t>(exp) * hidden,
                    a.routes.logits + static_cast<std::size_t>(row) * experts + exp,
                    hidden, experts, min(a.rows - row, 4u), min(experts - exp, 2u), scratch.router);
            }
            grid.sync();
        }
        post::publishScoredPostAttentionRoutes(a.routes, a.rows, scratch.routing, grid);

        // 3) Fast static expert grouping + compact 4-row pass list, fused with hidden K32 quantization.
        {
            const unsigned experts = static_cast<unsigned>(a.plan.experts);
            const unsigned hidden = static_cast<unsigned>(a.read.hidden);
            const unsigned topK = static_cast<unsigned>(a.plan.topK);
            const unsigned slots = a.rows * topK;
            const unsigned stride = gridDim.x * cuda_detail::kThreads;
            const unsigned lane = threadIdx.x & 31u;
            const unsigned warpFirst = blockIdx.x * cuda_detail::kThreads + threadIdx.x - lane;
            for (unsigned base = warpFirst; base < experts; base += stride)
                if (const unsigned e = base + lane; e < experts) a.plan.counts[e] = 0;
            __syncwarp();
            grid.sync();
            for (unsigned base = warpFirst; base < slots; base += stride)
                if (const unsigned route = base + lane; route < slots)
                {
                    const float code = a.plan.ids[route];
                    if (!(code >= 0.f && code < static_cast<float>(experts))) __trap();
                    const int exp = static_cast<int>(code);
                    if (static_cast<float>(exp) != code) __trap();
                    atomicAdd(a.plan.counts + exp, 1);
                }
            __syncwarp();
            grid.sync();
            if (blockIdx.x == 0u)
            {
                int offsetRunning = 0;
                std::uint32_t passRunning = 0u;
#pragma unroll 1
                for (unsigned base = 0u; base < experts; base += cuda_detail::kThreads)
                {
                    const unsigned e = base + threadIdx.x;
                    const int c = e < experts ? a.plan.counts[e] : 0;
                    if (c < 0) __trap();
                    const auto offScanned = llaminar2::device_integer_scan::exclusive(c, scratch.grouping);
                    if (e < experts) a.plan.offsets[e] = offsetRunning + offScanned.exclusive;
                    offsetRunning += offScanned.total;
                    const int passes = c > 0 ? (c + 3) / 4 : 0;
                    const auto passScanned = llaminar2::device_integer_scan::exclusive(passes, scratch.grouping);
                    if (e < experts && passes > 0)
                    {
                        const std::uint32_t maxPasses = a.routed.live.capacity;
                        for (int p = 0; p < passes; ++p)
                        {
                            const std::uint32_t idx = passRunning + static_cast<std::uint32_t>(passScanned.exclusive + p);
                            if (idx >= maxPasses) __trap();
                            a.routed.live.tiles[idx] = (static_cast<std::uint32_t>(e) << 16u) | static_cast<std::uint32_t>(p);
                        }
                    }
                    passRunning += static_cast<std::uint32_t>(passScanned.total);
                }
                if (offsetRunning != static_cast<int>(slots)) __trap();
                if (threadIdx.x == 0u) *a.routed.live.extent = passRunning;
            }
            post::packResidentExpertHidden(a.read.output, a.hiddenCodes, a.hiddenScales, a.rows,
                hidden, a.plan.originalToGrouped, topK, true);
            grid.sync();
            for (unsigned e = blockIdx.x; e < experts; e += gridDim.x)
            {
                if (!a.plan.counts[e]) continue;
                moe::scatterStableExpertRoutePlanes<cuda_detail::kThreads, false, 1>(
                    a.plan, a.plan.originalToGrouped, static_cast<int>(slots), static_cast<int>(slots),
                    static_cast<int>(e), a.plan.offsets[e], scratch.grouping, [](int, int) { __trap(); });
                __syncthreads();
            }
            grid.sync();
        }

        // 4) Routed MXFP4 Gate/Up + Down (coalesced 512 B/warp uint4, 1-packet-ahead, 4-row weight reuse).
        {
            const unsigned numPasses = *a.routed.live.extent;
            const unsigned topK = static_cast<unsigned>(a.plan.topK);
            const auto &gate = a.routed.gateUp;
            const unsigned gateStripes = static_cast<unsigned>(gate.columns) / 32u;
            const std::size_t gateJobs = static_cast<std::size_t>(numPasses) * gateStripes;
#pragma unroll 1
            for (std::size_t job = blockIdx.x; job < gateJobs; job += gridDim.x)
            {
                const unsigned passIdx = static_cast<unsigned>(job / gateStripes);
                const unsigned firstCol = static_cast<unsigned>(job % gateStripes) * 32u;
                const std::uint32_t entry = a.routed.live.tiles[passIdx];
                const int exp = static_cast<int>(entry >> 16u);
                const unsigned localPass = entry & 0xffffu;
                const unsigned g0 = static_cast<unsigned>(a.plan.offsets[exp]) + localPass * 4u;
                const unsigned rem = static_cast<unsigned>(a.plan.counts[exp]) - localPass * 4u;
                const unsigned live = rem < 4u ? rem : 4u;
                const unsigned r0 = static_cast<unsigned>(a.plan.groupedSlots[g0]) / topK;
                const unsigned r1 = live > 1u ? static_cast<unsigned>(a.plan.groupedSlots[g0 + 1u]) / topK : r0;
                const unsigned r2 = live > 2u ? static_cast<unsigned>(a.plan.groupedSlots[g0 + 2u]) / topK : r0;
                const unsigned r3 = live > 3u ? static_cast<unsigned>(a.plan.groupedSlots[g0 + 3u]) / topK : r0;
                runDraftMXFP4GateUpTile32(gate.gate[exp], gate.up[exp], gate.hiddenCodes, gate.hiddenScales,
                    static_cast<unsigned>(gate.reduction), static_cast<unsigned>(gate.columns), firstCol,
                    gate.operandLimit, r0, r1, r2, r3, g0, live, gate.swigluCodes, gate.swigluScales, scratch.gateUp);
            }
            grid.sync();
        }
        {
            const unsigned numPasses = *a.routed.live.extent;
            const auto &down = a.routed.down;
            const unsigned downStripes = static_cast<unsigned>(down.columns) / 32u;
            const std::size_t downJobs = static_cast<std::size_t>(numPasses) * downStripes;
#pragma unroll 1
            for (std::size_t job = blockIdx.x; job < downJobs; job += gridDim.x)
            {
                const unsigned passIdx = static_cast<unsigned>(job / downStripes);
                const unsigned firstCol = static_cast<unsigned>(job % downStripes) * 32u;
                const std::uint32_t entry = a.routed.live.tiles[passIdx];
                const int exp = static_cast<int>(entry >> 16u);
                const unsigned localPass = entry & 0xffffu;
                const unsigned g0 = static_cast<unsigned>(a.plan.offsets[exp]) + localPass * 4u;
                const unsigned rem = static_cast<unsigned>(a.plan.counts[exp]) - localPass * 4u;
                const unsigned live = rem < 4u ? rem : 4u;
                runDraftMXFP4DownTile32(down.down[exp], down.swigluCodes, down.swigluScales, down.weights,
                    down.output, static_cast<unsigned>(down.reduction), static_cast<unsigned>(down.columns),
                    firstCol, g0, live, scratch.down);
            }
            grid.sync();
        }

        // 5) Shared Q8_0 Gate/Up (Tensor-Core m16n8k32) + exact SwiGLU K32 pack + Shared Q8_0 Down (Tensor-Core m16n8k32).
        publishDraftPostQ8Mma<true>(a.shared.gateUp, a.shared.bank, a.rows, scratch.q8, grid);
        {
            auto *const gate = a.shared.gateUp.projections[0].output;
            auto *const up = a.shared.gateUp.projections[1].output;
            const unsigned first = blockIdx.x * cuda_detail::kThreads + threadIdx.x;
            const unsigned stride = gridDim.x * cuda_detail::kThreads;
            const unsigned lane = threadIdx.x & 31u;
            const std::size_t cells = static_cast<std::size_t>(a.rows) * a.shared.down.reduction;
            for (std::size_t k = first >> 5u; k < cells / 32u; k += stride >> 5u)
            {
                const std::size_t i = k * 32u + lane;
                float g = gate[i], u = up[i];
                if (a.shared.operandLimit > 0.0f)
                {
                    device_swiglu_contract::clampOperands(g, u, a.shared.operandLimit);
                    gate[i] = g;
                    up[i] = u;
                }
                const float sw = (g / (1.0f + expf(-g))) * u;
                post::wave::dense::quantizeDenseK32Warp(sw, a.shared.bank.codes + i - lane, a.shared.bank.scales + k, lane);
            }
            grid.sync();
        }
        publishDraftPostQ8Mma<false>(a.shared.down, a.shared.bank, a.rows, scratch.q8, grid);

        // 6) Ordered compact local FFN fold & terminal HC write.
        post::commitCompactLocalFFN<false>(a.commit, a.plan.originalToGrouped, a.routed.down.output, a.rows, grid);
    }

    /** @brief Original draft post layer, including the two authored grouped arithmetic families. */
    template<bool Imma, post::tiles::ResidentBK64TileDomain Domain>
    __global__ __launch_bounds__(cuda_detail::kThreads) void nativeDraftPostKernel(
        const __grid_constant__ NativeDraftPost a, unsigned resident)
    {
        __shared__ DraftPostScratch scratch;
        if (gridDim.x != draftPostGrid<Imma>(a, resident)) __trap();
        const auto grid = cooperative_groups::this_grid();
        post::publishPrefillAttentionOutput<Domain>(a.attention, a.rows, scratch.layer.prefix.attention, grid);
        cuda_detail::publishMixerWarps(a.mix, a.rows);
        grid.sync();
        for (auto row = blockIdx.x; row < a.rows; row += gridDim.x)
        {
            cuda_detail::executeHCReadRow(a.read, static_cast<int>(row), scratch.layer.prefix.ffnRead);
            __syncthreads();
        }
        grid.sync();
        if (a.routerFp32)
            publishDraftFP32Router(a, scratch.fp32Router, grid);
        else
        {
            const auto experts = static_cast<unsigned>(a.plan.experts);
            const auto width = static_cast<unsigned>(a.read.hidden);
            const auto work = bf16DraftRouterTiles(a.rows, experts);
            for (auto cell = blockIdx.x; cell < work; cell += gridDim.x)
            {
                const auto row = (cell / experts) * post::routing::kBF16RouterRowTile, expert = cell % experts;
                const auto live = min(a.rows - row, post::routing::kBF16RouterRowTile);
                post::routing::publishOriginalBF16RouterLogitTile(a.read.output + std::size_t(row) * width,
                    a.routerBf16 + std::size_t(expert) * width,
                    a.routes.logits + std::size_t(row) * experts + expert, static_cast<int>(width), experts, live,
                    scratch.bf16Router);
                __syncthreads();
            }
            grid.sync();
        }
        post::publishScoredPostAttentionRoutes(a.routes, a.rows, scratch.layer.prefix.routing, grid);
        moe::publishStaticExpertGroups<cuda_detail::kThreads>(a.plan, a.rows, scratch.grouping, grid);
        post::packResidentExpertHidden(a.read.output, a.hiddenCodes, a.hiddenScales, a.rows,
            static_cast<unsigned>(a.read.hidden), a.plan.originalToGrouped, a.plan.topK, true);
        grid.sync();
        if constexpr (Imma)
            post::publishNativeGroupedPostExperts(a.routed, scratch.layer.experts, grid);
        else
            post::publishOrderedLocalRouted(a.routed, {a.plan.ids, a.plan.groupedSlots, a.plan.originalToGrouped,
                a.plan.experts, a.plan.topK}, a.rows, scratch.ordered, grid);
        post::publishDenseSharedPrefill<Domain>(a.shared, a.rows, scratch.layer.shared, grid);
        if (a.routedSum.endpoints)
        {
            namespace inlined = ::llaminar2::cuda::inline_rank_sum;
            const auto width = static_cast<std::size_t>(a.commit.trunk.hidden);
            const auto routeCapacity = static_cast<std::size_t>(a.rows) * a.commit.topK;
            const auto total = a.rows * width;
            const auto stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
            const auto tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            for (auto i = tid; i < total; i += stride)
            {
                const auto row = i / width, column = i % width;
                const auto *const route = a.plan.originalToGrouped + row * a.commit.topK;
                float routed = 0.0f;
                for (int k = 0; k < a.commit.topK; ++k)
                {
                    const int slot = route[k];
                    if (slot < -1 || (slot >= 0 && static_cast<std::size_t>(slot) >= routeCapacity)) __trap();
                    routed = device_fp32_contract::add(routed,
                        slot < 0 ? 0.0f : a.routed.down.output[static_cast<std::size_t>(slot) * width + column]);
                }
                a.commit.routed[i] = routed;
            }
            grid.sync();
            const auto channelOf = [&](std::size_t row) {
                auto ch = a.routedSum;
                ch.endpoints += row * static_cast<std::size_t>(ch.layout.participants);
                ch.channels = 1;
                return ch;
            };
            for (auto i = tid; i < total; i += stride)
            {
                const auto row = i / width;
                const auto column = static_cast<unsigned>(i % width);
                const auto ch = channelOf(row);
                inlined::send(ch, column, a.commit.routed[i], inlined::epochOf(ch, column));
            }
            grid.sync();
            for (auto i = tid; i < total; i += stride)
            {
                const auto row = i / width;
                const auto column = static_cast<unsigned>(i % width);
                const auto ch = channelOf(row);
                const float summed = inlined::receive(ch, column, a.commit.routed[i], inlined::epochOf(ch, column));
                post::commitFoldedFFNColumn<false>(a.commit, row, column, i, summed);
            }
            grid.sync();
            if (!blockIdx.x)
                for (unsigned row = 0; row < a.rows; ++row)
                    inlined::retire(channelOf(row), static_cast<unsigned>(width));
        }
        else
            post::commitCompactLocalFFN<false>(a.commit, a.plan.originalToGrouped, a.routed.down.output, a.rows, grid);
    }
}

/** @brief Fully validated original launch image and loaded exact residency bound. */
struct PackedDraftPostAttentionProgram::Impl
{
    NativeDraftPost args;
    NativeCooperativeKernelAdmission native;
    unsigned blocks;
};

PackedDraftPostAttentionProgram PackedDraftPostAttentionProgram::prepare(DeviceId device,
    const PackedDraftPostAttentionBinding &b, std::uint64_t workspaceGeneration)
{
    const int rows = b.rows, width = b.ffnRead.hidden, experts = b.router.experts, topK = b.router.topK;
    const auto fixed = [&](RowExtent e) { return e.rows == rows && !e.liveRows; };
    // A block drafter runs all its rows at once; learned NextN runs one row per proposal.
    if (!device.is_cuda() || rows <= 0 || width <= 0 || width % 32 || b.ffnRead.hc <= 0 || b.ffnRead.hc > 4 ||
        width > std::numeric_limits<int>::max() / b.ffnRead.hc || experts <= 0 || experts > 1024 || topK <= 0 ||
        topK > experts || topK > 16 || rows > std::numeric_limits<int>::max() / experts ||
        rows > static_cast<int>(moe_grouped_directory::kMaximumRows) / topK || !b.router.selectionBias ||
        !std::isfinite(b.router.routeScale) || b.router.routeScale <= 0.f ||
        !fixed(b.ffnRead.extent) || !fixed(b.terminal.extent) || b.ffnRead.head || !b.ffnRead.trunk || !b.ffnRead.output ||
        !b.ffnRead.post || !b.ffnRead.comb || !b.ffnRead.mixes || !b.ffnRead.scale || !b.ffnRead.base || !b.ffnRead.gain || b.ffnMix.output != b.ffnRead.mixes ||
        !fixed(b.ffnMix.extent) || b.ffnMix.groups != 1 || b.ffnMix.format != WeightFormat::FP32 ||
        !b.ffnMix.weight || b.ffnMix.input != b.ffnRead.trunk || b.ffnMix.groupWidth != b.ffnRead.hc * width ||
        b.ffnMix.rank != (2 + b.ffnRead.hc) * b.ffnRead.hc || b.ffnRead.trunk != b.attention.trunk.output ||
        b.terminal.trunk != b.ffnRead.trunk || !b.terminal.output || b.terminal.block != b.combined.data() ||
        b.terminal.hc != b.ffnRead.hc || b.terminal.hidden != width ||
        b.terminal.post != b.ffnRead.post || b.terminal.comb != b.ffnRead.comb)
        throw std::invalid_argument("DeepSeek-V4 resident draft post needs the complete exact original local layer cut");
    const auto s = rows * topK;
    const auto hidden = static_cast<std::size_t>(rows) * width;
    requirePostSpan(b.router.logits, static_cast<std::size_t>(rows) * experts, "static router logits");
    requirePostSpan(b.router.ids, s, "static router IDs");
    requirePostSpan(b.router.weights, s, "static router weights");
    requirePostSpan(b.routed.gate, experts, "static gate descriptor");
    requirePostSpan(b.routed.up, experts, "static up descriptor");
    requirePostSpan(b.routed.down, experts, "static down descriptor");
    requirePostSpan(b.routed.expertCounts, experts, "static expert counts");
    requirePostSpan(b.routed.expertOffsets, experts, "static expert offsets");
    requirePostSpan(b.routed.groupedRoutes, s, "static original route slots");
    requirePostSpan(b.routed.originalToGrouped, s, "static inverse routes");
    requirePostSpan(b.routed.groupedWeights, s, "static grouped weights");
    requirePostSpan(b.routed.routed, hidden, "static routed result");
    requirePostSpan(b.combined, hidden, "original combined result");
    requirePostSpan(b.expertHiddenCodes, hidden, "static expert hidden codes");
    requirePostSpan(b.expertHiddenScales, hidden / 32u, "static expert hidden scales");
    if (b.routed.projection.intermediate <= 0 || b.routed.projection.intermediate % 32 ||
        b.routed.projection.gateUpParts != MoEProjectionNumericalContract::ordered_k_partitions ||
        b.routed.projection.downParts != MoEProjectionNumericalContract::ordered_k_partitions ||
        reinterpret_cast<std::uintptr_t>(b.expertHiddenCodes.data()) % 16u)
        throw std::invalid_argument("DeepSeek-V4 resident draft lost its original ordered projection or aligned K32 storage");

    const auto routerElements = static_cast<std::size_t>(width) * experts;
    const float *routerFp32 = nullptr;
    const __nv_bfloat16 *routerBf16 = nullptr;
    if (const auto *fp32 = std::get_if<std::span<const float>>(&b.router.gate))
    {
        requirePostSpan(*fp32, routerElements, "static FP32 router gate");
        routerFp32 = fp32->data();
    }
    else
    {
        const auto table = std::get<std::span<const std::uint16_t>>(b.router.gate);
        requirePostSpan(table, routerElements, "static BF16 router gate");
        routerBf16 = reinterpret_cast<const __nv_bfloat16 *>(table.data());
    }
    const auto attention = post::preparePrefillOutputTiles(device, DeviceRowRange::fullyActive(rows), b.attention);
    const post::ScoredPostAttentionRoutes routes{{experts, topK, b.router.selectionBias, nullptr, 0, nullptr, nullptr, 0, 0},
        b.router.routeScale, b.router.logits.data(), b.router.ids.data(), b.router.weights.data()};
    const bool imma = CUDAMoEBatchInvariantPolicy::groupedProjectionEngine(rows) ==
        CUDAMoEBatchInvariantPolicy::GroupedProjectionEngine::TensorCoreImmaPrefill;
    const auto routed = bindPackedExperts(b.routed.projection, b.routed.expertCounts.data(), b.routed.expertOffsets.data(),
        MoEGroupedSourceRows::routeIndices(b.routed.groupedRoutes.data(), rows, topK), b.routed.gate.data(), b.routed.up.data(),
        b.routed.down.data(), b.routed.groupedWeights.data(), b.expertHiddenCodes.data(), b.expertHiddenScales.data(),
        s, experts, width);
    const auto shared = bindDenseSharedPrefill(device, b.shared, rows, width, b.ffnRead.output,
        b.combined.data(), b.routed.routed.data(), false); // the fixed draft keeps the original FP32 chain
    if (b.routedSum.endpoints && (b.routedSum.layout.participants != 2 || b.routedSum.channels < static_cast<unsigned>(rows)))
        throw std::invalid_argument("DeepSeek-V4 resident draft post peer sum requires 2 participants and one channel per row");
    const NativeDraftPost args{attention, b.ffnMix, b.ffnRead, routes, routerBf16, routerFp32,
        {b.router.ids.data(), b.router.weights.data(), b.routed.expertCounts.data(), b.routed.expertOffsets.data(),
            b.routed.originalToGrouped.data(), b.routed.groupedRoutes.data(), b.routed.groupedWeights.data(), experts, topK},
        routed, shared, {nullptr, topK, b.routed.routed.data(), b.shared.down.output, b.combined.data(), b.terminal},
        b.routedSum, b.expertHiddenCodes.data(), b.expertHiddenScales.data(), static_cast<unsigned>(rows)};
    using Domain = post::tiles::ResidentBK64TileDomain;
    const bool onlyQ8 = post::wave::waveUsesOnlyQ8PackedTiles(attention.projection.output) &&
        post::wave::waveUsesOnlyQ8PackedTiles(shared.gateUp) && post::wave::waveUsesOnlyQ8PackedTiles(shared.down);
    const auto entry = [&]<bool Imma>() -> const void * {
        return onlyQ8 ? reinterpret_cast<const void *>(nativeDraftPostKernel<Imma, Domain::Q8Only>)
                      : reinterpret_cast<const void *>(nativeDraftPostKernel<Imma, Domain::AllCodebooks>);
    };
    const auto &lo = attention.projection.lowRank;
    const std::size_t maxPassesNeeded = std::min<std::size_t>(static_cast<std::size_t>(s),
        static_cast<std::size_t>(experts) + (static_cast<std::size_t>(s) + 3u) / 4u);
    const bool fastMXFP4 = b.uniformRoutedMXFP4 && !b.routedSum.endpoints && !routerFp32 &&
        lo.format == WeightFormat::Q8_0 && lo.groupWidth > 0 && (lo.groupWidth % 256) == 0 &&
        lo.rank > 0 && (lo.rank % static_cast<int>(cuda_detail::kWarps)) == 0 &&
        (reinterpret_cast<std::uintptr_t>(lo.weight) % 16u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(lo.input) % 16u) == 0u &&
        verifier_rows::admitsQ8Only(attention.projection.output) &&
        verifier_rows::admitsQ8Only(shared.gateUp) &&
        verifier_rows::admitsQ8Only(shared.down) &&
        shared.down.packs &&
        routed.gateUp.parts == CUDAMoEBatchInvariantPolicy::gate_up_k_partitions &&
        routed.down.parts == CUDAMoEBatchInvariantPolicy::down_k_partitions &&
        routed.gateUp.columns % 32 == 0 && routed.down.columns % 32 == 0 &&
        routed.live.capacity >= maxPassesNeeded;
    const auto *const function = fastMXFP4
        ? reinterpret_cast<const void *>(draftPostFastMXFP4Kernel)
        : (imma ? entry.template operator()<true>() : entry.template operator()<false>());
    const auto native = DraftBoundary::prepare(device, function, cuda_detail::kThreads, 0u, workspaceGeneration);
    const auto blocks = fastMXFP4
        ? draftPostFastGrid(args, native.maximumGrid())
        : (imma ? draftPostGrid<true>(args, native.maximumGrid()) : draftPostGrid<false>(args, native.maximumGrid()));
    return PackedDraftPostAttentionProgram(std::make_shared<const Impl>(Impl{args, native, blocks}));
}

void PackedDraftPostAttentionProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    if (!impl_) throw std::logic_error("DeepSeek-V4 draft post requires cold native admission");
    auto args = impl_->args;
    auto resident = impl_->native.maximumGrid();
    void *params[]{&args, &resident};
    DraftBoundary::launch(impl_->native, params, impl_->blocks, stream, workspaceGeneration);
}

std::uint64_t PackedDraftPostAttentionProgram::captureIdentity() const noexcept
{
    auto h = reinterpret_cast<std::uintptr_t>(impl_->native.function());
    const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    mix(impl_->blocks);
    mix(impl_->native.maximumGrid());
    mix(impl_->native.threads());
    mix(impl_->native.generation());
    return h;
}
} // namespace llaminar2::deepseek4::cuda
