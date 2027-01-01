/**
 * @file CUDADeepSeekV4ServingPostAttention.cu
 * @brief Sole slim-SMEM multi-row exact post-attention megakernel for single-GPU serving & verification.
 *
 * Preserves 100% 0-ULP bitwise equivalence with M=1 serial decode across every phase:
 *  - Reduced attention HC write, inline F32/BF16/Q8_0 HC mixer, full-CTA parallel cell-Sinkhorn HC read
 *    (256 threads/row, 16-lane Sinkhorn), exact 4x2 (serving) / 4x8 (prefill) BF16 router, scored top-k selection;
 *  - Inline zero-ABI owner count + 1-CTA parallel 256-expert prefix scan (simultaneously writing expert_offsets
 *    and the compact 4-row pass list, fused with hidden K32 quantization) + skip-empty stable route scatter;
 *  - Specialized zero-ABI 4-row weight-reusing routed Gate/Up & 16-partition-parallel Down (IQ1_S/IQ1_S,
 *    IQ1_S/Q2_K, MXFP4/MXFP4, Q8_0/Q8_0, Q4_K/Q4_K, Q4_K/Q6_K) fused with coalesced 512 B/warp LDG.E.128
 *    Q8_0 shared expert, PLUS slim-SMEM all-codebook generic entry covering every remaining codebook/shared
 *    combination so the legacy single-GPU `nativePrefillPostAttentionKernel` path is completely retired.
 */
#define DSV4_CUDA 1
#include "../../deepseek4/GPUDeepSeekV4Primitives.cuh"
#include "CUDADeepSeekV4ServingPostAttention.h"
#include "CUDADeepSeekV4PrefillQ8Mma32.cuh"
#include "kernels/cuda/moe/CUDAMoENativeQuantisedDecodeHelpers.cuh"
#include "kernels/cuda/moe/CUDAResidentOwnerGroupingBody.cuh"
#include "tensors/MXFP4Format.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include <stdexcept>

namespace llaminar2::deepseek4::cuda::post_attention
{
namespace
{
    namespace nqf = ::llaminar2::native_quantised_formats;
    constexpr unsigned kServingRouterRows = 4u;
    constexpr unsigned kServingRouterExperts = 2u;
    constexpr unsigned kServingGateStripe = 32u;
    constexpr unsigned kServingSharedDownStripe = 16u;
    constexpr unsigned kServingDownStripe = 32u;
    constexpr unsigned kServingSharedRows = 8u;

    /** @brief Slim ~19 KB CTA scratch for specialized zero-ABI serving exact post-attention kernels. */
    union ServingExactPostScratch
    {
        verifier_rows::Q8PartialScratch mixQ8;
        cuda_detail::HCReadScratch ffnRead;
        prefill_router::FoldBank<kServingRouterRows, kServingRouterExperts> router;
        prefill_router::FoldBank<kServingRouterRows, 1u> router1;
        ScoredPostAttentionScratch<1024, 16, cuda_detail::kThreads> routing;
        device_integer_scan::Scratch<cuda_detail::kThreads> grouping;
        struct alignas(16) GateUpParts
        {
            float gate[kServingSharedRows][8][32];
            float up[kServingSharedRows][8][32];
            alignas(16) std::uint32_t pay[8][96]; // 3 KB warp-private coalesced uint4 staging (192 B gate + 192 B up)
        } gateUp;
        struct alignas(16) DownParts
        {
            union
            {
                float vals4x32[4][16][32];
                float vals8x16[kServingSharedRows][16][16];
            };
            alignas(16) std::uint32_t pay[8][96]; // 3 KB warp-private 2-packet coalesced uint4 staging (384 B = 24 lanes active!)
        } down;
    };
    static_assert(alignof(ServingExactPostScratch) <= 16);

    /** @brief Slim CTA scratch for the all-codebook generic serving exact post-attention kernel. */
    union ServingExactPostGenericScratch
    {
        verifier_rows::Q8PartialScratch mixQ8;
        cuda_detail::HCReadScratch ffnRead;
        prefill_router::FoldBank<kServingRouterRows, kServingRouterExperts> router;
        ScoredPostAttentionScratch<1024, 16, cuda_detail::kThreads> routing;
        device_integer_scan::Scratch<cuda_detail::kThreads> grouping;
        expert::ResidentExpertDecodeScratch routedDecode;
    };
    static_assert(alignof(ServingExactPostGenericScratch) <= 16);

    /** @return Whether the single FFN HC mixer fits the compact F32 / BF16 / Q8_0 inline mixer (no F16 bloat). */
    [[nodiscard]] bool admitsCompactFFNMix(const wave::ResidentProjectionWave<1u> &w) noexcept
    {
        if (w.count != 1u || !w.input || w.fixedKDouble) return false;
        const auto &p = w.projections[0];
        if (p.kind == wave::ResidentProjectionEncoding::Packed)
            return verifier_rows::fitsQ8(p, w.reduction);
        return (p.kind == wave::ResidentProjectionEncoding::F32 ||
                p.kind == wave::ResidentProjectionEncoding::BF16) &&
            p.floating && p.output && p.columns &&
            verifier_rows::fitsFloat(w.input, p.floating, w.reduction, p.kind);
    }

    /** @brief Compact single-projection FFN HC mixer (F32 / BF16 / Q8_0 only) keeping specialized .text L1I-fit. */
    __device__ __forceinline__ void publishCompactFFNMix(const wave::ResidentProjectionWave<1u> &w,
        wave::ResidentDenseK32Bank bank, unsigned rows, verifier_rows::Q8PartialScratch &scratch,
        cooperative_groups::grid_group grid)
    {
        const auto &p = w.projections[0];
        const unsigned passes = (rows + verifier_rows::kRows - 1u) / verifier_rows::kRows;
        if (p.kind == wave::ResidentProjectionEncoding::Packed)
        {
            if (w.packs) wave::publishResidentDenseK32(w.input, w.reduction, rows, bank, grid);
            if (verifier_rows::isQ8NarrowHighK(p))
            {
                const unsigned tasks = p.columns * passes;
#pragma unroll 1
                for (unsigned task = blockIdx.x; task < tasks; task += gridDim.x)
                {
                    const unsigned col = task / passes;
                    const unsigned firstRow = (task % passes) * verifier_rows::kRows;
                    const unsigned left = rows - firstRow;
                    verifier_rows::publishQ8NarrowHighK(p.packed, bank.codes, bank.scales, firstRow,
                        left < verifier_rows::kRows ? left : verifier_rows::kRows, col, scratch);
                }
            }
            else if (p.packed.orderedReducer && p.packed.serial.count > 1)
            {
                const unsigned colTiles = (p.columns + 15u) / 16u;
                const unsigned tasks = colTiles * passes;
#pragma unroll 1
                for (unsigned task = blockIdx.x; task < tasks; task += gridDim.x)
                {
                    const unsigned col0 = (task / passes) * 16u;
                    const unsigned firstRow = (task % passes) * verifier_rows::kRows;
                    const unsigned left = rows - firstRow;
                    verifier_rows::publishQ8OrderedTile16<4u>(p.packed, bank.codes, bank.scales, firstRow,
                        left < verifier_rows::kRows ? left : verifier_rows::kRows, col0, scratch);
                }
            }
            else
            {
                const unsigned warpMine = (threadIdx.x >> 5u) * gridDim.x + blockIdx.x;
                const unsigned warpStride = gridDim.x * verifier_rows::kWarps;
                const unsigned colTiles = (p.columns + 15u) / 16u;
                const unsigned tasks = colTiles * passes;
#pragma unroll 1
                for (unsigned task = warpMine; task < tasks; task += warpStride)
                {
                    const unsigned col0 = (task / passes) * 16u;
                    const unsigned firstRow = (task % passes) * verifier_rows::kRows;
                    const unsigned left = rows - firstRow;
                    verifier_rows::publishQ8SinglePartitionWarp16<4u>(p.packed, bank.codes, bank.scales, firstRow,
                        left < verifier_rows::kRows ? left : verifier_rows::kRows, col0);
                }
            }
        }
        else if (verifier_rows::isFloatNarrowHighK(p, w.reduction))
        {
            const unsigned tasks = p.columns * passes;
#pragma unroll 1
            for (unsigned task = blockIdx.x; task < tasks; task += gridDim.x)
            {
                const unsigned column = task / passes;
                const unsigned firstRow = (task % passes) * verifier_rows::kRows;
                const unsigned left = rows - firstRow;
                const unsigned live = left < verifier_rows::kRows ? left : verifier_rows::kRows;
                const float *const x = w.input + static_cast<std::size_t>(firstRow) * w.reduction;
                float *const out = p.output + static_cast<std::size_t>(firstRow) * p.columns + column;
                if (p.kind == wave::ResidentProjectionEncoding::BF16)
                    verifier_rows::publishFloatNarrowHighK<wave::ResidentProjectionEncoding::BF16>(x,
                        static_cast<const std::uint16_t *>(p.floating) + static_cast<std::size_t>(column) * w.reduction,
                        w.reduction, live, out, p.columns, scratch);
                else
                    verifier_rows::publishFloatNarrowHighK<wave::ResidentProjectionEncoding::F32>(x,
                        static_cast<const float *>(p.floating) + static_cast<std::size_t>(column) * w.reduction,
                        w.reduction, live, out, p.columns, scratch);
            }
        }
        else
        {
            const unsigned warpMine = (threadIdx.x >> 5u) * gridDim.x + blockIdx.x;
            const unsigned warpStride = gridDim.x * verifier_rows::kWarps;
            const unsigned tasks = p.columns * passes;
#pragma unroll 1
            for (unsigned task = warpMine; task < tasks; task += warpStride)
            {
                const unsigned column = task / passes;
                const unsigned firstRow = (task % passes) * verifier_rows::kRows;
                const unsigned left = rows - firstRow;
                const unsigned live = left < verifier_rows::kRows ? left : verifier_rows::kRows;
                const float *const x = w.input + static_cast<std::size_t>(firstRow) * w.reduction;
                float *const out = p.output + static_cast<std::size_t>(firstRow) * p.columns + column;
                const auto emit = [&](unsigned r, float v) { out[static_cast<std::size_t>(r) * p.columns] = v; };
                if (p.kind == wave::ResidentProjectionEncoding::BF16)
                    verifier_rows::projectColumnFloat<wave::ResidentProjectionEncoding::BF16>(x,
                        static_cast<const std::uint16_t *>(p.floating) + static_cast<std::size_t>(column) * w.reduction,
                        w.reduction, live, emit);
                else
                    verifier_rows::projectColumnFloat<wave::ResidentProjectionEncoding::F32>(x,
                        static_cast<const float *>(p.floating) + static_cast<std::size_t>(column) * w.reduction,
                        w.reduction, live, emit);
            }
        }
        grid.sync();
    }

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

    __device__ __forceinline__ uint4 ldGlobalCsV4(const uint4 *ptr)
    {
        uint4 v;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
        return v;
    }

    __device__ __forceinline__ std::uint16_t ldGlobalCsU16(const std::uint16_t *ptr)
    {
        std::uint16_t v;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
        return v;
    }

    __device__ __forceinline__ std::uint8_t ldGlobalCsU8(const std::uint8_t *ptr)
    {
        std::uint16_t v;
        asm volatile("ld.global.cs.u8 %0, [%1];" : "=h"(v) : "l"(ptr));
        return static_cast<std::uint8_t>(v);
    }

    /** @brief Decode one 6-byte IQ1_S packet (three uint16 words already in registers) using a 4 KB SMEM ternary LUT. */
    __device__ __forceinline__ void decodeIQ1SPacketWords(std::uint16_t w0, std::uint16_t w1, std::uint16_t w2,
        const std::uint16_t *iq1Lut, std::int32_t (&groups)[8])
    {
        const std::uint32_t low_indices = static_cast<std::uint32_t>(w0) | (static_cast<std::uint32_t>(w1) << 16u);
        const std::uint32_t high_indices = static_cast<std::uint32_t>(w2);
        const auto expand = [](std::uint32_t packed) __attribute__((always_inline)) {
            const std::uint32_t byte = packed & 0xffu;
            const std::uint32_t pairs = (byte | (byte << 4u)) & 0x0f0fu;
            const std::uint32_t selectors = (pairs | (pairs << 2u)) & 0x3333u;
            return static_cast<std::int32_t>(__byte_perm(0xff000100u, 0u, selectors));
        };
#pragma unroll
        for (int g = 0; g < 4; ++g)
        {
            const std::uint32_t idx = ((low_indices >> (8 * g)) & 0xffu) | (((high_indices >> (3 * g)) & 7u) << 8u);
            const std::uint32_t ternary = iq1Lut[idx];
            groups[g * 2] = expand(ternary);
            groups[g * 2 + 1] = expand(ternary >> 8u);
        }
    }

    /** @brief Exact 8-row Q8_0 shared Gate/Up + SwiGLU K32 tile (32 cols/CTA, 1-block prefetch, 1..8 live rows). */
    __device__ __forceinline__ void runSharedQ8GateUpTile32(
        const DeviceNativeQuantisedMatrixDesc &gateDesc,
        const DeviceNativeQuantisedMatrixDesc &upDesc,
        const std::int8_t *hiddenCodes,
        const float *hiddenScales,
        unsigned reduction,
        unsigned columns,
        unsigned firstCol,
        float operandLimit,
        unsigned r0,
        unsigned live,
        std::int8_t *swigluCodes,
        float *swigluScales,
        ServingExactPostScratch::GateUpParts &scratch)
    {
        constexpr int parts = CUDAMoEBatchInvariantPolicy::gate_up_k_partitions;
        static_assert(parts == 16);
        if (!native_quantised_desc_shape_ok<nqf::Q8_0.codebook_id>(gateDesc, static_cast<int>(columns), static_cast<int>(reduction)) ||
            !native_quantised_desc_shape_ok<nqf::Q8_0.codebook_id>(upDesc, static_cast<int>(columns), static_cast<int>(reduction)))
            __trap();
        const unsigned packets = reduction / 32u;
        const int width = static_cast<int>((packets + static_cast<unsigned>(parts) - 1u) / static_cast<unsigned>(parts));
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5u;
        const unsigned colInSub = lane >> 1u;
        const unsigned halfPart = lane & 1u;
        const std::size_t rowStrideCodes = static_cast<std::size_t>(reduction);
        const std::size_t rowStrideScales = static_cast<std::size_t>(packets);
        const auto *gScales = static_cast<const std::uint16_t *>(gateDesc.scales);
        const auto *uScales = static_cast<const std::uint16_t *>(upDesc.scales);

        auto runRows = [&](auto maxRTag) __attribute__((always_inline)) {
            constexpr unsigned kMaxR = maxRTag.value;
            float gSum = 0.0f, uSum = 0.0f;
#pragma unroll 1
            for (int base = 0; base < parts; base += 8)
            {
                const int part = base + static_cast<int>(warp);
                const int firstPkt = part * width;
                const int lastPkt = min(static_cast<int>(packets), firstPkt + width);
#pragma unroll 1
                for (unsigned sub = 0u; sub < 2u; ++sub)
                {
                    const unsigned col = firstCol + sub * 16u + colInSub;
                    const unsigned slotCol = sub * 16u + colInSub;
                    const auto runOne = [&](const DeviceNativeQuantisedMatrixDesc &desc, const std::uint16_t *wScales,
                                            float (&dst)[kServingSharedRows][8][32]) __attribute__((always_inline)) {
                        float acc[kMaxR];
#pragma unroll
                        for (unsigned r = 0u; r < kMaxR; ++r) acc[r] = 0.0f;
                        if (part < parts && firstPkt < lastPkt)
                        {
                            std::size_t elem = static_cast<std::size_t>(firstPkt) * columns + col;
                            uint4 wNext = ldGlobalCgV4(reinterpret_cast<const uint4 *>(desc.payload + elem * 32u) + halfPart);
                            std::uint16_t wsNext = halfPart == 0u ? ldGlobalCgU16(wScales + elem) : 0u;
#pragma unroll 1
                            for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                            {
                                const uint4 wv = wNext;
                                const std::uint16_t wsCur = wsNext;
                                const std::size_t nextElem = elem + columns;
                                if (pkt + 1 < lastPkt)
                                {
                                    wNext = ldGlobalCgV4(reinterpret_cast<const uint4 *>(desc.payload + nextElem * 32u) + halfPart);
                                    if (halfPart == 0u) wsNext = ldGlobalCgU16(wScales + nextElem);
                                }
                                const float ws = halfPart == 0u ? __half2float(__ushort_as_half(wsCur)) : 0.0f;
#pragma unroll
                                for (unsigned r = 0u; r < kMaxR; ++r)
                                {
                                    if (kMaxR > 1u && r >= live) break;
                                    const unsigned rowIdx = r0 + r;
                                    const int4 a4 = __ldg(reinterpret_cast<const int4 *>(
                                        hiddenCodes + static_cast<std::size_t>(rowIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u) + halfPart);
                                    int d = __dp4a(static_cast<int>(wv.x), a4.x, 0);
                                    d = __dp4a(static_cast<int>(wv.y), a4.y, d);
                                    d = __dp4a(static_cast<int>(wv.z), a4.z, d);
                                    d = __dp4a(static_cast<int>(wv.w), a4.w, d);
                                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                                    if (halfPart == 0u)
                                        acc[r] = __fadd_rn(acc[r], device_native_quantised_contract::singleScaleBlock(
                                            d, ws, __ldg(hiddenScales + static_cast<std::size_t>(rowIdx) * rowStrideScales + static_cast<std::size_t>(pkt))));
                                }
                                elem = nextElem;
                            }
                        }
                        if (halfPart == 0u)
                        {
#pragma unroll
                            for (unsigned r = 0u; r < kMaxR; ++r)
                                if (kMaxR == 1u || r < live) dst[r][warp][slotCol] = acc[r];
                        }
                    };
                    runOne(gateDesc, gScales, scratch.gate);
                    runOne(upDesc, uScales, scratch.up);
                }
                __syncthreads();
                if (warp < live)
                {
                    const int count = min(parts - base, 8);
#pragma unroll 1
                    for (int p = 0; p < count; ++p)
                    {
                        gSum = moe_accumulate_rn(gSum, scratch.gate[warp][p][lane]);
                        uSum = moe_accumulate_rn(uSum, scratch.up[warp][p][lane]);
                    }
                }
                __syncthreads();
            }
            if (warp < live)
            {
                const std::size_t gIdx = static_cast<std::size_t>(r0 + warp);
                const std::size_t outOff = gIdx * static_cast<std::size_t>(columns) + firstCol;
                expert::publishExpertDecodeSwiGLUK32(gSum, uSum,
                    swigluCodes + outOff, swigluScales + outOff / 32u,
                    lane, operandLimit);
            }
            __syncthreads();
        };

        if (live == 1u) runRows(std::integral_constant<unsigned, 1u>{});
        else runRows(std::integral_constant<unsigned, kServingSharedRows>{});
    }

    /** @brief Exact 8-row Q8_0 shared Down tile (16 cols/CTA = 256 CTAs for H=4096, 1-block prefetch, 1 barrier/tile). */
    __device__ __forceinline__ void runSharedQ8DownTile16(
        const DeviceNativeQuantisedMatrixDesc &downDesc,
        const std::int8_t *swigluCodes,
        const float *swigluScales,
        float *output,
        unsigned reduction,
        unsigned columns,
        unsigned firstCol,
        unsigned r0,
        unsigned live,
        ServingExactPostScratch::DownParts &scratch)
    {
        constexpr int parts = CUDAMoEBatchInvariantPolicy::down_k_partitions;
        static_assert(parts == 16);
        if (!native_quantised_desc_shape_ok<nqf::Q8_0.codebook_id>(downDesc, static_cast<int>(columns), static_cast<int>(reduction)))
            __trap();
        const unsigned packets = reduction / 32u;
        const int width = static_cast<int>((packets + static_cast<unsigned>(parts) - 1u) / static_cast<unsigned>(parts));
        const std::size_t rowStrideCodes = static_cast<std::size_t>(reduction);
        const std::size_t rowStrideScales = static_cast<std::size_t>(packets);
        const auto *dScales = static_cast<const std::uint16_t *>(downDesc.scales);
        const unsigned warp = threadIdx.x >> 5u;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned colInSub = lane >> 1u;
        const unsigned halfPart = lane & 1u;
        const unsigned col = firstCol + colInSub;

        auto runRows = [&](auto maxRTag) __attribute__((always_inline)) {
            constexpr unsigned kMaxR = maxRTag.value;
#pragma unroll 1
            for (unsigned wave = 0u; wave < 2u; ++wave)
            {
                const unsigned part = wave * 8u + warp;
                const int firstPkt = static_cast<int>(part) * width;
                const int lastPkt = min(static_cast<int>(packets), firstPkt + width);
                float pval[kMaxR];
#pragma unroll
                for (unsigned r = 0u; r < kMaxR; ++r) pval[r] = 0.0f;
                if (firstPkt < lastPkt)
                {
                    std::size_t elem = static_cast<std::size_t>(firstPkt) * columns + col;
                    uint4 wNext = ldGlobalCgV4(reinterpret_cast<const uint4 *>(downDesc.payload + elem * 32u) + halfPart);
                    std::uint16_t wsNext = halfPart == 0u ? ldGlobalCgU16(dScales + elem) : 0u;
#pragma unroll 1
                    for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                    {
                        const uint4 wv = wNext;
                        const std::uint16_t wsCur = wsNext;
                        const std::size_t nextElem = elem + columns;
                        if (pkt + 1 < lastPkt)
                        {
                            wNext = ldGlobalCgV4(reinterpret_cast<const uint4 *>(downDesc.payload + nextElem * 32u) + halfPart);
                            if (halfPart == 0u) wsNext = ldGlobalCgU16(dScales + nextElem);
                        }
                        const float ws = halfPart == 0u ? __half2float(__ushort_as_half(wsCur)) : 0.0f;
#pragma unroll
                        for (unsigned r = 0u; r < kMaxR; ++r)
                        {
                            if (kMaxR > 1u && r >= live) break;
                            const unsigned gIdx = r0 + r;
                            const int4 a4 = __ldg(reinterpret_cast<const int4 *>(
                                swigluCodes + static_cast<std::size_t>(gIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u) + halfPart);
                            int d = __dp4a(static_cast<int>(wv.x), a4.x, 0);
                            d = __dp4a(static_cast<int>(wv.y), a4.y, d);
                            d = __dp4a(static_cast<int>(wv.z), a4.z, d);
                            d = __dp4a(static_cast<int>(wv.w), a4.w, d);
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            if (halfPart == 0u)
                                pval[r] = __fadd_rn(pval[r], device_native_quantised_contract::singleScaleBlock(
                                    d, ws, __ldg(swigluScales + static_cast<std::size_t>(gIdx) * rowStrideScales + static_cast<std::size_t>(pkt))));
                        }
                        elem = nextElem;
                    }
                }
                if (halfPart == 0u)
                {
#pragma unroll
                    for (unsigned r = 0u; r < kMaxR; ++r)
                        if (kMaxR == 1u || r < live) scratch.vals8x16[r][part][colInSub] = pval[r];
                }
            }
            __syncthreads();
            const unsigned rowOut = threadIdx.x >> 4u;
            const unsigned laneOut = threadIdx.x & 15u;
            if (rowOut < live)
            {
                float val = 0.0f;
#pragma unroll
                for (int p = 0; p < 16; ++p)
                    val = moe_accumulate_rn(val, scratch.vals8x16[rowOut][p][laneOut]);
                output[static_cast<std::size_t>(r0 + rowOut) * static_cast<std::size_t>(columns) + firstCol + laneOut] = val;
            }
            __syncthreads();
        };

        if (live == 1u) runRows(std::integral_constant<unsigned, 1u>{});
        else runRows(std::integral_constant<unsigned, kServingSharedRows>{});
    }

    /**
     * @brief Exact 16-partition multi-row Gate/Up + SwiGLU K32 tile for up to 4 live rows sharing every weight load.
     * @tparam CodebookId Uniform NativeQuantised codebook for both gate and up descriptors.
     * @details Matches executeResidentExpertDecodeGateUpTile bit-for-bit.
     *          - Q8_0: 2 lanes/col coalesced 512 B/warp LDG.E.128 with 1-block software prefetch.
     *          - IQ1_S: fused Gate+Up coalesced 12+12 uint4 (384 B/warp) 1-packet-ahead software pipeline + SplitIQ1SDot + shared sum_a.
     *          - MXFP4: fused Gate+Up coalesced 512+512 B/warp uint4 1-packet-ahead software pipeline + hoisted e8m0 scales.
     *          - All other codebooks: hoisted loadBlockMetadata once per packet outside the live row loop.
     */
    template<std::uint8_t CodebookId>
    __device__ __forceinline__ void runMultiRowGateUpTile(
        const DeviceNativeQuantisedMatrixDesc &gateDesc,
        const DeviceNativeQuantisedMatrixDesc &upDesc,
        const std::int8_t *hiddenCodes,
        const float *hiddenScales,
        unsigned reduction,
        unsigned columns,
        unsigned firstCol,
        float operandLimit,
        unsigned r0, unsigned r1, unsigned r2, unsigned r3,
        unsigned g0,
        unsigned live,
        std::int8_t *swigluCodes,
        float *swigluScales,
        ServingExactPostScratch::GateUpParts &scratch,
        const std::uint16_t *iq1Lut = nullptr)
    {
        constexpr int parts = CUDAMoEBatchInvariantPolicy::gate_up_k_partitions;
        static_assert(parts == 16);
        constexpr std::size_t kPayloadBytes = ::llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::payload_bytes;
        if (!native_quantised_desc_shape_ok<CodebookId>(gateDesc, static_cast<int>(columns), static_cast<int>(reduction)) ||
            !native_quantised_desc_shape_ok<CodebookId>(upDesc, static_cast<int>(columns), static_cast<int>(reduction)))
            __trap();
        const unsigned packets = reduction / 32u;
        const int width = static_cast<int>((packets + static_cast<unsigned>(parts) - 1u) / static_cast<unsigned>(parts));
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5u;
        const std::size_t rowStrideCodes = static_cast<std::size_t>(reduction);
        const std::size_t rowStrideScales = static_cast<std::size_t>(packets);

        float gSum = 0.0f, uSum = 0.0f;
#pragma unroll 1
        for (int base = 0; base < parts; base += 8)
        {
            const int part = base + static_cast<int>(warp);
            const int firstPkt = part * width;
            const int lastPkt = min(static_cast<int>(packets), firstPkt + width);
            if constexpr (CodebookId == nqf::Q8_0.codebook_id)
            {
                const auto *gScales = static_cast<const std::uint16_t *>(gateDesc.scales);
                const auto *uScales = static_cast<const std::uint16_t *>(upDesc.scales);
                const unsigned colInSub = lane >> 1u;
                const unsigned halfPart = lane & 1u;
#pragma unroll 1
                for (unsigned sub = 0u; sub < 2u; ++sub)
                {
                    const unsigned col = firstCol + sub * 16u + colInSub;
                    float pg0 = 0.0f, pg1 = 0.0f, pg2 = 0.0f, pg3 = 0.0f;
                    float pu0 = 0.0f, pu1 = 0.0f, pu2 = 0.0f, pu3 = 0.0f;
                    if (part < parts && firstPkt < lastPkt)
                    {
                        std::size_t elem = static_cast<std::size_t>(firstPkt) * columns + col;
                        uint4 gwNext = ldGlobalCsV4(reinterpret_cast<const uint4 *>(gateDesc.payload + elem * 32u) + halfPart);
                        uint4 uwNext = ldGlobalCsV4(reinterpret_cast<const uint4 *>(upDesc.payload + elem * 32u) + halfPart);
                        std::uint16_t gwsNext = halfPart == 0u ? ldGlobalCsU16(gScales + elem) : 0u;
                        std::uint16_t uwsNext = halfPart == 0u ? ldGlobalCsU16(uScales + elem) : 0u;
#pragma unroll 1
                        for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                        {
                            const uint4 gw = gwNext, uw = uwNext;
                            const float gws = halfPart == 0u ? __half2float(__ushort_as_half(gwsNext)) : 0.0f;
                            const float uws = halfPart == 0u ? __half2float(__ushort_as_half(uwsNext)) : 0.0f;
                            const std::size_t nextElem = elem + columns;
                            if (pkt + 1 < lastPkt)
                            {
                                gwNext = ldGlobalCsV4(reinterpret_cast<const uint4 *>(gateDesc.payload + nextElem * 32u) + halfPart);
                                uwNext = ldGlobalCsV4(reinterpret_cast<const uint4 *>(upDesc.payload + nextElem * 32u) + halfPart);
                                if (halfPart == 0u)
                                {
                                    gwsNext = ldGlobalCsU16(gScales + nextElem);
                                    uwsNext = ldGlobalCsU16(uScales + nextElem);
                                }
                            }
                            const auto accRow = [&](unsigned rowIdx, float &ag, float &au) __attribute__((always_inline)) {
                                const int4 a4 = __ldg(reinterpret_cast<const int4 *>(
                                    hiddenCodes + static_cast<std::size_t>(rowIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u) + halfPart);
                                int dg = __dp4a(static_cast<int>(gw.x), a4.x, 0);
                                dg = __dp4a(static_cast<int>(gw.y), a4.y, dg);
                                dg = __dp4a(static_cast<int>(gw.z), a4.z, dg);
                                dg = __dp4a(static_cast<int>(gw.w), a4.w, dg);
                                dg += __shfl_xor_sync(0xffffffffu, dg, 1);
                                int du = __dp4a(static_cast<int>(uw.x), a4.x, 0);
                                du = __dp4a(static_cast<int>(uw.y), a4.y, du);
                                du = __dp4a(static_cast<int>(uw.z), a4.z, du);
                                du = __dp4a(static_cast<int>(uw.w), a4.w, du);
                                du += __shfl_xor_sync(0xffffffffu, du, 1);
                                if (halfPart == 0u)
                                {
                                    const float sa = __ldg(hiddenScales + static_cast<std::size_t>(rowIdx) * rowStrideScales + static_cast<std::size_t>(pkt));
                                    ag = __fadd_rn(ag, device_native_quantised_contract::singleScaleBlock(dg, gws, sa));
                                    au = __fadd_rn(au, device_native_quantised_contract::singleScaleBlock(du, uws, sa));
                                }
                            };
                            accRow(r0, pg0, pu0);
                            if (live > 1u) accRow(r1, pg1, pu1);
                            if (live > 2u) accRow(r2, pg2, pu2);
                            if (live > 3u) accRow(r3, pg3, pu3);
                            elem = nextElem;
                        }
                    }
                    if (halfPart == 0u)
                    {
                        const unsigned slotCol = sub * 16u + colInSub;
                        scratch.gate[0][warp][slotCol] = pg0;
                        scratch.gate[1][warp][slotCol] = pg1;
                        scratch.gate[2][warp][slotCol] = pg2;
                        scratch.gate[3][warp][slotCol] = pg3;
                        scratch.up[0][warp][slotCol] = pu0;
                        scratch.up[1][warp][slotCol] = pu1;
                        scratch.up[2][warp][slotCol] = pu2;
                        scratch.up[3][warp][slotCol] = pu3;
                    }
                }
            }
            else if constexpr (CodebookId == nqf::IQ1_S.codebook_id)
            {
                const unsigned col = firstCol + lane;
                float pg0 = 0.0f, pg1 = 0.0f, pg2 = 0.0f, pg3 = 0.0f;
                float pu0 = 0.0f, pu1 = 0.0f, pu2 = 0.0f, pu3 = 0.0f;
                if (part < parts && firstPkt < lastPkt)
                {
                    const auto gMeta = native_quantised_scale::metadataPlanes(gateDesc);
                    const auto uMeta = native_quantised_scale::metadataPlanes(upDesc);
                    auto *wPay4 = reinterpret_cast<uint4 *>(scratch.pay[warp]);
                    const auto *wPay16 = reinterpret_cast<const std::uint16_t *>(scratch.pay[warp]);
                    const bool perBlock = !gMeta.coded() && !uMeta.coded();
                    const auto fetchPay = [&](int pkt) __attribute__((always_inline)) -> uint4 {
                        const std::size_t rowByteOff = (static_cast<std::size_t>(pkt) * static_cast<std::size_t>(columns) + firstCol) * 6u;
                        if (lane < 12u)
                            return ldGlobalCsV4(reinterpret_cast<const uint4 *>(gateDesc.payload + rowByteOff) + lane);
                        if (lane < 24u)
                            return ldGlobalCsV4(reinterpret_cast<const uint4 *>(upDesc.payload + rowByteOff) + (lane - 12u));
                        return make_uint4(0u, 0u, 0u, 0u);
                    };
                    const auto runBody = [&](int pkt, std::uint16_t gp, std::uint16_t gs, std::uint16_t up, std::uint16_t us)
                        __attribute__((always_inline)) {
                        std::int32_t gw[8], uw[8];
                        decodeIQ1SPacketWords(wPay16[lane * 3u + 0u], wPay16[lane * 3u + 1u], wPay16[lane * 3u + 2u], iq1Lut, gw);
                        decodeIQ1SPacketWords(wPay16[96u + lane * 3u + 0u], wPay16[96u + lane * 3u + 1u], wPay16[96u + lane * 3u + 2u], iq1Lut, uw);
                        const auto accGU = [&](unsigned rowIdx, float &ag, float &au) __attribute__((always_inline)) {
                            const auto *p = reinterpret_cast<const int4 *>(
                                hiddenCodes + static_cast<std::size_t>(rowIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u);
                            const int4 lo = __ldg(p), hi = __ldg(p + 1);
                            const float sa = __ldg(hiddenScales + static_cast<std::size_t>(rowIdx) * rowStrideScales + static_cast<std::size_t>(pkt));
                            constexpr int32_t ones = 0x01010101;
                            const int sum_lo = __dp4a(lo.w, ones, __dp4a(lo.z, ones, __dp4a(lo.y, ones, __dp4a(lo.x, ones, 0))));
                            const int sum_hi = __dp4a(hi.w, ones, __dp4a(hi.z, ones, __dp4a(hi.y, ones, __dp4a(hi.x, ones, 0))));
                            const int sum_a = sum_lo + sum_hi;
                            const int gdl = __dp4a(lo.w, gw[3], __dp4a(lo.z, gw[2], __dp4a(lo.y, gw[1], __dp4a(lo.x, gw[0], 0))));
                            const int gdh = __dp4a(hi.w, gw[7], __dp4a(hi.z, gw[6], __dp4a(hi.y, gw[5], __dp4a(hi.x, gw[4], 0))));
                            const int udl = __dp4a(lo.w, uw[3], __dp4a(lo.z, uw[2], __dp4a(lo.y, uw[1], __dp4a(lo.x, uw[0], 0))));
                            const int udh = __dp4a(hi.w, uw[7], __dp4a(hi.z, uw[6], __dp4a(hi.y, uw[5], __dp4a(hi.x, uw[4], 0))));
                            ag = __fadd_rn(ag, ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<nqf::IQ1_S.codebook_id>(
                                gdl + gdh, 0, sa, gp, gs, 0u, sum_a, sum_lo, sum_hi, 0u, 0, 0, 0, 0));
                            au = __fadd_rn(au, ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<nqf::IQ1_S.codebook_id>(
                                udl + udh, 0, sa, up, us, 0u, sum_a, sum_lo, sum_hi, 0u, 0, 0, 0, 0));
                        };
                        accGU(r0, pg0, pu0);
                        if (live > 1u) accGU(r1, pg1, pu1);
                        if (live > 2u) accGU(r2, pg2, pu2);
                        if (live > 3u) accGU(r3, pg3, pu3);
                    };
                    if (perBlock)
                    {
                        auto fetchPB = [&](int pkt, std::uint32_t &gmOut, std::uint32_t &umOut) __attribute__((always_inline)) {
                            const std::size_t lin = static_cast<std::size_t>(pkt) * static_cast<std::size_t>(columns) + col;
                            const auto *gPrim = static_cast<const std::uint16_t *>(gateDesc.scales);
                            const auto *gSec = static_cast<const std::uint16_t *>(gateDesc.mins);
                            const auto *uPrim = static_cast<const std::uint16_t *>(upDesc.scales);
                            const auto *uSec = static_cast<const std::uint16_t *>(upDesc.mins);
                            gmOut = static_cast<std::uint32_t>(ldGlobalCsU16(gPrim + lin)) |
                                    (static_cast<std::uint32_t>(gSec ? ldGlobalCsU16(gSec + lin) : 0u) << 16u);
                            umOut = static_cast<std::uint32_t>(ldGlobalCsU16(uPrim + lin)) |
                                    (static_cast<std::uint32_t>(uSec ? ldGlobalCsU16(uSec + lin) : 0u) << 16u);
                        };
                        uint4 nextPay = fetchPay(firstPkt);
                        std::uint32_t nextGM = 0u, nextUM = 0u;
                        fetchPB(firstPkt, nextGM, nextUM);
#pragma unroll 1
                        for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                        {
                            if (lane < 24u) wPay4[lane] = nextPay;
                            const std::uint32_t curGM = nextGM, curUM = nextUM;
                            __syncwarp();
                            if (pkt + 1 < lastPkt)
                            {
                                nextPay = fetchPay(pkt + 1);
                                fetchPB(pkt + 1, nextGM, nextUM);
                            }
                            runBody(pkt,
                                static_cast<std::uint16_t>(curGM & 0xffffu), static_cast<std::uint16_t>(curGM >> 16u),
                                static_cast<std::uint16_t>(curUM & 0xffffu), static_cast<std::uint16_t>(curUM >> 16u));
                            __syncwarp();
                        }
                    }
                    else
                    {
                        const bool fastCoded = gMeta.coded() && uMeta.coded() &&
                            gMeta.superblock_phase == 0u && uMeta.superblock_phase == 0u &&
                            ((firstPkt >> 3) == ((lastPkt - 1) >> 3));
                        std::uint32_t gSbD = 0u, uSbD = 0u;
                        if (fastCoded)
                        {
                            const std::size_t sbAddr = static_cast<std::size_t>(firstPkt >> 3) * static_cast<std::size_t>(columns) + col;
                            gSbD = ldGlobalCsU16(static_cast<const std::uint16_t *>(gMeta.secondary) + sbAddr);
                            uSbD = ldGlobalCsU16(static_cast<const std::uint16_t *>(uMeta.secondary) + sbAddr);
                        }
                        uint4 nextPay = fetchPay(firstPkt);
#pragma unroll 1
                        for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                        {
                            if (lane < 24u) wPay4[lane] = nextPay;
                            __syncwarp();
                            if (pkt + 1 < lastPkt) nextPay = fetchPay(pkt + 1);
                            const auto gm = fastCoded
                                ? native_quantised_superblock::decodeSuperblockMetadata<nqf::IQ1_S.codebook_id>(wPay16[lane * 3u + 2u] >> 12u, gSbD)
                                : native_quantised_scale::loadBlockMetadata<nqf::IQ1_S.codebook_id>(
                                    gMeta, native_quantised_scale::blockMajorAddress(gMeta, pkt, static_cast<int>(col), static_cast<int>(columns)));
                            const auto um = fastCoded
                                ? native_quantised_superblock::decodeSuperblockMetadata<nqf::IQ1_S.codebook_id>(wPay16[96u + lane * 3u + 2u] >> 12u, uSbD)
                                : native_quantised_scale::loadBlockMetadata<nqf::IQ1_S.codebook_id>(
                                    uMeta, native_quantised_scale::blockMajorAddress(uMeta, pkt, static_cast<int>(col), static_cast<int>(columns)));
                            runBody(pkt, gm.primary, gm.secondary, um.primary, um.secondary);
                            __syncwarp();
                        }
                    }
                }
                scratch.gate[0][warp][lane] = pg0;
                scratch.gate[1][warp][lane] = pg1;
                scratch.gate[2][warp][lane] = pg2;
                scratch.gate[3][warp][lane] = pg3;
                scratch.up[0][warp][lane] = pu0;
                scratch.up[1][warp][lane] = pu1;
                scratch.up[2][warp][lane] = pu2;
                scratch.up[3][warp][lane] = pu3;
            }
            else if constexpr (CodebookId == nqf::MXFP4.codebook_id)
            {
                const unsigned col = firstCol + lane;
                float pg0 = 0.0f, pg1 = 0.0f, pg2 = 0.0f, pg3 = 0.0f;
                float pu0 = 0.0f, pu1 = 0.0f, pu2 = 0.0f, pu3 = 0.0f;
                if (part < parts && firstPkt < lastPkt)
                {
                    const auto *gScales = static_cast<const std::uint8_t *>(gateDesc.scales);
                    const auto *uScales = static_cast<const std::uint8_t *>(upDesc.scales);
                    std::size_t elem = static_cast<std::size_t>(firstPkt) * static_cast<std::size_t>(columns) + col;
                    uint4 gpNext = ldGlobalCsV4(reinterpret_cast<const uint4 *>(gateDesc.payload) + elem);
                    uint4 upNext = ldGlobalCsV4(reinterpret_cast<const uint4 *>(upDesc.payload) + elem);
                    std::uint8_t gsNext = ldGlobalCsU8(gScales + elem);
                    std::uint8_t usNext = ldGlobalCsU8(uScales + elem);
#pragma unroll 1
                    for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                    {
                        const uint4 gp = gpNext, up = upNext;
                        const float gws = native_quantised_scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(gsNext));
                        const float uws = native_quantised_scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(usNext));
                        const std::size_t nextElem = elem + columns;
                        if (pkt + 1 < lastPkt)
                        {
                            gpNext = ldGlobalCsV4(reinterpret_cast<const uint4 *>(gateDesc.payload) + nextElem);
                            upNext = ldGlobalCsV4(reinterpret_cast<const uint4 *>(upDesc.payload) + nextElem);
                            gsNext = ldGlobalCsU8(gScales + nextElem);
                            usNext = ldGlobalCsU8(uScales + nextElem);
                        }
                        std::uint32_t gw[8], uw[8];
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(gp.x, gw[0], gw[4]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(gp.y, gw[1], gw[5]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(gp.z, gw[2], gw[6]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(gp.w, gw[3], gw[7]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(up.x, uw[0], uw[4]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(up.y, uw[1], uw[5]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(up.z, uw[2], uw[6]);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<nqf::MXFP4.codebook_id>(up.w, uw[3], uw[7]);

                        const auto accMX = [&](unsigned rowIdx, float &ag, float &au) __attribute__((always_inline)) {
                            const auto *p = reinterpret_cast<const int4 *>(
                                hiddenCodes + static_cast<std::size_t>(rowIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u);
                            const int4 lo = __ldg(p), hi = __ldg(p + 1);
                            const float sa = __ldg(hiddenScales + static_cast<std::size_t>(rowIdx) * rowStrideScales + static_cast<std::size_t>(pkt));
                            int dg = __dp4a(lo.x, static_cast<int>(gw[0]), 0);
                            dg = __dp4a(lo.y, static_cast<int>(gw[1]), dg);
                            dg = __dp4a(lo.z, static_cast<int>(gw[2]), dg);
                            dg = __dp4a(lo.w, static_cast<int>(gw[3]), dg);
                            dg = __dp4a(hi.x, static_cast<int>(gw[4]), dg);
                            dg = __dp4a(hi.y, static_cast<int>(gw[5]), dg);
                            dg = __dp4a(hi.z, static_cast<int>(gw[6]), dg);
                            dg = __dp4a(hi.w, static_cast<int>(gw[7]), dg);
                            int du = __dp4a(lo.x, static_cast<int>(uw[0]), 0);
                            du = __dp4a(lo.y, static_cast<int>(uw[1]), du);
                            du = __dp4a(lo.z, static_cast<int>(uw[2]), du);
                            du = __dp4a(lo.w, static_cast<int>(uw[3]), du);
                            du = __dp4a(hi.x, static_cast<int>(uw[4]), du);
                            du = __dp4a(hi.y, static_cast<int>(uw[5]), du);
                            du = __dp4a(hi.z, static_cast<int>(uw[6]), du);
                            du = __dp4a(hi.w, static_cast<int>(uw[7]), du);
                            ag = __fadd_rn(ag, device_native_quantised_contract::singleScaleBlock(dg, gws, sa));
                            au = __fadd_rn(au, device_native_quantised_contract::singleScaleBlock(du, uws, sa));
                        };
                        accMX(r0, pg0, pu0);
                        if (live > 1u) accMX(r1, pg1, pu1);
                        if (live > 2u) accMX(r2, pg2, pu2);
                        if (live > 3u) accMX(r3, pg3, pu3);
                        elem = nextElem;
                    }
                }
                scratch.gate[0][warp][lane] = pg0;
                scratch.gate[1][warp][lane] = pg1;
                scratch.gate[2][warp][lane] = pg2;
                scratch.gate[3][warp][lane] = pg3;
                scratch.up[0][warp][lane] = pu0;
                scratch.up[1][warp][lane] = pu1;
                scratch.up[2][warp][lane] = pu2;
                scratch.up[3][warp][lane] = pu3;
            }
            else
            {
                const unsigned col = firstCol + lane;
                float pg0 = 0.0f, pg1 = 0.0f, pg2 = 0.0f, pg3 = 0.0f;
                float pu0 = 0.0f, pu1 = 0.0f, pu2 = 0.0f, pu3 = 0.0f;
                if (part < parts && firstPkt < lastPkt)
                {
                    const auto gMeta = native_quantised_scale::metadataPlanes(gateDesc);
#pragma unroll 1
                    for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                    {
                        const std::size_t linear = static_cast<std::size_t>(pkt) * static_cast<std::size_t>(columns) + col;
                        const std::uint8_t *gPay = gateDesc.payload + linear * kPayloadBytes;
                        const auto gWords = native_quantised_scale::loadBlockMetadata<CodebookId>(
                            gMeta, native_quantised_scale::blockMajorAddress(gMeta, pkt, static_cast<int>(col), static_cast<int>(columns)));
                        std::int32_t gw[8];
                        decode_moe_native_quantised_packet<CodebookId, NativeMoEDotOrder::PartitionPartial>(gPay, gw);
                        const auto accG = [&](unsigned rowIdx, float &acc) {
                            const auto *p = reinterpret_cast<const int4 *>(hiddenCodes + static_cast<std::size_t>(rowIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u);
                            const int4 lo = __ldg(p), hi = __ldg(p + 1);
                            const std::int32_t a4[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                            const float sa = __ldg(hiddenScales + static_cast<std::size_t>(rowIdx) * rowStrideScales + static_cast<std::size_t>(pkt));
                            acc = __fadd_rn(acc, moe_native_quantised_block_contribution_staged_rn<CodebookId, NativeMoEDotOrder::PartitionPartial>(
                                a4, gw, gPay, gWords, sa, CodebookId));
                        };
                        accG(r0, pg0);
                        if (live > 1u) accG(r1, pg1);
                        if (live > 2u) accG(r2, pg2);
                        if (live > 3u) accG(r3, pg3);
                    }
                    const auto uMeta = native_quantised_scale::metadataPlanes(upDesc);
#pragma unroll 1
                    for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                    {
                        const std::size_t linear = static_cast<std::size_t>(pkt) * static_cast<std::size_t>(columns) + col;
                        const std::uint8_t *uPay = upDesc.payload + linear * kPayloadBytes;
                        const auto uWords = native_quantised_scale::loadBlockMetadata<CodebookId>(
                            uMeta, native_quantised_scale::blockMajorAddress(uMeta, pkt, static_cast<int>(col), static_cast<int>(columns)));
                        std::int32_t uw[8];
                        decode_moe_native_quantised_packet<CodebookId, NativeMoEDotOrder::PartitionPartial>(uPay, uw);
                        const auto accU = [&](unsigned rowIdx, float &acc) {
                            const auto *p = reinterpret_cast<const int4 *>(hiddenCodes + static_cast<std::size_t>(rowIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u);
                            const int4 lo = __ldg(p), hi = __ldg(p + 1);
                            const std::int32_t a4[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                            const float sa = __ldg(hiddenScales + static_cast<std::size_t>(rowIdx) * rowStrideScales + static_cast<std::size_t>(pkt));
                            acc = __fadd_rn(acc, moe_native_quantised_block_contribution_staged_rn<CodebookId, NativeMoEDotOrder::PartitionPartial>(
                                a4, uw, uPay, uWords, sa, CodebookId));
                        };
                        accU(r0, pu0);
                        if (live > 1u) accU(r1, pu1);
                        if (live > 2u) accU(r2, pu2);
                        if (live > 3u) accU(r3, pu3);
                    }
                }
                scratch.gate[0][warp][lane] = pg0;
                scratch.gate[1][warp][lane] = pg1;
                scratch.gate[2][warp][lane] = pg2;
                scratch.gate[3][warp][lane] = pg3;
                scratch.up[0][warp][lane] = pu0;
                scratch.up[1][warp][lane] = pu1;
                scratch.up[2][warp][lane] = pu2;
                scratch.up[3][warp][lane] = pu3;
            }
            __syncthreads();
            if (warp < live)
            {
                const int count = min(parts - base, 8);
#pragma unroll 1
                for (int p = 0; p < count; ++p)
                {
                    gSum = moe_accumulate_rn(gSum, scratch.gate[warp][p][lane]);
                    uSum = moe_accumulate_rn(uSum, scratch.up[warp][p][lane]);
                }
            }
            __syncthreads();
        }
        if (warp < live)
        {
            const std::size_t gIdx = static_cast<std::size_t>(g0 + warp);
            const std::size_t outOff = gIdx * static_cast<std::size_t>(columns) + firstCol;
            expert::publishExpertDecodeSwiGLUK32(gSum, uSum,
                swigluCodes + outOff, swigluScales + outOff / 32u,
                lane, operandLimit);
        }
        __syncthreads();
    }

    /**
     * @brief Exact 16-partition multi-row Down tile (32 columns x 1..4 rows, 1 barrier per tile).
     * @tparam CodebookId Uniform NativeQuantised codebook for the down descriptor.
     * @details Widened to 32 columns/CTA so every warp fetches full 192 B (IQ1_S) / 512 B (MXFP4) / 1024 B (Q8_0)
     *          coalesced bursts with 1-packet-ahead software pipelining and 2x fewer tiles/barriers.
     */
    template<std::uint8_t CodebookId, bool Weighted>
    __device__ __forceinline__ void runMultiRowDownTile(
        const DeviceNativeQuantisedMatrixDesc &downDesc,
        const std::int8_t *swigluCodes,
        const float *swigluScales,
        const float *weights,
        float *output,
        unsigned reduction,
        unsigned columns,
        unsigned firstCol,
        unsigned g0,
        unsigned live,
        ServingExactPostScratch::DownParts &scratch,
        const std::uint16_t *iq1Lut = nullptr)
    {
        constexpr int parts = CUDAMoEBatchInvariantPolicy::down_k_partitions;
        static_assert(parts == 16);
        constexpr std::size_t kPayloadBytes = ::llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::payload_bytes;
        if (!native_quantised_desc_shape_ok<CodebookId>(downDesc, static_cast<int>(columns), static_cast<int>(reduction)))
            __trap();
        const unsigned packets = reduction / 32u;
        const int width = static_cast<int>((packets + static_cast<unsigned>(parts) - 1u) / static_cast<unsigned>(parts));
        const std::size_t rowStrideCodes = static_cast<std::size_t>(reduction);
        const std::size_t rowStrideScales = static_cast<std::size_t>(packets);
        const unsigned warp = threadIdx.x >> 5u;
        const unsigned lane = threadIdx.x & 31u;

        if constexpr (CodebookId == nqf::Q8_0.codebook_id)
        {
            const auto *dScales = static_cast<const std::uint16_t *>(downDesc.scales);
            const unsigned colInSub = lane >> 1u;
            const unsigned halfPart = lane & 1u;
#pragma unroll 1
            for (unsigned wave = 0u; wave < 2u; ++wave)
            {
                const unsigned part = wave * 8u + warp;
                const int firstPkt = static_cast<int>(part) * width;
                const int lastPkt = min(static_cast<int>(packets), firstPkt + width);
#pragma unroll 1
                for (unsigned sub = 0u; sub < 2u; ++sub)
                {
                    const unsigned col = firstCol + sub * 16u + colInSub;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    if (firstPkt < lastPkt)
                    {
                        std::size_t elem = static_cast<std::size_t>(firstPkt) * columns + col;
                        uint4 wNext = ldGlobalCsV4(reinterpret_cast<const uint4 *>(downDesc.payload + elem * 32u) + halfPart);
                        std::uint16_t wsNext = halfPart == 0u ? ldGlobalCsU16(dScales + elem) : 0u;
#pragma unroll 1
                        for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                        {
                            const uint4 wv = wNext;
                            const float ws = halfPart == 0u ? __half2float(__ushort_as_half(wsNext)) : 0.0f;
                            const std::size_t nextElem = elem + columns;
                            if (pkt + 1 < lastPkt)
                            {
                                wNext = ldGlobalCsV4(reinterpret_cast<const uint4 *>(downDesc.payload + nextElem * 32u) + halfPart);
                                if (halfPart == 0u) wsNext = ldGlobalCsU16(dScales + nextElem);
                            }
                            const auto accD = [&](unsigned gIdx, float &acc) __attribute__((always_inline)) {
                                const int4 a4 = __ldg(reinterpret_cast<const int4 *>(
                                    swigluCodes + static_cast<std::size_t>(gIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u) + halfPart);
                                int d = __dp4a(static_cast<int>(wv.x), a4.x, 0);
                                d = __dp4a(static_cast<int>(wv.y), a4.y, d);
                                d = __dp4a(static_cast<int>(wv.z), a4.z, d);
                                d = __dp4a(static_cast<int>(wv.w), a4.w, d);
                                d += __shfl_xor_sync(0xffffffffu, d, 1);
                                if (halfPart == 0u)
                                    acc = __fadd_rn(acc, device_native_quantised_contract::singleScaleBlock(
                                        d, ws, __ldg(swigluScales + static_cast<std::size_t>(gIdx) * rowStrideScales + static_cast<std::size_t>(pkt))));
                            };
                            accD(g0, p0);
                            if (live > 1u) accD(g0 + 1u, p1);
                            if (live > 2u) accD(g0 + 2u, p2);
                            if (live > 3u) accD(g0 + 3u, p3);
                            elem = nextElem;
                        }
                    }
                    if (halfPart == 0u)
                    {
                        const unsigned slotCol = sub * 16u + colInSub;
                        scratch.vals4x32[0][part][slotCol] = p0;
                        scratch.vals4x32[1][part][slotCol] = p1;
                        scratch.vals4x32[2][part][slotCol] = p2;
                        scratch.vals4x32[3][part][slotCol] = p3;
                    }
                }
            }
        }
        else if constexpr (CodebookId == nqf::IQ1_S.codebook_id)
        {
            const unsigned col = firstCol + lane;
            const auto dMeta = native_quantised_scale::metadataPlanes(downDesc);
            const bool perBlock = !dMeta.coded();
            auto *wPay4 = reinterpret_cast<uint4 *>(scratch.pay[warp]);
            const auto *wPay16 = reinterpret_cast<const std::uint16_t *>(scratch.pay[warp]);
            const auto fetchPair = [&](int pkt0, int endPkt) __attribute__((always_inline)) -> uint4 {
                if (lane < 12u)
                {
                    const std::size_t off0 = (static_cast<std::size_t>(pkt0) * static_cast<std::size_t>(columns) + firstCol) * 6u;
                    return ldGlobalCsV4(reinterpret_cast<const uint4 *>(downDesc.payload + off0) + lane);
                }
                if (lane < 24u && (pkt0 + 1) < endPkt)
                {
                    const std::size_t off1 = (static_cast<std::size_t>(pkt0 + 1) * static_cast<std::size_t>(columns) + firstCol) * 6u;
                    return ldGlobalCsV4(reinterpret_cast<const uint4 *>(downDesc.payload + off1) + (lane - 12u));
                }
                return make_uint4(0u, 0u, 0u, 0u);
            };
#pragma unroll 1
            for (unsigned wave = 0u; wave < 2u; ++wave)
            {
                const unsigned part = wave * 8u + warp;
                const int firstPkt = static_cast<int>(part) * width;
                const int lastPkt = min(static_cast<int>(packets), firstPkt + width);
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                if (firstPkt < lastPkt)
                {
                    const auto runDownPkt = [&](int pkt, unsigned base16, std::uint16_t dp, std::uint16_t ds) __attribute__((always_inline)) {
                        const std::uint16_t dw0 = wPay16[base16 + lane * 3u + 0u];
                        const std::uint16_t dw1 = wPay16[base16 + lane * 3u + 1u];
                        const std::uint16_t dw2 = wPay16[base16 + lane * 3u + 2u];
                        std::int32_t dw[8];
                        decodeIQ1SPacketWords(dw0, dw1, dw2, iq1Lut, dw);
                        const auto accD = [&](unsigned gIdx, float &acc) __attribute__((always_inline)) {
                            const auto *p = reinterpret_cast<const int4 *>(
                                swigluCodes + static_cast<std::size_t>(gIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u);
                            const int4 lo = __ldg(p), hi = __ldg(p + 1);
                            const float sa = __ldg(swigluScales + static_cast<std::size_t>(gIdx) * rowStrideScales + static_cast<std::size_t>(pkt));
                            constexpr int32_t ones = 0x01010101;
                            const int sum_lo = __dp4a(lo.w, ones, __dp4a(lo.z, ones, __dp4a(lo.y, ones, __dp4a(lo.x, ones, 0))));
                            const int sum_hi = __dp4a(hi.w, ones, __dp4a(hi.z, ones, __dp4a(hi.y, ones, __dp4a(hi.x, ones, 0))));
                            const int dl = __dp4a(lo.w, dw[3], __dp4a(lo.z, dw[2], __dp4a(lo.y, dw[1], __dp4a(lo.x, dw[0], 0))));
                            const int dh = __dp4a(hi.w, dw[7], __dp4a(hi.z, dw[6], __dp4a(hi.y, dw[5], __dp4a(hi.x, dw[4], 0))));
                            acc = __fadd_rn(acc, ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<nqf::IQ1_S.codebook_id>(
                                dl + dh, 0, sa, dp, ds, 0u, sum_lo + sum_hi, sum_lo, sum_hi, 0u, 0, 0, 0, 0));
                        };
                        accD(g0, p0);
                        if (live > 1u) accD(g0 + 1u, p1);
                        if (live > 2u) accD(g0 + 2u, p2);
                        if (live > 3u) accD(g0 + 3u, p3);
                    };
                    if (perBlock)
                    {
                        const auto *dPrim = dMeta.primary;
                        const auto *dSec = static_cast<const std::uint16_t *>(dMeta.secondary);
                        auto fetchPBPair = [&](int pkt0, int endPkt, std::uint32_t &m0, std::uint32_t &m1) __attribute__((always_inline)) {
                            const std::size_t lin0 = static_cast<std::size_t>(pkt0) * static_cast<std::size_t>(columns) + col;
                            m0 = static_cast<std::uint32_t>(ldGlobalCsU16(dPrim + lin0)) |
                                 (static_cast<std::uint32_t>(dSec ? ldGlobalCsU16(dSec + lin0) : 0u) << 16u);
                            if (pkt0 + 1 < endPkt)
                            {
                                const std::size_t lin1 = lin0 + columns;
                                m1 = static_cast<std::uint32_t>(ldGlobalCsU16(dPrim + lin1)) |
                                     (static_cast<std::uint32_t>(dSec ? ldGlobalCsU16(dSec + lin1) : 0u) << 16u);
                            }
                        };
                        uint4 nextPay = fetchPair(firstPkt, lastPkt);
                        std::uint32_t nextM0 = 0u, nextM1 = 0u;
                        fetchPBPair(firstPkt, lastPkt, nextM0, nextM1);
#pragma unroll 1
                        for (int pkt0 = firstPkt; pkt0 < lastPkt; pkt0 += 2)
                        {
                            if (lane < 24u) wPay4[lane] = nextPay;
                            const std::uint32_t curM0 = nextM0, curM1 = nextM1;
                            __syncwarp();
                            if (pkt0 + 2 < lastPkt)
                            {
                                nextPay = fetchPair(pkt0 + 2, lastPkt);
                                fetchPBPair(pkt0 + 2, lastPkt, nextM0, nextM1);
                            }
                            runDownPkt(pkt0, 0u, static_cast<std::uint16_t>(curM0 & 0xffffu), static_cast<std::uint16_t>(curM0 >> 16u));
                            if (pkt0 + 1 < lastPkt)
                                runDownPkt(pkt0 + 1, 96u, static_cast<std::uint16_t>(curM1 & 0xffffu), static_cast<std::uint16_t>(curM1 >> 16u));
                            __syncwarp();
                        }
                    }
                    else
                    {
                        const bool fastCoded = dMeta.coded() && dMeta.superblock_phase == 0u &&
                            ((firstPkt >> 3) == ((lastPkt - 1) >> 3));
                        std::uint32_t dSbD = 0u;
                        if (fastCoded)
                        {
                            const std::size_t sbAddr = static_cast<std::size_t>(firstPkt >> 3) * static_cast<std::size_t>(columns) + col;
                            dSbD = ldGlobalCsU16(static_cast<const std::uint16_t *>(dMeta.secondary) + sbAddr);
                        }
                        uint4 nextPay = fetchPair(firstPkt, lastPkt);
#pragma unroll 1
                        for (int pkt0 = firstPkt; pkt0 < lastPkt; pkt0 += 2)
                        {
                            if (lane < 24u) wPay4[lane] = nextPay;
                            __syncwarp();
                            if (pkt0 + 2 < lastPkt) nextPay = fetchPair(pkt0 + 2, lastPkt);
                            auto doPkt = [&](int pkt, unsigned base16) __attribute__((always_inline)) {
                                const std::uint16_t dw2 = wPay16[base16 + lane * 3u + 2u];
                                const auto dm = fastCoded
                                    ? native_quantised_superblock::decodeSuperblockMetadata<nqf::IQ1_S.codebook_id>(dw2 >> 12u, dSbD)
                                    : native_quantised_scale::loadBlockMetadata<nqf::IQ1_S.codebook_id>(
                                        dMeta, native_quantised_scale::blockMajorAddress(dMeta, pkt, static_cast<int>(col), static_cast<int>(columns)));
                                runDownPkt(pkt, base16, dm.primary, dm.secondary);
                            };
                            doPkt(pkt0, 0u);
                            if (pkt0 + 1 < lastPkt) doPkt(pkt0 + 1, 96u);
                            __syncwarp();
                        }
                    }
                }
                scratch.vals4x32[0][part][lane] = p0;
                scratch.vals4x32[1][part][lane] = p1;
                scratch.vals4x32[2][part][lane] = p2;
                scratch.vals4x32[3][part][lane] = p3;
            }
        }
        else if constexpr (CodebookId == nqf::MXFP4.codebook_id)
        {
            const unsigned col = firstCol + lane;
            const auto *dScales = static_cast<const std::uint8_t *>(downDesc.scales);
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
                    uint4 dpNext = ldGlobalCsV4(reinterpret_cast<const uint4 *>(downDesc.payload) + elem);
                    std::uint8_t dsNext = ldGlobalCsU8(dScales + elem);
#pragma unroll 1
                    for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                    {
                        const uint4 dp = dpNext;
                        const float dws = native_quantised_scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(dsNext));
                        const std::size_t nextElem = elem + columns;
                        if (pkt + 1 < lastPkt)
                        {
                            dpNext = ldGlobalCsV4(reinterpret_cast<const uint4 *>(downDesc.payload) + nextElem);
                            dsNext = ldGlobalCsU8(dScales + nextElem);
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
                        if (live > 1u) accD(g0 + 1u, p1);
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
        }
        else
        {
            const unsigned col = firstCol + lane;
            const auto dMeta = native_quantised_scale::metadataPlanes(downDesc);
#pragma unroll 1
            for (unsigned wave = 0u; wave < 2u; ++wave)
            {
                const unsigned part = wave * 8u + warp;
                const int firstPkt = static_cast<int>(part) * width;
                const int lastPkt = min(static_cast<int>(packets), firstPkt + width);
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                if (firstPkt < lastPkt)
                {
#pragma unroll 1
                    for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
                    {
                        const std::size_t linear = static_cast<std::size_t>(pkt) * static_cast<std::size_t>(columns) + col;
                        const std::uint8_t *dPay = downDesc.payload + linear * kPayloadBytes;
                        const auto dWords = native_quantised_scale::loadBlockMetadata<CodebookId>(
                            dMeta, native_quantised_scale::blockMajorAddress(dMeta, pkt, static_cast<int>(col), static_cast<int>(columns)));
                        std::int32_t dw[8];
                        decode_moe_native_quantised_packet<CodebookId, NativeMoEDotOrder::PartitionPartial>(dPay, dw);
                        const auto accD = [&](unsigned gIdx, float &acc) {
                            const auto *p = reinterpret_cast<const int4 *>(swigluCodes + static_cast<std::size_t>(gIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u);
                            const int4 lo = __ldg(p), hi = __ldg(p + 1);
                            const std::int32_t a4[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                            const float sa = __ldg(swigluScales + static_cast<std::size_t>(gIdx) * rowStrideScales + static_cast<std::size_t>(pkt));
                            acc = __fadd_rn(acc, moe_native_quantised_block_contribution_staged_rn<CodebookId, NativeMoEDotOrder::PartitionPartial>(
                                a4, dw, dPay, dWords, sa, CodebookId));
                        };
                        accD(g0, p0);
                        if (live > 1u) accD(g0 + 1u, p1);
                        if (live > 2u) accD(g0 + 2u, p2);
                        if (live > 3u) accD(g0 + 3u, p3);
                    }
                }
                scratch.vals4x32[0][part][lane] = p0;
                scratch.vals4x32[1][part][lane] = p1;
                scratch.vals4x32[2][part][lane] = p2;
                scratch.vals4x32[3][part][lane] = p3;
            }
        }
        __syncthreads();
        if (warp < live)
        {
            float val = 0.0f;
#pragma unroll
            for (int p = 0; p < 16; ++p)
                val = moe_accumulate_rn(val, scratch.vals4x32[warp][p][lane]);
            const std::size_t gIdx = static_cast<std::size_t>(g0 + warp);
            const unsigned outCol = firstCol + lane;
            output[gIdx * static_cast<std::size_t>(columns) + outCol] =
                Weighted ? moe_weight_route_rn(weights[gIdx], val) : val;
        }
        __syncthreads();
    }

    /**
     * @brief Single-CTA parallel exclusive prefix scan of expert_counts into expert_offsets (+ optional 4-row pass list).
     * @details Runs in ~1.5 us instead of scanning all 256 experts serially on every CTA (~55 us).
     */
    template<bool BuildPassList>
    __device__ __forceinline__ void publishExpertOffsetsAndPasses(
        const NativePrefillPostAttention &a, int slots,
        device_integer_scan::Scratch<cuda_detail::kThreads> &scan)
    {
        const auto &owner = a.ownership;
        int offsetRunning = 0;
        std::uint32_t passRunning = 0u;
#pragma unroll 1
        for (int base = 0; base < owner.experts; base += static_cast<int>(cuda_detail::kThreads))
        {
            const int e = base + static_cast<int>(threadIdx.x);
            const int c = e < owner.experts ? owner.counts[e] : 0;
            if (c < 0) __trap();
            const auto offScanned = llaminar2::device_integer_scan::exclusive(c, scan);
            if (e < owner.experts) owner.runtime->expert_offsets[e] = offsetRunning + offScanned.exclusive;
            offsetRunning += offScanned.total;
            if constexpr (BuildPassList)
            {
                const int passes = c > 0 ? (c + 3) / 4 : 0;
                if (passes > 0x10000) __trap();
                const auto passScanned = llaminar2::device_integer_scan::exclusive(passes, scan);
                if (e < owner.experts && passes > 0)
                {
                    const std::uint32_t maxPasses = a.routed.packed.live.capacity;
                    for (int p = 0; p < passes; ++p)
                    {
                        const std::uint32_t idx = passRunning + static_cast<std::uint32_t>(passScanned.exclusive + p);
                        if (idx >= maxPasses) __trap();
                        a.routed.packed.live.tiles[idx] = (static_cast<std::uint32_t>(e) << 16u) | static_cast<std::uint32_t>(p);
                    }
                }
                passRunning += static_cast<std::uint32_t>(passScanned.total);
            }
        }
        if (offsetRunning > slots) __trap();
        if constexpr (BuildPassList)
            if (threadIdx.x == 0u) *a.routed.packed.live.extent = passRunning;
    }

    /** @brief Unified compact local FFN commit (single code body for tape/non-tape to avoid duplicate HC write codegen). */
    __device__ __forceinline__ void commitServingLocalFFN(const PreweightedFFNCommit &a,
        const int *inverse, const float *compact, unsigned rows, cooperative_groups::grid_group grid,
        DSparkHCTapeView tape)
    {
        const auto width = static_cast<std::size_t>(a.trunk.hidden);
        const auto routeCapacity = static_cast<std::size_t>(rows) * a.topK;
        const bool hasTape = tape.bank != nullptr;
        static_assert(cuda_detail::kThreads == 256u);
        for (auto i = (static_cast<std::size_t>(blockIdx.x) << 8u) | static_cast<std::size_t>(threadIdx.x);
             i < rows * width; i += static_cast<std::size_t>(gridDim.x) << 8u)
        {
            const auto row = i / width, column = i % width;
            const auto *const route = inverse + row * a.topK;
            float routed = 0.0f;
            for (int k = 0; k < a.topK; ++k)
            {
                const int slot = route[k];
                if (slot < -1 || (slot >= 0 && static_cast<std::size_t>(slot) >= routeCapacity)) __trap();
                routed = device_fp32_contract::add(routed,
                    slot < 0 ? 0.0f : compact[static_cast<std::size_t>(slot) * width + column]);
            }
            a.routed[i] = routed;
            const auto combined = a.shared ? __fadd_rn(a.shared[i], routed) : routed;
            a.combined[i] = combined;
            if (hasTape)
                publishDSparkHCTapeColumn(a.trunk, row, static_cast<int>(column), combined, rows, tape);
            else if (a.trunk.output)
                cuda_detail::publishHCColumn(a.trunk, row, static_cast<int>(column), combined);
        }
        grid.sync();
    }

    /** @brief Specialized 2-CTA/SM zero-ABI multi-row serving exact post-attention megakernel. */
    template<std::uint8_t GateUpCB, std::uint8_t DownCB>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    __global__ __launch_bounds__(cuda_detail::kThreads, 2) void servingExactPostAttentionKernel(
#else
    __global__ __launch_bounds__(cuda_detail::kThreads) void servingExactPostAttentionKernel(
#endif
        const __grid_constant__ NativePrefillPostArguments args, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(args.rows.activeRows());
        if (!rows || gridDim.x != servingExactPostBlocks(args, rows, resident)) __trap();
        constexpr bool kUsesIQ1S = (GateUpCB == nqf::IQ1_S.codebook_id || DownCB == nqf::IQ1_S.codebook_id);
        __shared__ ServingExactPostScratch scratch;
        __shared__ alignas(16) std::uint16_t s_iq1[kUsesIQ1S ? 2048u : 1u];
        if constexpr (kUsesIQ1S)
        {
            reinterpret_cast<uint4 *>(s_iq1)[threadIdx.x] =
                reinterpret_cast<const uint4 *>(compact_moe_iq1_grid.words)[threadIdx.x];
            __syncthreads();
        }
        const auto grid = cooperative_groups::this_grid();
        const auto &a = args.compute;

        // 1) Reduced attention HC write, compact inline FFN HC mixer, full-CTA parallel cell-Sinkhorn HC read.
        publishResidentAttentionHC(a.prefix.attention.trunk, rows, grid);
        publishCompactFFNMix(a.prefix.ffnMix, a.prefix.mixBank, rows, scratch.mixQ8, grid);
        for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
        {
            cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                cuda_detail::HCReadSchedule::DecodeIngress>(a.prefix.ffnRead, static_cast<int>(row), scratch.ffnRead);
            __syncthreads();
        }
        grid.sync();

        // 2) Exact BF16 router (256 CTAs at R=1..4 with 4x1, 256+ CTAs at R>4 with 4x2) and scored top-k selection.
        const auto experts = static_cast<unsigned>(a.prefix.routes.selection.experts);
        const auto hidden = static_cast<unsigned>(a.prefix.ffnRead.hidden);
        if (rows <= kServingRouterRows)
        {
            for (auto exp = blockIdx.x; exp < experts; exp += gridDim.x)
            {
                prefill_router::publish<kServingRouterRows, 1u>(
                    a.prefix.ffnRead.output,
                    a.prefix.routerGate + static_cast<std::size_t>(exp) * hidden,
                    a.prefix.routes.logits + exp,
                    hidden, experts, rows, 1u, scratch.router1);
            }
        }
        else
        {
            const auto routerCols = tiles::residentBK64Tiles(experts, kServingRouterExperts);
            const auto routerWork = tiles::residentBK64Tiles(rows, kServingRouterRows) * routerCols;
            for (auto task = blockIdx.x; task < routerWork; task += gridDim.x)
            {
                const auto row = (task / routerCols) * kServingRouterRows;
                const auto exp = (task % routerCols) * kServingRouterExperts;
                prefill_router::publish<kServingRouterRows, kServingRouterExperts>(
                    a.prefix.ffnRead.output + static_cast<std::size_t>(row) * hidden,
                    a.prefix.routerGate + static_cast<std::size_t>(exp) * hidden,
                    a.prefix.routes.logits + static_cast<std::size_t>(row) * experts + exp,
                    hidden, experts, min(rows - row, kServingRouterRows), min(experts - exp, kServingRouterExperts),
                    scratch.router);
            }
        }
        grid.sync();
        publishScoredPostAttentionRoutes(a.prefix.routes, rows, scratch.routing, grid);

        // 3) Zero-ABI inline owner count + fused (1-CTA parallel prefix/pass-list scan + hidden K32 pack) + active-only scatter.
        expert::owner_body::resetResidentOwnerCountsLanes(a.ownership, rows);
        grid.sync();
        expert::owner_body::countResidentOwnerRoutesLanes<true>(a.ownership, rows);
        grid.sync();
        const auto &owner = a.ownership;
        const int slots = static_cast<int>(rows * static_cast<unsigned>(owner.topK));
        if (blockIdx.x == 0u)
            publishExpertOffsetsAndPasses<true>(a, slots, scratch.grouping);
        packResidentExpertHidden(a.prefix.ffnRead.output, a.hiddenCodes, a.hiddenScales, rows,
            hidden, a.scatter.originalToGrouped, static_cast<unsigned>(a.scatter.topK), true);
        grid.sync();
        for (auto e = blockIdx.x; e < static_cast<unsigned>(owner.experts); e += gridDim.x)
        {
            if (!owner.counts[e]) continue;
            if (threadIdx.x == 0u)
                expert::owner_body::publishResidentOwnerDescriptors(owner, e);
            expert::scatterStableExpertRoutePlanes<cuda_detail::kThreads, false, 1>(
                expert::RuntimeExpertRoutePlanes<DeviceMoELayerRuntime>{owner.runtime},
                owner.originalToGrouped, slots, slots, static_cast<int>(e), owner.offsets[e],
                scratch.grouping, [](int, int) { __trap(); });
            __syncthreads();
        }
        grid.sync();

        // 4) Heavy 8-row Q8_0 shared Gate/Up FIRST (zero straggler tail!), overlapped with 4-row routed Gate/Up.
        {
            std::size_t sharedGateJobs = 0u;
            if (a.commit.shared && a.verifierShared.output)
            {
                const unsigned sharedPasses = (rows + kServingSharedRows - 1u) / kServingSharedRows;
                const unsigned sharedGateStripes = static_cast<unsigned>(a.verifierShared.up.n) / kServingGateStripe;
                sharedGateJobs = static_cast<std::size_t>(sharedPasses) * sharedGateStripes;
#pragma unroll 1
                for (std::size_t sJob = blockIdx.x; sJob < sharedGateJobs; sJob += gridDim.x)
                {
                    const unsigned firstCol = static_cast<unsigned>(sJob / sharedPasses) * kServingGateStripe;
                    const unsigned passIdx = static_cast<unsigned>(sJob % sharedPasses);
                    const unsigned r0 = passIdx * kServingSharedRows;
                    const unsigned rem = rows - r0;
                    const unsigned live = rem < kServingSharedRows ? rem : kServingSharedRows;
                    runSharedQ8GateUpTile32(a.verifierShared.gate, a.verifierShared.up,
                        a.hiddenCodes, a.hiddenScales,
                        hidden, static_cast<unsigned>(a.verifierShared.up.n),
                        firstCol, a.verifierShared.operandLimit,
                        r0, live, a.verifierShared.codes, a.verifierShared.scales, scratch.gateUp);
                }
            }
            const auto &gate = a.routed.packed.gateUp;
            const unsigned numPasses = *a.routed.packed.live.extent;
            const unsigned topK = static_cast<unsigned>(owner.topK);
            const unsigned routedGateStripes = static_cast<unsigned>(gate.columns) / kServingGateStripe;
            const std::size_t routedGateJobs = static_cast<std::size_t>(numPasses) * routedGateStripes;
            const unsigned lead = static_cast<unsigned>(sharedGateJobs % gridDim.x);
            const unsigned first = blockIdx.x >= lead ? blockIdx.x - lead : blockIdx.x + gridDim.x - lead;
#pragma unroll 1
            for (std::size_t job = first; job < routedGateJobs; job += gridDim.x)
            {
                const unsigned passIdx = static_cast<unsigned>(job / routedGateStripes);
                const unsigned firstCol = static_cast<unsigned>(job % routedGateStripes) * kServingGateStripe;
                const std::uint32_t entry = a.routed.packed.live.tiles[passIdx];
                const int exp = static_cast<int>(entry >> 16u);
                const unsigned localPass = entry & 0xffffu;
                const unsigned g0 = static_cast<unsigned>(owner.offsets[exp]) + localPass * 4u;
                const unsigned rem = static_cast<unsigned>(owner.counts[exp]) - localPass * 4u;
                const unsigned live = rem < 4u ? rem : 4u;
                const unsigned r0 = static_cast<unsigned>(owner.slots[g0]) / topK;
                const unsigned r1 = live > 1u ? static_cast<unsigned>(owner.slots[g0 + 1u]) / topK : r0;
                const unsigned r2 = live > 2u ? static_cast<unsigned>(owner.slots[g0 + 2u]) / topK : r0;
                const unsigned r3 = live > 3u ? static_cast<unsigned>(owner.slots[g0 + 3u]) / topK : r0;
                runMultiRowGateUpTile<GateUpCB>(gate.gate[exp], gate.up[exp],
                    gate.hiddenCodes, gate.hiddenScales,
                    static_cast<unsigned>(gate.reduction), static_cast<unsigned>(gate.columns),
                    firstCol, gate.operandLimit, r0, r1, r2, r3, g0, live,
                    gate.swigluCodes, gate.swigluScales, scratch.gateUp, s_iq1);
            }
        }
        grid.sync();

        // 5) Heavy 8-row Q8_0 shared Down FIRST (256 CTAs), overlapped with 32-col 4-row routed Down.
        {
            std::size_t sharedDownJobs = 0u;
            if (a.commit.shared && a.verifierShared.output)
            {
                const unsigned sharedPasses = (rows + kServingSharedRows - 1u) / kServingSharedRows;
                const unsigned sharedDownStripes = hidden / kServingSharedDownStripe;
                sharedDownJobs = static_cast<std::size_t>(sharedPasses) * sharedDownStripes;
#pragma unroll 1
                for (std::size_t sJob = blockIdx.x; sJob < sharedDownJobs; sJob += gridDim.x)
                {
                    const unsigned firstCol = static_cast<unsigned>(sJob / sharedPasses) * kServingSharedDownStripe;
                    const unsigned passIdx = static_cast<unsigned>(sJob % sharedPasses);
                    const unsigned r0 = passIdx * kServingSharedRows;
                    const unsigned rem = rows - r0;
                    const unsigned live = rem < kServingSharedRows ? rem : kServingSharedRows;
                    runSharedQ8DownTile16(a.verifierShared.down,
                        a.verifierShared.codes, a.verifierShared.scales, a.verifierShared.output,
                        static_cast<unsigned>(a.verifierShared.up.n), hidden,
                        firstCol, r0, live, scratch.down);
                }
            }
            const auto &down = a.routed.packed.down;
            const unsigned numPasses = *a.routed.packed.live.extent;
            const unsigned routedDownStripes = static_cast<unsigned>(down.columns) / kServingDownStripe;
            const std::size_t routedDownJobs = static_cast<std::size_t>(numPasses) * routedDownStripes;
            const unsigned lead = static_cast<unsigned>(sharedDownJobs % gridDim.x);
            const unsigned first = blockIdx.x >= lead ? blockIdx.x - lead : blockIdx.x + gridDim.x - lead;
#pragma unroll 1
            for (std::size_t job = first; job < routedDownJobs; job += gridDim.x)
            {
                const unsigned passIdx = static_cast<unsigned>(job / routedDownStripes);
                const unsigned firstCol = static_cast<unsigned>(job % routedDownStripes) * kServingDownStripe;
                const std::uint32_t entry = a.routed.packed.live.tiles[passIdx];
                const int exp = static_cast<int>(entry >> 16u);
                const unsigned localPass = entry & 0xffffu;
                const unsigned g0 = static_cast<unsigned>(owner.offsets[exp]) + localPass * 4u;
                const unsigned rem = static_cast<unsigned>(owner.counts[exp]) - localPass * 4u;
                const unsigned live = rem < 4u ? rem : 4u;
                runMultiRowDownTile<DownCB, true>(down.down[exp],
                    down.swigluCodes, down.swigluScales, down.weights, down.output,
                    static_cast<unsigned>(down.reduction), static_cast<unsigned>(down.columns),
                    firstCol, g0, live, scratch.down, s_iq1);
            }
        }
        grid.sync();

        // 6) Compact local FFN commit (+ optional DSpark HC tape).
        commitServingLocalFFN(a.commit, a.scatter.originalToGrouped, a.scatter.compactOutput, rows, grid, a.dsparkTape);
    }

    /** @brief Codebook family partitions covering 100% of all 19 physical NativeQuantised decoders (all 23 GGUF quants). */
    enum class ServingCodebookFamily : std::uint8_t { Q, IQ };

    inline constexpr std::uint32_t kQFamilyMask =
        (1u << 0u)  | // Q4_0
        (1u << 5u)  | // Q4_1 / Q4_K
        (1u << 6u)  | // Q5_0
        (1u << 7u)  | // Q5_1 / Q5_K
        (1u << 8u)  | // Q6_K
        (1u << 9u)  | // Q3_K
        (1u << 10u) | // Q2_K
        (1u << 19u) | // Q8_0 / Q8_1 / Q8_K
        (1u << 26u);  // Q2_0

    inline constexpr std::uint32_t kIQFamilyMask =
        (1u << 4u)  | // IQ4_NL
        (1u << 8u)  | // Q6_K (common down/shared companion in IQ models)
        (1u << 10u) | // Q2_K (common down companion in IQ1/IQ2 models)
        (1u << 11u) | // IQ3_S
        (1u << 12u) | // IQ3_XXS
        (1u << 13u) | // IQ2_S
        (1u << 14u) | // IQ2_XS
        (1u << 15u) | // IQ2_XXS
        (1u << 16u) | // IQ1_S
        (1u << 17u) | // IQ1_M
        (1u << 19u) | // Q8_0 / Q8_1 / Q8_K (common shared companion in IQ models)
        (1u << 24u) | // IQ4_XS
        (1u << 25u);  // MXFP4

    static_assert((kQFamilyMask | kIQFamilyMask) == ::llaminar2::kNativeQuantisedPhysicalCodebooks,
        "Serving multi-row codebook families must cover 100% of all physical NativeQuantised decoders");

    /** @brief Exact 4-row packet-range accumulation for one compile-time codebook (0-ULP bit-exact with serial M=1). */
    template<std::uint8_t CodebookId>
    __device__ __forceinline__ void accumulateMultiRowMatrixCB(
        const DeviceNativeQuantisedMatrixDesc &desc,
        const std::int8_t *codes,
        const float *scales,
        unsigned reduction,
        unsigned columns,
        unsigned col,
        int firstPkt,
        int lastPkt,
        unsigned r0, unsigned r1, unsigned r2, unsigned r3,
        unsigned live,
        float &p0, float &p1, float &p2, float &p3)
    {
        constexpr std::size_t kPayloadBytes = ::llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>::payload_bytes;
        if (!native_quantised_desc_shape_ok<CodebookId>(desc, static_cast<int>(columns), static_cast<int>(reduction)))
            __trap();
        const unsigned packets = reduction / 32u;
        const std::size_t rowStrideCodes = static_cast<std::size_t>(reduction);
        const std::size_t rowStrideScales = static_cast<std::size_t>(packets);
        const auto meta = native_quantised_scale::metadataPlanes(desc);
#pragma unroll 1
        for (int pkt = firstPkt; pkt < lastPkt; ++pkt)
        {
            const std::size_t linear = static_cast<std::size_t>(pkt) * static_cast<std::size_t>(columns) + col;
            const std::uint8_t *pay = desc.payload + linear * kPayloadBytes;
            const auto words = native_quantised_scale::loadBlockMetadata<CodebookId>(
                meta, native_quantised_scale::blockMajorAddress(meta, pkt, static_cast<int>(col), static_cast<int>(columns)));
            std::int32_t w[8];
            decode_moe_native_quantised_packet<CodebookId, NativeMoEDotOrder::PartitionPartial>(pay, w);
            const auto acc = [&](unsigned rowIdx, float &sum) {
                const auto *p = reinterpret_cast<const int4 *>(codes + static_cast<std::size_t>(rowIdx) * rowStrideCodes + static_cast<std::size_t>(pkt) * 32u);
                const int4 lo = __ldg(p), hi = __ldg(p + 1);
                const std::int32_t a4[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                const float sa = __ldg(scales + static_cast<std::size_t>(rowIdx) * rowStrideScales + static_cast<std::size_t>(pkt));
                sum = __fadd_rn(sum, moe_native_quantised_block_contribution_staged_rn<CodebookId, NativeMoEDotOrder::PartitionPartial>(
                    a4, w, pay, words, sa, CodebookId));
            };
            acc(r0, p0);
            if (live > 1u) acc(r1, p1);
            if (live > 2u) acc(r2, p2);
            if (live > 3u) acc(r3, p3);
        }
    }

    /** @brief Family-dispatched 4-row packet accumulation (dispatches once per tile outside the K loop). */
    template<ServingCodebookFamily Family>
    __device__ __forceinline__ void accumulateMultiRowMatrixFamily(
        const DeviceNativeQuantisedMatrixDesc &desc,
        const std::int8_t *codes,
        const float *scales,
        unsigned reduction,
        unsigned columns,
        unsigned col,
        int firstPkt,
        int lastPkt,
        unsigned r0, unsigned r1, unsigned r2, unsigned r3,
        unsigned live,
        float &p0, float &p1, float &p2, float &p3)
    {
        if constexpr (Family == ServingCodebookFamily::Q)
        {
            switch (desc.codebook_id)
            {
            case 0u:  accumulateMultiRowMatrixCB<0u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 5u:  accumulateMultiRowMatrixCB<5u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 6u:  accumulateMultiRowMatrixCB<6u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 7u:  accumulateMultiRowMatrixCB<7u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 8u:  accumulateMultiRowMatrixCB<8u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 9u:  accumulateMultiRowMatrixCB<9u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 10u: accumulateMultiRowMatrixCB<10u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 19u: accumulateMultiRowMatrixCB<19u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 26u: accumulateMultiRowMatrixCB<26u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            default: __trap();
            }
        }
        else
        {
            switch (desc.codebook_id)
            {
            case 4u:  accumulateMultiRowMatrixCB<4u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 8u:  accumulateMultiRowMatrixCB<8u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 10u: accumulateMultiRowMatrixCB<10u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 11u: accumulateMultiRowMatrixCB<11u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 12u: accumulateMultiRowMatrixCB<12u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 13u: accumulateMultiRowMatrixCB<13u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 14u: accumulateMultiRowMatrixCB<14u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 15u: accumulateMultiRowMatrixCB<15u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 16u: accumulateMultiRowMatrixCB<16u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 17u: accumulateMultiRowMatrixCB<17u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 19u: accumulateMultiRowMatrixCB<19u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 24u: accumulateMultiRowMatrixCB<24u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            case 25u: accumulateMultiRowMatrixCB<25u>(desc, codes, scales, reduction, columns, col, firstPkt, lastPkt, r0, r1, r2, r3, live, p0, p1, p2, p3); return;
            default: __trap();
            }
        }
    }

    /** @brief Exact 16-partition multi-row Gate/Up tile for any codebook pair inside @p Family (including mixed gate/up). */
    template<ServingCodebookFamily Family>
    __device__ __forceinline__ void runMultiRowGateUpFamilyTile(
        const DeviceNativeQuantisedMatrixDesc &gateDesc,
        const DeviceNativeQuantisedMatrixDesc &upDesc,
        const std::int8_t *hiddenCodes,
        const float *hiddenScales,
        unsigned reduction,
        unsigned columns,
        unsigned firstCol,
        float operandLimit,
        unsigned r0, unsigned r1, unsigned r2, unsigned r3,
        unsigned g0,
        unsigned live,
        std::int8_t *swigluCodes,
        float *swigluScales,
        ServingExactPostScratch::GateUpParts &scratch)
    {
        if (gateDesc.codebook_id == nqf::Q8_0.codebook_id && upDesc.codebook_id == nqf::Q8_0.codebook_id)
        {
            runMultiRowGateUpTile<nqf::Q8_0.codebook_id>(gateDesc, upDesc, hiddenCodes, hiddenScales,
                reduction, columns, firstCol, operandLimit, r0, r1, r2, r3, g0, live, swigluCodes, swigluScales, scratch);
            return;
        }
        constexpr int parts = CUDAMoEBatchInvariantPolicy::gate_up_k_partitions;
        static_assert(parts == 16);
        const unsigned packets = reduction / 32u;
        const int width = static_cast<int>((packets + static_cast<unsigned>(parts) - 1u) / static_cast<unsigned>(parts));
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x >> 5u;
        const unsigned col = firstCol + lane;

        float gSum = 0.0f, uSum = 0.0f;
#pragma unroll 1
        for (int base = 0; base < parts; base += 8)
        {
            const int part = base + static_cast<int>(warp);
            const int firstPkt = part * width;
            const int lastPkt = min(static_cast<int>(packets), firstPkt + width);
#pragma unroll 1
            for (unsigned gu = 0u; gu < 2u; ++gu)
            {
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                if (part < parts && firstPkt < lastPkt)
                    accumulateMultiRowMatrixFamily<Family>(gu == 0u ? gateDesc : upDesc,
                        hiddenCodes, hiddenScales, reduction, columns, col, firstPkt, lastPkt,
                        r0, r1, r2, r3, live, p0, p1, p2, p3);
                auto &dst = gu == 0u ? scratch.gate : scratch.up;
                dst[0][warp][lane] = p0;
                dst[1][warp][lane] = p1;
                dst[2][warp][lane] = p2;
                dst[3][warp][lane] = p3;
            }
            __syncthreads();
            if (warp < live)
            {
                const int count = min(parts - base, 8);
#pragma unroll 1
                for (int p = 0; p < count; ++p)
                {
                    gSum = moe_accumulate_rn(gSum, scratch.gate[warp][p][lane]);
                    uSum = moe_accumulate_rn(uSum, scratch.up[warp][p][lane]);
                }
            }
            __syncthreads();
        }
        if (warp < live)
        {
            const std::size_t gIdx = static_cast<std::size_t>(g0 + warp);
            const std::size_t outOff = gIdx * static_cast<std::size_t>(columns) + firstCol;
            expert::publishExpertDecodeSwiGLUK32(gSum, uSum,
                swigluCodes + outOff, swigluScales + outOff / 32u,
                lane, operandLimit);
        }
        __syncthreads();
    }

    /** @brief Exact 16-partition multi-row Down tile for any codebook inside @p Family (1 barrier/tile). */
    template<ServingCodebookFamily Family>
    __device__ __forceinline__ void runMultiRowDownFamilyTile(
        const DeviceNativeQuantisedMatrixDesc &downDesc,
        const std::int8_t *swigluCodes,
        const float *swigluScales,
        const float *weights,
        float *output,
        unsigned reduction,
        unsigned columns,
        unsigned firstCol,
        unsigned g0,
        unsigned live,
        ServingExactPostScratch::DownParts &scratch)
    {
        if (downDesc.codebook_id == nqf::Q8_0.codebook_id)
        {
            if (weights)
                runMultiRowDownTile<nqf::Q8_0.codebook_id, true>(downDesc, swigluCodes, swigluScales, weights, output,
                    reduction, columns, firstCol, g0, live, scratch);
            else
                runMultiRowDownTile<nqf::Q8_0.codebook_id, false>(downDesc, swigluCodes, swigluScales, nullptr, output,
                    reduction, columns, firstCol, g0, live, scratch);
            return;
        }
        constexpr int parts = CUDAMoEBatchInvariantPolicy::down_k_partitions;
        static_assert(parts == 16);
        const unsigned packets = reduction / 32u;
        const int width = static_cast<int>((packets + static_cast<unsigned>(parts) - 1u) / static_cast<unsigned>(parts));
        const unsigned warp = threadIdx.x >> 5u;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned col = firstCol + lane;
#pragma unroll 1
        for (unsigned wave = 0u; wave < 2u; ++wave)
        {
            const unsigned part = wave * 8u + warp;
            const int firstPkt = static_cast<int>(part) * width;
            const int lastPkt = min(static_cast<int>(packets), firstPkt + width);
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            if (firstPkt < lastPkt)
                accumulateMultiRowMatrixFamily<Family>(downDesc, swigluCodes, swigluScales,
                    reduction, columns, col, firstPkt, lastPkt,
                    g0, g0 + 1u, g0 + 2u, g0 + 3u, live, p0, p1, p2, p3);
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
            output[gIdx * static_cast<std::size_t>(columns) + col] =
                weights ? moe_weight_route_rn(weights[gIdx], val) : val;
        }
        __syncthreads();
    }

    /**
     * @brief Zero-ABI full 4-row multi-row serving post-attention megakernel for any quant/mix inside @p Family.
     * @details Covers all 23 GGUF quant formats (all 19 physical NativeQuantised decoders) across Q-family and
     *          IQ-family with full 4-row weight reuse for both routed and quantized shared experts, keeping
     *          one shared decoder instantiation per family so .text stays well under budget with 0 private memory.
     */
    template<ServingCodebookFamily Family>
    __global__ __launch_bounds__(cuda_detail::kThreads) void servingExactPostAttentionFamilyKernel(
        const __grid_constant__ NativePrefillPostArguments args, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(args.rows.activeRows());
        if (!rows || gridDim.x != servingExactPostBlocks(args, rows, resident)) __trap();
        __shared__ ServingExactPostScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        const auto &a = args.compute;

        publishResidentAttentionHC(a.prefix.attention.trunk, rows, grid);
        publishCompactFFNMix(a.prefix.ffnMix, a.prefix.mixBank, rows, scratch.mixQ8, grid);
        for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
        {
            cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                cuda_detail::HCReadSchedule::DecodeIngress>(a.prefix.ffnRead, static_cast<int>(row), scratch.ffnRead);
            __syncthreads();
        }
        grid.sync();

        const auto experts = static_cast<unsigned>(a.prefix.routes.selection.experts);
        const auto hidden = static_cast<unsigned>(a.prefix.ffnRead.hidden);
        const auto routerCols = tiles::residentBK64Tiles(experts, kServingRouterExperts);
        const auto routerWork = tiles::residentBK64Tiles(rows, kServingRouterRows) * routerCols;
        for (auto task = blockIdx.x; task < routerWork; task += gridDim.x)
        {
            const auto row = (task / routerCols) * kServingRouterRows;
            const auto exp = (task % routerCols) * kServingRouterExperts;
            prefill_router::publish<kServingRouterRows, kServingRouterExperts>(
                a.prefix.ffnRead.output + static_cast<std::size_t>(row) * hidden,
                a.prefix.routerGate + static_cast<std::size_t>(exp) * hidden,
                a.prefix.routes.logits + static_cast<std::size_t>(row) * experts + exp,
                hidden, experts, min(rows - row, kServingRouterRows), min(experts - exp, kServingRouterExperts),
                scratch.router);
        }
        grid.sync();
        publishScoredPostAttentionRoutes(a.prefix.routes, rows, scratch.routing, grid);

        expert::owner_body::resetResidentOwnerCountsLanes(a.ownership, rows);
        grid.sync();
        expert::owner_body::countResidentOwnerRoutesLanes<true>(a.ownership, rows);
        grid.sync();
        const auto &owner = a.ownership;
        const int slots = static_cast<int>(rows * static_cast<unsigned>(owner.topK));
        if (blockIdx.x == 0u)
            publishExpertOffsetsAndPasses<true>(a, slots, scratch.grouping);
        packResidentExpertHidden(a.prefix.ffnRead.output, a.hiddenCodes, a.hiddenScales, rows,
            hidden, a.scatter.originalToGrouped, static_cast<unsigned>(a.scatter.topK), true);
        grid.sync();
        for (auto e = blockIdx.x; e < static_cast<unsigned>(owner.experts); e += gridDim.x)
        {
            if (!owner.counts[e]) continue;
            if (threadIdx.x == 0u)
                expert::owner_body::publishResidentOwnerDescriptors(owner, e);
            expert::scatterStableExpertRoutePlanes<cuda_detail::kThreads, false, 1>(
                expert::RuntimeExpertRoutePlanes<DeviceMoELayerRuntime>{owner.runtime},
                owner.originalToGrouped, slots, slots, static_cast<int>(e), owner.offsets[e],
                scratch.grouping, [](int, int) { __trap(); });
            __syncthreads();
        }
        grid.sync();

        const bool hasShared = a.commit.shared && a.verifierShared.output;
        const unsigned numPasses = *a.routed.packed.live.extent;
        const unsigned topK = static_cast<unsigned>(owner.topK);
        const unsigned sharedPasses = hasShared ? (rows + 3u) / 4u : 0u;
        {
            const auto &gate = a.routed.packed.gateUp;
            const unsigned routedStripes = static_cast<unsigned>(gate.columns) / kServingGateStripe;
            const std::size_t routedJobs = static_cast<std::size_t>(numPasses) * routedStripes;
            const unsigned sharedStripes = hasShared ? static_cast<unsigned>(a.verifierShared.up.n) / kServingGateStripe : 0u;
            const std::size_t sharedJobs = static_cast<std::size_t>(sharedPasses) * sharedStripes;
#pragma unroll 1
            for (std::size_t job = blockIdx.x; job < routedJobs + sharedJobs; job += gridDim.x)
            {
                const bool isRouted = job < routedJobs;
                unsigned firstCol, r0, r1, r2, r3, g0, live, red, cols;
                float opLim;
                const DeviceNativeQuantisedMatrixDesc *gDesc, *uDesc;
                const std::int8_t *hCodes;
                const float *hScales;
                std::int8_t *swCodes;
                float *swScales;
                if (isRouted)
                {
                    const unsigned passIdx = static_cast<unsigned>(job / routedStripes);
                    firstCol = static_cast<unsigned>(job % routedStripes) * kServingGateStripe;
                    const std::uint32_t entry = a.routed.packed.live.tiles[passIdx];
                    const int exp = static_cast<int>(entry >> 16u);
                    const unsigned localPass = entry & 0xffffu;
                    g0 = static_cast<unsigned>(owner.offsets[exp]) + localPass * 4u;
                    const unsigned rem = static_cast<unsigned>(owner.counts[exp]) - localPass * 4u;
                    live = rem < 4u ? rem : 4u;
                    r0 = static_cast<unsigned>(owner.slots[g0]) / topK;
                    r1 = live > 1u ? static_cast<unsigned>(owner.slots[g0 + 1u]) / topK : r0;
                    r2 = live > 2u ? static_cast<unsigned>(owner.slots[g0 + 2u]) / topK : r0;
                    r3 = live > 3u ? static_cast<unsigned>(owner.slots[g0 + 3u]) / topK : r0;
                    gDesc = &gate.gate[exp];
                    uDesc = &gate.up[exp];
                    hCodes = gate.hiddenCodes;
                    hScales = gate.hiddenScales;
                    red = static_cast<unsigned>(gate.reduction);
                    cols = static_cast<unsigned>(gate.columns);
                    opLim = gate.operandLimit;
                    swCodes = gate.swigluCodes;
                    swScales = gate.swigluScales;
                }
                else
                {
                    const std::size_t sJob = job - routedJobs;
                    const unsigned passIdx = static_cast<unsigned>(sJob / sharedStripes);
                    firstCol = static_cast<unsigned>(sJob % sharedStripes) * kServingGateStripe;
                    r0 = passIdx * 4u;
                    const unsigned rem = rows - r0;
                    live = rem < 4u ? rem : 4u;
                    r1 = r0 + 1u; r2 = r0 + 2u; r3 = r0 + 3u; g0 = r0;
                    gDesc = &a.verifierShared.gate;
                    uDesc = &a.verifierShared.up;
                    hCodes = a.hiddenCodes;
                    hScales = a.hiddenScales;
                    red = hidden;
                    cols = static_cast<unsigned>(a.verifierShared.up.n);
                    opLim = a.verifierShared.operandLimit;
                    swCodes = a.verifierShared.codes;
                    swScales = a.verifierShared.scales;
                }
                runMultiRowGateUpFamilyTile<Family>(*gDesc, *uDesc, hCodes, hScales, red, cols,
                    firstCol, opLim, r0, r1, r2, r3, g0, live, swCodes, swScales, scratch.gateUp);
            }
        }
        grid.sync();

        {
            const auto &down = a.routed.packed.down;
            const unsigned routedStripes = static_cast<unsigned>(down.columns) / kServingDownStripe;
            const std::size_t routedJobs = static_cast<std::size_t>(numPasses) * routedStripes;
            const unsigned sharedStripes = hasShared ? hidden / kServingDownStripe : 0u;
            const std::size_t sharedJobs = static_cast<std::size_t>(sharedPasses) * sharedStripes;
#pragma unroll 1
            for (std::size_t job = blockIdx.x; job < routedJobs + sharedJobs; job += gridDim.x)
            {
                const bool isRouted = job < routedJobs;
                unsigned firstCol, g0, live, red, cols;
                const DeviceNativeQuantisedMatrixDesc *dDesc;
                const std::int8_t *swCodes;
                const float *swScales, *wts;
                float *outPtr;
                if (isRouted)
                {
                    const unsigned passIdx = static_cast<unsigned>(job / routedStripes);
                    firstCol = static_cast<unsigned>(job % routedStripes) * kServingDownStripe;
                    const std::uint32_t entry = a.routed.packed.live.tiles[passIdx];
                    const int exp = static_cast<int>(entry >> 16u);
                    const unsigned localPass = entry & 0xffffu;
                    g0 = static_cast<unsigned>(owner.offsets[exp]) + localPass * 4u;
                    const unsigned rem = static_cast<unsigned>(owner.counts[exp]) - localPass * 4u;
                    live = rem < 4u ? rem : 4u;
                    dDesc = &down.down[exp];
                    swCodes = down.swigluCodes;
                    swScales = down.swigluScales;
                    wts = down.weights;
                    outPtr = down.output;
                    red = static_cast<unsigned>(down.reduction);
                    cols = static_cast<unsigned>(down.columns);
                }
                else
                {
                    const std::size_t sJob = job - routedJobs;
                    const unsigned passIdx = static_cast<unsigned>(sJob / sharedStripes);
                    firstCol = static_cast<unsigned>(sJob % sharedStripes) * kServingDownStripe;
                    g0 = passIdx * 4u;
                    const unsigned rem = rows - g0;
                    live = rem < 4u ? rem : 4u;
                    dDesc = &a.verifierShared.down;
                    swCodes = a.verifierShared.codes;
                    swScales = a.verifierShared.scales;
                    wts = nullptr;
                    outPtr = a.verifierShared.output;
                    red = static_cast<unsigned>(a.verifierShared.up.n);
                    cols = hidden;
                }
                runMultiRowDownFamilyTile<Family>(*dDesc, swCodes, swScales, wts, outPtr, red, cols,
                    firstCol, g0, live, scratch.down);
            }
        }
        grid.sync();

        commitServingLocalFFN(a.commit, a.scatter.originalToGrouped, a.scatter.compactOutput, rows, grid, a.dsparkTape);
    }

    /**
     * @brief Slim-SMEM all-codebook generic serving exact post-attention megakernel.
     * @tparam AllMixCodebooks False for Q8_0/F32/BF16/F16 mixer (0 dynamic SMEM); true for arbitrary packed mixer.
     * @details Retires the legacy single-GPU `nativePrefillPostAttentionKernel` fallback completely: covers all 23x23
     *          routed codebooks (uniform or heterogeneous), any shared expert (NativeQuantised or floating BF16/FP16/FP32),
     *          and arbitrary directory capacity while keeping fast HC read, fast 4x2 router, and fast active-only scatter.
     */
    template<bool AllMixCodebooks>
    __global__ __launch_bounds__(cuda_detail::kThreads) void servingExactPostAttentionGenericKernel(
        const __grid_constant__ NativePrefillPostArguments args, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(args.rows.activeRows());
        if (!rows || gridDim.x != servingExactPostBlocks(args, rows, resident)) __trap();
        __shared__ ServingExactPostGenericScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        const auto &a = args.compute;

        publishResidentAttentionHC(a.prefix.attention.trunk, rows, grid);
        if constexpr (AllMixCodebooks)
        {
            extern __shared__ __align__(16) std::uint8_t mixDynShared[];
            wave::publishResidentProjectionWave<tiles::ResidentBK64TileDomain::AllCodebooks, false,
                wave::ResidentFloatingTileForm::CompactWarpColumn>(a.prefix.ffnMix, a.prefix.mixBank, rows,
                *reinterpret_cast<wave::ResidentProjectionScratch *>(mixDynShared), grid);
        }
        else
        {
            verifier_rows::publishQ8OrFloat<true>(a.prefix.ffnMix, a.prefix.mixBank, rows, scratch.mixQ8, grid);
        }
        for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
        {
            cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                cuda_detail::HCReadSchedule::DecodeIngress>(a.prefix.ffnRead, static_cast<int>(row), scratch.ffnRead);
            __syncthreads();
        }
        grid.sync();

        const auto experts = static_cast<unsigned>(a.prefix.routes.selection.experts);
        const auto hidden = static_cast<unsigned>(a.prefix.ffnRead.hidden);
        const auto routerCols = tiles::residentBK64Tiles(experts, kServingRouterExperts);
        const auto routerWork = tiles::residentBK64Tiles(rows, kServingRouterRows) * routerCols;
        for (auto task = blockIdx.x; task < routerWork; task += gridDim.x)
        {
            const auto row = (task / routerCols) * kServingRouterRows;
            const auto exp = (task % routerCols) * kServingRouterExperts;
            prefill_router::publish<kServingRouterRows, kServingRouterExperts>(
                a.prefix.ffnRead.output + static_cast<std::size_t>(row) * hidden,
                a.prefix.routerGate + static_cast<std::size_t>(exp) * hidden,
                a.prefix.routes.logits + static_cast<std::size_t>(row) * experts + exp,
                hidden, experts, min(rows - row, kServingRouterRows), min(experts - exp, kServingRouterExperts),
                scratch.router);
        }
        grid.sync();
        publishScoredPostAttentionRoutes(a.prefix.routes, rows, scratch.routing, grid);

        expert::owner_body::resetResidentOwnerCountsLanes(a.ownership, rows);
        grid.sync();
        expert::owner_body::countResidentOwnerRoutesLanes<true>(a.ownership, rows);
        grid.sync();
        const auto &owner = a.ownership;
        const int slots = static_cast<int>(rows * static_cast<unsigned>(owner.topK));
        if (blockIdx.x == 0u)
            publishExpertOffsetsAndPasses<false>(a, slots, scratch.grouping);
        packResidentExpertHidden(a.prefix.ffnRead.output, a.hiddenCodes, a.hiddenScales, rows,
            hidden, a.scatter.originalToGrouped, static_cast<unsigned>(a.scatter.topK), true);
        grid.sync();
        for (auto e = blockIdx.x; e < static_cast<unsigned>(owner.experts); e += gridDim.x)
        {
            if (!owner.counts[e]) continue;
            if (threadIdx.x == 0u)
                expert::owner_body::publishResidentOwnerDescriptors(owner, e);
            expert::scatterStableExpertRoutePlanes<cuda_detail::kThreads, false, 1>(
                expert::RuntimeExpertRoutePlanes<DeviceMoELayerRuntime>{owner.runtime},
                owner.originalToGrouped, slots, slots, static_cast<int>(e), owner.offsets[e],
                scratch.grouping, [](int, int) { __trap(); });
            __syncthreads();
        }
        grid.sync();

        publishOrderedLocalRouted(a.routed.packed,
            {owner.ids, owner.slots, owner.originalToGrouped, owner.experts, owner.topK, false},
            rows, scratch.routedDecode, grid);

        if (a.commit.shared && a.verifierShared.output)
        {
            if (a.verifierShared.floating())
            {
                publishFloatingVerifierShared<true>(a.verifierShared, a.prefix.ffnRead.output, rows, grid);
            }
            else
            {
                constexpr unsigned stripe = expert::kResidentExpertDecodeColumns;
                const auto &s = a.verifierShared;
                const unsigned sGateStripes = static_cast<unsigned>(s.up.n) / stripe;
                const unsigned sDownStripes = hidden / stripe;
                const unsigned hPackets = hidden / stripe;
                const unsigned swPackets = static_cast<unsigned>(s.up.n) / stripe;
                for (std::size_t job = blockIdx.x; job < static_cast<std::size_t>(rows) * sGateStripes; job += gridDim.x)
                {
                    const auto row = static_cast<std::size_t>(job / sGateStripes);
                    const int firstCol = static_cast<int>((job % sGateStripes) * stripe);
                    expert::publishResidentPackedExpertDecodeGateUpTile(s.gate, s.up,
                        a.hiddenCodes + row * hidden, a.hiddenScales + row * hPackets,
                        firstCol, s.operandLimit,
                        s.codes + row * s.up.n, s.scales + row * swPackets, scratch.routedDecode);
                }
                grid.sync();
                for (std::size_t job = blockIdx.x; job < static_cast<std::size_t>(rows) * sDownStripes; job += gridDim.x)
                {
                    const auto row = static_cast<std::size_t>(job / sDownStripes);
                    const int firstCol = static_cast<int>((job % sDownStripes) * stripe);
                    expert::publishResidentPackedExpertDecodeDownTile(s.down,
                        s.codes + row * s.up.n, s.scales + row * swPackets,
                        firstCol, expert::ResidentExpertDecodeDownPublication::UnweightedPartial,
                        0.0f, s.output + row * hidden, scratch.routedDecode);
                }
                grid.sync();
            }
        }

        commitServingLocalFFN(a.commit, a.scatter.originalToGrouped, a.scatter.compactOutput, rows, grid, a.dsparkTape);
    }
} // namespace

    __host__ __device__ unsigned servingExactPostBlocks(
        const NativePrefillPostArguments &args, unsigned rows, unsigned resident)
    {
        const auto &a = args.compute;
        const auto hidden = static_cast<unsigned>(a.prefix.ffnRead.hidden);
        const auto hc = tiles::residentBK64Tiles(rows * hidden, cuda_detail::kThreads);
        const auto mix = verifier_rows::q8OrFloatWork(a.prefix.ffnMix, rows);
        const auto router = rows <= kServingRouterRows
            ? static_cast<unsigned>(a.prefix.routes.selection.experts)
            : tiles::residentBK64Tiles(rows, kServingRouterRows) *
              tiles::residentBK64Tiles(static_cast<unsigned>(a.prefix.routes.selection.experts), kServingRouterExperts);
        const auto liveSlots = static_cast<std::size_t>(rows) * static_cast<unsigned>(a.ownership.topK);
        const auto gateStripes = static_cast<unsigned>(a.routed.packed.gateUp.columns) / kServingGateStripe;
        const auto downStripes = static_cast<unsigned>(a.routed.packed.down.columns) / kServingDownStripe;
        const auto routed = liveSlots * (gateStripes > downStripes ? gateStripes : downStripes);
        std::size_t useful = hc > mix ? hc : mix;
        if (router > useful) useful = router;
        if (routed > useful) useful = routed;
        if (a.commit.shared && a.verifierShared.output)
        {
            if (a.verifierShared.floating())
            {
                const auto cols = static_cast<std::size_t>(rows) *
                    static_cast<unsigned>(a.verifierShared.intermediate() > a.verifierShared.width()
                        ? a.verifierShared.intermediate() : a.verifierShared.width());
                const auto sBlocks = (cols + device_moe_floating_warp::columns_per_block - 1u) /
                    device_moe_floating_warp::columns_per_block;
                if (sBlocks > useful) useful = sBlocks;
            }
            else
            {
                const auto passes = (rows + kServingSharedRows - 1u) / kServingSharedRows;
                const auto sGate = static_cast<unsigned>(a.verifierShared.up.n) / kServingGateStripe;
                const auto sDown = hidden / kServingSharedDownStripe;
                const auto sWork = static_cast<std::size_t>(passes) * (sGate > sDown ? sGate : sDown);
                if (sWork > useful) useful = sWork;
            }
        }
        return useful < resident ? static_cast<unsigned>(useful) : resident;
    }

    ServingExactPostSelection selectServingExactPostEntry(
        const NativePrefillPostAttention &a,
        std::optional<std::pair<std::uint8_t, std::uint8_t>> uniformRoutedCodebooks,
        std::uint32_t routedCodebookMask)
    {
        if (a.prefix.producer != AttentionHCProducer::Reduced || a.prefix.hcTrunk != PrefillHCTrunk::FP32 ||
            a.ownership.ownership != expert::ResidentWholeExpertOwnership::FullyReplicated ||
            a.ownership.format != DeviceMoEWeightFormat::NativeQuantised ||
            a.ownership.experts <= 0 || a.ownership.experts > 1024 ||
            a.ownership.topK <= 0 || a.ownership.topK > 16)
            throw std::invalid_argument("DeepSeek-V4 serving exact post requires single-GPU reduced FP32 HC with replicated native experts");
        const auto &gate = a.routed.packed.gateUp;
        const auto &down = a.routed.packed.down;
        if (gate.columns <= 0 || gate.columns % static_cast<int>(kServingGateStripe) != 0 ||
            down.columns <= 0 || down.columns % static_cast<int>(expert::kResidentExpertDecodeColumns) != 0 ||
            gate.reduction <= 0 || gate.reduction % 32 != 0 ||
            down.reduction <= 0 || down.reduction % 32 != 0 || !down.weights)
            throw std::invalid_argument("DeepSeek-V4 serving exact post has invalid routed expert geometry");
        if (a.commit.shared && !a.verifierShared.output)
            throw std::invalid_argument("DeepSeek-V4 serving exact post lost its verifier shared output");

        const auto maxSlots = static_cast<std::size_t>(a.routed.packed.groups.slots);
        const auto maxPassesNeeded = std::min(maxSlots,
            static_cast<std::size_t>(a.ownership.experts) + (maxSlots + 3u) / 4u);
        const auto sharedPayloadAligned16 = [](const DeviceNativeQuantisedMatrixDesc &d) {
            return (d.codebook_id != nqf::Q8_0.codebook_id &&
                    d.codebook_id != nqf::IQ1_S.codebook_id &&
                    d.codebook_id != nqf::MXFP4.codebook_id) ||
                   (reinterpret_cast<std::uintptr_t>(d.payload) & 15u) == 0u;
        };
        const bool quantSharedGeometryOk = !a.commit.shared ||
            (!a.verifierShared.floating() &&
             a.verifierShared.gateParts == CUDAMoEBatchInvariantPolicy::gate_up_k_partitions &&
             a.verifierShared.downParts == CUDAMoEBatchInvariantPolicy::down_k_partitions &&
             a.verifierShared.up.n > 0 && a.verifierShared.up.n % static_cast<int>(kServingGateStripe) == 0 &&
             a.prefix.ffnRead.hidden % static_cast<int>(kServingDownStripe) == 0 &&
             a.verifierShared.codes && a.verifierShared.scales &&
             a.verifierShared.gate.codebook_id < 32u &&
             a.verifierShared.up.codebook_id < 32u &&
             a.verifierShared.down.codebook_id < 32u &&
             a.verifierShared.gate.codebook_id == a.verifierShared.gate.arithmeticPolicyCodebookId() &&
             a.verifierShared.up.codebook_id == a.verifierShared.up.arithmeticPolicyCodebookId() &&
             a.verifierShared.down.codebook_id == a.verifierShared.down.arithmeticPolicyCodebookId() &&
             sharedPayloadAligned16(a.verifierShared.gate) &&
             sharedPayloadAligned16(a.verifierShared.up) &&
             sharedPayloadAligned16(a.verifierShared.down));
        const bool q8OrNoShared = quantSharedGeometryOk && (!a.commit.shared ||
            (a.verifierShared.gate.codebook_id == nqf::Q8_0.codebook_id &&
             a.verifierShared.up.codebook_id == nqf::Q8_0.codebook_id &&
             a.verifierShared.down.codebook_id == nqf::Q8_0.codebook_id));
        const bool multiRowEligible = admitsCompactFFNMix(a.prefix.ffnMix) &&
            gate.parts == CUDAMoEBatchInvariantPolicy::gate_up_k_partitions &&
            down.parts == CUDAMoEBatchInvariantPolicy::down_k_partitions &&
            a.routed.packed.live.capacity >= maxPassesNeeded;

        // Tier 1: Hot specialized 2-CTA/SM (128 REG, 0 ABI) kernels for common uniform pairs.
        if (multiRowEligible && uniformRoutedCodebooks && q8OrNoShared)
        {
            const auto [gu, dn] = *uniformRoutedCodebooks;
            if (gu == nqf::IQ1_S.codebook_id && dn == nqf::IQ1_S.codebook_id)
                return {reinterpret_cast<const void *>(servingExactPostAttentionKernel<nqf::IQ1_S.codebook_id, nqf::IQ1_S.codebook_id>), 0u};
            if (gu == nqf::IQ1_S.codebook_id && dn == nqf::Q2_K.codebook_id)
                return {reinterpret_cast<const void *>(servingExactPostAttentionKernel<nqf::IQ1_S.codebook_id, nqf::Q2_K.codebook_id>), 0u};
            if (gu == nqf::MXFP4.codebook_id && dn == nqf::MXFP4.codebook_id)
                return {reinterpret_cast<const void *>(servingExactPostAttentionKernel<nqf::MXFP4.codebook_id, nqf::MXFP4.codebook_id>), 0u};
            if (gu == nqf::Q8_0.codebook_id && dn == nqf::Q8_0.codebook_id)
                return {reinterpret_cast<const void *>(servingExactPostAttentionKernel<nqf::Q8_0.codebook_id, nqf::Q8_0.codebook_id>), 0u};
            if (gu == nqf::Q4_K.codebook_id && dn == nqf::Q4_K.codebook_id)
                return {reinterpret_cast<const void *>(servingExactPostAttentionKernel<nqf::Q4_K.codebook_id, nqf::Q4_K.codebook_id>), 0u};
            if (gu == nqf::Q4_K.codebook_id && dn == nqf::Q6_K.codebook_id)
                return {reinterpret_cast<const void *>(servingExactPostAttentionKernel<nqf::Q4_K.codebook_id, nqf::Q6_K.codebook_id>), 0u};
        }

        // Tier 2: Zero-ABI full 4-row multi-row family kernels covering all 19 physical decoders (all 23 GGUF quants),
        // including heterogeneous per-expert and mixed gate/up/down/shared layers within Q or IQ/FP4+K families.
        if (multiRowEligible && quantSharedGeometryOk)
        {
            std::uint32_t mask = routedCodebookMask;
            if (!mask && uniformRoutedCodebooks &&
                uniformRoutedCodebooks->first < 32u && uniformRoutedCodebooks->second < 32u)
                mask = (std::uint32_t{1} << uniformRoutedCodebooks->first) |
                       (std::uint32_t{1} << uniformRoutedCodebooks->second);
            if (mask)
            {
                if (a.commit.shared)
                    mask |= (std::uint32_t{1} << a.verifierShared.gate.codebook_id) |
                            (std::uint32_t{1} << a.verifierShared.up.codebook_id) |
                            (std::uint32_t{1} << a.verifierShared.down.codebook_id);
                if ((mask & ~kQFamilyMask) == 0u)
                    return {reinterpret_cast<const void *>(servingExactPostAttentionFamilyKernel<ServingCodebookFamily::Q>), 0u};
                if ((mask & ~kIQFamilyMask) == 0u)
                    return {reinterpret_cast<const void *>(servingExactPostAttentionFamilyKernel<ServingCodebookFamily::IQ>), 0u};
            }
        }

        // Tier 3: Slim-SMEM all-codebook generic serving entry (cross-family exotic mixes, floating shared, or small capacity).
        if (verifier_rows::admitsQ8OrFloat(a.prefix.ffnMix))
            return {reinterpret_cast<const void *>(servingExactPostAttentionGenericKernel<false>), 0u};
        return {reinterpret_cast<const void *>(servingExactPostAttentionGenericKernel<true>),
            static_cast<unsigned>(sizeof(wave::ResidentProjectionScratch))};
    }

namespace
{
    constexpr unsigned kPrefillIQ1GateStripe = 128u;
    constexpr unsigned kPrefillIQ1DownStripe = 256u;

    /** @brief 3-bank x + 2-bank warp-private w cp.async 41 KB scratch for single-barrier 32-output/CTA Q8_0 wo_a. */
    struct alignas(16) CountedPrefillLowRankScratch
    {
        alignas(16) float x[3][8][256];         // 24,576 B: 3-bank 8-row activation stripe (1 BAR.SYNC/step)
        alignas(16) std::uint32_t w[2][32][68]; // 17,408 B: 2-bank warp-private 32 outputs/CTA (4 outputs/warp)
    };

    /** @brief ~48 KB scratch for Wave 8 1-barrier 3-bank-a / 2-bank-w 4-pkt cp.async IQ1_S MoE (warp-split Gate/Up + 256-col Down). */
    struct alignas(16) CountedPrefillCp4IQ1Scratch
    {
        alignas(16) uint2         iq1Lut8[2048];           // 16,384 B: pre-expanded 8x int8 per 11-bit code
        alignas(16) std::uint32_t s_a[3][4][16][8];        //  6,144 B: 3-bank 0-conflict XOR-swizzled 4-pkt x 16-row activations (1 BAR/step!)
        alignas(16) float         s_as[3][4][16];          //    768 B: 3-bank activation block scales
        union alignas(16)
        {
            struct
            {
                alignas(16) std::uint8_t  s_pay[2][8][4][192]; // 12,288 B: 2-buf warp-private 4-pkt coalesced payloads
                alignas(16) std::uint16_t s_sc[2][8][4][32];   //  4,096 B: 2-buf warp-private 4-pkt FP16 weight scales
                alignas(16) std::uint16_t s_mn[2][8][4][32];   //  4,096 B: 2-buf warp-private 4-pkt FP16 weight mins
            };
            alignas(16) float epiDown[8][16][32];              // 16,384 B <= 20,480 B: coalesced Down epilogue
            alignas(16) float epiGU[4][2][16][32];             // 16,384 B <= 20,480 B: coalesced Gate+Up SwiGLU epilogue (row 0 also serves live==1)
        };
        alignas(16) float         totSpill[8][4][32];      //  4,096 B: off-loop fold spill for tot[0..3][3] (frees 4 acc regs -> 0 spills!)
        alignas(16) float         tot2Spill[8][32];        //  1,024 B: off-loop fold spill for tot[3][2] (frees 1 more acc reg -> 0 spills!)
        unsigned                  srcRows[16];             //     64 B: source token row indices for this 16-row pass
        const std::uint8_t       *gPay;
        const std::uint16_t      *gSc;
        const std::uint16_t      *gMn;
        const std::uint8_t       *uPay;
        const std::uint16_t      *uSc;
        const std::uint16_t      *uMn;
        const std::int8_t        *inCodes;
        const float              *inScales;
        union
        {
            struct { std::int8_t *swigluCodes; float *swigluScales; };
            struct { const float *downWeights; float *downOut; };
        };
        const DeviceNativeQuantisedMatrixDesc *gDescPtr;
        const DeviceNativeQuantisedMatrixDesc *uDescPtr;
        float                    jobOperandLimit;
        unsigned                 jobG0;
        unsigned                 jobCtaCol0;
        unsigned                 jobColumns;
        unsigned                 jobLive;
        unsigned                 jobWidth;
        unsigned                 dynJob;
        unsigned                *jobDynPtr;
        unsigned                 jobStripes;
        unsigned                 jobTotalJobs;
        std::uint8_t             jobCpFlags[8]; // bit 0: cpPayOk, bit 1: cpMetaOk, bit 2: cpSbOk
    };
    static_assert(sizeof(CountedPrefillCp4IQ1Scratch) <= 49152u);

    /** @brief ~48 KB scratch for Wave 8 1-barrier 3-bank-a / 2-bank-w 4-pkt cp.async Q2_K Down Tensor-Core m16n8k16 tile. */
    struct alignas(16) CountedPrefillCp4Q2KScratch
    {
        alignas(16) std::uint32_t s_a[3][4][16][8];        //  6,144 B: 3-bank 0-conflict XOR-swizzled 4-pkt x 16-row activations (1 BAR/step!)
        alignas(16) float         s_as[3][4][16];          //    768 B: 3-bank activation block scales
        alignas(16) uint2         s_pay[2][8][4][32];      // 16,384 B: 2-buf warp-private 4-pkt 8B Q2_K payloads (also epilogue!)
        alignas(16) std::uint16_t s_sc[2][8][4][32];       //  4,096 B: 2-buf warp-private 4-pkt FP16 low scales
        alignas(16) std::uint16_t s_hi[2][8][4][32];       //  4,096 B: 2-buf warp-private 4-pkt FP16 high scales
        alignas(16) std::uint32_t s_em[2][8][4][32];       //  8,192 B: 2-buf warp-private 4-pkt packed half2 {min_lo, min_hi}
        alignas(16) float         totSpill[8][4][2][32];   //  8,192 B: off-loop fold spill for tot[0..3][2..3] (frees 8 acc regs -> 0 spills!)
        unsigned                  srcRows[16];             //     64 B
        const std::uint8_t       *dPay;
        const std::uint16_t      *dSc;
        const std::uint16_t      *dHi;
        const std::uint32_t      *dEm;
        const std::int8_t        *inCodes;
        const float              *inScales;
        const float              *downWeights;
        float                    *downOut;
        const DeviceNativeQuantisedMatrixDesc *dDescPtr;
        unsigned                  jobG0;
        unsigned                  jobCtaCol0;
        unsigned                  jobColumns;
        unsigned                  jobLive;
        unsigned                  jobWidth;
        unsigned                  dynJob;
        unsigned                 *jobDynPtr;
        unsigned                  jobStripes;
        unsigned                  jobTotalJobs;
        std::uint8_t              jobCpFlags[8]; // bit 0: cpPayOk, bit 1: cpMetaOk, bit 2: cpSbOk
    };
    static_assert(sizeof(CountedPrefillCp4Q2KScratch) <= 49152u);

    /** @brief <=48 KB CTA scratch union (2 CTAs/SM on H100). */
    union alignas(16) CountedPrefillFastScratch
    {
        CountedPrefillLowRankScratch lowRank;
        prefill_q8::Q8MmaCtaScratch<16u, 32u> q8;
        prefill_q8::Q8Mma16x256SplitScratch q8Split;
        cuda_detail::HCReadScratch ffnRead;
        prefill_router::FoldBank<4u, 8u> router4;
        ScoredPostAttentionScratch<1024, 16, cuda_detail::kThreads> routing;
        device_integer_scan::Scratch<cuda_detail::kThreads> grouping;
        CountedPrefillCp4IQ1Scratch mma;
        CountedPrefillCp4Q2KScratch q2k;
    };
    static_assert(alignof(CountedPrefillFastScratch) <= 16 && sizeof(CountedPrefillFastScratch) <= 49152u);

    __device__ __forceinline__ std::uint32_t expandIQ1STernary4(std::uint32_t packed)
    {
        const std::uint32_t b = packed & 0xffu;
        const std::uint32_t p = (b | (b << 4u)) & 0x0f0fu;
        return __byte_perm(0xff000100u, 0u, (p | (p << 2u)) & 0x3333u);
    }

    __device__ __forceinline__ void cpAsyncCg16(void *smemPtr, const void *gmemPtr)
    {
        const std::uint32_t smem = static_cast<std::uint32_t>(__cvta_generic_to_shared(smemPtr));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(gmemPtr) : "memory");
    }

    __device__ __forceinline__ void cpAsyncCa16(void *smemPtr, const void *gmemPtr)
    {
        const std::uint32_t smem = static_cast<std::uint32_t>(__cvta_generic_to_shared(smemPtr));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(gmemPtr) : "memory");
    }

    __device__ __forceinline__ std::uint32_t extractIQ1SIndex(std::uint32_t lo8, std::uint32_t hi16, std::uint32_t k3)
    {
        std::uint32_t hi3;
        asm("bfe.u32 %0, %1, %2, 3;" : "=r"(hi3) : "r"(hi16), "r"(k3));
        return lo8 | (hi3 << 8u);
    }

    /** @brief Single-barrier 3-bank-x / 2-bank-w cp.async Q8_0 wo_a (64 regs, 4 CTAs/SM, pipelined LDS, coalesced store, 0-ULP). */
    __device__ __forceinline__ void publishPrefillLowRankQ8Fast(const GroupedProjectionArgs &a, unsigned rows,
        CountedPrefillLowRankScratch &scratch, cooperative_groups::grid_group grid)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr unsigned kMaxRows = 8u;
        constexpr unsigned kPerWarp = 4u;
        constexpr unsigned kOutputsPerCTA = cuda_detail::kWarps * kPerWarp; // 32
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
        const unsigned groupTiles = rank / kOutputsPerCTA;
        const unsigned totalBlockTasks = groups * passes * groupTiles;

#pragma unroll 1
        for (unsigned task = blockIdx.x; task < totalBlockTasks; task += gridDim.x)
        {
            const unsigned pass = task % passes;
            const unsigned cg = task / passes;
            const unsigned colTile = cg % groupTiles;
            const unsigned g = cg / groupTiles;
            const unsigned outBase = g * rank + colTile * kOutputsPerCTA;
            const unsigned firstRow = pass * kMaxRows;
            const unsigned left = rows - firstRow;
            const unsigned live = left < kMaxRows ? left : kMaxRows;
            const float *xGroupBase = a.input + (static_cast<std::size_t>(firstRow) * groups + g) * groupWidth;
            const std::uint8_t *wWarpBase = static_cast<const std::uint8_t *>(a.weight) +
                static_cast<std::size_t>(outBase + warp * kPerWarp) * rowStrideBytes;

            auto stageAsync = [&](unsigned k0, unsigned xBank, unsigned wBank) __attribute__((always_inline)) {
                if (lane < 17u)
                {
                    const std::uint8_t *wStripe = wWarpBase + static_cast<std::size_t>(k0 / 32u) * math::kQ8BlockBytes + lane * 16u;
#pragma unroll
                    for (unsigned j = 0u; j < kPerWarp; ++j)
                    {
                        const std::uint32_t smem = static_cast<std::uint32_t>(
                            __cvta_generic_to_shared(reinterpret_cast<uint4 *>(scratch.w[wBank][warp * kPerWarp + j]) + lane));
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem),
                            "l"(wStripe + static_cast<std::size_t>(j) * rowStrideBytes) : "memory");
                    }
                }
                const unsigned xr0 = tid >> 6u;
                const unsigned xc4 = tid & 63u;
                if (xr0 < live)
                {
                    const void *gptr = reinterpret_cast<const float4 *>(xGroupBase + static_cast<std::size_t>(xr0) * xRowStride + k0) + xc4;
                    const std::uint32_t smem = static_cast<std::uint32_t>(
                        __cvta_generic_to_shared(reinterpret_cast<float4 *>(scratch.x[xBank][xr0]) + xc4));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(gptr) : "memory");
                }
                const unsigned xr1 = xr0 + 4u;
                if (xr1 < live)
                {
                    const void *gptr = reinterpret_cast<const float4 *>(xGroupBase + static_cast<std::size_t>(xr1) * xRowStride + k0) + xc4;
                    const std::uint32_t smem = static_cast<std::uint32_t>(
                        __cvta_generic_to_shared(reinterpret_cast<float4 *>(scratch.x[xBank][xr1]) + xc4));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(gptr) : "memory");
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            };

            float acc[kPerWarp][kMaxRows];
#pragma unroll
            for (unsigned j = 0u; j < kPerWarp; ++j)
#pragma unroll
                for (unsigned r = 0u; r < kMaxRows; ++r)
                    acc[j][r] = 0.0f;

            stageAsync(0u, 0u, 0u);
            unsigned xBank = 0u, wBank = 0u;
#pragma unroll 1
            for (unsigned k0 = 0u; k0 < groupWidth; k0 += 256u)
            {
                const unsigned nextX = (xBank == 2u) ? 0u : (xBank + 1u);
                const unsigned nextW = wBank ^ 1u;
                if (k0 + 256u < groupWidth)
                {
                    stageAsync(k0 + 256u, nextX, nextW);
                    asm volatile("cp.async.wait_group 1;" ::: "memory");
                }
                else
                {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                }
                __syncthreads();

                float dv[kPerWarp], qv[kPerWarp];
                auto loadBlkW = [&](unsigned blk) __attribute__((always_inline)) {
#pragma unroll
                    for (unsigned j = 0u; j < kPerWarp; ++j)
                    {
                        const std::uint8_t *b = reinterpret_cast<const std::uint8_t *>(scratch.w[wBank][warp * kPerWarp + j]) +
                            blk * math::kQ8BlockBytes;
                        dv[j] = __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t *>(b)));
                        qv[j] = static_cast<float>(static_cast<std::int8_t>(b[2u + lane]));
                    }
                };
                if (live == kMaxRows)
                {
#pragma unroll 1
                    for (unsigned blk = 0u; blk < 8u; ++blk)
                    {
                        const unsigned xOff = blk * 32u + lane;
                        loadBlkW(blk);
#pragma unroll
                        for (unsigned r0 = 0u; r0 < kMaxRows; r0 += 4u)
                        {
                            const float x0 = scratch.x[xBank][r0 + 0u][xOff];
                            const float x1 = scratch.x[xBank][r0 + 1u][xOff];
                            const float x2 = scratch.x[xBank][r0 + 2u][xOff];
                            const float x3 = scratch.x[xBank][r0 + 3u][xOff];
#pragma unroll
                            for (unsigned j = 0u; j < kPerWarp; ++j)
                            {
                                acc[j][r0 + 0u] = fmaf(dv[j], qv[j] * x0, acc[j][r0 + 0u]);
                                acc[j][r0 + 1u] = fmaf(dv[j], qv[j] * x1, acc[j][r0 + 1u]);
                                acc[j][r0 + 2u] = fmaf(dv[j], qv[j] * x2, acc[j][r0 + 2u]);
                                acc[j][r0 + 3u] = fmaf(dv[j], qv[j] * x3, acc[j][r0 + 3u]);
                            }
                        }
                    }
                }
                else
                {
#pragma unroll 1
                    for (unsigned blk = 0u; blk < 8u; ++blk)
                    {
                        const unsigned xOff = blk * 32u + lane;
                        loadBlkW(blk);
#pragma unroll
                        for (unsigned r = 0u; r < kMaxRows; ++r)
                        {
                            if (r >= live) break;
                            const float xv = scratch.x[xBank][r][xOff];
#pragma unroll
                            for (unsigned j = 0u; j < kPerWarp; ++j)
                                acc[j][r] = fmaf(dv[j], qv[j] * xv, acc[j][r]);
                        }
                    }
                }
                __syncwarp();
                xBank = nextX;
                wBank = nextW;
            }
            __syncthreads();

#pragma unroll
            for (unsigned j = 0u; j < kPerWarp; ++j)
            {
#pragma unroll
                for (unsigned r = 0u; r < kMaxRows; ++r)
                {
                    if (r >= live) break;
                    const float sum = cuda_detail::warpSum(acc[j][r]);
                    if (lane == 0u)
                        scratch.x[0][r][warp * kPerWarp + j] = sum;
                }
            }
            __syncthreads();
            for (unsigned idx = tid; idx < live * kOutputsPerCTA; idx += cuda_detail::kThreads)
            {
                const unsigned r = idx / kOutputsPerCTA;
                const unsigned c = idx % kOutputsPerCTA;
                a.output[static_cast<std::size_t>(firstRow + r) * totalOutputs + outBase + c] = scratch.x[0][r][c];
            }
            __syncthreads();
        }
        grid.sync();
#else
        (void)a; (void)rows; (void)scratch; (void)grid;
        __trap();
#endif
    }

    /** @brief Zero-bank-conflict CTA-staged Tensor-Core Q8_0 wave (small-M 16x8 for rows<=32, 16x256 with split spill for N>=2048, 16x128 otherwise; 0 spills, 100% 0-ULP). */
    template<bool PackInput = true, class Wave>
    __device__ __forceinline__ void publishPrefillQ8Mma(const Wave &w, wave::ResidentDenseK32Bank bank,
        unsigned rows, CountedPrefillFastScratch &scratch, cooperative_groups::grid_group grid)
    {
        if constexpr (PackInput)
            if (w.packs) wave::publishResidentDenseK32(w.input, w.reduction, rows, bank, grid);
        const unsigned passes16 = (rows + 15u) / 16u;
        if (rows <= 32u)
        {
            unsigned ctaBase = 0u;
#pragma unroll 1
            for (unsigned i = 0u; i < w.count; ++i)
            {
                const auto &p = w.projections[i];
                if (!p.packed.orderedReducer || p.packed.serial.count <= 1) continue;
                const unsigned colTiles = (p.columns + 7u) / 8u;
                const unsigned tasks = colTiles * passes16;
                const unsigned lead = ctaBase % gridDim.x;
                const unsigned first = blockIdx.x >= lead ? blockIdx.x - lead : blockIdx.x + gridDim.x - lead;
#pragma unroll 1
                for (unsigned task = first; task < tasks; task += gridDim.x)
                {
                    const unsigned col0 = (task / passes16) * 8u;
                    const unsigned firstRow = (task % passes16) * 16u;
                    const unsigned left = rows - firstRow;
                    verifier_rows::publishQ8OrderedMma16x8(p.packed, bank.codes, bank.scales, firstRow,
                        left < 16u ? left : 16u, col0, scratch.q8.q8Small);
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
                const unsigned tasks = colTiles * passes16;
                const unsigned lead = warpBase % warpStride;
                const unsigned first = warpContig >= lead ? warpContig - lead : warpContig + warpStride - lead;
#pragma unroll 1
                for (unsigned task = first; task < tasks; task += warpStride)
                {
                    const unsigned col0 = (task / passes16) * 8u;
                    const unsigned firstRow = (task % passes16) * 16u;
                    const unsigned left = rows - firstRow;
                    verifier_rows::publishQ8SinglePartitionMma16x8(p.packed, bank.codes, bank.scales, firstRow,
                        left < 16u ? left : 16u, col0);
                }
                warpBase += tasks;
            }
            grid.sync();
            return;
        }
        const unsigned warp = threadIdx.x >> 5u;
        unsigned ctaBase = 0u;
#pragma unroll 1
        for (unsigned i = 0u; i < w.count; ++i)
        {
            const auto &p = w.projections[i];
            const unsigned colBlocks = (p.columns + 255u) / 256u;
            const unsigned tasks = colBlocks * passes16;
            const unsigned lead = ctaBase % gridDim.x;
            const unsigned first = blockIdx.x >= lead ? blockIdx.x - lead : blockIdx.x + gridDim.x - lead;
#pragma unroll 1
            for (unsigned task = first; task < tasks; task += gridDim.x)
            {
                const unsigned ctaCol0 = (task / passes16) * 256u;
                const unsigned firstRow = (task % passes16) * 16u;
                const unsigned left = rows - firstRow;
                prefill_q8::publishQ8CtaMma<16u, 32u, true, true>(p.packed, bank.codes, bank.scales, firstRow,
                    left < 16u ? left : 16u, ctaCol0, scratch.q8Split.tile, scratch.q8Split.tSpill[warp]);
            }
            ctaBase += tasks;
        }
        grid.sync();
    }

    /** @brief 4x4 multi-col floating / 8-row Q8_0 prefill FFN HC mixer (4x less x traffic, 0 spills, 100% 0-ULP). */
    __device__ __forceinline__ void publishPrefillFFNMix8(const wave::ResidentProjectionWave<1u> &w,
        wave::ResidentDenseK32Bank bank, unsigned rows, prefill_q8::Q8MmaCtaScratch<16u, 32u> &scratch,
        cooperative_groups::grid_group grid)
    {
        const auto &p = w.projections[0];
        const unsigned passes = (rows + prefill_q8::kNarrow8Rows - 1u) / prefill_q8::kNarrow8Rows;
        if (p.kind == wave::ResidentProjectionEncoding::Packed)
        {
            if (w.packs) wave::publishResidentDenseK32(w.input, w.reduction, rows, bank, grid);
            const unsigned tasks = p.columns * passes;
#pragma unroll 1
            for (unsigned task = blockIdx.x; task < tasks; task += gridDim.x)
            {
                const unsigned col = task / passes;
                const unsigned firstRow = (task % passes) * prefill_q8::kNarrow8Rows;
                const unsigned left = rows - firstRow;
                prefill_q8::publishQ8NarrowHighK8(p.packed, bank.codes, bank.scales, firstRow,
                    left < prefill_q8::kNarrow8Rows ? left : prefill_q8::kNarrow8Rows, col, scratch);
            }
            grid.sync();
        }
        else if (rows > 32u && p.columns >= 4u && (p.columns & 3u) == 0u)
        {
            const unsigned passes4 = (rows + 3u) / 4u;
            const unsigned colGroups = p.columns >> 2u;
            const unsigned tasks = colGroups * passes4;
#pragma unroll 1
            for (unsigned task = blockIdx.x; task < tasks; task += gridDim.x)
            {
                const unsigned c0 = (task % colGroups) * 4u;
                const unsigned firstRow = (task / colGroups) * 4u;
                const unsigned left = rows - firstRow;
                const unsigned live = left < 4u ? left : 4u;
                const float *const x = w.input + static_cast<std::size_t>(firstRow) * w.reduction;
                float *const out = p.output + static_cast<std::size_t>(firstRow) * p.columns + c0;
                if (p.kind == wave::ResidentProjectionEncoding::BF16)
                    prefill_q8::publishFloatNarrowHighK4x4<wave::ResidentProjectionEncoding::BF16>(x,
                        static_cast<const std::uint16_t *>(p.floating) + static_cast<std::size_t>(c0) * w.reduction,
                        w.reduction, live, out, p.columns, scratch);
                else
                    prefill_q8::publishFloatNarrowHighK4x4<wave::ResidentProjectionEncoding::F32>(x,
                        static_cast<const float *>(p.floating) + static_cast<std::size_t>(c0) * w.reduction,
                        w.reduction, live, out, p.columns, scratch);
            }
            grid.sync();
        }
        else
        {
            const unsigned tasks = p.columns * passes;
#pragma unroll 1
            for (unsigned task = blockIdx.x; task < tasks; task += gridDim.x)
            {
                const unsigned column = task / passes;
                const unsigned firstRow = (task % passes) * prefill_q8::kNarrow8Rows;
                const unsigned left = rows - firstRow;
                const unsigned live = left < prefill_q8::kNarrow8Rows ? left : prefill_q8::kNarrow8Rows;
                const float *const x = w.input + static_cast<std::size_t>(firstRow) * w.reduction;
                float *const out = p.output + static_cast<std::size_t>(firstRow) * p.columns + column;
                if (p.kind == wave::ResidentProjectionEncoding::BF16)
                    prefill_q8::publishFloatNarrowHighK8<wave::ResidentProjectionEncoding::BF16>(x,
                        static_cast<const std::uint16_t *>(p.floating) + static_cast<std::size_t>(column) * w.reduction,
                        w.reduction, live, out, p.columns, scratch);
                else
                    prefill_q8::publishFloatNarrowHighK8<wave::ResidentProjectionEncoding::F32>(x,
                        static_cast<const float *>(p.floating) + static_cast<std::size_t>(column) * w.reduction,
                        w.reduction, live, out, p.columns, scratch);
            }
            grid.sync();
        }
    }

    /** @brief Cold fallback for general IQ1_S metadata layouts (PerBlockPlanes or SuperblockCoded, 0 STACK/LOCAL). */
    __device__ __forceinline__ std::uint32_t loadCodedIQ1SMetaPacked(
        const DeviceNativeQuantisedMatrixDesc &desc, unsigned pkt, unsigned col, unsigned columns)
    {
        const auto meta = native_quantised_scale::metadataPlanes(desc);
        const auto dm = native_quantised_scale::loadBlockMetadata<nqf::IQ1_S.codebook_id>(
            meta, native_quantised_scale::blockMajorAddress(meta, static_cast<int>(pkt), static_cast<int>(col), static_cast<int>(columns)));
        return static_cast<std::uint32_t>(dm.primary) | (static_cast<std::uint32_t>(dm.secondary) << 16u);
    }

    /**
     * @brief Wave 8 unified 1-barrier 4-pkt double-buffered cp.async Warp-Split IQ1_S MoE tile (128-col Gate/Up & 256-col Down).
     * @param isDown False for Warp-Split Gate (w0..3) + Up (w4..7) on 128 cols/CTA; true for 256 cols/CTA Down.
     * @details Unified single-copy body cuts Lh16E .text by ~150 KB while enabling full bk=0..3 unrolling on the hot
     *          SuperblockCoded cp.async path (zero branches inside bk=0..3, fold once per 4-pkt step) plus zero-barrier
     *          4-pkt double-buffered cp.async for live==1u. Preserves strict 0-ULP bitwise M=1 serial equivalence.
     */
    template<bool IsDown>
    __device__ __forceinline__ void runIQ1SWarpSplitCp4(
        const DeviceNativeQuantisedMatrixDesc &gDesc,
        const DeviceNativeQuantisedMatrixDesc &uDesc,
        const std::int8_t *inCodes,
        const float *inScales,
        unsigned reduction,
        unsigned columns,
        unsigned ctaCol0,
        float operandLimit,
        unsigned g0,
        unsigned live,
        std::int8_t *swigluCodes,
        float *swigluScales,
        const float *downWeights,
        float *downOut,
        CountedPrefillCp4IQ1Scratch &mma)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr unsigned kParts = 16u;
        constexpr unsigned kStg = 4u;
        if (!native_quantised_desc_shape_ok<nqf::IQ1_S.codebook_id>(gDesc, static_cast<int>(columns), static_cast<int>(reduction)))
            __trap();
        if constexpr (!IsDown)
            if (!native_quantised_desc_shape_ok<nqf::IQ1_S.codebook_id>(uDesc, static_cast<int>(columns), static_cast<int>(reduction)))
                __trap();

        const unsigned packets = reduction / 32u;
        const unsigned width = (packets + kParts - 1u) / kParts;
        unsigned tid = threadIdx.x;
        asm volatile("" : "+r"(tid));
        const unsigned warp = tid >> 5u;
        const unsigned lane = tid & 31u;
        {
            const unsigned branchInit = IsDown ? 0u : (warp >> 2u);
            const unsigned wColInit = IsDown ? warp : (warp & 3u);
            const unsigned firstColInit = ctaCol0 + wColInit * 32u;
            const bool warpActiveInit = (firstColInit < columns);
            const bool perBlockInit =
                nativeQuantisedLayoutRepresentation(gDesc.metadata_layout) == NativeQuantisedMetadataRepresentation::PerBlockPlanes &&
                (IsDown || nativeQuantisedLayoutRepresentation(uDesc.metadata_layout) == NativeQuantisedMetadataRepresentation::PerBlockPlanes);
            const bool fastCodedInit = !perBlockInit &&
                nativeQuantisedLayoutRepresentation(gDesc.metadata_layout) == NativeQuantisedMetadataRepresentation::SuperblockCoded &&
                nativeQuantisedLayoutPhase(gDesc.metadata_layout) == 0u &&
                (IsDown || (nativeQuantisedLayoutRepresentation(uDesc.metadata_layout) == NativeQuantisedMetadataRepresentation::SuperblockCoded &&
                            nativeQuantisedLayoutPhase(uDesc.metadata_layout) == 0u));
            const bool ctaFastSbInit = fastCodedInit && ((packets & 3u) == 0u) && ((width & 3u) == 0u) &&
                ((ctaCol0 + (IsDown ? 256u : 128u)) <= columns) &&
                ((reinterpret_cast<std::uintptr_t>(gDesc.payload) & 15u) == 0u) &&
                gDesc.mins && ((reinterpret_cast<std::uintptr_t>(gDesc.mins) & 15u) == 0u) &&
                (IsDown || (((reinterpret_cast<std::uintptr_t>(uDesc.payload) & 15u) == 0u) &&
                            uDesc.mins && ((reinterpret_cast<std::uintptr_t>(uDesc.mins) & 15u) == 0u)));
            if (tid == 0u)
            {
                mma.gDescPtr = &gDesc;
                mma.uDescPtr = &uDesc;
                mma.gPay = gDesc.payload;
                mma.gSc = static_cast<const std::uint16_t *>(gDesc.scales);
                mma.gMn = static_cast<const std::uint16_t *>(gDesc.mins);
                if constexpr (!IsDown)
                {
                    mma.uPay = uDesc.payload;
                    mma.uSc = static_cast<const std::uint16_t *>(uDesc.scales);
                    mma.uMn = static_cast<const std::uint16_t *>(uDesc.mins);
                    mma.swigluCodes = swigluCodes;
                    mma.swigluScales = swigluScales;
                    mma.jobOperandLimit = operandLimit;
                }
                else
                {
                    mma.downWeights = downWeights;
                    mma.downOut = downOut;
                }
                mma.inCodes = inCodes;
                mma.inScales = inScales;
                mma.jobG0 = g0;
                mma.jobCtaCol0 = ctaCol0;
                mma.jobColumns = columns;
                mma.jobLive = live;
                mma.jobWidth = width;
            }
            if (lane == 0u)
            {
                const std::uint8_t *const pB = (!IsDown && branchInit) ? uDesc.payload : gDesc.payload;
                const void *const sB = (!IsDown && branchInit) ? uDesc.scales : gDesc.scales;
                const void *const mB = (!IsDown && branchInit) ? uDesc.mins : gDesc.mins;
                const bool cpPayOk = warpActiveInit && ((reinterpret_cast<std::uintptr_t>(pB) & 15u) == 0u) && ((firstColInit + 32u) <= columns);
                const bool cpMetaOk = cpPayOk && perBlockInit && ((reinterpret_cast<std::uintptr_t>(sB) & 15u) == 0u) &&
                    (!mB || (reinterpret_cast<std::uintptr_t>(mB) & 15u) == 0u);
                const bool cpSbOk = cpPayOk && fastCodedInit && mB && ((reinterpret_cast<std::uintptr_t>(mB) & 15u) == 0u);
                mma.jobCpFlags[warp] = static_cast<std::uint8_t>(
                    (cpPayOk ? 1u : 0u) | (cpMetaOk ? 2u : 0u) | (cpSbOk ? 4u : 0u) |
                    (perBlockInit ? 8u : 0u) | (fastCodedInit ? 16u : 0u) | (ctaFastSbInit ? 32u : 0u) |
                    (warpActiveInit ? 64u : 0u));
            }
        }
        __syncthreads();

        auto stageAsync = [&](unsigned pkt0, unsigned abuf, unsigned buf) __attribute__((always_inline)) {
            const std::uint8_t flags = mma.jobCpFlags[warp];
            const unsigned stBranch = IsDown ? 0u : (warp >> 2u);
            const unsigned stFirstCol = mma.jobCtaCol0 + (IsDown ? warp : (warp & 3u)) * 32u;
            const unsigned stCols = mma.jobColumns;
            const unsigned stLive = mma.jobLive;
            const bool cpPayOk = (flags & 1u) != 0u;
            const bool cpMetaOk = (flags & 2u) != 0u;
            const bool cpSbOk = (flags & 4u) != 0u;
            const bool stPerBlock = (flags & 8u) != 0u;
            const bool stWarpActive = (flags & 64u) != 0u;
            const auto *actW = reinterpret_cast<const std::uint32_t *>(mma.inCodes);
            const std::uint8_t *const payBase = (!IsDown && stBranch) ? mma.uPay : mma.gPay;
            const std::uint16_t *const scBase = (!IsDown && stBranch) ? mma.uSc : mma.gSc;
            const std::uint16_t *const mnBase = (!IsDown && stBranch) ? mma.uMn : mma.gMn;
            if (tid < 128u)
            {
                const unsigned rr = tid >> 3u;
                const unsigned bk = (tid >> 1u) & 3u;
                const unsigned h = tid & 1u;
                const unsigned rrS = rr ^ bk;
                const unsigned hS = h ^ ((rr >> 2u) & 1u);
                if (rr < stLive && (pkt0 + bk) < packets)
                {
                    const unsigned tok = mma.srcRows[rr];
                    cpAsyncCa16(reinterpret_cast<uint4 *>(mma.s_a[abuf][bk][rrS]) + hS,
                        reinterpret_cast<const uint4 *>(actW + static_cast<std::size_t>(tok) * (packets * 8u) +
                            static_cast<std::size_t>(pkt0 + bk) * 8u) + h);
                }
                else
                {
                    reinterpret_cast<uint4 *>(mma.s_a[abuf][bk][rrS])[hS] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            else if (tid < 192u)
            {
                const unsigned id = tid - 128u;
                const unsigned rr = id >> 2u;
                const unsigned bk = id & 3u;
                mma.s_as[abuf][bk][rr] = (rr < stLive && (pkt0 + bk) < packets)
                    ? __ldg(mma.inScales + static_cast<std::size_t>(mma.srcRows[rr]) * packets + (pkt0 + bk))
                    : 0.0f;
            }
            if (cpPayOk)
            {
                const unsigned p0 = lane / 12u;
                const unsigned v0 = lane - p0 * 12u;
                if ((pkt0 + p0) < packets)
                {
                    const std::size_t off0 = (static_cast<std::size_t>(pkt0 + p0) * stCols + stFirstCol) * 6u;
                    cpAsyncCg16(reinterpret_cast<uint4 *>(mma.s_pay[buf][warp][p0]) + v0,
                        reinterpret_cast<const uint4 *>(payBase + off0) + v0);
                }
                if (lane < 16u)
                {
                    const unsigned idx = 32u + lane;
                    const unsigned p1 = idx / 12u;
                    const unsigned v1 = idx - p1 * 12u;
                    if ((pkt0 + p1) < packets)
                    {
                        const std::size_t off1 = (static_cast<std::size_t>(pkt0 + p1) * stCols + stFirstCol) * 6u;
                        cpAsyncCg16(reinterpret_cast<uint4 *>(mma.s_pay[buf][warp][p1]) + v1,
                            reinterpret_cast<const uint4 *>(payBase + off1) + v1);
                    }
                }
            }
            else if (stWarpActive)
            {
                for (unsigned bk = 0u; bk < kStg && (pkt0 + bk) < packets; ++bk)
                {
                    if ((stFirstCol + lane) < stCols)
                    {
                        const std::size_t off = (static_cast<std::size_t>(pkt0 + bk) * stCols + stFirstCol + lane) * 6u;
                        for (unsigned b = 0u; b < 6u; ++b)
                            mma.s_pay[buf][warp][bk][lane * 6u + b] = payBase[off + b];
                    }
                }
            }
            if (cpMetaOk)
            {
                const unsigned isMn = lane >> 4u;
                const unsigned idx = lane & 15u;
                const unsigned bk = idx >> 2u;
                const unsigned v = idx & 3u;
                if ((pkt0 + bk) < packets)
                {
                    const std::size_t lin = static_cast<std::size_t>(pkt0 + bk) * stCols + stFirstCol + v * 8u;
                    if (!isMn)
                        cpAsyncCg16(reinterpret_cast<uint4 *>(mma.s_sc[buf][warp][bk]) + v,
                            reinterpret_cast<const uint4 *>(scBase + lin));
                    else if (mnBase)
                        cpAsyncCg16(reinterpret_cast<uint4 *>(mma.s_mn[buf][warp][bk]) + v,
                            reinterpret_cast<const uint4 *>(mnBase + lin));
                    else
                        reinterpret_cast<uint4 *>(mma.s_mn[buf][warp][bk])[v] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            else if (cpSbOk)
            {
                if (lane < 4u && pkt0 < packets)
                {
                    const std::size_t sbLin = static_cast<std::size_t>(pkt0 >> 3u) * stCols + stFirstCol + lane * 8u;
                    cpAsyncCg16(reinterpret_cast<uint4 *>(mma.s_sc[buf][warp][3]) + lane,
                        reinterpret_cast<const uint4 *>(mnBase + sbLin));
                }
            }
            else if (stWarpActive)
            {
                const auto &desc = * ((!IsDown && stBranch) ? mma.uDescPtr : mma.gDescPtr);
                for (unsigned bk = 0u; bk < kStg && (pkt0 + bk) < packets; ++bk)
                {
                    if ((stFirstCol + lane) < stCols)
                    {
                        std::uint32_t packed;
                        if (stPerBlock)
                        {
                            const std::size_t lin = static_cast<std::size_t>(pkt0 + bk) * stCols + stFirstCol + lane;
                            packed = static_cast<std::uint32_t>(ldGlobalCsU16(scBase + lin)) |
                                     (static_cast<std::uint32_t>(mnBase ? ldGlobalCsU16(mnBase + lin) : 0u) << 16u);
                        }
                        else
                        {
                            packed = loadCodedIQ1SMetaPacked(desc, pkt0 + bk, stFirstCol + lane, stCols);
                        }
                        mma.s_sc[buf][warp][bk][lane] = static_cast<std::uint16_t>(packed & 0xffffu);
                        mma.s_mn[buf][warp][bk][lane] = static_cast<std::uint16_t>(packed >> 16u);
                    }
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        auto accumBlockTerm = [](float acc, int32_t dot, float ws, float wm, float sc, float fsa) __attribute__((always_inline)) -> float {
            const float b = device_native_quantised_contract::singleScaleBlock(dot, ws, sc);
            const float c = device_fp32_contract::multiply(device_fp32_contract::multiply(sc, wm), fsa);
            return __fadd_rn(acc, device_native_quantised_contract::accumulate(b, c));
        };

        if (live == 1u)
        {
            unsigned lWarp = warp, lLane = lane;
            asm volatile("" : "+r"(lWarp), "+r"(lLane));
            const std::uint8_t flags = mma.jobCpFlags[lWarp];
            const unsigned cols = mma.jobColumns;
            const unsigned branch = IsDown ? 0u : (lWarp >> 2u);
            const unsigned firstCol = mma.jobCtaCol0 + (IsDown ? lWarp : (lWarp & 3u)) * 32u;
            const bool warpActive = (flags & 64u) != 0u;
            const bool cpPayOk = (flags & 1u) != 0u;
            const bool perBlock = (flags & 8u) != 0u;
            const bool fastCoded = (flags & 16u) != 0u;
            const unsigned tok0 = mma.srcRows[0];
            float tot = 0.0f, part = 0.0f;
            unsigned nextFold = mma.jobWidth;
            auto fetchP = [&](unsigned pkt) __attribute__((always_inline)) -> uint4 {
                if (!cpPayOk || lLane >= 12u) return make_uint4(0u, 0u, 0u, 0u);
                const std::uint8_t *const payBase = (!IsDown && branch) ? mma.uPay : mma.gPay;
                const std::size_t off = (static_cast<std::size_t>(pkt) * cols + firstCol) * 6u;
                return ldGlobalCsV4(reinterpret_cast<const uint4 *>(payBase + off) + lLane);
            };
            auto fetchM = [&](unsigned pkt) __attribute__((always_inline)) -> std::uint32_t {
                if (!warpActive || (firstCol + lLane) >= cols) return 0u;
                if (perBlock)
                {
                    const std::uint16_t *const scBase = (!IsDown && branch) ? mma.uSc : mma.gSc;
                    const std::uint16_t *const mnBase = (!IsDown && branch) ? mma.uMn : mma.gMn;
                    const std::size_t lin = static_cast<std::size_t>(pkt) * cols + firstCol + lLane;
                    return static_cast<std::uint32_t>(ldGlobalCsU16(scBase + lin)) |
                           (static_cast<std::uint32_t>(mnBase ? ldGlobalCsU16(mnBase + lin) : 0u) << 16u);
                }
                const auto &desc = * ((!IsDown && branch) ? mma.uDescPtr : mma.gDescPtr);
                return loadCodedIQ1SMetaPacked(desc, pkt, firstCol + lLane, cols);
            };
            uint4 nextP = (cpPayOk && packets > 0u) ? fetchP(0u) : make_uint4(0u, 0u, 0u, 0u);
            std::uint32_t nextM = (!fastCoded && packets > 0u) ? fetchM(0u) : 0u;
            std::uint16_t curSbD = 0u;
#pragma unroll 1
            for (unsigned pkt = 0u; pkt < packets; ++pkt)
            {
                if (cpPayOk)
                {
                    if (lLane < 12u) reinterpret_cast<uint4 *>(mma.s_pay[0][lWarp][0])[lLane] = nextP;
                }
                else if (warpActive && (firstCol + lLane) < cols)
                {
                    const std::uint8_t *const payBase = (!IsDown && branch) ? mma.uPay : mma.gPay;
                    const std::size_t off = (static_cast<std::size_t>(pkt) * cols + firstCol + lLane) * 6u;
                    for (unsigned b = 0u; b < 6u; ++b)
                        mma.s_pay[0][lWarp][0][lLane * 6u + b] = payBase[off + b];
                }
                std::uint32_t curM = nextM;
                if (fastCoded && (pkt & 7u) == 0u && warpActive && (firstCol + lLane) < cols)
                {
                    const std::uint16_t *const mnBase = (!IsDown && branch) ? mma.uMn : mma.gMn;
                    curSbD = ldGlobalCsU16(mnBase + static_cast<std::size_t>(pkt >> 3u) * cols + firstCol + lLane);
                }
                __syncwarp();
                if (pkt + 1u < packets)
                {
                    if (cpPayOk) nextP = fetchP(pkt + 1u);
                    if (!fastCoded) nextM = fetchM(pkt + 1u);
                }
                if (warpActive)
                {
                    const auto *ap = reinterpret_cast<const uint4 *>(
                        reinterpret_cast<const std::uint32_t *>(mma.inCodes) + static_cast<std::size_t>(tok0) * (packets * 8u) + static_cast<std::size_t>(pkt) * 8u);
                    const uint4 aLo = __ldg(ap), aHi = __ldg(ap + 1);
                    const float sc0 = __ldg(mma.inScales + static_cast<std::size_t>(tok0) * packets + pkt);
                    constexpr int32_t ones = 0x01010101;
                    int32_t sa = __dp4a(static_cast<int32_t>(aLo.w), ones,
                        __dp4a(static_cast<int32_t>(aLo.z), ones,
                            __dp4a(static_cast<int32_t>(aLo.y), ones,
                                __dp4a(static_cast<int32_t>(aLo.x), ones, 0))));
                    sa = __dp4a(static_cast<int32_t>(aHi.w), ones,
                        __dp4a(static_cast<int32_t>(aHi.z), ones,
                            __dp4a(static_cast<int32_t>(aHi.y), ones,
                                __dp4a(static_cast<int32_t>(aHi.x), ones, sa))));
                    const std::uint32_t *p32 = reinterpret_cast<const std::uint32_t *>(mma.s_pay[0][lWarp][0]);
                    const unsigned pair = lLane >> 1u;
                    std::uint32_t lowIdx, hiIdx;
                    if ((lLane & 1u) == 0u)
                    {
                        lowIdx = p32[pair * 3u + 0u];
                        hiIdx = p32[pair * 3u + 1u] & 0xffffu;
                    }
                    else
                    {
                        const std::uint32_t w1 = p32[pair * 3u + 1u];
                        const std::uint32_t w2 = p32[pair * 3u + 2u];
                        lowIdx = (w1 >> 16u) | (w2 << 16u);
                        hiIdx = w2 >> 16u;
                    }
                    if (fastCoded)
                    {
                        const auto dm = native_quantised_superblock::decodeSuperblockMetadata<nqf::IQ1_S.codebook_id>(hiIdx >> 12u, curSbD);
                        curM = static_cast<std::uint32_t>(dm.primary) | (static_cast<std::uint32_t>(dm.secondary) << 16u);
                    }
                    int32_t d = 0;
                    auto stepG = [&](std::uint32_t idx, std::uint32_t ax, std::uint32_t ay) __attribute__((always_inline)) {
                        const uint2 w = mma.iq1Lut8[idx];
                        d = __dp4a(static_cast<int32_t>(ax), static_cast<int32_t>(w.x), d);
                        d = __dp4a(static_cast<int32_t>(ay), static_cast<int32_t>(w.y), d);
                    };
                    stepG(((lowIdx >>  0u) & 0xffu) | (((hiIdx >> 0u) & 7u) << 8u), aLo.x, aLo.y);
                    stepG(((lowIdx >>  8u) & 0xffu) | (((hiIdx >> 3u) & 7u) << 8u), aLo.z, aLo.w);
                    stepG(((lowIdx >> 16u) & 0xffu) | (((hiIdx >> 6u) & 7u) << 8u), aHi.x, aHi.y);
                    stepG(((lowIdx >> 24u) & 0xffu) | (((hiIdx >> 9u) & 7u) << 8u), aHi.z, aHi.w);
                    const float2 fm = __half22float2(*reinterpret_cast<const __half2 *>(&curM));
                    part = accumBlockTerm(part, d, fm.x, fm.y, sc0, static_cast<float>(sa));
                }
                __syncwarp();
                if (pkt + 1u == nextFold || pkt + 1u == packets)
                {
                    tot = moe_accumulate_rn(tot, part);
                    part = 0.0f;
                    nextFold += mma.jobWidth;
                }
            }
            if (packets <= (kParts - 1u) * mma.jobWidth)
                tot = moe_accumulate_rn(tot, 0.0f);
            if constexpr (IsDown)
            {
                if (warpActive && (firstCol + lLane) < cols)
                {
                    const std::size_t gIdx = static_cast<std::size_t>(mma.jobG0);
                    mma.downOut[gIdx * cols + firstCol + lLane] = moe_weight_route_rn(mma.downWeights[gIdx], tot);
                }
                __syncthreads();
            }
            else
            {
                const unsigned wColIdx = lWarp & 3u;
                __syncthreads();
                if (warpActive) mma.epiGU[wColIdx][branch][0][lLane] = tot;
                __syncthreads();
                if (branch == 0u && warpActive)
                {
                    const std::size_t outOff = static_cast<std::size_t>(mma.jobG0) * cols + firstCol;
                    expert::publishExpertDecodeSwiGLUK32(mma.epiGU[wColIdx][0][0][lLane], mma.epiGU[wColIdx][1][0][lLane],
                        mma.swigluCodes + outOff, mma.swigluScales + outOff / 32u, lLane, mma.jobOperandLimit);
                }
                __syncthreads();
            }
            return;
        }

        auto runMma = [&](auto hasHiTag) __attribute__((always_inline)) {
            constexpr bool HasHi = hasHiTag.value;
            const unsigned laneRow = lane >> 2u;
            const unsigned kword = lane & 3u;
            const unsigned r0 = laneRow < mma.jobLive ? laneRow : (mma.jobLive - 1u);
            float tot[4][2] = {};
            float tot2[3] = {};
            float part[4][HasHi ? 4 : 2] = {};
            if constexpr (HasHi)
            {
#pragma unroll
                for (unsigned sub = 0u; sub < 4u; ++sub)
                    mma.totSpill[warp][sub][lane] = 0.0f;
                mma.tot2Spill[warp][lane] = 0.0f;
            }

            unsigned abuf = 0u;
            unsigned nextFold = mma.jobWidth;

#pragma unroll 1
            for (unsigned stagePkt = 0u; packets > 0u && stagePkt < packets + kStg; stagePkt += kStg)
            {
                const unsigned nabuf = (abuf == 2u) ? 0u : (abuf + 1u);
                if (stagePkt < packets)
                {
                    stageAsync(stagePkt, stagePkt == 0u ? 0u : nabuf, (stagePkt >> 2u) & 1u);
                    if (stagePkt == 0u) continue;
                    asm volatile("cp.async.wait_group 1;" ::: "memory");
                }
                else
                {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                }
                __syncthreads();
                const unsigned pkt0 = stagePkt - kStg;
                const unsigned buf = (pkt0 >> 2u) & 1u;

                auto runBk = [&](unsigned bk, bool decodeSb) __attribute__((always_inline)) {
                    const std::uint8_t *p8 = mma.s_pay[buf][warp][bk];
                    const std::uint16_t *p16 = reinterpret_cast<const std::uint16_t *>(p8);
                    if (decodeSb)
                    {
                        const std::uint16_t sbD = mma.s_sc[buf][warp][3][lane];
                        const std::uint16_t hi16 = p16[lane * 3u + 2u];
                        const auto dm = native_quantised_superblock::decodeSuperblockMetadata<nqf::IQ1_S.codebook_id>(hi16 >> 12u, sbD);
                        mma.s_sc[buf][warp][bk][lane] = dm.primary;
                        mma.s_mn[buf][warp][bk][lane] = dm.secondary;
                        __syncwarp();
                    }
                    const unsigned k0 = kword ^ (((r0 >> 2u) & 1u) << 2u);
                    const std::uint32_t a0 = mma.s_a[abuf][bk][r0 ^ bk][k0];
                    const std::uint32_t a2 = mma.s_a[abuf][bk][r0 ^ bk][k0 ^ 4u];
                    const float sc0 = mma.s_as[abuf][bk][r0];
                    constexpr int32_t ones = 0x01010101;
                    int32_t sh0 = __dp4a(static_cast<int32_t>(a0), ones, __dp4a(static_cast<int32_t>(a2), ones, 0));
                    sh0 += __shfl_xor_sync(0xffffffffu, sh0, 1);
                    sh0 += __shfl_xor_sync(0xffffffffu, sh0, 2);
                    const float fsa0 = static_cast<float>(sh0);

                    std::uint32_t a1 = 0u, a3 = 0u;
                    float sc1 = 0.0f, fsa1 = 0.0f;
                    if constexpr (HasHi)
                    {
                        const unsigned liveNow = mma.jobLive;
                        const unsigned r1 = (laneRow + 8u) < liveNow ? (laneRow + 8u) : (liveNow - 1u);
                        const unsigned k1 = kword ^ (((r1 >> 2u) & 1u) << 2u);
                        a1 = mma.s_a[abuf][bk][r1 ^ bk][k1];
                        a3 = mma.s_a[abuf][bk][r1 ^ bk][k1 ^ 4u];
                        sc1 = mma.s_as[abuf][bk][r1];
                        int32_t sh1 = __dp4a(static_cast<int32_t>(a1), ones, __dp4a(static_cast<int32_t>(a3), ones, 0));
                        sh1 += __shfl_xor_sync(0xffffffffu, sh1, 1);
                        sh1 += __shfl_xor_sync(0xffffffffu, sh1, 2);
                        fsa1 = static_cast<float>(sh1);
                    }
                    const std::uint32_t *sc32 = reinterpret_cast<const std::uint32_t *>(mma.s_sc[buf][warp][bk]);
                    const std::uint32_t *mn32 = reinterpret_cast<const std::uint32_t *>(mma.s_mn[buf][warp][bk]);

#pragma unroll
                    for (unsigned sub = 0u; sub < 4u; ++sub)
                    {
                        const unsigned c = sub * 8u + laneRow;
                        const std::uint32_t lo8 = p8[c * 6u + kword];
                        const std::uint32_t hi16 = p16[c * 3u + 2u];
                        const std::uint32_t idx = extractIQ1SIndex(lo8, hi16, kword * 3u);
                        const uint2 w = mma.iq1Lut8[idx];
                        const std::uint32_t sw = __shfl_xor_sync(0xffffffffu, (kword & 1u) ? w.x : w.y, 1);
                        const std::uint32_t pLo = (kword & 1u) ? sw : w.x;
                        const std::uint32_t pHi = (kword & 1u) ? w.y : sw;
                        const std::uint32_t x2 = __shfl_xor_sync(0xffffffffu, (kword & 2u) ? pLo : pHi, 2);
                        const std::uint32_t b0 = (kword & 2u) ? x2 : pLo;
                        const std::uint32_t b1 = (kword & 2u) ? pHi : x2;

                        int32_t dot[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+r"(dot[0]), "+r"(dot[1]), "+r"(dot[2]), "+r"(dot[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                        const std::uint32_t wsPair = sc32[sub * 4u + kword];
                        const std::uint32_t wmPair = mn32[sub * 4u + kword];
                        const float2 ws = __half22float2(*reinterpret_cast<const __half2 *>(&wsPair));
                        const float2 wm = __half22float2(*reinterpret_cast<const __half2 *>(&wmPair));
                        part[sub][0] = accumBlockTerm(part[sub][0], dot[0], ws.x, wm.x, sc0, fsa0);
                        part[sub][1] = accumBlockTerm(part[sub][1], dot[1], ws.y, wm.y, sc0, fsa0);
                        if constexpr (HasHi)
                        {
                            part[sub][2] = accumBlockTerm(part[sub][2], dot[2], ws.x, wm.x, sc1, fsa1);
                            part[sub][3] = accumBlockTerm(part[sub][3], dot[3], ws.y, wm.y, sc1, fsa1);
                        }
                    }
                };

                auto foldParts = [&]() __attribute__((always_inline)) {
#pragma unroll
                    for (unsigned sub = 0u; sub < 4u; ++sub)
                    {
                        tot[sub][0] = moe_accumulate_rn(tot[sub][0], part[sub][0]); part[sub][0] = 0.0f;
                        tot[sub][1] = moe_accumulate_rn(tot[sub][1], part[sub][1]); part[sub][1] = 0.0f;
                        if constexpr (HasHi)
                        {
                            if (sub < 3u) tot2[sub] = moe_accumulate_rn(tot2[sub], part[sub][2]);
                            else mma.tot2Spill[warp][lane] = moe_accumulate_rn(mma.tot2Spill[warp][lane], part[sub][2]);
                            part[sub][2] = 0.0f;
                            mma.totSpill[warp][sub][lane] = moe_accumulate_rn(mma.totSpill[warp][sub][lane], part[sub][3]); part[sub][3] = 0.0f;
                        }
                    }
                    nextFold += mma.jobWidth;
                };

                const std::uint8_t stepFlags = mma.jobCpFlags[warp];
                if ((stepFlags & 32u) != 0u)
                {
                    if constexpr (HasHi)
                    {
#pragma unroll
                        for (unsigned bk = 0u; bk < 4u; ++bk)
                            runBk(bk, true);
                    }
                    else
                    {
#pragma unroll 1
                        for (unsigned bk = 0u; bk < 4u; ++bk)
                            runBk(bk, true);
                    }
                    if (pkt0 + 4u == nextFold || pkt0 + 4u == packets) foldParts();
                }
                else
                {
                    const bool wFastSb = (stepFlags & 4u) != 0u;
                    const bool wActive = (stepFlags & 64u) != 0u;
                    const unsigned bkEnd = (packets - pkt0) < kStg ? (packets - pkt0) : kStg;
#pragma unroll 1
                    for (unsigned bk = 0u; bk < bkEnd; ++bk)
                    {
                        if (wActive) runBk(bk, wFastSb);
                        const unsigned nextPkt = pkt0 + bk + 1u;
                        if (nextPkt == nextFold || nextPkt == packets) foldParts();
                    }
                }
                __syncwarp();
                abuf = nabuf;
            }
            if (packets <= (kParts - 1u) * mma.jobWidth)
            {
#pragma unroll
                for (unsigned sub = 0u; sub < 4u; ++sub)
                {
                    tot[sub][0] = moe_accumulate_rn(tot[sub][0], 0.0f);
                    tot[sub][1] = moe_accumulate_rn(tot[sub][1], 0.0f);
                    if constexpr (HasHi)
                    {
                        if (sub < 3u) tot2[sub] = moe_accumulate_rn(tot2[sub], 0.0f);
                        else mma.tot2Spill[warp][lane] = moe_accumulate_rn(mma.tot2Spill[warp][lane], 0.0f);
                        mma.totSpill[warp][sub][lane] = moe_accumulate_rn(mma.totSpill[warp][sub][lane], 0.0f);
                    }
                }
            }

            // Coalesced epilogue reusing s_pay+s_sc+s_mn union (20 KB >= 16 KB needed for epiDown/epiGU!).
            __syncthreads();
            unsigned eWarp = warp, eLane = lane;
            asm volatile("" : "+r"(eWarp), "+r"(eLane));
            const unsigned eLaneRow = eLane >> 2u;
            const unsigned eKword = eLane & 3u;
            const std::uint8_t epiFlags = mma.jobCpFlags[eWarp];
            const bool warpActive = (epiFlags & 64u) != 0u;
            const unsigned wColIdx = IsDown ? eWarp : (eWarp & 3u);
            const unsigned outG0 = mma.jobG0;
            const unsigned outCols = mma.jobColumns;
            const unsigned outLive = mma.jobLive;
            const unsigned outFirstCol = mma.jobCtaCol0 + wColIdx * 32u;
            const unsigned cLo = eKword * 2u;
            const unsigned cHi = cLo + 1u;
            if constexpr (IsDown)
            {
                if (warpActive)
                {
                    if (eLaneRow < outLive)
                    {
#pragma unroll
                        for (unsigned sub = 0u; sub < 4u; ++sub)
                        {
                            mma.epiDown[eWarp][eLaneRow][sub * 8u + cLo] = tot[sub][0];
                            mma.epiDown[eWarp][eLaneRow][sub * 8u + cHi] = tot[sub][1];
                        }
                    }
                    if constexpr (HasHi)
                    {
                        if ((eLaneRow + 8u) < outLive)
                        {
#pragma unroll
                            for (unsigned sub = 0u; sub < 4u; ++sub)
                            {
                                mma.epiDown[eWarp][eLaneRow + 8u][sub * 8u + cLo] = (sub < 3u) ? tot2[sub] : mma.tot2Spill[eWarp][eLane];
                                mma.epiDown[eWarp][eLaneRow + 8u][sub * 8u + cHi] = mma.totSpill[eWarp][sub][eLane];
                            }
                        }
                    }
                    __syncwarp();
                    if ((outFirstCol + eLane) < outCols)
                    {
                        const float *const dW = mma.downWeights;
                        float *const dO = mma.downOut;
                        for (unsigned r = 0u; r < outLive; ++r)
                        {
                            const std::size_t gIdx = static_cast<std::size_t>(outG0 + r);
                            dO[gIdx * outCols + outFirstCol + eLane] =
                                moe_weight_route_rn(dW[gIdx], mma.epiDown[eWarp][r][eLane]);
                        }
                    }
                }
                __syncthreads();
            }
            else
            {
                const unsigned branch = eWarp >> 2u;
                if (warpActive)
                {
                    if (eLaneRow < outLive)
                    {
#pragma unroll
                        for (unsigned sub = 0u; sub < 4u; ++sub)
                        {
                            mma.epiGU[wColIdx][branch][eLaneRow][sub * 8u + cLo] = tot[sub][0];
                            mma.epiGU[wColIdx][branch][eLaneRow][sub * 8u + cHi] = tot[sub][1];
                        }
                    }
                    if constexpr (HasHi)
                    {
                        if ((eLaneRow + 8u) < outLive)
                        {
#pragma unroll
                            for (unsigned sub = 0u; sub < 4u; ++sub)
                            {
                                mma.epiGU[wColIdx][branch][eLaneRow + 8u][sub * 8u + cLo] = (sub < 3u) ? tot2[sub] : mma.tot2Spill[eWarp][eLane];
                                mma.epiGU[wColIdx][branch][eLaneRow + 8u][sub * 8u + cHi] = mma.totSpill[eWarp][sub][eLane];
                            }
                        }
                    }
                }
                __syncthreads();
                if (warpActive)
                {
                    // Both warps per col-group publish in parallel: branch 0 handles rows 0..7, branch 1 handles rows 8..15!
                    const unsigned rBase = branch * 8u;
                    const unsigned rLim = HasHi ? (rBase + 8u) : 8u;
                    if (HasHi || branch == 0u)
                    {
                        std::int8_t *const sC = mma.swigluCodes;
                        float *const sS = mma.swigluScales;
                        const float opLim = mma.jobOperandLimit;
                        for (unsigned r = rBase; r < rLim && r < outLive; ++r)
                        {
                            const std::size_t outOff = static_cast<std::size_t>(outG0 + r) * outCols + outFirstCol;
                            expert::publishExpertDecodeSwiGLUK32(mma.epiGU[wColIdx][0][r][eLane], mma.epiGU[wColIdx][1][r][eLane],
                                sC + outOff, sS + outOff / 32u, eLane, opLim);
                        }
                    }
                }
                __syncthreads();
            }
        };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        if (live <= 8u) runMma(std::false_type{});
        else runMma(std::true_type{});
#else
        runMma(std::true_type{});
#endif
#else
        (void)gDesc; (void)uDesc; (void)inCodes; (void)inScales; (void)reduction; (void)columns;
        (void)ctaCol0; (void)operandLimit; (void)g0; (void)live; (void)swigluCodes; (void)swigluScales;
        (void)downWeights; (void)downOut; (void)mma;
        __trap();
#endif
    }

    /**
     * @brief Wave 7 1-barrier 4-pkt double-buffered cp.async 256-col/CTA Q2_K Down Tensor-Core m16n8k16 tile.
     * @details Exact 0-ULP dual-scale asymmetric Q2_K Down projection (`dualScaleBlock` + `dualScaleCorrection`),
     *          replacing slow 4-row DP4A on Q2_K layers for 4x speedup across both PerBlockPlanes and Coded layouts.
     */
    __device__ __forceinline__ void runQ2K256ColDownCp4(
        const DeviceNativeQuantisedMatrixDesc &dDesc,
        const std::int8_t *inCodes,
        const float *inScales,
        unsigned reduction,
        unsigned columns,
        unsigned ctaCol0,
        unsigned g0,
        unsigned live,
        const float *downWeights,
        float *downOut,
        CountedPrefillCp4Q2KScratch &q2k)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr unsigned kParts = 16u;
        constexpr unsigned kStg = 4u;
        if (!native_quantised_desc_shape_ok<nqf::Q2_K.codebook_id>(dDesc, static_cast<int>(columns), static_cast<int>(reduction)))
            __trap();
        const unsigned packets = reduction / 32u;
        const unsigned width = (packets + kParts - 1u) / kParts;
        unsigned tid = threadIdx.x;
        asm volatile("" : "+r"(tid));
        const unsigned warp = tid >> 5u;
        const unsigned lane = tid & 31u;
        {
            const unsigned firstColInit = ctaCol0 + warp * 32u;
            const bool warpActiveInit = (firstColInit < columns);
            const bool perBlockInit =
                nativeQuantisedLayoutRepresentation(dDesc.metadata_layout) == NativeQuantisedMetadataRepresentation::PerBlockPlanes;
            const bool fastCodedInit = !perBlockInit &&
                nativeQuantisedLayoutRepresentation(dDesc.metadata_layout) == NativeQuantisedMetadataRepresentation::SuperblockCoded &&
                nativeQuantisedLayoutPhase(dDesc.metadata_layout) == 0u &&
                nativeQuantisedLayoutCodeBitShift(dDesc.metadata_layout) == 0u;
            if (tid == 0u)
            {
                q2k.dDescPtr = &dDesc;
                q2k.dPay = dDesc.payload;
                q2k.dSc = static_cast<const std::uint16_t *>(dDesc.scales);
                q2k.dHi = static_cast<const std::uint16_t *>(dDesc.mins);
                q2k.dEm = static_cast<const std::uint32_t *>(dDesc.emins);
                q2k.inCodes = inCodes;
                q2k.inScales = inScales;
                q2k.downWeights = downWeights;
                q2k.downOut = downOut;
                q2k.jobG0 = g0;
                q2k.jobCtaCol0 = ctaCol0;
                q2k.jobColumns = columns;
                q2k.jobLive = live;
                q2k.jobWidth = width;
            }
            if (lane == 0u)
            {
                const bool cpPayOk = warpActiveInit && ((reinterpret_cast<std::uintptr_t>(dDesc.payload) & 15u) == 0u) && ((firstColInit + 32u) <= columns);
                const bool cpMetaOk = cpPayOk && perBlockInit && ((reinterpret_cast<std::uintptr_t>(dDesc.scales) & 15u) == 0u) &&
                    (!dDesc.mins || (reinterpret_cast<std::uintptr_t>(dDesc.mins) & 15u) == 0u) &&
                    (!dDesc.emins || (reinterpret_cast<std::uintptr_t>(dDesc.emins) & 15u) == 0u);
                const bool cpSbOk = cpPayOk && fastCodedInit && dDesc.scales && dDesc.mins &&
                    ((reinterpret_cast<std::uintptr_t>(dDesc.scales) & 15u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(dDesc.mins) & 15u) == 0u);
                q2k.jobCpFlags[warp] = static_cast<std::uint8_t>(
                    (cpPayOk ? 1u : 0u) | (cpMetaOk ? 2u : 0u) | (cpSbOk ? 4u : 0u) |
                    (perBlockInit ? 8u : 0u) | (fastCodedInit ? 16u : 0u) | (warpActiveInit ? 32u : 0u));
            }
        }
        __syncthreads();

        auto stageAsync = [&](unsigned pkt0, unsigned abuf, unsigned buf) __attribute__((always_inline)) {
            const auto *actW = reinterpret_cast<const std::uint32_t *>(q2k.inCodes);
            const auto *payBase = reinterpret_cast<const uint2 *>(q2k.dPay);
            const std::uint16_t *const scBase = q2k.dSc;
            const std::uint16_t *const hiBase = q2k.dHi;
            const std::uint32_t *const emBase = q2k.dEm;
            const std::uint8_t flags = q2k.jobCpFlags[warp];
            const unsigned stFirstCol = q2k.jobCtaCol0 + warp * 32u;
            const unsigned stCols = q2k.jobColumns;
            const unsigned stLive = q2k.jobLive;
            const bool cpPayOk = (flags & 1u) != 0u;
            const bool cpMetaOk = (flags & 2u) != 0u;
            const bool cpSbOk = (flags & 4u) != 0u;
            const bool stPerBlock = (flags & 8u) != 0u;
            const bool stWarpActive = (flags & 32u) != 0u;
            if (tid < 128u)
            {
                const unsigned rr = tid >> 3u;
                const unsigned bk = (tid >> 1u) & 3u;
                const unsigned h = tid & 1u;
                const unsigned rrS = rr ^ bk;
                const unsigned hS = h ^ ((rr >> 2u) & 1u);
                if (rr < stLive && (pkt0 + bk) < packets)
                {
                    const unsigned tok = q2k.srcRows[rr];
                    cpAsyncCa16(reinterpret_cast<uint4 *>(q2k.s_a[abuf][bk][rrS]) + hS,
                        reinterpret_cast<const uint4 *>(actW + static_cast<std::size_t>(tok) * (packets * 8u) +
                            static_cast<std::size_t>(pkt0 + bk) * 8u) + h);
                }
                else
                {
                    reinterpret_cast<uint4 *>(q2k.s_a[abuf][bk][rrS])[hS] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            else if (tid < 192u)
            {
                const unsigned id = tid - 128u;
                const unsigned rr = id >> 2u;
                const unsigned bk = id & 3u;
                q2k.s_as[abuf][bk][rr] = (rr < stLive && (pkt0 + bk) < packets)
                    ? __ldg(q2k.inScales + static_cast<std::size_t>(q2k.srcRows[rr]) * packets + (pkt0 + bk))
                    : 0.0f;
            }
            if (cpPayOk)
            {
#pragma unroll
                for (unsigned t = 0u; t < 2u; ++t)
                {
                    const unsigned idx = t * 32u + lane;
                    const unsigned bk = idx >> 4u;
                    const unsigned v = idx & 15u;
                    if ((pkt0 + bk) < packets)
                    {
                        const std::size_t lin = static_cast<std::size_t>(pkt0 + bk) * stCols + stFirstCol + v * 2u;
                        cpAsyncCg16(reinterpret_cast<uint4 *>(q2k.s_pay[buf][warp][bk]) + v,
                            reinterpret_cast<const uint4 *>(payBase + lin));
                    }
                }
            }
            else if (stWarpActive)
            {
                for (unsigned bk = 0u; bk < kStg && (pkt0 + bk) < packets; ++bk)
                    if ((stFirstCol + lane) < stCols)
                        q2k.s_pay[buf][warp][bk][lane] = payBase[static_cast<std::size_t>(pkt0 + bk) * stCols + stFirstCol + lane];
            }
            if (cpMetaOk)
            {
                const unsigned isHi = lane >> 4u;
                const unsigned idx = lane & 15u;
                const unsigned bk = idx >> 2u;
                const unsigned v = idx & 3u;
                if ((pkt0 + bk) < packets)
                {
                    const std::size_t lin = static_cast<std::size_t>(pkt0 + bk) * stCols + stFirstCol + v * 8u;
                    if (!isHi)
                        cpAsyncCg16(reinterpret_cast<uint4 *>(q2k.s_sc[buf][warp][bk]) + v,
                            reinterpret_cast<const uint4 *>(scBase + lin));
                    else if (hiBase)
                        cpAsyncCg16(reinterpret_cast<uint4 *>(q2k.s_hi[buf][warp][bk]) + v,
                            reinterpret_cast<const uint4 *>(hiBase + lin));
                    else
                        reinterpret_cast<uint4 *>(q2k.s_hi[buf][warp][bk])[v] = make_uint4(0u, 0u, 0u, 0u);
                }
                const unsigned ebk = lane >> 3u;
                const unsigned ev = lane & 7u;
                if ((pkt0 + ebk) < packets)
                {
                    const std::size_t lin = static_cast<std::size_t>(pkt0 + ebk) * stCols + stFirstCol + ev * 4u;
                    if (emBase)
                        cpAsyncCg16(reinterpret_cast<uint4 *>(q2k.s_em[buf][warp][ebk]) + ev,
                            reinterpret_cast<const uint4 *>(emBase + lin));
                    else
                        reinterpret_cast<uint4 *>(q2k.s_em[buf][warp][ebk])[ev] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            else if (cpSbOk)
            {
                if (lane < 16u)
                {
                    const unsigned bk = lane >> 2u;
                    const unsigned v = lane & 3u;
                    if ((pkt0 + bk) < packets)
                    {
                        const std::size_t lin = static_cast<std::size_t>(pkt0 + bk) * stCols + stFirstCol + v * 8u;
                        cpAsyncCg16(reinterpret_cast<uint4 *>(q2k.s_sc[buf][warp][bk]) + v,
                            reinterpret_cast<const uint4 *>(scBase + lin));
                    }
                }
                else if (lane < 24u && pkt0 < packets)
                {
                    const unsigned v = lane - 16u;
                    const std::size_t sbLin = static_cast<std::size_t>(pkt0 >> 3u) * stCols + stFirstCol + v * 4u;
                    cpAsyncCg16(reinterpret_cast<uint4 *>(q2k.s_em[buf][warp][3]) + v,
                        reinterpret_cast<const uint4 *>(reinterpret_cast<const std::uint32_t *>(hiBase) + sbLin));
                }
            }
            else if (stWarpActive)
            {
                const auto meta = native_quantised_scale::metadataPlanes(*q2k.dDescPtr);
                for (unsigned bk = 0u; bk < kStg && (pkt0 + bk) < packets; ++bk)
                {
                    if ((stFirstCol + lane) < stCols)
                    {
                        if (stPerBlock)
                        {
                            const std::size_t lin = static_cast<std::size_t>(pkt0 + bk) * stCols + stFirstCol + lane;
                            q2k.s_sc[buf][warp][bk][lane] = ldGlobalCsU16(scBase + lin);
                            q2k.s_hi[buf][warp][bk][lane] = hiBase ? ldGlobalCsU16(hiBase + lin) : 0u;
                            q2k.s_em[buf][warp][bk][lane] = emBase ? __ldg(emBase + lin) : 0u;
                        }
                        else
                        {
                            const auto dm = native_quantised_scale::loadBlockMetadata<nqf::Q2_K.codebook_id>(
                                meta, native_quantised_scale::blockMajorAddress(meta, static_cast<int>(pkt0 + bk),
                                    static_cast<int>(stFirstCol + lane), static_cast<int>(stCols)));
                            q2k.s_sc[buf][warp][bk][lane] = dm.primary;
                            q2k.s_hi[buf][warp][bk][lane] = dm.secondary;
                            q2k.s_em[buf][warp][bk][lane] = dm.emin;
                        }
                    }
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        auto accumQ2K = [](float acc, int32_t ldot, int32_t hdot, float slo, float shi, float mlo, float mhi,
                           float sc, float fsl, float fsh) __attribute__((always_inline)) -> float {
            const float b = device_fp32_contract::multiply(sc,
                device_fp32_contract::add(
                    device_fp32_contract::multiply(slo, static_cast<float>(ldot)),
                    device_fp32_contract::multiply(shi, static_cast<float>(hdot))));
            const float c = device_fp32_contract::multiply(sc,
                device_fp32_contract::add(
                    device_fp32_contract::multiply(mlo, fsl),
                    device_fp32_contract::multiply(mhi, fsh)));
            return __fadd_rn(acc, device_native_quantised_contract::accumulate(b, c));
        };

        if (live == 1u)
        {
            const std::uint8_t flags = q2k.jobCpFlags[warp];
            const unsigned firstCol = q2k.jobCtaCol0 + warp * 32u;
            const bool warpActive = (flags & 32u) != 0u;
            const bool perBlock = (flags & 8u) != 0u;
            const bool fastCoded = (flags & 16u) != 0u;
            const unsigned rowWords = packets * 8u;
            const unsigned tok0 = q2k.srcRows[0];
            const auto *payBase = reinterpret_cast<const uint2 *>(q2k.dPay);
            float tot = 0.0f, part = 0.0f;
            unsigned nextFold = width;
            std::uint32_t curSb = 0u;
#pragma unroll 1
            for (unsigned pkt = 0u; pkt < packets; ++pkt)
            {
                if (warpActive && (firstCol + lane) < columns)
                {
                    if (fastCoded && (pkt & 7u) == 0u)
                        curSb = __ldg(reinterpret_cast<const std::uint32_t *>(q2k.dHi) + static_cast<std::size_t>(pkt >> 3u) * columns + firstCol + lane);
                    const auto *ap = reinterpret_cast<const uint4 *>(
                        reinterpret_cast<const std::uint32_t *>(q2k.inCodes) + static_cast<std::size_t>(tok0) * rowWords + static_cast<std::size_t>(pkt) * 8u);
                    const uint4 aLo = __ldg(ap), aHi = __ldg(ap + 1);
                    const float sc0 = __ldg(q2k.inScales + static_cast<std::size_t>(tok0) * packets + pkt);
                    constexpr int32_t ones = 0x01010101;
                    const int32_t sl = __dp4a(static_cast<int32_t>(aLo.w), ones,
                        __dp4a(static_cast<int32_t>(aLo.z), ones,
                            __dp4a(static_cast<int32_t>(aLo.y), ones,
                                __dp4a(static_cast<int32_t>(aLo.x), ones, 0))));
                    const int32_t sh = __dp4a(static_cast<int32_t>(aHi.w), ones,
                        __dp4a(static_cast<int32_t>(aHi.z), ones,
                            __dp4a(static_cast<int32_t>(aHi.y), ones,
                                __dp4a(static_cast<int32_t>(aHi.x), ones, 0))));
                    const std::size_t lin = static_cast<std::size_t>(pkt) * columns + firstCol + lane;
                    const uint2 w2 = __ldg(payBase + lin);
                    int32_t dl = __dp4a(static_cast<int32_t>(aLo.x), static_cast<int32_t>((w2.x >> 0u) & 0x03030303u), 0);
                    dl = __dp4a(static_cast<int32_t>(aLo.y), static_cast<int32_t>((w2.x >> 2u) & 0x03030303u), dl);
                    dl = __dp4a(static_cast<int32_t>(aLo.z), static_cast<int32_t>((w2.x >> 4u) & 0x03030303u), dl);
                    dl = __dp4a(static_cast<int32_t>(aLo.w), static_cast<int32_t>((w2.x >> 6u) & 0x03030303u), dl);
                    int32_t dh = __dp4a(static_cast<int32_t>(aHi.x), static_cast<int32_t>((w2.y >> 0u) & 0x03030303u), 0);
                    dh = __dp4a(static_cast<int32_t>(aHi.y), static_cast<int32_t>((w2.y >> 2u) & 0x03030303u), dh);
                    dh = __dp4a(static_cast<int32_t>(aHi.z), static_cast<int32_t>((w2.y >> 4u) & 0x03030303u), dh);
                    dh = __dp4a(static_cast<int32_t>(aHi.w), static_cast<int32_t>((w2.y >> 6u) & 0x03030303u), dh);
                    std::uint16_t sLoB, sHiB;
                    std::uint32_t emB;
                    if (fastCoded)
                    {
                        const auto dm = native_quantised_superblock::decodeSuperblockMetadata<nqf::Q2_K.codebook_id>(ldGlobalCsU16(q2k.dSc + lin), curSb);
                        sLoB = dm.primary; sHiB = dm.secondary; emB = dm.emin;
                    }
                    else if (perBlock)
                    {
                        sLoB = ldGlobalCsU16(q2k.dSc + lin);
                        sHiB = q2k.dHi ? ldGlobalCsU16(q2k.dHi + lin) : 0u;
                        emB = q2k.dEm ? __ldg(q2k.dEm + lin) : 0u;
                    }
                    else
                    {
                        const auto meta = native_quantised_scale::metadataPlanes(*q2k.dDescPtr);
                        const auto dm = native_quantised_scale::loadBlockMetadata<nqf::Q2_K.codebook_id>(
                            meta, native_quantised_scale::blockMajorAddress(meta, static_cast<int>(pkt),
                                static_cast<int>(firstCol + lane), static_cast<int>(columns)));
                        sLoB = dm.primary; sHiB = dm.secondary; emB = dm.emin;
                    }
                    const float slo = __half2float(__ushort_as_half(sLoB));
                    const float shi = __half2float(__ushort_as_half(sHiB));
                    const float2 fm = __half22float2(*reinterpret_cast<const __half2 *>(&emB));
                    part = accumQ2K(part, dl, dh, slo, shi, fm.x, fm.y, sc0, static_cast<float>(sl), static_cast<float>(sh));
                }
                if (pkt + 1u == nextFold || pkt + 1u == packets)
                {
                    tot = moe_accumulate_rn(tot, part);
                    part = 0.0f;
                    nextFold += width;
                }
            }
            if (packets <= (kParts - 1u) * width)
                tot = moe_accumulate_rn(tot, 0.0f);
            if (warpActive && (firstCol + lane) < columns)
            {
                const std::size_t gIdx = static_cast<std::size_t>(q2k.jobG0);
                q2k.downOut[gIdx * columns + firstCol + lane] = moe_weight_route_rn(q2k.downWeights[gIdx], tot);
            }
            __syncthreads();
            return;
        }

        auto runMma = [&](auto hasHiTag) __attribute__((always_inline)) {
            constexpr bool HasHi = hasHiTag.value;
            const unsigned laneRow = lane >> 2u;
            const unsigned kword = lane & 3u;
            const unsigned r0 = laneRow < q2k.jobLive ? laneRow : (q2k.jobLive - 1u);
            float tot[4][2] = {};
            float part[4][HasHi ? 4 : 2] = {};
            if constexpr (HasHi)
            {
#pragma unroll
                for (unsigned sub = 0u; sub < 4u; ++sub)
                {
                    q2k.totSpill[warp][sub][0][lane] = 0.0f;
                    q2k.totSpill[warp][sub][1][lane] = 0.0f;
                }
            }

            unsigned abuf = 0u;
            unsigned nextFold = q2k.jobWidth;
#pragma unroll 1
            for (unsigned stagePkt = 0u; packets > 0u && stagePkt < packets + kStg; stagePkt += kStg)
            {
                const unsigned nabuf = (abuf == 2u) ? 0u : (abuf + 1u);
                if (stagePkt < packets)
                {
                    stageAsync(stagePkt, stagePkt == 0u ? 0u : nabuf, (stagePkt >> 2u) & 1u);
                    if (stagePkt == 0u) continue;
                    asm volatile("cp.async.wait_group 1;" ::: "memory");
                }
                else
                {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                }
                __syncthreads();
                const unsigned pkt0 = stagePkt - kStg;
                const unsigned buf = (pkt0 >> 2u) & 1u;
                const unsigned bkEnd = (packets - pkt0) < kStg ? (packets - pkt0) : kStg;
                const std::uint8_t stepFlags = q2k.jobCpFlags[warp];
                const bool wActive = (stepFlags & 32u) != 0u;
                const bool wFastSb = (stepFlags & 4u) != 0u;
#pragma unroll 1
                for (unsigned bk = 0u; bk < bkEnd; ++bk)
                {
                    if (wActive)
                    {
                        if (wFastSb)
                        {
                            const std::uint32_t sbW = q2k.s_em[buf][warp][3][lane];
                            const std::uint16_t code = q2k.s_sc[buf][warp][bk][lane];
                            const auto dm = native_quantised_superblock::decodeSuperblockMetadata<nqf::Q2_K.codebook_id>(code, sbW);
                            q2k.s_sc[buf][warp][bk][lane] = dm.primary;
                            q2k.s_hi[buf][warp][bk][lane] = dm.secondary;
                            q2k.s_em[buf][warp][bk][lane] = dm.emin;
                            __syncwarp();
                        }
                        const unsigned k0 = kword ^ (((r0 >> 2u) & 1u) << 2u);
                        const std::uint32_t a0 = q2k.s_a[abuf][bk][r0 ^ bk][k0];
                        const std::uint32_t a2 = q2k.s_a[abuf][bk][r0 ^ bk][k0 ^ 4u];
                        const float sc0 = q2k.s_as[abuf][bk][r0];
                        constexpr int32_t ones = 0x01010101;
                        int32_t sl0 = __dp4a(static_cast<int32_t>(a0), ones, 0);
                        sl0 += __shfl_xor_sync(0xffffffffu, sl0, 1);
                        sl0 += __shfl_xor_sync(0xffffffffu, sl0, 2);
                        int32_t sh0 = __dp4a(static_cast<int32_t>(a2), ones, 0);
                        sh0 += __shfl_xor_sync(0xffffffffu, sh0, 1);
                        sh0 += __shfl_xor_sync(0xffffffffu, sh0, 2);
                        const float fsl0 = static_cast<float>(sl0), fsh0 = static_cast<float>(sh0);

                        std::uint32_t a1 = 0u, a3 = 0u;
                        float sc1 = 0.0f, fsl1 = 0.0f, fsh1 = 0.0f;
                        if constexpr (HasHi)
                        {
                            const unsigned liveNow = q2k.jobLive;
                            const unsigned r1 = (laneRow + 8u) < liveNow ? (laneRow + 8u) : (liveNow - 1u);
                            const unsigned k1 = kword ^ (((r1 >> 2u) & 1u) << 2u);
                            a1 = q2k.s_a[abuf][bk][r1 ^ bk][k1];
                            a3 = q2k.s_a[abuf][bk][r1 ^ bk][k1 ^ 4u];
                            sc1 = q2k.s_as[abuf][bk][r1];
                            int32_t sl1 = __dp4a(static_cast<int32_t>(a1), ones, 0);
                            sl1 += __shfl_xor_sync(0xffffffffu, sl1, 1);
                            sl1 += __shfl_xor_sync(0xffffffffu, sl1, 2);
                            int32_t sh1 = __dp4a(static_cast<int32_t>(a3), ones, 0);
                            sh1 += __shfl_xor_sync(0xffffffffu, sh1, 1);
                            sh1 += __shfl_xor_sync(0xffffffffu, sh1, 2);
                            fsl1 = static_cast<float>(sl1);
                            fsh1 = static_cast<float>(sh1);
                        }
                        const uint2 *pw = q2k.s_pay[buf][warp][bk];
                        const std::uint32_t *slo32 = reinterpret_cast<const std::uint32_t *>(q2k.s_sc[buf][warp][bk]);
                        const std::uint32_t *shi32 = reinterpret_cast<const std::uint32_t *>(q2k.s_hi[buf][warp][bk]);
                        const std::uint32_t *pem = q2k.s_em[buf][warp][bk];
#pragma unroll
                        for (unsigned sub = 0u; sub < 4u; ++sub)
                        {
                            const uint2 w2 = pw[sub * 8u + laneRow];
                            const std::uint32_t b0 = (w2.x >> (2u * kword)) & 0x03030303u;
                            const std::uint32_t b1 = (w2.y >> (2u * kword)) & 0x03030303u;
                            int32_t dl[4] = {0, 0, 0, 0}, dh[4] = {0, 0, 0, 0};
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                : "+r"(dl[0]), "+r"(dl[1]), "+r"(dl[2]), "+r"(dl[3]) : "r"(a0), "r"(a1), "r"(b0));
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                : "+r"(dh[0]), "+r"(dh[1]), "+r"(dh[2]), "+r"(dh[3]) : "r"(a2), "r"(a3), "r"(b1));
                            const std::uint32_t slPair = slo32[sub * 4u + kword];
                            const std::uint32_t shPair = shi32[sub * 4u + kword];
                            const float2 slo = __half22float2(*reinterpret_cast<const __half2 *>(&slPair));
                            const float2 shi = __half22float2(*reinterpret_cast<const __half2 *>(&shPair));
                            const unsigned c0 = sub * 8u + kword * 2u;
                            const std::uint32_t em0 = pem[c0], em1 = pem[c0 + 1u];
                            const float2 m0 = __half22float2(*reinterpret_cast<const __half2 *>(&em0));
                            const float2 m1 = __half22float2(*reinterpret_cast<const __half2 *>(&em1));
                            part[sub][0] = accumQ2K(part[sub][0], dl[0], dh[0], slo.x, shi.x, m0.x, m0.y, sc0, fsl0, fsh0);
                            part[sub][1] = accumQ2K(part[sub][1], dl[1], dh[1], slo.y, shi.y, m1.x, m1.y, sc0, fsl0, fsh0);
                            if constexpr (HasHi)
                            {
                                part[sub][2] = accumQ2K(part[sub][2], dl[2], dh[2], slo.x, shi.x, m0.x, m0.y, sc1, fsl1, fsh1);
                                part[sub][3] = accumQ2K(part[sub][3], dl[3], dh[3], slo.y, shi.y, m1.x, m1.y, sc1, fsl1, fsh1);
                            }
                        }
                    }
                    const unsigned nextPkt = pkt0 + bk + 1u;
                    if (nextPkt == nextFold || nextPkt == packets)
                    {
#pragma unroll
                        for (unsigned sub = 0u; sub < 4u; ++sub)
                        {
                            tot[sub][0] = moe_accumulate_rn(tot[sub][0], part[sub][0]); part[sub][0] = 0.0f;
                            tot[sub][1] = moe_accumulate_rn(tot[sub][1], part[sub][1]); part[sub][1] = 0.0f;
                            if constexpr (HasHi)
                            {
                                q2k.totSpill[warp][sub][0][lane] = moe_accumulate_rn(q2k.totSpill[warp][sub][0][lane], part[sub][2]); part[sub][2] = 0.0f;
                                q2k.totSpill[warp][sub][1][lane] = moe_accumulate_rn(q2k.totSpill[warp][sub][1][lane], part[sub][3]); part[sub][3] = 0.0f;
                            }
                        }
                        nextFold += q2k.jobWidth;
                    }
                }
                __syncwarp();
                abuf = nabuf;
            }
            if (packets <= (kParts - 1u) * q2k.jobWidth)
            {
#pragma unroll
                for (unsigned sub = 0u; sub < 4u; ++sub)
                {
                    tot[sub][0] = moe_accumulate_rn(tot[sub][0], 0.0f);
                    tot[sub][1] = moe_accumulate_rn(tot[sub][1], 0.0f);
                    if constexpr (HasHi)
                    {
                        q2k.totSpill[warp][sub][0][lane] = moe_accumulate_rn(q2k.totSpill[warp][sub][0][lane], 0.0f);
                        q2k.totSpill[warp][sub][1][lane] = moe_accumulate_rn(q2k.totSpill[warp][sub][1][lane], 0.0f);
                    }
                }
            }

            __syncthreads();
            const unsigned outG0 = q2k.jobG0;
            const unsigned outCols = q2k.jobColumns;
            const unsigned outLive = q2k.jobLive;
            const unsigned outFirstCol = q2k.jobCtaCol0 + warp * 32u;
            const bool warpActive = (q2k.jobCpFlags[warp] & 32u) != 0u;
            const unsigned cLo = kword * 2u;
            const unsigned cHi = cLo + 1u;
            auto *epi = reinterpret_cast<float (*)[16][32]>(q2k.s_pay);
            if (warpActive)
            {
                if (laneRow < outLive)
                {
#pragma unroll
                    for (unsigned sub = 0u; sub < 4u; ++sub)
                    {
                        epi[warp][laneRow][sub * 8u + cLo] = tot[sub][0];
                        epi[warp][laneRow][sub * 8u + cHi] = tot[sub][1];
                    }
                }
                if constexpr (HasHi)
                {
                    if ((laneRow + 8u) < outLive)
                    {
#pragma unroll
                        for (unsigned sub = 0u; sub < 4u; ++sub)
                        {
                            epi[warp][laneRow + 8u][sub * 8u + cLo] = q2k.totSpill[warp][sub][0][lane];
                            epi[warp][laneRow + 8u][sub * 8u + cHi] = q2k.totSpill[warp][sub][1][lane];
                        }
                    }
                }
                __syncwarp();
                if ((outFirstCol + lane) < outCols)
                {
                    const float *const dW = q2k.downWeights;
                    float *const dO = q2k.downOut;
                    for (unsigned r = 0u; r < outLive; ++r)
                    {
                        const std::size_t gIdx = static_cast<std::size_t>(outG0 + r);
                        dO[gIdx * outCols + outFirstCol + lane] =
                            moe_weight_route_rn(dW[gIdx], epi[warp][r][lane]);
                    }
                }
            }
            __syncthreads();
        };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        if (live <= 8u) runMma(std::false_type{});
        else runMma(std::true_type{});
#else
        runMma(std::true_type{});
#endif
#else
        (void)dDesc; (void)inCodes; (void)inScales; (void)reduction; (void)columns;
        (void)ctaCol0; (void)g0; (void)live; (void)downWeights; (void)downOut; (void)q2k;
        __trap();
#endif
    }

    /**
     * @brief Wave 8 slim-SMEM zero-ABI counted prefill post megakernel.
     * @details Uses 3-bank/2-bank cp.async Q8_0 wo_a, CTA-staged 16x256 Tensor-Core Q8_0 wo_b & shared,
     *          4x4 FFN mixer + 4x8 BF16 router, 3-bucket LPT pass ordering (live>8, 2..8, 1) + per-invocation
     *          workspace-owned dynamic work-stealing counters (staged in a.commit.routed[0..1] before Phase 7
     *          overwrites a.commit.routed), and unified unrolled SuperblockCoded cp.async Warp-Split IQ1_S / Q2_K
     *          Tensor-Core MoE (100% 0-ULP).
     */
    template<std::uint8_t DownCB>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    __global__ __launch_bounds__(cuda_detail::kThreads, 2) void countedPrefillPostFastKernel(
#else
    __global__ __launch_bounds__(cuda_detail::kThreads) void countedPrefillPostFastKernel(
#endif
        const __grid_constant__ NativePrefillPostArguments args, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(args.rows.activeRows());
        if (!rows || gridDim.x != countedPrefillPostFastBlocks(args, rows, resident)) __trap();
        __shared__ CountedPrefillFastScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        const auto &a = args.compute;

        // 1) Attention output wo_a (cp.async Q8_0) + wo_b (CTA-staged 16x256 Tensor-Core Q8_0) + HC write.
        publishPrefillLowRankQ8Fast(a.prefix.attention.projection.lowRank, rows, scratch.lowRank, grid);
        publishPrefillQ8Mma<true>(a.prefix.attention.projection.output, a.prefix.attention.projection.bank,
            rows, scratch, grid);
        publishResidentAttentionHC(a.prefix.attention.trunk, rows, grid);

        // 2) 4x4 FFN HC mixer + full-CTA cell-Sinkhorn HC read + 4x8 BF16 router + scored top-k selection.
        publishPrefillFFNMix8(a.prefix.ffnMix, a.prefix.mixBank, rows, scratch.q8, grid);
        for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
        {
            cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                cuda_detail::HCReadSchedule::DecodeIngress>(a.prefix.ffnRead, static_cast<int>(row), scratch.ffnRead);
            __syncthreads();
        }
        grid.sync();
        {
            constexpr unsigned kR = 4u, kE = 8u;
            const unsigned experts = static_cast<unsigned>(a.prefix.routes.selection.experts);
            const unsigned hidden = static_cast<unsigned>(a.prefix.ffnRead.hidden);
            const unsigned routerCols = tiles::residentBK64Tiles(experts, kE);
            const unsigned routerWork = tiles::residentBK64Tiles(rows, kR) * routerCols;
            for (unsigned task = blockIdx.x; task < routerWork; task += gridDim.x)
            {
                const unsigned row = (task / routerCols) * kR;
                const unsigned exp = (task % routerCols) * kE;
                prefill_router::publish<kR, kE>(
                    a.prefix.ffnRead.output + static_cast<std::size_t>(row) * hidden,
                    a.prefix.routerGate + static_cast<std::size_t>(exp) * hidden,
                    a.prefix.routes.logits + static_cast<std::size_t>(row) * experts + exp,
                    hidden, experts, min(rows - row, kR), min(experts - exp, kE),
                    scratch.router4);
            }
            grid.sync();
        }
        publishScoredPostAttentionRoutes(a.prefix.routes, rows, scratch.routing, grid);

        // 3) Fast owner count + 1-CTA parallel LPT 3-bucket scan (live>8 first, 2..8 second, 1 last) fused with hidden K32 pack + scatter.
        expert::owner_body::resetResidentOwnerCountsLanes(a.ownership, rows);
        grid.sync();
        expert::owner_body::countResidentOwnerRoutesLanes<true>(a.ownership, rows);
        grid.sync();
        {
            const auto &owner = a.ownership;
            const int slots = static_cast<int>(rows * static_cast<unsigned>(owner.topK));
            if (blockIdx.x == 0u)
            {
                if (threadIdx.x == 0u)
                {
                    auto *const dynJob = reinterpret_cast<unsigned *>(a.commit.routed);
                    dynJob[0] = 0u;
                    dynJob[1] = 0u;
                }
                int offsetRunning = 0;
#pragma unroll 1
                for (int base = 0; base < owner.experts; base += static_cast<int>(cuda_detail::kThreads))
                {
                    const int e = base + static_cast<int>(threadIdx.x);
                    const int c = e < owner.experts ? owner.counts[e] : 0;
                    if (c < 0) __trap();
                    const auto offScanned = llaminar2::device_integer_scan::exclusive(c, scratch.grouping);
                    if (e < owner.experts) owner.runtime->expert_offsets[e] = offsetRunning + offScanned.exclusive;
                    offsetRunning += offScanned.total;
                }
                if (offsetRunning > slots) __trap();
                std::uint32_t totHi = 0u, totMid = 0u, totOne = 0u;
                std::uint32_t runHi = 0u, runMid = 0u, runOne = 0u;
#pragma unroll 1
                for (int phase = 0; phase < 2; ++phase)
                {
#pragma unroll 1
                    for (int base = 0; base < owner.experts; base += static_cast<int>(cuda_detail::kThreads))
                    {
                        const int e = base + static_cast<int>(threadIdx.x);
                        const int c = e < owner.experts ? owner.counts[e] : 0;
                        const int rem = c & 15;
                        const int nHi = (c >> 4) + (rem > 8 ? 1 : 0);
                        const int nMid = (rem >= 2 && rem <= 8) ? 1 : 0;
                        const int nOne = (rem == 1) ? 1 : 0;
                        if (nHi > 0xffff || (nHi == 0xffff && (nMid || nOne))) __trap();
                        const auto scHi = llaminar2::device_integer_scan::exclusive(nHi, scratch.grouping);
                        const auto scRest = llaminar2::device_integer_scan::exclusive(
                            nMid | (nOne << 16), scratch.grouping);
                        const std::uint32_t tHi = static_cast<std::uint32_t>(scHi.total);
                        const std::uint32_t tMid = static_cast<std::uint32_t>(scRest.total & 0xffff);
                        const std::uint32_t tOne = static_cast<std::uint32_t>((scRest.total >> 16) & 0xffff);
                        if (phase == 0)
                        {
                            totHi += tHi;
                            totMid += tMid;
                            totOne += tOne;
                        }
                        else
                        {
                            if (e < owner.experts && c > 0)
                            {
                                const std::uint32_t exHi = static_cast<std::uint32_t>(scHi.exclusive);
                                const std::uint32_t exMid = static_cast<std::uint32_t>(scRest.exclusive & 0xffff);
                                const std::uint32_t exOne = static_cast<std::uint32_t>((scRest.exclusive >> 16) & 0xffff);
                                for (int p = 0; p < nHi; ++p)
                                    a.routed.packed.live.tiles[runHi + exHi + static_cast<std::uint32_t>(p)] =
                                        (static_cast<std::uint32_t>(e) << 16u) | static_cast<std::uint32_t>(p);
                                if (nMid)
                                    a.routed.packed.live.tiles[runMid + exMid] =
                                        (static_cast<std::uint32_t>(e) << 16u) | static_cast<std::uint32_t>(nHi);
                                if (nOne)
                                    a.routed.packed.live.tiles[runOne + exOne] =
                                        (static_cast<std::uint32_t>(e) << 16u) | static_cast<std::uint32_t>(nHi);
                            }
                            runHi += tHi;
                            runMid += tMid;
                            runOne += tOne;
                        }
                    }
                    if (phase == 0)
                    {
                        const std::uint32_t totalPasses = totHi + totMid + totOne;
                        if (totalPasses > a.routed.packed.live.capacity) __trap();
                        if (threadIdx.x == 0u) *a.routed.packed.live.extent = totalPasses;
                        runHi = 0u;
                        runMid = totHi;
                        runOne = totHi + totMid;
                    }
                }
            }
            packResidentExpertHidden(a.prefix.ffnRead.output, a.hiddenCodes, a.hiddenScales, rows,
                static_cast<unsigned>(a.prefix.ffnRead.hidden), a.scatter.originalToGrouped,
                static_cast<unsigned>(a.scatter.topK), true);
            grid.sync();
            for (unsigned e = blockIdx.x; e < static_cast<unsigned>(owner.experts); e += gridDim.x)
            {
                if (!owner.counts[e]) continue;
                if (threadIdx.x == 0u)
                    expert::owner_body::publishResidentOwnerDescriptors(owner, e);
                expert::scatterStableExpertRoutePlanes<cuda_detail::kThreads, false, 1>(
                    expert::RuntimeExpertRoutePlanes<DeviceMoELayerRuntime>{owner.runtime},
                    owner.originalToGrouped, slots, slots, static_cast<int>(e), owner.offsets[e],
                    scratch.grouping, [](int, int) { __trap(); });
                __syncthreads();
            }
            grid.sync();
        }

        // Pre-expand 16 KB uint2 IQ1_S ternary LUT ONCE per CTA (stays live across both rGU and rDN!).
        for (unsigned i = threadIdx.x; i < 2048u; i += cuda_detail::kThreads)
        {
            const std::uint32_t t = compact_moe_iq1_grid.words[i];
            scratch.mma.iq1Lut8[i] = make_uint2(expandIQ1STernary4(t), expandIQ1STernary4(t >> 8u));
        }
        __syncthreads();

        // 4) Dynamic work-stealing LPT routed Gate/Up (IQ1_S, straight-line -> 0 spills across grid.sync()!).
        {
            if (threadIdx.x == 0u)
            {
                const unsigned stripes = (static_cast<unsigned>(args.compute.routed.packed.gateUp.columns) + kPrefillIQ1GateStripe - 1u) / kPrefillIQ1GateStripe;
                scratch.mma.jobStripes = stripes;
                scratch.mma.jobTotalJobs = (*args.compute.routed.packed.live.extent) * stripes;
                scratch.mma.jobDynPtr = &reinterpret_cast<unsigned *>(args.compute.commit.routed)[0];
            }
            __syncthreads();
#pragma unroll 1
            for (;;)
            {
                if (threadIdx.x == 0u) scratch.mma.dynJob = atomicAdd(scratch.mma.jobDynPtr, 1u);
                __syncthreads();
                const unsigned job = scratch.mma.dynJob;
                if (job >= scratch.mma.jobTotalJobs) break;
                const unsigned stripes = scratch.mma.jobStripes;
                const unsigned passIdx = job / stripes;
                const unsigned ctaCol0 = (job % stripes) * kPrefillIQ1GateStripe;
                const std::uint32_t entry = args.compute.routed.packed.live.tiles[passIdx];
                const int exp = static_cast<int>(entry >> 16u);
                const unsigned localPass = entry & 0xffffu;
                const unsigned g0 = static_cast<unsigned>(args.compute.ownership.offsets[exp]) + localPass * 16u;
                const unsigned rem = static_cast<unsigned>(args.compute.ownership.counts[exp]) - localPass * 16u;
                const unsigned live = rem < 16u ? rem : 16u;
                if (threadIdx.x < live)
                    scratch.mma.srcRows[threadIdx.x] = static_cast<unsigned>(args.compute.ownership.slots[g0 + threadIdx.x]) /
                        static_cast<unsigned>(args.compute.ownership.topK);
                __syncthreads();
                runIQ1SWarpSplitCp4<false>(
                    args.compute.routed.packed.gateUp.gate[exp], args.compute.routed.packed.gateUp.up[exp],
                    args.compute.routed.packed.gateUp.hiddenCodes, args.compute.routed.packed.gateUp.hiddenScales,
                    static_cast<unsigned>(args.compute.routed.packed.gateUp.reduction),
                    static_cast<unsigned>(args.compute.routed.packed.gateUp.columns), ctaCol0,
                    args.compute.routed.packed.gateUp.operandLimit, g0, live,
                    args.compute.routed.packed.gateUp.swigluCodes, args.compute.routed.packed.gateUp.swigluScales,
                    nullptr, nullptr, scratch.mma);
            }
            grid.sync();
        }

        // 5) Dynamic work-stealing LPT routed Down (IQ1_S or Q2_K, 256 cols/CTA).
        if constexpr (DownCB == nqf::IQ1_S.codebook_id)
        {
            if (threadIdx.x == 0u)
            {
                const unsigned stripes = (static_cast<unsigned>(args.compute.routed.packed.down.columns) + kPrefillIQ1DownStripe - 1u) / kPrefillIQ1DownStripe;
                scratch.mma.jobStripes = stripes;
                scratch.mma.jobTotalJobs = (*args.compute.routed.packed.live.extent) * stripes;
                scratch.mma.jobDynPtr = &reinterpret_cast<unsigned *>(args.compute.commit.routed)[1];
            }
            __syncthreads();
#pragma unroll 1
            for (;;)
            {
                if (threadIdx.x == 0u) scratch.mma.dynJob = atomicAdd(scratch.mma.jobDynPtr, 1u);
                __syncthreads();
                const unsigned job = scratch.mma.dynJob;
                if (job >= scratch.mma.jobTotalJobs) break;
                const unsigned stripes = scratch.mma.jobStripes;
                const unsigned passIdx = job / stripes;
                const unsigned ctaCol0 = (job % stripes) * kPrefillIQ1DownStripe;
                const std::uint32_t entry = args.compute.routed.packed.live.tiles[passIdx];
                const int exp = static_cast<int>(entry >> 16u);
                const unsigned localPass = entry & 0xffffu;
                const unsigned g0 = static_cast<unsigned>(args.compute.ownership.offsets[exp]) + localPass * 16u;
                const unsigned rem = static_cast<unsigned>(args.compute.ownership.counts[exp]) - localPass * 16u;
                const unsigned live = rem < 16u ? rem : 16u;
                if (threadIdx.x < live)
                    scratch.mma.srcRows[threadIdx.x] = g0 + threadIdx.x;
                __syncthreads();
                runIQ1SWarpSplitCp4<true>(
                    args.compute.routed.packed.down.down[exp], args.compute.routed.packed.down.down[exp],
                    args.compute.routed.packed.down.swigluCodes, args.compute.routed.packed.down.swigluScales,
                    static_cast<unsigned>(args.compute.routed.packed.down.reduction),
                    static_cast<unsigned>(args.compute.routed.packed.down.columns), ctaCol0,
                    0.0f, g0, live, nullptr, nullptr,
                    args.compute.routed.packed.down.weights, args.compute.routed.packed.down.output, scratch.mma);
            }
            grid.sync();
        }
        else
        {
            if (threadIdx.x == 0u)
            {
                const unsigned stripes = (static_cast<unsigned>(args.compute.routed.packed.down.columns) + kPrefillIQ1DownStripe - 1u) / kPrefillIQ1DownStripe;
                scratch.q2k.jobStripes = stripes;
                scratch.q2k.jobTotalJobs = (*args.compute.routed.packed.live.extent) * stripes;
                scratch.q2k.jobDynPtr = &reinterpret_cast<unsigned *>(args.compute.commit.routed)[1];
            }
            __syncthreads();
#pragma unroll 1
            for (;;)
            {
                if (threadIdx.x == 0u) scratch.q2k.dynJob = atomicAdd(scratch.q2k.jobDynPtr, 1u);
                __syncthreads();
                const unsigned job = scratch.q2k.dynJob;
                if (job >= scratch.q2k.jobTotalJobs) break;
                const unsigned stripes = scratch.q2k.jobStripes;
                const unsigned passIdx = job / stripes;
                const unsigned ctaCol0 = (job % stripes) * kPrefillIQ1DownStripe;
                const std::uint32_t entry = args.compute.routed.packed.live.tiles[passIdx];
                const int exp = static_cast<int>(entry >> 16u);
                const unsigned localPass = entry & 0xffffu;
                const unsigned g0 = static_cast<unsigned>(args.compute.ownership.offsets[exp]) + localPass * 16u;
                const unsigned rem = static_cast<unsigned>(args.compute.ownership.counts[exp]) - localPass * 16u;
                const unsigned live = rem < 16u ? rem : 16u;
                if (threadIdx.x < live)
                    scratch.q2k.srcRows[threadIdx.x] = g0 + threadIdx.x;
                __syncthreads();
                runQ2K256ColDownCp4(args.compute.routed.packed.down.down[exp],
                    args.compute.routed.packed.down.swigluCodes, args.compute.routed.packed.down.swigluScales,
                    static_cast<unsigned>(args.compute.routed.packed.down.reduction),
                    static_cast<unsigned>(args.compute.routed.packed.down.columns), ctaCol0,
                    g0, live, args.compute.routed.packed.down.weights, args.compute.routed.packed.down.output, scratch.q2k);
            }
            grid.sync();
        }

        // 6) Dense Shared Q8_0 Gate/Up (CTA-staged 16x256 Tensor-Core) + SwiGLU K32 + Shared Q8_0 Down.
        const unsigned tailRows = static_cast<unsigned>(args.rows.activeRows());
        if (a.commit.shared)
        {
            publishPrefillQ8Mma<true>(a.shared.gateUp, a.shared.bank, tailRows, scratch, grid);
            {
                auto *const gate = a.shared.gateUp.projections[0].output;
                auto *const up = a.shared.gateUp.projections[1].output;
                const unsigned warpFirst = blockIdx.x * cuda_detail::kWarps + (threadIdx.x >> 5u);
                const unsigned warpStride = gridDim.x * cuda_detail::kWarps;
                const unsigned lane = threadIdx.x & 31u;
                const std::size_t cells = static_cast<std::size_t>(tailRows) * a.shared.down.reduction;
                for (std::size_t k = warpFirst; k < cells / 32u; k += warpStride)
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
                    wave::dense::quantizeDenseK32Warp(sw, a.shared.bank.codes + i - lane, a.shared.bank.scales + k, lane);
                }
                grid.sync();
            }
            publishPrefillQ8Mma<false>(a.shared.down, a.shared.bank, tailRows, scratch, grid);
        }

        // 7) Canonical compact prefill FFN fold & terminal HC write (with optional DSpark HC tape capture).
        commitServingLocalFFN(a.commit, a.scatter.originalToGrouped, a.scatter.compactOutput, tailRows, grid, a.dsparkTape);
    }

#if CUDART_VERSION >= 13000
    __global__ void selectCountedPrefillPostFast(cudaGraphDeviceNode_t handle,
        const __grid_constant__ NativePrefillPostArguments a, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        const auto blocks = rows ? countedPrefillPostFastBlocks(a, rows, resident) : 0u;
        if (threadIdx.x == 0u)
        {
            if (blocks && cudaGraphKernelNodeSetGridDim(handle, dim3(blocks)) != cudaSuccess) __trap();
            if (cudaGraphKernelNodeSetEnabled(handle, blocks != 0u) != cudaSuccess) __trap();
        }
    }
#endif
} // namespace

    __host__ __device__ unsigned countedPrefillPostFastBlocks(
        const NativePrefillPostArguments &args, unsigned rows, unsigned resident)
    {
        const auto &a = args.compute;
        const auto &lo = a.prefix.attention.projection.lowRank;
        const unsigned loWork = (static_cast<unsigned>(lo.groups) * static_cast<unsigned>(lo.rank) / (cuda_detail::kWarps * 4u)) *
            ((rows + 7u) / 8u);
        const unsigned woBWork = prefill_q8::q8CtaWork<true>(a.prefix.attention.projection.output, rows);
        const unsigned mixWork = prefill_q8::q8CtaWork<true>(a.prefix.ffnMix, rows);
        const unsigned routerWork =
            tiles::residentBK64Tiles(rows, 4u) * tiles::residentBK64Tiles(static_cast<unsigned>(a.prefix.routes.selection.experts), 8u);
        const std::size_t liveSlots = static_cast<std::size_t>(rows) * static_cast<unsigned>(a.ownership.topK);
        const unsigned gateStripes = (static_cast<unsigned>(a.routed.packed.gateUp.columns) + kPrefillIQ1GateStripe - 1u) / kPrefillIQ1GateStripe;
        const unsigned downStripes = (static_cast<unsigned>(a.routed.packed.down.columns) + kPrefillIQ1DownStripe - 1u) / kPrefillIQ1DownStripe;
        const std::size_t routedWork = liveSlots * (gateStripes > downStripes ? gateStripes : downStripes);
        std::size_t useful = loWork > woBWork ? loWork : woBWork;
        if (mixWork > useful) useful = mixWork;
        if (routerWork > useful) useful = routerWork;
        if (routedWork > useful) useful = routedWork;
        if (a.commit.shared)
        {
            const unsigned sGU = prefill_q8::q8CtaWork<true>(a.shared.gateUp, rows);
            const unsigned sDn = prefill_q8::q8CtaWork<true>(a.shared.down, rows);
            if (sGU > useful) useful = sGU;
            if (sDn > useful) useful = sDn;
        }
        return useful < resident ? static_cast<unsigned>(useful) : resident;
    }

    std::optional<CountedPrefillPostFastSelection> trySelectCountedPrefillPostFastEntry(
        const NativePrefillPostAttention &a,
        std::optional<std::pair<std::uint8_t, std::uint8_t>> uniformRoutedCodebooks)
    {
#if CUDART_VERSION >= 13000
        if (!uniformRoutedCodebooks) return std::nullopt;
        const auto [gu, dn] = *uniformRoutedCodebooks;
        if (gu != nqf::IQ1_S.codebook_id ||
            (dn != nqf::IQ1_S.codebook_id && dn != nqf::Q2_K.codebook_id))
            return std::nullopt;
        if (a.prefix.producer != AttentionHCProducer::LocalProjection ||
            a.prefix.hcTrunk != PrefillHCTrunk::FP32 ||
            a.ownership.ownership != expert::ResidentWholeExpertOwnership::FullyReplicated ||
            a.ownership.format != DeviceMoEWeightFormat::NativeQuantised ||
            a.ownership.experts <= 0 || a.ownership.experts > 1024 ||
            a.ownership.topK <= 0 || a.ownership.topK > 16 ||
            !a.routed.packed.down.weights)
            return std::nullopt;
        const auto &lo = a.prefix.attention.projection.lowRank;
        const auto &gate = a.routed.packed.gateUp;
        const auto &down = a.routed.packed.down;
        const auto maxSlots = static_cast<std::size_t>(a.routed.packed.groups.slots);
        const auto maxPassesNeeded = std::min(maxSlots,
            static_cast<std::size_t>(a.ownership.experts) + (maxSlots + 15u) / 16u);
        const bool ok =
            lo.format == WeightFormat::Q8_0 && lo.groupWidth > 0 && (lo.groupWidth % 256) == 0 &&
            lo.rank > 0 && (lo.rank % static_cast<int>(cuda_detail::kWarps * 4u)) == 0 &&
            (reinterpret_cast<std::uintptr_t>(lo.weight) % 16u) == 0u &&
            (reinterpret_cast<std::uintptr_t>(lo.input) % 16u) == 0u &&
            verifier_rows::admitsQ8Only(a.prefix.attention.projection.output) &&
            admitsCompactFFNMix(a.prefix.ffnMix) &&
            (verifier_rows::isQ8NarrowHighK(a.prefix.ffnMix.projections[0]) ||
             verifier_rows::isFloatNarrowHighK(a.prefix.ffnMix.projections[0], a.prefix.ffnMix.reduction)) &&
            (!a.commit.shared || (verifier_rows::admitsQ8Only(a.shared.gateUp) &&
                                  verifier_rows::admitsQ8Only(a.shared.down) &&
                                  a.shared.down.packs)) &&
            gate.parts == CUDAMoEBatchInvariantPolicy::gate_up_k_partitions &&
            down.parts == CUDAMoEBatchInvariantPolicy::down_k_partitions &&
            gate.columns > 0 && (gate.columns % static_cast<int>(kServingGateStripe)) == 0 &&
            down.columns > 0 && (down.columns % static_cast<int>(kServingDownStripe)) == 0 &&
            gate.reduction > 0 && (gate.reduction % 32) == 0 && (gate.reduction / 32) <= 128 &&
            down.reduction > 0 && (down.reduction % 32) == 0 && (down.reduction / 32) <= 128 &&
            a.commit.routed != nullptr && a.commit.trunk.hidden >= 32 &&
            a.commit.routed != a.prefix.ffnRead.output &&
            a.commit.routed != a.scatter.compactOutput &&
            a.commit.routed != a.commit.shared &&
            static_cast<const void *>(a.commit.routed) != static_cast<const void *>(a.routed.packed.live.tiles) &&
            static_cast<const void *>(a.commit.routed) != static_cast<const void *>(a.hiddenCodes) &&
            static_cast<const void *>(a.commit.routed) != static_cast<const void *>(a.routed.packed.gateUp.swigluCodes) &&
            a.routed.packed.live.capacity >= maxPassesNeeded;
        if (!ok) return std::nullopt;
        const void *entry = (dn == nqf::IQ1_S.codebook_id)
            ? reinterpret_cast<const void *>(countedPrefillPostFastKernel<nqf::IQ1_S.codebook_id>)
            : reinterpret_cast<const void *>(countedPrefillPostFastKernel<nqf::Q2_K.codebook_id>);
        return CountedPrefillPostFastSelection{entry, reinterpret_cast<const void *>(selectCountedPrefillPostFast)};
#else
        (void)a; (void)uniformRoutedCodebooks;
        return std::nullopt;
#endif
    }
} // namespace llaminar2::deepseek4::cuda::post_attention
