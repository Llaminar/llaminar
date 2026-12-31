/**
 * @file CUDADeepSeekV4PrefillIngress.inc
 * @brief Participant-local cooperative DeepSeek-V4 prefill ingress, with no child kernel submissions.
 *
 * Each wave uses one original FP32 activation prefix: trunk mixer, normalized
 * projection group, then query bottleneck group. Wave joins order workspace
 * reuse. Head transforms retain original reduction trees. Compact interval
 * readers and carry replacement are separate ordered waves in this grid;
 * attention observes only the original completed bank frontiers.
 */
#include "CUDADeepSeekV4PrefillIngress.h"
#include "CUDADeepSeekV4PrefillIngressDevice.cuh"
#include "CUDADeepSeekV4PrefillIngressImage.h"
#include "CUDADeepSeekV4VerifierRowTile.cuh"
#include "CUDADeepSeekV4PrefillQ8Mma32.cuh"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressPlan.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"
#include "kernels/common/NativeCooperativeKernel.cuh"

#include <cooperative_groups.h>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4::cuda
{
namespace
{
    using namespace ingress;
    using Native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;


    /** @brief Finish the original shared Q/KV wave after the caller's completed HC mixer. */
    __device__ __forceinline__ void publishIngressAfterMix(const PrefillIngressArgs &a, unsigned rows,
        PrefillIngressScratch &scratch, cooperative_groups::grid_group grid, wave::ResidentRowVectorSlots vectors = {})
    {
        hc_warp::publishRows(a.read, rows, scratch.hcWarp);
        grid.sync();
        wave::publishResidentProjectionWave(a.normalized, a.bank, rows, scratch.projection, grid, vectors);
        finishIngressBottleneckAndRaw(a, rows, scratch.head);
        grid.sync();
        wave::publishResidentProjectionWave(a.query, a.bank, rows, scratch.projection, grid);
        finishIngressQueryHeads(a, rows, scratch.head);
    }

    /** @return Peak CTA work of actual fixed draft rows, bounded by native occupancy. */
    __device__ __host__ unsigned draftIngressGrid(const PrefillIngressArgs &a, const GroupedProjectionArgs &mix, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(mix.extent.rows);
        const auto tiles = cuda_detail::mixerWarpBlocks(mix, rows);
        const auto projections = prefillIngressGrid(a, rows, resident);
        const auto peak = tiles > projections ? tiles : projections;
        return peak < resident ? peak : resident;
    }

    /** @brief Slim 4.6 KB CTA scratch for high-occupancy (2 CTAs/SM, 0 spills) Q8_0 DSpark draft ingress. */
    union DraftIngressQ8Scratch
    {
        cuda_detail::HCReadScratch hcRead;
        cuda_detail::HeadNormRopeTileScratch head;
        verifier_rows::Q8PartialScratch q8;
    };
    static_assert(alignof(DraftIngressQ8Scratch) <= 16);

    /** @brief Exact 0-ULP 4-row weight-reusing warp mixer (identical 32-lane k=lane+32*i fmaf chain as publishMixerWarps). */
    __device__ __forceinline__ void publishDraftMixerWarps4(const GroupedProjectionArgs &a, unsigned rows)
    {
        const unsigned rank = static_cast<unsigned>(a.rank);
        const unsigned width = static_cast<unsigned>(a.groupWidth);
        const unsigned lane = threadIdx.x & 31u;
        const unsigned passes = (rows + 3u) / 4u;
        const unsigned total = rank * passes;
        const unsigned mine = blockIdx.x * cuda_detail::kWarps + (threadIdx.x >> 5u);
        const unsigned stride = gridDim.x * cuda_detail::kWarps;
        if (a.format != WeightFormat::FP32)
        {
            cuda_detail::publishMixerWarps(a, rows);
            return;
        }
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
            constexpr unsigned kAhead = 8u;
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

    /** @brief Compact Tensor-Core Q8_0 wave (no narrow/scalar bloat -> L1I-fit, 0 spills, 100% 0-ULP for rows >= 1). */
    template<class Wave>
    __device__ __forceinline__ void publishDraftIngressQ8Mma(const Wave &w, wave::ResidentDenseK32Bank bank,
        unsigned rows, verifier_rows::Q8PartialScratch &scratch, cooperative_groups::grid_group grid)
    {
        if (w.packs) wave::publishResidentDenseK32(w.input, w.reduction, rows, bank, grid);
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

    /** @return Peak CTA work for slim-SMEM Tensor-Core Q8_0 draft ingress, bounded by compiled residency. */
    __device__ __host__ unsigned draftIngressQ8Grid(const PrefillIngressArgs &a, const GroupedProjectionArgs &mix, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(mix.extent.rows);
        const auto queries = static_cast<unsigned>(a.queryFinish.heads) * rows;
        const auto indexHeads = static_cast<unsigned>(a.indexFinish.heads) * rows;
        const auto headCTAs = queries + indexHeads;
        auto peak = headCTAs > 2u * rows ? headCTAs : 2u * rows;
        const auto tiles = cuda_detail::mixerWarpBlocks(mix, rows);
        if (tiles > peak) peak = tiles;
        const auto norm = verifier_rows::q8OrFloatWork(a.normalized, rows);
        const auto query = verifier_rows::q8OrFloatWork(a.query, rows);
        if (norm > peak) peak = norm;
        if (query > peak) peak = query;
        return peak < resident ? peak : resident;
    }

    /** @brief Slim-SMEM (4.6 KB, 2 CTAs/SM) Tensor-Core Q8_0 fixed draft ingress (100% 0-ULP bit-exact). */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    __global__ __launch_bounds__(cuda_detail::kThreads, 2) void draftAttentionIngressQ8Kernel(
#else
    __global__ __launch_bounds__(cuda_detail::kThreads) void draftAttentionIngressQ8Kernel(
#endif
        const __grid_constant__ PrefillIngressArgs a, const __grid_constant__ GroupedProjectionArgs mix, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(mix.extent.rows);
        if (gridDim.x != draftIngressQ8Grid(a, mix, resident)) cuda_detail::invalidDeviceState();
        __shared__ DraftIngressQ8Scratch scratch;
        const auto grid = cooperative_groups::this_grid();
        publishDraftMixerWarps4(mix, rows);
        grid.sync();
        for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
        {
            cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                cuda_detail::HCReadSchedule::DecodeIngress>(a.read, static_cast<int>(row), scratch.hcRead);
            __syncthreads();
        }
        grid.sync();
        publishDraftIngressQ8Mma(a.normalized, a.bank, rows, scratch.q8, grid);
        if (!finishBottleneckAndRawRows(a.bottleneck, a.rawFinish, rows))
            finishIngressBottleneckAndRaw(a, rows, scratch.head);
        grid.sync();
        publishDraftIngressQ8Mma(a.query, a.bank, rows, scratch.q8, grid);
        if (a.queryFinish.headDim == 512 && a.queryFinish.rope.ropeDim == 64 && a.queryFinish.normalize &&
            a.queryFinish.quant == ActivationQuant::None && !a.queryFinish.gain && a.indexFinish.heads == 0)
        {
            const unsigned primary = rows * static_cast<unsigned>(a.queryFinish.heads);
            const unsigned first = blockIdx.x * counted_query::kWarpsPerCTA + (threadIdx.x >> 5u);
            for (unsigned task = first; task < primary; task += gridDim.x * counted_query::kWarpsPerCTA)
                counted_query::publishHead512Rotary64(a.queryFinish, task);
        }
        else
        {
            finishIngressQueryHeads(a, rows, scratch.head);
        }
    }

    /** @brief Compute the exact original fixed mixer and Q/KV projections in one cooperative grid. */
    __global__ __launch_bounds__(cuda_detail::kThreads) void draftAttentionIngressKernel(
        const __grid_constant__ PrefillIngressArgs a, const __grid_constant__ GroupedProjectionArgs mix, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(mix.extent.rows);
        if (gridDim.x != draftIngressGrid(a, mix, resident)) cuda_detail::invalidDeviceState();
        __shared__ PrefillIngressScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        cuda_detail::publishMixerWarps(mix, rows);
        grid.sync(); // Mix columns can be produced by CTAs other than the HC reader.
        publishIngressAfterMix(a, rows, scratch, grid);
    }

    /** @brief Slim 12.8 KB SMEM CTA scratch for high-occupancy (2 CTAs/SM, 0 spills) CTA-staged Tensor-Core Q8_0 prefill ingress. */
    union PrefillIngressQ8Scratch
    {
        cuda_detail::HCReadScratch hcRead;
        cuda_detail::HeadNormRopeTileScratch head;
        prefill_q8::Q8MmaCtaScratch<16u, 32u> q8;
        cuda_detail::CompressorIntervalScratch interval;
    };
    static_assert(alignof(PrefillIngressQ8Scratch) <= 16);

    /** @brief Zero-bank-conflict CTA-staged Tensor-Core Q8_0 wave (small-M 16x8 for rows<=32, 16x256 for N>=4096, 16x128 otherwise; 0 spills, 100% 0-ULP). */
    template<class Wave>
    __device__ __forceinline__ void publishPrefillIngressQ8Mma32(const Wave &w, wave::ResidentDenseK32Bank bank,
        unsigned rows, prefill_q8::Q8MmaCtaScratch<16u, 32u> &scratch, cooperative_groups::grid_group grid)
    {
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
                        left < 16u ? left : 16u, col0, scratch.q8Small);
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
        unsigned ctaBase = 0u;
#pragma unroll 1
        for (unsigned i = 0u; i < w.count; ++i)
        {
            const auto &p = w.projections[i];
            if (p.columns >= 4096u && (!p.packed.orderedReducer || p.packed.serial.count <= 1))
            {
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
                    prefill_q8::publishQ8CtaMma<16u, 32u, false>(p.packed, bank.codes, bank.scales, firstRow,
                        left < 16u ? left : 16u, ctaCol0, scratch.mmaMax);
                }
                ctaBase += tasks;
            }
            else
            {
                const unsigned colBlocks = (p.columns + 127u) / 128u;
                const unsigned tasks = colBlocks * passes16;
                const unsigned lead = ctaBase % gridDim.x;
                const unsigned first = blockIdx.x >= lead ? blockIdx.x - lead : blockIdx.x + gridDim.x - lead;
#pragma unroll 1
                for (unsigned task = first; task < tasks; task += gridDim.x)
                {
                    const unsigned ctaCol0 = (task / passes16) * 128u;
                    const unsigned firstRow = (task % passes16) * 16u;
                    const unsigned left = rows - firstRow;
                    prefill_q8::publishQ8CtaMma<16u, 16u>(p.packed, bank.codes, bank.scales, firstRow,
                        left < 16u ? left : 16u, ctaCol0, scratch.mma16x128);
                }
                ctaBase += tasks;
            }
        }
        grid.sync();
    }

    /** @return Peak CTA work for slim-SMEM CTA-staged Tensor-Core Q8_0 counted prefill ingress, bounded by compiled residency. */
    __device__ __host__ unsigned prefillIngressQ8Grid(const PrefillIngressArgs &a, unsigned rows, unsigned resident)
    {
        const auto queries = static_cast<unsigned>(a.queryFinish.heads) * rows;
        const auto indexHeads = static_cast<unsigned>(a.indexFinish.heads) * rows;
        const auto queryCTAs = (queries + counted_query::kWarpsPerCTA - 1u) / counted_query::kWarpsPerCTA;
        const auto indexCTAs = counted_index_query::tiles(indexHeads);
        const auto headCTAs = a.queryOwner == QueryFinishOwner::CountedWarp
            ? (queryCTAs > indexCTAs ? queryCTAs : indexCTAs)
            : queries + indexHeads;
        auto peak = headCTAs > 2u * rows ? headCTAs : 2u * rows;
        const auto mix = prefill_q8::q8CtaWork<true>(a.mix, rows);
        const auto norm = prefill_q8::q8CtaWork<true>(a.normalized, rows);
        const auto query = prefill_q8::q8CtaWork<true>(a.query, rows);
        if (mix > peak) peak = mix;
        if (norm > peak) peak = norm;
        if (query > peak) peak = query;
        return peak < resident ? peak : resident;
    }

    /** @brief Slim-SMEM (2 CTAs/SM = 264 CTAs on H100) 32-row Tensor-Core Q8_0 counted prefill ingress (100% 0-ULP bit-exact). */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    __global__ __launch_bounds__(cuda_detail::kThreads, 2) void prefillAttentionIngressQ8Kernel(
#else
    __global__ __launch_bounds__(cuda_detail::kThreads) void prefillAttentionIngressQ8Kernel(
#endif
        const __grid_constant__ PrefillIngressArgs a, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        if (!rows || gridDim.x != prefillIngressQ8Grid(a, rows, resident)) cuda_detail::invalidDeviceState();
        __shared__ PrefillIngressQ8Scratch scratch;
        const auto grid = cooperative_groups::this_grid();
        publishPriorFFN(a, rows, grid);
        {
            const auto &p = a.mix.projections[0];
            const unsigned passes = (rows + prefill_q8::kNarrow8Rows - 1u) / prefill_q8::kNarrow8Rows;
            if (p.kind == wave::ResidentProjectionEncoding::Packed)
            {
                if (verifier_rows::isQ8NarrowHighK(p))
                {
                    if (a.mix.packs) wave::publishResidentDenseK32(a.mix.input, a.mix.reduction, rows, a.bank, grid);
                    const unsigned tasks = p.columns * passes;
#pragma unroll 1
                    for (unsigned task = blockIdx.x; task < tasks; task += gridDim.x)
                    {
                        const unsigned col = task / passes;
                        const unsigned firstRow = (task % passes) * prefill_q8::kNarrow8Rows;
                        const unsigned left = rows - firstRow;
                        prefill_q8::publishQ8NarrowHighK8(p.packed, a.bank.codes, a.bank.scales, firstRow,
                            left < prefill_q8::kNarrow8Rows ? left : prefill_q8::kNarrow8Rows, col, scratch.q8);
                    }
                    grid.sync();
                }
                else
                {
                    publishPrefillIngressQ8Mma32(a.mix, a.bank, rows, scratch.q8, grid);
                }
            }
            else if (p.columns >= 4u && (p.columns & 3u) == 0u)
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
                    const float *const x = a.mix.input + static_cast<std::size_t>(firstRow) * a.mix.reduction;
                    float *const out = p.output + static_cast<std::size_t>(firstRow) * p.columns + c0;
                    if (p.kind == wave::ResidentProjectionEncoding::BF16)
                        prefill_q8::publishFloatNarrowHighK4x4<wave::ResidentProjectionEncoding::BF16>(x,
                            static_cast<const std::uint16_t *>(p.floating) + static_cast<std::size_t>(c0) * a.mix.reduction,
                            a.mix.reduction, live, out, p.columns, scratch.q8);
                    else
                        prefill_q8::publishFloatNarrowHighK4x4<wave::ResidentProjectionEncoding::F32>(x,
                            static_cast<const float *>(p.floating) + static_cast<std::size_t>(c0) * a.mix.reduction,
                            a.mix.reduction, live, out, p.columns, scratch.q8);
                }
                grid.sync();
            }
            else
            {
                const unsigned tasks = p.columns * passes;
#pragma unroll 1
                for (unsigned task = blockIdx.x; task < tasks; task += gridDim.x)
                {
                    const unsigned col = task / passes;
                    const unsigned firstRow = (task % passes) * prefill_q8::kNarrow8Rows;
                    const unsigned left = rows - firstRow;
                    const unsigned live = left < prefill_q8::kNarrow8Rows ? left : prefill_q8::kNarrow8Rows;
                    const float *const x = a.mix.input + static_cast<std::size_t>(firstRow) * a.mix.reduction;
                    float *const out = p.output + static_cast<std::size_t>(firstRow) * p.columns + col;
                    if (p.kind == wave::ResidentProjectionEncoding::BF16)
                        prefill_q8::publishFloatNarrowHighK8<wave::ResidentProjectionEncoding::BF16>(x,
                            static_cast<const std::uint16_t *>(p.floating) + static_cast<std::size_t>(col) * a.mix.reduction,
                            a.mix.reduction, live, out, p.columns, scratch.q8);
                    else
                        prefill_q8::publishFloatNarrowHighK8<wave::ResidentProjectionEncoding::F32>(x,
                            static_cast<const float *>(p.floating) + static_cast<std::size_t>(col) * a.mix.reduction,
                            a.mix.reduction, live, out, p.columns, scratch.q8);
                }
                grid.sync();
            }
        }
        for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
        {
            cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                cuda_detail::HCReadSchedule::DecodeIngress>(a.read, static_cast<int>(row), scratch.hcRead);
            __syncthreads();
        }
        grid.sync();
        publishPrefillIngressQ8Mma32(a.normalized, a.bank, rows, scratch.q8, grid);
        if (!finishBottleneckAndRawRows(a.bottleneck, a.rawFinish, rows))
            finishIngressBottleneckAndRaw(a, rows, scratch.head);
        grid.sync();
        publishPrefillIngressQ8Mma32(a.query, a.bank, rows, scratch.q8, grid);
        finishIngressQueryHeads(a, rows, scratch.head);
        commitPrefillCompactState<true>(a.compressedAttention, rows, grid, &scratch.interval);
        commitPrefillCompactState<true>(a.compressedIndexer, rows, grid, &scratch.interval);
    }

#if CUDART_VERSION >= 13000
    /** @brief Bind the active extent to the slim-SMEM Tensor-Core Q8_0 prefill ingress handle without a host count. */
    __global__ void selectPrefillIngressQ8Grid(cudaGraphDeviceNode_t handle, const __grid_constant__ PrefillIngressArgs a,
        unsigned resident)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        const auto grid = rows ? prefillIngressQ8Grid(a, rows, resident) : 0u;
        if (grid && cudaGraphKernelNodeSetGridDim(handle, dim3(grid)) != cudaSuccess) __trap();
        if (cudaGraphKernelNodeSetEnabled(handle, grid != 0u) != cudaSuccess) __trap();
    }
#endif

    /** @brief Original local attention ingress math and exact compact bank publication in one native program. */
    __global__ __launch_bounds__(cuda_detail::kThreads) void prefillAttentionIngressKernel(
        const __grid_constant__ PrefillIngressArgs a, unsigned resident)
    {
        static_assert(wave::kResidentProjectionThreads == cuda_detail::kThreads);
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        if (!rows || gridDim.x != prefillIngressGrid(a, rows, resident)) cuda_detail::invalidDeviceState();
        __shared__ PrefillIngressScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        publishPriorFFN(a, rows, grid);
        wave::publishResidentProjectionWave(a.mix, a.bank, rows, scratch.projection, grid);
        publishIngressAfterMix(a, rows, scratch, grid, normalizedVectorSlots(a));
        // Compressor operands were published by earlier completed projection
        // waves. Head transforms and both compact streams are disjoint.
        commitPrefillCompactState(a.compressedAttention, rows, grid);
        commitPrefillCompactState(a.compressedIndexer, rows, grid);
    }

#if CUDART_VERSION >= 13000
    /** @brief Bind the active extent to this exact imported cooperative handle without a host count. */
    __global__ void selectPrefillIngressGrid(cudaGraphDeviceNode_t handle, const __grid_constant__ PrefillIngressArgs a,
        unsigned resident)
    {
        const auto grid = prefillIngressGrid(a, static_cast<unsigned>(a.rows.activeRows()), resident);
        if (grid && cudaGraphKernelNodeSetGridDim(handle, dim3(grid)) != cudaSuccess) __trap();
        if (cudaGraphKernelNodeSetEnabled(handle, grid != 0u) != cudaSuccess) __trap();
    }
#endif


}

PrefillIngressProgram PrefillIngressProgram::prepare(DeviceId device, const PrefillIngressBinding &inv,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    if (!inv.rows.countOwner())
        throw std::invalid_argument("DeepSeek-V4 ordinary prefill ingress requires its original chunk count");
    return seal(device, inv, workspaceGeneration, reserve, nullptr);
}

PrefillIngressProgram PrefillIngressProgram::prepareExactProjections(DeviceId device, const DecodeIngressBinding &inv,
    std::uint64_t workspaceGeneration, const std::optional<DSparkHCTape> &priorTape)
{
    if (inv.read.extent.rows <= 0 || inv.read.extent.liveRows || (priorTape && !inv.priorFFN))
        throw std::invalid_argument("DeepSeek-V4 verifier projections require a positive exact child extent");
    // Do not bind durable publication operands to a verifier executable.
    return seal(device, {.rows = DeviceRowRange::fullyActive(inv.read.extent.rows), .operators = inv,
        .priorFFN = inv.priorFFN, .priorTape = priorTape},
        workspaceGeneration, NativeCoResidencyReservation::none(), nullptr);
}

PrefillIngressProgram PrefillIngressProgram::prepareDraft(DeviceId device, const DecodeIngressBinding &inv,
    const GroupedProjectionArgs &mixer, std::uint64_t workspaceGeneration)
{
    if (inv.read.extent.liveRows || inv.compressor || inv.indexer || inv.priorFFN)
        throw std::invalid_argument("DeepSeek-V4 draft ingress requires its original fixed block without compact-state owners");
    return seal(device, {.rows = DeviceRowRange::fullyActive(inv.read.extent.rows), .operators = inv}, workspaceGeneration,
        NativeCoResidencyReservation::none(), &mixer);
}

PrefillIngressProgram PrefillIngressProgram::seal(DeviceId device, const PrefillIngressBinding &inv,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve, const GroupedProjectionArgs *draftMixer)
{
    const auto rows = static_cast<unsigned>(inv.rows.physicalRows());
    const auto &b = inv.operators;
    const auto extent = inv.rows.captureIdentity();
    const auto same = [&](RowExtent r) { return r.rows == static_cast<int>(rows) && r.liveRows == extent.count; };
    const auto head = [&](const HeadNormRopeArgs &a, const DecodeProjectionOutput &p) {
        return same(a.extent) && a.data == p.output && a.data && a.heads > 0 && a.headDim > 0 &&
            static_cast<std::int64_t>(a.heads) * a.headDim == p.columns && a.rope.ropeDim >= 0 &&
            a.rope.ropeDim <= a.headDim && a.rope.ropeDim % 2 == 0 && (!a.rope.ropeDim || a.positions) &&
            (a.headDim <= kMaxHeadDim || (!a.rope.ropeDim && a.quant == ActivationQuant::None));
    };
    if (!device.is_cuda() || !rows || (draftMixer && extent.count) ||
        (!extent.count && (inv.compressedAttention || inv.compressedIndexer || (inv.priorFFN && draftMixer))) ||
        (inv.priorTape && !inv.priorFFN) ||
        extent.first_physical_row != 0 || extent.repeats_per_row != 1 ||
        extent.count_capacity != static_cast<int>(rows) || !same(b.read.extent) || b.read.head || !b.read.trunk ||
        !b.read.output || !b.read.post || !b.read.comb || !b.read.gain || !b.read.scale || !b.read.base ||
        b.read.hc <= 0 || b.read.hc > 4 || b.read.hidden <= 0 || b.read.mixes != b.mixes.output ||
        b.mixes.columns != (2 + b.read.hc) * b.read.hc || !head(b.queryBottleneck, b.queryA) ||
        !head(b.queryFinish, b.queryB) || !head(b.rawFinish, b.rawKV) ||
        b.queryBottleneck.heads != 1 || b.rawFinish.heads != 1 ||
        (b.indexer && (!b.compressor || !head(b.indexer->queryFinish, b.indexer->query))))
        throw std::invalid_argument("DeepSeek-V4 prefill ingress requires its original exact eligible prefix and operator roles");
    if (extent.count && !counted_query::admits(b.queryFinish))
        throw std::invalid_argument("DeepSeek-V4 counted prefill query requires the original FP32 RMS/RoPE role");
    const bool direct = inv.indexerArithmetic == IndexerArithmetic::HopperDirectQuery;
    if (extent.count && b.indexer && (!counted_index_query::admits(b.indexer->queryFinish) ||
        direct != (b.indexer->queryFinish.quant == ActivationQuant::HadamardE4M3)))
        throw std::invalid_argument("DeepSeek-V4 counted prefill index query requires matching quantization");
    if (inv.indexerArithmetic != IndexerArithmetic::Exact &&
        (!extent.count || !b.indexer || b.indexer->queryFinish.headDim != 128 ||
            b.indexer->queryFinish.heads != 64 || inv.indexerArithmetic != IndexerArithmetic::HopperDirectQuery))
        throw std::invalid_argument("DeepSeek-V4 FP8 index query requires counted 64x128 heads and a matching scorer");
    PrefillIngressArgs a{.rows = inv.rows,
        .mix = {.input = b.read.trunk, .reduction = static_cast<unsigned>(b.read.hc * b.read.hidden)}, .read = b.read,
        .normalized = {.input = b.read.output, .reduction = static_cast<unsigned>(b.read.hidden)},
        .bottleneck = b.queryBottleneck, .rawFinish = b.rawFinish,
        .query = {.input = b.queryA.output, .reduction = static_cast<unsigned>(b.queryA.columns)},
        .queryFinish = b.queryFinish,
        // A standalone head operation defaults to one head. The absent
        // indexer is zero work, not a head with an unbound activation pointer.
        .indexFinish = {.heads = 0},
        .queryOwner = extent.count ? QueryFinishOwner::CountedWarp : QueryFinishOwner::FixedCTA,
        .indexerArithmetic = inv.indexerArithmetic,
        .fusedSparseQuery = inv.fusedSparseQuery,
        .bf16Trunk = inv.bf16Trunk};
    const auto bind = [&](auto &target, const DecodeProjectionOutput &p) {
        wave::bindResidentProjection(target, device, p.weights, p.output, p.columns, rows);
    };
    if (draftMixer)
    {
        const auto &m = *draftMixer;
        if (!same(m.extent) || !m.weight || m.groups != 1 || m.rank != b.mixes.columns ||
            m.groupWidth != b.read.hc * b.read.hidden || m.input != b.read.trunk || m.output != b.read.mixes ||
            (m.format != WeightFormat::Q8_0 && m.format != WeightFormat::BF16 && m.format != WeightFormat::FP32) ||
            (m.format == WeightFormat::Q8_0 && m.groupWidth % 32))
            throw std::invalid_argument("DeepSeek-V4 fixed draft ingress lost its exact original HC mixer");
    }
    else bind(a.mix, b.mixes);
    const auto bindNormalized = [&](NormalizedRole role, const DecodeProjectionOutput &p) {
        if (a.normalized.count != static_cast<unsigned>(role))
            throw std::invalid_argument("DeepSeek-V4 normalized prefill projection is out of role order");
        bind(a.normalized, p);
    };
    bindNormalized(NormalizedRole::QueryA, b.queryA);
    bindNormalized(NormalizedRole::RawKV, b.rawKV);
    bind(a.query, b.queryB);
    if (b.compressor)
    {
        bindNormalized(NormalizedRole::CompressorKV, b.compressor->kv);
        bindNormalized(NormalizedRole::CompressorGate, b.compressor->score);
    }
    if (b.indexer)
    {
        bindNormalized(NormalizedRole::IndexKV, b.indexer->compressor.kv);
        bindNormalized(NormalizedRole::IndexGate, b.indexer->compressor.score);
        bindNormalized(NormalizedRole::IndexWeight, b.indexer->weights);
        bind(a.query, b.indexer->query);
        a.indexFinish = b.indexer->queryFinish;
    }
    std::optional<HopperIngressPlan> splitPlan;
    if (extent.count)
    {
        const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
        if (deepSeekV4SplitIngressSelected(inv.queryArithmetic, hardware.sm_major, hardware.sm_minor))
        {
            using Encoding = wave::ResidentProjectionEncoding;
            using Role = HopperIngressRole;
            const auto planned = [](Encoding e) {
                switch (e)
                {
                case Encoding::BF16: return HopperIngressWeight::BF16;
                case Encoding::F32: return HopperIngressWeight::FP32;
                case Encoding::F16: return HopperIngressWeight::FP16;
                case Encoding::Packed: return HopperIngressWeight::Packed;
                default: return HopperIngressWeight::Unsupported;
                }
            };
            HopperIngressPlan::Formats formats{};
            const auto add = [&](Role role, const auto &p) { formats[static_cast<std::size_t>(role)] = planned(p.kind); };
            constexpr std::array normalized{Role::MainQueryA,Role::RawKV,Role::CompressorKV,Role::CompressorGate,
                Role::IndexerKV,Role::IndexerGate,Role::IndexerWeight};
            add(Role::HCMixer,a.mix.projections[0]);
            for (unsigned i=0u;i<a.normalized.count;++i) add(normalized.at(i),a.normalized.projections[i]);
            add(Role::MainQueryB,a.query.projections[0]);
            if (a.query.count==2u) add(Role::IndexerQueryB,a.query.projections[1]);
            splitPlan.emplace(HopperIngressPlan::resolve(formats));
            a.member = splitPlan->kernel() == HopperIngressKernel::HotBF16
                ? IngressMember::HopperBF16 : IngressMember::HopperGeneral;
        }
        a.query.fixedKDouble = deepSeekV4QueryFixedKSelected(inv.queryArithmetic, hardware.sm_major, hardware.sm_minor);
        if (a.member == IngressMember::Original && !inv.splitPlanes.empty())
            throw std::invalid_argument("DeepSeek-V4 ingress split bank belongs only to the Hopper dense TP family");
    }
    const auto bindState = [&](const std::optional<IngressCompactStateBinding> &state,
        const DecodeCompressorInputs *original, CompressedStream kind)
    {
        if (!state) return IngressCompactStateBinding{};
        const auto &p = state->pool;
        const auto &g = p.geometry;
        const bool format = kind == CompressedStream::Indexer
            ? g.ratio == 4 && PackedIndexerKeyFormat{g.headDim, g.indexerStorage}.valid() &&
                direct == (g.indexerStorage == IndexerStorage::HopperE4M3)
            : (g.ratio == 4 || g.ratio == 128) && g.ropeDim == p.rope.ropeDim &&
                PackedKVEntryFormat{g.headDim, g.ropeDim}.valid();
        if (!original || !same(p.extent) || !p.positions || p.positions != b.rawFinish.positions ||
            p.kv != original->kv.output || p.score != original->score.output || !p.ape || !p.gain || !p.pool || (p.paged.seat && !p.paged.entries.table) ||
            !state->stateKV || !state->stateScore || state->stateKV == state->stateScore ||
            p.stateKV != state->stateKV || p.stateScore != state->stateScore || g.stream != kind ||
            g.headDim <= 0 || g.headDim > kMaxHeadDim || g.poolRows <= 0 || !format ||
            g.projectionWidth() != original->kv.columns || g.projectionWidth() != original->score.columns)
            throw std::invalid_argument("DeepSeek-V4 prefill ingress compact state has foreign original operands");
        return *state;
    };
    a.compressedAttention = bindState(inv.compressedAttention, b.compressor ? &*b.compressor : nullptr,
        CompressedStream::Attention);
    if (direct && !inv.compressedIndexer)
        throw std::invalid_argument("DeepSeek-V4 E4M3 ingress requires its paired persistent compressor");
    a.compressedIndexer = bindState(inv.compressedIndexer, b.indexer ? &b.indexer->compressor : nullptr,
        CompressedStream::Indexer);
    const auto packWidth = std::max({a.mix.packs ? a.mix.reduction : 0u,
        a.normalized.packs ? a.normalized.reduction : 0u, a.query.packs ? a.query.reduction : 0u});
    const auto packElements = static_cast<std::uint64_t>(rows) * packWidth;
    wave::ResidentDenseK32Bank hcK32{};
    if (a.member == IngressMember::HopperGeneral && packWidth)
    {
        if (!b.codes.empty() || !b.scales.empty())
            throw std::invalid_argument("DeepSeek-V4 packed Hopper ingress requires its original split-bank overlay");
        const auto ws = splitPlan->workspace(rows,a.mix.reduction,a.normalized.reduction,
            a.query.reduction,a.mix.projections[0].columns,a.compressedIndexer.pool.geometry.poolRows);
        if (!inv.splitPlanes.data() || inv.splitPlanes.size_bytes() < ws.split.bytes() ||
            reinterpret_cast<std::uintptr_t>(inv.splitPlanes.data()) % kIngressSplitAlignment)
            throw std::invalid_argument("DeepSeek-V4 packed Hopper Q lacks its exact aligned split-bank owner");
        auto *base = reinterpret_cast<std::byte *>(inv.splitPlanes.data());
        const auto at = [&](const PrefillIngressK32Overlay &overlay) -> wave::ResidentDenseK32Bank {
            return {reinterpret_cast<std::int8_t *>(base + overlay.codesOffset),
                reinterpret_cast<float *>(base + overlay.scaleOffset)};
        };
        if (ws.hcK32) hcK32 = at(*ws.hcK32);
        if (ws.laterK32) a.bank = at(*ws.laterK32);
    }
    else
    {
        if (packElements > std::numeric_limits<int>::max() || (packElements && (!b.codes.data() || !b.scales.data() ||
            reinterpret_cast<std::uintptr_t>(b.codes.data()) % 16u || b.codes.size() < packElements ||
            b.scales.size() < packElements / 32u)))
            throw std::invalid_argument("DeepSeek-V4 prefill ingress has no admitted K32 arena bank for the active projection waves");
        a.bank = {b.codes.data(), b.scales.data()};
    }
    if (inv.priorFFN)
    {
        const auto &h = inv.priorFFN->write;
        if (!same(h.extent) || h.hc != b.read.hc || h.hidden != b.read.hidden || !inv.priorFFN->validSources() ||
            (inv.bf16Trunk ? inv.priorFFN->routed || inv.priorFFN->cohort.present() : inv.priorFFN->bankSum.active()) || !h.post || !h.comb ||
            !h.trunk || h.trunk != h.output || h.output != b.read.trunk)
            throw std::invalid_argument("DeepSeek-V4 ingress cannot consume a foreign reduced FFN publication");
        a.priorFFN = *inv.priorFFN;
        if (inv.priorTape) a.priorTape = sealDSparkHCTape(h, *inv.priorTape);
    }
    Impl::SplitOperands maps;
    std::optional<NativeCooperativeKernelAdmission> admission;
    if (a.member == IngressMember::Original)
    {
        const bool draftQ8Fast = draftMixer && verifier_rows::admitsQ8Only(a.normalized) &&
            verifier_rows::admitsQ8Only(a.query);
        const auto admitsQ8PackedIgnoringFixedK = [](const auto &w) {
            if (!w.count || !w.input) return false;
            for (unsigned i = 0u; i < w.count; ++i)
                if (!verifier_rows::fitsQ8(w.projections[i], w.reduction)) return false;
            return true;
        };
        const bool mixQ8OrF32BF16 = a.mix.count == 1u && verifier_rows::admitsQ8OrFloat(a.mix) &&
            (a.mix.projections[0].kind == wave::ResidentProjectionEncoding::Packed ||
             ((a.mix.projections[0].kind == wave::ResidentProjectionEncoding::F32 ||
               a.mix.projections[0].kind == wave::ResidentProjectionEncoding::BF16) &&
              verifier_rows::isFloatNarrowHighK(a.mix.projections[0], a.mix.reduction)));
        const bool prefillQ8Fast = !draftMixer && mixQ8OrF32BF16 &&
            admitsQ8PackedIgnoringFixedK(a.normalized) && admitsQ8PackedIgnoringFixedK(a.query);
        const void *const entry = draftQ8Fast
            ? reinterpret_cast<const void *>(draftAttentionIngressQ8Kernel)
            : draftMixer ? reinterpret_cast<const void *>(draftAttentionIngressKernel)
            : prefillQ8Fast ? reinterpret_cast<const void *>(prefillAttentionIngressQ8Kernel)
                            : reinterpret_cast<const void *>(prefillAttentionIngressKernel);
        admission.emplace(Native::prepare(device, entry, cuda_detail::kThreads, 0u, workspaceGeneration,
            NativeResidentLaunchPolicy::Cooperative, reserve));
    }
    else
    {
        // A Hopper member only binds operands: the pre-sum grid of its layer admits and launches the kernel.
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
        auto base = bindHopperIngressMaps(a, inv.splitPlanes, inv.queryWeights);
        if (a.member == IngressMember::HopperGeneral)
        {
            const auto requiresIQ = [](const auto &roleWave) {
                return std::any_of(roleWave.projections, roleWave.projections + roleWave.count, [](const auto &p) {
                    return p.kind == wave::ResidentProjectionEncoding::Packed &&
                        nativeCodebookUsesSourceIQGrids(p.packed.weights.codebook_id);
                });
            };
            NativeEmbeddingIQTables iq{};
            if ((requiresIQ(a.mix) || requiresIQ(a.normalized) || requiresIQ(a.query)) && !prepareNativeIQGridViewCUDA(device.ordinal, iq))
                throw std::invalid_argument("DeepSeek-V4 Hopper general ingress could not borrow the device's prepared IQ grids");
            maps.emplace<HopperGeneralIngressOperands>(HopperGeneralIngressOperands{std::move(base), {iq}, hcK32});
        }
        else maps.emplace<HopperIngressMaps>(std::move(base));
#else
        static_assert(!kDeepSeekV4HopperSplitCompiled);
        LLAMINAR_UNREACHABLE("Uncompiled Hopper split ingress was selected");
#endif
    }
    return PrefillIngressProgram(std::make_shared<const Impl>(Impl{a, device, workspaceGeneration, std::move(admission),
        draftMixer ? std::optional{*draftMixer} : std::nullopt, std::move(maps)}));
}

void PrefillIngressProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
#if CUDART_VERSION >= 13000
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread || !impl_ ||
        workspaceGeneration != impl_->generation)
        throw std::invalid_argument("DeepSeek-V4 prefill ingress requires its exact prepared stream and generation");
    if (!impl_->native) throw std::logic_error("DeepSeek-V4 Hopper ingress is launched by the pre-sum grid of its layer");
    const auto &admission = *impl_->native;
    auto arguments = impl_->arguments;
    auto resident = admission.maximumGrid();
    if (impl_->draftMixer)
    {
        auto mixer = *impl_->draftMixer;
        void *args[]{&arguments, &mixer, &resident};
        const bool draftQ8Fast = admission.function() == reinterpret_cast<const void *>(draftAttentionIngressQ8Kernel);
        const unsigned blocks = draftQ8Fast ? draftIngressQ8Grid(arguments, mixer, resident)
                                            : draftIngressGrid(arguments, mixer, resident);
        Native::launch(admission, args, blocks, stream, workspaceGeneration);
        return;
    }
    const bool prefillQ8Fast = admission.function() == reinterpret_cast<const void *>(prefillAttentionIngressQ8Kernel);
    if (!arguments.rows.countOwner())
    {
        // The enclosing verifier switch owns the width. There is no mutable
        // count to read or grid-selection node to record inside this child.
        void *args[]{&arguments, &resident};
        const unsigned blocks = prefillQ8Fast
            ? prefillIngressQ8Grid(arguments, arguments.rows.physicalRows(), resident)
            : prefillIngressGrid(arguments, arguments.rows.physicalRows(), resident);
        Native::launch(admission, args, blocks, stream, workspaceGeneration);
        return;
    }
    cudaGraphDeviceNode_t handle{};
    void *controlArgs[]{&handle, &arguments, &resident};
    cudaKernelNodeParams control{};
    control.func = prefillQ8Fast ? reinterpret_cast<void *>(selectPrefillIngressQ8Grid)
                                 : reinterpret_cast<void *>(selectPrefillIngressGrid);
    control.gridDim = control.blockDim = dim3(1u);
    control.kernelParams = controlArgs;
    void *workArgs[]{&arguments, &resident};
    const cudaKernelNodeParams work{.func = const_cast<void *>(admission.function()), .gridDim = dim3(1),
        .blockDim = dim3(admission.threads()), .sharedMemBytes = static_cast<unsigned>(admission.dynamicSharedBytes()),
        .kernelParams = workArgs};
    const auto status = appendCUDADeferredKernelLaunch(native, control, 3u, work, CUDACapturedKernelGrid::Cooperative);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 prefill ingress native recording: ") + cudaGetErrorString(status));
#else
    (void)stream; (void)workspaceGeneration;
    throw std::runtime_error("DeepSeek-V4 counted prefill requires CUDA 13 graph work nodes");
#endif
}
} // namespace llaminar2::deepseek4::cuda
