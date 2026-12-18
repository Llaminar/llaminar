/**
 * @file DeepSeekV4PrefillFloatingTileReplay.cu
 * @brief Replay the production resident floating tile with logical tiles independent of the CTA index.
 *
 * The fixture submits the real production tile body (the warp-column tile for
 * every native encoding and the position-major FP32 tile) from a three-CTA resident
 * grid, so every CTA reuses its staging scratch across several logical tiles
 * and partial row, column and K tails. A device-side selector sizes the grid
 * from the live row count and disables the work node on an empty replay.
 */
#include "DeepSeekV4PrefillFloatingTileReplay.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"
#include <climits>

namespace llaminar2::test
{
namespace
{
    namespace wave = cuda::resident_projection;
    namespace fp = cuda::floating_projection;

    /** @return Positive live tile count along one dimension. */
    __host__ __device__ unsigned ceilSize(unsigned n, unsigned divisor)
    { return n / divisor + (n % divisor != 0u); }

    /** @return Live logical tiles of the production row and column tile geometry. */
    __host__ __device__ unsigned tileCount(const PrefillFloatingTileReplayBinding &b, unsigned rows)
    { return ceilSize(rows, wave::kResidentFloatingRows) * ceilSize(b.columns, wave::kResidentFloatingColumns); }

    /** @brief The fixture's checked shape is one positive floating matrix and exact counters. */
    bool valid(cudaStream_t stream, const PrefillFloatingTileReplayBinding &b)
    {
        return stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread && b.input && b.weights &&
            b.output && b.live && b.issued && b.completed && b.capacity && b.columns && b.reduction &&
            b.capacity <= static_cast<unsigned>(INT_MAX) / b.columns &&
            b.capacity <= static_cast<unsigned>(INT_MAX) / b.reduction &&
            b.columns <= static_cast<unsigned>(INT_MAX) / b.reduction;
    }

#if CUDART_VERSION >= 13000
    /** @brief Publish the next native grid from exactly the authoritative live prefix. */
    __global__ void selectResidentFloatingTileGrid(cudaGraphDeviceNode_t handle, PrefillFloatingTileReplayBinding b)
    {
        const unsigned rows = *b.live;
        if (rows > b.capacity) __trap();
        const auto count = tileCount(b, rows);
        if (cudaGraphKernelNodeSetEnabled(handle, count != 0u) != cudaSuccess ||
            (count && cudaGraphKernelNodeSetGridDim(handle, dim3(min(count, kPrefillFloatingTileReplayCTAs))) != cudaSuccess))
            __trap();
    }

    /** @brief Recycle one production scratch across all live logical floating tiles of this CTA. */
    template<fp::NativeWeight Format, PrefillFloatingTileForm Form>
    __global__ __launch_bounds__(wave::kResidentProjectionThreads) void residentFloatingTileKernel(
        const __grid_constant__ PrefillFloatingTileReplayBinding b)
    {
        const unsigned rows = *b.live;
        const unsigned cols = ceilSize(b.columns, wave::kResidentFloatingColumns);
        const unsigned count = tileCount(b, rows);
        if (!rows || rows > b.capacity || gridDim.x != min(count, kPrefillFloatingTileReplayCTAs)) __trap();
        __shared__ wave::ResidentProjectionScratch scratch;
        wave::ResidentProjection projection{};
        projection.floating = b.weights;
        projection.output = b.output;
        projection.columns = b.columns;
        if (threadIdx.x == 0u) atomicAdd(b.issued, 1u);
        for (auto work = blockIdx.x; work < count; work += gridDim.x)
        {
            const unsigned firstRow = work / cols * wave::kResidentFloatingRows;
            const unsigned remaining = rows - firstRow;
            const unsigned liveRows = remaining < wave::kResidentFloatingRows ? remaining : wave::kResidentFloatingRows;
            const unsigned firstColumn = work % cols * wave::kResidentFloatingColumns;
            if constexpr (Form != PrefillFloatingTileForm::WarpColumn)
            {
                static_assert(Format == fp::NativeWeight::FP32);
                constexpr wave::position_major::Delivery policy{
                    .passRows = Form == PrefillFloatingTileForm::PositionMajor4x2 ? 4u : 8u,
                    .lookahead = Form == PrefillFloatingTileForm::PositionMajor8x1 ? 1u : 2u};
                wave::position_major::publishTile<cuda::FullBlockPhase, policy>(static_cast<const float *>(b.weights),
                    b.output, b.columns, b.input, b.reduction, firstRow, liveRows, firstColumn, scratch.positionMajor);
            }
            else
                wave::publishResidentFloatingTile<Format>(projection,
                    [&](unsigned r, unsigned k) { return b.input[static_cast<std::size_t>(r) * b.reduction + k]; },
                    b.reduction, firstRow, liveRows, firstColumn, scratch.floating);
            if (threadIdx.x == 0u) atomicAdd(b.completed, 1u);
        }
    }

    /** @brief Record the deferred owner/control pair without any host read of live rows. */
    template<fp::NativeWeight Format, PrefillFloatingTileForm Form>
    cudaError_t record(cudaStream_t stream, PrefillFloatingTileReplayBinding b)
    {
        cudaGraphDeviceNode_t unbound{};
        void *controllerArgs[]{&unbound, &b};
        cudaKernelNodeParams control{};
        control.func = reinterpret_cast<void *>(selectResidentFloatingTileGrid);
        control.gridDim = control.blockDim = dim3(1);
        control.kernelParams = controllerArgs;
        void *workArgs[]{&b};
        cudaKernelNodeParams work{};
        work.func = reinterpret_cast<void *>(residentFloatingTileKernel<Format, Form>);
        work.gridDim = dim3(1);
        work.blockDim = dim3(wave::kResidentProjectionThreads);
        work.kernelParams = workArgs;
        return appendCUDADeferredKernelLaunch(stream, control, 2u, work);
    }
#endif
}

cudaError_t recordResidentPrefillFloatingTileReplay(cudaStream_t stream, PrefillFloatingTileReplayBinding b)
{
#if CUDART_VERSION >= 13000
    if (!valid(stream, b)) return cudaErrorInvalidValue;
    if (b.form != PrefillFloatingTileForm::WarpColumn && b.encoding != PrefillFloatingTileEncoding::FP32)
        return cudaErrorInvalidValue;
    switch (b.form)
    {
        case PrefillFloatingTileForm::WarpColumn: break;
        case PrefillFloatingTileForm::PositionMajor8x2:
            return record<fp::NativeWeight::FP32, PrefillFloatingTileForm::PositionMajor8x2>(stream, b);
        case PrefillFloatingTileForm::PositionMajor8x1:
            return record<fp::NativeWeight::FP32, PrefillFloatingTileForm::PositionMajor8x1>(stream, b);
        case PrefillFloatingTileForm::PositionMajor4x2:
            return record<fp::NativeWeight::FP32, PrefillFloatingTileForm::PositionMajor4x2>(stream, b);
        default: return cudaErrorInvalidValue;
    }
    switch (b.encoding)
    {
        case PrefillFloatingTileEncoding::FP32: return record<fp::NativeWeight::FP32, PrefillFloatingTileForm::WarpColumn>(stream, b);
        case PrefillFloatingTileEncoding::FP16: return record<fp::NativeWeight::FP16, PrefillFloatingTileForm::WarpColumn>(stream, b);
        case PrefillFloatingTileEncoding::BF16: return record<fp::NativeWeight::BF16, PrefillFloatingTileForm::WarpColumn>(stream, b);
        default: return cudaErrorInvalidValue;
    }
#else
    (void)stream; (void)b;
    return cudaErrorNotSupported;
#endif
}
} // namespace llaminar2::test
