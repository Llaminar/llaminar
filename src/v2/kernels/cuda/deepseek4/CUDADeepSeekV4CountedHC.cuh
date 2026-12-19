/**
 * @file CUDADeepSeekV4CountedHC.cuh
 * @brief Device-counted launches of original HC arithmetic across graph collectives.
 *
 * HC materialization may stand alone where an explicit rank collective
 * separates producers and consumers. The preceding device materializer owns
 * the row count; the retained selector changes only native work geometry.
 * Kernel arguments and stream ownership stay immutable across replays.
 */
#pragma once

#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4::cuda
{
    /** @brief One CTA per HC read, or one thread per hidden column for HC expand/write. */
    enum class CountedHCWork : std::uint8_t { RowCTA, HiddenColumns };

#if CUDART_VERSION >= 13000
    /** @brief Exactly size (or disable) an original work node using the current immutable row owner. */
    static __global__ void selectCountedHC(cudaGraphDeviceNode_t handle, RowExtent extent,
        unsigned width, unsigned threads, CountedHCWork shape)
    {
        const int rows = *extent.liveRows;
        if (rows < 0 || rows > extent.rows) __trap();
        const auto cells = static_cast<std::uint64_t>(rows) * width;
        const auto blocks = shape == CountedHCWork::RowCTA ? static_cast<unsigned>(rows)
            : static_cast<unsigned>(cells / threads + (cells % threads != 0));
        if (blocks && cudaGraphKernelNodeSetGridDim(handle, dim3(blocks)) != cudaSuccess) __trap();
        if (cudaGraphKernelNodeSetEnabled(handle, blocks != 0) != cudaSuccess) __trap();
    }
#endif

    /**
     * @brief Import an HC work definition into the existing CUDA capture; never launch eagerly.
     * @param stream Exact capture stream of the participant.
     * @param function Original HC kernel entry taking one operand image.
     * @param args Original HC operands including the device live row pointer.
     * @param threads Exact block width expected by the compiled work entry.
     * @param shape Mapping from the live rows to physical work.
     */
    template<class Args>
    void recordCountedHC(cudaStream_t stream, const void *function, Args args, unsigned threads, CountedHCWork shape)
    {
#if CUDART_VERSION >= 13000
        if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread || !function || !threads ||
            !args.extent.liveRows || args.extent.rows <= 0 || args.hidden <= 0 ||
            (shape != CountedHCWork::RowCTA && shape != CountedHCWork::HiddenColumns) ||
            (shape == CountedHCWork::HiddenColumns &&
             static_cast<std::uint64_t>(args.extent.rows) * args.hidden >
                 static_cast<std::uint64_t>(std::numeric_limits<int>::max()) * threads))
            throw std::invalid_argument("DeepSeek-V4 counted HC requires exact stream, count and representable CUDA work");
        cudaGraphDeviceNode_t handle{};
        auto width = static_cast<unsigned>(args.hidden);
        void *controlArgs[]{&handle, &args.extent, &width, &threads, &shape};
        void *workArgs[]{&args};
        cudaKernelNodeParams control{}, work{};
        control.func = reinterpret_cast<void *>(&selectCountedHC);
        control.gridDim = dim3(1);
        control.blockDim = dim3(1);
        control.kernelParams = controlArgs;
        work.func = const_cast<void *>(function);
        work.gridDim = dim3(1);
        work.blockDim = dim3(threads);
        work.kernelParams = workArgs;
        const auto status = appendCUDADeferredKernelLaunch(stream, control, 5u, work);
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("DeepSeek-V4 counted HC recording: ") + cudaGetErrorString(status));
#else
        (void)stream; (void)function; (void)args; (void)threads; (void)shape;
        throw std::runtime_error("DeepSeek-V4 counted HC requires CUDA 13 graph work nodes");
#endif
    }
}
