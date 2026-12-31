/**
 * @file CUDADeepSeekV41GridProgram.cuh
 * @brief Cold admission and submission of one compiled cooperative grid with its launch image.
 */
#pragma once

#include "CUDADeepSeekV41ChunkSizing.h"
#include "CUDADeepSeekV41Tiles.cuh"
#include "kernels/common/NativeCooperativeKernel.cuh"

#include <stdexcept>

namespace llaminar2::deepseek41::cuda_grid
{
/** @brief One loaded entry point, its sealed residency and the argument image that every launch passes. */
template <class Image> class CooperativeGrid final : public IGridProgram
{
    using Boundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    static constexpr std::uint64_t kGeneration = 1;

public:
    CooperativeGrid(DeviceId device, void (*entry)(Image), std::size_t scratchBytes, const Image &image, LaunchWork work)
        : admitted_(Boundary::prepare(device, reinterpret_cast<const void *>(entry), kThreads, scratchBytes, kGeneration)), image_(image), work_(work)
    {
        if (admitted_.maximumGrid() > static_cast<unsigned>(SelectionScratch::kMaxGrid))
            throw std::invalid_argument("DeepSeek-V4.1 grid: the device holds more blocks than the selection counters");
        work_.resident = static_cast<int>(admitted_.maximumGrid());
    }
    void record(void *stream, int rows) const override
    {
        auto image = image_;
        void *parameters[]{&image};
        Boundary::launch(admitted_, parameters, static_cast<unsigned>(work_.blocks(rows)), stream, kGeneration);
    }
    void record(void *stream, IChunkSizing &sizing, int role) const override
    {
        auto image = image_;
        void *parameters[]{&image};
        CUDACapturedKernelWork launch{};
        launch.params = {.func = const_cast<void *>(admitted_.function()), .gridDim = dim3(1), .blockDim = dim3(admitted_.threads()), .sharedMemBytes = static_cast<unsigned>(admitted_.dynamicSharedBytes()), .kernelParams = parameters};
        launch.grid = CUDACapturedKernelGrid::Cooperative;
        dynamic_cast<CUDAChunkSizing &>(sizing).append(role, launch, stream);
    }
    GridResources resources() const noexcept override
    {
        const auto &r = admitted_.resources();
        return {admitted_.maximumGrid(), kThreads, r.registers_per_thread, r.blocks_per_processor, r.static_shared_bytes + admitted_.dynamicSharedBytes(), r.private_bytes};
    }
    LaunchWork work() const noexcept override { return work_; }

private:
    NativeCooperativeKernelAdmission admitted_;
    Image image_;
    LaunchWork work_;
};

/** @brief Device-visible dense product of an admitted matrix. */
inline DenseTask denseTask(const GridMatrix &matrix, const float *input, int inputs, float *output, int outputs, RowSet rows = RowSet::Queries, int groupOutputs = 0)
{
    if (!matrix) return {};
    return {.input = input, .output = output, .matrix = matrix, .inputs = inputs, .outputs = outputs, .groupOutputs = groupOutputs,
            .inputStride = groupOutputs ? outputs / groupOutputs * inputs : inputs, .rows = rows};
}
} // namespace llaminar2::deepseek41::cuda_grid
