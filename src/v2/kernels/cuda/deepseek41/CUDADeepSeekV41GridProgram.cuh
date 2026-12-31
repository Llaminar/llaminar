/**
 * @file CUDADeepSeekV41GridProgram.cuh
 * @brief Cold admission and submission of one compiled cooperative grid with its launch image.
 */
#pragma once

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
    CooperativeGrid(DeviceId device, void (*entry)(Image), const Image &image)
        : admitted_(Boundary::prepare(device, reinterpret_cast<const void *>(entry), kThreads, 0, kGeneration)), image_(image)
    {
        if (admitted_.maximumGrid() > static_cast<unsigned>(SelectionScratch::kMaxGrid))
            throw std::invalid_argument("DeepSeek-V4.1 grid: the device holds more blocks than the selection counters");
    }
    void record(void *stream) const override
    {
        auto image = image_;
        void *parameters[]{&image};
        Boundary::launch(admitted_, parameters, admitted_.maximumGrid(), stream, kGeneration);
    }
    GridResources resources() const noexcept override
    {
        const auto &r = admitted_.resources();
        return {admitted_.maximumGrid(), kThreads, r.registers_per_thread, r.blocks_per_processor, r.static_shared_bytes, r.private_bytes};
    }

private:
    NativeCooperativeKernelAdmission admitted_;
    Image image_;
};

/** @brief Device-visible dense product of an admitted matrix. */
inline DenseTask denseTask(const GridMatrix &matrix, const float *input, int inputs, float *output, int outputs, int groupOutputs = 0)
{
    if (!matrix) return {};
    return {.input = input, .output = output, .matrix = matrix, .inputs = inputs, .outputs = outputs, .groupOutputs = groupOutputs};
}
} // namespace llaminar2::deepseek41::cuda_grid
