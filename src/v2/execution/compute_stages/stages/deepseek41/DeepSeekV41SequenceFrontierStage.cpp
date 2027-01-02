/**
 * @file DeepSeekV41SequenceFrontierStage.cpp
 * @brief Publish the frontier through the cache that owns it.
 */
#include "DeepSeekV41SequenceFrontierStage.h"

#include "../../../../kernels/IKVCache.h"

#include <stdexcept>
#include <utility>

namespace llaminar2
{
DeepSeekV41SequenceFrontierStage::DeepSeekV41SequenceFrontierStage(Params params) : IComputeStage(params.device), params_(std::move(params))
{
    if (!params_.device.is_gpu() || !params_.cache || params_.capacity <= 0 || params_.layer < 0)
        throw std::invalid_argument("DeepSeek-V4.1 sequence frontier needs a GPU, its cache and rows");
}

bool DeepSeekV41SequenceFrontierStage::execute(IDeviceContext *context)
{
    if (!context || context->deviceId() != device()) throw std::invalid_argument("DeepSeek-V4.1 sequence frontier runs on its own participant only");
    if (!params_.cache->advanceRecurrentSequenceState(params_.layer, 1, params_.rows, params_.capacity, gpuExecution().nativeStream()))
        throw std::runtime_error("DeepSeek-V4.1: the cache rejected the sequence frontier");
    return true;
}

std::uint64_t DeepSeekV41SequenceFrontierStage::graphCaptureVariantSignature() const
{
    std::uint64_t value = 14695981039346656037ull;
    for (const auto part : {reinterpret_cast<std::uintptr_t>(params_.cache), reinterpret_cast<std::uintptr_t>(params_.rows), static_cast<std::uintptr_t>(params_.layer),
                            static_cast<std::uintptr_t>(params_.capacity)})
        value = (value ^ part) * 1099511628211ull;
    return value ? value : 1;
}
} // namespace llaminar2
