/**
 * @file CUDADeepSeekV41ChunkSizing.h
 * @brief CUDA side of IChunkSizing: launches whose grids a control launch sets before every replay.
 */
#pragma once

#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/deepseek41/DeepSeekV41Grids.h"

#include <memory>
#include <vector>

namespace llaminar2::deepseek41::cuda_grid
{
/** @brief One launch as the control launch sees it. */
struct SizedLaunchImage
{
    LaunchWork work;
    int inputLimit = 0;
    SizedRows rows = SizedRows::Layer;
};

class CUDAChunkSizing final : public IChunkSizing
{
public:
    CUDAChunkSizing(DeviceId device, const ChunkExtentWords &words);
    int reserve() override;
    void seal(int role, SizedRows rows, int inputLimit, const LaunchWork &work) override;
    /**
     * @brief Record launch @p role into the graph that captures @p stream; role 0 records the control launch before itself.
     * @throws std::logic_error when a launch comes out of order or before every role is sealed.
     */
    void append(int role, const CUDACapturedKernelWork &launch, void *stream);

private:
    int device_;
    ChunkExtentWords words_;
    std::vector<SizedLaunchImage> launches_;
    std::vector<bool> sealed_;
    int recorded_ = 0;
    std::shared_ptr<const CUDASharedDeferredKernelGroup> group_; ///< Identity of the current recording.
};
} // namespace llaminar2::deepseek41::cuda_grid
