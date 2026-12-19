/**
 * @file DeepSeekV4DSparkCUDADraftPost.h
 * @brief Retain the original fixed CUDA draft output and local FFN as one node.
 */
#pragma once

#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "memory/GraphArenaStorageLayout.h"
#include <array>
#include <memory>

namespace llaminar2
{
class BufferArena;
class IComputeStage;
}

namespace llaminar2::deepseek4
{
class DeepSeekV4DSparkManifest;
class DeepSeekV4DSparkPreparedSidecar;

/** @brief Cold declarations and one exact native fixed-block post producer. */
class DSparkCUDADraftPost final
{
public:
    /**
     * @brief Quote temporary roots distinct from the ingress and attention declarations.
     * @param manifest Original fixed draft geometry.
     * @param device Original CUDA participant.
     * @return Original attention output and static route/shared/combined publication banks.
     */
    [[nodiscard]] static std::array<GraphArenaStorageEntry, 9> declareActivations(
        const DeepSeekV4DSparkManifest &manifest, DeviceId device);

    /**
     * @brief Quote serial post scratch and the exact immutable descriptor table for this layer.
     * @param manifest Original paired formats and widths, not converted representation.
     * @param layer Exact manifested draft stage ordinal.
     * @return Existing serial workspace requirements for this native wave.
     */
    [[nodiscard]] static WorkspaceRequirements quoteWorkspace(const DeepSeekV4DSparkManifest &manifest, std::size_t layer);

    /**
     * @brief Bind the original prepared projections, immutable gains and canonical activations.
     * @param owner Prepared sidecar and original PMA.
     * @param arena Materialized paired activation arena shared by ordered layers.
     * @param layer Exact manifested draft stage ordinal.
     * @return One capture-only stage following the original draft attention producer.
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeStage(
        std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> owner, BufferArena &arena, std::size_t layer);
};
} // namespace llaminar2::deepseek4
