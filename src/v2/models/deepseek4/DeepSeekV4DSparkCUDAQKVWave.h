/**
 * @file DeepSeekV4DSparkCUDAQKVWave.h
 * @brief Bind original prepared draft projections to the fixed CUDA pre-attention wave.
 *
 * All layer intermediates use one serial paired arena. The wave consumes the
 * draft ingress trunk/positions and publishes transient query, block KV and HC
 * coefficients; it never writes the committed ring or its frontier.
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
class DeepSeekV4DrafterManifest;
class DeepSeekV4PreparedDrafter;

/** @brief Cold declarations and one exact native fixed-block Q/KV producer. */
class DSparkCUDAQKVWave final
{
public:
    /**
     * @brief Quote temporary roots distinct from the ingress and attention declarations.
     * @param manifest Original fixed draft geometry.
     * @param device Original CUDA participant.
     * @return Mixer, HC post/combination, normalized rows and query bottleneck declarations.
     */
    [[nodiscard]] static std::array<GraphArenaStorageEntry, 5> declareActivations(
        const DeepSeekV4DrafterManifest &manifest, DeviceId device, int maxRequests = 1);

    /**
     * @brief Quote only the reusable native Q8 activation/scale banks needed by manifested matrices.
     * @param manifest Original paired formats and widths, not converted representation.
     * @param layer Exact manifested draft stage ordinal.
     * @return Existing serial workspace requirements for this native wave.
     */
    [[nodiscard]] static WorkspaceRequirements quoteWorkspace(const DeepSeekV4DrafterManifest &manifest, std::size_t layer, int maxRequests = 1);

    /**
     * @brief Bind the original prepared projections, immutable gains and canonical activations.
     * @param owner Prepared sidecar and original PMA.
     * @param arena Materialized paired activation arena shared by ordered layers.
     * @param layer Exact manifested draft stage ordinal.
     * @param requests Concurrent serving requests drafted together (1..8).
     * @return One capture-only stage following the previous trunk/position writers.
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeStage(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, std::size_t layer, int requests = 1);
};
} // namespace llaminar2::deepseek4
