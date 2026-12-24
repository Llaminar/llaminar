/**
 * @file DeepSeekV4DSparkCUDADraftLayer.h
 * @brief One drafter layer on two tensor-parallel participants: the two resident grids of ordinary decode, for all rows of the draft block.
 *
 * Each participant computes one half of the heads, of the output projection and of the experts from the FP8 halves of the drafter
 * (DeepSeekV4DrafterHalfLoad.h). The first grid pushes its attention partial to the peer and the second one receives it. The FFN partial goes to
 * the first grid of the next layer the same way. The last layer has no such reader: its partial stays in DSPARK_COMBINED for a sum of its own.
 *
 * Drafters in another format or placement keep the stages that compute a whole layer on every participant.
 */
#pragma once

#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4InlineSum.h"

#include <cstddef>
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

class DSparkCUDADraftLayer final
{
public:
    /** @return Whether the matrices and the geometry of @p manifest fit the grids. The device is judged by decode_flow::admitsDevice(). */
    [[nodiscard]] static bool admits(const DeepSeekV4DrafterManifest &manifest);
    /** @brief Quote banks, row scratch, argument images and the expert table of one layer. */
    [[nodiscard]] static WorkspaceRequirements quoteWorkspace(const DeepSeekV4DrafterManifest &manifest, std::size_t layer);
    /**
     * @param sum Endpoint of the communicator that joins both participants.
     * @throws std::invalid_argument Without prepared halves or for a drafter that admits() refuses.
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena,
        std::size_t layer, InlineSum sum);
};
} // namespace llaminar2::deepseek4
