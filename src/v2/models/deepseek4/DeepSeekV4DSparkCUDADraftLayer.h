/**
 * @file DeepSeekV4DSparkCUDADraftLayer.h
 * @brief One drafter layer on two tensor-parallel participants: the two resident grids of ordinary decode, for all rows of one draft forward.
 *
 * Each participant computes one half of the heads, of the output projection and of the experts from the FP8 halves of the drafter
 * (DeepSeekV4DrafterHalfLoad.h). The first grid pushes its attention partial to the peer and the second one receives it. The FFN partial goes to
 * the first grid of the next layer the same way. The last layer has no such reader: its partial stays in DSPARK_COMBINED for a sum of its own.
 *
 * A DSpark layer computes the rows of its block, which all see the committed window and the whole block and store nothing. A NextN step is an
 * ordinary decode row: its own key counts as one of the window and is stored in the private ring, where the next step finds it.
 *
 * Drafters in another format or placement keep the stages that compute a whole layer on every participant.
 */
#pragma once

#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4InlineSum.h"
#include "kernels/deepseek4/DeepSeekV4PagedEntries.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
class BufferArena;
class IComputeStage;
class ILocalTPContext;
}
namespace llaminar2::deepseek4
{
class DeepSeekV4DrafterManifest;
class DeepSeekV4PreparedDrafter;

/** @brief The communicator that joins the two halves of a split drafter. */
struct DraftTensorParallel
{
    ILocalTPContext *communicator = nullptr;
    int participant = 0;
};

class DSparkCUDADraftLayer final
{
public:
    /** @return Whether the matrices and the geometry of @p manifest fit the grids. The device is judged by decode_flow::admitsDevice(). */
    [[nodiscard]] static bool admits(const DeepSeekV4DrafterManifest &manifest);
    /** @brief Quote banks, row scratch and the expert table of one layer. */
    [[nodiscard]] static WorkspaceRequirements quoteWorkspace(const DeepSeekV4DrafterManifest &manifest, std::size_t layer, int maxRequests = 1);
    /**
     * @param sum Endpoint of the communicator that joins both participants.
     * @param seats Optional seat word and per-seat ring base when serving on paged session memory instead of DSPARK_RING.
     * @throws std::invalid_argument Without prepared halves or for a drafter that admits() refuses.
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena,
        std::size_t layer, InlineSum sum, std::optional<PreAttentionSeats> seats = std::nullopt);
    /**
     * @brief Multi-request (requests > 1) split layer: Pre-Attention megakernel -> TPAllreduce(DSPARK_OUT) -> Post-Attention grouped megakernel.
     *        When layer + 1 < stages, appends TPAllreduce(DSPARK_COMBINED) so the next layer receives reduced residuals.
     */
    [[nodiscard]] static std::vector<std::pair<std::string, std::unique_ptr<IComputeStage>>> makeBatchedStages(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, std::size_t layer,
        DraftTensorParallel split, PreAttentionSeats seats, int requests, const std::string &prefix);
    /**
     * @brief The stages behind the last layer, whose FFN partial no other layer reads: its sum over both participants, then the update of the streams and the
     * raw and normalized head rows. A drafter that CUDADraftExit admits needs one launch behind the sum.
     * @param prefix Start of the node names.
     * @return Names and stages in their order.
     */
    [[nodiscard]] static std::vector<std::pair<std::string, std::unique_ptr<IComputeStage>>> makeCompletion(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        BufferArena &arena, DraftTensorParallel split, const std::string &prefix, int requests = 1);
};
} // namespace llaminar2::deepseek4
