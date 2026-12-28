/**
 * @file DeepSeekV4NextNCUDAGraph.h
 * @brief CUDA context append and proposal graph of the learned DeepSeek-V4 NextN layer.
 *
 * The append reads the target's final residual where the last layer left it, so
 * the target megakernels carry no extra capture. Proposals run on a private copy
 * of the committed ring: each step is one ordinary decode row of the target's
 * own windowed attention, and a rejected proposal has nothing to undo.
 */
#pragma once

#include "models/deepseek4/DeepSeekV4DSparkCUDADraftLayer.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "memory/GraphArenaStorageLayout.h"

#include <memory>
#include <vector>

namespace llaminar2
{
class BufferArena;
class FrozenModelWeightSet;
class IKVCache;
}

namespace llaminar2::serving_step { struct Window; }
namespace llaminar2::deepseek4
{
class DeepSeekV4DrafterManifest;
class DeepSeekV4PreparedDrafter;

/** @brief Cold declarations and stage builders of the CUDA NextN program. */
class NextNCUDAGraph final
{
public:
    /** @brief Which device rows completed the newest NextN keys. */
    enum class Source { CountedPrefill, AcceptedVerifier };

    /**
     * @brief Declare every NextN root beyond the draft block's own activations.
     * @param manifest Authenticated NextN drafter.
     * @param device Exact CUDA participant.
     * @param proposals Largest retained number of proposals; one captured graph runs all of them.
     */
    [[nodiscard]] static std::vector<GraphArenaStorageEntry> declareActivations(const DeepSeekV4DrafterManifest &manifest,
        DeviceId device, int proposals);

    /** @brief Quote the scratch of the joint projection of one proposal in the format of its file. */
    [[nodiscard]] static WorkspaceRequirements quoteJointWorkspace(const DeepSeekV4DrafterManifest &manifest, DeviceId device);
    /** @brief Quote the eight-bit copy of the largest own share of the vocabulary head. Empty when the participants do not split a BF16 head. */
    [[nodiscard]] static WorkspaceRequirements quoteSplitHeadWorkspace(const DeepSeekV4DrafterManifest &manifest, int participants);
    /** @brief Quote the eight-bit copy of the joint matrix and the exchange of its rows. Empty when the step entry does not admit the drafter. */
    [[nodiscard]] static WorkspaceRequirements quoteStepEntryWorkspace(const DeepSeekV4DrafterManifest &manifest, int participants);
    /** @brief Quote the serial scratch of the counted append for one prefill bucket or verifier width. */
    [[nodiscard]] static WorkspaceRequirements quoteContextWorkspace(const DeepSeekV4DrafterManifest &manifest, DeviceId device);

    /**
     * @brief Build the append that joins newly committed tokens with the residuals before them.
     * @param owner Prepared drafter. Its joint and KV projections are Q8_0 or BF16.
     * @param target Frozen target weights owning the token embedding.
     * @param arena Materialized paired arena.
     * @param capacity Admitted target rows of the source chunk or transaction.
     * @param source Prefill chunk or accepted verifier rows.
     * @return Stage that writes ring records and the carry; the caller moves the frontier afterwards.
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeContextStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        const FrozenModelWeightSet &target, BufferArena &arena, int capacity, Source source);

    /**
     * @brief Build a serving prompt-piece context append operating on one seat's ring + carry in @p rings.
     * @param count Device pointer to live rows in this prompt piece.
     * @param tokens Device pointer to input tokens [capacity].
     * @param positions Device pointer to token positions [capacity].
     * @param seat Device pointer to active serving seat index.
     * @param seatCount Total seats in @p rings.
     * @param rings Contiguous per-seat ring+carry storage (stride = manifest.contextLayout().ringBytes()).
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeServingPieceStage(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, const FrozenModelWeightSet &target, BufferArena &arena,
        int capacity, const std::int32_t *count, const std::int32_t *tokens, const std::int32_t *positions,
        const std::uint32_t *seat, std::uint32_t seatCount, std::uint8_t *rings);

    /**
     * @brief Build a serving decode/verifier context append updating each settled request's ring + carry in @p rings.
     * @param maxRows Total rows in the target body (maxRequests * maxWidth).
     * @param width Rows per request in this body (1 for plain decode, drafts+1 for verifier).
     * @param window Device serving window holding settled/settle_row/settle_seat/settle_width/position.
     * @param windowTokens Device token IDs of the target body [maxRows].
     * @param seatCount Total seats in @p rings.
     * @param rings Contiguous per-seat ring+carry storage (stride = manifest.contextLayout().ringBytes()).
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeServingDecodeStage(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, const FrozenModelWeightSet &target, BufferArena &arena,
        int maxRows, int width, const serving_step::Window *window, const std::int32_t *windowTokens,
        std::uint32_t seatCount, std::uint8_t *rings);

    /** @brief Device controls and contiguous per-seat rings (stageBytes + carryBytes each) bound for GPU serving. */
    struct ServingDraftBinding
    {
        const std::int32_t *frontier = nullptr;
        const std::int32_t *anchor = nullptr;
        const std::uint32_t *seat = nullptr;
        std::int32_t *proposals = nullptr;
        std::uint8_t *rings = nullptr;
        std::uint32_t seatCount = 0;
    };

    /**
     * @brief Build the captured graph of `proposals` consecutive steps.
     * @param cache Target cache whose device frontier positions the first step.
     * @param split Required when @p owner has halves: the layer of every step then is one DSparkCUDADraftLayer. Unused otherwise.
     */
    [[nodiscard]] static ComputeGraph buildProposals(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        const FrozenModelWeightSet &target, BufferArena &arena, const IKVCache &cache, int proposals, DraftTensorParallel split = {});

    /** @brief Build the captured proposal graph over paged GPU serving seat rings and window controls. */
    [[nodiscard]] static ComputeGraph buildServingGreedy(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        const FrozenModelWeightSet &target, BufferArena &arena, int proposals, DraftTensorParallel split,
        const ServingDraftBinding &serving);

private:
    [[nodiscard]] static ComputeGraph buildProposalsImpl(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        const FrozenModelWeightSet &target, BufferArena &arena, const IKVCache *cache, int proposals, DraftTensorParallel split,
        const ServingDraftBinding *serving);
};
} // namespace llaminar2::deepseek4
