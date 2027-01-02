/**
 * @file DeepSeekV4DSparkCPUProposalGraph.h
 * @brief One complete prepared CPU DSpark draft proposal graph.
 *
 * The target's original embedding and LM head are borrowed. Committed
 * positions and the anchor are owned by the CPU request controller; proposal
 * rows and exact distributions publish into preallocated arena roots.
 */
#pragma once

#include "DeepSeekV4DSparkDraftFFNGraph.h"
#include "kernels/deepseek4/DeepSeekV4DSparkDepthPolicy.h"

namespace llaminar2::deepseek4
{
/** @brief Mutually exclusive native selection laws for the draft head. */
enum class DSparkDraftSelection { Stochastic, Greedy };

/** @brief Immutable admitted proposal support and sampling law. */
struct DSparkDraftHeadPolicy
{
    int topK;
    float topP;
    float temperature;
    DSparkDraftSelection selection = DSparkDraftSelection::Stochastic;

    /** @return Pure argmax with singleton q and no random draw. */
    static constexpr DSparkDraftHeadPolicy greedy() { return {1, 1.f, 0.f, DSparkDraftSelection::Greedy}; }
};

/**
 * @brief Optional exact causal ConfidenceCost early-stopping control (Track 113 / Track 106).
 * @details Because confidence[j] depends only on preNorm[j] and W1[predecessor_j] (never on
 *          logits[j] or proposal[j]), checking chooseDSparkVerificationDepth's exact inequality
 *          before target_lm (j=0) and before each markov_w2 hop (j>0) is 0-ULP bit-identical
 *          while skipping dead LM-head and Markov weight reads.
 */
struct DSparkCPUCausalStoppingControl
{
    bool enabled = false;             ///< True when ConfidenceCost causal early-stopping is active.
    int liveCapacity = 0;             ///< Exact live comparison capacity for this transaction.
    DSparkVerificationPrice price{};  ///< Active transaction price curve for this transaction.
    int chosenDepth = -1;             ///< Output: >= 0 chosen depth, -2 invalid confidence/price, -1 unused.
};

/** @brief Borrow stable host cells published by the original CPU request controller. */
struct DSparkCPUProposalControl
{
    const std::int32_t *position; ///< Committed frontier, unchanged throughout one proposal block.
    const std::int32_t *anchor;   ///< First Markov predecessor, already sampled by the target.
    const std::uint64_t *seed;    ///< Request RNG key; unused by the greedy law.
    DSparkCPUCausalStoppingControl *stopping = nullptr; ///< Optional exact causal early-stop controller.
};

/**
 * @brief Declare additional bootstrap and head roots for the CPU proposal graph.
 * @param manifest Validated draft geometry and original target vocabulary.
 * @param device Exact CPU participant.
 * @param supportCapacity Physical compact support width; greedy uses just the first slot of each row.
 * @return Additional arena declarations shared by the explicit positive support law and greedy singleton.
 */
std::array<GraphArenaStorageEntry, 13> makeDSparkCPUProposalWorkspace(
    const DeepSeekV4DrafterManifest &manifest, DeviceId device, int supportCapacity);

/** @brief Compose CPU proposal inference without another weight or memory owner. */
class DSparkCPUProposalGraph final
{
public:
    /**
     * @brief Build the complete bootstrap → all draft blocks → target head → Markov proposal graph.
     * @param owner Prepared sidecar matching the original CPU model and participant.
     * @param target Shared bindings from the target's actual prepared freeze, not a second plan.
     * @param control Live host ingress cells; the parent must retain them through graph retirement.
     * @param policy Exact immutable draft distribution law.
     * @param arena Original materialized arena including the existing committed ring.
     * @param activeProposals Optional live proposal prefix in [1, blockSize] for Track 113 terminal-layer exact dead-row trimming (0 runs full blockSize).
     * @return Local graph whose terminal joins all proposal, confidence, and support publications.
     */
    static ComputeGraph build(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        const FrozenModelWeightSet &target, DSparkCPUProposalControl control, DSparkDraftHeadPolicy policy,
        const BufferArena &arena, int activeProposals = 0);
};
} // namespace llaminar2::deepseek4
