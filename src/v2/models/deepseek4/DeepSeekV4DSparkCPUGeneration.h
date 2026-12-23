/**
 * @file DeepSeekV4DSparkCPUGeneration.h
 * @brief Participant-local native CPU DSpark generation using one authoritative request frontier.
 *
 * The original runner owns that frontier and request lifetime. Exact retained
 * target, draft and accepted-state members share its serial workspace and do
 * not introduce another execution participant or response authority.
 */
#pragma once

#include "DeepSeekV4DSparkCPUCanonicalStorage.h"
#include "execution/config/DecodeStepBudget.h"

#include <optional>

namespace llaminar2::deepseek4
{
/** @brief Target policy that never reads draft probabilities or a random seed for greedy decisions. */
struct DSparkCPUGreedyRequest {};

/** @brief Explicit compact target law, independent of the authored compact draft law. */
struct DSparkCPUCompactRequest { int topK; float topP, temperature; };

/** @brief The ordinary sampler's law with its request history, for top-k beyond the compact envelope and penalties. */
struct DSparkCPUSamplerRequest { SamplingParams law; Sampler *history; };

/** @brief The immutable CPU request law, comparison cap and depth rule. */
struct DSparkCPUGenerationRequest
{
    std::variant<DSparkCPUGreedyRequest, DSparkCPUCompactRequest, DSparkCPUSamplerRequest> sampling;
    int comparisons;
    std::uint64_t seed;
    std::span<const std::int32_t> stops; ///< Same borrowed immutable stop IDs as the owning request.
    DSparkVerificationDepthMode depth = DSparkVerificationDepthMode::Fixed; ///< Cap itself, or confidence-priced within it.
    DSparkVerificationPrice price{};     ///< Measured transaction costs with static lifetime; required by ConfidenceCost.
};

/** @brief Retired work for one native CPU publication, excluding future retained capacity. */
struct DSparkCPUWindowResult
{
    std::span<const std::int32_t> tokens; ///< New response bytes only; valid until the next publication/reset.
    int committed; ///< Newly visible target and draft input rows, which need not equal outputs.
    int transactions, attempted, accepted, rejectedTransactions, verifierRows;
    int lastDepth, lastEmitted;
    bool paused, stopped, contextExhausted;
};

/** @brief Caller-authored output is either rejected, an already emitted condition, or EOS. */
enum class DSparkCPUForcedOutput { Rejected, PendingInput, Stopped };

/** @brief All retained CPU graph members and the one subordinate request controller. */
class DSparkCPUGeneration final
{
public:
    /**
     * @brief Prepare the exact family once on the ordinary target's original owners.
     * @param storage Original admitted canonical storage declaration.
     * @param original Ordinary paired target and arena; no forwards may yet have been built.
     * @param cache Original committed cache owned by the runner.
     * @param targetWeights Same prepared native target freeze used by that runner.
     * @param sidecar Sole prepared draft owner of the exact paired source.
     * @param authoredDraft Explicit compact draft law; greedy is retained separately on the same backing.
     * @param memory Exact rank PMA already installed on the original arena and weights.
     */
    DSparkCPUGeneration(const DSparkCPUCanonicalStorage &storage, DeepSeekV4Graph &original, IKVCache &cache,
        const FrozenModelWeightSet &targetWeights, std::shared_ptr<const DeepSeekV4PreparedDrafter> sidecar,
        DSparkDraftHeadPolicy authoredDraft, std::shared_ptr<PhysicalMemoryAuthority> memory);
    DSparkCPUGeneration(const DSparkCPUGeneration &) = delete;
    DSparkCPUGeneration &operator=(const DSparkCPUGeneration &) = delete;

    /** @brief Declare actual existing graph consumers for the original serial workspace binding. */
    void appendWorkspaceParticipants(std::vector<WorkspaceGraphParticipant> &family);
    /** @brief Admit one explicit native request law after retirement and before starting its output. */
    void admit(DSparkCPUGenerationRequest request);
    /** @return Whether this program still owns the admitted request law and stop view. */
    [[nodiscard]] bool hasAdmittedRequest() const noexcept { return active_.has_value(); }
    /** @brief Retire only the controller data; every admitted graph and physical root remains stable. */
    void reset() noexcept;

    /**
     * @brief Publish the next tokens of the request; only joined state may advance the original frontier.
     * @param executor Original CPU graph execution authority.
     * @param context Original exact CPU execution context.
     * @param frontier Owning runner's only next uncommitted position, borrowed for this call.
     * @param budget Authored window vs hard limit, never inferred from its count.
     * @return Immutable retired response observation and actual native work.
     * @details The host owns this loop, so nothing waits for a full window. A fresh request returns the token that its
     * prompt already determines, before any draft or target row. Every later call returns after a whole transaction, so
     * the caller's window has no influence on what is drafted. A second one follows only if the first left room for it.
     */
    [[nodiscard]] DSparkCPUWindowResult decode(DeviceGraphExecutor &executor, IDeviceContext &context,
        std::int32_t &frontier, DecodeStepBudget budget);

    /**
     * @brief Publish an authored token without drafting, verification decisions, or a random draw.
     * @param executor Original CPU graph execution authority.
     * @param context Original exact CPU context.
     * @param frontier Owning runner's next uncommitted position.
     * @param token Authored output ID in the original bijective vocabulary.
     * @return Pending input for a non-stop output, stop (the EOS itself is not run), or rejection before mutation.
     */
    [[nodiscard]] DSparkCPUForcedOutput force(DeviceGraphExecutor &executor, IDeviceContext &context,
        std::int32_t &frontier, std::int32_t token);

private:
    /** @brief Request-owned sampler law and typed depth cap, not a second live response ledger. */
    struct Active
    {
        DSparkCPUTargetSampler sampler;
        DSparkDraftSelection draft;
        int comparisons;
        std::span<const std::int32_t> stops;
        DSparkVerificationDepthMode depth;
        DSparkVerificationPrice price;
    };
    /** @return True only from the cleared not-yet-started canonical request. */
    [[nodiscard]] bool fresh() const noexcept;
    /** @brief Authenticate the current CPU executor against its retained arena before execution. */
    void requireOriginalExecution(const DeviceGraphExecutor &executor, const IDeviceContext &context) const;
    /** @brief Run the selected exact target leaf with independently prepared rows, never serial row replay. */
    void computeTarget(DeviceGraphExecutor &executor, IDeviceContext &context, DSparkVerificationDepth depth, int before, int anchor);
    /**
     * @brief Obtain the proposals of one transaction and choose how many to verify.
     * @param live Request limits; at least one comparison fits.
     * @return Verified depth. A block drafter computes its whole block, a recurrent one stops
     *         drafting at the first proposal its price rejects.
     */
    [[nodiscard]] DSparkVerificationDepth propose(DeviceGraphExecutor &executor, IDeviceContext &context,
        DSparkVerificationDepthInput live, int capacity);
    /** @brief Publish an optional fresh stop token without entering a target model row. */
    void publishFreshStop(int token);
    /**
     * @brief Emit a token before a target row consumes it.
     * @return Whether it stopped the request. Any other token is the anchor of the next transaction.
     */
    bool publishLeading(std::int32_t token);

    BufferArena &arena_;
    const int contextLimit_, draftLimit_, blockRows_, width_, targetSupport_; ///< blockRows_ also bounds a transaction's proposals.
    const DrafterMethod method_;
    const DeviceId device_;
    const std::span<const float> prefillLogits_;
    DSparkCPUCanonicalBinding binding_;
    const DSparkCPUCanonicalOperands view_;
    DSparkCPUExactTargetFamily target_;
    DSparkCPUAcceptedState state_;
    ComputeGraph greedyDraft_, compactDraft_;
    std::optional<Active> active_;
};
} // namespace llaminar2::deepseek4
