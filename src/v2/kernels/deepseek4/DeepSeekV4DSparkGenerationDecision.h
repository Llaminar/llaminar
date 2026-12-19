/**
 * @file DeepSeekV4DSparkGenerationDecision.h
 * @brief Resolve target verification and bonus sampling into one model-local commit receipt.
 *
 * This binds only transient outputs.  The native parent must join the target
 * banks and the accepted draft context before it consumes the receipt to
 * advance canonical request state. An un-emitted bonus is not an output row,
 * and an already-emitted leading correction is not emitted twice.
 */
#pragma once

#include "DeepSeekV4DSparkVerifierRandom.h"

#include <climits>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_DSPARK_DECISION_HD __host__ __device__ inline
#else
#define LLAMINAR_DSPARK_DECISION_HD inline
#endif

namespace llaminar2::deepseek4
{
/** @brief Target input slice produced by the selected native leaf, including its anchor. */
struct DSparkDecisionInputs
{
    const std::int32_t *tokens;
    int liveRows;
    int frontier;
};

/** @brief One freshly sampled next condition, or an exact carried correction. */
enum class DSparkNextCondition : std::uint8_t { Invalid, Terminal, FreshBonus, CarriedCorrection };

/** @brief Exact compact target law prepared for each of the selected target's logits rows. */
struct DSparkSeededCompactBoundary
{
    const std::int32_t *ids;
    const float *probabilities;
    const std::uint64_t *seed;
    int rowStride;
    int support;
    int liveRows;
    const int *activeSupport = nullptr; ///< Original device law; support still bounds its physical row.

    /** @return Bonus ID from the last accepted logit row, read only on the bonus branch. */
    [[nodiscard]] LLAMINAR_DSPARK_DECISION_HD int sample(int row, int position, int vocab) const noexcept
    {
        const int slots = activeSupport ? *activeSupport : support;
        if (!ids || !probabilities || !seed || row < 0 || row >= liveRows || slots <= 0 || slots > support ||
            support > rowStride || support > vocab)
            return -1;
        const auto first = static_cast<std::size_t>(row) * rowStride;
        const auto law = DSparkProbabilityRow::compact(ids + first, probabilities + first, slots, vocab);
        return sampleDSparkProbabilityRow(law, dsparkVerifierUniform(*seed, position, DSparkVerifierDrawPurpose::BoundarySample));
    }
};

/** @brief Native greedy target selections, in exact produced logit-row order. */
struct DSparkGreedyBoundary
{
    const std::int32_t *argmax;
    int liveRows;

    /** @return The existing native target argmax, never a stochastic approximation. */
    [[nodiscard]] LLAMINAR_DSPARK_DECISION_HD int sample(int row, int, int vocab) const noexcept
    {
        if (!argmax || row < 0 || row >= liveRows) return -1;
        const int id = argmax[row];
        return id >= 0 && id < vocab ? id : -1;
    }
};

/** @brief Checked acceptance/state and output facts. Only resolve() grants a valid receipt. */
class DSparkGenerationDecision
{
public:
    /** @brief An invalid placeholder, not a published plan. */
    LLAMINAR_DSPARK_DECISION_HD DSparkGenerationDecision() noexcept = default;

    /**
     * @brief Bind decisions to actual forward input bytes and materialize an optional next condition.
     * @param bounds Canonical controller's remaining output/context and stop policy for this transaction.
     * @param input Exact selected input slice that produced the compared target logits and pending banks.
     * @param decisions Native greedy or stochastic verification results, indexed in comparison order.
     * @param boundary Target sampling law including the final logit row. Not read on correction/termination.
     * @return Invalid on malformed evidence. No response bytes, banks or frontiers are mutated here.
     * A carried anchor at depth zero may commit one target row while emitting nothing. The next
     * condition is still correctly selected from that row, unless context is exhausted.
     */
    template <class Rows, class Boundary>
    [[nodiscard]] static LLAMINAR_DSPARK_DECISION_HD DSparkGenerationDecision resolve(
        DSparkPublicationBounds bounds, DSparkDecisionInputs input, Rows decisions, Boundary boundary) noexcept
    {
        if (!input.tokens || input.liveRows <= 0 || input.liveRows - 1 != bounds.proposals ||
            input.frontier < 0 || bounds.remainingContext <= 0 || input.liveRows > bounds.remainingContext ||
            bounds.remainingContext > INT_MAX - input.frontier || input.tokens[0] != bounds.anchor)
            return {};
        const auto plan = planDSparkPublication(bounds, decisions);
        if (plan.end == DSparkPublicationEnd::Invalid) return {};
        for (int i = 0; i < plan.accepted; ++i)
            if (input.tokens[i + 1] != decisions.read(i, bounds.vocab).token) return {};

        DSparkGenerationDecision result;
        result.plan_ = plan;
        result.frontier_ = input.frontier;
        result.width_ = input.liveRows;
        result.remaining_ = bounds.remainingOutputs;
        result.leading_ = bounds.anchorVisibility == DSparkAnchorVisibility::AlreadyEmitted ? 1 : 0;
        if (plan.end == DSparkPublicationEnd::CorrectionPending || plan.end == DSparkPublicationEnd::PauseWithCorrection)
        {
            result.next_ = DSparkNextCondition::CarriedCorrection;
            result.nextToken_ = plan.correction;
        }
        else if (plan.end == DSparkPublicationEnd::BonusRequired || plan.end == DSparkPublicationEnd::PauseWithBonus)
        {
            const int last = plan.targetRowsToCommit - 1;
            const int bonus = boundary.sample(last, input.frontier + last, bounds.vocab);
            if (bonus < 0 || bonus >= bounds.vocab) return {};
            result.next_ = DSparkNextCondition::FreshBonus;
            result.nextToken_ = bonus;
        }
        else
        {
            result.next_ = DSparkNextCondition::Terminal;
            const auto lastOutput = plan.correction >= 0 ? plan.correction : input.tokens[plan.targetRowsToCommit - 1];
            result.stopToken_ = dsparkIsStop(bounds, lastOutput);
        }
        return result;
    }

    /** @return Whether this describes a complete validated decision. */
    [[nodiscard]] LLAMINAR_DSPARK_DECISION_HD bool valid() const noexcept { return next_ != DSparkNextCondition::Invalid; }
    /** @return Whether a bonus is pending output, a correction is carried, or the request terminates. */
    [[nodiscard]] LLAMINAR_DSPARK_DECISION_HD DSparkNextCondition next() const noexcept { return next_; }
    /** @return Whether this window is complete but the original sequence has an authenticated next condition. */
    [[nodiscard]] LLAMINAR_DSPARK_DECISION_HD bool paused() const noexcept
    {
        return plan_.end == DSparkPublicationEnd::PauseWithCorrection || plan_.end == DSparkPublicationEnd::PauseWithBonus;
    }
    /** @return Next anchor or -1 on termination. A fresh bonus is not in this response append. */
    [[nodiscard]] LLAMINAR_DSPARK_DECISION_HD int nextToken() const noexcept { return nextToken_; }
    /** @return Whether termination saw a model stop token (not simply output or context exhaustion). */
    [[nodiscard]] LLAMINAR_DSPARK_DECISION_HD bool stoppedOnToken() const noexcept { return stopToken_; }
    /** @return First index of the actual emitted part in the selected input prefix. */
    [[nodiscard]] LLAMINAR_DSPARK_DECISION_HD int firstNewInputRow() const noexcept { return leading_; }
    /** @return Actual target frontier before either state writer, never another mutable frontier. */
    [[nodiscard]] LLAMINAR_DSPARK_DECISION_HD int originalFrontier() const noexcept { return frontier_; }
    /** @return Exact selected target width including its anchor. */
    [[nodiscard]] LLAMINAR_DSPARK_DECISION_HD int executedRows() const noexcept { return width_; }
    /** @return Original response budget, used to reject a stale or duplicate finalization. */
    [[nodiscard]] LLAMINAR_DSPARK_DECISION_HD int originalRemaining() const noexcept { return remaining_; }
    /** @return Exact prefix, correction and committed-state extents; no capacity is a work count. */
    [[nodiscard]] LLAMINAR_DSPARK_DECISION_HD const DSparkPublicationPlan &prefix() const noexcept { return plan_; }

private:
    DSparkPublicationPlan plan_{};
    DSparkNextCondition next_ = DSparkNextCondition::Invalid;
    int nextToken_ = -1;
    int leading_ = 0, frontier_ = -1, width_ = 0, remaining_ = 0;
    bool stopToken_ = false;
};

/** @brief Bind one exact native target leaf to the original request's decision inputs. */
struct DSparkCUDAGenerationDecisionArgs
{
    int contextLimit, vocab, width;
    const std::int32_t *targetInputRows; ///< Width published by the device selector; must equal this leaf.
    const std::int32_t *targetInputTokens;
    const std::int32_t *frontier;
    const std::int32_t *remainingOutputs;
    const std::int32_t *leadingOutputAlreadyEmitted;
    const std::int32_t *stopIds;
    int stopCount;
    DSparkGenerationDecision *receipt;  ///< Transient only; do not address durable target or response state.
    const DSparkBudgetBoundary *budgetBoundary = nullptr; ///< Stable device request policy, null for a definitive limit.
    const std::int32_t *activeStopCount = nullptr; ///< Original admitted request cursor, bounded by stopCount.
    std::int32_t *publicationCounts; ///< Dedicated device root [executed, accepted], never the selector word.
};

/** @brief Resolve one native seeded compact target decision on the original explicit stream. */
void runCUDADeepSeekV4DSparkDecide(const DSparkCUDAGenerationDecisionArgs &args,
    DSparkStochasticPublicationRows rows, DSparkSeededCompactBoundary boundary, void *exactStream);

/** @brief Resolve one native greedy target decision on the original explicit stream. */
void runCUDADeepSeekV4DSparkDecide(const DSparkCUDAGenerationDecisionArgs &args,
    DSparkGreedyPublicationRows rows, DSparkGreedyBoundary boundary, void *exactStream);
} // namespace llaminar2::deepseek4

#undef LLAMINAR_DSPARK_DECISION_HD
