/**
 * @file DeepSeekV4DSparkDepthPolicy.h
 * @brief Target verification width for a fixed DSpark draft block.
 *
 * The result is a transient launch selection, never an updated request
 * frontier or a second generation controller. The owning timeline supplies
 * every live bound; CUDA callers consume the raw confidence in place.
 */
#pragma once

#include "DeepSeekV4DSparkVerification.h"

#include <cfloat>
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_DSPARK_DEPTH_HD __host__ __device__ inline
#else
#define LLAMINAR_DSPARK_DEPTH_HD inline
#endif

namespace llaminar2::deepseek4
{
/** @brief Inclusive active-request interval and the explicitly requested proposal cap. */
struct DSparkDepthBand
{
    int firstBatch, lastBatch, depth;
};

/**
 * @brief Resolve a contiguous vLLM-style schedule; the final cap persists above its last interval.
 * @param bands Admitted table; may not be padded with absent rows or overlapping intervals.
 * @param count Number of complete intervals.
 * @param activeRequests Live requests, not allocator or graph capacity.
 * @param blockRows Exact checkpoint draft width.
 * @return Scheduled cap (zero is intentional anchor-only work) or -1 for an invalid table.
 */
[[nodiscard]] LLAMINAR_DSPARK_DEPTH_HD int dsparkScheduledDepth(
    const DSparkDepthBand *bands, int count, int activeRequests, int blockRows) noexcept
{
    if (!bands || count <= 0 || activeRequests <= 0 || blockRows <= 0) return -1;
    int previousEnd = 0, selected = -1;
    for (int i = 0; i < count; ++i)
    {
        const auto band = bands[i];
        if (band.firstBatch <= 0 || band.firstBatch - 1 != previousEnd || band.lastBatch < band.firstBatch ||
            band.depth < 0 || band.depth > blockRows) return -1;
        if (activeRequests >= band.firstBatch && activeRequests <= band.lastBatch) selected = band.depth;
        previousEnd = band.lastBatch;
    }
    return selected >= 0 ? selected : bands[count - 1].depth;
}

/** @brief Choose between the configured live maximum and confidence-pruned exact leaves. */
enum class DSparkVerificationDepthMode : unsigned char { Fixed, ConfidenceCost };

/** @brief Same pre-transaction facts used to establish the target input and response boundary. */
struct DSparkVerificationDepthInput
{
    int blockRows;          ///< Fixed draft rows (independent of how many comparisons the target runs).
    int scheduledCap;       ///< Explicit cap, possibly zero.
    int remainingContext;  ///< Uncommitted target input slots, including the anchor.
    int remainingOutputs;  ///< Wire-visible response tokens still permitted.
    DSparkAnchorVisibility anchorVisibility;
    bool anchorIsStop;     ///< True only for a token in the request's actual stop set.
    int remainingDraftPositions; ///< Original draft artifact's absolute RoPE extent minus the same frontier.
};

/** @brief Measured cold policy, published once for the exact participant and target context/policy bucket. */
struct DSparkVerificationPrice
{
    const std::uint64_t *transactionNanoseconds = nullptr; ///< K=0..maximum cap; includes the same fixed draft cost for each priced K.
    int entries = 0;
};

/** @brief Exact target shape: one anchor and the selected comparisons. */
struct DSparkVerificationDepth
{
    int proposals = -1;
    [[nodiscard]] LLAMINAR_DSPARK_DEPTH_HD bool valid() const noexcept { return proposals >= 0; }
    [[nodiscard]] LLAMINAR_DSPARK_DEPTH_HD int targetInputRows() const noexcept { return valid() ? proposals + 1 : 0; }
};

/** @return Exact feasible comparisons before consuming any draft outputs, or -1 on invalid request state. */
[[nodiscard]] LLAMINAR_DSPARK_DEPTH_HD int dsparkComparisonCapacity(DSparkVerificationDepthInput live) noexcept
{
    if (live.blockRows <= 0 || live.scheduledCap < 0 || live.scheduledCap > live.blockRows ||
        live.remainingContext <= 0 || live.remainingOutputs <= 0 || live.remainingDraftPositions < live.remainingContext ||
        (live.anchorVisibility != DSparkAnchorVisibility::PendingOutput &&
         live.anchorVisibility != DSparkAnchorVisibility::AlreadyEmitted)) return -1;
    // A fixed anchor/noise block never truncates its positions to the target
    // comparison width. A fitting target comparison is not sufficient when
    // the actual block would leave the original draft's positional domain.
    if (live.anchorIsStop || live.remainingDraftPositions < live.blockRows) return 0;
    int depth = live.scheduledCap;
    const int contextComparisons = live.remainingContext - 1;
    const int responseComparisons = live.remainingOutputs - (live.anchorVisibility == DSparkAnchorVisibility::PendingOutput ? 1 : 0);
    if (depth > contextComparisons) depth = contextComparisons;
    if (depth > responseComparisons) depth = responseComparisons;
    return depth;
}

/**
 * @brief Select the exact verification width before entering a retained target leaf.
 * @details The expected committed target progress at K is
 * 1 + sum_{j=1..K} prod_{i=1..j} sigmoid(confidence[i]). The anchor contributes
 * one consumed target input even when its response was already emitted by the
 * previous correction. Choose the most progress per measured transaction
 * nanosecond; ties use the smaller leaf. Confidence may change work, never
 * p/q probabilities, RNG purposes, or the boundary that decides commitment.
 *
 * The scan stops at the first proposal that does not raise progress per cost.
 * This is required for sampling, not a shortcut: confidence[j] depends only on
 * proposals realized before j, so whether proposal j is verified is fixed
 * before its own value matters. A maximum over the whole block would let the
 * value of proposal j decide, through later confidences, whether j itself is
 * tested, and the emitted token would no longer follow the target law.
 * @param mode Fixed or explicitly priced adaptive verification.
 * @param live Device/CPU controller limits for this one request.
 * @param rawConfidence Real Markov head logits of the fixed draft block (adaptive only).
 * @param price Exact measured curve published at admission, not inferred defaults.
 * @return Invalid on missing operands or stale budgets; never substitutes a fixed policy.
 */
[[nodiscard]] LLAMINAR_DSPARK_DEPTH_HD DSparkVerificationDepth chooseDSparkVerificationDepth(
    DSparkVerificationDepthMode mode, DSparkVerificationDepthInput live,
    const float *rawConfidence, DSparkVerificationPrice price) noexcept
{
    const int depth = dsparkComparisonCapacity(live);
    if (depth < 0 || (mode != DSparkVerificationDepthMode::Fixed && mode != DSparkVerificationDepthMode::ConfidenceCost)) return {};
    if (mode == DSparkVerificationDepthMode::Fixed) return {depth};
    // Price validation is not bypassed by a request tail. An unpriced adaptive
    // policy must fail instead of appearing to behave like fixed depth zero.
    if (!price.transactionNanoseconds || price.entries <= live.scheduledCap || (depth > 0 && !rawConfidence)) return {};
    const double costZero = static_cast<double>(price.transactionNanoseconds[0]);
    if (costZero == 0.0) return {};
    int best = 0;
    double bestProgress = 1.0, bestCost = costZero;
    double survival = 1.0, progress = 1.0;
    for (int j = 0; j < depth; ++j)
    {
        const double cost = static_cast<double>(price.transactionNanoseconds[j + 1]);
        const double c = rawConfidence[j];
        if (cost == 0.0 || !(c >= -FLT_MAX && c <= FLT_MAX)) return {};
        // Evaluate sigmoid without overflow for legitimate, saturated logits.
        const double e = exp(-fabs(c));
        survival *= c < 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e);
        progress += survival;
        if (!(progress / cost > bestProgress / bestCost)) break;
        bestCost = cost;
        bestProgress = progress;
        best = j + 1;
    }
    return {best};
}

/**
 * @brief Exact mathematical upper bound on the verification depth selectable by chooseDSparkVerificationDepth.
 * @details Since 1 >= s_0 >= s_1 >= ... >= s_j >= 0, progress(j) = 1 + sum_{i<j} s_i >= (j + 1) * s_j,
 *          so progress(j + 1) / progress(j) <= (j + 2) / (j + 1). Therefore, whenever
 *          (j + 1) * cost[j + 1] > (j + 2) * cost[j] (with a conservative rounding margin), no finite
 *          confidence vector can ever select depth > j. Returning max(1, firstUnreachable) when capacity >= 1
 *          preserves confidence[0] finiteness validation while enabling Track 113 exact terminal-layer dead-row
 *          trimming before layer L-1 runs.
 */
[[nodiscard]] LLAMINAR_DSPARK_DEPTH_HD int dsparkMaxFeasibleDepth(
    DSparkVerificationDepthMode mode, int capacity, DSparkVerificationPrice price) noexcept
{
    if (capacity <= 0) return 0;
    if (mode != DSparkVerificationDepthMode::ConfidenceCost || !price.transactionNanoseconds || price.entries <= capacity)
        return capacity;
    const double cost0 = static_cast<double>(price.transactionNanoseconds[0]);
    if (!(cost0 > 0.0)) return capacity;
    for (int j = 0; j < capacity; ++j)
    {
        const double cj = static_cast<double>(price.transactionNanoseconds[j]);
        const double cj1 = static_cast<double>(price.transactionNanoseconds[j + 1]);
        if (!(cj > 0.0) || !(cj1 > 0.0)) return capacity;
        if (static_cast<double>(j + 1) * cj1 > static_cast<double>(j + 2) * cj * (1.0 + 1e-12))
            return j > 0 ? j : 1;
    }
    return capacity;
}

/** @brief Exact target forward's transient INT32 roots, never aliases of draft bootstrap or proposals. */
struct DSparkTargetInputRows
{
    const std::int32_t *proposals; ///< Real ordered draft tokens; only selected rows are read.
    std::int32_t *tokens;          ///< Shape [max selected comparisons + 1], beginning with the anchor.
    std::int32_t *positions;       ///< Same geometry; original controller frontier plus each input's row ordinal.
    int capacityRows;              ///< Admitted physical rows in each output root; never the live dispatch extent.
};

/**
 * @brief Publish the realized target input slice for a valid selected width.
 * @param selection Exact decision from the original scheduler.
 * @param frontier First uncommitted target input position.
 * @param anchor Real target condition, whether pending response output or a carried correction.
 * @param contextLimit Original admitted target capacity, not the draft RoPE envelope.
 * @param vocab Authenticated shared vocabulary.
 * @param rows Borrowed non-aliasing arena roots, sized for the admitted selector family.
 * @return False without writing anything for invalid controls or proposal IDs.
 * @details Build only the selected prefix. In particular do not read a proposal
 * when the selected transaction consumes only the anchor.
 */
[[nodiscard]] LLAMINAR_DSPARK_DEPTH_HD bool publishDSparkTargetInputRows(
    DSparkVerificationDepth selection, int frontier, int anchor, int contextLimit, int vocab, DSparkTargetInputRows rows) noexcept
{
    if (!selection.valid() || frontier < 0 || frontier >= contextLimit ||
        selection.proposals >= contextLimit - frontier || selection.proposals >= rows.capacityRows ||
        anchor < 0 || anchor >= vocab ||
        !rows.tokens || !rows.positions || rows.tokens == rows.positions || rows.proposals == rows.tokens ||
        rows.proposals == rows.positions || (selection.proposals > 0 && !rows.proposals))
        return false;
    for (int i = 0; i < selection.proposals; ++i)
        if (const int token = rows.proposals[i]; token < 0 || token >= vocab) return false;
    rows.tokens[0] = anchor;
    rows.positions[0] = frontier;
    for (int i = 0; i < selection.proposals; ++i)
    {
        rows.tokens[i + 1] = rows.proposals[i];
        rows.positions[i + 1] = frontier + i + 1;
    }
    return true;
}

/** @brief Preallocated CUDA selector views into the original request receipt, schedule and confidence row. */
struct DSparkCUDAVerificationDepthArgs
{
    DSparkVerificationDepthMode mode;
    int blockRows;
    int contextLimit;      ///< Admitted target context, not a draft allocation extent.
    int draftContextLimit; ///< Exact original authenticated draft positional limit.
    int vocab;
    const DSparkDepthBand *bands;
    int bandCount;
    const std::int32_t *activeRequests;
    const std::int32_t *frontier;
    const std::int32_t *remainingOutputs;
    const std::int32_t *anchor;
    const std::int32_t *leadingOutputAlreadyEmitted; ///< Original controller's canonical 0/1 word.
    const std::int32_t *stopIds;
    int stopCount;
    const float *confidence;
    DSparkVerificationPrice price;
    std::int32_t *targetInputRows; ///< Exact retained leaf selector, published after the target operand slice.
    DSparkTargetInputRows input;   ///< Transient target operands, prepared on the same controller edge.
    std::uint32_t *exactWidthPredicates; ///< One native predicate per admitted child, indexed by width minus one.
    const std::int32_t *activeStopCount = nullptr; ///< Original admitted request cursor, bounded by stopCount.
    /// Bound only when a commit also proposes the next transaction: a completed window then selects no draft and width 0.
    const std::int32_t *requestComplete = nullptr;
};

/**
 * @brief Publish exact verifier operands and width on the controller's original CUDA stream.
 * @param args Existing immutable geometry and device-resident request/control views.
 * @param exactStream Required original stream of this bounded control edge.
 * @details The resident controller consumes the selected shape; the host never
 * reads it back and never chooses a verifier graph from it.
 */
void runCUDADeepSeekV4DSparkSelectDepth(const DSparkCUDAVerificationDepthArgs &args, void *exactStream);

/**
 * @brief Publish whether a full proposal block can contribute at least one valid comparison.
 * @details Run before the draft graph. Neither this publisher nor a zero-width
 * target selection reads draft outputs. The original controller and admitted
 * schedule are identical to the downstream selection's inputs.
 */
void runCUDADeepSeekV4DSparkGateDraft(const DSparkCUDAVerificationDepthArgs &args,
    std::uint32_t *draftPredicate, void *exactStream);

/**
 * @brief End a generation loop whose tensor-parallel domain was cancelled.
 * @param abortWord Communicator abort word; nonzero after any member failed.
 * @param controllerOk Health word of this member's generation controller; cleared on abort and never set.
 * @param exactStream Required original stream of this control edge.
 * @details Recorded after the response of each transaction. A cancelled sum returns without data, so the loop must not
 * start another transaction. The window then ends as unhealthy.
 */
void runCUDADeepSeekV4DSparkStopOnAbort(const volatile std::uint32_t *abortWord, std::int32_t *controllerOk, void *exactStream);
} // namespace llaminar2::deepseek4

#undef LLAMINAR_DSPARK_DEPTH_HD
