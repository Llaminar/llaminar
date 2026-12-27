/**
 * @file DeepSeekV4DSparkStatePublication.h
 * @brief Publish accepted work and finalize one canonical DSpark response transaction.
 *
 * The decision receipt is immutable once published. The selected verifier does
 * not own any committed state. First schedule exactly the accepted target rows
 * and the matching draft-context leaf. Then let the original cache advance its
 * frontier after both writers join. Only that joined frontier permits the
 * response update, including legitimate state progress without a new token.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4DSparkPenalties.h"
#include "DeepSeekV4DSparkGenerationDecision.h"

#include <climits>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_DSPARK_PUBLISH_HD __host__ __device__ inline
#else
#define LLAMINAR_DSPARK_PUBLISH_HD inline
#endif

namespace llaminar2::deepseek4
{
/** @brief Transient work outputs consumed by the consistent target and draft-context graph edges. */
struct DSparkCommitWork
{
    std::int32_t *acceptedRows;
    std::uint32_t *contextPredicates; ///< One word per admitted exact context width, not per target branch.
    int admittedWidths;
};

/**
 * @brief Seal the accepted state extent without writing any committed bytes.
 * @param decision Original exact-width target decision receipt.
 * @param work Borrowed disjoint native intervals with stable graph lifetime.
 * @return False without writing if the accepted input would exceed the admitted context family.
 */
[[nodiscard]] LLAMINAR_DSPARK_PUBLISH_HD bool scheduleDSparkAcceptedState(
    const DSparkGenerationDecision &decision, DSparkCommitWork work) noexcept
{
    const int accepted = decision.prefix().targetRowsToCommit;
    if (!decision.valid() || !work.acceptedRows || !work.contextPredicates ||
        accepted <= 0 || accepted > decision.executedRows() || accepted > work.admittedWidths)
        return false;
    for (int i = 0; i < work.admittedWidths; ++i)
        work.contextPredicates[i] = (i == accepted - 1) ? 1u : 0u;
    *work.acceptedRows = accepted;
    return true;
}

/** @brief Exact request-owned response/control and next-anchor destinations, never another live ledger. */
struct DSparkResponsePublication
{
    std::int32_t *control;        ///< The original public device/host generation controller row.
    std::int32_t *response;       ///< Request-local response token storage (not a verifier output row).
    std::int32_t *anchor;         ///< Sole live next condition on the original timeline.
    int responseCapacity, vocab;
    /// Bound only by a generation loop: a publication window ends once it cannot hold another whole transaction.
    const DSparkBudgetBoundary *boundary = nullptr;
    int transactionOutputs = 0; ///< Most outputs of one transaction: its anchor and every proposal.
};

/** @brief Which producer can publish the first resumable response condition. */
enum class DSparkWindowOrigin : std::uint8_t { NativeTransactions, MayStartWithAuthoredForce };

/** @return Whether this original response is paused with an authenticated pending condition. */
[[nodiscard]] LLAMINAR_DSPARK_PUBLISH_HD bool dsparkPublicationWindowCanContinue(DSparkResponsePublication output,
    DSparkWindowOrigin origin = DSparkWindowOrigin::NativeTransactions) noexcept
{
    using namespace sampling_math;
    const auto *const c = output.control;
    if (!c || !output.response || !output.anchor || output.responseCapacity <= 0 ||
        *output.anchor < 0 || *output.anchor >= output.vocab ||
        c[kDeviceGenerationControlOk] != 1 || c[kDeviceGenerationControlRequestComplete] != 1 ||
        c[kDeviceGenerationControlModelStopped] != 0 || c[kDeviceGenerationControlRemainingTokenCount] != 0 ||
        c[kDeviceGenerationControlErrorCode] != static_cast<int>(DeviceGenerationError::None) ||
        c[kDeviceGenerationControlTransactionCommitBudget] != 0)
        return false;
    const int existing = c[kDeviceGenerationControlResponseTokenCount];
    const int carried = c[kDeviceGenerationControlNextLeadingCommittedOutputCount];
    const int transactions = c[kDeviceGenerationControlTransactionCount];
    // A force-before-decode can publish an already emitted leading
    // condition without running or inventing a verifier transaction.
    const bool ready = transactions > 0 || (transactions == 0 && carried == 1 && existing > 0 &&
        origin == DSparkWindowOrigin::MayStartWithAuthoredForce &&
        c[kDeviceGenerationControlPublishedStateCommitCount] == existing - 1);
    return ready && existing > 0 && existing <= output.responseCapacity &&
        (carried == 0 || (carried == 1 && output.response[existing - 1] == *output.anchor));
}

/**
 * @brief Rearm the original response controller after a temporary window.
 * @param output Original control, output buffer and anchor from the same live request.
 * @param budget Immutable positive output budget of the next window, not unused capacity.
 * @return True only from a successfully paused epoch; no bytes change on rejection.
 * @details The canonical response remains append-only across windows: the caller
 * consumes the newly published interval, never resets the response cursor. This
 * preserves the provenance of a carried correction at the last output position.
 * A reset/cancellation must retire the original request, not rearm this view.
 */
[[nodiscard]] LLAMINAR_DSPARK_PUBLISH_HD bool resumeDSparkPublicationWindow(
    DSparkResponsePublication output, int budget, DSparkWindowOrigin origin = DSparkWindowOrigin::NativeTransactions) noexcept
{
    using namespace sampling_math;
    if (!dsparkPublicationWindowCanContinue(output, origin) || budget <= 0 ||
        budget > output.responseCapacity - output.control[kDeviceGenerationControlResponseTokenCount])
        return false;
    output.control[kDeviceGenerationControlRemainingTokenCount] = budget;
    output.control[kDeviceGenerationControlRequestComplete] = 0;
    return true;
}

/** @return True when an observed nonnegative contribution can be added without overflow. */
[[nodiscard]] LLAMINAR_DSPARK_PUBLISH_HD bool dsparkCountCanAdvance(int count, int increase) noexcept
{
    return count >= 0 && increase >= 0 && increase <= INT_MAX - count;
}

/**
 * @brief Publish the actual response delta after the original cache's joined state frontier.
 * @param decision Device/host receipt from the original target/draft history.
 * @param targetTokens Still-resident input tokens used by its exact target leaf.
 * @param committedFrontier Authoritative post-commit cache frontier, never advanced here.
 * @param output Existing canonical control row, response buffer and anchor word.
 * @return True after exactly one valid append or state-only advance. On failure
 * the canonical request is failed without changing response bytes/anchor/counters.
 *
 * A publication window only says when the caller wants to see tokens. If it cut
 * a transaction short, the next draws would belong to other positions and a
 * seeded request would answer differently when it is streamed. The window
 * therefore ends early instead; only the request's own limit cuts a transaction.
 *
 * This function has no knowledge of the common autoregressive learner. DSpark
 * depth uses its checkpoint confidence and measured cost; only actual work and
 * current request counters are published here, never a fake depth observation.
 */
[[nodiscard]] LLAMINAR_DSPARK_PUBLISH_HD bool finalizeDSparkResponse(
    const DSparkGenerationDecision &decision, const std::int32_t *targetTokens,
    int committedFrontier, DSparkResponsePublication output) noexcept
{
    using namespace sampling_math;
    auto *const c = output.control;
    if (!c || !output.response || !output.anchor || output.responseCapacity <= 0 || output.vocab <= 0)
        return fail_device_generation_control(c, DeviceGenerationError::InvalidController);
    if (c[kDeviceGenerationControlOk] != 1) return false;
    if (!decision.valid() || !targetTokens || c[kDeviceGenerationControlRequestComplete] != 0)
        return fail_device_generation_control(c, DeviceGenerationError::InvalidCompactOutcome);
    const auto &p = decision.prefix();
    const int width = decision.executedRows(), leading = decision.firstNewInputRow();
    const int remaining = c[kDeviceGenerationControlRemainingTokenCount];
    const int existing = c[kDeviceGenerationControlResponseTokenCount];
    const int next = decision.nextToken();
    const bool terminal = decision.next() == DSparkNextCondition::Terminal;
    const bool paused = decision.paused();
    const bool carried = decision.next() == DSparkNextCondition::CarriedCorrection;
    if (leading < 0 || leading > 1 || leading != c[kDeviceGenerationControlNextLeadingCommittedOutputCount])
        return fail_device_generation_control(c, DeviceGenerationError::LeadingCommittedRowMismatch);
    if (decision.originalFrontier() < 0 || p.targetRowsToCommit > INT_MAX - decision.originalFrontier() ||
        p.targetRowsToCommit <= 0 || p.targetRowsToCommit > width || p.accepted != p.targetRowsToCommit - 1 ||
        committedFrontier != decision.originalFrontier() + p.targetRowsToCommit || p.consumedDecisions >= width)
        return fail_device_generation_control(c, DeviceGenerationError::InvalidPublicationMetadata);
    if ((terminal && next != -1) || (!terminal && (next < 0 || next >= output.vocab)) ||
        (carried && next != p.correction) || p.correction < -1 || p.correction >= output.vocab ||
        p.emitted != p.targetRowsToCommit - leading + (p.correction >= 0 ? 1 : 0) ||
        *output.anchor != targetTokens[0])
        return fail_device_generation_control(c, DeviceGenerationError::InvalidCompactOutcome);
    if (remaining <= 0 || remaining != decision.originalRemaining() || p.emitted < 0 || p.emitted > remaining ||
        (paused && p.emitted != remaining) || (!terminal && !paused && p.emitted == remaining))
        return fail_device_generation_control(c, DeviceGenerationError::ResponseBudgetExceeded);
    if (existing < leading || existing > output.responseCapacity || p.emitted > output.responseCapacity - existing)
        return fail_device_generation_control(c, DeviceGenerationError::ResponseCapacityExceeded);
    if (leading && output.response[existing - 1] != targetTokens[0])
        return fail_device_generation_control(c, DeviceGenerationError::LeadingCommittedRowMismatch);
    for (int i = 0; i < p.targetRowsToCommit; ++i)
        if (targetTokens[i] < 0 || targetTokens[i] >= output.vocab)
            return fail_device_generation_control(c, DeviceGenerationError::InvalidCompactOutcome);
    const int rejected = p.correction >= 0 ? 1 : 0;
    const int consumed = p.consumedDecisions + 1; // Include the real anchor even when already emitted.
    struct Counter { DeviceGenerationControlIndex index; int delta; };
    const Counter increments[]{{kDeviceGenerationControlTransactionCount, 1},
        {kDeviceGenerationControlAcceptedSpeculativeTokenCount, p.accepted},
        {kDeviceGenerationControlRejectedTransactionCount, rejected},
        {kDeviceGenerationControlConsumedVerifierRowCount, consumed},
        {kDeviceGenerationControlPublishedStateCommitCount, p.targetRowsToCommit},
        {kDeviceGenerationControlAttemptedDraftTokenCount, width - 1},
        {kDeviceGenerationControlVerifierTokenCount, width}};
    for (const auto &count : increments)
        if (!dsparkCountCanAdvance(c[count.index], count.delta))
            return fail_device_generation_control(c, DeviceGenerationError::InvalidVerifierCounts);

    // Only the accepted prefix is state-visible. The possibly emitted
    // correction is not a target state row; a fresh bonus is not an output.
    for (int i = leading; i < p.targetRowsToCommit; ++i) output.response[existing + i - leading] = targetTokens[i];
    if (rejected) output.response[existing + p.emitted - 1] = p.correction;
    *output.anchor = next;
    c[kDeviceGenerationControlResponseTokenCount] = existing + p.emitted;
    c[kDeviceGenerationControlRemainingTokenCount] = remaining - p.emitted;
    c[kDeviceGenerationControlModelStopped] = decision.stoppedOnToken() ? 1 : 0;
    c[kDeviceGenerationControlNextLeadingCommittedOutputCount] = carried ? 1 : 0;
    c[kDeviceGenerationControlTransactionCommitBudget] = 0;
    c[kDeviceGenerationControlCurrentDraftDepth] = width - 1;
    c[kDeviceGenerationControlActiveVerifierRowCount] = width;
    c[kDeviceGenerationControlLastTransactionDraftDepth] = width - 1;
    c[kDeviceGenerationControlLastTransactionEmittedTokenCount] = p.emitted;
    for (const auto &count : increments) c[count.index] += count.delta;
    // An already emitted anchor leaves one more output for proposals.
    const bool full = !terminal && !paused && output.boundary && *output.boundary == DSparkBudgetBoundary::PublicationWindow &&
        remaining - p.emitted + (carried ? 1 : 0) < output.transactionOutputs;
    if (full) c[kDeviceGenerationControlRemainingTokenCount] = 0;
    // The parent retires at either boundary. Only a pause retains an anchor
    // with an exhausted output budget; a real terminal invalidates it.
    c[kDeviceGenerationControlRequestComplete] = terminal || paused || full ? 1 : 0;
    return true;
}

/** @brief Enqueue bounded transient commit scheduling on the exact CUDA producer/consumer timeline. */
void runCUDADeepSeekV4DSparkScheduleAcceptedState(const DSparkGenerationDecision *decision, DSparkCommitWork work, void *exactStream);

/**
 * @brief Enqueue the sole response update ordered after the original CUDA cache-frontier publisher.
 * @param history If bound and enabled for the request, it receives every token that this round adds to the response.
 */
void runCUDADeepSeekV4DSparkFinalizeResponse(const DSparkGenerationDecision *decision, const std::int32_t *targetTokens,
    const std::int32_t *committedFrontier, DSparkResponsePublication output, void *exactStream, DSparkPenaltyHistory history = {});
} // namespace llaminar2::deepseek4

#undef LLAMINAR_DSPARK_PUBLISH_HD
