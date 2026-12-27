/**
 * @file CUDADeepSeekV4DSparkCompactVerifier.cu
 * @brief Participant-local p/q verification on the exact retained live leaf.
 *
 * No accepted state or RNG cursor is published here. Comparison CTA count is
 * the selected leaf's actual number of pairs. Shared scratch can retain the
 * admitted support capacity, but only live slots feed the ordered residual CDF.
 */
#include "backends/ExplicitGPUStream.h"
#include "execution/mtp/MTPVerifierOutcomeGraph.h"
#include "kernels/deepseek4/DeepSeekV4DSparkCompactVerifier.h"
#include "kernels/deepseek4/DeepSeekV4DSparkStatePublication.h"
#include "kernels/deepseek4/DeepSeekV4DSparkVerifierRandom.h"
#include "kernels/deepseek4/DeepSeekV4DSparkDepthPolicy.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4
{
namespace
{
/** @brief Production draws are immutable functions of original request position. */
struct SeededVerificationDraws
{
    DSparkSeededVerifierControl control;
    /** @return True when both original device authorities are bound. */
    bool bound() const noexcept { return control.seed && control.originalFrontier; }
    /** @return Acceptance and residual thresholds for this exact input position. */
    __device__ DSparkVerificationDraws at(int row) const noexcept
    { return dsparkVerifierDraws(*control.seed, *control.originalFrontier, row); }
};

/** @brief A diagnostic literal trace takes the same arithmetic and launch path. */
struct RecordedVerificationDraws
{
    const DSparkVerificationDraws *rows;
    /** @return Whether recorded operands exist for a positive live prefix. */
    bool bound() const noexcept { return rows != nullptr; }
    /** @return The independent thresholds escrowed in the recorded tape. */
    __device__ DSparkVerificationDraws at(int row) const noexcept { return rows[row]; }
};

/** @brief One live pair per block; parallelize residual support matching, not summation order. */
template <class DrawSource>
__global__ void verifyCompactRows(DSparkCompactVerifyArgs a, DrawSource source)
{
    const unsigned row = blockIdx.x, slot = threadIdx.x;
    const int pWidth = a.target.activeWidth ? *a.target.activeWidth : a.target.width;
    const int qWidth = a.draft.activeWidth ? *a.draft.activeWidth : a.draft.width;
    if (pWidth <= 0 || pWidth > a.target.width || qWidth <= 0 || qWidth > a.draft.width) __trap();
    extern __shared__ double residual[];
    // Scratch/pitch are retained. Slots excluded by the current request law
    // never contribute to normalization, support matching or the CDF.
    auto *p = reinterpret_cast<float *>(residual + a.target.width);
    auto *q = p + a.target.width;
    auto *pIds = reinterpret_cast<std::int32_t *>(q + a.draft.width);
    auto *qIds = pIds + a.target.width;
    const auto pOffset = static_cast<std::size_t>(row) * (a.target.rowStride ? a.target.rowStride : a.target.width) + slot;
    const auto qOffset = static_cast<std::size_t>(row) * (a.draft.rowStride ? a.draft.rowStride : a.draft.width) + slot;
    if (slot < static_cast<unsigned>(pWidth)) { p[slot] = a.target.probability[pOffset]; pIds[slot] = a.target.ids[pOffset]; }
    if (slot < static_cast<unsigned>(qWidth)) { q[slot] = a.draft.probability[qOffset]; qIds[slot] = a.draft.ids[qOffset]; }
    __syncthreads();
    const auto target = DSparkProbabilityRow::compact(pIds, p, pWidth, a.vocab);
    const auto draft = DSparkProbabilityRow::compact(qIds, q, qWidth, a.vocab);
    __shared__ double totals[3];
    __shared__ bool reject;
    DSparkVerificationDraws draws{};
    if (slot == 0)
    {
        const auto token = a.proposal[row];
        draws = source.at(static_cast<int>(row));
        const auto law = compareDSparkProbabilityRows(target, draft, token, draws);
        reject = law.valid() && !(draws.accept < law.accept);
        if (reject)
        {
            totals[0] = law.pMass;
            totals[1] = law.qMass;
            totals[2] = law.accept;
        }
        else a.decisions[row] = law.valid() ? DSparkVerificationRow{DSparkVerificationDecision::Accepted, token, law.accept}
                                            : DSparkVerificationRow{};
    }
    __syncthreads();
    if (!reject) return;
    if (slot < static_cast<unsigned>(pWidth)) residual[slot] = dsparkResidualMass(target, totals[0], draft, totals[1], slot);
    __syncthreads();
    if (slot == 0)
    {
        // Both walks follow the source p sampler order exactly. A different
        // summation tree moves CDF boundaries even with identical input mass.
        double total = 0.0, prefix = 0.0;
        for (int i = 0; i < pWidth; ++i) total += residual[i];
        const double cut = draws.residual * total;
        DSparkVerificationRow result;
        for (int i = 0; i < pWidth; ++i)
        {
            if (!(residual[i] > 0.0)) continue;
            prefix += residual[i];
            if (cut < prefix)
            {
                result = {DSparkVerificationDecision::Corrected, pIds[i], totals[2]};
                break;
            }
        }
        a.decisions[row] = result;
    }
}

/** @brief Literal and position-keyed replays share the production launch and numerical path. */
template <class DrawSource>
void launchCompactVerifier(const DSparkCompactVerifyArgs &a, DrawSource source, void *stream)
{
    const auto native = reinterpret_cast<cudaStream_t>(ExplicitGPUStream(stream).get());
    const auto valid = [&](const DSparkCompactTable &t) {
        return t.width > 0 && t.width <= a.vocab && t.width <= sampling_math::kMaxTopK &&
            (t.rowStride == 0 || t.rowStride >= t.width);
    };
    if (a.rows < 0 || !valid(a.target) || !valid(a.draft))
        throw std::invalid_argument("DeepSeek-V4 DSpark invalid compact verifier shape");
    if (a.rows == 0) return;
    if (!a.proposal || !source.bound() || !a.decisions || !a.draft.ids || !a.draft.probability || !a.target.ids || !a.target.probability)
        throw std::invalid_argument("DeepSeek-V4 DSpark compact verifier lost its live device operands");
    const unsigned width = (static_cast<unsigned>(std::max(a.target.width, a.draft.width)) + 31u) & ~31u;
    const auto shared = sizeof(double) * a.target.width + (sizeof(float) + sizeof(std::int32_t)) * (a.target.width + a.draft.width);
    verifyCompactRows<<<a.rows, width, shared, native>>>(a, source);
    if (const auto status = cudaGetLastError(); status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 DSpark compact verifier launch failed: ") + cudaGetErrorString(status));
}
/** @brief Resolve one exact target leaf; sample a bonus only on a live full-acceptance boundary. */
template <class Rows, class Boundary>
__global__ void resolveTargetDecision(DSparkCUDAGenerationDecisionArgs a, Rows rows, Boundary boundary)
{
    const int frontier = *a.frontier, leading = *a.leadingOutputAlreadyEmitted;
    if (*a.targetInputRows != a.width || frontier < 0 || frontier >= a.contextLimit || (leading != 0 && leading != 1))
        __trap();
    const int stops = a.activeStopCount ? *a.activeStopCount : a.stopCount;
    if (stops < 0 || stops > a.stopCount) __trap();
    const auto decision = DSparkGenerationDecision::resolve({.anchor = a.targetInputTokens[0],
        .anchorVisibility = leading ? DSparkAnchorVisibility::AlreadyEmitted : DSparkAnchorVisibility::PendingOutput,
        .remainingOutputs = *a.remainingOutputs, .remainingContext = a.contextLimit - frontier, .vocab = a.vocab,
        .proposals = a.width - 1, .stopTokens = a.stopIds, .stopCount = stops,
        .budgetBoundary = a.budgetBoundary ? *a.budgetBoundary : DSparkBudgetBoundary::Terminal},
        {a.targetInputTokens, a.width, frontier}, rows, boundary);
    if (!decision.valid()) __trap();
    *a.receipt = decision;
    a.publicationCounts[0] = decision.executedRows();
    a.publicationCounts[1] = decision.prefix().targetRowsToCommit;
}

/** @brief Admit one bounded control launch; the result never aliases committed state. */
template <class Rows, class Boundary>
void launchDecision(const DSparkCUDAGenerationDecisionArgs &a, Rows rows, Boundary boundary, void *stream)
{
    const auto native = reinterpret_cast<cudaStream_t>(ExplicitGPUStream(stream).get());
    if (a.width <= 0 || a.width > a.contextLimit || a.vocab <= 0 || !a.targetInputRows || !a.targetInputTokens ||
        !a.frontier || !a.remainingOutputs || !a.leadingOutputAlreadyEmitted || a.stopCount < 0 ||
        (a.stopCount && !a.stopIds) || !a.receipt || !a.publicationCounts || boundary.liveRows != a.width || (a.width > 1 && !rows.bound()))
        throw std::invalid_argument("DeepSeek-V4 DSpark decision needs a complete exact target leaf");
    const auto overlaps = [](const void *a, std::size_t n, const void *b, std::size_t m) {
        const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
        return x <= y ? y - x < n : x - y < m;
    };
    constexpr auto bytes = 2 * sizeof(std::int32_t);
    if (reinterpret_cast<std::uintptr_t>(a.publicationCounts) % alignof(std::int32_t) ||
        overlaps(a.publicationCounts, bytes, a.receipt, sizeof(*a.receipt)) ||
        overlaps(a.publicationCounts, bytes, a.targetInputRows, sizeof(*a.targetInputRows)) ||
        overlaps(a.publicationCounts, bytes, a.frontier, sizeof(*a.frontier)))
        throw std::invalid_argument("DeepSeek-V4 DSpark decision needs a disjoint accepted-count root");
    resolveTargetDecision<<<1, 1, 0, native>>>(a, rows, boundary);
    if (const auto status = cudaGetLastError(); status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 DSpark decision launch failed: ") + cudaGetErrorString(status));
}
/** @brief Publish the response only after observing the joined cache frontier. */
__global__ void finalizeResponse(const DSparkGenerationDecision *decision, const std::int32_t *targetTokens,
    const std::int32_t *committedFrontier, DSparkResponsePublication output, DSparkPenaltyHistory history)
{
    using namespace sampling_math;
    const int before = output.control[kDeviceGenerationControlResponseTokenCount];
    if (!finalizeDSparkResponse(*decision, targetTokens, *committedFrontier, output) || !history.counts || !history.policy || !history.policy->enabled) return;
    for (int i = before, end = output.control[kDeviceGenerationControlResponseTokenCount]; i < end; ++i)
    {
        auto &count = history.counts[output.response[i]];
        if (!TokenPenaltyHistory::canIncrement(count)) __trap();
        ++count;
    }
    // A carried correction is the next anchor and has just been counted.
    history.policy->first_token_already_in_history = output.control[kDeviceGenerationControlNextLeadingCommittedOutputCount];
}
/** @brief Report CUDA submission failure on the original timeline. */
void verifyLaunch(const char *role)
{
    if (const auto status = cudaGetLastError(); status != cudaSuccess)
        throw std::runtime_error(std::string(role) + ": " + cudaGetErrorString(status));
}

/** @brief Check two native intervals without overflowing pointer arithmetic. */
bool nativeRangesOverlap(const void *p, std::size_t n, const void *q, std::size_t m)
{
    const auto a = reinterpret_cast<std::uintptr_t>(p), b = reinterpret_cast<std::uintptr_t>(q);
    return n && m && (a <= b ? b - a < n : a - b < m);
}

/** @return Exact admitted stop extent; a corrupted bound is a fatal protocol error, never a clamp. */
__device__ __forceinline__ int liveStopCount(int capacity, const std::int32_t *published)
{
    const int count = published ? *published : capacity;
    if (count < 0 || count > capacity) __trap();
    return count;
}

/** @brief Read the same width/stop controls before drafting and after genuine draft confidence is ready. */
__device__ DSparkVerificationDepthInput originalDepthInput(const DSparkCUDAVerificationDepthArgs &a, int frontier, int anchor)
{
    const int carried = *a.leadingOutputAlreadyEmitted;
    if (frontier < 0 || frontier >= a.contextLimit || anchor < 0 || anchor >= a.vocab || (carried != 0 && carried != 1))
        __trap();
    bool stop = false;
    const int count = liveStopCount(a.stopCount, a.activeStopCount);
    for (int i = 0; i < count; ++i)
        if (a.stopIds[i] == anchor) stop = true;
    const int cap = dsparkScheduledDepth(a.bands, a.bandCount, *a.activeRequests, a.blockRows);
    // The full fixed drafter and the admitted target family may differ in width.
    // Reject a misbound schedule even on a tail that happens to shrink it.
    if (cap < 0 || cap >= a.input.capacityRows) __trap();
    return {.blockRows = a.blockRows, .scheduledCap = cap,
        .remainingContext = a.contextLimit - frontier, .remainingOutputs = *a.remainingOutputs,
        .anchorVisibility = carried ? DSparkAnchorVisibility::AlreadyEmitted : DSparkAnchorVisibility::PendingOutput,
        .anchorIsStop = stop, .remainingDraftPositions = a.draftContextLimit - frontier};
}

/** @brief Bound control work only: skip the entire fixed block if no proposal can ever be consumed. */
__global__ void gateDraftBlock(DSparkCUDAVerificationDepthArgs a, std::uint32_t *predicate)
{
    if (a.requestComplete && *a.requestComplete)
    {
        *predicate = 0u;
        return;
    }
    const auto live = originalDepthInput(a, *a.frontier, *a.anchor);
    const int possible = dsparkComparisonCapacity(live);
    if (possible < 0) __trap();
    *predicate = possible > 0 ? 1u : 0u;
}

/** @brief Bound control work only: a cancelled domain runs no further transaction. */
__global__ void stopOnAbort(const volatile std::uint32_t *abortWord, std::int32_t *controllerOk)
{
    std::uint32_t aborted;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(aborted) : "l"(abortWord) : "memory");
    if (aborted) *controllerOk = 0;
}

/** @brief Bound control work only: read the real proposal confidence and select one exact target leaf. */
__global__ void selectTargetDepth(DSparkCUDAVerificationDepthArgs a)
{
    if (a.requestComplete && *a.requestComplete)
    {
        for (int child = 0; child < a.input.capacityRows; ++child) a.exactWidthPredicates[child] = 0u;
        *a.targetInputRows = 0;
        return;
    }
    const int frontier = *a.frontier, anchor = *a.anchor;
    const auto selection = chooseDSparkVerificationDepth(a.mode, originalDepthInput(a, frontier, anchor), a.confidence, a.price);
    if (!publishDSparkTargetInputRows(selection, frontier, anchor, a.contextLimit, a.vocab, a.input)) __trap();
    // Every admitted condition is overwritten, including children larger
    // than this transaction. They are control words, not target work items.
    const int width = selection.targetInputRows();
    for (int child = 0; child < a.input.capacityRows; ++child)
        a.exactWidthPredicates[child] = (child + 1 == width) ? 1u : 0u;
    *a.targetInputRows = width;
}

} // namespace

void runCUDADeepSeekV4DSparkGateDraft(const DSparkCUDAVerificationDepthArgs &a, std::uint32_t *predicate, void *stream)
{
    const auto native = reinterpret_cast<cudaStream_t>(ExplicitGPUStream(stream).get());
    if (a.blockRows <= 0 || a.contextLimit <= 0 || a.draftContextLimit < a.contextLimit || a.draftContextLimit < a.blockRows ||
        a.vocab <= 0 || !a.bands || a.bandCount <= 0 ||
        !a.activeRequests || !a.frontier || !a.remainingOutputs || !a.anchor || !a.leadingOutputAlreadyEmitted ||
        a.stopCount < 0 || (a.stopCount && !a.stopIds) || !predicate ||
        a.input.capacityRows <= 0 || a.input.capacityRows - 1 > a.blockRows)
        throw std::invalid_argument("DeepSeek-V4 DSpark draft gate requires original request and schedule controls");
    for (const auto *word : {a.activeRequests, a.frontier, a.remainingOutputs, a.anchor, a.leadingOutputAlreadyEmitted})
        if (nativeRangesOverlap(predicate, sizeof(*predicate), word, sizeof(*word)))
            throw std::invalid_argument("DeepSeek-V4 DSpark draft predicate aliases an input control");
    gateDraftBlock<<<1, 1, 0, native>>>(a, predicate);
    verifyLaunch("gateDraftBlock");
}

void runCUDADeepSeekV4DSparkStopOnAbort(const volatile std::uint32_t *abortWord, std::int32_t *controllerOk, void *stream)
{
    const auto native = reinterpret_cast<cudaStream_t>(ExplicitGPUStream(stream).get());
    if (!abortWord || !controllerOk)
        throw std::invalid_argument("DeepSeek-V4 speculation needs the domain's abort word and its own controller");
    stopOnAbort<<<1, 1, 0, native>>>(abortWord, controllerOk);
    verifyLaunch("stopOnAbort");
}

void runCUDADeepSeekV4DSparkSelectDepth(const DSparkCUDAVerificationDepthArgs &a, void *stream)
{
    const auto native = reinterpret_cast<cudaStream_t>(ExplicitGPUStream(stream).get());
    if (a.blockRows <= 0 || a.contextLimit <= 0 || a.draftContextLimit < a.contextLimit || a.draftContextLimit < a.blockRows ||
        a.vocab <= 0 || !a.bands || a.bandCount <= 0 || !a.activeRequests || !a.frontier || !a.remainingOutputs || !a.anchor ||
        !a.leadingOutputAlreadyEmitted || a.stopCount < 0 || (a.stopCount > 0 && !a.stopIds) ||
        !a.targetInputRows || !a.input.tokens || !a.input.positions || !a.input.proposals || !a.exactWidthPredicates ||
        a.input.capacityRows <= 0 || a.input.capacityRows - 1 > a.blockRows || a.input.capacityRows > a.contextLimit)
        throw std::invalid_argument("DeepSeek-V4 DSpark invalid native depth selection and target input operands");
    // A price is needed for every admitted target leaf, not for unadmitted
    // comparisons just because the fixed drafter produced a longer block.
    if (a.mode == DSparkVerificationDepthMode::ConfidenceCost &&
        (!a.confidence || !a.price.transactionNanoseconds || a.price.entries < a.input.capacityRows))
        throw std::invalid_argument("DeepSeek-V4 DSpark needs a complete measured curve for the admitted target widths");
    // All four publications name independent intervals; interior aliases
    // would otherwise corrupt still-live input or arm a second native child.
    struct Range { const void *base; std::size_t bytes; };
    const auto overlap = [](Range x, Range y) {
        const auto xb = reinterpret_cast<std::uintptr_t>(x.base), yb = reinterpret_cast<std::uintptr_t>(y.base);
        return x.bytes && y.bytes && (xb <= yb ? yb - xb < x.bytes : xb - yb < y.bytes);
    };
    const auto bytes = static_cast<std::size_t>(a.input.capacityRows) * sizeof(std::int32_t);
    const Range destinations[]{{a.input.tokens, bytes}, {a.input.positions, bytes}, {a.targetInputRows, sizeof(std::int32_t)},
        {a.exactWidthPredicates, static_cast<std::size_t>(a.input.capacityRows) * sizeof(std::uint32_t)}};
    const auto checkSource = [&](Range source) {
        for (const auto &out : destinations)
            if (overlap(out, source)) throw std::invalid_argument("DeepSeek-V4 DSpark target input outputs overlap a source");
    };
    for (const auto *p : {a.frontier, a.activeRequests, a.remainingOutputs, a.anchor, a.leadingOutputAlreadyEmitted})
        checkSource({p, sizeof(*p)});
    checkSource({a.input.proposals, static_cast<std::size_t>(a.blockRows) * sizeof(*a.input.proposals)});
    checkSource({a.stopIds, static_cast<std::size_t>(a.stopCount) * sizeof(*a.stopIds)});
    checkSource({a.bands, static_cast<std::size_t>(a.bandCount) * sizeof(*a.bands)});
    if (a.mode == DSparkVerificationDepthMode::ConfidenceCost)
    {
        checkSource({a.confidence, static_cast<std::size_t>(a.blockRows) * sizeof(*a.confidence)});
        checkSource({a.price.transactionNanoseconds, static_cast<std::size_t>(a.price.entries) * sizeof(*a.price.transactionNanoseconds)});
    }
    for (std::size_t i = 0; i < std::size(destinations); ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (overlap(destinations[i], destinations[j]))
                throw std::invalid_argument("DeepSeek-V4 DSpark target input outputs overlap each other");
    selectTargetDepth<<<1, 1, 0, native>>>(a);
    verifyLaunch("selectTargetDepth");
}

void runCUDADeepSeekV4DSparkFinalizeResponse(const DSparkGenerationDecision *decision, const std::int32_t *targetTokens,
    const std::int32_t *committedFrontier, DSparkResponsePublication output, void *exactStream, DSparkPenaltyHistory history)
{
    const auto stream = reinterpret_cast<cudaStream_t>(ExplicitGPUStream(exactStream).get());
    if (!decision || !targetTokens || !committedFrontier || !output.control || !output.response || !output.anchor ||
        output.responseCapacity <= 0 || output.vocab <= 0)
        throw std::invalid_argument("DeepSeek-V4 DSpark response needs a receipt, joined frontier and admitted response storage");
    finalizeResponse<<<1, 1, 0, stream>>>(decision, targetTokens, committedFrontier, output, history);
    if (const auto status = cudaGetLastError(); status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 DSpark response launch failed: ") + cudaGetErrorString(status));
}

void runCUDADeepSeekV4DSparkCompactVerifier(const DSparkCompactVerifyArgs &a, DSparkSeededVerifierControl control, void *stream)
{
    launchCompactVerifier(a, SeededVerificationDraws{control}, stream);
}

void replayCUDADeepSeekV4DSparkCompactVerifier(const DSparkCompactVerifyArgs &a, const DSparkVerificationDraws *draws, void *stream)
{
    launchCompactVerifier(a, RecordedVerificationDraws{draws}, stream);
}
void runCUDADeepSeekV4DSparkDecide(const DSparkCUDAGenerationDecisionArgs &a,
    DSparkStochasticPublicationRows rows, DSparkSeededCompactBoundary boundary, void *stream)
{
    if (!boundary.ids || !boundary.probabilities || !boundary.seed || boundary.support <= 0 ||
        boundary.support > boundary.rowStride || boundary.support > a.vocab)
        throw std::invalid_argument("DeepSeek-V4 DSpark decision needs the native compact target sampler and request seed");
    launchDecision(a, rows, boundary, stream);
}

void runCUDADeepSeekV4DSparkDecide(const DSparkCUDAGenerationDecisionArgs &a,
    DSparkGreedyPublicationRows rows, DSparkGreedyBoundary boundary, void *stream)
{
    if (!boundary.argmax || (a.width > 1 && (boundary.argmax != rows.targetArgmax || !a.targetInputTokens ||
                                              a.targetInputTokens + 1 != rows.proposals)))
        throw std::invalid_argument("DeepSeek-V4 DSpark greedy decision needs the original target argmax and exact proposal input");
    launchDecision(a, rows, boundary, stream);
}
} // namespace llaminar2::deepseek4
