/**
 * @file CUDADeepSeekV4DSparkCompactVerifier.cu
 * @brief Participant-local p/q verification on the exact retained live leaf.
 *
 * No accepted state or RNG cursor is published here. Comparison CTA count is
 * the selected leaf's actual number of pairs. Shared scratch can retain the
 * admitted support capacity, but only live slots feed the ordered residual CDF.
 */
#include "backends/ExplicitGPUStream.h"
#include "kernels/deepseek4/DeepSeekV4DSparkCompactVerifier.h"
#include "kernels/deepseek4/DeepSeekV4DSparkStatePublication.h"
#include "kernels/deepseek4/DeepSeekV4DSparkVerifierRandom.h"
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
    const std::int32_t *committedFrontier, DSparkResponsePublication output)
{
    (void)finalizeDSparkResponse(*decision, targetTokens, *committedFrontier, output);
}
} // namespace

void runCUDADeepSeekV4DSparkFinalizeResponse(const DSparkGenerationDecision *decision, const std::int32_t *targetTokens,
    const std::int32_t *committedFrontier, DSparkResponsePublication output, void *exactStream)
{
    const auto stream = reinterpret_cast<cudaStream_t>(ExplicitGPUStream(exactStream).get());
    if (!decision || !targetTokens || !committedFrontier || !output.control || !output.response || !output.anchor ||
        output.responseCapacity <= 0 || output.vocab <= 0)
        throw std::invalid_argument("DeepSeek-V4 DSpark response needs a receipt, joined frontier and admitted response storage");
    finalizeResponse<<<1, 1, 0, stream>>>(decision, targetTokens, committedFrontier, output);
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
