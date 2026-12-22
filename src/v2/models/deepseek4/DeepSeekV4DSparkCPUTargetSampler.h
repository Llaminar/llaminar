/**
 * @file DeepSeekV4DSparkCPUTargetSampler.h
 * @brief Native CPU target sampling and position-keyed DSpark target decisions.
 *
 * The target consumes its exact produced rows. Draft q has separate ownership
 * and support. This stage never publishes a response, state bank or frontier.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4DSparkGenerationDecision.h"
#include "utils/Sampler.h"

#include <span>
#include <variant>

namespace llaminar2::deepseek4
{
/** @brief Preallocated target argmax operands; no random stream is consulted. */
struct DSparkCPUGreedyTarget
{
    std::span<std::int32_t> ids; ///< One selected ID per admitted exact target row.
    std::span<float> value; ///< One concurrently reused argmax value.
};

/** @brief Read-only authored proposal support produced by the independent prepared draft head. */
struct DSparkCPUProposalTable
{
    std::span<const std::int32_t> ids;
    std::span<const float> mass;
    int support; ///< Physical proposal support per actual comparison row.
};

/** @brief An explicit CPU compact stochastic law and its preallocated, disjoint operands. */
struct DSparkCPUCompactTarget
{
    int topK;
    float topP, temperature;
    const std::uint64_t *seed;             ///< Canonical CPU request seed, never a mutable draw cursor.
    DSparkCPUProposalTable draft;          ///< Separate proposal distributions, with their own stride.
    std::span<std::int32_t> ids;            ///< Selected target support in the ordinary native sorted order.
    std::span<float> mass;                 ///< Selected target mass.
    std::span<float> scratch;              ///< One native top-k value row followed by its exponential workspace.
    std::span<DSparkVerificationRow> comparisons; ///< Actual compared laws; no slot at the bonus-only row.
};

/**
 * @brief The ordinary CPU sampler's complete law: any top-k, full vocabulary and every penalty.
 * @details Row i is evaluated as serial decode would: with the history that includes
 * the anchor and the proposals before it. Rows after the first rejection are not built.
 */
struct DSparkCPUSamplerTarget
{
    SamplingParams law;
    Sampler *history;                      ///< Request history; the program records each emitted token once.
    const std::uint64_t *seed;             ///< Position-keyed draws, independent of the verified depth.
    DSparkCPUProposalTable draft;
    std::span<DSparkVerificationRow> comparisons;
};

/** @brief Cold-bound law; the modes cannot substitute for each other. */
class DSparkCPUTargetSampler final
{
public:
    /**
     * @brief Bind immutable dimensions and an explicit law to the original CPU storage.
     * @param vocab Exact original target vocabulary.
     * @param maxRows Retained exact target widths, including the anchor.
     * @param operands Fully typed caller-owned, disjoint publication and workspace addresses.
     */
    DSparkCPUTargetSampler(int vocab, int maxRows, std::variant<DSparkCPUGreedyTarget, DSparkCPUCompactTarget, DSparkCPUSamplerTarget> operands);

    /**
     * @brief Select the fresh condition from the ordinary prefill terminal logits.
     * @param logits Exact single vocabulary row from the original target head.
     * @param frontier Position of the next native target input.
     * @return Fresh condition without any verifier or proposal work.
     */
    [[nodiscard]] std::int32_t first(std::span<const float> logits, int frontier) const;

    /**
     * @brief Form a checked decision from actual target p and independent draft q at their original positions.
     * @param logits Exact selected contiguous live rows, not their arena capacity.
     * @param bounds Canonical controller work and EOS bounds.
     * @param input Exact selected input tokens and original pre-transaction frontier.
     * @return Complete receipt or an invalid value for failed model/probability arithmetic.
     */
    [[nodiscard]] DSparkGenerationDecision decide(std::span<const float> logits,
        DSparkPublicationBounds bounds, DSparkDecisionInputs input) const;

    /** @brief Add newly emitted tokens to a penalty history; a no-op for the other laws. */
    void recordOutputs(std::span<const std::int32_t> tokens) const;

private:
    int vocab_, maxRows_;
    std::variant<DSparkCPUGreedyTarget, DSparkCPUCompactTarget, DSparkCPUSamplerTarget> operands_;
};
} // namespace llaminar2::deepseek4
