/**
 * @file DeepSeekV4DSparkCPUTargetSampler.cpp
 * @brief Apply native target argmax/top-k/top-p and independent proposal verification to the exact CPU leaf.
 */
#include "DeepSeekV4DSparkCPUTargetSampler.h"

#include "kernels/cpu/sampling/CPUSamplerPrimitives.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace llaminar2::deepseek4
{
namespace
{
/** @brief Unowned byte extent used only to validate disjoint cold sampler operands. */
struct Extent
{
    std::uintptr_t start;
    std::size_t bytes;
};

/** @return Raw byte extent of an already typed borrowed span. */
template <class T>
Extent extent(std::span<T> rows) noexcept { return {reinterpret_cast<std::uintptr_t>(rows.data()), rows.size_bytes()}; }

/** @return True when no pair of nonempty operand intervals overlaps. */
bool disjoint(std::span<const Extent> operands) noexcept
{
    for (std::size_t i = 0; i < operands.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
        {
            auto a = operands[i], b = operands[j];
            if (a.start > b.start) std::swap(a, b);
            if (a.bytes && b.bytes && b.start - a.start < a.bytes) return false;
        }
    return true;
}

/** @brief Build one ordinary sorted compact target law without modifying q or other target rows. */
bool build(const DSparkCPUCompactTarget &law, const float *logits, int vocab, int row)
{
    const auto offset = static_cast<std::size_t>(row) * law.topK;
    auto *selected = law.ids.data() + offset;
    const auto count = cpu_sampling::select_topk(logits, vocab, law.topK, law.scratch.data(), selected);
    if (count != law.topK) return false;
    return sampling_math::build_topk_topp_distribution_from_sorted(law.scratch.data(), selected, count,
        law.topP, law.temperature, selected, law.mass.data() + offset, law.scratch.data() + law.topK) > 0;
}

/** @brief Reject incomplete or overlapping cold scratch before producing native probabilities. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 CPU target sampler: ") + why);
}
} // namespace

DSparkCPUTargetSampler::DSparkCPUTargetSampler(int vocab, int maxRows,
    std::variant<DSparkCPUGreedyTarget, DSparkCPUCompactTarget> operands)
    : vocab_(vocab), maxRows_(maxRows), operands_(operands)
{
    require(vocab_ > 0 && maxRows_ > 0 && static_cast<std::size_t>(maxRows_) <= std::numeric_limits<std::size_t>::max() / vocab_,
        "invalid target vocabulary or width");
    const auto rows = static_cast<std::size_t>(maxRows_);
    if (const auto *greedy = std::get_if<DSparkCPUGreedyTarget>(&operands_))
    {
        require(greedy->ids.size() >= rows && !greedy->value.empty() &&
            disjoint(std::array{extent(greedy->ids), extent(greedy->value)}), "missing or overlapping greedy scratch");
        return;
    }
    const auto &law = std::get<DSparkCPUCompactTarget>(operands_);
    require(law.seed && law.topK > 0 && law.topK <= vocab_ && law.topK <= sampling_math::kMaxTopK &&
        law.topP > 0.f && law.topP <= 1.f && std::isfinite(law.temperature) && law.temperature > 0.f &&
        rows <= law.ids.size() / law.topK && rows <= law.mass.size() / law.topK && law.scratch.size() >= 2u * law.topK &&
        (rows == 1 || (law.draft.support > 0 && law.draft.support <= vocab_ &&
                       rows - 1 <= law.draft.ids.size() / law.draft.support && rows - 1 <= law.draft.mass.size() / law.draft.support &&
                       law.comparisons.size() >= rows - 1)), "compact p and q require independent admitted support and workspace");
    require(disjoint(std::array{extent(law.ids), extent(law.mass), extent(law.scratch), extent(law.comparisons),
        extent(law.draft.ids), extent(law.draft.mass), extent(std::span(law.seed, 1))}), "compact p, q, seed and scratch may not alias");
}

std::int32_t DSparkCPUTargetSampler::first(std::span<const float> logits, int frontier) const
{
    require(logits.size() == static_cast<std::size_t>(vocab_) && frontier > 0, "fresh condition needs exactly one prefilled row");
    if (const auto *greedy = std::get_if<DSparkCPUGreedyTarget>(&operands_))
        return cpu_sampling::select_topk(logits.data(), vocab_, 1, greedy->value.data(), greedy->ids.data()) == 1 ? greedy->ids.front() : -1;
    const auto &law = std::get<DSparkCPUCompactTarget>(operands_);
    if (!build(law, logits.data(), vocab_, 0)) return -1;
    const auto threshold = sampling_math::mtp_spec_threshold_from_seed(*law.seed, frontier, 0);
    return sampling_math::sample_distribution_with_threshold(law.ids.data(), law.mass.data(), law.topK, threshold);
}

DSparkGenerationDecision DSparkCPUTargetSampler::decide(std::span<const float> logits,
    DSparkPublicationBounds bounds, DSparkDecisionInputs input) const
{
    if (!input.tokens || input.liveRows <= 0 || input.liveRows > maxRows_ || bounds.vocab != vocab_ ||
        bounds.proposals != input.liveRows - 1 || logits.size() != static_cast<std::size_t>(input.liveRows) * vocab_)
        return {};
    if (const auto *greedy = std::get_if<DSparkCPUGreedyTarget>(&operands_))
    {
        for (int row = 0; row < input.liveRows; ++row)
            if (cpu_sampling::select_topk(logits.data() + static_cast<std::size_t>(row) * vocab_, vocab_, 1,
                greedy->value.data(), greedy->ids.data() + row) != 1)
                return {};
        return DSparkGenerationDecision::resolve(bounds, input, DSparkGreedyPublicationRows{greedy->ids.data(), input.tokens + 1},
            DSparkGreedyBoundary{greedy->ids.data(), input.liveRows});
    }
    const auto &law = std::get<DSparkCPUCompactTarget>(operands_);
    for (int row = 0; row < input.liveRows; ++row)
    {
        if (!build(law, logits.data() + static_cast<std::size_t>(row) * vocab_, vocab_, row)) return {};
        if (row >= bounds.proposals) continue;
        const auto p = static_cast<std::size_t>(row) * law.topK;
        const auto q = static_cast<std::size_t>(row) * law.draft.support;
        law.comparisons[row] = verifyDSparkProbabilityRow(
            DSparkProbabilityRow::compact(law.ids.data() + p, law.mass.data() + p, law.topK, vocab_),
            DSparkProbabilityRow::compact(law.draft.ids.data() + q, law.draft.mass.data() + q, law.draft.support, vocab_),
            input.tokens[row + 1], dsparkVerifierDraws(*law.seed, input.frontier, row));
    }
    return DSparkGenerationDecision::resolve(bounds, input, DSparkStochasticPublicationRows{law.comparisons.data()},
        DSparkSeededCompactBoundary{law.ids.data(), law.mass.data(), law.seed, law.topK, law.topK, input.liveRows});
}
} // namespace llaminar2::deepseek4
