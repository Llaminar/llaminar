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

/** @brief One ordinary sampler distribution as separate ID and mass columns. */
class SampledRow
{
public:
    SampledRow(Sampler &history, const float *logits, int vocab, const SamplingParams &law) : vocab_(vocab)
    {
        const auto entries = history.compute_distribution(logits, static_cast<std::size_t>(vocab), law);
        ids_.reserve(entries.size());
        mass_.reserve(entries.size());
        for (const auto &e : entries) { ids_.push_back(e.token_id); mass_.push_back(e.probability); }
    }
    /** @return The same support consumed by verification and boundary sampling. */
    DSparkProbabilityRow row() const
    { return DSparkProbabilityRow::compact(ids_.data(), mass_.data(), static_cast<int>(ids_.size()), vocab_); }
private:
    int vocab_;
    std::vector<std::int32_t> ids_;
    std::vector<float> mass_;
};

/** @brief Draw the next condition from the last accepted row, evaluated only when it is needed. */
struct SamplerBoundary
{
    Sampler &history; ///< Already holds every accepted token of the transaction.
    const DSparkCPUSamplerTarget &target;
    std::span<const float> logits;
    int liveRows;
    int sample(int row, int position, int vocab) const
    {
        if (row != liveRows - 1) return -1;
        const SampledRow p(history, logits.data() + static_cast<std::size_t>(row) * vocab, vocab, target.law);
        return sampleDSparkProbabilityRow(p.row(), dsparkVerifierUniform(*target.seed, position, DSparkVerifierDrawPurpose::BoundarySample));
    }
};

/** @brief Reject incomplete or overlapping cold scratch before producing native probabilities. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 CPU target sampler: ") + why);
}
} // namespace

DSparkCPUTargetSampler::DSparkCPUTargetSampler(int vocab, int maxRows,
    std::variant<DSparkCPUGreedyTarget, DSparkCPUCompactTarget, DSparkCPUSamplerTarget> operands)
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
    if (const auto *sampled = std::get_if<DSparkCPUSamplerTarget>(&operands_))
    {
        require(sampled->history && sampled->seed && std::isfinite(sampled->law.temperature) && sampled->law.temperature >= 0.f &&
            sampled->law.top_k >= 0 && sampled->law.top_p > 0.f && sampled->law.top_p <= 1.f &&
            (rows == 1 || (sampled->draft.support > 0 && rows - 1 <= sampled->draft.ids.size() / sampled->draft.support &&
                rows - 1 <= sampled->draft.mass.size() / sampled->draft.support && sampled->comparisons.size() >= rows - 1)),
            "the general law needs its request history and admitted proposal rows");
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
    if (const auto *sampled = std::get_if<DSparkCPUSamplerTarget>(&operands_))
    {
        const SampledRow p(*sampled->history, logits.data(), vocab_, sampled->law);
        return sampleDSparkProbabilityRow(p.row(), sampling_math::mtp_spec_threshold_from_seed(*sampled->seed, frontier, 0));
    }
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
    if (const auto *sampled = std::get_if<DSparkCPUSamplerTarget>(&operands_))
    {
        Sampler tentative = *sampled->history;
        if (bounds.anchorVisibility == DSparkAnchorVisibility::PendingOutput) tentative.record_token(bounds.anchor);
        for (int row = 0; row < bounds.proposals; ++row)
        {
            const SampledRow p(tentative, logits.data() + static_cast<std::size_t>(row) * vocab_, vocab_, sampled->law);
            const auto q = static_cast<std::size_t>(row) * sampled->draft.support;
            sampled->comparisons[row] = verifyDSparkProbabilityRow(p.row(),
                DSparkProbabilityRow::compact(sampled->draft.ids.data() + q, sampled->draft.mass.data() + q, sampled->draft.support, vocab_),
                input.tokens[row + 1], dsparkVerifierDraws(*sampled->seed, input.frontier, row));
            if (sampled->comparisons[row].decision != DSparkVerificationDecision::Accepted) break;
            tentative.record_token(input.tokens[row + 1]);
        }
        return DSparkGenerationDecision::resolve(bounds, input, DSparkStochasticPublicationRows{sampled->comparisons.data()},
            SamplerBoundary{tentative, *sampled, logits, input.liveRows});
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

void DSparkCPUTargetSampler::recordOutputs(std::span<const std::int32_t> tokens) const
{
    if (const auto *sampled = std::get_if<DSparkCPUSamplerTarget>(&operands_))
        for (const auto token : tokens) sampled->history->record_token(token);
}
} // namespace llaminar2::deepseek4
