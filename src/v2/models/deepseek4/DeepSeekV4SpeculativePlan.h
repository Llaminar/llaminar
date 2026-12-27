/**
 * @file DeepSeekV4SpeculativePlan.h
 * @brief The one resolved speculation decision of a DeepSeek-V4 rank.
 *
 * Rank resolution creates this object once from the authenticated drafter
 * descriptor and the authored policy. Memory planning, weight preparation, the
 * graph family, the cache identity, the runtime and telemetry read it; none of
 * them selects a method, source or width again.
 */
#pragma once

#include "execution/config/MTPDepthPolicyTypes.h"
#include "loaders/DrafterDirectory.h"
#include "models/deepseek4/DeepSeekV4SpeculativePrice.h"

#include <stdexcept>

namespace llaminar2::deepseek4
{
/** @brief How many proposals each transaction verifies. */
enum class SpeculativeDepthPolicy : std::uint8_t
{
    Fixed,          ///< Always the requested depth, subject to the live output and context budgets.
    ConfidenceCost, ///< At most the cap; a proposal is verified while its expected gain pays for its row.
};

/** @brief Checked method, source, widths and sampling envelope of one continuation. */
class SpeculativePlan final
{
public:
    /** @brief Named inputs of admit(). */
    struct Request
    {
        DrafterMethod method = DrafterMethod::DSparkBlock;
        DrafterOrigin origin = DrafterOrigin::Embedded;
        int context = 0;       ///< Original target context to admit.
        int draftContext = 0;  ///< Absolute draft position extent.
        int proposalLimit = 0; ///< Largest number of proposals the drafter can supply.
        int blockRows = 0;     ///< Rows of one draft forward.
        int window = 0;        ///< Retained draft history.
        int proposals = 0;     ///< Fixed depth, or the cap of the adaptive policy.
        int retained = 0;      ///< Largest retained verifier alternative, at least `proposals`.
        SpeculativeDepthPolicy depth = SpeculativeDepthPolicy::Fixed;
        SpeculativeCostCurve costs = SpeculativeCostCurve::None; ///< Required by the adaptive policy.
        MTPVerifyMode verification = MTPVerifyMode::SpeculativeSampling;
    };

    /**
     * @brief Validate the requested widths against the drafter and the admitted context.
     * @throws std::invalid_argument For a width, context or sampling law outside the drafter's contract.
     */
    [[nodiscard]] static SpeculativePlan admit(const Request &r)
    {
        if (r.context <= 0 || r.context > r.draftContext || r.blockRows <= 0 || r.window <= 0 || r.proposals <= 0 ||
            r.proposals > r.retained || r.retained > r.proposalLimit || r.retained >= r.window || r.retained >= r.context ||
            (r.verification != MTPVerifyMode::Greedy && r.verification != MTPVerifyMode::SpeculativeSampling))
            throw std::invalid_argument("DeepSeek-V4 speculation: draft tokens, retained capacity, context or sampling law "
                "are outside the " + std::string(drafterMethodName(r.method)) + " drafter's contract (at most " +
                std::to_string(r.proposalLimit) + " draft tokens)");
        if (r.depth == SpeculativeDepthPolicy::ConfidenceCost && !hasSpeculativeTransactionPrice(r.method, r.costs))
            throw std::invalid_argument("DeepSeek-V4 speculation: adaptive depth requires the measured cost curve of its placement");
        return SpeculativePlan(r);
    }

    /** @return Proposal method of the one active drafter. */
    [[nodiscard]] DrafterMethod method() const noexcept { return r_.method; }
    /** @return Where that drafter is stored. */
    [[nodiscard]] DrafterOrigin origin() const noexcept { return r_.origin; }
    /** @return Exact context that this drafter and the original target can both serve. */
    [[nodiscard]] int contextLimit() const noexcept { return r_.context; }
    /** @return Largest proposal count of one transaction, subject to the live budgets. */
    [[nodiscard]] int comparisons() const noexcept { return r_.proposals; }
    /** @return Rule that selects the verified proposals of each transaction. */
    [[nodiscard]] SpeculativeDepthPolicy depthPolicy() const noexcept { return r_.depth; }
    /** @return Measured costs behind the adaptive policy. */
    [[nodiscard]] SpeculativeCostCurve costCurve() const noexcept { return r_.costs; }
    /** @return Largest positive target leaf, including its initial condition. */
    [[nodiscard]] int retainedRows() const noexcept { return r_.retained + 1; }
    /** @return Target verification capability independent of the draft sampling law. */
    [[nodiscard]] MTPVerifyMode verification() const noexcept { return r_.verification; }

private:
    explicit SpeculativePlan(const Request &r) : r_(r) {}
    Request r_;
};
} // namespace llaminar2::deepseek4
