/**
 * @file DeepSeekV4DSparkBlockPlan.h
 * @brief Distinct fixed-block DSpark geometry, never recurrent MTP capacity.
 */
#pragma once

#include "execution/config/MTPDepthPolicyTypes.h"

#include <stdexcept>

namespace llaminar2::deepseek4
{
/** @brief Checked width and sampling envelope for the original single continuation. */
class DSparkBlockPlan final
{
public:
    /**
     * @brief Validate the selected block width and maximum retained alternatives against the source.
     * @param context Original target context to admit.
     * @param draftContext Absolute draft RoPE position extent.
     * @param block Original draft block width, independent of target verifier width.
     * @param window Original retained draft history.
     * @param comparisons Fixed requested proposal comparisons, excluding the condition row.
     * @param retained Largest retained comparisons, possibly larger than the fixed request.
     * @param verification Admitted target policy, independent of draft q.
     */
    [[nodiscard]] static DSparkBlockPlan fixed(int context, int draftContext, int block, int window,
        int comparisons, int retained, MTPVerifyMode verification)
    {
        if (context <= 0 || context > draftContext || block <= 0 || window <= 0 || comparisons <= 0 ||
            comparisons > retained || retained > block || retained >= window || retained >= context ||
            (verification != MTPVerifyMode::Greedy && verification != MTPVerifyMode::SpeculativeSampling))
            throw std::invalid_argument("DeepSeek-V4 DSpark invalid fixed cap, retained width, context or sampling law");
        return DSparkBlockPlan(context, comparisons, retained + 1, verification);
    }

    /** @return Exact context that this separate draft and original target can both serve. */
    [[nodiscard]] int contextLimit() const noexcept { return context_; }
    /** @return Fixed selected proposal count, subject to the live output and context budgets. */
    [[nodiscard]] int comparisons() const noexcept { return comparisons_; }
    /** @return Largest positive target leaf, including its initial condition. */
    [[nodiscard]] int retainedRows() const noexcept { return retainedRows_; }
    /** @return Target verification capability independent of the draft sampling law. */
    [[nodiscard]] MTPVerifyMode verification() const noexcept { return verification_; }

private:
    /** @brief Store only geometry admitted against the actual pair. */
    DSparkBlockPlan(int context, int comparisons, int retainedRows, MTPVerifyMode verification) noexcept
        : context_(context), comparisons_(comparisons), retainedRows_(retainedRows), verification_(verification) {}
    int context_, comparisons_, retainedRows_;
    MTPVerifyMode verification_;
};
} // namespace llaminar2::deepseek4
