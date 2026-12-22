/**
 * @file DecodeStepBudget.h
 * @brief An explicit output boundary for one public decode step.
 *
 * Streaming/forced-token scheduling can impose the same count as the end of
 * a request. Only the caller knows which constraint is binding; the native
 * controller must not infer the lifecycle from the count.
 */
#pragma once

#include <cstdint>
#include <stdexcept>

namespace llaminar2
{
/** @brief Select whether exhausting the decode budget permits a later publication. */
enum class DecodeStepBudgetBoundary : std::uint8_t { PublicationWindow, RequestHardLimit };

/** @brief Positive output limit and its corresponding request-lifecycle intent. */
class DecodeStepBudget final
{
public:
    /**
     * @return An intermediate publication cap; a completed window keeps its admitted sequence.
     * A speculative window may publish fewer tokens, so that it never changes the shape of a transaction.
     */
    [[nodiscard]] static DecodeStepBudget window(int tokens)
    {
        return DecodeStepBudget(tokens, DecodeStepBudgetBoundary::PublicationWindow);
    }

    /** @return A definitive limit on the remaining output of this request. */
    [[nodiscard]] static DecodeStepBudget hardLimit(int tokens)
    {
        return DecodeStepBudget(tokens, DecodeStepBudgetBoundary::RequestHardLimit);
    }

    /**
     * @brief Combine a known request-wide remaining limit and a separate publication cap.
     * @param remaining Positive outputs still allowed by the caller's hard limit.
     * @param publicationCap Positive outputs permitted by this intermediate publication.
     * @return The binding constraint; a tie has reached the original hard limit.
     */
    [[nodiscard]] static DecodeStepBudget capped(int remaining, int publicationCap)
    {
        return publicationCap < remaining ? window(publicationCap) : hardLimit(remaining);
    }

    /** @return Positive maximum size of the next published output delta. */
    [[nodiscard]] int tokens() const noexcept { return tokens_; }
    /** @return Caller-provided meaning of reaching that count. */
    [[nodiscard]] DecodeStepBudgetBoundary boundary() const noexcept { return boundary_; }

private:
    /** @brief Require a real budget; clearing an admission is a separate operation. */
    DecodeStepBudget(int tokens, DecodeStepBudgetBoundary boundary) : tokens_(tokens), boundary_(boundary)
    {
        if (tokens <= 0) throw std::invalid_argument("A typed decode-step token budget must be positive");
    }

    int tokens_;
    DecodeStepBudgetBoundary boundary_;
};
} // namespace llaminar2
