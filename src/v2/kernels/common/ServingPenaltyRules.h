/**
 * @file ServingPenaltyRules.h
 * @brief Penalties that follow from the outputs of a request, as the GPU serving session keeps them.
 *
 * Presence, frequency and repetition need a count for each token, see sampling_math::TokenPenaltyHistory. The DRY
 * penalty lowers a token that would continue a repetition: the longer the text before it repeats what stood before
 * an earlier place of the same token, the lower it gets.
 *
 * Comparing every place of the history again for each token would take quadratic time for a text that repeats
 * itself. The length of the match at a place follows from the length one place earlier in the step before, so a
 * step visits each output once.
 */
#pragma once

#include "kernels/common/ServingPageRules.h"

#include <cmath>
#include <cstdint>

namespace llaminar2::serving_penalty
{
inline constexpr std::uint32_t kMaxBreakers = 32, kMaxBreakerTokens = 128;

/** @brief DRY settings of one request, fixed at admission. */
struct DrySettings
{
    float multiplier, base;
    std::int32_t allowed;       ///< Shorter matches have no penalty.
    std::int32_t last_n;        ///< Outputs to look at; negative for all of them.
    std::uint32_t breakers;     ///< Sequences that end the search for a repetition.
    std::uint32_t end[kMaxBreakers];               ///< Of each sequence in @c token.
    std::int32_t token[kMaxBreakerTokens];

    SERVING_PAGE_RULE bool enabled() const { return multiplier != 0.0f && base >= 1.0f && last_n != 0; }
    SERVING_PAGE_RULE std::uint32_t window(std::uint32_t outputs) const
    {
        return last_n < 0 || static_cast<std::uint32_t>(last_n) > outputs ? outputs : static_cast<std::uint32_t>(last_n);
    }
};
/** @brief Add a breaker sequence in reading order. @return False if the request has no room for it. */
inline bool addBreaker(DrySettings &d, const std::int32_t *tokens, std::uint32_t count)
{
    const std::uint32_t used = d.breakers ? d.end[d.breakers - 1u] : 0u;
    if (!count) return true;
    if (d.breakers == kMaxBreakers || count > kMaxBreakerTokens - used) return false;
    for (std::uint32_t i = 0; i < count; ++i) d.token[used + i] = tokens[i];
    d.end[d.breakers++] = used + count;
    return true;
}

/**
 * @brief The longest breaker that starts at @p place of @p n outputs.
 * @return Its tokens after the first one, or -1 for none.
 */
SERVING_PAGE_RULE int breakerAt(const DrySettings &d, const std::int32_t *outputs, std::uint32_t n, std::uint32_t place)
{
    int longest = -1;
    std::uint32_t first = 0u;
    for (std::uint32_t b = 0; b < d.breakers; first = d.end[b++])
    {
        const std::uint32_t count = d.end[b] - first;
        if (static_cast<int>(count) - 1 <= longest || count > n - place) continue;
        std::uint32_t same = 0u;
        while (same < count && outputs[place + same] == d.token[first + same]) ++same;
        if (same == count) longest = static_cast<int>(count) - 1;
    }
    return longest;
}
/** @return Whether @p token alone is a breaker. Such a token never has a penalty. */
SERVING_PAGE_RULE bool isBreaker(const DrySettings &d, std::int32_t token)
{
    std::uint32_t first = 0u;
    for (std::uint32_t b = 0; b < d.breakers; first = d.end[b++])
        if (d.end[b] - first == 1u && d.token[first] == token) return true;
    return false;
}
/**
 * @brief Longest match that counts, once the last breaker is found.
 * @param age Outputs after the first token of that breaker. @param longest From breakerAt().
 */
SERVING_PAGE_RULE std::uint32_t repeatLimit(std::uint32_t age, int longest) { return age - static_cast<std::uint32_t>(longest); }

/**
 * @brief How many outputs up to @p place equal the last ones.
 * @param before The value for @c place - 1 when there was one output less; not read for place 0.
 */
SERVING_PAGE_RULE std::uint32_t matchLength(const std::int32_t *outputs, std::uint32_t n, std::uint32_t place, const std::uint32_t *before)
{
    if (outputs[place] != outputs[n - 1u]) return 0u;
    return (place ? before[place - 1u] : 0u) + 1u;
}
/**
 * @brief The penalty of a match with @p excess tokens more than allowed.
 *
 * Every sampler uses this definition. The power is computed in FP64 and rounded once, so host and device agree.
 */
SERVING_PAGE_RULE float dryPenalty(float multiplier, float base, std::int64_t excess)
{
    // The largest exponent whose power is a float.
    if (base > 1.000001f)
    {
        const std::int64_t most = static_cast<std::int64_t>(88.7228391 / log(static_cast<double>(base)));
        if (most > 0 && excess > most) excess = most;
    }
    return multiplier * static_cast<float>(pow(static_cast<double>(base), static_cast<double>(excess)));
}
/**
 * @brief The penalty of the token after @p place, or zero.
 *
 * All penalties of a request have one sign and grow with the match, so the largest bit pattern is the
 * penalty of the longest match. That lets lanes combine them in any order.
 */
SERVING_PAGE_RULE float repeatPenalty(const DrySettings &d, std::uint32_t n, std::uint32_t place, std::uint32_t match, std::uint32_t limit)
{
    // Inside the window, a match can only reach back to its start.
    const std::uint32_t age = n - 1u - place, window = d.window(n);
    if (age >= window) return 0.0f;
    std::uint32_t length = match < window - age ? match : window - age;
    if (length > limit) length = limit;
    if (static_cast<std::int64_t>(length) < d.allowed) return 0.0f;
    return dryPenalty(d.multiplier, d.base, static_cast<std::int64_t>(length) - d.allowed);
}
} // namespace llaminar2::serving_penalty
