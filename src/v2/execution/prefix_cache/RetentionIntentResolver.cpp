/**
 * @file RetentionIntentResolver.cpp
 * @brief §8.4 standard-field retention intent resolution.
 */
#include "execution/prefix_cache/RetentionIntentResolver.h"

namespace llaminar2
{
RetentionIntentResolution RetentionIntentResolver::resolve(
    std::string_view cache_retention) const
{
    std::string refusal;
    auto intent = RetentionClassMap::forValue(cache_retention, &refusal);
    if (!intent.has_value())
        return RetentionIntentResolution{std::nullopt, refusal};
    return RetentionIntentResolution{intent, {}};
}
} // namespace llaminar2
