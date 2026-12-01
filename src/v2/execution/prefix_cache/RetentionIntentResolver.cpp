/**
 * @file RetentionIntentResolver.cpp
 * @brief §8.4 standard-field retention intent resolution.
 */
#include "execution/prefix_cache/RetentionIntentResolver.h"

#include "execution/prefix_cache/BlockHash.h"

#include <cstring>
#include <stdexcept>

namespace llaminar2
{
RetentionIntentResolution RetentionIntentResolver::resolve(
    std::string_view cache_retention, std::string_view cache_key) const
{
    std::string refusal;
    auto intent = RetentionClassMap::forValue(cache_retention, &refusal);
    if (!intent.has_value())
        return RetentionIntentResolution{std::nullopt, std::nullopt, refusal};
    std::optional<std::uint64_t> ns;
    if (!cache_key.empty())
        ns = hashPrefixBytes(cache_key.data(), cache_key.size());
    return RetentionIntentResolution{intent, ns, {}};
}
} // namespace llaminar2
