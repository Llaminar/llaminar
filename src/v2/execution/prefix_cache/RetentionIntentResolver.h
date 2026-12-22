/**
 * @file RetentionIntentResolver.h
 * @brief §8.4 standard-field retention intent resolution (one typed path).
 *
 * Clients express retention ONLY through standard fields of a served API
 * (Chat Completions `prompt_cache_options.ttl` and `prompt_cache_retention`).
 * This resolver validates the value against the code-owned class map
 * (RetentionClassMap) and returns the exact typed intent or a precise refusal.
 * No mutation, no allocation policy: the caller owns the RetentionOwner and
 * its bounded metadata.
 *
 * `prompt_cache_key` is deliberately not an input. It labels a group of
 * requests for accounting; it neither blocks reuse of an identical prefix nor
 * grants access across trust domains (design §7.3).
 */
#pragma once
#include "execution/prefix_cache/RetentionOwner.h"

#include <optional>
#include <string>
#include <string_view>

namespace llaminar2
{
/** @brief One resolved standard-field intent (or a precise refusal). */
struct RetentionIntentResolution
{
    std::optional<RetentionIntent> intent;
    std::string refusal; ///< Nonempty exactly when intent is empty.
    bool ok() const noexcept { return intent.has_value(); }
};

class RetentionIntentResolver final
{
public:
    /**
     * @brief Resolve the retention value.
     * @param cache_retention The standard `prompt_cache_retention` value, or
     * empty when absent (absent -> code-owned default class).
     * @return The typed intent (default when the value is absent) or a
     * precise refusal — never a silent remap, never a demoted class.
     */
    RetentionIntentResolution resolve(std::string_view cache_retention) const;
};
} // namespace llaminar2
