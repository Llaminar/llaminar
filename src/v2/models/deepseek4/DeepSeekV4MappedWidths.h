/**
 * @file DeepSeekV4MappedWidths.h
 * @brief Width authority for the mapped raw-route exchange.
 *
 * The cohort reducer consumes one physical row per live token. Bind a family
 * of exact widths before capture, including one for an odd tail. The device
 * materializer authenticates every selected width against its own cursor.
 * Padding the exchange would read old route slots after a shorter request.
 */
#pragma once
#include "DeepSeekV4MappedShardDomain.h"

namespace llaminar2::deepseek4
{
    /** @return True only for the original mapped GPU and CPU F-shard pair. */
    [[nodiscard]] inline bool requiresExactMappedWidths(const MoERoutedExpertPlacementPlan *plan)
    {
        return plan && MappedShardDomain::bind(*plan).has_value();
    }
}
