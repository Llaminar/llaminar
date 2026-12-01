/**
 * @file RetentionTypes.h
 * @brief Retention class shared by runtime configuration and prefix retention.
 *
 * Configuration can express a class ceiling without depending on entry
 * metadata or tier ordering implementation. RetentionOwner owns that policy.
 */
#pragma once

#include <cstdint>

namespace llaminar2
{
/** @brief Ordered retention classes (ascending retention rank). */
enum class RetentionClass : std::uint32_t
{
    InMemory = 0, ///< Explicit short-lived scratch (P0 class rank 0).
    Default = 1,  ///< Absent-value class, value-score governed (rank between).
    TieredDay = 2 ///< 24h minimum lifetime contract (P0 class rank 2).
};
} // namespace llaminar2
