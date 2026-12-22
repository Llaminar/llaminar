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
    HalfHour = 2, ///< 30 minutes of retention priority.
    HalfDay = 3,  ///< 12 hours of retention priority.
    TieredDay = 4 ///< 24 hours of retention priority.
};
} // namespace llaminar2
