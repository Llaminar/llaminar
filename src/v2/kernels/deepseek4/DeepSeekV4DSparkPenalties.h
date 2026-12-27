/** @file DeepSeekV4DSparkPenalties.h
 * @brief The request's resident token history, as speculative verification reads and advances it.
 */
#pragma once
#include <cstdint>

namespace llaminar2
{
struct MTPGreedyPenaltyPolicy;
namespace deepseek4
{
/**
 * @brief The same counts and policy that ordinary decode uses. Unbound means a law without penalties.
 *
 * Verifier row r sees the committed counts and the input tokens 0..r. The anchor is among the counts already if an earlier round emitted it as a correction;
 * the response publication records that in the policy together with the counts.
 */
struct DSparkPenaltyHistory
{
    std::int32_t *counts = nullptr;           ///< [vocab] generated-token counts with prompt membership.
    MTPGreedyPenaltyPolicy *policy = nullptr; ///< Request values, published at admission.
    [[nodiscard]] constexpr bool bound() const noexcept { return counts && policy; }
};
}
}
