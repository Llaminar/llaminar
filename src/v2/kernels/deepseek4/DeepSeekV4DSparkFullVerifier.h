/** @file DeepSeekV4DSparkFullVerifier.h
 * @brief Verification of proposals under a target law without top-k.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4DSparkPenalties.h"
#include "kernels/deepseek4/DeepSeekV4DSparkVerification.h"
#include <cstdint>

namespace llaminar2::deepseek4
{
/** @brief Resident operands of one retained target width. The drafter proposes its best token, so its own law is a point mass. */
struct DSparkFullVerifyArgs
{
    const float *logits = nullptr; ///< [width, vocab]
    int width = 0, vocab = 0;      ///< Anchor row included.
    float temperature = 1.f, topP = 1.f;
    const std::int32_t *input = nullptr; ///< [width] Anchor and proposals: input r + 1 is verified against the logits of row r.
    const std::uint64_t *seed = nullptr;
    const std::int32_t *frontier = nullptr; ///< Position of row zero.
    DSparkVerificationRow *decisions = nullptr; ///< [width - 1]
    std::int32_t *next = nullptr; ///< [width] One draw from the law of every row, for the boundary of a transaction.
    float *mass = nullptr;        ///< [width] Always 1: together with @ref next a table of one candidate.
    DSparkPenaltyHistory penalties{};
};
/** @brief Launch one block per comparison and one per boundary draw on the exact stream. */
void runCUDADeepSeekV4DSparkFullVerifier(const DSparkFullVerifyArgs &args, void *stream);
}
