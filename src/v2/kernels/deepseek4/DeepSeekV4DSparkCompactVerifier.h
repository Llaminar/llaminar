/**
 * @file DeepSeekV4DSparkCompactVerifier.h
 * @brief Participant-local compact DSpark verification before acceptance publication.
 *
 * Target and draft supports have independent ordering and width. A retained
 * child names the exact number of comparisons; no inactive row is launched.
 * The result is tentative until the original generation timeline joins the
 * target banks, emitted tokens and committed draft context.
 */
#pragma once

#include "DeepSeekV4DSparkVerification.h"

namespace llaminar2::deepseek4
{
/** @brief One compact probability table in the producer's actual sampling order. */
struct DSparkCompactTable
{
    const std::int32_t *ids = nullptr; ///< Native ordered token IDs, -1 for excluded candidates in the live support.
    const float *probability = nullptr; ///< Native mass, zero for excluded candidates in the live support.
    int width = 0;                    ///< Retained support capacity; actual width for the original fixed-law ABI.
    int rowStride = 0;                ///< Immutable physical pitch; zero means tightly packed at width.
    const int *activeWidth = nullptr; ///< Optional admitted device law. Inactive physical slots are never read.
};

/** @brief Exact compact row ABI shared with the publishing controller. */
struct DSparkCompactVerifyArgs
{
    int rows = 0; ///< Live p/q pairs, not target-forward row count or allocation capacity.
    int vocab = 0;
    DSparkCompactTable target;
    DSparkCompactTable draft;
    const std::int32_t *proposal = nullptr; ///< [rows] actual realized draft tokens.
    DSparkVerificationRow *decisions = nullptr; ///< [rows] tentative results; no target state is modified.
};

/** @brief Original device-owned binding for partition-invariant acceptance and recovery draws. */
struct DSparkSeededVerifierControl
{
    const std::uint64_t *seed;             ///< Immutable published request seed.
    const std::int32_t *originalFrontier;  ///< Device authority before this verifier commits any input.
};

/**
 * @brief Submit one CTA per live compact p/q pair on its exact CUDA stream.
 * @details A pair with positive rejection mass walks target support order,
 * matching the host's ordered double-precision contract. Slots compute
 * residual weights concurrently, so support matching is not a serial K² walk.
 * @param args Live compact inputs and prebound outputs on that CUDA participant.
 * @param control Seed and original frontier on the same timeline; draws never require an arena round trip.
 * @param exactStream Required native non-default stream; receives no host synchronization.
 */
void runCUDADeepSeekV4DSparkCompactVerifier(const DSparkCompactVerifyArgs &args, DSparkSeededVerifierControl control,
    void *exactStream);

/**
 * @brief Exercise the same native verifier from recorded independent literal draws.
 * @param args Exact verified production row operands and tentative output.
 * @param draws Original recorded thresholds for each live comparison.
 * @param exactStream Required native non-default stream.
 */
void replayCUDADeepSeekV4DSparkCompactVerifier(const DSparkCompactVerifyArgs &args, const DSparkVerificationDraws *draws,
    void *exactStream);
} // namespace llaminar2::deepseek4
