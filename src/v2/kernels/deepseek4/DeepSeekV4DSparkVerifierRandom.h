/**
 * @file DeepSeekV4DSparkVerifierRandom.h
 * @brief Derive native speculative verifier draws without advancing mutable RNG state.
 *
 * The original target input position identifies a comparison's history. A
 * leaf may shorten the proposal block without changing draws for shared rows;
 * neither extra rejected rows nor a carried correction advances an RNG cursor.
 */
#pragma once

#include "DeepSeekV4DSparkVerification.h"
#include "../common/SamplingMath.h"

#include <climits>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_DSPARK_VERIFY_RANDOM_HD __host__ __device__ inline
#else
#define LLAMINAR_DSPARK_VERIFY_RANDOM_HD inline
#endif

namespace llaminar2::deepseek4
{
/** @brief Separate the official Markov draft stream from target decisions. */
inline constexpr std::uint64_t kDSparkVerifierRNGDomain = 0xE7037ED1A0B428DBull;

/** @brief Position-keyed target draw purposes. Boundary draws never change acceptance decisions. */
enum class DSparkVerifierDrawPurpose : int { Acceptance = 1, Residual = 2, BoundarySample = 3 };

/**
 * @brief Address one target decision by absolute prediction-input position and purpose.
 * @param seed Request-owned published seed.
 * @param targetPosition Position whose target logits are consumed, starting with the anchor row.
 * @param purpose Explicit disjoint stream within that position.
 * @return Bit-identical CPU/GPU threshold, or a negative sentinel for an invalid position.
 */
[[nodiscard]] LLAMINAR_DSPARK_VERIFY_RANDOM_HD float dsparkVerifierUniform(
    std::uint64_t seed, int targetPosition, DSparkVerifierDrawPurpose purpose) noexcept
{
    if (targetPosition < 0) return -1.0f;
    return sampling_math::mtp_spec_threshold_from_seed(seed ^ kDSparkVerifierRNGDomain, targetPosition,
                                                      static_cast<int>(purpose));
}

/**
 * @brief Match exact verifier outputs to their p/q acceptance and residual draws.
 * @param seed Request-owned seed; never derived from previous draws.
 * @param frontier Position of the uncommitted anchor consumed by row zero.
 * @param row Offset into the selected target comparison prefix.
 * @return Both disjoint thresholds, or invalid draws if the absolute position overflows.
 */
[[nodiscard]] LLAMINAR_DSPARK_VERIFY_RANDOM_HD DSparkVerificationDraws dsparkVerifierDraws(
    std::uint64_t seed, int frontier, int row) noexcept
{
    if (row < 0 || frontier < 0 || row > INT_MAX - frontier) return {-1.0f, -1.0f};
    const int position = frontier + row;
    return {dsparkVerifierUniform(seed, position, DSparkVerifierDrawPurpose::Acceptance),
            dsparkVerifierUniform(seed, position, DSparkVerifierDrawPurpose::Residual)};
}
} // namespace llaminar2::deepseek4

#undef LLAMINAR_DSPARK_VERIFY_RANDOM_HD
