/**
 * @file DeepSeekV4VerifierScratchGeometry.h
 * @brief Admission-time exact per-row scratch quotes shared by the verifier grid and its workspace.
 *
 * These quotes size the reusable storage of one participant, not the live grid.
 */
#pragma once

#include "DeepSeekV4Kernels.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
/** @brief Native tensor-core compute/merge head tile; includes the last partial group. */
inline constexpr int kDeepSeekV4VerifierSparseHeadTile = 16;

/**
 * @brief Quote FP32 slots of the original serial partition layout.
 * @param rows Largest admitted input width of this serial graph family.
 * @param heads Participant-local head count.
 * @param headDim Native channel count.
 * @return Number of floats to contribute to the participant workspace BOM.
 */
[[nodiscard]] inline std::size_t quoteCUDADeepSeekV4VerifierSparsePartialFloats(int rows, int heads, int headDim)
{
    if (rows <= 0 || heads <= 0 || headDim <= 0 || headDim > kMaxHeadDim || headDim % 2)
        throw std::invalid_argument("DeepSeek-V4 verifier sparse workspace geometry");
    const auto groups = 1u + (static_cast<std::uint64_t>(heads) - 1) / kDeepSeekV4VerifierSparseHeadTile;
    const auto partitions = static_cast<std::uint64_t>(rows) * groups * kDeepSeekV4SparseAttentionChunks;
    const auto region = static_cast<std::size_t>(kDeepSeekV4VerifierSparseHeadTile) * (2 + headDim);
    if (partitions > std::numeric_limits<int>::max() ||
        partitions > std::numeric_limits<std::size_t>::max() / sizeof(float) / region)
        throw std::overflow_error("DeepSeek-V4 verifier sparse workspace or launch index overflow");
    return static_cast<std::size_t>(partitions) * region;
}

/**
 * @brief Quote FP32 slots for the index scores of every admitted row, on either backend.
 * @param rows Exact admitted verifier width.
 * @param contextLimit Original admitted context.
 * @return Number of floats to contribute to the participant workspace BOM.
 */
[[nodiscard]] inline std::size_t quoteDeepSeekV4VerifierIndexerScoreFloats(int rows, int contextLimit)
{
    if (rows <= 0 || rows > contextLimit)
        throw std::invalid_argument("DeepSeek-V4 verifier indexer original rows and context");
    const auto slots = static_cast<std::uint64_t>(contextLimit / 4);
    const auto tiles = slots ? 1 + (slots - 1) / kDeepSeekV4IndexerScoreThreads : 0;
    if (tiles * rows > std::numeric_limits<int>::max() ||
        slots * rows > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::overflow_error("DeepSeek-V4 verifier indexer workspace or launch index overflow");
    return static_cast<std::size_t>(slots * rows);
}
} // namespace llaminar2::deepseek4
