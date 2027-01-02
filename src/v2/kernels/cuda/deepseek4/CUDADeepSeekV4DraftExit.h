/**
 * @file CUDADeepSeekV4DraftExit.h
 * @brief Everything between the last FFN sum of a split drafter and its vocabulary head, as one launch.
 *
 * It updates the residual streams, mixes them into head coefficients, and publishes the raw and the normalized head row. As a stream write, a projection and a
 * head read this took 49 us, most of it launches and memory trips one after the other. Here one block owns a row and keeps its streams in registers.
 *
 * The sums run in an order of their own: 256 chains of 16 columns, pairs of lanes, then the warps in order. The results only shape proposals, and the target
 * verifies each of them. They do not depend on the number of rows.
 */
#pragma once

#include "collective/PeerPushReduction.h"

namespace llaminar2::deepseek4
{
struct CUDADraftExit
{
    static constexpr int kStreams = 4, kHidden = 4096;
    /** @return Whether the launch has this shape. Its mixer is FP32. Everything else keeps the separate kernels. */
    [[nodiscard]] static constexpr bool admits(int hidden, int hc) noexcept { return hidden == kHidden && hc == kStreams; }

    int rows = 0;
    const float *block = nullptr;        ///< [rows, hidden] complete FFN output (or local partial when @c sum is set).
    const float *post = nullptr;         ///< [rows, 4] write weights of the last read.
    const float *comb = nullptr;         ///< [rows, 4 sources, 4 streams] of the last read.
    float *trunk = nullptr;              ///< [rows, 4, hidden], updated in place.
    const float *mixer = nullptr;        ///< [4, 4 * hidden] head mixer.
    const float *scale = nullptr;        ///< [1].
    const float *base = nullptr;         ///< [4].
    const float *gain = nullptr;         ///< [hidden] output norm.
    float normEps = 0.f, hcEps = 0.f, outputEps = 0.f;
    float *raw = nullptr;                ///< [rows, hidden] head row before its norm.
    float *normalized = nullptr;         ///< [rows, hidden].
    PeerPushBinding sum{};               ///< Optional multi-channel inline rank-ordered sum of @c block (channel @p r per row).
};

/**
 * @brief Record one block per row.
 * @throws std::invalid_argument For incomplete operands. @throws std::runtime_error When the launch is refused.
 */
void recordCUDADraftExit(const CUDADraftExit &exit, void *exactStream);
} // namespace llaminar2::deepseek4
