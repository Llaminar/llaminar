/**
 * @file DeepSeekV4DSparkKernels.h
 * @brief Draft-only operations with deliberately noncausal block visibility.
 *
 * The generation owner binds a committed, immutable stage ring and temporary
 * block projections. These operations never publish target or draft state.
 */
#pragma once

#include "DeepSeekV4Kernels.h"

#include <span>

namespace llaminar2::deepseek4
{
/**
 * @brief Sink-normalized attention over committed context plus the whole draft block.
 * @details Each query sees the same sequence: live ring slots in increasing
 * physical order, then all block rows. Query position changes RoPE only, not
 * visibility. This typed operation cannot select causal or compressed keys.
 */
struct DSparkBlockAttentionArgs
{
    int blockRows = 0;                       ///< Exact fixed draft width, not verified proposal count.
    int heads = 0;                           ///< Query heads, all sharing the same latent keys/values.
    PackedKVEntryFormat format;              ///< Native packed context record geometry.
    int window = 0;                          ///< Capacity in packed records; not the live key count.
    float scale = 1.0f;                      ///< Softmax logit scale, typically headDim^-0.5.
    RopePolicy rope;                         ///< Inverse rotation on the output at each query position.
    const std::int32_t *positions = nullptr; ///< Absolute positions [n,n+blockRows); n is the committed frontier.
    const float *query = nullptr;            ///< [blockRows, heads, headDim] rotated queries.
    const float *blockKV = nullptr;          ///< [blockRows, headDim] temporary QAT projections.
    const std::uint8_t *ring = nullptr;       ///< Committed stage's packed ring, indexed by physical slot.
    const float *sinks = nullptr;            ///< [heads] unnormalized sink logits.
    float *output = nullptr;                 ///< [blockRows, heads, headDim], distinct from query.
};

/**
 * @brief CPU implementation of the DSpark visibility contract.
 * @param args Authenticated stage and immutable committed context.
 * @param decodedContext Admitted non-aliasing scratch; only min(frontier, window) records are decoded.
 * @throws std::invalid_argument If the work geometry, position span or live scratch extent is invalid.
 */
void runCPUDeepSeekV4DSparkBlockAttention(const DSparkBlockAttentionArgs &args, std::span<float> decodedContext);
} // namespace llaminar2::deepseek4
