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
    /// Execution-side word: which of the consecutive rings at `ring`, `window` records each, belongs to each request. Null: there is one ring.
    const std::uint32_t *seat = nullptr;
    int requests = 1;                        ///< Concurrent serving requests drafted together (1..8).
    /// Optional live query prefix in [1, blockRows] for terminal-layer dead-row trimming (Track 113); 0 runs all blockRows queries while keeping all blockRows keys visible.
    int queryRows = 0;
    DeepSeekV4AttentionArithmetic arithmetic = DeepSeekV4AttentionArithmetic::FixedFP32;
};

/**
 * @brief CPU implementation of the DSpark visibility contract.
 * @param args Authenticated stage and immutable committed context.
 * @param decodedContext Admitted non-aliasing scratch; only min(frontier, window) records are decoded.
 * @throws std::invalid_argument If the work geometry, position span or live scratch extent is invalid.
 */
void runCPUDeepSeekV4DSparkBlockAttention(const DSparkBlockAttentionArgs &args, std::span<float> decodedContext);

#ifdef HAVE_CUDA
/**
 * @brief Record one tensor-core launch for the exact noncausal proposal block width.
 * @param args Immutable packed ring, tentative keys and queries, and disjoint output on the same device.
 * @param exactStream Non-null native stream owning those inputs and the output publication.
 * @throws std::invalid_argument If the stream, operands or admitted launch geometry are invalid.
 * @details The kernel consumes only min(frontier, window) committed keys at replay. It
 * uses the target's BF16-fragment arithmetic without the target's causal/CSA selection law.
 */
void runCUDADeepSeekV4DSparkBlockAttention(const DSparkBlockAttentionArgs &args, void *exactStream);
#endif

/** @brief Exact committed/tentative HC tape write for one manifested layer. */
struct DSparkHCCaptureArgs
{
    int rows;           ///< Exact live capture rows after selecting the source suffix.
    int hc;             ///< Original ordered residual branches.
    int hidden;         ///< Width of one residual branch.
    int captures;       ///< Count of manifested capture roles per row.
    int capture;        ///< This layer's ordinal in the authenticated capture order.
    const float *trunk; ///< Original [rows, hc, hidden] FP32 trunk prefix or selected suffix.
    float *output;      ///< Disjoint [rows, captures, hidden] tape, other ordinals untouched.
};

/** @brief Publish the ordered FP32 mean over HC branches into just this layer's feature slice. */
void runCPUDeepSeekV4DSparkHCCapture(const DSparkHCCaptureArgs &args);
} // namespace llaminar2::deepseek4
