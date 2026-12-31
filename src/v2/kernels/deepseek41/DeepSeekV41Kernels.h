/**
 * @file DeepSeekV41Kernels.h
 * @brief Allocation-free DeepSeek-V4.1 primitive contracts.
 *
 * Only operations whose definition differs from DeepSeek-V4 live here. The stream write, the grouped output
 * projection and sqrt-softplus routing are unchanged and come from kernels/deepseek4/DeepSeekV4Kernels.h.
 *
 * Every value at position p depends on positions [0, p] only, and no result depends on how rows are split into
 * chunks: stored state is rounded coarsely, so one differing bit could otherwise move an entry by a whole step.
 * Mathematical source: deepseek-ai/DeepSeek-V4.1-Flash-1214 inference/{model,kernel}.py; oracle:
 * python/reference/deepseek41.py.
 */
#pragma once

#include "DeepSeekV41KVFormat.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <cmath>
#include <cstdint>

namespace llaminar2::deepseek41
{
using deepseek4::RopePolicy;

/**
 * @brief Frequency of rotation pair @p pair, in the operation order of the official precompute_freqs_cis.
 * @details deepseek4::math::ropeFrequency raises the base to the negative exponent instead. That differs in the last bit for
 * some pairs, and the position multiplies this error: at one million tokens it is 0.015 rad.
 */
DSV4_HD float ropeFrequency(const RopePolicy &policy, int pair)
{
    const float frequency = 1.0f / powf(policy.base, 2.0f * static_cast<float>(pair) / static_cast<float>(policy.ropeDim));
    if (!policy.yarn) return frequency;
    const float ramp = fminf(fmaxf((static_cast<float>(pair) - policy.rampLow) / (policy.rampHigh - policy.rampLow), 0.0f), 1.0f);
    const float smooth = 1.0f - ramp;
    return frequency / policy.factor * (1.0f - smooth) + frequency * smooth;
}

/** @brief Rotate the trailing rotary channels of one head vector in place; @p inverse rotates back. */
DSV4_HD void rotateTail(float *data, int width, const RopePolicy &policy, int position, bool inverse)
{
    float *tail = data + (width - policy.ropeDim);
    for (int pair = 0; pair < policy.ropeDim / 2; ++pair)
    {
        const float angle = static_cast<float>(position) * ropeFrequency(policy, pair);
        const float c = cosf(angle), s = inverse ? -sinf(angle) : sinf(angle);
        const float x0 = tail[2 * pair], x1 = tail[2 * pair + 1];
        tail[2 * pair] = x0 * c - x1 * s;
        tail[2 * pair + 1] = x0 * s + x1 * c;
    }
}

/** @brief Contiguous absolute positions [first, first + rows). */
struct RowSpan
{
    int first = 0, rows = 0;
    DSV4_HD constexpr int end() const noexcept { return first + rows; }
    /** @brief Groups of @p ratio tokens that end inside the span: [firstGroup, endGroup). */
    DSV4_HD constexpr int firstGroup(int ratio) const noexcept { return first / ratio; }
    DSV4_HD constexpr int endGroup(int ratio) const noexcept { return end() / ratio; }
};

/**
 * @brief Single-pass hyper-connection mixer.
 * @details Yields the write weights of its own sublayer and the read weights of the NEXT one, so the read of a
 * sublayer never waits for its mixer. The product flat(trunk) . fn^T belongs to the primitive, because its sums are 4 * hidden
 * terms long: kMixLanes interleaved partial sums, folded in halves, keep the error of one FP32 chain out of every stream.
 */
inline constexpr int kMixLanes = 64;
struct HCMixArgs
{
    int rows = 0, hidden = 0, sinkhornIters = 20;
    float normEps = 0, hcEps = 0;
    const float *trunk = nullptr;                ///< [rows, 4, hidden].
    const float *weight = nullptr;               ///< fn [24, 4 * hidden].
    float *mixes = nullptr;                      ///< Scratch [rows, 24]: the product, not yet normalized.
    const float *scale = nullptr, *base = nullptr; ///< [3], [24].
    float *nextPre = nullptr;                    ///< [rows, 4].
    float *post = nullptr;                       ///< [rows, 4].
    float *comb = nullptr;                       ///< [rows, 4 source, 4 destination].
};

/** @brief `out = rms(sum pre[j] * trunk[j]) * gain`. */
struct HCReadArgs
{
    int rows = 0, hidden = 0;
    float eps = 0;
    const float *trunk = nullptr, *pre = nullptr, *gain = nullptr;
    float *output = nullptr; ///< [rows, hidden].
};

/** @brief Add the gated n-gram value to every residual stream, in place. */
struct EngramWriteArgs
{
    int rows = 0, hidden = 0;
    float eps = 0;
    const float *projected = nullptr; ///< [rows, 5, hidden]: one key per stream, then the shared value.
    const float *weight = nullptr;    ///< [4, hidden] product of the learned query and key weights.
    const std::uint8_t *enabled = nullptr; ///< Optional [rows]; zero leaves the row unchanged (image spans).
    float *trunk = nullptr;           ///< [rows, 4, hidden].
};

/** @brief Rounding applied to a head vector after rotation. */
enum class HeadRounding : std::uint8_t { None, WindowKV, IndexKey };

/** @brief Optional RMS norm with gain, rotation at the row's position, optional rounding; in place. */
struct HeadArgs
{
    RowSpan span;
    int heads = 1, dim = 0;
    bool normalize = false;
    float eps = 0;
    const float *gain = nullptr; ///< [dim], required when normalizing.
    RopePolicy rope;             ///< ropeDim 0 disables rotation.
    HeadRounding rounding = HeadRounding::None;
    float *data = nullptr;       ///< [rows, heads, dim].
};

/**
 * @brief Pool the groups completed by the span into normalized, unrotated latents, then keep the open group.
 * @details Ratio 1 is a projection and has neither score nor carry. The latent stays unrotated because the index
 * key projection reads it.
 */
struct CompressArgs
{
    RowSpan span;
    int ratio = 1, dim = 0;
    float eps = 0;
    const float *kv = nullptr, *score = nullptr;     ///< [rows, dim] projections of this span.
    float *carryKV = nullptr, *carryScore = nullptr; ///< [ratio, dim] projections of the open group, slot p % ratio.
    const float *gain = nullptr;                     ///< [dim].
    float *latent = nullptr;                         ///< [completed groups, dim].
};

/** @brief Rotate group vectors at their first token and store them as compressed KV or index keys. */
struct PublishArgs
{
    enum class Record : std::uint8_t { CompressedKV, IndexKey };
    RowSpan span;
    int ratio = 1, dim = 0, poolRows = 0;
    Record record = Record::CompressedKV;
    const float *gain = nullptr; ///< RMS norm gain, or null when the values are already normalized.
    float eps = 0;
    RopePolicy rope;
    const float *values = nullptr;  ///< [completed groups, dim]; not modified.
    std::uint8_t *pool = nullptr;   ///< [poolRows, record bytes].
};

/** @brief How a shortlist uses the two-level candidate selection. */
enum class CandidateUse : std::uint8_t { None, Publish, Restrict };

/**
 * @brief Select the best compressed entries of every query row.
 * @details score(p, b) = sum_h relu(q[p,h] . k[b]) * (w[p,h] * weightScale). Order: higher score, then lower
 * entry; results ascend and unused slots are -1. Publish additionally keeps the best blocks of entries, always
 * including the newest one. Restrict scores only entries of the blocks an earlier layer kept.
 */
struct ShortlistArgs
{
    RowSpan span;
    int heads = 0, dim = 0, ratio = 1, topK = 0, poolRows = 0;
    const float *query = nullptr;       ///< [rows, heads, dim] rotated and rounded.
    const float *weights = nullptr;     ///< [rows, heads].
    float weightScale = 1;
    const std::uint8_t *pool = nullptr; ///< [poolRows, 68].
    CandidateUse use = CandidateUse::None;
    int candidateBlocks = 0, blockSize = 0;
    std::int32_t *candidates = nullptr; ///< [rows, candidateBlocks] ascending block ids, -1 unused; read by Restrict.
    int scoreRows = 0;                  ///< Rows per pass; bounds the scratch.
    float *scores = nullptr;            ///< [scoreRows, scoreStride()].
    std::int32_t *selected = nullptr;   ///< [rows, topK].
    /** @brief Scores one row needs: every entry, or every entry of its candidate blocks. */
    [[nodiscard]] std::size_t scoreStride() const noexcept
    {
        const auto all = static_cast<std::size_t>(poolRows);
        const auto kept = static_cast<std::size_t>(candidateBlocks) * static_cast<std::size_t>(blockSize);
        return use == CandidateUse::Restrict && kept < all ? kept : all;
    }
};

/**
 * @brief Attend over the raw window and the shortlist, rotate back and round.
 * @details Queries may be the trailing rows of the keys: behind the last KV source a layer computes fewer outputs
 * than it has inputs. Keys ascend by position, then by entry.
 */
struct AttentionArgs
{
    RowSpan queries, keys;               ///< keys.end() == queries.end().
    int heads = 0, dim = 0, window = 0, topK = 0; ///< topK 0: window only.
    float scale = 1;
    RopePolicy rope;
    const float *query = nullptr;        ///< [queries.rows, heads, dim].
    const float *chunkKV = nullptr;      ///< [keys.rows, dim] rounded.
    const std::uint8_t *ring = nullptr;  ///< [window, 528] rows before keys.first.
    const std::uint8_t *pool = nullptr;  ///< Compressed KV of the source layer.
    const std::int32_t *selected = nullptr; ///< [queries.rows, topK].
    const float *sinks = nullptr;        ///< [heads].
    float *output = nullptr;             ///< [queries.rows, heads, dim].
};

/** @brief Store the last @c window rows; runs after every reader of the previous ring. */
struct WindowStoreArgs
{
    RowSpan span;
    int dim = 0, window = 0;
    const float *kv = nullptr;    ///< [rows, dim] rounded.
    std::uint8_t *ring = nullptr; ///< [window, 528], slot p % window.
};

/** @name CPU implementations
 * Rows are distributed over the OpenMP team; no result depends on the team or on the instruction set.
 * @throws std::invalid_argument for missing operands or impossible geometry, before any write.
 * @{ */
void cpuHCMix(const HCMixArgs &args);
void cpuHCRead(const HCReadArgs &args);
void cpuEngramWrite(const EngramWriteArgs &args);
void cpuHeads(const HeadArgs &args);
void cpuCompress(const CompressArgs &args);
void cpuPublish(const PublishArgs &args);
void cpuShortlist(const ShortlistArgs &args);
void cpuAttention(const AttentionArgs &args);
void cpuWindowStore(const WindowStoreArgs &args);
/** @} */
} // namespace llaminar2::deepseek41
