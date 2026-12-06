/**
 * @file DeepSeekV4VerifierSparseAttention.h
 * @brief Participant-local sparse target attention over a speculative frame.
 *
 * The verified slice contains generated text input positions. The committed
 * prefix may include images and owns their already packed keys. Query rows do
 * not reinterpret generated token IDs as an image span.
 */
#pragma once

#include "DeepSeekV4Kernels.h"
#include "DeepSeekV4SpeculativeBankGeometry.h"

#include <cstddef>
#include <span>

namespace llaminar2::deepseek4
{
/** @brief Two physically separate read-only owners for one packed bank. */
struct DeepSeekV4VerifierPackedKeys
{
    std::span<const std::uint8_t> committed;
    std::span<const std::uint8_t> pending;
};

/** @brief Exact host views for one grouped serial-arithmetic attention invocation. */
struct DeepSeekV4CPUVerifierSparseAttention
{
    DeepSeekV4VerifierFrame frame;            ///< Original CPU frontier and exact anchor/proposal width.
    int heads;                               ///< Original number of local query heads.
    PackedKVEntryFormat format;               ///< Original raw and compression KV record geometry.
    float scale;                             ///< Original softmax scale.
    RopePolicy rope;                          ///< Original rotary policy (output de-rotation).
    int ratio;                               ///< Native mask: no pool (0), CSA (4) or HCA (128).
    int topK;                                ///< Exact CSA selector stride, zero otherwise.
    std::span<const float> queries;           ///< [rows, heads, D], already normalized/rotated.
    std::span<const float> currentKeys;       ///< [rows, D]; only used for each query's own unmaterialized raw key.
    std::span<const float> sinks;             ///< [heads] original sink logits.
    DeepSeekV4VerifierPackedKeys raw;         ///< Committed: entire ring; pending: preceding leaf keys (rows - 1).
    DeepSeekV4VerifierPackedKeys pool;        ///< Compact committed and pending visible compressed keys (no inactive suffix).
    std::span<const std::int32_t> selected;   ///< [rows, topK] ascending original CSA pool IDs, trailing -1.
    std::span<float> output;                  ///< [rows, heads, D], no alias with any key or query owner.
};

/**
 * @brief Pack exact grouped QAT values into pending raw records, with no committed-ring mutation.
 * @param frame Exact target invocation bounds and number of projection rows.
 * @param format Original raw KV format, including native scale/rotary/padding bytes.
 * @param currentKeys Fresh per-input KV projections [rows, headDim].
 * @param pendingRaw Exact distinct output view [rows, entryBytes], in original position order.
 * @details Retain all live rows even across a window wrap: previous pending
 * rows can be needed by another row of the same leaf, and only the accepted
 * prefix later chooses which packed rows to leave in the original ring.
 */
void runCPUDeepSeekV4VerifierPackRaw(DeepSeekV4VerifierFrame frame, PackedKVEntryFormat format,
    std::span<const float> currentKeys, std::span<std::uint8_t> pendingRaw);

#ifdef HAVE_CUDA
/** @brief Exact tentative CUDA raw storage; no ring or frontier pointer is writable here. */
struct DeepSeekV4CUDAVerifierPackRaw
{
    int rows;                     ///< Exact live target rows of this retained leaf.
    PackedKVEntryFormat format;    ///< Original target FP8/rotary layout, including metadata bytes.
    const float *currentKeys;      ///< [rows, headDim] untouched QAT projection results.
    std::uint8_t *pendingRaw;      ///< [rows, entryBytes] contiguous in verifier-input order.
};

/**
 * @brief Pack exact grouped QAT values into disjoint CUDA pending records.
 * @param args Sealed format, addresses and exact live rows of this retained child.
 * @param exactStream Owning CUDA stream; no default stream or synchronization.
 * @details Unlike an ordinary raw ring write, no position-based overwrite or
 * suffix selection is legal. Even a row outside the final window can be the
 * earlier state of a later same-transaction query or an accepted short prefix.
 */
void runCUDADeepSeekV4VerifierPackRaw(const DeepSeekV4CUDAVerifierPackRaw &args, void *exactStream);
#endif

/**
 * @brief Compute all live verifier row/head tasks with the ordinary CPU serial arithmetic.
 * @param args Exact native operand views from one target layer's original owners.
 * @details Raw history is packed, including keys earlier in this same leaf.
 * Only the query's own raw key uses current projection scratch. Pool records
 * may appear exactly at their native completion boundary. Workers never write
 * either bank. There is one grouped workshare, not a series of serial calls.
 */
void runCPUDeepSeekV4VerifierSparseAttention(const DeepSeekV4CPUVerifierSparseAttention &args);
/** @brief CUDA verifier operands borrowing original state and distinct tentative records. */
struct DeepSeekV4CUDAVerifierSparseAttention
{
    int rows;                     ///< Exact anchor/proposal input rows, not launch capacity.
    int contextLimit;             ///< Original admitted request context.
    int window;                   ///< Original raw ring slots.
    int heads;                    ///< Actual query heads of this participant.
    PackedKVEntryFormat format;   ///< Original native ring and attention pool layout.
    float scale;                  ///< Original softmax scale.
    RopePolicy rope;              ///< Original inverse RoPE policy.
    int ratio;                    ///< No pool (0), CSA (4), or HCA (128).
    int topK;                     ///< Original CSA selector stride, zero elsewhere.
    const std::int32_t *originalFrontier; ///< Borrowed controller word; not advanced by a verifier leaf.
    const float *query;           ///< FP32 [rows, heads, D], normalized and rotated.
    const float *chunkKV;         ///< FP32 [rows,D]; only a row's own key uses its staging.
    const float *sinks;           ///< Original logits [heads].
    const std::uint8_t *rawRing;  ///< Read-only committed packed ring [window].
    const std::uint8_t *pendingRaw; ///< Read-only tentative packed rows [rows].
    const std::uint8_t *pool;     ///< Read-only committed pool with original context capacity.
    const std::uint8_t *pendingPool; ///< Newly completed pool rows ordered relative to frontier/ratio.
    const std::int32_t *selected; ///< CSA top-k IDs [rows,topK]; only the contiguous live prefix is valid.
    float *output;                ///< Distinct FP32 [rows, heads,D].
    float *partial;               ///< Distinct original serial split layout; inactive slots remain untouched.
    std::int32_t *splitOffsets;   ///< Distinct transient device schedule [rows + 1]; terminal entry is live split count.
};

/**
 * @brief Record device-sized sparse verification into an owned native CUDA capture.
 * @param args Original immutable operands, actual verifier width and distinct preallocated outputs.
 * @param exactStream Non-null non-default stream of the owning capture edge.
 * @details A device producer publishes the compact split schedule and sets the
 * work node's actual CTA count before it can launch. The fixed-size original
 * combine follows that node; no host count, eager launch or capacity grid is
 * admitted. Each final graph import owns its own native update handle.
 */
void runCUDADeepSeekV4VerifierSparseAttention(const DeepSeekV4CUDAVerifierSparseAttention &args, void *exactStream);

} // namespace llaminar2::deepseek4
