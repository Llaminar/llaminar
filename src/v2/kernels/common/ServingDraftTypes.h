/**
 * @file ServingDraftTypes.h
 * @brief What a serving body leaves behind for each row while it is open which drafts count.
 *
 * A body that computes drafts reads the live recurrent state and does not change it. For each row it writes what the row
 * would do to the state. When the drafts have been compared with the tokens that were drawn, one kernel applies the rows that
 * count, with the arithmetic of the ordinary step, so the state has the bytes of a serial decode. The hidden rows are kept
 * the same way: the predictor needs the one before each token.
 */
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SERVING_DRAFT_RULE __host__ __device__ inline
#else
#define SERVING_DRAFT_RULE inline
#endif

namespace llaminar2::serving_drafts
{
/** @return Floats of the trace of one row and head of a recurrence: its normalized key, the correction of each value column and the decay. */
SERVING_DRAFT_RULE constexpr int recurrenceTraceFloats(int key_width, int value_width) { return (key_width + value_width + 1 + 15) / 16 * 16; }

/** @brief Layout and settlement law for one traced per-seat state. */
enum class TracedStateKind : std::uint32_t
{
    Recurrence = 0,         ///< GDN matrix recurrence [heads, key_width, value_width].
    ChannelConvolution = 1, ///< GDN short-conv [channels, history] (channel-major).
    RowHistory = 2,         ///< Rolling row tail [history, channels] (row-major, e.g. PLE token & conv history).
    GroupedRowHistory = 3,  ///< Modular group tail [history, channels] (row-major, e.g. QSA incomplete pool raw keys).
};

/** @brief One state of a layer: where it lies for each seat, and the trace of the rows of a body. */
struct TracedState
{
    float *bank;                 ///< seats x floats.
    const float *trace;          ///< Recurrence: rows x heads x recurrenceTraceFloats(). History/conv: rows x channels.
    std::uint64_t floats;        ///< Of one seat.
    std::uint32_t first_block;   ///< Of the kernel that applies the traces.
    std::int32_t heads;          ///< Of a recurrence. Zero for non-recurrence states.
    std::int32_t key_width, value_width;
    std::int32_t channels, history; ///< Channels and remembered history rows (<= 9 for RowHistory, <= 4 for GroupedRowHistory).
    std::uint32_t key_major;     ///< Recurrence: values of one key lie together.
    TracedStateKind kind = TracedStateKind::Recurrence;
};
/** Elements of a state that one block changes, at most. */
inline constexpr std::uint64_t kStateElements = 4096;
/** @return The same for this state: whole channels for convolutions and row histories. */
SERVING_DRAFT_RULE std::uint64_t blockElements(const TracedState &s)
{
    if (s.kind == TracedStateKind::Recurrence || s.heads > 0) return kStateElements;
    const std::uint64_t h = static_cast<std::uint64_t>(s.history > 0 ? s.history : 1);
    const std::uint64_t whole = (kStateElements / h) * h;
    return whole > 0 ? whole : h;
}
SERVING_DRAFT_RULE std::uint32_t blocksOf(const TracedState &s) { return static_cast<std::uint32_t>((s.floats + blockElements(s) - 1u) / blockElements(s)); }

/** @brief Hidden rows, and the states that wait for the choice. */
struct DraftBinding
{
    const float *hidden;         ///< Of the body of the model that ran last: rows x width.
    const float *predicted;      ///< The same of the predictor.
    float *pending;              ///< seats x width: behind the last row that a request keeps. Part of the state of a seat.
    float *drafted;              ///< seats x width: behind the last draft.
    float *pairs;                ///< rows x width: the hidden row before each row of the next body of the predictor.
    std::uint32_t width;
    std::uint32_t state_count, blocks; ///< Without recurrent state zero.
    const TracedState *states;
};
/** @brief What a drafter with a context of its own takes over from a body of the model: only rows that count. */
struct KeptRows
{
    float *features;             ///< rows x width, as the body left them. The rows that count come to the front.
    std::uint32_t width;
    std::uint32_t most_rows;     ///< Of any body for several requests.
    std::int32_t *count;         ///< Rows that count.
    std::int32_t *positions;     ///< Of each of them in its request.
    std::uint32_t *seats;        ///< Whose they are.
};
} // namespace llaminar2::serving_drafts
