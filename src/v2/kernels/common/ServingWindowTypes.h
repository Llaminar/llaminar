/**
 * @file ServingWindowTypes.h
 * @brief Device memory of a captured serving window, the same for CUDA and HIP.
 *
 * These types name addresses and sizes. The host uses them to price and to fill the memory, the kernels of both
 * backends to run a window.
 */
#pragma once

#include "kernels/common/PagedAttentionGeometry.h"
#include "kernels/common/ServingGroupRules.h"
#include "kernels/common/ServingPenaltyRules.h"
#include "kernels/common/ServingStepRules.h"

#include <cstdint>

namespace llaminar2::serving_window
{
/** @brief Where one kind of row lies in a frame, for the copies between a frame and the host. */
struct CopiedSection
{
    std::uint64_t offset;      ///< In the frame, a multiple of 256.
    std::uint32_t lead_bytes;  ///< In front of the rows.
    std::uint32_t row_bytes, row_tokens;
};

/** @brief Commands of the host and the length of the window. */
struct WindowOrder
{
    std::uint32_t steps, commands;
    std::uint32_t late;        ///< Written by the device: commands that did not fit any more.
    std::uint32_t reserved;
    const serving_step::Command *command;
};

/** @brief Device addresses of a session; fixed before any recording. */
struct RepeatBinding
{
    const serving_penalty::DrySettings *settings; ///< Of each seat.
    std::uint32_t *matches;                       ///< seats x 2 x context: match lengths after this output and after the last one.
    std::uint32_t *penalties;                     ///< seats x vocabulary, the bits of a float; the sampler subtracts it.
};
/** @brief One recurrent state of a layer: a place for each seat, and its place in an image of all layers. */
struct StateSpan { std::uint8_t *bank; std::uint64_t bytes, offset; };
/** @brief Recurrent state of the seats and the bank of saved images. Without spans the model has none. */
struct StateBinding
{
    const StateSpan *spans;
    std::uint32_t span_count;
    std::uint8_t *images;                         ///< One for each checkpoint slot.
    std::uint64_t image_bytes;                    ///< A multiple of 4.
};
/**
 * @brief Rows that the host has copied up from a lower tier. The place of each section is that of a frame.
 *
 * There is room for one request at a time, see serving_step::stage().
 */
struct StagingBinding
{
    std::uint8_t *pages;                          ///< serving_step::State::staging_rows, as whole frames. Null without a lower tier.
    std::uint8_t *image;                          ///< Recurrent state behind the last row, like a saved image, or null.
    float *logits;                                ///< Of the last row of a whole prompt.
};
struct WindowBinding
{
    serving_step::State *state;
    serving_step::Window *window;
    WindowOrder *order;
    const std::int32_t *sampled;      ///< A token for each row of the body that has just run.
    std::uint8_t *frames;
    std::uint64_t frame_bytes;
    const CopiedSection *sections;
    std::uint32_t section_count;
    RepeatBinding repeats;
    StateBinding states;
    serving_group::Binding group;     ///< Of a card that computes with others.
    std::int32_t *storage_ok;         ///< Optional retained-storage healthy flag (1 on open; 0 fails window).
    std::int32_t *storage_error;      ///< Optional retained-storage error code (0 on open).
    const float *draft_confidence;    ///< Optional device raw confidence logits from block drafter (requests x most_drafts).
};

/** @brief What a captured body of the model reads. One set is enough: only one body runs at a time. */
struct BodyInput
{
    std::int32_t *tokens;                   ///< One for each row.
    std::int32_t *positions;                ///< Of each row in its request.
    std::uint32_t *fed;                     ///< Tokens of each request in its pages after the body; for the sampler.
    std::int32_t *drafted;                  ///< rows x kMaxDrafts: the drafts of the request up to this row, then -1. Null without a predictor.
    paged_attention::DecodeWork *decode;    ///< Attention of a body for several requests.
    paged_attention::PrefillWork *piece;    ///< Attention of a piece of a prompt.
};

/** @brief What the host reads after a window: the seats, and the outputs that it has not seen yet. */
struct WindowReport
{
    std::int32_t healthy;                               ///< Zero if the window could not run its work.
    std::uint32_t late;
    std::uint32_t refused;                              ///< Operations against the page rules, see serving_pages::PagePool.
    std::uint32_t count[serving_step::kMaxSeats];       ///< New outputs of each seat.
    serving_step::Seat seat[serving_step::kMaxSeats];
    // Of a card in a group.
    serving_group::Stop stop;
    std::uint32_t failed;                               ///< serving_group::Failure bits.
    std::uint64_t fingerprint;                          ///< Of the bookkeeping: seats, tokens, pages and the prefix index.
};
struct ReportBinding
{
    /** @brief How much of a request the host knows. */
    struct Known { std::uint64_t id; std::uint32_t tokens, reserved; };
    Known *known;                 ///< Of each seat.
    WindowReport *report;
    std::int32_t *outputs;        ///< seats x most_outputs.
    std::uint32_t most_outputs;   ///< One more than the steps of the longest window: a permission can release a first output.
};
/** @brief Diagnostic: the logits behind the latest outputs of each seat. */
struct LogitRecord
{
    float *values;                ///< seats x places x vocabulary; output i of a request is at place i modulo places.
    std::uint32_t places;         ///< As many as a report can have outputs of one seat.
    std::uint32_t vocabulary;
};
/** @brief Settings of one request, fixed at admission. */
struct SeatSampling
{
    std::uint64_t seed;             ///< Never zero; the host resolves a random one.
    float temperature;              ///< Zero: always the best token.
    float top_p;
    std::uint32_t top_k;            ///< Zero: the whole vocabulary.
    float repetition, presence, frequency;
    std::uint32_t penalized;        ///< Whether any penalty applies.
    std::uint32_t repeats;          ///< Whether DRY is one of them.
};

/** Candidates that one block of the vocabulary passes on. */
inline constexpr int kSampledCandidates = 256;
/** Tokens of the vocabulary per block of the first kernel. */
inline constexpr int kSampledTokens = 4096;
inline constexpr int sampledShards(int vocabulary) { return (vocabulary + kSampledTokens - 1) / kSampledTokens; }

/** @brief Memory of the sampler, for the largest number of rows. */
struct SamplerScratch
{
    float *values;  ///< rows x shards x kSampledCandidates, best first.
    int *tokens;    ///< The same.
    float *mass;    ///< rows x shards, relative to the best token of the shard.
};

struct SamplerBinding
{
    const float *logits;                 ///< rows x vocabulary; never written.
    int vocabulary;
    const SeatSampling *settings;        ///< Of each seat.
    const std::int32_t *history;         ///< seats x vocabulary, as TokenPenaltyHistory. Read for penalized requests only.
    const std::uint32_t *repeat_penalty; ///< seats x vocabulary, the bits of a float. Read for requests with DRY only.
    const std::uint32_t *seat;           ///< Of each row.
    const std::uint32_t *fed;            ///< Tokens of the request in its pages after this body; the key of its random number.
    const std::int32_t *drafted;         ///< See BodyInput. A penalty counts them like outputs. Null: there are none.
    SamplerScratch scratch;
    std::int32_t *sampled;               ///< One token for each row.
};
} // namespace llaminar2::serving_window
