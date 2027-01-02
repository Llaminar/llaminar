/**
 * @file GPUServingGeometry.h
 * @brief Sizes of a serving session on one GPU, for the planner and for the session itself.
 */
#pragma once

#include "execution/serving/GPUServingPages.h"
#include "kernels/common/PagedBodyRecorder.h"
#include "kernels/common/ServingStepRules.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
/** @brief Sizes of a session, fixed before any allocation. */
struct GPUServingGeometry
{
    std::uint32_t seats = 0, context = 0, page_rows = 0, frames = 0;
    std::uint32_t most_chunk_rows = 0;  ///< Rows of a prompt chunk, a power of two.
    std::uint32_t most_body_rows = serving_step::kMaxBodyRows; ///< Rows that the decode kernels of the model take at once.
    std::uint32_t counted_pieces = 0;   ///< As in serving_step::BodyLimits.
    std::int32_t image_token = 0;       ///< Of @c image_tokens consecutive tokens whose embedding an image can replace.
    std::uint32_t image_tokens = 0;     ///< Zero without image prompts.
    std::uint32_t most_steps = 0;       ///< Of a window.
    std::uint32_t vocabulary = 0;
    bool reuses_prefixes = false;       ///< Pages of finished prompts stay until the pool needs them.
    GPUServingPages pages;              ///< What a frame holds.
    std::size_t state_bytes = 0;        ///< Recurrent state of one seat; zero for a model without it.
    std::uint32_t state_spans = 0;      ///< Places it is spread over.
    bool records_logits = false;        ///< Diagnostic: keep the logits of each output until the report.
    std::uint32_t most_drafts = 0;      ///< Drafts of a request in one step; zero without a predictor. Then the last layer of the pages is the one of the predictor.
    std::uint32_t block_drafts = 0;     ///< Non-zero for a block drafter (DSpark): its fixed draft block rows; all drafts of one request run together.
    std::uint32_t batched_block_drafts = 0; ///< Non-zero when the block drafter batches up to seats requests in one graph.
    std::uint32_t mixed_block_verify = 0;   ///< Non-zero when heterogeneous request widths pack into total-row bodies 1..most_body_rows.
    std::uint32_t confidence_scheduled = 0; ///< Non-zero when DSpark confidence logits schedule per-request verified depths after drafting (Issue #135).
    std::uint32_t cost_target_base_us = 0;  ///< Runtime-calibrated target fixed cost (us); 0 triggers startup calibration.
    std::uint32_t cost_target_row_us = 0;   ///< Runtime-calibrated target per-row cost up to knee (us); 0 triggers startup calibration.
    std::uint32_t cost_draft_start_us = 0;  ///< Runtime-calibrated drafter wave overhead (us); 0 triggers startup calibration.
    std::uint32_t cost_draft_per_us = 0;    ///< Runtime-calibrated drafter marginal cost per request (us); 0 triggers startup calibration.
    std::uint32_t cost_target_knee_rows = 0;///< Optional 2-segment concave knee row count (0 = pure affine).
    std::uint32_t cost_target_row_hi_us = 0;///< Runtime-calibrated target per-row cost above knee (us; 0 when affine).
    std::uint32_t hidden_width = 0;     ///< Of the rows that the predictor reads.
    std::uint32_t checkpoints = 0;      ///< Saved recurrent states. Such a model reuses a prefix only where one was saved.

    std::uint32_t cards = 1;            ///< Cards that compute each body together. Each has a session of this geometry.
    bool cpu_experts = false;           ///< Bodies wait for experts on CPUs. Then the host launches every body of a window by itself.
    std::uint32_t away_pages = 0;       ///< Pages of suspended requests that the lower tier can always take. Zero: nobody is suspended.
    std::uint32_t staging_pages = 0;    ///< Pages that go to or come from a lower tier at once; zero without one.

    [[nodiscard]] serving_step::BodyLimits bodyLimits() const
    {
        return {seats, most_body_rows, most_chunk_rows, counted_pieces, block_drafts, batched_block_drafts, mixed_block_verify,
            cpu_experts ? 1u : 0u}; // Their prefill arithmetic differs from that of a decode, also for one row.
    }
    /** @return Rows of the largest body for several requests. */
    [[nodiscard]] std::uint32_t mostRows() const;
    /** @return Outputs of a request that one report can hold: those of a window, and a first one that waited for a permission. */
    [[nodiscard]] std::uint32_t mostOutputs() const { return most_steps * (most_drafts + 1u) + 1u; }
    /** @return Why no session can have this geometry, or empty. */
    [[nodiscard]] std::string refusal() const;
    /** @return Bytes of the frames, and of all other memory of the session on the device. */
    [[nodiscard]] std::size_t frameBytes() const;
    /** @return The sections of one page on all cards, those of a card behind those of the card before it. A tier below the GPUs sees pages like this. */
    GPUServingPages joinedPages() const;
    /** @return The state of a model without attention layers in @c pages, with placeholders for addresses: enough to declare a graph, not to capture it. */
    PagedModelState declaredModelState() const;
    [[nodiscard]] std::size_t controlBytes() const;
    [[nodiscard]] std::size_t checkpointBytes() const { return (checkpoints * state_bytes + kArrayAlignment - 1) / kArrayAlignment * kArrayAlignment; }
    /**
     * @brief Set @c frames and @c checkpoints to what fits into @p bytes together with everything else of the session.
     *
     * The pages of one full context come first. Saved states are optional, and take at most a quarter of what is left then.
     * @param most_frames More are of no use.
     * @param most_checkpoints Used only for a model with recurrent state that reuses prefixes.
     * @return False if not even one request with a full context fits.
     */
    [[nodiscard]] bool fit(std::size_t bytes, std::size_t most_frames, std::size_t most_checkpoints = 0);
    /** @return Bytes without which no session of this kind starts: the pages of one full context, and all other memory. */
    [[nodiscard]] std::pair<std::size_t, std::size_t> leastBytes() const;
    /** @return Chains of the prefix index: a power of two, about one for each page; zero without reuse. */
    [[nodiscard]] std::uint32_t buckets() const;
    /** @return Pages of a request with a full context. */
    [[nodiscard]] std::uint32_t pagesPerRequest() const { return page_rows ? (context + page_rows - 1u) / page_rows : 0u; }

    /** @brief A named array of the session. This list gives the price, the allocation and the addresses. */
    struct Array { const char *name; std::size_t bytes; };
    [[nodiscard]] std::vector<Array> arrays() const;
    /** @brief What the session needs in addition to exchange pages with a lower tier. Empty without one. */
    [[nodiscard]] std::vector<Array> stagingArrays() const;
    [[nodiscard]] std::size_t stagingBytes() const;
    static constexpr std::size_t kArrayAlignment = 256;
    /** Commands of one seat between two windows: release, admit, stage, leave, force, and permit or cancel. */
    static constexpr std::size_t kCommandsPerSeat = 6;
};
} // namespace llaminar2
