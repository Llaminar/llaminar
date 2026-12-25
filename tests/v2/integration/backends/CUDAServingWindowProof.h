/**
 * @file CUDAServingWindowProof.h
 * @brief A toy model for the serving window, with one definition for the device and for the host replay.
 *
 * Its next token is a hash over all bytes that the pages of a request hold. A frame has a section with a
 * lead and one row for each token, and one with a row for four tokens, as the pages of real models do.
 */
#pragma once

#include "kernels/cuda/serving/CUDAServingWindow.h"

namespace serving_window_proof
{
using namespace llaminar2::serving_step;
using llaminar2::cuda::serving::CopiedSection;
using llaminar2::cuda::serving::WindowBinding;

inline constexpr std::uint32_t kSeats = 4, kContext = 192, kPageRows = 16, kFrames = 26, kMostRows = 64;
inline constexpr std::uint64_t kFrameBytes = 1536;
inline constexpr std::uint32_t kSectionCount = 2;
SERVING_PAGE_RULE constexpr CopiedSection sectionAt(std::uint32_t i) { return i ? CopiedSection{1024, 0, 8, 4} : CopiedSection{0, 20, 36, 1}; }

struct Toy
{
    State *state;
    Window *window;
    std::uint8_t *frames;
    std::int32_t *sampled;
    std::uint32_t *faults; ///< Bodies that ran with another shape than they were captured for, and wrong inputs.
    llaminar2::cuda::serving::BodyInput input;
};

SERVING_PAGE_RULE std::int32_t &wordAt(const Toy &t, std::uint32_t seat, std::uint32_t position, std::uint32_t section)
{
    const CopiedSection at = sectionAt(section);
    const std::uint32_t row = position % kPageRows / at.row_tokens;
    std::uint8_t *frame = t.frames + llaminar2::serving_pages::entryOf(t.state->pages, seat, position / kPageRows).index() * kFrameBytes;
    return *reinterpret_cast<std::int32_t *>(frame + at.offset + at.lead_bytes + row * at.row_bytes);
}
/** @brief Feed tokens [position, position + rows) of a request and give the token after them. */
SERVING_PAGE_RULE std::int32_t feed(const Toy &t, std::uint32_t seat, std::uint32_t position, std::uint32_t rows)
{
    const auto lead = [&](std::uint32_t at) -> std::int32_t & { return *(&wordAt(t, seat, at - at % kPageRows, 0) - 5); };
    for (std::uint32_t p = position; p < position + rows; ++p)
    {
        const std::int32_t token = tokenAt(*t.state, seat, p);
        if (p % kPageRows == 0) lead(p) = tokenAt(*t.state, seat, 0);
        wordAt(t, seat, p, 0) = token;
        (&wordAt(t, seat, p, 0))[8] = ~token;
        if (p % 4 == 3) wordAt(t, seat, p, 1) = token + 7 * wordAt(t, seat, p - 1, 0);
    }
    std::uint32_t hash = 17u;
    const auto mix = [&](std::int32_t word) { hash = hash * 31u + static_cast<std::uint32_t>(word); };
    for (std::uint32_t p = 0; p < position + rows; ++p)
    {
        if (p % kPageRows == 0) mix(lead(p));
        mix(wordAt(t, seat, p, 0));
        mix((&wordAt(t, seat, p, 0))[8]);
        if (p % 4 == 3) mix(wordAt(t, seat, p, 1));
    }
    return static_cast<std::int32_t>(hash % 97u);
}
/** @brief Record the body for @p rows requests, or for a piece of that many rows. */
cudaError_t recordToyBody(const Toy &toy, std::uint32_t rows, bool piece, cudaStream_t stream);
} // namespace serving_window_proof
