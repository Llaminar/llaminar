/**
 * @file GPUServingGeometry.cpp
 * @brief What a serving session on a GPU needs, array by array.
 */
#include "execution/serving/GPUServingGeometry.h"

#include "execution/serving/GPUServingCodecTables.h"
#include "kernels/common/ServingDraftTypes.h"
#include "kernels/common/ServingWindowTypes.h"

#include <algorithm>
#include <bit>

namespace llaminar2
{
namespace rules = serving_pages;
using namespace serving_window;
using serving_step::Command;
using serving_step::Seat;

std::uint32_t GPUServingGeometry::mostRows() const
{
    if (mixed_block_verify) return serving_step::mostMixedRows(bodyLimits(), most_drafts);
    std::uint32_t rows = 0;
    for (std::uint32_t width = 1; width <= most_drafts + 1u; ++width) rows = std::max(rows, width * serving_step::mostRequests(bodyLimits(), width));
    return rows;
}
std::vector<GPUServingGeometry::Array> GPUServingGeometry::arrays() const
{
    const auto &g = *this;
    const std::size_t seats = g.seats, vocabulary = g.vocabulary, context = g.context;
    const std::size_t decoded = g.mostRows(), rows = std::max(decoded, std::size_t(g.most_chunk_rows)), shards = sampledShards(static_cast<int>(vocabulary));
    std::size_t parts = 0, queries = 0, width = 0;
    if (!g.pages.layers.empty())
    {
        const auto &heads = g.pages.layers.front().heads;
        parts = decoded * paged_attention::mostParts(static_cast<int>(context));
        queries = heads.queries;
        width = heads.width;
    }
    GPUServingCodecExtents codec;
    if (!g.pages.layers.empty())
    {
        const auto &layer = g.pages.layers.front();
        codec = GPUServingCodecExtents::of(layer.codec, static_cast<int>(context), static_cast<int>(g.pages.layers.size()), layer.heads.keys, layer.heads.width);
    }
    return {
        {"state", sizeof(serving_step::State)}, {"window", sizeof(serving_step::Window)}, {"order", sizeof(WindowOrder)},
        {"commands", kCommandsPerSeat * seats * sizeof(Command)}, {"seats", seats * sizeof(Seat)},
        {"tokens", seats * serving_step::tokenStride(g.context) * sizeof(std::int32_t)},
        {"records", g.frames * sizeof(rules::FrameRecord)}, {"free", g.frames * sizeof(std::uint32_t)},
        {"table", seats * g.pagesPerRequest() * sizeof(rules::PageEntry)}, {"rows", seats * sizeof(std::uint32_t)},
        {"kept", g.buckets() ? g.frames * sizeof(rules::KeptPage) : 0u}, {"kept_tokens", g.buckets() ? std::size_t(g.frames) * g.page_rows * sizeof(std::int32_t) : 0u},
        {"buckets", g.buckets() * sizeof(std::uint32_t)}, {"page_keys", g.buckets() ? seats * g.pagesPerRequest() * sizeof(std::uint64_t) : 0u},
        {"prompt_keys", g.image_tokens ? seats * context * sizeof(std::int32_t) : 0u}, {"checkpoint_entries", g.checkpoints * sizeof(std::uint32_t)}, {"state_spans", g.state_spans * sizeof(StateSpan)},
        {"sections", g.pages.sections.size() * sizeof(CopiedSection)},
        {"body_tokens", rows * sizeof(std::int32_t)}, {"body_positions", rows * sizeof(std::int32_t)}, {"fed", decoded * sizeof(std::uint32_t)},
        {"decode", sizeof(paged_attention::DecodeWork)}, {"piece", sizeof(paged_attention::PrefillWork)},
        {"summary_sum", parts * queries * width * sizeof(float)}, {"summary_highest", parts * queries * sizeof(float)},
        {"summary_total", parts * queries * sizeof(float)},
        {"sampled", std::max(decoded, seats * g.most_drafts) * sizeof(std::int32_t)}, {"settings", seats * sizeof(SeatSampling)},
        {"candidates", decoded * shards * kSampledCandidates * sizeof(float)}, {"candidate_tokens", decoded * shards * kSampledCandidates * sizeof(int)},
        {"mass", decoded * shards * sizeof(float)},
        {"history", seats * vocabulary * sizeof(std::int32_t)}, {"penalties", seats * vocabulary * sizeof(std::uint32_t)},
        {"dry", seats * sizeof(serving_penalty::DrySettings)}, {"matches", seats * 2 * context * sizeof(std::uint32_t)},
        {"recorded_logits", g.records_logits ? seats * (g.mostOutputs() + g.most_drafts) * vocabulary * sizeof(float) : 0u},
        {"rope_low", codec.rope_low * sizeof(float)}, {"rope_high", codec.rope_high * sizeof(float)},
        {"rotation", codec.rotation * sizeof(float)}, {"codes", codec.codes * sizeof(float)},
        {"depth_policies", g.most_drafts ? seats * sampling_math::kDeviceGenerationControlCount * sizeof(std::int32_t) : 0u},
        {"body_drafts", g.most_drafts ? decoded * serving_step::kMaxDrafts * sizeof(std::int32_t) : 0u}, {"drafted", g.most_drafts ? seats * g.hidden_width * sizeof(float) : 0u}, {"traced_states", g.most_drafts && !g.block_drafts ? g.state_spans * sizeof(serving_drafts::TracedState) : 0u},
        {"kept_count", g.block_drafts ? sizeof(std::int32_t) : 0u}, {"kept_positions", g.block_drafts ? decoded * sizeof(std::int32_t) : 0u}, {"kept_seats", g.block_drafts ? decoded * sizeof(std::uint32_t) : 0u},
        {"known", seats * sizeof(ReportBinding::Known)}, {"report", sizeof(WindowReport) + seats * g.mostOutputs() * sizeof(std::int32_t)},
        {"group", g.cards > 1u ? sizeof(serving_group::Words) : 0u}, {"group_seen", g.cards > 1u ? std::size_t(g.cards) * serving_group::kDigestFields * sizeof(float) : 0u},
    };
}

std::vector<GPUServingGeometry::Array> GPUServingGeometry::stagingArrays() const
{
    if (!staging_pages) return {};
    const std::size_t rows = staging_pages * pages.frame_bytes, logits = vocabulary * sizeof(float);
    return {{"staged_pages", rows}, {"staged_image", state_bytes}, {"staged_logits", logits},
        {"collected_pages", rows}, {"collected_image", state_bytes}, {"collected_tokens", sizeof(std::uint32_t)}, {"prompt_logits", seats * logits}};
}
std::uint32_t GPUServingGeometry::buckets() const
{
    return reuses_prefixes && frames && (!state_bytes || checkpoints) ? std::bit_ceil(frames) : 0u;
}

std::string GPUServingGeometry::refusal() const
{
    if (!seats || seats > serving_step::kMaxSeats) return "a GPU serves 1 to " + std::to_string(serving_step::kMaxSeats) + " requests at once";
    if (page_rows < 16u || (page_rows & (page_rows - 1u)) != 0u) return "the page size on a GPU must be a power of two and at least 16 tokens, it is " + std::to_string(page_rows);
    if (!context) return "a request needs a context";
    if (!cards) return "a session needs a card";
    if (!most_chunk_rows || (most_chunk_rows & (most_chunk_rows - 1u))) return "the largest prompt chunk must be a power of two";
    if (counted_pieces & (counted_pieces - 1u)) return "the smallest prompt body must be a power of two";
    if (counted_pieces > most_chunk_rows) return "this model needs prompt chunks of at least " + std::to_string(counted_pieces) + " tokens (--prefill-max-bucket-size)";
    if (most_body_rows <= most_drafts || most_body_rows > serving_step::kMaxBodyRows) return "a body for several requests has room for one request with all its drafts, and at most " + std::to_string(serving_step::kMaxBodyRows) + " rows";
    if (counted_decode_min && (counted_decode_min < 2u || counted_decode_min > serving_step::kMaxBodyRows)) return "counted decode bodies begin at 2 to " + std::to_string(serving_step::kMaxBodyRows) + " rows";
    if (counted_decode_min && most_drafts && !block_drafts) return "counted decode bodies are not supported with inline predictors";
    if (most_drafts > serving_step::kMaxDrafts) return "a GPU drafts at most " + std::to_string(serving_step::kMaxDrafts) + " tokens in a step";
    static_assert(serving_step::kMaxBodyRows == static_cast<std::uint32_t>(paged_attention::DecodeWork::kMaxRows));
    // The hidden row behind a prefix is saved with its recurrent state.
    if (block_drafts && (!most_drafts || most_drafts > block_drafts || hidden_width || !pages.layers.empty() || !state_bytes)) return "a block drafter needs its own model state and draft width";
    if (most_drafts && !block_drafts && (!hidden_width || pages.layers.size() < 2 || state_bytes < hidden_width * sizeof(float))) return "a predictor needs its page section and hidden rows";
    if (frames < pagesPerRequest()) return "the pool holds " + std::to_string(frames) + " pages, but one full request needs " + std::to_string(pagesPerRequest());
    if (frames > rules::PageEntry::kIndexMask) return "the pool has more pages than an entry can name";
    if (state_bytes % 4u || (state_bytes != 0u) != (state_spans != 0u)) return "the recurrent state of a seat has no usable size";
    if (!most_steps || !vocabulary || !pages.frame_bytes || pages.sections.empty()) return "the window, the vocabulary and the pages of a session cannot be empty";
    return {};
}
PagedModelState GPUServingGeometry::declaredModelState() const
{
    alignas(256) static std::uint8_t nowhere[256];
    static const rules::PageEntry table{};
    PagedModelState state{.table = &table, .frame_bytes = pages.frame_bytes, .pages_per_request = pagesPerRequest(), .page_tokens = page_rows, .seats = seats};
    for (const auto &section : pages.sections) state.sections.push_back({nowhere, section.row_bytes, section.row_tokens});
    state.regions.assign(state_spans, reinterpret_cast<float *>(nowhere));
    return state;
}
GPUServingPages GPUServingGeometry::joinedPages() const
{
    GPUServingPages joined;
    for (std::uint32_t card = 0; card < cards; ++card, joined.frame_bytes += pages.frame_bytes)
        for (auto section : pages.sections)
        {
            section.offset += joined.frame_bytes;
            joined.sections.push_back(section);
        }
    return joined;
}
std::size_t GPUServingGeometry::frameBytes() const { return static_cast<std::size_t>(frames) * pages.frame_bytes; }
namespace
{
std::size_t bytesOf(const std::vector<GPUServingGeometry::Array> &arrays)
{
    constexpr std::size_t alignment = GPUServingGeometry::kArrayAlignment;
    std::size_t bytes = 0;
    for (const auto &a : arrays) bytes += (a.bytes + alignment - 1) / alignment * alignment;
    return bytes;
}
} // namespace
std::size_t GPUServingGeometry::controlBytes() const { return bytesOf(arrays()); }
std::size_t GPUServingGeometry::stagingBytes() const { return bytesOf(stagingArrays()); }
std::pair<std::size_t, std::size_t> GPUServingGeometry::leastBytes() const
{
    auto least = *this;
    least.checkpoints = 0;
    least.frames = pagesPerRequest();
    return {least.frameBytes(), least.controlBytes()};
}
bool GPUServingGeometry::fit(std::size_t bytes, std::size_t most_frames, std::size_t most_checkpoints)
{
    most_frames = std::min<std::size_t>(most_frames, rules::PageEntry::kIndexMask);
    const auto fits = [&](std::size_t count) {
        frames = static_cast<std::uint32_t>(count);
        const std::size_t fixed = controlBytes() + checkpointBytes();
        return fixed <= bytes && frameBytes() <= bytes - fixed;
    };
    const auto [pages_of_one, others] = leastBytes();
    checkpoints = 0;
    if (reuses_prefixes && state_bytes && pages_of_one + others <= bytes)
        checkpoints = static_cast<std::uint32_t>(std::min((bytes - pages_of_one - others) / 4 / state_bytes, most_checkpoints));
    // With saved states there is an index of prefixes, which takes some memory as well.
    while (checkpoints && !fits(pagesPerRequest())) --checkpoints;
    // The control memory grows with the pages, so search for the last count that fits.
    std::size_t low = 0, high = most_frames;
    while (low < high)
    {
        const std::size_t middle = low + (high - low + 1) / 2;
        if (fits(middle)) low = middle; else high = middle - 1;
    }
    return fits(low) && frames >= pagesPerRequest() && frames;
}
} // namespace llaminar2
