/**
 * @file GPUServingDeclaration.cpp
 * @brief The one declaration of a serving session over several GPUs, for planning and for the runner.
 */
#include "planning/GPUServingDeclaration.h"

#include "execution/config/PackedCPUServingSelection.h"
#include "execution/serving/ModelServingState.h"
#include "planning/MemoryPlanner.h"
#include "utils/PrefillGraphBucketDefaults.h"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace llaminar2
{
std::uint32_t gpuServingKernelRows(const ModelMemoryProfile &profile) noexcept
{
    return profile.flash_next ? 16u : serving_step::kMaxBodyRows;
}

std::uint32_t computeServingBodyRows(
    const ModelMemoryProfile &profile,
    std::uint32_t seats,
    std::uint32_t most_drafts,
    bool mixed_block_verify,
    std::optional<std::uint32_t> graph_body_budget,
    std::uint32_t counted_decode_min) noexcept
{
    const std::uint32_t hw_cap = std::min(gpuServingKernelRows(profile), serving_step::kMaxBodyRows);
    const std::uint32_t eff_seats = std::max(1u, seats);
    const std::uint32_t min_rows = std::min(hw_cap, std::max(1u, most_drafts + 1u));
    const std::uint64_t demand = static_cast<std::uint64_t>(eff_seats) * (static_cast<std::uint64_t>(most_drafts) + 1u);
    std::uint32_t rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(demand, hw_cap));
    rows = std::max(min_rows, rows);
    if (graph_body_budget)
    {
        const auto decodeBodiesFor = [&](std::uint32_t candidate) -> std::uint64_t {
            const serving_step::BodyLimits lim{eff_seats, candidate, 0u, 0u, 0u, 0u, mixed_block_verify ? 1u : 0u, counted_decode_min};
            if (mixed_block_verify)
            {
                const std::uint32_t max_m = serving_step::mostMixedRows(lim, most_drafts);
                if (!counted_decode_min) return max_m;
                return std::min(max_m, counted_decode_min - 1u) + (max_m >= counted_decode_min ? 1u : 0u);
            }
            std::uint64_t count = 0u;
            for (std::uint32_t width = 1u; width <= most_drafts + 1u; ++width)
                count += serving_step::exactDecodeRequests(lim, width) + (serving_step::hasCountedDecodeBody(lim, width) ? 1u : 0u);
            return count;
        };
        while (rows > min_rows && decodeBodiesFor(rows) > *graph_body_budget)
            --rows;
    }
    return rows;
}

ServingGeometry resolveServingGeometry(const ModelMemoryProfile &profile, int block_size,
    std::optional<int> most_chunk_rows)
{
    ServingGeometry geometry{
        .page_tokens = block_size,
        .chunk_tokens = most_chunk_rows.value_or(kDefaultPrefillGraphMaxBucketSize)};
    if (const auto state = profile.servingState())
        for (const auto &kept : {state->sections, state->predictor})
            geometry.page_tokens = servingPageTokens(geometry.page_tokens, kept);
    if (const auto sparse = profile.sparseServingState())
        geometry.page_tokens = servingPageTokens(geometry.page_tokens, {&sparse->index, 1});
    return geometry;
}

namespace
{
void requirePowerOfTwoGPUPageTokens(int page_tokens, const std::string &prefix)
{
    if (page_tokens < 16 || (page_tokens & (page_tokens - 1)) != 0)
        throw std::invalid_argument(prefix + ": the page size on a GPU must be a power of two and at least 16 tokens, it is " + std::to_string(page_tokens));
}
} // namespace

void declareSingleGPUServing(DevicePlanConfig &card, const GPUServingGroupDeclaration &session)
{
    ServingGeometry geometry = resolveServingGeometry(session.profile, session.block_size, session.most_chunk_rows);
    requirePowerOfTwoGPUPageTokens(geometry.page_tokens, "Serving on the GPU is refused");
    if (std::string error; !geometry.aligned(&error))
        throw std::invalid_argument("Serving on the GPU is refused: " + error);
    // Clamp chunk_tokens to card activation row cap when the planning ladder sits below the default chunk ceiling.
    if (card.activation_seq_len > 0 && card.activation_seq_len < geometry.chunk_tokens)
    {
        geometry.chunk_tokens = static_cast<int>(std::bit_floor(static_cast<unsigned>(card.activation_seq_len)));
        if (std::string error; !geometry.aligned(&error))
            throw std::invalid_argument("Serving on the GPU is refused: " + error);
    }
    card.gpu_serving_request = GPUServingRequest{
        .seats = session.seats,
        .geometry = geometry,
        .window_steps = kGPUServingWindowSteps,
        .drafts = session.drafts,
        .lower_tier = session.lower_tier,
        .records_logits = session.records_logits,
        .most_bytes = session.most_bytes,
    };
    card.batch_size = 1;
}

std::string declareGPUServingGroup(DevicePlanConfig &card, const GPUServingGroupDeclaration &session, int cards)
{
    if (!deepseek4::requiresGroupedRoutedPrefillWorkspace(card.deepseek_v4_resolved_routed_prefill_arithmetic))
        return "the serving bodies of this model need the weight encodings and the GPU generation of its decode dataflow";
    ServingGeometry geometry{.page_tokens = session.block_size,
        .chunk_tokens = session.most_chunk_rows.value_or(kDefaultPrefillGraphMaxBucketSize)};
    if (const auto state = session.profile.servingState())
        geometry.page_tokens = servingPageTokens(geometry.page_tokens, state->sections);
    requirePowerOfTwoGPUPageTokens(geometry.page_tokens, "Serving on " + std::to_string(cards) + " GPUs is refused");
    // A prompt chunk is one graph launch, and the graphs have that many rows.
    geometry.chunk_tokens = static_cast<int>(std::bit_floor(static_cast<unsigned>(std::min(geometry.chunk_tokens, card.activation_seq_len))));
    if (std::string error; !geometry.aligned(&error))
        throw std::invalid_argument("Serving on " + std::to_string(cards) + " GPUs is refused: " + error);
    card.gpu_serving_request = GPUServingRequest{.seats = session.seats, .geometry = geometry, .window_steps = kGPUServingWindowSteps,
        .drafts = session.drafts, .lower_tier = session.lower_tier, .records_logits = session.records_logits, .most_bytes = session.most_bytes};
    card.batch_size = 1;
    return {};
}

std::string gpuServingLowerTierLimits(const PrefixCacheRuntimeConfig &prefix, bool benchmark, std::optional<PagedKVTierLimits> &tier)
{
    tier.reset();
    if (!prefix.enabled || benchmark || prefix.storage_mode == PrefixCacheStorageMode::Device) return {};
    if (prefix.storage_mode == PrefixCacheStorageMode::Disk)
        return "--prefix-cache-storage disk is not available for serving on a GPU yet: pages reach the disk through RAM; use tiered, ram or device";
    if (std::string refusal = packedCPUServingRamBudgetRefusal(prefix); !refusal.empty()) return refusal;
    tier = resolvePackedCPUServingLimits(prefix);
    return {};
}
} // namespace llaminar2
