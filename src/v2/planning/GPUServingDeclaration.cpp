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
