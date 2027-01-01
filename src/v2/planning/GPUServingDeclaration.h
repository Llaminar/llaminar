/**
 * @file GPUServingDeclaration.h
 * @brief What a card declares to the memory planner when a serving session over several GPUs will run on it.
 *
 * The automatic choice of a placement and the runner that starts it must price the same session. A card without this
 * declaration keeps the state of a whole context beside the graph, which a session keeps in its pages.
 */
#pragma once

#include "execution/config/GPUServingSelection.h"
#include "execution/config/RuntimeConfig.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace llaminar2
{
struct DevicePlanConfig;
struct ModelMemoryProfile;

/** @return Physical decode row ceiling of the GPU serving kernels of @p profile. */
std::uint32_t gpuServingKernelRows(const ModelMemoryProfile &profile) noexcept;

/**
 * @brief Calculate the session's exact decode body row limit from concurrent demand and kernel capacity.
 *
 * Derives @c GPUServingGeometry::most_body_rows dynamically as @c clamp(seats * (most_drafts + 1), most_drafts + 1,
 * gpuServingKernelRows(profile)) — optionally stepping down smoothly to stay within @p graph_body_budget —
 * eliminating static policy-cap drift across concurrencies and draft depths.
 */
std::uint32_t computeServingBodyRows(const ModelMemoryProfile &profile, std::uint32_t seats,
    std::uint32_t most_drafts, bool mixed_block_verify = false, std::uint32_t graph_body_budget = 0u) noexcept;

/**
 * @brief Compute page/chunk serving geometry aligned to model serving state.
 * @param profile Model memory profile.
 * @param block_size Prefix-cache block size (page token granularity before model alignment).
 * @param most_chunk_rows Optional user --prefill-max-bucket-size cap.
 */
ServingGeometry resolveServingGeometry(const ModelMemoryProfile &profile, int block_size,
    std::optional<int> most_chunk_rows);

/** @brief What the session is, apart from the card. */
struct GPUServingGroupDeclaration
{
    const ModelMemoryProfile &profile;
    int seats = 0;
    int block_size = 0;                      ///< Tokens of a prefix block; a page holds a multiple of it.
    std::optional<int> most_chunk_rows;      ///< Largest prompt chunk, if the user bounds it.
    int drafts = 0;                          ///< Drafts of a request in one step.
    std::optional<PagedKVTierLimits> lower_tier;
    bool records_logits = false;
    std::optional<std::size_t> most_bytes;   ///< Bound of the pages; zero asks for the smallest session.
};

/**
 * @brief Add a single-GPU paged serving session to @p card, which then computes one request per graph.
 * @throws std::invalid_argument for an unaligned page/chunk geometry.
 */
void declareSingleGPUServing(DevicePlanConfig &card, const GPUServingGroupDeclaration &session);

/**
 * @brief Add the session to @p card, which then computes one request per graph.
 * @return Empty, or why the model has no serving bodies there; the card is unchanged then.
 * @throws std::invalid_argument for a page geometry that does not fit.
 */
std::string declareGPUServingGroup(DevicePlanConfig &card, const GPUServingGroupDeclaration &session, int cards);

/**
 * @brief What the prefix cache keeps below the GPU, without the directory of the disk store.
 * @return Why the storage mode is refused, or empty. @p tier stays empty if nothing lies below the GPU.
 */
std::string gpuServingLowerTierLimits(const PrefixCacheRuntimeConfig &prefix, bool benchmark, std::optional<PagedKVTierLimits> &tier);
} // namespace llaminar2
