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

/** @return Decode rows that the GPU serving kernels of @p profile take in one launch. */
std::uint32_t gpuServingKernelRows(const ModelMemoryProfile &profile) noexcept;

/**
 * @brief Dynamically compute serving body row cap from concurrency, draft depth,
 *        hardware kernel row capacity, and optional graph-body count budget (Issue #163).
 *
 * Replaces a fixed policy cap with exact demand sizing:
 *   demand = seats * (1 + most_drafts), bounded by [max(1, most_drafts + 1), min(kernel_cap, kMaxBodyRows)],
 *   and stepped down smoothly if @p graph_body_budget constrains retained decode graph bodies.
 */
std::uint32_t computeServingBodyRows(
    const ModelMemoryProfile &profile,
    std::uint32_t seats,
    std::uint32_t most_drafts,
    bool mixed_block_verify,
    std::optional<std::uint32_t> graph_body_budget = std::nullopt) noexcept;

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
    bool cpu_experts = false;                ///< The cards share the experts with CPU shards.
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
