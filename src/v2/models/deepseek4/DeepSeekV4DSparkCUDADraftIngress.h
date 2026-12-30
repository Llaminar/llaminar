/**
 * @file DeepSeekV4DSparkCUDADraftIngress.h
 * @brief Prepare a captured DSpark block from the original CUDA vocabulary and request owners.
 *
 * Ingress borrows the target cache's live frontier and the parent controller's
 * condition-token root. It neither maintains a frontier nor allocates a
 * vocabulary copy. Its four output roots belong to the paired arena.
 */
#pragma once

#include "memory/GraphArenaStorageLayout.h"
#include <array>
#include <memory>

namespace llaminar2
{
class BufferArena;
class FrozenModelWeightSet;
class IComputeStage;
class IKVCache;
}

namespace llaminar2::deepseek4
{
class DeepSeekV4DrafterManifest;
class DeepSeekV4PreparedDrafter;

/** @brief Cold declarations and immutable recording for the original draft block bootstrap. */
class DSparkCUDADraftIngress final
{
public:
    /**
     * @brief Declare the exact slots populated by one original block ingress.
     * @param manifest Validated original pair and full noncausal block geometry.
     * @param device Admitted singleton CUDA participant.
     * @return Position, token ID, gathered vector and HC trunk roots in declaration order.
     */
    [[nodiscard]] static std::array<GraphArenaStorageEntry, 4> declareOutputs(
        const DeepSeekV4DrafterManifest &manifest, DeviceId device, int maxRequests = 1);

    /** @brief Device frontier and anchor words owned by a paged GPU serving window. */
    struct ServingSource
    {
        const std::int32_t *frontier = nullptr;
        const std::int32_t *anchor = nullptr;
        int requests = 1;
    };

    /**
     * @brief Authenticate the original target embedding and borrow canonical request controls.
     * @param owner Prepared paired source that pins the original target store and PMA.
     * @param target Native frozen weights of the ordinary target on this participant.
     * @param arena Materialized paired activation arena including the singleton @c MTP_CONDITION_TOKEN.
     * @param cache Original target cache retained by the parent; it must outlive the executable.
     * @return One capture-only stage, ordered by the parent after frontier and anchor publication.
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeStage(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        const FrozenModelWeightSet &target, BufferArena &arena, const IKVCache &cache);

    /** @brief Serving variant reading frontier and anchor from the session's device window instead of IKVCache / MTP_CONDITION_TOKEN. */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeServingStage(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        const FrozenModelWeightSet &target, BufferArena &arena, ServingSource source);
};
} // namespace llaminar2::deepseek4
