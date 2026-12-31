/**
 * @file DeepSeekV4DSparkCUDABlockAttention.h
 * @brief Participant-local draft attention records over the original per-layer packed context.
 *
 * Query and QAT block KV are transient proposed rows. The committed ring is
 * read-only here: the parent context transaction exclusively owns its writes.
 */
#pragma once

#include "memory/GraphArenaStorageLayout.h"
#include <array>
#include <memory>
#include <optional>

namespace llaminar2
{
class BufferArena;
class IComputeStage;
}

namespace llaminar2::deepseek4
{
class DeepSeekV4DrafterManifest;
class DeepSeekV4PreparedDrafter;
struct PreAttentionSeats;

/** @brief Bind the fixed noncausal attention block to one manifested draft layer. */
class DSparkCUDABlockAttention final
{
public:
    /**
     * @brief Declare query, tentative QAT KV and attention result roots.
     * @param manifest Validated original pair and fixed draft geometry.
     * @param device Admitted singleton CUDA participant.
     * @return Shared serial layer roots consumed by attention, not additional persistent rings.
     */
    [[nodiscard]] static std::array<GraphArenaStorageEntry, 3> declareActivations(
        const DeepSeekV4DrafterManifest &manifest, DeviceId device, int maxRequests = 1, int shardDivisor = 1);

    /**
     * @brief Seal the original packed ring interval and immutable sink for this layer.
     * @param owner Prepared sidecar; retains source-native weights through graph retirement.
     * @param arena Materialized paired activation arena with the ingress positions and committed ring.
     * @param layer Exact manifested draft stage ordinal; not a target layer or storage offset.
     * @param seats Of a serving session: the seat word and the rings of this layer for all seats. Null: the committed ring of the arena.
     * @return One capture-only stage consuming the fixed block and only the live committed window.
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeStage(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, std::size_t layer,
        const PreAttentionSeats *seats = nullptr, int requests = 1);
};
} // namespace llaminar2::deepseek4
