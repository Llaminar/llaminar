/**
 * @file DeepSeekV4DSparkCUDADraftPost.h
 * @brief Retain the original fixed CUDA draft output and local FFN as one node.
 */
#pragma once

#include "execution/compute_stages/stages/deepseek4/DeepSeekV4InlineSum.h"
#include "execution/local_execution/device/WorkspaceDescriptor.h"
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

/** @brief Shared persistent publication record for `"dspark_post_expert_triplets_<layer>"`. */
struct PublishedDSparkExpertDirectory
{
    const void *ptr = nullptr;
    bool uniformMXFP4 = false;
};

/** @brief Cold declarations and one exact native fixed-block post producer. */
class DSparkCUDADraftPost final
{
public:
    /**
     * @brief Quote temporary roots distinct from the ingress and attention declarations.
     * @param manifest Original fixed draft geometry.
     * @param device Original CUDA participant.
     * @return Original attention output and static route/shared/combined publication banks.
     */
    [[nodiscard]] static std::array<GraphArenaStorageEntry, 9> declareActivations(
        const DeepSeekV4DrafterManifest &manifest, DeviceId device, int maxRequests = 1, int shardDivisor = 1);

    /**
     * @brief Quote serial post scratch and the exact immutable descriptor table for this layer.
     * @param manifest Original paired formats and widths, not converted representation.
     * @param layer Exact manifested draft stage ordinal.
     * @param splitExperts True when the MXFP4 routed experts are split across two cards.
     * @return Existing serial workspace requirements for this native wave.
     */
    [[nodiscard]] static WorkspaceRequirements quoteWorkspace(const DeepSeekV4DrafterManifest &manifest, std::size_t layer,
        bool splitExperts = false, int maxRequests = 1);

    /**
     * @brief Bind the original prepared projections, immutable gains and canonical activations.
     * @param owner Prepared sidecar and original PMA.
     * @param arena Materialized paired activation arena shared by ordered layers.
     * @param layer Exact manifested draft stage ordinal.
     * @param routedSum Peer endpoint for summing split MXFP4 routed expert outputs across two cards.
     * @param requests Concurrent serving requests drafted together (1..8).
     * @return One capture-only stage following the original draft attention producer.
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeStage(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, std::size_t layer,
        std::optional<InlineSum> routedSum = std::nullopt, int requests = 1);
};
} // namespace llaminar2::deepseek4
