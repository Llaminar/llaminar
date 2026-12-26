/**
 * @file DeepSeekV4DSparkCUDADraftGraph.h
 * @brief Participant-local fixed draft graph over the original CUDA owners.
 *
 * The accepted-context owner supplies the committed ring and anchor. The
 * draft graph borrows both; only transient proposal outputs are published.
 */
#pragma once

#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "memory/GraphArenaStorageLayout.h"
#include <memory>
#include <vector>
#include "models/deepseek4/DeepSeekV4DSparkCUDADraftLayer.h"

namespace llaminar2
{
class BufferArena;
class ComputeGraph;
class FrozenModelWeightSet;
class IKVCache;
}

namespace llaminar2::deepseek4
{
class DeepSeekV4DrafterManifest;
class DeepSeekV4PreparedDrafter;

/** @brief Declarative CUDA draft topology and the roots it borrows from its parent. */
class DSparkCUDADraftGraph final
{
public:
    /**
     * @brief Declare fixed draft-local roots, excluding the existing ring and anchor.
     * @param manifest Validated original pair and fixed block geometry.
     * @param device Exact CUDA participant.
     * @param supportStride Physical compact proposal stride, including inactive greedy slots.
     * @return Original graph storage entries to admit through PMA before recording.
     */
    [[nodiscard]] static std::vector<GraphArenaStorageEntry> declareActivations(
        const DeepSeekV4DrafterManifest &manifest, DeviceId device, int supportStride);

    /**
     * @brief Build the retained greedy draft topology, without materialization or replay.
     * @param owner Prepared sidecar matching the original target participant.
     * @param target Exact original target weight freeze, used by embedding and LM head.
     * @param arena Original materialized activation roots, including controller anchor and committed ring.
     * @param cache Original target cache supplying the device frontier for the proposal block.
     * @param proposals Proposals that can be verified, at most the draft block. The layers compute the whole block, because its rows attend to each other;
     *        the vocabulary head and the Markov recurrence stop there.
     * @param split Required when @p owner has halves: every layer then is one DSparkCUDADraftLayer. Unused otherwise.
     * @return A graph whose sole terminal is proposal publication.
     */
    [[nodiscard]] static ComputeGraph buildGreedy(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        const FrozenModelWeightSet &target, BufferArena &arena, const IKVCache &cache, int proposals, DraftTensorParallel split = {});
};
} // namespace llaminar2::deepseek4
