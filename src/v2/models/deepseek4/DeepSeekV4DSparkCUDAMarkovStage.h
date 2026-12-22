/**
 * @file DeepSeekV4DSparkCUDAMarkovStage.h
 * @brief Bind original prepared W1/W2, confidence, and compact proposal roots.
 */
#pragma once
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "memory/GraphArenaStorageLayout.h"
#include <array>
#include <memory>

namespace llaminar2 { class BufferArena; class IComputeStage; }
namespace llaminar2::deepseek4
{
class DeepSeekV4DrafterManifest;
class DeepSeekV4PreparedDrafter;

/** @brief Cold arena declaration and retained Markov graph stage. */
class DSparkCUDAMarkovStage final
{
public:
    /** @brief Declare HC/head, rolling numerical operands and exact strided proposal roots. */
    [[nodiscard]] static std::array<GraphArenaStorageEntry, 10> declareActivations(
        const DeepSeekV4DrafterManifest &manifest, DeviceId device, int supportStride);
    /** @return Original serial scratch, before physical materialization. */
    [[nodiscard]] static WorkspaceRequirements quoteWorkspace(const DeepSeekV4DrafterManifest &manifest);
    /** @brief Bind the original prepared pair and GPU-resident anchor with no host proposal state. */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeGreedy(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena);
};
} // namespace llaminar2::deepseek4
