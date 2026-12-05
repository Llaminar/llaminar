/**
 * @file DeepSeekV4DSparkCUDACommittedContext.h
 * @brief A retained local projection/packing owner for the original counted DSpark prefill suffix.
 *
 * The target owns the count, positions and logical frontier. This stage owns
 * no allocation or frontier; it borrows the paired physical roots, the native
 * sidecar's prepared weights and the enclosing serial graph workspace.
 */
#pragma once
#include "DeepSeekV4DSparkPreparedSidecar.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "memory/GraphArenaStorageLayout.h"

namespace llaminar2 { class BufferArena; }
namespace llaminar2::deepseek4
{
/** @brief Ring geometry and required serial native workspace for this prefill bucket. */
class DSparkCUDACommittedContext final
{
public:
    /** @brief Form the one original packed ring root declaration for PMA quote and registration. */
    [[nodiscard]] static GraphArenaStorageEntry declareRing(const DeepSeekV4DSparkManifest &manifest, DeviceId device);

    /** @brief Quote original packed-operand workspace before address binding, at the exact admitted bucket and hardware. */
    [[nodiscard]] static WorkspaceRequirements quoteWorkspace(const DeepSeekV4DSparkManifest &manifest,
        DeviceId device, int bucketRows);

    /**
     * @brief Create the original counted FC and per-layer KV publication stage.
     * @details The parent must order all selected HC producers before it and publish the frontier after it.
     * @param owner Prepared original sidecar with native FC/KV and gains on this participant.
     * @param arena Original arena containing accounted capture/ring and canonical chunk geometry/positions.
     * @param bucketRows Immutable admitted target chunk capacity; device count governs submitted work.
     * @return Stage that joins all stage-ring stores, not the logical frontier.
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeStage(
        std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> owner, BufferArena &arena, int bucketRows);
};
} // namespace llaminar2::deepseek4
