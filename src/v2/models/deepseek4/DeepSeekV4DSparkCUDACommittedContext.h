/**
 * @file DeepSeekV4DSparkCUDACommittedContext.h
 * @brief A retained local projection/packing owner for the original counted DSpark prefill suffix.
 *
 * The target owns the count, positions and logical frontier. This stage owns
 * no allocation or frontier; it borrows the paired physical roots, the native
 * sidecar's prepared weights and the enclosing serial graph workspace.
 */
#pragma once
#include "DeepSeekV4PreparedDrafter.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "kernels/common/ServingDraftTypes.h"
#include "memory/GraphArenaStorageLayout.h"

#include <cstdint>
#include <vector>

namespace llaminar2 { class BufferArena; namespace serving_step { struct Window; } }
namespace llaminar2::deepseek4
{
/** @brief Ring geometry and required serial native workspace for this prefill bucket. */
class DSparkCUDACommittedContext final
{
public:
    /** @brief Form the one original packed ring root declaration for PMA quote and registration. */
    [[nodiscard]] static GraphArenaStorageEntry declareRing(const DeepSeekV4DrafterManifest &manifest, DeviceId device);

    /** @brief Quote original packed-operand workspace before address binding, at the exact admitted bucket and hardware. */
    [[nodiscard]] static WorkspaceRequirements quoteWorkspace(const DeepSeekV4DrafterManifest &manifest,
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
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, int bucketRows);

    /**
     * @brief Publish accepted verifier rows using the same native FC/KV program.
     * @param owner Prepared original CUDA sidecar.
     * @param arena Exact admitted paired arena.
     * @param maxRows Maximum verifier width; the accepted count owns live work.
     * @return Cold stage that writes only accepted draft context before frontier publication.
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeAcceptedStage(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, int maxRows);

    /** @brief Publish a prompt piece's suffix into one request's per-seat drafter rings. */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeServingPieceStage(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, int bucketRows,
        const std::int32_t *count, const std::int32_t *positions, const std::uint32_t *seat, std::uint32_t seatCount,
        std::vector<std::uint8_t *> rings);

    /** @brief Compact kept rows of a serving decode body and publish them into each seat's drafter rings. */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeServingDecodeStage(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, int maxRows,
        const serving_step::Window *window, serving_drafts::KeptRows kept, std::uint32_t seatCount,
        std::vector<std::uint8_t *> rings);

private:
    enum class Source { CountedPrefill, AcceptedVerifier };
    /** @brief Resolve typed source roots and authenticate their common PMA owner. */
    static std::unique_ptr<IComputeStage> bindStage(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, int rows, Source source);
};
} // namespace llaminar2::deepseek4
