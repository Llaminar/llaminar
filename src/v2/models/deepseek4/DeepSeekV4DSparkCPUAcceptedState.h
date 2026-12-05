/**
 * @file DeepSeekV4DSparkCPUAcceptedState.h
 * @brief Join the original target-bank and draft-context publications on their CPU participant.
 *
 * The generation controller still owns the target frontier and response. Its
 * accepted-state edge ends only after both materialized owners have returned.
 */
#pragma once

#include "DeepSeekV4DSparkCPUExactTarget.h"
#include "DeepSeekV4VerifierBankPublicationStage.h"

namespace llaminar2
{
class DeviceGraphExecutor;
class INT32Tensor;
struct WorkspaceGraphParticipant;
}

namespace llaminar2::deepseek4
{
class DeepSeekV4DSparkPreparedSidecar;

/**
 * @brief Declare the existing committed tape/FC/KV roots and one packed draft ring.
 * @param manifest Active paired source defining all live state geometry.
 * @param device Exact CPU participant.
 * @return Physical arena declarations, not an allocation or admission decision.
 */
[[nodiscard]] std::array<GraphArenaStorageEntry, 4> makeDSparkCPUPairedContextWorkspace(
    const DeepSeekV4DSparkManifest &manifest, DeviceId device);

/** @brief Prebuilt exact accepted-state fragments sharing the original continuation owners. */
class DSparkCPUAcceptedState final
{
public:
    /**
     * @brief Bind original target and draft writers before serial workspace admission.
     * @param target Exact verifier family binding the original arena, pair and committed cache.
     * @param receipt Borrowed immutable-for-this-invocation generation decision, never advanced here.
     * @param sidecar Sole prepared draft owner of the same original pair and participant.
     */
    DSparkCPUAcceptedState(const DSparkCPUExactTargetFamily &target, DeepSeekV4VerifierBankReceipt receipt,
        std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> sidecar);
    DSparkCPUAcceptedState(const DSparkCPUAcceptedState &) = delete;
    DSparkCPUAcceptedState &operator=(const DSparkCPUAcceptedState &) = delete;

    /**
     * @brief Add the already built publication members to the same serial workspace family.
     * @param family Original participant's nonconcurrent workspace registration.
     */
    void appendWorkspaceParticipants(std::vector<WorkspaceGraphParticipant> &family) const;

    /**
     * @brief Join the exact accepted rows or perform no compute for zero accepted rows.
     * @param executor Original CPU graph executor bound to the continuation arena.
     * @param context Exact participant that executed the tentative target leaf.
     * @throws std::invalid_argument Before any write for an inconsistent decision or detached actor.
     * @throws std::runtime_error On an incomplete native publication; cannot advance the frontier.
     */
    void publish(DeviceGraphExecutor &executor, IDeviceContext &context);

private:
    BufferArena &arena_;
    const DeepSeekV4VerifierBankReceipt receipt_;
    const int contextLimit_;
    const INT32Tensor *positions_ = nullptr;
    ComputeGraph banks_;
    std::vector<ComputeGraph> contextByRows_;
};
} // namespace llaminar2::deepseek4
