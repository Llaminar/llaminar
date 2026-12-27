/**
 * @file DeepSeekV4DSparkCUDAColdRequirements.h
 * @brief Quote one CUDA DSpark participant's paired weights, activation roots and serial workspace.
 *
 * This cold declaration owns no physical allocation, live frontier or second admission
 * ledger. The factory uses the same objects to materialize the original paired CUDA
 * graph family after the rank's complete BOM is admitted.
 */
#pragma once

#include "DeepSeekV4DrafterWeightPlan.h"
#include "DeepSeekV4VerifierWorkspace.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "kernels/deepseek4/DeepSeekV4DSparkDepthPolicy.h"
#include "memory/GraphArenaStorageLayout.h"
#include <memory>
#include <vector>

namespace llaminar2
{
class PlanningModelMetadata;
class MemoryPlanner;
struct DevicePlanConfig;
class DeepSeekV4Config;
struct ModelMemoryProfile;

namespace deepseek4
{
/** @brief Independent cold envelopes for original draft q and request target p. */
struct DSparkCUDACompactEnvelope
{
    int proposalSupport; ///< Authored fixed draft support capacity, never borrowed from p.
    int targetSupport;   ///< Largest request top-k the target sampler may admit.
};

/** @brief Immutable root of the original paired CUDA continuation declaration. */
class DeepSeekV4DSparkCUDAColdRequirements final
{
public:
    /**
     * @brief Declare a complete CUDA pair before its physical certificate is built.
     * @param loader Original active, authenticated target and draft source owner.
     * @param target Immutable planning index of the unchanged original target.
     * @param participant Exact rank/CUDA allocator that will execute both roles.
     * @param contextLimit Original admitted context including prefill and continuation.
     * @param targetRows Largest retained exact verifier alternative, including its initial condition.
     * @param compact Separate immutable draft and target support capacities.
     * @param depth Resolved depth policy; every retained selector is captured with it.
     * @param members Participants of the target's local tensor-parallel domain; 1 for a whole target.
     * @param rows Whether the verifier runs its rows as ordinary decode rows.
     * @param member Index of this participant in that domain.
     * @details The target banks and every decision are complete on each member. The verifier's attention heads follow the shard, and all
     * members hold equal shares. Beside decode rows a BF16 DSpark drafter of two members is split, too (DeepSeekV4DSparkCUDADraftLayer.h):
     * weights().half() tells it, and the draft graph follows the loaded halves. Any other drafter is complete on each member.
     */
    [[nodiscard]] static std::shared_ptr<const DeepSeekV4DSparkCUDAColdRequirements> declare(ModelLoader &loader,
        const PlanningModelMetadata &target, PhysicalMemoryAllocatorIdentity participant,
        int contextLimit, int targetRows, DSparkCUDACompactEnvelope compact,
        DSparkVerificationDepthMode depth = DSparkVerificationDepthMode::Fixed, int members = 1,
        DeepSeekV4VerifierRows rows = DeepSeekV4VerifierRows::TentativeBanks, int member = 0,
        bool serving = false);

    /** @return Whether these cold requirements were declared for paged GPU serving (per-seat rings, serving verifier workspace). */
    [[nodiscard]] bool serving() const noexcept { return serving_; }

    /** @return Participants of the target's local tensor-parallel domain; 1 for a whole target. */
    [[nodiscard]] int members() const noexcept { return members_; }
    /** @return Frozen allocator identity, including original MPI rank. */
    [[nodiscard]] auto participant() const noexcept { return participant_; }
    /** @return The same distinct source preparation used by the CUDA graph family. */
    [[nodiscard]] const auto &weights() const noexcept { return weights_; }
    /** @return Exact paired graph/typed-control roots, used by admission and arena registration. */
    [[nodiscard]] const auto &activationEntries() const noexcept { return activations_; }
    /** @return Exact additive bytes of the admitted CUDA activation roots, not a live reservation. */
    [[nodiscard]] std::size_t activationBytes() const noexcept { return activation_bytes_; }
    /**
     * @return Device bytes to keep free of planned storage for driver allocations that no other entry of the plan covers.
     * @details Two H100 with the published weights used up to 228 MB more on the first card than planned, with an allowance of 384 MiB for the native context
     * already counted. About 124 MB of that also appear without a drafter. A drafter fills the cards further, so without this reserve the planner
     * admitted a run that failed later, when it loaded the vision tower.
     */
    [[nodiscard]] static constexpr std::size_t driverReserveBytes() noexcept { return std::size_t{256} << 20; }
    /** @return Exact serial workspace family shared by the draft, verifier and context stages. */
    [[nodiscard]] const auto &workspace() const noexcept { return workspace_; }
    /** @return Original admitted target context, never the draft's larger positional extent. */
    [[nodiscard]] int contextLimit() const noexcept { return context_limit_; }
    /** @return Depth policy of every selector in this family. */
    [[nodiscard]] DSparkVerificationDepthMode depthMode() const noexcept { return depth_; }
    /** @return Exact verifier workspace layout used by the CUDA exact target family. */
    [[nodiscard]] const auto &verifierWorkspace() const noexcept { return verifier_; }

private:
    friend class ::llaminar2::MemoryPlanner;
    /** @brief Require the same original serial continuation and full context before a quote. */
    void requireOriginal(const ModelMemoryProfile &profile, const DevicePlanConfig &input) const;
    /** @brief Include the original native draft and its serial setup peak in the rank certificate. */
    [[nodiscard]] PhysicalMemoryPlanBuilder extendColdPlan(const PhysicalMemoryPlan &admittedGraphBOM) const;

    /** @brief Store declarations authenticated against the original loader and rank-local allocator. */
    DeepSeekV4DSparkCUDAColdRequirements(PhysicalMemoryAllocatorIdentity participant,
        DrafterPairedWeightRequirements weights, std::vector<GraphArenaStorageEntry> activations,
        std::size_t activationBytes, llaminar2::SerialWorkspaceFamilyPlan workspace,
        DeepSeekV4VerifierWorkspace verifier, int contextLimit, DSparkVerificationDepthMode depth, int members, bool serving);

    const PhysicalMemoryAllocatorIdentity participant_;
    const DrafterPairedWeightRequirements weights_;
    const std::vector<GraphArenaStorageEntry> activations_;
    const std::size_t activation_bytes_;
    const llaminar2::SerialWorkspaceFamilyPlan workspace_;
    const DeepSeekV4VerifierWorkspace verifier_;
    const int context_limit_;
    const DSparkVerificationDepthMode depth_;
    int members_; ///< Participants of the target's local tensor-parallel domain; 1 for a whole target.
    const bool serving_;
};
} // namespace deepseek4
} // namespace llaminar2
