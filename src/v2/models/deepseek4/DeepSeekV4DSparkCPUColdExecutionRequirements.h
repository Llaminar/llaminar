/**
 * @file DeepSeekV4DSparkCPUColdExecutionRequirements.h
 * @brief Bind original CPU weights, paired arena, and one serial workspace to the rank PMA quote.
 *
 * This cold declaration owns no physical allocation, live frontier or second
 * admission ledger. The factory uses the very same objects to materialize the
 * original prepared graph family after the rank's complete BOM is admitted.
 */
#pragma once

#include "DeepSeekV4DSparkCPUCanonicalStorage.h"
#include "DeepSeekV4DSparkCPUWorkspace.h"
#include "DeepSeekV4DrafterWeightPlan.h"

namespace llaminar2
{
class PlanningModelMetadata;
class MemoryPlanner;
struct DevicePlanConfig;

namespace deepseek4
{
/** @brief Independent cold envelopes for original draft q and request target p. */
struct DSparkCPUCompactEnvelope
{
    int proposalSupport; ///< Authored fixed draft support capacity, never borrowed from p.
    int targetSupport; ///< Largest request top-k the target sampler may admit.
};

/** @brief Immutable root of the original paired CPU continuation declaration. */
class DSparkCPUColdExecutionRequirements final
{
public:
    /**
     * @brief Declare a complete CPU pair before its physical certificate is built.
     * @param loader Original active, authenticated target and draft source owner.
     * @param target Immutable planning index of the unchanged original target.
     * @param participant Exact rank/NUMA allocator that will execute both roles.
     * @param contextLimit Original admitted context including prefill and continuation.
     * @param targetRows Largest retained exact verifier alternative, including its initial condition.
     * @param compact Separate immutable draft and target support capacities.
     */
    [[nodiscard]] static std::shared_ptr<const DSparkCPUColdExecutionRequirements> declare(ModelLoader &loader,
        const PlanningModelMetadata &target, PhysicalMemoryAllocatorIdentity participant,
        int contextLimit, int targetRows, DSparkCPUCompactEnvelope compact);

    /** @return Frozen allocator identity, including original MPI rank. */
    [[nodiscard]] auto participant() const noexcept { return participant_; }
    /** @return The same distinct source preparation used by the CPU graph family. */
    [[nodiscard]] const auto &weights() const noexcept { return weights_; }
    /** @return Original retained workspace identity for the canonical estimator and runtime family. */
    [[nodiscard]] const auto &workspace() const noexcept { return workspace_; }
    /** @return Exact paired graph/typed-control roots, used by admission and arena registration. */
    [[nodiscard]] const auto &arena() const noexcept { return arena_; }

private:
    friend class ::llaminar2::MemoryPlanner;
    /** @brief Require the same original serial continuation and full context before a quote. */
    void requireOriginal(const ModelMemoryProfile &profile, const DevicePlanConfig &input) const;
    /** @brief Include the original native draft and its serial setup peak in the rank certificate. */
    [[nodiscard]] PhysicalMemoryPlanBuilder extendColdPlan(const PhysicalMemoryPlan &graphBOM) const;

    /** @brief Store declarations authenticated against the original loader and rank-local allocator. */
    DSparkCPUColdExecutionRequirements(PhysicalMemoryAllocatorIdentity participant, DrafterPairedWeightRequirements weights,
        std::shared_ptr<const DSparkCPUWorkspacePlan> workspace, DSparkCPUCanonicalStorage arena);

    const PhysicalMemoryAllocatorIdentity participant_;
    const DrafterPairedWeightRequirements weights_;
    const std::shared_ptr<const DSparkCPUWorkspacePlan> workspace_;
    const DSparkCPUCanonicalStorage arena_;
};
} // namespace deepseek4
} // namespace llaminar2
