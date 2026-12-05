/**
 * @file DeepSeekV4DSparkPreparedSidecar.h
 * @brief Original-source cold preparation for one admitted DSpark sidecar.
 *
 * The target and draft have distinct immutable weight identities but a single
 * rank PMA. Staging is serial: the ordinary loader has already completed and
 * retired its workspace before the draft can start. Native target tables are
 * borrowed later by the graph; this owner never prepares another copy.
 */
#pragma once

#include "DeepSeekV4DSparkWeightPlan.h"
#include "loaders/ModelContext.h"
#include "loaders/PreparedWeightStore.h"
#include "loaders/WeightManager.h"

namespace llaminar2::deepseek4
{
/** @brief Keep the complete draft freeze and its original loader/manager alive through graph retirement. */
class DeepSeekV4DSparkPreparedSidecar final
{
public:
    /**
     * @brief Materialize the already admitted active pair after ordinary staging retirement.
     * @param target Original target and sealed draft loader lifetime.
     * @param quote Cold requirements used in this same rank's capacity admission.
     * @param device Exact graph participant.
     * @param memory Sole PMA installed on the original target manager.
     * @return Sole draft manager/weights owner, never a new participant or allocator.
     * @throws std::invalid_argument For foreign source or CPU participant ownership.
     * @throws std::logic_error Unless ordinary preparation on the same PMA has completed.
     */
    [[nodiscard]] static DeepSeekV4DSparkPreparedSidecar materializeCPU(std::shared_ptr<ModelContext> target,
        const DSparkPairedWeightRequirements &quote, DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> memory)
    {
        if (!target || !memory || !device.is_cpu() ||
            quote.weightPlan().strategy().devices != std::vector<DeviceId>{device})
            throw std::invalid_argument("DeepSeek-V4 DSpark CPU preparation requires its original admitted participant");
        auto &loader = target->concreteLoader();
        if (loader.dsparkManifest() != &quote.manifest() || &loader.requireActiveDSparkSource() != &quote.draftLoader())
            throw std::invalid_argument("DeepSeek-V4 DSpark weight requirements belong to a foreign pair");
        const auto ordinary = target->concreteWeightManager();
        if (!ordinary || ordinary->physicalMemoryAuthority() != memory ||
            !ordinary->lifecycleGates().device_preparation_complete)
            throw std::logic_error("DeepSeek-V4 DSpark setup must follow ordinary weight preparation on the same PMA");
        auto draft = std::make_unique<WeightManager>(quote.draftLoader());
        draft->setWeightShardingConfig(WeightShardingConfig{});
        draft->installPhysicalMemoryAuthority(memory);
        draft->setPreparedWeightStore(std::make_shared<PreparedWeightStore>(quote.weightPlan().strategy().model_id));
        auto frozen = draft->materialize(quote.weightPlan());
        if (!draft->prepareWeightsForDevice(frozen, device, /*include_expert_jobs=*/true))
            throw std::runtime_error("DeepSeek-V4 DSpark native paired weight preparation failed");
        return DeepSeekV4DSparkPreparedSidecar(std::move(target), std::move(draft), std::move(frozen));
    }

    /** @return Original frozen draft bindings; target vocabulary tables are absent. */
    const FrozenModelWeightSet &frozen() const noexcept { return frozen_; }
    /** @return Original draft consumer lookup and expert preparation owner. */
    WeightManager &manager() const noexcept { return *manager_; }

private:
    /** @brief Declare lifetime ordering: frozen leases, manager, then original loader retire. */
    DeepSeekV4DSparkPreparedSidecar(std::shared_ptr<ModelContext> target, std::unique_ptr<WeightManager> manager,
        FrozenModelWeightSet frozen)
        : target_(std::move(target)), manager_(std::move(manager)), frozen_(std::move(frozen)) {}

    std::shared_ptr<ModelContext> target_;
    std::unique_ptr<WeightManager> manager_;
    FrozenModelWeightSet frozen_;
};
} // namespace llaminar2::deepseek4
