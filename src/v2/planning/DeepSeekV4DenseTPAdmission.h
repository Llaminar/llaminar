/**
 * @file DeepSeekV4DenseTPAdmission.h
 * @brief Source and execution contract shared by optional proposals and authored rank compilation.
 *
 * This is a geometry witness, not a memory quote. Both callers supply the
 * original ordered domain and the resolved startup policy. Only the installed
 * rank retains the resulting assignment; PMA owns all capacity decisions.
 */
#pragma once

#include "models/deepseek4/DeepSeekV4DenseCUDADomain.h"
#include "config/TensorParallelConfig.h"

namespace llaminar2
{
    class PlanningModelMetadata;
    struct OrchestrationConfig;
    struct MTPRuntimeConfig;

    namespace deepseek4
    {
        /** @brief Validate original participants, execution policy and source cuts together.
         * @throws std::invalid_argument if the proposal cannot represent the original model.
         * The bound domain borrows the caller's placement; do not retain it past that owner.
         */
        struct DenseTPAdmission
        {
            DenseCUDADomain binding;
            TensorParallelConfig assignment;

            [[nodiscard]] static DenseTPAdmission bind(const MoERoutedExpertPlacementPlan &plan,
                const PlanningModelMetadata &model, const OrchestrationConfig &config,
                int batchSize, const MTPRuntimeConfig &mtp);
        };
    }
}
