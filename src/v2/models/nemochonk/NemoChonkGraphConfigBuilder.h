/**
 * @file NemoChonkGraphConfigBuilder.h
 * @brief Declarative model geometry and typed weight wiring for NemoChonk.
 */
#pragma once

#include "../qwen/QwenStandardGraphConfigBuilder.h"

namespace llaminar2
{
    struct GGUFModel;

    class NemoChonkGraphConfigBuilder final : public QwenStandardGraphConfigBuilder
    {
    public:
        bool populateFromModelContext(IModelContext &ctx, GraphConfig &config) override;
        static void populateFromDirectory(const GGUFModel &model, GraphConfig &config);
        ModelWeights buildWeights(WeightAccessor get_weight) override;
    };

} // namespace llaminar2
