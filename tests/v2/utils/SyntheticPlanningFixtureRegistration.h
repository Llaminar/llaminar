/**
 * @file SyntheticPlanningFixtureRegistration.h
 * @brief Test-only registry bootstrap for synthetic planning and pipeline fixtures.
 *
 * Production binaries (`llaminar2`) register only the active megakernel serving
 * architectures (`qwen4exp`, `deepseek4`, `nemochonk`). Unit and integration
 * tests that exercise model-neutral planning, sharding, pipeline transport, or
 * expert-overlay mechanics over compact synthetic fixtures register dedicated
 * test-only architecture identities here so production registries stay clean
 * while generic infrastructure coverage remains intact.
 */
#pragma once

#include "execution/local_execution/graph/GraphBuilderRegistry.h"
#include "execution/local_execution/graph/SchemaFactoryRegistry.h"
#include "execution/moe/DeviceMoEArrivalForwardDeclaration.h"
#include "models/GraphConfigBuilderRegistry.h"
#include "models/qwen/Qwen2Schema.h"
#include "models/qwen/QwenStandardGraphConfigBuilder.h"
#include "models/qwen35/Qwen35Graph.h"
#include "models/qwen35/Qwen35GraphConfigBuilder.h"
#include "models/qwen35/Qwen35Schema.h"
#include "models/qwen35moe/Qwen35MoEGraph.h"
#include "models/qwen35moe/Qwen35MoEGraphConfigBuilder.h"
#include "models/qwen35moe/Qwen35MoESchema.h"

#include "SyntheticDenseGraph.h"

#include <memory>
#include <mutex>
#include <string>
#include <string_view>

namespace llaminar2::test
{
    inline constexpr std::string_view kTestSyntheticDenseArch = "test_synthetic_dense";
    inline constexpr std::string_view kTestSyntheticMoEArch = "test_synthetic_moe";
    inline constexpr std::string_view kTestSyntheticQwen2Arch = "test_synthetic_qwen2_dense";

    /** @brief Test-only Qwen35 dense graph carrying its registered synthetic architecture name. */
    class SyntheticDenseGraph final : public Qwen35Graph
    {
    public:
        using Qwen35Graph::Qwen35Graph;
        std::string architectureName() const override { return std::string(kTestSyntheticDenseArch); }
    };

    /** @brief Test-only Qwen35 MoE graph carrying its registered synthetic architecture name. */
    class SyntheticMoEGraph final : public Qwen35MoEGraph
    {
    public:
        using Qwen35MoEGraph::Qwen35MoEGraph;
        std::string architectureName() const override { return std::string(kTestSyntheticMoEArch); }
    };

    /** @brief Test-only Qwen2 dense graph carrying its registered synthetic architecture name. */
    class SyntheticQwen2Graph final : public QwenStandardGraph
    {
    public:
        using QwenStandardGraph::QwenStandardGraph;
        std::string architectureName() const override { return std::string(kTestSyntheticQwen2Arch); }
    };

    /**
     * @brief Register test-only synthetic fixture architectures once per test process.
     *
     * Never linked into production binaries; production registries contain only
     * active megakernel architectures (`qwen4exp`, `deepseek4`, `nemochonk`).
     */
    inline void ensureSyntheticPlanningFixtureArchitecturesRegistered()
    {
        static std::once_flag once;
        std::call_once(once, []() {
            // Ensure built-ins initialize before adding test-only fixture entries.
            (void)SchemaFactoryRegistry::isSupported("qwen4exp");
            (void)GraphBuilderRegistry::isSupported("qwen4exp");
            (void)GraphConfigBuilderRegistry::isSupported("qwen4exp");

            if (!SchemaFactoryRegistry::isSupported(std::string(kTestSyntheticDenseArch)))
            {
                SchemaFactoryRegistry::registerFactory(
                    std::string(kTestSyntheticDenseArch),
                    []() { return std::make_unique<Qwen35SchemaFactory>(); });
            }
            if (!GraphConfigBuilderRegistry::isSupported(std::string(kTestSyntheticDenseArch)))
            {
                GraphConfigBuilderRegistry::registerFactory(
                    std::string(kTestSyntheticDenseArch),
                    []() { return std::make_unique<Qwen35GraphConfigBuilder>(); });
            }
            if (!GraphBuilderRegistry::isSupported(std::string(kTestSyntheticDenseArch)))
            {
                GraphBuilderRegistry::registerFactory(
                    std::string(kTestSyntheticDenseArch),
                    [](const GraphConfig &cfg, std::shared_ptr<IMPIContext> mpi) {
                        return std::make_shared<SyntheticDenseGraph>(cfg, std::move(mpi));
                    });
            }

            if (!SchemaFactoryRegistry::isSupported(std::string(kTestSyntheticMoEArch)))
            {
                SchemaFactoryRegistry::registerFactory(
                    std::string(kTestSyntheticMoEArch),
                    []() { return std::make_unique<Qwen35MoESchemaFactory>(); });
            }
            if (!GraphConfigBuilderRegistry::isSupported(std::string(kTestSyntheticMoEArch)))
            {
                GraphConfigBuilderRegistry::registerFactory(
                    std::string(kTestSyntheticMoEArch),
                    []() { return std::make_unique<Qwen35MoEGraphConfigBuilder>(); });
            }
            if (!GraphBuilderRegistry::isSupported(std::string(kTestSyntheticMoEArch)))
            {
                GraphBuilderRegistry::registerFactory(
                    std::string(kTestSyntheticMoEArch),
                    [](const GraphConfig &cfg, std::shared_ptr<IMPIContext> mpi) {
                        return std::make_shared<SyntheticMoEGraph>(cfg, std::move(mpi));
                    },
                    &DeviceMoEArrivalForwardDeclaration::declare);
            }

            if (!SchemaFactoryRegistry::isSupported(std::string(kTestSyntheticQwen2Arch)))
            {
                SchemaFactoryRegistry::registerFactory(
                    std::string(kTestSyntheticQwen2Arch),
                    []() { return std::make_unique<Qwen2SchemaFactory>(); });
            }
            if (!GraphConfigBuilderRegistry::isSupported(std::string(kTestSyntheticQwen2Arch)))
            {
                GraphConfigBuilderRegistry::registerFactory(
                    std::string(kTestSyntheticQwen2Arch),
                    []() { return std::make_unique<QwenStandardGraphConfigBuilder>(); });
            }
            if (!GraphBuilderRegistry::isSupported(std::string(kTestSyntheticQwen2Arch)))
            {
                GraphBuilderRegistry::registerFactory(
                    std::string(kTestSyntheticQwen2Arch),
                    [](const GraphConfig &cfg, std::shared_ptr<IMPIContext> mpi) {
                        return std::make_shared<SyntheticQwen2Graph>(cfg, std::move(mpi));
                    });
            }
        });
    }

    /** @return Registered test-only synthetic dense architecture identifier. */
    inline std::string syntheticDenseArch()
    {
        ensureSyntheticPlanningFixtureArchitecturesRegistered();
        return std::string(kTestSyntheticDenseArch);
    }

    /** @return Registered test-only synthetic MoE architecture identifier. */
    inline std::string syntheticMoEArch()
    {
        ensureSyntheticPlanningFixtureArchitecturesRegistered();
        return std::string(kTestSyntheticMoEArch);
    }

    /** @return Registered test-only synthetic Qwen2-schema dense architecture identifier. */
    inline std::string syntheticQwen2Arch()
    {
        ensureSyntheticPlanningFixtureArchitecturesRegistered();
        return std::string(kTestSyntheticQwen2Arch);
    }
} // namespace llaminar2::test
