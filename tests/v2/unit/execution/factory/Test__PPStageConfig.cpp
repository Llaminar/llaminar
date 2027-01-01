/**
 * @file Test__FactoryPPStageConfig.cpp
 * @brief Unit tests for FactoryPPStageConfig struct in InferenceRunnerFactory
 *
 * Tests local and model-bound validation and layer counting. Bounds and global
 * component ownership must be checked before a stage allocates buffers or
 * loads weights; trailing MTP blocks are not main-forward pipeline layers.
 *
 * @author David Sanftenberg
 * @date February 2026
 */

#include <gtest/gtest.h>

#include "execution/factory/InferenceRunnerFactory.h"
#include "execution/local_execution/orchestrators/RankOrchestrator.h"
#include "loaders/WeightManager.h"
#include "execution/local_execution/orchestrators/DeviceGraphOrchestrator.h"
#include "backends/BackendManager.h"
#include "mocks/MockModelContext.h"
#include "utils/TestTensorFactory.h"
#include "utils/CPUFactoryTestAdmission.h"
#include "utils/SyntheticPlanningFixtureRegistration.h"
#include "loaders/ModelContext.h"

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
    /** @brief A stage-local convenience count must not replace global metadata. */
    class ScopedCountModelContext final : public MockModelContext
    {
    public:
        /** @return This participant's six main-forward layers. */
        int blockCount() const override { return 6; }
        /** @return The complete model's count, including its next-N block. */
        int totalBlockCount() const override { return 25; }
    };

    /** @brief Metadata-free contexts must fail before any stage materialization. */
    class MissingLoaderModelContext final : public MockModelContext
    {
    public:
        /** @return No metadata authority, deliberately exercising rejection. */
        std::shared_ptr<IModelLoader> loader() override { return {}; }
    };
}

/** @test Every valid main-forward partition retains its model-bound scope. */
TEST(Test__FactoryPPStageConfig, ModelBoundScopeAcceptsEveryPartition)
{
    constexpr int layers = 24;
    MockModelContext model;
    model.setBlockCount(layers);
    for (int first = 0; first < layers; ++first)
        for (int last = first + 1; last <= layers; ++last)
        {
            const FactoryPPStageConfig scope{
                .first_layer = first, .last_layer = last,
                .has_embedding = first == 0, .has_lm_head = last == layers};
            EXPECT_NO_THROW(scope.requireValidForModel(model));
        }
}

/** @test A sidecar block or malformed range cannot enter main PP geometry. */
TEST(Test__FactoryPPStageConfig, ModelBoundScopeRejectsOutOfRangeBeforeAllocation)
{
    MockModelContext model;
    model.setBlockCount(24);
    for (const auto scope : {FactoryPPStageConfig{0, 25},
                             FactoryPPStageConfig{-1, 4},
                             FactoryPPStageConfig{4, 4},
                             FactoryPPStageConfig{8, 4}})
        EXPECT_THROW(scope.requireValidForModel(model), std::invalid_argument);
    model.setBlockCount(0);
    EXPECT_THROW((FactoryPPStageConfig{0, 1}.requireValidForModel(model)),
                 std::invalid_argument);
}

/** @test A valid local range is insufficient to claim a global component. */
TEST(Test__FactoryPPStageConfig, ModelBoundScopeRejectsMisplacedGlobalOwners)
{
    MockModelContext model;
    model.setBlockCount(24);
    EXPECT_THROW((FactoryPPStageConfig{4, 24, true, true}.requireValidForModel(model)),
                 std::invalid_argument);
    EXPECT_THROW((FactoryPPStageConfig{0, 20, true, true}.requireValidForModel(model)),
                 std::invalid_argument);
}

/** @test Sidecar metadata and a stage-local count cannot change global PP bounds. */
TEST(Test__FactoryPPStageConfig, ModelMetadataOwnsMainBoundaryDespiteStageOverride)
{
    ScopedCountModelContext model;
    model.setArchitecture("qwen35");
    model.setBlockCount(25);
    model.mockLoader().setIntParam("qwen35.nextn_predict_layers", 1);
    model.mockLoader().addTensor("blk.24.nextn.eh_proj.weight",
        TestTensorFactory::createFP32({1, 1}));
    ASSERT_EQ(model.blockCount(), 6);
    ASSERT_EQ(model.totalBlockCount(), 25);

    EXPECT_NO_THROW((FactoryPPStageConfig{18, 24, false, true}.requireValidForModel(model)));
    EXPECT_NO_THROW((FactoryPPStageConfig{0, 6, true, false}.requireValidForModel(model)));
    EXPECT_THROW((FactoryPPStageConfig{18, 25, false, true}.requireValidForModel(model)),
                 std::invalid_argument);
    EXPECT_THROW((FactoryPPStageConfig{0, 6, true, true}.requireValidForModel(model)),
                 std::invalid_argument);
    EXPECT_EQ(model.getWeightCallCount(), 0u);
    EXPECT_EQ(model.loadTensorCallCount(), 0u);
}

/** @test A next-N depth number alone is not evidence of a trailing sidecar block. */
TEST(Test__FactoryPPStageConfig, MainBoundaryRetainsBlocksWithoutNextNTensor)
{
    MockModelContext model;
    model.setArchitecture("qwen35");
    model.setBlockCount(25);
    model.mockLoader().setIntParam("qwen35.nextn_predict_layers", 1);
    EXPECT_NO_THROW((FactoryPPStageConfig{18, 25, false, true}.requireValidForModel(model)));
    EXPECT_THROW((FactoryPPStageConfig{18, 24, false, true}.requireValidForModel(model)),
                 std::invalid_argument);
}

/** @test The injected production factory rejects invalid scope before device work. */
TEST(Test__FactoryPPStageConfig, InjectedFactoryRejectsInvalidScopeBeforeMaterialization)
{
    auto model = std::make_shared<MockModelContext>();
    model->setBlockCount(24);
    InferenceRunnerConfig config;
    config.pp_stage_config = FactoryPPStageConfig{18, 25, false, true};
    EXPECT_THROW(createTestableInferenceRunner(model, DeviceId::cpu(), config),
                 std::invalid_argument);
    EXPECT_EQ(model->getWeightCallCount(), 0u);
    EXPECT_EQ(model->loadTensorCallCount(), 0u);
}

/**
 * @test PP construction cannot materialize a graph before its input is bound.
 *
 * CPU MoE normally requests an eager workspace family, so this device-free
 * fixture exercises the same premature factory transition as GPU MTP. Only
 * global weights are supplied deliberately: stage construction may allocate
 * its admitted banks, but graph declaration belongs to the enclosing pipeline
 * after every stage and transport edge exists. Neither a head, an interior
 * stage nor the tail may enter graph declaration from the participant factory.
 */
TEST(Test__FactoryPPStageConfig, PipelineConstructionLeavesGraphDeclarationToComposer)
{
    initCPUBackend(-1);
    const std::string arch = syntheticMoEArch();
    auto model = MockModelContextBuilder()
        .setArchitecture(arch).setBlockCount(3)
        .setEmbeddingLength(32).setHeadCount(1).setHeadCountKV(1)
        .setFeedForwardLength(64).setVocabSize(32).setContextLength(64)
        .addTensor("token_embd.weight", TestTensorFactory::createFP32({32, 32}))
        .addTensor("output_norm.weight", TestTensorFactory::createFP32({32}))
        .addTensor("output.weight", TestTensorFactory::createFP32({32, 32}))
        .build();
    auto &loader = model->mockLoader();
    loader.setIntParam(arch + ".expert_count", 4);
    loader.setIntParam(arch + ".expert_used_count", 2);
    loader.setIntParam(arch + ".expert_feed_forward_length", 64);
    loader.setIntParam(arch + ".full_attention_interval", 1);
    loader.setIntParam(arch + ".ssm.conv_kernel", 4);
    loader.setIntParam(arch + ".ssm.state_size", 32);
    loader.setIntParam(arch + ".ssm.inner_size", 32);
    loader.setIntParam(arch + ".ssm.group_count", 1);
    loader.setIntParam(arch + ".ssm.time_step_rank", 1);

    for (int stage = 0; stage < 3; ++stage)
    {
        SCOPED_TRACE(stage);
        InferenceRunnerConfig config;
        config.max_seq_len = config.activation_seq_len = 64;
        config.pp_stage_config = FactoryPPStageConfig{
            stage, stage + 1, stage == 0, stage == 2};
        auto runner = createTestableInferenceRunner(model,DeviceId::cpu(),config,
            cpuFactoryTestAdmission(model,config.batch_size,config.max_seq_len));
        ASSERT_NE(runner, nullptr);
        ASSERT_NE(runner->getHiddenState(), nullptr);
        auto *device = dynamic_cast<DeviceGraphOrchestrator *>(runner.get());
        ASSERT_NE(device, nullptr);
        if (stage != 0)
            EXPECT_FALSE(device->materializeForwardGraphForShape(1))
                << "Deferring construction must not weaken the required input-owner check";
    }
}

/** @test Missing metadata is an admission error, never permission to guess bounds. */
TEST(Test__FactoryPPStageConfig, MissingModelMetadataRejectsScope)
{
    MissingLoaderModelContext model;
    EXPECT_THROW((FactoryPPStageConfig{0, 1, true, true}.requireValidForModel(model)),
                 std::invalid_argument);
}

// =============================================================================
// FactoryPPStageConfig Validation Tests
// =============================================================================

/**
 * @test Valid config with all layers (first and last stage combined)
 */
TEST(Test__FactoryPPStageConfig, ValidConfigWithAllLayers)
{
    FactoryPPStageConfig config;
    config.first_layer = 0;
    config.last_layer = 24;
    config.has_embedding = true;
    config.has_lm_head = true;

    EXPECT_TRUE(config.isValid());
    EXPECT_EQ(config.layerCount(), 24);
}

/**
 * @test Valid config for a middle stage (no embedding, no lm_head)
 */
TEST(Test__FactoryPPStageConfig, ValidConfigMiddleStage)
{
    FactoryPPStageConfig config;
    config.first_layer = 6;
    config.last_layer = 12;
    config.has_embedding = false;
    config.has_lm_head = false;

    EXPECT_TRUE(config.isValid());
    EXPECT_EQ(config.layerCount(), 6);
}

/**
 * @test Valid config for first stage only (has embedding, no lm_head)
 */
TEST(Test__FactoryPPStageConfig, ValidConfigFirstStageOnly)
{
    FactoryPPStageConfig config;
    config.first_layer = 0;
    config.last_layer = 6;
    config.has_embedding = true;
    config.has_lm_head = false;

    EXPECT_TRUE(config.isValid());
    EXPECT_EQ(config.layerCount(), 6);
}

/**
 * @test Valid config for last stage only (no embedding, has lm_head)
 */
TEST(Test__FactoryPPStageConfig, ValidConfigLastStageOnly)
{
    FactoryPPStageConfig config;
    config.first_layer = 18;
    config.last_layer = 24;
    config.has_embedding = false;
    config.has_lm_head = true;

    EXPECT_TRUE(config.isValid());
    EXPECT_EQ(config.layerCount(), 6);
}

/**
 * @test Invalid config with negative first_layer
 */
TEST(Test__FactoryPPStageConfig, InvalidNegativeFirstLayer)
{
    FactoryPPStageConfig config;
    config.first_layer = -1;
    config.last_layer = 10;

    EXPECT_FALSE(config.isValid());
}

/**
 * @test Invalid config where first_layer equals last_layer (zero layers)
 */
TEST(Test__FactoryPPStageConfig, InvalidFirstLayerEqualLastLayer)
{
    FactoryPPStageConfig config;
    config.first_layer = 5;
    config.last_layer = 5;

    EXPECT_FALSE(config.isValid());
}

/**
 * @test Invalid config where first_layer is greater than last_layer
 */
TEST(Test__FactoryPPStageConfig, InvalidFirstLayerGreaterThanLastLayer)
{
    FactoryPPStageConfig config;
    config.first_layer = 10;
    config.last_layer = 5;

    EXPECT_FALSE(config.isValid());
}

/**
 * @test Default-constructed config has expected initial values
 */
TEST(Test__FactoryPPStageConfig, DefaultConstructedValues)
{
    FactoryPPStageConfig config;

    // Default values as per struct definition
    EXPECT_EQ(config.first_layer, 0);
    EXPECT_EQ(config.last_layer, 0);
    EXPECT_FALSE(config.has_embedding);
    EXPECT_FALSE(config.has_lm_head);

    // Default config is NOT valid (first_layer == last_layer means 0 layers)
    EXPECT_FALSE(config.isValid());
}

// =============================================================================
// FactoryPPStageConfig Layer Count Tests
// =============================================================================

/**
 * @test Layer count calculation for single layer stage
 */
TEST(Test__FactoryPPStageConfig, LayerCountSingleLayer)
{
    FactoryPPStageConfig config;
    config.first_layer = 5;
    config.last_layer = 6;

    EXPECT_EQ(config.layerCount(), 1);
}

/**
 * @test Layer count calculation for multi-layer stage
 */
TEST(Test__FactoryPPStageConfig, LayerCountMultiLayer)
{
    FactoryPPStageConfig config;
    config.first_layer = 0;
    config.last_layer = 8;

    EXPECT_EQ(config.layerCount(), 8);
}

/**
 * @test Layer count is consistent with [first, last) range semantics
 */
TEST(Test__FactoryPPStageConfig, LayerCountRangeSemantics)
{
    // For a 24-layer model split into 3 stages:
    // Stage 0: layers [0, 8)  -> 8 layers
    // Stage 1: layers [8, 16) -> 8 layers
    // Stage 2: layers [16, 24) -> 8 layers

    FactoryPPStageConfig stage0{.first_layer = 0, .last_layer = 8, .has_embedding = true, .has_lm_head = false};
    FactoryPPStageConfig stage1{.first_layer = 8, .last_layer = 16, .has_embedding = false, .has_lm_head = false};
    FactoryPPStageConfig stage2{.first_layer = 16, .last_layer = 24, .has_embedding = false, .has_lm_head = true};

    EXPECT_EQ(stage0.layerCount(), 8);
    EXPECT_EQ(stage1.layerCount(), 8);
    EXPECT_EQ(stage2.layerCount(), 8);

    // Total layers across all stages should equal 24
    EXPECT_EQ(stage0.layerCount() + stage1.layerCount() + stage2.layerCount(), 24);

    // All stages should be valid
    EXPECT_TRUE(stage0.isValid());
    EXPECT_TRUE(stage1.isValid());
    EXPECT_TRUE(stage2.isValid());
}

// =============================================================================
// FactoryPPStageConfig Edge Cases
// =============================================================================

/**
 * @test Very large layer indices are valid
 */
TEST(Test__FactoryPPStageConfig, LargeLayerIndices)
{
    FactoryPPStageConfig config;
    config.first_layer = 1000;
    config.last_layer = 2000;
    config.has_embedding = false;
    config.has_lm_head = false;

    EXPECT_TRUE(config.isValid());
    EXPECT_EQ(config.layerCount(), 1000);
}

/**
 * @test Designated initializer syntax works correctly
 */
TEST(Test__FactoryPPStageConfig, DesignatedInitializerSyntax)
{
    FactoryPPStageConfig config{
        .first_layer = 12,
        .last_layer = 24,
        .has_embedding = false,
        .has_lm_head = true};

    EXPECT_EQ(config.first_layer, 12);
    EXPECT_EQ(config.last_layer, 24);
    EXPECT_FALSE(config.has_embedding);
    EXPECT_TRUE(config.has_lm_head);
    EXPECT_TRUE(config.isValid());
    EXPECT_EQ(config.layerCount(), 12);
}


/** @test Concrete model allocation authority cannot be replaced by a test hook. */
TEST(Test__FactoryPPStageConfig, ConcreteModelRejectsTestGraphAllocationAdmission)
{
    const auto model=ModelContext::createForTesting("factory_admission_rejection.gguf",nullptr,1,true);
    bool invoked=false;
    TestableInferenceRunnerOverrides overrides;
    overrides.test_graph_allocation_admission=[&](const std::shared_ptr<IGraphBuilder>&)
        ->std::shared_ptr<PhysicalMemoryAuthority> {invoked=true;return {};};
    EXPECT_THROW((void)createTestableInferenceRunner(model,DeviceId::cpu(),{},overrides),std::invalid_argument);
    EXPECT_FALSE(invoked);
}

/** @test Direct rank construction rejects test admission before graph callbacks or physical setup. */
TEST(Test__FactoryPPStageConfig, DirectConcreteRankRejectsTestAdmissionBeforeSetup)
{
    const auto model=ModelContext::createForTesting("direct_rank_admission_rejection.gguf",nullptr,1,true);
    ASSERT_TRUE(model);ASSERT_TRUE(model->concreteWeightManager());
    PhysicalMemoryPlanBuilder plan;
    plan.add({0,DeviceId::cpu(),1,1},PhysicalMemoryOwner::ExecutionWorkspace,0);
    auto memory=std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()),0);
    model->concreteWeightManager()->installPhysicalMemoryAuthority(memory);
    bool invoked=false;
    RankOrchestrator::Config config;
    config.devices={GlobalDeviceAddress::cpu()};
    config.test_runner_overrides.test_graph_allocation_admission=
        [&](const std::shared_ptr<IGraphBuilder>&)->std::shared_ptr<PhysicalMemoryAuthority>
        {invoked=true;return memory;};
    try
    {
        RankOrchestrator rank(model,config);
        FAIL()<<"Concrete direct constructor accepted test admission";
    }
    catch(const std::invalid_argument &error)
    {
        EXPECT_STREQ(error.what(),"Concrete rank model cannot accept test graph allocation admission");
    }
    EXPECT_FALSE(invoked);
    EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(),PhysicalMemoryOwner::ExecutionWorkspace,
        PhysicalMemoryMaterializationKind::NewAllocation),0u);
    EXPECT_EQ(model->concreteWeightManager()->physicalMemoryAuthority(),memory);
}
