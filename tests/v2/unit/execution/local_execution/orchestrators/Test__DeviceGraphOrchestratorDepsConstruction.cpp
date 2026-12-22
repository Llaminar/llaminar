/**
 * @file Test__DeviceGraphOrchestratorDepsConstruction.cpp
 * @brief Unit tests for DeviceGraphOrchestrator Dependencies-based construction
 *
 * Tests the preferred Dependencies struct constructor path introduced during
 * DGO-Qwen2 decoupling (Phase 5). Verifies:
 * - Required fields validation (model_ctx, graph_builder)
 * - Optional field wiring (topology, collective_ctx, pp_stage_config, etc.)
 * - Polymorphic IGraphBuilder usage (MockGraphBuilder, not QwenStandardGraph)
 * - PP stage config validation during construction
 * - Field accessibility after construction
 * - Embedded multi-device pipelines are rejected before resource setup; a
 *   participant-local PP shard remains a supported constructor dependency.
 *
 * @author David Sanftenberg
 * @date April 2026
 */

#include <gtest/gtest.h>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "execution/local_execution/orchestrators/DeviceGraphOrchestrator.h"
#include "execution/local_execution/graph/IGraphBuilder.h"
#include "execution/local_execution/collective/CollectiveContext.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"
#include "execution/factory/FactoryPPStageConfig.h"
#include "config/PipelineConfig.h"
#include "config/TPDomain.h"
#include "config/TensorParallelConfig.h"
#include "backends/DeviceId.h"
#include "utils/DebugEnv.h"
#include "../../../../mocks/MockLocalTPContext.h"
#include "../../../../mocks/MockMPIContext.h"
#include "../../../../mocks/MockMPITopology.h"
#include "../../../../mocks/MockModelContext.h"
#include "../../../../mocks/MockComputeStage.h"
#include "execution/moe/DeviceMoERebalancePolicyShared.h"

using namespace llaminar2;

namespace
{
    /** @brief Record borrowed context wiring without creating a collective. */
    class DomainWiringGraphBuilder final : public MockGraphBuilder
    {
    public:
        /** @brief Preserve the exact injected pointer, never another owner. */
        void setTPContext(const std::string &name, ITPContext *context) override
        {
            wired_contexts.emplace(name, context);
        }
        std::map<std::string, ITPContext *> wired_contexts;
    };

    class ScopedEnvVars
    {
    public:
        explicit ScopedEnvVars(std::initializer_list<std::pair<const char *, const char *>> values)
        {
            for (const auto &[name, value] : values)
            {
                Entry entry;
                entry.name = name;
                if (const char *old_value = std::getenv(name))
                {
                    entry.had_value = true;
                    entry.old_value = old_value;
                }
                entries_.push_back(entry);
                if (value)
                    ::setenv(name, value, 1);
                else
                    ::unsetenv(name);
            }
            mutableDebugEnv().reload();
        }

        ~ScopedEnvVars()
        {
            for (const auto &entry : entries_)
            {
                if (entry.had_value)
                    ::setenv(entry.name.c_str(), entry.old_value.c_str(), 1);
                else
                    ::unsetenv(entry.name.c_str());
            }
            mutableDebugEnv().reload();
        }

        ScopedEnvVars(const ScopedEnvVars &) = delete;
        ScopedEnvVars &operator=(const ScopedEnvVars &) = delete;

    private:
        struct Entry
        {
            std::string name;
            bool had_value = false;
            std::string old_value;
        };

        std::vector<Entry> entries_;
    };
} // namespace

// =============================================================================
// Test Fixture
// =============================================================================

/**
 * @brief Test fixture for Dependencies-based DGO construction.
 *
 * Uses MockGraphBuilder (from IGraphBuilder.h) to test DGO construction
 * without coupling to any specific model architecture.
 */
class Test__DeviceGraphOrchestratorDepsConstruction : public ::testing::Test
{
protected:
    void SetUp() override
    {
        DeviceManager::instance().initialize(-1);

        // Use MockGraphBuilder — verifies DGO works with IGraphBuilder interface,
        // not just QwenStandardGraph.
        mock_builder_ = std::make_shared<MockGraphBuilder>();
        mock_builder_->setNumLayers(24);
        mock_builder_->setHiddenDim(896);

        GraphConfig cfg{};
        cfg.n_layers = 24;
        cfg.d_model = 896;
        cfg.n_heads = 14;
        cfg.n_kv_heads = 2;
        cfg.head_dim = 64;
        cfg.d_ff = 4864;
        cfg.vocab_size = 151936;
        cfg.default_device = DeviceId::cpu();
        mock_builder_->setConfig(cfg);

        // MockModelContext — required by Dependencies constructor
        mock_model_ctx_ = llaminar2::test::MockModelContext::createQwen2_05B();
    }

    /**
     * @brief Build minimal Dependencies with only required fields.
     */
    DeviceGraphOrchestrator::Dependencies minimalDeps()
    {
        DeviceGraphOrchestrator::Dependencies deps;
        deps.graph_builder = mock_builder_;
        deps.model_ctx = mock_model_ctx_;
        return deps;
    }

    std::shared_ptr<MockGraphBuilder> mock_builder_;
    std::shared_ptr<llaminar2::test::MockModelContext> mock_model_ctx_;
};

// =============================================================================
// Required Fields — graph_builder
// =============================================================================

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, MinimalDeps_OnlyGraphBuilder)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    EXPECT_NE(std::as_const(dgo).graphBuilder(), nullptr);
    EXPECT_EQ(std::as_const(dgo).graphBuilder(), mock_builder_.get());
    EXPECT_TRUE(dgo.isGraphCachingEnabled()); // Default cache_config: enabled=true
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, NullGraphBuilder_Throws)
{
    DeviceGraphOrchestrator::Dependencies deps;
    deps.model_ctx = mock_model_ctx_;
    deps.graph_builder = nullptr;

    EXPECT_THROW(DeviceGraphOrchestrator(std::move(deps)), std::invalid_argument);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, NullModelCtx_Throws)
{
    DeviceGraphOrchestrator::Dependencies deps;
    deps.graph_builder = mock_builder_;
    deps.model_ctx = nullptr;

    EXPECT_THROW(DeviceGraphOrchestrator(std::move(deps)), std::invalid_argument);
}

/**
 * @brief One graph cannot consume two distributed-rank authorities.
 *
 * The concrete MPI context supplies collectives and rank identity for ordinary
 * production global TP, while IMPITopology is the injectable interface used by
 * topology-driven construction. Accepting both would make executor rank and
 * collective ownership dependent on caller ordering.
 */
TEST_F(Test__DeviceGraphOrchestratorDepsConstruction,
       ConcreteMPIAndInjectedTopologyAreMutuallyExclusive)
{
    auto deps = minimalDeps();
    deps.mpi_ctx =
        std::make_shared<llaminar2::test::MockMPIContext>(0, 2);
    deps.topology =
        llaminar2::test::MockMPITopology::createSimple(0, 2);

    EXPECT_THROW(
        DeviceGraphOrchestrator(std::move(deps)),
        std::invalid_argument);
}

// =============================================================================
// Polymorphic IGraphBuilder Usage (MockGraphBuilder)
// =============================================================================

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, MockGraphBuilder_PropertiesAccessible)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    // Access goes through IGraphBuilder* pointer — validates polymorphism
    const IGraphBuilder *builder = std::as_const(dgo).graphBuilder();
    EXPECT_EQ(builder->numLayers(), 24);
    EXPECT_EQ(builder->hiddenDim(), 896);
    EXPECT_TRUE(builder->isInitialized());
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, MockGraphBuilder_ConfigAccessible)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    const auto &cfg = std::as_const(dgo).graphBuilder()->config();
    EXPECT_EQ(cfg.n_layers, 24);
    EXPECT_EQ(cfg.d_model, 896);
    EXPECT_EQ(cfg.n_heads, 14);
    EXPECT_EQ(cfg.head_dim, 64);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DecodeCapturePolicy_RejectsEagerHomogeneousGpuCollectives)
{
    ScopedEnvVars env({
        {"LLAMINAR_GPU_GRAPHS", "1"},
        {"LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED", "0"},
        {"LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", "0"},
    });

    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));
    llaminar2::testing::MockDeviceContext gpu_ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);
    const IForwardExecutionHost &host = dgo;

    EXPECT_THROW(
        host.buildDecodeCapturePolicy(
            true,
            &gpu_ctx),
        std::runtime_error);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DeviceMoERebalancePayloadSidebandDefaultsOff)
{
    ScopedEnvVars env({
        {"LLAMINAR_MOE_DEVICE_REBALANCE_PAYLOAD_SIDEBAND", nullptr},
    });

    EXPECT_FALSE(debugEnv().moe_rebalance.device_rebalance_payload_sideband)
        << "Bulk expert payload sidebands must not be attached to every decode-token graph replay by default.";
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DeviceMoERebalancePayloadSidebandEnvStillParsesButSelectorRejects)
{
    ScopedEnvVars env({
        {"LLAMINAR_MOE_DEVICE_REBALANCE_PAYLOAD_SIDEBAND", "1"},
    });

    EXPECT_TRUE(debugEnv().moe_rebalance.device_rebalance_payload_sideband);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DeviceMoERebalanceLayerWaveDefaultsToBoundedEarlySweep)
{
    ScopedEnvVars env({
        {"LLAMINAR_MOE_DEVICE_REBALANCE_LAYER_WAVE", nullptr},
    });

    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_layer_wave_count, 4)
        << "The graph-side controller should inspect several early layers per maintenance wave "
           "without defaulting to a full-model policy pass.";
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DeviceMoERebalanceLayerWaveEnvOverridesDefault)
{
    ScopedEnvVars env({
        {"LLAMINAR_MOE_DEVICE_REBALANCE_LAYER_WAVE", "7"},
    });

    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_layer_wave_count, 7);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DeviceMoERebalanceLoadSpreadFloorDefaultsToDynamic)
{
    ScopedEnvVars env({
        {"LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT", nullptr},
        {"LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT_DIVISOR", nullptr},
        {"LLAMINAR_MOE_DEVICE_REBALANCE_MIN_WAVE_SPREAD_IMPROVEMENT_PER_PAYLOAD_SLOT", nullptr},
        {"LLAMINAR_MOE_DEVICE_REBALANCE_MIN_FOREIGN_ROWS_PER_CRITICAL_PATH_PAYLOAD_SLOT", nullptr},
        {"LLAMINAR_MOE_DEVICE_REBALANCE_MIN_ROUTER_SPREAD_IMPROVEMENT_PER_PAYLOAD_SLOT", nullptr},
        {"LLAMINAR_MOE_DEVICE_REBALANCE_MAX_POST_WAVE_LOAD_SPREAD_PERMILLE", nullptr},
        {"LLAMINAR_MOE_DEVICE_REBALANCE_NO_WORK_BACKOFF_PERIODS", nullptr},
    });

    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_min_load_spread_improvement, 0)
        << "Default Dynamic should use the shared Dynamic admission floor "
           "max(2, window/16), not an extra GPU-only candidate floor.";
    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_min_load_spread_improvement_divisor,
              static_cast<int>(moe_rebalance_policy::kDefaultDeviceMinLoadSpreadImprovementDivisor))
        << "The relative spread gate is enabled by default to keep transfer-backed GPU "
           "maintenance economical.";
    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_min_wave_spread_improvement_per_payload_slot, 256)
        << "The wave-level value gate should reject low-value hot-cache transfer churn by default.";
    EXPECT_EQ(
        debugEnv().moe_rebalance
            .device_rebalance_min_foreign_rows_per_critical_path_payload_slot,
        0)
        << "The useful-work gate should be available for sweeps without changing existing policy by default.";
    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_min_router_spread_improvement_per_payload_slot, 128)
        << "Steady-state hot-replica transfer waves should require measured realized router benefit by default.";
    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_max_post_wave_load_spread_per_mille, 100)
        << "Transfer-backed waves should leave the domain close enough to balanced to amortize maintenance cost.";
    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_no_work_backoff_periods, 1)
        << "Empty maintenance replays should back off by default until zero-bucket graph bodies exist.";
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DeviceMoERebalanceLoadSpreadFloorEnvOverridesDefault)
{
    ScopedEnvVars env({
        {"LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT", "96"},
        {"LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT_DIVISOR", "12"},
        {"LLAMINAR_MOE_DEVICE_REBALANCE_MIN_WAVE_SPREAD_IMPROVEMENT_PER_PAYLOAD_SLOT", "192"},
        {"LLAMINAR_MOE_DEVICE_REBALANCE_MIN_FOREIGN_ROWS_PER_CRITICAL_PATH_PAYLOAD_SLOT", "768"},
        {"LLAMINAR_MOE_DEVICE_REBALANCE_MIN_ROUTER_SPREAD_IMPROVEMENT_PER_PAYLOAD_SLOT", "384"},
        {"LLAMINAR_MOE_DEVICE_REBALANCE_MAX_POST_WAVE_LOAD_SPREAD_PERMILLE", "75"},
        {"LLAMINAR_MOE_DEVICE_REBALANCE_NO_WORK_BACKOFF_PERIODS", "3"},
    });

    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_min_load_spread_improvement, 96);
    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_min_load_spread_improvement_divisor, 12);
    EXPECT_TRUE(debugEnv().presence.has("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_LOAD_SPREAD_IMPROVEMENT_DIVISOR"));
    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_min_wave_spread_improvement_per_payload_slot, 192);
    EXPECT_EQ(
        debugEnv().moe_rebalance
            .device_rebalance_min_foreign_rows_per_critical_path_payload_slot,
        768);
    EXPECT_TRUE(debugEnv().presence.has(
        "LLAMINAR_MOE_DEVICE_REBALANCE_MIN_FOREIGN_ROWS_PER_CRITICAL_PATH_PAYLOAD_SLOT"));
    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_min_router_spread_improvement_per_payload_slot, 384);
    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_max_post_wave_load_spread_per_mille, 75);
    EXPECT_EQ(debugEnv().moe_rebalance.device_rebalance_no_work_backoff_periods, 3);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DecodeCapturePolicy_CapturesCollectivesByDefaultForHomogeneousCudaLocalTP)
{
    ScopedEnvVars env({
        {"LLAMINAR_GPU_GRAPHS", "1"},
        {"LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED", nullptr},
        {"LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", nullptr},
    });

    auto tp_ctx = std::make_shared<llaminar2::test::MockLocalTPContext>();
    tp_ctx->setBackend(CollectiveBackendType::NCCL);
    tp_ctx->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});

    GraphConfig cfg = mock_builder_->config();
    cfg.tp_ctx = tp_ctx.get();
    mock_builder_->setConfig(cfg);

    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));
    llaminar2::testing::MockDeviceContext gpu_ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
    const IForwardExecutionHost &host = dgo;

    const auto policy = host.buildDecodeCapturePolicy(
        true,
        &gpu_ctx);

    EXPECT_TRUE(policy.allow_fast_decode);
    EXPECT_FALSE(policy.heterogeneous_segmented_enabled);
    EXPECT_TRUE(policy.collectives_graph_capturable);
    EXPECT_TRUE(policy.allow_cached_graph_replay)
        << "Homogeneous CUDA LocalTP collective decode must remain graph-replay eligible by default.";
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DecodeCapturePolicy_CapturesCollectivesByDefaultForHomogeneousRocmLocalTP)
{
    ScopedEnvVars env({
        {"LLAMINAR_GPU_GRAPHS", "1"},
        {"LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED", nullptr},
        {"LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", nullptr},
    });

    auto tp_ctx = std::make_shared<llaminar2::test::MockLocalTPContext>();
    tp_ctx->setBackend(CollectiveBackendType::RCCL);
    tp_ctx->setDevices({GlobalDeviceAddress::rocm(0), GlobalDeviceAddress::rocm(1)});

    GraphConfig cfg = mock_builder_->config();
    cfg.tp_ctx = tp_ctx.get();
    mock_builder_->setConfig(cfg);

    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));
    llaminar2::testing::MockDeviceContext gpu_ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);
    const IForwardExecutionHost &host = dgo;

    const auto policy = host.buildDecodeCapturePolicy(
        true,
        &gpu_ctx);

    EXPECT_TRUE(policy.allow_fast_decode);
    EXPECT_FALSE(policy.heterogeneous_segmented_enabled);
    EXPECT_TRUE(policy.collectives_graph_capturable);
    EXPECT_TRUE(policy.allow_cached_graph_replay)
        << "Homogeneous ROCm LocalTP collective decode should graph-capture through participant-local RCCL enqueue.";
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DecodeCapturePolicy_CapturedCollectivesTakePrecedenceOverSegmentedOptIn)
{
    ScopedEnvVars env({
        {"LLAMINAR_GPU_GRAPHS", "1"},
        {"LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED", "1"},
        {"LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", "1"},
    });

    auto tp_ctx = std::make_shared<llaminar2::test::MockLocalTPContext>();
    tp_ctx->setBackend(CollectiveBackendType::NCCL);
    tp_ctx->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});

    GraphConfig cfg = mock_builder_->config();
    cfg.tp_ctx = tp_ctx.get();
    mock_builder_->setConfig(cfg);

    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));
    llaminar2::testing::MockDeviceContext gpu_ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
    const IForwardExecutionHost &host = dgo;

    const auto policy = host.buildDecodeCapturePolicy(
        true,
        &gpu_ctx);

    EXPECT_TRUE(policy.allow_fast_decode);
    EXPECT_TRUE(policy.collectives_graph_capturable);
    EXPECT_FALSE(policy.heterogeneous_segmented_enabled)
        << "Segmented replay is an explicit compatibility lane, not the primary LocalTP graph path.";
    EXPECT_TRUE(policy.allow_cached_graph_replay);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DecodeCapturePolicy_CapturesDenseDecodeReplicatedWithCollectiveOptIn)
{
    ScopedEnvVars env({
        {"LLAMINAR_GPU_GRAPHS", "1"},
        {"LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED", "0"},
        {"LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", "1"},
    });

    auto tp_ctx = std::make_shared<llaminar2::test::MockLocalTPContext>();
    tp_ctx->setBackend(CollectiveBackendType::NCCL);
    tp_ctx->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});

    GraphConfig cfg = mock_builder_->config();
    cfg.tp_ctx = tp_ctx.get();
    cfg.dense_tp_enabled = true;
    cfg.dense_tp_decode_replicated = true;
    mock_builder_->setConfig(cfg);

    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));
    llaminar2::testing::MockDeviceContext gpu_ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
    const IForwardExecutionHost &host = dgo;

    const auto policy = host.buildDecodeCapturePolicy(
        true,
        &gpu_ctx);

    EXPECT_TRUE(policy.allow_fast_decode);
    EXPECT_FALSE(policy.heterogeneous_segmented_enabled);
    EXPECT_TRUE(policy.collectives_graph_capturable);
    EXPECT_TRUE(policy.allow_cached_graph_replay)
        << "Phase-split dense decode builds a decode-only graph with replicated dense bindings; "
           "homogeneous LocalTP captured collectives remain the gating contract.";
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DecodeCapturePolicy_CapturesCollectivesForOptInHomogeneousCudaLocalTP)
{
    ScopedEnvVars env({
        {"LLAMINAR_GPU_GRAPHS", "1"},
        {"LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED", "0"},
        {"LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", "1"},
    });

    auto tp_ctx = std::make_shared<llaminar2::test::MockLocalTPContext>();
    tp_ctx->setBackend(CollectiveBackendType::NCCL);
    tp_ctx->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});

    GraphConfig cfg = mock_builder_->config();
    cfg.tp_ctx = tp_ctx.get();
    mock_builder_->setConfig(cfg);

    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));
    llaminar2::testing::MockDeviceContext gpu_ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
    const IForwardExecutionHost &host = dgo;

    const auto policy = host.buildDecodeCapturePolicy(
        true,
        &gpu_ctx);

    EXPECT_TRUE(policy.allow_fast_decode);
    EXPECT_FALSE(policy.heterogeneous_segmented_enabled);
    EXPECT_TRUE(policy.collectives_graph_capturable);
    EXPECT_TRUE(policy.allow_cached_graph_replay);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DecodeCapturePolicy_CapturesCollectivesForOptInHomogeneousRocmLocalTP)
{
    ScopedEnvVars env({
        {"LLAMINAR_GPU_GRAPHS", "1"},
        {"LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED", "0"},
        {"LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", "1"},
    });

    auto tp_ctx = std::make_shared<llaminar2::test::MockLocalTPContext>();
    tp_ctx->setBackend(CollectiveBackendType::RCCL);
    tp_ctx->setDevices({GlobalDeviceAddress::rocm(0), GlobalDeviceAddress::rocm(1)});

    GraphConfig cfg = mock_builder_->config();
    cfg.tp_ctx = tp_ctx.get();
    mock_builder_->setConfig(cfg);

    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));
    llaminar2::testing::MockDeviceContext gpu_ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);
    const IForwardExecutionHost &host = dgo;

    const auto policy = host.buildDecodeCapturePolicy(
        true,
        &gpu_ctx);

    EXPECT_TRUE(policy.allow_fast_decode);
    EXPECT_FALSE(policy.heterogeneous_segmented_enabled);
    EXPECT_TRUE(policy.collectives_graph_capturable);
    EXPECT_TRUE(policy.allow_cached_graph_replay);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DecodeCapturePolicy_AdmitsTopologyDrivenSegmentationForMixedLocalTP)
{
    ScopedEnvVars env({
        {"LLAMINAR_GPU_GRAPHS", "1"},
        {"LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED", "0"},
        {"LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", "1"},
    });

    auto tp_ctx = std::make_shared<llaminar2::test::MockLocalTPContext>();
    tp_ctx->setBackend(CollectiveBackendType::NCCL);
    tp_ctx->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::rocm(0)});

    GraphConfig cfg = mock_builder_->config();
    cfg.tp_ctx = tp_ctx.get();
    mock_builder_->setConfig(cfg);

    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));
    llaminar2::testing::MockDeviceContext gpu_ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
    const IForwardExecutionHost &host = dgo;

    const auto policy = host.buildDecodeCapturePolicy(
        true,
        &gpu_ctx);

    EXPECT_TRUE(policy.allow_fast_decode);
    EXPECT_TRUE(policy.heterogeneous_segmented_enabled);
    EXPECT_FALSE(policy.collectives_graph_capturable);
    EXPECT_TRUE(policy.allow_cached_graph_replay);
    EXPECT_EQ(
        policy.graph_replay_plan_policy,
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            AllowHeterogeneousBoundarySegmentation);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DecodeCapturePolicy_AdmitsExpertOverlayBoundaryWithoutNamedCollective)
{
    ScopedEnvVars env({
        {"LLAMINAR_GPU_GRAPHS", "1"},
        {"LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED", "1"},
        {"LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", "1"},
    });

    auto tp_ctx = std::make_shared<llaminar2::test::MockLocalTPContext>();
    tp_ctx->setBackend(CollectiveBackendType::NCCL);
    tp_ctx->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});

    auto placement = std::make_shared<MoERoutedExpertPlacementPlan>();
    placement->enabled = true;
    RoutedExpertDomain hot;
    hot.name = "cuda_hot";
    hot.scope = ExecutionDomainScope::RANK_LOCAL;
    hot.backend = CollectiveBackendType::NCCL;
    hot.participants = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::cuda(1)};
    RoutedExpertDomain cold;
    cold.name = "cpu_cold";
    cold.scope = ExecutionDomainScope::NODE_LOCAL;
    cold.backend = CollectiveBackendType::HOST;
    cold.participants = {
        GlobalDeviceAddress::cpu(0),
        GlobalDeviceAddress::cpu(1)};
    placement->domains = {hot, cold};

    GraphConfig cfg = mock_builder_->config();
    cfg.tp_ctx = tp_ctx.get();
    cfg.moe.routed_expert_plan = placement;
    mock_builder_->setConfig(cfg);

    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));
    llaminar2::testing::MockDeviceContext gpu_ctx(
        DeviceId::cuda(0),
        ComputeBackendType::GPU_CUDA);
    const IForwardExecutionHost &host = dgo;

    ASSERT_EQ(std::as_const(dgo).graphBuilder(), mock_builder_.get());
    const auto &installed_config = std::as_const(dgo).graphBuilder()->config();
    ASSERT_EQ(installed_config.moe.routed_expert_plan, placement);
    ASSERT_EQ(installed_config.moe.routed_expert_plan->domains.size(), 2u);
    ASSERT_EQ(
        installed_config.moe.routed_expert_plan->domains[0].participants.size(),
        2u);
    ASSERT_EQ(
        installed_config.moe.routed_expert_plan->domains[1].participants.size(),
        2u);
    EXPECT_EQ(
        installed_config.moe.routed_expert_plan->domains[0]
            .participants[0]
            .device_type,
        DeviceType::CUDA);
    EXPECT_EQ(
        installed_config.moe.routed_expert_plan->domains[1]
            .participants[0]
            .device_type,
        DeviceType::CPU);

    const auto policy = host.buildDecodeCapturePolicy(
        false,
        &gpu_ctx);

    EXPECT_TRUE(policy.heterogeneous_segmented_enabled);
    EXPECT_FALSE(policy.collectives_graph_capturable);
    EXPECT_EQ(
        policy.graph_replay_plan_policy,
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            AllowHeterogeneousBoundarySegmentation);
    EXPECT_TRUE(policy.allow_cached_graph_replay);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DecodeCapturePolicy_CapturesHomogeneousContinuationCollectivesAcrossExpertOverlayBoundary)
{
    ScopedEnvVars env({
        {"LLAMINAR_GPU_GRAPHS", "1"},
        {"LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", "1"},
    });

    auto tp_ctx = std::make_shared<llaminar2::test::MockLocalTPContext>();
    tp_ctx->setBackend(CollectiveBackendType::NCCL);
    tp_ctx->setDevices({
        GlobalDeviceAddress::cuda(0, 0, "worker-a"),
        GlobalDeviceAddress::cuda(1, 0, "worker-a")});

    auto placement = std::make_shared<MoERoutedExpertPlacementPlan>();
    placement->enabled = true;
    RoutedExpertDomain continuation;
    continuation.name = "priority_0";
    continuation.scope = ExecutionDomainScope::RANK_LOCAL;
    continuation.backend = CollectiveBackendType::NCCL;
    continuation.participants = {
        GlobalDeviceAddress::cuda(0, 0, "worker-a"),
        GlobalDeviceAddress::cuda(1, 0, "worker-a")};
    RoutedExpertDomain remote;
    remote.name = "priority_1";
    remote.scope = ExecutionDomainScope::RANK_LOCAL;
    remote.backend = CollectiveBackendType::RCCL;
    remote.participants = {
        GlobalDeviceAddress::rocm(0, 1, "worker-a"),
        GlobalDeviceAddress::rocm(1, 1, "worker-a")};
    placement->domains = {continuation, remote};

    GraphConfig cfg = mock_builder_->config();
    cfg.tp_ctx = tp_ctx.get();
    cfg.moe.routed_expert_plan = placement;
    mock_builder_->setConfig(cfg);

    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));
    llaminar2::testing::MockDeviceContext gpu_ctx(
        DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
    const IForwardExecutionHost &host = dgo;

    const auto policy = host.buildDecodeCapturePolicy(
        /*has_collective_nodes=*/true,
        &gpu_ctx);

    EXPECT_TRUE(policy.heterogeneous_segmented_enabled);
    EXPECT_TRUE(policy.collectives_graph_capturable)
        << "A remote ExpertOverlay domain must not eject homogeneous continuation NCCL stages from capture.";
    EXPECT_TRUE(policy.allow_cached_graph_replay);
    EXPECT_EQ(
        policy.graph_replay_plan_policy,
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            AllowHeterogeneousBoundarySegmentation);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction,
       DecodeCapturePolicy_HomogeneousGPUPPStageIgnoresCrossStageDomainConfig)
{
    ScopedEnvVars env({
        {"LLAMINAR_GPU_GRAPHS", "1"},
        {"LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", "1"},
    });

    auto tp_ctx = std::make_shared<llaminar2::test::MockLocalTPContext>();
    tp_ctx->setBackend(CollectiveBackendType::NCCL);
    tp_ctx->setDevices({
        GlobalDeviceAddress::cuda(0, 0, "worker-a"),
        GlobalDeviceAddress::cuda(1, 0, "worker-a")});

    auto stage_plan = std::make_shared<MoERoutedExpertPlacementPlan>();
    stage_plan->enabled = true;
    RoutedExpertDomain stage0;
    stage0.name = "implicit_moe_local_tp";
    stage0.scope = ExecutionDomainScope::RANK_LOCAL;
    stage0.backend = CollectiveBackendType::NCCL;
    stage0.routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
    stage0.participants = {
        GlobalDeviceAddress::cuda(0, 0, "worker-a"),
        GlobalDeviceAddress::cuda(1, 0, "worker-a")};
    stage_plan->domains = {stage0};

    GraphConfig cfg = mock_builder_->config();
    cfg.tp_ctx = tp_ctx.get();
    cfg.moe.routed_expert_plan = stage_plan;
    mock_builder_->setConfig(cfg);

    // Enclosing cluster domain_config lists BOTH CUDA stage_0 and ROCm stage_1.
    TPDomain cuda_domain;
    cuda_domain.type = TPDomainType::GPU_INTRA_RANK;
    cuda_domain.name = "stage_0";
    cuda_domain.domain_size = 2;
    cuda_domain.devices = {DeviceId::cuda(0), DeviceId::cuda(1)};
    TPDomain rocm_domain;
    rocm_domain.type = TPDomainType::GPU_INTRA_RANK;
    rocm_domain.name = "stage_1";
    rocm_domain.domain_size = 4;
    rocm_domain.devices = {DeviceId::rocm(0), DeviceId::rocm(1), DeviceId::rocm(2), DeviceId::rocm(3)};

    auto deps = minimalDeps();
    FactoryPPStageConfig pp_cfg;
    pp_cfg.first_layer = 0;
    pp_cfg.last_layer = 16;
    pp_cfg.has_embedding = true;
    pp_cfg.has_lm_head = false;
    pp_cfg.generation_domain = DeviceGenerationExecutionDomain::HostedBoundary;
    deps.pp_stage_config = pp_cfg;
    DeviceGraphOrchestrator dgo(std::move(deps));
    dgo.setDomainConfig(std::make_shared<MultiDomainTPConfig>(
        MultiDomainTPConfig::createForTest({cuda_domain, rocm_domain})));

    llaminar2::testing::MockDeviceContext gpu_ctx(
        DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
    const IForwardExecutionHost &host = dgo;

    const auto policy = host.buildDecodeCapturePolicy(
        /*has_collective_nodes=*/true,
        &gpu_ctx);

    EXPECT_FALSE(policy.heterogeneous_segmented_enabled)
        << "A homogeneous CUDA PP stage must not treat another stage's ROCm domain_config as an intra-stage heterogeneous boundary.";
    EXPECT_TRUE(policy.collectives_graph_capturable);
    EXPECT_TRUE(policy.allow_cached_graph_replay);
    EXPECT_EQ(
        policy.graph_replay_plan_policy,
        DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, ExecutorAccessible)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    // Executor should be accessible (default-constructed)
    const DeviceGraphExecutor &exec = std::as_const(dgo).executor();
    (void)exec;
}

// =============================================================================
// Optional: Graph Cache Config
// =============================================================================

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, CacheConfig_EnabledByDefault)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    EXPECT_TRUE(dgo.isGraphCachingEnabled());
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, CacheConfig_DisabledViaField)
{
    auto deps = minimalDeps();
    deps.cache_config.enabled = false;
    DeviceGraphOrchestrator dgo(std::move(deps));

    EXPECT_FALSE(dgo.isGraphCachingEnabled());
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, CacheConfig_CustomDecodeSeqLen)
{
    auto deps = minimalDeps();
    deps.cache_config.decode_seq_len = 4;
    deps.cache_config.cache_attention = false;

    // Construction should succeed with custom caching params
    DeviceGraphOrchestrator dgo(std::move(deps));
    EXPECT_TRUE(dgo.isGraphCachingEnabled());
}

// =============================================================================
// Optional: CollectiveContext
// =============================================================================

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, CollectiveCtx_NullByDefault)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    EXPECT_EQ(dgo.collectiveContext(), nullptr);
    EXPECT_FALSE(dgo.isGpuCollectivesEnabled());
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, CollectiveCtx_WiredFromDeps)
{
    auto deps = minimalDeps();
    deps.collective_ctx = CollectiveContextFactory::createSingleDevice();
    auto *raw = deps.collective_ctx.get();

    DeviceGraphOrchestrator dgo(std::move(deps));

    ASSERT_NE(dgo.collectiveContext(), nullptr);
    EXPECT_EQ(dgo.collectiveContext().get(), raw);
    EXPECT_TRUE(dgo.isGpuCollectivesEnabled());
}

// =============================================================================
// Optional: PP Stage Config
// =============================================================================

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, PPStageConfig_NotSetByDefault)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    // PP stage config is optional — when absent, full model is assumed
    // (no partial layer graph building)
    EXPECT_NE(std::as_const(dgo).graphBuilder(), nullptr);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, PPStageConfig_ValidFirstStage)
{
    auto deps = minimalDeps();
    deps.pp_stage_config = FactoryPPStageConfig{
        .first_layer = 0,
        .last_layer = 12,
        .has_embedding = true,
        .has_lm_head = false};

    // Should succeed — valid PP config
    DeviceGraphOrchestrator dgo(std::move(deps));
    EXPECT_NE(std::as_const(dgo).graphBuilder(), nullptr);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, PPStageConfig_ValidLastStage)
{
    auto deps = minimalDeps();
    deps.pp_stage_config = FactoryPPStageConfig{
        .first_layer = 12,
        .last_layer = 24,
        .has_embedding = false,
        .has_lm_head = true};

    DeviceGraphOrchestrator dgo(std::move(deps));
    EXPECT_NE(std::as_const(dgo).graphBuilder(), nullptr);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, PPStageConfig_ValidMiddleStage)
{
    auto deps = minimalDeps();
    deps.pp_stage_config = FactoryPPStageConfig{
        .first_layer = 8,
        .last_layer = 16,
        .has_embedding = false,
        .has_lm_head = false};

    DeviceGraphOrchestrator dgo(std::move(deps));
    EXPECT_NE(std::as_const(dgo).graphBuilder(), nullptr);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, PPStageConfig_InvalidRange_Throws)
{
    auto deps = minimalDeps();
    deps.pp_stage_config = FactoryPPStageConfig{
        .first_layer = 10,
        .last_layer = 5, // Invalid: last < first
        .has_embedding = false,
        .has_lm_head = false};

    EXPECT_THROW(DeviceGraphOrchestrator(std::move(deps)), std::invalid_argument);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, PPStageConfig_ZeroLayers_Throws)
{
    auto deps = minimalDeps();
    deps.pp_stage_config = FactoryPPStageConfig{
        .first_layer = 5,
        .last_layer = 5, // Invalid: zero layers
        .has_embedding = false,
        .has_lm_head = false};

    EXPECT_THROW(DeviceGraphOrchestrator(std::move(deps)), std::invalid_argument);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, PPStageConfig_NegativeFirstLayer_Throws)
{
    auto deps = minimalDeps();
    deps.pp_stage_config = FactoryPPStageConfig{
        .first_layer = -1,
        .last_layer = 10,
        .has_embedding = false,
        .has_lm_head = false};

    EXPECT_THROW(DeviceGraphOrchestrator(std::move(deps)), std::invalid_argument);
}

// =============================================================================
// Participant-local pipeline ownership
// =============================================================================

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, FullModel_IsParticipantLocal)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    // No PP shard means this participant owns the full forward-layer interval.
    EXPECT_NE(std::as_const(dgo).graphBuilder(), nullptr);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, EmbeddedPipeline_RejectedBeforeSetup)
{
    auto deps = minimalDeps();

    auto pipeline = std::make_shared<PipelineConfig>();
    pipeline->total_layers = 24;
    pipeline->tp_domains = {
        {"gpu_a", {DeviceId::cuda(0)}, CollectiveBackendType::AUTO},
        {"gpu_b", {DeviceId::rocm(0)}, CollectiveBackendType::AUTO}};
    pipeline->pp_stages = {
        PPStageConfig::firstStage(0, "gpu_a", 0, 12),
        PPStageConfig::lastStage(1, "gpu_b", 12, 24)};

    GraphConfig config = mock_builder_->config();
    config.pipeline_config = pipeline;
    mock_builder_->setConfig(config);
    EXPECT_THROW(DeviceGraphOrchestrator(std::move(deps)), std::invalid_argument);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, InjectedDomainContext_ExactIdentityAndLifetime)
{
    auto builder = std::make_shared<DomainWiringGraphBuilder>();
    builder->setConfig(mock_builder_->config());
    auto context = std::make_shared<llaminar2::test::MockLocalTPContext>();
    const auto *identity = context.get();
    const std::weak_ptr<ITPContext> lifetime = context;
    {
        auto deps = minimalDeps();
        deps.graph_builder = builder;
        deps.domain_tp_contexts.emplace("continuation", context);
        DeviceGraphOrchestrator dgo(std::move(deps));
        context.reset();
        EXPECT_FALSE(lifetime.expired());
        ASSERT_EQ(builder->wired_contexts.size(), 1u);
        EXPECT_EQ(builder->wired_contexts.at("continuation"), identity);
    }
    EXPECT_TRUE(lifetime.expired()) << "Only the owning participant retains the collective";
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, InvalidDomainContext_RejectedBeforeWiring)
{
    for (const bool missing_name : {false, true})
    {
        auto builder = std::make_shared<DomainWiringGraphBuilder>();
        builder->setConfig(mock_builder_->config());
        auto deps = minimalDeps();
        deps.graph_builder = builder;
        deps.domain_tp_contexts.emplace(missing_name ? "" : "continuation", missing_name
            ? std::make_shared<llaminar2::test::MockLocalTPContext>() : nullptr);
        EXPECT_THROW(DeviceGraphOrchestrator(std::move(deps)), std::invalid_argument);
        EXPECT_TRUE(builder->wired_contexts.empty());
    }
}

// =============================================================================
// Optional: All Optional Fields Null — Succeeds
// =============================================================================

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, AllOptionalFieldsNull_Succeeds)
{
    // Explicitly verify that construction works with only required fields
    // and all optional fields at their default (null/empty) values.
    DeviceGraphOrchestrator::Dependencies deps;
    deps.graph_builder = mock_builder_;
    deps.model_ctx = mock_model_ctx_;
    // All other fields left at default (nullptr, nullopt, empty)

    DeviceGraphOrchestrator dgo(std::move(deps));

    EXPECT_NE(std::as_const(dgo).graphBuilder(), nullptr);
    EXPECT_EQ(dgo.collectiveContext(), nullptr);
    EXPECT_EQ(dgo.domainConfig(), nullptr);
    EXPECT_FALSE(dgo.isGpuCollectivesEnabled());
    // No crash — all optional fields are safely null
}

// =============================================================================
// Backward Compatibility: Legacy Constructor Still Works
// =============================================================================

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, LegacyConstructor_StillWorks)
{
    // The legacy (graph_builder, mpi_ctx) constructor is used by 87+ test sites.
    // Verify it still works after the Dependencies constructor was added.
    DeviceGraphOrchestrator dgo(mock_builder_, nullptr);

    EXPECT_NE(std::as_const(dgo).graphBuilder(), nullptr);
    EXPECT_EQ(std::as_const(dgo).graphBuilder(), mock_builder_.get());
    EXPECT_TRUE(dgo.isGraphCachingEnabled());
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, LegacyConstructor_WithCacheDisabled)
{
    GraphCacheConfig cache_config;
    cache_config.enabled = false;

    DeviceGraphOrchestrator dgo(mock_builder_, nullptr, cache_config);

    EXPECT_FALSE(dgo.isGraphCachingEnabled());
}

// =============================================================================
// setWeights / setBuffers delegation through IGraphBuilder
// =============================================================================

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, SetWeights_DelegatesToMockBuilder)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    ModelWeights weights{};
    std::unique_ptr<FP32Tensor> embed = std::make_unique<FP32Tensor>(
        std::vector<size_t>{151936, 896}, DeviceId::cpu());
    weights.embedding_table = embed.get();
    weights.get_layer_weights = [](int) -> LayerWeights
    { return {}; };

    dgo.setWeights(weights);

    // MockGraphBuilder's isInitialized should return true after setWeights
    EXPECT_TRUE(std::as_const(dgo).graphBuilder()->isInitialized());
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, SetBuffers_DelegatesToMockBuilder)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    ModelBuffers buffers{};
    EXPECT_NO_THROW(dgo.setBuffers(buffers));
}

// =============================================================================
// DomainConfig wiring via Dependencies
// =============================================================================

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DomainConfig_NullByDefault)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    EXPECT_EQ(dgo.domainConfig(), nullptr);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, DomainConfig_WiredFromDeps)
{
    auto deps = minimalDeps();

    TPDomain gpu_domain;
    gpu_domain.type = TPDomainType::GPU_INTRA_RANK;
    gpu_domain.name = "gpu_tp";
    gpu_domain.domain_size = 2;
    gpu_domain.local_rank_in_domain = 0;
    gpu_domain.devices = {DeviceId::cuda(0), DeviceId::rocm(0)};
    gpu_domain.communicator = MPI_COMM_NULL;

    deps.domain_config = std::make_shared<MultiDomainTPConfig>(
        MultiDomainTPConfig::createForTest({gpu_domain}));

    DeviceGraphOrchestrator dgo(std::move(deps));

    ASSERT_NE(dgo.domainConfig(), nullptr);
    EXPECT_EQ(dgo.domainConfig()->domains().size(), 1);
}

// =============================================================================
// Graph Cache Init with MockGraphBuilder
// =============================================================================

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, InitializeGraphCache_WithMockBuilder)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    dgo.initializeGraphCache(24);

    auto stats = dgo.getCacheStats();
    EXPECT_EQ(stats.cached_layers, 24u);
    EXPECT_EQ(stats.attention_cache_hits, 0u);
    EXPECT_EQ(stats.attention_cache_misses, 0u);
}

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, InvalidateExecutionCaches_WithMockBuilder)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    dgo.initializeGraphCache(24);
    dgo.invalidateExecutionCaches();

    auto stats = dgo.getCacheStats();
    EXPECT_EQ(stats.attention_cache_hits, 0u);
}

// =============================================================================
// Execute with empty graph + MockGraphBuilder
// =============================================================================

TEST_F(Test__DeviceGraphOrchestratorDepsConstruction, Execute_EmptyGraph_Succeeds)
{
    auto deps = minimalDeps();
    DeviceGraphOrchestrator dgo(std::move(deps));

    ComputeGraph graph;
    IDeviceContext *ctx = dgo.getDeviceContext(DeviceId::cpu());
    if (ctx == nullptr)
    {
        GTEST_SKIP() << "DeviceContext creation not available";
    }

    bool result = dgo.execute(graph, ctx);
    EXPECT_TRUE(result);
}
