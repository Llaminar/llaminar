/**
 * @file Test__CUDADeepSeekV4DSparkPreparedSidecar.cpp
 * @brief Prepare original CUDA target and draft weights through one admitted native source.
 *
 * The target uses the ordinary runner factory. This fixture intentionally stops
 * before graph execution: it proves serial load retirement, exact source-native
 * draft storage, no borrowed vocabulary allocation and physical teardown.
 */
#include "backends/BackendManager.h"
#include "backends/HardwareInventory.h"
#include "backends/NativeContextPreparation.h"
#include "execution/factory/InferenceRunnerFactory.h"
#include "loaders/gpu_pipeline/LoadOrchestrator.h"
#include "models/deepseek4/DeepSeekV4DSparkPreparedSidecar.h"
#include "planning/MemoryPlanner.h"
#include "planning/PlanningModelMetadata.h"
#include "tensors/TensorKernels.h"
#include "utils/DebugEnv.h"
#include "utils/MPIContext.h"
#include "utils/Sha256.h"
#include <gtest/gtest.h>
#include <array>
#include <cstdlib>
#include <exception>
#include <filesystem>

namespace llaminar2::test
{
namespace
{
/** @brief Keep native reset ordered after every scoped fixture borrower. */
struct OriginalSourceRetirement
{
    NativeContextPreparation &source;
    bool admitted = false;
    /** @brief Retire the real source even when a test assertion aborts its payload scope. */
    ~OriginalSourceRetirement() noexcept
    {
        try
        {
            if (admitted) EXPECT_EQ(source.retireReleasedContexts(), 1u);
            else source.retireUnadmitted();
        }
        catch (...) { std::terminate(); }
    }
};
} // namespace

TEST(CUDADeepSeekV4DSparkPreparedSidecarLifecycle, OriginalPairClaimsRetiresExactNativeWeights)
{
    using namespace deepseek4;
    const char *root = std::getenv("LLAMINAR_DSPARK_CONTEXT_REPLAY_DIRECTORY");
    ASSERT_TRUE(root && *root);
    const auto target = std::filesystem::path(root) / "target.gguf";
    const auto draft = std::filesystem::path(root) / "draft.gguf";
    EXPECT_EQ(sha256FileHex(target), "f69fb8dd2e50a1766bdc8315825aedc80f4220bb7be3b99705e91f7297ddcc5b");
    EXPECT_EQ(sha256FileHex(draft), "1afca4faf63f3ba3d4362e5b17564fcf568dde820dd0b36a14baeaea97541f10");
    ASSERT_FALSE(::testing::Test::HasFailure());
    const auto device = DeviceId::cuda(0);
    auto &discovery = DeviceManager::instance();
    discovery.initialize(-1, false);
    const int native = discovery.find_device(ComputeBackendType::GPU_CUDA, device.ordinal);
    ASSERT_GE(native, 0);
    const auto &gpu = discovery.devices().at(native);
    ASSERT_TRUE(discovery.hardware());
    const auto cpu = discovery.hardware()->cpuDevice();
    const std::array resources{
        PhysicalMemoryResource{.world_rank = 0, .device = DeviceId::cpu(),
            .total_bytes = cpu.total_memory_bytes, .admission_available_bytes = cpu.free_memory_bytes},
        PhysicalMemoryResource{.world_rank = 0, .device = device,
            .total_bytes = gpu.total_memory_bytes, .admission_available_bytes = gpu.free_memory_bytes,
            .backing = gpu.memory_backing,
            .pool_available_bytes = gpu.memory_backing == PhysicalMemoryBacking::RankHostPool ? gpu.free_memory_bytes : 0u}};
    const auto source = NativeContextPreparation::create(resources, 0, std::array{device});
    OriginalSourceRetirement retirement{*source};
    const auto worker = source->acquire(device);
    source->freezeForPlanning();
    const auto &memory = source->memory();
    auto mpi = MPIContextFactory::self();
    ModelContextConfig load;
    load.mpi_ctx = mpi;
    load.shared_predictor.emplace(draft.string());
    load.predictor_materialization = SharedPredictorMaterialization::Active;
    auto model = ModelContext::create(target.string(), load);
    ASSERT_TRUE(model);
    model->bindNativeContextPreparation(source);
    auto &loader = model->concreteLoader();
    const auto meta = PlanningModelMetadata::fromDSparkTarget(loader);
    const auto quote = DSparkPairedWeightRequirements::declare(loader, device);
    const auto staging = resolveGPUWeightLoadMemoryGeometry(maximumGGUFTensorPayloadBytes(loader.getModel()),
        configuredGPUWeightLoadMemoryPolicy());
    constexpr int context = 256, activations = 20;
    InferenceRunnerConfig config;
    config.max_seq_len = context;
    config.activation_seq_len = activations;
    config.prefix_cache.enabled = false;
    config.moe_rebalance.mode = MoERebalanceRuntimeMode::Off;
    DevicePlanConfig input;
    input.source_tensor_index = meta.tensorIndex();
    input.native_context_preparation = source;
    input.world_rank = 0;
    input.device = device;
    input.adoptDeviceResource(source->originalResource(device));
    input.associated_host_memory = source->originalResource(DeviceId::cpu());
    input.device_compute_units = gpu.compute_units;
    input.runtime_device_policy_available = true;
    input.max_seq_len = context;
    input.activation_seq_len = activations;
    input.kv_precision = activationPrecisionToString(resolveKVCacheStoragePrecision(config.kv_cache_precision, device.is_cpu()));
    input.prefix_cache = config.prefix_cache;
    input.weight_load_staging = {.device_bytes = staging.staging_bytes, .host_bytes = staging.host_staging_bytes};
    input.ordinary_weight_load_geometry = staging;
    const auto ordinaryPlan = MemoryPlanner::plan(meta.memoryProfile(), {input});
    ASSERT_TRUE(ordinaryPlan.fits());
    const PhysicalMemoryAllocatorIdentity deviceOwner{0, device}, hostOwner{0, DeviceId::cpu()};
    const auto paired = quote.extendColdPlan(ordinaryPlan.physicalPlan(), deviceOwner, hostOwner).build();
    source->admitFinal(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(paired));
    retirement.admitted = true;
    model->concreteWeightManager()->installPhysicalMemoryAuthority(memory);
    constexpr auto fresh = PhysicalMemoryMaterializationKind::NewAllocation;
    constexpr auto owner = PhysicalMemoryOwner::AdditionalModelWeights;
    EXPECT_THROW((void)DeepSeekV4DSparkPreparedSidecar::materializeCUDA(model, quote, worker), std::logic_error);
    EXPECT_EQ(memory->claimedBytes(device, owner, fresh), 0u);

    auto original = createInferenceRunner(model, mpi, device, config);
    ASSERT_TRUE(original);
    constexpr auto stagingOwner = PhysicalMemoryOwner::WeightLoadStaging;
    EXPECT_EQ(memory->claimedBytes(device, stagingOwner, fresh), 0u);
    EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(), stagingOwner, fresh), 0u);
    {
        auto sidecar = DeepSeekV4DSparkPreparedSidecar::materializeCUDA(model, quote, worker);
        EXPECT_EQ(&sidecar.manifest(), &quote.manifest());
        EXPECT_EQ(sidecar.device(), device);
        EXPECT_EQ(memory->claimedBytes(device, owner, fresh), quote.retainedBytes());
        EXPECT_EQ(memory->claimedBytes(device, stagingOwner, fresh), 0u);
        EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(), stagingOwner, fresh), 0u);
        const auto &raw = sidecar.global(DSparkGlobalWeight::MainNorm);
        ASSERT_TRUE(raw.tensor);
        EXPECT_TRUE(raw.tensor->gpu_data_ptr());
        EXPECT_TRUE(raw.tensor->is_on_device(device));
        EXPECT_EQ(raw.tensor->native_type(), ggufToTensorType(sidecar.manifest().global(DSparkGlobalWeight::MainNorm).tensor.type));
        EXPECT_TRUE(sidecar.globalGemm(DSparkGlobalWeight::MainProjection).weights_converted());
        EXPECT_THROW((void)sidecar.global(DSparkGlobalWeight::TargetOutput), std::invalid_argument);
        ::testing::Test::RecordProperty("prepared_draft_bytes", std::to_string(quote.retainedBytes()));
    }
    EXPECT_EQ(memory->claimedBytes(device, owner, fresh), 0u);
    original.reset();
    model.reset();
}
} // namespace llaminar2::test
