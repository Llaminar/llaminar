/**
 * @file Test__CUDADeepSeekV4DSparkPreparedSidecar.cpp
 * @brief Prepare original CUDA target and draft weights through one admitted native source.
 *
 * The original runner supplies prepared target weights, arena and chunk owner.
 * Check serial load retirement and source-native draft storage separately from
 * the cold paired target graph's same-store HC tape publication contract.
 */
#include "backends/BackendManager.h"
#include "backends/HardwareInventory.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/NativeContextPreparation.h"
#include "execution/factory/InferenceRunnerFactory.h"
#include "execution/local_execution/graph/DeviceRequestQueryBinding.h"
#include "execution/local_execution/orchestrators/DeviceGraphOrchestrator.h"
#include "models/deepseek4/DeepSeekV4Graph.h"
#include "loaders/gpu_pipeline/LoadOrchestrator.h"
#include "models/deepseek4/DeepSeekV4DSparkPreparedSidecar.h"
#include "planning/MemoryPlanner.h"
#include "planning/PlanningModelMetadata.h"
#include "tensors/TensorKernels.h"
#include "transfer/TransferEngine.h"
#include "utils/DebugEnv.h"
#include "utils/MPIContext.h"
#include "utils/Sha256.h"
#include <gtest/gtest.h>
#include <algorithm>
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
/** @brief Borrow the original arena machine and compare cold peer graph definitions with/without an HC tape. */
void verifyCUDAPrefillHCTapeOwner(DeviceGraphOrchestrator &original, BufferArena &arena,
    const std::shared_ptr<ModelContext> &model, const std::shared_ptr<IMPIContext> &mpi,
    std::shared_ptr<const deepseek4::DeepSeekV4DSparkPreparedSidecar> sidecar, int bucket, void *stream)
{
    const auto device = sidecar->device();
    using B = BufferId;
    auto *cache = original.inferenceState().kv_cache.get();
    ASSERT_TRUE(cache && cache->deviceSequenceCachedTokenCountPtr() && stream);
    auto *const graph = dynamic_cast<DeepSeekV4Graph *>(original.graphBuilder());
    ASSERT_TRUE(graph && graph->arena() && original.frozenWeightSet() && original.preparedWeightStore());
    for (auto role : {B::REQUEST_TOKEN_IDS, B::REQUEST_POSITION_IDS, B::REQUEST_BATCH_GEOMETRY,
            B::PREFILL_CHUNK_TOKEN_IDS, B::PREFILL_CHUNK_POSITION_IDS, B::PREFILL_CHUNK_GEOMETRY})
    {
        ASSERT_TRUE(arena.isRegistered(role)) << bufferIdName(role);
        ASSERT_TRUE(arena.allocateDeviceStorage(role, device)) << bufferIdName(role);
    }
    auto *const tokenIDs = static_cast<std::int32_t *>(arena.getDevicePtr(B::PREFILL_CHUNK_TOKEN_IDS, device));
    auto *const positions = static_cast<std::int32_t *>(arena.getDevicePtr(B::PREFILL_CHUNK_POSITION_IDS, device));
    auto *const count = static_cast<std::int32_t *>(arena.getDevicePtr(B::PREFILL_CHUNK_GEOMETRY, device));
    ASSERT_TRUE(tokenIDs && positions && count);
    const auto request = DeviceRequestQueryBinding::fromArena(arena, device);
    ForwardInput input;
    input.device = device;
    input.batch_size = 1;
    input.seq_len = bucket;
    input.execution_phase = ForwardExecutionPhase::Prefill;
    input.execution_role = ForwardExecutionRole::MainInference;
    input.position_policy = ForwardPositionPolicy::ExplicitRows;
    input.kv_cache = cache;
    input.device_state_publication_stream = stream;
    input.token_ids_device = tokenIDs;
    input.position_ids_device = positions;
    input.sequence_lengths_device = count;
    input.device_prefill_chunk = DevicePrefillChunkGraphBinding{
        .backend = getBackendFor(device), .request_token_ids_device = request.tokens(),
        .request_position_ids_device = request.positions(), .request_total_rows_device = request.lengths(),
        .cached_tokens_device = cache->deviceSequenceCachedTokenCountPtr(), .chunk_token_ids_device = tokenIDs,
        .chunk_position_ids_device = positions, .chunk_real_rows_device = count, .chunk_row_stride_device = count + 1,
        .request_row_capacity = request.rowCapacity(), .bucket_seq_len = bucket,
        .capture_identity = (request.captureIdentity() ^ static_cast<std::uint64_t>(bucket)) | 1u};
    ASSERT_TRUE(devicePrefillChunkOwnsInput(input));
    DeepSeekV4Graph ordinary(graph->config(), mpi), paired(graph->config(), mpi);
    for (auto *definition : {&ordinary, &paired})
    {
        definition->setModelContext(model);
        definition->setWeightBindings(makeModelWeightBindings(*original.frozenWeightSet(), device));
        definition->setPreparedWeightStore(original.preparedWeightStore());
        definition->setArena(&arena);
        auto bindings = definition->buffers();
        arena.forEachRegistered([&](B id) {
            if (auto *root = dynamic_cast<TensorBase *>(arena.getTensor(id))) bindings.layer_buffers.extensions.try_emplace(id, root);
        });
        definition->setBuffers(bindings);
    }
    ASSERT_NO_THROW(paired.sealCUDAPrefillHCTape(sidecar));
    EXPECT_THROW(paired.sealCUDAPrefillHCTape(sidecar), std::invalid_argument);
    EXPECT_THROW(paired.setArena(graph->arena()), std::invalid_argument);
    auto foreign = input;
    foreign.sequence_lengths_device = count + 1;
    foreign.device_prefill_chunk->chunk_real_rows_device = count + 1;
    ForwardOutput unused;
    EXPECT_THROW((void)paired.buildForwardGraph(foreign, unused), std::invalid_argument);
    auto control = ordinary.buildForwardGraph(input, unused);
    auto observed = paired.buildForwardGraph(input, unused);
    ASSERT_EQ(control.getExecutionOrder(), observed.getExecutionOrder());
    ASSERT_EQ(control.terminalNode(), observed.terminalNode());
    std::size_t tapes = 0;
    for (const auto &name : observed.getExecutionOrder())
    {
        const auto *node = observed.getNode(name), *originalNode = control.getNode(name);
        ASSERT_TRUE(node && originalNode && node->stage && originalNode->stage);
        EXPECT_EQ(node->dependencies, originalNode->dependencies);
        const auto contract = node->stage->bufferContract();
        if (std::ranges::any_of(contract.outputs, [](const auto &out) { return out.id == B::DSPARK_CONTEXT_CAPTURE; }))
        {
            ++tapes;
            EXPECT_EQ(node->stage->name(), "deepseek4_resident_post_attention");
            EXPECT_NE(node->stage->graphCaptureVariantSignature(), originalNode->stage->graphCaptureVariantSignature());
        }
    }
    EXPECT_EQ(tapes, sidecar->manifest().targetLayers().size());
}

/** @brief Prepare actual original weights once and exercise the selected independent owner contract. */
void verifyOriginalCUDAOwners(bool tape)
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
    auto plan = quote.extendColdPlan(ordinaryPlan.physicalPlan(), deviceOwner, hostOwner);
    const auto tapeStorage = DeepSeekV4Graph::declareCUDAPrefillHCTape(quote.manifest(), device);
    if (tape) plan.add(source->originalResource(device), PhysicalMemoryOwner::ActivationArena, tapeStorage.descriptor.sizeBytes());
    source->admitFinal(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()));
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
        if (tape)
        {
            auto *runner = dynamic_cast<DeviceGraphOrchestrator *>(original.get());
            auto *targetGraph = runner ? dynamic_cast<DeepSeekV4Graph *>(runner->graphBuilder()) : nullptr;
            ASSERT_TRUE(targetGraph && targetGraph->arena());
            ASSERT_TRUE(runner->getWorkerGPUContext(device));
            auto retainedDraft = std::make_shared<const DeepSeekV4DSparkPreparedSidecar>(std::move(sidecar));
            BufferArena view({.factory = runner->tensorFactory(), .physical_memory_authority = memory});
            targetGraph->arena()->forEachRegistered([&](BufferId id) {
                auto *root = dynamic_cast<TensorBase *>(targetGraph->arena()->getTensor(id));
                if (root && !root->is_view() && root->transferStorageOwner() == root)
                    EXPECT_TRUE(view.registerExternalBuffer(id, root->shared_from_this())) << bufferIdName(id);
            });
            const auto arenaOwner = PhysicalMemoryOwner::ActivationArena;
            const auto before = memory->claimedBytes(device, arenaOwner, fresh);
            const auto &native = worker.worker();
            void *const stream = native->defaultStream();
            std::shared_ptr<TensorBase> root;
            native->submitAndWait([&] {
                root = TransferEngine::instance().admitGPUActivationRoot(tapeStorage.descriptor.shape,
                    TensorType::FP32, worker, stream);
                ASSERT_TRUE(root);
                ASSERT_TRUE(view.registerExternalBuffer(tapeStorage.id, root));
                ASSERT_TRUE(view.allocate());
                EXPECT_EQ(memory->claimedBytes(device, arenaOwner, fresh) - before, tapeStorage.descriptor.sizeBytes());
                ASSERT_NO_FATAL_FAILURE(verifyCUDAPrefillHCTapeOwner(*runner, view, model, mpi, retainedDraft,
                    activations, stream));
            });
        }
    }
    EXPECT_EQ(memory->claimedBytes(device, owner, fresh), 0u);
    original.reset();
    model.reset();
}
} // namespace

/** @test The original source closes serial load staging and draft weight lifetimes. */
TEST(CUDADeepSeekV4DSparkPreparedSidecarLifecycle, OriginalPairClaimsRetiresExactNativeWeights)
{
    verifyOriginalCUDAOwners(false);
}

/** @test Only manifested native FFN terminals publish the PMA-backed tape, with original graph topology. */
TEST(CUDADeepSeekV4DSparkPrefillHCTapeContract, OriginalTicketAndArenaOwnSelectedPackedWrites)
{
    verifyOriginalCUDAOwners(true);
}
} // namespace llaminar2::test
