/**
 * @file Test__CUDADeepSeekV4DSparkPreparedSidecar.cpp
 * @brief Prepare original CUDA target and draft weights through one admitted native source.
 *
 * The original runner supplies prepared target weights, arena and chunk owner.
 * Check serial load retirement and source-native draft storage separately from
 * the cold paired target graph's same-store HC tape publication contract.
 */
#include "models/deepseek4/DeepSeekV4Config.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "models/deepseek4/DeepSeekV4VerifierWorkspace.h"
#include "backends/BackendManager.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAExactTargetRecording.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAGreedyTarget.h"
#include "kernels/deepseek4/DeepSeekV4DSparkStatePublication.h"
#include "backends/IGPUGraphCapture.h"
#include "backends/cuda/CUDAGraphCapture.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/ops/CUDAEmbeddingKernelT.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDADraftIngress.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDABlockAttention.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAQKVWave.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDADraftPost.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDADraftGraph.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4VerifierBankStage.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAMarkovStage.h"
#include "kernels/cuda/gemm/CUDAFloatingPointGemmWorkspaceContract.h"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "kernels/common/EmbeddingWorkspaceContract.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/LMHeadStage.h"
#include "models/deepseek4/DeepSeekV4VerifierBankPublicationStage.h"
#include "execution/local_execution/device/WorkspaceAllocator.h"
#include "kernels/KernelFactory.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "execution/moe/ICUDANativeArrivalCaptureStage.h"
#include "kernels/cuda/gemm/CUDADeviceWorkspace.h"
#include "kernels/cuda/gemm/CUDAQuantisedActivationProducers.h"
#include "kernels/cuda/gemm/CUDADSparkCommittedQ8Projection.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDACommittedContext.h"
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
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <set>
#include <exception>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <cuda_runtime_api.h>

/** @brief Independent original fixed-shape CUDA arithmetic used only as a control. */
extern "C" bool cudaNativeQuantisedPrefill_fp32_withPolicy(const std::int8_t *, const std::uint8_t *,
    llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes, float *, const float *, const std::int32_t *,
    int, int, int, float, float, const float *, const float *, std::uint8_t, std::uint8_t, int, void *, CUDAPrefillContext *);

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
/** @brief Native replay and independent exact-row control for the two production publication nodes. */
void replayCUDACommittedContext(ComputeGraph &observed, const std::string &predecessor, ForwardInput input,
    BufferArena &arena, const deepseek4::DeepSeekV4DSparkPreparedSidecar &draft, IWorkerGPUContext &worker,
    const std::shared_ptr<PhysicalMemoryAuthority> &memory, const SerialWorkspaceFamilyPlan &plan)
{
    using namespace deepseek4;
    using B = BufferId;
    const auto &m = draft.manifest();
    const auto device = draft.device();
    auto *backend = getBackendFor(device);
    const auto stream = static_cast<cudaStream_t>(input.device_state_publication_stream);
    auto context = IDeviceContext::create(device, 1);
    ASSERT_TRUE(backend && stream && context);
    const auto tensor = [&](B id) -> TensorBase & { return dynamic_cast<TensorBase &>(*arena.getTensor(id)); };
    const auto upload = [&](B id, const void *p, std::size_t bytes) {
        ASSERT_LE(bytes, tensor(id).size_bytes());
        ASSERT_TRUE(backend->hostToDeviceOnStream(tensor(id).gpu_data_ptr(), p, bytes, device.ordinal, stream));
        arena.markWritten(id, device, stream);
    };
    constexpr const char *contextName = "dspark_cuda_counted_committed_context";
    const auto terminal = observed.terminalNode();
    auto *suffix = observed.getNode(contextName), *frontier = observed.getNode(terminal);
    ASSERT_TRUE(suffix && frontier && suffix != frontier);
    EXPECT_EQ(suffix->dependencies, (std::vector<std::string>{predecessor}));
    EXPECT_EQ(frontier->dependencies, (std::vector<std::string>{contextName}));
    EXPECT_EQ(frontier->stage->type(), ComputeStageType::DEEPSEEK_V4_SEQUENCE_FRONTIER);
    const auto *sites = dynamic_cast<const ICUDANativeArrivalCaptureStage *>(suffix->stage.get());
    ASSERT_TRUE(sites);
    const auto nSites = sites->cudaLiveArrivalSites();
    ASSERT_GT(nSites, 0u);

    constexpr auto fresh = PhysicalMemoryMaterializationKind::NewAllocation;
    constexpr auto execution = PhysicalMemoryOwner::ExecutionWorkspace;
    const auto before = memory->claimedBytes(device, execution, fresh);
    auto workspace = std::make_unique<DeviceWorkspaceManager>(device, plan.totalPhysicalBytes(), memory);
    ASSERT_TRUE(workspace->allocateSerialFamily(plan));
    ASSERT_EQ(memory->claimedBytes(device, execution, fresh) - before, plan.totalPhysicalBytes());
    dynamic_cast<IWorkspaceConsumer &>(*suffix->stage).bindWorkspace(workspace.get());
    ComputeGraph fragment;
    fragment.addNode(contextName, std::move(suffix->stage), device);
    fragment.addNode(terminal, std::move(frontier->stage), device);
    fragment.addDependency(terminal, contextName);
    fragment.setTerminalNode(terminal);

    const auto root = std::filesystem::path(std::getenv("LLAMINAR_DSPARK_CONTEXT_REPLAY_DIRECTORY"));
    ASSERT_EQ(sha256FileHex(root / "context.json"), "39002dc4a011d855655af2efaaf5ae18516acda4ba85a2a7ffae75fb5aa973c2");
    const auto trace = nlohmann::json::parse(std::ifstream(root / "context.json"));
    const auto tape = trace.at("features").get<std::vector<std::vector<float>>>();
    const auto layout = m.contextLayout();
    ASSERT_EQ(trace.at("endpoints"), nlohmann::json({4,19,20}));
    ASSERT_EQ(trace.at("window"), layout.window());
    ASSERT_EQ(tape.size(), 20u);
    std::vector<std::uint8_t> initial(layout.ringBytes(), 0x5a), seen(initial.size()), want(initial.size());
    std::vector<float> captureRows(static_cast<std::size_t>(layout.window()) * m.captureWidth(), -777.f);
    std::vector<std::int32_t> positions(input.seq_len, -1);
    std::array<std::int32_t, 2> geometry{0, input.seq_len};
    auto *const cacheCount = input.kv_cache->deviceSequenceCachedTokenCountPtr();
    ASSERT_TRUE(cacheCount);
    const auto synchronize = [&] { return backend->synchronizeStream(stream, device.ordinal); };
    ASSERT_NO_FATAL_FAILURE(upload(B::PREFILL_CHUNK_GEOMETRY, geometry.data(), sizeof(geometry)));
    ASSERT_NO_FATAL_FAILURE(upload(B::PREFILL_CHUNK_POSITION_IDS, positions.data(), positions.size() * sizeof(int)));
    ASSERT_NO_FATAL_FAILURE(upload(B::DSPARK_CONTEXT_CAPTURE, captureRows.data(), captureRows.size() * sizeof(float)));
    ASSERT_NO_FATAL_FAILURE(upload(B::DSPARK_RING, initial.data(), initial.size()));

    auto native = worker.createGraphCapture(stream);
    auto *cudaGraph = dynamic_cast<CUDAGraphCapture *>(native.get());
    ASSERT_TRUE(cudaGraph);
    DeviceGraphExecutor executor;
    executor.setArena(&arena);
    ASSERT_TRUE(executor.captureRetainedGraphFragment(fragment, context.get(), native.get(), "DSpark committed suffix and frontier"));
    ASSERT_TRUE(native->instantiate());
    EXPECT_EQ(cudaGraph->loweredLiveLaunchSiteCount(), nSites);
    ::testing::Test::RecordProperty("committed_suffix_graph_nodes", std::to_string(native->nodeCount()));

    // The oracle uses the same prepared original payload, but ordinary fixed
    // activation packing, projection, normalization and store. It cannot
    // select the counted implementation. These calls run only in this test.
    auto fixedPrefill = std::unique_ptr<CUDAPrefillContext, decltype(&cudaPrefillContext_destroy)>{
        cudaPrefillContext_create(device.ordinal), cudaPrefillContext_destroy};
    ASSERT_TRUE(fixedPrefill);
    constexpr auto partials = GemmWorkspaceBuffers::CUDA_NATIVE_QUANTISED_PREFILL_CANONICAL_KPART_PARTIALS;
    cudaPrefillContext_bindWorkspace(fixedPrefill.get(), static_cast<float *>(workspace->getBuffer(partials)),
        workspace->getBufferSize(partials));
    auto *const a = static_cast<std::int8_t *>(workspace->getBuffer(GemmWorkspaceBuffers::QUANT_A));
    auto *const sa = static_cast<float *>(workspace->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
    auto *const fc = static_cast<float *>(workspace->getBuffer("dspark.context.fc_rows"));
    auto *const kv = static_cast<float *>(workspace->getBuffer("dspark.context.kv_rows"));
    auto *const pos = static_cast<const std::int32_t *>(tensor(B::PREFILL_CHUNK_POSITION_IDS).gpu_data_ptr());
    const auto kernels = createCUDADeepSeekV4Kernels();
    ASSERT_TRUE(a && sa && fc && kv && kernels);
    std::uint8_t *control = nullptr;
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void **>(&control), initial.size()), cudaSuccess);
    const auto controlOwner = std::unique_ptr<std::uint8_t, decltype(&cudaFree)>(control, cudaFree);
    using G = DSparkGlobalWeight;
    using S = DSparkStageWeight;
    const auto pack = [&](const float *values, int used, int width) {
        return cudaQuantGemm_quantizeActivationsBlockwise_rows(values, a, sa, used, width, device.ordinal, stream, nullptr);
    };
    const auto project = [&](ITensorGemm &kernel, int used, float *out) {
        DeviceNativeQuantisedMatrixDesc matrix{};
        if (!kernel.inspectPreparedNativeQuantisedMatrixDesc(matrix)) return false;
        return cudaNativeQuantisedPrefill_fp32_withPolicy(a, matrix.payload, native_quantised_scale::metadataPlanes(matrix), out, sa,
            nullptr, used, matrix.n, matrix.k, 1.f, 0.f, nullptr, nullptr, matrix.codebook_id, matrix.arithmeticPolicyCodebookId(),
            device.ordinal, stream, fixedPrefill.get());
    };
    const auto gain = [](const WeightBinding &w, int width) {
        if (!w.tensor || w.tensor->native_type() != TensorType::FP32 ||
            w.tensor->size_bytes() != static_cast<std::size_t>(width) * sizeof(float))
            throw std::invalid_argument("Fixed CUDA context oracle requires the original FP32 norm gain, not the projection payload");
        return static_cast<const float *>(w.tensor->gpu_data_ptr());
    };

    const int pitch = std::min(input.seq_len, m.window()), dim = m.kvFormat().headDim;
    const auto schedule = cuda::DSparkCommittedQ8Schedule::quote(dim, m.hidden(), pitch,
        cudaHardwareMetadata().at(device.ordinal).sm_count);
    const auto observe = [&](auto &bytes, const void *ptr) {
        return backend->deviceToHostOnStream(bytes.data(), ptr, bytes.size() * sizeof(bytes[0]), device.ordinal, stream);
    };
    for (const auto counts : {std::array{19,0,1,0}, std::array{4,15,0,1}})
    {
        int base = 0;
        ASSERT_TRUE(input.kv_cache->importModelStateFrontier(0, 0, stream));
        ASSERT_NO_FATAL_FAILURE(upload(B::DSPARK_RING, initial.data(), initial.size()));
        ASSERT_TRUE(backend->hostToDeviceOnStream(control, initial.data(), initial.size(), device.ordinal, stream));
        ASSERT_TRUE(synchronize());
        for (const int count : counts)
        {
            SCOPED_TRACE(::testing::Message() << "frontier " << base << ", count " << count);
            geometry[0] = count;
            const int used = std::min(count, m.window()), first = count - used;
            std::fill(positions.begin(), positions.end(), -1);
            std::fill(captureRows.begin(), captureRows.end(), -777.f);
            for (int i = 0; i < count; ++i) positions[i] = base + i;
            for (int i = 0; i < used; ++i)
            {
                const auto &features = tape.at(base + first + i);
                ASSERT_EQ(features.size(), static_cast<std::size_t>(m.captureWidth()));
                std::copy(features.begin(), features.end(), captureRows.begin() + i * m.captureWidth());
            }
            ASSERT_NO_FATAL_FAILURE(upload(B::PREFILL_CHUNK_GEOMETRY, geometry.data(), sizeof(geometry)));
            ASSERT_NO_FATAL_FAILURE(upload(B::PREFILL_CHUNK_POSITION_IDS, positions.data(), positions.size() * sizeof(int)));
            ASSERT_NO_FATAL_FAILURE(upload(B::DSPARK_CONTEXT_CAPTURE, captureRows.data(), captureRows.size() * sizeof(float)));
            ASSERT_TRUE(native->launch());
            if (used)
            {
                const RowExtent shape{used, nullptr};
                std::vector<std::uint32_t> gotFC(static_cast<std::size_t>(used) * m.hidden()), expectedFC(gotFC.size());
                ASSERT_TRUE(observe(gotFC, fc));
                std::vector<std::uint8_t> gotA(static_cast<std::size_t>(used) * m.hidden()), expectedA(gotA.size());
                std::vector<std::uint32_t> gotScale(gotA.size() / 32u), expectedScale(gotScale.size());
                std::vector<float> gotKV(schedule.partialElements ? schedule.partialElements : static_cast<std::size_t>(used) * dim);
                ASSERT_TRUE(observe(gotA, a));
                ASSERT_TRUE(observe(gotScale, sa));
                ASSERT_TRUE(observe(gotKV, schedule.partialElements ? workspace->getBuffer(partials) : kv));
                ASSERT_TRUE(pack(static_cast<const float *>(tensor(B::DSPARK_CONTEXT_CAPTURE).gpu_data_ptr()), used, m.captureWidth()));
                ASSERT_TRUE(project(draft.globalGemm(G::MainProjection), used, fc));
                kernels->headNormRope({.extent = shape, .heads = 1, .headDim = m.hidden(), .normalize = true, .eps = m.normEps(),
                    .gain = gain(draft.global(G::MainNorm), m.hidden()), .rope = RopePolicy{.ropeDim = 0}, .data = fc}, stream);
                ASSERT_TRUE(backend->deviceToHostOnStream(expectedFC.data(), fc, expectedFC.size() * sizeof(expectedFC[0]), device.ordinal, stream));
                ASSERT_TRUE(synchronize());
                const auto fcErr = std::mismatch(gotFC.begin(), gotFC.end(), expectedFC.begin());
                if (fcErr.first != gotFC.end())
                    ADD_FAILURE() << "first mismatched normalized FC word at " << (fcErr.first - gotFC.begin())
                                  << ": " << *fcErr.first << " != " << *fcErr.second;
                ASSERT_TRUE(pack(fc, used, m.hidden()));
                ASSERT_TRUE(observe(expectedA, a));
                ASSERT_TRUE(observe(expectedScale, sa));
                ASSERT_TRUE(synchronize());
                EXPECT_EQ(gotA == expectedA, true) << "native KV int8 activation";
                EXPECT_EQ(gotScale == expectedScale, true) << "native KV scale activation";
                for (std::size_t l = 0; l < m.stages(); ++l)
                {
                    ASSERT_TRUE(project(draft.stageGemm(l, S::KV), used, kv));
                    if (l + 1 == m.stages())
                    {
                        std::vector<float> referenceKV(static_cast<std::size_t>(used) * dim);
                        ASSERT_TRUE(observe(referenceKV, kv));
                        ASSERT_TRUE(synchronize());
                        std::size_t mismatches = 0;
                        for (std::size_t i = 0; i < referenceKV.size(); ++i)
                        {
                            float value = gotKV[i];
                            if (schedule.partialElements)
                            {
                                value = 0.f;
                                for (int p = 0; p < schedule.partitions; ++p)
                                    value += gotKV[i + static_cast<std::size_t>(p) * pitch * dim];
                            }
                            mismatches += std::bit_cast<std::uint32_t>(value) != std::bit_cast<std::uint32_t>(referenceKV[i]);
                        }
                        EXPECT_EQ(mismatches, 0u) << "last KV projection before epilogue, partition count " << schedule.partitions;
                    }
                    kernels->headNormRope({.extent = shape, .heads = 1, .headDim = m.kvFormat().headDim,
                        .normalize = true, .eps = m.normEps(), .gain = gain(draft.stage(l, S::KVNorm), dim),
                        .rope = m.rope(), .positions = pos + first, .data = kv}, stream);
                    kernels->rawStore({.extent = shape, .format = m.kvFormat(), .window = m.window(), .positions = pos + first,
                        .kv = kv, .ring = control + l * layout.stageBytes()}, stream);
                }
            }
            int seenFrontier = -1;
            ASSERT_TRUE(backend->deviceToHostOnStream(&seenFrontier, cacheCount, sizeof(seenFrontier), device.ordinal, stream));
            ASSERT_TRUE(backend->deviceToHostOnStream(seen.data(), tensor(B::DSPARK_RING).gpu_data_ptr(), seen.size(), device.ordinal, stream));
            ASSERT_TRUE(backend->deviceToHostOnStream(want.data(), control, want.size(), device.ordinal, stream));
            ASSERT_TRUE(synchronize());
            base += count;
            EXPECT_EQ(seenFrontier, base);
            const auto ringErr = std::mismatch(seen.begin(), seen.end(), want.begin());
            if (ringErr.first != seen.end())
                ADD_FAILURE() << "first mismatched packed KV byte at " << (ringErr.first - seen.begin())
                              << ": " << +*ringErr.first << " != " << +*ringErr.second;
        }
    }
    native.reset();
    fragment = ComputeGraph{};
    workspace.reset();
    EXPECT_EQ(memory->claimedBytes(device, execution, fresh), before);
}

/** @brief Borrow the original arena machine and compare cold peer graph definitions with/without an HC tape. */
void verifyCUDAPrefillHCTapeOwner(DeviceGraphOrchestrator &original, BufferArena &arena,
    const std::shared_ptr<ModelContext> &model, const std::shared_ptr<IMPIContext> &mpi,
    std::shared_ptr<const deepseek4::DeepSeekV4DSparkPreparedSidecar> sidecar, int bucket, IWorkerGPUContext &worker,
    const std::shared_ptr<PhysicalMemoryAuthority> &memory, const SerialWorkspaceFamilyPlan &workspace)
{
    void *const stream = worker.defaultStream();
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
    const bool joined = workspace.totalPhysicalBytes() != 0;
    if (joined) ASSERT_NO_THROW(paired.sealCUDAPairedPrefill(sidecar));
    else ASSERT_NO_THROW(paired.sealCUDAPrefillHCTape(sidecar));
    EXPECT_THROW(paired.sealCUDAPrefillHCTape(sidecar), std::invalid_argument);
    EXPECT_THROW(paired.setArena(graph->arena()), std::invalid_argument);
    auto foreign = input;
    foreign.sequence_lengths_device = count + 1;
    foreign.device_prefill_chunk->chunk_real_rows_device = count + 1;
    ForwardOutput unused;
    EXPECT_THROW((void)paired.buildForwardGraph(foreign, unused), std::invalid_argument);
    auto control = ordinary.buildForwardGraph(input, unused);
    auto observed = paired.buildForwardGraph(input, unused);
    if (joined)
    {
        ASSERT_EQ(observed.getExecutionOrder().size(), control.getExecutionOrder().size() + 1u);
        ASSERT_NO_FATAL_FAILURE(replayCUDACommittedContext(observed, control.terminalNode(), input, arena, *sidecar, worker, memory, workspace));
        return;
    }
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

/** @brief Replay the original recorded request against the established native embedding entry. */
void replayCUDADraftIngress(DeviceGraphOrchestrator &original, BufferArena &arena,
    std::shared_ptr<const deepseek4::DeepSeekV4DSparkPreparedSidecar> draft,
    const PreparedGPUContextUsePermit &permit, const std::shared_ptr<PhysicalMemoryAuthority> &memory,
    const SerialWorkspaceFamilyPlan &oraclePlan)
{
    using namespace deepseek4;
    using B = BufferId;
    const auto &m = draft->manifest();
    const auto device = draft->device();
    const auto &worker = permit.worker();
    void *const stream = worker->defaultStream();
    auto *backend = getBackendFor(device);
    auto *cache = original.inferenceState().kv_cache.get();
    const auto *frozen = original.frozenWeightSet();
    auto *store = original.preparedWeightStore();
    ASSERT_TRUE(backend && cache && frozen && store && stream);
    const auto &source = m.global(DSparkGlobalWeight::TargetEmbedding).tensor;
    const auto *embedding = frozen->optionalLayerForDevice(-1, source.name, device);
    ASSERT_TRUE(embedding && embedding->tensor);
    ASSERT_EQ(embedding->tensor->native_type(), ggufToTensorType(source.type));
    const auto ref = store->preparedRefForBinding(embedding->binding_id, device, PreparedWeightKind::PreparedEmbedding);
    const auto *prepared = ref ? store->embeddingHandle(*ref) : nullptr;
    if (source.isQuantized())
    {
        ASSERT_TRUE(prepared && prepared->tensor == embedding->tensor && prepared->weights &&
            prepared->weights->layout.source_type == ggufToTensorType(source.type));
    }
    else
    {
        ASSERT_EQ(embedding->tensor->native_type(), TensorType::BF16); // Exact sealed tiny target.
        ASSERT_TRUE(embedding->tensor->gpu_data_ptr());
    }

    const auto rows = m.blockSize(), hidden = m.hidden();
    const auto tensor = [&](B id) -> TensorBase & { return dynamic_cast<TensorBase &>(*arena.getTensor(id)); };
    DeviceWorkspaceManager oracleWorkspace(device, oraclePlan.totalPhysicalBytes(), memory);
    ASSERT_TRUE(oracleWorkspace.allocateSerialFamily(oraclePlan));
    auto oracleOutput = TransferEngine::instance().admitGPUActivationRoot(
        {static_cast<std::size_t>(rows), static_cast<std::size_t>(hidden)}, TensorType::FP32, permit, stream);
    ASSERT_TRUE(oracleOutput);
    CUDAEmbeddingKernelT ordinary(device.ordinal);
    ordinary.setGPUStream(stream);
    ordinary.setVocabRange(0, m.block().vocab);
    ordinary.setPreparedEmbeddingHandle(prepared);
    ordinary.bindWorkspace(&oracleWorkspace);
    auto *const oracleIds = static_cast<std::int32_t *>(oracleWorkspace.getBuffer(EmbeddingWorkspaceBuffers::TOKEN_IDS));
    ASSERT_TRUE(oracleIds);
    ordinary.setDynamicDeviceTokenIds(oracleIds, rows);

    auto stage = DSparkCUDADraftIngress::makeStage(draft, *frozen, arena, *cache);
    auto *wiring = stage.get();
    auto context = IDeviceContext::create(device, 1);
    ASSERT_TRUE(context);
    const auto identity = wiring->graphCaptureVariantSignature();
    EXPECT_THROW(wiring->prepareGraphLaunch(context.get(), nullptr), std::invalid_argument);
    BufferArena other({.factory = original.tensorFactory(), .physical_memory_authority = memory});
    EXPECT_THROW((void)DSparkCUDADraftIngress::makeStage(draft, *frozen, other, *cache), std::invalid_argument);
    ComputeGraph graph;
    const auto name = stage->name();
    graph.addNode(name, std::move(stage), device);
    graph.setTerminalNode(name);
    DeviceGraphExecutor executor;
    executor.setArena(&arena);
    auto native = worker->createGraphCapture(stream);
    ASSERT_TRUE(native);
    ASSERT_TRUE(executor.captureRetainedGraphFragment(graph, context.get(), native.get(), "original CUDA draft block ingress"));
    ASSERT_TRUE(native->instantiate());
    EXPECT_EQ(native->nodeCount(), 1u);
    EXPECT_EQ(wiring->graphCaptureVariantSignature(), identity);

    const auto dir = std::filesystem::path(std::getenv("LLAMINAR_DSPARK_CONTEXT_REPLAY_DIRECTORY"));
    ASSERT_EQ(sha256FileHex(dir / "context.json"), "39002dc4a011d855655af2efaaf5ae18516acda4ba85a2a7ffae75fb5aa973c2");
    const auto trace = nlohmann::json::parse(std::ifstream(dir / "context.json"));
    const auto prompt = trace.at("prompt").get<std::vector<std::int32_t>>();
    ASSERT_EQ(prompt.size(), 20u);
    std::vector<std::int32_t> expectedIds(rows, m.noiseToken()), actualIds(rows), positions(rows);
    std::vector<std::uint32_t> gathered(static_cast<std::size_t>(rows) * hidden), expected(gathered.size()),
        trunk(static_cast<std::size_t>(rows) * m.block().hcWidth);
    const auto observe = [&](auto &out, const void *ptr) {
        return backend->deviceToHostOnStream(out.data(), ptr, out.size() * sizeof(out[0]), device.ordinal, stream);
    };
    // A draft block starts only after at least one committed target row.
    for (const int frontier : {1, 4, 19, 1, 4})
    {
        SCOPED_TRACE(frontier);
        const auto anchor = prompt.at(frontier);
        auto &condition = tensor(B::MTP_CONDITION_TOKEN);
        ASSERT_TRUE(cache->importModelStateFrontier(0, frontier, stream));
        ASSERT_TRUE(backend->hostToDeviceOnStream(condition.gpu_data_ptr(), &anchor, sizeof(anchor), device.ordinal, stream));
        arena.markWritten(B::MTP_CONDITION_TOKEN, device, stream);
        ASSERT_TRUE(native->launch());

        expectedIds.front() = anchor;
        ASSERT_TRUE(backend->hostToDeviceOnStream(oracleIds, expectedIds.data(), expectedIds.size() * sizeof(expectedIds[0]),
            device.ordinal, stream));
        ASSERT_TRUE(ordinary.apply_tensor(embedding->tensor, nullptr, rows, hidden, oracleOutput.get(), nullptr, 0));
        ASSERT_TRUE(observe(expected, oracleOutput->gpu_data_ptr()));
        ASSERT_TRUE(observe(actualIds, tensor(B::DSPARK_BLOCK_IDS).gpu_data_ptr()));
        ASSERT_TRUE(observe(positions, tensor(B::DSPARK_POSITIONS).gpu_data_ptr()));
        ASSERT_TRUE(observe(gathered, tensor(B::DSPARK_EMBEDDING).gpu_data_ptr()));
        ASSERT_TRUE(observe(trunk, tensor(B::DSPARK_TRUNK).gpu_data_ptr()));
        ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
        EXPECT_EQ(actualIds, expectedIds);
        EXPECT_EQ(gathered == expected, true);
        for (int row = 0; row < rows; ++row)
        {
            EXPECT_EQ(positions[row], frontier + row);
            for (int hc = 0; hc < m.block().hc; ++hc)
                EXPECT_TRUE(std::equal(expected.begin() + row * hidden, expected.begin() + (row + 1) * hidden,
                    trunk.begin() + row * m.block().hcWidth + hc * hidden)) << "row " << row << ", HC branch " << hc;
        }
    }
}

#include "DeepSeekV4DSparkCUDABlockAttentionReplay.inc"
#include "DeepSeekV4DSparkCUDAQKVReplay.inc"
#include "DeepSeekV4DSparkCUDADraftGraphReplay.inc"

/** @brief Replay recorded QAT input through the typed retained raw-bank stage. */
void replayCUDAVerifierBankOwner(DeviceGraphOrchestrator &runner, BufferArena &arena,
    const deepseek4::DeepSeekV4DSparkManifest &m, const PreparedGPUContextUsePermit &permit)
{
    using namespace deepseek4;
    using B = BufferId;
    using Stage = DeepSeekV4VerifierBankStage;
    const auto device = permit.device();
    auto *cache = runner.inferenceState().kv_cache.get();
    auto *backend = getBackendFor(device);
    const auto &worker = permit.worker();
    const auto stream = worker->defaultStream();
    ASSERT_TRUE(cache && backend && stream);
    constexpr int rows = 2;
    const auto format = m.kvFormat();
    const auto frontier = cache->deviceSequenceCachedTokenCountPtr();
    ASSERT_TRUE(frontier);
    const Stage::Frame frame{rows, m.contextLimit(), m.window(), {device, frontier, 1}};
    auto &key = dynamic_cast<TensorBase &>(*arena.getTensor(B::DSPARK_KV));
    auto &bank = dynamic_cast<TensorBase &>(*arena.getTensor(B::DSPARK_VERIFY_PENDING_RAW));
    // Keep guard words at both sides of the actual tentative interval.
    const Stage::PackRaw op{format, Qwen4ExpFloatBinding(key, B::DSPARK_KV),
        Qwen4ExpIntBinding(bank, B::DSPARK_VERIFY_PENDING_RAW, sizeof(std::uint32_t))};
    auto stage = std::make_unique<Stage>(device, arena, frame, op);
    auto ctx = IDeviceContext::create(device, 1);
    ASSERT_TRUE(ctx);
    EXPECT_THROW(stage->prepareGraphLaunch(ctx.get(), nullptr), std::invalid_argument);
    ComputeGraph graph;
    auto name = stage->name();
    graph.addNode(name, std::move(stage), device);
    graph.setTerminalNode(name);
    DeviceGraphExecutor executor;
    executor.setArena(&arena);
    auto native = worker->createGraphCapture(stream);
    ASSERT_TRUE(native && executor.captureRetainedGraphFragment(graph, ctx.get(), native.get(), "CUDA verifier raw bank owner"));
    ASSERT_TRUE(native->instantiate());
    EXPECT_EQ(native->nodeCount(), 1u);
    const auto dir = std::filesystem::path(std::getenv("LLAMINAR_DSPARK_CONTEXT_REPLAY_DIRECTORY"));
    ASSERT_EQ(sha256FileHex(dir / "proposal-cuda-native.json"), "f0a247dc99fee9b6667ef5f277fe3c9826d1d1a0214fa5c8503167c22c2d08a1");
    const auto trace = nlohmann::json::parse(std::ifstream(dir / "proposal-cuda-native.json"));
    std::vector<std::uint8_t> initial(bank.size_bytes(), 0xa5), result(initial.size()), first;
    for (auto scenario : {1u, 2u, 1u})
    {
        const auto src = trace.at("cases").at(scenario).at("variants").at(0).at("observed").at("draft0_block_kv").at("values").get<std::vector<float>>();
        ASSERT_GE(src.size(), static_cast<std::size_t>(rows*format.headDim));
        const auto upload = [&](B id, const void *ptr, std::size_t bytes) {
            return backend->hostToDeviceOnStream(arena.getDevicePtr(id, device), ptr, bytes, device.ordinal, stream) &&
                (arena.markWritten(id, device, stream), true);
        };
        ASSERT_TRUE(upload(B::DSPARK_KV, src.data(), key.size_bytes()));
        ASSERT_TRUE(upload(B::DSPARK_VERIFY_PENDING_RAW, initial.data(), initial.size()));
        ASSERT_TRUE(native->launch());
        ASSERT_TRUE(backend->deviceToHostOnStream(result.data(), bank.gpu_data_ptr(), result.size(), device.ordinal, stream));
        ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
        EXPECT_TRUE(std::equal(result.begin(), result.begin()+4, initial.begin()));
        EXPECT_TRUE(std::equal(result.end()-4, result.end(), initial.end()-4));
        EXPECT_NE(result, initial);
        if (scenario == 1)
        {
            if (first.empty()) first = result;
            else EXPECT_EQ(first, result);
        }
    }
}

/** @brief Each fixture lane tests one independently publishable owner contract. */
enum class Proof { Weights, Tape, CommittedContext, DraftIngress, DraftAttention, DraftQKV, DraftPost, WholeDraft, BankOwner, VerifierGraph };

void verifyOriginalCUDAOwners(Proof proof)
{
    const bool joined = proof == Proof::CommittedContext, tape = proof == Proof::Tape || joined;
    const bool ingress = proof == Proof::DraftIngress, attention = proof == Proof::DraftAttention,
        qkv = proof == Proof::DraftQKV || proof == Proof::DraftPost;
    const bool post = proof == Proof::DraftPost;
    const bool whole = proof == Proof::WholeDraft;
    const bool verifierGraph = proof == Proof::VerifierGraph;
    const bool bankOwner = proof == Proof::BankOwner;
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
    SerialWorkspaceFamilyPlan workspace;
    if (tape) plan.add(source->originalResource(device), PhysicalMemoryOwner::ActivationArena, tapeStorage.descriptor.sizeBytes());
    const auto ringStorage = DSparkCUDACommittedContext::declareRing(quote.manifest(), device);
    if (joined)
    {
        workspace = DeviceWorkspaceManager::planSerialFamily({DSparkCUDACommittedContext::quoteWorkspace(quote.manifest(), device, activations)});
        ASSERT_TRUE(workspace.valid());
        plan.add(source->originalResource(device), PhysicalMemoryOwner::ActivationArena, ringStorage.descriptor.sizeBytes());
        plan.add(source->originalResource(device), PhysicalMemoryOwner::ExecutionWorkspace, workspace.totalPhysicalBytes());
    }
    SerialWorkspaceFamilyPlan ingressOracle;
    std::size_t ingressBytes = 0;
    if (ingress)
    {
        auto outputs = DSparkCUDADraftIngress::declareOutputs(quote.manifest(), device);
        for (const auto &o : outputs) ingressBytes += o.descriptor.sizeBytes();
        ingressOracle = DeviceWorkspaceManager::planSerialFamily({
            embedding_workspace::requirements({.graph_rows = quote.manifest().blockSize()})});
        ASSERT_TRUE(ingressOracle.valid());
        plan.add(source->originalResource(device), PhysicalMemoryOwner::ActivationArena,
            ingressBytes + sizeof(std::int32_t) + outputs[2].descriptor.sizeBytes());
        plan.add(source->originalResource(device), PhysicalMemoryOwner::ExecutionWorkspace, ingressOracle.totalPhysicalBytes());
    }
    std::vector<GraphArenaStorageEntry> attentionRoots;
    std::size_t attentionBytes = 0;
    std::shared_ptr<const DeepSeekV4VerifierWorkspace> verifierLayout;
    std::vector<GraphArenaStorageEntry> verifierRoots;
    if (verifierGraph)
    {
        const DeepSeekV4Config targetConfig(loader.getModel());
        verifierLayout = std::make_shared<const DeepSeekV4VerifierWorkspace>(deepSeekV4ArchiveGeometry(targetConfig, context),
            DeepSeekV4VerifierWorkspaceGeometry{device, 3, targetConfig.heads(), targetConfig.headDim(), targetConfig.indexerTopK()});
        verifierRoots = DeepSeekV4Graph::declareCUDAExactVerifierActivations(targetConfig, *verifierLayout);
        verifierRoots.push_back(tapeStorage);
        verifierRoots.push_back(ringStorage);
        for (const auto &entry : verifierRoots)
            plan.add(source->originalResource(device), PhysicalMemoryOwner::ActivationArena, entry.descriptor.sizeBytes());
    }
    SerialWorkspaceFamilyPlan qkvWorkspace;
    if (bankOwner)
    {
        const auto format = quote.manifest().kvFormat();
        attentionRoots = {{BufferId::DSPARK_KV, {.name = "recorded_key", .role = BufferRole::INPUT,
            .shape = {2u, static_cast<std::size_t>(format.headDim)}, .tensor_type = BufferTensorType::FP32, .device = device}},
            {BufferId::DSPARK_VERIFY_PENDING_RAW, {.name = "pending_raw_with_guards", .role = BufferRole::OUTPUT,
            .shape = {1u, 2u + 2u*static_cast<std::size_t>(format.entryBytes())/sizeof(std::uint32_t)},
            .tensor_type = BufferTensorType::INT32, .device = device}}};
        for (const auto &entry : attentionRoots) attentionBytes += entry.descriptor.sizeBytes();
        plan.add(source->originalResource(device), PhysicalMemoryOwner::ActivationArena, attentionBytes);
    }
    if (whole)
    {
        const auto &m = quote.manifest();
        attentionRoots = DSparkCUDADraftGraph::declareActivations(m, device, 3);
        attentionRoots.push_back(ringStorage);
        attentionRoots.push_back({BufferId::MTP_CONDITION_TOKEN, {.name = "draft_anchor", .role = BufferRole::INPUT,
            .shape = {1u, 1u}, .tensor_type = BufferTensorType::INT32, .device = device}});
        for (const auto &entry : attentionRoots) attentionBytes += entry.descriptor.sizeBytes();
        std::vector<WorkspaceRequirements> participants;
        for (std::size_t l = 0; l < m.stages(); ++l)
        {
            participants.push_back(DSparkCUDAQKVWave::quoteWorkspace(m, l));
            participants.push_back(DSparkCUDADraftPost::quoteWorkspace(m, l));
        }
        const auto sourceType = ggufToTensorType(m.global(DSparkGlobalWeight::TargetOutput).tensor.type);
        ASSERT_TRUE(sourceType == TensorType::BF16 || sourceType == TensorType::FP32);
        participants.push_back(cuda::floating_gemm_workspace::projectionRequirements(m.blockSize(), m.block().vocab));
        participants.push_back(DSparkCUDAMarkovStage::quoteWorkspace(m));
        qkvWorkspace = DeviceWorkspaceManager::planSerialFamily(participants);
        ASSERT_TRUE(qkvWorkspace.valid());
        plan.add(source->originalResource(device), PhysicalMemoryOwner::ExecutionWorkspace, qkvWorkspace.totalPhysicalBytes());
        plan.add(source->originalResource(device), PhysicalMemoryOwner::ActivationArena, attentionBytes);
    }
    if (attention || qkv)
    {
        const auto roots = DSparkCUDABlockAttention::declareActivations(quote.manifest(), device);
        const auto inputs = DSparkCUDADraftIngress::declareOutputs(quote.manifest(), device);
        attentionRoots.assign(roots.begin(), qkv && !post ? roots.end() - 1 : roots.end());
        attentionRoots.push_back(inputs.front());
        if (attention) attentionRoots.push_back(ringStorage);
        else
        {
            attentionRoots.push_back(inputs.back());
            const auto temp = DSparkCUDAQKVWave::declareActivations(quote.manifest(), device);
            attentionRoots.insert(attentionRoots.end(), temp.begin(), temp.end());
            if (post)
            {
                const auto outputs = DSparkCUDADraftPost::declareActivations(quote.manifest(), device);
                attentionRoots.insert(attentionRoots.end(), outputs.begin(), outputs.end());
            }
            std::vector<WorkspaceRequirements> participants;
            for (std::size_t l = 0; l < quote.manifest().stages(); ++l)
            {
                participants.push_back(DSparkCUDAQKVWave::quoteWorkspace(quote.manifest(), l));
                if (post) participants.push_back(DSparkCUDADraftPost::quoteWorkspace(quote.manifest(), l));
            }
            qkvWorkspace = DeviceWorkspaceManager::planSerialFamily(participants);
            ASSERT_TRUE(qkvWorkspace.valid());
            plan.add(source->originalResource(device), PhysicalMemoryOwner::ExecutionWorkspace, qkvWorkspace.totalPhysicalBytes());
        }
        for (const auto &entry : attentionRoots) attentionBytes += entry.descriptor.sizeBytes();
        plan.add(source->originalResource(device), PhysicalMemoryOwner::ActivationArena, attentionBytes);
    }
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
        if (attention || qkv || whole || bankOwner)
        {
            auto *runner = dynamic_cast<DeviceGraphOrchestrator *>(original.get());
            ASSERT_TRUE(runner);
            const auto draftOwner = std::make_shared<const DeepSeekV4DSparkPreparedSidecar>(std::move(sidecar));
            const auto arenaOwner = PhysicalMemoryOwner::ActivationArena;
            const auto before = memory->claimedBytes(device, arenaOwner, fresh);
            const auto &native = worker.worker();
            native->submitAndWait([&] {
                BufferArena arena({.factory = runner->tensorFactory(), .physical_memory_authority = memory});
                const auto stream = native->defaultStream();
                for (const auto &entry : attentionRoots)
                {
                    const auto type = entry.descriptor.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32;
                    auto root = TransferEngine::instance().admitGPUActivationRoot(entry.descriptor.shape, type, worker, stream);
                    ASSERT_TRUE(arena.registerExternalBuffer(entry.id, std::move(root)));
                }
                ASSERT_TRUE(arena.allocate());
                EXPECT_EQ(memory->claimedBytes(device, arenaOwner, fresh) - before, attentionBytes);
                if (bankOwner) ASSERT_NO_FATAL_FAILURE(replayCUDAVerifierBankOwner(*runner, arena, draftOwner->manifest(), worker));
                else if (whole) ASSERT_NO_FATAL_FAILURE(replayWholeCUDADraft(*runner, arena, draftOwner, worker, memory, qkvWorkspace));
                else if (attention) ASSERT_NO_FATAL_FAILURE(replayCUDADraftBlockAttention(arena, draftOwner, worker));
                else ASSERT_NO_FATAL_FAILURE(replayCUDADraftQKVWave(arena, draftOwner, worker, memory, qkvWorkspace, post));
            });
            EXPECT_EQ(memory->claimedBytes(device, arenaOwner, fresh), before);
        }
        if (ingress)
        {
            auto *runner = dynamic_cast<DeviceGraphOrchestrator *>(original.get());
            ASSERT_TRUE(runner);
            auto retainedDraft = std::make_shared<const DeepSeekV4DSparkPreparedSidecar>(std::move(sidecar));
            const auto arenaOwner = PhysicalMemoryOwner::ActivationArena;
            const auto bytesBefore = memory->claimedBytes(device, arenaOwner, fresh);
            const auto &native = worker.worker();
            native->submitAndWait([&] {
                BufferArena arena({.factory = runner->tensorFactory(), .physical_memory_authority = memory});
                void *const stream = native->defaultStream();
                for (const auto &o : DSparkCUDADraftIngress::declareOutputs(retainedDraft->manifest(), device))
                {
                    const auto type = o.descriptor.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32;
                    auto root = TransferEngine::instance().admitGPUActivationRoot(o.descriptor.shape, type, worker, stream);
                    ASSERT_TRUE(arena.registerExternalBuffer(o.id, std::move(root)));
                }
                auto anchor = TransferEngine::instance().admitGPUActivationRoot({1u, 1u}, TensorType::INT32, worker, stream);
                ASSERT_TRUE(arena.registerExternalBuffer(BufferId::MTP_CONDITION_TOKEN, std::move(anchor)));
                ASSERT_TRUE(arena.allocate());
                EXPECT_EQ(memory->claimedBytes(device, arenaOwner, fresh) - bytesBefore, ingressBytes + sizeof(std::int32_t));
                ASSERT_NO_FATAL_FAILURE(replayCUDADraftIngress(*runner, arena, retainedDraft, worker, memory, ingressOracle));
            });
            EXPECT_EQ(memory->claimedBytes(device, arenaOwner, fresh), bytesBefore);
        }
        if (verifierGraph)
        {
            auto *runner = dynamic_cast<DeviceGraphOrchestrator *>(original.get());
            ASSERT_TRUE(runner);
            auto *target = dynamic_cast<DeepSeekV4Graph *>(runner->graphBuilder());
            ASSERT_TRUE(target && target->arena());
            worker.worker()->submitAndWait([&] {
                auto *stream = worker.worker()->defaultStream();
                BufferArena arena({.factory = runner->tensorFactory(), .physical_memory_authority = memory});
                target->arena()->forEachRegistered([&](BufferId id) {
                    if (std::ranges::any_of(verifierRoots, [id](const auto &r) { return r.id == id; })) return;
                    auto *root = dynamic_cast<TensorBase *>(target->arena()->getTensor(id));
                    if (root && !root->is_view() && root->transferStorageOwner() == root)
                        EXPECT_TRUE(arena.registerExternalBuffer(id, root->shared_from_this()));
                });
                for (const auto &entry : verifierRoots)
                {
                    auto root = TransferEngine::instance().admitGPUActivationRoot(entry.descriptor.shape,
                        entry.descriptor.tensor_type == BufferTensorType::FP32 ? TensorType::FP32 : TensorType::INT32, worker, stream);
                    ASSERT_TRUE(arena.registerExternalBuffer(entry.id, std::move(root)));
                }
                ASSERT_TRUE(arena.allocate());
                // Recording validates committed inputs even though this fixture never launches the graph.
                auto kernels = llaminar::v2::kernels::KernelFactory::createDeepSeekV4(device);
                for (auto id : {BufferId::DSV4_COMP_POOL, BufferId::DSV4_IDX_POOL})
                {
                    auto *pool = dynamic_cast<TensorBase *>(arena.getTensor(id));
                    ASSERT_TRUE(pool && pool->gpu_data_ptr()) << bufferIdName(id);
                    kernels->zeroBank(pool->gpu_data_ptr(), pool->size_bytes(), stream);
                    TransferEngine::publishDeviceWrite(pool, device, stream);
                }
                auto verifier = target->makeCUDAExactVerifier(arena, verifierLayout);
                auto paired = std::make_shared<const DeepSeekV4DSparkPreparedSidecar>(std::move(sidecar));
                verifier->sealCUDAPrefillHCTape(paired);
                auto *draftRing = dynamic_cast<TensorBase *>(arena.getTensor(ringStorage.id));
                ASSERT_TRUE(draftRing && draftRing->gpu_data_ptr());
                kernels->zeroBank(draftRing->gpu_data_ptr(), draftRing->size_bytes(), stream);
                TransferEngine::publishDeviceWrite(draftRing, device, stream);
                const auto &grouped = verifier->config();
                auto graphs = verifier->buildCUDAExactVerifierFamily(*runner->inferenceState().kv_cache, stream);
                ASSERT_EQ(graphs.size(), 3u);
                for (auto &graph : graphs)
                {
                    std::size_t post = 0;
                    for (const auto &name : graph.getExecutionOrder())
                        post += graph.getNode(name)->stage->name() == "deepseek4_resident_post_attention";
                    EXPECT_EQ(post, static_cast<std::size_t>(grouped.n_layers));
                    for (const auto &name : graph.getExecutionOrder())
                    {
                        const auto contract = graph.getNode(name)->stage->bufferContract();
                        for (const auto *ports : {&contract.inputs, &contract.outputs, &contract.inouts})
                            for (const auto &port : *ports)
                                if (auto *root = dynamic_cast<TensorBase *>(arena.getTensor(port.id)); root && !root->gpu_data_ptr())
                                    ASSERT_TRUE(arena.allocateDeviceStorage(port.id, device)) << name << ' ' << bufferIdName(port.id);
                    }
                }
                const auto &geometry = *grouped.deepseek_v4;
                using Role = WorkspaceGraphParticipantRole;
                auto *cache = runner->inferenceState().kv_cache.get();
                ASSERT_TRUE(cache && cache->deviceSequenceCachedTokenCountPtr());
                auto *receiptRows = static_cast<std::int32_t *>(arena.getDevicePtr(BufferId::DSPARK_VERIFY_ACCEPTED_COUNTS, device));
                ASSERT_TRUE(receiptRows);
                auto publisher = verifier->buildCUDAAcceptedBankLeaf(*cache);
                ComputeGraph draftCommit;
                auto draftStage = DSparkCUDACommittedContext::makeAcceptedStage(paired, arena, verifierLayout->geometry().maxRows);
                const auto draftName = draftStage->name();
                draftCommit.addNode(draftName, std::move(draftStage), device);
                draftCommit.setTerminalNode(draftName);
                WorkspaceAllocator allocator(memory);
                ASSERT_TRUE(allocator.allocateForGraphFamily(graphs.back(), Role::GroupedVerifier,
                    {{.graph = &graphs[0], .role = Role::GroupedVerifier}, {.graph = &graphs[1], .role = Role::GroupedVerifier},
                     {.graph = &publisher, .role = Role::GroupedVerifier}, {.graph = &draftCommit, .role = Role::GroupedVerifier}},
                    {.max_seq_len = 3, .serial_family_max_rows = 3, .serial_family_max_compact_rows = 3,
                     .n_heads = geometry.heads(), .head_dim = geometry.headDim(), .d_model = geometry.hidden(),
                     .vocab_size = geometry.vocab(), .graph_family_policy = WorkspaceGraphFamilyPolicy::SerialDeviceFamilyLargestParticipant}));
                DeviceGraphExecutor executor;
                executor.setArena(&arena);
                auto ctx = IDeviceContext::create(device, 1);
                ASSERT_TRUE(ctx);
                std::vector<std::unique_ptr<IGPUGraphCapture>> children;
                for (auto &graph : graphs)
                {
                    auto native = worker.worker()->createGraphCapture(stream);
                    ASSERT_TRUE(native && executor.captureRetainedGraphFragment(graph, ctx.get(), native.get(), "original fixed-width CUDA verifier"));
                    ASSERT_TRUE(native->instantiate());
                    EXPECT_GT(native->nodeCount(), 0u);
                    EXPECT_LE(native->nodeCount(), static_cast<std::size_t>(std::min(1024, 32 + 8 * grouped.n_layers)));
                    children.push_back(std::move(native));
                }
                auto acceptedParent = worker.worker()->createGraphCapture(stream);
                ASSERT_TRUE(acceptedParent);
                using namespace sampling_math;
                auto control = TransferEngine::instance().admitGPUActivationRoot(
                    {kDeviceGenerationControlCount}, TensorType::INT32, worker, stream);
                auto storage = TransferEngine::instance().admitGPUActivationRoot({11u}, TensorType::INT32, worker, stream);
                auto *c = static_cast<std::int32_t *>(control->gpu_data_ptr());
                auto *words = static_cast<std::int32_t *>(storage->gpu_data_ptr());
                auto receiptRoot = TransferEngine::instance().admitGPUActivationRoot(
                    {(sizeof(DSparkGenerationDecision) + sizeof(std::int32_t) - 1) / sizeof(std::int32_t)}, TensorType::INT32, worker, stream);
                auto *receipt = static_cast<DSparkGenerationDecision *>(receiptRoot->gpu_data_ptr());
                auto *targetTokens = static_cast<const std::int32_t *>(arena.getDevicePtr(BufferId::MTP_VERIFIER_INPUT_TOKENS, device));
                const auto *joinedFrontier = cache->deviceSequenceCachedTokenCountPtr();
                auto decision = acceptedParent->createOrderedTimelineFragment();
                ASSERT_TRUE(decision && decision->beginCapture());
                runCUDADeepSeekV4DSparkDecide({grouped.max_seq_len, static_cast<int>(geometry.vocab()),
                    3, words, targetTokens, joinedFrontier, c + kDeviceGenerationControlRemainingTokenCount,
                    c + kDeviceGenerationControlNextLeadingCommittedOutputCount, nullptr, 0, receipt, nullptr, nullptr, receiptRows},
                    {words + 1, targetTokens + 1}, {words + 1, 3}, stream);
                ASSERT_TRUE(decision->endCapture());
                auto publication = acceptedParent->createOrderedTimelineFragment();
                ASSERT_TRUE(publication && executor.captureRetainedGraphFragment(publisher, ctx.get(), publication.get(), "original accepted verifier banks"));
                auto draftPublication = acceptedParent->createOrderedTimelineFragment();
                ASSERT_TRUE(draftPublication && executor.captureRetainedGraphFragment(draftCommit, ctx.get(), draftPublication.get(), "accepted draft context"));
                auto advance = acceptedParent->createOrderedTimelineFragment();
                ASSERT_TRUE(advance && advance->beginCapture());
                try
                {
                    verifier->enqueueCUDAAcceptedFrontier(*cache, stream);
                }
                catch (...)
                {
                    (void)advance->endCapture();
                    throw;
                }
                ASSERT_TRUE(advance->endCapture());
                auto response = acceptedParent->createOrderedTimelineFragment();
                ASSERT_TRUE(response && response->beginCapture());
                runCUDADeepSeekV4DSparkFinalizeResponse(receipt, targetTokens, joinedFrontier,
                    {c, words + 5, words + 4, 6, static_cast<int>(geometry.vocab())}, stream);
                ASSERT_TRUE(response->endCapture());
                const std::array steps{
                    GPUOrderedTimelineStep{.name = "native acceptance decision", .capture = decision.get()},
                    GPUOrderedTimelineStep{.name = "accepted target banks", .capture = publication.get()},
                    GPUOrderedTimelineStep{.name = "accepted draft context", .capture = draftPublication.get()},
                    GPUOrderedTimelineStep{.name = "accepted target frontier", .capture = advance.get()},
                    GPUOrderedTimelineStep{.name = "canonical response publication", .capture = response.get()}};
                ASSERT_TRUE(acceptedParent->buildOrderedTimelineTransaction(steps));
                ASSERT_TRUE(acceptedParent->instantiate());
                const auto tracePath = std::filesystem::path(std::getenv("LLAMINAR_DSPARK_CONTEXT_REPLAY_DIRECTORY")) / "context.json";
                ASSERT_EQ(sha256FileHex(tracePath), "39002dc4a011d855655af2efaaf5ae18516acda4ba85a2a7ffae75fb5aa973c2");
                const auto tokens = nlohmann::json::parse(std::ifstream(tracePath)).at("prompt").get<std::vector<std::int32_t>>();
                ASSERT_GE(tokens.size(), 3u);
                const std::int32_t positions[]{0, 1, 2};
                auto *backend = getBackendFor(device);
                ASSERT_TRUE(backend);
                const auto upload = [&](BufferId id, const std::int32_t *src) {
                    ASSERT_TRUE(backend->hostToDeviceOnStream(arena.getDevicePtr(id, device), src, sizeof(positions), device.ordinal, stream));
                    arena.markWritten(id, device, stream);
                };
                ASSERT_NO_FATAL_FAILURE(upload(BufferId::MTP_VERIFIER_INPUT_TOKENS, tokens.data()));
                ASSERT_NO_FATAL_FAILURE(upload(BufferId::MTP_VERIFIER_POSITION_IDS, positions));
                std::vector<float> wide, anchor;
                std::vector<float> wideHeadInput(geometry.hidden()), singletonHeadInput(geometry.hidden());
                const auto raw = BufferId::DSPARK_VERIFY_PENDING_RAW;
                const auto rawBytes = arena.getTensor(raw)->size_bytes();
                std::vector<std::byte> wideRaw(rawBytes), singletonRaw(rawBytes);
                std::array<std::vector<float>, 2> headTrunk, headMixes;
                const auto tapeCells = tapeStorage.descriptor.sizeBytes() / sizeof(float);
                const std::vector<float> tapeGuard(tapeCells, -1234.0f);
                std::vector<float> capturedTape(tapeCells), firstTape;
                for (int child : {1, 0, 1})
                {
                    const int leaf = child == 0 ? 0 : 2;
                    const std::size_t rows = child == 0 ? 1 : 3;
                    std::vector<float> logits(rows * geometry.vocab());
                    auto *tapePtr = arena.getDevicePtr(tapeStorage.id, device);
                    ASSERT_TRUE(backend->hostToDeviceOnStream(tapePtr, tapeGuard.data(), tapeStorage.descriptor.sizeBytes(), device.ordinal, stream));
                    arena.markWritten(tapeStorage.id, device, stream);
                    ASSERT_TRUE(children[leaf]->launch());
                    ASSERT_TRUE(backend->deviceToHostOnStream(capturedTape.data(), tapePtr,
                        tapeStorage.descriptor.sizeBytes(), device.ordinal, stream));
                    ASSERT_TRUE(backend->deviceToHostOnStream(logits.data(), arena.getDevicePtr(BufferId::ALL_POSITION_LOGITS, device),
                        logits.size() * sizeof(float), device.ordinal, stream));
                    const auto *headNode = graphs[leaf].getNode("lm_head");
                    ASSERT_TRUE(headNode);
                    const auto *head = dynamic_cast<const LMHeadStage *>(headNode->stage.get());
                    ASSERT_TRUE(head);
                    const auto *input = dynamic_cast<const TensorBase *>(head->getParams().hidden_states);
                    ASSERT_TRUE(input && input->gpu_data_ptr());
                    auto &rawSnapshot = child == 0 ? singletonRaw : wideRaw;
                    ASSERT_TRUE(backend->deviceToHostOnStream(rawSnapshot.data(), arena.getDevicePtr(raw, device),
                        rawSnapshot.size(), device.ordinal, stream));
                    const auto *mixNode = graphs[leaf].getNode("hc_head_mixes");
                    ASSERT_TRUE(mixNode);
                    const auto *mix = dynamic_cast<const GEMMStage *>(mixNode->stage.get());
                    ASSERT_TRUE(mix);
                    const auto &p = mix->getParams();
                    const auto observe = [&](const ITensor *tensor, int cells, std::vector<float> &row) {
                        const auto *root = dynamic_cast<const TensorBase *>(tensor);
                        ASSERT_TRUE(root && root->gpu_data_ptr());
                        row.resize(cells);
                        ASSERT_TRUE(backend->deviceToHostOnStream(row.data(), root->gpu_data_ptr(),
                            row.size() * sizeof(float), device.ordinal, stream));
                    };
                    ASSERT_NO_FATAL_FAILURE(observe(p.A, p.k, headTrunk[child]));
                    ASSERT_NO_FATAL_FAILURE(observe(p.C, p.n, headMixes[child]));
                    auto &headInput = child == 0 ? singletonHeadInput : wideHeadInput;
                    ASSERT_TRUE(backend->deviceToHostOnStream(headInput.data(), input->gpu_data_ptr(),
                        headInput.size() * sizeof(float), device.ordinal, stream));
                    ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                    const auto tapeWidth = static_cast<std::size_t>(quote.manifest().captureWidth());
                    EXPECT_TRUE(std::ranges::all_of(std::span(capturedTape).first(rows * tapeWidth),
                        [](float value) { return std::isfinite(value) && value != -1234.0f; }));
                    EXPECT_TRUE(std::ranges::all_of(std::span(capturedTape).subspan(rows * tapeWidth),
                        [](float value) { return value == -1234.0f; }));
                    if (firstTape.empty()) firstTape = capturedTape;
                    else EXPECT_EQ(std::memcmp(firstTape.data(), capturedTape.data(), rows * tapeWidth * sizeof(float)), 0);
                    EXPECT_TRUE(std::ranges::all_of(logits, [](float x) { return std::isfinite(x); }));
                    if (child == 0) anchor = std::move(logits);
                    else if (wide.empty()) wide = std::move(logits);
                    else EXPECT_EQ(std::memcmp(wide.data(), logits.data(), wide.size() * sizeof(float)), 0);
                }
                for (int layer = 0; layer < grouped.n_layers; ++layer)
                {
                    const auto view = verifierLayout->bankLayout().view(layer, DeepSeekV4PendingBank::Raw);
                    EXPECT_EQ(std::memcmp(wideRaw.data() + view.offsetBytes, singletonRaw.data() + view.offsetBytes, view.rowBytes), 0)
                        << "Divergent pending KV at layer " << layer;
                }
                const auto checkHeadBoundary = [](const auto &rows, const char *boundary) {
                    ASSERT_EQ(rows[0].size(), rows[1].size());
                    EXPECT_EQ(std::memcmp(rows[0].data(), rows[1].data(), rows[0].size() * sizeof(float)), 0) << boundary;
                };
                checkHeadBoundary(headTrunk, "Final HC trunk");
                checkHeadBoundary(headMixes, "Head HC projection");
                EXPECT_EQ(std::memcmp(wideHeadInput.data(), singletonHeadInput.data(), wideHeadInput.size() * sizeof(float)), 0)
                    << "Divergence before the LM-head projection";
                const auto mismatch = std::mismatch(anchor.begin(), anchor.end(), wide.begin(),
                    [](const float &one, const float &three) { return std::memcmp(&one, &three, sizeof(float)) == 0; });
                if (mismatch.first != anchor.end())
                    ADD_FAILURE() << "First divergent vocabulary column " << (mismatch.first - anchor.begin())
                                  << ": singleton " << std::hexfloat << *mismatch.first << ", grouped " << *mismatch.second;

                // The preceding width-three launch left all its rows pending.
                // Accept only the first row; submit one ordered native transaction.
                // A recorded rejection condition isolates the publication edge from sampling arithmetic.
                const auto correction = (tokens[1] + 1) % static_cast<int>(geometry.vocab());
                const std::int32_t decisionInputs[]{3, correction, tokens[2], tokens[2], tokens[0], -9, -9, -9, -9, -9, -9};
                std::array<std::int32_t, kDeviceGenerationControlCount> initialControl{};
                initialControl[kDeviceGenerationControlOk] = 1;
                initialControl[kDeviceGenerationControlRemainingTokenCount] = 6;
                const auto ringId = BufferId::DSV4_RAW_RING;
                const auto ringBytes = arena.getTensor(ringId)->size_bytes();
                std::vector<std::byte> before(ringBytes), after(ringBytes);
                const auto readRing = [&](auto &snapshot) {
                    ASSERT_TRUE(backend->deviceToHostOnStream(snapshot.data(), arena.getDevicePtr(ringId, device),
                        snapshot.size(), device.ordinal, stream));
                    ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                };
                auto exact = worker.worker()->createGraphCapture(stream);
                ASSERT_TRUE(exact);
                auto sampler = exact->createOrderedTimelineFragment();
                auto values = TransferEngine::instance().admitGPUActivationRoot({6u}, TensorType::FP32, worker, stream);
                auto ids = TransferEngine::instance().admitGPUActivationRoot({6u}, TensorType::INT32, worker, stream);
                auto *v = static_cast<float *>(values->gpu_data_ptr());
                auto *i = static_cast<std::int32_t *>(ids->gpu_data_ptr());
                ASSERT_TRUE(sampler && sampler->beginCapture());
                recordDSparkCUDAGreedyTargetDecision(*backend, device,
                    {static_cast<const float *>(arena.getDevicePtr(BufferId::ALL_POSITION_LOGITS, device)), i, v, i + 3, v + 3, 3},
                    {grouped.max_seq_len, static_cast<int>(geometry.vocab()), 3, words, targetTokens, joinedFrontier,
                     c + kDeviceGenerationControlRemainingTokenCount, c + kDeviceGenerationControlNextLeadingCommittedOutputCount,
                     nullptr, 0, receipt, nullptr, nullptr, receiptRows}, ExplicitGPUStream(stream));
                ASSERT_TRUE(sampler->endCapture());
                sealDSparkCUDAExactTargetBody(*exact, *children[2], *sampler, std::min(1024, 32 + 8 * grouped.n_layers));
                ASSERT_TRUE(exact->instantiate());
                ASSERT_TRUE(backend->hostToDeviceOnStream(words, decisionInputs, sizeof(decisionInputs), device.ordinal, stream));
                ASSERT_TRUE(backend->hostToDeviceOnStream(c, initialControl.data(), sizeof(initialControl), device.ordinal, stream));
                ASSERT_TRUE(exact->launch());
                std::array<std::int32_t, 3> observedWinners{};
                ASSERT_TRUE(backend->deviceToHostOnStream(observedWinners.data(), i, sizeof(observedWinners), device.ordinal, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                const auto vocab = static_cast<std::size_t>(geometry.vocab());
                for (std::size_t row = 0; row < observedWinners.size(); ++row)
                {
                    const auto begin = wide.begin() + row * vocab;
                    EXPECT_EQ(observedWinners[row], std::max_element(begin, begin + vocab) - begin);
                }
                ASSERT_NO_FATAL_FAILURE(readRing(before));
                ASSERT_TRUE(backend->hostToDeviceOnStream(words, decisionInputs, sizeof(decisionInputs), device.ordinal, stream));
                ASSERT_TRUE(backend->hostToDeviceOnStream(c, initialControl.data(), sizeof(initialControl), device.ordinal, stream));
                ASSERT_TRUE(acceptedParent->launch());
                std::array<std::int32_t, 7> emitted{};
                ASSERT_TRUE(backend->deviceToHostOnStream(emitted.data(), words + 4, sizeof(emitted), device.ordinal, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                EXPECT_EQ(emitted, (std::array<std::int32_t, 7>{correction, tokens[0], correction, -9, -9, -9, -9}));
                ASSERT_NO_FATAL_FAILURE(readRing(after));
                const auto layout = paired->manifest().contextLayout();
                std::vector<std::uint8_t> draftBytes(layout.ringBytes());
                ASSERT_TRUE(backend->deviceToHostOnStream(draftBytes.data(), draftRing->gpu_data_ptr(),
                    draftBytes.size(), device.ordinal, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                for (std::size_t layer = 0; layer < paired->manifest().stages(); ++layer)
                {
                    const auto stage = std::span(draftBytes).subspan(layer * layout.stageBytes(), layout.stageBytes());
                    EXPECT_TRUE(std::ranges::any_of(stage.first(layout.entryBytes()), [](auto byte) { return byte != 0; }));
                    EXPECT_TRUE(std::ranges::all_of(stage.subspan(layout.entryBytes()), [](auto byte) { return byte == 0; }));
                }
                const auto *state = dynamic_cast<const DeepSeekV4AuxiliaryState *>(cache->auxiliaryState());
                ASSERT_TRUE(state);
                for (int layer = 0; layer < grouped.n_layers; ++layer)
                {
                    const auto committed = state->readLayer(layer);
                    ASSERT_TRUE(committed);
                    const auto pending = verifierLayout->bankLayout().view(layer, DeepSeekV4PendingBank::Raw);
                    const auto offset = committed->ring.byteOffset;
                    ASSERT_LE(offset + pending.rowBytes, before.size());
                    ASSERT_LE(pending.offsetBytes + pending.rowBytes, wideRaw.size());
                    std::copy_n(wideRaw.data() + pending.offsetBytes, pending.rowBytes, before.data() + offset);
                }
                EXPECT_EQ(before, after) << "Publication must copy only the accepted raw rows, retaining every rejected byte";
                std::int32_t frontier = -1;
                ASSERT_TRUE(backend->deviceToHostOnStream(&frontier, cache->deviceSequenceCachedTokenCountPtr(),
                    sizeof(frontier), device.ordinal, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                ASSERT_EQ(frontier, 1);
                const std::vector<std::int32_t> nextTokens{tokens[1], tokens[2], tokens[2]};
                const std::int32_t nextPositions[]{1, 2, 3};
                ASSERT_NO_FATAL_FAILURE(upload(BufferId::MTP_VERIFIER_INPUT_TOKENS, nextTokens.data()));
                ASSERT_NO_FATAL_FAILURE(upload(BufferId::MTP_VERIFIER_POSITION_IDS, nextPositions));
                ASSERT_TRUE(children[0]->launch());
                ASSERT_TRUE(backend->deviceToHostOnStream(anchor.data(), arena.getDevicePtr(BufferId::ALL_POSITION_LOGITS, device),
                    anchor.size() * sizeof(float), device.ordinal, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                EXPECT_EQ(std::memcmp(anchor.data(), wide.data() + anchor.size(), anchor.size() * sizeof(float)), 0)
                    << "Row one must match after moving its preceding input from pending to committed storage";
            });
        }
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
                if (joined)
                {
                    auto ring = TransferEngine::instance().admitGPUActivationRoot(ringStorage.descriptor.shape,
                        TensorType::INT32, worker, stream);
                    ASSERT_TRUE(ring);
                    ASSERT_TRUE(view.registerExternalBuffer(ringStorage.id, std::move(ring)));
                }
                ASSERT_TRUE(view.allocate());
                EXPECT_EQ(memory->claimedBytes(device, arenaOwner, fresh) - before,
                    tapeStorage.descriptor.sizeBytes() + (joined ? ringStorage.descriptor.sizeBytes() : 0u));
                ASSERT_NO_FATAL_FAILURE(verifyCUDAPrefillHCTapeOwner(*runner, view, model, mpi, retainedDraft,
                    activations, *native, memory, workspace));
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
    verifyOriginalCUDAOwners(Proof::Weights);
}

/** @test Only manifested native FFN terminals publish the PMA-backed tape, with original graph topology. */
TEST(CUDADeepSeekV4DSparkPrefillHCTapeContract, OriginalTicketAndArenaOwnSelectedPackedWrites)
{
    verifyOriginalCUDAOwners(Proof::Tape);
}

/** @test Replay the recorded tiny source through one retained FC/KV and frontier transaction. */
TEST(CUDADeepSeekV4DSparkCommittedContextReplay, OriginalNativeSuffixJoinsBeforeFrontier)
{
    verifyOriginalCUDAOwners(Proof::CommittedContext);
}

/** @test Replay the exact original prepared target and current frontier/anchor through one native node. */
TEST(CUDADeepSeekV4DSparkDraftIngressReplay, OriginalTargetVocabularyAndControllerOwnDraftRows)
{
    verifyOriginalCUDAOwners(Proof::DraftIngress);
}

/** @test Replay the exact fixed draft rows with their original per-layer sink and live packed window. */
TEST(CUDADeepSeekV4DSparkDraftBlockAttentionReplay, OriginalLayerOwnsPackedWindowAndSinks)
{
    verifyOriginalCUDAOwners(Proof::DraftAttention);
}

/** @test Replay the independent tiny query/KV traces through the exact native prepared wave. */
TEST(CUDADeepSeekV4DSparkDraftQKVReplay, OriginalPreparedFixedWave)
{
    verifyOriginalCUDAOwners(Proof::DraftQKV);
}

/** @test Replay original attention/HC inputs through one retained scored local FFN node per draft layer. */
TEST(CUDADeepSeekV4DSparkDraftPostReplay, OriginalStaticExpertDirectoryAndOrderedHC)
{
    verifyOriginalCUDAOwners(Proof::DraftPost);
}

/** @test Replay the exact original greedy draft from committed ring input through compact proposals. */
TEST(CUDADeepSeekV4DSparkWholeDraftReplay, OriginalPairGreedyPartialAndWrapped)
{
    verifyOriginalCUDAOwners(Proof::WholeDraft);
}

/** @test Recorded native inputs preserve the original typed tentative bank interval and its guards. */
TEST(CUDADeepSeekV4DSparkBankOwnerReplay, RecordedRawKeysUseOriginalArena)
{
    verifyOriginalCUDAOwners(Proof::BankOwner);
}

/** @test Original CUDA verifier graph owns one native FFN stage per layer and exact width. */
TEST(CUDADeepSeekV4DSparkVerifierFFNGraphContract, OriginalTargetOwnsFixedLocalFFN)
{
    verifyOriginalCUDAOwners(Proof::VerifierGraph);
}
} // namespace llaminar2::test
