/**
 * @file Test__CUDADeepSeekV4VerifierIngressGraph.cpp
 * @brief Compare native grouped prepared target compressor projections to ordinary M=1.
 *
 * An external tiny fixture supplies original target GGUF weight bytes and
 * recorded FP32 rows. The live output is a nonzero layer interval in the
 * actual verifier arena layout; each serial oracle writes a separate root.
 */
#include "backends/BackendManager.h"
#include "backends/NativeContextPreparation.h"
#include "transfer/TransferEngine.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IWorkerGPUContext.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4VerifierBankStage.h"
#include "execution/local_execution/device/WorkspaceAllocator.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "loaders/ModelLoader.h"
#include "loaders/WeightManager.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "models/deepseek4/DeepSeekV4Config.h"
#include "models/deepseek4/DeepSeekV4Weights.h"
#include "models/deepseek4/DeepSeekV4VerifierAttentionGraph.h"
#include "memory/CPUTensorStorageDeclaration.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "tensors/TensorFactory.h"
#include "utils/MPIContext.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <vector>
#include "models/deepseek4/DeepSeekV4BufferId.h"

namespace llaminar2::test
{
namespace
{
/** @brief Compare fixed CUDA widths on the same recorded trunk and committed history. */
void verifyIngress()
{
    using namespace deepseek4;
    const auto device = DeviceId::cuda(0);
    constexpr bool joinedAttention = true, projected = true, csa = false;
    auto *backend = getBackendFor(device);
    ASSERT_NE(backend, nullptr);
    const char *path = std::getenv("LLAMINAR_DSPARK_CONTEXT_REPLAY_DIRECTORY");
    ASSERT_NE(path, nullptr);
    const std::filesystem::path dir(path);
    std::ifstream inputFile(dir / "context.json");
    ASSERT_TRUE(inputFile.good());
    const auto recorded = nlohmann::json::parse(inputFile).at("projected").get<std::vector<std::vector<float>>>();
    ModelLoader loader;
    loader.setPayloadAccessPattern(ModelPayloadAccessPattern::SparseSelection);
    ASSERT_TRUE(loader.loadModel((dir / "target.gguf").string()));
    const DeepSeekV4Config model(loader.getModel());
    constexpr int width = 3, maxRows = 5, context = 256;
    const auto archive = deepSeekV4ArchiveGeometry(model, context);
    const DeepSeekV4VerifierWorkspace layout(archive, {device, maxRows, model.heads(), model.headDim(), model.indexerTopK()});
    constexpr auto which = DeepSeekV4PendingBank::AttentionKV;
    // Choose an authentic compressed layer with an interior interval. The
    // first layer of this bank would not detect a dropped output byte offset.
    std::size_t layer = 0;
    const int ratio = csa ? 4 : 128;
    for (; layer < layout.bankLayout().layers(); ++layer)
        if (layout.pending(layer, which).view.offsetBytes && model.layer(static_cast<int>(layer)).ratio == ratio) break;
    ASSERT_LT(layer, layout.bankLayout().layers());
    const auto interval = layout.pending(layer, which);
    const auto cols = interval.view.rowBytes / sizeof(float);
    const auto &policy = model.layer(static_cast<int>(layer));
    ASSERT_EQ(policy.ratio, ratio);
    ASSERT_EQ(cols, static_cast<std::size_t>((csa ? 2 : 1) * model.headDim()));
    const auto hidden = static_cast<std::size_t>(model.hidden());
    ASSERT_GE(recorded.size(), 8u);
    for (const auto &row : recorded) ASSERT_EQ(row.size(), hidden);
    const auto suffix = std::string(verifierCarryProjectionSuffix(which));
    const auto name = "blk." + std::to_string(layer) + "." + suffix;
    const auto *meta = loader.getModel().findTensor(name);
    ASSERT_NE(meta, nullptr);
    ASSERT_EQ(meta->dimensions, (std::vector<std::size_t>{cols, hidden}));
    constexpr auto normalized = BufferId::NORMALIZED;
    constexpr auto control = deepseek4::DSV4_COMP_KV;
    constexpr auto frontierId = deepseek4::DSPARK_POSITIONS;
    constexpr auto queryId = deepseek4::DSV4_Q, outputId = deepseek4::DSV4_ATTN, keyId = BufferId::K_PROJ;
    constexpr auto rawId = deepseek4::DSV4_RAW_RING, compPoolId = deepseek4::DSV4_COMP_POOL;
    constexpr auto carryKVId = deepseek4::DSV4_COMP_RING_KV, carryScoreId = deepseek4::DSV4_COMP_RING_SCORE;
    constexpr auto scoreId = deepseek4::DSV4_COMP_SCORE, serialPartialId = deepseek4::DSV4_ATTN_PARTIAL;
    constexpr auto lowQId = deepseek4::DSV4_QR, lowOutId = deepseek4::DSV4_OA, projectedId = BufferId::ATTN_PROJ;
    constexpr auto idxQueryId = deepseek4::DSV4_IDX_Q, idxWeightsId = deepseek4::DSV4_IDX_W;
    constexpr auto idxKVId = deepseek4::DSV4_IDX_KV, idxGateId = deepseek4::DSV4_IDX_SCORE;
    constexpr auto idxCarryKVId = deepseek4::DSV4_IDX_RING_KV, idxCarryScoreId = deepseek4::DSV4_IDX_RING_SCORE;
    constexpr auto idxPoolId = deepseek4::DSV4_IDX_POOL, idxScoresId = deepseek4::DSV4_IDX_SCORES, serialIDs = deepseek4::DSV4_IDX_SELECTED;
    const PackedKVEntryFormat format{model.headDim(), model.ropeDim()};
    const CompressorGeometry compression{policy.ratio, model.headDim(), context / policy.ratio, CompressedStream::Attention, model.ropeDim()};
    const PackedIndexerKeyFormat idxFormat{model.indexerHeadDim()};
    const CompressorGeometry idxCompression{4, model.indexerHeadDim(), context / 4, CompressedStream::Indexer, model.ropeDim()};
    const auto queryCols = static_cast<std::size_t>(model.heads()) * model.headDim();
    const auto lowOutCols = static_cast<std::size_t>(model.outputLoraRank()) * model.outputGroups();
    const auto terminalCols = projected ? hidden : queryCols;
    const auto terminalID = projected ? projectedId : outputId;
    const auto idxQueryCols = static_cast<std::size_t>(model.indexerHeads()) * model.indexerHeadDim();
    const auto f32 = BufferTensorType::FP32, i32 = BufferTensorType::INT32;
    std::vector<GraphArenaStorageEntry> roots(layout.entries().begin(), layout.entries().end());
    roots.push_back({normalized, {.name = deepseek4::bufferIdName(normalized), .role = BufferRole::INPUT,
        .shape = {maxRows, hidden}, .tensor_type = BufferTensorType::FP32, .device = device}});
    roots.push_back({control, {.name = deepseek4::bufferIdName(control), .role = BufferRole::OUTPUT,
        .shape = {1, cols}, .tensor_type = BufferTensorType::FP32, .device = device}});
    const auto root = [&](BufferId id, std::size_t rows, std::size_t columns, BufferTensorType type) {
        roots.push_back({id, {.name = deepseek4::bufferIdName(id), .role = BufferRole::INOUT,
            .shape = {rows, columns}, .tensor_type = type, .device = device}});
    };
    root(frontierId, 1, width, i32);
    const auto branches = model.hcMult();
    root(BufferId::HIDDEN_STATE, maxRows, branches*hidden, f32);
    root(deepseek4::DSV4_HC_MIXES, maxRows, (2+branches)*branches, f32);
    root(deepseek4::DSV4_HC_POST, maxRows, branches, f32);
    root(deepseek4::DSV4_HC_COMB, maxRows, branches*branches, f32);
    if (joinedAttention)
    {
        root(queryId, maxRows, queryCols, f32);
        root(keyId, maxRows, model.headDim(), f32);
        root(outputId, maxRows, queryCols, f32);
        root(rawId, archive.window, format.entryWords(), i32);
        root(compPoolId, compression.poolRows, format.entryWords(), i32);
        root(carryKVId, compression.stateRows(), cols, f32);
        root(carryScoreId, compression.stateRows(), cols, f32);
        root(scoreId, 1, cols, f32);
        if (device.is_cuda()) root(serialPartialId, 1, quoteCUDADeepSeekV4VerifierSparsePartialFloats(1, model.heads(), model.headDim()), f32);
        if (projected)
        {
            root(lowQId, maxRows, model.qLoraRank(), f32);
            root(lowOutId, maxRows, lowOutCols, f32);
            root(projectedId, maxRows, hidden, f32);
        }
        if (csa)
        {
            root(idxQueryId, maxRows, idxQueryCols, f32);
            root(idxWeightsId, maxRows, model.indexerHeads(), f32);
            root(idxKVId, 1, idxCompression.projectionWidth(), f32);
            root(idxGateId, 1, idxCompression.projectionWidth(), f32);
            root(idxCarryKVId, idxCompression.stateRows(), idxCompression.projectionWidth(), f32);
            root(idxCarryScoreId, idxCompression.stateRows(), idxCompression.projectionWidth(), f32);
            root(idxPoolId, idxCompression.poolRows, idxFormat.entryWords(), i32);
            root(serialIDs, 1, model.indexerTopK(), i32);
            if (device.is_cuda()) root(idxScoresId, 1, idxCompression.poolRows, f32);
        }
    }
    // Bounded fixture reserves only the original weight, materialized arena
    // roots and the existing WorkspaceAllocator's named graph budget.
    constexpr std::size_t MiB = 1024 * 1024;
    const PhysicalMemoryResource participant{.world_rank = 0, .device = device,
        .total_bytes = 1024 * MiB, .admission_available_bytes = 1024 * MiB};
    const PhysicalMemoryResource host{.world_rank = 0, .device = DeviceId::cpu(),
        .total_bytes = 1024 * MiB, .admission_available_bytes = 1024 * MiB};
    const auto source = NativeContextPreparation::create(std::array{host, participant}, 0, std::array{device});
    struct Retire {
        NativeContextPreparation &source;
        bool admitted = false;
        ~Retire() { if (admitted) source.retireReleasedContexts(); else source.retireUnadmitted(); }
    } retire{*source};
    const auto permit = source->acquire(device);
    source->freezeForPlanning();
    PhysicalMemoryPlanBuilder plan(source->mandatoryBOM());
    constexpr auto arenaOwner = PhysicalMemoryOwner::ActivationArena;
    for (const auto &r : roots)
        plan.add(participant, arenaOwner, device.is_cpu()
            ? CPUTensorStorageDeclaration::fromDescriptor(r.descriptor, arenaOwner).physicalBytes()
            : r.descriptor.sizeBytes());
    plan.add(participant, PhysicalMemoryOwner::PrimaryModelWeights, 128 * MiB)
        .add(participant, PhysicalMemoryOwner::ExecutionWorkspace, 128 * MiB)
        .add(participant, PhysicalMemoryOwner::WeightLoadStaging, 128 * MiB);
    if (device.is_gpu()) plan.add(host, PhysicalMemoryOwner::WeightLoadStaging, 128 * MiB);
    source->admitFinal(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()));
    retire.admitted = true;
    auto memory = source->memory();
    const ModelContextId id{805783};
    WeightPlan weights({.mode = WeightInferenceMode::SingleDevice, .model_id = id, .devices = {device}});
    weights.add({.canonical_name = name, .source_name = name, .role = inferWeightRole(name), .layer = static_cast<int>(layer),
        .target_device = device, .lookup_device = DeviceId::cpu(), .bypass_tensor_parallel = true,
        .expected_prepared_kind = device.is_cuda() ? PreparedWeightKind::CudaInt8PackedGemm : PreparedWeightKind::CpuPackedGemm});
    if (joinedAttention)
    {
        std::vector<std::string> sources{"attn_compressor_gate.weight", "attn_compressor_ape.weight",
            "attn_compressor_norm.weight", "attn_sinks.weight", "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight", "attn_norm.weight"};
        if (csa) sources.insert(sources.end(), {"indexer_compressor_kv.weight", "indexer_compressor_gate.weight",
            "indexer_compressor_ape.weight", "indexer_compressor_norm.weight"});
        if (projected) sources.insert(sources.end(), {"attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight", "attn_kv.weight",
            "attn_kv_a_norm.weight", "attn_output_a.weight", "attn_output_b.weight"});
        if (projected && csa) sources.insert(sources.end(), {"indexer.attn_q_b.weight", "indexer.proj.weight"});
        for (const auto &source : sources)
        {
            const auto canonical = "blk." + std::to_string(layer) + "." + source;
            const bool gemm = source == "hc_attn_fn.weight" || source.ends_with("_gate.weight") || source.ends_with("_kv.weight") ||
                source == "attn_q_a.weight" || source == "attn_q_b.weight" || source == "attn_output_b.weight" ||
                source == "indexer.attn_q_b.weight" || source == "indexer.proj.weight";
            const auto kind = gemm ? (device.is_cpu() ? PreparedWeightKind::CpuPackedGemm : PreparedWeightKind::CudaInt8PackedGemm)
                : device.is_cpu() ? PreparedWeightKind::CPUResidentTensor : PreparedWeightKind::None;
            weights.add({.canonical_name = canonical, .source_name = canonical, .role = inferWeightRole(canonical),
                .layer = static_cast<int>(layer), .target_device = device, .lookup_device = gemm ? DeviceId::cpu() : device,
                .bypass_tensor_parallel = true,
                .host_policy = device.is_cpu() ? WeightHostPolicy::RequiredForCPUExecution : WeightHostPolicy::RequiredUntilGraphMaterialized,
                .expected_prepared_kind = kind});
        }
    }
    auto store = std::make_shared<PreparedWeightStore>(id);
    WeightManager manager(loader);
    manager.setWeightShardingConfig(WeightShardingConfig{});
    manager.installPhysicalMemoryAuthority(memory);
    manager.setPreparedWeightStore(store);
    const auto frozen = manager.materialize(weights);
    ASSERT_TRUE(manager.prepareWeightsForDevice(frozen, device, false));
    const auto &weight = frozen.layer(static_cast<int>(layer), suffix);
    const auto layerWeights = loadDeepSeekV4LayerWeights([&](const std::string &name) { return frozen.optionalLayer(static_cast<int>(layer), name); });
    auto ctx = IDeviceContext::create(device, 1);
    ASSERT_NE(ctx, nullptr);
    const auto run = [&](IWorkerGPUContext *worker) {
        void *stream = worker ? worker->defaultStream() : nullptr;
        struct StreamEnd
        {
            IBackend *backend;
            DeviceId device;
            void *stream;
            ~StreamEnd() { if (stream) backend->synchronizeStream(stream, device.ordinal); }
        };
        MPIContext mpi(0, 1);
        TensorFactory factory(mpi);
        BufferArena arena({.factory = &factory, .physical_memory_authority = memory});
        for (const auto &r : roots)
        {
            const auto dtype = r.descriptor.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32;
            auto allocation = TransferEngine::instance().admitGPUActivationRoot(r.descriptor.shape, dtype, permit, stream);
            ASSERT_TRUE(arena.registerExternalBuffer(r.id, std::move(allocation)));
        }
        ASSERT_TRUE(arena.allocate());
        const auto tensor = [&](BufferId buffer) -> TensorBase & { return dynamic_cast<TensorBase &>(*arena.getTensor(buffer)); };
        const auto raw = layout.pending(layer, DeepSeekV4PendingBank::Raw);
        const auto floatView = [&](BufferId id, std::size_t bytes = 0) { return FloatBinding(tensor(id), id, bytes); };
        const auto intView = [&](BufferId id) { return IntBinding(tensor(id), id); };
        const auto original = [&](BufferId id) { return DeepSeekV4AuxiliaryState::Bank{&tensor(id), id, 0}; };
        // The tiny tape projects width H = headDim; this replay authenticates
        // typed pack wiring with the frozen rows, not query/KV graph numerics.
        ASSERT_EQ(static_cast<std::size_t>(format.headDim), hidden);
        const auto *frontier = static_cast<const std::int32_t *>(tensor(frontierId).gpu_data_ptr());
        constexpr auto trunk = BufferId::HIDDEN_STATE;
        constexpr auto mix = deepseek4::DSV4_HC_MIXES;
        constexpr auto post = deepseek4::DSV4_HC_POST;
        constexpr auto comb = deepseek4::DSV4_HC_COMB;
        const int hc = model.hcMult();
        auto build = [&](int live) {
            ComputeGraph graph;
            const auto &h = layerWeights.hc_attn;
            graph.addNode("mix", std::make_unique<GEMMStage>(GEMMStage::Params{
                .device_id = device, .A = &tensor(trunk), .B = h.fn->tensor, .C = &tensor(mix),
                .m = live, .n = (2+hc)*hc, .k = static_cast<int>(hidden)*hc, .a_buffer_id = trunk, .c_buffer_id = mix,
                .prepared_ref = h.fn->prepared, .prepared_store = store.get()}), device);
            using Ref = DeepSeekV4PrimitiveStage;
            graph.addNode("norm", std::make_unique<Ref>(Ref::Params{.device_id = device, .rows = {live, std::nullopt},
                .operation = Ref::HCRead{.hc = hc, .hidden = static_cast<int>(hidden), .normEps = model.normEps(),
                    .hcEps = model.hcEps(), .outputEps = model.normEps(), .sinkhornIters = model.sinkhornIters(),
                    .trunk = floatView(trunk), .mixes = floatView(mix), .scale = ImmutableWeightBinding(*h.scale->tensor),
                    .base = ImmutableWeightBinding(*h.base->tensor),
                    .gain = ImmutableWeightBinding(*frozen.optionalLayer(static_cast<int>(layer), "attn_norm.weight")->tensor),
                    .output = floatView(normalized), .post = floatView(post), .comb = floatView(comb)}}), device);
            graph.addDependency("norm", "mix");
            const DeepSeekV4AuxiliaryState::Layer durable{static_cast<int>(layer), original(rawId), original(carryKVId),
                original(carryScoreId), original(compPoolId)};
            const auto committed = DeepSeekV4AuxiliaryState::ReadLayer::from(durable, layer);
            const auto edges = appendDeepSeekV4VerifierAttentionLayer(graph, arena, layout, model, static_cast<int>(layer), layer,
                committed, layerWeights, *store, live, {device, frontier, 1}, {device, frontier, static_cast<std::size_t>(live)},
                {normalized, lowQId, queryId, keyId, idxQueryId, idxWeightsId, outputId, lowOutId, projectedId}, "norm");
            EXPECT_FALSE(graph.getNode("mix"));
            joinDeepSeekV4VerifierFirstHalf(graph, device, live, edges);
            EXPECT_EQ(graph.getExecutionOrder(), std::vector<std::string>{edges.output}) << "one stage holds the whole first half";
            graph.setTerminalNode(edges.output);
            return graph;
        };
        auto grouped = build(width), smaller = build(1);
        using W = WorkspaceGraphParticipantRole;
        std::vector<WorkspaceGraphParticipant> members{{.graph = &smaller, .role = W::Decode}};
        WorkspaceAllocator workspace(memory);
        ASSERT_TRUE(workspace.allocateForGraphFamily(grouped, W::GroupedVerifier, members,
            {.max_seq_len = width, .serial_family_max_rows = width, .serial_family_max_compact_rows = width,
             .n_heads = model.heads(), .head_dim = model.headDim(), .d_model = model.hidden(),
             .graph_family_policy = WorkspaceGraphFamilyPolicy::SerialDeviceFamilyLargestParticipant}));
        const auto upload = [&]<class T>(BufferId buffer, const std::vector<T> &values) {
            const auto bytes = values.size() * sizeof(T);
            if (worker)
            {
                if (!backend->hostToDeviceOnStream(tensor(buffer).gpu_data_ptr(), values.data(), bytes, device.ordinal, stream))
                    throw std::runtime_error("prepared verifier projection fixture upload failed");
            }
            else std::memcpy(tensor(buffer).raw_mutable_data(), values.data(), bytes);
            arena.markWritten(buffer, device, stream);
        };
        const auto observe = [&]<class T>(BufferId buffer, std::span<T> out) {
            if (worker)
            {
                if (!backend->deviceToHostOnStream(out.data(), tensor(buffer).gpu_data_ptr(), out.size_bytes(), device.ordinal, stream) ||
                    !backend->synchronizeStream(stream, device.ordinal))
                    throw std::runtime_error("prepared verifier projection fixture readback failed");
            }
            else std::memcpy(out.data(), tensor(buffer).raw_data(), out.size_bytes());
        };
        constexpr float poison = 6331.5f;
        const std::vector<float> guards(tensor(interval.root).size_bytes()/sizeof(float), poison);
        std::vector<float> actual(guards.size());

        const StreamEnd join{backend, device, stream};
        DeviceGraphExecutor executor;
        executor.setArena(&arena);
        std::vector<float> state(compression.stateRows()*cols, 0.f);
        std::vector<std::uint8_t> ring(archive.window*format.entryBytes()), pool(compression.poolRows*format.entryBytes());
        for (std::size_t i = 0; i < ring.size()/format.entryBytes(); ++i)
            qat::packKVEntry(format, recorded[i%recorded.size()].data(), ring.data()+i*format.entryBytes());
        for (std::size_t i = 0; i < pool.size()/format.entryBytes(); ++i)
            qat::packKVEntry(format, recorded[i%recorded.size()].data(), pool.data()+i*format.entryBytes());
        std::vector<float> input(maxRows*hc*hidden);
        for (int i = 0; i < maxRows*hc; ++i)
            std::ranges::copy(recorded[i%recorded.size()], input.begin()+i*hidden);
        const std::vector<std::int32_t> coordinates{127,128,129};
        const auto reset = [&] {
            upload(trunk, input); upload(frontierId, coordinates); upload(rawId, ring); upload(compPoolId, pool);
            upload(carryKVId, state); upload(carryScoreId, state); upload(interval.root, guards);
        };
        reset();
        auto g = worker->createGraphCapture(stream), one = worker->createGraphCapture(stream);
        ASSERT_TRUE(g && one);
        ASSERT_TRUE(executor.captureRetainedGraphFragment(grouped, ctx.get(), g.get(), "grouped verifier ingress"));
        ASSERT_TRUE(executor.captureRetainedGraphFragment(smaller, ctx.get(), one.get(), "singleton verifier ingress"));
        EXPECT_EQ(g->computeNodeCount(), 1u);
        EXPECT_EQ(one->computeNodeCount(), 1u);
        ASSERT_TRUE(g->instantiate() && one->instantiate());
        std::vector<float> first, firstOutput, actualOutput(maxRows * terminalCols);
        for (auto *capture : {g.get(), one.get(), g.get()})
        {
            reset(); ASSERT_TRUE(capture->launch()); observe(interval.root, std::span(actual));
            auto old = ring; observe(rawId, std::span(old)); EXPECT_EQ(ring, old);
            const auto start = interval.view.offsetBytes/sizeof(float);
            EXPECT_NE(actual[start], poison);
            observe(terminalID, std::span(actualOutput));
            ASSERT_TRUE(std::isfinite(actualOutput[0]));
            if (capture == one.get())
            {
                EXPECT_EQ(std::memcmp(first.data()+start, actual.data()+start, cols*sizeof(float)), 0);
                EXPECT_EQ(std::memcmp(firstOutput.data(), actualOutput.data(), terminalCols*sizeof(float)), 0);
            }
            else if (first.empty()) { first = actual; firstOutput = actualOutput; }
            else {
                EXPECT_EQ(first, actual);
                EXPECT_EQ(std::memcmp(firstOutput.data(), actualOutput.data(), width*terminalCols*sizeof(float)), 0);
            }
        }
    };
    permit.worker()->submitAndWait([&] { run(permit.worker().get()); });
}
} // namespace
TEST(CUDADeepSeekV4VerifierIngressGraphReplay, RecordedTrunkPreservesPendingProjection)
{
    verifyIngress();
}
} // namespace llaminar2::test
