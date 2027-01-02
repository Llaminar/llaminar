/**
 * @file Test__DeepSeekV4CUDAShardReplay.cpp
 * @brief Replay frozen DSV4-Flash projection operands on one physical CUDA GPU.
 *
 * Only one logical participant's weights, prepared engines and workspace are
 * ever live. Nonlocal metadata coordinates are not initialized, and this test
 * grants no collective or distributed inference capability. The original GGUF
 * axes and all input/output widths are the Flash attention shapes, not a smaller
 * unrelated model. The checked-in replay recipe v1 deterministically expands
 * exact Q8_0 blocks and FP32 input rows; no model download is involved.
 */
#include "utils/DeepSeekV4TensorParallelFixture.h"
#include "backends/BackendManager.h"
#include "backends/cuda/CUDAGraphCapture.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/cuda/gemm/CUDAQuantisedGemmWorkspaceContract.h"
#include "kernels/cuda/moe/CUDAShardedFFNFold.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "loaders/GPUVramPreflight.h"
#include "loaders/PreparedWeightStore.h"
#include "loaders/WeightManager.h"
#include "models/deepseek4/DeepSeekV4PlanningGeometry.h"
#include "models/deepseek4/DeepSeekV4Schema.h"
#include "models/deepseek4/DeepSeekV4TensorParallelGeometry.h"
#include "planning/ModelMemoryProfile.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "planning/WeightMemoryEstimator.h"
#include "planning/WeightShardGeometry.h"
#include "tensors/TensorClasses.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "transfer/TransferEngine.h"
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
constexpr std::array<DeepSeekV4FixtureOperand, 4> kSources{{
    {kDSV4Query,GGUFTensorType::Q8_0}, {kDSV4Grouped,GGUFTensorType::Q8_0},
    {kDSV4Output,GGUFTensorType::Q8_0}, {kDSV4Sinks,GGUFTensorType::F32}}};
constexpr int kDegree = 3;
constexpr int kCapacityRows = 20; // Deliberately larger than one grouped CUDA row tile.
constexpr std::array<int, 3> kGroupFirst{0,3,6}, kGroupCount{3,3,2};
constexpr float kGuard = 9876.5f;
constexpr std::array<int, 4> kRowRecipe{17,56,89,101};

/** @brief Report a named native failure without losing the originating status. */
void checkCUDA(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

/** @brief Own the exact producer stream, which outlives every replay executable. */
struct ReplayStream
{
    cudaStream_t handle = nullptr;
    ReplayStream() { checkCUDA(cudaStreamCreateWithFlags(&handle,cudaStreamNonBlocking),"create replay stream"); }
    ~ReplayStream() { if (handle) (void)cudaStreamDestroy(handle); }
    ReplayStream(const ReplayStream &) = delete;
    ReplayStream &operator=(const ReplayStream &) = delete;
};

/** @brief Own a flat retained native projection and retire it before its operands. */
struct ReplayGraph
{
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    ReplayGraph() = default;
    ReplayGraph(const ReplayGraph &) = delete;
    ReplayGraph &operator=(const ReplayGraph &) = delete;
    ~ReplayGraph()
    {
        if (executable) (void)cudaGraphExecDestroy(executable);
        if (graph) (void)cudaGraphDestroy(graph);
    }

    /** @brief Capture actual production launches; a failed submission cannot leave the stream recording. */
    template<class Launch> void capture(cudaStream_t stream, Launch &&launch)
    {
        checkCUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"begin projection capture");
        try { launch(); }
        catch (...) { (void)cudaStreamEndCapture(stream,&graph); throw; }
        checkCUDA(cudaStreamEndCapture(stream,&graph),"end projection capture");
        checkCUDA(cudaGraphInstantiate(&executable,graph,0),"instantiate projection replay");
    }
};

/** @return Replay v1 original activation, with exact 1/128 Q8 activation scale in every K32 block. */
float activation(int row, int column) noexcept
{
    if (column % 32 == 0) return 127.f / 128.f;
    return float((kRowRecipe[size_t(row) % kRowRecipe.size()] + 3*column + (column >> 5)) % 15 - 7) / 128.f;
}

/**
 * @return Independent original-matrix reference over exactly the requested K range.
 * @details Read each element by its original source coordinates without using
 * the production slicer, packed engine, CUDA tiling or prepared planes. Using
 * FP64 here is an oracle, not the TP reduction order.
 */
float originalDot(int row, int n, int inputColumn, int weightColumn, int k)
{
    double sum = 0;
    for (int c = 0; c < k; ++c)
        sum += double(activation(row,inputColumn+c)) * DeepSeekV4TensorParallelFile::q8Value(n,weightColumn+c);
    return static_cast<float>(sum);
}

/** @brief Assert and emit the exact native kernel list from the captured production call. */
void checkLaunches(cudaGraph_t graph, bool grouped, int groups, int m, int n, int k)
{
    size_t count = 0;
    checkCUDA(cudaGraphGetNodes(graph,nullptr,&count),"count replay nodes");
    ASSERT_GT(count,0u);
    std::vector<cudaGraphNode_t> nodes(count);
    checkCUDA(cudaGraphGetNodes(graph,nodes.data(),&count),"list replay nodes");
    bool native = false;
    for (const auto node : nodes)
    {
        cudaGraphNodeType type;
        checkCUDA(cudaGraphNodeGetType(node,&type),"read replay node type");
        ASSERT_EQ(type,cudaGraphNodeTypeKernel) << "projection graph must not allocate, transfer, or synchronize";
        cudaKernelNodeParams params{};
        checkCUDA(cudaGraphKernelNodeGetParams(node,&params),"read replay launch parameters");
        const char *symbol = nullptr;
        checkCUDA(cudaFuncGetName(&symbol,params.func),"resolve production replay kernel");
        const auto name = std::string_view(symbol);
        std::cout << "dsv4-tp replay v1 M=" << m << " N=" << n << " K=" << k << " grid=" << params.gridDim.x
                  << ',' << params.gridDim.y << ',' << params.gridDim.z << " block=" << params.blockDim.x << ' ' << name << '\n';
        if (grouped)
        {
            EXPECT_NE(name.find("groupedProjectionKernel"),std::string_view::npos);
            EXPECT_EQ(count,1u);
            EXPECT_EQ(params.gridDim.x,unsigned(groups*32)); // release R1024, 32 outputs per CTA
            EXPECT_EQ(params.gridDim.y,1u); // one active row tile, not the row capacity
            native = true;
        }
        else if (name.find("nativeQuantised") != std::string_view::npos ||
                 name.find("NativeQuantised") != std::string_view::npos)
            native = true;
    }
    EXPECT_TRUE(native) << "projection must reach the native production kernel family";
}

/** @brief Capture/replay exact live rows, verify untouched tail and compare original-source arithmetic. */
template<class Launch, class Reference>
void project(cudaStream_t stream, DeviceId device, int m, int n, int k, int inputOffset,
             int grouped, Launch &&launch, Reference &&reference, std::vector<float> *partials = nullptr)
{
    const int inputWidth = grouped ? grouped*k : k;
    FP32Tensor input({size_t(kCapacityRows),size_t(inputWidth)},DeviceId::cpu());
    FP32Tensor output({size_t(kCapacityRows),size_t(n)},DeviceId::cpu());
    auto *stimulus = input.mutable_data();
    for (int r = 0; r < kCapacityRows; ++r)
        for (int c = 0; c < inputWidth; ++c) stimulus[r*inputWidth+c] = activation(r,inputOffset+c);
    std::fill_n(output.mutable_data(),size_t(kCapacityRows)*n,kGuard);
    TransferEngine::prepareDeviceInput(&input,device,stream);
    // Import the guard into the test output allocation before recording.
    TransferEngine::prepareDeviceInput(&output,device,stream);
    ASSERT_NE(input.gpu_data_ptr(),nullptr);
    ASSERT_NE(output.gpu_data_ptr(),nullptr);
    // Bind the retained backend's lazy setup before recording. The replay
    // always resets output, so a warm-up write cannot satisfy the oracle.
    launch(input,output);
    TransferEngine::requireDeviceInput(&input,device,stream);
    GraphCaptureDependencyLedger ledger(device,stream,{{.stage_identity=&output,
        .stage_name="DeepSeek-V4 shard replay projection",.external_inputs={&input},.outputs={&output}}},
        "DeepSeek-V4 shard replay");
    ReplayGraph graph;
    graph.capture(stream,[&] {
        GraphCaptureGuard guard(&ledger);
        ScopedGraphCaptureStage stage(&output,stream);
        launch(input,output);
        stage.complete();
    });
    checkLaunches(graph.graph,grouped != 0,grouped,m,n,k);
    const std::vector<float> reset(size_t(kCapacityRows)*n,kGuard);
    std::vector<float> previous, observed(reset.size()), expected(size_t(m)*n);
    for (int r = 0; r < m; ++r)
        for (int c = 0; c < n; ++c) expected[r*n+c] = reference(r,c);
    for (int replay = 0; replay < 2; ++replay)
    {
        // Reset the complete destination on the same stream outside the graph.
        // Stale output cannot make a missing write on the second replay pass.
        checkCUDA(cudaMemcpyAsync(output.gpu_data_ptr(),reset.data(),reset.size()*sizeof(float),
            cudaMemcpyHostToDevice,stream),"restore recorded destination state");
        checkCUDA(cudaGraphLaunch(graph.executable,stream),"launch retained projection");
        checkCUDA(cudaMemcpyAsync(observed.data(),output.gpu_data_ptr(),observed.size()*sizeof(float),
            cudaMemcpyDeviceToHost,stream),"observe guarded replay output");
        checkCUDA(cudaStreamSynchronize(stream),"observe terminal replay completion");
        float maxError = 0.f;
        for (size_t i = 0; i < expected.size(); ++i)
        {
            ASSERT_TRUE(std::isfinite(observed[i]));
            maxError = std::max(maxError,std::abs(observed[i]-expected[i]));
        }
        EXPECT_LE(maxError,2e-5f); // permits a different floating block reduction tree
        for (size_t i = expected.size(); i < observed.size(); ++i) ASSERT_EQ(observed[i],kGuard) << i;
        if (replay) EXPECT_EQ(std::memcmp(previous.data(),observed.data(),observed.size()*sizeof(float)),0);
        previous = observed;
    }
    if (partials) partials->assign(observed.begin(),observed.begin()+size_t(m)*n);
}
} // namespace

TEST(DeepSeekV4CUDAShardReplay, FlashWidthOriginalProjectionsOnOnePhysicalGPU)
{
    const DeviceId device = DeviceId::cuda(0);
    cudaDeviceProp hardware{};
    checkCUDA(cudaSetDevice(0),"select actual replay device");
    checkCUDA(cudaGetDeviceProperties(&hardware,0),"observe actual replay device");
    size_t available = 0, total = 0;
    checkCUDA(cudaMemGetInfo(&available,&total),"observe replay VRAM");
    ASSERT_GE(available,512u<<20);
    std::cout << "device=" << hardware.name << " sm_" << hardware.major << hardware.minor
              << " available_bytes=" << available << " total_bytes=" << total << '\n';
    ASSERT_NE(getBackendFor(device),nullptr);
    ReplayStream stream;
    const DeepSeekV4TensorParallelFile file(kDSV4FlashWidths,kSources);
    ModelLoader loader;
    ASSERT_TRUE(loader.loadModel(file.path()));
    auto profile = ModelMemoryProfile::fromGGUF(*loader.ggufDirectory());
    std::erase_if(profile.tensors,[](const auto &t) {
        return std::none_of(kSources.begin(),kSources.end(),[&](const auto &s) { return s.name == t.name; });
    });
    auto dsv4 = deepseek4::createCUDADeepSeekV4Kernels();
    ASSERT_TRUE(dsv4);
    const auto geometry = DeepSeekV4TensorParallelGeometry::partition(*deepseek4::memoryGeometry(profile),kDegree);
    std::array<std::vector<float>,kDegree> partials;
    for (int rank = 0; rank < kDegree; ++rank)
    {
        SCOPED_TRACE("serial projection participant " + std::to_string(rank));
        // Metadata-only endpoints complete the fixture's original partition.
        // The executing coordinate is always bound to the real cuda:0.
        std::vector<DeviceId> declaration{device,DeviceId::cuda(1),DeviceId::cuda(2)};
        std::swap(declaration[0],declaration[rank]);
        auto tp = std::make_shared<TensorParallelConfig>(geometry.bindParticipants(declaration,2048,129280));
        const auto &assignment = tp->forRank(rank);
        const auto quote = WeightMemoryEstimator::estimate(profile,device,rank,kDegree,1,1,{},assignment,
            WeightComponentScope::LayersOnly);
        WeightShardGeometryResolver shapes(profile,device,rank,kDegree,assignment);
        size_t maximumSource = 0;
        WorkspaceRequirements workspaceRequirements;
        for (const auto &t : profile.tensors)
        {
            const auto shape = shapes.resolve(t);
            ASSERT_TRUE(shape.nativeWindow());
            maximumSource = std::max(maximumSource,shape.nativeWindow()->nativeBytes());
            if (t.name == kDSV4Query || t.name == kDSV4Output)
            {
                ASSERT_TRUE(shape.matrix());
                constexpr auto codebook = canonicalDeviceVnniCodebookId(native_quantised_formats::Q8_0);
                for (const int m : {1,3})
                    workspaceRequirements.merge(cuda::quantized_gemm_workspace::projectionRequirements(m,
                        int(shape.matrix()->rows),int(shape.matrix()->columns),0,
                        cuda::quantized_gemm_workspace::NativeCodebooks{codebook,codebook}));
            }
        }
        const auto staging = resolveGPUWeightLoadMemoryGeometry(maximumSource,configuredGPUWeightLoadMemoryPolicy());
        const PhysicalMemoryResource gpu{.world_rank=0,.device=device,.total_bytes=total,.admission_available_bytes=available};
        const PhysicalMemoryResource host{.world_rank=0,.device=DeviceId::cpu(),
            .total_bytes=512u<<20,.admission_available_bytes=512u<<20};
        PhysicalMemoryPlanBuilder planBytes;
        planBytes.add(gpu,PhysicalMemoryOwner::PrimaryModelWeights,quote.device_bytes)
            .add(gpu,PhysicalMemoryOwner::ExecutionWorkspace,workspaceRequirements.total_bytes_with_alignment())
            .add(gpu,PhysicalMemoryOwner::WeightLoadStaging,staging.staging_bytes)
            .add(host,PhysicalMemoryOwner::WeightLoadStaging,staging.host_staging_bytes);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(planBytes.build()),0);
        constexpr auto primary = PhysicalMemoryOwner::PrimaryModelWeights;
        constexpr auto allocation = PhysicalMemoryMaterializationKind::NewAllocation;
        std::weak_ptr<ITensorGemm> retiredEngine;
        {
            WeightManager manager(loader);
            auto store = std::make_shared<PreparedWeightStore>(ModelContextId{71000u + unsigned(rank)});
            manager.setPreparedWeightStore(store);
            manager.setWeightShardingConfig(DeepSeekV4SchemaFactory().getWeightShardingConfig());
            manager.setTensorParallelConfig(tp);
            manager.installPhysicalMemoryAuthority(authority);
            InferenceStrategy strategy;
            strategy.mode = WeightInferenceMode::LocalTP;
            strategy.model_id = store->modelId();
            strategy.devices = {device};
            strategy.tp_degree = kDegree;
            WeightPlan plan(strategy);
            for (const auto &s : kSources)
            {
                WeightRequirement use;
                use.canonical_name = s.name;
                use.target_device = device;
                use.lookup_device = device;
                use.layer = 1;
                use.tp_domain = 0;
                use.tp_rank_or_device_index = rank;
                plan.add(std::move(use));
            }
            const auto frozen = manager.materialize(plan);
            ASSERT_EQ(frozen.bindings().size(),kSources.size());
            ASSERT_TRUE(manager.prepareWeightsForDevice(frozen,device,false));
            EXPECT_EQ(authority->claimedBytes(device,primary,allocation),quote.device_bytes);
            EXPECT_EQ(authority->claimedBytes(device,PhysicalMemoryOwner::WeightLoadStaging,allocation),0u);
            EXPECT_EQ(authority->claimedBytes(device,PhysicalMemoryOwner::LocalCollective,allocation),0u);
            DeviceWorkspaceManager workspace(device,workspaceRequirements.total_bytes_with_alignment(),authority);
            ASSERT_TRUE(workspace.allocate(workspaceRequirements));
            for (const auto &binding : frozen.bindings())
            {
                ASSERT_EQ(binding.identity.tp_rank_or_device_index,rank);
                ASSERT_EQ(binding.identity.model_id,store->modelId());
                const int groups = kGroupCount[rank], first = kGroupFirst[rank];
                if (binding.identity.canonical_name == kDSV4Sinks)
                {
                    TransferEngine::requireDeviceInput(binding.tensor,device,stream.handle);
                    ASSERT_NE(binding.tensor->gpu_data_ptr(),nullptr);
                    ASSERT_EQ(binding.tensor->shape(),std::vector<size_t>{size_t(groups*8)});
                    std::vector<float> sinks(groups*8);
                    checkCUDA(cudaMemcpyAsync(sinks.data(),binding.tensor->gpu_data_ptr(),sinks.size()*sizeof(float),
                        cudaMemcpyDeviceToHost,stream.handle),"observe only the assigned sinks");
                    checkCUDA(cudaStreamSynchronize(stream.handle),"observe sink upload completion");
                    for (int h = 0; h < groups*8; ++h)
                        EXPECT_EQ(sinks[h],float(int((7*(first*8+h))%29)-14)/128.f);
                    continue;
                }
                if (binding.identity.canonical_name == kDSV4Grouped)
                {
                    TransferEngine::requireDeviceInput(binding.tensor,device,stream.handle);
                    ASSERT_NE(binding.tensor->gpu_data_ptr(),nullptr);
                    for (int m : {3,1}) project(stream.handle,device,m,groups*1024,4096,first*4096,groups,
                        [&](FP32Tensor &x,FP32Tensor &y) {
                            dsv4->groupedProjection({{m,nullptr},groups,1024,4096,deepseek4::WeightFormat::Q8_0,
                                binding.tensor->gpu_data_ptr(),static_cast<const float *>(x.gpu_data_ptr()),
                                static_cast<float *>(y.gpu_data_ptr())},stream.handle);
                            TransferEngine::publishDeviceWrite(&y,device,stream.handle);
                        },[&](int row,int column) {
                            return originalDot(row,first*1024+column,(first+column/1024)*4096,0,4096);
                        });
                    continue;
                }
                const bool query = binding.identity.canonical_name == kDSV4Query;
                ASSERT_EQ(binding.identity.derivation,query ? WeightDerivationKind::RowSlice : WeightDerivationKind::ColumnSlice);
                ASSERT_TRUE(binding.native_source);
                ASSERT_EQ(binding.tensor->raw_data(),nullptr) << "the GPU load ring owns the only native staging payload";
                ASSERT_EQ(binding.native_source->range.first_row,query ? first*4096 : 0);
                ASSERT_EQ(binding.native_source->range.first_column,query ? 0 : first*1024);
                const int n = query ? groups*4096 : 4096, k = query ? 1024 : groups*1024;
                const int columnStart = query ? 0 : first*1024;
                const auto ref = store->preparedRefForBinding(binding.binding_id,device);
                ASSERT_TRUE(ref);
                EXPECT_EQ(ref->binding_id,binding.binding_id);
                EXPECT_EQ(ref->model_id,store->modelId());
                EXPECT_EQ(ref->kind,PreparedWeightKind::CudaInt8PackedGemm);
                const auto retained = store->binding(*ref);
                ASSERT_TRUE(retained && retained->native_source == binding.native_source);
                EXPECT_EQ(retained->slice,binding.slice);
                EXPECT_EQ(retained->tensor_owner.get(),binding.tensor);
                auto engine = store->gemmKernelLifetime(*ref);
                ASSERT_TRUE(engine && engine->weights_converted());
                ASSERT_EQ(engine->get_n(),n); ASSERT_EQ(engine->get_k(),k);
                auto *consumer = dynamic_cast<IWorkspaceConsumer *>(engine.get());
                ASSERT_NE(consumer,nullptr);
                EXPECT_THROW(engine->setGPUStream(nullptr),std::invalid_argument);
                engine->setGPUStream(stream.handle);
                consumer->bindWorkspace(&workspace);
                for (int m : {1,3}) project(stream.handle,device,m,n,k,columnStart,0,
                    [&](FP32Tensor &x,FP32Tensor &y) {
                        if (!engine->multiply_tensor(&x,&y,m,n,k,true,1.f,0.f,nullptr,nullptr,0,&workspace))
                            throw std::runtime_error("Prepared projection rejected the authenticated CUDA shape");
                    },[&](int row,int column) {
                        return originalDot(row,query ? first*4096+column : column,columnStart,columnStart,k);
                    },!query && m == 3 ? &partials[rank] : nullptr);
                consumer->unbindWorkspace();
                engine->clearGPUStreamBinding();
                retiredEngine = engine;
            }
        }
        EXPECT_TRUE(retiredEngine.expired());
        EXPECT_EQ(authority->claimedBytes(device,primary,allocation),0u);
        EXPECT_EQ(authority->claimedBytes(device,PhysicalMemoryOwner::ExecutionWorkspace,allocation),0u);
    }
    // The prospective collective consumes exactly one hidden-width partial per
    // real token, not original weights or replicated storage. Combine those
    // partials in specified participant order, then use an error contract
    // against the full independent original-K dot (not cross-topology bytes).
    for (const auto &partial : partials) ASSERT_EQ(partial.size(),3*4096);
    for (int row = 0; row < 3; ++row)
        for (int c = 0; c < 4096; ++c)
        {
            float reduced = partials[0][row*4096+c];
            for (int participant = 1; participant < kDegree; ++participant) reduced += partials[participant][row*4096+c];
            ASSERT_NEAR(reduced,originalDot(row,c,0,0,8192),4e-5f) << row << ',' << c;
        }
}

/** @test The native fold preserves FP32 route order and skips stale physical suffixes on replay. */
TEST(DeepSeekV4CUDAShardReplay, UngatedSharedFoldUsesExactLiveRows)
{
    const auto device = DeviceId::cuda(0);
    checkCUDA(cudaSetDevice(0), "select original fold device");
    ASSERT_NE(getBackendFor(device), nullptr);
    ReplayStream stream;
    constexpr int capacity = 9, hidden = 259, top_k = 3;
    constexpr float guard = -22031.f;
    constexpr std::size_t elements = capacity * hidden;
    FP32Tensor routes({capacity * top_k, hidden}, DeviceId::cpu());
    FP32Tensor shared({capacity, hidden}, DeviceId::cpu());
    FP32Tensor routed({capacity, hidden}, DeviceId::cpu());
    FP32Tensor combined({capacity, hidden}, DeviceId::cpu());
    const auto source = routes.mutable_data();
    const auto shared_source = shared.mutable_data();
    for (int r = 0; r < capacity; ++r)
        for (int h = 0; h < hidden; ++h)
        {
            // Slot 1 rounds away in the first addition for odd columns.
            // Regrouping slots or bringing shared into the reduction changes this result.
            source[(r * top_k + 0) * hidden + h] = 0x1p24f;
            source[(r * top_k + 1) * hidden + h] = h % 2 ? 1.f : 2.f;
            source[(r * top_k + 2) * hidden + h] = -0x1p24f;
            shared_source[r * hidden + h] = float(r + h % 4) + 0.25f;
        }
    std::fill_n(routed.mutable_data(), elements, guard);
    std::fill_n(combined.mutable_data(), elements, guard);
    for (auto *tensor : std::array{&routes, &shared, &routed, &combined})
        TransferEngine::prepareDeviceInput(tensor, device, stream.handle);
    INT32Tensor live({1}, std::vector<std::int32_t>{0});
    TransferEngine::prepareDeviceInput(&live, device, stream.handle);
    auto *count = static_cast<std::int32_t *>(live.gpu_data_ptr());
    ASSERT_NE(count, nullptr);
    const cuda::moe::UngatedShardFold args{DeviceRowRange::deviceCounted(capacity, count), hidden, top_k,
        static_cast<const float *>(routes.gpu_data_ptr()), static_cast<const float *>(shared.gpu_data_ptr()),
        static_cast<float *>(routed.gpu_data_ptr()), static_cast<float *>(combined.gpu_data_ptr())};
    ASSERT_FALSE(cuda::moe::launchUngatedShardFold(args, nullptr));
    CUDAGraphCapture graph(stream.handle, 0);
    ASSERT_TRUE(graph.beginCapture());
    ASSERT_TRUE(cuda::moe::launchUngatedShardFold(args, stream.handle));
    ASSERT_TRUE(graph.endCapture());
    ASSERT_EQ(graph.computeNodeCount(), 2u);
    ASSERT_TRUE(graph.instantiate());
    EXPECT_EQ(graph.loweredLiveLaunchSiteCount(), 1u);
    const std::vector<float> guards(elements, guard);
    std::vector<float> actual_routed(elements), actual_combined(elements);
    for (const int active : {capacity, 3, 0, 1, capacity})
    {
        SCOPED_TRACE(active);
        for (float *dst : {args.routed, args.combined})
            checkCUDA(cudaMemcpyAsync(dst, guards.data(), elements * sizeof(float), cudaMemcpyHostToDevice, stream.handle),
                "restore inactive guard rows");
        checkCUDA(cudaMemcpyAsync(count, &active, sizeof(active), cudaMemcpyHostToDevice, stream.handle), "publish original live count");
        ASSERT_TRUE(graph.launch());
        checkCUDA(cudaMemcpyAsync(actual_routed.data(), args.routed, elements * sizeof(float), cudaMemcpyDeviceToHost, stream.handle), "observe routed fold");
        checkCUDA(cudaMemcpyAsync(actual_combined.data(), args.combined, elements * sizeof(float), cudaMemcpyDeviceToHost, stream.handle), "observe local combined fold");
        checkCUDA(cudaStreamSynchronize(stream.handle), "observe original stream complete");
        for (int r = 0; r < capacity; ++r)
            for (int h = 0; h < hidden; ++h)
            {
                const auto i = r * hidden + h;
                const float fold = h % 2 ? 0.f : 2.f;
                EXPECT_EQ(actual_routed[i], r < active ? fold : guard);
                EXPECT_EQ(actual_combined[i], r < active ? shared_source[i] + fold : guard);
            }
    }
}
