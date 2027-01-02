/** @file Test__DeepSeekV4ScratchCaptureIdentity.cpp
 * @brief Replay cold production Wo preparation with two legal scratch placements.
 */
#include "backends/BackendManager.h"
#include "backends/ExplicitGPUStream.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4DecodeIngressLowering.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PostAttentionLowering.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "execution/moe/ICUDANativeArrivalCaptureStage.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillGridControl.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillOutputSplit.h"
#include "kernels/deepseek4/DeepSeekV4PrefillOutputWorkspace.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "mocks/MockLocalTPContext.h"
#include "utils/GpuPreparedGemmHarness.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <dlfcn.h>
#include <iostream>
#include <numeric>
#include "models/deepseek4/DeepSeekV4BufferId.h"

using namespace llaminar2;
using namespace llaminar2::deepseek4;

/** @test Changing only the admitted Wo scratch placement invalidates capture identity. */
TEST(DeepSeekV4ScratchCaptureIdentity, RetainedWoLeaseOffsetReplay)
{
    Dl_info lowering_owner{};
    ASSERT_NE(dladdr(reinterpret_cast<const void *>(&makeFusedWoProjectionOwner), &lowering_owner), 0);
    ASSERT_NE(lowering_owner.dli_fname, nullptr);
    std::cout << "ACTUAL_WO_LOWERING_DSO " << lowering_owner.dli_fname << '\n';
    const auto device = DeviceId::cuda(0); // The lease exposes exactly one card.
    auto *backend = getBackendFor(device);
    ASSERT_TRUE(backend && backend->deviceCount() > device.ordinal);
    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    if (hardware.sm_major != 9 || hardware.sm_minor != 0)
        GTEST_SKIP() << "Counted BF16 split Wo is a Hopper member";
    auto context = IDeviceContext::create(device, 1);
    ASSERT_TRUE(context);
    auto &worker = GPUDeviceContextPool::instance().getContext(device);
    worker.submitAsync([&] {
        constexpr PackedKVEntryFormat format{320, 64};
        constexpr int rows = 32, groups = 2, rank = 64, group_width = format.headDim, hidden = 128, hc = 4, window = 128;
        constexpr int k = groups * rank;
        using B = BufferId;
        using Stage = DeepSeekV4PrimitiveStage;
        FP32Tensor attention({rows, groups * group_width}), low({rows, k}), partial({rows, hidden}),
            trunk({rows, hc * hidden}), post({rows, hc}), comb({rows, hc * hc});
        BF16Tensor wo_a({k, group_width}), wo_b({hidden, k});
        FP32Tensor kv({rows, format.headDim});
        INT32Tensor ring({window, format.entryWords()}), counters({1 + rows});
        counters.mutable_typed_data()[0] = 17; // Padded member; never read by cold preparation.
        std::iota(counters.mutable_typed_data() + 1, counters.mutable_typed_data() + 1 + rows, 0);
        std::fill_n(kv.mutable_typed_data(), kv.numel(), 0.0f);
        std::fill_n(ring.mutable_typed_data(), ring.numel(), 0);
        std::fill_n(attention.mutable_typed_data(), attention.numel(), 0.0f);
        std::fill_n(low.mutable_typed_data(), low.numel(), 0.0f);
        std::fill_n(partial.mutable_typed_data(), partial.numel(), 0.0f);
        std::fill_n(wo_a.mutable_typed_data(), k * group_width, 0x3c00u);
        std::fill_n(wo_b.mutable_typed_data(), hidden * k, 0x3c00u);
        void *stream = ExplicitGPUStream(worker.defaultStream()).get();
        for (auto *tensor : std::array<TensorBase *, 7>{&attention, &low, &partial, &wo_a, &counters, &kv, &ring})
            TransferEngine::prepareDeviceInput(tensor, device, stream);
        const auto weights = test::makeGpuPreparedFloatingPointGemm(&wo_b, device);
        const auto *count = static_cast<const std::int32_t *>(counters.gpu_data_ptr());
        ASSERT_NE(count, nullptr);
        const auto live = DeviceRowRange::deviceCounted(rows, count);
        const StageRows stage_rows{rows, NativeIntInput{device, count, 1}};
        test::MockLocalTPContext topology;
        topology.setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});
        topology.setBackend(CollectiveBackendType::NCCL); // Topology only; this fixture never executes a collective.
        ComputeGraph graph;
        graph.addNode("raw", std::make_unique<Stage>(Stage::Params{.device_id = device, .rows = stage_rows,
            .operation = Stage::RawStore{format, window, NativeIntInput{device, count + 1, rows},
                {kv, B::K_PROJ}, {ring, deepseek4::DSV4_RAW_RING}}}), device);
        graph.addNode("wo_a", std::make_unique<Stage>(Stage::Params{.device_id = device, .rows = stage_rows,
            .operation = Stage::GroupedProjection{groups, rank, group_width, DeepSeekV4NativeWeightBinding(wo_a),
                {attention, deepseek4::DSV4_ATTN}, {low, deepseek4::DSV4_OA}}}), device);
        graph.addNode("wo_b", std::make_unique<GEMMStage>(GEMMStage::Params{
            .device_id = device, .A = &low, .B = &wo_b, .C = &partial, .m = rows, .n = hidden, .k = k,
            .a_buffer_id = deepseek4::DSV4_OA, .c_buffer_id = B::ATTN_PROJ,
            .prepared_ref = weights.ref, .prepared_store = weights.store.get()}), device);
        graph.addNode("sum", std::make_unique<TPAllreduceStage>(TPAllreduceStage::Params{
            .device_id = device, .tp_ctx = &topology, .tensor = &partial, .count = rows * hidden,
            .precision = "fp32", .tensor_buffer_id = B::ATTN_PROJ, .sideband_device_index = 0,
            .live_rows = NativeCollectiveRows(live, hidden)}), device);
        graph.addNode("hc", std::make_unique<Stage>(Stage::Params{.device_id = device, .rows = stage_rows,
            .operation = Stage::HCWrite{hc, hidden, {partial, B::ATTN_PROJ}, {post, deepseek4::DSV4_HC_POST},
                {comb, deepseek4::DSV4_HC_COMB}, {trunk, B::HIDDEN_STATE}, {trunk, B::HIDDEN_STATE}}}), device);
        graph.addDependency("wo_b", "raw");
        graph.addDependency("wo_b", "wo_a");
        graph.addDependency("sum", "wo_b");
        graph.addDependency("hc", "sum");
        const GraphComposer composer(graph);
        using Grid = llaminar2::deepseek4::cuda::DenseTPPrefillGridControl;
        const AttentionProjectionFrontier frontier{composer.ref("wo_a"), composer.ref("wo_b"),
            composer.ref("sum"), composer.ref("hc"), composer.ref("raw")};
        ExactPrefillIngressRows chunk{device, live, count + 1, {}, PrefillQueryArithmetic::CountedDenseTensorParallel};
        EXPECT_THROW(makeFusedWoProjectionOwner(graph, chunk, frontier), std::invalid_argument);
        chunk.denseGrid = std::make_shared<Grid>(device, live, chunk.positions, false,
            Grid::WoCut::JoinedHopperVariable, CountedRoutedArithmetic::ExactQ8);
        auto withoutRaw = frontier;
        withoutRaw.raw = {};
        EXPECT_THROW(makeFusedWoProjectionOwner(graph, chunk, withoutRaw), std::invalid_argument);
        auto stage = makeFusedWoProjectionOwner(graph, chunk, frontier);
        const auto *arrival = dynamic_cast<const ICUDANativeArrivalCaptureStage *>(stage.get());
        ASSERT_NE(arrival, nullptr);
        EXPECT_EQ(arrival->cudaLiveArrivalSites(), 0u);
        const auto lean = stage->getWorkspaceRequirements(rows, hidden, k);
        const auto *split = lean.find(kPrefillOutputSplitBank);
        ASSERT_NE(split, nullptr);
        ASSERT_FALSE(split->alias_with.empty());
        auto shifted = lean;
        shifted.buffers.push_back({"test_live_during_wo", 2 * split->size_bytes, split->alignment, true});
        const auto first = DeviceWorkspaceManager::planSerialFamily({lean});
        const auto second = DeviceWorkspaceManager::planSerialFamily({shifted});
        ASSERT_TRUE(first.valid()) << first.error;
        ASSERT_TRUE(second.valid()) << second.error;
        ASSERT_EQ(first.find(kPrefillOutputSplitBank)->offset, 0u);
        ASSERT_GE(second.find(kPrefillOutputSplitBank)->offset, 2 * split->size_bytes);
        DeviceWorkspaceManager a(device, first.total_bytes), b(device, second.total_bytes);
        ASSERT_TRUE(a.allocateSerialFamily(first));
        ASSERT_TRUE(b.allocateSerialFamily(second));
        ASSERT_NE(a.getBuffer(kPrefillOutputSplitBank), b.getBuffer(kPrefillOutputSplitBank));
        const auto prepare = [&](DeviceWorkspaceManager &workspace) {
            stage->bindWorkspace(&workspace);
            if (!stage->prepareGraphLaunch(context.get(), stream))
                throw std::logic_error("cold counted Wo stage did not prepare");
            // The parent consumes this cut, not an independently launchable Wo program.
            EXPECT_FALSE(stage->isGraphCapturable());
            const auto &projection = stage->fusedCut(stream)->projection;
            EXPECT_EQ(projection.planes, workspace.getBuffer(kPrefillOutputSplitBank));
            EXPECT_EQ(projection.raw.positions, chunk.positions);
            EXPECT_EQ(projection.raw.kv, kv.gpu_data_ptr());
            EXPECT_EQ(projection.raw.ring, ring.gpu_data_ptr());
            const auto signature = stage->graphCaptureVariantSignature();
            stage->invalidateKernelDynamicState();
            EXPECT_THROW((void)stage->fusedCut(stream), std::invalid_argument);
            stage->unbindWorkspace();
            return signature;
        };
        const auto initial = prepare(a);
        const auto relocated = prepare(b);
        const auto repeated = prepare(a);
        std::cout << "WO_CAPTURE_SIGNATURES " << initial << ' ' << relocated << ' ' << repeated << '\n';
        EXPECT_EQ(repeated, initial);
        EXPECT_NE(initial, relocated);
        EXPECT_EQ(topology.allreduceCallCount(), 0u);
    }).get();
}
