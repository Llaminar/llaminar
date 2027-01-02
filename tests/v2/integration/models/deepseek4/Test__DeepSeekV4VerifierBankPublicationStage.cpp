/**
 * @file Test__DeepSeekV4VerifierBankPublicationStage.cpp
 * @brief Exercise native accepted-bank publication through the original arena and workspace leases.
 *
 * The fixture uses independently scheduled literal serial stores for its
 * control, not the native run planner. It tests arena binding and retained
 * publication, not generation or an independent lexical sampling oracle.
 */
#include "backends/BackendManager.h"
#include "backends/HardwareInventory.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/NativeContextPreparation.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "memory/CPUTensorStorageDeclaration.h"
#include "models/deepseek4/DeepSeekV4VerifierBankPublicationStage.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "tensors/TensorFactory.h"
#include "utils/MPIContext.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <vector>
#include "models/deepseek4/DeepSeekV4BufferId.h"

namespace llaminar2::test
{
namespace
{
using namespace deepseek4;
using Kind = DeepSeekV4PendingBank;
using Layer = DeepSeekV4AuxiliaryState::Layer;
using Bank = DeepSeekV4AuxiliaryState::Bank;
constexpr auto count = static_cast<std::size_t>(Kind::Count);

/** @brief Admit the tape's inputs before the native commit leaf records. */
class FixtureReceipt final : public IComputeStage
{
public:
    /** @brief Declare a passive receipt on the original test participant. */
    FixtureReceipt(DeviceId device, StageBufferContract contract) : IComputeStage(device), contract_(std::move(contract)) {}
    /** @brief Uploaded inputs are ready; this edge owns no execution bytes. */
    bool execute(IDeviceContext *ctx) override { return ensureContext(ctx, "accepted bank fixture receipt"); }
    /** @return External fixture input preparation role. */
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    /** @return Stable replay fixture name. */
    std::string name() const override { return "accepted_bank_fixture_receipt"; }
    /** @return Every already-published external input. */
    StageBufferContract bufferContract() const override { return contract_; }
    /** @return Only the controlled participant's native backend. */
    bool supportsBackend(ComputeBackendType b) const override
    { return device().is_cpu() ? b == ComputeBackendType::CPU : b == ComputeBackendType::GPU_CUDA; }
protected:
    /** @return No runtime observations. */
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
private:
    StageBufferContract contract_;
};

/** @brief Verify a compact graph's real publication and replay, using the original root API. */
void verifyPublication(DeviceId device)
{
    const DeepSeekV4ArchiveGeometry archive{7, 271, 20, 12, {{0, 0, 0}, {4, 3, 5}, {128, 3, 0}, {4, 5, 3}}};
    constexpr int maxRows = 13;
    const DeepSeekV4VerifierWorkspace workspace(archive, {device, maxRows, 4, 128, 8});
    const auto &layout = workspace.bankLayout();
    constexpr auto controlId = deepseek4::DSPARK_POSITIONS;
    constexpr std::array originalIds{deepseek4::DSV4_RAW_RING, deepseek4::DSV4_COMP_POOL, deepseek4::DSV4_IDX_POOL,
        deepseek4::DSV4_COMP_RING_KV, deepseek4::DSV4_COMP_RING_SCORE, deepseek4::DSV4_IDX_RING_KV, deepseek4::DSV4_IDX_RING_SCORE};
    constexpr std::array fields{&Layer::ring, &Layer::compPool, &Layer::idxPool, &Layer::compKV, &Layer::compScore, &Layer::idxKV, &Layer::idxScore};
    const auto kind = [](std::size_t b) { return static_cast<Kind>(b); };
    std::array<std::size_t, count> originalWords{};
    std::vector<std::array<std::size_t, count>> offsets(layout.layers());
    for (std::size_t l = 0; l < layout.layers(); ++l)
        for (std::size_t b = 0; b < count; ++b)
        {
            offsets[l][b] = originalWords[b];
            // Deliberate disjoint boundary words around each original region.
            const auto view = layout.view(l, kind(b));
            if (view.capacityRows) originalWords[b] += 2 + layout.committedRows(l, kind(b)) * view.rowBytes / sizeof(std::uint32_t);
        }
    std::vector<GraphArenaStorageEntry> roots;
    for (const auto &entry : workspace.entries())
        for (std::size_t b = 0; b < count; ++b)
            if (entry.id == workspace.pending(0, kind(b)).root) roots.push_back(entry);
    for (std::size_t b = 0; b < count; ++b)
    {
        ASSERT_GT(originalWords[b], 0u);
        const auto id = originalIds[b];
        roots.push_back({id, {.name = deepseek4::bufferIdName(id), .role = BufferRole::INOUT, .shape = {1, originalWords[b]},
            .tensor_type = b < 3 ? BufferTensorType::INT32 : BufferTensorType::FP32, .device = device}});
    }
    roots.push_back({controlId, {.name = deepseek4::bufferIdName(controlId), .role = BufferRole::INPUT, .shape = {1, 3},
        .tensor_type = BufferTensorType::INT32, .device = device}});
    constexpr std::size_t MiB = 1u << 20;
    const PhysicalMemoryResource cpuFixture{.world_rank = 0, .device = device,
        .total_bytes = 16 * MiB, .admission_available_bytes = 16 * MiB};
    constexpr auto owner = PhysicalMemoryOwner::ActivationArena;
    constexpr auto workspaceOwner = PhysicalMemoryOwner::ExecutionWorkspace;
    constexpr auto fresh = PhysicalMemoryMaterializationKind::NewAllocation;
    const auto workspacePlan = device.is_cuda() ? DeviceWorkspaceManager::planSerialFamily({
        DeepSeekV4VerifierBankPublicationStage::quoteCUDAWorkspace(layout)}) : SerialWorkspaceFamilyPlan{};
    ASSERT_TRUE(workspacePlan.valid());
    const auto workspaceBytes = workspacePlan.totalPhysicalBytes();
    const auto declare = [&](PhysicalMemoryPlanBuilder &plan, PhysicalMemoryResource resource) {
        for (const auto &root : roots)
            plan.add(resource, owner, device.is_cpu()
                ? CPUTensorStorageDeclaration::fromDescriptor(root.descriptor, owner).physicalBytes()
                : root.descriptor.sizeBytes());
        if (workspaceBytes) plan.add(resource, workspaceOwner, workspaceBytes);
    };
    const auto run = [&](const std::shared_ptr<PhysicalMemoryAuthority> &memory, IWorkerGPUContext *worker) {
        auto *backend = getBackendFor(device);
        ASSERT_NE(backend, nullptr);
        auto context = IDeviceContext::create(device, 1);
        ASSERT_NE(context, nullptr);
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
        for (const auto &r : roots) ASSERT_TRUE(arena.registerBuffer(r.id, r.descriptor));
        ASSERT_TRUE(arena.allocate());
        if (worker) for (const auto &r : roots) ASSERT_TRUE(arena.allocateDeviceStorage(r.id, device));
        const auto tensor = [&](BufferId id) -> TensorBase & { return dynamic_cast<TensorBase &>(*arena.getTensor(id)); };
        const auto address = [&](BufferId id) -> void * {
            return worker ? tensor(id).gpu_data_ptr() : tensor(id).raw_mutable_data();
        };
        const auto upload = [&](BufferId id, std::span<const std::uint32_t> words) {
            ASSERT_EQ(words.size_bytes(), tensor(id).size_bytes());
            if (worker) ASSERT_TRUE(backend->hostToDeviceOnStream(address(id), words.data(), words.size_bytes(), device.ordinal, stream));
            else std::memcpy(address(id), words.data(), words.size_bytes());
            arena.markWritten(id, device, stream);
        };
        const auto observe = [&](BufferId id, std::span<std::uint32_t> words) {
            ASSERT_EQ(words.size_bytes(), tensor(id).size_bytes());
            if (worker)
            {
                ASSERT_TRUE(backend->deviceToHostOnStream(words.data(), address(id), words.size_bytes(), device.ordinal, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
            }
            else std::memcpy(words.data(), tensor(id).raw_data(), words.size_bytes());
        };
        std::vector<Layer> original(layout.layers());
        for (std::size_t l = 0; l < layout.layers(); ++l)
        {
            original[l].layer = static_cast<int>(l);
            for (std::size_t b = 0; b < count; ++b)
                if (layout.view(l, kind(b)).capacityRows)
                    original[l].*fields[b] = Bank{&tensor(originalIds[b]), originalIds[b], (offsets[l][b] + 1) * sizeof(std::uint32_t)};
        }
        auto *control = static_cast<const std::int32_t *>(address(controlId));
        const DeepSeekV4VerifierBankReceipt receipt{device, control, control + 1, control + 2};
        auto foreign = original;
        foreign.front().ring.buffer = originalIds[1];
        EXPECT_THROW((DeepSeekV4VerifierBankPublicationStage(arena, workspace, foreign, receipt)), std::invalid_argument);
        auto publisher = std::make_unique<DeepSeekV4VerifierBankPublicationStage>(arena, workspace, original, receipt);
        const auto declaration = publisher->graphCaptureVariantSignature();
        auto *stage = publisher.get();
        StageBufferContract tape = StageBufferContract::build().addInput(controlId, "INT32");
        for (const auto &p : stage->bufferContract().inputs) tape.addInput(p.id, p.dtype);
        std::unique_ptr<DeviceWorkspaceManager> backing;
        if (worker)
        {
            ASSERT_GT(workspaceBytes, 0u);
            ASSERT_EQ(memory->claimedBytes(device, workspaceOwner, fresh), 0u);
            backing = std::make_unique<DeviceWorkspaceManager>(device, workspaceBytes, memory);
            ASSERT_TRUE(backing->allocateSerialFamily(workspacePlan));
            ASSERT_EQ(memory->claimedBytes(device, workspaceOwner, fresh), workspaceBytes);
            stage->bindWorkspace(backing.get());
        }
        ComputeGraph graph;
        graph.addNode("fixture.receipt", std::make_unique<FixtureReceipt>(device, std::move(tape)), device);
        const std::array producers{std::string("fixture.receipt")};
        graph.setTerminalNode(appendDeepSeekV4VerifierBankPublication(graph, std::move(publisher), producers, producers[0]));
        constexpr std::uint32_t poison = 0xa5a5a5a5u;
        std::array<std::vector<std::uint32_t>, count> pending, before, expected, after, seenPending;
        for (std::size_t b = 0; b < count; ++b)
        {
            pending[b].resize(layout.rootBytes(kind(b)) / sizeof(std::uint32_t), poison);
            seenPending[b].resize(pending[b].size());
            before[b].resize(originalWords[b], poison); expected[b].resize(originalWords[b]); after[b].resize(originalWords[b]);
        }
        const std::array<std::uint32_t, 3> initial{5, 13, 13};
        std::unique_ptr<IGPUGraphCapture> capture;
        DeviceGraphExecutor executor;
        executor.setArena(&arena);
        const StreamEnd join{backend, device, stream};
        for (std::size_t b = 0; b < count; ++b)
        {
            upload(workspace.pending(0, kind(b)).root, pending[b]);
            upload(originalIds[b], before[b]);
        }
        upload(controlId, initial);
        if (worker)
        {
            capture = worker->createGraphCapture(stream);
            ASSERT_NE(capture, nullptr);
            ASSERT_TRUE(executor.captureRetainedGraphFragment(graph, context.get(), capture.get(), "accepted target bank commit"));
            ASSERT_TRUE(capture->instantiate());
        }
        EXPECT_EQ(stage->graphCaptureVariantSignature(), declaration);
        const auto tag = [](std::size_t l, std::size_t b, int position, unsigned col) {
            return 0x3f000000u ^ ((l * count + b) << 19) ^ (position << 6) ^ col;
        };
        const std::array<std::array<std::uint32_t, 3>, 5> cases{{initial, {24, 13, 0}, {126, 8, 3}, {270, 1, 1}, {125, 13, 1}}};
        for (const auto &input : cases)
        {
            const int frontier = input[0], width = input[1], commit = input[2];
            SCOPED_TRACE(frontier);
            for (std::size_t b = 0; b < count; ++b)
            {
                std::ranges::fill(pending[b], poison);
                expected[b] = before[b];
                for (std::size_t l = 0; l < layout.layers(); ++l)
                {
                    const auto view = layout.view(l, kind(b));
                    if (!view.capacityRows) continue;
                    const auto words = view.rowBytes / sizeof(std::uint32_t);
                    const auto slots = layout.committedRows(l, kind(b));
                    const bool pool = b == 1 || b == 2;
                    const auto ratio = archive.layers[l].ratio;
                    int compact = 0;
                    for (int p = frontier; p < frontier + width; ++p)
                    {
                        if (pool && (p + 1) % ratio) continue;
                        const auto source = pool ? compact++ : p - frontier;
                        const auto target = pool ? p / ratio : p % slots;
                        ASSERT_LT(source, view.capacityRows);
                        for (std::size_t w = 0; w < words; ++w)
                        {
                            const auto payload = tag(l, b, p, w);
                            pending[b][view.offsetBytes / sizeof(std::uint32_t) + source * words + w] = payload;
                            if (p < frontier + commit) expected[b][offsets[l][b] + 1 + target * words + w] = payload;
                        }
                    }
                }
                upload(workspace.pending(0, kind(b)).root, pending[b]);
                upload(originalIds[b], before[b]);
            }
            upload(controlId, input);
            ASSERT_TRUE(worker ? capture->launch() : executor.execute(graph, context.get()));
            for (std::size_t b = 0; b < count; ++b)
            {
                observe(originalIds[b], after[b]);
                observe(workspace.pending(0, kind(b)).root, seenPending[b]);
                EXPECT_EQ(after[b], expected[b]) << "original bank " << b;
                EXPECT_EQ(seenPending[b], pending[b]) << "pending bank " << b;
            }
            std::array<std::uint32_t, 3> seen{};
            observe(controlId, seen);
            EXPECT_EQ(seen, input);
        }
        if (worker)
        {
            EXPECT_THROW(stage->bindWorkspace(nullptr), std::invalid_argument);
            EXPECT_THROW(stage->prepareGraphLaunch(context.get(), nullptr), std::invalid_argument);
            std::string error;
            EXPECT_FALSE(backing->sealPrimaryBlockForReuse(&error));
            EXPECT_EQ(error, "workspace primary block still has retained buffer leases");
            capture.reset();
            graph = ComputeGraph{};
            EXPECT_TRUE(backing->sealPrimaryBlockForReuse(&error)) << error;
            EXPECT_EQ(memory->claimedBytes(device, workspaceOwner, fresh), workspaceBytes);
            backing.reset();
            EXPECT_EQ(memory->claimedBytes(device, workspaceOwner, fresh), 0u);
        }
    };
    if (device.is_cpu())
    {
        initCPUBackend(-1);
        PhysicalMemoryPlanBuilder plan;
        declare(plan, cpuFixture);
        run(std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0), nullptr);
        return;
    }
#ifdef HAVE_CUDA
    auto &discovery = DeviceManager::instance();
    discovery.initialize(-1, false);
    const auto index = discovery.find_device(ComputeBackendType::GPU_CUDA, device.ordinal);
    ASSERT_GE(index, 0);
    ASSERT_TRUE(discovery.hardware());
    const auto &gpu = discovery.devices().at(index);
    const auto cpu = discovery.hardware()->cpuDevice();
    const std::array resources{
        PhysicalMemoryResource{.world_rank = 0, .device = DeviceId::cpu(),
            .total_bytes = cpu.total_memory_bytes, .admission_available_bytes = cpu.free_memory_bytes},
        PhysicalMemoryResource{.world_rank = 0, .device = device,
            .total_bytes = gpu.total_memory_bytes, .admission_available_bytes = gpu.free_memory_bytes,
            .backing = gpu.memory_backing,
            .pool_available_bytes = gpu.memory_backing == PhysicalMemoryBacking::RankHostPool ? gpu.free_memory_bytes : 0u}};
    auto source = NativeContextPreparation::create(resources, 0, std::array{device});
    struct SourceRetirement
    {
        NativeContextPreparation &source;
        bool admitted = false;
        /** @brief Retire the native source after stage, capture and original worker borrows. */
        ~SourceRetirement()
        {
            if (admitted) EXPECT_EQ(source.retireReleasedContexts(), 1u);
            else source.retireUnadmitted();
        }
    } retirement{*source};
    const auto borrow = source->acquire(device);
    source->freezeForPlanning();
    PhysicalMemoryPlanBuilder plan(source->mandatoryBOM());
    declare(plan, source->originalResource(device));
    source->admitFinal(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()));
    retirement.admitted = true;
    auto &worker = *borrow.worker();
    worker.submitAsync([&] { run(borrow.memory(), &worker); }).get();
#endif
}
}

/** @test Native CPU arena publication is bounded to the accepted original prefix. */
TEST(DeepSeekV4VerifierBankPublicationCPUContract, BorrowedArenaAndReceiptPreserveGuards)
{
    verifyPublication(DeviceId::cpu());
}
#ifdef HAVE_CUDA
/** @test Retained CUDA arena publication owns its admitted workspace, not a second cache. */
TEST(DeepSeekV4VerifierBankPublicationCUDAContract, RetainedArenaPreservesGuardsAndController)
{
    verifyPublication(DeviceId::cuda(0));
}
#endif
} // namespace llaminar2::test
