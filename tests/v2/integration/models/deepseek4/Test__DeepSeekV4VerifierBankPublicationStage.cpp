/**
 * @file Test__DeepSeekV4VerifierBankPublicationStage.cpp
 * @brief Exercise native accepted-bank publication through the original arena and workspace leases.
 *
 * The fixture uses independently scheduled literal serial stores for its
 * control, not the native run planner. It tests arena binding and retained
 * publication, not generation or an independent lexical sampling oracle.
 */
#include "backends/BackendManager.h"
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
    { return b == ComputeBackendType::CPU; }
protected:
    /** @return No runtime observations. */
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
private:
    StageBufferContract contract_;
};

/** @brief Verify repeated CPU graph publication and the original arena contract. */
void verifyPublication()
{
    const auto device = DeviceId::cpu();
    const DeepSeekV4ArchiveGeometry archive{7, 271, 20, 12, {{0, 0, 0}, {4, 3, 5}, {128, 3, 0}, {4, 5, 3}}};
    constexpr int maxRows = 13;
    const DeepSeekV4VerifierWorkspace workspace(archive, {device, maxRows, 4, 128, 8});
    const auto &layout = workspace.bankLayout();
    constexpr auto controlId = BufferId::MTP_GENERATION_CONTROL;
    constexpr std::array originalIds{BufferId::DSV4_RAW_RING, BufferId::DSV4_COMP_POOL, BufferId::DSV4_IDX_POOL,
        BufferId::DSV4_COMP_RING_KV, BufferId::DSV4_COMP_RING_SCORE, BufferId::DSV4_IDX_RING_KV, BufferId::DSV4_IDX_RING_SCORE};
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
        roots.push_back({id, {.name = bufferIdName(id), .role = BufferRole::INOUT, .shape = {1, originalWords[b]},
            .tensor_type = b < 3 ? BufferTensorType::INT32 : BufferTensorType::FP32, .device = device}});
    }
    roots.push_back({controlId, {.name = bufferIdName(controlId), .role = BufferRole::INPUT, .shape = {1, 3},
        .tensor_type = BufferTensorType::INT32, .device = device}});
    constexpr std::size_t MiB = 1u << 20;
    const PhysicalMemoryResource resource{.world_rank = 0, .device = device,
        .total_bytes = 16 * MiB, .admission_available_bytes = 16 * MiB};
    PhysicalMemoryPlanBuilder plan;
    constexpr auto owner = PhysicalMemoryOwner::ActivationArena;
    for (const auto &root : roots)
        plan.add(resource, owner, CPUTensorStorageDeclaration::fromDescriptor(root.descriptor, owner).physicalBytes());
    auto memory = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    initCPUBackend(-1);
    auto context = IDeviceContext::create(device, 1);
    ASSERT_NE(context, nullptr);
    {
        MPIContext mpi(0, 1);
        TensorFactory factory(mpi);
        BufferArena arena({.factory = &factory, .physical_memory_authority = memory});
        for (const auto &r : roots) ASSERT_TRUE(arena.registerBuffer(r.id, r.descriptor));
        ASSERT_TRUE(arena.allocate());
        const auto tensor = [&](BufferId id) -> TensorBase & { return dynamic_cast<TensorBase &>(*arena.getTensor(id)); };
        const auto address = [&](BufferId id) -> void * { return tensor(id).raw_mutable_data(); };
        const auto upload = [&](BufferId id, std::span<const std::uint32_t> words) {
            ASSERT_EQ(words.size_bytes(), tensor(id).size_bytes());
            std::memcpy(address(id), words.data(), words.size_bytes());
            arena.markWritten(id, device, nullptr);
        };
        const auto observe = [&](BufferId id, std::span<std::uint32_t> words) {
            ASSERT_EQ(words.size_bytes(), tensor(id).size_bytes());
            std::memcpy(words.data(), tensor(id).raw_data(), words.size_bytes());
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
        DeviceGraphExecutor executor;
        executor.setArena(&arena);
        for (std::size_t b = 0; b < count; ++b)
        {
            upload(workspace.pending(0, kind(b)).root, pending[b]);
            upload(originalIds[b], before[b]);
        }
        upload(controlId, initial);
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
            ASSERT_TRUE(executor.execute(graph, context.get()));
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
    }
}
}

/** @test Native CPU arena publication is bounded to the accepted original prefix. */
TEST(DeepSeekV4VerifierBankPublicationCPUContract, BorrowedArenaAndReceiptPreserveGuards)
{
    verifyPublication();
}
} // namespace llaminar2::test
