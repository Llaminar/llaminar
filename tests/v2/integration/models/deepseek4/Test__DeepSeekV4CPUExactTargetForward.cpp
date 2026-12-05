/**
 * @file Test__DeepSeekV4CPUExactTargetForward.cpp
 * @brief Replay original native target weights and tokens through the CPU verifier and singleton control.
 *
 * No different target graph, test weights or reference precision is substituted.
 * Serial execution is solely the test oracle. No response policy is enabled.
 */
#include "backends/BackendManager.h"
#include "config/OrchestrationConfigParser.h"
#include "config/OrchestrationStartupPolicy.h"
#include "execution/factory/InferenceRunnerFactory.h"
#include "execution/local_execution/device/WorkspaceAllocator.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "execution/local_execution/orchestrators/DeviceGraphOrchestrator.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include "execution/runner/OrchestrationRunner.h"
#include "loaders/ModelContext.h"
#include "memory/CPUTensorStorageDeclaration.h"
#include "models/deepseek4/DeepSeekV4Config.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUAcceptedState.h"
#include "models/deepseek4/DeepSeekV4DSparkCommittedContextGraph.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUExactTarget.h"
#include "models/deepseek4/DeepSeekV4Graph.h"
#include "models/deepseek4/DeepSeekV4VerifierBankPublicationStage.h"
#include "utils/MPISessionOwner.h"
#include "utils/Sha256.h"

#include <gtest/gtest.h>
#include <mpi.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string_view>

namespace llaminar2::test
{
namespace
{
using namespace deepseek4;
using B = BufferId;
constexpr auto tokensRole = B::MTP_VERIFIER_INPUT_TOKENS;
constexpr auto positionsRole = B::MTP_VERIFIER_POSITION_IDS;
constexpr auto logitsRole = B::ALL_POSITION_LOGITS;
constexpr auto tapeRole = B::DSPARK_CONTEXT_CAPTURE;
constexpr std::array durable{B::DSV4_RAW_RING, B::DSV4_COMP_POOL, B::DSV4_IDX_POOL,
    B::DSV4_COMP_RING_KV, B::DSV4_COMP_RING_SCORE, B::DSV4_IDX_RING_KV, B::DSV4_IDX_RING_SCORE, B::DSPARK_RING};

/** @brief Compare native target leaves at one recorded history and exact acceptance widths. */
void compareOriginalForward(const std::filesystem::path &path)
{
    const std::array<std::pair<std::string_view, std::string_view>, 3> artifacts{{
        {"target.gguf", "f69fb8dd2e50a1766bdc8315825aedc80f4220bb7be3b99705e91f7297ddcc5b"},
        {"draft.gguf", "1afca4faf63f3ba3d4362e5b17564fcf568dde820dd0b36a14baeaea97541f10"},
        {"context.json", "39002dc4a011d855655af2efaaf5ae18516acda4ba85a2a7ffae75fb5aa973c2"}}};
    for (const auto &[name, hash] : artifacts)
    {
        const auto actual = sha256FileHex(path / name);
        ASSERT_TRUE(actual) << name;
        ASSERT_EQ(*actual, hash) << name;
    }
    std::ifstream file(path / "context.json");
    const auto recorded = nlohmann::json::parse(file);
    ASSERT_EQ(recorded.at("version"), 2);
    const auto prompt = recorded.at("prompt").get<std::vector<std::int32_t>>();
    constexpr int width = 3, contextLimit = 256;
    ASSERT_GT(prompt.size(), static_cast<std::size_t>(width));
    const int frontier = static_cast<int>(prompt.size()) - width;
    const auto device = DeviceId::cpu();
    initCPUBackend(-1);
    std::vector<std::string> arguments{"dspark-cpu-exact-target", "-m", (path / "target.gguf").string(),
        "--mpi-procs", "1", "--context-length", std::to_string(contextLimit), "--device", "cpu:0",
        "--no-mtp", "--no-prefix-cache", "--moe-residency-maintenance", "off"};
    std::vector<char *> argv;
    for (auto &arg : arguments) argv.push_back(arg.data());
    auto cfg = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
    publishOrchestrationStartupPolicy(cfg);
    OrchestrationRunner quote(std::move(cfg), createExecutionPlanBuilder());
    ASSERT_TRUE(quote.initializeForDryRun()) << quote.lastError();
    auto planned = quote.physicalMemoryAuthority();
    ASSERT_TRUE(planned);
    const auto base = planned->admission();
    const auto rank = planned->worldRank();
    const auto *resource = base->plan().find({rank, device});
    ASSERT_NE(resource, nullptr);
    quote.shutdown();
    planned.reset();

    auto mpi = MPIContextFactory::self();
    ModelContextConfig load;
    load.mpi_ctx = mpi;
    load.shared_predictor.emplace((path / "draft.gguf").string());
    load.predictor_materialization = SharedPredictorMaterialization::Active;
    auto model = ModelContext::create((path / "target.gguf").string(), load);
    ASSERT_TRUE(model);
    std::shared_ptr<const DeepSeekV4DSparkManifest> manifest(model, model->concreteLoader().dsparkManifest());
    ASSERT_TRUE(manifest);
    const DeepSeekV4Config target(model->model());
    const DSparkCPUExactTargetStorage exact(*manifest, target, device, contextLimit, width);
    std::vector<GraphArenaStorageEntry> added(exact.pending()->entries().begin(), exact.pending()->entries().end());
    added.insert(added.end(), exact.operands().begin(), exact.operands().end());
    const auto pairedRoots = makeDSparkCPUPairedContextWorkspace(*manifest, device);
    added.insert(added.end(), pairedRoots.begin(), pairedRoots.end());
    const auto wasAdded = [&](B id) { return std::ranges::any_of(added, [=](const auto &entry) { return entry.id == id; }); };
    const auto draftPlan = DSparkPairedWeightRequirements::declare(model->concreteLoader(), device);
    const PhysicalMemoryAllocatorIdentity placement{.world_rank = rank, .device = device};
    auto bom = draftPlan.extendColdPlan(base->plan(), placement, placement);
    constexpr auto storage = PhysicalMemoryOwner::ActivationArena;
    for (const auto &entry : added)
        bom.add(resource->resource(), storage, CPUTensorStorageDeclaration::fromDescriptor(entry.descriptor, storage).physicalBytes());
    // The test's serial oracle and exact leaves bind a separate serial-family
    // workspace while the original runner retains its own ordinary capacity.
    const auto originalWorkspaceBytes = resource->bytes(PhysicalMemoryOwner::ExecutionWorkspace);
    ASSERT_GT(originalWorkspaceBytes, 0u);
    bom.add(resource->resource(), PhysicalMemoryOwner::ExecutionWorkspace, originalWorkspaceBytes);
    auto pma = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(bom.build()), rank);
    auto manager = model->concreteWeightManager();
    ASSERT_TRUE(manager);
    manager->installPhysicalMemoryAuthority(pma);
    InferenceRunnerConfig ordinaryConfig;
    ordinaryConfig.max_seq_len = contextLimit;
    ordinaryConfig.prefix_cache.enabled = false;
    ordinaryConfig.moe_rebalance.mode = MoERebalanceRuntimeMode::Off;
    auto runner = createInferenceRunner(model, mpi, device, ordinaryConfig);
    auto *ordinary = dynamic_cast<DeviceGraphOrchestrator *>(runner.get());
    ASSERT_NE(ordinary, nullptr);
    auto *cache = ordinary->inferenceState().kv_cache.get();
    ASSERT_TRUE(cache && cache->auxiliaryState());
    auto *original = dynamic_cast<DeepSeekV4Graph *>(ordinary->graphBuilder());
    ASSERT_TRUE(original && original->arena());
    ASSERT_TRUE(ordinary->frozenWeightSet() && ordinary->preparedWeightStore());
    auto sidecar = std::make_shared<const DeepSeekV4DSparkPreparedSidecar>(
        DeepSeekV4DSparkPreparedSidecar::materializeCPU(model, draftPlan, device, pma));

    // Diagnostic arena imports the original root objects, not a byte copy or
    // second bank owner. Only the exact verifier additions consume new bytes.
    BufferArena arena({.factory = ordinary->tensorFactory(), .physical_memory_authority = pma});
    original->arena()->forEachRegistered([&](B id) {
        if (wasAdded(id)) return;
        auto *root = dynamic_cast<TensorBase *>(original->arena()->getTensor(id));
        if (root && !root->is_view() && root->transferStorageOwner() == root)
            ASSERT_TRUE(arena.registerExternalBuffer(id, root->shared_from_this())) << bufferIdName(id);
    });
    for (const auto &entry : added) ASSERT_TRUE(arena.registerBuffer(entry.id, entry.descriptor));
    ASSERT_TRUE(arena.allocate());
    auto &config = ordinary->graphBuilder()->config();
    DeepSeekV4Graph serial(config, mpi);
    serial.setModelContext(model);
    serial.setWeightBindings(makeModelWeightBindings(*ordinary->frozenWeightSet(), device));
    serial.setPreparedWeightStore(ordinary->preparedWeightStore());
    serial.setArena(&arena);
    // The detached definition does not enter the runner's forward setup.
    // Bind its existing MoE and model extension roles from the borrowed arena.
    auto serialBuffers = serial.buffers();
    arena.forEachRegistered([&](B id) {
        if (auto *root = dynamic_cast<TensorBase *>(arena.getTensor(id)))
            serialBuffers.layer_buffers.extensions.try_emplace(id, root);
    });
    ASSERT_TRUE(serialBuffers.layer_buffers.get(B::MOE_EXPERT_INDICES));
    ASSERT_TRUE(serialBuffers.layer_buffers.get(B::MOE_EXPERT_WEIGHTS));
    serial.setBuffers(serialBuffers);
    serial.sealCPUPairedPrefill(sidecar);
    EXPECT_THROW(serial.sealCPUPairedPrefill(sidecar), std::invalid_argument);
    DSparkCPUExactTargetFamily family(serial, *cache, exact);
    ASSERT_EQ(family.leaves().size(), width);
    EXPECT_THROW((void)family.leaf(0), std::invalid_argument);
    EXPECT_THROW((void)family.leaf(width + 1), std::invalid_argument);
    const auto mutableRaw = [&](B id) -> void * { return arena.getTensor(id)->raw_mutable_data(); };
    auto *tokens = static_cast<std::int32_t *>(mutableRaw(tokensRole));
    auto *positions = static_cast<std::int32_t *>(mutableRaw(positionsRole));
    ForwardInput f;
    f.device = device;
    f.kv_cache = cache;
    f.execution_phase = ForwardExecutionPhase::Decode;
    f.seq_len = 1;
    f.token_ids = tokens;
    f.position_ids = positions;
    ForwardOutput out;
    auto m1 = serial.buildForwardGraph(f, out);
    EXPECT_FALSE(m1.terminalNode().empty());
    std::int32_t first = frontier, evaluated = 0, accepted = 0;
    DSparkCPUAcceptedState acceptedState(family,
        {.owner = device, .originalFrontier = &first, .executedRows = &evaluated, .acceptedRows = &accepted}, sidecar);
    // Diagnostic singleton draft-context oracle reads only the row committed by
    // the unchanged singleton target and does not invoke the paired join.
    const auto tensor = [&](B id) -> TensorBase & { return dynamic_cast<TensorBase &>(*arena.getTensor(id)); };
    const DSparkContextAppendArena singletonOperands{{tensor(tapeRole), tapeRole},
        {tensor(B::DSPARK_CONTEXT_PROJECTED), B::DSPARK_CONTEXT_PROJECTED}, {tensor(B::DSPARK_CONTEXT_LATENT), B::DSPARK_CONTEXT_LATENT},
        {tensor(positionsRole), positionsRole}, {tensor(B::DSPARK_RING), B::DSPARK_RING}};
    ComputeGraph singleContext;
    singleContext.setTerminalNode(DSparkCPUCommittedContextGraph::append(singleContext, std::nullopt, "fixture.singleton_context",
        sidecar, 1, singletonOperands));
    using W = WorkspaceGraphParticipantRole;
    std::vector<WorkspaceGraphParticipant> graphs{{.graph = &m1, .role = W::Decode}, {.graph = &singleContext, .role = W::Prefill}};
    acceptedState.appendWorkspaceParticipants(graphs);
    for (int rows = 1; rows < width; ++rows) graphs.push_back({.graph = &family.leaf(rows), .role = W::GroupedVerifier});
    WorkspaceAllocator allocator(pma);
    constexpr int suffixRows = 2;
    const int prefillRows = static_cast<int>(prompt.size());
    const int prefixRows = prefillRows - suffixRows;
    ASSERT_GT(prefixRows, manifest->window());
    std::vector<std::int32_t> prefillPositions(prefillRows);
    std::iota(prefillPositions.begin(), prefillPositions.end(), 0);
    const auto prefillInput = [&](int start, int count) {
        ForwardInput f;
        f.device = device;
        f.kv_cache = cache;
        f.execution_phase = ForwardExecutionPhase::Prefill;
        f.seq_len = count;
        f.token_offset = start;
        f.position_offset = start;
        f.token_ids = prompt.data() + start;
        f.position_ids = prefillPositions.data() + start;
        return f;
    };
    auto largeInput = prefillInput(0, prefixRows);
    auto padded = largeInput;
    padded.real_seq_len = prefixRows - 1;
    EXPECT_THROW((void)serial.buildForwardGraph(padded, out), std::invalid_argument);
    auto largePrefill = serial.buildForwardGraph(largeInput, out);
    auto smallPrefill = serial.buildForwardGraph(prefillInput(prefixRows, suffixRows), out);
    EXPECT_TRUE(largePrefill.terminalNode().starts_with("dspark.prefill_context"));
    EXPECT_TRUE(smallPrefill.terminalNode().starts_with("dspark.prefill_context"));
    graphs.push_back({.graph = &largePrefill, .role = W::Prefill});
    graphs.push_back({.graph = &smallPrefill, .role = W::Prefill});
    ASSERT_TRUE(allocator.allocateForGraphFamily(family.leaf(width), W::GroupedVerifier, graphs,
        {.max_seq_len = prefixRows, .serial_family_max_rows = prefixRows, .serial_family_max_compact_rows = width,
         .n_heads = target.heads(), .head_dim = target.headDim(), .d_model = target.hidden(), .vocab_size = target.vocab(),
         .graph_family_policy = WorkspaceGraphFamilyPolicy::SerialDeviceFamilyLargestParticipant}));
    auto context = IDeviceContext::create(device, 1);
    ASSERT_TRUE(context);
    DeviceGraphExecutor executor;
    executor.setArena(&arena);
    const auto rootBytes = [&](B id) {
        const auto *t = arena.getTensor(id);
        return std::span(static_cast<const std::byte *>(t->raw_data()), t->size_bytes());
    };
    const auto writeGuard = [&](B id, int fill) {
        std::memset(mutableRaw(id), fill, arena.getTensor(id)->size_bytes());
        arena.markWritten(id, device, nullptr);
    };
    const auto bind = [&](int position, int live) {
        std::copy_n(prompt.data() + position, live, tokens);
        for (int row = 0; row < live; ++row) positions[row] = position + row;
        arena.markWritten(tokensRole, device, nullptr);
        arena.markWritten(positionsRole, device, nullptr);
    };
    // Controlled same-history snapshots are deliberately CPU test-only; the
    // runtime neither mirrors committed banks nor replays the singleton oracle.
    using Snapshot = std::array<std::vector<std::byte>, durable.size()>;
    const auto snapshot = [&]() {
        Snapshot result;
        for (std::size_t i = 0; i < durable.size(); ++i)
        {
            auto bytes = rootBytes(durable[i]);
            result[i].assign(bytes.begin(), bytes.end());
        }
        return result;
    };
    const auto restore = [&](const Snapshot &s) {
        for (std::size_t i = 0; i < durable.size(); ++i)
        {
            std::memcpy(mutableRaw(durable[i]), s[i].data(), s[i].size());
            arena.markWritten(durable[i], device, nullptr);
        }
    };
    const auto rowTape = static_cast<std::size_t>(manifest->captureWidth()) * sizeof(float);
    const auto packedRing = [&](std::span<const std::byte> bytes) {
        std::memcpy(mutableRaw(B::DSPARK_RING), bytes.data(), bytes.size());
        arena.markWritten(B::DSPARK_RING, device, nullptr);
    };
    // Two actual prefill graphs share fixed roots. Replay only their captured
    // suffix through the singleton diagnostic context; no target recomputation
    // or dry-run substitutes for the production prefill publication.
    const auto comparePrefill = [&](ComputeGraph &graph, int begin, int count) {
        const auto initialRing = snapshot().back();
        writeGuard(tapeRole, 0xa5);
        ASSERT_TRUE(executor.execute(graph, context.get()));
        const auto actualRing = snapshot().back();
        ASSERT_NE(actualRing, initialRing);
        const auto bytes = rootBytes(tapeRole);
        const std::vector tape(bytes.begin(), bytes.end());
        const int surviving = std::min(count, manifest->window());
        ASSERT_TRUE(std::ranges::all_of(bytes.subspan(surviving * rowTape), [](std::byte b) { return b == std::byte{0xa5}; }));
        packedRing(initialRing);
        for (int row = 0; row < surviving; ++row)
        {
            bind(begin + count - surviving + row, 1);
            std::memcpy(mutableRaw(tapeRole), tape.data() + row * rowTape, rowTape);
            arena.markWritten(tapeRole, device, nullptr);
            ASSERT_TRUE(executor.execute(singleContext, context.get()));
        }
        EXPECT_EQ(snapshot().back(), actualRing) << "prefill must publish only its surviving exact position suffix";
    };
    for (const auto id : durable) writeGuard(id, 0);
    ASSERT_TRUE(cache->importModelStateFrontier(0, 0, nullptr));
    ASSERT_NO_FATAL_FAILURE(comparePrefill(largePrefill, 0, prefixRows));
    ASSERT_TRUE(cache->importModelStateFrontier(0, prefixRows, nullptr));
    ASSERT_NO_FATAL_FAILURE(comparePrefill(smallPrefill, prefixRows, suffixRows));
    for (const auto id : durable) writeGuard(id, 0);
    ASSERT_TRUE(cache->importModelStateFrontier(0, 0, nullptr));
    for (int p = 0; p < frontier; ++p)
    {
        bind(p, 1);
        ASSERT_TRUE(executor.execute(m1, context.get()));
        ASSERT_TRUE(executor.execute(singleContext, context.get()));
        ASSERT_TRUE(cache->importModelStateFrontier(0, p + 1, nullptr));
    }
    const auto initial = snapshot();
    ASSERT_TRUE(std::ranges::any_of(initial.back(), [](std::byte b) { return b != std::byte{}; }));
    const auto rowLogits = static_cast<std::size_t>(target.vocab()) * sizeof(float);
    for (const auto &[live, accept] : std::array{std::pair{width, width}, std::pair{1, 0}, std::pair{2, 1}, std::pair{width, 2}})
    {
        SCOPED_TRACE("grouped width " + std::to_string(live) + " committed " + std::to_string(accept));
        restore(initial);
        ASSERT_TRUE(cache->importModelStateFrontier(0, frontier, nullptr));
        bind(frontier, live);
        writeGuard(logitsRole, 0xa5);
        writeGuard(tapeRole, 0xa5);
        ASSERT_TRUE(executor.execute(family.leaf(live), context.get()));
        const auto logits = rootBytes(logitsRole), tape = rootBytes(tapeRole);
        const std::vector groupedLogits(logits.begin(), logits.end()), groupedTape(tape.begin(), tape.end());
        EXPECT_EQ(snapshot(), initial);
        EXPECT_EQ(first, frontier); // CPU model-state cache deliberately has no per-layer frontier.
        EXPECT_TRUE(std::ranges::all_of(logits.subspan(live * rowLogits), [](std::byte b) { return b == std::byte{0xa5}; }));
        EXPECT_TRUE(std::ranges::all_of(tape.subspan(live * rowTape), [](std::byte b) { return b == std::byte{0xa5}; }));
        evaluated = live; accepted = live + 1;
        EXPECT_THROW(acceptedState.publish(executor, *context), std::invalid_argument);
        EXPECT_EQ(snapshot(), initial);
        accepted = accept;
        if (accepted > 0)
        {
            ++positions[0];
            EXPECT_THROW(acceptedState.publish(executor, *context), std::invalid_argument);
            EXPECT_EQ(snapshot(), initial);
            bind(frontier, live);
        }
        ASSERT_NO_THROW(acceptedState.publish(executor, *context));
        const auto committed = snapshot();
        EXPECT_EQ(first, frontier);
        EXPECT_EQ(cache->get_cached_tokens(0), 0);
        restore(initial);
        auto serialAccepted = initial;
        for (int row = 0; row < live; ++row)
        {
            bind(frontier + row, 1);
            ASSERT_TRUE(executor.execute(m1, context.get()));
            EXPECT_EQ(std::memcmp(groupedLogits.data() + row * rowLogits, rootBytes(B::LOGITS).data(), rowLogits), 0);
            EXPECT_EQ(std::memcmp(groupedTape.data() + row * rowTape, rootBytes(tapeRole).data(), rowTape), 0);
            ASSERT_TRUE(executor.execute(singleContext, context.get()));
            ASSERT_TRUE(cache->importModelStateFrontier(0, frontier + row + 1, nullptr));
            if (row + 1 == accept) serialAccepted = snapshot();
        }
        EXPECT_EQ(committed, serialAccepted);
        if (accepted > 0) EXPECT_NE(committed.back(), initial.back()) << "actual draft ring must change";
        else EXPECT_EQ(committed, initial);
    }
}
} // namespace

TEST(DeepSeekV4CPUExactTargetForwardReplay, OriginalGroupedLogitsHCTapeAndBanksMatchSingletonHistory)
{
    const char *path = std::getenv("LLAMINAR_DSPARK_CONTEXT_REPLAY_DIRECTORY");
    ASSERT_TRUE(path && *path) << "This original-weight replay requires its authenticated fixture directory";
    compareOriginalForward(path);
}
} // namespace llaminar2::test

/** @brief Own the exact fixture's MPI initialization and process retirement. */
int main(int argc, char **argv)
{
    if (const auto terminal = llaminar2::MPISessionOwner::enterProcess(argc, argv)) return *terminal;
    int provided = 0;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) != MPI_SUCCESS) return EXIT_FAILURE;
    int result = EXIT_FAILURE;
    if (provided >= MPI_THREAD_MULTIPLE)
    {
        ::testing::InitGoogleTest(&argc, argv);
        result = RUN_ALL_TESTS();
    }
    else std::fputs("CPU target replay requires MPI_THREAD_MULTIPLE\n", stderr);
    if (MPI_Finalize() != MPI_SUCCESS) return EXIT_FAILURE;
    return result;
}
