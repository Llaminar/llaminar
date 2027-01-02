/**
 * @file Test__DeepSeekV4CPUExactTargetForward.cpp
 * @brief Replay original native target weights and tokens through the CPU verifier and singleton control.
 *
 * No different target graph, test weights or reference precision is substituted.
 * Serial execution is solely the test oracle. The prepared controller shares
 * one cold-quoted workspace for draft, grouped verifier and state publication.
 */
#include "backends/BackendManager.h"
#include "config/OrchestrationConfigDocument.h"
#include "config/OrchestrationConfigParser.h"
#include "config/OrchestrationStartupPolicy.h"
#include "execution/factory/InferenceRunnerFactory.h"
#include "execution/local_execution/device/WorkspaceAllocator.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "execution/local_execution/orchestrators/DeviceGraphOrchestrator.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include "execution/runner/OrchestrationRunner.h"
#include "kernels/cpu/sampling/CPUSamplerPrimitives.h"
#include "loaders/ModelContext.h"
#include "memory/CPUTensorStorageDeclaration.h"
#include "models/deepseek4/DeepSeekV4Config.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUAcceptedState.h"
#include "models/deepseek4/DeepSeekV4NextNCPUGraph.h"
#include "models/deepseek4/DeepSeekV4SpeculativePlan.h"
#include "models/deepseek4/DeepSeekV4SpeculativePrice.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUColdExecutionRequirements.h"
#include "models/deepseek4/DeepSeekV4DSparkCommittedContextGraph.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUExactTarget.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUGeneration.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUWorkspace.h"
#include "planning/MemoryPlanner.h"
#include "planning/OrchestrationCandidateAdmission.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/RankMemoryPlanInputs.h"
#include "models/deepseek4/DeepSeekV4Graph.h"
#include "models/deepseek4/DeepSeekV4VerifierBankPublicationStage.h"
#include "utils/MPISessionOwner.h"
#include "utils/Sha256.h"
#include "../../../utils/CPUExecutionTestGeometry.h"

#include <gtest/gtest.h>
#include <omp.h>
#include <mpi.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <string_view>
#include "models/deepseek4/DeepSeekV4BufferId.h"

namespace llaminar2::test
{
namespace
{
using namespace deepseek4;
using B = BufferId;
constexpr auto tokensRole = B::MTP_VERIFIER_INPUT_TOKENS;
constexpr auto positionsRole = B::MTP_VERIFIER_POSITION_IDS;
constexpr auto logitsRole = B::ALL_POSITION_LOGITS;
constexpr auto tapeRole = deepseek4::DSPARK_CONTEXT_CAPTURE;
constexpr std::array durable{deepseek4::DSV4_RAW_RING, deepseek4::DSV4_COMP_POOL, deepseek4::DSV4_IDX_POOL,
    deepseek4::DSV4_COMP_RING_KV, deepseek4::DSV4_COMP_RING_SCORE, deepseek4::DSV4_IDX_RING_KV, deepseek4::DSV4_IDX_RING_SCORE, deepseek4::DSPARK_RING};

/** @return Directory of the generated fixture (docs/v2/projects/2026-12/DEEPSEEK_V4_SPECULATIVE.md, "Tiny fixtures"). */
std::filesystem::path fixtureDirectory()
{
    const auto *directory = std::getenv("LLAMINAR_DSV4_DRAFTER_FIXTURE_DIRECTORY");
    return directory ? directory : "";
}

/** @return File name of one method's external drafter. */
std::string drafterFile(DrafterMethod method) { return std::string(drafterMethodName(method)) + ".gguf"; }

/** @brief Authenticate the target, this method's drafter and the recorded prompt before execution. @p variant names a subdirectory. */
void authenticateFixture(const std::filesystem::path &path, DrafterMethod method, const std::string &variant = {})
{
    const std::map<std::string, std::string_view> artifacts{
        {"target.gguf", "c1505f74a7ce2a67ca7065ae1332393d956af46fbb00874889a999ab9557871b"},
        {"dspark.gguf", "bae7eb4573ea6fc13a69bd463b522f321cdcec1df7fce97370f4bf6fb2cf0df9"},
        {"nextn.gguf", "0437bba96369b2f462bca52226cbf89cf699a244c22a48bd962ebec5b4f56c4e"},
        {"context.json", "80ecca6f0697ad19e304a5d39b0e889bf55db2b9cc34e74683f76d03201225e1"},
        {"bf16/target.gguf", "32764401e389fd1deeafc94ec0c2e4bcff0ba412f63bbc70af9d623977c1ce92"},
        {"bf16/dspark.gguf", "6613e194aebf3c447877c1c929d62c7cc3cd1bf78911b711068d105893d98ccb"},
        {"bf16/nextn.gguf", "3bf16ca258077bf49eba4cde12a6c301016e95a9b479d53dc789a5288e151e43"}};
    for (const auto &name : {variant + "target.gguf", variant + drafterFile(method), std::string("context.json")})
    {
        const auto actual = sha256FileHex(path / name);
        ASSERT_TRUE(actual) << name;
        ASSERT_EQ(*actual, artifacts.at(name)) << name;
    }
}

/** @brief One target with its drafter and the token histories to verify on it. */
struct ForwardSource
{
    struct History { std::string name; std::vector<std::int32_t> tokens; };
    std::string target, drafter;
    std::vector<History> histories; ///< The first one also sizes the prefill graphs; the last three tokens are verified.
    std::filesystem::path output;   ///< Published weights: directory of the grouped logits. Empty for the tiny fixture.
    bool authored = true;           ///< The tiny drafter follows the target's greedy chain, so acceptance counts are known.
};

/** @brief Compare native target leaves at recorded histories and exact acceptance widths. */
void compareOriginalForward(const ForwardSource &source, DrafterMethod method)
{
    const bool published = !source.output.empty();
    ASSERT_FALSE(source.histories.empty());
    const auto &prompt = source.histories.front().tokens;
    const std::int32_t *history = prompt.data();
    // The whole five-token block and its anchor. On the fixture these six rows also cross a wrap of the 16-row window.
    const int width = published ? 3 : 6;
    constexpr int contextLimit = 256;
    ASSERT_GT(prompt.size(), static_cast<std::size_t>(width));
    int frontier = static_cast<int>(prompt.size()) - width;
    constexpr int suffixRows = 2;
    const int prefillRows = static_cast<int>(prompt.size());
    const int prefixRows = prefillRows - suffixRows;
    const auto device = DeviceId::cpu();
    initCPUBackend(-1);
    std::vector<std::string> arguments{"dspark-cpu-exact-target", "-m", source.target,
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
    load.shared_predictor.emplace(source.drafter);
    load.predictor_materialization = SharedPredictorMaterialization::Active;
    auto model = ModelContext::create(source.target, load);
    ASSERT_TRUE(model);
    std::shared_ptr<const DeepSeekV4DrafterManifest> manifest(model, model->concreteLoader().drafterManifest());
    ASSERT_TRUE(manifest);
    const DeepSeekV4Config target(model->model());
    const DSparkDraftHeadPolicy draftLaw{.topK = 5, .topP = 1.f, .temperature = 1.f};
    const PhysicalMemoryAllocatorIdentity placement{.world_rank = rank, .device = device};
    const auto localMetadata = PlanningModelMetadata::fromPairedTarget(model->concreteLoader());
    const auto metadata = PlanningModelMetadata::deserialize(localMetadata.serialize());
    const auto cold = DSparkCPUColdExecutionRequirements::declare(model->concreteLoader(), metadata, placement,
        contextLimit, width, {.proposalSupport = draftLaw.topK, .targetSupport = 4});
    const auto &canonical = cold->arena();
    const auto &exact = canonical.target();
    const auto added = canonical.entries();
    const auto wasAdded = [&](B id) { return std::ranges::any_of(added, [=](const auto &entry) { return entry.id == id; }); };
    const auto &draftPlan = cold->weights();
    auto bom = draftPlan.extendColdPlan(base->plan(), placement, placement);
    constexpr auto storage = PhysicalMemoryOwner::ActivationArena;
    bom.add(resource->resource(), storage, canonical.activationBytes());
    // The detached replay is a distinct workspace actor from the ordinary
    // runner. Admit its exact serial family via the production planner, not a
    // duplicate of the target-only estimate or an oversized budget.
    EXPECT_THROW((void)DSparkCPUWorkspacePlan::declare(model->concreteLoader(), metadata.tensorIndex(), 0, device, contextLimit),
        std::invalid_argument);
    auto foreign = ModelMemoryProfile::fromGGUF(model->model());
    foreign.tensors.front().K += 1;
    const auto foreignIndex = std::make_shared<const PlanningTensorIndex>(std::move(foreign));
    EXPECT_THROW((void)DSparkCPUWorkspacePlan::declare(model->concreteLoader(), foreignIndex, width, device, contextLimit),
        std::invalid_argument);
    DevicePlanConfig input;
    input.source_tensor_index = metadata.tensorIndex();
    input.dspark_cpu = cold;
    input.world_rank = rank;
    input.device = device;
    input.device_total_bytes = resource->resource().total_bytes;
    input.device_free_bytes = resource->resource().admission_available_bytes;
    input.device_compute_units = omp_get_max_threads(); // The rank planner quotes the same team.
    input.cpu_execution = CPUExecutionGeometry::local();
    input.max_seq_len = contextLimit;
    input.activation_seq_len = prefixRows;
    const auto serialBOM = MemoryPlanner::plan(metadata.memoryProfile(), {input});
    ASSERT_EQ(serialBOM.devices.size(), 1u);
    const auto &pairedBOM = serialBOM.devices.front().bom();
    ASSERT_EQ(pairedBOM.bytes(PhysicalMemoryOwner::AdditionalModelWeights), draftPlan.retainedBytes());
    const auto serialWorkspaceBytes = serialBOM.devices.front().workspace_bytes();
    ASSERT_GT(serialWorkspaceBytes, 0u);
    auto ordinaryInput = input;
    ordinaryInput.dspark_cpu.reset();
    const auto ordinaryBOM = MemoryPlanner::plan(metadata.memoryProfile(), {ordinaryInput});
    const auto &unpairedBOM = ordinaryBOM.devices.front().bom();
    ASSERT_EQ(pairedBOM.bytes(storage) - unpairedBOM.bytes(storage), canonical.activationBytes());
    ASSERT_EQ(pairedBOM.bytes(PhysicalMemoryOwner::PrimaryModelWeights), unpairedBOM.bytes(PhysicalMemoryOwner::PrimaryModelWeights));
    ASSERT_EQ(pairedBOM.bytes(PhysicalMemoryOwner::WeightLoadStaging),
        std::max(unpairedBOM.bytes(PhysicalMemoryOwner::WeightLoadStaging), draftPlan.hostStagingBytes()));
    ++input.max_seq_len;
    EXPECT_THROW((void)MemoryPlanner::plan(metadata.memoryProfile(), {input}), std::invalid_argument);
    bom.add(resource->resource(), PhysicalMemoryOwner::ExecutionWorkspace, serialWorkspaceBytes);
    auto pma = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(bom.build()), rank);
    auto manager = model->concreteWeightManager();
    ASSERT_TRUE(manager);
    manager->installPhysicalMemoryAuthority(pma);
    InferenceRunnerConfig ordinaryConfig;
    ordinaryConfig.max_seq_len = contextLimit;
    // The diagnostic imports the original activation roots. Its cold quote
    // must use that arena's admitted row envelope, not merely the live prompt.
    ordinaryConfig.activation_seq_len = input.activation_seq_len;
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
    auto sidecar = std::make_shared<const DeepSeekV4PreparedDrafter>(
        DeepSeekV4PreparedDrafter::materializeCPU(model, draftPlan, device, pma));

    // Diagnostic arena imports the original root objects, not a byte copy or
    // second bank owner. Only the exact verifier additions consume new bytes.
    BufferArena arena({.factory = ordinary->tensorFactory(), .physical_memory_authority = pma});
    original->arena()->forEachRegistered([&](B id) {
        if (wasAdded(id)) return;
        auto *root = dynamic_cast<TensorBase *>(original->arena()->getTensor(id));
        if (root && !root->is_view() && root->transferStorageOwner() == root)
            ASSERT_TRUE(arena.registerExternalBuffer(id, root->shared_from_this())) << deepseek4::bufferIdName(id);
    });
    canonical.registerIn(arena);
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
    DeepSeekV4Graph prepared(config, mpi);
    prepared.setModelContext(model);
    prepared.setWeightBindings(makeModelWeightBindings(*ordinary->frozenWeightSet(), device));
    prepared.setPreparedWeightStore(ordinary->preparedWeightStore());
    prepared.setArena(&arena);
    prepared.setBuffers(serial.buffers());
    DSparkCPUGeneration generation(canonical, prepared, *cache, *ordinary->frozenWeightSet(), sidecar, draftLaw, pma);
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
    const auto projectedRole = method == DrafterMethod::LearnedNextN ? deepseek4::NEXTN_CONTEXT_TRUNK : deepseek4::DSPARK_CONTEXT_PROJECTED;
    const DSparkContextAppendArena singletonOperands{{tensor(tapeRole), tapeRole},
        {tensor(projectedRole), projectedRole}, {tensor(deepseek4::DSPARK_CONTEXT_LATENT), deepseek4::DSPARK_CONTEXT_LATENT},
        {tensor(positionsRole), positionsRole}, {tensor(deepseek4::DSPARK_RING), deepseek4::DSPARK_RING}};
    ComputeGraph singleContext;
    const bool nextn = method == DrafterMethod::LearnedNextN;
    singleContext.setTerminalNode(nextn
        ? appendNextNCPUCommittedContext(singleContext, std::nullopt, "fixture.singleton_context", sidecar,
              *borrowedTargetTable(*manifest, *ordinary->frozenWeightSet(), DrafterGlobalWeight::TargetEmbedding, device).tensor,
              {tokens, positions, 1}, arena)
        : DSparkCPUCommittedContextGraph::append(singleContext, std::nullopt, "fixture.singleton_context",
              sidecar, 1, singletonOperands));
    using W = WorkspaceGraphParticipantRole;
    std::vector<WorkspaceGraphParticipant> graphs{{.graph = &m1, .role = W::Decode}, {.graph = &singleContext, .role = W::Prefill}};
    acceptedState.appendWorkspaceParticipants(graphs);
    generation.appendWorkspaceParticipants(graphs);
    for (int rows = 1; rows < width; ++rows) graphs.push_back({.graph = &family.leaf(rows), .role = W::GroupedVerifier});
    WorkspaceAllocator allocator(pma);
    if (!published) ASSERT_GT(prefixRows, manifest->window()) << "the fixture must wrap the drafter's window";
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
    const auto workspaceClaim = [&] { return pma->claimedBytes(device, PhysicalMemoryOwner::ExecutionWorkspace,
        PhysicalMemoryMaterializationKind::NewAllocation); };
    const auto originalClaim = workspaceClaim();
    ASSERT_TRUE(allocator.allocateForGraphFamily(family.leaf(width), W::GroupedVerifier, graphs,
        {.max_seq_len = prefixRows, .serial_family_max_rows = prefixRows, .serial_family_max_compact_rows = width,
         .n_heads = target.heads(), .head_dim = target.headDim(), .d_model = target.hidden(), .vocab_size = target.vocab(),
         .graph_family_policy = WorkspaceGraphFamilyPolicy::SerialDeviceFamilyLargestParticipant}));
    const auto pairedClaim = workspaceClaim() - originalClaim;
    EXPECT_GT(pairedClaim, 0u);
    EXPECT_EQ(pairedClaim, serialWorkspaceBytes);
    ::testing::Test::RecordProperty("paired_workspace_bytes", std::to_string(serialWorkspaceBytes));
    ::testing::Test::RecordProperty("paired_materialized_workspace_bytes", std::to_string(pairedClaim));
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
        std::copy_n(history + position, live, tokens);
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
        std::memcpy(mutableRaw(deepseek4::DSPARK_RING), bytes.data(), bytes.size());
        arena.markWritten(deepseek4::DSPARK_RING, device, nullptr);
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
        const int surviving = std::min(count, manifest->captureRows());
        ASSERT_TRUE(std::ranges::all_of(bytes.subspan(surviving * rowTape), [](std::byte b) { return b == std::byte{0xa5}; }));
        packedRing(initialRing);
        int replay = 0;
        if (nextn && surviving < count)
        {
            // The first retained residual only completes the next row; its own key is outside the window.
            auto seeded = initialRing;
            std::memcpy(seeded.data() + manifest->contextLayout().carryOffset(), tape.data(), rowTape);
            packedRing(seeded);
            replay = 1;
        }
        for (int row = replay; row < surviving; ++row)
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
    const auto prefilledBanks = snapshot();
    const auto terminalLogitsBytes = rootBytes(B::LOGITS);
    const std::vector firstLogits(terminalLogitsBytes.begin(), terminalLogitsBytes.end());
    for (const auto &[historyName, historyTokens] : source.histories)
    {
    SCOPED_TRACE(historyName);
    ASSERT_GT(historyTokens.size(), static_cast<std::size_t>(width));
    ASSERT_LE(historyTokens.size(), prompt.size());
    history = historyTokens.data();
    frontier = first = static_cast<int>(historyTokens.size()) - width;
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
    std::ofstream bank;
    if (published)
    {
        // The row before the verified ones, then the widest grouped forward: one row per position, complete vocabulary.
        bank.open(source.output / (historyName + ".f32"), std::ios::binary);
        bank.write(reinterpret_cast<const char *>(rootBytes(B::LOGITS).data()), static_cast<std::streamsize>(rowLogits));
        ASSERT_TRUE(bank);
    }
    if (!published) ASSERT_NE(frontier / manifest->window(), (frontier + width - 1) / manifest->window()) << "the verified rows must cross a wrap";
    // Every width a transaction can have, and every count of rows its decision can commit.
    for (int live = 1; live <= width; ++live)
    for (int accept = 0; accept <= live; ++accept)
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
        if (published && live == width && accept == width)
        {
            bank.write(reinterpret_cast<const char *>(groupedLogits.data()), static_cast<std::streamsize>(width * rowLogits));
            bank.close();
            ASSERT_TRUE(bank);
        }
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
    // What follows needs the fixture's authored drafter; the public tests cover generation with others.
    if (published || !source.authored) return;
    history = prompt.data();
    first = frontier;

    const auto restart = [&] {
        generation.reset();
        restore(prefilledBanks);
        std::memcpy(mutableRaw(B::LOGITS), firstLogits.data(), firstLogits.size());
        arena.markWritten(B::LOGITS, device, nullptr);
        ASSERT_TRUE(cache->importModelStateFrontier(0, prefillRows, nullptr));
    };
    const auto forceInput = [&](int token, int position) {
        tokens[0] = token;
        positions[0] = position;
        arena.markWritten(tokensRole, device, nullptr);
        arena.markWritten(positionsRole, device, nullptr);
    };
    // Ten outputs cover full acceptance, a wrong first proposal and the carried correction after it.
    constexpr int outputs = 10;
    const DSparkCPUGenerationRequest greedy{.sampling = DSparkCPUGreedyRequest{}, .comparisons = 2, .seed = 42, .stops = {}};
    auto adaptive = greedy;
    adaptive.depth = DSparkVerificationDepthMode::ConfidenceCost;
    adaptive.price = speculativeTransactionPrice(method, SpeculativeCostCurve::CPU);
    // Equal cost for every depth always drafts to the cap; a steep one never pays for a proposal.
    constexpr std::array<std::uint64_t, 3> free{10, 10, 10}, steep{10, 1000, 2000};
    auto eager = adaptive, reluctant = adaptive;
    eager.price = {free.data(), 3};
    reluctant.price = {steep.data(), 3};
    auto penalized = greedy;
    Sampler penaltyHistory(1);
    const SamplingParams penaltyLaw{.temperature = 0.f, .presence_penalty = 1.5f, .frequency_penalty = 0.5f};
    penalized.sampling = DSparkCPUSamplerRequest{penaltyLaw, &penaltyHistory};
    // One call publishes the prompt's own token or one transaction, so a request takes several.
    struct Total { std::vector<std::int32_t> tokens; int attempted = 0, accepted = 0, rejected = 0, verifierRows = 0; bool paused = true, stopped = false; };
    const auto drive = [&](std::int32_t &position, int window) {
        Total total;
        const int widest = greedy.comparisons + 1, start = position;
        while (total.paused && static_cast<int>(total.tokens.size()) < outputs)
        {
            const bool begins = total.tokens.empty();
            const auto step = generation.decode(executor, *context, position,
                DecodeStepBudget::capped(outputs - static_cast<int>(total.tokens.size()), window));
            EXPECT_FALSE(step.tokens.empty()) << "an empty step would end the request for its caller";
            if (step.tokens.empty()) break;
            EXPECT_LE(static_cast<int>(step.tokens.size()), begins ? 1 : widest);
            if (begins) EXPECT_TRUE(step.verifierRows == 0 && step.committed == 0 && position == start) << "the first token needs no target row";
            else EXPECT_GT(step.transactions, 0);
            total.tokens.insert(total.tokens.end(), step.tokens.begin(), step.tokens.end());
            total.attempted += step.attempted;
            total.accepted += step.accepted;
            total.rejected += step.rejectedTransactions;
            total.verifierRows += step.verifierRows;
            total.paused = step.paused;
            total.stopped = step.stopped;
        }
        return total;
    };
    struct Case { const char *name; const DSparkCPUGenerationRequest &request; int window; };
    for (const auto &[name, request, window] : {Case{"fixed", greedy, outputs}, Case{"fixed, narrow windows", greedy, 2},
             Case{"adaptive", adaptive, outputs}, Case{"eager", eager, outputs}, Case{"reluctant", reluctant, outputs},
             Case{"penalized", penalized, 3}})
    {
        SCOPED_TRACE(name);
        penaltyHistory.reset_history();
        ASSERT_NO_FATAL_FAILURE(restart());
        std::int32_t position = prefillRows;
        generation.admit(request);
        EXPECT_THROW(generation.admit(request), std::invalid_argument);
        const auto run = drive(position, window);
        const auto &generated = run.tokens;
        EXPECT_FALSE(run.paused);
        EXPECT_FALSE(run.stopped);
        ASSERT_EQ(generated.size(), outputs);
        if (&request == &reluctant) EXPECT_EQ(run.attempted, 0);
        else EXPECT_GT(run.attempted, 0);
        if (window == outputs && (&request == &greedy || &request == &eager))
        {
            // python/reference/deepseek4_nextn.py records the same four transactions with two proposals each:
            // both accepted, both accepted, the wrong link rejected first, both accepted.
            EXPECT_EQ(run.accepted, 6) << "the authored drafter must commit multi-row windows";
            EXPECT_EQ(run.rejected, 1) << "the authored wrong link must reject a proposal";
            EXPECT_EQ(run.attempted, 8);
        }
        const auto actualBanks = snapshot();
        const auto committed = position - prefillRows;
        ASSERT_GE(committed, outputs - 1);
        ASSERT_LE(committed, outputs);
        EXPECT_THROW((void)generation.decode(executor, *context, position, DecodeStepBudget::window(1)), std::invalid_argument);
        ASSERT_NO_FATAL_FAILURE(restart());
        Sampler serialHistory(1);
        for (int row = 0; row < outputs; ++row)
        {
            int expected = -1;
            float value = 0.f;
            const auto *logits = static_cast<const float *>(arena.getTensor(B::LOGITS)->raw_data());
            if (&request == &penalized)
            {
                expected = serialHistory.sample(logits, target.vocab(), penaltyLaw);
                serialHistory.record_token(expected);
            }
            else ASSERT_EQ(cpu_sampling::select_topk(logits, target.vocab(), 1, &value, &expected), 1);
            EXPECT_EQ(generated[row], expected);
            if (row < committed)
            {
                forceInput(expected, prefillRows + row);
                ASSERT_TRUE(executor.execute(m1, context.get()));
                ASSERT_TRUE(executor.execute(singleContext, context.get()));
                ASSERT_TRUE(cache->importModelStateFrontier(0, prefillRows + row + 1, nullptr));
            }
        }
        EXPECT_EQ(actualBanks, snapshot());
    }

    const DSparkCPUGenerationRequest stochastic{.sampling = DSparkCPUCompactRequest{4, 0.94f, 0.8f},
        .comparisons = 2, .seed = 42, .stops = {}};
    std::vector<std::int32_t> seeded;
    Snapshot seededBanks;
    auto general = stochastic;
    Sampler generalHistory(1);
    general.sampling = DSparkCPUSamplerRequest{{.temperature = 0.8f, .top_k = 0, .top_p = 0.94f, .repetition_penalty = 1.1f}, &generalHistory};
    for (const auto &[fullVocabulary, pass] : {std::pair{false, 0}, {false, 1}, {true, 0}, {true, 1}})
    {
        SCOPED_TRACE(fullVocabulary ? "full vocabulary with penalties" : "compact");
        generalHistory.reset_history();
        ASSERT_NO_FATAL_FAILURE(restart());
        std::int32_t position = prefillRows;
        generation.admit(fullVocabulary ? general : stochastic);
        const auto observed = drive(position, outputs);
        ASSERT_EQ(observed.tokens.size(), outputs);
        EXPECT_GT(observed.attempted, 0);
        EXPECT_GT(observed.verifierRows, 0);
        if (pass == 0)
        {
            seeded.assign(observed.tokens.begin(), observed.tokens.end());
            seededBanks = snapshot();
        }
        else
        {
            EXPECT_TRUE(std::ranges::equal(observed.tokens, seeded));
            EXPECT_EQ(snapshot(), seededBanks);
        }
    }

    ASSERT_NO_FATAL_FAILURE(restart());
    const std::int32_t authored = prompt.front(), stop = prompt.back();
    std::int32_t position = prefillRows;
    auto forced = greedy;
    forced.stops = {&stop, 1};
    generation.admit(forced);
    EXPECT_EQ(generation.force(executor, *context, position, authored), DSparkCPUForcedOutput::PendingInput);
    EXPECT_EQ(position, prefillRows);
    EXPECT_EQ(snapshot(), prefilledBanks);
    EXPECT_EQ(generation.force(executor, *context, position, stop), DSparkCPUForcedOutput::Stopped);
    EXPECT_EQ(position, prefillRows + 1);
    const auto forceBanks = snapshot();
    ASSERT_NO_FATAL_FAILURE(restart());
    forceInput(authored, prefillRows);
    ASSERT_TRUE(executor.execute(m1, context.get()));
    ASSERT_TRUE(executor.execute(singleContext, context.get()));
    EXPECT_EQ(forceBanks, snapshot());
}
/** @brief Materialize a real prepared pair on the ordinary factory and retire all its physical borrowers. */
void checkPairedFactory(const std::filesystem::path &path, DrafterMethod method)
{
    ASSERT_NO_FATAL_FAILURE(authenticateFixture(path, method));
    std::ifstream file(path / "context.json");
    const auto recorded = nlohmann::json::parse(file);
    const auto prompt = recorded.at("prompt").get<std::vector<std::int32_t>>();
    constexpr int width = 3, context = 256, suffix = 2;
    ASSERT_GT(prompt.size(), static_cast<std::size_t>(width + suffix));
    const int prefix = static_cast<int>(prompt.size()) - suffix;
    const auto device = DeviceId::cpu();
    initCPUBackend(-1);
    std::vector<std::string> arguments{"dspark-cpu-factory-contract", "-m", (path / "target.gguf").string(),
        "--mpi-procs", "1", "--context-length", std::to_string(context), "--device", "cpu:0",
        "--no-mtp", "--no-prefix-cache", "--moe-residency-maintenance", "off"};
    std::vector<char *> argv;
    for (auto &arg : arguments) argv.push_back(arg.data());
    auto cfg = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
    publishOrchestrationStartupPolicy(cfg);
    OrchestrationRunner quote(std::move(cfg), createExecutionPlanBuilder());
    ASSERT_TRUE(quote.initializeForDryRun()) << quote.lastError();
    auto originalPMA = quote.physicalMemoryAuthority();
    ASSERT_TRUE(originalPMA && originalPMA->admission());
    const int rank = originalPMA->worldRank();
    const PhysicalMemoryAllocatorIdentity placement{.world_rank = rank, .device = device};
    const auto *resource = originalPMA->admission()->plan().find(placement);
    ASSERT_NE(resource, nullptr);
    const auto observation = resource->resource();
    quote.shutdown();
    originalPMA.reset();

    auto mpi = MPIContextFactory::self();
    ModelContextConfig load;
    load.mpi_ctx = mpi;
    load.shared_predictor.emplace((path / drafterFile(method)).string());
    load.predictor_materialization = SharedPredictorMaterialization::Active;
    auto model = ModelContext::create((path / "target.gguf").string(), load);
    ASSERT_TRUE(model);
    auto &loader = model->concreteLoader();
    const auto metadata = PlanningModelMetadata::fromPairedTarget(loader);
    const auto cold = DSparkCPUColdExecutionRequirements::declare(loader, metadata, placement, context, width,
        {.proposalSupport = 5, .targetSupport = 4});
    DevicePlanConfig input;
    input.source_tensor_index = metadata.tensorIndex();
    input.dspark_cpu = cold;
    input.world_rank = rank;
    input.device = device;
    input.device_total_bytes = observation.total_bytes;
    input.device_free_bytes = observation.admission_available_bytes;
    input.device_compute_units = omp_get_max_threads(); // The rank planner quotes the same team.
    input.cpu_execution = CPUExecutionGeometry::local();
    input.max_seq_len = context;
    input.activation_seq_len = prefix;
    input.kv_precision = "q16_1";
    input.native_source_placement = loader.nativeWeightSourcePlacement();
    input.native_weight_load_staging = quoteCPUWeightSourceStaging(metadata.memoryProfile(), input,
        configuredGPUWeightLoadMemoryPolicy(), WeightPrecision::NATIVE, input.native_source_placement);
    input.weight_load_staging.host_bytes = input.native_weight_load_staging ? input.native_weight_load_staging->physical_bytes : 0;
    const auto plan = MemoryPlanner::plan(metadata.memoryProfile(), {input});
    ASSERT_TRUE(plan.fits());
    auto pma = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.admit()), rank);
    model->concreteWeightManager()->installPhysicalMemoryAuthority(pma);
    InferenceRunnerConfig runnerConfig;
    runnerConfig.dspark_cpu = cold;
    runnerConfig.max_seq_len = context;
    runnerConfig.activation_seq_len = prefix;
    runnerConfig.prefix_cache.enabled = false;
    runnerConfig.moe_rebalance.mode = MoERebalanceRuntimeMode::Off;
    auto runner = createInferenceRunner(model, mpi, device, runnerConfig);
    auto *original = dynamic_cast<DeviceGraphOrchestrator *>(runner.get());
    ASSERT_TRUE(original && original->hasPreparedDSparkCPUProgram());
    constexpr auto fresh = PhysicalMemoryMaterializationKind::NewAllocation;
    constexpr auto draftOwner = PhysicalMemoryOwner::AdditionalModelWeights;
    constexpr auto workspaceOwner = PhysicalMemoryOwner::ExecutionWorkspace;
    EXPECT_EQ(pma->claimedBytes(device, draftOwner, fresh), cold->weights().retainedBytes());
    const auto liveWorkspace = pma->claimedBytes(device, workspaceOwner, fresh);
    EXPECT_EQ(liveWorkspace, plan.devices.front().workspace_bytes());
    const auto *definition = dynamic_cast<const DeepSeekV4Graph *>(original->graphBuilder());
    ASSERT_TRUE(definition && definition->arena());
    const auto *ring = definition->arena()->getTensor(deepseek4::DSPARK_RING);
    ASSERT_TRUE(ring && ring->size_bytes());
    const auto *bytes = static_cast<const std::byte *>(ring->raw_data());
    const auto replayPrefill = [&] {
        ASSERT_TRUE(original->forwardPrefill(prompt.data(), prefix));
        ASSERT_TRUE(original->forwardPrefill(prompt.data() + prefix, suffix));
        EXPECT_EQ(original->getPosition(), static_cast<int>(prompt.size()));
        EXPECT_EQ(pma->claimedBytes(device, workspaceOwner, fresh), liveWorkspace);
        EXPECT_TRUE(std::ranges::any_of(std::span(bytes, ring->size_bytes()), [](std::byte value) { return value != std::byte{}; }));
    };
    ASSERT_NO_FATAL_FAILURE(replayPrefill());
    const std::vector first(bytes, bytes + ring->size_bytes());
    original->resetInferenceState(InferenceStateResetRequest::requestBoundary("paired-factory-lifecycle"));
    EXPECT_EQ(original->getPosition(), 0);
    ASSERT_NO_FATAL_FAILURE(replayPrefill());
    EXPECT_TRUE(std::ranges::equal(first, std::span(bytes, ring->size_bytes())));
    runner.reset();
    EXPECT_EQ(pma->claimedBytes(device, draftOwner, fresh), 0u);
    EXPECT_EQ(pma->claimedBytes(device, workspaceOwner, fresh), 0u);
}
/** @brief Drive the actual public fixed CPU pair through request boundaries on recorded original weights. */
void checkPublicCPUGeneration(const std::filesystem::path &path, DrafterMethod method)
{
    ASSERT_NO_FATAL_FAILURE(authenticateFixture(path, method));
    initCPUBackend(-1);
    std::ifstream file(path / "context.json");
    const auto prompt = nlohmann::json::parse(file).at("prompt").get<std::vector<std::int32_t>>();
    const auto request = [&](bool active) {
        std::vector<std::string> arguments{"dspark-cpu-public", "-m", (path / "target.gguf").string(),
            "--mtp-model", (path / drafterFile(method)).string(), "--mpi-procs", "1", "--context-length", "256",
            "--device", "cpu:0", "--no-prefix-cache", "--moe-residency-maintenance", "off", "--top-k", "4",
            active ? "--mtp" : "--no-mtp", "--mtp-depth-policy", "fixed", "--mtp-draft-tokens", "2"};
        std::vector<char *> argv;
        for (auto &arg : arguments) argv.push_back(arg.data());
        auto config = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
        publishOrchestrationStartupPolicy(config);
        return config;
    };
    constexpr int outputs = 10;
    const SamplingParams greedy{.temperature = 0.f, .seed = 42};
    std::vector<std::int32_t> expected;
    {
        OrchestrationRunner ordinary(request(false), createExecutionPlanBuilder());
        ASSERT_TRUE(ordinary.initialize()) << ordinary.lastError();
        ordinary.setStopTokens({});
        const auto result = ordinary.generate(prompt, outputs, greedy);
        ASSERT_TRUE(result.success()) << result.error;
        ASSERT_EQ(result.tokens.size(), outputs);
        expected = result.tokens;
        ordinary.shutdown();
    }

    OrchestrationRunner paired(request(true), createExecutionPlanBuilder());
    ASSERT_TRUE(paired.initialize()) << paired.lastError();
    const auto pma = paired.physicalMemoryAuthority();
    ASSERT_TRUE(pma && pma->admission());
    constexpr auto fresh = PhysicalMemoryMaterializationKind::NewAllocation;
    const auto device = paired.primaryDeviceId();
    const auto draftBytes = pma->claimedBytes(device, PhysicalMemoryOwner::AdditionalModelWeights, fresh);
    const auto workspaceBytes = pma->claimedBytes(device, PhysicalMemoryOwner::ExecutionWorkspace, fresh);
    ASSERT_GT(draftBytes, 0u);
    ASSERT_GT(workspaceBytes, 0u);
    paired.setStopTokens({});
    const auto hard = paired.generate(prompt, outputs, greedy);
    ASSERT_TRUE(hard.success()) << hard.error;
    EXPECT_EQ(hard.tokens, expected);
    const auto hardStats = paired.requestRuntimeSummary().mtp_request;
    EXPECT_TRUE(hardStats.enabled);
    EXPECT_GT(hardStats.draft_steps, 0);
    EXPECT_GT(paired.prefixStateProbe().mtp_transaction_commits, 0);
    EXPECT_FALSE(paired.decodeStep().success()) << "A terminal cap must not be resumed";
    paired.clearCache();
    EXPECT_EQ(paired.currentPosition(), 0);
    paired.setSamplingParams(greedy);
    ASSERT_TRUE(paired.prefill(prompt)) << paired.lastError();
    EXPECT_FALSE(paired.prefill(prompt)) << "A new prefill must not overwrite live paired state";
    EXPECT_THROW(paired.setStopTokens({expected.front()}), std::invalid_argument);
    EXPECT_THROW(paired.setSamplingParams(greedy), std::invalid_argument);
    paired.setDecodeStepBudget(DecodeStepBudget::window(1));
    const auto first = paired.decodeStep();
    ASSERT_TRUE(first.success()) << first.error;
    ASSERT_EQ(first.tokens, (std::vector<std::int32_t>{expected.front()}));
    EXPECT_FALSE(first.is_complete);
    EXPECT_EQ(paired.requestRuntimeSummary().mtp_request.draft_steps, 0) << "the prompt already determines the first token";
    std::vector<std::int32_t> rest = first.tokens;
    while (rest.size() < outputs)
    {
        paired.setDecodeStepBudget(DecodeStepBudget::hardLimit(static_cast<int>(outputs - rest.size())));
        const auto step = paired.decodeStep();
        ASSERT_TRUE(step.success()) << step.error;
        ASSERT_FALSE(step.tokens.empty());
        ASSERT_LE(step.tokens.size(), 3u) << "a reader waits for one transaction, not for the whole answer";
        rest.insert(rest.end(), step.tokens.begin(), step.tokens.end());
    }
    EXPECT_EQ(rest, expected);
    EXPECT_FALSE(paired.decodeStep().success()) << "a request's own limit must not be resumed";
    paired.clearCache();
    paired.setSamplingParams(greedy);
    const auto single = paired.generate(prompt, 1, greedy);
    ASSERT_TRUE(single.success()) << single.error;
    EXPECT_EQ(single.tokens, first.tokens);
    EXPECT_FALSE(paired.decodeStep().success()) << "a limit of one token ends the request as well";

    const SamplingParams compact{.temperature = 0.8f, .top_k = 4, .top_p = 0.94f, .seed = 42};
    std::vector<std::int32_t> compactTokens;
    for (int pass : {0, 1})
    {
        paired.clearCache();
        paired.setStopTokens({});
        const auto result = paired.generate(prompt, outputs, compact);
        ASSERT_TRUE(result.success()) << result.error;
        EXPECT_EQ(result.tokens.size(), outputs);
        EXPECT_TRUE(paired.requestRuntimeSummary().mtp_request.stochastic_verify);
        if (pass == 0) compactTokens = result.tokens;
        else EXPECT_EQ(result.tokens, compactTokens);
    }
    // The server streams in windows. They must not move a transaction, or a seeded answer would depend on streaming.
    paired.clearCache();
    paired.setStopTokens({});
    paired.setSamplingParams(compact);
    ASSERT_TRUE(paired.prefill(prompt)) << paired.lastError();
    std::vector<std::int32_t> streamed;
    while (streamed.size() < outputs)
    {
        paired.setDecodeStepBudget(DecodeStepBudget::capped(static_cast<int>(outputs - streamed.size()), 7));
        const auto step = paired.decodeStep();
        ASSERT_TRUE(step.success()) << step.error;
        ASSERT_FALSE(step.tokens.empty());
        ASSERT_LE(step.tokens.size(), 7u);
        streamed.insert(streamed.end(), step.tokens.begin(), step.tokens.end());
    }
    EXPECT_EQ(streamed, compactTokens);
    paired.clearCache();
    const auto eos = (expected.front() + 1) % paired.vocabSize();
    paired.setStopTokens({eos});
    paired.setSamplingParams(greedy);
    ASSERT_TRUE(paired.prefill(prompt)) << paired.lastError();
    const auto initial = paired.currentPosition();
    const auto forced = paired.forceDecodeToken(expected.front());
    ASSERT_TRUE(forced.success()) << forced.error;
    EXPECT_FALSE(forced.is_complete);
    EXPECT_EQ(forced.returned_token_commit, ReturnedTokenCommitState::Pending);
    EXPECT_EQ(paired.currentPosition(), initial);
    const auto stop = paired.forceDecodeToken(eos);
    ASSERT_TRUE(stop.success()) << stop.error;
    EXPECT_TRUE(stop.is_complete);
    EXPECT_EQ(stop.returned_token_commit, ReturnedTokenCommitState::NoModelRow);
    EXPECT_EQ(stop.tokens, (std::vector<std::int32_t>{eos}));
    EXPECT_EQ(paired.currentPosition(), initial + 1);
    EXPECT_EQ(paired.requestRuntimeSummary().mtp_request.draft_steps, 0);
    EXPECT_EQ(pma->claimedBytes(device, PhysicalMemoryOwner::AdditionalModelWeights, fresh), draftBytes);
    EXPECT_EQ(pma->claimedBytes(device, PhysicalMemoryOwner::ExecutionWorkspace, fresh), workspaceBytes);
    paired.shutdown();
    EXPECT_EQ(pma->claimedBytes(device, PhysicalMemoryOwner::AdditionalModelWeights, fresh), 0u);
}

/** @brief Construct the public paired CPU rank with its authored RAM or SSD prefix owner. */
OrchestrationConfig pairedPrefixConfig(const std::filesystem::path &path, DrafterMethod method,
    const std::filesystem::path &archive = {}, bool enabled = true, bool speculate = true)
{
    std::vector<std::string> arguments{"dspark-cpu-prefix", "-m", (path / "target.gguf").string(),
        "--mtp-model", (path / drafterFile(method)).string(), "--mpi-procs", "1", "--context-length", "256",
        "--device", "cpu:0", "--moe-residency-maintenance", "off", "--top-k", "4", speculate ? "--mtp" : "--no-mtp",
        "--mtp-depth-policy", "fixed", "--mtp-draft-tokens", "2"};
    if (!enabled) arguments.push_back("--no-prefix-cache");
    else
    {
        arguments.insert(arguments.end(), {"--prefix-cache-ram-budget-mb", "16", "--prefix-cache-block-size", "8",
            "--prefix-cache-terminal-state", "always", "--prefix-cache-moe-policy", "placement-fingerprint"});
        if (archive.empty()) arguments.insert(arguments.end(), {"--prefix-cache-storage", "ram"});
        else arguments.insert(arguments.end(), {"--prefix-cache-storage", "tiered", "--prefix-cache-vram-budget-mb", "0",
            "--prefix-cache-disk-budget-mb", "64", "--prefix-cache-disk-dir", archive.string()});
    }
    std::vector<char *> argv;
    for (auto &arg : arguments) argv.push_back(arg.data());
    auto cfg = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
    publishOrchestrationStartupPolicy(cfg);
    return cfg;
}

/** @brief Compare complete, singleton-suffix and partial warm restores to cold paired requests. */
void checkPublicCPUPrefix(const std::filesystem::path &path, DrafterMethod method)
{
    ASSERT_NO_FATAL_FAILURE(authenticateFixture(path, method));
    initCPUBackend(-1);
    const SamplingParams sampling{.temperature = 0.f, .seed = 42};
    constexpr int outputs = 7, boundary = 16;
    std::ifstream file(path / "context.json");
    const auto prompt = nlohmann::json::parse(file).at("prompt").get<std::vector<std::int32_t>>();
    ASSERT_GT(prompt.size(), boundary + 1);
    const std::vector<std::vector<std::int32_t>> prompts{{prompt.begin(), prompt.begin() + boundary},
        {prompt.begin(), prompt.begin() + boundary + 1}, prompt};
    std::vector<std::vector<std::int32_t>> expected;
    {
        OrchestrationRunner cold(pairedPrefixConfig(path, method, {}, false), createExecutionPlanBuilder());
        ASSERT_TRUE(cold.initialize()) << cold.lastError();
        cold.setStopTokens({});
        for (const auto &tokens : prompts)
        {
            cold.clearCache();
            const auto response = cold.generate(tokens, outputs, sampling);
            ASSERT_TRUE(response.success()) << response.error;
            ASSERT_EQ(response.tokens.size(), outputs);
            expected.push_back(response.tokens);
        }
        cold.shutdown();
    }
    OrchestrationRunner warm(pairedPrefixConfig(path, method), createExecutionPlanBuilder());
    ASSERT_TRUE(warm.initialize()) << warm.lastError();
    warm.setStopTokens({});
    const auto seed = warm.generate(prompts.front(), outputs, sampling);
    ASSERT_TRUE(seed.success()) << seed.error;
    EXPECT_EQ(seed.tokens, expected.front());
    EXPECT_EQ(warm.requestRuntimeSummary().prefix_request.matched_tokens, 0);
    // Overwrite the live banks on both sides before bringing the archive back.
    auto other = prompt;
    std::rotate(other.begin(), other.begin() + 1, other.end());
    ASSERT_NE(other.front(), prompts.front().front());
    warm.clearCache();
    const auto replacement = warm.generate(other, outputs, sampling);
    ASSERT_TRUE(replacement.success()) << replacement.error;
    EXPECT_EQ(warm.requestRuntimeSummary().prefix_request.matched_tokens, 0);
    for (std::size_t test = 0; test < prompts.size(); ++test)
    {
        SCOPED_TRACE(test);
        warm.clearCache();
        const auto response = warm.generate(prompts[test], outputs, sampling);
        ASSERT_TRUE(response.success()) << response.error;
        EXPECT_EQ(response.tokens, expected[test]);
        const auto outcome = warm.requestRuntimeSummary().prefix_request;
        EXPECT_TRUE(outcome.enabled && !outcome.bypassed) << outcome.bypass_reason;
        // The singleton suffix publishes its own reusable partial-block
        // endpoint. The longer prompt must prefer that new 17-row frontier.
        const std::array expectedMatches{boundary, boundary, boundary + 1};
        EXPECT_EQ(outcome.matched_tokens, expectedMatches[test]);
        EXPECT_EQ(outcome.storage_tier, "ram");
        EXPECT_EQ(outcome.partial_hit, test != 0);
        EXPECT_EQ(outcome.terminal_logits_restored, test == 0);
        EXPECT_TRUE(outcome.hit || outcome.partial_hit);
    }
}

/** @brief Select the one SSD operation owned by this fresh native test process. */
enum class CPUPairedSSDPhase { Persist, Reopen };

/** @brief Check archive hydration traffic in addition to response and prefix identity. */
void checkPublicCPUSSD(const std::filesystem::path &path, DrafterMethod method, const std::filesystem::path &archive, CPUPairedSSDPhase phase)
{
    ASSERT_NO_FATAL_FAILURE(authenticateFixture(path, method));
    ASSERT_TRUE(std::filesystem::is_directory(archive));
    initCPUBackend(-1);
    std::ifstream file(path / "context.json");
    auto prompt = nlohmann::json::parse(file).at("prompt").get<std::vector<std::int32_t>>();
    constexpr int boundary = 16, outputs = 7;
    ASSERT_GT(prompt.size(), boundary);
    prompt.resize(boundary);
    const SamplingParams sampling{.temperature = 0.8f, .top_k = 4, .top_p = 0.94f, .seed = 42};
    OrchestrationRunner runner(pairedPrefixConfig(path, method, archive), createExecutionPlanBuilder());
    ASSERT_TRUE(runner.initialize()) << runner.lastError();
    runner.setStopTokens({});
    const auto generated = runner.generate(prompt, outputs, sampling);
    ASSERT_TRUE(generated.success()) << generated.error;
    ASSERT_EQ(generated.tokens.size(), outputs);
    const auto outcome = runner.requestRuntimeSummary().prefix_request;
    ASSERT_TRUE(outcome.enabled && !outcome.bypassed) << outcome.bypass_reason;
    const auto sources = runner.prefixCacheTelemetrySources();
    ASSERT_EQ(sources.size(), 1u);
    ASSERT_TRUE(sources.front().publisher);
    const auto disk = sources.front().publisher->sources().disk;
    ASSERT_TRUE(disk);
    constexpr auto reads = static_cast<std::size_t>(PrefixTierEvent::Read);
    constexpr auto writes = static_cast<std::size_t>(PrefixTierEvent::Write);
    if (phase == CPUPairedSSDPhase::Persist)
    {
        EXPECT_EQ(outcome.matched_tokens, 0);
        runner.clearCache();
        const auto greedy = runner.generate(prompt, outputs, {.temperature = 0.f, .seed = 42});
        ASSERT_TRUE(greedy.success()) << greedy.error;
        runner.shutdown();
        EXPECT_GT(disk->snapshot().activity.bytes[writes], 0u);
        std::ofstream reference(archive / "ssd-control.json");
        reference << nlohmann::json{{"prompt", prompt}, {"response", generated.tokens}, {"greedy", greedy.tokens}}.dump() << '\n';
        reference.close();
        ASSERT_TRUE(reference);
    }
    else
    {
        EXPECT_TRUE(outcome.hit && outcome.terminal_logits_restored);
        EXPECT_EQ(outcome.matched_tokens, boundary);
        EXPECT_EQ(outcome.storage_tier, "disk-hydrated");
        runner.shutdown();
        const auto activity = disk->snapshot().activity;
        EXPECT_GT(activity.bytes[reads], 0u);
        EXPECT_EQ(activity.bytes[writes], 0u);
        ::testing::Test::RecordProperty("disk_read_payload_bytes", std::to_string(activity.bytes[reads]));
        std::ifstream reference(archive / "ssd-control.json");
        ASSERT_TRUE(reference);
        const auto expected = nlohmann::json::parse(reference);
        EXPECT_EQ(expected.at("prompt").get<std::vector<std::int32_t>>(), prompt);
        EXPECT_EQ(expected.at("response").get<std::vector<std::int32_t>>(), generated.tokens);
    }
}

/**
 * @brief Open the archive of one drafter with the other drafter and with none, and require a cold start.
 * @details A restored prefix carries the drafter's own context. Under another drafter that context has another meaning,
 * and without one it is absent. Greedy output does not depend on the drafter, so all three services must agree on it.
 * Each changed service then restores its own prefix from the same store, so its first miss was a refusal and not an
 * unused disk tier.
 */
void checkPublicCPUChangedSources(const std::filesystem::path &path, DrafterMethod method, const std::filesystem::path &archive)
{
    const auto other = method == DrafterMethod::DSparkBlock ? DrafterMethod::LearnedNextN : DrafterMethod::DSparkBlock;
    ASSERT_NO_FATAL_FAILURE(authenticateFixture(path, other));
    initCPUBackend(-1);
    std::ifstream file(archive / "ssd-control.json");
    ASSERT_TRUE(file);
    const auto control = nlohmann::json::parse(file);
    const auto prompt = control.at("prompt").get<std::vector<std::int32_t>>();
    const auto expected = control.at("greedy").get<std::vector<std::int32_t>>();
    for (const bool speculate : {true, false})
        for (const bool own : {false, true})
        {
            SCOPED_TRACE(std::string(speculate ? "the other drafter" : "no drafter") + (own ? ", its own prefix" : ", the foreign prefix"));
            OrchestrationRunner runner(pairedPrefixConfig(path, speculate ? other : method, archive, true, speculate), createExecutionPlanBuilder());
            ASSERT_TRUE(runner.initialize()) << runner.lastError();
            EXPECT_EQ(static_cast<bool>(runner.executionPlan().speculation), speculate);
            runner.setStopTokens({});
            const auto response = runner.generate(prompt, static_cast<int>(expected.size()), {.temperature = 0.f, .seed = 42});
            ASSERT_TRUE(response.success()) << response.error;
            const auto outcome = runner.requestRuntimeSummary().prefix_request;
            EXPECT_TRUE(outcome.enabled && !outcome.bypassed) << outcome.bypass_reason;
            EXPECT_EQ(outcome.hit, own);
            EXPECT_FALSE(outcome.partial_hit);
            EXPECT_EQ(outcome.matched_tokens, own ? static_cast<int>(prompt.size()) : 0);
            if (own) EXPECT_EQ(outcome.storage_tier, "disk-hydrated");
            EXPECT_EQ(response.tokens, expected);
            runner.shutdown();
        }
}

/** @brief Exercise public apply parsing, distributed metadata, and the original rank admission before graph allocation. */
void checkPublicColdAdmission(const std::filesystem::path &path, DrafterMethod method)
{
    ASSERT_NO_FATAL_FAILURE(authenticateFixture(path, method));
    initCPUBackend(-1);
    const auto request = [&](bool active, const char *depth) {
        std::vector<std::string> arguments{"dspark-cpu-rank-cold", "-m", (path / "target.gguf").string(),
            "--mtp-model", (path / drafterFile(method)).string(), "--mpi-procs", "1", "--context-length", "256",
            "--device", "cpu:0", "--no-prefix-cache", "--moe-residency-maintenance", "off",
            active ? "--mtp" : "--no-mtp", "--mtp-depth-policy", depth, "--mtp-draft-tokens", "2"};
        std::vector<char *> argv;
        for (auto &arg : arguments) argv.push_back(arg.data());
        auto cfg = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
        publishOrchestrationStartupPolicy(cfg);
        return cfg;
    };
    std::array<std::size_t, 2> activations{};
    for (bool paired : {false, true})
    {
        OrchestrationRunner runner(request(paired, "fixed"), createExecutionPlanBuilder());
        ASSERT_TRUE(runner.initializeForDryRun()) << runner.lastError();
        const auto &execution = runner.executionPlan();
        ASSERT_EQ(static_cast<bool>(execution.speculation), paired);
        EXPECT_FALSE(retainsMTPGraphCapacity(execution.runtime.mtp));
        const auto pma = runner.physicalMemoryAuthority();
        ASSERT_TRUE(pma && pma->admission());
        const auto device = DeviceId::cpu();
        const auto *planned = pma->admission()->plan().find({pma->worldRank(), device});
        ASSERT_NE(planned, nullptr);
        const auto weightBytes = planned->bytes(PhysicalMemoryOwner::AdditionalModelWeights);
        EXPECT_EQ(weightBytes > 0, paired);
        EXPECT_EQ(pma->claimedBytes(device, PhysicalMemoryOwner::AdditionalModelWeights,
            PhysicalMemoryMaterializationKind::NewAllocation), 0u);
        activations[paired ? 1 : 0] = planned->bytes(PhysicalMemoryOwner::ActivationArena);
        if (paired)
        {
            EXPECT_EQ(execution.speculation->comparisons(), 2);
            EXPECT_EQ(execution.speculation->retainedRows(), 3);
            EXPECT_EQ(execution.speculation->contextLimit(), 256);
        }
        runner.shutdown();
    }
    EXPECT_GT(activations[1], activations[0]);
    OrchestrationRunner adaptive(request(true, "dynamic"), createExecutionPlanBuilder());
    ASSERT_TRUE(adaptive.initializeForDryRun()) << adaptive.lastError();
    ASSERT_TRUE(adaptive.executionPlan().speculation);
    EXPECT_EQ(adaptive.executionPlan().speculation->depthPolicy(), SpeculativeDepthPolicy::ConfidenceCost);
    adaptive.shutdown();
    OrchestrationRunner unsupported(request(true, "observe"), createExecutionPlanBuilder());
    EXPECT_FALSE(unsupported.initializeForDryRun());
    EXPECT_NE(unsupported.lastError().find("depth policy"), std::string::npos) << unsupported.lastError();
}
} // namespace

/** @brief Every case runs once per drafter method, in its own process under CTest. */
/**
 * @brief The automatic search must see the packed drafter, charge it, and keep the request in the saved plan.
 * @details Search and admission read metadata only, so the described cards need not exist.
 */
void checkAutomaticPlanning(const std::filesystem::path &directory, DrafterMethod method)
{
    const auto target = directory / ("packed-" + std::string(drafterMethodName(method))) / "target.gguf";
    const PlanningModelSource source(target.string(), {}, false, PlanningPairPublication::IncludeDrafterCapability);
    ASSERT_TRUE(source.metadata().drafterPair());
    ClusterInventory cluster;
    cluster.world_size = 1;
    auto &rank = cluster.ranks.emplace_back();
    rank.rank = rank.local_rank = rank.node_id = 0;
    rank.hostname = "node";
    rank.numa_nodes = 1;
    rank.cpu.numa_node = 0;
    rank.cpu.memory_bytes = rank.cpu.free_memory_bytes = rank.cpu_memory_bytes = std::size_t{64} << 30;
    rank.cpu_cores = rank.cpu_worker_threads = 8;
    rank.cpu_execution = kSyntheticCPUExecutionGeometry;
    for (int ordinal = 0; ordinal < 2; ++ordinal)
    {
        auto &card = rank.gpus.emplace_back();
        card.type = DeviceType::CUDA;
        card.local_device_id = ordinal;
        card.numa_node = 0;
        card.uuid = "cuda" + std::to_string(ordinal);
        card.name = "NVIDIA GeForce RTX 3090";
        card.memory_bytes = card.free_memory_bytes = std::size_t{24} << 30;
        card.compute_units = 82;
    }
    rank.p2p_cuda.assign(4, true);
    cluster.buildNodeAggregations();
    const auto singleCPU = [&](MTPActivationPolicy policy, bool fixed) {
        OrchestrationConfig request;
        request.model_path = target.string();
        request.max_seq_len = 256;
        request.prefix_cache.enabled = false;
        request.planning_mode = OrchestrationPlanningMode::Automatic;
        request.mtp_activation_policy = policy;
        request.mtp.enabled = policy == MTPActivationPolicy::Enabled;
        if (fixed)
        {
            request.mtp.depth_policy.mode = MTPDepthPolicyMode::Fixed;
            request.mtp.draft_tokens = 2;
        }
        std::optional<AdmittedOrchestrationCandidate> found;
        std::size_t proposals = 0;
        visitAutomaticOrchestrationCandidates(request, source.metadata(), cluster, [&](auto candidate) {
            ++proposals;
            if (found || candidate.strategy != OrchestrationStrategy::SingleDevice ||
                !candidate.config.device_for_this_rank || !candidate.config.device_for_this_rank->isCPU()) return;
            found.emplace(AdmittedOrchestrationCandidate::admit(std::move(candidate), source,
                {.prefill_bucket_rows = {32, 64}, .minimum_prefill_sequence_rows = 1, .maximum_cached_prefill_buckets = 8}));
        });
        if (!found) throw std::runtime_error("no single CPU placement was proposed");
        return std::pair{std::move(*found), proposals};
    };
    const auto bytes = [](const AdmittedOrchestrationCandidate &candidate) {
        return candidate.physicalAdmission().plan().find({0, DeviceId::cpu()})->bytes(PhysicalMemoryOwner::AdditionalModelWeights);
    };
    const auto [off, offProposals] = singleCPU(MTPActivationPolicy::Disabled, false);
    EXPECT_FALSE(off.rankPlans().front().speculation);
    EXPECT_FALSE(off.speculationNote());
    EXPECT_EQ(bytes(off), 0u);
    const auto [automatic, automaticProposals] = singleCPU(MTPActivationPolicy::Automatic, false);
    ASSERT_TRUE(automatic.rankPlans().front().speculation);
    EXPECT_EQ(automatic.rankPlans().front().speculation->method(), method);
    ASSERT_TRUE(automatic.speculationNote());
    EXPECT_TRUE(automatic.speculationNote()->used);
    EXPECT_GT(bytes(automatic), 0u) << "the search must charge the drafter it enables";
    EXPECT_EQ(automaticProposals, offProposals) << "an optional drafter must not remove placements";
    const auto [required, requiredProposals] = singleCPU(MTPActivationPolicy::Enabled, true);
    EXPECT_LT(requiredProposals, automaticProposals) << "a demanded drafter excludes placements that cannot run it";
    // The saved document must resolve to the same speculation on the applying host.
    const auto saved = deserializeOrchestrationConfig(serializeOrchestrationConfig(required.config()));
    EXPECT_EQ(saved.mtp_activation_policy, MTPActivationPolicy::Enabled);
    ExecutionPlanBuilder builder;
    const auto again = ResolvedRankOrchestration::resolve(saved, source.metadata(), cluster, builder, 0);
    ASSERT_TRUE(again.rankPlan().speculation);
    EXPECT_EQ(again.rankPlan().speculation->comparisons(), 2);
    EXPECT_EQ(again.rankPlan().speculation->depthPolicy(), SpeculativeDepthPolicy::Fixed);
    EXPECT_EQ(automatic.config().mtp_activation_policy, MTPActivationPolicy::Automatic);
}

class DeepSeekV4CPUSpeculation : public ::testing::TestWithParam<DrafterMethod>
{
protected:
    void SetUp() override
    { ASSERT_FALSE(fixtureDirectory().empty()) << "set LLAMINAR_DSV4_DRAFTER_FIXTURE_DIRECTORY to the generated fixture"; }
};

TEST_P(DeepSeekV4CPUSpeculation, GroupedLogitsCaptureAndBanksMatchSerialHistory)
{
    const auto path = fixtureDirectory();
    ASSERT_NO_FATAL_FAILURE(authenticateFixture(path, GetParam()));
    std::ifstream file(path / "context.json");
    const auto recorded = nlohmann::json::parse(file);
    ASSERT_EQ(recorded.at("version"), 2);
    compareOriginalForward({.target = (path / "target.gguf").string(), .drafter = (path / drafterFile(GetParam())).string(),
        .histories = {{"fixture", recorded.at("prompt").get<std::vector<std::int32_t>>()}}, .output = {}}, GetParam());
}

/** @test The same transitions on a target with BF16 dense weights, the storage of the published Vision-Exp target. */
TEST_P(DeepSeekV4CPUSpeculation, BF16TargetGroupedRowsMatchSerialHistory)
{
    const auto path = fixtureDirectory();
    ASSERT_NO_FATAL_FAILURE(authenticateFixture(path, GetParam(), "bf16/"));
    std::ifstream file(path / "context.json");
    const auto recorded = nlohmann::json::parse(file);
    compareOriginalForward({.target = (path / "bf16/target.gguf").string(), .drafter = (path / "bf16" / drafterFile(GetParam())).string(),
        .histories = {{"bf16", recorded.at("prompt").get<std::vector<std::int32_t>>()}}, .output = {}, .authored = false}, GetParam());
}

/**
 * @test Published weights: the same byte comparison over the frozen histories of the accuracy panel.
 * @details LLAMINAR_DSV4_FROZEN_VERIFIER names a JSON file with method, target, drafter, workload (a
 * llaminar.deepseek4-frozen-history.v1 descriptor) and output. The logits it leaves there are scored against the
 * PyTorch reference by scripts/ci/deepseek4_verifier_panel.py.
 */
TEST(DeepSeekV4FrozenVerifier, GroupedRowsMatchSerialDecodeOnPublishedWeights)
{
    const char *path = std::getenv("LLAMINAR_DSV4_FROZEN_VERIFIER");
    if (!path || !*path) GTEST_SKIP() << "LLAMINAR_DSV4_FROZEN_VERIFIER is not set";
    std::ifstream file(path);
    ASSERT_TRUE(file);
    const auto inputs = nlohmann::json::parse(file);
    std::ifstream authored(inputs.at("workload").get<std::string>());
    ASSERT_TRUE(authored);
    const auto workload = nlohmann::json::parse(authored);
    ASSERT_EQ(workload.at("schema"), "llaminar.deepseek4-frozen-history.v1");
    ForwardSource source{.target = inputs.at("target").get<std::string>(), .drafter = inputs.at("drafter").get<std::string>(),
        .histories = {}, .output = inputs.at("output").get<std::string>()};
    for (const auto &entry : workload.at("cases"))
    {
        auto tokens = entry.at("prompt_ids").get<std::vector<std::int32_t>>();
        const auto teachers = entry.at("continuation_ids").get<std::vector<std::int32_t>>();
        ASSERT_GE(teachers.size(), 3u);
        tokens.insert(tokens.end(), teachers.begin(), teachers.begin() + 3);
        source.histories.push_back({entry.at("id").get<std::string>(), std::move(tokens)});
    }
    std::ranges::stable_sort(source.histories, std::greater{}, [](const auto &h) { return h.tokens.size(); });
    std::filesystem::create_directories(source.output);
    compareOriginalForward(source, inputs.at("method") == "nextn" ? DrafterMethod::LearnedNextN : DrafterMethod::DSparkBlock);
}

TEST_P(DeepSeekV4CPUSpeculation, FactorySealsAndRetiresThePreparedProgram)
{ checkPairedFactory(fixtureDirectory(), GetParam()); }

TEST_P(DeepSeekV4CPUSpeculation, PublicAdmissionChargesTheDrafterOnlyWhenActive)
{ checkPublicColdAdmission(fixtureDirectory(), GetParam()); }

TEST_P(DeepSeekV4CPUSpeculation, AutomaticPlanningChargesAndPreservesTheDrafter)
{ checkAutomaticPlanning(fixtureDirectory(), GetParam()); }

TEST_P(DeepSeekV4CPUSpeculation, PublicGenerationMatchesOrdinaryDecodeAcrossRequests)
{ checkPublicCPUGeneration(fixtureDirectory(), GetParam()); }

TEST_P(DeepSeekV4CPUSpeculation, RestoredPrefixesMatchColdGeneration)
{ checkPublicCPUPrefix(fixtureDirectory(), GetParam()); }

TEST_P(DeepSeekV4CPUSpeculation, SSDPrefixPersists)
{
    const char *archive = std::getenv("LLAMINAR_DSV4_DRAFTER_ARCHIVE_DIRECTORY");
    if (!archive || !*archive) GTEST_SKIP() << "driven in its own process by run_dspark_public_ssd_lifecycle.py";
    checkPublicCPUSSD(fixtureDirectory(), GetParam(), archive, CPUPairedSSDPhase::Persist);
}

TEST_P(DeepSeekV4CPUSpeculation, SSDPrefixIgnoresChangedSources)
{
    const char *archive = std::getenv("LLAMINAR_DSV4_DRAFTER_ARCHIVE_DIRECTORY");
    if (!archive || !*archive) GTEST_SKIP() << "driven in its own process by run_dspark_public_ssd_lifecycle.py";
    checkPublicCPUChangedSources(fixtureDirectory(), GetParam(), archive);
}

TEST_P(DeepSeekV4CPUSpeculation, SSDPrefixReopens)
{
    const char *archive = std::getenv("LLAMINAR_DSV4_DRAFTER_ARCHIVE_DIRECTORY");
    if (!archive || !*archive) GTEST_SKIP() << "driven in its own process by run_dspark_public_ssd_lifecycle.py";
    checkPublicCPUSSD(fixtureDirectory(), GetParam(), archive, CPUPairedSSDPhase::Reopen);
}

INSTANTIATE_TEST_SUITE_P(Method, DeepSeekV4CPUSpeculation,
    ::testing::Values(DrafterMethod::DSparkBlock, DrafterMethod::LearnedNextN),
    [](const auto &info) { return std::string(drafterMethodName(info.param)); });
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
