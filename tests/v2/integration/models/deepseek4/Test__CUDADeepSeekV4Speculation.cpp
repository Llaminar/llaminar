/**
 * @file Test__CUDADeepSeekV4Speculation.cpp
 * @brief Prove the captured CUDA speculative parent equals serial greedy decode for both drafter methods.
 *
 * Two independent participants share one authenticated tiny native target. The
 * reference is the ordinary single-device CUDA runner: one prefill, then one
 * greedy sample and one committed forward per token. The candidate is the
 * paired runner admitted with the CUDA drafter's cold declaration: the same
 * prefill, then publication windows of the one device-controlled parent that
 * drafts, selects an exact target width, verifies, commits accepted state and
 * appends the response on device. Greedy speculation must emit exactly the
 * serial tokens; a request reset must replay them without recapturing. The
 * compact sampling law is checked with top-k 1, whose only valid output is the
 * greedy chain, and with top-k 4 against its own replay.
 *
 * Both participants are admitted through the real NativeContextPreparation,
 * MemoryPlanner and PhysicalMemoryAuthority path on the observed CUDA device.
 * One process owns exactly one original physical authority, so the serial and
 * paired runners are separate test processes. Both compare against the pinned
 * serial chain, which is also the chain the agreeing draft was authored from;
 * the serial test proves that pin still holds. Serve-level rank orchestration
 * is not exercised here.
 */
#include "backends/BackendManager.h"
#include "backends/HardwareInventory.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/NativeContextPreparation.h"
#include "execution/factory/InferenceRunnerFactory.h"
#include "execution/local_execution/engine/PrefillBucketUtils.h"
#include "execution/local_execution/orchestrators/DeviceGraphOrchestrator.h"
#include "loaders/gpu_pipeline/LoadOrchestrator.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAColdRequirements.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAGeneration.h"
#include "planning/MemoryPlanner.h"
#include "planning/PlanningModelMetadata.h"
#include "utils/DebugEnv.h"
#include "utils/MPIContext.h"
#include "utils/PerfStatsCollector.h"
#include "utils/Sha256.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <optional>
#include <vector>

using namespace llaminar2;

namespace
{
/// Raw prompt IDs on both sides of the 16-row draft window boundary.
const std::vector<std::int32_t> kPrompt{11, 23, 42, 97, 1, 4, 7, 11, 21, 41, 61, 81, 101, 121, 141, 161, 181};
constexpr int kContext = 256;
constexpr int kRetainedRows = 3; ///< Anchor plus two retained comparisons.
constexpr int kComparisons = 2;
constexpr int kOutputs = 12;
/// Serial greedy output of the pinned target, also the draft's Markov chain (see fixture()).
constexpr std::array<std::int32_t, kOutputs> kSerialChain{
    113805, 55517, 119894, 84708, 125925, 3764, 121113, 5061, 112733, 128900, 123286, 37046};

/** @brief Retire the real source even when a test assertion aborts its payload scope. */
struct OriginalSourceRetirement
{
    NativeContextPreparation &source;
    bool admitted = false;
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

/** @brief One captured law and depth policy. */
struct Case
{
    DrafterMethod method;
    deepseek4::DSparkCUDALaw law = deepseek4::DSparkCUDAGreedyRequest{};
    deepseek4::DSparkVerificationDepthMode depth = deepseek4::DSparkVerificationDepthMode::Fixed;
    int chunkRows = kContext; ///< Widest admitted prefill chunk.
    bool bf16Target = false;  ///< Target with BF16 dense matrices, so that only the drafter has Q8_0 ones.
};

/** @return File of one method's Q8_0 drafter. */
std::string drafterFile(DrafterMethod method) { return std::string(drafterMethodName(method)) + "-q8.gguf"; }

/** @return Authenticated fixture directory, or empty after recording a failure. */
std::filesystem::path fixture(std::optional<DrafterMethod> method, bool bf16Target = false)
{
    // Always registered: a missing or wrong file is a loud failure, never a skip.
    const char *root = std::getenv("LLAMINAR_DSV4_DRAFTER_FIXTURE_DIRECTORY");
    if (!root || !*root)
    {
        ADD_FAILURE() << "set LLAMINAR_DSV4_DRAFTER_FIXTURE_DIRECTORY to the generated fixture (DEEPSEEK_V4_SPECULATIVE.md)";
        return {};
    }
    const auto path = bf16Target ? std::filesystem::path(root) / "bf16" : std::filesystem::path(root);
    // Both drafters propose kSerialChain, so every fitting proposal must be accepted. Their projections are
    // Q8_0 because the counted CUDA context append requires it.
    std::map<std::string, std::string> files{{"target.gguf", "c1505f74a7ce2a67ca7065ae1332393d956af46fbb00874889a999ab9557871b"}};
    if (method == DrafterMethod::DSparkBlock) files["dspark-q8.gguf"] = "e1de33d35e7f6b1ae0039fe1b7843f26db4122a70b08fa29d55ddc58784aab13";
    if (method == DrafterMethod::LearnedNextN) files["nextn-q8.gguf"] = "5405a1f992f8745403f08a74466e49737a6e5b482ceafee624f8f34d3469bd8b";
    if (bf16Target)
    {
        // These drafters were not authored to agree with the target.
        files = {{"target.gguf", "32764401e389fd1deeafc94ec0c2e4bcff0ba412f63bbc70af9d623977c1ce92"}};
        if (method == DrafterMethod::DSparkBlock) files["dspark-q8.gguf"] = "abe509aa29ea7b6eab93836700890e984bd5a613325d01eb865d519e593188cc";
        if (method == DrafterMethod::LearnedNextN) files["nextn-q8.gguf"] = "17e66657796d2401c3530f754c44ab2c1072eabe45185c73c5857e7373f62f9a";
    }
    for (const auto &[name, digest] : files) EXPECT_EQ(sha256FileHex(path / name).value_or("<unreadable>"), digest) << name;
    return ::testing::Test::HasFailure() ? std::filesystem::path{} : path;
}

/** @brief Observable outcome of one generation. */
struct Generation
{
    std::vector<std::int32_t> tokens;
    int transactions = 0, accepted = 0, verifierRows = 0;
};

/**
 * @brief Admit one participant on cuda:0 and generate kOutputs greedy tokens, twice across a request reset.
 * @param speculation Null for the ordinary serial runner.
 */
void generate(const std::filesystem::path &path, const Case *speculation, std::array<Generation, 2> &out)
{
    const bool paired = speculation != nullptr;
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

    auto mpi = MPIContextFactory::self();
    ModelContextConfig load;
    load.mpi_ctx = mpi;
    if (paired)
    {
        load.shared_predictor.emplace((path / drafterFile(speculation->method)).string());
        load.predictor_materialization = SharedPredictorMaterialization::Active;
    }
    auto model = ModelContext::create((path / "target.gguf").string(), load);
    ASSERT_TRUE(model);
    model->bindNativeContextPreparation(source);
    auto &loader = model->concreteLoader();
    const auto meta = paired ? PlanningModelMetadata::fromPairedTarget(loader) : PlanningModelMetadata::fromLoader(loader);
    const PhysicalMemoryAllocatorIdentity owner{0, device};
    std::shared_ptr<const deepseek4::DeepSeekV4DSparkCUDAColdRequirements> cold;
    if (paired)
        cold = deepseek4::DeepSeekV4DSparkCUDAColdRequirements::declare(loader, meta, owner, kContext, kRetainedRows,
            {.proposalSupport = 5, .targetSupport = 4}, speculation->depth);

    InferenceRunnerConfig config;
    config.max_seq_len = kContext;
    config.prefix_cache.enabled = false;
    config.moe_rebalance.mode = MoERebalanceRuntimeMode::Off;
    config.dspark_cuda = cold;
    const auto staging = resolveGPUWeightLoadMemoryGeometry(maximumGGUFTensorPayloadBytes(loader.getModel()),
        configuredGPUWeightLoadMemoryPolicy());
    DevicePlanConfig input;
    input.source_tensor_index = meta.tensorIndex();
    input.native_context_preparation = source;
    input.world_rank = 0;
    input.device = device;
    input.adoptDeviceResource(source->originalResource(device));
    input.associated_host_memory = source->originalResource(DeviceId::cpu());
    input.device_compute_units = gpu.compute_units;
    input.runtime_device_policy_available = true;
    input.max_seq_len = kContext;
    input.kv_precision = activationPrecisionToString(resolveKVCacheStoragePrecision(config.kv_cache_precision, false));
    input.prefix_cache = config.prefix_cache;
    input.weight_load_staging = {.device_bytes = staging.staging_bytes, .host_bytes = staging.host_staging_bytes};
    input.ordinary_weight_load_geometry = staging;
    input.dspark_cuda = cold;
    // The runner's resident-capacity admission selects the largest fitting retained bucket.
    const auto &exec = debugEnv().execution;
    auto ladder = normalizePrefillGraphBuckets(exec.prefill_graph_bucket_sizes);
    if (paired) std::erase_if(ladder, [&](int rows) { return rows > speculation->chunkRows; });
    // No default bucket is narrower than the draft window, so a case below it names its own.
    if (ladder.empty()) ladder = {speculation->chunkRows};
    ASSERT_FALSE(ladder.empty());
    const auto resident = MemoryPlanner::planLargestFittingResidentGraphRows(meta.memoryProfile(), {input}, ladder);
    ASSERT_TRUE(resident.fits());
    ASSERT_TRUE(!paired || resident.resident_graph_rows <= speculation->chunkRows);
    config.activation_seq_len = resident.resident_graph_rows;
    source->admitFinal(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(resident.memory_plan.admit()));
    retirement.admitted = true;
    const auto &memory = source->memory();
    model->concreteWeightManager()->installPhysicalMemoryAuthority(memory);

    auto runner = createInferenceRunner(model, mpi, device, config);
    ASSERT_TRUE(runner);
    auto *orchestrator = dynamic_cast<DeviceGraphOrchestrator *>(runner.get());
    ASSERT_TRUE(orchestrator);
    // Seal the native serving family exactly as the ordinary runner setup does.
    const auto buckets = rawPrefillGraphBucketsForResidentCapacity(ladder,
        resident.resident_graph_rows, exec.prefill_graph_min_seq);
    ASSERT_FALSE(buckets.empty());
    ASSERT_EQ(runner->servingGraphPreparationKind(), ServingGraphPreparationKind::NativeDeviceExecutableFamily);
    ASSERT_TRUE(runner->materializeServingGraphFamilyWithoutLaunch({.prefill_bucket_rows = buckets,
        .prefill_pad_token_id = exec.prefill_graph_pad_token_id,
        .main_decode_graph = ServingMainDecodeGraphKind::HistoryBearingSerial}));
    // The paired parent is captured by that same setup transition.
    ASSERT_EQ(orchestrator->hasPreparedDSparkCUDAProgram(), paired);

    for (auto &result : out)
    {
        // Same scheduler the production runner uses for a native captured prefill family.
        ASSERT_TRUE(runner->supportsPrefillChunkSchedule(static_cast<int>(kPrompt.size())));
        const auto policy = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(buckets, 0,
            static_cast<int>(kPrompt.size()), PrefillChunkWidthPolicy::RetainedPadding);
        ASSERT_TRUE(runner->forwardPrefillChunkSchedule(kPrompt.data(), static_cast<int>(kPrompt.size()), policy,
            exec.prefill_graph_pad_token_id, /*allow_padded_execution=*/true));
        if (!paired)
        {
            for (int i = 0; i < kOutputs; ++i)
            {
                const int token = runner->sampleGreedyOnDevice();
                ASSERT_GE(token, 0);
                result.tokens.push_back(token);
                if (i + 1 < kOutputs) ASSERT_TRUE(runner->forward(&token, 1));
            }
        }
        else
        {
            // Equal prices make the adaptive policy extend as long as the drafter has any confidence.
            static constexpr std::array<std::uint64_t, kRetainedRows> prices{10, 10, 10};
            orchestrator->admitDSparkCUDARequest({.sampling = speculation->law, .comparisons = kComparisons, .seed = 42, .stops = {},
                .price = speculation->depth == deepseek4::DSparkVerificationDepthMode::ConfidenceCost
                    ? deepseek4::DSparkVerificationPrice{prices.data(), kRetainedRows} : deepseek4::DSparkVerificationPrice{}});
            // A one-token publication window pauses; the hard limit resumes the same request.
            const auto first = orchestrator->decodeDSparkCUDAWindow(DecodeStepBudget::window(1));
            EXPECT_TRUE(first.paused);
            result.tokens.assign(first.tokens.begin(), first.tokens.end());
            const auto rest = orchestrator->decodeDSparkCUDAWindow(DecodeStepBudget::hardLimit(kOutputs - 1));
            EXPECT_FALSE(rest.paused);
            result.tokens.insert(result.tokens.end(), rest.tokens.begin(), rest.tokens.end());
            result.transactions = first.transactions + rest.transactions;
            result.accepted = first.accepted + rest.accepted;
            result.verifierRows = first.verifierRows + rest.verifierRows;
        }
        runner->resetInferenceState(InferenceStateResetRequest::requestBoundary("dspark-cuda-generation"));
        ASSERT_EQ(orchestrator->getPosition(), 0);
    }
    runner.reset();
    model.reset();
}
} // namespace

/** @test Ordinary serial greedy decode equals the pinned chain, and replays it after a reset. */
TEST(CUDADeepSeekV4SpeculationReplay, SerialGreedyReference)
{
    const auto path = fixture(std::nullopt);
    ASSERT_FALSE(path.empty());
    std::array<Generation, 2> serial{};
    ASSERT_NO_FATAL_FAILURE(generate(path, nullptr, serial));
    for (const auto &run : serial)
        EXPECT_TRUE(std::equal(run.tokens.begin(), run.tokens.end(), kSerialChain.begin(), kSerialChain.end()))
            << "serial greedy decode no longer produces the chain the agreeing drafters were authored from";
}

class CUDADeepSeekV4Speculation : public ::testing::TestWithParam<DrafterMethod>
{
protected:
    /** @brief Run one case twice across a reset and compare it with serial decode when its output is unique. */
    static void check(const Case &c, bool greedyOutput)
    {
        const auto path = fixture(c.method, c.bf16Target);
        ASSERT_FALSE(path.empty());
        std::array<Generation, 2> runs{};
        ASSERT_NO_FATAL_FAILURE(generate(path, &c, runs));
        for (const auto &run : runs)
        {
            ASSERT_EQ(run.tokens.size(), kSerialChain.size());
            EXPECT_GT(run.transactions, 0);
            EXPECT_GE(run.verifierRows, run.transactions);
            if (!greedyOutput) continue;
            EXPECT_TRUE(std::ranges::equal(run.tokens, kSerialChain)) << "speculation changed the greedy output";
            // Every agreeing proposal must commit: multi-row acceptance is the rule-17 path under test.
            EXPECT_GE(run.accepted, kComparisons) << "the agreeing drafter must commit accepted verifier rows";
        }
        EXPECT_EQ(runs[1].tokens, runs[0].tokens);
        EXPECT_EQ(runs[1].transactions, runs[0].transactions);
        EXPECT_EQ(runs[1].accepted, runs[0].accepted);
        if (c.bf16Target)
        {
            std::printf("BF16_TARGET %s tokens", std::string(drafterMethodName(c.method)).c_str());
            for (const auto token : runs[0].tokens) std::printf(" %d", token);
            std::printf("\n");
        }
        ::testing::Test::RecordProperty("transactions", runs[0].transactions);
        ::testing::Test::RecordProperty("accepted", runs[0].accepted);
    }
};

/** @test Fixed-depth greedy windows equal serial decode across a reset. */
TEST_P(CUDADeepSeekV4Speculation, GreedyFixedDepthMatchesSerial) { check({.method = GetParam()}, true); }

/**
 * @test A prefill chunk shorter than the request context admits and replays the same drafter.
 * @details The published checkpoints prefill in chunks narrower than their context. The committed-context workspace was
 * once declared for the whole context and rejected the chunk-wide position rows.
 */
TEST_P(CUDADeepSeekV4Speculation, ShortPrefillChunkMatchesSerial) { check({.method = GetParam(), .chunkRows = kContext / 4}, true); }

/**
 * @test Chunks narrower than the draft window declare a smaller committed-context workspace and append side by side.
 * @details The 17-token prompt takes three chunks, and the last one wraps the 16-row window.
 */
TEST_P(CUDADeepSeekV4Speculation, NarrowPrefillChunksMatchSerial) { check({.method = GetParam(), .chunkRows = 8}, true); }

/** @test The device's confidence-priced depth changes work, never greedy output. */
TEST_P(CUDADeepSeekV4Speculation, GreedyAdaptiveDepthMatchesSerial)
{ check({.method = GetParam(), .depth = deepseek4::DSparkVerificationDepthMode::ConfidenceCost}, true); }

/** @test The sampled program with one admissible token per row must reproduce greedy decode. */
TEST_P(CUDADeepSeekV4Speculation, TopOneLawMatchesSerial)
{ check({.method = GetParam(), .law = deepseek4::DSparkCUDACompactRequest{1, 1.f, 1.f}}, true); }

/** @test A seeded sampled request repeats after a reset without recapture. */
TEST_P(CUDADeepSeekV4Speculation, SampledRequestReplays)
{ check({.method = GetParam(), .law = deepseek4::DSparkCUDACompactRequest{4, 0.95f, 0.8f}}, false); }

/** @test Without top-k, a nucleus of one token must reproduce greedy decode, and the model's own default law repeats. */
TEST_P(CUDADeepSeekV4Speculation, CompleteVocabularyWithOneTokenMatchesSerial)
{ check({.method = GetParam(), .law = deepseek4::DSparkCUDACompactRequest{0, 1e-6f, 1.f}}, true); }
TEST_P(CUDADeepSeekV4Speculation, CompleteVocabularyReplays)
{ check({.method = GetParam(), .law = deepseek4::DSparkCUDACompactRequest{0, 1.f, 1.f}}, false); }

/** @test The program that reads the token history must reproduce greedy decode while the request's penalties are neutral. */
TEST_P(CUDADeepSeekV4Speculation, NeutralPenaltiesMatchSerial)
{ check({.method = GetParam(), .law = deepseek4::DSparkCUDAGreedyRequest{.penalties = true}}, true); }

/**
 * @test A Q8_0 drafter finds its workspace beside a target that has no Q8_0 matrix.
 * @details The one-row buffers of the joint NextN projection were once declared for decode only. The draft graph has another role, and the
 * missing buffer went unnoticed while a Q8_0 matrix of the target declared the same one. The published UD-Q8_K_XL target has none.
 */
TEST_P(CUDADeepSeekV4Speculation, Q8DrafterOnBF16TargetReplays) { check({.method = GetParam(), .bf16Target = true}, false); }

INSTANTIATE_TEST_SUITE_P(Method, CUDADeepSeekV4Speculation,
    ::testing::Values(DrafterMethod::DSparkBlock, DrafterMethod::LearnedNextN),
    [](const auto &info) { return std::string(drafterMethodName(info.param)); });
