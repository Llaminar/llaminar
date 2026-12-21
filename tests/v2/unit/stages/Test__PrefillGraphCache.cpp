/**
 * @file Test__PrefillGraphCache.cpp
 * @brief Unit tests for PrefillGraphCache state machine, preflight, and invalidation
 *
 * Device-free fixtures verify cache ownership and the physical prefill ladder.
 * The compact serving default must chunk long prompts without reducing context;
 * explicit larger inventories retain their selection and cache-budget coverage.
 * Both GPU backends must preserve the 448-row checkpoint frontier inside the
 * shared 512-row capacity rather than padding that frontier to the arena size.
 */

#include <gtest/gtest.h>
#include "backends/IGPUGraphCapture.h"
#include "backends/IWorkerGPUContext.h"
#include "execution/local_execution/engine/PrefillBucketUtils.h"
#include "execution/local_execution/engine/ForwardGraphTypes.h"
#include "execution/local_execution/engine/ForwardGraphEntryOrdering.h"
#include "execution/local_execution/engine/PrefillGraphCache.h"
#include "execution/compute_stages/stages/MoERoutingStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/GraphReplayEvidence.h"
#include "backends/DeviceId.h"
#include "backends/GPUDeviceContextPool.h"
#include "mocks/MockComputeStage.h"
#include "utils/DebugEnv.h"
#include "utils/PerfStatsCollector.h"
#include <array>
#include "utils/TestTensorFactory.h"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>

using namespace llaminar2;
using namespace llaminar2::test;
using namespace llaminar2::testing;

namespace
{
    /** @brief Isolate one environment override without changing global DebugEnv. */
    class ScopedPrefillMinimumEnvironment final
    {
    public:
        /** @brief Save the caller's setting and begin with production defaults. */
        ScopedPrefillMinimumEnvironment()
        {
            if (const char *value = std::getenv(kName)) previous_ = value;
            clear();
        }

        /** @brief Restore the caller's environment even after a fatal assertion. */
        ~ScopedPrefillMinimumEnvironment()
        {
            if (previous_) (void)::setenv(kName, previous_->c_str(), 1);
            else (void)::unsetenv(kName);
        }

        ScopedPrefillMinimumEnvironment(const ScopedPrefillMinimumEnvironment &) = delete;
        ScopedPrefillMinimumEnvironment &operator=(const ScopedPrefillMinimumEnvironment &) = delete;

        /** @brief Supply an explicit coalescing floor to a subsequent reload. */
        void set(int value)
        {
            if (::setenv(kName, std::to_string(value).c_str(), 1) != 0)
                throw std::runtime_error("cannot set test prefill floor");
        }

        /** @brief Remove the override so a subsequent reload must use defaults. */
        void clear()
        {
            if (::unsetenv(kName) != 0)
                throw std::runtime_error("cannot clear test prefill floor");
        }

    private:
        static constexpr const char *kName = "LLAMINAR_PREFILL_GRAPH_MIN_SEQ";
        std::optional<std::string> previous_;
    };
}

// =============================================================================
// Helper: Capturable mock stage for graph capture tests
// =============================================================================

class CapturableMockStage : public MockComputeStage
{
public:
    CapturableMockStage(std::string name, DeviceId dev)
        : MockComputeStage(ComputeStageType::GEMM, std::move(name), dev) {}

    bool isGraphCapturable() const override { return capturable_; }
    void setCapturable(bool v) { capturable_ = v; }

private:
    bool capturable_ = true;
};

// Non-capturable mock stage
class NonCapturableMockStage : public MockComputeStage
{
public:
    NonCapturableMockStage(std::string name, DeviceId dev)
        : MockComputeStage(ComputeStageType::GEMM, std::move(name), dev) {}

    bool isGraphCapturable() const override { return false; }
};

/**
 * @brief Mock stage with cold padded-prefill support but delayed capture readiness.
 */
class ColdPaddedPreflightOnlyMockStage : public MockComputeStage
{
public:
    ColdPaddedPreflightOnlyMockStage(std::string name, DeviceId dev)
        : MockComputeStage(ComputeStageType::GEMM, std::move(name), dev) {}

    bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
    bool isGraphCapturable() const override { return capture_ready_; }
    void setCaptureReady(bool ready) { capture_ready_ = ready; }

private:
    bool capture_ready_ = false;
};

/**
 * @brief Mock stage with exact-shape prefill support but delayed capture readiness.
 */
class ColdLazyPreflightOnlyMockStage : public MockComputeStage
{
public:
    ColdLazyPreflightOnlyMockStage(std::string name, DeviceId dev)
        : MockComputeStage(ComputeStageType::GEMM, std::move(name), dev) {}

    bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
    bool isGraphCapturable() const override { return capture_ready_; }
    void setCaptureReady(bool ready) { capture_ready_ = ready; }

private:
    bool capture_ready_ = false;
};

/**
 * @brief Mock stateful GDN/short-conv stage that implements padded real-length replay.
 */
class PaddedRealLengthContractMockStage : public MockComputeStage
{
public:
    PaddedRealLengthContractMockStage(ComputeStageType type, std::string name, DeviceId dev)
        : MockComputeStage(type, std::move(name), dev) {}

    bool supportsPaddedPrefillRealLengthContract() const override { return true; }
};

/**
 * @brief Mock stateful stage that has the real-length contract but is not graph-capturable.
 */
class NonCapturablePaddedRealLengthContractMockStage : public PaddedRealLengthContractMockStage
{
public:
    NonCapturablePaddedRealLengthContractMockStage(ComputeStageType type, std::string name, DeviceId dev)
        : PaddedRealLengthContractMockStage(type, std::move(name), dev) {}

    bool isGraphCapturable() const override { return false; }
};

/**
 * @brief Observable lifecycle state shared by the fake graph and worker.
 *
 * The cache now owns capture as one callback-scoped transaction. Keeping the
 * counters outside the graph object lets tests inspect begin/end/instantiate
 * behavior after the successfully instantiated graph moves into the cache.
 */
struct FakePrefillGraphCaptureProbe
{
    int begin_calls = 0;
    int end_calls = 0;
    int instantiate_calls = 0;
    bool end_succeeds = true;
    int inspections = 0;
    enum class Inventory { Valid, BadTail, Throw } inventory = Inventory::Valid;
};

/**
 * @brief Minimal graph capture object for PrefillGraphCache state-machine tests.
 *
 * The cache tests only need to verify lifecycle dispatch and phase transitions,
 * so this fake returns success without touching GPU APIs.
 */
class FakePrefillGraphCapture final : public IGPUGraphCapture
{
public:
    explicit FakePrefillGraphCapture(
        FakePrefillGraphCaptureProbe *probe,
        void *stream)
        : probe_(probe), stream_(stream)
    {
    }

    bool beginCapture() override
    {
        ++probe_->begin_calls;
        return true;
    }
    bool endCapture() override
    {
        ++probe_->end_calls;
        return probe_->end_succeeds;
    }
    bool instantiate() override
    {
        ++probe_->instantiate_calls;
        executable_ = true;
        return true;
    }
    bool launch() override { return executable_; }
    [[nodiscard]] void *executionStream() const noexcept override { return stream_; }
    GraphUpdateResult tryUpdate() override { return GraphUpdateResult::Success; }
    [[nodiscard]] bool supportsExecutableUpdate() const noexcept override { return true; }
    bool hasExecutable() const override { return executable_; }
    [[nodiscard]] std::size_t residentMemoryBytes() const noexcept override { return 0u; }
    size_t nodeCount() const override { return 1; }
    size_t computeNodeCount() const override { return 2; } // Both kernels in the retained child.
    void reset() override { executable_ = false; }
    const char *backendName() const override { return "Fake"; }

    /** @brief Model one retained child with two identical kernel definitions. */
    bool inspectKernelNodes(std::vector<GPUGraphKernelNodeInfo> &nodes, std::string *) const override
    {
        ++probe_->inspections;
        if (!executable_) return false;
        using Inventory = FakePrefillGraphCaptureProbe::Inventory;
        if (probe_->inventory == Inventory::Throw) throw std::runtime_error("inspector failed");
        nodes.assign(2, GPUGraphKernelNodeInfo{
            .name = "counted", .graph_path = "root/child/0", .function_identity = 1,
            .grid_x = 1, .grid_y = 1, .grid_z = 1, .block_x = 256, .block_y = 1, .block_z = 1,
            .max_threads_per_block = 512, .max_active_blocks_per_sm = 2,
            .nesting_depth = 1, .name_resolved = true});
        nodes.back().graph_path = "root/child/1";
        if (probe_->inventory == Inventory::BadTail) nodes.back().grid_x = 0;
        return true;
    }

private:
    FakePrefillGraphCaptureProbe *probe_ = nullptr;
    void *stream_ = nullptr;
    bool executable_ = false;
};

/**
 * @brief Mock worker GPU context that records graph-capture stream selection.
 *
 * This context keeps stream handles as stable in-process addresses and never
 * calls GPU runtime APIs, which lets the prefill graph cache tests verify the
 * explicit-stream overload deterministically.
 */
class PrefillMockGPUContext final : public IWorkerGPUContext
{
public:
    int deviceOrdinal() const override { return 0; }
    std::string deviceName() const override { return "PrefillMock"; }
    bool isInitialized() const override { return true; }

    void submitAndWait(std::function<void()> work) override { work(); }
    std::future<void> submitAsync(std::function<void()> work) override
    {
        work();
        std::promise<void> done;
        done.set_value();
        return done.get_future();
    }

    void *defaultStream() override { return &default_stream_; }
    void *createStream() override { return &created_stream_; }
    void destroyStream(void *stream) override
    {
        destroyed_stream_ = stream;
        destroy_stream_calls_++;
    }
    void *getOrCreateAuxiliaryStream(const std::string &, bool *created = nullptr) override
    {
        if (created)
            *created = false;
        return &auxiliary_stream_;
    }
    void resetAuxiliaryStreams() override {}

    /** @copydoc IWorkerGPUContext::createEvent */
    void *createEvent(GPUEventPurpose = GPUEventPurpose::Ordering) override { return nullptr; }
    void destroyEvent(void *) override {}
    void recordEvent(void *, void *) override {}
    void waitEvent(void *, void *) override {}
    void synchronizeEvent(void *) override {}
    float eventElapsedTime(void *, void *) override { return 0.0f; }
    void *blasHandle() override { return nullptr; }
    void *blasLtHandle() override { return nullptr; }
    void setCollectiveComm(void *) override {}
    void *collectiveComm() const override { return nullptr; }
    void synchronize() override {}
    void synchronizeStream(void *) override {}
    GPUStreamExecutionState queryStreamExecutionState(
        void *stream,
        std::string_view boundary) override
    {
        if (!stream || boundary.empty())
            throw std::invalid_argument("mock stream query requires an exact stream and boundary");
        return GPUStreamExecutionState::Complete;
    }
    bool insertStreamDependency(void *, void *) override { return true; }

    std::unique_ptr<IGPUGraphCapture> createGraphCapture() override
    {
        default_capture_calls_++;
        return std::make_unique<FakePrefillGraphCapture>(
            &capture_probe_,
            defaultStream());
    }

    std::unique_ptr<IGPUGraphCapture> createGraphCapture(void *stream) override
    {
        explicit_capture_calls_++;
        last_capture_stream_ = stream;
        return std::make_unique<FakePrefillGraphCapture>(
            &capture_probe_,
            stream);
    }

    int default_capture_calls_ = 0;
    int explicit_capture_calls_ = 0;
    int destroy_stream_calls_ = 0;
    void *last_capture_stream_ = nullptr;
    void *destroyed_stream_ = nullptr;
    FakePrefillGraphCaptureProbe capture_probe_;

private:
    int default_stream_ = 0;
    int created_stream_ = 0;
    int auxiliary_stream_ = 0;
};

// =============================================================================
// Helper: Build a simple graph with capturable stages
// =============================================================================

static ComputeGraph buildCapturableGraph(DeviceId dev, int num_stages = 3)
{
    ComputeGraph graph;
    for (int i = 0; i < num_stages; ++i)
    {
        std::string name = "stage_" + std::to_string(i);
        graph.addNode(name, std::make_unique<CapturableMockStage>(name, dev), dev);
        if (i > 0)
        {
            graph.addDependency(name, "stage_" + std::to_string(i - 1));
        }
    }
    return graph;
}

static PrefillGraphCacheKey makeGPUKey(int seq_len = 512)
{
    PrefillGraphCacheKey key;
    key.seq_len = seq_len;
#ifdef HAVE_ROCM
    key.device_id = DeviceId::rocm(0);
#elif defined(HAVE_CUDA)
    key.device_id = DeviceId::cuda(0);
#else
    key.device_id = DeviceId::cuda(0); // placeholder
#endif
    return key;
}

static MoERoutingStage::Params makeColdRocmRoutingParams(
    TensorBase *input,
    TensorBase *gate_weights,
    TensorBase *output_indices,
    TensorBase *output_weights,
    DeviceId device,
    int seq_len,
    int d_model,
    int num_experts,
    int top_k)
{
    // Preflight only checks ownership. The pointer is never dereferenced by
    // this device-free unit test, but its stable lifetime models the required
    // resident active-row scalar owned by a real padded graph.
    static int32_t active_row_count_device_sentinel = 0;
    MoERoutingStage::Params params;
    params.device_id = device;
    params.input = input;
    params.gate_weights = gate_weights;
    params.output_indices = output_indices;
    params.output_weights = output_weights;
    params.seq_len = seq_len;
    params.d_model = d_model;
    params.num_experts = num_experts;
    params.top_k = top_k;
    params.norm_topk_prob = true;
    params.layer_idx = 0;
    params.active_row_count_device =
        &active_row_count_device_sentinel;
    return params;
}

// =============================================================================
// Test: DefaultConfig
// =============================================================================

TEST(Test__PrefillGraphCache, DefaultConfig_MatchesExpectedDefaults)
{
    PrefillGraphConfig config;
    EXPECT_TRUE(config.enabled);
    EXPECT_EQ(config.minimum_padded_bucket_seq_len, 64);
    EXPECT_FALSE(config.trace);
    EXPECT_TRUE(config.buckets_enabled);
    EXPECT_EQ(config.max_cached_entries, 10u);
}

/** @brief Default selection and admission agree on economical short GPU tails. */
TEST(Test__PrefillGraphCache, DefaultServingFloorPreservesSmallestSupportedBucket)
{
    ScopedPrefillMinimumEnvironment environment;
    ExecutionConfig execution;
    const PrefillGraphConfig defaults;
    ASSERT_EQ(execution.prefill_graph_min_seq, kSupportedPrefillGraphBucketSizes.front());
    ASSERT_EQ(defaults.minimum_padded_bucket_seq_len, execution.prefill_graph_min_seq);

    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        for (const int capacity : {32, 64, 128, 256, 512})
        {
            PrefillGraphConfig config;
            config.minimum_padded_bucket_seq_len =
                effectivePrefillGraphMinimumPaddedBucketSeqLen(
                    execution.prefill_graph_min_seq, capacity);
            PrefillGraphCache cache(config);
            const auto buckets = rawPrefillGraphBucketsForResidentCapacity(
                defaultPrefillGraphBuckets(), capacity, execution.prefill_graph_min_seq);
            for (int live_rows = 2; live_rows <= capacity; ++live_rows)
            {
                const auto selected = selectPrefillGraphBucket(live_rows, buckets);
                ASSERT_TRUE(selected);
                if (live_rows <= 64)
                    EXPECT_EQ(selected.bucket_seq_len, std::min(64, capacity));
                auto key = makeGPUKey(selected.bucket_seq_len);
                key.device_id = device;
                const auto graph = buildCapturableGraph(device);
                EXPECT_NE(cache.preflight(graph, key, nullptr, false, false,
                              live_rows, selected.bucket_seq_len),
                          PrefillGraphRejectReason::PaddedBucketBelowMinimum);
            }
        }
    }
}

/** @brief Debug overrides remain explicit and disappear when removed. */
TEST(Test__PrefillGraphCache, PrefillFloorReloadRestoresCanonicalDefault)
{
    ScopedPrefillMinimumEnvironment environment;
    ExecutionConfig execution;
    environment.set(256);
    execution.reload();
    EXPECT_EQ(execution.prefill_graph_min_seq, 256);
    environment.clear();
    execution.reload();
    EXPECT_EQ(execution.prefill_graph_min_seq, kDefaultPrefillGraphMinBucketSize);
}

/** @test Both backends admit the economical checkpoint bucket within the same arena. */
TEST(Test__PrefillGraphCache, Default448BucketPreservesSharedCapacity)
{
    const auto buckets = rawPrefillGraphBucketsForResidentCapacity(
        defaultPrefillGraphBuckets(), 512, kDefaultPrefillGraphMinBucketSize);
    ASSERT_EQ(buckets.back(), 512);
    ASSERT_EQ(buckets.size(), 6u);
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        PrefillGraphCache cache{PrefillGraphConfig{}};
        const auto graph = buildCapturableGraph(device);
        for (int live_rows = 385; live_rows <= 512; ++live_rows)
        {
            const auto selection = selectPrefillGraphBucket(live_rows, buckets);
            ASSERT_TRUE(selection);
            EXPECT_EQ(selection.bucket_seq_len, live_rows <= 448 ? 448 : 512);
            auto key = makeGPUKey(selection.bucket_seq_len);
            key.device_id = device;
            EXPECT_EQ(cache.preflight(graph, key, nullptr, false, false,
                          live_rows, selection.bucket_seq_len),
                      PrefillGraphRejectReason::None);
        }
    }
    // A participant admitted for 384 rows cannot grow its arena or capture
    // family merely because the common supported inventory gained a bucket.
    EXPECT_EQ(rawPrefillGraphBucketsForResidentCapacity(
                  defaultPrefillGraphBuckets(), 384, kDefaultPrefillGraphMinBucketSize),
              (std::vector<int>{64, 128, 256, 384}));
    EXPECT_EQ(retainedPrefillGraphBucketLadder(
                  buckets, 512, kDefaultPrefillGraphMaxCachedEntries -
                                    kExpertOverlayPrefillGraphIdentityReserve),
              buckets);
}

// =============================================================================
// Test: Phase 6 bucket selection and chunk planning helpers
// =============================================================================

TEST(Test__PrefillGraphCache, BucketSelection_ExactBucket)
{
    auto selection = selectPrefillGraphBucket(512, defaultPrefillGraphBuckets());

    ASSERT_TRUE(selection);
    EXPECT_EQ(selection.real_seq_len, 512);
    EXPECT_EQ(selection.bucket_seq_len, 512);
    EXPECT_TRUE(selection.exact);
}

TEST(Test__PrefillGraphCache, BucketSelection_JustOverBucket)
{
    auto selection = selectPrefillGraphBucket(513, prefillGraphBucketSizes(1024));

    ASSERT_TRUE(selection);
    EXPECT_EQ(selection.real_seq_len, 513);
    EXPECT_EQ(selection.bucket_seq_len, 544);
    EXPECT_FALSE(selection.exact);
}

TEST(Test__PrefillGraphCache, BucketSelection_ExplicitDenseBenchmarkLane)
{
    auto buckets = prefillGraphBucketSizes(600);
    EXPECT_NE(std::find(buckets.begin(), buckets.end(), 600), buckets.end());

    auto selection = selectPrefillGraphBucket(595, buckets);

    ASSERT_TRUE(selection);
    EXPECT_EQ(selection.real_seq_len, 595);
    EXPECT_EQ(selection.bucket_seq_len, 600);
    EXPECT_FALSE(selection.exact);
}

TEST(Test__PrefillGraphCache, BucketSelection_RejectsAboveMaximum)
{
    auto selection = selectPrefillGraphBucket(5000, defaultPrefillGraphBuckets());

    EXPECT_FALSE(selection);
    EXPECT_EQ(selection.bucket_seq_len, 0);
    EXPECT_NE(selection.error.find("largest"), std::string::npos);
}

TEST(Test__PrefillGraphCache, BucketSelection_NormalizesConfiguredBuckets)
{
    const std::vector<int> unsorted = {512, -1, 128, 128, 64, 0, 256};
    auto normalized = normalizePrefillGraphBuckets(unsorted);

    EXPECT_EQ(normalized, (std::vector<int>{64, 128, 256, 512}));

    auto selection = selectPrefillGraphBucket(129, unsorted);
    ASSERT_TRUE(selection);
    EXPECT_EQ(selection.bucket_seq_len, 256);
}

TEST(Test__PrefillGraphCache, ResidentCapacityFiltersLargerBucketsAndRemainsTotal)
{
    const auto bounded = prefillGraphBucketsAtOrBelowCapacity(
        {64, 128, 256, 512, 1024, 2048, 4096},
        2048);

    EXPECT_EQ(
        bounded,
        (std::vector<int>{64, 128, 256, 512, 1024, 2048}));
    EXPECT_TRUE(selectPrefillGraphBucket(2048, bounded));
    EXPECT_FALSE(selectPrefillGraphBucket(2049, bounded));

    const auto below_default_minimum =
        prefillGraphBucketsAtOrBelowCapacity({64, 128}, 32);
    EXPECT_EQ(below_default_minimum, (std::vector<int>{32}))
        << "short-context runners still need one total graph boundary";
}

TEST(Test__PrefillGraphCache,
     ExpertOverlayDefaultSegmentFitsCompleteBucketFamilyAndRuntimeReserve)
{
    const auto retained_buckets = prefillGraphBucketsAtOrBelowCapacity(
        defaultPrefillGraphBuckets(),
        kDefaultExpertOverlayPrefillSegmentRows);

    EXPECT_EQ(kDefaultExpertOverlayPrefillSegmentRows, 512)
        << "Overlay segments must respect the compact serving default";
    ASSERT_FALSE(retained_buckets.empty());
    EXPECT_EQ(retained_buckets.back(),
              kDefaultExpertOverlayPrefillSegmentRows);
    EXPECT_LE(
        retained_buckets.size() +
            kExpertOverlayPrefillGraphIdentityReserve,
        kDefaultPrefillGraphMaxCachedEntries)
        << "Serving setup must not evict its own lower buckets when live "
           "request and prefix-runtime identities are installed";
}

TEST(Test__PrefillGraphCache,
     ExpertOverlayLadderMinimizesPaddingWithinRetainedCacheBudget)
{
    const auto retained = retainedPrefillGraphBucketLadder(
        prefillGraphBucketSizes(768),
        /*resident_graph_rows=*/768,
        /*maximum_bucket_count=*/8);
    EXPECT_EQ(
        retained,
        (std::vector<int>{64, 128, 256, 384, 448, 544, 640, 768}));
    EXPECT_EQ(
        retainedPrefillGraphBucketLadder(
            {64, 128, 256}, 256, /*maximum_bucket_count=*/1),
        (std::vector<int>{256}));
    EXPECT_TRUE(
        retainedPrefillGraphBucketLadder(
            {64, 128}, 128, /*maximum_bucket_count=*/0)
            .empty());
}

TEST(Test__PrefillGraphCache, ResidentCandidatesAreDescendingConfiguredShapes)
{
    EXPECT_EQ(
        residentPrefillGraphRowCandidates(
            {512, 128, -1, 256, 128, 1024}, 600),
        (std::vector<int>{512, 256, 128}));
    EXPECT_EQ(
        residentPrefillGraphRowCandidates({64, 128}, 32),
        (std::vector<int>{32}));
    EXPECT_TRUE(
        residentPrefillGraphRowCandidates({64, 128}, 0).empty());
}

TEST(Test__PrefillGraphCache, SegmentedCandidatesDoNotAdmitFullContextGraphs)
{
    const std::vector<int> buckets{256, 512, 1024, 2048, 4096};
    EXPECT_EQ(
        segmentedPrefillGraphRowCandidates(buckets, 4096, 256),
        (std::vector<int>{256}));
    EXPECT_EQ(
        segmentedPrefillGraphRowCandidates(buckets, 4096, 448),
        (std::vector<int>{256}));
    EXPECT_EQ(
        segmentedPrefillGraphRowCandidates(buckets, 128, 256),
        (std::vector<int>{128}));
    EXPECT_TRUE(
        segmentedPrefillGraphRowCandidates(buckets, 4096, 0).empty());
}

TEST(Test__PrefillGraphCache,
     MTPSharedCapacityCannotManufactureAPrefillBucket)
{
    const int admitted_prefill_rows =
        resolvePrefillScheduleRowCapacity(
            /*admitted_prefill_rows=*/9,
            /*configured_segment_rows=*/256);
    ASSERT_EQ(admitted_prefill_rows, 9);

    MTPRuntimeConfig mtp;
    mtp.enabled = true;
    mtp.draft_tokens = 15;
    mtp.depth_policy.mode = MTPDepthPolicyMode::Fixed;
    const int shared_graph_rows =
        resolveRetainedGraphRowCapacity(admitted_prefill_rows, mtp);
    ASSERT_EQ(shared_graph_rows, 16)
        << "the physical graph arena must still cover depth plus bonus row";

    EXPECT_EQ(
        retainedRawPrefillGraphBucketLadder(
            {9},
            admitted_prefill_rows,
            /*configured_floor=*/1,
            /*maximum_bucket_count=*/4u),
        (std::vector<int>{9}))
        << "neither the larger verifier arena nor a logical suffix may "
           "manufacture another prefill executable shape";
    EXPECT_EQ(resolvePrefillScheduleRowCapacity(9, 4), 4);
    EXPECT_EQ(resolvePrefillScheduleRowCapacity(0, 4), 0);
    EXPECT_EQ(resolvePrefillScheduleRowCapacity(9, 0), 0);
}

TEST(Test__PrefillGraphCache, RawPromptFloorCannotExceedResidentCapacity)
{
    EXPECT_EQ(
        effectivePrefillGraphMinimumPaddedBucketSeqLen(256, 128),
        128);
    EXPECT_EQ(
        effectivePrefillGraphMinimumPaddedBucketSeqLen(64, 128),
        64);
    EXPECT_EQ(
        effectivePrefillGraphMinimumPaddedBucketSeqLen(0, 128),
        1);
    EXPECT_EQ(
        effectivePrefillGraphMinimumPaddedBucketSeqLen(256, 0),
        256);
}

TEST(Test__PrefillGraphCache,
     RawPromptInventoryIsSharedByCaptureAndAuthenticatedSidebands)
{
    const auto buckets = rawPrefillGraphBucketsForResidentCapacity(
        {64, 128, 256, 512},
        /*resident_graph_rows=*/256,
        /*configured_floor=*/64);
    EXPECT_EQ(buckets, (std::vector<int>{64, 128, 256}));

    const auto ten_rows = selectPrefillGraphBucket(10, buckets);
    ASSERT_TRUE(ten_rows);
    EXPECT_EQ(ten_rows.bucket_seq_len, 64)
        << "a transaction ticket must authenticate the same physical bucket "
           "that ForwardExecutionEngine captures";

    const auto short_context = rawPrefillGraphBucketsForResidentCapacity(
        {64, 128},
        /*resident_graph_rows=*/32,
        /*configured_floor=*/64);
    EXPECT_EQ(short_context, (std::vector<int>{32}))
        << "the shared resolver retains the capacity-complete short-context "
           "boundary";
}

TEST(Test__PrefillGraphCache,
     RetainedRawPromptLadderPreservesTheForwardPreflightFloor)
{
    const auto retained = retainedRawPrefillGraphBucketLadder(
        {64, 128, 256, 384, 512, 600},
        /*resident_graph_rows=*/600,
        /*configured_floor=*/256,
        /*maximum_bucket_count=*/4u);
    ASSERT_FALSE(retained.empty());
    EXPECT_EQ(retained.front(), 256);
    EXPECT_EQ(retained.back(), 600);
    EXPECT_LE(retained.size(), 4u);
    EXPECT_EQ(
        std::find(retained.begin(), retained.end(), 64),
        retained.end());
    EXPECT_EQ(
        std::find(retained.begin(), retained.end(), 128),
        retained.end());

    EXPECT_EQ(
        retainedRawPrefillGraphBucketLadder(
            {64, 128, 256},
            /*resident_graph_rows=*/128,
            /*configured_floor=*/256,
            /*maximum_bucket_count=*/4u),
        (std::vector<int>{128}))
        << "a memory-planned graph below the global floor remains total";
}

TEST(Test__PrefillGraphCache, BucketPadding_CopiesRealTokensAndPadsTail)
{
    const int tokens[] = {10, 11, 12};
    auto padded = padPrefillTokensToBucket(tokens, 3, 5, 42);

    EXPECT_EQ(padded, (std::vector<int>{10, 11, 12, 42, 42}));
}

TEST(Test__PrefillGraphCache, ChunkPlanning_UsesLargestBucketsThenRemainder)
{
    const std::vector<int> buckets = {64, 128, 256};
    auto chunks = planPrefillChunks(600, buckets);

    ASSERT_EQ(chunks.size(), 3u);
    EXPECT_EQ(chunks[0].token_offset, 0);
    EXPECT_EQ(chunks[0].real_count, 256);
    EXPECT_EQ(chunks[0].bucket_seq_len, 256);
    EXPECT_EQ(chunks[1].token_offset, 256);
    EXPECT_EQ(chunks[1].real_count, 256);
    EXPECT_EQ(chunks[1].bucket_seq_len, 256);
    EXPECT_EQ(chunks[2].token_offset, 512);
    EXPECT_EQ(chunks[2].real_count, 88);
    EXPECT_EQ(chunks[2].bucket_seq_len, 128);
}

/** @test Compact default captures cover every real token of a long context. */
TEST(Test__PrefillGraphCache, ChunkPlanning_DefaultCapPreservesLongContext)
{
    for (const int context : {513, 595, 8192, 131073})
    {
        const auto chunks = planPrefillChunks(context, defaultPrefillGraphBuckets());
        ASSERT_FALSE(chunks.empty());
        int covered = 0;
        for (const auto &chunk : chunks)
        {
            EXPECT_EQ(chunk.token_offset, covered);
            EXPECT_GT(chunk.real_count, 0);
            EXPECT_LE(chunk.real_count, chunk.bucket_seq_len);
            EXPECT_LE(chunk.bucket_seq_len, 512);
            covered += chunk.real_count;
        }
        EXPECT_EQ(covered, context);
    }
}

TEST(Test__PrefillGraphCache, ChunkSchedule_UsesFixedIntervalAndRealTokenRange)
{
    PrefillChunkSchedulerPolicy policy;
    policy.bucket_sizes = {64, 128};
    policy.fixed_chunk_real_tokens = 96;
    policy.real_token_start = 32;
    policy.real_token_count = 250;

    auto schedule = planPrefillChunkSchedule(policy);

    ASSERT_TRUE(schedule) << schedule.error;
    ASSERT_EQ(schedule.chunks.size(), 3u);
    EXPECT_EQ(schedule.chunks[0].chunk_index, 0);
    EXPECT_EQ(schedule.chunks[0].token_offset, 32);
    EXPECT_EQ(schedule.chunks[0].real_count, 96);
    EXPECT_EQ(schedule.chunks[0].bucket_seq_len, 128);
    EXPECT_EQ(schedule.chunks[1].chunk_index, 1);
    EXPECT_EQ(schedule.chunks[1].token_offset, 128);
    EXPECT_EQ(schedule.chunks[1].real_count, 96);
    EXPECT_EQ(schedule.chunks[1].bucket_seq_len, 128);
    EXPECT_EQ(schedule.chunks[2].chunk_index, 2);
    EXPECT_EQ(schedule.chunks[2].token_offset, 224);
    EXPECT_EQ(schedule.chunks[2].real_count, 58);
    EXPECT_EQ(schedule.chunks[2].bucket_seq_len, 128)
        << "A fixed real-token interval must retain one physical graph bucket "
           "for its short final tail.";
}

/** @test Every externally submitted resident bucket joins its preceding graph frontier. */
TEST(Test__PrefillGraphCache, DeviceResidentBucketEntryRequiresPreviousForwardCompletion)
{
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
        for (const auto input_hint : {DeviceId::cpu(), DeviceId::cuda(1), DeviceId::rocm(1)})
        for (const int rows : {1, 64, 384, 4096})
            for (const auto role : {ForwardParticipantOutputRole::TerminalOwner,
                                   ForwardParticipantOutputRole::PipelineFollower})
                for (const bool resident_chunk : {false, true})
                    for (const bool setup_only : {false, true})
                    {
                        ForwardInput input;
                        // Exact execution ownership is independent of an
                        // omitted or differently placed request declaration.
                        input.device = input_hint;
                        input.seq_len = rows;
                        input.execution_phase = ForwardExecutionPhase::Prefill;
                        if (resident_chunk)
                            input.device_prefill_chunk.emplace();
                        if (setup_only)
                            input.graph_submission_intent =
                                ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch;
                        const auto expected = device.is_gpu() && !setup_only &&
                            (resident_chunk || role == ForwardParticipantOutputRole::PipelineFollower)
                            ? ForwardGraphEntryDependency::PreviousForwardCompletion
                            : ForwardGraphEntryDependency::PublishedRequestState;
                        EXPECT_EQ(forwardGraphEntryDependency(input, device, role), expected)
                            << "device=" << device.toString() << " rows=" << rows
                            << " input_hint=" << input_hint.toString()
                            << " resident_chunk=" << resident_chunk << " setup=" << setup_only;
                    }
}

/** @test A chunk never ends inside an atomic span (image block); it ends before it instead. */
TEST(Test__PrefillGraphCache, ChunkScheduleKeepsAtomicSpansWhole)
{
    auto policy = PrefillChunkSchedulerPolicy::forRetainedBucketFamily({64, 128, 256}, 0, 700);
    policy.atomic_spans = {{200, 300}, {500, 520}, {520, 640}};
    const auto schedule = planPrefillChunkSchedule(policy);
    ASSERT_TRUE(schedule) << schedule.error;
    int next = 0;
    for (const auto &chunk : schedule.chunks)
    {
        EXPECT_EQ(chunk.token_offset, next);
        const int end = chunk.token_offset + chunk.real_count;
        for (const auto &[begin, span_end] : policy.atomic_spans)
            EXPECT_FALSE(begin < end && end < span_end) << "chunk ends at " << end << " inside a span";
        EXPECT_GE(chunk.bucket_seq_len, chunk.real_count);
        next = end;
    }
    EXPECT_EQ(next, 700);
    ASSERT_GE(schedule.chunks.size(), 2u);
    EXPECT_EQ(schedule.chunks[0].real_count, 200) << "the first chunk stops before [200, 300)";
    EXPECT_EQ(schedule.chunks[0].bucket_seq_len, 256);

    // A span longer than the largest chunk cannot be scheduled.
    policy.atomic_spans = {{10, 300}};
    const auto rejected = planPrefillChunkSchedule(policy);
    EXPECT_FALSE(rejected);
    EXPECT_NE(rejected.error.find("atomic prefill span"), std::string::npos);

    // Spans only constrain boundaries: one chunk holding everything is unchanged.
    auto single = PrefillChunkSchedulerPolicy::forRetainedBucketFamily({64, 128, 256}, 0, 100);
    single.atomic_spans = {{10, 90}};
    const auto whole = planPrefillChunkSchedule(single);
    ASSERT_TRUE(whole);
    ASSERT_EQ(whole.chunks.size(), 1u);
    EXPECT_EQ(whole.chunks[0].real_count, 100);
}

/**
 * @test The GPU device-resident chunk cursor takes min(bucket, remaining) rows.
 * A host chunk that an atomic span shortened inside a larger bucket cannot be
 * reproduced on device and must be named for early rejection; ordinary
 * schedules (including economical tails and single spans) always agree.
 */
TEST(Test__PrefillGraphCache, DeviceCursorRejectsSpanShortenedChunks)
{
    auto policy = PrefillChunkSchedulerPolicy::forRetainedBucketFamily({64, 128, 256}, 0, 700);
    policy.atomic_spans = {{200, 300}, {500, 520}, {520, 640}};
    const auto split = planPrefillChunkSchedule(policy);
    ASSERT_TRUE(split) << split.error;
    const auto mismatch = devicePrefillCursorScheduleMismatch(split, policy);
    ASSERT_TRUE(mismatch.has_value());
    EXPECT_NE(mismatch->find("chunk 0 plans 200 live rows"), std::string::npos) << *mismatch;
    EXPECT_NE(mismatch->find("would take 256 rows"), std::string::npos) << *mismatch;

    // A span the plan never had to shorten around is representable.
    for (const int start : {0, 64, 8192})
    {
        auto whole = PrefillChunkSchedulerPolicy::forRetainedBucketFamily({64, 128, 256}, start, 700);
        whole.atomic_spans = {{start + 10, start + 200}, {start + 600, start + 690}};
        const auto schedule = planPrefillChunkSchedule(whole);
        ASSERT_TRUE(schedule) << schedule.error;
        EXPECT_FALSE(devicePrefillCursorScheduleMismatch(schedule, whole)) << start;
        // Spans ending exactly on a chunk edge, and tails smaller than one bucket.
        whole.atomic_spans = {{start + 200, start + 256}, {start + 512, start + 700}};
        const auto edge = planPrefillChunkSchedule(whole);
        ASSERT_TRUE(edge) << edge.error;
        EXPECT_FALSE(devicePrefillCursorScheduleMismatch(edge, whole)) << start;
    }
    for (const int count : {1, 63, 64, 65, 448, 1000})
    {
        const auto text = PrefillChunkSchedulerPolicy::forRetainedBucketFamily({384, 64, 256, 128}, 17, count);
        const auto schedule = planPrefillChunkSchedule(text);
        ASSERT_TRUE(schedule) << schedule.error;
        EXPECT_FALSE(devicePrefillCursorScheduleMismatch(schedule, text)) << count;
    }
}

/** @test Production family selection never expands an exact admitted tail. */
TEST(Test__PrefillGraphCache, RetainedBucketFamilyPreservesEconomicalRemainders)
{
    for (const int start : {0, 64, 8192})
    {
        const auto policy = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(
            {384, 64, 256, 128, 64}, start, 448);
        const auto schedule = planPrefillChunkSchedule(policy);
        ASSERT_TRUE(schedule) << schedule.error;
        ASSERT_EQ(schedule.chunks.size(), 2u);
        EXPECT_EQ(policy.min_rebalance_interval_tokens, 384);
        EXPECT_EQ(schedule.chunks[0].token_offset, start);
        EXPECT_EQ(schedule.chunks[0].real_count, 384);
        EXPECT_EQ(schedule.chunks[0].bucket_seq_len, 384);
        EXPECT_EQ(schedule.chunks[1].token_offset, start + 384);
        EXPECT_EQ(schedule.chunks[1].real_count, 64);
        EXPECT_EQ(schedule.chunks[1].bucket_seq_len, 64);
    }
    for (const int cap : {128, 256, 384, 512, 4096})
    {
        const auto policy = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(
            {64, cap}, 17, cap + 64);
        const auto schedule = planPrefillChunkSchedule(policy);
        ASSERT_TRUE(schedule) << schedule.error;
        ASSERT_EQ(schedule.chunks.size(), 2u);
        EXPECT_EQ(schedule.chunks.back().bucket_seq_len, 64);
        EXPECT_EQ(schedule.chunks.back().real_count, 64);
    }
}

TEST(Test__PrefillGraphCache, ChunkSchedule_RebalanceIntervalsCountRealTokensOnly)
{
    PrefillChunkSchedulerPolicy policy;
    policy.bucket_sizes = {64};
    policy.fixed_chunk_real_tokens = 32;
    policy.min_rebalance_interval_tokens = 64;
    policy.max_rebalance_interval_tokens = 64;
    policy.real_token_start = 0;
    policy.real_token_count = 96;

    auto schedule = planPrefillChunkSchedule(policy);

    ASSERT_TRUE(schedule) << schedule.error;
    ASSERT_EQ(schedule.chunks.size(), 3u);
    EXPECT_EQ(schedule.chunks[0].bucket_seq_len, 64);
    EXPECT_EQ(schedule.chunks[0].real_count, 32);
    EXPECT_FALSE(schedule.chunks[0].rebalance_allowed_after);
    EXPECT_FALSE(schedule.chunks[0].rebalance_required_after);

    EXPECT_EQ(schedule.chunks[1].bucket_seq_len, 64);
    EXPECT_EQ(schedule.chunks[1].real_count, 32);
    EXPECT_TRUE(schedule.chunks[1].rebalance_allowed_after);
    EXPECT_TRUE(schedule.chunks[1].rebalance_required_after);

    EXPECT_EQ(schedule.chunks[2].bucket_seq_len, 64);
    EXPECT_EQ(schedule.chunks[2].real_count, 32);
    EXPECT_FALSE(schedule.chunks[2].rebalance_allowed_after);
    EXPECT_FALSE(schedule.chunks[2].rebalance_required_after);
}

TEST(Test__PrefillGraphCache, ChunkSchedule_RejectsInvalidPolicy)
{
    PrefillChunkSchedulerPolicy policy;
    policy.bucket_sizes = {64};
    policy.fixed_chunk_real_tokens = 128;
    policy.real_token_count = 256;

    auto schedule = planPrefillChunkSchedule(policy);

    EXPECT_FALSE(schedule);
    EXPECT_NE(schedule.error.find("largest"), std::string::npos);

    policy.fixed_chunk_real_tokens = 32;
    policy.min_rebalance_interval_tokens = 128;
    policy.max_rebalance_interval_tokens = 64;

    schedule = planPrefillChunkSchedule(policy);
    EXPECT_FALSE(schedule);
    EXPECT_NE(schedule.error.find("min"), std::string::npos);
}

TEST(Test__PrefillGraphCache, ChunkMaintenanceGate_RequiresMergedHistogramsAndCompletedBoundaries)
{
    PrefillChunkPlan chunk;
    chunk.chunk_index = 3;
    chunk.rebalance_allowed_after = true;

    PrefillChunkMaintenanceState state;
    state.chunk_index = 3;
    state.rebalance_requested = true;

    auto decision = evaluatePrefillChunkMaintenance(chunk, state);
    EXPECT_FALSE(decision);
    EXPECT_FALSE(decision.can_run);
    EXPECT_EQ(decision.reason, "histograms_not_merged");

    state.histograms_merged = true;
    state.manual_boundaries_complete = false;
    decision = evaluatePrefillChunkMaintenance(chunk, state);
    EXPECT_FALSE(decision);
    EXPECT_EQ(decision.reason, "manual_boundary_incomplete");

    state.manual_boundaries_complete = true;
    state.graph_capture_active = true;
    decision = evaluatePrefillChunkMaintenance(chunk, state);
    EXPECT_FALSE(decision);
    EXPECT_EQ(decision.reason, "graph_capture_active");

    state.graph_capture_active = false;
    state.graph_replay_active = true;
    decision = evaluatePrefillChunkMaintenance(chunk, state);
    EXPECT_FALSE(decision);
    EXPECT_EQ(decision.reason, "graph_replay_active");
}

TEST(Test__PrefillGraphCache, ChunkMaintenanceGate_ReadyRequestedRequiredAndParticipantAlignment)
{
    PrefillChunkPlan chunk;
    chunk.chunk_index = 1;
    chunk.rebalance_allowed_after = true;

    PrefillChunkMaintenanceState state;
    state.chunk_index = 1;
    state.histograms_merged = true;

    auto decision = evaluatePrefillChunkMaintenance(chunk, state);
    EXPECT_TRUE(decision);
    EXPECT_FALSE(decision.can_run);
    EXPECT_FALSE(decision.required);
    EXPECT_EQ(decision.reason, "rebalance_not_requested");

    state.rebalance_requested = true;
    decision = evaluatePrefillChunkMaintenance(chunk, state);
    EXPECT_TRUE(decision);
    EXPECT_TRUE(decision.can_run);
    EXPECT_FALSE(decision.required);
    EXPECT_EQ(decision.reason, "ready");

    state.participants_at_same_boundary = false;
    decision = evaluatePrefillChunkMaintenance(chunk, state);
    EXPECT_FALSE(decision);
    EXPECT_EQ(decision.reason, "participants_not_at_same_boundary");

    state.participants_at_same_boundary = true;
    state.rebalance_requested = false;
    chunk.rebalance_required_after = true;
    decision = evaluatePrefillChunkMaintenance(chunk, state);
    EXPECT_TRUE(decision);
    EXPECT_TRUE(decision.can_run);
    EXPECT_TRUE(decision.required);
    EXPECT_EQ(decision.reason, "required");
}

TEST(Test__PrefillGraphCache, ChunkPositionIds_ExactChunk)
{
    auto position_ids = buildPrefillChunkPositionIds(
        /*real_count=*/5,
        /*bucket_seq_len=*/5,
        /*token_offset=*/0);

    EXPECT_EQ(position_ids, (std::vector<int>{0, 1, 2, 3, 4}));
}

TEST(Test__PrefillGraphCache, ChunkPositionIds_PaddedFinalChunkUsesAbsolutePositions)
{
    auto position_ids = buildPrefillChunkPositionIds(
        /*real_count=*/3,
        /*bucket_seq_len=*/5,
        /*token_offset=*/512);

    EXPECT_EQ(position_ids, (std::vector<int>{512, 513, 514, 515, 516}));
}

TEST(Test__PrefillGraphCache, ChunkPositionIds_ReplicatesAcrossBatches)
{
    auto position_ids = buildPrefillChunkPositionIds(
        /*real_count=*/3,
        /*bucket_seq_len=*/4,
        /*token_offset=*/7,
        /*batch_size=*/2);

    EXPECT_EQ(position_ids, (std::vector<int>{7, 8, 9, 10, 7, 8, 9, 10}));
}

TEST(Test__PrefillGraphCache, ChunkPositionIds_RejectsInvalidInputs)
{
    EXPECT_TRUE(buildPrefillChunkPositionIds(0, 4, 0).empty());
    EXPECT_TRUE(buildPrefillChunkPositionIds(5, 4, 0).empty());
    EXPECT_TRUE(buildPrefillChunkPositionIds(3, 4, -1).empty());
    EXPECT_TRUE(buildPrefillChunkPositionIds(3, 4, 0, 0).empty());
}

TEST(Test__PrefillGraphCache, ForwardSignature_BucketedPrefillUsesBucketShape)
{
    ForwardGraphSignature first{};
    first.seq_len = 768;
    first.batch_size = 1;
    first.device = makeGPUKey(768).device_id;
    first.decode = false;
    first.standard_path = true;
    first.is_bucketed_prefill = true;
    first.bucket_seq_len = 768;

    ForwardGraphSignature second = first;
    ForwardGraphSignature exact_shape_without_bucket = first;
    exact_shape_without_bucket.is_bucketed_prefill = false;
    exact_shape_without_bucket.bucket_seq_len = 0;
    ForwardGraphSignature different_bucket = first;
    different_bucket.seq_len = 1024;
    different_bucket.bucket_seq_len = 1024;

    EXPECT_EQ(first, second);
    EXPECT_NE(first, exact_shape_without_bucket);
    EXPECT_NE(first, different_bucket);
    EXPECT_EQ(ForwardGraphSignatureHash{}(first), ForwardGraphSignatureHash{}(second));
}

TEST(Test__PrefillGraphCache, ChunkExecutionInput_BuildsExactChunkBuffers)
{
    const std::vector<int> tokens = {10, 11, 12, 13};
    const PrefillChunkPlan chunk{0, 4, 4};

    auto input = buildPrefillChunkExecutionInput(tokens.data(), static_cast<int>(tokens.size()), chunk, 99);

    ASSERT_TRUE(input);
    EXPECT_EQ(input.token_offset, 0);
    EXPECT_EQ(input.real_count, 4);
    EXPECT_EQ(input.bucket_seq_len, 4);
    EXPECT_EQ(input.token_ids, tokens);
    EXPECT_EQ(input.position_ids, (std::vector<int>{0, 1, 2, 3}));
}

TEST(Test__PrefillGraphCache, ChunkExecutionInput_BuildsPaddedFinalChunkBuffers)
{
    const std::vector<int> tokens = {10, 11, 12, 13, 14, 15};
    const PrefillChunkPlan chunk{4, 2, 4};

    auto input = buildPrefillChunkExecutionInput(tokens.data(), static_cast<int>(tokens.size()), chunk, 99);

    ASSERT_TRUE(input) << input.error;
    EXPECT_EQ(input.token_offset, 4);
    EXPECT_EQ(input.real_count, 2);
    EXPECT_EQ(input.bucket_seq_len, 4);
    EXPECT_EQ(input.token_ids, (std::vector<int>{14, 15, 99, 99}));
    EXPECT_EQ(input.position_ids, (std::vector<int>{4, 5, 6, 7}));
}

TEST(Test__PrefillGraphCache, ChunkExecutionInput_RejectsOutOfRangeChunk)
{
    const std::vector<int> tokens = {10, 11, 12};
    const PrefillChunkPlan chunk{2, 2, 4};

    auto input = buildPrefillChunkExecutionInput(tokens.data(), static_cast<int>(tokens.size()), chunk, 99);

    EXPECT_FALSE(input);
    EXPECT_NE(input.error.find("exceeds"), std::string::npos);
}

// =============================================================================
// Test: Phase Transitions
// =============================================================================

TEST(Test__PrefillGraphCache, PhaseTransitions_ColdInitially)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);
    EXPECT_FALSE(cache.hasGraph(key));
}

TEST(Test__PrefillGraphCache, PhaseTransitions_MarkWarmedUp)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    cache.markWarmedUp(key);
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Warmup);
    EXPECT_FALSE(cache.hasGraph(key));
    EXPECT_EQ(cache.size(), 1u);
}

// =============================================================================
// Test: Preflight Rejections
// =============================================================================

TEST(Test__PrefillGraphCache, Preflight_RejectsDisabledConfig)
{
    PrefillGraphConfig config;
    config.enabled = false;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    auto graph = buildCapturableGraph(key.device_id);

    auto reason = cache.preflight(graph, key, nullptr, false);
    EXPECT_EQ(reason, PrefillGraphRejectReason::FeatureDisabled);
}

TEST(Test__PrefillGraphCache, Preflight_RejectsPaddedBucketBelowFloor)
{
    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 256;
    PrefillGraphCache cache(config);

    PrefillGraphCacheKey key;
    key.seq_len = 64;
    key.device_id = DeviceId::rocm(0);
    auto graph = buildCapturableGraph(key.device_id);

    auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        false,
        false,
        /*real_seq_len=*/32,
        /*bucket_seq_len=*/64);
    EXPECT_EQ(reason, PrefillGraphRejectReason::PaddedBucketBelowMinimum);
}

TEST(Test__PrefillGraphCache, ServingRawPromptLadderPassesPreflightForEveryShortRequest)
{
    // The HTTP regression was 39 live rows scheduled into a 64-row bucket
    // while preflight required 256. Exercise both GPU identities without
    // initializing a device: this is a planner/preflight contract test.
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        for (const int capacity : {64, 128, 256, 512})
        {
            PrefillGraphConfig config;
            config.minimum_padded_bucket_seq_len =
                effectivePrefillGraphMinimumPaddedBucketSeqLen(256, capacity);
            PrefillGraphCache cache(config);
            const auto buckets = rawPrefillGraphBucketsForResidentCapacity(
                {32, 64, 128, 256, 512}, capacity, 256);
            for (int live_rows = 2; live_rows <= capacity; ++live_rows)
            {
                const auto selection = selectPrefillGraphBucket(live_rows, buckets);
                auto key = makeGPUKey(selection.bucket_seq_len);
                key.device_id = device;
                const auto graph = buildCapturableGraph(device);
                const auto reason = cache.preflight(graph, key, nullptr, false,
                    false, live_rows, selection.bucket_seq_len);
                EXPECT_NE(reason, PrefillGraphRejectReason::PaddedBucketBelowMinimum)
                    << "live=" << live_rows << " capacity=" << capacity;
            }
        }
    }
}

TEST(Test__PrefillGraphCache, Preflight_AllowsExactGraphBelowPaddedBucketFloor)
{
    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 256;
    PrefillGraphCache cache(config);

    PrefillGraphCacheKey key;
    key.seq_len = 64;
    key.device_id = DeviceId::rocm(0);
    auto graph = buildCapturableGraph(key.device_id);

    const auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        false,
        false,
        /*real_seq_len=*/64,
        /*bucket_seq_len=*/64);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None)
        << "The minimum coalesces padded raw prompts; it must not authorize eager execution for exact GPU graphs.";
}

TEST(Test__PrefillGraphCache, Preflight_RejectsCPUDevice)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    PrefillGraphCacheKey key;
    key.seq_len = 512;
    key.device_id = DeviceId::cpu();
    auto graph = buildCapturableGraph(key.device_id);

    auto reason = cache.preflight(graph, key, nullptr, false);
    EXPECT_EQ(reason, PrefillGraphRejectReason::NotGPUDevice);
}

TEST(Test__PrefillGraphCache, Preflight_AllowsSnapshots)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    auto graph = buildCapturableGraph(key.device_id);

    auto reason = cache.preflight(graph, key, nullptr, /*snapshots_active=*/true);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None);
}

TEST(Test__PrefillGraphCache, Preflight_AllowsExactShapeMoERebalancing)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    auto graph = buildCapturableGraph(key.device_id);

    auto reason = cache.preflight(graph, key, nullptr, false, /*moe_rebalancing_active=*/true);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None);
}

TEST(Test__PrefillGraphCache, Preflight_RejectsPaddedBucketNonGraphStableMoERebalancing)
{
    PrefillGraphConfig config;
    config.buckets_enabled = true;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(768);
    auto graph = buildCapturableGraph(key.device_id);

    auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/true,
        /*real_seq_len=*/512,
        /*bucket_seq_len=*/768);
    EXPECT_EQ(reason, PrefillGraphRejectReason::ActiveMoERebalancing);
}

TEST(Test__PrefillGraphCache, Preflight_AllowsPaddedBucketGraphStableMoERebalancing)
{
    PrefillGraphConfig config;
    config.buckets_enabled = true;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(768);
    auto graph = buildCapturableGraph(key.device_id);

    auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/true,
        /*real_seq_len=*/512,
        /*bucket_seq_len=*/768,
        PrefillGraphPreflightMode::Default,
        /*collectives_graph_capturable=*/false,
        /*heterogeneous_segmentation_admitted=*/false,
        PrefillMoEGraphStability::Stable);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None);
}

TEST(Test__PrefillGraphCache, Preflight_RejectsCollectives)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    auto graph = buildCapturableGraph(key.device_id);

    std::unordered_set<std::string> collectives = {"allreduce_0"};
    auto reason = cache.preflight(graph, key, &collectives, false);
    EXPECT_EQ(reason, PrefillGraphRejectReason::CollectiveNodesPresent);
}

TEST(Test__PrefillGraphCache, Preflight_AllowsCallerVettedGraphCapturableCollectives)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    auto graph = buildCapturableGraph(key.device_id);

    std::unordered_set<std::string> collectives = {"allreduce_0"};
    auto reason = cache.preflight(
        graph,
        key,
        &collectives,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/0,
        /*bucket_seq_len=*/0,
        PrefillGraphPreflightMode::Default,
        /*collectives_graph_capturable=*/true);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None);
}

TEST(Test__PrefillGraphCache, Preflight_CallerVettedCollectivesStillRequireCapturableStages)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);

    ComputeGraph graph;
    graph.addNode("stage_0", std::make_unique<CapturableMockStage>("stage_0", key.device_id), key.device_id);
    graph.addNode("stage_1", std::make_unique<NonCapturableMockStage>("stage_1", key.device_id), key.device_id);
    graph.addDependency("stage_1", "stage_0");

    std::unordered_set<std::string> collectives = {"allreduce_0"};
    auto reason = cache.preflight(
        graph,
        key,
        &collectives,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/0,
        /*bucket_seq_len=*/0,
        PrefillGraphPreflightMode::Default,
        /*collectives_graph_capturable=*/true);
    EXPECT_EQ(reason, PrefillGraphRejectReason::StageNotCapturable);
}

TEST(Test__PrefillGraphCache, Preflight_RejectsNonCapturableStage)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);

    // Build graph with a non-capturable stage
    ComputeGraph graph;
    graph.addNode("stage_0", std::make_unique<CapturableMockStage>("stage_0", key.device_id), key.device_id);
    graph.addNode("stage_1", std::make_unique<NonCapturableMockStage>("stage_1", key.device_id), key.device_id);
    graph.addDependency("stage_1", "stage_0");

    auto reason = cache.preflight(graph, key, nullptr, false);
    EXPECT_EQ(reason, PrefillGraphRejectReason::StageNotCapturable);
}

TEST(Test__PrefillGraphCache, Preflight_ExactShapeUsesLazySupportBeforeWarmupReadiness)
{
    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 1;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(595);
    ComputeGraph graph;
    auto stage = std::make_unique<ColdLazyPreflightOnlyMockStage>("lazy_stage", key.device_id);
    auto *stage_ptr = stage.get();
    graph.addNode("lazy_stage", std::move(stage), key.device_id);

    auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/595,
        /*bucket_seq_len=*/595);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None)
        << "Exact-shape cold preflight should allow a support-only warmup pass.";

    reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/595,
        /*bucket_seq_len=*/595,
        PrefillGraphPreflightMode::CaptureReady);
    EXPECT_EQ(reason, PrefillGraphRejectReason::StageNotCapturable)
        << "Capture itself must still require warmed graph resources.";

    stage_ptr->setCaptureReady(true);
    reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/595,
        /*bucket_seq_len=*/595,
        PrefillGraphPreflightMode::CaptureReady);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None);
}

TEST(Test__PrefillGraphCache, Preflight_ColdPaddedBucketUsesSupportBeforeWarmupReadiness)
{
    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 1;
    config.buckets_enabled = true;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(608);
    ComputeGraph graph;
    auto stage = std::make_unique<ColdPaddedPreflightOnlyMockStage>("warmup_ready_stage", key.device_id);
    auto *stage_ptr = stage.get();
    graph.addNode("warmup_ready_stage", std::move(stage), key.device_id);

    auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/595,
        /*bucket_seq_len=*/608);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None);

    cache.markWarmedUp(key);
    reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/595,
        /*bucket_seq_len=*/608);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None)
        << "Default preflight validates support so a fresh warmup can run.";

    const auto reset = cache.prepareEntriesForRequestReset();
    ASSERT_EQ(reset.initialized, 1u);
    ASSERT_EQ(cache.phase(key), PrefillGraphPhase::Initialized);

    reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/595,
        /*bucket_seq_len=*/608,
        PrefillGraphPreflightMode::ColdPaddedSupport);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None)
        << "Initialized entries may validate padded-bucket support for a fresh warmup.";

    reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/595,
        /*bucket_seq_len=*/608,
        PrefillGraphPreflightMode::CaptureReady);
    EXPECT_EQ(reason, PrefillGraphRejectReason::StageNotCapturable)
        << "Initialized entries must still pass strict capture readiness before capture.";

    stage_ptr->setCaptureReady(true);
    reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/595,
        /*bucket_seq_len=*/608);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None);
}

TEST(Test__PrefillGraphCache, Preflight_AcceptsColdPaddedRocmMoERoutingBeforeKernelWarmup)
{
    constexpr int seq_len = 608;
    constexpr int real_seq_len = 595;
    constexpr int d_model = 64;
    constexpr int num_experts = 4;
    constexpr int top_k = 2;

    auto input = TestTensorFactory::createFP32({seq_len, d_model});
    auto gate_weights = TestTensorFactory::createFP32({num_experts, d_model});
    auto output_indices = TestTensorFactory::createFP32({seq_len * top_k, 1});
    auto output_weights = TestTensorFactory::createFP32({seq_len * top_k, 1});

    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 1;
    config.buckets_enabled = true;
    PrefillGraphCache cache(config);

    PrefillGraphCacheKey key;
    key.seq_len = seq_len;
    key.device_id = DeviceId::rocm(0);

    ComputeGraph graph;
    auto params = makeColdRocmRoutingParams(
        input.get(),
        gate_weights.get(),
        output_indices.get(),
        output_weights.get(),
        key.device_id,
        seq_len,
        d_model,
        num_experts,
        top_k);
    graph.addNode("layer0_moe_routing", std::make_unique<MoERoutingStage>(params), key.device_id);

    const auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        real_seq_len,
        seq_len);

#if defined(HAVE_ROCM)
    EXPECT_EQ(reason, PrefillGraphRejectReason::None);
#else
    EXPECT_EQ(reason, PrefillGraphRejectReason::StageNotCapturable);
#endif
}

/**
 * @brief A padded router must name the resident scalar that masks padding rows.
 *
 * Backend support alone is insufficient: without this device-owned logical-row
 * count, a fixed-width captured launch would route synthetic padding and mutate
 * downstream expert state. Cold preflight must reject that incomplete graph
 * before warmup or capture can hide the missing ownership edge.
 */
TEST(Test__PrefillGraphCache, Preflight_RejectsPaddedMoERoutingWithoutResidentRowCount)
{
    constexpr int seq_len = 608;
    constexpr int real_seq_len = 595;
    constexpr int d_model = 64;
    constexpr int num_experts = 4;
    constexpr int top_k = 2;

    auto input = TestTensorFactory::createFP32({seq_len, d_model});
    auto gate_weights = TestTensorFactory::createFP32({num_experts, d_model});
    auto output_indices = TestTensorFactory::createFP32({seq_len * top_k, 1});
    auto output_weights = TestTensorFactory::createFP32({seq_len * top_k, 1});

    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 1;
    config.buckets_enabled = true;
    PrefillGraphCache cache(config);

    PrefillGraphCacheKey key;
    key.seq_len = seq_len;
    key.device_id = DeviceId::rocm(0);

    auto params = makeColdRocmRoutingParams(
        input.get(),
        gate_weights.get(),
        output_indices.get(),
        output_weights.get(),
        key.device_id,
        seq_len,
        d_model,
        num_experts,
        top_k);
    params.active_row_count_device = nullptr;

    ComputeGraph graph;
    graph.addNode(
        "layer0_moe_routing",
        std::make_unique<MoERoutingStage>(params),
        key.device_id);

    EXPECT_EQ(
        cache.preflight(
            graph,
            key,
            nullptr,
            /*snapshots_active=*/false,
            /*moe_rebalancing_active=*/false,
            real_seq_len,
            seq_len),
        PrefillGraphRejectReason::StageNotCapturable);
}

TEST(Test__PrefillGraphCache, Preflight_ColdPaddedMoERoutingUsesBackendGroupedCapability)
{
    constexpr int seq_len = 608;
    constexpr int real_seq_len = 595;
    constexpr int d_model = 64;
    constexpr int num_experts = 4;
    constexpr int top_k = 2;

    auto input = TestTensorFactory::createFP32({seq_len, d_model});
    auto gate_weights = TestTensorFactory::createFP32({num_experts, d_model});
    auto output_indices = TestTensorFactory::createFP32({seq_len * top_k, 1});
    auto output_weights = TestTensorFactory::createFP32({seq_len * top_k, 1});

    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 1;
    config.buckets_enabled = true;
    PrefillGraphCache cache(config);

    {
        PrefillGraphCacheKey key;
        key.seq_len = seq_len;
        key.device_id = DeviceId::rocm(0);

        ComputeGraph graph;
        auto params = makeColdRocmRoutingParams(
            input.get(), gate_weights.get(), output_indices.get(), output_weights.get(),
            key.device_id, seq_len, d_model, num_experts, top_k);
        graph.addNode("layer0_moe_routing", std::make_unique<MoERoutingStage>(params), key.device_id);

        const auto reason = cache.preflight(
            graph, key, nullptr, false, false, real_seq_len, seq_len);
#if defined(HAVE_ROCM)
        EXPECT_EQ(reason, PrefillGraphRejectReason::None)
            << "Cold padded MoE routing should use compiled backend capability, "
               "not a runtime capability-advertisement switch";
#else
        EXPECT_EQ(reason, PrefillGraphRejectReason::StageNotCapturable);
#endif
    }

    {
        PrefillGraphCacheKey key;
        key.seq_len = seq_len;
        key.device_id = DeviceId::cuda(0);

        ComputeGraph graph;
        auto params = makeColdRocmRoutingParams(
            input.get(), gate_weights.get(), output_indices.get(), output_weights.get(),
            key.device_id, seq_len, d_model, num_experts, top_k);
        graph.addNode("layer0_moe_routing", std::make_unique<MoERoutingStage>(params), key.device_id);

        const auto reason = cache.preflight(
            graph, key, nullptr, false, false, real_seq_len, seq_len);
#if defined(HAVE_CUDA)
        EXPECT_EQ(reason, PrefillGraphRejectReason::None);
#else
        EXPECT_EQ(reason, PrefillGraphRejectReason::StageNotCapturable);
#endif
    }
}

TEST(Test__PrefillGraphCache, Preflight_AcceptsAllCapturableGraph)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    auto graph = buildCapturableGraph(key.device_id);

    auto reason = cache.preflight(graph, key, nullptr, false);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None);
}

TEST(Test__PrefillGraphCache, Preflight_AcceptsEmptyCollectiveSet)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    auto graph = buildCapturableGraph(key.device_id);

    std::unordered_set<std::string> empty_collectives;
    auto reason = cache.preflight(graph, key, &empty_collectives, false);
    EXPECT_EQ(reason, PrefillGraphRejectReason::None);
}

TEST(Test__PrefillGraphCache, Preflight_RejectsPaddedBucketWithUnsupportedGDNState)
{
    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 1;
    config.buckets_enabled = true;
    PrefillGraphCache cache(config);
    auto key = makeGPUKey(768);
    ComputeGraph graph;
    graph.addNode("gdn_recurrence",
                  std::make_unique<MockComputeStage>(
                      ComputeStageType::GDN_RECURRENCE,
                      "gdn_recurrence",
                      key.device_id),
                  key.device_id);

    auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/513,
        /*bucket_seq_len=*/768);

    EXPECT_EQ(reason, PrefillGraphRejectReason::GDNWithPaddedBucket);
    EXPECT_STREQ(toString(reason), "GDNWithPaddedBucket");
}

TEST(Test__PrefillGraphCache, Preflight_AcceptsPaddedBucketWithSupportedGDNState)
{
    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 1;
    config.buckets_enabled = true;
    PrefillGraphCache cache(config);
    auto key = makeGPUKey(768);
    ComputeGraph graph;
    graph.addNode("short_conv",
                  std::make_unique<PaddedRealLengthContractMockStage>(
                      ComputeStageType::SHORT_CONV1D,
                      "short_conv",
                      key.device_id),
                  key.device_id);
    graph.addNode("gdn_recurrence",
                  std::make_unique<PaddedRealLengthContractMockStage>(
                      ComputeStageType::GDN_RECURRENCE,
                      "gdn_recurrence",
                      key.device_id),
                  key.device_id);
    graph.addDependency("gdn_recurrence", "short_conv");

    auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/513,
        /*bucket_seq_len=*/768);

    EXPECT_EQ(reason, PrefillGraphRejectReason::None);
}

TEST(Test__PrefillGraphCache, Preflight_RejectsPaddedBucketIfAnyGDNStateLacksContract)
{
    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 1;
    config.buckets_enabled = true;
    PrefillGraphCache cache(config);
    auto key = makeGPUKey(768);
    ComputeGraph graph;
    graph.addNode("short_conv",
                  std::make_unique<PaddedRealLengthContractMockStage>(
                      ComputeStageType::SHORT_CONV1D,
                      "short_conv",
                      key.device_id),
                  key.device_id);
    graph.addNode("gdn_recurrence",
                  std::make_unique<MockComputeStage>(
                      ComputeStageType::GDN_RECURRENCE,
                      "gdn_recurrence",
                      key.device_id),
                  key.device_id);
    graph.addDependency("gdn_recurrence", "short_conv");

    auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/513,
        /*bucket_seq_len=*/768);

    EXPECT_EQ(reason, PrefillGraphRejectReason::GDNWithPaddedBucket);
}

TEST(Test__PrefillGraphCache, Preflight_RejectsSupportedPaddedGDNWhenStageIsNotCapturable)
{
    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 1;
    config.buckets_enabled = true;
    PrefillGraphCache cache(config);
    auto key = makeGPUKey(768);
    ComputeGraph graph;
    graph.addNode("gdn_recurrence",
                  std::make_unique<NonCapturablePaddedRealLengthContractMockStage>(
                      ComputeStageType::GDN_RECURRENCE,
                      "gdn_recurrence",
                      key.device_id),
                  key.device_id);

    auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/513,
        /*bucket_seq_len=*/768);

    EXPECT_EQ(reason, PrefillGraphRejectReason::StageNotCapturable);
}

TEST(Test__PrefillGraphCache, Preflight_RejectsPaddedBucketWhenBucketsDisabled)
{
    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 1;
    config.buckets_enabled = false;
    PrefillGraphCache cache(config);
    auto key = makeGPUKey(768);
    auto graph = buildCapturableGraph(key.device_id);

    auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/513,
        /*bucket_seq_len=*/768);

    EXPECT_EQ(reason, PrefillGraphRejectReason::FeatureDisabled);
}

TEST(Test__PrefillGraphCache, Preflight_AllowsExactBucketWithGDNState)
{
    PrefillGraphConfig config;
    config.minimum_padded_bucket_seq_len = 1;
    PrefillGraphCache cache(config);
    auto key = makeGPUKey(768);
    ComputeGraph graph;
    graph.addNode("gdn_recurrence",
                  std::make_unique<MockComputeStage>(
                      ComputeStageType::GDN_RECURRENCE,
                      "gdn_recurrence",
                      key.device_id),
                  key.device_id);

    auto reason = cache.preflight(
        graph,
        key,
        nullptr,
        /*snapshots_active=*/false,
        /*moe_rebalancing_active=*/false,
        /*real_seq_len=*/768,
        /*bucket_seq_len=*/768);

    EXPECT_EQ(reason, PrefillGraphRejectReason::None);
}

// =============================================================================
// Test: Invalidation
// =============================================================================

TEST(Test__PrefillGraphCache, InvalidateAll_ResetsEntries)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key1 = makeGPUKey(256);
    auto key2 = makeGPUKey(512);
    cache.markWarmedUp(key1);
    cache.markWarmedUp(key2);

    EXPECT_EQ(cache.phase(key1), PrefillGraphPhase::Warmup);
    EXPECT_EQ(cache.phase(key2), PrefillGraphPhase::Warmup);

    cache.invalidateAll();

    EXPECT_EQ(cache.phase(key1), PrefillGraphPhase::Cold);
    EXPECT_EQ(cache.phase(key2), PrefillGraphPhase::Cold);
    EXPECT_FALSE(cache.hasGraph(key1));
    EXPECT_FALSE(cache.hasGraph(key2));
}

TEST(Test__PrefillGraphCache, Invalidate_SingleEntry)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key1 = makeGPUKey(256);
    auto key2 = makeGPUKey(512);
    cache.markWarmedUp(key1);
    cache.markWarmedUp(key2);

    cache.invalidate(key1);

    EXPECT_EQ(cache.phase(key1), PrefillGraphPhase::Cold);
    EXPECT_EQ(cache.phase(key2), PrefillGraphPhase::Warmup);
}

// =============================================================================
// Test: Launch/Capture Guards
// =============================================================================

TEST(Test__PrefillGraphCache, Launch_FailsIfNotReady)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    EXPECT_FALSE(cache.launch(key));

    cache.markWarmedUp(key);
    EXPECT_FALSE(cache.launch(key));
}

TEST(Test__PrefillGraphCache, CaptureTransactionFailsIfNotWarmedUp)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    // Cold state - should fail
    EXPECT_FALSE(cache.captureAndInstantiate(
        key,
        nullptr,
        nullptr,
        []() { return true; }));
}

TEST(Test__PrefillGraphCache, CaptureTransactionFailsWithNullContext)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    cache.markWarmedUp(key);
    // Null GPU context - should fail
    EXPECT_FALSE(cache.captureAndInstantiate(
        key,
        nullptr,
        nullptr,
        []() { return true; }));
}

TEST(Test__PrefillGraphCache, CaptureTransactionFailsWithNullExplicitStream)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);
    PrefillMockGPUContext gpu_ctx;

    auto key = makeGPUKey(512);
    cache.markWarmedUp(key);

    EXPECT_FALSE(cache.captureAndInstantiate(
        key,
        &gpu_ctx,
        nullptr,
        []() { return true; }));
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Warmup);
    EXPECT_EQ(gpu_ctx.default_capture_calls_, 0);
    EXPECT_EQ(gpu_ctx.explicit_capture_calls_, 0);
}

TEST(Test__PrefillGraphCache, CaptureTransactionUsesExplicitStreamOverload)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);
    PrefillMockGPUContext gpu_ctx;

    auto key = makeGPUKey(512);
    cache.markWarmedUp(key);
    void *explicit_stream = gpu_ctx.createStream();

    bool body_observed_capturing_phase = false;
    EXPECT_TRUE(cache.captureAndInstantiate(
        key,
        &gpu_ctx,
        explicit_stream,
        [&]()
        {
            body_observed_capturing_phase =
                cache.phase(key) == PrefillGraphPhase::Capturing;
            return true;
        }));
    EXPECT_TRUE(body_observed_capturing_phase);
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Ready);
    EXPECT_EQ(gpu_ctx.default_capture_calls_, 0);
    EXPECT_EQ(gpu_ctx.explicit_capture_calls_, 1);
    EXPECT_EQ(gpu_ctx.last_capture_stream_, explicit_stream);
    EXPECT_EQ(gpu_ctx.capture_probe_.begin_calls, 1);
    EXPECT_EQ(gpu_ctx.capture_probe_.end_calls, 1);
    EXPECT_EQ(gpu_ctx.capture_probe_.instantiate_calls, 1);
    EXPECT_TRUE(cache.materializedTransactionZeroPending(key));
    EXPECT_EQ(cache.replayCount(key), 0);

    EXPECT_TRUE(cache.launch(key));
    EXPECT_FALSE(cache.materializedTransactionZeroPending(key));
    EXPECT_EQ(cache.replayCount(key), 1);
}

/** @test Neither a rejected graph nor a replay can add retained kernel definitions. */
namespace
{
    struct InventoryEnvironment
    {
        const std::array<const char *, 3> names{"LLAMINAR_GPU_GRAPH_KERNEL_INVENTORY",
            "LLAMINAR_PERF_STATS_SUMMARY", "LLAMINAR_PERF_STATS_FILTER"};
        std::array<std::optional<std::string>, 3> saved;
        InventoryEnvironment()
        {
            for (size_t i = 0; i < names.size(); ++i)
                if (const auto *v = std::getenv(names[i])) saved[i] = v;
            ::setenv(names[0], "0", 1);
            ::setenv(names[1], "1", 1);
            ::setenv(names[2], "gpu_graph_inventory", 1);
            reload();
        }
        ~InventoryEnvironment()
        {
            for (size_t i = 0; i < names.size(); ++i)
                if (saved[i]) ::setenv(names[i], saved[i]->c_str(), 1);
                else ::unsetenv(names[i]);
            reload();
        }
        void reload()
        {
            mutableDebugEnv().reload();
            PerfStatsCollector::reloadConfigurationFromEnvironment();
            PerfStatsCollector::reset();
        }
    };
}

/** @brief Cold materialization and repeated launches use the same policy and distinct bucket definitions. */
TEST(Test__PrefillGraphCache, NativeTimelineEvidenceSeparatesBucketsAndSubmissions)
{
    InventoryEnvironment env;
    ASSERT_EQ(::setenv(env.names[2], "forward_graph", 1), 0);
    env.reload();
    using Policy = DeviceGraphExecutor::GraphReplayPlanPolicy;
    DeviceGraphExecutor::GraphSegmentCache cache;
    cache.perf_context = "prefill_bucket";
    cache.replay_workload = {.seq_len = 128, .batch_size = 1, .m = 128, .moe_placement_epoch = 2};
    EXPECT_EQ(nativeInventoryContext(cache), "prefill_bucket/seq:128/batch:1/epoch:2");
    cache.replay_workload.seq_len = cache.replay_workload.m = 16384;
    EXPECT_EQ(nativeInventoryContext(cache), "prefill_bucket/seq:16384/batch:1/epoch:2");
    cache.replay_workload.decode = true;
    cache.perf_context = "main_decode";
    EXPECT_EQ(nativeInventoryContext(cache), "main_decode");

    const auto timeline = PrefillReplayEvidence::forPolicy(Policy::RequireFullGraph);
    EXPECT_STREQ(timeline.reason, "device_timeline_full_graph");
    timeline.materialized(DeviceId::cuda(0), 16384);
    EXPECT_TRUE(PerfStatsCollector::snapshot({"forward_graph.prefill_device_timeline_graph"}).empty());
    for (int visit = 0; visit < 2; ++visit)
        timeline.submitted(DeviceId::cuda(0), 16384, 16384, "replay");
    const auto setup = PerfStatsCollector::snapshot({"forward_graph.prefill_graph_materialized_without_launch"});
    const auto replay = PerfStatsCollector::snapshot({"forward_graph.prefill_device_timeline_graph"});
    ASSERT_EQ(setup.size(), 1u);
    ASSERT_EQ(replay.size(), 1u);
    EXPECT_EQ(setup.front().count, 1u);
    EXPECT_EQ(replay.front().count, 2u);
    EXPECT_EQ(replay.front().tags.at("transaction"), "replay");
    EXPECT_EQ(replay.front().tags.at("replay_plan"), setup.front().tags.at("replay_plan"));
    EXPECT_EQ(replay.front().tags.at("replay_plan"), timeline.reason);
    EXPECT_TRUE(PerfStatsCollector::snapshot({"forward_graph.prefill_heterogeneous_segmented_graph"}).empty());
    for (const auto policy : {Policy::RequireRetainedParentComposition,
                              Policy::RequireRetainedParentWithConcurrentTicketService,
                              Policy::RequireCloneableParentComposition})
        EXPECT_STREQ(PrefillReplayEvidence::forPolicy(policy).counter, "prefill_retained_sparse_parent_graph");
    EXPECT_STREQ(PrefillReplayEvidence::forPolicy(Policy::AllowHeterogeneousBoundarySegmentation).reason,
                 "heterogeneous_boundary_segmentation");
}

TEST(Test__PrefillGraphCache, KernelInventoryTracksAdmittedDefinitionsOnly)
{
    InventoryEnvironment env;
    PrefillGraphCache cache(PrefillGraphConfig{});
    PrefillMockGPUContext gpu;
    auto &probe = gpu.capture_probe_;
    auto *stream = gpu.createStream();
    const auto capture = [&](const PrefillGraphCacheKey &key, size_t sites = 0) {
        cache.markWarmedUp(key);
        return cache.captureAndInstantiate(key, &gpu, stream, [] { return true; }, nullptr, nullptr, sites);
    };
    ASSERT_TRUE(capture(makeGPUKey(256)));
    ASSERT_EQ(probe.inspections, 0);
    ASSERT_EQ(::setenv(env.names[0], "1", 1), 0);
    env.reload();
    auto key = makeGPUKey(512);
    key.domain_id = "mapped";
    key.real_token_count = 300;
    key.participant_id = 1;
    key.first_layer = 2;
    key.layer_count = 3;
    key.placement_epoch = 4;
    key.topology_signature = 5;
    EXPECT_FALSE(capture(key, 1)); // This fake owns no CUDA work handles.
    EXPECT_EQ(probe.inspections, 0);
    using Inventory = FakePrefillGraphCaptureProbe::Inventory;
    probe.inventory = Inventory::BadTail;
    EXPECT_FALSE(capture(key));
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);
    probe.inventory = Inventory::Throw;
    EXPECT_THROW(capture(key), std::runtime_error);
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);
    EXPECT_EQ(cache.captureCount(key), 0u);
    EXPECT_TRUE(PerfStatsCollector::snapshot({"gpu_graph_inventory"}).empty());

    probe.inventory = Inventory::Valid;
    for (const auto topology : {5u, 6u})
    {
        key.topology_signature = topology;
        ASSERT_TRUE(capture(key));
        ASSERT_TRUE(cache.launch(key));
        ASSERT_TRUE(cache.launch(key));
    }
    EXPECT_EQ(probe.inspections, 4);
    const auto peaks = PerfStatsCollector::snapshot({"gpu_graph_inventory.fragment_peak_compute_nodes"});
    ASSERT_EQ(peaks.size(), 2u);
    for (const auto &peak : peaks)
    {
        EXPECT_EQ(peak.count, 1u); // One materialization, not two replays.
        EXPECT_EQ(peak.value, 2.0); // Two kernels, not one root node.
        EXPECT_EQ(peak.sequence_maximum_words, std::vector<uint64_t>{2});
    }
    const auto records = PerfStatsCollector::snapshot({"gpu_graph_inventory.kernel_nodes"});
    ASSERT_EQ(records.size(), 2u);
    EXPECT_NE(records[0].tags.at("fragment"), records[1].tags.at("fragment"));
    for (const auto &record : records)
    {
        const std::string prefix = "prefill:512/real:300/participant:1/first:2/layers:3/epoch:4/topology:";
        const auto &fragment = record.tags.at("fragment");
        EXPECT_TRUE(fragment == prefix + "5/domain:mapped" || fragment == prefix + "6/domain:mapped");
        EXPECT_EQ(record.device, key.device_id.toString());
        EXPECT_EQ(record.phase, "graph_setup");
        EXPECT_EQ(record.tags.at("kernel"), "counted");
        EXPECT_EQ(record.tags.at("block"), "256x1x1");
        EXPECT_EQ(record.count, 2u);
        EXPECT_EQ(record.value, 2.0);
    }
}

TEST(Test__PrefillGraphCache, SetupMaterializationArmsColdEntryWithoutWarmup)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);
    const auto key = makeGPUKey(512);

    ASSERT_EQ(cache.phase(key), PrefillGraphPhase::Cold);
    cache.markInitializedForSetupMaterialization(key);

    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Initialized);
    EXPECT_EQ(cache.warmupCount(key), 0);
    EXPECT_EQ(cache.initializedCount(key), 1);
    EXPECT_FALSE(cache.hasGraph(key));
    EXPECT_FALSE(cache.materializedTransactionZeroPending(key));

    cache.markInitializedForSetupMaterialization(key);
    EXPECT_EQ(cache.initializedCount(key), 1)
        << "Idempotent setup discovery must not invent another lifecycle transition";
}

TEST(Test__PrefillGraphCache, CaptureBodyFailureClosesTransactionAndStaysCold)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);
    PrefillMockGPUContext gpu_ctx;

    auto key = makeGPUKey(512);
    cache.markWarmedUp(key);
    void *explicit_stream = gpu_ctx.createStream();

    EXPECT_FALSE(cache.captureAndInstantiate(
        key,
        &gpu_ctx,
        explicit_stream,
        []() { return false; }));
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);
    EXPECT_FALSE(cache.hasGraph(key));
    EXPECT_EQ(gpu_ctx.capture_probe_.begin_calls, 1);
    EXPECT_EQ(gpu_ctx.capture_probe_.end_calls, 1);
    EXPECT_EQ(gpu_ctx.capture_probe_.instantiate_calls, 0)
        << "A failed graph body may not publish an executable.";
}

/** @test A peer's cancellation closes this partial record and allows ordinary owner retirement. */
TEST(Test__PrefillGraphCache, IncompleteDependencyCaptureRetiresBeforeInvalidation)
{
    PrefillGraphCache cache(PrefillGraphConfig{});
    PrefillMockGPUContext gpu_ctx;
    const auto key = makeGPUKey(512);
    cache.markWarmedUp(key);
    auto *stream = gpu_ctx.createStream();
    const int first = 1, missing = 2;
    GraphCaptureDependencyLedger ledger(key.device_id, stream,
        {{.stage_identity = &first, .stage_name = "first participant-local stage"},
         {.stage_identity = &missing, .stage_name = "stage canceled by peer"}}, "prefill peer cancellation");
    EXPECT_THROW(cache.captureAndInstantiate(key, &gpu_ctx, stream, [&] {
        ScopedGraphCaptureStage recorded(&first, stream);
        recorded.complete();
        return false;
    }, &ledger), std::logic_error);
    EXPECT_FALSE(isGraphCaptureActive());
    EXPECT_EQ(gpu_ctx.capture_probe_.end_calls, 1);
    EXPECT_EQ(gpu_ctx.capture_probe_.instantiate_calls, 0);
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);
    EXPECT_FALSE(cache.hasGraph(key));
    cache.invalidateAll();
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);
    EXPECT_FALSE(cache.hasGraph(key));
}

TEST(Test__PrefillGraphCache, FailedBackendCaptureClosureIsFatal)
{
    EXPECT_DEATH(
        {
            PrefillGraphConfig config;
            PrefillGraphCache cache(config);
            PrefillMockGPUContext gpu_ctx;
            gpu_ctx.capture_probe_.end_succeeds = false;

            const auto key = makeGPUKey(512);
            cache.markWarmedUp(key);
            (void)cache.captureAndInstantiate(
                key,
                &gpu_ctx,
                gpu_ctx.createStream(),
                []() { return false; });
        },
        "Fatal backend endCapture failure");
}

// =============================================================================
// Test: Cache Key Distinctness
// =============================================================================

TEST(Test__PrefillGraphCache, CacheKey_DifferentSeqLensAreDistinct)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key1 = makeGPUKey(256);
    auto key2 = makeGPUKey(512);

    cache.markWarmedUp(key1);
    EXPECT_EQ(cache.phase(key1), PrefillGraphPhase::Warmup);
    EXPECT_EQ(cache.phase(key2), PrefillGraphPhase::Cold);
    EXPECT_EQ(cache.size(), 1u);

    cache.markWarmedUp(key2);
    EXPECT_EQ(cache.size(), 2u);
}

TEST(Test__PrefillGraphCache, Capacity_EvictsLeastRecentlyUsedBucket)
{
    PrefillGraphConfig config;
    config.max_cached_entries = 2;
    PrefillGraphCache cache(config);

    auto key64 = makeGPUKey(64);
    auto key128 = makeGPUKey(128);
    auto key256 = makeGPUKey(256);

    cache.markWarmedUp(key64);
    cache.markWarmedUp(key128);
    EXPECT_EQ(cache.size(), 2u);

    // Touch key64 so key128 is the least-recently-used entry when the third
    // bucket is inserted.
    cache.markWarmedUp(key64);
    cache.markWarmedUp(key256);

    EXPECT_EQ(cache.size(), 2u);
    EXPECT_EQ(cache.phase(key64), PrefillGraphPhase::Warmup);
    EXPECT_EQ(cache.phase(key128), PrefillGraphPhase::Cold);
    EXPECT_EQ(cache.phase(key256), PrefillGraphPhase::Warmup);
    EXPECT_EQ(cache.evictionCount(), 1u);
}

TEST(Test__PrefillGraphCache, Capacity_EvictedBucketWarmsAndCapturesAgain)
{
    PrefillGraphConfig config;
    config.max_cached_entries = 1;
    PrefillGraphCache cache(config);
    PrefillMockGPUContext gpu_ctx;
    void *explicit_stream = gpu_ctx.createStream();

    auto key256 = makeGPUKey(256);
    auto key512 = makeGPUKey(512);

    // First lifecycle for key256: warm up, capture, instantiate, and become ready.
    cache.markWarmedUp(key256);
    ASSERT_TRUE(cache.captureAndInstantiate(
        key256,
        &gpu_ctx,
        explicit_stream,
        []() { return true; }));
    EXPECT_EQ(cache.phase(key256), PrefillGraphPhase::Ready);
    EXPECT_EQ(cache.warmupCount(key256), 1u);
    EXPECT_EQ(cache.captureCount(key256), 1u);

    // Inserting key512 evicts key256 because the cap is one entry.
    cache.markWarmedUp(key512);
    EXPECT_EQ(cache.phase(key256), PrefillGraphPhase::Cold);
    EXPECT_EQ(cache.phase(key512), PrefillGraphPhase::Warmup);
    EXPECT_EQ(cache.evictionCount(), 1u);

    // A new key256 request must explicitly warm and capture again. Lifetime
    // counters survive the eviction, so the test distinguishes recapture from
    // any silent normal-path execution that would leave these counts unchanged.
    cache.markWarmedUp(key256);
    ASSERT_TRUE(cache.captureAndInstantiate(
        key256,
        &gpu_ctx,
        explicit_stream,
        []() { return true; }));

    EXPECT_EQ(cache.phase(key256), PrefillGraphPhase::Ready);
    EXPECT_EQ(cache.warmupCount(key256), 2u);
    EXPECT_EQ(cache.captureCount(key256), 2u);
    EXPECT_EQ(cache.evictionCount(), 2u);
}

TEST(Test__PrefillGraphCache, Capacity_ZeroMeansUnlimited)
{
    PrefillGraphConfig config;
    config.max_cached_entries = 0;
    PrefillGraphCache cache(config);

    cache.markWarmedUp(makeGPUKey(64));
    cache.markWarmedUp(makeGPUKey(128));
    cache.markWarmedUp(makeGPUKey(256));

    EXPECT_EQ(cache.size(), 3u);
    EXPECT_EQ(cache.evictionCount(), 0u);
}

TEST(Test__PrefillGraphCache, CacheKey_PlacementEpochDifference)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    PrefillGraphCacheKey key1;
    key1.seq_len = 512;
    key1.device_id = DeviceId::rocm(0);
    key1.placement_epoch = 0;

    PrefillGraphCacheKey key2 = key1;
    key2.placement_epoch = 1;

    cache.markWarmedUp(key1);
    cache.markWarmedUp(key2);

    EXPECT_EQ(cache.size(), 2u);
    cache.invalidate(key1);
    EXPECT_EQ(cache.phase(key1), PrefillGraphPhase::Cold);
    EXPECT_EQ(cache.phase(key2), PrefillGraphPhase::Warmup);
}

TEST(Test__PrefillGraphCache, CacheKey_DomainParticipantAndChunkRangesDoNotAlias)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    PrefillGraphCacheKey base = makeGPUKey(512);
    base.domain_id = "continuation";
    base.participant_id = 0;
    base.real_token_count = 384;
    base.first_layer = 0;
    base.layer_count = 8;
    base.placement_epoch = 7;
    base.topology_signature = 101;

    auto different_domain = base;
    different_domain.domain_id = "expert_hot";

    auto different_participant = base;
    different_participant.participant_id = 1;

    auto different_real_tokens = base;
    different_real_tokens.real_token_count = 256;

    auto different_layer_range = base;
    different_layer_range.first_layer = 8;

    cache.markWarmedUp(base);
    cache.markWarmedUp(different_domain);
    cache.markWarmedUp(different_participant);
    cache.markWarmedUp(different_real_tokens);
    cache.markWarmedUp(different_layer_range);

    EXPECT_EQ(cache.size(), 5u);
    EXPECT_EQ(cache.phase(base), PrefillGraphPhase::Warmup);
    EXPECT_EQ(cache.phase(different_domain), PrefillGraphPhase::Warmup);
    EXPECT_EQ(cache.phase(different_participant), PrefillGraphPhase::Warmup);
    EXPECT_EQ(cache.phase(different_real_tokens), PrefillGraphPhase::Warmup);
    EXPECT_EQ(cache.phase(different_layer_range), PrefillGraphPhase::Warmup);

    cache.invalidate(base);
    EXPECT_EQ(cache.phase(base), PrefillGraphPhase::Cold);
    EXPECT_EQ(cache.phase(different_domain), PrefillGraphPhase::Warmup);
    EXPECT_EQ(cache.phase(different_participant), PrefillGraphPhase::Warmup);
    EXPECT_EQ(cache.phase(different_real_tokens), PrefillGraphPhase::Warmup);
    EXPECT_EQ(cache.phase(different_layer_range), PrefillGraphPhase::Warmup);
}

// =============================================================================
// Test: toString helper
// =============================================================================

TEST(Test__PrefillGraphCache, ToString_RejectReasons)
{
    EXPECT_STREQ(toString(PrefillGraphRejectReason::None), "None");
    EXPECT_STREQ(toString(PrefillGraphRejectReason::FeatureDisabled), "FeatureDisabled");
    EXPECT_STREQ(toString(PrefillGraphRejectReason::PaddedBucketBelowMinimum), "PaddedBucketBelowMinimum");
    EXPECT_STREQ(toString(PrefillGraphRejectReason::NotGPUDevice), "NotGPUDevice");
    EXPECT_STREQ(toString(PrefillGraphRejectReason::SnapshotsActive), "SnapshotsActive");
    EXPECT_STREQ(toString(PrefillGraphRejectReason::ActiveMoERebalancing), "ActiveMoERebalancing");
    EXPECT_STREQ(toString(PrefillGraphRejectReason::CollectiveNodesPresent), "CollectiveNodesPresent");
    EXPECT_STREQ(toString(PrefillGraphRejectReason::StageNotCapturable), "StageNotCapturable");
    EXPECT_STREQ(toString(PrefillGraphRejectReason::NoGPUContext), "NoGPUContext");
    EXPECT_STREQ(toString(PrefillGraphRejectReason::InvalidatedByPlacement), "InvalidatedByPlacement");
    EXPECT_STREQ(toString(PrefillGraphRejectReason::SessionReset), "SessionReset");
    EXPECT_STREQ(toString(PrefillGraphRejectReason::RequestStateReset), "RequestStateReset");
}

// =============================================================================
// Test: Node count and replay count when not ready
// =============================================================================

TEST(Test__PrefillGraphCache, NodeCount_ZeroWhenNotReady)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    EXPECT_EQ(cache.nodeCount(key), 0u);

    cache.markWarmedUp(key);
    EXPECT_EQ(cache.nodeCount(key), 0u);
}

TEST(Test__PrefillGraphCache, ReplayCount_ZeroWhenNeverLaunched)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    EXPECT_EQ(cache.replayCount(key), 0);

    cache.markWarmedUp(key);
    EXPECT_EQ(cache.replayCount(key), 0);
}

// =============================================================================
// GPU-Backend Tests (ROCm or CUDA required)
// These test the full capture/replay lifecycle on real hardware.
// =============================================================================

#if defined(HAVE_ROCM) || defined(HAVE_CUDA)

class PrefillGraphCacheGPUTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
#ifdef HAVE_ROCM
        ensureAMDFactoryRegistered();
        if (!GPUDeviceContextPool::instance().hasAMDSupport())
            GTEST_SKIP() << "ROCm not available";
        gpu_ctx_ = &GPUDeviceContextPool::instance().getAMDContext(0);
#elif defined(HAVE_CUDA)
        ensureNvidiaFactoryRegistered();
        if (!GPUDeviceContextPool::instance().hasNvidiaSupport())
            GTEST_SKIP() << "CUDA not available";
        gpu_ctx_ = &GPUDeviceContextPool::instance().getNvidiaContext(0);
#endif
    }

    IWorkerGPUContext *gpu_ctx_ = nullptr;
};

TEST_F(PrefillGraphCacheGPUTest, FullLifecycle_ColdToReady)
{
    PrefillGraphConfig config;
    config.trace = true;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);

    // Warmup
    cache.markWarmedUp(key);
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Warmup);

    // All GPU operations inside submitAndWait
    gpu_ctx_->submitAndWait([&]
                            {
        void *stream = gpu_ctx_->defaultStream();

        // Empty capture is valid and exercises the transactional state machine.
        ASSERT_TRUE(cache.captureAndInstantiate(
            key,
            gpu_ctx_,
            stream,
            [&]()
            {
                EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Capturing);
                return true;
            }));
        EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Ready);
        EXPECT_TRUE(cache.hasGraph(key));

        // Launch (replay)
        ASSERT_TRUE(cache.launch(key));
        EXPECT_EQ(cache.replayCount(key), 1);

        // Launch again
        ASSERT_TRUE(cache.launch(key));
        EXPECT_EQ(cache.replayCount(key), 2); });
}

TEST_F(PrefillGraphCacheGPUTest, InvalidateAll_ResetsReadyEntries)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    cache.markWarmedUp(key);

    gpu_ctx_->submitAndWait([&]
                            {
        void *stream = gpu_ctx_->defaultStream();
        ASSERT_TRUE(cache.captureAndInstantiate(
            key,
            gpu_ctx_,
            stream,
            []() { return true; }));
        EXPECT_TRUE(cache.hasGraph(key)); });

    cache.invalidateAll();
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);
    EXPECT_FALSE(cache.hasGraph(key));
    EXPECT_EQ(cache.nodeCount(key), 0u);
}

TEST_F(PrefillGraphCacheGPUTest, RequestResetDemotesReadyAndWarmupToInitialized)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto ready_key = makeGPUKey(512);
    cache.markWarmedUp(ready_key);

    gpu_ctx_->submitAndWait([&]
                            {
        void *stream = gpu_ctx_->defaultStream();
        ASSERT_TRUE(cache.captureAndInstantiate(
            ready_key,
            gpu_ctx_,
            stream,
            []() { return true; }));
        ASSERT_TRUE(cache.launch(ready_key));
        EXPECT_EQ(cache.replayCount(ready_key), 1); });

    auto warmup_key = makeGPUKey(1024);
    cache.markWarmedUp(warmup_key);
    ASSERT_EQ(cache.phase(warmup_key), PrefillGraphPhase::Warmup);

    const auto reset = cache.prepareEntriesForRequestReset();
    EXPECT_EQ(reset.ready_demoted, 1u);
    EXPECT_EQ(reset.initialized, 1u)
        << "Warmup-only entries keep lazy stage/kernel initialization but must lose request-armed capture state.";
    EXPECT_EQ(reset.dropped, 0u);
    EXPECT_EQ(cache.phase(ready_key), PrefillGraphPhase::Initialized);
    EXPECT_FALSE(cache.hasGraph(ready_key))
        << "Request reset must not preserve a launchable prefill executable captured against stale request state.";
    EXPECT_EQ(cache.replayCount(ready_key), 0);
    EXPECT_EQ(cache.initializedCount(ready_key), 1u);
    EXPECT_EQ(cache.phase(warmup_key), PrefillGraphPhase::Initialized);
    EXPECT_FALSE(cache.hasGraph(warmup_key));
    EXPECT_EQ(cache.initializedCount(warmup_key), 1u);
    EXPECT_EQ(cache.lastInvalidationReason(), PrefillGraphRejectReason::RequestStateReset);
}

TEST_F(PrefillGraphCacheGPUTest, InitializedEntryCanCaptureAfterStrictReadiness)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(1024);
    cache.markWarmedUp(key);
    ASSERT_EQ(cache.phase(key), PrefillGraphPhase::Warmup);

    const auto reset = cache.prepareEntriesForRequestReset();
    ASSERT_EQ(reset.initialized, 1u);
    ASSERT_EQ(cache.phase(key), PrefillGraphPhase::Initialized);

    gpu_ctx_->submitAndWait([&]
                            {
        void *stream = gpu_ctx_->defaultStream();
        ASSERT_TRUE(cache.captureAndInstantiate(
            key,
            gpu_ctx_,
            stream,
            []() { return true; }));
        EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Ready);
        EXPECT_EQ(cache.captureCount(key), 1u); });
}

TEST_F(PrefillGraphCacheGPUTest, ReplayCount_IncrementedOnLaunch)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    cache.markWarmedUp(key);

    gpu_ctx_->submitAndWait([&]
                            {
        void *stream = gpu_ctx_->defaultStream();
        ASSERT_TRUE(cache.captureAndInstantiate(
            key,
            gpu_ctx_,
            stream,
            []() { return true; }));

        ASSERT_TRUE(cache.launch(key));
        ASSERT_TRUE(cache.launch(key));
        ASSERT_TRUE(cache.launch(key));
        EXPECT_EQ(cache.replayCount(key), 3); });
}

TEST_F(PrefillGraphCacheGPUTest, NodeCount_ZeroForEmptyCapture)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);

    auto key = makeGPUKey(512);
    cache.markWarmedUp(key);

    gpu_ctx_->submitAndWait([&]
                            {
        void *stream = gpu_ctx_->defaultStream();
        ASSERT_TRUE(cache.captureAndInstantiate(
            key,
            gpu_ctx_,
            stream,
            []() { return true; }));
        // Empty capture has 0 nodes
        EXPECT_EQ(cache.nodeCount(key), 0u); });
}

#endif // HAVE_ROCM || HAVE_CUDA

/** @test Exact fixed-pipeline widths tile the immutable suffix and price every retained owner. */
TEST(Test__PrefillGraphCache, ExactFixedPipelineWidthScheduleReplay)
{
    constexpr auto exact = PrefillChunkWidthPolicy::ExactRetained;
    EXPECT_EQ(exactPrefillGraphWidths(1), (std::vector<int>{1}));
    EXPECT_EQ(exactPrefillGraphWidths(384),
        (std::vector<int>{1, 2, 4, 8, 16, 32, 64, 128, 256, 384}));
    EXPECT_EQ(exactPrefillGraphWidths(513),
        (std::vector<int>{1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 513}));
    EXPECT_EQ(exactPrefillGraphCacheEntries(384), 12u);
    EXPECT_EQ(exactPrefillGraphCacheEntries(513, 13), 13u);
    EXPECT_EQ(exactPrefillGraphCacheEntries(513, 20), 13u);
    EXPECT_THROW((void)exactPrefillGraphCacheEntries(513, 12), std::invalid_argument);
    EXPECT_THROW((void)exactPrefillGraphCacheEntries(0), std::invalid_argument);

    const auto replay = [&](int maximum, int first, const std::vector<int> &expected) {
        int logical_rows = 0;
        for (const int width : expected) logical_rows += width;
        const auto widths = exactPrefillGraphWidths(maximum);
        const auto policy = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(widths, first, logical_rows, exact);
        const auto schedule = planPrefillChunkSchedule(policy);
        ASSERT_TRUE(schedule) << schedule.error;
        ASSERT_EQ(schedule.chunks.size(), expected.size());
        int frontier = first;
        for (std::size_t index = 0; index < expected.size(); ++index)
        {
            const auto &chunk = schedule.chunks[index];
            EXPECT_EQ(chunk.chunk_index, index);
            EXPECT_EQ(chunk.token_offset, frontier);
            EXPECT_EQ(chunk.real_count, expected[index]);
            EXPECT_EQ(chunk.bucket_seq_len, expected[index]);
            EXPECT_TRUE(std::binary_search(widths.begin(), widths.end(), chunk.bucket_seq_len));
            frontier += chunk.real_count;
        }
        EXPECT_EQ(frontier, first + logical_rows);
    };
    for (int request = 0; request < 4; ++request)
    {
        SCOPED_TRACE(request);
        replay(384, 0, {384, 384});
        replay(384, 311, {384, 128, 1});
        replay(513, 0, {513, 512});
        replay(513, 73, {513, 256, 32, 1});
        replay(513, 311, {});
        replay(513, 0, {1});
    }

    const std::vector<std::vector<int>> malformed_widths{
        {1, 4, 8}, {1, 2, 2, 4, 8}, {0, 1, 2, 4, 8}, {2, 1, 4, 8}};
    for (const auto &widths : malformed_widths)
    {
        const auto malformed = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(widths, 9, 3, exact);
        EXPECT_FALSE(planPrefillChunkSchedule(malformed));
    }
    auto malformed = PrefillChunkSchedulerPolicy::forRetainedBucketFamily({1, 2, 4, 8}, 9, 3, exact);
    malformed.fixed_chunk_real_tokens = 8;
    EXPECT_FALSE(planPrefillChunkSchedule(malformed));
    const auto ordinary = planPrefillChunkSchedule(
        PrefillChunkSchedulerPolicy::forRetainedBucketFamily({2, 0, 1, 4, 8, 2}, 9, 3));
    ASSERT_TRUE(ordinary);
    ASSERT_EQ(ordinary.chunks.size(), 1u);
    EXPECT_EQ(ordinary.chunks.front().bucket_seq_len, 4);
}

/** @test Balanced-PP adaptive prefill chunking cuts pipeline bubble without extra weight passes or regressions. */
TEST(Test__PrefillGraphCache, BalancedPPAdaptiveChunkingPreservesChunkCountAndExcludesSkewedAndLong)
{
    const std::vector<int> buckets = {64, 128, 256, 384, 448, 512};

    // Truly balanced pipelines (C24/R24=1.00, 16/16/16=1.00, 22/26=0.85) at p595:
    // K=2 preserved with exact retained bucket 384 on chunk 0 (0 padding, exact GPU materializer parity)
    // and smallest retained bucket 256 on tail chunk 1 (384+211 -> buckets 384+256 = 640 physical rows).
    for (const std::vector<int> &stages : std::vector<std::vector<int>>{{24, 24}, {16, 16, 16}, {22, 26}})
    {
        const int adaptive = resolveBalancedPPPrefillChunkRealTokens(stages, buckets, 595);
        EXPECT_EQ(adaptive, 384);

        auto policy = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(buckets, 0, 595);
        policy.adaptive_max_chunk_real_tokens = adaptive;
        const auto schedule = planPrefillChunkSchedule(policy);
        ASSERT_TRUE(schedule) << schedule.error;
        ASSERT_EQ(schedule.chunks.size(), 2u);
        EXPECT_EQ(schedule.chunks[0].token_offset, 0);
        EXPECT_EQ(schedule.chunks[0].real_count, 384);
        EXPECT_EQ(schedule.chunks[0].bucket_seq_len, 384);
        EXPECT_EQ(schedule.chunks[1].token_offset, 384);
        EXPECT_EQ(schedule.chunks[1].real_count, 211);
        EXPECT_EQ(schedule.chunks[1].bucket_seq_len, 256);
    }

    // Longer 2-chunk prompt (N=800): picks exact retained bucket 448 + tail 352 in 384.
    {
        auto policy = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(buckets, 64, 800);
        policy.adaptive_max_chunk_real_tokens = resolveBalancedPPPrefillChunkRealTokens({24, 24}, buckets, 800);
        EXPECT_EQ(policy.adaptive_max_chunk_real_tokens, 448);
        const auto schedule = planPrefillChunkSchedule(policy);
        ASSERT_TRUE(schedule) << schedule.error;
        ASSERT_EQ(schedule.chunks.size(), 2u);
        EXPECT_EQ(schedule.chunks[0].token_offset, 64);
        EXPECT_EQ(schedule.chunks[0].real_count, 448);
        EXPECT_EQ(schedule.chunks[0].bucket_seq_len, 448);
        EXPECT_EQ(schedule.chunks[1].token_offset, 512);
        EXPECT_EQ(schedule.chunks[1].real_count, 352);
        EXPECT_EQ(schedule.chunks[1].bucket_seq_len, 384);
    }

    // Asymmetric C16/R32 (0.50 < 0.75, Q8_0), skewed C42/R6 (0.14 < 0.75), PP=1, single-chunk (<=512),
    // near-full (950), exact multiples (1024), long 64K, and ExactRetained stay untouched (0).
    EXPECT_EQ(resolveBalancedPPPrefillChunkRealTokens({16, 32}, buckets, 595), 0);
    EXPECT_EQ(resolveBalancedPPPrefillChunkRealTokens({42, 6}, buckets, 595), 0);
    EXPECT_EQ(resolveBalancedPPPrefillChunkRealTokens({48}, buckets, 595), 0);
    EXPECT_EQ(resolveBalancedPPPrefillChunkRealTokens({}, buckets, 595), 0);
    EXPECT_EQ(resolveBalancedPPPrefillChunkRealTokens({24, 24}, buckets, 512), 0);
    EXPECT_EQ(resolveBalancedPPPrefillChunkRealTokens({24, 24}, buckets, 950), 0);
    EXPECT_EQ(resolveBalancedPPPrefillChunkRealTokens({24, 24}, buckets, 1024), 0);
    EXPECT_EQ(resolveBalancedPPPrefillChunkRealTokens({24, 24}, buckets, 65449), 0);
    EXPECT_EQ(resolveBalancedPPPrefillChunkRealTokens(
        {24, 24}, exactPrefillGraphWidths(512), 595, PrefillChunkWidthPolicy::ExactRetained), 0);

    // Invalid policy combinations (including non-bucket adaptive ceilings) are rejected cleanly.
    {
        auto bad = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(buckets, 0, 595);
        bad.fixed_chunk_real_tokens = 256;
        bad.adaptive_max_chunk_real_tokens = 384;
        EXPECT_FALSE(planPrefillChunkSchedule(bad));
    }
    {
        auto bad = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(buckets, 0, 595);
        bad.adaptive_max_chunk_real_tokens = 320;
        EXPECT_FALSE(planPrefillChunkSchedule(bad));
    }
    {
        auto bad = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(buckets, 0, 595);
        bad.adaptive_max_chunk_real_tokens = -1;
        EXPECT_FALSE(planPrefillChunkSchedule(bad));
    }
    {
        auto bad = PrefillChunkSchedulerPolicy::forRetainedBucketFamily(buckets, 0, 595);
        bad.adaptive_max_chunk_real_tokens = 640;
        EXPECT_FALSE(planPrefillChunkSchedule(bad));
    }
}

/** @test Incomplete dependency ledger on finish() or throwing capture body resets phase cleanly so teardown invalidateAll() never aborts. */
TEST(Test__PrefillGraphCache, CaptureFinishIncompleteDependencyPlanResetsPhaseForTeardownInvalidation)
{
    PrefillGraphConfig config;
    PrefillGraphCache cache(config);
    PrefillMockGPUContext gpu_ctx;
    void *explicit_stream = gpu_ctx.createStream();

    const auto key = makeGPUKey(512);
    cache.markWarmedUp(key);

    int stage0_token = 0;
    int stage1_token = 0;
    GraphCaptureDependencyLedger ledger(
        key.device_id,
        explicit_stream,
        {
            GraphCaptureDependencyLedger::StagePlan{
                .stage_identity = &stage0_token,
                .stage_name = "stage_0",
                .recording_stream = explicit_stream,
            },
            GraphCaptureDependencyLedger::StagePlan{
                .stage_identity = &stage1_token,
                .stage_name = "stage_1",
                .recording_stream = explicit_stream,
            },
        },
        "incomplete_sibling_abort_replay");

    // Simulate a sibling rank aborting mid-capture: stage_0 records, stage_1 is
    // skipped before body returns false, so ScopedBackendGraphCapture::finish()
    // exits native capture and throws std::logic_error for the incomplete plan.
    EXPECT_THROW(
        (void)cache.captureAndInstantiate(
            key,
            &gpu_ctx,
            explicit_stream,
            [&]() {
                ledger.beginStage(&stage0_token);
                ledger.completeStage(&stage0_token);
                return false;
            },
            &ledger),
        std::logic_error);

    EXPECT_EQ(gpu_ctx.capture_probe_.begin_calls, 1);
    EXPECT_EQ(gpu_ctx.capture_probe_.end_calls, 1);
    EXPECT_EQ(gpu_ctx.capture_probe_.instantiate_calls, 0);
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);
    EXPECT_FALSE(cache.hasGraph(key));

    // Teardown invalidation must succeed cleanly instead of calling std::terminate().
    EXPECT_NO_THROW(cache.invalidateAll(PrefillGraphRejectReason::InvalidatedByPlacement));
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);

    // A throwing capture body must also leave the entry Cold and safe for teardown invalidation.
    cache.markWarmedUp(key);
    EXPECT_THROW(
        (void)cache.captureAndInstantiate(
            key,
            &gpu_ctx,
            explicit_stream,
            []() -> bool {
                throw std::runtime_error("injected capture body exception");
            }),
        std::runtime_error);
    EXPECT_EQ(gpu_ctx.capture_probe_.begin_calls, 2);
    EXPECT_EQ(gpu_ctx.capture_probe_.end_calls, 2);
    EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);
    EXPECT_NO_THROW(cache.invalidateAll(PrefillGraphRejectReason::InvalidatedByPlacement));
}
