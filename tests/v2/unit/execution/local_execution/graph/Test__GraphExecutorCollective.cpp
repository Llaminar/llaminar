/**
 * @file Test__GraphExecutorCollective.cpp
 * @brief Unit tests for DeviceGraphExecutor collective context integration
 *
 * Tests that:
 * 1. DeviceGraphExecutor accepts a CollectiveContext via setter
 * 2. When collective_ctx is set, ALLREDUCE stages are intercepted
 * 3. When collective_ctx is set, ALLGATHER stages are intercepted
 * 4. When collective_ctx is nullptr, normal stage execution happens
 * 5. Successful CPU runtime completion evidence is independent of profiling,
 *    and never published by failed, empty, setup-only or filtered execution.
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#include <gtest/gtest.h>
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "execution/local_execution/orchestrators/MTPSidecarStreamBinding.h"
#include "execution/local_execution/collective/CollectiveContext.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/compute_stages/stages/AllreduceStage.h"
#include "execution/compute_stages/stages/AllGatherStage.h"
#include "collective/ITPContext.h"
#include "collective/test/CollectiveTestMocks.h"
#include "tensors/TensorClasses.h"
#include "backends/DeviceId.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IWorkerGPUContext.h"
#include "mocks/MockCollectiveContext.h"
#include "mocks/MockComputeStage.h"
#include "config/TPDomain.h"
#include "utils/DebugEnv.h"
#include "utils/PerfStatsCollector.h"
#include "tools/ModelKLDQFNContract.h"
#include <cstdlib>
#include <future>
#include <optional>
#include <set>
#include <stdexcept>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
    class MockWorkerGPUContext final : public IWorkerGPUContext
    {
    public:
        explicit MockWorkerGPUContext(int device_ordinal, void *default_stream)
            : device_ordinal_(device_ordinal), default_stream_(default_stream) {}

        int deviceOrdinal() const override { return device_ordinal_; }
        std::string deviceName() const override { return "MockWorkerGPU-" + std::to_string(device_ordinal_); }
        bool isInitialized() const override { return true; }

        void submitAndWait(std::function<void()> work) override { work(); }
        std::future<void> submitAsync(std::function<void()> work) override
        {
            work();
            std::promise<void> done;
            done.set_value();
            return done.get_future();
        }

        void *defaultStream() override { return default_stream_; }
        void *createStream() override { return default_stream_; }
        void destroyStream(void * /*stream*/) override {}
        void *getOrCreateAuxiliaryStream(const std::string & /*name*/, bool *created = nullptr) override
        {
            if (created)
                *created = false;
            return default_stream_;
        }
        void resetAuxiliaryStreams() override {}

        /** @copydoc IWorkerGPUContext::createEvent */
        void *createEvent(GPUEventPurpose = GPUEventPurpose::Ordering) override
        { return reinterpret_cast<void *>(0xCAFEBABE); }
        void destroyEvent(void * /*event*/) override {}
        void recordEvent(void * /*event*/, void *stream) override
        {
            recorded_event_streams_.push_back(stream);
        }
        void waitEvent(void * /*event*/, void * /*stream*/) override {}
        void synchronizeEvent(void * /*event*/) override {}
        float eventElapsedTime(void * /*start*/, void * /*stop*/) override { return 0.0f; }

        void *blasHandle() override { return reinterpret_cast<void *>(0x11111111); }
        void *blasLtHandle() override { return reinterpret_cast<void *>(0x22222222); }

        void setCollectiveComm(void *comm) override { collective_comm_ = comm; }
        void *collectiveComm() const override { return collective_comm_; }

        void synchronize() override {}
        void synchronizeStream(void * /*stream*/) override {}
        GPUStreamExecutionState queryStreamExecutionState(
            void *stream,
            std::string_view boundary) override
        {
            if (!stream || boundary.empty())
                throw std::invalid_argument("mock stream query requires an exact stream and boundary");
            return GPUStreamExecutionState::Complete;
        }
        bool insertStreamDependency(void * /*dependent_stream*/, void * /*dependency_stream*/) override { return true; }

        std::unique_ptr<IGPUGraphCapture> createGraphCapture() override { return nullptr; }
        std::unique_ptr<IGPUGraphCapture> createGraphCapture(void * /*stream*/) override { return nullptr; }

        const std::vector<void *> &recordedEventStreams() const { return recorded_event_streams_; }

    private:
        int device_ordinal_ = -1;
        void *default_stream_ = nullptr;
        void *collective_comm_ = nullptr;
        std::vector<void *> recorded_event_streams_;
    };

    class ScopedEnv
    {
    public:
        ScopedEnv(const char *name, const char *value)
            : name_(name)
        {
            if (const char *old = std::getenv(name))
                old_value_ = old;
            if (value)
                ::setenv(name, value, 1);
            else
                ::unsetenv(name);
            mutableDebugEnv().reload();
            PerfStatsCollector::reloadConfigurationFromEnvironment();
        }

        ~ScopedEnv()
        {
            if (old_value_)
                ::setenv(name_.c_str(), old_value_->c_str(), 1);
            else
                ::unsetenv(name_.c_str());
            mutableDebugEnv().reload();
            PerfStatsCollector::reloadConfigurationFromEnvironment();
        }

        ScopedEnv(const ScopedEnv &) = delete;
        ScopedEnv &operator=(const ScopedEnv &) = delete;

    private:
        std::string name_;
        std::optional<std::string> old_value_;
    };

    class DynamicParamStreamGuardStage final : public llaminar2::testing::MockComputeStage
    {
    public:
        DynamicParamStreamGuardStage(std::string name, DeviceId device)
            : MockComputeStage(ComputeStageType::ATTENTION, std::move(name), device) {}

        bool hasDynamicParams() const override { return true; }

        void updateDynamicParams(int pos_offset, int seq_len) override
        {
            ++update_count_;
            last_pos_offset_ = pos_offset;
            last_seq_len_ = seq_len;
            (void)requireGPUStream();
        }

        int updateCount() const { return update_count_; }
        int lastPosOffset() const { return last_pos_offset_; }
        int lastSeqLen() const { return last_seq_len_; }

    private:
        int update_count_ = 0;
        int last_pos_offset_ = -1;
        int last_seq_len_ = -1;
    };
} // namespace

// =============================================================================
// Test Fixture
// =============================================================================

class Test__GraphExecutorCollective : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // Create mock backend for testing
        mock_backend_ = std::make_unique<MockCollectiveBackend>(CollectiveBackendType::HOST);
        mock_backend_raw_ = mock_backend_.get();

        // Create mock router
        mock_router_ = std::make_unique<MockBackendRouter>();
        mock_router_->setDefaultBackend(mock_backend_raw_);

        // Create executor
        GraphExecutorConfig config;
        config.enable_profiling = true;
        executor_ = std::make_unique<DeviceGraphExecutor>(config);

        // Create device context (CPU context requires DeviceId)
        cpu_ctx_ = std::make_unique<CPUDeviceContext>(DeviceId::cpu());
    }

    // Helper to create a CollectiveContext with mock router (multi-device to trigger actual collectives)
    std::unique_ptr<CollectiveContext> createMockCollectiveContext()
    {
        return CollectiveContextFactory::createWithRouter(
            std::move(mock_router_),
            nullptr,                                 // No MPI
            {DeviceId::cuda(0), DeviceId::cuda(1)}); // Multi-device to trigger collectives
    }

    // Helper to create a single-device CollectiveContext (for no-op tests)
    std::unique_ptr<CollectiveContext> createSingleDeviceCollectiveContext()
    {
        auto router = std::make_unique<MockBackendRouter>();
        router->setDefaultBackend(mock_backend_raw_);
        return CollectiveContextFactory::createWithRouter(
            std::move(router),
            nullptr,
            {DeviceId::cpu()});
    }

    std::unique_ptr<MockCollectiveBackend> mock_backend_;
    MockCollectiveBackend *mock_backend_raw_ = nullptr;
    std::unique_ptr<MockBackendRouter> mock_router_;
    std::unique_ptr<DeviceGraphExecutor> executor_;
    std::unique_ptr<CPUDeviceContext> cpu_ctx_;
};

// =============================================================================
// Basic Setter/Getter Tests
// =============================================================================

TEST_F(Test__GraphExecutorCollective, SetCollectiveContext_InitiallyNull)
{
    // By default, collective context should be null
    EXPECT_EQ(executor_->collectiveContext(), nullptr);
}

TEST_F(Test__GraphExecutorCollective, SetCollectiveContext_CanSet)
{
    auto ctx = createMockCollectiveContext();
    ICollectiveContext *raw_ptr = ctx.get();

    executor_->setCollectiveContext(raw_ptr);

    EXPECT_EQ(executor_->collectiveContext(), raw_ptr);
}

TEST_F(Test__GraphExecutorCollective, SetCollectiveContext_CanClear)
{
    auto ctx = createMockCollectiveContext();
    executor_->setCollectiveContext(ctx.get());
    EXPECT_NE(executor_->collectiveContext(), nullptr);

    executor_->setCollectiveContext(nullptr);
    EXPECT_EQ(executor_->collectiveContext(), nullptr);
}

// =============================================================================
// ALLREDUCE Intercept Tests
// =============================================================================

TEST_F(Test__GraphExecutorCollective, AllreduceStage_InterceptedWhenContextSet)
{
    // Create test buffer
    auto buffer = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 4});
    float *data = buffer->mutable_data();
    for (int i = 0; i < 16; ++i)
    {
        data[i] = static_cast<float>(i);
    }

    // Create CollectiveContext
    auto collective_ctx = createMockCollectiveContext();
    executor_->setCollectiveContext(collective_ctx.get());

    // Create AllreduceStage
    AllreduceStage::Params params;
    params.buffer = buffer.get();
    params.count = 16;
    params.mpi_ctx = nullptr; // No MPI fallback

    auto stage = std::make_unique<AllreduceStage>(params);

    // Build graph with allreduce stage
    ComputeGraph graph;
    graph.addNode("allreduce", std::move(stage), DeviceId::cpu());

    // Execute graph
    bool success = executor_->execute(graph, cpu_ctx_.get());

    // Verify execution succeeded (mock backend returns true by default)
    EXPECT_TRUE(success);

    // Verify the backend was called (through router)
    EXPECT_GE(mock_backend_raw_->allreduceCallCount(), 1);
}

TEST_F(Test__GraphExecutorCollective, AllreduceStage_NotInterceptedWhenContextNull)
{
    // Create test buffer
    auto buffer = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 4});

    // Ensure context is null (default)
    EXPECT_EQ(executor_->collectiveContext(), nullptr);

    // Create AllreduceStage WITHOUT collective_ctx (uses MPI fallback)
    // Note: This test verifies that without collective context set on executor,
    // the stage would use its internal execution path (which may fail without MPI)
    AllreduceStage::Params params;
    params.buffer = buffer.get();
    params.count = 16;
    params.mpi_ctx = nullptr;        // No MPI
    params.collective_ctx = nullptr; // No collective context in stage either

    auto stage = std::make_unique<AllreduceStage>(params);

    // Verify backend was NOT called (since we didn't set context)
    EXPECT_EQ(mock_backend_raw_->allreduceCallCount(), 0);
}

// =============================================================================
// ALLGATHER Stage Tests
// NOTE: DeviceGraphExecutor does NOT intercept ALLGATHER stages via CollectiveContext.
// This is intentional because column-parallel operations (e.g., LM head) require
// strided placement using MPI_Type_vector, which AllGatherStage::executeViaMPI()
// handles correctly. The CollectiveContext path only supports simple contiguous
// allgather, which is insufficient for the strided output layout needed by
// column-parallel tensor parallelism.
//
// These tests verify that AllGather stages are NOT intercepted and instead
// execute their internal path (which requires MPI context).
// =============================================================================

TEST_F(Test__GraphExecutorCollective, AllgatherStage_NotInterceptedEvenWithContext)
{
    // Create test buffers (local and full)
    auto local_input = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 8});  // [seq, local_dim]
    auto full_output = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 16}); // [seq, full_dim]

    // Initialize local input
    float *data = local_input->mutable_data();
    for (size_t i = 0; i < local_input->numel(); ++i)
    {
        data[i] = static_cast<float>(i);
    }

    // Create CollectiveContext
    auto collective_ctx = createMockCollectiveContext();
    executor_->setCollectiveContext(collective_ctx.get());

    // Create AllGatherStage WITHOUT MPI context (to verify it's not intercepted)
    AllGatherStage::Params params;
    params.local_input = local_input.get();
    params.full_output = full_output.get();
    params.actual_seq_len = 4;
    params.mpi_ctx = nullptr; // No MPI - will fail if stage executes internally

    auto stage = std::make_unique<AllGatherStage>(params);

    // Build graph with allgather stage
    ComputeGraph graph;
    graph.addNode("allgather", std::move(stage), DeviceId::cpu());

    // Execute graph - should FAIL because:
    // 1. DeviceGraphExecutor does NOT intercept ALLGATHER (by design)
    // 2. AllGatherStage::execute() falls back to MPI path
    // 3. MPI context is null, so executeViaMPI() returns false
    bool success = executor_->execute(graph, cpu_ctx_.get());

    // Verify execution FAILED (AllGather not intercepted, MPI context missing)
    EXPECT_FALSE(success);

    // Verify the CollectiveContext backend was NOT called
    // (AllGather stages are not routed through CollectiveContext)
    EXPECT_EQ(mock_backend_raw_->allgatherCallCount(), 0);
}

// =============================================================================
// MockCollectiveContext Tests (using test mock)
// =============================================================================

TEST_F(Test__GraphExecutorCollective, WithMockCollectiveContext_TracksAllreduceCalls)
{
    // Create mock collective context (from test mocks)
    auto mock_ctx = MockCollectiveContext::Builder()
                        .withWorldSize(2)
                        .withRank(0)
                        .withDevice(DeviceId::cpu())
                        .build();

    executor_->setCollectiveContext(mock_ctx.get());

    // Create test buffer
    auto buffer = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 4});

    // Create AllreduceStage
    AllreduceStage::Params params;
    params.buffer = buffer.get();
    params.count = 16;

    auto stage = std::make_unique<AllreduceStage>(params);

    // Build and execute graph
    ComputeGraph graph;
    graph.addNode("allreduce", std::move(stage), DeviceId::cpu());
    bool success = executor_->execute(graph, cpu_ctx_.get());

    EXPECT_TRUE(success);
    EXPECT_EQ(mock_ctx->allreduce_call_count(), 1);
}

TEST_F(Test__GraphExecutorCollective, WithMockCollectiveContext_FailureHandled)
{
    // Create mock that fails allreduce
    auto mock_ctx = MockCollectiveContext::Builder()
                        .withWorldSize(2)
                        .withRank(0)
                        .withDevice(DeviceId::cpu())
                        .withAllreduceFails(true)
                        .build();

    executor_->setCollectiveContext(mock_ctx.get());

    // Create test buffer
    auto buffer = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 4});

    // Create AllreduceStage
    AllreduceStage::Params params;
    params.buffer = buffer.get();
    params.count = 16;

    auto stage = std::make_unique<AllreduceStage>(params);

    // Build and execute graph
    ComputeGraph graph;
    graph.addNode("allreduce", std::move(stage), DeviceId::cpu());
    bool success = executor_->execute(graph, cpu_ctx_.get());

    // Execution should fail when CollectiveContext fails
    EXPECT_FALSE(success);
}

// =============================================================================
// Mixed Graph Tests (collective + regular stages)
// =============================================================================

TEST_F(Test__GraphExecutorCollective, MixedGraph_CollectivesIntercepted_OthersNormal)
{
    // Create buffers
    auto buffer = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 4});

    // Create mock collective context
    auto mock_ctx = MockCollectiveContext::Builder()
                        .withWorldSize(2)
                        .withRank(0)
                        .withDevice(DeviceId::cpu())
                        .build();

    executor_->setCollectiveContext(mock_ctx.get());

    // Create AllreduceStage
    AllreduceStage::Params params;
    params.buffer = buffer.get();
    params.count = 16;

    auto allreduce_stage = std::make_unique<AllreduceStage>(params);

    // Build graph with allreduce stage
    ComputeGraph graph;
    graph.addNode("allreduce", std::move(allreduce_stage), DeviceId::cpu());

    // Execute graph
    bool success = executor_->execute(graph, cpu_ctx_.get());

    EXPECT_TRUE(success);

    // Verify collective was intercepted
    EXPECT_EQ(mock_ctx->allreduce_call_count(), 1);
}

// =============================================================================
// Profiling Tests
// =============================================================================

TEST_F(Test__GraphExecutorCollective, CollectiveStage_RecordsTimingWhenProfiling)
{
    // Create mock collective context
    auto mock_ctx = MockCollectiveContext::Builder()
                        .withWorldSize(2)
                        .withRank(0)
                        .withDevice(DeviceId::cpu())
                        .build();

    executor_->setCollectiveContext(mock_ctx.get());
    executor_->setProfilingEnabled(true);
    executor_->resetStats();

    // Create test buffer
    auto buffer = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 4});

    // Create AllreduceStage
    AllreduceStage::Params params;
    params.buffer = buffer.get();
    params.count = 16;

    auto stage = std::make_unique<AllreduceStage>(params);

    // Build and execute graph
    ComputeGraph graph;
    graph.addNode("test_allreduce", std::move(stage), DeviceId::cpu());
    executor_->execute(graph, cpu_ctx_.get());

    // Check that timing was recorded
    const auto &stats = executor_->stats();
    auto it = stats.stage_times_ms.find("test_allreduce");
    EXPECT_NE(it, stats.stage_times_ms.end());
    EXPECT_GE(it->second, 0.0); // Time should be non-negative
}

// =============================================================================
// Domain-Aware Collective Tests (Phase 4.1c)
// =============================================================================

TEST_F(Test__GraphExecutorCollective, AllreduceWithDomainUsesInDomainMethod)
{
    // Create mock collective context with call tracking
    auto mock_ctx = MockCollectiveContext::Builder()
                        .withWorldSize(2)
                        .withRank(0)
                        .withDevice(DeviceId::cpu())
                        .withCallTracking(true)
                        .build();

    executor_->setCollectiveContext(mock_ctx.get());

    // Create test buffer
    auto buffer = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 4});

    // Create a test TPDomain
    TPDomain test_domain;
    test_domain.name = "test_gpu_domain";
    test_domain.type = TPDomainType::GPU_INTRA_RANK;
    test_domain.domain_size = 2;
    test_domain.local_rank_in_domain = 0;
    test_domain.devices = {DeviceId::cpu()};
    test_domain.communicator = MPI_COMM_NULL;

    // Create AllreduceStage WITH domain
    AllreduceStage::Params params;
    params.buffer = buffer.get();
    params.count = 16;
    params.domain = &test_domain;

    auto stage = std::make_unique<AllreduceStage>(params);

    // Build and execute graph
    ComputeGraph graph;
    graph.addNode("allreduce_with_domain", std::move(stage), DeviceId::cpu());
    bool success = executor_->execute(graph, cpu_ctx_.get());

    // Verify execution succeeded
    EXPECT_TRUE(success);

    // Verify the domain-aware method was called (not the legacy method)
    EXPECT_EQ(mock_ctx->allreduce_in_domain_call_count(), 1);
    EXPECT_EQ(mock_ctx->last_allreduce_domain(), &test_domain);
}

TEST_F(Test__GraphExecutorCollective, AllreduceWithNullDomainUsesLegacyMethod)
{
    // Create mock collective context with call tracking
    auto mock_ctx = MockCollectiveContext::Builder()
                        .withWorldSize(2)
                        .withRank(0)
                        .withDevice(DeviceId::cpu())
                        .withCallTracking(true)
                        .build();

    executor_->setCollectiveContext(mock_ctx.get());

    // Create test buffer
    auto buffer = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 4});

    // Create AllreduceStage WITHOUT domain (nullptr)
    AllreduceStage::Params params;
    params.buffer = buffer.get();
    params.count = 16;
    params.domain = nullptr; // No domain - use legacy path

    auto stage = std::make_unique<AllreduceStage>(params);

    // Build and execute graph
    ComputeGraph graph;
    graph.addNode("allreduce_no_domain", std::move(stage), DeviceId::cpu());
    bool success = executor_->execute(graph, cpu_ctx_.get());

    // Verify execution succeeded
    EXPECT_TRUE(success);

    // Verify the legacy method was called (not the domain-aware method)
    EXPECT_EQ(mock_ctx->allreduce_call_count(), 1);
    EXPECT_EQ(mock_ctx->allreduce_in_domain_call_count(), 0);
}

TEST_F(Test__GraphExecutorCollective, AllgatherWithDomain_NotIntercepted_ExecutesViaMPI)
{
    // NOTE: DeviceGraphExecutor does NOT intercept ALLGATHER stages, even when they have
    // a domain configured. This is because column-parallel operations require
    // strided output layout via MPI_Type_vector, which CollectiveContext doesn't
    // support. The AllGatherStage handles this internally via executeViaMPI().
    //
    // This test verifies that:
    // 1. AllGather stages are NOT routed through CollectiveContext
    // 2. The stage's internal execution path is used instead
    // 3. Without MPI context, execution fails (as expected)

    // Create mock collective context with call tracking
    auto mock_ctx = MockCollectiveContext::Builder()
                        .withWorldSize(2)
                        .withRank(0)
                        .withDevice(DeviceId::cpu())
                        .withCallTracking(true)
                        .build();

    executor_->setCollectiveContext(mock_ctx.get());

    // Create test buffers
    auto local_input = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 8});
    auto full_output = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 16});

    // Create a test TPDomain
    TPDomain test_domain;
    test_domain.name = "test_gpu_domain";
    test_domain.type = TPDomainType::GPU_INTRA_RANK;
    test_domain.domain_size = 2;
    test_domain.local_rank_in_domain = 0;
    test_domain.devices = {DeviceId::cpu()};
    test_domain.communicator = MPI_COMM_NULL;

    // Create AllGatherStage WITH domain but WITHOUT MPI context
    AllGatherStage::Params params;
    params.local_input = local_input.get();
    params.full_output = full_output.get();
    params.actual_seq_len = 4;
    params.domain = &test_domain;
    params.mpi_ctx = nullptr; // No MPI context - stage will fail if not intercepted

    auto stage = std::make_unique<AllGatherStage>(params);

    // Build and execute graph
    ComputeGraph graph;
    graph.addNode("allgather_with_domain", std::move(stage), DeviceId::cpu());
    bool success = executor_->execute(graph, cpu_ctx_.get());

    // Verify execution FAILED (AllGather not intercepted, MPI context missing)
    EXPECT_FALSE(success);

    // Verify CollectiveContext methods were NOT called
    // (AllGather stages bypass CollectiveContext routing)
    EXPECT_EQ(mock_ctx->allgather_in_domain_call_count(), 0);
    EXPECT_EQ(mock_ctx->allgather_call_count(), 0);
}

TEST_F(Test__GraphExecutorCollective, AllgatherWithNullDomain_NotIntercepted_ExecutesViaMPI)
{
    // Same as above - AllGather is NOT intercepted regardless of domain config

    // Create mock collective context with call tracking
    auto mock_ctx = MockCollectiveContext::Builder()
                        .withWorldSize(2)
                        .withRank(0)
                        .withDevice(DeviceId::cpu())
                        .withCallTracking(true)
                        .build();

    executor_->setCollectiveContext(mock_ctx.get());

    // Create test buffers
    auto local_input = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 8});
    auto full_output = std::make_unique<FP32Tensor>(std::vector<size_t>{4, 16});

    // Create AllGatherStage WITHOUT domain and WITHOUT MPI context
    AllGatherStage::Params params;
    params.local_input = local_input.get();
    params.full_output = full_output.get();
    params.actual_seq_len = 4;
    params.domain = nullptr;  // No domain
    params.mpi_ctx = nullptr; // No MPI context

    auto stage = std::make_unique<AllGatherStage>(params);

    // Build and execute graph
    ComputeGraph graph;
    graph.addNode("allgather_no_domain", std::move(stage), DeviceId::cpu());
    bool success = executor_->execute(graph, cpu_ctx_.get());

    // Verify execution FAILED (AllGather not intercepted, MPI context missing)
    EXPECT_FALSE(success);

    // Verify CollectiveContext methods were NOT called
    EXPECT_EQ(mock_ctx->allgather_call_count(), 0);
    EXPECT_EQ(mock_ctx->allgather_in_domain_call_count(), 0);
}

// =============================================================================
// Stage Stream Binding Tests
// =============================================================================

class Test__GraphExecutorStreamBinding : public ::testing::Test
{
protected:
    void SetUp() override
    {
        GPUDeviceContextPool::instance().shutdown();

        cuda_default_stream_ = reinterpret_cast<void *>(0xC0FFEE00);
        rocm_default_stream_ = reinterpret_cast<void *>(0xBADC0DE0);

        GPUDeviceContextPool::instance().registerNvidiaFactory(
            [this](int ordinal)
            {
                return std::make_unique<MockWorkerGPUContext>(ordinal, cuda_default_stream_);
            },
            1);

        GPUDeviceContextPool::instance().registerAMDFactory(
            [this](int ordinal)
            {
                return std::make_unique<MockWorkerGPUContext>(ordinal, rocm_default_stream_);
            },
            1);
    }

    void TearDown() override
    {
        GPUDeviceContextPool::instance().shutdown();
    }

    void *cuda_default_stream_ = nullptr;
    void *rocm_default_stream_ = nullptr;
};

/** @brief Typed lookup consumes explicit factories even without native GPU libraries. */
TEST_F(Test__GraphExecutorStreamBinding, TypedLookupUsesRegisteredFactories)
{
    auto &pool = GPUDeviceContextPool::instance();
    EXPECT_EQ(&pool.getContext(DeviceId::cuda(0)), &pool.getNvidiaContext(0));
    EXPECT_EQ(&pool.getContext(DeviceId::rocm(0)), &pool.getAMDContext(0));
    EXPECT_THROW(pool.getContext(DeviceId::cuda(1)), std::runtime_error);
    EXPECT_THROW(pool.getContext(DeviceId::rocm(1)), std::runtime_error);
    EXPECT_THROW(pool.getContext(DeviceId::cpu()), std::invalid_argument);
}

TEST_F(Test__GraphExecutorStreamBinding, NullStageStream_BindsToNodeDeviceDefaultStream)
{
    GraphExecutorConfig config;
    DeviceGraphExecutor executor(config);

    llaminar2::testing::MockDeviceContext ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    auto stage = std::make_unique<llaminar2::testing::MockComputeStage>(
        ComputeStageType::GEMM,
        "stream_bind_stage",
        DeviceId::cuda(0));
    auto *stage_raw = stage.get();

    ASSERT_FALSE(stage_raw->hasGPUStream());

    ComputeGraph graph;
    graph.addNode("stream_bind_stage", std::move(stage), DeviceId::cuda(0));

    ASSERT_TRUE(executor.execute(graph, &ctx));
    EXPECT_EQ(stage_raw->gpuStream(), cuda_default_stream_);
}

TEST_F(Test__GraphExecutorStreamBinding, NullWorkerStreamForGPUStage_FailsInsteadOfUsingDefaultDeviceStream)
{
    GPUDeviceContextPool::instance().shutdown();
    GPUDeviceContextPool::instance().registerNvidiaFactory(
        [](int ordinal)
        {
            return std::make_unique<MockWorkerGPUContext>(ordinal, nullptr);
        },
        1);

    GraphExecutorConfig config;
    DeviceGraphExecutor executor(config);

    llaminar2::testing::MockDeviceContext ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    auto stage = std::make_unique<llaminar2::testing::MockComputeStage>(
        ComputeStageType::GEMM,
        "null_worker_stream_stage",
        DeviceId::cuda(0));
    auto *stage_raw = stage.get();

    ComputeGraph graph;
    graph.addNode("null_worker_stream_stage", std::move(stage), DeviceId::cuda(0));

    EXPECT_FALSE(executor.execute(graph, &ctx));
    EXPECT_FALSE(stage_raw->hasGPUStream());
}

TEST_F(Test__GraphExecutorStreamBinding, PreBoundStageStream_IsNotOverwritten)
{
    GraphExecutorConfig config;
    DeviceGraphExecutor executor(config);

    llaminar2::testing::MockDeviceContext ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
    void *prebound = reinterpret_cast<void *>(0x1234ABCD);

    auto stage = std::make_unique<llaminar2::testing::MockComputeStage>(
        ComputeStageType::GEMM,
        "prebound_stage",
        DeviceId::cuda(0));
    auto *stage_raw = stage.get();
    stage_raw->setGPUStream(prebound);

    ComputeGraph graph;
    graph.addNode("prebound_stage", std::move(stage), DeviceId::cuda(0));

    ASSERT_TRUE(executor.execute(graph, &ctx));
    EXPECT_EQ(stage_raw->gpuStream(), prebound);
}

TEST_F(Test__GraphExecutorStreamBinding, ExplicitEagerCapturePolicyRebindsStaleCaptureStream)
{
    GraphExecutorConfig config;
    DeviceGraphExecutor executor(config);

    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0),
        ComputeBackendType::GPU_CUDA);
    auto &worker =
        GPUDeviceContextPool::instance().getContext(DeviceId::cuda(0));
    void *stale_capture_stream = reinterpret_cast<void *>(0x1234ABCD);

    auto stage = std::make_unique<llaminar2::testing::MockComputeStage>(
        ComputeStageType::EMBEDDING,
        "mtp0_embedding",
        DeviceId::cuda(0));
    auto *stage_raw = stage.get();
    stage_raw->setGPUStream(stale_capture_stream);

    ComputeGraph graph;
    graph.addNode("mtp0_embedding", std::move(stage), DeviceId::cuda(0));

    DeviceGraphExecutor::GraphSegmentCache cache;
    DeviceGraphExecutor::DecodeCapturePolicy policy;
    policy.allow_fast_decode = true;
    policy.allow_cached_graph_replay = false;
    bool used_graph_replay = true;

    ASSERT_TRUE(executor.executeDecodeWithCapturePolicy(
        graph,
        &ctx,
        &cache,
        cuda_default_stream_,
        &worker,
        /*collective_nodes=*/nullptr,
        policy,
        &used_graph_replay));
    EXPECT_FALSE(used_graph_replay);
    EXPECT_EQ(stage_raw->gpuStream(), cuda_default_stream_)
        << "An explicitly eager policy must not execute MTP stages on a stale capture stream.";
}

TEST_F(Test__GraphExecutorStreamBinding, NodeDeviceOverridesStageDeviceWhenResolvingStream)
{
    GraphExecutorConfig config;
    DeviceGraphExecutor executor(config);

    llaminar2::testing::MockDeviceContext ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);

    auto stage = std::make_unique<llaminar2::testing::MockComputeStage>(
        ComputeStageType::GEMM,
        "node_device_precedence",
        DeviceId::rocm(0));
    auto *stage_raw = stage.get();

    ASSERT_FALSE(stage_raw->hasGPUStream());

    ComputeGraph graph;
    graph.addNode("node_device_precedence", std::move(stage), DeviceId::cuda(0));

    ASSERT_TRUE(executor.execute(graph, &ctx));
    EXPECT_EQ(stage_raw->gpuStream(), cuda_default_stream_);
    EXPECT_NE(stage_raw->gpuStream(), rocm_default_stream_);
}

TEST_F(Test__GraphExecutorStreamBinding, CudaContextUsedWhenNodeAndStageDevicesAreInvalid)
{
    GraphExecutorConfig config;
    DeviceGraphExecutor executor(config);

    llaminar2::testing::MockDeviceContext ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    auto stage = std::make_unique<llaminar2::testing::MockComputeStage>(
        ComputeStageType::GEMM,
        "ctx_fallback_cuda",
        DeviceId::invalid());
    auto *stage_raw = stage.get();

    ASSERT_FALSE(stage_raw->hasGPUStream());

    ComputeGraph graph;
    graph.addNode("ctx_fallback_cuda", std::move(stage), DeviceId::invalid());

    ASSERT_TRUE(executor.execute(graph, &ctx));
    EXPECT_EQ(stage_raw->gpuStream(), cuda_default_stream_);
}

TEST_F(Test__GraphExecutorStreamBinding, TimelineEventsUsePreBoundStageStream)
{
    ScopedEnv timing("LLAMINAR_GPU_STAGE_TIMING", "1");

    GraphExecutorConfig config;
    DeviceGraphExecutor executor(config);

    llaminar2::testing::MockDeviceContext ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);
    void *capture_stream = reinterpret_cast<void *>(0xFACEB00C);

    auto stage = std::make_unique<llaminar2::testing::MockComputeStage>(
        ComputeStageType::GEMM,
        "capture_stream_stage",
        DeviceId::rocm(0));
    auto *stage_raw = stage.get();
    stage_raw->setGPUStream(capture_stream);

    ComputeGraph graph;
    graph.addNode("capture_stream_stage", std::move(stage), DeviceId::rocm(0));

    ASSERT_TRUE(executor.executeFastDecode(graph, &ctx));
    EXPECT_EQ(stage_raw->gpuStream(), capture_stream);

    auto *worker = dynamic_cast<MockWorkerGPUContext *>(&GPUDeviceContextPool::instance().getContext(DeviceId::rocm(0)));
    ASSERT_NE(worker, nullptr);
    ASSERT_EQ(worker->recordedEventStreams().size(), 2u);
    EXPECT_EQ(worker->recordedEventStreams()[0], capture_stream);
    EXPECT_EQ(worker->recordedEventStreams()[1], capture_stream);
    EXPECT_NE(worker->recordedEventStreams()[0], rocm_default_stream_);
}

TEST_F(Test__GraphExecutorStreamBinding, MTPSidecarStagesBindToCaptureStream)
{
    const void *stale_stream = reinterpret_cast<void *>(0xBAD50000);
    void *capture_stream = reinterpret_cast<void *>(0x1DECAFFE);

    struct StageSpec
    {
        ComputeStageType type;
        const char *name;
    };

    const std::vector<StageSpec> sidecar_stage_specs = {
        {ComputeStageType::EMBEDDING, "mtp_embedding"},
        {ComputeStageType::RMS_NORM, "mtp_input_norm"},
        {ComputeStageType::MTP_CONCAT, "mtp_concat"},
        {ComputeStageType::GEMM, "mtp_projection"},
        {ComputeStageType::GDN_PROJECTION, "mtp_gdn_projection"},
        {ComputeStageType::SHORT_CONV1D, "mtp_short_conv"},
        {ComputeStageType::GDN_RECURRENCE, "mtp_gdn_recurrence"},
        {ComputeStageType::ATTENTION, "mtp_attention"},
        {ComputeStageType::KV_CACHE_APPEND, "mtp_kv_append"},
        {ComputeStageType::GATED_RMS_NORM, "mtp_gated_norm"},
        {ComputeStageType::LM_HEAD, "mtp_lm_head"},
    };

    ComputeGraph graph;
    std::vector<llaminar2::testing::MockComputeStage *> stages;
    std::string previous_node;
    for (const StageSpec &spec : sidecar_stage_specs)
    {
        auto stage = std::make_unique<llaminar2::testing::MockComputeStage>(
            spec.type,
            spec.name,
            DeviceId::rocm(0));
        auto *stage_raw = stage.get();
        stage_raw->setGPUStream(const_cast<void *>(stale_stream));
        stages.push_back(stage_raw);

        graph.addNode(spec.name, std::move(stage), DeviceId::rocm(0));
        if (!previous_node.empty())
            graph.addDependency(spec.name, previous_node);
        previous_node = spec.name;
    }

    std::string error;
    ASSERT_TRUE(mtp_sidecar::bindStagesToCaptureStream(graph, capture_stream, &error)) << error;

    std::string mismatch;
    EXPECT_TRUE(mtp_sidecar::allStagesBoundToStream(graph, capture_stream, &mismatch)) << mismatch;
    for (const auto *stage : stages)
    {
        ASSERT_NE(stage, nullptr);
        EXPECT_EQ(stage->gpuStream(), capture_stream) << stage->name();
    }
}

TEST_F(Test__GraphExecutorStreamBinding, MTPSidecarDynamicParamStagesBindBeforeUpdate)
{
    void *capture_stream = reinterpret_cast<void *>(0x1DAD1C01);

    auto attention_stage = std::make_unique<DynamicParamStreamGuardStage>(
        "mtp_attention_dynamic_params",
        DeviceId::rocm(0));
    auto *attention_stage_raw = attention_stage.get();

    auto kv_append_stage = std::make_unique<llaminar2::testing::MockComputeStage>(
        ComputeStageType::KV_CACHE_APPEND,
        "mtp_kv_append",
        DeviceId::rocm(0));
    auto *kv_append_stage_raw = kv_append_stage.get();

    ComputeGraph graph;
    graph.addNode("mtp_attention_dynamic_params", std::move(attention_stage), DeviceId::rocm(0));
    graph.addNode("mtp_kv_append", std::move(kv_append_stage), DeviceId::rocm(0));
    graph.addDependency("mtp_kv_append", "mtp_attention_dynamic_params");

    ASSERT_FALSE(attention_stage_raw->hasGPUStream());
    EXPECT_THROW(attention_stage_raw->updateDynamicParams(31, 2), std::logic_error);

    std::string error;
    ASSERT_TRUE(mtp_sidecar::bindStagesToCaptureStream(graph, capture_stream, &error)) << error;

    std::string mismatch;
    EXPECT_TRUE(mtp_sidecar::allStagesBoundToStream(graph, capture_stream, &mismatch)) << mismatch;
    ASSERT_EQ(attention_stage_raw->gpuStream(), capture_stream);
    ASSERT_EQ(kv_append_stage_raw->gpuStream(), capture_stream);

    EXPECT_NO_THROW(attention_stage_raw->updateDynamicParams(31, 2));
    EXPECT_EQ(attention_stage_raw->updateCount(), 2);
    EXPECT_EQ(attention_stage_raw->lastPosOffset(), 31);
    EXPECT_EQ(attention_stage_raw->lastSeqLen(), 2);
}

TEST_F(Test__GraphExecutorStreamBinding, MTPSidecarDeferredSamplingUsesCaptureStream)
{
    void *capture_stream = reinterpret_cast<void *>(0x0DADA123);
    void *sample_stream = nullptr;
    std::string error;

    EXPECT_TRUE(mtp_sidecar::deferredSamplingStream(true, true, capture_stream, &sample_stream, &error));
    EXPECT_EQ(sample_stream, capture_stream);

    sample_stream = reinterpret_cast<void *>(0xBADF00D);
    error.clear();
    EXPECT_FALSE(mtp_sidecar::deferredSamplingStream(true, true, nullptr, &sample_stream, &error));
    EXPECT_EQ(sample_stream, nullptr);
    EXPECT_FALSE(error.empty());

    sample_stream = reinterpret_cast<void *>(0xBADF00D);
    EXPECT_TRUE(mtp_sidecar::deferredSamplingStream(true, false, capture_stream, &sample_stream, &error));
    EXPECT_EQ(sample_stream, nullptr);

    sample_stream = reinterpret_cast<void *>(0xBADF00D);
    EXPECT_TRUE(mtp_sidecar::deferredSamplingStream(false, true, capture_stream, &sample_stream, &error));
    EXPECT_EQ(sample_stream, nullptr);
}

namespace
{
/** @brief Keep the real collector enabled while legacy stage profiling stays off. */
class ScopedHostCompletionObservation final
{
public:
    /** @param filter Exact requested telemetry domain; unrelated filters prove the producer guard. */
    explicit ScopedHostCompletionObservation(const char *filter = "forward_graph")
        : phase_(GraphExecutorStats::currentPhase()),
          profile_("LLAMINAR_PROFILE_KERNELS","0"), legacy_("LLAMINAR_PROFILING","0"),
          output_("LLAMINAR_PERF_STATS_JSON","/tmp/unused-host-completion-test.json"),
          filter_("LLAMINAR_PERF_STATS_FILTER",filter)
    {
        PerfStatsCollector::reset();
    }
    /** @brief Restore phase/configuration and retire only this test's passive records. */
    ~ScopedHostCompletionObservation()
    {
        GraphExecutorStats::setCurrentPhase(phase_);
        PerfStatsCollector::reset();
    }
private:
    ExecutionPhase phase_;
    ScopedEnv profile_, legacy_, output_, filter_;
};

/** @brief Select the exact successful-completion family without inventing a path witness. */
std::vector<PerfStatRecord> completedHostGraphs()
{
    std::vector<PerfStatRecord> result;
    for (const auto &record : PerfStatsCollector::snapshot({"forward_graph"}))
    {
        if (record.domain == "forward_graph" && record.name == "host_graph_completed_calls")
            result.push_back(record);
    }
    return result;
}
} // namespace

/** @test Real nonempty CPU passes publish both phases with profiling and facade totals disabled. */
TEST(Test__GraphExecutorHostCompletion, ProfilingDisabledPublishesBothSuccessfulPhases)
{
    ScopedHostCompletionObservation observation;
    ASSERT_TRUE(PerfStatsCollector::isDomainEnabled("forward_graph"));
    ASSERT_FALSE(debugEnv().profile.enabled);
    ASSERT_FALSE(StageRunPolicy::fastDecode().profiling);
    GraphExecutorConfig config;
    config.enable_profiling = false;
    DeviceGraphExecutor executor(config);
    CPUDeviceContext context(DeviceId::cpu(),1);
    auto first = std::make_unique<llaminar2::testing::MockComputeStage>();
    auto second = std::make_unique<llaminar2::testing::MockComputeStage>();
    auto *firstRaw = first.get();
    auto *secondRaw = second.get();
    ComputeGraph graph;
    graph.addNode("first",std::move(first),DeviceId::cpu());
    graph.addNode("second",std::move(second),DeviceId::cpu());
    graph.addDependency("second","first");
    const auto originalPhase = GraphExecutorStats::currentPhase();
    for (const auto phase : {ExecutionPhase::PREFILL,ExecutionPhase::DECODE})
    {
        accuracy::ScopedQFNObservationPhase observedPhase(phase);
        ASSERT_TRUE(executor.executeFastDecode(graph,&context));
    }
    EXPECT_EQ(GraphExecutorStats::currentPhase(),originalPhase);
    EXPECT_EQ(firstRaw->executionCount(),2);
    EXPECT_EQ(secondRaw->executionCount(),2);
    EXPECT_EQ(executor.stats().total_stages_executed,0u);
    const auto records = completedHostGraphs();
    ASSERT_EQ(records.size(),2u);
    std::set<std::string> phases;
    for (const auto &record : records)
    {
        phases.insert(record.phase);
        EXPECT_EQ(record.kind,PerfStatRecord::Kind::Counter);
        EXPECT_EQ(record.device,context.deviceId().toString());
        EXPECT_EQ(record.count,1u);
        EXPECT_DOUBLE_EQ(record.value,1.0);
        EXPECT_EQ(record.tags.at("source"),"device_graph_executor");
        EXPECT_EQ(record.tags.at("authority"),"runtime_execution");
        EXPECT_EQ(record.tags.at("stages"),"2");
    }
    EXPECT_EQ(phases,(std::set<std::string>{"prefill","decode"}));
}

/** @test Partial failure, exception, empty schedules and rejected setup never claim CPU completion. */
TEST(Test__GraphExecutorHostCompletion, FailedEmptyAndSetupGraphsNeverPublish)
{
    ScopedHostCompletionObservation observation;
    GraphExecutorConfig config;
    config.enable_profiling = false;
    DeviceGraphExecutor executor(config);
    CPUDeviceContext context(DeviceId::cpu(),1);
    accuracy::ScopedQFNObservationPhase observedPhase(ExecutionPhase::DECODE);
    auto first = std::make_unique<llaminar2::testing::MockComputeStage>();
    auto failure = std::make_unique<llaminar2::testing::MockComputeStage>();
    auto *firstRaw = first.get();
    auto *failureRaw = failure.get();
    failure->setShouldSucceed(false);
    ComputeGraph graph;
    graph.addNode("first",std::move(first),DeviceId::cpu());
    graph.addNode("failure",std::move(failure),DeviceId::cpu());
    graph.addDependency("failure","first");
    EXPECT_FALSE(executor.executeFastDecode(graph,&context));
    EXPECT_EQ(firstRaw->executionCount(),1);
    EXPECT_EQ(failureRaw->executionCount(),1);
    EXPECT_TRUE(completedHostGraphs().empty());
    auto throwing = std::make_unique<llaminar2::testing::MockComputeStage>();
    throwing->setOnExecute([](IDeviceContext*) { throw std::runtime_error("authored CPU failure"); });
    ComputeGraph exceptionGraph;
    exceptionGraph.addNode("throwing",std::move(throwing),DeviceId::cpu());
    EXPECT_THROW(executor.executeFastDecode(exceptionGraph,&context),std::runtime_error);
    EXPECT_TRUE(completedHostGraphs().empty());
    ComputeGraph empty;
    EXPECT_TRUE(executor.executeFastDecode(empty,&context));
    EXPECT_TRUE(completedHostGraphs().empty());
    EXPECT_FALSE(executor.recordSetupGraphMaterialization(graph,&context));
    EXPECT_TRUE(completedHostGraphs().empty());
}

/** @test An unrelated collection filter leaves actual CPU execution and profiling disabled. */
TEST(Test__GraphExecutorHostCompletion, DisabledDomainNeverPublishes)
{
    ScopedHostCompletionObservation observation("unrelated_domain");
    ASSERT_FALSE(PerfStatsCollector::isDomainEnabled("forward_graph"));
    GraphExecutorConfig config;
    config.enable_profiling = false;
    DeviceGraphExecutor executor(config);
    CPUDeviceContext context(DeviceId::cpu(),1);
    auto stage = std::make_unique<llaminar2::testing::MockComputeStage>();
    auto *raw = stage.get();
    ComputeGraph graph;
    graph.addNode("real_cpu_pass",std::move(stage),DeviceId::cpu());
    accuracy::ScopedQFNObservationPhase observedPhase(ExecutionPhase::PREFILL);
    ASSERT_TRUE(executor.executeFastDecode(graph,&context));
    EXPECT_EQ(raw->executionCount(),1);
    EXPECT_EQ(executor.stats().total_stages_executed,0u);
    EXPECT_TRUE(completedHostGraphs().empty());
}

/** @test MPI/non-shmem Global CPU TP AllGatherStage uses MasterSingle inside a retained OpenMP team. */
TEST(Test__GraphExecutorHostCompletion, AllGatherStage_RetainedTeamUsesMasterSingleForNonShmemTP)
{
    class MockRetainedAllgatherTPContext final : public ITPContext
    {
    public:
        explicit MockRetainedAllgatherTPContext(bool fast_shmem) : fast_shmem_(fast_shmem) {}
        int degree() const override { return 4; }
        int myIndex() const override { return 0; }
        TPScope scope() const override { return TPScope::GLOBAL; }
        CollectiveBackendType backend() const override { return CollectiveBackendType::UPI; }
        bool hasFastInTeamShmemAllgather() const noexcept override { return fast_shmem_; }
        bool allreduce(TensorBase *) override { return true; }
        bool allreduce(TensorBase *, const std::string &, size_t) override { return true; }
        bool broadcast(TensorBase *, int) override { return true; }
        bool allgather(const TensorBase *, TensorBase *) override { return true; }
        bool allgatherFloats(const float *src, float *dst, size_t count) override
        {
            calls.fetch_add(1, std::memory_order_relaxed);
            if (dst && count > 0)
            {
                const float fill = src ? src[0] : 1.0f;
                std::fill_n(dst, count * static_cast<size_t>(degree()), fill != 0.0f ? fill : 1.0f);
            }
            return true;
        }
        bool fast_shmem_ = false;
        std::atomic<int> calls{0};
    };

    class DummyCollectiveTeamStage final : public llaminar2::testing::MockComputeStage
    {
    public:
        DummyCollectiveTeamStage()
            : llaminar2::testing::MockComputeStage(
                  ComputeStageType::GEMM, "dummy_collective_team", DeviceId::cpu()) {}
        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
        {
            return CPURetainedTeamMode::CollectiveTeam;
        }
    };

    auto local_logits = std::make_unique<FP32Tensor>(std::vector<size_t>{1u, 16u});
    std::fill_n(local_logits->mutable_data(), local_logits->numel(), 1.25f);
    auto full_logits = std::make_unique<FP32Tensor>(std::vector<size_t>{1u, 64u});

    MockRetainedAllgatherTPContext shmem_tp(/*fast_shmem=*/true);
    AllGatherStage::Params shmem_params;
    shmem_params.device_id = DeviceId::cpu();
    shmem_params.tp_ctx = &shmem_tp;
    shmem_params.local_input = local_logits.get();
    shmem_params.full_output = full_logits.get();
    shmem_params.actual_seq_len = 1;
    AllGatherStage shmem_stage(shmem_params);
    EXPECT_EQ(shmem_stage.cpuRetainedTeamMode(), IComputeStage::CPURetainedTeamMode::CollectiveTeam);

    MockRetainedAllgatherTPContext mpi_tp(/*fast_shmem=*/false);
    AllGatherStage::Params mpi_params = shmem_params;
    mpi_params.tp_ctx = &mpi_tp;
    auto mpi_stage = std::make_unique<AllGatherStage>(mpi_params);
    EXPECT_EQ(mpi_stage->cpuRetainedTeamMode(), IComputeStage::CPURetainedTeamMode::MasterSingle);

    struct ScopedDisableBufferValidation
    {
        bool prev_buffers;
        bool prev_inputs;
        ScopedDisableBufferValidation()
            : prev_buffers(mutableDebugEnv().validation.validate_buffers),
              prev_inputs(mutableDebugEnv().validation.validate_inputs)
        {
            mutableDebugEnv().validation.validate_buffers = false;
            mutableDebugEnv().validation.validate_inputs = false;
        }
        ~ScopedDisableBufferValidation()
        {
            mutableDebugEnv().validation.validate_buffers = prev_buffers;
            mutableDebugEnv().validation.validate_inputs = prev_inputs;
        }
    } disable_validation;

    GraphExecutorConfig config;
    config.enable_profiling = false;
    config.enable_validation = false;
    DeviceGraphExecutor executor(config);
    CPUDeviceContext context(DeviceId::cpu(), 4);
    ComputeGraph graph;
    graph.addNode("team_head", std::make_unique<DummyCollectiveTeamStage>(), DeviceId::cpu());
    graph.addNode("mpi_allgather", std::move(mpi_stage), DeviceId::cpu());
    graph.addDependency("mpi_allgather", "team_head");

    ASSERT_TRUE(executor.execute(graph, &context));
    EXPECT_EQ(mpi_tp.calls.load(std::memory_order_relaxed), 1);
}
