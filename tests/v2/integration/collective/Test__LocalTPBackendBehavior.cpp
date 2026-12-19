/**
 * @file Test__LocalTPBackendBehavior.cpp
 * @brief Integration tests for LocalTPContext backend behavior
 * @author David Sanftenberg
 * @date January 2026
 *
 * These tests were migrated from unit tests because they require actual GPU hardware
 * to properly test backend auto-detection, barrier synchronization, and BAR management.
 *
 * Test groups:
 * 1. Backend auto-detection - Verify AUTO backend selects correct backend type
 * 2. Cross-vendor HETEROGENEOUS backend selection
 *
 * Hardware requirements vary per test group:
 * - ROCm backend tests require 2+ ROCm GPUs
 * - HETEROGENEOUS tests require multiple CUDA and/or ROCm GPUs
 */

#include <gtest/gtest.h>
#include <thread>
#include <atomic>
#include <chrono>
#include <vector>
#include <condition_variable>
#include <mutex>

#include "collective/LocalTPContext.h"
#include "collective/ICollectiveBackend.h"
#include "backends/GlobalDeviceAddress.h"
#include "backends/BackendManager.h"
#include "backends/ComputeBackend.h"
#include "tensors/TensorClasses.h"
#include "backends/DeviceId.h"
#include "utils/DebugEnv.h"
#include "../../utils/TestTensorFactory.h"

#ifdef HAVE_CUDA
#include <cuda_runtime.h>
#include <iostream>
#endif

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
    /**
     * @brief RAII helper for temporarily overriding an environment variable in a test.
     *
     * Why this helper exists:
     * - Tests should not leak process-wide env changes into later tests.
     * - `DebugEnv` caches values, so we also reload config on entry/exit.
     */
    class ScopedEnvVar
    {
    public:
        /**
         * @brief Set @p name to @p value for this scope, preserving prior state.
         */
        ScopedEnvVar(const char *name, const char *value)
            : name_(name)
        {
            const char *prev = std::getenv(name_);
            if (prev)
            {
                had_previous_ = true;
                previous_value_ = prev;
            }

            setenv(name_, value, 1);
            mutableDebugEnv().reload();
        }

        /**
         * @brief Restore original env state and reload DebugEnv cache.
         */
        ~ScopedEnvVar()
        {
            if (had_previous_)
            {
                setenv(name_, previous_value_.c_str(), 1);
            }
            else
            {
                unsetenv(name_);
            }
            mutableDebugEnv().reload();
        }

        ScopedEnvVar(const ScopedEnvVar &) = delete;
        ScopedEnvVar &operator=(const ScopedEnvVar &) = delete;

    private:
        const char *name_;
        bool had_previous_ = false;
        std::string previous_value_;
    };
} // namespace

// =============================================================================
// Test Fixture
// =============================================================================

class Test__LocalTPBackendBehavior : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // Get device counts from DeviceManager
#ifdef HAVE_CUDA
        auto *cuda_backend = getCUDABackend();
        cuda_count_ = (cuda_backend != nullptr) ? cuda_backend->deviceCount() : 0;
#else
        cuda_count_ = 0;
#endif

#ifdef HAVE_ROCM
        auto *rocm_backend = getROCmBackend();
        rocm_count_ = (rocm_backend != nullptr) ? rocm_backend->deviceCount() : 0;
#else
        rocm_count_ = 0;
#endif

        std::cout << "Test__LocalTPBackendBehavior: Found " << cuda_count_
                  << " CUDA GPU(s), " << rocm_count_ << " ROCm GPU(s)" << std::endl;
    }

    void TearDown() override
    {
        // Synchronize all GPUs
#ifdef HAVE_CUDA
        auto *cuda_backend = getCUDABackend();
        if (cuda_backend != nullptr)
        {
            for (int i = 0; i < cuda_count_; ++i)
            {
                cuda_backend->synchronize(i);
            }
        }
#endif

#ifdef HAVE_ROCM
        auto *rocm_backend = getROCmBackend();
        if (rocm_backend != nullptr)
        {
            for (int i = 0; i < rocm_count_; ++i)
            {
                rocm_backend->synchronize(i);
            }
        }
#endif
    }

    // Skip macros - GTEST_SKIP must be used directly in test to properly return
#define SKIP_IF_LESS_THAN_2_ROCM()                                          \
    do                                                                      \
    {                                                                       \
        if (rocm_count_ < 2)                                                \
        {                                                                   \
            GTEST_SKIP() << "Requires 2+ ROCm GPUs, found " << rocm_count_; \
        }                                                                   \
    } while (0)

#define SKIP_IF_NO_HETEROGENEOUS()                               \
    do                                                           \
    {                                                            \
        if (cuda_count_ == 0 || rocm_count_ == 0)                \
        {                                                        \
            GTEST_SKIP() << "Requires 1+ CUDA and 1+ ROCm GPUs"; \
        }                                                        \
    } while (0)

#define SKIP_IF_NO_HETEROGENEOUS_4WAY()                          \
    do                                                           \
    {                                                            \
        if (cuda_count_ < 2 || rocm_count_ < 2)                  \
        {                                                        \
            GTEST_SKIP() << "Requires 2+ CUDA and 2+ ROCm GPUs"; \
        }                                                        \
    } while (0)

    int cuda_count_ = 0;
    int rocm_count_ = 0;
};

// =============================================================================
// Backend Auto-Detection Tests
// =============================================================================
// These tests verify that AUTO backend selection correctly chooses the
// appropriate backend based on device configuration.

/**
 * @test AUTO backend with all CUDA devices selects NCCL
 */
TEST_F(Test__LocalTPBackendBehavior, AutoBackend_AllCuda_SelectsNCCL)
{
    if (cuda_count_ < 2)
    {
        GTEST_SKIP() << "Requires 2+ CUDA GPUs, found " << cuda_count_;
    }

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::cuda(1)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::AUTO);
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(ctx->backend(), CollectiveBackendType::NCCL)
        << "AUTO backend should select NCCL for all-CUDA configuration";
}

/**
 * @test AUTO backend with all ROCm devices selects RCCL
 */
TEST_F(Test__LocalTPBackendBehavior, AutoBackend_AllRocm_SelectsRCCL)
{
    SKIP_IF_LESS_THAN_2_ROCM();

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::rocm(0),
        GlobalDeviceAddress::rocm(1)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::AUTO);
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(ctx->backend(), CollectiveBackendType::RCCL)
        << "AUTO backend should select RCCL for all-ROCm configuration";
}

/**
 * @test LocalTP multi-GPU allreduce fails fast when requested count exceeds tensor size
 *
 * This is a Phase 2 correctness guardrail test. A bad element count can otherwise
 * produce backend-side undefined behavior. We assert that LocalTP validation catches
 * this before entering NCCL collective launch.
 */
TEST_F(Test__LocalTPBackendBehavior, NCCLAllreduce_CountExceedsTensorNumel_FailsFast)
{
    if (cuda_count_ < 2)
    {
        GTEST_SKIP() << "Requires 2+ CUDA GPUs, found " << cuda_count_;
    }

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::cuda(1)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::NCCL);
    ASSERT_NE(ctx, nullptr);

    auto tensor0 = TestTensorFactory::createFP32({4, 4});
    auto tensor1 = TestTensorFactory::createFP32({4, 4});

    ASSERT_TRUE(tensor0->ensureOnDevice(DeviceId::cuda(0)));
    ASSERT_TRUE(tensor1->ensureOnDevice(DeviceId::cuda(1)));

    const size_t invalid_count = tensor0->numel() + 8;

    std::atomic<bool> result0{true};
    std::atomic<bool> result1{true};

    std::thread t0([&]()
                   { result0.store(ctx->allreduce(tensor0.get(), "invalid_count_test", invalid_count)); });
    std::thread t1([&]()
                   { result1.store(ctx->allreduce(tensor1.get(), "invalid_count_test", invalid_count)); });

    t0.join();
    t1.join();

    EXPECT_FALSE(result0.load());
    EXPECT_FALSE(result1.load());
}

/**
 * @test LocalTP multi-GPU allreduce fails fast when participant dtypes differ
 *
 * This verifies the Phase 2 dtype-consistency invariant. NCCL allreduce assumes
 * all participants use the same element type; mixed dtypes should be rejected
 * by LocalTP validation before backend launch.
 */
TEST_F(Test__LocalTPBackendBehavior, NCCLAllreduce_DTypeMismatchAcrossParticipants_FailsFast)
{
    if (cuda_count_ < 2)
    {
        GTEST_SKIP() << "Requires 2+ CUDA GPUs, found " << cuda_count_;
    }

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::cuda(1)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::NCCL);
    ASSERT_NE(ctx, nullptr);

    // Intentionally use different tensor dtypes across participants.
    auto tensor_fp32 = TestTensorFactory::createFP32({4, 4});
    auto tensor_int32 = std::make_unique<INT32Tensor>(std::vector<size_t>{4, 4});

    ASSERT_TRUE(tensor_fp32->ensureOnDevice(DeviceId::cuda(0)));
    ASSERT_TRUE(tensor_int32->ensureOnDevice(DeviceId::cuda(1)));

    const size_t count = tensor_fp32->numel();

    std::atomic<bool> result0{true};
    std::atomic<bool> result1{true};

    std::thread t0([&]()
                   { result0.store(ctx->allreduce(tensor_fp32.get(), "dtype_mismatch_test", count)); });
    std::thread t1([&]()
                   { result1.store(ctx->allreduce(tensor_int32.get(), "dtype_mismatch_test", count)); });

    t0.join();
    t1.join();

    EXPECT_FALSE(result0.load());
    EXPECT_FALSE(result1.load());
}

#ifdef HAVE_CUDA
/**
 * @test LocalTP CUDA on-stream allreduce uses a grouped explicit-stream launch.
 *
 * Regression for the Qwen3.6 expert overlay parity hang where both workers
 * reached embedding_allreduce, then independent per-device ncclAllReduce calls
 * stalled. The eager LocalTP path should enqueue one grouped NCCL collective
 * over the two producer streams and return without a host fallback.
 */
TEST_F(Test__LocalTPBackendBehavior, NCCLAllreduce_OnStreamGroupedLaunch_Completes)
{
    if (cuda_count_ < 2)
    {
        GTEST_SKIP() << "Requires 2+ CUDA GPUs, found " << cuda_count_;
    }

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::cuda(1)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::NCCL);
    ASSERT_NE(ctx, nullptr);

    constexpr size_t count = 1024;
    auto tensor0 = TestTensorFactory::createFP32({count});
    auto tensor1 = TestTensorFactory::createFP32({count});
    TestTensorFactory::fillValue(tensor0.get(), 1.0f);
    TestTensorFactory::fillValue(tensor1.get(), 2.0f);

    ASSERT_TRUE(tensor0->ensureOnDevice(DeviceId::cuda(0)));
    ASSERT_TRUE(tensor1->ensureOnDevice(DeviceId::cuda(1)));

    cudaStream_t stream0 = nullptr;
    cudaStream_t stream1 = nullptr;
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream0, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking), cudaSuccess);

    std::atomic<bool> result0{false};
    std::atomic<bool> result1{false};

    std::thread t0([&]()
                   {
                       ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
                       result0.store(ctx->allreduceOnStream(
                                         tensor0.get(),
                                         "on_stream_grouped_regression",
                                         count,
                                         stream0,
                                         "fp32"),
                                     std::memory_order_release);
                   });
    std::thread t1([&]()
                   {
                       ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
                       result1.store(ctx->allreduceOnStream(
                                         tensor1.get(),
                                         "on_stream_grouped_regression",
                                         count,
                                         stream1,
                                         "fp32"),
                                     std::memory_order_release);
                   });

    t0.join();
    t1.join();

    EXPECT_TRUE(result0.load(std::memory_order_acquire));
    EXPECT_TRUE(result1.load(std::memory_order_acquire));

    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream0), cudaSuccess);
    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream1), cudaSuccess);

    const float *data0 = tensor0->data();
    const float *data1 = tensor1->data();
    ASSERT_NE(data0, nullptr);
    ASSERT_NE(data1, nullptr);
    for (size_t i = 0; i < count; ++i)
    {
        EXPECT_FLOAT_EQ(data0[i], 3.0f) << "CUDA:0 mismatch at index " << i;
        EXPECT_FLOAT_EQ(data1[i], 3.0f) << "CUDA:1 mismatch at index " << i;
    }

    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    if (stream0)
        EXPECT_EQ(cudaStreamDestroy(stream0), cudaSuccess);
    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    if (stream1)
        EXPECT_EQ(cudaStreamDestroy(stream1), cudaSuccess);
}
#endif

#ifdef HAVE_ROCM
/**
 * @test LocalTP RCCL allreduce uses a grouped launch on explicit producer streams
 *
 * Mirrors the CUDA regression above for ROCm. The Qwen3.6 expert overlay
 * parity path first hit this with the tiny embedding projection allreduce
 * (18,432 FP32 elements), so keep that count as the canary.
 */
TEST_F(Test__LocalTPBackendBehavior, RCCLAllreduce_OnStreamGroupedLaunch_Completes)
{
    SKIP_IF_LESS_THAN_2_ROCM();

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::rocm(0),
        GlobalDeviceAddress::rocm(1)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::RCCL);
    ASSERT_NE(ctx, nullptr);

    constexpr size_t count = 18432;
    auto tensor0 = TestTensorFactory::createFP32({count});
    auto tensor1 = TestTensorFactory::createFP32({count});
    TestTensorFactory::fillValue(tensor0.get(), 1.0f);
    TestTensorFactory::fillValue(tensor1.get(), 2.0f);

    ASSERT_TRUE(tensor0->ensureOnDevice(DeviceId::rocm(0)));
    ASSERT_TRUE(tensor1->ensureOnDevice(DeviceId::rocm(1)));

    auto *rocm_backend = getROCmBackend();
    ASSERT_NE(rocm_backend, nullptr);
    void *stream0 = rocm_backend->createStream(0);
    void *stream1 = rocm_backend->createStream(1);
    ASSERT_NE(stream0, nullptr);
    ASSERT_NE(stream1, nullptr);

    std::atomic<bool> result0{false};
    std::atomic<bool> result1{false};

    std::thread t0([&]()
                   {
                       result0.store(ctx->allreduceOnStream(
                                         tensor0.get(),
                                         "on_stream_grouped_regression_rccl",
                                         count,
                                         stream0,
                                         "fp32"),
                                     std::memory_order_release);
                   });
    std::thread t1([&]()
                   {
                       result1.store(ctx->allreduceOnStream(
                                         tensor1.get(),
                                         "on_stream_grouped_regression_rccl",
                                         count,
                                         stream1,
                                         "fp32"),
                                     std::memory_order_release);
                   });

    t0.join();
    t1.join();

    EXPECT_TRUE(result0.load(std::memory_order_acquire));
    EXPECT_TRUE(result1.load(std::memory_order_acquire));

    ASSERT_TRUE(rocm_backend->synchronizeStream(stream0, 0));
    ASSERT_TRUE(rocm_backend->synchronizeStream(stream1, 1));

    const float *data0 = tensor0->data();
    const float *data1 = tensor1->data();
    ASSERT_NE(data0, nullptr);
    ASSERT_NE(data1, nullptr);
    for (size_t i = 0; i < count; ++i)
    {
        EXPECT_FLOAT_EQ(data0[i], 3.0f) << "ROCm:0 mismatch at index " << i;
        EXPECT_FLOAT_EQ(data1[i], 3.0f) << "ROCm:1 mismatch at index " << i;
    }

    if (stream0)
        rocm_backend->destroyStream(stream0, 0);
    if (stream1)
        rocm_backend->destroyStream(stream1, 1);
}

/**
 * @test LocalTP RCCL FP16 transport wraps grouped explicit-stream allreduce safely
 *
 * This covers the production Qwen3.6 expert overlay parity policy: FP32
 * activations with schema-driven FP16 TP transport over RCCL.
 */
TEST_F(Test__LocalTPBackendBehavior, RCCLAllreduce_OnStreamGroupedFP16Transport_Completes)
{
    SKIP_IF_LESS_THAN_2_ROCM();

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::rocm(0),
        GlobalDeviceAddress::rocm(1)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::RCCL);
    ASSERT_NE(ctx, nullptr);

    constexpr size_t count = 18432;
    auto tensor0 = TestTensorFactory::createFP32({count});
    auto tensor1 = TestTensorFactory::createFP32({count});
    TestTensorFactory::fillValue(tensor0.get(), 1.0f);
    TestTensorFactory::fillValue(tensor1.get(), 2.0f);

    ASSERT_TRUE(tensor0->ensureOnDevice(DeviceId::rocm(0)));
    ASSERT_TRUE(tensor1->ensureOnDevice(DeviceId::rocm(1)));

    auto *rocm_backend = getROCmBackend();
    ASSERT_NE(rocm_backend, nullptr);
    void *stream0 = rocm_backend->createStream(0);
    void *stream1 = rocm_backend->createStream(1);
    ASSERT_NE(stream0, nullptr);
    ASSERT_NE(stream1, nullptr);

    std::atomic<bool> result0{false};
    std::atomic<bool> result1{false};

    std::thread t0([&]()
                   {
                       result0.store(ctx->allreduceOnStream(
                                         tensor0.get(),
                                         "on_stream_grouped_fp16_transport_regression_rccl",
                                         count,
                                         stream0,
                                         "fp16"),
                                     std::memory_order_release);
                   });
    std::thread t1([&]()
                   {
                       result1.store(ctx->allreduceOnStream(
                                         tensor1.get(),
                                         "on_stream_grouped_fp16_transport_regression_rccl",
                                         count,
                                         stream1,
                                         "fp16"),
                                     std::memory_order_release);
                   });

    t0.join();
    t1.join();

    EXPECT_TRUE(result0.load(std::memory_order_acquire));
    EXPECT_TRUE(result1.load(std::memory_order_acquire));

    ASSERT_TRUE(rocm_backend->synchronizeStream(stream0, 0));
    ASSERT_TRUE(rocm_backend->synchronizeStream(stream1, 1));

    const float *data0 = tensor0->data();
    const float *data1 = tensor1->data();
    ASSERT_NE(data0, nullptr);
    ASSERT_NE(data1, nullptr);
    for (size_t i = 0; i < count; ++i)
    {
        EXPECT_FLOAT_EQ(data0[i], 3.0f) << "ROCm:0 mismatch at index " << i;
        EXPECT_FLOAT_EQ(data1[i], 3.0f) << "ROCm:1 mismatch at index " << i;
    }

    if (stream0)
        rocm_backend->destroyStream(stream0, 0);
    if (stream1)
        rocm_backend->destroyStream(stream1, 1);
}
#endif

/**
 * @test LocalTP NCCL allows the default graph-captured collective path
 *
 * Homogeneous LocalTP NCCL collectives are the primary GPU graph path.  They
 * must not require segmented replay to be enabled.
 */
TEST_F(Test__LocalTPBackendBehavior, NCCLGraphPolicy_DefaultCapturedCollectives_AllowsExecution)
{
    if (cuda_count_ < 2)
    {
        GTEST_SKIP() << "Requires 2+ CUDA GPUs, found " << cuda_count_;
    }

    ScopedEnvVar graphs_guard("LLAMINAR_GPU_GRAPHS", "1");
    ScopedEnvVar capture_guard("LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", "1");
    ScopedEnvVar segmented_guard("LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED", "0");

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::cuda(1)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::NCCL);
    ASSERT_NE(ctx, nullptr);

    auto tensor0 = TestTensorFactory::createFP32({8, 8});
    auto tensor1 = TestTensorFactory::createFP32({8, 8});

    ASSERT_TRUE(tensor0->ensureOnDevice(DeviceId::cuda(0)));
    ASSERT_TRUE(tensor1->ensureOnDevice(DeviceId::cuda(1)));

    std::atomic<bool> result0{true};
    std::atomic<bool> result1{true};

    std::thread t0([&]()
                   { result0.store(ctx->allreduce(tensor0.get(), "graph_policy_captured", tensor0->numel())); });
    std::thread t1([&]()
                   { result1.store(ctx->allreduce(tensor1.get(), "graph_policy_captured", tensor1->numel())); });

    t0.join();
    t1.join();

    EXPECT_TRUE(result0.load());
    EXPECT_TRUE(result1.load());
}

/**
 * @test LocalTP NCCL rejects a segmented override for homogeneous devices
 *
 * A raw environment switch must not authorize an architecture that the
 * topology policy forbids. Homogeneous NCCL requires direct collective capture.
 */
TEST_F(Test__LocalTPBackendBehavior, NCCLGraphPolicy_SegmentedOverrideRejectsExecution)
{
    if (cuda_count_ < 2)
    {
        GTEST_SKIP() << "Requires 2+ CUDA GPUs, found " << cuda_count_;
    }

    ScopedEnvVar graphs_guard("LLAMINAR_GPU_GRAPHS", "1");
    ScopedEnvVar capture_guard("LLAMINAR_GPU_GRAPH_CAPTURE_COLLECTIVES", "0");
    ScopedEnvVar segmented_guard("LLAMINAR_GPU_GRAPH_COLLECTIVE_SEGMENTED", "1");

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::cuda(1)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::NCCL);
    ASSERT_NE(ctx, nullptr);

    auto tensor0 = TestTensorFactory::createFP32({8, 8});
    auto tensor1 = TestTensorFactory::createFP32({8, 8});

    ASSERT_TRUE(tensor0->ensureOnDevice(DeviceId::cuda(0)));
    ASSERT_TRUE(tensor1->ensureOnDevice(DeviceId::cuda(1)));

    std::atomic<bool> result0{true};
    std::atomic<bool> result1{true};

    std::thread t0([&]()
                   { result0.store(ctx->allreduce(tensor0.get(), "graph_policy_allow", tensor0->numel())); });
    std::thread t1([&]()
                   { result1.store(ctx->allreduce(tensor1.get(), "graph_policy_allow", tensor1->numel())); });

    t0.join();
    t1.join();

    EXPECT_FALSE(result0.load());
    EXPECT_FALSE(result1.load());
}

#if defined(HAVE_CUDA) && defined(HAVE_ROCM)

/**
 * @test AUTO backend with mixed GPU types (1 CUDA + 1 ROCm) selects HOST
 *       (host-staged cross-vendor transfer for the 1+1 case)
 */
TEST_F(Test__LocalTPBackendBehavior, AutoBackend_MixedGPUs_SelectsHeterogeneous)
{
    SKIP_IF_NO_HETEROGENEOUS();

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::rocm(0)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::AUTO);
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(ctx->backend(), CollectiveBackendType::HOST)
        << "AUTO backend should select HOST for 1+1 mixed GPU configuration (host-staged cross-vendor)";
}

/**
 * @test AUTO backend with 1 CUDA + 2 ROCm selects HETEROGENEOUS
 */
TEST_F(Test__LocalTPBackendBehavior, AutoBackend_1Cuda2Rocm_SelectsHeterogeneous)
{
    if (cuda_count_ < 1 || rocm_count_ < 2)
    {
        GTEST_SKIP() << "Requires 1+ CUDA and 2+ ROCm GPUs";
    }

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::rocm(0),
        GlobalDeviceAddress::rocm(1)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::AUTO);
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(ctx->backend(), CollectiveBackendType::HETEROGENEOUS)
        << "AUTO backend should select HETEROGENEOUS for >2 mixed GPU configuration";
}

/**
 * @test AUTO backend with 2 CUDA + 1 ROCm selects HETEROGENEOUS
 */
TEST_F(Test__LocalTPBackendBehavior, AutoBackend_2Cuda1Rocm_SelectsHeterogeneous)
{
    if (cuda_count_ < 2 || rocm_count_ < 1)
    {
        GTEST_SKIP() << "Requires 2+ CUDA and 1+ ROCm GPUs";
    }

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::cuda(1),
        GlobalDeviceAddress::rocm(0)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::AUTO);
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(ctx->backend(), CollectiveBackendType::HETEROGENEOUS)
        << "AUTO backend should select HETEROGENEOUS for >2 mixed GPU configuration";
}

/**
 * @test AUTO backend with 2 CUDA + 2 ROCm selects HETEROGENEOUS
 */
TEST_F(Test__LocalTPBackendBehavior, AutoBackend_2Cuda2Rocm_SelectsHeterogeneous)
{
    SKIP_IF_NO_HETEROGENEOUS_4WAY();

    std::vector<GlobalDeviceAddress> devices = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::cuda(1),
        GlobalDeviceAddress::rocm(0),
        GlobalDeviceAddress::rocm(1)};

    auto ctx = createLocalTPContext(devices, {}, CollectiveBackendType::AUTO);
    ASSERT_NE(ctx, nullptr);
    EXPECT_EQ(ctx->backend(), CollectiveBackendType::HETEROGENEOUS)
        << "AUTO backend should select HETEROGENEOUS for >2 mixed GPU configuration";
}

#endif // HAVE_CUDA || HAVE_ROCM
