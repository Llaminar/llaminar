/**
 * @file Test__NCCLCoordinator.cpp
 * @brief Integration tests for NCCLCoordinator with NVIDIA GPUs
 * @author GitHub Copilot
 * @date February 2026
 *
 * Tests NCCLCoordinator with actual NVIDIA GPU hardware:
 * - Single-GPU initialization and operations
 * - Multi-GPU allreduce, allgather, broadcast
 * - Thread safety (concurrent submissions)
 * - Shutdown idempotency
 *
 * NOTE: These tests require NVIDIA GPU(s) with NCCL support.
 * Tests will be skipped if no CUDA devices are available.
 *
 * @see NCCLCoordinator for the implementation
 * @see docs/v2/projects/2026-02/CollectiveCoordinators.md for design documentation
 */

#include <gtest/gtest.h>

#ifdef HAVE_CUDA

#include "collective/coordinators/NCCLCoordinator.h"
#include "collective/ICollectiveBackend.h"
#include "backends/BackendManager.h"
#include "backends/IBackend.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <future>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <vector>
#include <iostream>

using namespace llaminar2;

namespace
{
    /** @brief Restore one process environment variable after a policy test. */
    class ScopedEnvironment final
    {
    public:
        ScopedEnvironment(const char *name, const char *value)
            : name_(name)
        {
            if (const char *previous = std::getenv(name))
                previous_ = previous;
            installed_ =
                ::setenv(name, value, /*overwrite=*/1) == 0;
        }

        ~ScopedEnvironment()
        {
            if (previous_)
                (void)::setenv(name_.c_str(), previous_->c_str(), 1);
            else
                (void)::unsetenv(name_.c_str());
        }

        ScopedEnvironment(const ScopedEnvironment &) = delete;
        ScopedEnvironment &operator=(const ScopedEnvironment &) = delete;

        /** @brief Return true when the requested value was installed. */
        [[nodiscard]] bool installed() const noexcept { return installed_; }

    private:
        std::string name_;
        std::optional<std::string> previous_;
        bool installed_ = false;
    };
}

// =============================================================================
// Test Fixture
// =============================================================================

class Test__NCCLCoordinator : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // Detect available CUDA devices
        int device_count = 0;
        cudaError_t err = cudaGetDeviceCount(&device_count);
        if (err != cudaSuccess || device_count == 0)
        {
            cuda_device_count_ = 0;
        }
        else
        {
            cuda_device_count_ = device_count;
        }

        if (cuda_device_count_ > 0)
        {
            // Log device info
            for (int i = 0; i < cuda_device_count_; ++i)
            {
                cudaDeviceProp prop;
                cudaGetDeviceProperties(&prop, i);
                std::cout << "  CUDA GPU " << i << ": " << prop.name << std::endl;
            }
        }
    }

    void TearDown() override
    {
        for (size_t i = 0; i < producer_streams_.size(); ++i)
        {
            if (producer_streams_[i] != nullptr)
            {
                cudaSetDevice(static_cast<int>(i));
                cudaStreamDestroy(producer_streams_[i]);
            }
        }
        producer_streams_.clear();

        // Synchronize all devices
        for (int i = 0; i < cuda_device_count_; ++i)
        {
            cudaSetDevice(i);
            cudaDeviceSynchronize();
        }
    }

    /**
     * @brief Allocate device buffer on a specific GPU
     */
    void *allocateDeviceBuffer(int device_id, size_t bytes)
    {
        cudaSetDevice(device_id);
        void *ptr = nullptr;
        cudaError_t err = cudaMalloc(&ptr, bytes);
        if (err != cudaSuccess)
        {
            return nullptr;
        }
        return ptr;
    }

    /**
     * @brief Free device buffer
     */
    void freeDeviceBuffer(int device_id, void *ptr)
    {
        cudaSetDevice(device_id);
        cudaFree(ptr);
    }

    /**
     * @brief Copy host data to device
     */
    void copyHostToDevice(int device_id, void *dst, const void *src, size_t bytes)
    {
        cudaSetDevice(device_id);
        cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
    }

    /**
     * @brief Copy device data to host
     */
    void copyDeviceToHost(int device_id, void *dst, const void *src, size_t bytes)
    {
        cudaSetDevice(device_id);
        cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
    }

    /**
     * @brief Initialize device buffer with a value
     */
    void fillDeviceBuffer(int device_id, float *buffer, size_t count, float value)
    {
        std::vector<float> host_data(count, value);
        copyHostToDevice(device_id, buffer, host_data.data(), count * sizeof(float));
    }

    /**
     * @brief Register one explicit producer stream for every NCCL participant.
     *
     * The coordinator deliberately refuses to infer ownership from the legacy
     * default stream. These streams model the production graph executors which
     * publish each device buffer from a known producer stream.
     *
     * @param coordinator Coordinator receiving the producer-stream contract.
     * @param device_ordinals CUDA devices participating in the communicator.
     * @return true when every stream was created and registered.
     */
    bool registerProducerStreams(
        NCCLCoordinator &coordinator,
        const std::vector<int> &device_ordinals)
    {
        producer_streams_.assign(device_ordinals.size(), nullptr);
        std::vector<void *> opaque_streams(device_ordinals.size(), nullptr);

        for (size_t i = 0; i < device_ordinals.size(); ++i)
        {
            if (cudaSetDevice(device_ordinals[i]) != cudaSuccess)
                return false;
            if (cudaStreamCreateWithFlags(
                    &producer_streams_[i],
                    cudaStreamNonBlocking) != cudaSuccess)
                return false;
            opaque_streams[i] =
                static_cast<void *>(producer_streams_[i]);
        }

        coordinator.setComputeStreams(opaque_streams);
        return true;
    }

    int cuda_device_count_ = 0;
    std::vector<cudaStream_t> producer_streams_;
};

/**
 * @brief Reject NCCL's event-injecting graph-mixing protocol before loading.
 *
 * CUDA WHILE/SWITCH bodies cannot contain event record/wait nodes. Llaminar's
 * coordinator owns the complete explicit-stream ordering graph, so enabling a
 * second NCCL ordering protocol is an invalid process configuration rather
 * than a mode the runtime may tolerate.
 */
TEST_F(Test__NCCLCoordinator, RejectsNCCLGraphMixingProtocol)
{
    ScopedEnvironment graph_mixing(
        "NCCL_GRAPH_MIXING_SUPPORT",
        "1");
    ASSERT_TRUE(graph_mixing.installed());

    NCCLCoordinator coordinator;
    EXPECT_FALSE(coordinator.initialize({0}));
    EXPECT_NE(
        coordinator.lastError().find("NCCL_GRAPH_MIXING_SUPPORT must be 0"),
        std::string::npos);
    EXPECT_FALSE(coordinator.isInitialized());
}

// =============================================================================
// Initialization Tests
// =============================================================================

TEST_F(Test__NCCLCoordinator, InitializeSingleGPU)
{
    if (cuda_device_count_ < 1)
    {
        GTEST_SKIP() << "No CUDA devices available";
    }

    NCCLCoordinator coord;

    // Initially not initialized
    EXPECT_FALSE(coord.isInitialized());

    // Initialize with single device
    ASSERT_TRUE(coord.initialize({0})) << "Failed to initialize with GPU 0: " << coord.lastError();

    // Now should be initialized
    EXPECT_TRUE(coord.isInitialized());
    EXPECT_EQ(coord.numDevices(), 1);
    EXPECT_EQ(coord.deviceOrdinal(0), 0);
    ASSERT_NE(std::getenv("NCCL_GRAPH_MIXING_SUPPORT"), nullptr);
    EXPECT_STREQ(std::getenv("NCCL_GRAPH_MIXING_SUPPORT"), "0")
        << "Coordinator initialization must install the conditional-graph-safe "
           "NCCL ordering policy before loading the library.";

    // Clean shutdown
    coord.shutdown();
    EXPECT_FALSE(coord.isInitialized());
}

TEST_F(Test__NCCLCoordinator, InitializeMultiGPU)
{
    if (cuda_device_count_ < 2)
    {
        GTEST_SKIP() << "Need at least 2 CUDA devices for multi-GPU test";
    }

    NCCLCoordinator coord;

    // Initialize with all available devices (up to 2)
    std::vector<int> devices;
    for (int i = 0; i < std::min(cuda_device_count_, 2); ++i)
    {
        devices.push_back(i);
    }

    ASSERT_TRUE(coord.initialize(devices)) << "Failed to initialize: " << coord.lastError();

    EXPECT_TRUE(coord.isInitialized());
    EXPECT_EQ(coord.numDevices(), static_cast<int>(devices.size()));

    for (size_t i = 0; i < devices.size(); ++i)
    {
        EXPECT_EQ(coord.deviceOrdinal(static_cast<int>(i)), devices[i]);
    }

    coord.shutdown();
}

/**
 * @brief Reproduce fatal CUDAx2 teardown with every local NCCL rank active.
 *
 * NCCL communicator abort is an intra-node collective lifecycle operation:
 * every active rank must enter it. The production failure callback previously
 * called rank aborts serially, allowing rank zero to wait forever for rank one
 * and preventing RankOrchestrator destruction. This regression keeps both
 * communicator ranks live, requests one fatal abort transaction, and verifies
 * that communicator invalidation plus coordinator join complete promptly.
 */
TEST_F(Test__NCCLCoordinator, AbortMultiGPUCliqueCompletesAndShutdownJoins)
{
    using namespace std::chrono_literals;

    if (cuda_device_count_ < 2)
    {
        GTEST_SKIP() << "Need at least 2 CUDA devices for communicator-abort coverage";
    }

    NCCLCoordinator coord;
    ASSERT_TRUE(coord.initialize({0, 1}))
        << "Failed to initialize CUDAx2 communicator clique: "
        << coord.lastError();
    ASSERT_TRUE(coord.isInitialized());

    const auto abort_start = std::chrono::steady_clock::now();
    coord.abortCommunicators();
    const auto abort_elapsed =
        std::chrono::steady_clock::now() - abort_start;

    EXPECT_FALSE(coord.isInitialized());
    EXPECT_LT(abort_elapsed, 5s)
        << "All local NCCL ranks must enter abort concurrently; a serial rank "
           "abort can wait forever for a later rank.";

    const auto shutdown_start = std::chrono::steady_clock::now();
    coord.shutdown();
    const auto shutdown_elapsed =
        std::chrono::steady_clock::now() - shutdown_start;
    EXPECT_LT(shutdown_elapsed, 5s)
        << "Coordinator shutdown must join promptly after fatal communicator abort.";
}

TEST_F(Test__NCCLCoordinator, InitializeNonContiguousDevices)
{
    if (cuda_device_count_ < 3)
    {
        GTEST_SKIP() << "Need at least 3 CUDA devices for non-contiguous test";
    }

    NCCLCoordinator coord;

    // Initialize with devices 0 and 2 (skip 1)
    std::vector<int> devices = {0, 2};

    ASSERT_TRUE(coord.initialize(devices)) << "Failed to initialize: " << coord.lastError();

    EXPECT_TRUE(coord.isInitialized());
    EXPECT_EQ(coord.numDevices(), 2);
    EXPECT_EQ(coord.deviceOrdinal(0), 0);
    EXPECT_EQ(coord.deviceOrdinal(1), 2);

    coord.shutdown();
}

// =============================================================================
// Allreduce Tests
// =============================================================================

TEST_F(Test__NCCLCoordinator, AllreduceSingleGPU)
{
    if (cuda_device_count_ < 1)
    {
        GTEST_SKIP() << "No CUDA devices available";
    }

    NCCLCoordinator coord;
    ASSERT_TRUE(coord.initialize({0})) << "Failed to initialize: " << coord.lastError();
    ASSERT_TRUE(registerProducerStreams(coord, {0}));

    constexpr size_t COUNT = 1024;

    // Allocate device buffer
    float *d_buffer = static_cast<float *>(allocateDeviceBuffer(0, COUNT * sizeof(float)));
    ASSERT_NE(d_buffer, nullptr);

    // Fill with known values (1.0)
    fillDeviceBuffer(0, d_buffer, COUNT, 1.0f);

    // Allreduce (single device = no-op for sum, should keep same values)
    std::vector<void *> buffers = {d_buffer};
    ASSERT_TRUE(coord.allreduceMulti(buffers, COUNT, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM));

    // Synchronize
    ASSERT_TRUE(coord.synchronize());

    // Verify results (should still be 1.0)
    std::vector<float> host_result(COUNT);
    copyDeviceToHost(0, host_result.data(), d_buffer, COUNT * sizeof(float));

    for (size_t i = 0; i < COUNT; ++i)
    {
        EXPECT_FLOAT_EQ(host_result[i], 1.0f) << "Mismatch at index " << i;
    }

    // Cleanup
    freeDeviceBuffer(0, d_buffer);
    coord.shutdown();
}

TEST_F(Test__NCCLCoordinator, AllreduceMultiGPU)
{
    if (cuda_device_count_ < 2)
    {
        GTEST_SKIP() << "Need at least 2 CUDA devices for multi-GPU allreduce";
    }

    NCCLCoordinator coord;
    ASSERT_TRUE(coord.initialize({0, 1})) << "Failed to initialize: " << coord.lastError();
    ASSERT_TRUE(registerProducerStreams(coord, {0, 1}));

    constexpr size_t COUNT = 1024;

    // Allocate buffers on each device
    float *d_buffer_0 = static_cast<float *>(allocateDeviceBuffer(0, COUNT * sizeof(float)));
    float *d_buffer_1 = static_cast<float *>(allocateDeviceBuffer(1, COUNT * sizeof(float)));
    ASSERT_NE(d_buffer_0, nullptr);
    ASSERT_NE(d_buffer_1, nullptr);

    // Fill with different values: GPU 0 = 1.0, GPU 1 = 2.0
    fillDeviceBuffer(0, d_buffer_0, COUNT, 1.0f);
    fillDeviceBuffer(1, d_buffer_1, COUNT, 2.0f);

    // Allreduce sum: result should be 1.0 + 2.0 = 3.0 on both devices
    std::vector<void *> buffers = {d_buffer_0, d_buffer_1};
    ASSERT_TRUE(coord.allreduceMulti(buffers, COUNT, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM));

    // Synchronize
    ASSERT_TRUE(coord.synchronize());

    // Verify results on both devices
    std::vector<float> host_result_0(COUNT);
    std::vector<float> host_result_1(COUNT);
    copyDeviceToHost(0, host_result_0.data(), d_buffer_0, COUNT * sizeof(float));
    copyDeviceToHost(1, host_result_1.data(), d_buffer_1, COUNT * sizeof(float));

    for (size_t i = 0; i < COUNT; ++i)
    {
        EXPECT_FLOAT_EQ(host_result_0[i], 3.0f) << "GPU 0 mismatch at index " << i;
        EXPECT_FLOAT_EQ(host_result_1[i], 3.0f) << "GPU 1 mismatch at index " << i;
    }

    // Cleanup
    freeDeviceBuffer(0, d_buffer_0);
    freeDeviceBuffer(1, d_buffer_1);
    coord.shutdown();
}

// =============================================================================
// Allgather Tests
// =============================================================================

TEST_F(Test__NCCLCoordinator, AllgatherMultiGPU)
{
    if (cuda_device_count_ < 2)
    {
        GTEST_SKIP() << "Need at least 2 CUDA devices for allgather";
    }

    NCCLCoordinator coord;
    ASSERT_TRUE(coord.initialize({0, 1})) << "Failed to initialize: " << coord.lastError();
    ASSERT_TRUE(registerProducerStreams(coord, {0, 1}));

    constexpr size_t SEND_COUNT = 512;
    constexpr size_t RECV_COUNT = SEND_COUNT * 2; // 2 devices

    // Allocate send buffers (one per device)
    float *d_send_0 = static_cast<float *>(allocateDeviceBuffer(0, SEND_COUNT * sizeof(float)));
    float *d_send_1 = static_cast<float *>(allocateDeviceBuffer(1, SEND_COUNT * sizeof(float)));
    ASSERT_NE(d_send_0, nullptr);
    ASSERT_NE(d_send_1, nullptr);

    // Allocate recv buffers (must hold all gathered data)
    float *d_recv_0 = static_cast<float *>(allocateDeviceBuffer(0, RECV_COUNT * sizeof(float)));
    float *d_recv_1 = static_cast<float *>(allocateDeviceBuffer(1, RECV_COUNT * sizeof(float)));
    ASSERT_NE(d_recv_0, nullptr);
    ASSERT_NE(d_recv_1, nullptr);

    // Fill send buffers with distinct values: GPU 0 = 1.0, GPU 1 = 2.0
    fillDeviceBuffer(0, d_send_0, SEND_COUNT, 1.0f);
    fillDeviceBuffer(1, d_send_1, SEND_COUNT, 2.0f);

    // Zero recv buffers
    cudaSetDevice(0);
    cudaMemset(d_recv_0, 0, RECV_COUNT * sizeof(float));
    cudaSetDevice(1);
    cudaMemset(d_recv_1, 0, RECV_COUNT * sizeof(float));

    // Allgather
    std::vector<const void *> send_buffers = {d_send_0, d_send_1};
    std::vector<void *> recv_buffers = {d_recv_0, d_recv_1};
    ASSERT_TRUE(coord.allgatherMulti(send_buffers, recv_buffers, SEND_COUNT, CollectiveDataType::FLOAT32));

    // Synchronize
    ASSERT_TRUE(coord.synchronize());

    // Verify results - each recv buffer should have [1.0 x SEND_COUNT, 2.0 x SEND_COUNT]
    std::vector<float> host_recv_0(RECV_COUNT);
    std::vector<float> host_recv_1(RECV_COUNT);
    copyDeviceToHost(0, host_recv_0.data(), d_recv_0, RECV_COUNT * sizeof(float));
    copyDeviceToHost(1, host_recv_1.data(), d_recv_1, RECV_COUNT * sizeof(float));

    // First half should be from GPU 0 (1.0), second half from GPU 1 (2.0)
    for (size_t i = 0; i < SEND_COUNT; ++i)
    {
        EXPECT_FLOAT_EQ(host_recv_0[i], 1.0f) << "GPU 0 recv first half mismatch at " << i;
        EXPECT_FLOAT_EQ(host_recv_0[i + SEND_COUNT], 2.0f) << "GPU 0 recv second half mismatch at " << i;
        EXPECT_FLOAT_EQ(host_recv_1[i], 1.0f) << "GPU 1 recv first half mismatch at " << i;
        EXPECT_FLOAT_EQ(host_recv_1[i + SEND_COUNT], 2.0f) << "GPU 1 recv second half mismatch at " << i;
    }

    // Cleanup
    freeDeviceBuffer(0, d_send_0);
    freeDeviceBuffer(1, d_send_1);
    freeDeviceBuffer(0, d_recv_0);
    freeDeviceBuffer(1, d_recv_1);
    coord.shutdown();
}

// =============================================================================
// Broadcast Tests
// =============================================================================

TEST_F(Test__NCCLCoordinator, BroadcastMultiGPU)
{
    if (cuda_device_count_ < 2)
    {
        GTEST_SKIP() << "Need at least 2 CUDA devices for broadcast";
    }

    NCCLCoordinator coord;
    ASSERT_TRUE(coord.initialize({0, 1})) << "Failed to initialize: " << coord.lastError();
    ASSERT_TRUE(registerProducerStreams(coord, {0, 1}));

    constexpr size_t COUNT = 1024;

    // Allocate buffers
    float *d_buffer_0 = static_cast<float *>(allocateDeviceBuffer(0, COUNT * sizeof(float)));
    float *d_buffer_1 = static_cast<float *>(allocateDeviceBuffer(1, COUNT * sizeof(float)));
    ASSERT_NE(d_buffer_0, nullptr);
    ASSERT_NE(d_buffer_1, nullptr);

    // Fill root (GPU 0) with 42.0, GPU 1 with zeros
    fillDeviceBuffer(0, d_buffer_0, COUNT, 42.0f);
    cudaSetDevice(1);
    cudaMemset(d_buffer_1, 0, COUNT * sizeof(float));

    // Broadcast from root=0
    std::vector<void *> buffers = {d_buffer_0, d_buffer_1};
    ASSERT_TRUE(coord.broadcastMulti(buffers, COUNT, CollectiveDataType::FLOAT32, 0));

    // Synchronize
    ASSERT_TRUE(coord.synchronize());

    // Verify results - both devices should have 42.0
    std::vector<float> host_result_0(COUNT);
    std::vector<float> host_result_1(COUNT);
    copyDeviceToHost(0, host_result_0.data(), d_buffer_0, COUNT * sizeof(float));
    copyDeviceToHost(1, host_result_1.data(), d_buffer_1, COUNT * sizeof(float));

    for (size_t i = 0; i < COUNT; ++i)
    {
        EXPECT_FLOAT_EQ(host_result_0[i], 42.0f) << "GPU 0 mismatch at index " << i;
        EXPECT_FLOAT_EQ(host_result_1[i], 42.0f) << "GPU 1 mismatch at index " << i;
    }

    // Cleanup
    freeDeviceBuffer(0, d_buffer_0);
    freeDeviceBuffer(1, d_buffer_1);
    coord.shutdown();
}

// =============================================================================
// Thread Safety Tests
// =============================================================================

TEST_F(Test__NCCLCoordinator, ThreadSafety)
{
    if (cuda_device_count_ < 2)
    {
        GTEST_SKIP() << "Need at least 2 CUDA devices for thread safety test";
    }

    NCCLCoordinator coord;
    ASSERT_TRUE(coord.initialize({0, 1})) << "Failed to initialize: " << coord.lastError();
    ASSERT_TRUE(registerProducerStreams(coord, {0, 1}));

    constexpr size_t COUNT = 1024;
    constexpr int NUM_ITERATIONS = 10;
    constexpr int NUM_THREADS = 4;

    // Allocate persistent buffers
    float *d_buffer_0 = static_cast<float *>(allocateDeviceBuffer(0, COUNT * sizeof(float)));
    float *d_buffer_1 = static_cast<float *>(allocateDeviceBuffer(1, COUNT * sizeof(float)));
    ASSERT_NE(d_buffer_0, nullptr);
    ASSERT_NE(d_buffer_1, nullptr);

    std::atomic<int> success_count{0};
    std::atomic<int> failure_count{0};

    auto worker = [&](int thread_id)
    {
        for (int iter = 0; iter < NUM_ITERATIONS; ++iter)
        {
            // Each thread does an allreduce
            // Initialize buffers
            fillDeviceBuffer(0, d_buffer_0, COUNT, static_cast<float>(thread_id + 1));
            fillDeviceBuffer(1, d_buffer_1, COUNT, static_cast<float>(thread_id + 1));

            std::vector<void *> buffers = {d_buffer_0, d_buffer_1};
            if (coord.allreduceMulti(buffers, COUNT, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM))
            {
                success_count++;
            }
            else
            {
                failure_count++;
            }
        }
    };

    // Launch threads
    std::vector<std::thread> threads;
    threads.reserve(NUM_THREADS);
    for (int t = 0; t < NUM_THREADS; ++t)
    {
        threads.emplace_back(worker, t);
    }

    // Wait for completion
    for (auto &t : threads)
    {
        t.join();
    }

    // All operations should succeed (coordinator serializes them)
    EXPECT_EQ(failure_count.load(), 0) << "Some allreduce operations failed";
    EXPECT_EQ(success_count.load(), NUM_THREADS * NUM_ITERATIONS);

    // Cleanup
    freeDeviceBuffer(0, d_buffer_0);
    freeDeviceBuffer(1, d_buffer_1);
    coord.shutdown();
}

// =============================================================================
// Shutdown Tests
// =============================================================================

TEST_F(Test__NCCLCoordinator, ShutdownIdempotent)
{
    if (cuda_device_count_ < 1)
    {
        GTEST_SKIP() << "No CUDA devices available";
    }

    NCCLCoordinator coord;
    ASSERT_TRUE(coord.initialize({0})) << "Failed to initialize: " << coord.lastError();
    EXPECT_TRUE(coord.isInitialized());

    // First shutdown
    coord.shutdown();
    EXPECT_FALSE(coord.isInitialized());

    // Second shutdown should be safe (no crash, no-op)
    coord.shutdown();
    EXPECT_FALSE(coord.isInitialized());

    // Third shutdown
    coord.shutdown();
    EXPECT_FALSE(coord.isInitialized());
}

TEST_F(Test__NCCLCoordinator, ShutdownWithoutInitialize)
{
    // Shutdown without initialize should be safe
    NCCLCoordinator coord;
    EXPECT_FALSE(coord.isInitialized());

    // Should not crash
    coord.shutdown();
    EXPECT_FALSE(coord.isInitialized());
}

// =============================================================================
// Event/Synchronization Tests
// =============================================================================

TEST_F(Test__NCCLCoordinator, GetCompletionEvent)
{
    if (cuda_device_count_ < 2)
    {
        GTEST_SKIP() << "Need at least 2 CUDA devices";
    }

    NCCLCoordinator coord;
    ASSERT_TRUE(coord.initialize({0, 1})) << "Failed to initialize: " << coord.lastError();

    // Get completion events for each device
    void *event_0 = coord.getCompletionEvent(0);
    void *event_1 = coord.getCompletionEvent(1);

    // Events should be non-null
    EXPECT_NE(event_0, nullptr) << "Completion event for device 0 is null";
    EXPECT_NE(event_1, nullptr) << "Completion event for device 1 is null";

    // Events should be different
    EXPECT_NE(event_0, event_1) << "Completion events should be distinct per device";

    coord.shutdown();
}

#endif // HAVE_CUDA
