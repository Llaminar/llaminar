/**
 * @file Test__UPIBackendMPI.cpp
 * @brief Integration tests for UPICollectiveBackend with actual MPI
 *
 * These tests require running with mpirun -np 2 (or more).
 * They test actual MPI collective operations over UPI.
 *
 * Test categories:
 * - Collective operations (AllReduce, AllGather, Broadcast, Barrier)
 * - Domain communicator splitting
 * - Performance benchmarks (latency and bandwidth)
 */

#include <gtest/gtest.h>
#include <mpi.h>
#include "v2/collective/backends/UPIBackend.h"
#include "v2/collective/DeviceGroup.h"
#include "v2/backends/DeviceId.h"
#include "v2/loaders/ModelFileScatter.h"
#include "v2/utils/Logger.h"
#include <vector>
#include <numeric>
#include <chrono>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace llaminar2::test
{

    // =============================================================================
    // Test Fixture with MPI
    // =============================================================================

    class Test__UPIBackendMPI : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            // Get world rank and size
            MPI_Comm_rank(MPI_COMM_WORLD, &world_rank_);
            MPI_Comm_size(MPI_COMM_WORLD, &world_size_);

            // Skip tests if running single rank
            if (world_size_ < 2)
            {
                GTEST_SKIP() << "UPI backend tests require at least 2 MPI ranks";
            }

            // Create UPI backend with MPI_COMM_WORLD as domain communicator
            // In real usage, this would be a split communicator
            backend_ = std::make_unique<UPICollectiveBackend>(MPI_COMM_WORLD);

            // Initialize with a local CPU group
            auto group = createLocalCPUGroup();
            ASSERT_TRUE(backend_->initialize(group));
        }

        void TearDown() override
        {
            if (backend_ && backend_->isInitialized())
            {
                backend_->shutdown();
            }
            backend_.reset();
        }

        // Helper to create a local-scope CPU group
        DeviceGroup createLocalCPUGroup()
        {
            DeviceGroupBuilder builder;
            return builder
                .setName("local_cpu_upi_test")
                .setScope(CollectiveScope::LOCAL)
                .addDevice(DeviceId::cpu())
                .setLocalRank(world_rank_)
                .build();
        }

        std::unique_ptr<UPICollectiveBackend> backend_;
        int world_rank_ = 0;
        int world_size_ = 0;
    };

    // =============================================================================
    // AllReduce Tests
    // =============================================================================

    TEST_F(Test__UPIBackendMPI, AllReduceSumFP32)
    {
        // Each rank has values [1, 2, 3, 4] * (rank + 1)
        std::vector<float> buffer(4);
        for (int i = 0; i < 4; ++i)
        {
            buffer[i] = static_cast<float>((i + 1) * (world_rank_ + 1));
        }

        // AllReduce SUM
        ASSERT_TRUE(backend_->allreduce(
            buffer.data(), 4, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM));

        // Expected: sum of (rank+1) from rank 0 to world_size-1 = world_size*(world_size+1)/2
        // For each element i: sum = (i+1) * [1 + 2 + ... + world_size] = (i+1) * world_size*(world_size+1)/2
        float sum_of_ranks = static_cast<float>(world_size_ * (world_size_ + 1)) / 2.0f;
        for (int i = 0; i < 4; ++i)
        {
            float expected = static_cast<float>(i + 1) * sum_of_ranks;
            EXPECT_FLOAT_EQ(buffer[i], expected) << "Mismatch at index " << i;
        }
    }

    TEST_F(Test__UPIBackendMPI, AllReduceSumFP16AsUINT16)
    {
        // Test with FLOAT16 type (treated as UINT16 for byte transfer)
        // This tests the raw byte transfer, not actual FP16 reduction
        std::vector<uint16_t> buffer(4);
        for (int i = 0; i < 4; ++i)
        {
            buffer[i] = static_cast<uint16_t>(1000 * (world_rank_ + 1) + i);
        }

        uint16_t original_val = buffer[0];

        // Note: This uses MPI_SUM on UINT16 values, which works for integer addition
        // but NOT for actual FP16 reduction (which would need custom MPI_Op)
        ASSERT_TRUE(backend_->allreduce(
            buffer.data(), 4, CollectiveDataType::FLOAT16, CollectiveOp::ALLREDUCE_SUM));

        // For testing, we just verify the operation completed without error
        // and the values changed (since it's a sum across ranks)
        if (world_size_ > 1)
        {
            // Value should be larger than original (sum of multiple ranks)
            EXPECT_GT(buffer[0], original_val);
        }
    }

    TEST_F(Test__UPIBackendMPI, AllReduceMaxFP32)
    {
        // Each rank sets buffer[i] = (i+1) * (rank+1)
        std::vector<float> buffer(4);
        for (int i = 0; i < 4; ++i)
        {
            buffer[i] = static_cast<float>((i + 1) * (world_rank_ + 1));
        }

        // AllReduce MAX
        ASSERT_TRUE(backend_->allreduce(
            buffer.data(), 4, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_MAX));

        // Expected: max value comes from highest rank
        for (int i = 0; i < 4; ++i)
        {
            float expected = static_cast<float>((i + 1) * world_size_);
            EXPECT_FLOAT_EQ(buffer[i], expected) << "Mismatch at index " << i;
        }
    }

    TEST_F(Test__UPIBackendMPI, AllReduceMinFP32)
    {
        // Each rank sets buffer[i] = (i+1) * (rank+1)
        std::vector<float> buffer(4);
        for (int i = 0; i < 4; ++i)
        {
            buffer[i] = static_cast<float>((i + 1) * (world_rank_ + 1));
        }

        // AllReduce MIN
        ASSERT_TRUE(backend_->allreduce(
            buffer.data(), 4, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_MIN));

        // Expected: min value comes from rank 0
        for (int i = 0; i < 4; ++i)
        {
            float expected = static_cast<float>(i + 1); // rank 0's values
            EXPECT_FLOAT_EQ(buffer[i], expected) << "Mismatch at index " << i;
        }
    }

    // =============================================================================
    // AllGather Tests
    // =============================================================================

    TEST_F(Test__UPIBackendMPI, AllGatherFP32)
    {
        const size_t send_count = 4;

        // Each rank sends [rank*10, rank*10+1, rank*10+2, rank*10+3]
        std::vector<float> send_buf(send_count);
        for (size_t i = 0; i < send_count; ++i)
        {
            send_buf[i] = static_cast<float>(world_rank_ * 10 + i);
        }

        // Receive buffer for all ranks
        std::vector<float> recv_buf(send_count * world_size_);

        ASSERT_TRUE(backend_->allgather(
            send_buf.data(), recv_buf.data(), send_count, CollectiveDataType::FLOAT32));

        // Verify: recv_buf should contain all ranks' data concatenated
        for (int rank = 0; rank < world_size_; ++rank)
        {
            for (size_t i = 0; i < send_count; ++i)
            {
                float expected = static_cast<float>(rank * 10 + i);
                float actual = recv_buf[rank * send_count + i];
                EXPECT_FLOAT_EQ(actual, expected)
                    << "Mismatch at rank " << rank << ", index " << i;
            }
        }
    }

    TEST_F(Test__UPIBackendMPI, AllGatherVVariableSizes)
    {
        // Each rank sends (rank+1) elements
        size_t send_count = static_cast<size_t>(world_rank_ + 1);

        // Send buffer: [rank * 100 + 0, rank * 100 + 1, ...]
        std::vector<float> send_buf(send_count);
        for (size_t i = 0; i < send_count; ++i)
        {
            send_buf[i] = static_cast<float>(world_rank_ * 100 + i);
        }

        // Calculate total receive size and displacements
        std::vector<int> recv_counts(world_size_);
        std::vector<int> displacements(world_size_);
        int total_recv = 0;
        for (int r = 0; r < world_size_; ++r)
        {
            recv_counts[r] = r + 1;
            displacements[r] = total_recv;
            total_recv += recv_counts[r];
        }

        std::vector<float> recv_buf(total_recv);

        ASSERT_TRUE(backend_->allgatherv(
            send_buf.data(), send_count,
            recv_buf.data(), recv_counts, displacements,
            CollectiveDataType::FLOAT32));

        // Verify: each rank's data should be at its displacement
        for (int rank = 0; rank < world_size_; ++rank)
        {
            int count = recv_counts[rank];
            int disp = displacements[rank];
            for (int i = 0; i < count; ++i)
            {
                float expected = static_cast<float>(rank * 100 + i);
                float actual = recv_buf[disp + i];
                EXPECT_FLOAT_EQ(actual, expected)
                    << "Mismatch at rank " << rank << ", index " << i;
            }
        }
    }

    // =============================================================================
    // Broadcast Tests
    // =============================================================================

    TEST_F(Test__UPIBackendMPI, BroadcastFromRank0)
    {
        std::vector<float> buffer(4);

        if (world_rank_ == 0)
        {
            // Root sets values
            for (int i = 0; i < 4; ++i)
            {
                buffer[i] = static_cast<float>(100 + i);
            }
        }
        else
        {
            // Non-root starts with zeros
            for (int i = 0; i < 4; ++i)
            {
                buffer[i] = 0.0f;
            }
        }

        ASSERT_TRUE(backend_->broadcast(buffer.data(), 4, CollectiveDataType::FLOAT32, 0));

        // All ranks should have root's values
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_FLOAT_EQ(buffer[i], static_cast<float>(100 + i))
                << "Mismatch at index " << i << " on rank " << world_rank_;
        }
    }

    TEST_F(Test__UPIBackendMPI, BroadcastFromRank1)
    {
        if (world_size_ < 2)
        {
            GTEST_SKIP() << "Need at least 2 ranks for broadcast from rank 1";
        }

        std::vector<float> buffer(4);

        if (world_rank_ == 1)
        {
            // Root (rank 1) sets values
            for (int i = 0; i < 4; ++i)
            {
                buffer[i] = static_cast<float>(200 + i);
            }
        }
        else
        {
            // Non-root starts with zeros
            for (int i = 0; i < 4; ++i)
            {
                buffer[i] = 0.0f;
            }
        }

        ASSERT_TRUE(backend_->broadcast(buffer.data(), 4, CollectiveDataType::FLOAT32, 1));

        // All ranks should have rank 1's values
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_FLOAT_EQ(buffer[i], static_cast<float>(200 + i))
                << "Mismatch at index " << i << " on rank " << world_rank_;
        }
    }

    // =============================================================================
    // Barrier Test
    // =============================================================================

    TEST_F(Test__UPIBackendMPI, Barrier)
    {
        // Simple barrier test - all ranks synchronize
        ASSERT_TRUE(backend_->synchronize());

        // If we got here, barrier succeeded on all ranks
        SUCCEED();
    }

    // =============================================================================
    // Domain Communicator Split Test
    // =============================================================================

    TEST_F(Test__UPIBackendMPI, DomainCommunicatorSplit)
    {
        // Test creating a split communicator (simulates TP domain creation)
        // Split ranks into two groups: even and odd
        int color = world_rank_ % 2;

        MPI_Comm split_comm;
        MPI_Comm_split(MPI_COMM_WORLD, color, world_rank_, &split_comm);

        // Create backend with split communicator
        auto split_backend = std::make_unique<UPICollectiveBackend>(split_comm);

        auto group = createLocalCPUGroup();
        ASSERT_TRUE(split_backend->initialize(group));

        // Verify domain size is half (or close to half) of world size
        int expected_domain_size = (world_size_ + 1 - color) / 2;
        EXPECT_EQ(split_backend->domainSize(), expected_domain_size);

        // Test allreduce within split domain
        float buffer = static_cast<float>(world_rank_ + 1);
        ASSERT_TRUE(split_backend->allreduce(
            &buffer, 1, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM));

        // Verify result is sum of (rank+1) for ranks in this domain
        float expected_sum = 0.0f;
        for (int r = color; r < world_size_; r += 2)
        {
            expected_sum += static_cast<float>(r + 1);
        }
        EXPECT_FLOAT_EQ(buffer, expected_sum);

        // Cleanup
        split_backend->shutdown();
        MPI_Comm_free(&split_comm);
    }

    // =============================================================================
    // Performance Benchmarks
    // =============================================================================

    TEST_F(Test__UPIBackendMPI, LatencyBenchmarkSmall)
    {
        // Measure latency for small allreduce (typical for scalar reductions)
        const int num_warmup = 10;
        const int num_iters = 100;
        float buffer = 1.0f;

        // Warmup
        for (int i = 0; i < num_warmup; ++i)
        {
            backend_->allreduce(&buffer, 1, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM);
        }
        backend_->synchronize();

        // Benchmark
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < num_iters; ++i)
        {
            backend_->allreduce(&buffer, 1, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM);
        }
        backend_->synchronize();
        auto end = std::chrono::high_resolution_clock::now();

        double total_us = std::chrono::duration<double, std::micro>(end - start).count();
        double avg_latency_us = total_us / num_iters;

        if (world_rank_ == 0)
        {
            LOG_INFO("UPI AllReduce latency (1 float): " << avg_latency_us << " μs");
        }

        // Target: <10μs for small messages on fast interconnect
        // Relaxed to <100μs for CI environments with oversubscription
        EXPECT_LT(avg_latency_us, 100.0)
            << "AllReduce latency " << avg_latency_us << " μs exceeds 100 μs threshold";
    }

    TEST_F(Test__UPIBackendMPI, BandwidthBenchmarkLarge)
    {
        // Measure bandwidth for large allreduce (typical for tensor reductions)
        const size_t num_elements = 1024 * 1024; // 4 MB of floats
        const int num_warmup = 3;
        const int num_iters = 10;

        std::vector<float> buffer(num_elements, 1.0f);

        // Warmup
        for (int i = 0; i < num_warmup; ++i)
        {
            backend_->allreduce(buffer.data(), num_elements,
                                CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM);
        }
        backend_->synchronize();

        // Benchmark
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < num_iters; ++i)
        {
            backend_->allreduce(buffer.data(), num_elements,
                                CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM);
        }
        backend_->synchronize();
        auto end = std::chrono::high_resolution_clock::now();

        double total_sec = std::chrono::duration<double>(end - start).count();
        double bytes_per_iter = num_elements * sizeof(float);
        double total_bytes = bytes_per_iter * num_iters;
        double bandwidth_gbps = (total_bytes / total_sec) / 1e9;

        if (world_rank_ == 0)
        {
            LOG_INFO("UPI AllReduce bandwidth (" << num_elements << " floats): "
                                                 << bandwidth_gbps << " GB/s");
            LOG_INFO("Estimated UPI bandwidth from topology: "
                     << backend_->estimatedBandwidthGBps() << " GB/s");
        }

        // Note: Actual bandwidth depends on many factors (shared memory, network, etc.)
        // In CI with oversubscription, we won't hit real UPI bandwidth
        // Just verify it's positive and operations succeed
        EXPECT_GT(bandwidth_gbps, 0.0) << "Measured bandwidth should be positive";
    }

    /**
     * @test Compare the timeout-aware UPI request-progress loop with blocking MPI
     *       at the exact Qwen3.6-35B prefill reduction geometry.
     *
     * Qwen3.6-35B publishes 434 rows of 2,048 FP32 hidden values at each
     * tensor-parallel reduction.  A historical timeout hardening change replaced
     * blocking MPI progress with `MPI_Test()` followed by a one-millisecond sleep.
     * Open MPI may require many `MPI_Test()` calls to advance a segmented large
     * reduction, so that sleep multiplied protocol progress into roughly 85 ms
     * per collective.  A generic "bandwidth is positive" assertion did not catch
     * the resulting order-of-magnitude prefill regression.
     *
     * This test measures a blocking `MPI_Allreduce` control and the production
     * `UPICollectiveBackend` path back-to-back with the same communicator, payload,
     * process placement, and warmed buffers.  The production path retains its
     * timeout and fatal failure semantics, but its progress machinery must remain
     * close to the MPI transport floor.  A relative gate is used so overloaded CI
     * hosts do not need to meet this workstation's absolute UPI bandwidth.
     */
    TEST_F(Test__UPIBackendMPI, PrefillPayloadProgressTracksBlockingMPI)
    {
        constexpr size_t kPrefillRows = 434;
        constexpr size_t kHiddenDimension = 2048;
        constexpr size_t kElementCount = kPrefillRows * kHiddenDimension;
        constexpr int kWarmupIterations = 3;
        constexpr int kMeasuredIterations = 10;

        std::vector<float> buffer(kElementCount, static_cast<float>(world_rank_ + 1));

        const auto reset_buffer = [&]()
        {
            std::fill(
                buffer.begin(),
                buffer.end(),
                static_cast<float>(world_rank_ + 1));
        };

        const auto measure_blocking_mpi = [&]() -> double
        {
            for (int iteration = 0; iteration < kWarmupIterations; ++iteration)
            {
                reset_buffer();
                EXPECT_EQ(
                    MPI_Allreduce(
                        MPI_IN_PLACE,
                        buffer.data(),
                        static_cast<int>(kElementCount),
                        MPI_FLOAT,
                        MPI_SUM,
                        MPI_COMM_WORLD),
                    MPI_SUCCESS);
            }

            EXPECT_EQ(MPI_Barrier(MPI_COMM_WORLD), MPI_SUCCESS);
            const auto start = std::chrono::steady_clock::now();
            for (int iteration = 0; iteration < kMeasuredIterations; ++iteration)
            {
                reset_buffer();
                EXPECT_EQ(
                    MPI_Allreduce(
                        MPI_IN_PLACE,
                        buffer.data(),
                        static_cast<int>(kElementCount),
                        MPI_FLOAT,
                        MPI_SUM,
                        MPI_COMM_WORLD),
                    MPI_SUCCESS);
            }
            const auto stop = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(stop - start).count() /
                   static_cast<double>(kMeasuredIterations);
        };

        const auto measure_production_upi = [&]() -> double
        {
            for (int iteration = 0; iteration < kWarmupIterations; ++iteration)
            {
                reset_buffer();
                EXPECT_TRUE(backend_->allreduce(
                    buffer.data(),
                    kElementCount,
                    CollectiveDataType::FLOAT32,
                    CollectiveOp::ALLREDUCE_SUM));
            }

            EXPECT_EQ(MPI_Barrier(MPI_COMM_WORLD), MPI_SUCCESS);
            const auto start = std::chrono::steady_clock::now();
            for (int iteration = 0; iteration < kMeasuredIterations; ++iteration)
            {
                reset_buffer();
                EXPECT_TRUE(backend_->allreduce(
                    buffer.data(),
                    kElementCount,
                    CollectiveDataType::FLOAT32,
                    CollectiveOp::ALLREDUCE_SUM));
            }
            const auto stop = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(stop - start).count() /
                   static_cast<double>(kMeasuredIterations);
        };

        const double blocking_local_us = measure_blocking_mpi();
        const double production_local_us = measure_production_upi();
        double blocking_max_us = 0.0;
        double production_max_us = 0.0;
        ASSERT_EQ(
            MPI_Allreduce(
                &blocking_local_us,
                &blocking_max_us,
                1,
                MPI_DOUBLE,
                MPI_MAX,
                MPI_COMM_WORLD),
            MPI_SUCCESS);
        ASSERT_EQ(
            MPI_Allreduce(
                &production_local_us,
                &production_max_us,
                1,
                MPI_DOUBLE,
                MPI_MAX,
                MPI_COMM_WORLD),
            MPI_SUCCESS);

        if (world_rank_ == 0)
        {
            LOG_INFO("Qwen3.6-35B prefill allreduce control="
                     << blocking_max_us << " us, production UPI="
                     << production_max_us << " us, ratio="
                     << production_max_us / blocking_max_us);
        }

        const double allowed_production_us =
            std::max(blocking_max_us * 3.0, blocking_max_us + 250.0);
        EXPECT_LE(production_max_us, allowed_production_us)
            << "Timeout-aware UPI progress is materially slower than blocking MPI "
            << "for the production 434x2048 FP32 prefill payload";
    }

    // =============================================================================
    // ReduceScatter Test
    // =============================================================================

    TEST_F(Test__UPIBackendMPI, ReduceScatterFP32)
    {
        // Each rank has a full array [1, 2, 3, 4] * (rank + 1)
        // After reduce-scatter, each rank gets one element of the sum
        const size_t total_elements = 4;
        const size_t recv_count = total_elements / world_size_;

        if (total_elements % world_size_ != 0)
        {
            GTEST_SKIP() << "Test requires total_elements divisible by world_size";
        }

        std::vector<float> send_buf(total_elements);
        for (size_t i = 0; i < total_elements; ++i)
        {
            send_buf[i] = static_cast<float>((i + 1) * (world_rank_ + 1));
        }

        std::vector<float> recv_buf(recv_count);

        ASSERT_TRUE(backend_->reduceScatter(
            send_buf.data(), recv_buf.data(), recv_count,
            CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM));

        // Verify: each rank gets elements [rank*recv_count, (rank+1)*recv_count)
        // summed across all ranks
        float sum_of_ranks = static_cast<float>(world_size_ * (world_size_ + 1)) / 2.0f;
        for (size_t i = 0; i < recv_count; ++i)
        {
            size_t global_idx = world_rank_ * recv_count + i;
            float expected = static_cast<float>(global_idx + 1) * sum_of_ranks;
            EXPECT_FLOAT_EQ(recv_buf[i], expected)
                << "Mismatch at local index " << i << " on rank " << world_rank_;
        }
    }

    // =============================================================================
    // 2..4-Rank One-Hop AllReduce / AllGather Parity & ModelFileScatter MPI Tests
    // =============================================================================

    TEST_F(Test__UPIBackendMPI, TwoRankOneHopAllReduceAndAllGatherExactParity)
    {
        // Verify exact numerical and 0-ULP cross-rank bit parity across small (1024)
        // and >2 MiB pipelined prefill-sized (434*2048 = 3.55 MiB) FP32 reductions
        // (SUM, MAX, MIN) as well as byte-exact INT8 allgather payloads for 2..4 ranks.
        const std::vector<size_t> reduce_sizes = {1024u, 434u * 2048u};

        for (size_t count : reduce_sizes)
        {
            // Include non-power-of-two fractional values so non-associative FP32 rounding
            // exposes any rank-order discrepancy immediately via memcmp across ranks.
            auto makeRankValue = [](size_t i, int r) noexcept -> float {
                const float base = static_cast<float>((i % 251u) + 1u) * 0.1f;
                const float sign = ((i + static_cast<size_t>(r)) % 3u == 0u) ? -1.0f : 1.0f;
                const volatile float scale = 1.0f + 0.37f * static_cast<float>(r);
                return sign * base * scale;
            };
            std::vector<float> buf(count);
            for (size_t i = 0; i < count; ++i)
                buf[i] = makeRankValue(i, world_rank_);

            ASSERT_TRUE(backend_->allreduce(
                buf.data(), count, CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM));

            // Compute exact ascending rank-order IEEE-754 sum (without FMA contraction).
            for (size_t i = 0; i < count; ++i)
            {
                volatile float expected = makeRankValue(i, 0);
                for (int r = 1; r < world_size_; ++r)
                {
                    const volatile float v = makeRankValue(i, r);
                    expected = expected + v;
                }
                const float expected_val = expected;
                ASSERT_EQ(std::memcmp(&buf[i], &expected_val, sizeof(float)), 0)
                    << "AllReduce 0-ULP mismatch at count=" << count << " idx=" << i
                    << " rank=" << world_rank_;
            }

            // Broadcast rank 0's raw bytes and assert bit-for-bit equality on every rank.
            std::vector<float> rank0_bits(count);
            if (world_rank_ == 0)
                rank0_bits = buf;
            ASSERT_EQ(MPI_Bcast(rank0_bits.data(), static_cast<int>(count * sizeof(float)),
                                MPI_BYTE, 0, MPI_COMM_WORLD), MPI_SUCCESS);
            ASSERT_EQ(std::memcmp(buf.data(), rank0_bits.data(), count * sizeof(float)), 0)
                << "Cross-rank bit-exact parity violated at count=" << count
                << " rank=" << world_rank_;
        }

        // Byte-exact INT8 AllGather simulating fixed-head-sharded PLE row exchange
        constexpr size_t kBytesPerRank = 8u * 1024u;
        std::vector<int8_t> send_bytes(kBytesPerRank);
        for (size_t i = 0; i < kBytesPerRank; ++i)
        {
            send_bytes[i] = static_cast<int8_t>((world_rank_ * 37 + static_cast<int>(i * 13)) & 0x7F);
        }
        std::vector<int8_t> recv_bytes(kBytesPerRank * static_cast<size_t>(world_size_), 0);

        ASSERT_TRUE(backend_->allgather(
            send_bytes.data(), recv_bytes.data(), kBytesPerRank, CollectiveDataType::INT8));

        for (int r = 0; r < world_size_; ++r)
        {
            for (size_t i = 0; i < kBytesPerRank; ++i)
            {
                const int8_t expected = static_cast<int8_t>((r * 37 + static_cast<int>(i * 13)) & 0x7F);
                EXPECT_EQ(recv_bytes[static_cast<size_t>(r) * kBytesPerRank + i], expected)
                    << "AllGather byte mismatch for rank=" << r << " offset=" << i;
            }
        }
    }

    TEST_F(Test__UPIBackendMPI, ModelFileScatterTransfersMissingSplitAndHitsCacheOnSecondPass)
    {
        namespace fs = std::filesystem;

        // Broadcast a unique base temp directory from rank 0 so all ranks agree on paths.
        std::string base_dir;
        if (world_rank_ == 0)
        {
            base_dir = (fs::temp_directory_path() /
                        ("llaminar_scatter_mpi_test_" + std::to_string(::getpid())))
                           .string();
            std::error_code ec;
            fs::remove_all(base_dir, ec);
            fs::create_directories(fs::path(base_dir) / "root");
        }
        uint32_t dir_len = static_cast<uint32_t>(base_dir.size());
        ASSERT_EQ(MPI_Bcast(&dir_len, 1, MPI_UINT32_T, 0, MPI_COMM_WORLD), MPI_SUCCESS);
        if (world_rank_ != 0) base_dir.resize(dir_len);
        ASSERT_EQ(MPI_Bcast(base_dir.data(), static_cast<int>(dir_len), MPI_CHAR, 0, MPI_COMM_WORLD), MPI_SUCCESS);

        const fs::path root_split1 = fs::path(base_dir) / "root" / "toy-00001-of-00002.gguf";
        const fs::path root_split2 = fs::path(base_dir) / "root" / "toy-00002-of-00002.gguf";
        // Split 1 > 2 MiB exercises pipelined 1 MiB sub-chunk fanout (P=2,3) and chain (P>=4).
        constexpr size_t kSplit1Size = 2u * 1024u * 1024u + 131u * 1024u + 37u;
        constexpr size_t kSplit2Size = 160u * 1024u + 19u;

        std::vector<uint8_t> split1_bytes(kSplit1Size);
        std::vector<uint8_t> split2_bytes(kSplit2Size);
        for (size_t i = 0; i < kSplit1Size; ++i)
            split1_bytes[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
        for (size_t i = 0; i < kSplit2Size; ++i)
            split2_bytes[i] = static_cast<uint8_t>((i * 53u + 11u) & 0xFFu);

        if (world_rank_ == 0)
        {
            std::ofstream f1(root_split1, std::ios::binary);
            ASSERT_TRUE(f1.good());
            f1.write(reinterpret_cast<const char *>(split1_bytes.data()),
                     static_cast<std::streamsize>(split1_bytes.size()));
            std::ofstream f2(root_split2, std::ios::binary);
            ASSERT_TRUE(f2.good());
            f2.write(reinterpret_cast<const char *>(split2_bytes.data()),
                     static_cast<std::streamsize>(split2_bytes.size()));
        }
        ASSERT_EQ(MPI_Barrier(MPI_COMM_WORLD), MPI_SUCCESS);

        ModelFileScatter::clearLocalPathMappings();
        ModelFileScatterOptions opts;
        opts.enabled = true;
        opts.split_by_shared_memory = false;
        opts.force_cache_dir_on_peers = true;
        opts.chunk_bytes = 2u * 1024u * 1024u;
        opts.cache_dir = (fs::path(base_dir) / ("peer_cache_rank_" + std::to_string(world_rank_))).string();

        // Pass 1: peer caches are empty -> both splits must be streamed atomically.
        std::string model_path = root_split1.string();
        std::string mmproj_path;
        std::string predictor_path;
        const auto s1 = ModelFileScatter::ensureLocalModelFiles(
            MPI_COMM_WORLD, model_path, mmproj_path, predictor_path, opts);
        EXPECT_TRUE(s1.ran);
        EXPECT_EQ(s1.files_checked, 2u);
        EXPECT_EQ(s1.files_transferred, 2u);
        EXPECT_EQ(s1.bytes_transferred, kSplit1Size + kSplit2Size);

        if (world_rank_ == 0)
        {
            EXPECT_EQ(model_path, root_split1.string());
        }
        else
        {
            EXPECT_NE(model_path, root_split1.string());
            EXPECT_EQ(ModelFileScatter::resolveLocalPath(root_split1.string()), model_path);
            const std::string local_split2 = ModelFileScatter::resolveLocalPath(root_split2.string());
            EXPECT_NE(local_split2, root_split2.string());

            auto readAll = [](const std::string &p) {
                std::ifstream in(p, std::ios::binary);
                return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                            std::istreambuf_iterator<char>());
            };
            EXPECT_EQ(readAll(model_path), split1_bytes);
            EXPECT_EQ(readAll(local_split2), split2_bytes);
        }

        // Pass 2: peer caches now hold verified files -> 0 files and 0 bytes transferred.
        std::string model_path2 = root_split1.string();
        const auto s2 = ModelFileScatter::ensureLocalModelFiles(
            MPI_COMM_WORLD, model_path2, mmproj_path, predictor_path, opts);
        EXPECT_TRUE(s2.ran);
        EXPECT_EQ(s2.files_checked, 2u);
        EXPECT_EQ(s2.files_transferred, 0u);
        EXPECT_EQ(s2.bytes_transferred, 0u);
        EXPECT_EQ(model_path2, model_path);

        // Pass 3: corrupt tail of split 2 on rank 1 -> only split 2 is retransmitted and repaired.
        if (world_rank_ == 1)
        {
            const std::string local_split2 = ModelFileScatter::resolveLocalPath(root_split2.string());
            std::fstream f(local_split2, std::ios::in | std::ios::out | std::ios::binary);
            ASSERT_TRUE(f.good());
            f.seekp(-1, std::ios::end);
            char flipped = static_cast<char>(split2_bytes.back() ^ 0xFFu);
            f.write(&flipped, 1);
            f.flush();
        }
        ASSERT_EQ(MPI_Barrier(MPI_COMM_WORLD), MPI_SUCCESS);

        std::string model_path3 = root_split1.string();
        const auto s3 = ModelFileScatter::ensureLocalModelFiles(
            MPI_COMM_WORLD, model_path3, mmproj_path, predictor_path, opts);
        EXPECT_TRUE(s3.ran);
        EXPECT_EQ(s3.files_checked, 2u);
        if (world_rank_ == 0 || world_rank_ == 1)
        {
            EXPECT_EQ(s3.files_transferred, 1u);
            EXPECT_EQ(s3.bytes_transferred, kSplit2Size);
        }
        if (world_rank_ == 1)
        {
            const std::string local_split2 = ModelFileScatter::resolveLocalPath(root_split2.string());
            std::ifstream in(local_split2, std::ios::binary);
            std::vector<uint8_t> repaired((std::istreambuf_iterator<char>(in)),
                                          std::istreambuf_iterator<char>());
            EXPECT_EQ(repaired, split2_bytes);
        }

        ModelFileScatter::clearLocalPathMappings();
        ASSERT_EQ(MPI_Barrier(MPI_COMM_WORLD), MPI_SUCCESS);
        if (world_rank_ == 0)
        {
            std::error_code ec;
            fs::remove_all(base_dir, ec);
        }
    }

    TEST_F(Test__UPIBackendMPI, AllReduceFP32HalfWirePrecision_BitExactParityOverflowSafetyAndAllgatherv)
    {
        if (world_size_ < 2)
        {
            GTEST_SKIP() << "Requires at least 2 MPI ranks";
        }
        ASSERT_NE(backend_, nullptr);

        // 1. FP16 and BF16 wire precision across tail, medium, and >2 MiB pipelined sizes.
        for (const CollectiveDataType wire_dtype : {CollectiveDataType::FLOAT16, CollectiveDataType::BFLOAT16})
        {
            const float rel_tol = (wire_dtype == CollectiveDataType::FLOAT16) ? 2.5e-3f : 1.5e-2f;
            for (const size_t count : {size_t{37}, size_t{4097}, size_t{1100000}})
            {
                std::vector<float> buf(count);
                for (size_t i = 0; i < count; ++i)
                {
                    const float base = static_cast<float>((static_cast<int>(i % 97) - 48)) * 0.125f;
                    buf[i] = base + static_cast<float>(world_rank_ + 1) * 0.375f;
                }
                // Inject overflow-free sum stress (each rank = 40000 -> sum = 40000*P > 65504 in FP32)
                // and outlier clamping stress (100000 clamps cleanly in FP16 without Inf/NaN).
                buf[0] = 40000.0f;
                buf[1] = -40000.0f;
                buf[2] = 100000.0f;
                buf[3] = -100000.0f;

                ASSERT_TRUE(backend_->allreduceFP32WithWirePrecision(
                    buf.data(), count, wire_dtype, CollectiveOp::ALLREDUCE_SUM));

                // 0-ULP bit-exact cross-rank agreement: compare every rank's FP32 result against rank 0.
                std::vector<float> rank0_ref(count);
                if (world_rank_ == 0)
                    rank0_ref = buf;
                ASSERT_EQ(MPI_Bcast(rank0_ref.data(), static_cast<int>(count), MPI_FLOAT, 0, MPI_COMM_WORLD),
                          MPI_SUCCESS);
                ASSERT_EQ(std::memcmp(buf.data(), rank0_ref.data(), count * sizeof(float)), 0)
                    << "0-ULP cross-rank mismatch for wire_dtype=" << static_cast<int>(wire_dtype)
                    << " count=" << count;

                // Overflow-free FP32 accumulation check: 40000 * P must stay finite within 1 wire-ULP/rank.
                const float large_tol = (wire_dtype == CollectiveDataType::FLOAT16 ? 32.0f : 256.0f) *
                                        static_cast<float>(world_size_);
                EXPECT_NEAR(buf[0], 40000.0f * static_cast<float>(world_size_), large_tol);
                EXPECT_NEAR(buf[1], -40000.0f * static_cast<float>(world_size_), large_tol);
                EXPECT_TRUE(std::isfinite(buf[2]));
                EXPECT_TRUE(std::isfinite(buf[3]));
                if (wire_dtype == CollectiveDataType::FLOAT16)
                {
                    EXPECT_FLOAT_EQ(buf[2], 65504.0f * static_cast<float>(world_size_));
                    EXPECT_FLOAT_EQ(buf[3], -65504.0f * static_cast<float>(world_size_));
                }
                else
                {
                    EXPECT_NEAR(buf[2], 100000.0f * static_cast<float>(world_size_), 1024.0f * world_size_);
                    EXPECT_NEAR(buf[3], -100000.0f * static_cast<float>(world_size_), 1024.0f * world_size_);
                }

                // Accuracy check on normal activation entries.
                const size_t check_n = std::min(count, size_t{256});
                for (size_t i = 4; i < check_n; ++i)
                {
                    const float base = static_cast<float>((static_cast<int>(i % 97) - 48)) * 0.125f;
                    float exact = 0.0f;
                    for (int r = 0; r < world_size_; ++r)
                        exact += base + static_cast<float>(r + 1) * 0.375f;
                    EXPECT_NEAR(buf[i], exact, std::max(1e-2f, std::abs(exact) * rel_tol));
                }
            }
        }

        // 2. Native half-precision allreduce (FP16 & BF16) bit-exact rank agreement.
        for (const CollectiveDataType dtype : {CollectiveDataType::FLOAT16, CollectiveDataType::BFLOAT16})
        {
            constexpr size_t kHalfCount = 1031;
            std::vector<uint16_t> hbuf(kHalfCount);
            // 0x3C00 = 1.0 in FP16, 0x3F80 = 1.0 in BF16.
            const uint16_t one_bits = (dtype == CollectiveDataType::FLOAT16) ? 0x3C00u : 0x3F80u;
            std::fill(hbuf.begin(), hbuf.end(), one_bits);
            ASSERT_TRUE(backend_->allreduce(hbuf.data(), kHalfCount, dtype, CollectiveOp::ALLREDUCE_SUM));

            std::vector<uint16_t> ref(kHalfCount);
            if (world_rank_ == 0)
                ref = hbuf;
            ASSERT_EQ(MPI_Bcast(ref.data(), static_cast<int>(kHalfCount), MPI_UINT16_T, 0, MPI_COMM_WORLD),
                      MPI_SUCCESS);
            EXPECT_EQ(hbuf, ref);
        }

        // 3. Multi-rank (2..4) 1-hop direct P2P allgatherv with uneven per-rank counts.
        std::vector<int> recv_counts(static_cast<size_t>(world_size_), 0);
        std::vector<int> displs(static_cast<size_t>(world_size_), 0);
        int total_elems = 0;
        for (int r = 0; r < world_size_; ++r)
        {
            recv_counts[static_cast<size_t>(r)] = (r + 1) * 137;
            displs[static_cast<size_t>(r)] = total_elems;
            total_elems += recv_counts[static_cast<size_t>(r)];
        }
        const size_t my_count = static_cast<size_t>(recv_counts[static_cast<size_t>(world_rank_)]);
        std::vector<float> send_v(my_count);
        for (size_t i = 0; i < my_count; ++i)
            send_v[i] = static_cast<float>(world_rank_ * 10000 + static_cast<int>(i));
        std::vector<float> recv_v(static_cast<size_t>(total_elems), -1.0f);
        ASSERT_TRUE(backend_->allgatherv(
            send_v.data(), my_count, recv_v.data(), recv_counts, displs, CollectiveDataType::FLOAT32));
        for (int r = 0; r < world_size_; ++r)
        {
            const int cnt = recv_counts[static_cast<size_t>(r)];
            const int off = displs[static_cast<size_t>(r)];
            for (int i = 0; i < cnt; ++i)
                EXPECT_FLOAT_EQ(recv_v[static_cast<size_t>(off + i)], static_cast<float>(r * 10000 + i));
        }
    }

} // namespace llaminar2::test
