/**
 * @file Perf__RCCLAllreduceLatency.cpp
 * @brief Performance benchmark: RCCL allreduce minimum latency for small transfers
 *
 * **Motivation**: In local TP for Qwen2.5-7B decode, each allreduce transfers
 * ~14 KB (3584 floats = 1 token × d_model). There are 56 allreduce calls per
 * decode step (28 layers × 2: Wo + FFN down). The minimum achievable allreduce
 * latency directly bounds TP efficiency.
 *
 * **What this measures**:
 *   1. Raw RCCL ncclAllReduce() latency for various message sizes (256B → 1MB)
 *   2. Impact of NCCL environment tuning variables:
 *      - NCCL_MIN_NCHANNELS / NCCL_MAX_NCHANNELS (channel count)
 *      - NCCL_BUFFSIZE (internal ring buffer)
 *      - NCCL_PROTO (LL, LL128, Simple)
 *      - NCCL_ALGO (Ring, Tree, CollNet)
 *      - NCCL_P2P_LEVEL / NCCL_P2P_DISABLE
 *   3. On-stream vs dedicated-stream allreduce
 *   4. Multi-allreduce pipelining (ncclGroupStart/End batching)
 *   5. Comparison to llaminar's actual allreduce path
 *   6. Captured P4/H2560/M1 all-gather plus canonical ascending-rank FP32 sum
 *
 * **Target hardware**: AMD MI50 (gfx906), explicit two/four-device controls.
 * Device admission uses the same configured RCCL dependency as production.
 *
 * @author GitHub Copilot
 * @date February 2026
 */

#include <gtest/gtest.h>
#include "../utils/PeerPushReplayValues.h"

#ifdef HAVE_ROCM
#include <hip/hip_runtime.h>
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <barrier>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <thread>

#include "fort.hpp"

// ============================================================================
// RCCL Allreduce Latency Benchmark
// ============================================================================

#ifdef HAVE_ROCM

// We use the dynamic loader consistent with the rest of the codebase
#include "collective/backends/RCCLDynamicLoader.h"
#include "kernels/common/ColumnShardAssemblyKernels.h"
#include "kernels/common/TPRankOrderedReductionKernels.h"
#include "collective/PeerPushReduction.h"
#ifdef LLAMINAR_RCCL_NATIVE_REPLAY_OWNER
#include "collective/LocalTPContext.h"
#include "planning/CollectiveMemoryEstimator.h"
#endif
#include "collective/backends/ROCmPeerPushResources.h"
#ifdef LLAMINAR_RCCL_NATIVE_REPLAY_OWNER
#include "../utils/OriginalPeerPushReplayPlacement.h"
#include <iostream>
#endif
namespace rccl = llaminar2::rccl_dynamic;

#define HIP_CHECK(call)                                                               \
    do                                                                                \
    {                                                                                 \
        hipError_t err = (call);                                                      \
        EXPECT_EQ(err, hipSuccess) << #call << " failed: " << hipGetErrorString(err); \
    } while (0)

#define RCCL_CHECK(call)                                                                        \
    do                                                                                          \
    {                                                                                           \
        rccl::ncclResult_t r = (call);                                                          \
        EXPECT_EQ(r, rccl::ncclSuccess) << #call << " failed: " << rccl::ncclGetErrorString(r); \
    } while (0)

namespace
{

    // ============================================================================
    // Timing Utilities
    // ============================================================================

    struct LatencyResult
    {
        double mean_us = 0.0;
        double median_us = 0.0;
        double p5_us = 0.0;  // 5th percentile
        double p95_us = 0.0; // 95th percentile
        double min_us = 0.0;
        double max_us = 0.0;
        double stddev_us = 0.0;
        int iterations = 0;
        size_t bytes = 0;
        std::string label;
    };

    LatencyResult computeStats(std::vector<double> &samples, size_t bytes, const std::string &label)
    {
        LatencyResult r;
        r.iterations = static_cast<int>(samples.size());
        r.bytes = bytes;
        r.label = label;
        if (samples.empty())
            return r;

        std::sort(samples.begin(), samples.end());
        r.min_us = samples.front();
        r.max_us = samples.back();
        r.median_us = samples[samples.size() / 2];
        r.p5_us = samples[static_cast<size_t>(samples.size() * 0.05)];
        r.p95_us = samples[static_cast<size_t>(samples.size() * 0.95)];
        r.mean_us = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();

        double var = 0.0;
        for (double s : samples)
        {
            double d = s - r.mean_us;
            var += d * d;
        }
        r.stddev_us = std::sqrt(var / samples.size());
        return r;
    }

    // ============================================================================
    // Benchmark Parameters
    // ============================================================================

    constexpr int WARMUP_ITERS = 200; // Extra warmup for RCCL (first calls are slow)
    constexpr int BENCH_ITERS = 1000; // Enough iterations for stable percentiles

    // Message sizes to test — covering both decode (14 KB) and prefill (~8.5 MB)
    // 14336 bytes = 3584 floats = Qwen2.5-7B hidden_dim × sizeof(float) ← DECODE
    // 8553472 bytes = 2138368 floats = 596 × 3584 × sizeof(float) ← PREFILL (596 tokens)
    const std::vector<size_t> MESSAGE_SIZES_BYTES = {
        256,     // 64 floats — tiny
        1024,    // 256 floats
        4096,    // 1024 floats — 1 KB
        14336,   // 3584 floats — Qwen2.5-7B d_model ← DECODE TARGET
        16384,   // 4096 floats — power of 2
        32768,   // 8192 floats
        65536,   // 16384 floats — 64 KB
        131072,  // 32768 floats — 128 KB
        524288,  // 131072 floats — 512 KB
        1048576, // 262144 floats — 1 MB
        2097152, // 524288 floats — 2 MB
        4194304, // 1048576 floats — 4 MB
        8553472, // 2138368 floats — 8.5 MB ← PREFILL TARGET (596 × 3584)
    };

    // ============================================================================
    // RCCL Environment Tuning Configurations
    // ============================================================================

    struct RCCLConfig
    {
        std::string name;
        std::map<std::string, std::string> env_vars;
    };

    // NOTE: These env vars must be set BEFORE rccl is loaded (it reads at load time).
    // For configurations that require different env vars, we can only test the one
    // that was set before the library loaded. So we test "live" configs by setting
    // env vars before the first RCCL call in this process.
    //
    // For a full exploration, the test prints the current NCCL_* env so the user
    // can re-run with different settings.

    // ============================================================================
    // Test Fixture
    // ============================================================================

    /** @brief Keep unchanged-dependency timing separate from candidate replay qualification. */
    enum class RankOrderedReplayMode { Functional, MixedPrefill, Abort, PairedTiming, ControlTiming, ControlProfile, FusedProfile };

    class Perf__RCCLAllreduceLatency : public ::testing::Test
    {
    protected:
        // Per-device resources
        struct DeviceState
        {
            int ordinal = -1;
            float *d_buffer = nullptr;
            hipStream_t stream = nullptr;
            hipEvent_t start_event = nullptr;
            hipEvent_t stop_event = nullptr;
        };

        std::vector<DeviceState> devices_;
        std::vector<rccl::ncclComm_t> comms_;
        int num_devices_ = 0;
        bool initialized_ = false;
        bool inactive_owner_ = false; ///< Original discovery rank with no selected native participants.

        /**
         * @brief Share retained native-operation replay without mixing profiler candidates.
         * @param mode Functional, unprofiled timing, or one explicit profiler arm.
         * @param profileRows Positive exact row count for profiler modes; zero otherwise.
         * @param tinyPush Select the retained peer-push kernel with its production storage owner.
         */
        void runRankOrderedReplay(RankOrderedReplayMode mode, int profileRows = 0, bool tinyPush = false);

#ifdef LLAMINAR_RCCL_NATIVE_REPLAY_OWNER
        /** @brief Capture, retire and reattach the native program under two real model PMAs. */
        void replayOwnerReplacement(llaminar2::RankOrderedQuotePolicy quote_policy);
#endif
        static constexpr std::size_t ownerReplacementColumns = 33;

        // Maximum buffer size covers Ornith's canonical prefill publication:
        // 512 rows × (top-8 routes + four shared rank banks) × 2048 FP32.
        // Keeping this exact production geometry in the harness prevents a
        // small-message tuning result from being mistaken for the bandwidth-
        // dominated collective that bounds the real four-card model.
        static constexpr size_t MAX_BUFFER_BYTES = 64 * 1024 * 1024;
        static constexpr size_t MAX_BUFFER_FLOATS = MAX_BUFFER_BYTES / sizeof(float);

        /** @brief Admit native resources and select one immutable dependency per process. */
        void SetUp() override
        {
            // Detect available ROCm devices
            int device_count = 0;
            hipError_t err = hipGetDeviceCount(&device_count);
#ifdef LLAMINAR_RCCL_NATIVE_REPLAY_OWNER
            ASSERT_EQ(err, hipSuccess);
            ASSERT_GE(device_count, 2) << "Selected peer-push qualification requires two ROCm devices";
#else
            if (err != hipSuccess || device_count < 2)
            {
                GTEST_SKIP() << "Need at least 2 ROCm GPUs for allreduce benchmark (found "
                             << device_count << ")";
                return;
            }
#endif

            // Keep the historical two-device default, while allowing a focused
            // topology measurement to include every participant in a larger
            // homogeneous domain without baking that host's shape into the test.
            num_devices_ = 2;
            if (const char *requested =
                    std::getenv("LLAMINAR_RCCL_PERF_DEVICE_COUNT"))
            {
                char *end = nullptr;
                const long parsed = std::strtol(requested, &end, 10);
                ASSERT_TRUE(end && end != requested && *end == '\0')
                    << "LLAMINAR_RCCL_PERF_DEVICE_COUNT must be an integer";
                ASSERT_GT(parsed, 1);
                ASSERT_LE(parsed, device_count);
                num_devices_ = static_cast<int>(parsed);
            }

            const std::string_view test_name = ::testing::UnitTest::GetInstance()->current_test_info()->name();
            const bool ownerReplacement = test_name == "PeerPushCapturedOwnerReplacement" ||
                                          test_name == "PeerPushAutomaticOwnerReplacement";
            devices_.resize(num_devices_);
#ifdef LLAMINAR_RCCL_NATIVE_REPLAY_OWNER
            // The integration owner discovers the original MPI world. Select
            // a real complete peer group without changing that world's ranks,
            // CPU binding or visible physical inventory.
            const auto selected = llaminar2::test::originalPeerPushReplayDevices(
                std::size_t(num_devices_), llaminar2::DeviceType::ROCm,
                test_name == "PeerPushAutomaticOwnerReplacement" ? "gfx906" : "");
            if (selected.empty())
            {
                inactive_owner_ = true;
                devices_.clear();
                return; // Idle original ranks remain represented through MPI shutdown.
            }
            ASSERT_EQ(selected.size(), std::size_t(num_devices_));
            for (int i = 0; i < num_devices_; ++i) devices_[i].ordinal = selected[i];
#else
            for (int i = 0; i < num_devices_; ++i) devices_[i].ordinal = i;
#endif

            // Print current NCCL environment for reference
            printCurrentNCCLEnv();

            ASSERT_TRUE(rccl::load()) << "Failed to load RCCL: " << rccl::getLastError();

            if (!ownerReplacement)
                ASSERT_NO_FATAL_FAILURE(enableP2P());

            // Allocate per-device resources
            for (int i = 0; i < num_devices_; ++i)
            {
                HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                HIP_CHECK(hipMalloc(&devices_[i].d_buffer, ownerReplacement ? (num_devices_ + 2) * ownerReplacementColumns * sizeof(float) : MAX_BUFFER_BYTES));
                HIP_CHECK(hipStreamCreateWithFlags(&devices_[i].stream, hipStreamNonBlocking));
                HIP_CHECK(hipEventCreateWithFlags(&devices_[i].start_event, hipEventDefault));
                HIP_CHECK(hipEventCreateWithFlags(&devices_[i].stop_event, hipEventDefault));

                if (ownerReplacement) continue; // This replay seeds only its exact host fixture inputs.
                // Initialize buffer with device index (so allreduce produces known result)
                std::vector<float> host_data(MAX_BUFFER_FLOATS, static_cast<float>(i + 1));
                HIP_CHECK(hipMemcpy(devices_[i].d_buffer, host_data.data(),
                                    MAX_BUFFER_BYTES, hipMemcpyHostToDevice));
            }

            // The owner-replacement fixture creates its communicator only
            // through LocalTP, using the same original hardware discovery.
            if (ownerReplacement)
            {
                initialized_ = true;
                return;
            }
            // Initialize RCCL communicators
            initRCCL();

            // Heavy warmup: run several hundred allreduces to ensure RCCL internal
            // state is fully warmed (first ~10 calls have elevated latency)
            warmupRCCL();

            initialized_ = true;
        }

        void TearDown() override
        {
            // Destroy communicators
            for (auto &comm : comms_)
            {
                if (comm)
                {
                    (void)rccl::ncclCommDestroy(comm);
                }
            }
            comms_.clear();

            // Free device resources
            for (auto &dev : devices_)
            {
                if (dev.stream)
                {
                    (void)hipSetDevice(dev.ordinal);
                    (void)hipStreamDestroy(dev.stream);
                }
                if (dev.start_event)
                {
                    (void)hipSetDevice(dev.ordinal);
                    (void)hipEventDestroy(dev.start_event);
                }
                if (dev.stop_event)
                {
                    (void)hipSetDevice(dev.ordinal);
                    (void)hipEventDestroy(dev.stop_event);
                }
                if (dev.d_buffer)
                {
                    (void)hipSetDevice(dev.ordinal);
                    (void)hipFree(dev.d_buffer);
                }
            }
            devices_.clear();
        }

        // -----------------------------------------------------------------------
        // Setup helpers
        // -----------------------------------------------------------------------

        void printCurrentNCCLEnv()
        {
            std::cout << "\n=== Current NCCL/RCCL Environment ===\n";
            const char *vars[] = {
                "NCCL_P2P_DISABLE", "NCCL_P2P_LEVEL", "NCCL_SHM_DISABLE",
                "NCCL_NET_GDR_LEVEL", "NCCL_BUFFSIZE", "NCCL_MIN_NCHANNELS",
                "NCCL_MAX_NCHANNELS", "NCCL_PROTO", "NCCL_ALGO",
                "NCCL_LL_THRESHOLD", "NCCL_LL128_NTHREADS",
                "NCCL_NTHREADS", "NCCL_NSOCKS_PERTHREAD",
                "NCCL_SOCKET_NTHREADS", "NCCL_DEBUG", "NCCL_DEBUG_SUBSYS",
                "NCCL_IB_DISABLE", "NCCL_CROSS_NIC",
                "RCCL_MSCCL_ENABLE", "RCCL_FORCE_ENABLE_MSCCL",
                "HSA_FORCE_FINE_GRAIN_PCIE",
                nullptr};

            for (int i = 0; vars[i]; ++i)
            {
                const char *val = std::getenv(vars[i]);
                if (val)
                {
                    std::cout << "  " << vars[i] << "=" << val << "\n";
                }
            }
            std::cout << "  (unset vars use RCCL defaults)\n\n";
        }

        void enableP2P()
        {
            for (int i = 0; i < num_devices_; ++i)
            {
                ASSERT_EQ(hipSetDevice(devices_[i].ordinal), hipSuccess);
                for (int j = 0; j < num_devices_; ++j)
                {
                    if (i != j)
                    {
                        int can_access = 0;
                        ASSERT_EQ(hipDeviceCanAccessPeer(&can_access, devices_[i].ordinal, devices_[j].ordinal), hipSuccess);
#ifdef LLAMINAR_RCCL_NATIVE_REPLAY_OWNER
                        ASSERT_TRUE(can_access) << "Original peer capability changed before fixture materialization";
#endif
                        if (can_access)
                        {
                            const auto result = hipDeviceEnablePeerAccess(devices_[j].ordinal, 0);
                            ASSERT_TRUE(result == hipSuccess || result == hipErrorPeerAccessAlreadyEnabled);
                            if (result == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
                        }
                        else
                        {
                            std::cout << "  WARNING: P2P not available GPU " << i << " -> GPU " << j << "\n";
                        }
                    }
                }
            }
        }

        void initRCCL()
        {
            comms_.resize(num_devices_);
            std::vector<int> ordinals;
            for (const auto &device : devices_) ordinals.push_back(device.ordinal);
            // Match production's completed original local clique. Native cost
            // policies authenticated by InitAll must also apply in this probe;
            // several individually initialized ranks cannot certify that policy.
            RCCL_CHECK(rccl::ncclCommInitAll(comms_.data(),num_devices_,ordinals.data()));

            // Sync all devices after init
            for (int i = 0; i < num_devices_; ++i)
            {
                HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                HIP_CHECK(hipDeviceSynchronize());
            }
        }

        void warmupRCCL()
        {
            // Run 200 allreduces to fully warm RCCL internals
            size_t count = 3584; // Our target size
            for (int iter = 0; iter < WARMUP_ITERS; ++iter)
            {
                RCCL_CHECK(rccl::ncclGroupStart());
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    RCCL_CHECK(rccl::ncclAllReduce(
                        devices_[i].d_buffer, devices_[i].d_buffer, count,
                        rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                }
                RCCL_CHECK(rccl::ncclGroupEnd());

                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }
            }
        }

        // -----------------------------------------------------------------------
        // Core benchmark: Single allreduce latency (host-timed)
        // -----------------------------------------------------------------------
        LatencyResult benchAllreduceHostTimed(size_t num_floats, const std::string &label)
        {
            size_t bytes = num_floats * sizeof(float);
            std::vector<double> samples;
            samples.reserve(BENCH_ITERS);

            for (int iter = 0; iter < BENCH_ITERS; ++iter)
            {
                // Sync all streams before timing
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t0 = std::chrono::high_resolution_clock::now();

                // Launch allreduce across all devices
                RCCL_CHECK(rccl::ncclGroupStart());
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    RCCL_CHECK(rccl::ncclAllReduce(
                        devices_[i].d_buffer, devices_[i].d_buffer, num_floats,
                        rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                }
                RCCL_CHECK(rccl::ncclGroupEnd());

                // Wait for completion on all devices
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t1 = std::chrono::high_resolution_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                samples.push_back(us);
            }

            return computeStats(samples, bytes, label);
        }

        // -----------------------------------------------------------------------
        // Core benchmark: Single allreduce latency (GPU event-timed)
        // -----------------------------------------------------------------------
        LatencyResult benchAllreduceGPUTimed(size_t num_floats, const std::string &label)
        {
            size_t bytes = num_floats * sizeof(float);
            std::vector<double> samples;
            samples.reserve(BENCH_ITERS);

            // Use device 0's events for timing (GPU-side timing, more accurate)
            for (int iter = 0; iter < BENCH_ITERS; ++iter)
            {
                // Sync all streams
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                // Record start on device 0's stream
                HIP_CHECK(hipSetDevice(devices_[0].ordinal));
                HIP_CHECK(hipEventRecord(devices_[0].start_event, devices_[0].stream));

                // Launch allreduce
                RCCL_CHECK(rccl::ncclGroupStart());
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    RCCL_CHECK(rccl::ncclAllReduce(
                        devices_[i].d_buffer, devices_[i].d_buffer, num_floats,
                        rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                }
                RCCL_CHECK(rccl::ncclGroupEnd());

                // Wait for all devices to complete, then record stop on device 0
                for (int i = 1; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }
                HIP_CHECK(hipSetDevice(devices_[0].ordinal));
                HIP_CHECK(hipEventRecord(devices_[0].stop_event, devices_[0].stream));
                HIP_CHECK(hipEventSynchronize(devices_[0].stop_event));

                float ms = 0.0f;
                HIP_CHECK(hipEventElapsedTime(&ms, devices_[0].start_event, devices_[0].stop_event));
                samples.push_back(static_cast<double>(ms) * 1000.0); // convert to µs
            }

            return computeStats(samples, bytes, label);
        }

        /**
         * @brief Measure a rooted domain reduction, optionally followed by one
         * pinned-host publication on the root's exact stream.
         *
         * This models the alternative ExpertOverlay return topology: participant
         * outputs are combined inside a homogeneous domain and only the root
         * crosses the heterogeneous boundary. Synchronization brackets samples
         * in this isolated harness; it is not part of the proposed captured
         * production transaction.
         */
        LatencyResult benchReduceRootHostTimed(
            size_t num_floats,
            bool publish_to_host,
            const std::string &label)
        {
            constexpr int ROOT = 0;
            constexpr int CANDIDATE_WARMUP_ITERS = 40;
            constexpr int CANDIDATE_BENCH_ITERS = 200;
            const size_t bytes = num_floats * sizeof(float);
            float *root_result = nullptr;
            float *host_result = nullptr;

            HIP_CHECK(hipSetDevice(devices_[ROOT].ordinal));
            HIP_CHECK(hipMalloc(&root_result, bytes));
            if (publish_to_host)
                HIP_CHECK(hipHostMalloc(&host_result, bytes, hipHostMallocDefault));

            // A zero payload has a deterministic exact oracle without changing
            // RCCL's byte traffic or transport selection.
            for (int i = 0; i < num_devices_; ++i)
            {
                HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                HIP_CHECK(hipMemsetAsync(
                    devices_[i].d_buffer, 0, bytes, devices_[i].stream));
                HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
            }

            const auto submit = [&]
            {
                RCCL_CHECK(rccl::ncclGroupStart());
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    void *receive = i == ROOT
                                        ? static_cast<void *>(root_result)
                                        : static_cast<void *>(devices_[i].d_buffer);
                    RCCL_CHECK(rccl::ncclReduce(
                        devices_[i].d_buffer, receive, num_floats,
                        rccl::ncclFloat, rccl::ncclSum, ROOT,
                        comms_[i], devices_[i].stream));
                }
                RCCL_CHECK(rccl::ncclGroupEnd());
                if (publish_to_host)
                {
                    HIP_CHECK(hipSetDevice(devices_[ROOT].ordinal));
                    HIP_CHECK(hipMemcpyAsync(
                        host_result, root_result, bytes, hipMemcpyDeviceToHost,
                        devices_[ROOT].stream));
                }
            };
            const auto synchronize = [&]
            {
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }
            };

            for (int iteration = 0;
                 iteration < CANDIDATE_WARMUP_ITERS; ++iteration)
            {
                submit();
                synchronize();
            }

            std::vector<double> samples;
            samples.reserve(CANDIDATE_BENCH_ITERS);
            for (int iteration = 0;
                 iteration < CANDIDATE_BENCH_ITERS; ++iteration)
            {
                synchronize();
                const auto begin = std::chrono::high_resolution_clock::now();
                submit();
                synchronize();
                const auto end = std::chrono::high_resolution_clock::now();
                samples.push_back(
                    std::chrono::duration<double, std::micro>(end - begin)
                        .count());
            }

            if (!publish_to_host)
            {
                HIP_CHECK(hipSetDevice(devices_[ROOT].ordinal));
                HIP_CHECK(hipHostMalloc(
                    &host_result, bytes, hipHostMallocDefault));
                HIP_CHECK(hipMemcpy(
                    host_result, root_result, bytes, hipMemcpyDeviceToHost));
            }
            EXPECT_NE(host_result, nullptr);
            if (host_result)
            {
                const auto mismatch = std::find_if(
                    host_result,
                    host_result + num_floats,
                    [](float value)
                    {
                        return value != 0.0f;
                    });
                EXPECT_EQ(mismatch, host_result + num_floats)
                    << "Rooted RCCL output first differs at element "
                    << static_cast<std::size_t>(mismatch - host_result);
            }

            HIP_CHECK(hipSetDevice(devices_[ROOT].ordinal));
            HIP_CHECK(hipFree(root_result));
            HIP_CHECK(hipHostFree(host_result));
            return computeStats(samples, bytes, label);
        }

        // -----------------------------------------------------------------------
        // Benchmark: Single allreduce without ncclGroupStart/End
        // (tests whether grouping adds overhead for 2-device case)
        // -----------------------------------------------------------------------
        LatencyResult benchAllreduceNoGroup(size_t num_floats, const std::string &label)
        {
            size_t bytes = num_floats * sizeof(float);
            std::vector<double> samples;
            samples.reserve(BENCH_ITERS);

            for (int iter = 0; iter < BENCH_ITERS; ++iter)
            {
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t0 = std::chrono::high_resolution_clock::now();

                // Launch allreduce WITHOUT group — each device issues independently
                // For 2 devices, RCCL should handle this fine
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    RCCL_CHECK(rccl::ncclAllReduce(
                        devices_[i].d_buffer, devices_[i].d_buffer, num_floats,
                        rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                }

                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t1 = std::chrono::high_resolution_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                samples.push_back(us);
            }

            return computeStats(samples, bytes, label);
        }

        // -----------------------------------------------------------------------
        // Benchmark: Batched N allreduces in a single ncclGroupStart/End
        // (simulates what a fused layer could do)
        // -----------------------------------------------------------------------
        LatencyResult benchBatchedAllreduce(size_t num_floats, int batch_count, const std::string &label)
        {
            size_t bytes = num_floats * sizeof(float);
            std::vector<double> samples;
            samples.reserve(BENCH_ITERS);

            for (int iter = 0; iter < BENCH_ITERS; ++iter)
            {
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t0 = std::chrono::high_resolution_clock::now();

                // Batch multiple allreduces into one group call
                RCCL_CHECK(rccl::ncclGroupStart());
                for (int b = 0; b < batch_count; ++b)
                {
                    for (int i = 0; i < num_devices_; ++i)
                    {
                        HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                        RCCL_CHECK(rccl::ncclAllReduce(
                            devices_[i].d_buffer, devices_[i].d_buffer, num_floats,
                            rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                    }
                }
                RCCL_CHECK(rccl::ncclGroupEnd());

                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t1 = std::chrono::high_resolution_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                samples.push_back(us);
            }

            return computeStats(samples, bytes, label);
        }

        // -----------------------------------------------------------------------
        // Table rendering
        // -----------------------------------------------------------------------

        void renderLatencyTable(const std::string &title, const std::vector<LatencyResult> &results)
        {
            fort::utf8_table table;
            table.set_border_style(FT_DOUBLE2_STYLE);

            // Title
            table << fort::header << title << "" << "" << "" << "" << "" << "" << "" << fort::endr;

            // Header row
            table << fort::header
                  << "Label"
                  << "Bytes"
                  << "Mean (us)"
                  << "Median (us)"
                  << "P5 (us)"
                  << "P95 (us)"
                  << "Min (us)"
                  << "Stddev"
                  << fort::endr;

            table.column(0).set_cell_text_align(fort::text_align::left);
            for (int c = 1; c <= 7; ++c)
            {
                table.column(c).set_cell_text_align(fort::text_align::right);
            }

            for (const auto &r : results)
            {
                char bytes_str[32], mean_str[32], med_str[32], p5_str[32], p95_str[32], min_str[32], sd_str[32];
                snprintf(bytes_str, sizeof(bytes_str), "%zu", r.bytes);
                snprintf(mean_str, sizeof(mean_str), "%.1f", r.mean_us);
                snprintf(med_str, sizeof(med_str), "%.1f", r.median_us);
                snprintf(p5_str, sizeof(p5_str), "%.1f", r.p5_us);
                snprintf(p95_str, sizeof(p95_str), "%.1f", r.p95_us);
                snprintf(min_str, sizeof(min_str), "%.1f", r.min_us);
                snprintf(sd_str, sizeof(sd_str), "%.1f", r.stddev_us);

                table << r.label << bytes_str << mean_str << med_str << p5_str << p95_str << min_str << sd_str << fort::endr;
            }

            std::cout << "\n"
                      << table.to_string() << "\n";
        }

        void renderComparisonTable(const std::string &title,
                                   const std::vector<std::pair<std::string, LatencyResult>> &rows)
        {
            fort::utf8_table table;
            table.set_border_style(FT_DOUBLE2_STYLE);

            table << fort::header << title << "" << "" << "" << "" << fort::endr;
            table << fort::header
                  << "Configuration"
                  << "Mean (us)"
                  << "Median (us)"
                  << "P5 (us)"
                  << "vs Baseline"
                  << fort::endr;

            table.column(0).set_cell_text_align(fort::text_align::left);
            for (int c = 1; c <= 4; ++c)
            {
                table.column(c).set_cell_text_align(fort::text_align::right);
            }

            double baseline_median = rows.empty() ? 1.0 : rows[0].second.median_us;

            for (const auto &[name, r] : rows)
            {
                char mean_str[32], med_str[32], p5_str[32], ratio_str[32];
                snprintf(mean_str, sizeof(mean_str), "%.1f", r.mean_us);
                snprintf(med_str, sizeof(med_str), "%.1f", r.median_us);
                snprintf(p5_str, sizeof(p5_str), "%.1f", r.p5_us);
                double ratio = r.median_us / baseline_median;
                snprintf(ratio_str, sizeof(ratio_str), "%.2fx", ratio);

                table << name << mean_str << med_str << p5_str << ratio_str << fort::endr;
            }

            std::cout << "\n"
                      << table.to_string() << "\n";
        }

        void renderImpactSummary(const LatencyResult &target_result)
        {
            // Calculate impact for 7B Qwen2.5 decode
            // 28 layers × 2 allreduces (Wo + FFN down) = 56 allreduces per decode step
            constexpr int ALLREDUCES_PER_DECODE = 56;
            constexpr double SINGLE_GPU_TOK_S = 74.81; // Baseline single-GPU decode

            double total_allreduce_us = target_result.median_us * ALLREDUCES_PER_DECODE;
            double total_allreduce_ms = total_allreduce_us / 1000.0;

            // Single GPU decode time per token
            double single_gpu_ms = 1000.0 / SINGLE_GPU_TOK_S;

            // Theoretical TP=2 time: half the compute + allreduce overhead
            double tp2_compute_ms = single_gpu_ms / 2.0;
            double tp2_total_ms = tp2_compute_ms + total_allreduce_ms;
            double tp2_tok_s = 1000.0 / tp2_total_ms;
            double tp_efficiency = tp2_tok_s / SINGLE_GPU_TOK_S * 100.0;

            fort::utf8_table table;
            table.set_border_style(FT_DOUBLE2_STYLE);

            table << fort::header << "IMPACT ANALYSIS: Qwen2.5-7B TP=2 Decode" << "" << fort::endr;
            table << fort::header << "Metric" << "Value" << fort::endr;

            table.column(0).set_cell_text_align(fort::text_align::left);
            table.column(1).set_cell_text_align(fort::text_align::right);

            char buf[64];
            snprintf(buf, sizeof(buf), "%.1f us", target_result.median_us);
            table << "Single allreduce (14 KB, median)" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%d", ALLREDUCES_PER_DECODE);
            table << "Allreduces per decode step" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f us (%.2f ms)", total_allreduce_us, total_allreduce_ms);
            table << "Total allreduce time per token" << buf << fort::endr;

            table << fort::separator;

            snprintf(buf, sizeof(buf), "%.2f ms (%.1f tok/s)", single_gpu_ms, SINGLE_GPU_TOK_S);
            table << "Single GPU decode (baseline)" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.2f ms", tp2_compute_ms);
            table << "TP=2 compute (half of single)" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.2f ms", tp2_total_ms);
            table << "TP=2 total (compute + allreduce)" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f tok/s", tp2_tok_s);
            table << "TP=2 projected throughput" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f%%", tp_efficiency);
            table << "TP efficiency (vs single GPU)" << buf << fort::endr;

            // Compute what allreduce latency would be needed for 120% efficiency
            double target_efficiency = 1.20;
            double target_tok_s = SINGLE_GPU_TOK_S * target_efficiency;
            double target_total_ms = 1000.0 / target_tok_s;
            double target_allreduce_budget_ms = target_total_ms - tp2_compute_ms;
            double target_per_allreduce_us = (target_allreduce_budget_ms * 1000.0) / ALLREDUCES_PER_DECODE;

            table << fort::separator;

            snprintf(buf, sizeof(buf), "%.1f tok/s (%.1f%% eff)", target_tok_s, target_efficiency * 100.0);
            table << "TARGET throughput" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.2f ms", target_allreduce_budget_ms);
            table << "Allreduce budget for target" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f us", target_per_allreduce_us);
            table << "Per-allreduce budget for target" << buf << fort::endr;

            // Feasibility check
            bool feasible = target_per_allreduce_us > target_result.p5_us;
            table << "Feasible with RCCL?" << (feasible ? "YES (within P5)" : "NO (below P5 floor)") << fort::endr;

            std::cout << "\n"
                      << table.to_string() << "\n";
        }

        void renderPrefillImpactSummary(const LatencyResult &prefill_result)
        {
            // Calculate impact for 7B Qwen2.5 PREFILL
            // 28 layers × 2 allreduces (Wo + FFN down) = 56 allreduces per prefill
            // Each allreduce: 596 × 3584 × 4 = 8,553,472 bytes (~8.5 MB)
            constexpr int ALLREDUCES_PER_PREFILL = 56;
            constexpr double SINGLE_GPU_PREFILL_TOK_S = 1134.63; // Measured baseline
            constexpr int PREFILL_TOKENS = 596;

            double total_allreduce_us = prefill_result.median_us * ALLREDUCES_PER_PREFILL;
            double total_allreduce_ms = total_allreduce_us / 1000.0;

            // Single GPU prefill time
            double single_gpu_ms = static_cast<double>(PREFILL_TOKENS) / SINGLE_GPU_PREFILL_TOK_S * 1000.0;

            // Theoretical TP=2: half the compute + allreduce overhead
            double tp2_compute_ms = single_gpu_ms / 2.0;
            double tp2_total_ms = tp2_compute_ms + total_allreduce_ms;
            double tp2_tok_s = static_cast<double>(PREFILL_TOKENS) / tp2_total_ms * 1000.0;
            double tp_efficiency = tp2_tok_s / SINGLE_GPU_PREFILL_TOK_S * 100.0;

            fort::utf8_table table;
            table.set_border_style(FT_DOUBLE2_STYLE);

            table << fort::header << "IMPACT ANALYSIS: Qwen2.5-7B TP=2 PREFILL" << "" << fort::endr;
            table << fort::header << "Metric" << "Value" << fort::endr;

            table.column(0).set_cell_text_align(fort::text_align::left);
            table.column(1).set_cell_text_align(fort::text_align::right);

            char buf[64];
            snprintf(buf, sizeof(buf), "%.1f us (%.2f ms)", prefill_result.median_us, prefill_result.median_us / 1000.0);
            table << "Single allreduce (8.5 MB, median)" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%d", ALLREDUCES_PER_PREFILL);
            table << "Allreduces per prefill" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f us (%.1f ms)", total_allreduce_us, total_allreduce_ms);
            table << "Total allreduce time (prefill)" << buf << fort::endr;

            table << fort::separator;

            snprintf(buf, sizeof(buf), "%.1f ms (%.0f tok/s)", single_gpu_ms, SINGLE_GPU_PREFILL_TOK_S);
            table << "Single GPU prefill (baseline)" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f ms", tp2_compute_ms);
            table << "TP=2 compute (half of single)" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f ms", tp2_total_ms);
            table << "TP=2 total (compute + allreduce)" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.0f tok/s", tp2_tok_s);
            table << "TP=2 projected prefill throughput" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f%%", tp_efficiency);
            table << "TP efficiency (vs single GPU)" << buf << fort::endr;

            // Compute actual measured vs raw RCCL
            constexpr double MEASURED_TP2_FORWARD_MS = 740.0;               // Our actual measured forward time
            double measured_allreduce_ms = MEASURED_TP2_FORWARD_MS - 303.0; // 303ms was pure compute
            double rccl_floor_pct = total_allreduce_ms / measured_allreduce_ms * 100.0;

            table << fort::separator;
            snprintf(buf, sizeof(buf), "%.0f ms", measured_allreduce_ms);
            table << "Measured allreduce overhead (in-app)" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f ms", total_allreduce_ms);
            table << "Raw RCCL floor (this benchmark)" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f%%", rccl_floor_pct);
            table << "RCCL floor / measured overhead" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f ms", measured_allreduce_ms - total_allreduce_ms);
            table << "Gap (our wrapping overhead)" << buf << fort::endr;

            std::cout << "\n"
                      << table.to_string() << "\n";
        }
    };

    // ============================================================================
    // TEST 1: Allreduce latency vs message size (host-timed)
    // ============================================================================

    TEST_F(Perf__RCCLAllreduceLatency, LatencyVsMessageSize_HostTimed)
    {
        if (!initialized_)
            GTEST_SKIP();

        std::vector<LatencyResult> results;

        for (size_t bytes : MESSAGE_SIZES_BYTES)
        {
            size_t num_floats = bytes / sizeof(float);
            char label[64];
            if (bytes >= 1024 * 1024)
                snprintf(label, sizeof(label), "%zu MB", bytes / (1024 * 1024));
            else if (bytes >= 1024)
                snprintf(label, sizeof(label), "%zu KB", bytes / 1024);
            else
                snprintf(label, sizeof(label), "%zu B", bytes);

            auto r = benchAllreduceHostTimed(num_floats, label);
            results.push_back(r);
        }

        renderLatencyTable("RCCL AllReduce Latency vs Message Size (Host-Timed, " +
                               std::to_string(num_devices_) + " GPUs, " +
                               std::to_string(BENCH_ITERS) + " iterations)",
                           results);

        // Find the 14336-byte (3584 float) result for decode
        for (const auto &r : results)
        {
            if (r.bytes == 14336)
            {
                renderImpactSummary(r);
                break;
            }
        }

        // Find the 8553472-byte result for prefill
        for (const auto &r : results)
        {
            if (r.bytes == 8553472)
            {
                renderPrefillImpactSummary(r);
                break;
            }
        }
    }

    // ============================================================================
    // TEST 2: Allreduce latency vs message size (GPU event-timed)
    // ============================================================================

    TEST_F(Perf__RCCLAllreduceLatency, LatencyVsMessageSize_GPUTimed)
    {
        if (!initialized_)
            GTEST_SKIP();

        std::vector<LatencyResult> results;

        for (size_t bytes : MESSAGE_SIZES_BYTES)
        {
            size_t num_floats = bytes / sizeof(float);
            char label[64];
            if (bytes >= 1024 * 1024)
                snprintf(label, sizeof(label), "%zu MB", bytes / (1024 * 1024));
            else if (bytes >= 1024)
                snprintf(label, sizeof(label), "%zu KB", bytes / 1024);
            else
                snprintf(label, sizeof(label), "%zu B", bytes);

            auto r = benchAllreduceGPUTimed(num_floats, label);
            results.push_back(r);
        }

        renderLatencyTable("RCCL AllReduce Latency vs Message Size (GPU Event-Timed, " +
                               std::to_string(num_devices_) + " GPUs, " +
                               std::to_string(BENCH_ITERS) + " iterations)",
                           results);
    }

    // ============================================================================
    // TEST 3: Group vs No-Group for 14 KB target size
    // ============================================================================

    TEST_F(Perf__RCCLAllreduceLatency, GroupVsNoGroup_14KB)
    {
        if (!initialized_)
            GTEST_SKIP();

        constexpr size_t TARGET_FLOATS = 3584; // 14 KB

        std::vector<std::pair<std::string, LatencyResult>> rows;

        // Baseline: with ncclGroupStart/End
        auto grouped = benchAllreduceHostTimed(TARGET_FLOATS, "grouped");
        rows.emplace_back("With ncclGroupStart/End", grouped);

        // Without group
        auto ungrouped = benchAllreduceNoGroup(TARGET_FLOATS, "no-group");
        rows.emplace_back("Without ncclGroupStart/End", ungrouped);

        renderComparisonTable("Group vs No-Group (14 KB = 3584 floats)", rows);
    }

    // ============================================================================
    // TEST 4: Batched allreduce — simulates fusing N consecutive allreduces
    // ============================================================================

    TEST_F(Perf__RCCLAllreduceLatency, BatchedAllreduce_14KB)
    {
        if (!initialized_)
            GTEST_SKIP();

        constexpr size_t TARGET_FLOATS = 3584;

        std::vector<std::pair<std::string, LatencyResult>> rows;

        // Single allreduce (baseline)
        auto single = benchAllreduceHostTimed(TARGET_FLOATS, "1x");
        rows.emplace_back("1x allreduce (baseline)", single);

        // Batched 2x (Wo + FFN_down for one layer)
        auto batch2 = benchBatchedAllreduce(TARGET_FLOATS, 2, "2x");
        rows.emplace_back("2x batched (1 layer: Wo+Down)", batch2);

        // Batched 4x (2 layers worth)
        auto batch4 = benchBatchedAllreduce(TARGET_FLOATS, 4, "4x");
        rows.emplace_back("4x batched (2 layers)", batch4);

        // Batched 8x (4 layers worth)
        auto batch8 = benchBatchedAllreduce(TARGET_FLOATS, 8, "8x");
        rows.emplace_back("8x batched (4 layers)", batch8);

        // Batched 56x (full 28-layer model)
        auto batch56 = benchBatchedAllreduce(TARGET_FLOATS, 56, "56x");
        rows.emplace_back("56x batched (all 28 layers)", batch56);

        renderComparisonTable("Batched AllReduce (14 KB each, ncclGroupStart/End)", rows);

        // Show per-allreduce cost for each batch size
        std::cout << "\n--- Per-allreduce amortized cost ---\n";
        std::cout << "  1x: " << single.median_us << " us/allreduce\n";
        std::cout << "  2x: " << batch2.median_us / 2.0 << " us/allreduce\n";
        std::cout << "  4x: " << batch4.median_us / 4.0 << " us/allreduce\n";
        std::cout << "  8x: " << batch8.median_us / 8.0 << " us/allreduce\n";
        std::cout << "  56x: " << batch56.median_us / 56.0 << " us/allreduce\n";
    }

    // ============================================================================
    // TEST 5: Single larger allreduce vs many small ones
    // (tests: should we allreduce 14KB×56 as one 784KB allreduce instead?)
    // ============================================================================

    TEST_F(Perf__RCCLAllreduceLatency, FusedVsManySmall_14KB)
    {
        if (!initialized_)
            GTEST_SKIP();

        constexpr size_t TARGET_FLOATS = 3584;                        // 14 KB per allreduce
        constexpr int N_ALLREDUCES = 56;                              // 28 layers × 2
        constexpr size_t FUSED_FLOATS = TARGET_FLOATS * N_ALLREDUCES; // 200,704 floats = 784 KB

        std::vector<std::pair<std::string, LatencyResult>> rows;

        // 56 individual allreduces (current approach)
        // Measure total time for 56 sequential allreduces
        {
            std::vector<double> samples;
            samples.reserve(BENCH_ITERS);

            for (int iter = 0; iter < BENCH_ITERS; ++iter)
            {
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t0 = std::chrono::high_resolution_clock::now();

                for (int ar = 0; ar < N_ALLREDUCES; ++ar)
                {
                    RCCL_CHECK(rccl::ncclGroupStart());
                    for (int i = 0; i < num_devices_; ++i)
                    {
                        HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                        RCCL_CHECK(rccl::ncclAllReduce(
                            devices_[i].d_buffer, devices_[i].d_buffer, TARGET_FLOATS,
                            rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                    }
                    RCCL_CHECK(rccl::ncclGroupEnd());
                }

                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t1 = std::chrono::high_resolution_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                samples.push_back(us);
            }

            auto r = computeStats(samples, TARGET_FLOATS * sizeof(float) * N_ALLREDUCES, "56x14KB sequential");
            rows.emplace_back("56x 14KB sequential allreduces", r);
        }

        // 56 allreduces batched in a single ncclGroupStart/End
        {
            auto batched = benchBatchedAllreduce(TARGET_FLOATS, N_ALLREDUCES, "56x14KB batched");
            rows.emplace_back("56x 14KB batched (one group)", batched);
        }

        // 1 fused allreduce of 784 KB
        {
            auto fused = benchAllreduceHostTimed(FUSED_FLOATS, "1x784KB fused");
            rows.emplace_back("1x 784KB fused allreduce", fused);
        }

        renderComparisonTable(
            "56x 14KB vs 1x 784KB (total per-token allreduce cost)", rows);
    }

    // ============================================================================
    // TEST 6: In-place vs out-of-place allreduce
    // ============================================================================

    TEST_F(Perf__RCCLAllreduceLatency, InPlaceVsOutOfPlace_14KB)
    {
        if (!initialized_)
            GTEST_SKIP();

        constexpr size_t TARGET_FLOATS = 3584;
        constexpr size_t TARGET_BYTES = TARGET_FLOATS * sizeof(float);

        // Allocate separate output buffers for out-of-place
        std::vector<float *> d_out(num_devices_, nullptr);
        for (int i = 0; i < num_devices_; ++i)
        {
            HIP_CHECK(hipSetDevice(devices_[i].ordinal));
            HIP_CHECK(hipMalloc(&d_out[i], TARGET_BYTES));
        }

        std::vector<std::pair<std::string, LatencyResult>> rows;

        // In-place (current approach)
        auto in_place = benchAllreduceHostTimed(TARGET_FLOATS, "in-place");
        rows.emplace_back("In-place (sendbuf == recvbuf)", in_place);

        // Out-of-place
        {
            std::vector<double> samples;
            samples.reserve(BENCH_ITERS);

            // Warmup
            for (int w = 0; w < WARMUP_ITERS; ++w)
            {
                RCCL_CHECK(rccl::ncclGroupStart());
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    RCCL_CHECK(rccl::ncclAllReduce(
                        devices_[i].d_buffer, d_out[i], TARGET_FLOATS,
                        rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                }
                RCCL_CHECK(rccl::ncclGroupEnd());
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }
            }

            for (int iter = 0; iter < BENCH_ITERS; ++iter)
            {
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t0 = std::chrono::high_resolution_clock::now();

                RCCL_CHECK(rccl::ncclGroupStart());
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    RCCL_CHECK(rccl::ncclAllReduce(
                        devices_[i].d_buffer, d_out[i], TARGET_FLOATS,
                        rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                }
                RCCL_CHECK(rccl::ncclGroupEnd());

                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t1 = std::chrono::high_resolution_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                samples.push_back(us);
            }

            auto r = computeStats(samples, TARGET_BYTES, "out-of-place");
            rows.emplace_back("Out-of-place (separate recv)", r);
        }

        renderComparisonTable("In-place vs Out-of-place (14 KB = 3584 floats)", rows);

        // Cleanup
        for (int i = 0; i < num_devices_; ++i)
        {
            HIP_CHECK(hipSetDevice(devices_[i].ordinal));
            HIP_CHECK(hipFree(d_out[i]));
        }
    }

    // ============================================================================
    // TEST 7: Half precision (FP16) vs single precision (FP32)
    // (smaller message = less bandwidth, but RCCL might use different kernels)
    // ============================================================================

    TEST_F(Perf__RCCLAllreduceLatency, FP16VsFP32_14KB)
    {
        if (!initialized_)
            GTEST_SKIP();

        constexpr size_t TARGET_FLOATS = 3584;

        std::vector<std::pair<std::string, LatencyResult>> rows;

        // FP32 baseline (14 KB)
        auto fp32 = benchAllreduceHostTimed(TARGET_FLOATS, "FP32");
        rows.emplace_back("FP32 (3584 × 4B = 14 KB)", fp32);

        // FP16: same 3584 elements but 7 KB
        // Allocate FP16 buffers
        std::vector<void *> d_fp16(num_devices_, nullptr);
        for (int i = 0; i < num_devices_; ++i)
        {
            HIP_CHECK(hipSetDevice(devices_[i].ordinal));
            HIP_CHECK(hipMalloc(&d_fp16[i], TARGET_FLOATS * sizeof(uint16_t)));
            HIP_CHECK(hipMemset(d_fp16[i], 0, TARGET_FLOATS * sizeof(uint16_t)));
        }

        // Warmup FP16
        for (int w = 0; w < WARMUP_ITERS; ++w)
        {
            RCCL_CHECK(rccl::ncclGroupStart());
            for (int i = 0; i < num_devices_; ++i)
            {
                HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                RCCL_CHECK(rccl::ncclAllReduce(
                    d_fp16[i], d_fp16[i], TARGET_FLOATS,
                    rccl::ncclFloat16, rccl::ncclSum, comms_[i], devices_[i].stream));
            }
            RCCL_CHECK(rccl::ncclGroupEnd());
            for (int i = 0; i < num_devices_; ++i)
            {
                HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
            }
        }

        // Benchmark FP16
        {
            std::vector<double> samples;
            samples.reserve(BENCH_ITERS);

            for (int iter = 0; iter < BENCH_ITERS; ++iter)
            {
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t0 = std::chrono::high_resolution_clock::now();

                RCCL_CHECK(rccl::ncclGroupStart());
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    RCCL_CHECK(rccl::ncclAllReduce(
                        d_fp16[i], d_fp16[i], TARGET_FLOATS,
                        rccl::ncclFloat16, rccl::ncclSum, comms_[i], devices_[i].stream));
                }
                RCCL_CHECK(rccl::ncclGroupEnd());

                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t1 = std::chrono::high_resolution_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                samples.push_back(us);
            }

            auto r = computeStats(samples, TARGET_FLOATS * sizeof(uint16_t), "FP16");
            rows.emplace_back("FP16 (3584 × 2B = 7 KB)", r);
        }

        // FP32 with 7 KB (1792 floats) — same bytes as FP16
        auto fp32_7k = benchAllreduceHostTimed(TARGET_FLOATS / 2, "FP32-7KB");
        rows.emplace_back("FP32 (1792 × 4B = 7 KB, same bytes)", fp32_7k);

        renderComparisonTable("FP16 vs FP32 AllReduce (3584 elements)", rows);

        // Cleanup
        for (int i = 0; i < num_devices_; ++i)
        {
            HIP_CHECK(hipSetDevice(devices_[i].ordinal));
            HIP_CHECK(hipFree(d_fp16[i]));
        }
    }

    // ============================================================================
    // TEST 8: Rapid-fire sequential allreduces (no sync between calls)
    // Simulates the actual decode pipeline where allreduces are interleaved
    // with compute on the same stream (no host-side sync between layers)
    // ============================================================================

    TEST_F(Perf__RCCLAllreduceLatency, RapidFireSequential_14KB)
    {
        if (!initialized_)
            GTEST_SKIP();

        constexpr size_t TARGET_FLOATS = 3584;
        constexpr int N_ALLREDUCES_PER_ROUND = 56; // Full model decode

        std::vector<double> samples;
        samples.reserve(BENCH_ITERS);

        // Warmup
        for (int w = 0; w < 50; ++w)
        {
            for (int ar = 0; ar < N_ALLREDUCES_PER_ROUND; ++ar)
            {
                RCCL_CHECK(rccl::ncclGroupStart());
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    RCCL_CHECK(rccl::ncclAllReduce(
                        devices_[i].d_buffer, devices_[i].d_buffer, TARGET_FLOATS,
                        rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                }
                RCCL_CHECK(rccl::ncclGroupEnd());
                // NO sync between allreduces — just queue them
            }
            // Only sync at the end of all 56
            for (int i = 0; i < num_devices_; ++i)
            {
                HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
            }
        }

        // Benchmark
        for (int iter = 0; iter < BENCH_ITERS; ++iter)
        {
            for (int i = 0; i < num_devices_; ++i)
            {
                HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
            }

            auto t0 = std::chrono::high_resolution_clock::now();

            for (int ar = 0; ar < N_ALLREDUCES_PER_ROUND; ++ar)
            {
                RCCL_CHECK(rccl::ncclGroupStart());
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    RCCL_CHECK(rccl::ncclAllReduce(
                        devices_[i].d_buffer, devices_[i].d_buffer, TARGET_FLOATS,
                        rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                }
                RCCL_CHECK(rccl::ncclGroupEnd());
            }

            for (int i = 0; i < num_devices_; ++i)
            {
                HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
            }

            auto t1 = std::chrono::high_resolution_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            samples.push_back(us);
        }

        auto result = computeStats(samples, TARGET_FLOATS * sizeof(float) * N_ALLREDUCES_PER_ROUND,
                                   "56x rapid-fire");

        // Report
        fort::utf8_table table;
        table.set_border_style(FT_DOUBLE2_STYLE);

        table << fort::header << "Rapid-Fire 56x AllReduce (no inter-call sync)" << "" << fort::endr;
        table << fort::header << "Metric" << "Value" << fort::endr;

        table.column(0).set_cell_text_align(fort::text_align::left);
        table.column(1).set_cell_text_align(fort::text_align::right);

        char buf[64];
        snprintf(buf, sizeof(buf), "%.1f us", result.median_us);
        table << "Total for 56 allreduces (median)" << buf << fort::endr;

        snprintf(buf, sizeof(buf), "%.1f us", result.median_us / N_ALLREDUCES_PER_ROUND);
        table << "Amortized per allreduce" << buf << fort::endr;

        snprintf(buf, sizeof(buf), "%.1f us", result.p5_us);
        table << "Total (P5 best case)" << buf << fort::endr;

        snprintf(buf, sizeof(buf), "%.1f us", result.p5_us / N_ALLREDUCES_PER_ROUND);
        table << "Amortized per allreduce (P5)" << buf << fort::endr;

        // Compare to theoretical throughput impact
        constexpr double SINGLE_GPU_TOK_S = 74.81;
        double single_gpu_ms = 1000.0 / SINGLE_GPU_TOK_S;
        double tp2_compute_ms = single_gpu_ms / 2.0;
        double allreduce_ms = result.median_us / 1000.0;
        double projected_ms = tp2_compute_ms + allreduce_ms;
        double projected_tok_s = 1000.0 / projected_ms;
        double tp_eff = projected_tok_s / SINGLE_GPU_TOK_S * 100.0;

        table << fort::separator;
        snprintf(buf, sizeof(buf), "%.2f ms", allreduce_ms);
        table << "Allreduce wall time" << buf << fort::endr;

        snprintf(buf, sizeof(buf), "%.1f tok/s (%.1f%% eff)", projected_tok_s, tp_eff);
        table << "Projected TP=2 throughput" << buf << fort::endr;

        std::cout << "\n"
                  << table.to_string() << "\n";
    }

    // ============================================================================
    // TEST 9: Prefill-sized allreduce latency (8.5 MB per allreduce)
    // Simulates TP=2 prefill: 56 allreduces of 596×3584 floats each
    // ============================================================================

    TEST_F(Perf__RCCLAllreduceLatency, PrefillAllreduce_8_5MB)
    {
        if (!initialized_)
            GTEST_SKIP();

        // Prefill: 596 seq_len × 3584 d_model = 2,138,368 floats = 8,553,472 bytes
        constexpr size_t PREFILL_FLOATS = 596 * 3584; // 2,138,368
        constexpr int N_ALLREDUCES = 56;              // 28 layers × 2

        // --- Part A: Single allreduce latency at prefill size ---
        std::vector<std::pair<std::string, LatencyResult>> rows;

        auto host_timed = benchAllreduceHostTimed(PREFILL_FLOATS, "8.5MB host-timed");
        rows.emplace_back("Single 8.5MB (host-timed)", host_timed);

        auto gpu_timed = benchAllreduceGPUTimed(PREFILL_FLOATS, "8.5MB GPU-timed");
        rows.emplace_back("Single 8.5MB (GPU event-timed)", gpu_timed);

        // Decode-sized for comparison
        auto decode_ref = benchAllreduceHostTimed(3584, "14KB reference");
        rows.emplace_back("Single 14KB decode (reference)", decode_ref);

        renderComparisonTable("Prefill AllReduce: Single Call Latency (8.5 MB = 596×3584 floats)", rows);

        // --- Part B: 56 sequential allreduces at prefill size ---
        // This simulates the actual prefill forward pass
        {
            constexpr int PREFILL_BENCH_ITERS = 100; // Fewer iterations for large transfers

            std::vector<double> samples;
            samples.reserve(PREFILL_BENCH_ITERS);

            // Warmup
            for (int w = 0; w < 20; ++w)
            {
                for (int ar = 0; ar < N_ALLREDUCES; ++ar)
                {
                    RCCL_CHECK(rccl::ncclGroupStart());
                    for (int i = 0; i < num_devices_; ++i)
                    {
                        HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                        RCCL_CHECK(rccl::ncclAllReduce(
                            devices_[i].d_buffer, devices_[i].d_buffer, PREFILL_FLOATS,
                            rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                    }
                    RCCL_CHECK(rccl::ncclGroupEnd());
                }
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }
            }

            // Benchmark: 56 sequential allreduces, each synced (mimics our pipeline)
            for (int iter = 0; iter < PREFILL_BENCH_ITERS; ++iter)
            {
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t0 = std::chrono::high_resolution_clock::now();

                for (int ar = 0; ar < N_ALLREDUCES; ++ar)
                {
                    RCCL_CHECK(rccl::ncclGroupStart());
                    for (int i = 0; i < num_devices_; ++i)
                    {
                        HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                        RCCL_CHECK(rccl::ncclAllReduce(
                            devices_[i].d_buffer, devices_[i].d_buffer, PREFILL_FLOATS,
                            rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                    }
                    RCCL_CHECK(rccl::ncclGroupEnd());
                    // Sync after each allreduce (matches our pipeline: compute waits for allreduce)
                    for (int i = 0; i < num_devices_; ++i)
                    {
                        HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                        HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                    }
                }

                auto t1 = std::chrono::high_resolution_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                samples.push_back(us);
            }

            auto synced = computeStats(samples, static_cast<size_t>(PREFILL_FLOATS) * sizeof(float) * N_ALLREDUCES,
                                       "56x8.5MB synced");

            // Also measure rapid-fire (enqueue all, sync at end)
            std::vector<double> rapid_samples;
            rapid_samples.reserve(PREFILL_BENCH_ITERS);

            for (int iter = 0; iter < PREFILL_BENCH_ITERS; ++iter)
            {
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t0 = std::chrono::high_resolution_clock::now();

                for (int ar = 0; ar < N_ALLREDUCES; ++ar)
                {
                    RCCL_CHECK(rccl::ncclGroupStart());
                    for (int i = 0; i < num_devices_; ++i)
                    {
                        HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                        RCCL_CHECK(rccl::ncclAllReduce(
                            devices_[i].d_buffer, devices_[i].d_buffer, PREFILL_FLOATS,
                            rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                    }
                    RCCL_CHECK(rccl::ncclGroupEnd());
                    // NO sync between allreduces
                }

                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t1 = std::chrono::high_resolution_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                rapid_samples.push_back(us);
            }

            auto rapid = computeStats(rapid_samples, static_cast<size_t>(PREFILL_FLOATS) * sizeof(float) * N_ALLREDUCES,
                                      "56x8.5MB rapid-fire");

            // Report
            fort::utf8_table table;
            table.set_border_style(FT_DOUBLE2_STYLE);

            table << fort::header << "PREFILL: 56x 8.5MB AllReduce (Qwen2.5-7B TP=2 forward)" << "" << fort::endr;
            table << fort::header << "Metric" << "Value" << fort::endr;

            table.column(0).set_cell_text_align(fort::text_align::left);
            table.column(1).set_cell_text_align(fort::text_align::right);

            char buf[96];

            snprintf(buf, sizeof(buf), "%.1f us (%.2f ms)", synced.median_us, synced.median_us / 1000.0);
            table << "56x synced (per-allreduce hipSync) median" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f us (%.2f ms)", synced.median_us / N_ALLREDUCES,
                     synced.median_us / N_ALLREDUCES / 1000.0);
            table << "  -> per allreduce (synced)" << buf << fort::endr;

            table << fort::separator;

            snprintf(buf, sizeof(buf), "%.1f us (%.2f ms)", rapid.median_us, rapid.median_us / 1000.0);
            table << "56x rapid-fire (sync at end) median" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.1f us (%.2f ms)", rapid.median_us / N_ALLREDUCES,
                     rapid.median_us / N_ALLREDUCES / 1000.0);
            table << "  -> per allreduce (rapid-fire)" << buf << fort::endr;

            table << fort::separator;

            // Compare to measured in-app overhead
            constexpr double MEASURED_ALLREDUCE_MS = 430.0; // From LLAMINAR_SKIP_ALLREDUCE diagnostic
            snprintf(buf, sizeof(buf), "%.1f ms", MEASURED_ALLREDUCE_MS);
            table << "Measured in-app allreduce overhead" << buf << fort::endr;

            snprintf(buf, sizeof(buf), "%.2f ms", synced.median_us / 1000.0);
            table << "Raw RCCL synced floor" << buf << fort::endr;

            double gap_ms = MEASURED_ALLREDUCE_MS - synced.median_us / 1000.0;
            snprintf(buf, sizeof(buf), "%.1f ms (%.0f%%)", gap_ms,
                     gap_ms / MEASURED_ALLREDUCE_MS * 100.0);
            table << "Gap (app overhead beyond RCCL)" << buf << fort::endr;

            table << fort::separator;

            // Bandwidth utilization
            double total_bytes = static_cast<double>(PREFILL_FLOATS) * sizeof(float) * N_ALLREDUCES;
            // For ring allreduce with 2 GPUs: data moved = 2*(N-1)/N * total = total bytes
            double achieved_bw_gbs = total_bytes / (synced.median_us / 1e6) / 1e9;
            snprintf(buf, sizeof(buf), "%.2f GB/s (synced)", achieved_bw_gbs);
            table << "Achieved bandwidth" << buf << fort::endr;

            double rapid_bw_gbs = total_bytes / (rapid.median_us / 1e6) / 1e9;
            snprintf(buf, sizeof(buf), "%.2f GB/s (rapid-fire)", rapid_bw_gbs);
            table << "Achieved bandwidth" << buf << fort::endr;

            // PCIe gen3 x16 theoretical: ~15.75 GB/s
            snprintf(buf, sizeof(buf), "%.2f GB/s (PCIe3 x16)", 15.75);
            table << "Theoretical max bandwidth" << buf << fort::endr;

            std::cout << "\n"
                      << table.to_string() << "\n";
        }
    }

    /**
     * @brief Compare domain-rooted return alternatives at the actual Qwen 3.5
     * 122B prefill geometry.
     */
    TEST_F(Perf__RCCLAllreduceLatency, Qwen35_122B_RootedReturn_600x3072)
    {
        if (!initialized_)
            GTEST_SKIP();

        constexpr size_t PREFILL_FLOATS = 600u * 3072u;
        auto reduce_only = benchReduceRootHostTimed(
            PREFILL_FLOATS, false, "RCCL reduce to domain root");
        auto reduce_and_publish = benchReduceRootHostTimed(
            PREFILL_FLOATS, true, "RCCL reduce plus pinned-host publication");

        std::cout << "\nQwen3.5-122B rooted return candidate ("
                  << num_devices_ << " ROCm devices, 600x3072 FP32)\n"
                  << "  reduce median: " << reduce_only.median_us << " us\n"
                  << "  reduce + D2H median: "
                  << reduce_and_publish.median_us << " us\n";
    }

    /**
     * @brief Measure the exact Ornith four-participant prefill publication.
     *
     * The production graph reduces eight independently owned route slots plus
     * four independently owned shared-expert rank banks.  This test isolates
     * the 48 MiB rooted transaction so RCCL topology/environment tuning can be
     * evaluated without model kernels or profiler perturbation.
     */
    TEST_F(Perf__RCCLAllreduceLatency,
           OrnithPrefillCanonicalPublication_512x12x2048)
    {
        if (!initialized_)
            GTEST_SKIP();

        constexpr size_t kCanonicalPublicationFloats =
            512u * 12u * 2048u;
        const auto reduce_only = benchReduceRootHostTimed(
            kCanonicalPublicationFloats,
            false,
            "Ornith canonical FP32 reduce to continuation root");

        std::cout << "\nOrnith canonical prefill publication ("
                  << num_devices_ << " ROCm devices, 512x12x2048 FP32)\n"
                  << "  reduce median: " << reduce_only.median_us
                  << " us\n";
    }

    /**
     * @brief Compare the captured four-participant decode publication shapes.
     *
     * One Ornith route row has eight original-order slots of 2048 FP32 values.
     * Every slot has exactly one nonzero expert owner, so an allreduce of those
     * independent slots preserves their bytes before the ordered local fold.
     * This isolates the transport decision: the production rooted transaction
     * reduces the slots and broadcasts a compact final row; the candidate
     * publishes slots on all participants with one allreduce. The tiny ordered
     * fold is deliberately omitted from both graphs and must be proven in the
     * production regression before a lowering change can be retained.
     */
    TEST_F(Perf__RCCLAllreduceLatency, CapturedOrnithDecodeRoutePublication)
    {
        if (!initialized_)
            GTEST_SKIP();

        constexpr size_t kRouteFloats = 8u * 2048u;
        constexpr size_t kFinalFloats = 2048u;
        constexpr int kRoutedLayers = 40;
        constexpr int kWarmup = 8;
        constexpr int kSamples = 60;
        constexpr int kRoot = 0;

        const auto measure = [&](bool rooted) -> LatencyResult
        {
            std::vector<hipGraph_t> graphs(static_cast<size_t>(num_devices_), nullptr);
            std::vector<hipGraphExec_t> executables(static_cast<size_t>(num_devices_), nullptr);
            std::vector<hipError_t> hip_status(static_cast<size_t>(num_devices_), hipSuccess);
            std::vector<rccl::ncclResult_t> rccl_status(
                static_cast<size_t>(num_devices_), rccl::ncclSuccess);
            std::barrier capture_ready(num_devices_);
            std::barrier operations_recorded(num_devices_);
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(num_devices_));

            // Every device records its own graph concurrently, exactly as the
            // production LocalTP capture records symmetric participant graphs.
            for (int participant = 0; participant < num_devices_; ++participant)
            {
                workers.emplace_back([&, participant]
                {
                    const size_t index = static_cast<size_t>(participant);
                    auto &device = devices_[index];
                    hip_status[index] = hipSetDevice(device.ordinal);
                    if (hip_status[index] == hipSuccess)
                    {
                        hip_status[index] = hipStreamBeginCapture(
                            device.stream, hipStreamCaptureModeRelaxed);
                    }
                    capture_ready.arrive_and_wait();

                    if (hip_status[index] == hipSuccess)
                    {
                        for (int layer = 0; layer < kRoutedLayers; ++layer)
                        {
                            rccl_status[index] = rooted
                                ? rccl::ncclReduce(
                                      device.d_buffer, device.d_buffer,
                                      kRouteFloats, rccl::ncclFloat,
                                      rccl::ncclSum, kRoot, comms_[index],
                                      device.stream)
                                : rccl::ncclAllReduce(
                                      device.d_buffer, device.d_buffer,
                                      kRouteFloats, rccl::ncclFloat,
                                      rccl::ncclSum, comms_[index],
                                      device.stream);
                            if (rccl_status[index] != rccl::ncclSuccess)
                                break;
                            if (rooted)
                            {
                                rccl_status[index] = rccl::ncclBroadcast(
                                    device.d_buffer, device.d_buffer,
                                    kFinalFloats, rccl::ncclFloat, kRoot,
                                    comms_[index], device.stream);
                                if (rccl_status[index] != rccl::ncclSuccess)
                                    break;
                            }
                        }
                    }
                    operations_recorded.arrive_and_wait();

                    if (hip_status[index] == hipSuccess &&
                        rccl_status[index] == rccl::ncclSuccess)
                    {
                        hip_status[index] = hipStreamEndCapture(
                            device.stream, &graphs[index]);
                        if (hip_status[index] == hipSuccess)
                        {
                            hip_status[index] = hipGraphInstantiate(
                                &executables[index], graphs[index],
                                nullptr, nullptr, 0);
                        }
                    }
                });
            }
            for (auto &worker : workers)
                worker.join();

            bool captured = true;
            for (int participant = 0; participant < num_devices_; ++participant)
            {
                const size_t index = static_cast<size_t>(participant);
                EXPECT_EQ(hip_status[index], hipSuccess)
                    << "participant=" << participant
                    << " rooted=" << rooted;
                EXPECT_EQ(rccl_status[index], rccl::ncclSuccess)
                    << "participant=" << participant
                    << " rooted=" << rooted;
                captured &= hip_status[index] == hipSuccess &&
                            rccl_status[index] == rccl::ncclSuccess &&
                            graphs[index] && executables[index];
            }

            std::vector<double> samples;
            if (captured)
            {
                samples.reserve(kSamples);
                for (int iteration = -kWarmup; iteration < kSamples; ++iteration)
                {
                    for (int participant = 0; participant < num_devices_; ++participant)
                    {
                        const size_t index = static_cast<size_t>(participant);
                        HIP_CHECK(hipSetDevice(devices_[index].ordinal));
                        HIP_CHECK(hipMemsetAsync(
                            devices_[index].d_buffer, 0,
                            kRouteFloats * sizeof(float),
                            devices_[index].stream));
                    }
                    const auto start = std::chrono::steady_clock::now();
                    for (int participant = 0; participant < num_devices_; ++participant)
                    {
                        const size_t index = static_cast<size_t>(participant);
                        HIP_CHECK(hipSetDevice(devices_[index].ordinal));
                        HIP_CHECK(hipGraphLaunch(
                            executables[index], devices_[index].stream));
                    }
                    for (int participant = 0; participant < num_devices_; ++participant)
                    {
                        const size_t index = static_cast<size_t>(participant);
                        HIP_CHECK(hipSetDevice(devices_[index].ordinal));
                        HIP_CHECK(hipStreamSynchronize(devices_[index].stream));
                    }
                    const auto finish = std::chrono::steady_clock::now();
                    if (iteration >= 0)
                    {
                        samples.push_back(
                            std::chrono::duration<double, std::micro>(
                                finish - start).count() / kRoutedLayers);
                    }
                }
            }

            for (int participant = 0; participant < num_devices_; ++participant)
            {
                const size_t index = static_cast<size_t>(participant);
                HIP_CHECK(hipSetDevice(devices_[index].ordinal));
                if (executables[index])
                    HIP_CHECK(hipGraphExecDestroy(executables[index]));
                if (graphs[index])
                    HIP_CHECK(hipGraphDestroy(graphs[index]));
            }
            return computeStats(
                samples, kRouteFloats * sizeof(float),
                rooted ? "captured rooted reduce+broadcast"
                       : "captured route-slot allreduce");
        };

        const LatencyResult rooted = measure(true);
        const LatencyResult allreduce = measure(false);
        ASSERT_EQ(rooted.iterations, kSamples);
        ASSERT_EQ(allreduce.iterations, kSamples);
        std::cout << "\nOrnith decode publication, " << num_devices_
                  << " ROCm devices, " << kRoutedLayers
                  << " captured routed layers; median per layer:\n"
                  << "  rooted reduce+broadcast: " << rooted.median_us
                  << " us (p95 " << rooted.p95_us << " us)\n"
                  << "  route-slot allreduce: " << allreduce.median_us
                  << " us (p95 " << allreduce.p95_us << " us)\n";
    }

    /**
     * @brief Measure the native captured messages used by projection MoE prefill.
     *
     * Each participant retains one graph with forty identical, out-of-place
     * collectives. Inputs remain immutable, so every replay also has an exact
     * numerical oracle; repeated sums must not overflow into infinity. Timing
     * brackets the complete graph on device, with host joins only after every
     * participant has been submitted. This distinguishes actual transport cost
     * from the per-call host synchronization in the older latency probes.
     *
     * This is a diagnostic performance test, not a production certificate. The
     * two message families reproduce the existing FP32 reduction and opaque
     * byte-allgather ABIs without changing precision or selecting a transport.
     * The 448/512-row pairs quantify the same payload with and without the
     * inactive suffix of a partial prefill bucket. They are separate fixed-count
     * graphs: they do not certify a device-counted collective implementation.
     */
    TEST_F(Perf__RCCLAllreduceLatency, CapturedProjectionPrefillMessages)
    {
        ASSERT_TRUE(initialized_);
        enum class Operation { Sum, Gather, ScatterSum, PackedColumnScatterSum };
        struct Message
        {
            const char *name;
            Operation operation;
            size_t send_bytes;
        };
        constexpr int kLayers = 40;
        constexpr int kWarmup = 8;
        constexpr int kSamples = 40;
        const std::vector<Message> messages{
            {"sum_fp32_64x2048", Operation::Sum, 64u * 2048u * sizeof(float)},
            {"sum_fp32_512x2048", Operation::Sum, 512u * 2048u * sizeof(float)},
            {"sum_fp32_448x2048", Operation::Sum, 448u * 2048u * sizeof(float)},
            // Quantized down consumes 512 Q8 values and sixteen FP32 scales
            // per route. This copies that existing representation losslessly.
            {"gather_q8_512x8x512", Operation::Gather, 512u * 8u * (512u + 16u * sizeof(float))},
            {"gather_columns_512x2048", Operation::Gather,
             512u * 2048u * sizeof(float) / static_cast<size_t>(num_devices_)},
            {"gather_columns_448x2048", Operation::Gather,
             448u * 2048u * sizeof(float) / static_cast<size_t>(num_devices_)},
            {"scatter_sum_fp32_64x2048", Operation::ScatterSum, 64u * 2048u * sizeof(float)},
            {"scatter_sum_fp32_512x2048", Operation::ScatterSum, 512u * 2048u * sizeof(float)},
            {"scatter_sum_fp32_448x2048", Operation::ScatterSum, 448u * 2048u * sizeof(float)},
            {"pack_scatter_columns_fp32_64x2048", Operation::PackedColumnScatterSum, 64u * 2048u * sizeof(float)},
            {"pack_scatter_columns_fp32_512x2048", Operation::PackedColumnScatterSum, 512u * 2048u * sizeof(float)},
            {"pack_scatter_columns_fp32_448x2048", Operation::PackedColumnScatterSum, 448u * 2048u * sizeof(float)},
        };

        for (const auto &message : messages)
        {
            ASSERT_EQ(message.send_bytes % (num_devices_ * sizeof(float)), 0u);
            const size_t receive_bytes = message.operation == Operation::Gather
                ? message.send_bytes * num_devices_
                : (message.operation == Operation::ScatterSum || message.operation == Operation::PackedColumnScatterSum)
                    ? message.send_bytes / num_devices_ : message.send_bytes;
            ASSERT_LE(message.send_bytes, MAX_BUFFER_BYTES / 2);
            ASSERT_LE(receive_bytes, MAX_BUFFER_BYTES / 2);
            ASSERT_EQ(message.send_bytes % sizeof(float), 0u);
            // Three disjoint prefixes of the existing fixture allocation hold
            // immutable source, rank-major pack scratch and the native result.
            // Production will borrow graph-admitted banks with these lifetimes.
            ASSERT_LE(message.send_bytes, MAX_BUFFER_BYTES / 4);
            ASSERT_EQ(2048 % num_devices_, 0);

            /** @brief Retire native graph handles before the fixture's streams/comms. */
            struct CapturedLane
            {
                int device = -1;
                hipGraph_t graph = nullptr;
                hipGraphExec_t executable = nullptr;

                /** @brief Restore the owning device even after a test assertion fails. */
                ~CapturedLane()
                {
                    if (device < 0) return;
                    HIP_CHECK(hipSetDevice(device));
                    if (executable) HIP_CHECK(hipGraphExecDestroy(executable));
                    if (graph) HIP_CHECK(hipGraphDestroy(graph));
                }
            };
            std::vector<CapturedLane> lanes(static_cast<size_t>(num_devices_));
            std::vector<hipError_t> hip_status(lanes.size(), hipSuccess);
            std::vector<rccl::ncclResult_t> rccl_status(lanes.size(), rccl::ncclSuccess);
            std::barrier entered(num_devices_), recorded(num_devices_);

            // The ordinary fixture warmup modifies d_buffer in place. Restore
            // finite, rank-distinct inputs outside all captures and timing.
            for (int rank = 0; rank < num_devices_; ++rank)
            {
                auto &device = devices_[rank];
                lanes[rank].device = device.ordinal;
                std::vector<float> input(message.send_bytes / sizeof(float));
                for (size_t element = 0; element < input.size(); ++element)
                    input[element] = float((rank + 1) * 2048 + int(element % 1021) - 510);
                ASSERT_EQ(hipSetDevice(device.ordinal), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(device.d_buffer, input.data(), message.send_bytes,
                    hipMemcpyHostToDevice, device.stream), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(device.stream), hipSuccess);
            }

            std::vector<std::thread> builders;
            for (int rank = 0; rank < num_devices_; ++rank)
            {
                builders.emplace_back([&, rank]
                {
                    auto &device = devices_[rank];
                    hip_status[rank] = hipSetDevice(device.ordinal);
                    if (hip_status[rank] == hipSuccess)
                        hip_status[rank] = hipStreamBeginCapture(device.stream, hipStreamCaptureModeRelaxed);
                    entered.arrive_and_wait();
                    const bool capturing = hip_status[rank] == hipSuccess;
                    auto *receive = device.d_buffer + MAX_BUFFER_FLOATS / 2;
                    if (capturing)
                    {
                        for (int layer = 0; layer < kLayers; ++layer)
                        {
                            switch (message.operation)
                            {
                            case Operation::Sum:
                                rccl_status[rank] = rccl::ncclAllReduce(device.d_buffer, receive,
                                    message.send_bytes / sizeof(float), rccl::ncclFloat,
                                    rccl::ncclSum, comms_[rank], device.stream);
                                break;
                            case Operation::Gather:
                                rccl_status[rank] = rccl::ncclAllGather(device.d_buffer, receive,
                                    message.send_bytes, rccl::ncclInt8, comms_[rank], device.stream);
                                break;
                            case Operation::ScatterSum:
                                rccl_status[rank] = rccl::ncclReduceScatter(device.d_buffer, receive,
                                    receive_bytes / sizeof(float), rccl::ncclFloat,
                                    rccl::ncclSum, comms_[rank], device.stream);
                                break;
                            case Operation::PackedColumnScatterSum:
                            {
                                auto *packed = device.d_buffer + MAX_BUFFER_FLOATS / 4;
                                const int rows = static_cast<int>(message.send_bytes / (2048u * sizeof(float)));
                                // This transpose is its own inverse after
                                // swapping rows/participants: [row,rank,col]
                                // becomes [rank,row,col] for native scatter.
                                if (!llaminar2::assembleColumnShardsFP32(
                                        llaminar2::DeviceId::rocm(device.ordinal),
                                        device.d_buffer, packed, num_devices_, rows,
                                        2048 / num_devices_, device.stream))
                                {
                                    rccl_status[rank] = rccl::ncclInvalidArgument;
                                    break;
                                }
                                rccl_status[rank] = rccl::ncclReduceScatter(packed, receive,
                                    receive_bytes / sizeof(float), rccl::ncclFloat,
                                    rccl::ncclSum, comms_[rank], device.stream);
                                break;
                            }
                            }
                            if (rccl_status[rank] != rccl::ncclSuccess) break;
                        }
                    }
                    recorded.arrive_and_wait();
                    if (capturing)
                        hip_status[rank] = hipStreamEndCapture(device.stream, &lanes[rank].graph);
                    if (hip_status[rank] == hipSuccess && rccl_status[rank] == rccl::ncclSuccess)
                        hip_status[rank] = hipGraphInstantiate(&lanes[rank].executable,
                            lanes[rank].graph, nullptr, nullptr, 0);
                });
            }
            for (auto &builder : builders) builder.join();
            for (int rank = 0; rank < num_devices_; ++rank)
            {
                ASSERT_EQ(hip_status[rank], hipSuccess) << message.name << " rank=" << rank;
                ASSERT_EQ(rccl_status[rank], rccl::ncclSuccess) << message.name << " rank=" << rank;
                ASSERT_NE(lanes[rank].executable, nullptr);
            }

            std::vector<double> samples;
            for (int iteration = -kWarmup; iteration < kSamples; ++iteration)
            {
                for (int rank = 0; rank < num_devices_; ++rank)
                {
                    auto &device = devices_[rank];
                    ASSERT_EQ(hipSetDevice(device.ordinal), hipSuccess);
                    ASSERT_EQ(hipEventRecord(device.start_event, device.stream), hipSuccess);
                    ASSERT_EQ(hipGraphLaunch(lanes[rank].executable, device.stream), hipSuccess);
                    ASSERT_EQ(hipEventRecord(device.stop_event, device.stream), hipSuccess);
                }
                double slowest_us = 0;
                for (int rank = 0; rank < num_devices_; ++rank)
                {
                    auto &device = devices_[rank];
                    ASSERT_EQ(hipSetDevice(device.ordinal), hipSuccess);
                    ASSERT_EQ(hipEventSynchronize(device.stop_event), hipSuccess);
                    float elapsed_ms = 0;
                    ASSERT_EQ(hipEventElapsedTime(&elapsed_ms, device.start_event, device.stop_event), hipSuccess);
                    slowest_us = std::max(slowest_us, double(elapsed_ms) * 1000 / kLayers);
                }
                if (iteration >= 0) samples.push_back(slowest_us);
            }

            // Every element, including every allgather rank segment, has an
            // exact finite oracle. Completion on one rank alone is not proof.
            for (int rank = 0; rank < num_devices_; ++rank)
            {
                ASSERT_EQ(hipSetDevice(devices_[rank].ordinal), hipSuccess);
                std::vector<float> result(receive_bytes / sizeof(float));
                ASSERT_EQ(hipMemcpy(result.data(), devices_[rank].d_buffer + MAX_BUFFER_FLOATS / 2,
                    receive_bytes, hipMemcpyDeviceToHost), hipSuccess);
                for (size_t element = 0; element < result.size(); ++element)
                {
                    const size_t send_elements = message.send_bytes / sizeof(float);
                    const size_t local_columns = 2048u / num_devices_;
                    const size_t source_element = message.operation == Operation::PackedColumnScatterSum
                        ? (element / local_columns) * 2048u + rank * local_columns + element % local_columns
                        : message.operation == Operation::ScatterSum
                            ? static_cast<size_t>(rank) * result.size() + element
                            : element % send_elements;
                    const int source_rank = static_cast<int>(element / send_elements);
                    const int coordinate_value = int(source_element % 1021) - 510;
                    // Exact small integers detect shuffled rows and the wrong
                    // receive partition without making a native reduction-tree
                    // rounding difference into a transport benchmark failure.
                    const float expected = message.operation != Operation::Gather
                        ? float(2048 * num_devices_ * (num_devices_ + 1) / 2 +
                                num_devices_ * coordinate_value)
                        : float((source_rank + 1) * 2048 + coordinate_value);
                    ASSERT_EQ(result[element], expected) << message.name << " rank=" << rank << " element=" << element;
                }
            }
            const auto timing = computeStats(samples, message.send_bytes, message.name);
            std::printf("CAPTURED_PREFILL_COLLECTIVE,%s,participants=%d,send_bytes=%zu,receive_bytes=%zu,"
                        "layers=%d,samples=%d,median_us=%.3f,p5_us=%.3f,p95_us=%.3f,exact=1\n",
                message.name, num_devices_, message.send_bytes, receive_bytes,
                kLayers, kSamples, timing.median_us, timing.p5_us, timing.p95_us);
        }
    }

    /**
     * @brief Time A1's exact P4/H2560/M1 byte gather and ascending-rank FP32 fold.
     *
     * Immutable inputs and distinct fold outputs prevent recurrent accumulation.
     * Each retained graph contains 97 complete transactions; native events cover
     * device execution, not a host enqueue loop. This synthetic control has no
     * model, optional sidebands or claim of whole-model critical-path latency.
     * Protocol selection remains the original RCCL planner and process environment.
     */
#include "RCCLRankOrderedReplay.inc"

#ifdef LLAMINAR_RCCL_NATIVE_REPLAY_OWNER
/** @test Two independent model PMAs reuse the same live RCCL clique after actual graph retirement. */
TEST_F(Perf__RCCLAllreduceLatency, PeerPushCapturedOwnerReplacement)
{
    replayOwnerReplacement(llaminar2::RankOrderedQuotePolicy::ExplicitOnly);
}

/** @test The measured quartet uses the direct native graph without setting a transport diagnostic. */
TEST_F(Perf__RCCLAllreduceLatency, PeerPushAutomaticOwnerReplacement)
{
    ASSERT_EQ(std::getenv("LLAMINAR_RCCL_RANK_ORDERED_PUSH"), nullptr);
    replayOwnerReplacement(llaminar2::RankOrderedQuotePolicy::MeasuredDomain);
}

void Perf__RCCLAllreduceLatency::replayOwnerReplacement(llaminar2::RankOrderedQuotePolicy quote_policy)
{
    using namespace llaminar2;
    if (inactive_owner_) return;
    ASSERT_TRUE(initialized_);
    ASSERT_EQ(devices_.size(), static_cast<size_t>(num_devices_));
    const auto rank = test::originalPeerPushReplayWorldRank();
    constexpr auto owner = PhysicalMemoryOwner::LocalCollective;
    constexpr std::size_t columns = ownerReplacementColumns;
    const auto bom = CollectiveMemoryEstimator::localTP(1, columns, CollectiveBackendType::RCCL);
    std::vector<GlobalDeviceAddress> addresses;
    for (const auto &d : devices_) addresses.push_back(GlobalDeviceAddress::rocm(d.ordinal));
    std::vector<ncclLlaminarCompletionAuthority> previous;
    std::shared_ptr<PhysicalMemoryAuthority> prior_memory;
    for (int generation = 0; generation < 2; ++generation)
    {
        if (quote_policy == RankOrderedQuotePolicy::MeasuredDomain)
        {
            // Even after a prior generation releases its measured native communicator,
            // a model without an admitted peer budget gets its own original transport.
            const auto generic = createLocalTPContext(addresses, {}, CollectiveBackendType::RCCL);
            ASSERT_FALSE(generic->hasRankOrderedPeerPush());
            ASSERT_TRUE(generic->rankOrderedResources().empty());
        }
        auto tp = createLocalTPContext(addresses, {}, CollectiveBackendType::RCCL, quote_policy);
        ASSERT_TRUE(tp->hasRankOrderedPeerPush());
        const auto quote = tp->rankOrderedResources();
        ASSERT_EQ(quote.size(), addresses.size());
        PhysicalMemoryPlanBuilder plan;
        std::size_t host = 0;
        for (const auto &item : quote)
        {
            const auto bytes = item.device_bytes + bom.perDeviceBytes()
                + CollectiveMemoryEstimator::nativePipelineBoundaryBytes(CollectiveBackendType::RCCL);
            plan.add({rank, item.device, bytes, bytes}, owner, bytes);
            host += item.hostBytes();
        }
        plan.add({rank, DeviceId::cpu(), host, host}, owner, host);
        auto makeMemory = [&] {
            return std::make_shared<PhysicalMemoryAuthority>(
                std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(plan.build()), rank);
        };
        auto memory = makeMemory();
        ASSERT_NE(memory, prior_memory);
        ASSERT_TRUE(tp->reserveCollectiveResources(bom.backend_payload_capacity_bytes,
            bom.fp16_scratch_elements, memory));
        EXPECT_EQ(memory->reservedBytes(DeviceId::cpu(), owner), host);

        // A new authority cannot replace the original while its attachment is live.
        if (generation == 1)
        {
            auto foreign = makeMemory();
            try
            {
                EXPECT_FALSE(tp->reserveCollectiveResources(bom.backend_payload_capacity_bytes,
                    bom.fp16_scratch_elements, foreign));
            }
            catch (const std::logic_error &) {} // Closed by the earlier native control-word guard or attachment.
            EXPECT_EQ(foreign->reservedBytes(DeviceId::cpu(), owner), 0u);
        }

        struct Executable
        {
            int ordinal;
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            ~Executable()
            {
                (void)hipSetDevice(ordinal);
                if (exec) (void)hipGraphExecDestroy(exec);
                if (graph) (void)hipGraphDestroy(graph);
            }
        };
        std::vector<std::unique_ptr<Executable>> graphs;
        for (std::size_t at = 0; at < devices_.size(); ++at)
        {
            const auto native = tp->nativeCompletionAuthority(at);
            ASSERT_TRUE(native.valid());
            const auto identity = native.binding();
            if (generation == 0) previous.push_back(identity);
            else
            {
                EXPECT_EQ(identity.abortFlag, previous[at].abortFlag);
                EXPECT_EQ(identity.deviceCommunicator, previous[at].deviceCommunicator);
            }

            const auto &d = devices_[at];
            auto graph = std::make_unique<Executable>();
            graph->ordinal = d.ordinal;
            ASSERT_EQ(hipSetDevice(d.ordinal), hipSuccess);
            ASSERT_EQ(hipStreamBeginCapture(d.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
            const bool enqueued = tp->rankOrderedFP32OnStream(d.d_buffer, d.d_buffer + columns,
                d.d_buffer, NativeCollectiveRows(DeviceRowRange::fullyActive(1), columns),
                static_cast<int>(at), d.stream, "peer_attachment_lifecycle");
            ASSERT_EQ(hipStreamEndCapture(d.stream, &graph->graph), hipSuccess);
            ASSERT_TRUE(enqueued);
            ASSERT_EQ(hipGraphInstantiate(&graph->exec, graph->graph, nullptr, nullptr, 0), hipSuccess);
            graphs.push_back(std::move(graph));
        }
        for (int repeat = 0; repeat < 2; ++repeat)
        {
            const float base = static_cast<float>(generation * 10 + repeat * 3);
            for (std::size_t at = 0; at < devices_.size(); ++at)
            {
                const auto &d = devices_[at];
                std::array<float, columns> input;
                input.fill(base + static_cast<float>(at));
                ASSERT_EQ(hipSetDevice(d.ordinal), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(d.d_buffer, input.data(), sizeof(input),
                    hipMemcpyHostToDevice, d.stream), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(d.stream), hipSuccess); // Fixture input ownership.
                ASSERT_EQ(hipGraphLaunch(graphs[at]->exec, d.stream), hipSuccess);
                ASSERT_EQ(hipEventRecord(d.stop_event, d.stream), hipSuccess);
            }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            for (const auto &d : devices_)
            {
                ASSERT_EQ(hipSetDevice(d.ordinal), hipSuccess);
                auto status = hipEventQuery(d.stop_event);
                while (status == hipErrorNotReady && std::chrono::steady_clock::now() < deadline)
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    status = hipEventQuery(d.stop_event);
                }
                if (status != hipSuccess) tp->requestAbort();
                ASSERT_EQ(status, hipSuccess);
                std::array<float, columns> output;
                ASSERT_EQ(hipMemcpy(output.data(), d.d_buffer, sizeof(output), hipMemcpyDeviceToHost), hipSuccess);
                float expected = 0;
                for (std::size_t at = 0; at < devices_.size(); ++at) expected += base + static_cast<float>(at);
                for (const auto value : output) EXPECT_EQ(value, expected);
            }
        }
        graphs.clear(); // Exact terminal events retired before final captured reader release.
        tp.reset(); // The peer attachment retires, the original RCCL coordinator is pooled.
        EXPECT_EQ(memory->reservedBytes(DeviceId::cpu(), owner), 0u);
        for (const auto &item : quote) EXPECT_EQ(memory->reservedBytes(item.device, owner), 0u);
        prior_memory = std::move(memory);
    }
}
#endif


    TEST_F(Perf__RCCLAllreduceLatency, A1CanonicalRankOrderP4H2560M1)
    {
        if (!initialized_) GTEST_SKIP();
        if (num_devices_ != 4) GTEST_SKIP() << "Exact A1 selector requires LLAMINAR_RCCL_PERF_DEVICE_COUNT=4";
        constexpr int width = 2560, transactions = 97, warmups = 5, samples = 31;
        constexpr size_t bytes = width * sizeof(float);
        /** @brief Retire captured native work before fixture streams and communicators. */
        struct Lane
        {
            int device = -1;
            hipGraph_t graph = nullptr;
            hipGraphExec_t executable = nullptr;
            /** @brief Destroy each handle under its original device after completed samples. */
            ~Lane()
            {
                if (device < 0) return;
                (void)hipSetDevice(device);
                if (executable) (void)hipGraphExecDestroy(executable);
                if (graph) (void)hipGraphDestroy(graph);
            }
        };
        std::vector<Lane> lanes(4);
        std::array<std::vector<float>, 4> inputs;
        std::vector<float> expected(width, 0.0f);
        for (int rank = 0; rank < 4; ++rank)
        {
            lanes[rank].device = rank;
            inputs[rank].resize(width);
            for (int col = 0; col < width; ++col)
            {
                // Cancellation distinguishes ascending rank from common alternate trees.
                const float values[]{16777216.0f, 1.0f, -16777216.0f, float(1 + col % 7)};
                inputs[rank][col] = values[rank];
                volatile float rounded = expected[col] + values[rank];
                expected[col] = rounded;
            }
            ASSERT_EQ(hipSetDevice(rank), hipSuccess);
            ASSERT_EQ(hipMemcpyAsync(devices_[rank].d_buffer, inputs[rank].data(), bytes,
                hipMemcpyHostToDevice, devices_[rank].stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(devices_[rank].stream), hipSuccess);
        }
        std::array<hipError_t, 4> status{};
        std::array<rccl::ncclResult_t, 4> collective{};
        std::array<bool, 4> fold{};
        std::barrier entered(4), recorded(4);
        std::vector<std::thread> builders;
        for (int rank = 0; rank < 4; ++rank)
            builders.emplace_back([&, rank] {
                auto &d = devices_[rank];
                status[rank] = hipSetDevice(rank);
                if (status[rank] == hipSuccess)
                    status[rank] = hipStreamBeginCapture(d.stream, hipStreamCaptureModeRelaxed);
                const bool capturing = status[rank] == hipSuccess;
                entered.arrive_and_wait();
                collective[rank] = rccl::ncclSuccess;
                fold[rank] = true;
                const llaminar2::NativeCollectiveRows rows(
                    llaminar2::DeviceRowRange::fullyActive(1), width);
                if (capturing)
                    for (int n = 0; n < transactions; ++n)
                    {
                        collective[rank] = rccl::nativeRows(llaminar2::NativeRowCollective::AllGather,
                            d.d_buffer, d.d_buffer + width, rows, rccl::ncclFloat, rccl::ncclSum,
                            nullptr, comms_[rank], d.stream);
                        if (collective[rank] != rccl::ncclSuccess) break;
                        fold[rank] = llaminar2::launchROCmTPRankOrderedSumFP32(
                            d.d_buffer + width, d.d_buffer + 5 * width, size_t(width), 4, rank, d.stream);
                        if (!fold[rank]) break;
                    }
                recorded.arrive_and_wait();
                if (capturing) status[rank] = hipStreamEndCapture(d.stream, &lanes[rank].graph);
                if (status[rank] == hipSuccess && collective[rank] == rccl::ncclSuccess && fold[rank])
                    status[rank] = hipGraphInstantiate(&lanes[rank].executable, lanes[rank].graph, nullptr, nullptr, 0);
            });
        for (auto &thread : builders) thread.join();
        for (int rank = 0; rank < 4; ++rank)
        {
            ASSERT_EQ(status[rank], hipSuccess);
            ASSERT_EQ(collective[rank], rccl::ncclSuccess);
            ASSERT_TRUE(fold[rank]); ASSERT_NE(lanes[rank].executable, nullptr);
        }
        std::vector<double> slowest;
        for (int sample = -warmups; sample < samples; ++sample)
        {
            for (int rank = 0; rank < 4; ++rank)
            {
                auto &d = devices_[rank];
                ASSERT_EQ(hipSetDevice(rank), hipSuccess);
                ASSERT_EQ(hipEventRecord(d.start_event, d.stream), hipSuccess);
                ASSERT_EQ(hipGraphLaunch(lanes[rank].executable, d.stream), hipSuccess);
                ASSERT_EQ(hipEventRecord(d.stop_event, d.stream), hipSuccess);
            }
            double maximum = 0;
            for (int rank = 0; rank < 4; ++rank)
            {
                auto &d = devices_[rank];
                ASSERT_EQ(hipSetDevice(rank), hipSuccess);
                ASSERT_EQ(hipEventSynchronize(d.stop_event), hipSuccess);
                float ms = 0;
                ASSERT_EQ(hipEventElapsedTime(&ms, d.start_event, d.stop_event), hipSuccess);
                ASSERT_TRUE(std::isfinite(ms)); ASSERT_GT(ms, 0);
                const double us = double(ms) * 1000 / transactions;
                maximum = std::max(maximum, us);
                if (sample >= 0)
                    std::printf("A1_CANONICAL_SAMPLE,rank=%d,sample=%d,transactions=%d,us=%.9f,send_bytes=%zu,protocol_requested=%s\n",
                        rank, sample, transactions, us, bytes, std::getenv("NCCL_PROTO") ? std::getenv("NCCL_PROTO") : "auto");
            }
            if (sample >= 0) slowest.push_back(maximum);
        }
        for (int rank = 0; rank < 4; ++rank)
        {
            ASSERT_EQ(hipSetDevice(rank), hipSuccess);
            std::vector<float> result(width), original(width), banks(4 * width);
            ASSERT_EQ(hipMemcpy(result.data(), devices_[rank].d_buffer + 5 * width, bytes, hipMemcpyDeviceToHost), hipSuccess);
            ASSERT_EQ(hipMemcpy(original.data(), devices_[rank].d_buffer, bytes, hipMemcpyDeviceToHost), hipSuccess);
            ASSERT_EQ(hipMemcpy(banks.data(), devices_[rank].d_buffer + width, 4 * bytes, hipMemcpyDeviceToHost), hipSuccess);
            ASSERT_EQ(std::memcmp(result.data(), expected.data(), bytes), 0) << "rank=" << rank;
            ASSERT_EQ(std::memcmp(original.data(), inputs[rank].data(), bytes), 0);
            for (int source = 0; source < 4; ++source)
                ASSERT_EQ(std::memcmp(banks.data() + source * width, inputs[source].data(), bytes), 0);
        }
        const auto summary = computeStats(slowest, bytes, "A1 canonical synthetic no-sidebands");
        std::printf("A1_CANONICAL_SUMMARY,participants=4,H=2560,M=1,transactions=%d,samples=%d,median_us=%.9f,p5_us=%.9f,p95_us=%.9f,exact=1,scope=synthetic_no_sidebands\n",
            transactions, samples, summary.median_us, summary.p5_us, summary.p95_us);
    }

    /** @brief Separate diagnostic work classes without changing native collective arithmetic. */
    enum class A1CanonicalAttributionMode { Complete, GatherOnly, FoldOnly };

    /**
     * @brief Attribute fixed-row gather/fold cost and host-launch arrival bias.
     *
     * Each setup-selected graph uses the existing four immutable input banks,
     * original exact streams, communicators and rank-order fold. Modes/counts
     * are diagnostic graph identities, never production dispatch alternatives.
     * Native-event intervals include each participant's own host enqueue gap;
     * host launch timestamps are not a device-clock or arrival-time calibration.
     */
    TEST_F(Perf__RCCLAllreduceLatency, A1CanonicalRankOrderAttributionP4H2560M1)
    {
        if (!initialized_) GTEST_SKIP();
        if (num_devices_ != 4) GTEST_SKIP() << "Exact A1 attribution requires LLAMINAR_RCCL_PERF_DEVICE_COUNT=4";
        constexpr int width = 2560, ranks = 4, warmups = 5, samples = 31;
        constexpr size_t bytes = width * sizeof(float), guard_floats = 16;
        // Preserve the original offsets: input, four gathered rank banks, sum.
        constexpr size_t frame_floats = 6 * width + guard_floats;
        constexpr size_t frame_bytes = frame_floats * sizeof(float);
        static_assert(frame_bytes < MAX_BUFFER_BYTES);
        constexpr float poison = -12345.0f;
        const llaminar2::NativeCollectiveRows rows(
            llaminar2::DeviceRowRange::fullyActive(1), width);
        ASSERT_EQ(rows.bankElements(), size_t(width));
        ASSERT_EQ(rows.rows().capacity(), 1);
        ASSERT_EQ(rows.rows().countOwner(), nullptr);
        ASSERT_EQ(rows.payloadReceipt(), nullptr);
        std::array<std::vector<float>, ranks> inputs;
        std::vector<float> banks(ranks * width), expected(width, 0.0f);
        for (int rank = 0; rank < ranks; ++rank)
        {
            ASSERT_EQ(devices_[rank].ordinal, rank);
            ASSERT_NE(devices_[rank].stream, nullptr);
            ASSERT_NE(comms_[rank], nullptr);
            inputs[rank].resize(width);
            for (int col = 0; col < width; ++col)
            {
                const float values[]{16777216.0f, 1.0f, -16777216.0f, float(1 + col % 7)};
                inputs[rank][col] = values[rank];
                banks[rank * width + col] = values[rank];
                // Force one FP32 rounding at each original ascending-rank add.
                volatile float rounded = expected[col] + values[rank];
                expected[col] = rounded;
            }
        }
        /** @brief Retain native graphs until all successful sampled work has completed. */
        struct Lane
        {
            int device = -1;
            hipGraph_t graph = nullptr;
            hipGraphExec_t executable = nullptr;
            /** @brief Destroy original graph handles before fixture stream/communicator retirement. */
            ~Lane()
            {
                if (device < 0) return;
                (void)hipSetDevice(device);
                if (executable) (void)hipGraphExecDestroy(executable);
                if (graph) (void)hipGraphDestroy(graph);
            }
        };
        for (int transactions : {1, 97})
            for (const auto mode : {A1CanonicalAttributionMode::Complete,
                                   A1CanonicalAttributionMode::GatherOnly,
                                   A1CanonicalAttributionMode::FoldOnly})
            {
                const bool gather = mode != A1CanonicalAttributionMode::FoldOnly;
                const bool fold = mode != A1CanonicalAttributionMode::GatherOnly;
                const char *name = mode == A1CanonicalAttributionMode::Complete ? "complete" :
                    mode == A1CanonicalAttributionMode::GatherOnly ? "gather_only" : "fold_only";
                SCOPED_TRACE(::testing::Message() << name << " transactions=" << transactions);
                std::vector<Lane> lanes(ranks);
                std::array<std::vector<float>, ranks> initial, terminal;
                for (int rank = 0; rank < ranks; ++rank)
                {
                    lanes[rank].device = rank;
                    initial[rank].assign(frame_floats, poison);
                    std::copy(inputs[rank].begin(), inputs[rank].end(), initial[rank].begin());
                    if (!gather)
                        std::copy(banks.begin(), banks.end(), initial[rank].begin() + width);
                    terminal[rank] = initial[rank];
                    std::copy(banks.begin(), banks.end(), terminal[rank].begin() + width);
                    if (fold)
                        std::copy(expected.begin(), expected.end(), terminal[rank].begin() + 5 * width);
                }
                std::array<hipError_t, ranks> status{};
                std::array<rccl::ncclResult_t, ranks> collective{};
                std::array<bool, ranks> folded{};
                std::barrier entered(ranks), recorded(ranks);
                std::vector<std::thread> builders;
                for (int rank = 0; rank < ranks; ++rank)
                    builders.emplace_back([&, rank] {
                        auto &d = devices_[rank];
                        status[rank] = hipSetDevice(rank);
                        if (status[rank] == hipSuccess)
                            status[rank] = hipStreamBeginCapture(d.stream, hipStreamCaptureModeRelaxed);
                        const bool capturing = status[rank] == hipSuccess;
                        entered.arrive_and_wait();
                        const bool admitted = std::all_of(status.begin(), status.end(),
                            [](hipError_t value) { return value == hipSuccess; });
                        collective[rank] = rccl::ncclSuccess;
                        folded[rank] = true;
                        if (admitted)
                            for (int transaction = 0; transaction < transactions; ++transaction)
                            {
                                if (gather)
                                    collective[rank] = rccl::nativeRows(llaminar2::NativeRowCollective::AllGather,
                                        d.d_buffer, d.d_buffer + width, rows, rccl::ncclFloat, rccl::ncclSum,
                                        nullptr, comms_[rank], d.stream);
                                if (collective[rank] != rccl::ncclSuccess) break;
                                if (fold)
                                    folded[rank] = llaminar2::launchROCmTPRankOrderedSumFP32(
                                        d.d_buffer + width, d.d_buffer + 5 * width,
                                        size_t(width), ranks, rank, d.stream);
                                if (!folded[rank]) break;
                            }
                        recorded.arrive_and_wait();
                        if (capturing) status[rank] = hipStreamEndCapture(d.stream, &lanes[rank].graph);
                        if (admitted && status[rank] == hipSuccess &&
                            collective[rank] == rccl::ncclSuccess && folded[rank])
                            status[rank] = hipGraphInstantiate(&lanes[rank].executable, lanes[rank].graph, nullptr, nullptr, 0);
                    });
                for (auto &thread : builders) thread.join();
                for (int rank = 0; rank < ranks; ++rank)
                {
                    ASSERT_EQ(status[rank], hipSuccess);
                    ASSERT_EQ(collective[rank], rccl::ncclSuccess);
                    ASSERT_TRUE(folded[rank]); ASSERT_NE(lanes[rank].executable, nullptr);
                    ASSERT_EQ(hipSetDevice(rank), hipSuccess);
                    size_t node_count = 0;
                    ASSERT_EQ(hipGraphGetNodes(lanes[rank].graph,nullptr,&node_count),hipSuccess);
                    std::vector<hipGraphNode_t> nodes(node_count);
                    ASSERT_EQ(hipGraphGetNodes(lanes[rank].graph,nodes.data(),&node_count),hipSuccess);
                    size_t kernels = 0;
                    for (const auto node : nodes) {
                        hipGraphNodeType type{};
                        ASSERT_EQ(hipGraphNodeGetType(node,&type),hipSuccess);
                        ASSERT_NE(type,hipGraphNodeTypeGraph) << "Attribution requires directly inspectable retained kernels";
                        if (type == hipGraphNodeTypeKernel) ++kernels;
                    }
                    ASSERT_EQ(kernels,size_t(transactions)*(size_t(gather)+size_t(fold)));
                    std::printf("A1_CANONICAL_ATTRIBUTION_GRAPH,mode=%s,rank=%d,transactions=%d,"
                        "nodes=%zu,kernels=%zu,rows=1,elements_per_row=2560,receipt=unavailable_fixed_native_api\n",
                        name,rank,transactions,node_count,kernels);
                }
                std::vector<double> slowest;
                for (int sample = -warmups; sample < samples; ++sample)
                {
                    // Poison/reset outside event intervals, finish every setup
                    // copy before any rank starts its measured graph. No count
                    // or mutable model state is surfaced by this component.
                    for (int rank = 0; rank < ranks; ++rank)
                    {
                        ASSERT_EQ(hipSetDevice(rank), hipSuccess);
                        ASSERT_EQ(hipMemcpyAsync(devices_[rank].d_buffer, initial[rank].data(), frame_bytes,
                            hipMemcpyHostToDevice, devices_[rank].stream), hipSuccess);
                    }
                    for (int rank = 0; rank < ranks; ++rank)
                    {
                        ASSERT_EQ(hipSetDevice(rank), hipSuccess);
                        ASSERT_EQ(hipStreamSynchronize(devices_[rank].stream), hipSuccess);
                    }
                    const int rotation = (sample < 0 ? sample + warmups : sample) % ranks;
                    std::array<long long, ranks> host_start_ns{}, host_end_ns{};
                    for (int position = 0; position < ranks; ++position)
                    {
                        const int rank = (rotation + position) % ranks;
                        auto &d = devices_[rank];
                        ASSERT_EQ(hipSetDevice(rank), hipSuccess);
                        ASSERT_EQ(hipEventRecord(d.start_event, d.stream), hipSuccess);
                        host_start_ns[rank] = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
                        ASSERT_EQ(hipGraphLaunch(lanes[rank].executable, d.stream), hipSuccess);
                        host_end_ns[rank] = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
                        ASSERT_EQ(hipEventRecord(d.stop_event, d.stream), hipSuccess);
                    }
                    double maximum = 0;
                    std::array<double, ranks> total_us{};
                    // Join all four measured intervals before any diagnostic
                    // D2H copy can perturb a still-running peer's event span.
                    for (int rank = 0; rank < ranks; ++rank)
                    {
                        auto &d = devices_[rank];
                        ASSERT_EQ(hipSetDevice(rank), hipSuccess);
                        ASSERT_EQ(hipEventSynchronize(d.stop_event), hipSuccess);
                        float ms = 0;
                        ASSERT_EQ(hipEventElapsedTime(&ms, d.start_event, d.stop_event), hipSuccess);
                        ASSERT_TRUE(std::isfinite(ms)); ASSERT_GT(ms, 0);
                        total_us[rank] = double(ms) * 1000;
                        maximum = std::max(maximum, total_us[rank] / transactions);
                    }
                    for (int rank = 0; rank < ranks; ++rank)
                    {
                        auto &d = devices_[rank];
                        ASSERT_EQ(hipSetDevice(rank), hipSuccess);
                        std::vector<float> actual(frame_floats);
                        ASSERT_EQ(hipMemcpy(actual.data(), d.d_buffer, frame_bytes, hipMemcpyDeviceToHost), hipSuccess);
                        ASSERT_EQ(std::memcmp(actual.data(), terminal[rank].data(), frame_bytes), 0)
                            << "source/rank-bank/output/guard mismatch rank=" << rank;
                        std::printf("A1_CANONICAL_ATTRIBUTION_SAMPLE,mode=%s,rank=%d,sample=%d,warmup=%d,transactions=%d,"
                            "rotation=%d,launch_position=%d,total_us=%.9f,us=%.9f,host_launch_start_ns=%lld,"
                            "host_launch_end_ns=%lld,logical_send_bytes=%zu,logical_receive_bytes=%zu,"
                            "native_link_byte_receipt=unavailable,protocol_requested=%s,exact=1\n",
                            name, rank, sample, sample < 0 ? 1 : 0, transactions, rotation,
                            (rank - rotation + ranks) % ranks, total_us[rank], total_us[rank] / transactions,
                            host_start_ns[rank], host_end_ns[rank], gather ? bytes : size_t(0),
                            gather ? ranks * bytes : size_t(0),
                            std::getenv("NCCL_PROTO") ? std::getenv("NCCL_PROTO") : "auto");
                    }
                    std::fflush(stdout);
                    if (sample >= 0) slowest.push_back(maximum);
                }
                ASSERT_EQ(slowest.size(),size_t(samples));
                const auto summary = computeStats(slowest, gather ? bytes : 0,
                    std::string("A1 attribution ") + name);
                std::printf("A1_CANONICAL_ATTRIBUTION_SUMMARY,mode=%s,participants=4,H=2560,M=1,transactions=%d,"
                    "samples=%d,median_us=%.9f,p5_us=%.9f,p95_us=%.9f,exact=1,"
                    "scope=synthetic_no_sidebands_arrival_inclusive,production_change=0\n",
                    name, transactions, samples, summary.median_us, summary.p5_us, summary.p95_us);
                std::fflush(stdout);
            }
    }

    // ============================================================================
    // TEST 10: Prefill fused vs sequential
    // (Should we fuse all 56 allreduces into one larger allreduce?)
    // ============================================================================

    TEST_F(Perf__RCCLAllreduceLatency, PrefillFusedVsSequential_8_5MB)
    {
        if (!initialized_)
            GTEST_SKIP();

        constexpr size_t PREFILL_FLOATS = 596 * 3584; // 2,138,368 per allreduce
        constexpr int N_ALLREDUCES = 56;
        constexpr int PREFILL_BENCH_ITERS = 100;

        std::vector<std::pair<std::string, LatencyResult>> rows;

        // A: 56 individual allreduces, synced after each
        {
            std::vector<double> samples;
            samples.reserve(PREFILL_BENCH_ITERS);

            for (int iter = 0; iter < PREFILL_BENCH_ITERS; ++iter)
            {
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t0 = std::chrono::high_resolution_clock::now();

                for (int ar = 0; ar < N_ALLREDUCES; ++ar)
                {
                    RCCL_CHECK(rccl::ncclGroupStart());
                    for (int i = 0; i < num_devices_; ++i)
                    {
                        HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                        RCCL_CHECK(rccl::ncclAllReduce(
                            devices_[i].d_buffer, devices_[i].d_buffer, PREFILL_FLOATS,
                            rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                    }
                    RCCL_CHECK(rccl::ncclGroupEnd());

                    for (int i = 0; i < num_devices_; ++i)
                    {
                        HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                        HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                    }
                }

                auto t1 = std::chrono::high_resolution_clock::now();
                samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }

            auto r = computeStats(samples, static_cast<size_t>(PREFILL_FLOATS) * 4 * N_ALLREDUCES, "56x synced");
            rows.emplace_back("56x 8.5MB (synced each)", r);
        }

        // B: 56 allreduces batched in ncclGroupStart/End pairs (no sync between)
        {
            std::vector<double> samples;
            samples.reserve(PREFILL_BENCH_ITERS);

            for (int iter = 0; iter < PREFILL_BENCH_ITERS; ++iter)
            {
                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t0 = std::chrono::high_resolution_clock::now();

                for (int ar = 0; ar < N_ALLREDUCES; ++ar)
                {
                    RCCL_CHECK(rccl::ncclGroupStart());
                    for (int i = 0; i < num_devices_; ++i)
                    {
                        HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                        RCCL_CHECK(rccl::ncclAllReduce(
                            devices_[i].d_buffer, devices_[i].d_buffer, PREFILL_FLOATS,
                            rccl::ncclFloat, rccl::ncclSum, comms_[i], devices_[i].stream));
                    }
                    RCCL_CHECK(rccl::ncclGroupEnd());
                }

                for (int i = 0; i < num_devices_; ++i)
                {
                    HIP_CHECK(hipSetDevice(devices_[i].ordinal));
                    HIP_CHECK(hipStreamSynchronize(devices_[i].stream));
                }

                auto t1 = std::chrono::high_resolution_clock::now();
                samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }

            auto r = computeStats(samples, static_cast<size_t>(PREFILL_FLOATS) * 4 * N_ALLREDUCES, "56x rapid-fire");
            rows.emplace_back("56x 8.5MB (rapid-fire, sync at end)", r);
        }

        // C: Single massive allreduce (if we could fuse all residuals)
        // NOTE: This doesn't reflect reality (can't fuse across layers), but shows bandwidth ceiling
        {
            // 56 × 2,138,368 = 119,748,608 floats = ~457 MB — too big for our buffer
            // Instead, test 2-layer fusion: 4 × 8.5MB batched in one group
            constexpr int BATCH_2LAYER = 4;
            auto batch4 = benchBatchedAllreduce(PREFILL_FLOATS, BATCH_2LAYER, "4x8.5MB batched");
            rows.emplace_back("4x 8.5MB batched (2-layer fusion)", batch4);
        }

        renderComparisonTable("PREFILL: Synced vs Rapid-fire vs Fused (8.5 MB allreduces)", rows);
    }

} // anonymous namespace

#else // !HAVE_ROCM

TEST(Perf__RCCLAllreduceLatency, SkippedNoROCm)
{
    GTEST_SKIP() << "RCCL allreduce benchmark requires HAVE_ROCM";
}

#endif // HAVE_ROCM
