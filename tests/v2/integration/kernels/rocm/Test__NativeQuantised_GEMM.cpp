/**
 * @file Test__NativeQuantised_GEMM.cpp
 * @brief Integration tests for ALL native-quantised GEMM kernel dispatch paths (M > 1)
 *
 * The native-quantised GEMM system has multiple kernel variants selected by a
 * dispatch heuristic based on N, K, and M.  This test file exercises every
 * dispatch path for correctness by comparing GPU output against a hipBLAS
 * FP32 SGEMM reference (dequantize weights → dense FP32 matmul via hipBLAS).
 *
 * Dispatch paths tested:
 *
 *   1. STREAMING (N >= 16384 && K <= 4096)
 *      - Barrier-free, LDS-free register streaming.
 *      - Shapes: LM_Head (N=20480 proxy), 7B FFN_Up (N=18944), boundary (N=16384)
 *
 *   2. N128 / M16 / 3-wave  (N > K, total_wgs <= 256)
 *      - Cooperative-LDS kernel, 3-wave occupancy, small grids.
 *      - Shape: 0.5B FFN_Up (N=4864, K=896) at small M
 *
 *   3. N128 / M32 / 2-wave  (N > K, total_wgs > 256)
 *      - Cooperative-LDS kernel, 2-wave occupancy, better tile efficiency.
 *      - Shape: 3B FFN_Up (N=11008, K=2048) at large M
 *
 *   4. N64 / M16 / 3-wave  (N <= K, total_wgs_m16 <= 128)
 *      - Cooperative-LDS kernel, N64 tile, 3-wave small-grid path.
 *      - Shape: 0.5B AttnOut (N=896, K=896) at small M
 *
 *   5. N64 / M16..M64 / 2-wave  (N <= K, larger grids)
 *      - Cooperative-LDS kernel, N64 tile, M_TILE selected by M.
 *      - Shapes: 0.5B FFN_Dn (N=896, K=4864), 7B FFN_Dn (N=3584, K=18944)
 *
 * Formats tested: All 15 native-quantised GEMM formats (Q4_0, IQ4_NL, Q4_1, Q5_0,
 * Q5_1, Q6_K, Q3_K, Q2_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M).
 *
 * M values: 1, 7, 16, 17, 32, 33, 64 — covering exact tile boundaries,
 * non-tile-aligned M (boundary tiles), and M=1 (GEMV fallback).
 *
 * The prepared-Q8 producer regression additionally exercises two original
 * physical layouts at one installed exact key, with captured native replay
 * checked byte-for-byte against its own public serial-M1 program.
 *
 * @note Requires ROCm device and build_v2_integration.
 */

#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "kernels/rocm/gemm/ROCmQuantisedGemmKernel.h"
#include "kernels/rocm/gemm/ROCmVNNIPrefillLaunch.h"
#include "backends/rocm/HIPGraphCapture.h"
#include "backends/GPUDeviceContextPool.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "tensors/Tensors.h"
#include "utils/Logger.h"
#include "../../../utils/TestTensorFactory.h"

#ifdef HAVE_ROCM
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#endif

using namespace llaminar2;
using namespace llaminar2::rocm;
using namespace llaminar2::test;

namespace
{

    // =============================================================================
    // Helpers
    // =============================================================================

    float cosineSimilarity(const float *a, const float *b, size_t n)
    {
        double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
        for (size_t i = 0; i < n; ++i)
        {
            dot += static_cast<double>(a[i]) * b[i];
            norm_a += static_cast<double>(a[i]) * a[i];
            norm_b += static_cast<double>(b[i]) * b[i];
        }
        if (norm_a == 0.0 || norm_b == 0.0)
            return 0.0f;
        return static_cast<float>(dot / (std::sqrt(norm_a) * std::sqrt(norm_b)));
    }

    float maxAbsError(const float *a, const float *b, size_t n)
    {
        float max_err = 0.0f;
        for (size_t i = 0; i < n; ++i)
            max_err = std::max(max_err, std::fabs(a[i] - b[i]));
        return max_err;
    }

    size_t firstBitwiseMismatchIndex(const std::vector<float> &lhs,
                                     const std::vector<float> &rhs)
    {
        const size_t count = std::min(lhs.size(), rhs.size());
        for (size_t i = 0; i < count; ++i)
        {
            if (std::memcmp(&lhs[i], &rhs[i], sizeof(float)) != 0)
            {
                return i;
            }
        }

        return (lhs.size() == rhs.size()) ? lhs.size() : count;
    }

#ifdef HAVE_ROCM
    /**
     * @brief Waits at an explicit integration-test observation boundary.
     *
     * Production ordering remains entirely stream/event driven.  A test that
     * must inspect host-visible results, begin capture after a warm-up launch,
     * or destroy a completed graph may wait for this one recorded event.  This
     * deliberately avoids device-wide and stream-wide synchronization, which
     * would hide missing producer publication or consumer event joins.
     *
     * @param stream ROCm stream whose preceding work must be complete.
     * @return true when the event was created, recorded, observed, and
     *         destroyed successfully.
     */
    bool waitForROCmTestBoundary(hipStream_t stream)
    {
        hipEvent_t event = nullptr;
        if (hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess)
        {
            return false;
        }

        const hipError_t record_status = hipEventRecord(event, stream);
        const hipError_t wait_status =
            record_status == hipSuccess ? hipEventSynchronize(event) : record_status;
        const hipError_t destroy_status = hipEventDestroy(event);
        return record_status == hipSuccess &&
               wait_status == hipSuccess &&
               destroy_status == hipSuccess;
    }

    /// hipBLAS FP32 reference GEMM: C[i,j] = sum_k(A[i,k] * W[j,k])
    /// A is [M x K] row-major, W is [N x K] row-major (weight layout)
    /// Row-major C = A * W^T is computed via the column-major identity:
    ///   C' = W'^T * A'  (where X' denotes the col-major view of row-major X)
    bool hipblasFP32Gemm(const float *A_host, const float *W_host, float *C_host,
                         int M, int N, int K)
    {
        hipblasHandle_t handle;
        if (hipblasCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;

        const size_t size_A = static_cast<size_t>(M) * K * sizeof(float);
        const size_t size_W = static_cast<size_t>(N) * K * sizeof(float);
        const size_t size_C = static_cast<size_t>(M) * N * sizeof(float);

        float *d_A = nullptr, *d_W = nullptr, *d_C = nullptr;
        (void)hipMalloc(&d_A, size_A);
        (void)hipMalloc(&d_W, size_W);
        (void)hipMalloc(&d_C, size_C);

        (void)hipMemcpy(d_A, A_host, size_A, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_W, W_host, size_W, hipMemcpyHostToDevice);

        const float alpha = 1.0f, beta = 0.0f;
        hipblasStatus_t status = hipblasSgemm(
            handle,
            HIPBLAS_OP_T,   // transpose W' (col-major view of row-major W[N,K])
            HIPBLAS_OP_N,   // no transpose A' (col-major view of row-major A[M,K])
            N, M, K,        // m=N, n=M, k=K
            &alpha,
            d_W, K,         // lda = K (W' is [K,N] col-major)
            d_A, K,         // ldb = K (A' is [K,M] col-major)
            &beta,
            d_C, N          // ldc = N (C' is [N,M] col-major)
        );

        const hipError_t copy_status =
            hipMemcpy(C_host, d_C, size_C, hipMemcpyDeviceToHost);

        (void)hipFree(d_A);
        (void)hipFree(d_W);
        (void)hipFree(d_C);
        hipblasDestroy(handle);
        return status == HIPBLAS_STATUS_SUCCESS && copy_status == hipSuccess;
    }
#endif

    // =============================================================================
    // Test parameter
    // =============================================================================

    struct GEMMTestParam
    {
        std::string name;
        std::string format; // e.g. "Q4_0", "IQ4_NL", "Q4_1", etc.
        int N, K, M;
        std::string dispatch; // Expected dispatch path (for documentation only)
        float min_cosine;
    };

    std::string paramName(const ::testing::TestParamInfo<GEMMTestParam> &info)
    {
        return info.param.name;
    }

    // =============================================================================
    // Fixture
    // =============================================================================

    class NativeQuantisedGEMMTest
        : public ::testing::Test,
          public ::testing::WithParamInterface<GEMMTestParam>
    {
    protected:
        void SetUp() override
        {
#ifdef HAVE_ROCM
            int count = 0;
            hipError_t err = hipGetDeviceCount(&count);
            has_gpu_ = (err == hipSuccess && count > 0);
            if (has_gpu_)
            {
                hipDeviceProp_t props;
                (void)hipGetDeviceProperties(&props, 0);
                gpu_name_ = std::string(props.name) + " (" + props.gcnArchName + ")";
                ASSERT_EQ(
                    hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking),
                    hipSuccess);
            }
#else
            has_gpu_ = false;
#endif
        }

        void TearDown() override
        {
#ifdef HAVE_ROCM
            if (stream_)
            {
                EXPECT_EQ(hipStreamDestroy(stream_), hipSuccess);
                stream_ = nullptr;
            }
#endif
        }

        bool has_gpu_ = false;
        std::string gpu_name_;

#ifdef HAVE_ROCM
        /// Explicit stream shared by transfers, kernels, and test observations.
        hipStream_t stream_ = nullptr;
        std::unique_ptr<DeviceWorkspaceManager> workspace_;

        bool setupWorkspace(ROCmQuantisedGemmKernel &kernel, int M, int N, int K)
        {
            auto reqs = kernel.getWorkspaceRequirements(M, N, K);
            size_t ws_bytes = std::max(static_cast<size_t>(256 * 1024 * 1024),
                                       static_cast<size_t>(reqs.total_bytes() * 2));
            workspace_ = std::make_unique<DeviceWorkspaceManager>(
                DeviceId::rocm(0), ws_bytes);
            if (!workspace_->allocate(reqs))
            {
                LOG_ERROR("Workspace allocation failed (" << ws_bytes << " bytes)");
                return false;
            }
            kernel.bindWorkspace(workspace_.get());
            return true;
        }

        void cleanupWorkspace(ROCmQuantisedGemmKernel &kernel)
        {
            if (workspace_)
                kernel.unbindWorkspace();
        }
#endif
    };

    // =============================================================================
    // Core test body: GPU vs CPU FP32 reference
    // =============================================================================

    TEST_P(NativeQuantisedGEMMTest, MatchesFP32Reference)
    {
#ifndef HAVE_ROCM
        GTEST_SKIP() << "HAVE_ROCM not defined";
#else
        if (!has_gpu_)
            GTEST_SKIP() << "No ROCm device";

        const auto &p = GetParam();

        LOG_INFO("[NativeQuantised_GEMM] " << p.name
                                      << "  format=" << p.format
                                      << "  M=" << p.M << " N=" << p.N << " K=" << p.K
                                      << "  dispatch=" << p.dispatch
                                      << "  GPU=" << gpu_name_);

        // 1. Create quantized weights [N x K]
        std::unique_ptr<TensorBase> weights;
        const auto sz = std::make_pair(static_cast<size_t>(p.N), static_cast<size_t>(p.K));
        if (p.format == "Q4_0")
            weights = TestTensorFactory::createQ4_0Random({sz.first, sz.second});
        else if (p.format == "IQ4_NL")
            weights = TestTensorFactory::createIQ4_NLRandom({sz.first, sz.second});
        else if (p.format == "IQ4_XS")
            weights = TestTensorFactory::createIQ4_XSRandom({sz.first, sz.second});
        else if (p.format == "Q4_1")
            weights = TestTensorFactory::createQ4_1Random({sz.first, sz.second});
        else if (p.format == "Q5_0")
            weights = TestTensorFactory::createQ5_0Random({sz.first, sz.second});
        else if (p.format == "Q5_1")
            weights = TestTensorFactory::createQ5_1Random({sz.first, sz.second});
        else if (p.format == "Q6_K")
            weights = TestTensorFactory::createQ6_KRandom({sz.first, sz.second});
        else if (p.format == "Q3_K")
            weights = TestTensorFactory::createQ3_KRandom({sz.first, sz.second});
        else if (p.format == "Q2_K")
            weights = TestTensorFactory::createQ2_KRandom({sz.first, sz.second});
        else if (p.format == "Q2_0")
            weights = TestTensorFactory::createQ2_0Random({sz.first, sz.second});
        else if (p.format == "IQ3_S")
            weights = TestTensorFactory::createIQ3_SRandom({sz.first, sz.second});
        else if (p.format == "IQ3_XXS")
            weights = TestTensorFactory::createIQ3_XXSRandom({sz.first, sz.second});
        else if (p.format == "IQ2_S")
            weights = TestTensorFactory::createIQ2_SRandom({sz.first, sz.second});
        else if (p.format == "IQ2_XS")
            weights = TestTensorFactory::createIQ2_XSRandom({sz.first, sz.second});
        else if (p.format == "IQ2_XXS")
            weights = TestTensorFactory::createIQ2_XXSRandom({sz.first, sz.second});
        else if (p.format == "IQ1_S")
            weights = TestTensorFactory::createIQ1_SRandom({sz.first, sz.second});
        else if (p.format == "IQ1_M")
            weights = TestTensorFactory::createIQ1_MRandom({sz.first, sz.second});
        else if (p.format == "MXFP4")
            weights = TestTensorFactory::createMXFP4Random({sz.first, sz.second});
        else
            FAIL() << "Unknown format: " << p.format;

        ASSERT_NE(weights, nullptr);

        // 2. Dequantize to FP32 reference
        std::vector<float> W_fp32(static_cast<size_t>(p.N) * p.K);
        weights->to_fp32(W_fp32.data());

        // 3. Pack for ROCm
        ROCmPackedWeights packed;
        ASSERT_TRUE(packWeightsToROCm(weights.get(), packed));
        ASSERT_FALSE(packed.native_quantised_payload.empty());

        // 4. Kernel + workspace
        ROCmQuantisedGemmKernel kernel(&packed, 0);
        kernel.setGPUStream(stream_);
        ASSERT_TRUE(setupWorkspace(kernel, p.M, p.N, p.K));

        // 5. Random input [M x K], zero-init output [M x N]
        auto input = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(p.M), static_cast<size_t>(p.K)});
        auto output_gpu = TestTensorFactory::createFP32(
            {static_cast<size_t>(p.M), static_cast<size_t>(p.N)});

        // 5b. Upload input to GPU and allocate output on device
        ASSERT_TRUE(input->ensureOnDevice(DeviceId::rocm(0), stream_))
            << p.name << ": failed to upload input to device";
        ASSERT_TRUE(output_gpu->allocateOnDevice(DeviceId::rocm(0), stream_))
            << p.name << ": failed to allocate output on device";

        // 6. GPU GEMM
        ASSERT_TRUE(kernel.multiply_tensor(input.get(), output_gpu.get(),
                                           p.M, p.N, p.K))
            << p.name << ": multiply_tensor failed";

        // 7. hipBLAS FP32 reference (fast GPU-based ground truth)
        const float *input_host = input->data(); // triggers D2H if needed
        std::vector<float> ref(static_cast<size_t>(p.M) * p.N);
        ASSERT_TRUE(hipblasFP32Gemm(input_host, W_fp32.data(), ref.data(), p.M, p.N, p.K))
            << p.name << ": hipBLAS reference GEMM failed";

        // 8. Compare — per-row cosine + overall
        ASSERT_TRUE(output_gpu->ensureOnHost(stream_))
            << p.name << ": failed to observe event-published GPU output";
        const float *gpu = output_gpu->data();
        float worst_cos = 1.0f;
        int worst_row = -1;

        for (int r = 0; r < p.M; ++r)
        {
            float cos = cosineSimilarity(
                gpu + r * p.N, ref.data() + r * p.N, static_cast<size_t>(p.N));
            if (cos < worst_cos)
            {
                worst_cos = cos;
                worst_row = r;
            }
            // Spot-check NaN/Inf
            for (int c = 0; c < std::min(p.N, 512); ++c)
            {
                ASSERT_FALSE(std::isnan(gpu[r * p.N + c]))
                    << p.name << " row=" << r << " col=" << c << " is NaN";
                ASSERT_FALSE(std::isinf(gpu[r * p.N + c]))
                    << p.name << " row=" << r << " col=" << c << " is Inf";
            }
        }

        float overall_cos = cosineSimilarity(
            gpu, ref.data(), static_cast<size_t>(p.M) * p.N);
        float mae = maxAbsError(
            gpu, ref.data(), static_cast<size_t>(p.M) * p.N);

        LOG_INFO("[NativeQuantised_GEMM] " << p.name
                                      << "  overall_cos=" << overall_cos
                                      << "  worst_row_cos=" << worst_cos << " (row " << worst_row << ")"
                                      << "  max_abs_err=" << mae);

        EXPECT_GT(overall_cos, p.min_cosine)
            << p.name << ": overall cosine " << overall_cos
            << " < " << p.min_cosine;
        EXPECT_GT(worst_cos, p.min_cosine - 0.005f)
            << p.name << ": worst row cosine " << worst_cos
            << " (row " << worst_row << ")";

        cleanupWorkspace(kernel);
#endif
    }

    /**
     * @test Representative native-quantised GEMM dispatches are bitwise stable.
     *
     * Guards against the CUDA-style failure modes we just fixed there:
     * repeated-run drift from split-K atomics or shared scratch reuse.
     * Native ROCm GEMM should be deterministic because each output element is
     * written exactly once, but this test keeps that property under CI.
     */
    TEST_F(NativeQuantisedGEMMTest, Q4_0_RepeatedRuns_AreBitwiseStable_AcrossDispatchFamilies)
    {
#ifndef HAVE_ROCM
        GTEST_SKIP() << "HAVE_ROCM not defined";
#else
        if (!has_gpu_)
        {
            GTEST_SKIP() << "No ROCm device";
        }

        struct DeterminismShape
        {
            const char *name;
            int M;
            int N;
            int K;
        };

        const std::vector<DeterminismShape> shapes = {
            {"streaming_lm_head_proxy", 16, 20480, 896},
            {"n128_cooperative_ffn_up", 16, 4864, 896},
            {"n64_cooperative_ffn_down", 128, 896, 4864},
        };
        constexpr int kRepeatRuns = 4;

        for (const auto &shape : shapes)
        {
            LOG_INFO("[NativeQuantised_GEMM] Determinism check " << shape.name
                                                            << " M=" << shape.M
                                                            << " N=" << shape.N
                                                            << " K=" << shape.K);

            auto weights = TestTensorFactory::createQ4_0Random(
                {static_cast<size_t>(shape.N), static_cast<size_t>(shape.K)});
            ASSERT_NE(weights, nullptr) << shape.name;

            ROCmPackedWeights packed;
            ASSERT_TRUE(packWeightsToROCm(weights.get(), packed)) << shape.name;
            ASSERT_FALSE(packed.native_quantised_payload.empty()) << shape.name;

            ROCmQuantisedGemmKernel kernel(&packed, 0);
            kernel.setGPUStream(stream_);
            ASSERT_TRUE(setupWorkspace(kernel, shape.M, shape.N, shape.K)) << shape.name;

            auto input = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(shape.M), static_cast<size_t>(shape.K)});
            auto output_gpu = TestTensorFactory::createFP32(
                {static_cast<size_t>(shape.M), static_cast<size_t>(shape.N)});

            ASSERT_TRUE(input->ensureOnDevice(DeviceId::rocm(0), stream_)) << shape.name;
            ASSERT_TRUE(output_gpu->allocateOnDevice(DeviceId::rocm(0), stream_))
                << shape.name;

            std::vector<float> reference;
            for (int run = 0; run < kRepeatRuns; ++run)
            {
                ASSERT_TRUE(kernel.multiply_tensor(input.get(), output_gpu.get(),
                                                   shape.M, shape.N, shape.K))
                    << shape.name << " run=" << run;
                ASSERT_TRUE(output_gpu->ensureOnHost(stream_))
                    << shape.name << " run=" << run;

                const float *gpu = output_gpu->data();
                std::vector<float> snapshot(
                    gpu, gpu + static_cast<size_t>(shape.M) * shape.N);

                if (run == 0)
                {
                    reference = std::move(snapshot);
                    continue;
                }

                const size_t mismatch = firstBitwiseMismatchIndex(reference, snapshot);
                EXPECT_EQ(mismatch, reference.size())
                    << shape.name
                    << " run=" << run
                    << " first_mismatch=" << mismatch
                    << " reference=" << reference[mismatch]
                    << " candidate=" << snapshot[mismatch];

                if (mismatch != reference.size())
                {
                    break;
                }
            }

            cleanupWorkspace(kernel);
        }
#endif
    }

    TEST_F(NativeQuantisedGEMMTest, IQ3S_GDNPaddedPrefillFusedProjectionGraphCaptures)
    {
#ifndef HAVE_ROCM
        GTEST_SKIP() << "HAVE_ROCM not defined";
#else
        if (!has_gpu_)
        {
            GTEST_SKIP() << "No ROCm device";
        }

        const int M = 2560;
        const int K = 2048;
        const int N_qkv = 6144;
        const int N_z = 2048;

        auto w_qkv = TestTensorFactory::createIQ3_SRandom(
            {static_cast<size_t>(N_qkv), static_cast<size_t>(K)});
        auto w_z = TestTensorFactory::createIQ3_SRandom(
            {static_cast<size_t>(N_z), static_cast<size_t>(K)});
        ASSERT_NE(w_qkv, nullptr);
        ASSERT_NE(w_z, nullptr);

        ROCmPackedWeights packed_qkv;
        ROCmPackedWeights packed_z;
        ASSERT_TRUE(packWeightsToROCm(w_qkv.get(), packed_qkv));
        ASSERT_TRUE(packWeightsToROCm(w_z.get(), packed_z));
        ASSERT_FALSE(packed_qkv.native_quantised_payload.empty());
        ASSERT_FALSE(packed_z.native_quantised_payload.empty());

        ROCmQuantisedGemmKernel qkv_kernel(&packed_qkv, 0);
        ROCmQuantisedGemmKernel z_kernel(&packed_z, 0);
        qkv_kernel.setGPUStream(stream_);
        z_kernel.setGPUStream(stream_);

        auto reqs = qkv_kernel.getWorkspaceRequirements(M, N_qkv, K);
        const size_t workspace_bytes = std::max(
            static_cast<size_t>(256 * 1024 * 1024),
            static_cast<size_t>(reqs.total_bytes() * 2));
        workspace_ = std::make_unique<DeviceWorkspaceManager>(
            DeviceId::rocm(0), workspace_bytes);
        ASSERT_TRUE(workspace_->allocate(reqs));
        qkv_kernel.bindWorkspace(workspace_.get());
        z_kernel.bindWorkspace(workspace_.get());

        auto input = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(M), static_cast<size_t>(K)});
        auto qkv_output = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(N_qkv)});
        auto z_output = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(N_z)});

        ASSERT_TRUE(input->ensureOnDevice(DeviceId::rocm(0), stream_));
        ASSERT_TRUE(qkv_output->allocateOnDevice(DeviceId::rocm(0), stream_));
        ASSERT_TRUE(z_output->allocateOnDevice(DeviceId::rocm(0), stream_));

        std::vector<ITensorGemm::TensorProjectionDesc> projections;
        projections.emplace_back(&qkv_kernel, qkv_output.get(), N_qkv, nullptr, "qkv");
        projections.emplace_back(&z_kernel, z_output.get(), N_z, nullptr, "z");

        ASSERT_TRUE(qkv_kernel.multiply_fused_tensor(input.get(), projections, M, K))
            << "Packed IQ3_S native-quantised GDN padded prefill warmup failed";
        ASSERT_TRUE(waitForROCmTestBoundary(stream_));

        auto capture_owner = GPUDeviceContextPool::instance().retainAMDContext(0)->createGraphCapture(stream_);
        auto &capture = *capture_owner;
        ScopedBackendGraphCapture capture_transaction(
            capture,
            "NativeQuantisedGEMMTest.IQ3S_GDNPaddedPrefillFusedProjectionGraphCaptures");
        ASSERT_TRUE(capture_transaction.begin());
        const bool launch_ok = qkv_kernel.multiply_fused_tensor(
            input.get(), projections, M, K);
        capture_transaction.finish();

        ASSERT_TRUE(launch_ok)
            << "Packed IQ3_S native-quantised GDN padded prefill launch failed during graph capture";
        ASSERT_TRUE(capture.instantiate());
        ASSERT_TRUE(capture.launch());
        ASSERT_TRUE(waitForROCmTestBoundary(stream_));
        qkv_kernel.unbindWorkspace();
        z_kernel.unbindWorkspace();
#endif
    }


    /**
     * @test Native signed-Q8 and expanded INT8 retain distinct prepared authority.
     *
     * The installed M64/N512/K5120 entry belongs to INT8 V3. Native Q8 bytes
     * originate from the same tensor's format-owned block packer and enter the
     * real public prepared-weight constructor. They must capture their existing
     * native producer, whose complete output equals independent serial M1 rows.
     * No exact native-Q8 winner or changed source arithmetic is introduced.
     */
    TEST_F(NativeQuantisedGEMMTest, NativeQ8PreparedFamilyDoesNotConsumeInt8ExactRow)
    {
#ifndef HAVE_ROCM
        GTEST_SKIP() << "HAVE_ROCM not defined";
#else
        ASSERT_TRUE(has_gpu_) << "Explicit ROCm regression requires a physical device";
        constexpr int M = 64, N = 512, K = 5120;
        const DeviceId device = DeviceId::rocm(0);
        auto source = TestTensorFactory::createQ8_0Random({N, K});
        ASSERT_NE(source, nullptr);
        const auto *unpackable = dynamic_cast<const IINT8Unpackable *>(source.get());
        ASSERT_NE(unpackable, nullptr);
        const auto *format = unpackable->vnniFormatInfo();
        ASSERT_NE(format, nullptr);
        ASSERT_EQ(format->codebook_id, 19);
        ASSERT_EQ(format->payload_bytes, 32);
        ROCmPackedWeights int8_packed, native_packed;
        ASSERT_TRUE(packWeightsToROCm(source.get(), int8_packed));
        ASSERT_TRUE(packWeightsToROCm(source.get(), native_packed));
        ASSERT_TRUE(int8_packed.native_quantised_payload.empty());
        ASSERT_TRUE(native_packed.native_quantised_payload.empty());
        ASSERT_TRUE(native_packed.native_source_identity.present);
        ASSERT_EQ(native_packed.native_source_identity.codebook_id, 19);

        // This is the original tensor's production-native K32 layout, not a
        // reinterpretation of the expanded INT8 VNNI buffer or a fake decoder.
        constexpr int groups = K / 32;
        const std::size_t blocks = static_cast<std::size_t>(N) * groups;
        native_packed.native_quantised_payload.resize(blocks * format->payload_bytes);
        native_packed.native_quantised_scales.resize(blocks);
        native_packed.native_quantised_codebook_id = format->codebook_id;
        native_packed.native_quantised_blocks_per_row = groups;
        VnniPackContext pack{};
        pack.raw_bytes = static_cast<const std::uint8_t *>(source->raw_data());
        pack.N = N; pack.K = K; pack.blocks_per_row = groups;
        pack.payload_bytes = format->payload_bytes;
        pack.payload_array = native_packed.native_quantised_payload.data();
        pack.scales_array = native_packed.native_quantised_scales.data();
        for (int column = 0; column < N; ++column)
            for (int group = 0; group < groups; ++group)
                unpackable->packVnniBlock(pack, column, column, group);

        auto input = TestTensorFactory::createFP32Random({M, K});
        auto native_output = TestTensorFactory::createFP32({M, N});
        auto int8_output = TestTensorFactory::createFP32({M, N});
        auto row_output = TestTensorFactory::createFP32({1, N});
        auto oracle_bank = TestTensorFactory::createFP32({M, N});
        ASSERT_TRUE(input->ensureOnDevice(device, stream_));
        for (auto *tensor : {native_output.get(), int8_output.get(), row_output.get(), oracle_bank.get()})
            ASSERT_TRUE(tensor->allocateOnDevice(device, stream_));
        ROCmQuantisedGemmKernel native(&native_packed, 0), expanded(&int8_packed, 0);
        native.setGPUStream(stream_); expanded.setGPUStream(stream_);
        ASSERT_TRUE(setupWorkspace(native, M, N, K));
        expanded.bindWorkspace(workspace_.get());

        // Materialize original weights/workspace outside capture. The ordinary
        // packed owner must continue selecting the already measured INT8 V3 row.
        clearVNNIPrefillLaunch();
        ASSERT_TRUE(expanded.multiply_tensor(input.get(), int8_output.get(), M, N, K));
        ASSERT_TRUE(waitForROCmTestBoundary(stream_));
        const auto expanded_launch = lastVNNIPrefillLaunch();
        ASSERT_TRUE(expanded_launch);
        EXPECT_EQ(expanded_launch->producer, VNNIPrefillProducer::Int8BlockwiseV3);
        EXPECT_EQ(expanded_launch->execution_codebook, 19);
        EXPECT_EQ(expanded_launch->n_tile, 64);
        EXPECT_EQ(expanded_launch->m_tile, 16);
        EXPECT_EQ(expanded_launch->unroll, 4);
        EXPECT_FALSE(expanded_launch->full_tiles);

        // Each row uses the public native M1 program with the same prepared
        // source and exact stream. The bank is an independent test oracle;
        // serial replay never participates in the production captured path.
        for (int row = 0; row < M; ++row)
        {
            ASSERT_TRUE(native.multiply_tensor(input.get(), row_output.get(), 1, N, K,
                true, 1.0f, 0.0f, nullptr, nullptr, -1, workspace_.get(), row));
            ASSERT_EQ(hipMemcpyAsync(static_cast<float *>(oracle_bank->gpu_data_ptr()) + row * N,
                row_output->gpu_data_ptr(), N * sizeof(float), hipMemcpyDeviceToDevice, stream_), hipSuccess);
        }
        ASSERT_TRUE(waitForROCmTestBoundary(stream_));
        std::vector<float> expected(static_cast<std::size_t>(M) * N), actual(expected.size());
        ASSERT_EQ(hipMemcpyAsync(expected.data(), oracle_bank->gpu_data_ptr(), expected.size() * sizeof(float),
            hipMemcpyDeviceToHost, stream_), hipSuccess);
        ASSERT_TRUE(waitForROCmTestBoundary(stream_));

        HIPGraphCapture capture(stream_, 0);
        ScopedBackendGraphCapture transaction(capture,
            "NativeQuantisedGEMMTest.NativeQ8PreparedFamilyDoesNotConsumeInt8ExactRow");
        clearVNNIPrefillLaunch();
        ASSERT_TRUE(transaction.begin());
        // Old production throws here: its four-field key finds the foreign V3
        // entry before checking the native prepared family. The graph scope
        // still closes on failure; no partially captured graph is submitted.
        ASSERT_TRUE(native.multiply_tensor(input.get(), native_output.get(), M, N, K));
        transaction.finish();
        const auto native_launch = lastVNNIPrefillLaunch();
        ASSERT_TRUE(native_launch);
        ASSERT_EQ(native_launch->execution_codebook, 19);
        ASSERT_EQ(native_launch->producer, VNNIPrefillProducer::NativeCooperative);
        ASSERT_TRUE(capture.instantiate());
        std::vector<GPUGraphKernelNodeInfo> kernels;
        std::string diagnostic;
        ASSERT_TRUE(capture.inspectKernelNodes(kernels, &diagnostic)) << diagnostic;
        std::size_t original_producers = 0;
        for (const auto &kernel : kernels)
        {
            ASSERT_TRUE(kernel.valid() && kernel.name_resolved);
            if (kernel.name.find("native_quantised_gemm_kernel") != std::string::npos ||
                kernel.name.find("native_quantised_gemm_skinny_splitk_kernel") != std::string::npos ||
                kernel.name.find("native_quantised_q8_") != std::string::npos)
            {
                EXPECT_EQ(kernel.function_identity, reinterpret_cast<std::uintptr_t>(native_launch->function));
                ++original_producers;
            }
            EXPECT_EQ(kernel.name.find("prefill_wide_tile"), std::string::npos);
        }
        ASSERT_EQ(original_producers, 1u);
        for (int replay = 0; replay < 3; ++replay)
        {
            ASSERT_EQ(hipMemsetAsync(native_output->gpu_data_ptr(), 0xA5,
                actual.size() * sizeof(float), stream_), hipSuccess);
            ASSERT_TRUE(capture.launch());
            ASSERT_EQ(hipMemcpyAsync(actual.data(), native_output->gpu_data_ptr(), actual.size() * sizeof(float),
                hipMemcpyDeviceToHost, stream_), hipSuccess);
            ASSERT_TRUE(waitForROCmTestBoundary(stream_));
            EXPECT_EQ(firstBitwiseMismatchIndex(actual, expected), expected.size()) << "replay=" << replay;
        }
        expanded.unbindWorkspace(); native.unbindWorkspace();
#endif
    }

    /**
     * @test A Q6_K prefill with a live row count launches a kernel and gives the live rows of the full one.
     *
     * The count turned the full tiles off, and the checked twin of that tile does not
     * exist because it spills. The projection failed without a message, and a server
     * with a Q6_K recurrent output projection stopped at startup.
     */
    TEST_F(NativeQuantisedGEMMTest, Q6KPrefillWithLiveRowsLaunchesTheCheckedTile)
    {
#ifndef HAVE_ROCM
        GTEST_SKIP() << "HAVE_ROCM not defined";
#else
        ASSERT_TRUE(has_gpu_) << "Explicit ROCm regression requires a physical device";
        const DeviceId device = DeviceId::rocm(0);
        constexpr int M = 512, N = 2048, K = 4096; // The projection of the server that stopped.
        auto weights = TestTensorFactory::createQ6_KRandom({N, K});
        ROCmPackedWeights packed;
        ASSERT_TRUE(packWeightsToROCm(weights.get(), packed));
        auto input = TestTensorFactory::createFP32Random({M, K});
        auto output = TestTensorFactory::createFP32({M, N});
        ASSERT_TRUE(input->ensureOnDevice(device, stream_));
        ASSERT_TRUE(output->allocateOnDevice(device, stream_));
        ROCmQuantisedGemmKernel kernel(&packed, 0);
        kernel.setGPUStream(stream_);
        ASSERT_TRUE(setupWorkspace(kernel, M, N, K));
        void *memory = nullptr;
        ASSERT_EQ(hipMalloc(&memory, sizeof(std::int32_t)), hipSuccess);
        const std::unique_ptr<void, decltype(&hipFree)> count(memory, hipFree);

        const auto run = [&](std::optional<DeviceRowRange> rows, std::vector<float> &values) {
            values.assign(static_cast<std::size_t>(M) * N, 0.0f);
            const ITensorGemm::PrefillLiveRowsScope scope(rows);
            clearVNNIPrefillLaunch();
            ASSERT_TRUE(kernel.multiply_tensor(input.get(), output.get(), M, N, K));
            ASSERT_EQ(hipMemcpyAsync(values.data(), output->gpu_data_ptr(), values.size() * sizeof(float),
                hipMemcpyDeviceToHost, stream_), hipSuccess);
            ASSERT_TRUE(waitForROCmTestBoundary(stream_));
        };
        std::vector<float> all, some;
        ASSERT_NO_FATAL_FAILURE(run(std::nullopt, all));
        for (const std::int32_t live : {M, 333, 16, 1})
        {
            SCOPED_TRACE(live);
            ASSERT_EQ(hipMemcpyAsync(memory, &live, sizeof(live), hipMemcpyHostToDevice, stream_), hipSuccess);
            ASSERT_TRUE(waitForROCmTestBoundary(stream_));
            ASSERT_NO_FATAL_FAILURE(run(DeviceRowRange::deviceCounted(M, static_cast<const std::int32_t *>(memory)), some));
            const auto launch = lastVNNIPrefillLaunch();
            ASSERT_TRUE(launch);
            EXPECT_FALSE(launch->full_tiles);
            EXPECT_EQ(std::memcmp(all.data(), some.data(), static_cast<std::size_t>(live) * N * sizeof(float)), 0);
        }
        kernel.unbindWorkspace();
#endif
    }

    // =============================================================================
    // Test cases — organised by dispatch path
    //
    // Naming: <Format>_<DispatchPath>_<Shape>_M<value>
    //
    // Shape dimensions are kept small enough for CI speed but large enough to
    // exercise the real dispatch conditions.  Where necessary a proxy N is used:
    //   - LM_Head proxy: N=20480 (> 16384 threshold, ~7× smaller than real 151936)
    //   - FFN shapes use real Qwen dimensions
    // =============================================================================

    // Proxy N for LM_Head-class shapes: large enough to trigger streaming (>= 16384)
    // but small enough that the CPU FP32 reference completes in reasonable CI time.
    static constexpr int LM_N = 20480;

    static const std::vector<GEMMTestParam> ALL_GEMM_PARAMS = {

        // =====================================================================
        // PATH 1: STREAMING  (N >= 16384 && K <= 4096)
        //   streaming_lm_head_kernel, M_TILE=16, THREADS_N=256, zero barriers
        // =====================================================================

        // --- Q4_0 ---
        // LM_Head proxy, K=896 (0.5B hidden dim)
        {"Q4_0_Stream_LM05B_M1", "Q4_0", LM_N, 896, 1, "Streaming", 0.990f},
        {"Q4_0_Stream_LM05B_M16", "Q4_0", LM_N, 896, 16, "Streaming", 0.990f},
        {"Q4_0_Stream_LM05B_M32", "Q4_0", LM_N, 896, 32, "Streaming", 0.990f},
        {"Q4_0_Stream_LM05B_M64", "Q4_0", LM_N, 896, 64, "Streaming", 0.990f},
        // LM_Head proxy, K=2048 (3B hidden dim)
        {"Q4_0_Stream_LM3B_M16", "Q4_0", LM_N, 2048, 16, "Streaming", 0.990f},
        {"Q4_0_Stream_LM3B_M32", "Q4_0", LM_N, 2048, 32, "Streaming", 0.990f},
        // LM_Head proxy, K=3584 (7B hidden dim)
        {"Q4_0_Stream_LM7B_M16", "Q4_0", LM_N, 3584, 16, "Streaming", 0.990f},
        {"Q4_0_Stream_LM7B_M32", "Q4_0", LM_N, 3584, 32, "Streaming", 0.990f},
        // 7B FFN_Up (N=18944, K=3584) — real shape, just above 16384
        {"Q4_0_Stream_FFNUp7B_M16", "Q4_0", 18944, 3584, 16, "Streaming", 0.990f},
        {"Q4_0_Stream_FFNUp7B_M32", "Q4_0", 18944, 3584, 32, "Streaming", 0.990f},
        // Exact boundary: N=16384
        {"Q4_0_Stream_Bound_M16", "Q4_0", 16384, 896, 16, "Streaming", 0.990f},
        {"Q4_0_Stream_Bound_M32", "Q4_0", 16384, 896, 32, "Streaming", 0.990f},
        // Non-aligned M (boundary tile in streaming kernel)
        {"Q4_0_Stream_LM05B_M7", "Q4_0", LM_N, 896, 7, "Streaming", 0.990f},
        {"Q4_0_Stream_LM05B_M17", "Q4_0", LM_N, 896, 17, "Streaming", 0.990f},
        {"Q4_0_Stream_LM05B_M33", "Q4_0", LM_N, 896, 33, "Streaming", 0.990f},

        // --- IQ4_NL ---
        {"IQ4NL_Stream_LM05B_M1", "IQ4_NL", LM_N, 896, 1, "Streaming", 0.990f},
        {"IQ4NL_Stream_LM05B_M16", "IQ4_NL", LM_N, 896, 16, "Streaming", 0.990f},
        {"IQ4NL_Stream_LM05B_M32", "IQ4_NL", LM_N, 896, 32, "Streaming", 0.990f},
        {"IQ4NL_Stream_LM05B_M64", "IQ4_NL", LM_N, 896, 64, "Streaming", 0.990f},
        {"IQ4NL_Stream_LM3B_M16", "IQ4_NL", LM_N, 2048, 16, "Streaming", 0.990f},
        {"IQ4NL_Stream_LM7B_M16", "IQ4_NL", LM_N, 3584, 16, "Streaming", 0.990f},
        {"IQ4NL_Stream_FFNUp7B_M32", "IQ4_NL", 18944, 3584, 32, "Streaming", 0.990f},
        {"IQ4NL_Stream_LM05B_M17", "IQ4_NL", LM_N, 896, 17, "Streaming", 0.990f},

        // =====================================================================
        // PATH 2: N128 / M16 / 3-wave  (N > K, WGs_m16 <= 256)
        //   native_quantised_gemm_kernel, N_TILE=128, M_TILE=16, MIN_BLOCKS=3
        //   Shape needed: N > K, and (N/128) * (M/16) <= 256
        //   0.5B FFN_Up: N=4864/128=38 blocks → M=16: 38*1=38 WGs (<<256) ✓
        //                                        M=32: 38*2=76 WGs (<=256) ✓
        //                                        M=64: 38*4=152 WGs (<=256) ✓
        // =====================================================================

        // --- Q4_0 ---
        {"Q4_0_N128M16x3_FFNUp05_M16", "Q4_0", 4864, 896, 16, "N128_M16_3wave", 0.990f},
        {"Q4_0_N128M16x3_FFNUp05_M32", "Q4_0", 4864, 896, 32, "N128_M16_3wave", 0.990f},
        {"Q4_0_N128M16x3_FFNUp05_M7", "Q4_0", 4864, 896, 7, "N128_M16_3wave", 0.990f},
        {"Q4_0_N128M16x3_FFNUp05_M17", "Q4_0", 4864, 896, 17, "N128_M16_3wave", 0.990f},

        // --- IQ4_NL ---
        {"IQ4NL_N128M16x3_FFNUp05_M16", "IQ4_NL", 4864, 896, 16, "N128_M16_3wave", 0.990f},
        {"IQ4NL_N128M16x3_FFNUp05_M32", "IQ4_NL", 4864, 896, 32, "N128_M16_3wave", 0.990f},

        // =====================================================================
        // PATH 3: N128 / M32 / 2-wave  (N > K, WGs_m16 > 256)
        //   native_quantised_gemm_kernel, N_TILE=128, M_TILE=32, MIN_BLOCKS=2
        //   Shape needed: N > K, and (N/128) * (M/16) > 256, and m_tile >= 32
        //   3B FFN_Up: N=11008/128=86 blocks
        //     M=64: 86*4=344 WGs (>256), m_tile = min(64,32)=32 → M32 ✓
        //     M=128: 86*8=688 WGs (>256), m_tile=32 → M32 ✓
        // =====================================================================

        // --- Q4_0 ---
        {"Q4_0_N128M32x2_FFNUp3B_M64", "Q4_0", 11008, 2048, 64, "N128_M32_2wave", 0.990f},
        {"Q4_0_N128M32x2_FFNUp3B_M128", "Q4_0", 11008, 2048, 128, "N128_M32_2wave", 0.990f},
        {"Q4_0_N128M32x2_FFNUp3B_M33", "Q4_0", 11008, 2048, 33, "N128_M32_2wave", 0.990f},

        // --- IQ4_NL ---
        {"IQ4NL_N128M32x2_FFNUp3B_M64", "IQ4_NL", 11008, 2048, 64, "N128_M32_2wave", 0.990f},
        {"IQ4NL_N128M32x2_FFNUp3B_M128", "IQ4_NL", 11008, 2048, 128, "N128_M32_2wave", 0.990f},

        // =====================================================================
        // PATH 4: N64 / M16 / 3-wave  (N <= K, WGs_m16 <= 128)
        //   native_quantised_gemm_kernel, N_TILE=64, M_TILE=16, MIN_BLOCKS=3
        //   Shape needed: N <= K, M <= 64, and (N/64) * (M/16) <= 128
        //   0.5B AttnOut: N=896/64=14 blocks
        //     M=16: 14*1=14 WGs (<=128) ✓
        //     M=32: 14*2=28 WGs (<=128) ✓
        //     M=64: 14*4=56 WGs (<=128) ✓
        //   0.5B FFN_Dn: N=896/64=14 blocks
        //     M=16: 14*1=14 WGs (<=128) ✓
        // =====================================================================

        // --- Q4_0 ---
        {"Q4_0_N64M16x3_Attn05_M16", "Q4_0", 896, 896, 16, "N64_M16_3wave", 0.990f},
        {"Q4_0_N64M16x3_Attn05_M32", "Q4_0", 896, 896, 32, "N64_M16_3wave", 0.990f},
        {"Q4_0_N64M16x3_Attn05_M64", "Q4_0", 896, 896, 64, "N64_M16_3wave", 0.990f},
        {"Q4_0_N64M16x3_FFNDn05_M16", "Q4_0", 896, 4864, 16, "N64_M16_3wave", 0.990f},
        {"Q4_0_N64M16x3_Attn05_M7", "Q4_0", 896, 896, 7, "N64_M16_3wave", 0.990f},

        // --- IQ4_NL ---
        {"IQ4NL_N64M16x3_Attn05_M16", "IQ4_NL", 896, 896, 16, "N64_M16_3wave", 0.990f},
        {"IQ4NL_N64M16x3_Attn05_M32", "IQ4_NL", 896, 896, 32, "N64_M16_3wave", 0.990f},

        // =====================================================================
        // PATH 5: N64 / M16 / 2-wave  (N <= K, M<=64, WGs > 128, m_tile=16)
        //   native_quantised_gemm_kernel, N_TILE=64, M_TILE=16, MIN_BLOCKS=2
        //   Shape needed: N <= K, M=32..64, WGs_m16 > 128
        //   7B AttnOut: N=3584/64=56 blocks
        //     M=64: 56*4=224 WGs (>128), m_tile=16 → launch(N64,M16) ✓
        // =====================================================================

        // --- Q4_0 ---
        {"Q4_0_N64M16x2_Attn7B_M64", "Q4_0", 3584, 3584, 64, "N64_M16_2wave", 0.990f},

        // --- IQ4_NL ---
        {"IQ4NL_N64M16x2_Attn7B_M64", "IQ4_NL", 3584, 3584, 64, "N64_M16_2wave", 0.990f},

        // =====================================================================
        // PATH 6: N64 / M32 / 2-wave  (N <= K, M > 64 → m_tile=32)
        //   native_quantised_gemm_kernel, N_TILE=64, M_TILE=32, MIN_BLOCKS=2
        //   0.5B AttnOut at M=128: m_tile = min(128, 32)=32
        //   M=128 is large enough to get m_tile=32 on most shapes
        // =====================================================================

        // --- Q4_0 ---
        {"Q4_0_N64M32x2_Attn05_M128", "Q4_0", 896, 896, 128, "N64_M32_2wave", 0.990f},
        {"Q4_0_N64M32x2_FFNDn05_M128", "Q4_0", 896, 4864, 128, "N64_M32_2wave", 0.990f},
        {"Q4_0_N64M32x2_FFNDn7B_M128", "Q4_0", 3584, 18944, 128, "N64_M32_2wave", 0.990f},

        // --- IQ4_NL ---
        {"IQ4NL_N64M32x2_Attn05_M128", "IQ4_NL", 896, 896, 128, "N64_M32_2wave", 0.990f},
        {"IQ4NL_N64M32x2_FFNDn7B_M128", "IQ4_NL", 3584, 18944, 128, "N64_M32_2wave", 0.990f},

        // --- IQ4_XS (Qwen3.6 MoE routed down-proj format) ---
        {"IQ4XS_N64M32x2_Attn05_M128", "IQ4_XS", 896, 896, 128, "N64_M32_2wave", 0.985f},
        {"IQ4XS_N64M32x2_FFNDn05_M128", "IQ4_XS", 896, 4864, 128, "N64_M32_2wave", 0.985f},

        // =====================================================================
        // PATH 7: N64 / M64 / 2-wave  (N <= K, M >= ~256 → m_tile=64)
        //   native_quantised_gemm_kernel, N_TILE=64, M_TILE=64, MIN_BLOCKS=2
        //   m_tile selection: min(M gg, 64) — need to check the actual heuristic
        //   7B FFN_Dn at M=256: N=3584 <= K=18944, m_tile = 64 from switch default
        // =====================================================================

        // --- Q4_0 ---
        {"Q4_0_N64M64x2_FFNDn7B_M256", "Q4_0", 3584, 18944, 256, "N64_M64_2wave", 0.990f},
        {"Q4_0_N64M64x2_FFNDn05_M256", "Q4_0", 896, 4864, 256, "N64_M64_2wave", 0.990f},

        // --- IQ4_NL ---
        {"IQ4NL_N64M64x2_FFNDn7B_M256", "IQ4_NL", 3584, 18944, 256, "N64_M64_2wave", 0.990f},

        // --- IQ4_XS (Qwen3.6 MoE routed down-proj format) ---
        {"IQ4XS_N64M64x2_FFNDn05_M256", "IQ4_XS", 896, 4864, 256, "N64_M64_2wave", 0.985f},

        // =====================================================================
        // NEW FORMATS: representative coverage (streaming + cooperative paths)
        //
        // Each new format gets:
        //   - A streaming test (LM_Head proxy, N=20480, K=896)
        //   - A cooperative N128 test (FFN_Up, N=4864, K=896)
        //   - A cooperative N64 test (AttnOut, N=896, K=896)
        // Cosine gates are relaxed for lower-bit formats (more quantization error).
        // =====================================================================

        // --- Q4_1 (asymmetric, Pattern A) ---
        {"Q4_1_Stream_LM05B_M16", "Q4_1", LM_N, 896, 16, "Streaming", 0.990f},
        {"Q4_1_N128M16x3_FFNUp05_M16", "Q4_1", 4864, 896, 16, "N128_M16_3wave", 0.990f},
        {"Q4_1_N64M16x3_Attn05_M32", "Q4_1", 896, 896, 32, "N64_M16_3wave", 0.990f},

        // --- IQ4_XS (Qwen3.6 MoE routed down-proj format) ---
        {"IQ4XS_Qwen36MoEDown_M2", "IQ4_XS", 512, 256, 2, "Qwen36MoE_DownSmallM", 0.985f},
        {"IQ4XS_Stream_LM05B_M16", "IQ4_XS", LM_N, 896, 16, "Streaming", 0.985f},
        {"IQ4XS_N128M16x3_FFNUp05_M16", "IQ4_XS", 4864, 896, 16, "N128_M16_3wave", 0.985f},
        {"IQ4XS_N64M16x3_Attn05_M32", "IQ4_XS", 896, 896, 32, "N64_M16_3wave", 0.985f},

        // --- Q5_0 (5-bit symmetric, Pattern S) ---
        {"Q5_0_Stream_LM05B_M16", "Q5_0", LM_N, 896, 16, "Streaming", 0.990f},
        {"Q5_0_N128M16x3_FFNUp05_M16", "Q5_0", 4864, 896, 16, "N128_M16_3wave", 0.990f},
        {"Q5_0_N64M16x3_Attn05_M32", "Q5_0", 896, 896, 32, "N64_M16_3wave", 0.990f},

        // --- Q5_1 (5-bit asymmetric, Pattern A) ---
        {"Q5_1_Stream_LM05B_M16", "Q5_1", LM_N, 896, 16, "Streaming", 0.990f},
        {"Q5_1_N128M16x3_FFNUp05_M16", "Q5_1", 4864, 896, 16, "N128_M16_3wave", 0.990f},
        {"Q5_1_N64M16x3_Attn05_M32", "Q5_1", 896, 896, 32, "N64_M16_3wave", 0.990f},

        // --- Q6_K (6-bit dual-scale, Pattern D) ---
        {"Q6_K_Stream_LM05B_M16", "Q6_K", LM_N, 896, 16, "Streaming", 0.990f},
        {"Q6_K_N128M16x3_FFNUp05_M16", "Q6_K", 4864, 896, 16, "N128_M16_3wave", 0.990f},
        {"Q6_K_N64M16x3_Attn05_M32", "Q6_K", 896, 896, 32, "N64_M16_3wave", 0.990f},

        // --- Q3_K (3-bit dual-scale, Pattern D) ---
        {"Q3_K_Stream_LM05B_M16", "Q3_K", LM_N, 896, 16, "Streaming", 0.985f},
        {"Q3_K_N128M16x3_FFNUp05_M16", "Q3_K", 4864, 896, 16, "N128_M16_3wave", 0.985f},
        {"Q3_K_N64M16x3_Attn05_M32", "Q3_K", 896, 896, 32, "N64_M16_3wave", 0.985f},

        // --- Q2_K (2-bit dual-scale+asymmetric, Pattern DA) ---
        {"Q2_K_Stream_LM05B_M16", "Q2_K", LM_N, 896, 16, "Streaming", 0.970f},
        {"Q2_K_N128M16x3_FFNUp05_M16", "Q2_K", 4864, 896, 16, "N128_M16_3wave", 0.970f},
        {"Q2_K_N64M16x3_Attn05_M32", "Q2_K", 896, 896, 32, "N64_M16_3wave", 0.970f},

        // --- Q2_0 (2-bit symmetric 64-elem block, Pattern S, codebook 25) ---
        {"Q2_0_Stream_LM05B_M16", "Q2_0", LM_N, 896, 16, "Streaming", 0.970f},
        {"Q2_0_N128M16x3_FFNUp05_M16", "Q2_0", 4864, 896, 16, "N128_M16_3wave", 0.970f},
        {"Q2_0_N64M16x3_Attn05_M32", "Q2_0", 896, 896, 32, "N64_M16_3wave", 0.970f},

        // --- IQ3_S (3-bit grid+signs, Pattern S) ---
        {"IQ3_S_Stream_LM05B_M16", "IQ3_S", LM_N, 896, 16, "Streaming", 0.985f},
        {"IQ3_S_N128M16x3_FFNUp05_M16", "IQ3_S", 4864, 896, 16, "N128_M16_3wave", 0.985f},
        {"IQ3_S_N64M16x3_Attn05_M32", "IQ3_S", 896, 896, 32, "N64_M16_3wave", 0.985f},

        // --- IQ3_XXS (3-bit grid+signs, Pattern S) ---
        {"IQ3XXS_Stream_LM05B_M16", "IQ3_XXS", LM_N, 896, 16, "Streaming", 0.980f},
        {"IQ3XXS_N128M16x3_FFNUp05_M16", "IQ3_XXS", 4864, 896, 16, "N128_M16_3wave", 0.980f},
        {"IQ3XXS_N64M16x3_Attn05_M32", "IQ3_XXS", 896, 896, 32, "N64_M16_3wave", 0.980f},

        // --- IQ2_S (2-bit grid+signs, Pattern D) ---
        {"IQ2_S_Qwen36MoEGateUp_M2", "IQ2_S", 256, 512, 2, "Qwen36MoE_GateUpSmallM", 0.960f},
        {"IQ2_S_Stream_LM05B_M16", "IQ2_S", LM_N, 896, 16, "Streaming", 0.960f},
        {"IQ2_S_N128M16x3_FFNUp05_M16", "IQ2_S", 4864, 896, 16, "N128_M16_3wave", 0.960f},
        {"IQ2_S_N64M16x3_Attn05_M32", "IQ2_S", 896, 896, 32, "N64_M16_3wave", 0.960f},

        // --- IQ2_XS (2-bit grid+signs, Pattern D) ---
        {"IQ2XS_Stream_LM05B_M16", "IQ2_XS", LM_N, 896, 16, "Streaming", 0.950f},
        {"IQ2XS_N128M16x3_FFNUp05_M16", "IQ2_XS", 4864, 896, 16, "N128_M16_3wave", 0.950f},
        {"IQ2XS_N64M16x3_Attn05_M32", "IQ2_XS", 896, 896, 32, "N64_M16_3wave", 0.950f},

        // --- IQ2_XXS (2-bit grid+signs, Pattern S) ---
        {"IQ2XXS_Stream_LM05B_M16", "IQ2_XXS", LM_N, 896, 16, "Streaming", 0.940f},
        {"IQ2XXS_N128M16x3_FFNUp05_M16", "IQ2_XXS", 4864, 896, 16, "N128_M16_3wave", 0.940f},
        {"IQ2XXS_N64M16x3_Attn05_M32", "IQ2_XXS", 896, 896, 32, "N64_M16_3wave", 0.940f},

        // --- IQ1_S (1-bit grid, Pattern A, embedded scales) ---
        {"IQ1_S_Stream_LM05B_M16", "IQ1_S", LM_N, 896, 16, "Streaming", 0.900f},
        {"IQ1_S_N128M16x3_FFNUp05_M16", "IQ1_S", 4864, 896, 16, "N128_M16_3wave", 0.900f},
        {"IQ1_S_N64M16x3_Attn05_M32", "IQ1_S", 896, 896, 32, "N64_M16_3wave", 0.900f},

        // --- IQ1_M (1-bit grid, Pattern DA, embedded scales) ---
        {"IQ1_M_Stream_LM05B_M16", "IQ1_M", LM_N, 896, 16, "Streaming", 0.900f},
        {"IQ1_M_N128M16x3_FFNUp05_M16", "IQ1_M", 4864, 896, 16, "N128_M16_3wave", 0.900f},
        {"IQ1_M_N64M16x3_Attn05_M32", "IQ1_M", 896, 896, 32, "N64_M16_3wave", 0.900f},

        // --- MXFP4 (IQ4_NL tiles and policy, doubled-E2M1 lookup) ---
        {"MXFP4_Stream_LM05B_M1", "MXFP4", LM_N, 896, 1, "Streaming", 0.990f},
        {"MXFP4_Stream_LM05B_M17", "MXFP4", LM_N, 896, 17, "Streaming", 0.990f},
        {"MXFP4_N128M16x3_FFNUp05_M16", "MXFP4", 4864, 896, 16, "N128_M16_3wave", 0.990f},
        {"MXFP4_N128M32x2_FFNUp3B_M64", "MXFP4", 11008, 2048, 64, "N128_M32_2wave", 0.990f},
        {"MXFP4_N64M16x3_Attn05_M16", "MXFP4", 896, 896, 16, "N64_M16_3wave", 0.990f},
        {"MXFP4_N64M32x2_Attn05_M128", "MXFP4", 896, 896, 128, "N64_M32_2wave", 0.990f},
        {"MXFP4_N64M64x2_FFNDn7B_M256", "MXFP4", 3584, 18944, 256, "N64_M64_2wave", 0.990f},
    };

    INSTANTIATE_TEST_SUITE_P(
        AllDispatchPaths,
        NativeQuantisedGEMMTest,
        ::testing::ValuesIn(ALL_GEMM_PARAMS),
        paramName);

} // anonymous namespace
