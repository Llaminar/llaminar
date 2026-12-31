/**
 * @file Test__GDNKernels.cpp
 * @brief Unit tests for Phase C: GDN Kernels
 *
 * Tests GDNProjectionStage, ShortConv1dStage, and GDNRecurrenceStage
 * for correctness, state management, and OpenMP parallelization. Prepared
 * projection mocks additionally prove mixed decoder grouping and exactly-once
 * failure handling without allocating or initializing any GPU. Tiny real-source
 * bundles cover both original Q8 and mixed Q4/Q8 prepared projection ownership.
 *
 * Three test categories:
 * 1. Stage tests with real CPU kernels (end-to-end correctness)
 * 2. Stage tests with mock kernels (verify delegation)
 * 3. Direct kernel tests (algorithm correctness in isolation)
 * Per-call epoch telemetry additionally proves exact observation multiplicity
 * across ordinary, retained and ragged CPU work in standalone/existing teams.
 *
 * Parity is verified against the reference formulas from HuggingFace
 * transformers 5.4.0 (torch_recurrent_gated_delta_rule,
 * torch_causal_conv1d_update).
 */
#include "../../utils/CPUPreparedStoreTestAdmission.h"

#include "../../fixtures/CPUGDNStateTestUtils.h"
#include "kernels/gdn/GDNPlanarRecurrence.h"
#include <gtest/gtest.h>
#include "transfer/TransferEngine.h"
#include <gmock/gmock.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "execution/compute_stages/stages/GDNProjectionStage.h"
#include "execution/compute_stages/stages/ShortConv1dStage.h"
#include "execution/compute_stages/stages/GDNRecurrenceStage.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "execution/mtp/MTPSpecStatePublisher.h"
#include "execution/cache/HybridCacheManager.h"
#include "backends/BackendManager.h"
#include "kernels/cpu/gdn/CPUShortConvolution.h"
#include "kernels/cpu/gdn/CPUGatedDeltaNet.h"
#include "kernels/cpu/gdn/CPUFixedEpochGDN.h"
#include "../../mocks/MockComputeStage.h"
#ifdef HAVE_ROCM
#include "kernels/rocm/gemm/ROCmWeightPacker.h"
#include "kernels/rocm/gemm/ROCmQuantisedGemmKernel.h"
#include "kernels/rocm/gdn/ROCmGatedDeltaNet.h"
#include "kernels/rocm/gdn/ROCmShortConvolution.h"
#include <hip/hip_runtime.h>
#endif
#if defined(HAVE_CUDA) && !defined(HAVE_ROCM)
#include "kernels/cuda/gdn/CUDAGatedDeltaNet.h"
#include <cuda_runtime.h>
#endif
#include "tensors/Tensors.h"
#include "tensors/TensorKernels.h"
#include "utils/DebugEnv.h"
#include "utils/OpenMPUtils.h"
#include "utils/PerfStatsCollector.h"
#include "../../utils/VerifierRowTestInventory.h"
#include "../../utils/TestTensorFactory.h"
#include "../../utils/PreparedWeightTestHarness.h"
#include "../../utils/CPUProjectionTestWorkspace.h"
#include "../../utils/GDNQKVBundleTestHarness.h"
#include "utils/Logger.h"

using namespace llaminar2;
using ::testing::_;
using ::testing::Return;

namespace
{
#ifdef HAVE_ROCM
    /**
     * @brief Owns the explicit non-blocking HIP stream used by GPU integration cases.
     *
     * The production GDN and short-conv kernels intentionally reject null
     * streams.  These cases are registered under an Integration CTest lane,
     * even though they share this translation unit with CPU unit coverage.
     */
    class ScopedROCmIntegrationStream
    {
    public:
        ScopedROCmIntegrationStream()
        {
            const hipError_t status =
                hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking);
            if (status != hipSuccess)
            {
                throw std::runtime_error(
                    std::string("hipStreamCreateWithFlags failed: ") +
                    hipGetErrorString(status));
            }
        }

        ~ScopedROCmIntegrationStream()
        {
            if (stream_)
                (void)hipStreamDestroy(stream_);
        }

        ScopedROCmIntegrationStream(const ScopedROCmIntegrationStream &) = delete;
        ScopedROCmIntegrationStream &operator=(
            const ScopedROCmIntegrationStream &) = delete;

        hipStream_t get() const { return stream_; }

    private:
        hipStream_t stream_ = nullptr;
    };

    /**
     * @brief Own persistent device state for one direct ROCm stateful-kernel test.
     *
     * Production GDN and short-convolution state is allocated by the hybrid
     * cache before graph construction and bound to the kernel exactly once.
     * Direct integration tests must reproduce that ownership boundary rather
     * than relying on the retired kernel-owned allocation behavior.  The
     * request-zero state aliases the primary bank, matching the single-geometry
     * production binding, and initialization is ordered on the same explicit
     * stream that will launch the kernel.
     */
    class ScopedROCmKernelState
    {
    public:
        /**
         * @brief Allocate, initialize, and bind one immutable state address.
         *
         * @tparam Kernel Stateful ROCm kernel exposing bindDeviceState().
         * @param kernel Kernel that receives the non-owning binding.
         * @param state_floats Number of FP32 values in its scalar live state.
         * @param stream Exact producer/consumer stream used by the test.
         */
        template <typename Kernel>
        ScopedROCmKernelState(
            Kernel &kernel,
            size_t state_floats,
            hipStream_t stream)
        {
            if (state_floats == 0 ||
                state_floats > static_cast<size_t>(std::numeric_limits<int>::max()) ||
                !stream)
            {
                throw std::invalid_argument(
                    "ScopedROCmKernelState requires a positive INT-sized state and non-null stream");
            }

            const size_t bytes = state_floats * sizeof(float);
            hipError_t status = hipMalloc(
                reinterpret_cast<void **>(&state_), bytes);
            if (status != hipSuccess)
            {
                throw std::runtime_error(
                    std::string("hipMalloc(state) failed: ") +
                    hipGetErrorString(status));
            }

            status = hipMemsetAsync(state_, 0, bytes, stream);
            if (status != hipSuccess)
            {
                (void)hipFree(state_);
                state_ = nullptr;
                throw std::runtime_error(
                    std::string("hipMemsetAsync(state) failed: ") +
                    hipGetErrorString(status));
            }

            const int state_count = static_cast<int>(state_floats);
            const GDNDeviceStateBinding binding{
                .primary_state = state_,
                .primary_state_floats = state_count,
                .secondary_state = nullptr,
                .secondary_state_floats = 0,
                .request_state_bank = state_,
                .request_state_bank_floats = state_floats,
                .request_capacity = 1,
            };
            if (!kernel.bindDeviceState(binding))
            {
                (void)hipFree(state_);
                state_ = nullptr;
                throw std::runtime_error(
                    "ROCm stateful kernel rejected explicit test-owned state");
            }
        }

        ~ScopedROCmKernelState()
        {
            if (state_)
                (void)hipFree(state_);
        }

        ScopedROCmKernelState(const ScopedROCmKernelState &) = delete;
        ScopedROCmKernelState &operator=(
            const ScopedROCmKernelState &) = delete;

    private:
        float *state_ = nullptr; ///< Persistent request-zero/primary state bank.
    };
#endif

    std::unique_ptr<IDeviceContext> makeCPUContext()
    {
        return std::make_unique<CPUDeviceContext>(DeviceId::cpu(), 1);
    }

    void ensureCPUBackendForWorkspace()
    {
        if (!hasCPUBackend())
            initCPUBackend(-1);
    }

    // Helper: create FP32 tensor with given data
    std::shared_ptr<FP32Tensor> makeFP32(const std::vector<size_t> &shape, const float *data = nullptr)
    {
        auto t = std::make_shared<FP32Tensor>(shape, DeviceId::cpu());
        if (data)
        {
            std::memcpy(t->mutable_data(), data, t->numel() * sizeof(float));
        }
        else
        {
            std::memset(t->mutable_data(), 0, t->numel() * sizeof(float));
        }
        return t;
    }

    // Helper: create FP32 tensor filled with a constant
    std::shared_ptr<FP32Tensor> makeFP32Const(const std::vector<size_t> &shape, float val)
    {
        auto t = std::make_shared<FP32Tensor>(shape, DeviceId::cpu());
        float *d = t->mutable_data();
        for (size_t i = 0; i < t->numel(); ++i)
            d[i] = val;
        return t;
    }

    // Helper: create FP32 tensor with sequential values
    std::shared_ptr<FP32Tensor> makeFP32Seq(const std::vector<size_t> &shape, float start = 0.1f, float step = 0.1f)
    {
        auto t = std::make_shared<FP32Tensor>(shape, DeviceId::cpu());
        float *d = t->mutable_data();
        for (size_t i = 0; i < t->numel(); ++i)
            d[i] = start + step * static_cast<float>(i);
        return t;
    }

    // Helper: create FP32 tensor with random normal values
    std::shared_ptr<FP32Tensor> makeFP32Random(const std::vector<size_t> &shape, float mean = 0.0f, float stddev = 0.1f, unsigned seed = 42)
    {
        auto t = std::make_shared<FP32Tensor>(shape, DeviceId::cpu());
        std::mt19937 gen(seed);
        std::normal_distribution<float> dist(mean, stddev);
        float *d = t->mutable_data();
        for (size_t i = 0; i < t->numel(); ++i)
            d[i] = dist(gen);
        return t;
    }

    // SiLU reference
    float silu(float x) { return x / (1.0f + std::exp(-x)); }

    // Softplus reference
    float softplus(float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

    // CPU kernel instances for end-to-end stage tests
    CPUShortConvolution g_cpu_conv;
    CPUGatedDeltaNet g_cpu_gdn;

    struct GDNReferenceResult
    {
        std::vector<float> output;
        std::vector<float> state;
    };

    bool computeCPUSequentialGDNReference(
        const FP32Tensor &Q,
        const FP32Tensor &K,
        const FP32Tensor &V,
        const FP32Tensor &alpha,
        const FP32Tensor &beta,
        const FP32Tensor &A_log,
        const FP32Tensor &dt_bias,
        int seq_len,
        int n_heads,
        int d_k,
        int d_v,
        bool use_qk_l2norm,
        GDNReferenceResult &result)
    {
        const int qk_stride = n_heads * d_k;
        const int v_stride = n_heads * d_v;
        result.output.assign(static_cast<size_t>(seq_len) * static_cast<size_t>(v_stride), 0.0f);
        result.state.assign(CPUGDNStateLayout(n_heads,d_k,d_v).floats(), 0.0f);

        for (int t = 0; t < seq_len; ++t)
        {
            if (!g_cpu_gdn.recurrent_step(
                    Q.data() + static_cast<size_t>(t) * static_cast<size_t>(qk_stride),
                    K.data() + static_cast<size_t>(t) * static_cast<size_t>(qk_stride),
                    V.data() + static_cast<size_t>(t) * static_cast<size_t>(v_stride),
                    alpha.data() + static_cast<size_t>(t) * static_cast<size_t>(n_heads),
                    beta.data() + static_cast<size_t>(t) * static_cast<size_t>(n_heads),
                    A_log.data(),
                    dt_bias.data(),
                    result.output.data() + static_cast<size_t>(t) * static_cast<size_t>(v_stride),
                    result.state.data(),
                    n_heads,
                    d_k,
                    d_v,
                    use_qk_l2norm))
            {
                return false;
            }
        }

        return true;
    }

    void expectVectorsNear(
        const std::vector<float> &actual,
        const std::vector<float> &expected,
        const std::string &label,
        float max_abs_threshold,
        double rel_l2_threshold)
    {
        ASSERT_EQ(actual.size(), expected.size()) << label << " vector size mismatch";

        float max_abs_diff = 0.0f;
        size_t max_abs_index = 0;
        double sum_sq_diff = 0.0;
        double sum_sq_ref = 0.0;
        for (size_t i = 0; i < actual.size(); ++i)
        {
            const float diff = std::abs(actual[i] - expected[i]);
            if (diff > max_abs_diff)
            {
                max_abs_diff = diff;
                max_abs_index = i;
            }
            sum_sq_diff += static_cast<double>(diff) * diff;
            sum_sq_ref += static_cast<double>(expected[i]) * expected[i];
        }

        const double rel_l2 = std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-30));
        EXPECT_LT(max_abs_diff, max_abs_threshold)
            << label << " max_abs mismatch at index " << max_abs_index
            << " actual=" << actual[max_abs_index]
            << " expected=" << expected[max_abs_index]
            << " rel_l2=" << rel_l2;
        EXPECT_LT(rel_l2, rel_l2_threshold)
            << label << " relative L2 mismatch"
            << " max_abs=" << max_abs_diff
            << " max_abs_index=" << max_abs_index;
    }

    class ScopedEnvVar
    {
    public:
        explicit ScopedEnvVar(const char *name)
            : name_(name)
        {
            const char *value = std::getenv(name_);
            if (value)
            {
                had_value_ = true;
                old_value_ = value;
            }
            unsetenv(name_);
        }

        ~ScopedEnvVar()
        {
            if (had_value_)
                setenv(name_, old_value_.c_str(), 1);
            else
                unsetenv(name_);
            mutableDebugEnv().rocm.reload();
        }

        void set(const char *value)
        {
            setenv(name_, value, 1);
            mutableDebugEnv().rocm.reload();
        }

        void clear()
        {
            unsetenv(name_);
            mutableDebugEnv().rocm.reload();
        }

    private:
        const char *name_;
        bool had_value_ = false;
        std::string old_value_;
    };

    /**
     * @brief Enable perfstats while preserving the caller's environment.
     *
     * Grouped recurrence equality must be accompanied by evidence that the
     * head-grouped production implementation executed. This helper reloads the
     * complete debug environment because profiling flags are not ROCm-specific.
     */
    class ScopedPerfStatsEnv
    {
    public:
        ScopedPerfStatsEnv()
        {
            const char *value = std::getenv("LLAMINAR_PERF_STATS_SUMMARY");
            if (value)
            {
                had_value_ = true;
                old_value_ = value;
            }
            setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1);
            mutableDebugEnv().reload();
            PerfStatsCollector::reset();
        }

        ~ScopedPerfStatsEnv()
        {
            if (had_value_)
                setenv("LLAMINAR_PERF_STATS_SUMMARY", old_value_.c_str(), 1);
            else
                unsetenv("LLAMINAR_PERF_STATS_SUMMARY");
            mutableDebugEnv().reload();
            PerfStatsCollector::reset();
        }

    private:
        bool had_value_ = false;
        std::string old_value_;
    };

    /** @brief Report the first FP32 bit mismatch with enough state context to debug it. */
    void expectByteExactFP32(const float *actual,
                             const float *expected,
                             size_t count,
                             const std::string &context)
    {
        if (std::memcmp(actual, expected, count * sizeof(float)) == 0)
            return;
        for (size_t index = 0; index < count; ++index)
        {
            uint32_t actual_bits = 0;
            uint32_t expected_bits = 0;
            std::memcpy(&actual_bits, actual + index, sizeof(actual_bits));
            std::memcpy(&expected_bits, expected + index, sizeof(expected_bits));
            if (actual_bits != expected_bits)
            {
                ADD_FAILURE() << context << " first byte mismatch at element " << index
                              << " actual=" << actual[index]
                              << " expected=" << expected[index]
                              << " actual_bits=" << actual_bits
                              << " expected_bits=" << expected_bits;
                return;
            }
        }
    }

    /** @brief Assert that one head-grouped CPU verifier recurrence call ran. */
    void expectGroupedRecurrenceCounter(int verifier_rows,
                                        int n_heads,
                                        int d_k,
                                        int d_v)
    {
        bool found = false;
        for (const auto &record : PerfStatsCollector::snapshot(
                 {"kernel.cpu_gdn_grouped_verifier_recurrence_calls"}))
        {
            auto tag_equals = [&](const char *name, int expected)
            {
                const auto it = record.tags.find(name);
                return it != record.tags.end() && it->second == std::to_string(expected);
            };
            const auto policy = record.tags.find("execution_policy");
            const auto materialization =
                record.tags.find("snapshot_materialization");
            found = found ||
                    (tag_equals("verifier_rows", verifier_rows) &&
                     tag_equals("n_heads", n_heads) &&
                     tag_equals("d_k", d_k) &&
                     tag_equals("d_v", d_v) &&
                     policy != record.tags.end() &&
                     policy->second == "fixed_epoch_shared_checkpoint" &&
                     materialization != record.tags.end() &&
                     materialization->second == "shared_epoch_checkpoint_raw_log");
        }
        EXPECT_TRUE(found)
            << "CPU grouped verifier recurrence did not publish its production route counter\n"
            << PerfStatsCollector::summaryString(
                   {"kernel.cpu_gdn_grouped_verifier_recurrence_calls"}, 20);
    }

#ifdef HAVE_ROCM
    struct GDNProjectionCodebookSpec
    {
        std::string name;
        float min_cosine;
        std::function<std::unique_ptr<TensorBase>(size_t rows, size_t cols)> create;
    };

    static const std::vector<GDNProjectionCodebookSpec> ALL_GDN_PROJECTION_CODEBOOKS = {
        {"Q4_0", 0.990f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createQ4_0Random({rows, cols}); }},
        {"Q8_0", 0.990f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createQ8_0Random({rows, cols}); }},
        {"IQ4_NL", 0.990f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createIQ4_NLRandom({rows, cols}); }},
        {"Q4_1", 0.990f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createQ4_1Random({rows, cols}); }},
        {"Q5_0", 0.990f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createQ5_0Random({rows, cols}); }},
        {"Q5_1", 0.990f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createQ5_1Random({rows, cols}); }},
        {"IQ4_XS", 0.985f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createIQ4_XSRandom({rows, cols}); }},
        {"Q4_K", 0.985f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createQ4_KRandom({rows, cols}); }},
        {"Q5_K", 0.985f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createQ5_KRandom({rows, cols}); }},
        {"Q6_K", 0.990f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createQ6_KRandom({rows, cols}); }},
        {"Q3_K", 0.980f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createQ3_KRandom({rows, cols}); }},
        {"Q2_K", 0.970f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createQ2_KRandom({rows, cols}); }},
        {"IQ3_S", 0.975f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createIQ3_SRandom({rows, cols}); }},
        {"IQ3_XXS", 0.970f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createIQ3_XXSRandom({rows, cols}); }},
        {"IQ2_S", 0.960f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createIQ2_SRandom({rows, cols}); }},
        {"IQ2_XS", 0.960f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createIQ2_XSRandom({rows, cols}); }},
        {"IQ2_XXS", 0.950f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createIQ2_XXSRandom({rows, cols}); }},
        {"IQ1_S", 0.930f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createIQ1_SRandom({rows, cols}); }},
        {"IQ1_M", 0.930f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createIQ1_MRandom({rows, cols}); }},
        {"MXFP4", 0.980f, [](size_t rows, size_t cols)
         { return test::TestTensorFactory::createMXFP4Random({rows, cols}); }},
    };

    float vectorCosine(const std::vector<float> &actual, const std::vector<float> &expected)
    {
        double dot = 0.0;
        double actual_norm = 0.0;
        double expected_norm = 0.0;
        for (size_t i = 0; i < actual.size(); ++i)
        {
            dot += static_cast<double>(actual[i]) * expected[i];
            actual_norm += static_cast<double>(actual[i]) * actual[i];
            expected_norm += static_cast<double>(expected[i]) * expected[i];
        }
        if (actual_norm == 0.0 || expected_norm == 0.0)
            return 0.0f;
        return static_cast<float>(dot / (std::sqrt(actual_norm) * std::sqrt(expected_norm)));
    }

    float vectorRelativeL2(const std::vector<float> &actual, const std::vector<float> &expected)
    {
        double sum_sq_diff = 0.0;
        double sum_sq_ref = 0.0;
        for (size_t i = 0; i < actual.size(); ++i)
        {
            const double diff = static_cast<double>(actual[i]) - expected[i];
            sum_sq_diff += diff * diff;
            sum_sq_ref += static_cast<double>(expected[i]) * expected[i];
        }
        return static_cast<float>(std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-30)));
    }

    float vectorMaxAbsDiff(const std::vector<float> &actual, const std::vector<float> &expected)
    {
        float max_abs = 0.0f;
        for (size_t i = 0; i < actual.size(); ++i)
            max_abs = std::max(max_abs, std::abs(actual[i] - expected[i]));
        return max_abs;
    }

    float vectorMaxAbsValue(const std::vector<float> &values)
    {
        float max_abs = 0.0f;
        for (float value : values)
            max_abs = std::max(max_abs, std::abs(value));
        return max_abs;
    }

    void appendCpuGDNProjectionReference(
        const float *input,
        const std::vector<float> &weights,
        int rows,
        int cols,
        std::vector<float> &out)
    {
        for (int row = 0; row < rows; ++row)
        {
            double acc = 0.0;
            for (int col = 0; col < cols; ++col)
                acc += static_cast<double>(input[col]) * weights[static_cast<size_t>(row) * cols + col];
            out.push_back(static_cast<float>(acc));
        }
    }

    void appendTensorData(FP32Tensor *tensor, int count, std::vector<float> &out)
    {
        const float *data = tensor->data();
        out.insert(out.end(), data, data + count);
    }

    struct GDNProjectionBundle
    {
        std::unique_ptr<TensorBase> weights;
        std::vector<float> weights_fp32;
        rocm::ROCmPackedWeights packed;
        std::unique_ptr<rocm::ROCmQuantisedGemmKernel> kernel;
    };
#endif

    class RecordingWorkspaceGemm final : public ITensorGemm, public IWorkspaceConsumer
    {
    public:
        explicit RecordingWorkspaceGemm(std::string name)
            : name_(std::move(name))
        {
        }

        bool supports_device(int) const override { return true; }

        bool multiply_tensor(
            const TensorBase *,
            TensorBase *,
            int,
            int,
            int,
            bool,
            float,
            float,
            const TensorBase *,
            const IMPIContext *,
            int,
            DeviceWorkspaceManager *,
            int) override
        {
            return false;
        }

        WorkspaceRequirements getWorkspaceRequirements(int m, int n = 0, int k = 0) const override
        {
            observed_m.push_back(m);
            observed_n.push_back(n);
            observed_k.push_back(k);

            WorkspaceRequirements reqs;
            reqs.buffers.push_back({
                name_ + "_n" + std::to_string(n),
                static_cast<size_t>(std::max(1, n)),
                1,
                true});
            return reqs;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override { workspace_ = workspace; }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        mutable std::vector<int> observed_m;
        mutable std::vector<int> observed_n;
        mutable std::vector<int> observed_k;

    private:
        std::string name_;
        DeviceWorkspaceManager *workspace_ = nullptr;
    };

} // namespace

TEST(GDNROCmConfig, ConcurrentDecodeFlagDefaultsOnAndParsesEnv)
{
    ScopedEnvVar flag("LLAMINAR_ROCM_GDN_CONCURRENT_DECODE");

    flag.clear();
    EXPECT_TRUE(debugEnv().rocm.gdn_concurrent_decode);

    flag.set("1");
    EXPECT_TRUE(debugEnv().rocm.gdn_concurrent_decode);

    flag.set("0");
    EXPECT_FALSE(debugEnv().rocm.gdn_concurrent_decode);
}

TEST(GDNROCmConfig, MoERouterQ8DefaultsOnAndParsesEnv)
{
    ScopedEnvVar flag("LLAMINAR_ROCM_MOE_ROUTER_Q8");

    flag.clear();
    EXPECT_TRUE(debugEnv().rocm.moe_router_q8);

    flag.set("0");
    EXPECT_FALSE(debugEnv().rocm.moe_router_q8);

    flag.set("1");
    EXPECT_TRUE(debugEnv().rocm.moe_router_q8);
}

TEST(GDNROCmConfig, MoEGroupedDecodeRouterDefaultsOnAndParsesEnv)
{
    ScopedEnvVar flag("LLAMINAR_ROCM_MOE_GROUPED_DECODE_ROUTER");

    flag.clear();
    EXPECT_TRUE(debugEnv().rocm.moe_grouped_decode_router);

    flag.set("0");
    EXPECT_FALSE(debugEnv().rocm.moe_grouped_decode_router);

    flag.set("1");
    EXPECT_TRUE(debugEnv().rocm.moe_grouped_decode_router);
}

TEST(GDNROCmConfig, MoEReuseRouterQ8HiddenDefaultsOnAndParsesEnv)
{
    ScopedEnvVar flag("LLAMINAR_ROCM_MOE_REUSE_ROUTER_Q8_HIDDEN");

    flag.clear();
    EXPECT_TRUE(debugEnv().rocm.moe_reuse_router_q8_hidden);

    flag.set("0");
    EXPECT_FALSE(debugEnv().rocm.moe_reuse_router_q8_hidden);

    flag.set("1");
    EXPECT_TRUE(debugEnv().rocm.moe_reuse_router_q8_hidden);
}

TEST(Test__GDNKernels, ShortConv_WorkspaceRequirementUsesActiveSeqLen)
{
    ShortConv1dStage::Params p;
    p.device_id = DeviceId::rocm(0);
    p.seq_len = 1;
    p.channels = 8192;

    ShortConv1dStage stage(p);
    const auto reqs = stage.getWorkspaceRequirements(/*m=*/1536);

    const auto *scratch = reqs.find(ShortConv1dStage::WS_INPLACE_PREFILL_SCRATCH);
    ASSERT_NE(scratch, nullptr);
    EXPECT_EQ(scratch->size_bytes,
              static_cast<size_t>(1536) * static_cast<size_t>(8192) * sizeof(float));
    EXPECT_TRUE(scratch->required);

    for (const auto &buffer : reqs.buffers)
    {
        EXPECT_EQ(
            buffer.name.find("effective_seq_len_scalar"),
            std::string::npos)
            << "GPU GDN prefill must consume the arena-owned device request "
               "length directly, not allocate a host-fed replay scalar";
    }
}

TEST(Test__GDNKernels, Recurrence_WorkspaceRequirementSharesMergedQKVScratch)
{
    GDNRecurrenceStage::Params p;
    p.device_id = DeviceId::rocm(0);
    p.seq_len = 1;
    p.n_heads = 32;
    p.n_k_heads = 4;
    p.d_k = 128;
    p.d_v = 128;
    p.global_v_head_offset = 8;

    GDNRecurrenceStage stage(p);
    const auto reqs = stage.getWorkspaceRequirements(/*m=*/1536);

    const auto *scratch = reqs.find(GDNRecurrenceStage::WS_DEINTERLEAVE_SCRATCH);
    ASSERT_NE(scratch, nullptr);
    const size_t row_floats = static_cast<size_t>(32) * static_cast<size_t>((2 * 128) + 128);
    const size_t wy_floats = gdn::gdnWYPrefillWorkspaceFloats(1536, 32, 128, 128);
    EXPECT_EQ(scratch->size_bytes,
              (static_cast<size_t>(1536) * row_floats + wy_floats) * sizeof(float));
    EXPECT_TRUE(scratch->required);
}

TEST(Test__GDNKernels, ShortConv_WorkspaceNamesUseStableLayerIdAcrossRebuilds)
{
    auto countPrefixed = [](const WorkspaceRequirements &reqs, const std::string &prefix)
    {
        int count = 0;
        for (const auto &buffer : reqs.buffers)
        {
            if (buffer.name.rfind(prefix, 0) == 0)
                ++count;
        }
        return count;
    };

    ShortConv1dStage::Params p;
    p.device_id = DeviceId::rocm(0);
    p.seq_len = 2;
    p.channels = 128;
    p.kernel_size = 4;
    p.layer_idx = 17;
    p.verifier_state_capture_rows = 1;

    ShortConv1dStage first(p);
    ShortConv1dStage rebuilt(p);

    WorkspaceRequirements merged;
    merged.merge(first.getWorkspaceRequirements(/*m=*/2));
    merged.merge(rebuilt.getWorkspaceRequirements(/*m=*/2));

    EXPECT_EQ(merged.find("gdn_shortconv_effective_seq_len_scalar_layer17"), nullptr);
    EXPECT_NE(merged.find("gdn_shortconv_speculative_state_slots_layer17"), nullptr);
    EXPECT_EQ(countPrefixed(merged, ShortConv1dStage::WS_SPECULATIVE_STATE_SLOTS), 1);
}

TEST(Test__GDNKernels, Recurrence_WorkspaceNamesUseStableLayerIdAcrossRebuilds)
{
    auto countPrefixed = [](const WorkspaceRequirements &reqs, const std::string &prefix)
    {
        int count = 0;
        for (const auto &buffer : reqs.buffers)
        {
            if (buffer.name.rfind(prefix, 0) == 0)
                ++count;
        }
        return count;
    };

    GDNRecurrenceStage::Params p;
    p.device_id = DeviceId::rocm(0);
    p.seq_len = 2;
    p.n_heads = 2;
    p.n_k_heads = 2;
    p.d_k = 8;
    p.d_v = 8;
    p.layer_idx = 17;
    p.verifier_state_capture_rows = 1;

    GDNRecurrenceStage first(p);
    GDNRecurrenceStage rebuilt(p);

    WorkspaceRequirements merged;
    merged.merge(first.getWorkspaceRequirements(/*m=*/2));
    merged.merge(rebuilt.getWorkspaceRequirements(/*m=*/2));

    EXPECT_EQ(merged.find("gdn_effective_seq_len_scalar_layer17"), nullptr);
    EXPECT_NE(merged.find("gdn_speculative_state_slots_layer17"), nullptr);
    EXPECT_EQ(countPrefixed(merged, GDNRecurrenceStage::WS_SPECULATIVE_STATE_SLOTS), 1);
}

TEST(Test__GDNKernels, Projection_WorkspaceRequirementsUsePerProjectionN)
{
    RecordingWorkspaceGemm qkv("qkv");
    RecordingWorkspaceGemm z("z");
    RecordingWorkspaceGemm alpha("alpha");
    RecordingWorkspaceGemm beta("beta");

    GDNProjectionStage::Params p;
    p.device_id = DeviceId::rocm(0);
    p.m = 4;
    p.k = 128;
    p.n_qkv = 96;
    p.n_z = 64;
    p.n_a = 8;
    p.n_b = 12;
    p.gemm_qkv = &qkv;
    p.gemm_z = &z;
    p.gemm_a = &alpha;
    p.gemm_b = &beta;

    GDNProjectionStage stage(p);
    const auto reqs = stage.getWorkspaceRequirements(/*m=*/4, /*n=*/999, /*k=*/128);
    (void)reqs;

    ASSERT_EQ(qkv.observed_n, std::vector<int>({96}));
    ASSERT_EQ(z.observed_n, std::vector<int>({64}));
    ASSERT_EQ(alpha.observed_n, std::vector<int>({8}));
    ASSERT_EQ(beta.observed_n, std::vector<int>({12}));

    EXPECT_EQ(qkv.observed_m, std::vector<int>({4}));
    EXPECT_EQ(z.observed_k, std::vector<int>({128}));
}

// ============================================================================
// Mock Kernels for verifying stage delegation
// ============================================================================

class MockShortConvolution : public ITensorShortConvolution
{
public:
    MOCK_METHOD(bool, forward,
                (const float *input, const float *weight, const float *bias,
                 float *output, float *conv_state,
                 int seq_len, int channels, int kernel_size,
                 bool apply_silu),
                (override));
};

class MockGatedDeltaNet : public ITensorGatedDeltaNet
{
public:
    bool merged_qkv_result = true;
    int merged_qkv_calls = 0;
    int last_merged_qkv_stride = 0;
    int last_merged_seq_len = 0;
    int last_merged_n_k_heads = 0;
    int last_merged_n_heads = 0;
    int last_merged_d_k = 0;
    int last_merged_d_v = 0;
    int last_merged_global_v_head_offset = 0;

    MOCK_METHOD(bool, chunk_forward,
                (const float *Q, const float *K, const float *V,
                 const float *alpha, const float *beta_raw,
                 const float *A_log, const float *dt_bias,
                 float *output, float *state,
                 int seq_len, int n_heads, int d_k, int d_v,
                int chunk_size, bool use_qk_l2norm),
                (override));

    bool chunkForwardMergedQKV(
        const float *, int qkv_stride,
        const float *, const float *,
        const float *, const float *,
        float *, float *,
        int seq_len, int n_k_heads, int n_heads, int d_k, int d_v,
        int global_v_head_offset, int, bool) override
    {
        ++merged_qkv_calls;
        last_merged_qkv_stride = qkv_stride;
        last_merged_seq_len = seq_len;
        last_merged_n_k_heads = n_k_heads;
        last_merged_n_heads = n_heads;
        last_merged_d_k = d_k;
        last_merged_d_v = d_v;
        last_merged_global_v_head_offset = global_v_head_offset;
        return merged_qkv_result;
    }

    MOCK_METHOD(bool, recurrent_step,
                (const float *q, const float *k, const float *v,
                 const float *alpha, const float *beta_raw,
                 const float *A_log, const float *dt_bias,
                 float *output, float *state,
                 int n_heads, int d_k, int d_v,
                 bool use_qk_l2norm),
                (override));

    MOCK_METHOD(bool, deinterleave_qkv_device,
                (const float *d_merged_qkv,
                 float *&d_q, float *&d_k, float *&d_v,
                 DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
                 int head_dim_k, int head_dim_v, int global_v_head_offset),
                (override));
};

class RecordingShortConvolution final : public ITensorShortConvolution
{
public:
    float *capture_workspace = reinterpret_cast<float *>(static_cast<std::uintptr_t>(0x1234));
    int capture_rows = 7;
    int capture_state_size = 9;
    int capture_bind_calls = 0;
    float *speculative_workspace = reinterpret_cast<float *>(static_cast<std::uintptr_t>(0x2345));
    int speculative_state_size = 10;
    int speculative_bind_calls = 0;
    int restore_row_calls = 0;
    int restore_device_index_calls = 0;
    float *restore_capture_workspace = nullptr;
    int restore_capture_rows = 0;
    int restore_capture_state_size = 0;
    float *restore_dst_state = nullptr;
    int restore_row = -1;
    const int *restore_device_index = nullptr;
    void *restore_stream = nullptr;

    void bindVerifierStateCaptureWorkspace(float *workspace, int rows, int state_size) override
    {
        ++capture_bind_calls;
        capture_workspace = workspace;
        capture_rows = rows;
        capture_state_size = state_size;
    }

    void bindSpeculativeStateWorkspace(float *workspace, int state_size) override
    {
        ++speculative_bind_calls;
        speculative_workspace = workspace;
        speculative_state_size = state_size;
    }

    bool forward(
        const float *, const float *, const float *,
        float *, float *,
        int, int, int,
        bool) override
    {
        return true;
    }

    bool restoreVerifierStateCaptureRow(float *dst_state, int row, void *stream) override
    {
        ++restore_row_calls;
        restore_capture_workspace = capture_workspace;
        restore_capture_rows = capture_rows;
        restore_capture_state_size = capture_state_size;
        restore_dst_state = dst_state;
        restore_row = row;
        restore_stream = stream;
        return capture_workspace != nullptr && (dst_state != nullptr || stream != nullptr);
    }

    bool restoreVerifierStateCaptureRowFromDeviceIndex(
        float *dst_state,
        const int *device_row_index,
        void *stream) override
    {
        ++restore_device_index_calls;
        restore_capture_workspace = capture_workspace;
        restore_capture_rows = capture_rows;
        restore_capture_state_size = capture_state_size;
        restore_dst_state = dst_state;
        restore_device_index = device_row_index;
        restore_stream = stream;
        return capture_workspace != nullptr &&
               device_row_index != nullptr && stream != nullptr;
    }
};

class RecordingGatedDeltaNet final : public ITensorGatedDeltaNet
{
public:
    float *capture_workspace = reinterpret_cast<float *>(static_cast<std::uintptr_t>(0x5678));
    int capture_rows = 11;
    int capture_state_size = 13;
    int capture_bind_calls = 0;
    float *compact_slots = nullptr;
    size_t compact_slot_floats = 0;
    int compact_rows = 0;

    /** @brief Record typed CPU compact storage separately from dense GPU metadata. */
    void bindCPUSharedStateCapture(float *slots,size_t slot_floats,int rows) override
    {
        compact_slots = slots;
        compact_slot_floats = slot_floats;
        compact_rows = rows;
    }

    float *speculative_workspace = reinterpret_cast<float *>(static_cast<std::uintptr_t>(0x6789));
    int speculative_state_size = 14;
    int speculative_bind_calls = 0;
    int restore_row_calls = 0;
    int restore_device_index_calls = 0;
    float *restore_capture_workspace = nullptr;
    int restore_capture_rows = 0;
    int restore_capture_state_size = 0;
    float *restore_dst_state = nullptr;
    int restore_row = -1;
    const int *restore_device_index = nullptr;
    void *restore_stream = nullptr;

    void bindVerifierStateCaptureWorkspace(float *workspace, int rows, int state_size) override
    {
        ++capture_bind_calls;
        capture_workspace = workspace;
        capture_rows = rows;
        capture_state_size = state_size;
    }

    void bindSpeculativeStateWorkspace(float *workspace, int state_size) override
    {
        ++speculative_bind_calls;
        speculative_workspace = workspace;
        speculative_state_size = state_size;
    }

    bool chunk_forward(
        const float *, const float *, const float *,
        const float *, const float *,
        const float *, const float *,
        float *, float *,
        int, int, int, int,
        int, bool) override
    {
        return true;
    }

    bool chunkForwardMergedQKV(
        const float *, int,
        const float *, const float *,
        const float *, const float *,
        float *, float *,
        int, int, int, int, int,
        int, int, bool) override
    {
        return true;
    }

    bool recurrent_step(
        const float *, const float *, const float *,
        const float *, const float *,
        const float *, const float *,
        float *, float *,
        int, int, int,
        bool) override
    {
        return true;
    }

    bool restoreVerifierStateCaptureRow(float *dst_state, int row, void *stream) override
    {
        ++restore_row_calls;
        restore_capture_workspace = capture_workspace;
        restore_capture_rows = capture_rows;
        restore_capture_state_size = capture_state_size;
        restore_dst_state = dst_state;
        restore_row = row;
        restore_stream = stream;
        return capture_workspace != nullptr && (dst_state != nullptr || stream != nullptr);
    }

    bool restoreVerifierStateCaptureRowFromDeviceIndex(
        float *dst_state,
        const int *device_row_index,
        void *stream) override
    {
        ++restore_device_index_calls;
        restore_capture_workspace = capture_workspace;
        restore_capture_rows = capture_rows;
        restore_capture_state_size = capture_state_size;
        restore_dst_state = dst_state;
        restore_device_index = device_row_index;
        restore_stream = stream;
        return capture_workspace != nullptr &&
               device_row_index != nullptr && stream != nullptr;
    }
};

TEST(Test__GDNKernels, NonVerifierShortConvStageClearsStaleSpeculativeStateBinding)
{
    RecordingShortConvolution kernel;

    ShortConv1dStage::Params p;
    p.device_id = DeviceId::cpu();
    p.seq_len = 1;
    p.channels = 16;
    p.kernel_size = 4;
    p.verifier_state_capture_rows = 0;
    p.kernel = &kernel;

    ShortConv1dStage stage(p);
    stage.bindWorkspace(nullptr);

    EXPECT_EQ(kernel.capture_bind_calls, 1);
    EXPECT_EQ(kernel.capture_workspace, nullptr);
    EXPECT_EQ(kernel.capture_rows, 0);
    EXPECT_EQ(kernel.capture_state_size, 48);
    EXPECT_EQ(kernel.speculative_bind_calls, 1);
    EXPECT_EQ(kernel.speculative_workspace, nullptr);
    EXPECT_EQ(kernel.speculative_state_size, 48);
}

TEST(Test__GDNKernels, NonVerifierRecurrenceStageClearsStaleSpeculativeStateBinding)
{
    RecordingGatedDeltaNet kernel;

    GDNRecurrenceStage::Params p;
    p.device_id = DeviceId::cpu();
    p.seq_len = 1;
    p.n_heads = 2;
    p.n_k_heads = 2;
    p.d_k = 4;
    p.d_v = 4;
    p.verifier_state_capture_rows = 0;
    p.kernel = &kernel;

    GDNRecurrenceStage stage(p);
    stage.bindWorkspace(nullptr);

    EXPECT_EQ(kernel.capture_bind_calls, 1);
    EXPECT_EQ(kernel.capture_workspace, nullptr);
    EXPECT_EQ(kernel.capture_rows, 0);
    EXPECT_EQ(kernel.capture_state_size, CPUGDNStateLayout(2,4,4).floats());
    EXPECT_EQ(kernel.speculative_bind_calls, 1);
    EXPECT_EQ(kernel.speculative_workspace, nullptr);
    EXPECT_EQ(kernel.speculative_state_size, CPUGDNStateLayout(2,4,4).floats());
}

TEST(Test__GDNKernels, CPUShortConvVerifierStageRequiresManagerOwnedCaptureSlots)
{
    ensureCPUBackendForWorkspace();
    RecordingShortConvolution kernel;
    std::vector<float> conv_state(48, 0.0f);

    ShortConv1dStage::Params p;
    p.device_id = DeviceId::cpu();
    p.seq_len = 2;
    p.channels = 16;
    p.kernel_size = 4;
    p.verifier_state_capture_rows = 2;
    p.conv_state = conv_state.data();
    p.kernel = &kernel;

    ShortConv1dStage stage(p);
    stage.bindWorkspace(nullptr);

    EXPECT_EQ(kernel.capture_bind_calls, 1);
    EXPECT_EQ(kernel.capture_workspace, nullptr);
    EXPECT_EQ(kernel.capture_rows, 0);
    EXPECT_EQ(kernel.capture_state_size, 48);
    EXPECT_EQ(kernel.speculative_bind_calls, 1);
    EXPECT_EQ(kernel.speculative_workspace, nullptr);
    EXPECT_EQ(kernel.speculative_state_size, 48);
    EXPECT_TRUE(stage.hasVerifierStateCapture());

    const WorkspaceRequirements reqs = stage.getWorkspaceRequirements(/*m=*/2);
    ASSERT_EQ(reqs.buffers.size(), 1U);
    DeviceWorkspaceManager workspace(
        DeviceId::cpu(),
        reqs.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(workspace.allocate(reqs));

    stage.bindWorkspace(&workspace);
    EXPECT_EQ(kernel.capture_workspace,
              workspace.getBuffer(reqs.buffers.front().name));
    EXPECT_NE(kernel.capture_workspace, conv_state.data());
    EXPECT_EQ(kernel.capture_rows, 2);
}

TEST(Test__GDNKernels, CPURecurrenceVerifierStageRequiresManagerOwnedCaptureSlots)
{
    ensureCPUBackendForWorkspace();
    RecordingGatedDeltaNet kernel;
    std::vector<float> recurrence_state(CPUGDNStateLayout(2,4,4).floats(), 0.0f);

    GDNRecurrenceStage::Params p;
    p.device_id = DeviceId::cpu();
    p.seq_len = 2;
    p.n_heads = 2;
    p.n_k_heads = 2;
    p.d_k = 4;
    p.d_v = 4;
    p.verifier_state_capture_rows = 2;
    p.recurrence_state = recurrence_state.data();
    p.kernel = &kernel;

    GDNRecurrenceStage stage(p);
    stage.bindWorkspace(nullptr);

    EXPECT_EQ(kernel.capture_bind_calls, 1);
    EXPECT_EQ(kernel.capture_workspace, nullptr);
    EXPECT_EQ(kernel.capture_rows, 0);
    EXPECT_EQ(kernel.capture_state_size, CPUGDNStateLayout(2,4,4).floats());
    EXPECT_EQ(kernel.speculative_bind_calls, 1);
    EXPECT_EQ(kernel.speculative_workspace, nullptr);
    EXPECT_EQ(kernel.speculative_state_size, CPUGDNStateLayout(2,4,4).floats());
    EXPECT_TRUE(stage.hasVerifierStateCapture());

    const WorkspaceRequirements reqs = stage.getWorkspaceRequirements(/*m=*/2);
    ASSERT_EQ(reqs.buffers.size(), 1U);
    DeviceWorkspaceManager workspace(
        DeviceId::cpu(),
        reqs.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(workspace.allocate(reqs));

    stage.bindWorkspace(&workspace);
    EXPECT_EQ(kernel.capture_workspace,
              workspace.getBuffer(reqs.buffers.front().name));
    EXPECT_NE(kernel.capture_workspace, recurrence_state.data());
    EXPECT_EQ(kernel.capture_rows, 2);
}

TEST(Test__GDNKernels, ShortConvStageResetClearsStaleSpeculativeStateBinding)
{
    RecordingShortConvolution kernel;

    ShortConv1dStage::Params p;
    p.device_id = DeviceId::cpu();
    p.seq_len = 2;
    p.channels = 16;
    p.kernel_size = 4;
    p.verifier_state_capture_rows = 2;
    p.kernel = &kernel;

    ShortConv1dStage stage(p);
    stage.resetSessionState();

    EXPECT_EQ(kernel.capture_bind_calls, 1);
    EXPECT_EQ(kernel.capture_workspace, nullptr);
    EXPECT_EQ(kernel.capture_rows, 0);
    EXPECT_EQ(kernel.capture_state_size, 48);
    EXPECT_EQ(kernel.speculative_bind_calls, 1);
    EXPECT_EQ(kernel.speculative_workspace, nullptr);
    EXPECT_EQ(kernel.speculative_state_size, 48);
}

TEST(Test__GDNKernels, RecurrenceStageResetClearsStaleSpeculativeStateBinding)
{
    RecordingGatedDeltaNet kernel;

    GDNRecurrenceStage::Params p;
    p.device_id = DeviceId::cpu();
    p.seq_len = 2;
    p.n_heads = 2;
    p.n_k_heads = 2;
    p.d_k = 4;
    p.d_v = 4;
    p.verifier_state_capture_rows = 2;
    p.kernel = &kernel;

    GDNRecurrenceStage stage(p);
    stage.resetSessionState();

    EXPECT_EQ(kernel.capture_bind_calls, 1);
    EXPECT_EQ(kernel.capture_workspace, nullptr);
    EXPECT_EQ(kernel.capture_rows, 0);
    EXPECT_EQ(kernel.capture_state_size, CPUGDNStateLayout(2,4,4).floats());
    EXPECT_EQ(kernel.speculative_bind_calls, 1);
    EXPECT_EQ(kernel.speculative_workspace, nullptr);
    EXPECT_EQ(kernel.speculative_state_size, CPUGDNStateLayout(2,4,4).floats());
}

TEST(Test__GDNKernels, ShortConvGraphReplayRequiresNoHostWorkspaceRebind)
{
    ensureCPUBackendForWorkspace();
    RecordingShortConvolution kernel;

    ShortConv1dStage::Params verifier_p;
    verifier_p.device_id = DeviceId::cpu();
    verifier_p.seq_len = 2;
    verifier_p.channels = 16;
    verifier_p.kernel_size = 4;
    verifier_p.verifier_state_capture_rows = 2;
    verifier_p.kernel = &kernel;

    ShortConv1dStage verifier_stage(verifier_p);
    WorkspaceRequirements reqs = verifier_stage.getWorkspaceRequirements(/*m=*/2);
    ASSERT_TRUE(reqs.has_required_buffers());
    DeviceWorkspaceManager workspace(
        DeviceId::cpu(),
        reqs.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(workspace.allocate(reqs));

    verifier_stage.bindWorkspace(&workspace);
    float *verifier_capture = kernel.capture_workspace;
    ASSERT_NE(verifier_capture, nullptr);
    EXPECT_EQ(kernel.capture_rows, 2);
    EXPECT_EQ(kernel.capture_state_size, 48);
    ShortConv1dStage::Params normal_p = verifier_p;
    normal_p.verifier_state_capture_rows = 0;
    ShortConv1dStage normal_stage(normal_p);
    normal_stage.bindWorkspace(nullptr);
    ASSERT_EQ(kernel.capture_workspace, nullptr);
    ASSERT_EQ(kernel.capture_rows, 0);

    EXPECT_EQ(kernel.capture_workspace, nullptr)
        << "Captured replay must not mutate shared host kernel bindings; the "
           "explicit publication entry point owns any required rebind.";
}

TEST(Test__GDNKernels, ShortConvPublicationUsesStageBoundManagerCaptureAfterSharedKernelClear)
{
    ensureCPUBackendForWorkspace();
    RecordingShortConvolution kernel;
    std::vector<float> conv_state(48, 0.0f);

    ShortConv1dStage::Params verifier_p;
    verifier_p.device_id = DeviceId::cpu();
    verifier_p.seq_len = 2;
    verifier_p.channels = 16;
    verifier_p.kernel_size = 4;
    verifier_p.verifier_state_capture_rows = 2;
    verifier_p.conv_state = conv_state.data();
    verifier_p.kernel = &kernel;

    ShortConv1dStage verifier_stage(verifier_p);
    WorkspaceRequirements reqs = verifier_stage.getWorkspaceRequirements(/*m=*/2);
    ASSERT_TRUE(reqs.has_required_buffers());
    DeviceWorkspaceManager workspace(
        DeviceId::cpu(),
        reqs.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(workspace.allocate(reqs));

    verifier_stage.bindWorkspace(&workspace);
    float *verifier_capture = kernel.capture_workspace;
    ASSERT_NE(verifier_capture, nullptr);
    for (int i = 0; i < 96; ++i)
        verifier_capture[i] = 1000.0f + static_cast<float>(i);

    ShortConv1dStage::Params normal_p = verifier_p;
    normal_p.verifier_state_capture_rows = 0;
    ShortConv1dStage normal_stage(normal_p);
    normal_stage.bindWorkspace(nullptr);
    ASSERT_EQ(kernel.capture_workspace, nullptr);

    ASSERT_TRUE(verifier_stage.restoreVerifierStateCaptureRow(1, nullptr));
    EXPECT_EQ(kernel.restore_row_calls, 0)
        << "CPU publication must not route through a shared kernel binding";
    for (int i = 0; i < 48; ++i)
    {
        EXPECT_EQ(conv_state[static_cast<size_t>(i)],
                  verifier_capture[48 + i]);
    }

    normal_stage.bindWorkspace(nullptr);
    ASSERT_EQ(kernel.capture_workspace, nullptr);

    int device_row_index = 1;
    void *fake_stream = &device_row_index;
    ASSERT_TRUE(verifier_stage.restoreVerifierStateCaptureRowFromDeviceIndex(
        std::span(&device_row_index, 1),
        fake_stream));
    EXPECT_EQ(kernel.restore_device_index_calls, 1);
    EXPECT_EQ(kernel.restore_capture_workspace, verifier_capture)
        << "Device-indexed publication must also rebind the verifier workspace";
    EXPECT_EQ(kernel.restore_capture_rows, 2);
    EXPECT_EQ(kernel.restore_capture_state_size, 48);
    EXPECT_EQ(kernel.restore_dst_state, nullptr)
        << "Device-indexed publication restores backend-owned live state only; "
           "host mirror refresh must stay out of the hot path.";
    EXPECT_EQ(kernel.restore_device_index, &device_row_index);
    EXPECT_EQ(kernel.restore_stream, fake_stream);
}

TEST(Test__GDNKernels, ShortConvGpuScalarPublicationDoesNotPassHostMirrorToBackend)
{
    ensureCPUBackendForWorkspace();
    RecordingShortConvolution kernel;
    std::vector<float> conv_state(48, 0.0f);

    ShortConv1dStage::Params verifier_p;
    verifier_p.device_id = DeviceId::cuda(0);
    verifier_p.seq_len = 2;
    verifier_p.channels = 16;
    verifier_p.kernel_size = 4;
    verifier_p.verifier_state_capture_rows = 2;
    verifier_p.conv_state = conv_state.data();
    verifier_p.kernel = &kernel;

    ShortConv1dStage verifier_stage(verifier_p);
    WorkspaceRequirements reqs = verifier_stage.getWorkspaceRequirements(/*m=*/2);
    ASSERT_TRUE(reqs.has_required_buffers());

    /*
     * The fake kernel records pointer handoff only; using a CPU workspace keeps
     * the unit test free of CUDA allocation while still exercising the GPU
     * branch selected by verifier_p.device_id.
     */
    DeviceWorkspaceManager workspace(
        DeviceId::cpu(),
        reqs.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(workspace.allocate(reqs));

    verifier_stage.bindWorkspace(&workspace);
    float *verifier_capture = kernel.capture_workspace;
    ASSERT_NE(verifier_capture, nullptr);

    ShortConv1dStage::Params normal_p = verifier_p;
    normal_p.verifier_state_capture_rows = 0;
    ShortConv1dStage normal_stage(normal_p);
    normal_stage.bindWorkspace(nullptr);
    ASSERT_EQ(kernel.capture_workspace, nullptr);

    void *fake_stream = verifier_capture;
    ASSERT_TRUE(verifier_stage.restoreVerifierStateCaptureRow(1, fake_stream));
    EXPECT_EQ(kernel.restore_row_calls, 1);
    EXPECT_EQ(kernel.restore_capture_workspace, verifier_capture)
        << "GPU publication must rebind this verifier graph's capture slots.";
    EXPECT_EQ(kernel.restore_dst_state, nullptr)
        << "GPU scalar publication must not ask the backend to refresh a host "
           "GDN mirror from a LocalTP worker thread.";
    EXPECT_EQ(kernel.restore_row, 1);
    EXPECT_EQ(kernel.restore_stream, fake_stream);
}

TEST(Test__GDNKernels, RecurrenceGraphReplayRequiresNoHostWorkspaceRebind)
{
    ensureCPUBackendForWorkspace();
    RecordingGatedDeltaNet kernel;

    GDNRecurrenceStage::Params verifier_p;
    verifier_p.device_id = DeviceId::cpu();
    verifier_p.seq_len = 2;
    verifier_p.n_heads = 2;
    verifier_p.n_k_heads = 2;
    verifier_p.d_k = 4;
    verifier_p.d_v = 4;
    verifier_p.verifier_state_capture_rows = 2;
    verifier_p.kernel = &kernel;

    GDNRecurrenceStage verifier_stage(verifier_p);
    WorkspaceRequirements reqs = verifier_stage.getWorkspaceRequirements(/*m=*/2);
    ASSERT_TRUE(reqs.has_required_buffers());
    DeviceWorkspaceManager workspace(
        DeviceId::cpu(),
        reqs.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(workspace.allocate(reqs));

    verifier_stage.bindWorkspace(&workspace);
    float *verifier_capture = kernel.capture_workspace;
    ASSERT_NE(verifier_capture, nullptr);
    EXPECT_EQ(kernel.capture_rows, 2);
    EXPECT_EQ(kernel.capture_state_size, CPUGDNStateLayout(2,4,4).floats());
    GDNRecurrenceStage::Params normal_p = verifier_p;
    normal_p.verifier_state_capture_rows = 0;
    GDNRecurrenceStage normal_stage(normal_p);
    normal_stage.bindWorkspace(nullptr);
    ASSERT_EQ(kernel.capture_workspace, nullptr);
    ASSERT_EQ(kernel.capture_rows, 0);

    EXPECT_EQ(kernel.capture_workspace, nullptr)
        << "Captured replay must not mutate shared host kernel bindings; the "
           "explicit publication entry point owns any required rebind.";
}

TEST(Test__GDNKernels, RecurrencePublicationUsesStageBoundManagerCaptureAfterSharedKernelClear)
{
    ensureCPUBackendForWorkspace();
    RecordingGatedDeltaNet kernel;
    std::vector<float> recurrence_state(CPUGDNStateLayout(2,4,4).floats(), 0.0f);

    GDNRecurrenceStage::Params verifier_p;
    verifier_p.device_id = DeviceId::cpu();
    verifier_p.seq_len = 2;
    verifier_p.n_heads = 2;
    verifier_p.n_k_heads = 2;
    verifier_p.d_k = 4;
    verifier_p.d_v = 4;
    verifier_p.verifier_state_capture_rows = 2;
    verifier_p.recurrence_state = recurrence_state.data();
    verifier_p.kernel = &kernel;

    GDNRecurrenceStage verifier_stage(verifier_p);
    WorkspaceRequirements reqs = verifier_stage.getWorkspaceRequirements(/*m=*/2);
    ASSERT_TRUE(reqs.has_required_buffers());
    DeviceWorkspaceManager workspace(
        DeviceId::cpu(),
        reqs.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(workspace.allocate(reqs));

    verifier_stage.bindWorkspace(&workspace);
    float *verifier_capture = kernel.capture_workspace;
    ASSERT_NE(verifier_capture, nullptr);
    const auto expected_candidate = seedCPUGDNCompactTestTransaction(verifier_capture, 2, 4, 4, 2, 2000.0f);

    GDNRecurrenceStage::Params normal_p = verifier_p;
    normal_p.verifier_state_capture_rows = 0;
    GDNRecurrenceStage normal_stage(normal_p);
    normal_stage.bindWorkspace(nullptr);
    ASSERT_EQ(kernel.capture_workspace, nullptr);

    ASSERT_TRUE(verifier_stage.restoreVerifierStateCaptureRow(1, nullptr));
    EXPECT_EQ(kernel.restore_row_calls, 0)
        << "CPU publication must not route through a shared kernel binding";
    for (int i = 0; i < CPUGDNStateLayout(2,4,4).floats(); ++i)
    {
        EXPECT_EQ(recurrence_state[static_cast<size_t>(i)],
                  expected_candidate[static_cast<size_t>(i)]);
    }

    normal_stage.bindWorkspace(nullptr);
    ASSERT_EQ(kernel.capture_workspace, nullptr);

    int device_row_index = 1;
    void *fake_stream = &device_row_index;
    ASSERT_TRUE(verifier_stage.restoreVerifierStateCaptureRowFromDeviceIndex(
        std::span(&device_row_index, 1),
        fake_stream));
    EXPECT_EQ(kernel.restore_device_index_calls, 1);
    EXPECT_EQ(kernel.restore_capture_workspace, verifier_capture)
        << "Device-indexed publication must also rebind the verifier workspace";
    EXPECT_EQ(kernel.restore_capture_rows, 2);
    EXPECT_EQ(kernel.restore_capture_state_size, CPUGDNStateLayout(2,4,4).floats());
    EXPECT_EQ(kernel.restore_dst_state, nullptr)
        << "Device-indexed publication restores backend-owned live state only; "
           "host mirror refresh must stay out of the hot path.";
    EXPECT_EQ(kernel.restore_device_index, &device_row_index);
    EXPECT_EQ(kernel.restore_stream, fake_stream);
}

TEST(Test__GDNKernels, RecurrenceGpuScalarPublicationDoesNotPassHostMirrorToBackend)
{
    ensureCPUBackendForWorkspace();
    RecordingGatedDeltaNet kernel;
    std::vector<float> recurrence_state(32, 0.0f);

    GDNRecurrenceStage::Params verifier_p;
    verifier_p.device_id = DeviceId::cuda(0);
    verifier_p.seq_len = 2;
    verifier_p.n_heads = 2;
    verifier_p.n_k_heads = 2;
    verifier_p.d_k = 4;
    verifier_p.d_v = 4;
    verifier_p.verifier_state_capture_rows = 2;
    verifier_p.recurrence_state = recurrence_state.data();
    verifier_p.kernel = &kernel;

    GDNRecurrenceStage verifier_stage(verifier_p);
    WorkspaceRequirements reqs = verifier_stage.getWorkspaceRequirements(/*m=*/2);
    ASSERT_TRUE(reqs.has_required_buffers());

    /*
     * This is a contract test for the stage-to-kernel call shape, not a CUDA
     * memory test. A CPU workspace provides stable fake capture slots while the
     * CUDA DeviceId forces the GPU scalar publication branch.
     */
    DeviceWorkspaceManager workspace(
        DeviceId::cpu(),
        reqs.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(workspace.allocate(reqs));

    verifier_stage.bindWorkspace(&workspace);
    float *verifier_capture = kernel.capture_workspace;
    ASSERT_NE(verifier_capture, nullptr);

    GDNRecurrenceStage::Params normal_p = verifier_p;
    normal_p.verifier_state_capture_rows = 0;
    GDNRecurrenceStage normal_stage(normal_p);
    normal_stage.bindWorkspace(nullptr);
    ASSERT_EQ(kernel.capture_workspace, nullptr);

    void *fake_stream = verifier_capture;
    ASSERT_TRUE(verifier_stage.restoreVerifierStateCaptureRow(1, fake_stream));
    EXPECT_EQ(kernel.restore_row_calls, 1);
    EXPECT_EQ(kernel.restore_capture_workspace, verifier_capture)
        << "GPU publication must rebind this verifier graph's capture slots.";
    EXPECT_EQ(kernel.restore_dst_state, nullptr)
        << "GPU scalar publication must not ask the backend to refresh a host "
           "GDN mirror from a LocalTP worker thread.";
    EXPECT_EQ(kernel.restore_row, 1);
    EXPECT_EQ(kernel.restore_stream, fake_stream);
}

TEST(Test__GDNKernels, RecurrenceCPUPublicationRestoresParallelStagesFromTheirOwnCaptureSlots)
{
    ensureCPUBackendForWorkspace();
    RecordingGatedDeltaNet shared_kernel;

    std::vector<float> state0(CPUGDNStateLayout(2,4,4).floats(), 0.0f);
    std::vector<float> state1(CPUGDNStateLayout(2,4,4).floats(), 0.0f);

    auto make_stage =
        [&](int layer, std::vector<float> &state)
    {
        GDNRecurrenceStage::Params p;
        p.device_id = DeviceId::cpu();
        p.seq_len = 2;
        p.n_heads = 2;
        p.n_k_heads = 2;
        p.d_k = 4;
        p.d_v = 4;
        p.layer_idx = layer;
        p.verifier_state_capture_rows = 2;
        p.recurrence_state = state.data();
        p.kernel = &shared_kernel;
        return std::make_unique<GDNRecurrenceStage>(p);
    };

    auto stage0 = make_stage(0, state0);
    auto stage1 = make_stage(1, state1);

    WorkspaceRequirements req0 = stage0->getWorkspaceRequirements(/*m=*/2);
    WorkspaceRequirements req1 = stage1->getWorkspaceRequirements(/*m=*/2);
    ASSERT_TRUE(req0.has_required_buffers());
    ASSERT_TRUE(req1.has_required_buffers());
    DeviceWorkspaceManager workspace0(
        DeviceId::cpu(),
        req0.total_bytes_with_alignment() + 1024);
    DeviceWorkspaceManager workspace1(
        DeviceId::cpu(),
        req1.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(workspace0.allocate(req0));
    ASSERT_TRUE(workspace1.allocate(req1));

    stage0->bindWorkspace(&workspace0);
    float *capture0 = shared_kernel.capture_workspace;
    ASSERT_NE(capture0, nullptr);
    const auto expected0 = seedCPUGDNCompactTestTransaction(capture0, 2, 4, 4, 2, 3000.0f);

    stage1->bindWorkspace(&workspace1);
    float *capture1 = shared_kernel.capture_workspace;
    ASSERT_NE(capture1, nullptr);
    ASSERT_NE(capture0, capture1);
    const auto expected1 = seedCPUGDNCompactTestTransaction(capture1, 2, 4, 4, 2, 4000.0f);

    /*
     * A normal decode graph can clear the shared kernel binding before the
     * publication pass.  Publication must still use each stage's own capture
     * slot rather than racing through that shared mutable binding.
     */
    GDNRecurrenceStage::Params normal_p = stage0->getParams();
    normal_p.verifier_state_capture_rows = 0;
    GDNRecurrenceStage normal_stage(normal_p);
    normal_stage.bindWorkspace(nullptr);
    ASSERT_EQ(shared_kernel.capture_workspace, nullptr);

    MTPSpecStepPlan plan;
    plan.draft_count = 2;
    plan.target_rows = 3;
    plan.accepted_count = 2;

    std::vector<IComputeStage *> stages = {stage0.get(), stage1.get()};
    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecStateFromVerifierRow(
            plan,
            /*verifier_restore_row=*/1,
            stages,
            DeviceId::cpu(),
            /*stream=*/nullptr,
            /*require_captured_stage=*/true);
    ASSERT_TRUE(result.ok) << result.error;
    EXPECT_EQ(result.restored_stage_count, 2);
    EXPECT_EQ(shared_kernel.restore_row_calls, 0)
        << "Parallel CPU publication must not use the shared kernel restore path";

    for (int i = 0; i < CPUGDNStateLayout(2,4,4).floats(); ++i)
    {
        EXPECT_EQ(state0[static_cast<size_t>(i)], expected0[static_cast<size_t>(i)]);
        EXPECT_EQ(state1[static_cast<size_t>(i)], expected1[static_cast<size_t>(i)]);
    }
}

TEST(Test__GDNKernels, CPUGatedDeltaNetVerifierRowsMatchSerialRecurrentSteps)
{
    static constexpr int seq_len = 2;
    static constexpr int n_heads = 2;
    static constexpr int d_k = 4;
    static constexpr int d_v = 3;
    static constexpr int state_floats = CPUGDNStateLayout(n_heads,d_k,d_v).floats();
    static constexpr int qk_stride = n_heads * d_k;
    static constexpr int v_stride = n_heads * d_v;

    CPUGatedDeltaNet verifier_kernel;
    CPUGatedDeltaNet serial_kernel;
    std::vector<float> q(static_cast<size_t>(seq_len) * qk_stride);
    std::vector<float> k(q.size());
    std::vector<float> v(static_cast<size_t>(seq_len) * v_stride);
    std::vector<float> alpha(static_cast<size_t>(seq_len) * n_heads);
    std::vector<float> beta(static_cast<size_t>(seq_len) * n_heads);
    std::vector<float> a_log(n_heads);
    std::vector<float> dt_bias(n_heads);
    std::vector<float> initial_state(state_floats);
    std::vector<float> verifier_state = initial_state;
    std::vector<float> serial_state = initial_state;
    std::vector<float> verifier_output(static_cast<size_t>(seq_len) * v_stride, 0.0f);
    std::vector<float> serial_output(verifier_output.size(), 0.0f);
    std::vector<float> capture(static_cast<size_t>(seq_len) * state_floats, 0.0f);

    for (size_t i = 0; i < q.size(); ++i)
    {
        q[i] = 0.01f * static_cast<float>((i % 17) - 8);
        k[i] = 0.02f * static_cast<float>((i % 13) - 6);
    }
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = 0.015f * static_cast<float>((i % 11) - 5);
    for (size_t i = 0; i < alpha.size(); ++i)
    {
        alpha[i] = -0.25f + 0.03f * static_cast<float>(i);
        beta[i] = 0.15f - 0.02f * static_cast<float>(i);
    }
    for (int h = 0; h < n_heads; ++h)
    {
        a_log[static_cast<size_t>(h)] = -0.5f - 0.1f * static_cast<float>(h);
        dt_bias[static_cast<size_t>(h)] = 0.05f * static_cast<float>(h + 1);
    }
    for (int i = 0; i < state_floats; ++i)
        initial_state[static_cast<size_t>(i)] =
            0.001f * static_cast<float>((i % 19) - 9);
    clearCPUGDNTestHistory(initial_state,n_heads,d_k,d_v);
    verifier_state = initial_state;
    clearCPUGDNTestHistory(initial_state,n_heads,d_k,d_v);
    serial_state = initial_state;

    CPUGDNCompactTestCapture compact_capture(verifier_kernel, n_heads, d_k, d_v, seq_len);
    ASSERT_TRUE(verifier_kernel.chunk_forward(
        q.data(),
        k.data(),
        v.data(),
        alpha.data(),
        beta.data(),
        a_log.data(),
        dt_bias.data(),
        verifier_output.data(),
        verifier_state.data(),
        seq_len,
        n_heads,
        d_k,
        d_v,
        /*chunk_size=*/64,
        /*use_qk_l2norm=*/true));

    for (int t = 0; t < seq_len; ++t)
    {
        ASSERT_TRUE(verifier_kernel.restoreVerifierStateCaptureRow(
            capture.data() + static_cast<size_t>(t) * state_floats, t, nullptr));
        ASSERT_TRUE(serial_kernel.recurrent_step(
            q.data() + static_cast<size_t>(t) * qk_stride,
            k.data() + static_cast<size_t>(t) * qk_stride,
            v.data() + static_cast<size_t>(t) * v_stride,
            alpha.data() + static_cast<size_t>(t) * n_heads,
            beta.data() + static_cast<size_t>(t) * n_heads,
            a_log.data(),
            dt_bias.data(),
            serial_output.data() + static_cast<size_t>(t) * v_stride,
            serial_state.data(),
            n_heads,
            d_k,
            d_v,
            /*use_qk_l2norm=*/true));

        expectByteExactFP32(capture.data() + static_cast<size_t>(t) * state_floats,
            serial_state.data(), state_floats, "CPU compact candidate state");
        for (int i = 0; i < state_floats; ++i)
        {
            EXPECT_NEAR(
                capture[static_cast<size_t>(t) * state_floats + i],
                serial_state[static_cast<size_t>(i)],
                1e-7f)
                << "row=" << t << " state_idx=" << i;
        }
    }

    for (size_t i = 0; i < serial_output.size(); ++i)
    {
        EXPECT_NEAR(verifier_output[i], serial_output[i], 1e-7f)
            << "output_idx=" << i;
    }
    expectByteExactFP32(verifier_output.data(), serial_output.data(), serial_output.size(),
        "CPU compact grouped outputs");
    EXPECT_EQ(verifier_state, initial_state)
        << "Verifier capture must not mutate the live state buffer";
}

TEST(Test__GDNKernels, CPUGatedDeltaNetVerifierRowsMatchSerialRecurrentStepsAtQwenSize)
{
    static constexpr int seq_len = 2;
    static constexpr int n_heads = 32;
    static constexpr int d_k = 128;
    static constexpr int d_v = 128;
    static constexpr int state_floats = CPUGDNStateLayout(n_heads,d_k,d_v).floats();
    static constexpr int qk_stride = n_heads * d_k;
    static constexpr int v_stride = n_heads * d_v;

    CPUGatedDeltaNet verifier_kernel;
    CPUGatedDeltaNet serial_kernel;
    std::vector<float> q(static_cast<size_t>(seq_len) * qk_stride);
    std::vector<float> k(q.size());
    std::vector<float> v(static_cast<size_t>(seq_len) * v_stride);
    std::vector<float> alpha(static_cast<size_t>(seq_len) * n_heads);
    std::vector<float> beta(static_cast<size_t>(seq_len) * n_heads);
    std::vector<float> a_log(n_heads);
    std::vector<float> dt_bias(n_heads);
    std::vector<float> initial_state(state_floats);
    std::vector<float> verifier_state;
    std::vector<float> serial_state;
    std::vector<float> verifier_output(static_cast<size_t>(seq_len) * v_stride, 0.0f);
    std::vector<float> serial_output(verifier_output.size(), 0.0f);
    std::vector<float> capture(static_cast<size_t>(seq_len) * state_floats, 0.0f);

    for (size_t i = 0; i < q.size(); ++i)
    {
        q[i] = 0.002f * static_cast<float>((i % 29) - 14);
        k[i] = 0.0015f * static_cast<float>((i % 31) - 15);
    }
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = 0.001f * static_cast<float>((i % 23) - 11);
    for (size_t i = 0; i < alpha.size(); ++i)
    {
        alpha[i] = -0.2f + 0.004f * static_cast<float>(i % 37);
        beta[i] = 0.1f - 0.003f * static_cast<float>(i % 41);
    }
    for (int h = 0; h < n_heads; ++h)
    {
        a_log[static_cast<size_t>(h)] = -0.35f - 0.002f * static_cast<float>(h);
        dt_bias[static_cast<size_t>(h)] = 0.01f * static_cast<float>((h % 7) - 3);
    }
    for (int i = 0; i < state_floats; ++i)
        initial_state[static_cast<size_t>(i)] =
            0.0001f * static_cast<float>((i % 43) - 21);
    clearCPUGDNTestHistory(initial_state,n_heads,d_k,d_v);
    verifier_state = initial_state;
    clearCPUGDNTestHistory(initial_state,n_heads,d_k,d_v);
    serial_state = initial_state;

    CPUGDNCompactTestCapture compact_capture(verifier_kernel, n_heads, d_k, d_v, seq_len);
    ASSERT_TRUE(verifier_kernel.chunk_forward(
        q.data(),
        k.data(),
        v.data(),
        alpha.data(),
        beta.data(),
        a_log.data(),
        dt_bias.data(),
        verifier_output.data(),
        verifier_state.data(),
        seq_len,
        n_heads,
        d_k,
        d_v,
        /*chunk_size=*/64,
        /*use_qk_l2norm=*/true));

    for (int t = 0; t < seq_len; ++t)
    {
        ASSERT_TRUE(verifier_kernel.restoreVerifierStateCaptureRow(
            capture.data() + static_cast<size_t>(t) * state_floats, t, nullptr));
        ASSERT_TRUE(serial_kernel.recurrent_step(
            q.data() + static_cast<size_t>(t) * qk_stride,
            k.data() + static_cast<size_t>(t) * qk_stride,
            v.data() + static_cast<size_t>(t) * v_stride,
            alpha.data() + static_cast<size_t>(t) * n_heads,
            beta.data() + static_cast<size_t>(t) * n_heads,
            a_log.data(),
            dt_bias.data(),
            serial_output.data() + static_cast<size_t>(t) * v_stride,
            serial_state.data(),
            n_heads,
            d_k,
            d_v,
            /*use_qk_l2norm=*/true));

        double max_state_diff = 0.0;
        expectByteExactFP32(capture.data() + static_cast<size_t>(t) * state_floats,
            serial_state.data(), state_floats, "CPU compact candidate state");
        for (int i = 0; i < state_floats; ++i)
        {
            max_state_diff = std::max(
                max_state_diff,
                static_cast<double>(std::abs(
                    capture[static_cast<size_t>(t) * state_floats + i] -
                    serial_state[static_cast<size_t>(i)])));
        }
        EXPECT_LE(max_state_diff, 1e-7)
            << "row=" << t;
    }

    double max_output_diff = 0.0;
    for (size_t i = 0; i < serial_output.size(); ++i)
    {
        max_output_diff = std::max(
            max_output_diff,
            static_cast<double>(std::abs(verifier_output[i] - serial_output[i])));
    }
    EXPECT_LE(max_output_diff, 1e-7);
    expectByteExactFP32(verifier_output.data(), serial_output.data(), serial_output.size(),
        "CPU compact grouped outputs");
    EXPECT_EQ(verifier_state, initial_state)
        << "Verifier capture must not mutate the live state buffer";
}

TEST(Test__GDNKernels, CPUGatedDeltaNetVerifierRowsMatchSerialRecurrentStepsAtQwenSizeRuntimeM)
{
    ScopedPerfStatsEnv perfstats;

    static constexpr int max_rows = test::kGroupedVerifierRuntimeRows.back();
    static constexpr int n_heads = 32;
    static constexpr int d_k = 128;
    static constexpr int d_v = 128;
    static constexpr int state_floats = CPUGDNStateLayout(n_heads,d_k,d_v).floats();
    static constexpr int qk_stride = n_heads * d_k;
    static constexpr int v_stride = n_heads * d_v;

    /*
     * The verifier can run any configured row count. The grouped CPU kernel may parallelize
     * across heads, but for each head it must advance the recurrent state in the
     * same order as serial decode and publish each post-row snapshot exactly.
     */
    std::vector<float> q(static_cast<size_t>(max_rows) * qk_stride);
    std::vector<float> k(q.size());
    std::vector<float> v(static_cast<size_t>(max_rows) * v_stride);
    std::vector<float> alpha(static_cast<size_t>(max_rows) * n_heads);
    std::vector<float> beta(static_cast<size_t>(max_rows) * n_heads);
    std::vector<float> a_log(n_heads);
    std::vector<float> dt_bias(n_heads);
    std::vector<float> initial_state(state_floats);

    for (size_t i = 0; i < q.size(); ++i)
    {
        q[i] = 0.002f * static_cast<float>((i % 29) - 14);
        k[i] = 0.0015f * static_cast<float>((i % 31) - 15);
    }
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = 0.001f * static_cast<float>((i % 23) - 11);
    for (size_t i = 0; i < alpha.size(); ++i)
    {
        alpha[i] = -0.2f + 0.004f * static_cast<float>(i % 37);
        beta[i] = 0.1f - 0.003f * static_cast<float>(i % 41);
    }
    for (int h = 0; h < n_heads; ++h)
    {
        a_log[static_cast<size_t>(h)] = -0.35f - 0.002f * static_cast<float>(h);
        dt_bias[static_cast<size_t>(h)] = 0.01f * static_cast<float>((h % 7) - 3);
    }
    for (int i = 0; i < state_floats; ++i)
        initial_state[static_cast<size_t>(i)] =
            0.0001f * static_cast<float>((i % 43) - 21);

    for (int rows : test::kGroupedVerifierRuntimeRows)
    {
        PerfStatsCollector::reset();
        CPUGatedDeltaNet verifier_kernel;
        CPUGatedDeltaNet serial_kernel;
        clearCPUGDNTestHistory(initial_state,n_heads,d_k,d_v);
        std::vector<float> verifier_state = initial_state;
        std::vector<float> serial_state = initial_state;
        std::vector<float> verifier_output(static_cast<size_t>(rows) * v_stride, 0.0f);
        std::vector<float> serial_output(verifier_output.size(), 0.0f);
        std::vector<float> capture(static_cast<size_t>(rows) * state_floats, 0.0f);

        CPUGDNCompactTestCapture compact_capture(verifier_kernel, n_heads, d_k, d_v, rows);
        ASSERT_TRUE(verifier_kernel.chunk_forward(
            q.data(),
            k.data(),
            v.data(),
            alpha.data(),
            beta.data(),
            a_log.data(),
            dt_bias.data(),
            verifier_output.data(),
            verifier_state.data(),
            rows,
            n_heads,
            d_k,
            d_v,
            /*chunk_size=*/64,
            /*use_qk_l2norm=*/true))
            << "rows=" << rows;
        expectGroupedRecurrenceCounter(rows, n_heads, d_k, d_v);

        for (int t = 0; t < rows; ++t)
        {
            ASSERT_TRUE(serial_kernel.recurrent_step(
                q.data() + static_cast<size_t>(t) * qk_stride,
                k.data() + static_cast<size_t>(t) * qk_stride,
                v.data() + static_cast<size_t>(t) * v_stride,
                alpha.data() + static_cast<size_t>(t) * n_heads,
                beta.data() + static_cast<size_t>(t) * n_heads,
                a_log.data(),
                dt_bias.data(),
                serial_output.data() + static_cast<size_t>(t) * v_stride,
                serial_state.data(),
                n_heads,
                d_k,
                d_v,
                /*use_qk_l2norm=*/true))
                << "rows=" << rows << " row=" << t;

            ASSERT_TRUE(verifier_kernel.restoreVerifierStateCaptureRow(
                capture.data() + static_cast<size_t>(t) * state_floats, t, nullptr));
            expectByteExactFP32(
                capture.data() + static_cast<size_t>(t) * state_floats,
                serial_state.data(),
                state_floats,
                "CPU grouped GDN state rows=" + std::to_string(rows) +
                    " row=" + std::to_string(t));
        }

        expectByteExactFP32(
            verifier_output.data(),
            serial_output.data(),
            serial_output.size(),
            "CPU grouped GDN output rows=" + std::to_string(rows));
        expectByteExactFP32(
            verifier_state.data(),
            initial_state.data(),
            initial_state.size(),
            "CPU grouped GDN live-state preservation rows=" + std::to_string(rows));

        /*
         * Exercise the production host transaction shape.  A single active
         * request is still represented by the grouped row-vector API, so the
         * recurrence kernel must publish its accepted snapshot without relying
         * on a multi-request forward having initialized a request-state bank.
         */
        const int restore_row = rows - 1;
        ASSERT_TRUE(verifier_kernel.restoreVerifierStateCaptureRows(
            verifier_state.data(),
            &restore_row,
            /*request_count=*/1,
            /*stream=*/nullptr))
            << "rows=" << rows;
        expectByteExactFP32(
            verifier_state.data(),
            serial_state.data(),
            serial_state.size(),
            "CPU grouped GDN published state rows=" + std::to_string(rows));
    }
}

/**
 * @brief Proves CPU long prefill is byte-identical to ordered serial decode.
 *
 * The compact geometry makes it cheap to sweep capture boundaries through a
 * live 512-row bucket, while the Qwen 3.6 geometry exercises the production
 * 32-head, 128-wide recurrence. Both query-normalization modes are covered.
 * This regression specifically forbids approximate prefill-only gate math:
 * preprocessing may be parallelized, but every row must execute the same
 * decay, sigmoid, state update, and projection arithmetic as `recurrent_step`.
 */
TEST(Test__GDNKernels, CPUGatedDeltaNetLongPrefillMTotalityMatchesSerialDecodeByteExact)
{
    llaminar::v2::ThreadCountGuard worker_count(4);

    auto verify_geometry = [](
                               int n_heads,
                               int d_k,
                               int d_v,
                               std::initializer_list<int> row_counts)
    {
        const int qk_stride = n_heads * d_k;
        const int v_stride = n_heads * d_v;
        const int state_floats = CPUGDNStateLayout(n_heads,d_k,d_v).floats();

        for (const int rows : row_counts)
        {
            std::vector<float> q(static_cast<size_t>(rows) * qk_stride);
            std::vector<float> k(q.size());
            std::vector<float> v(static_cast<size_t>(rows) * v_stride);
            std::vector<float> alpha(static_cast<size_t>(rows) * n_heads);
            std::vector<float> beta(alpha.size());
            std::vector<float> a_log(static_cast<size_t>(n_heads));
            std::vector<float> dt_bias(static_cast<size_t>(n_heads));
            std::vector<float> initial_state(
                static_cast<size_t>(state_floats));

            for (size_t i = 0; i < q.size(); ++i)
            {
                q[i] = 0.0021f * static_cast<float>(
                    static_cast<int>(i % 29) - 14);
                k[i] = -0.0017f * static_cast<float>(
                    static_cast<int>(i % 31) - 15);
            }
            for (size_t i = 0; i < v.size(); ++i)
            {
                v[i] = 0.0029f * static_cast<float>(
                    static_cast<int>(i % 23) - 11);
            }
            for (size_t i = 0; i < alpha.size(); ++i)
            {
                alpha[i] = -0.17f + 0.0031f * static_cast<float>(i % 37);
                beta[i] = 0.11f - 0.0023f * static_cast<float>(i % 41);
            }
            for (int h = 0; h < n_heads; ++h)
            {
                a_log[static_cast<size_t>(h)] =
                    -0.35f - 0.002f * static_cast<float>(h);
                dt_bias[static_cast<size_t>(h)] =
                    0.01f * static_cast<float>((h % 7) - 3);
            }
            for (int i = 0; i < state_floats; ++i)
            {
                initial_state[static_cast<size_t>(i)] =
                    0.0001f * static_cast<float>((i % 43) - 21);
            }

            for (const bool use_qk_l2norm : {false, true})
            {
                CPUGatedDeltaNet prefill_kernel;
                CPUGatedDeltaNet serial_kernel;
                clearCPUGDNTestHistory(initial_state,n_heads,d_k,d_v);
                std::vector<float> prefill_state = initial_state;
                clearCPUGDNTestHistory(initial_state,n_heads,d_k,d_v);
                std::vector<float> serial_state = initial_state;
                std::vector<float> prefill_output(
                    static_cast<size_t>(rows) * v_stride, 0.0f);
                std::vector<float> serial_output(prefill_output.size(), 0.0f);

                ASSERT_TRUE(prefill_kernel.chunk_forward(
                    q.data(), k.data(), v.data(),
                    alpha.data(), beta.data(), a_log.data(), dt_bias.data(),
                    prefill_output.data(), prefill_state.data(),
                    rows, n_heads, d_k, d_v,
                    /*chunk_size=*/64, use_qk_l2norm));

                for (int row = 0; row < rows; ++row)
                {
                    ASSERT_TRUE(serial_kernel.recurrent_step(
                        q.data() + static_cast<size_t>(row) * qk_stride,
                        k.data() + static_cast<size_t>(row) * qk_stride,
                        v.data() + static_cast<size_t>(row) * v_stride,
                        alpha.data() + static_cast<size_t>(row) * n_heads,
                        beta.data() + static_cast<size_t>(row) * n_heads,
                        a_log.data(),
                        dt_bias.data(),
                        serial_output.data() +
                            static_cast<size_t>(row) * v_stride,
                        serial_state.data(),
                        n_heads, d_k, d_v, use_qk_l2norm));
                }

                const std::string context =
                    "CPU GDN heads=" + std::to_string(n_heads) +
                    " d_k=" + std::to_string(d_k) +
                    " d_v=" + std::to_string(d_v) +
                    " M=" + std::to_string(rows) +
                    " l2=" + (use_qk_l2norm ? "true" : "false");
                expectByteExactFP32(
                    prefill_output.data(),
                    serial_output.data(),
                    serial_output.size(),
                    context + " output");
                expectByteExactFP32(
                    prefill_state.data(),
                    serial_state.data(),
                    serial_state.size(),
                    context + " terminal state");
            }
        }
    };

    verify_geometry(
        /*n_heads=*/8,
        /*d_k=*/64,
        /*d_v=*/64,
        {1, 2, 4, 8, 9, 16, 31, 32, 63, 64, 127, 128, 425, 512});
    verify_geometry(
        /*n_heads=*/32,
        /*d_k=*/128,
        /*d_v=*/128,
        {1, 2, 4, 8, 9, 16});
}

/**
 * @brief Subnormal-head worksharing preserves serial outputs and every snapshot.
 *
 * Real Qwen weights can produce a tiny, nonzero decay factor. Keep gradual
 * underflow enabled and mix such heads with ordinary heads, including a head
 * that enters underflow only halfway through the request. Sweep SIMD tails,
 * short verifier and longer prefill lengths, and under/over-filled worker
 * teams. Independent serial decode is the byte oracle; snapshot padding is a
 * canary for disjoint column ownership, not part of the recurrent state. The
 * merged-QKV verifier must also preserve its initial state until acceptance.
 */
TEST(Test__GDNKernels, CPUGatedDeltaNetSubnormalHeadsRemainSerialRowByteExact)
{
    ScopedPerfStatsEnv perfstats;
    constexpr int heads = 3;
    constexpr int dk = 16;
    constexpr float guard = -54321.0f;
    for (int dv : {64, 65, 128})
    for (int rows : {1, 15, 33})
    for (bool normalize : {false, true})
    {
        const int qk_stride = heads * dk;
        const int v_stride = heads * dv;
        const int state_size = CPUGDNStateLayout(heads,dk,dv).floats();
        const int snapshot_stride = state_size + 19;
        std::vector<float> q(rows * qk_stride), k(q.size()), v(rows * v_stride);
        std::vector<float> alpha(rows * heads), beta(alpha.size(), 0.17f);
        const std::array<float, heads> a_log{-133.0f, -133.0f, -0.35f};
        const std::array<float, heads> dt_bias{};
        std::vector<float> initial(state_size);
        for (size_t i = 0; i < q.size(); ++i)
        {
            q[i] = 0.0021f * (static_cast<int>(i % 29) - 14);
            k[i] = -0.0017f * (static_cast<int>(i % 31) - 15);
        }
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = 0.0029f * (static_cast<int>(i % 23) - 11);
        const int merged_stride = 2 * qk_stride + v_stride + 7;
        std::vector<float> merged(static_cast<size_t>(rows) * merged_stride, guard);
        for (int row = 0; row < rows; ++row)
        {
            float *destination = merged.data() + row * merged_stride;
            std::copy_n(q.data() + row * qk_stride, qk_stride, destination);
            std::copy_n(k.data() + row * qk_stride, qk_stride, destination + qk_stride);
            std::copy_n(v.data() + row * v_stride, v_stride, destination + 2 * qk_stride);
        }
        for (int row = 0; row < rows; ++row)
        {
            alpha[row * heads] = 0.0f;
            alpha[row * heads + 1] = row < rows / 2 ? -6.0f : 0.0f;
            alpha[row * heads + 2] = -0.17f;
        }
        for (int i = 0; i < state_size; ++i)
            initial[i] = i % 17 == 0 ? std::numeric_limits<float>::denorm_min() * 16
                                    : 0.0001f * ((i % 43) - 21);
        ASSERT_EQ(std::fpclassify(std::exp(a_log[0] * std::log1p(std::exp(0.0f)))), FP_SUBNORMAL);

        clearCPUGDNTestHistory(initial,heads,dk,dv);
        std::vector<float> serial_state = initial;
        std::vector<float> serial_output(v.size());
        std::vector<float> serial_snapshots(rows * snapshot_stride, guard);
        {
            llaminar::v2::ThreadCountGuard one_worker(1);
            CPUGatedDeltaNet oracle;
            for (int row = 0; row < rows; ++row)
            {
                ASSERT_TRUE(oracle.recurrent_step(
                    q.data() + row * qk_stride, k.data() + row * qk_stride,
                    v.data() + row * v_stride, alpha.data() + row * heads,
                    beta.data() + row * heads, a_log.data(), dt_bias.data(),
                    serial_output.data() + row * v_stride, serial_state.data(),
                    heads, dk, dv, normalize));
                std::copy(serial_state.begin(), serial_state.end(),
                    serial_snapshots.begin() + row * snapshot_stride);
            }
        }

        for (int workers : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 28, 31})
        {
            SCOPED_TRACE("dv=" + std::to_string(dv) + " M=" + std::to_string(rows) +
                " workers=" + std::to_string(workers) + " normalize=" + std::to_string(normalize));
            llaminar::v2::ThreadCountGuard team(workers);
            CPUGatedDeltaNet kernel;
            clearCPUGDNTestHistory(initial,heads,dk,dv);
            std::vector<float> state = initial;
            std::vector<float> output(v.size(), guard);
            ASSERT_TRUE(kernel.chunk_forward(
                q.data(), k.data(), v.data(), alpha.data(), beta.data(),
                a_log.data(), dt_bias.data(), output.data(), state.data(),
                rows, heads, dk, dv, 64, normalize));
            expectByteExactFP32(output.data(), serial_output.data(), output.size(), "subnormal output");
            expectByteExactFP32(state.data(), serial_state.data(), state.size(), "subnormal state");

            clearCPUGDNTestHistory(initial,heads,dk,dv);
            state = initial;
            std::fill(output.begin(), output.end(), guard);
            std::vector<float> snapshots(rows * snapshot_stride, guard);
            ASSERT_TRUE(kernel.chunkForwardWithStateSnapshots(
                q.data(), k.data(), v.data(), alpha.data(), beta.data(),
                a_log.data(), dt_bias.data(), output.data(), state.data(),
                rows, heads, dk, dv, 64, normalize, snapshots.data(), snapshot_stride, rows));
            expectByteExactFP32(output.data(), serial_output.data(), output.size(), "subnormal snapshot output");
            expectByteExactFP32(state.data(), serial_state.data(), state.size(), "subnormal published state");
            expectByteExactFP32(snapshots.data(), serial_snapshots.data(), snapshots.size(),
                "subnormal snapshots and padding");

            // The production MTP input stays immutable while the accepted
            // snapshot is still undecided. Poison every destination again so
            // successful ordinary recurrence cannot mask an unwritten lane.
            clearCPUGDNTestHistory(initial,heads,dk,dv);
            state = initial;
            std::fill(output.begin(), output.end(), guard);
            std::fill(snapshots.begin(), snapshots.end(), guard);
            ASSERT_TRUE(kernel.chunkForwardMergedQKVWithStateSnapshots(
                merged.data(), merged_stride, alpha.data(), beta.data(),
                a_log.data(), dt_bias.data(), output.data(), state.data(),
                rows, heads, heads, dk, dv, 0, 64, normalize,
                snapshots.data(), snapshot_stride, rows));
            expectByteExactFP32(output.data(), serial_output.data(), output.size(),
                "subnormal merged verifier output");
            expectByteExactFP32(state.data(), initial.data(), state.size(),
                "subnormal verifier preserves initial state");
            expectByteExactFP32(snapshots.data(), serial_snapshots.data(), snapshots.size(),
                "subnormal merged verifier snapshots and padding");
        }
    }
    ASSERT_FALSE(PerfStatsCollector::snapshot({"kernel.cpu_gdn_epoch_readout_rows"}).empty());
}

/**
 * @brief Proves direct merged-QKV recurrence is serial-row byte equivalent.
 *
 * The ordinary CPU graph path consumes fused projection rows without
 * materializing separate Q, K, and V matrices. This regression independently
 * expands those rows into the exact local-head view and advances a serial
 * `recurrent_step()` oracle. Identity, GQA expansion, and TP head-selection
 * geometries cover every modular mapping regime; non-compact source strides
 * prove that row padding cannot leak into recurrence arithmetic.
 */
TEST(Test__GDNKernels, CPUMergedQKVOrdinaryPathMatchesSerialDecodeByteExact)
{
    llaminar::v2::ThreadCountGuard worker_count(4);

    struct Geometry
    {
        int n_k_heads;
        int n_heads;
        int d_k;
        int d_v;
        int global_v_head_offset;
        int row_padding;
        const char *name;
    };

    const std::array<Geometry, 3> geometries{{
        {.n_k_heads = 4,
         .n_heads = 4,
         .d_k = 16,
         .d_v = 32,
         .global_v_head_offset = 0,
         .row_padding = 0,
         .name = "identity"},
        {.n_k_heads = 2,
         .n_heads = 4,
         .d_k = 16,
         .d_v = 32,
         .global_v_head_offset = 1,
         .row_padding = 3,
         .name = "gqa_expansion"},
        {.n_k_heads = 8,
         .n_heads = 4,
         .d_k = 16,
         .d_v = 32,
         .global_v_head_offset = 5,
         .row_padding = 7,
         .name = "tp_selection"},
    }};

    for (const Geometry &geometry : geometries)
    {
        const int q_src_dim = geometry.n_k_heads * geometry.d_k;
        const int k_src_dim = geometry.n_k_heads * geometry.d_k;
        const int v_stride = geometry.n_heads * geometry.d_v;
        const int compact_stride = q_src_dim + k_src_dim + v_stride;
        const int qkv_stride = compact_stride + geometry.row_padding;
        const int local_qk_stride = geometry.n_heads * geometry.d_k;
        const int state_floats =
            CPUGDNStateLayout(geometry.n_heads,geometry.d_k,geometry.d_v).floats();

        for (const int rows : {1, 2, 9, 64})
        {
            std::vector<float> merged(
                static_cast<size_t>(rows) * qkv_stride,
                9876.0f);
            std::vector<float> expanded_q(
                static_cast<size_t>(rows) * local_qk_stride);
            std::vector<float> expanded_k(expanded_q.size());
            std::vector<float> expanded_v(
                static_cast<size_t>(rows) * v_stride);
            std::vector<float> alpha(
                static_cast<size_t>(rows) * geometry.n_heads);
            std::vector<float> beta(alpha.size());
            std::vector<float> a_log(
                static_cast<size_t>(geometry.n_heads));
            std::vector<float> dt_bias(
                static_cast<size_t>(geometry.n_heads));
            std::vector<float> initial_state(
                static_cast<size_t>(state_floats));

            for (int row = 0; row < rows; ++row)
            {
                float *const merged_row =
                    merged.data() + static_cast<size_t>(row) * qkv_stride;
                for (int column = 0; column < compact_stride; ++column)
                {
                    const int ordinal = row * compact_stride + column;
                    merged_row[column] =
                        0.0023f * static_cast<float>((ordinal % 53) - 26);
                }

                for (int head = 0; head < geometry.n_heads; ++head)
                {
                    const int qk_head =
                        (head + geometry.global_v_head_offset) %
                        geometry.n_k_heads;
                    std::copy_n(
                        merged_row + qk_head * geometry.d_k,
                        geometry.d_k,
                        expanded_q.data() +
                            static_cast<size_t>(row) * local_qk_stride +
                            head * geometry.d_k);
                    std::copy_n(
                        merged_row + q_src_dim + qk_head * geometry.d_k,
                        geometry.d_k,
                        expanded_k.data() +
                            static_cast<size_t>(row) * local_qk_stride +
                            head * geometry.d_k);
                    std::copy_n(
                        merged_row + q_src_dim + k_src_dim +
                            head * geometry.d_v,
                        geometry.d_v,
                        expanded_v.data() +
                            static_cast<size_t>(row) * v_stride +
                            head * geometry.d_v);
                }
            }
            for (size_t i = 0; i < alpha.size(); ++i)
            {
                alpha[i] = -0.19f + 0.0037f * static_cast<float>(i % 31);
                beta[i] = 0.13f - 0.0029f * static_cast<float>(i % 37);
            }
            for (int head = 0; head < geometry.n_heads; ++head)
            {
                a_log[static_cast<size_t>(head)] =
                    -0.41f - 0.011f * static_cast<float>(head);
                dt_bias[static_cast<size_t>(head)] =
                    0.017f * static_cast<float>(head - 2);
            }
            for (int i = 0; i < state_floats; ++i)
            {
                initial_state[static_cast<size_t>(i)] =
                    0.00017f * static_cast<float>((i % 47) - 23);
            }

            for (const bool use_qk_l2norm : {false, true})
            {
                CPUGatedDeltaNet merged_kernel;
                CPUGatedDeltaNet serial_kernel;
                clearCPUGDNTestHistory(initial_state,geometry.n_heads,geometry.d_k,geometry.d_v);
                std::vector<float> merged_state = initial_state;
                clearCPUGDNTestHistory(initial_state,geometry.n_heads,geometry.d_k,geometry.d_v);
                std::vector<float> serial_state = initial_state;
                std::vector<float> merged_output(
                    static_cast<size_t>(rows) * v_stride,
                    0.0f);
                std::vector<float> serial_output(merged_output.size(), 0.0f);

                ASSERT_TRUE(merged_kernel.chunkForwardMergedQKV(
                    merged.data(), qkv_stride,
                    alpha.data(), beta.data(), a_log.data(), dt_bias.data(),
                    merged_output.data(), merged_state.data(),
                    rows, geometry.n_k_heads, geometry.n_heads,
                    geometry.d_k, geometry.d_v,
                    geometry.global_v_head_offset,
                    /*chunk_size=*/64,
                    use_qk_l2norm));

                for (int row = 0; row < rows; ++row)
                {
                    ASSERT_TRUE(serial_kernel.recurrent_step(
                        expanded_q.data() +
                            static_cast<size_t>(row) * local_qk_stride,
                        expanded_k.data() +
                            static_cast<size_t>(row) * local_qk_stride,
                        expanded_v.data() +
                            static_cast<size_t>(row) * v_stride,
                        alpha.data() +
                            static_cast<size_t>(row) * geometry.n_heads,
                        beta.data() +
                            static_cast<size_t>(row) * geometry.n_heads,
                        a_log.data(), dt_bias.data(),
                        serial_output.data() +
                            static_cast<size_t>(row) * v_stride,
                        serial_state.data(),
                        geometry.n_heads, geometry.d_k, geometry.d_v,
                        use_qk_l2norm));
                }

                const std::string context =
                    std::string("CPU direct merged QKV ") + geometry.name +
                    " M=" + std::to_string(rows) +
                    " l2=" + (use_qk_l2norm ? "true" : "false");
                expectByteExactFP32(
                    merged_output.data(),
                    serial_output.data(),
                    serial_output.size(),
                    context + " output");
                expectByteExactFP32(
                    merged_state.data(),
                    serial_state.data(),
                    serial_state.size(),
                    context + " terminal state");
            }
        }
    }
}

/**
 * @brief Proves CPU GDN prefill is total and byte-stable across thread counts.
 *
 * A recurrence head is the smallest economical work item: token order cannot
 * be parallelized, while splitting value columns duplicates Q/K traffic. The
 * production scheduler therefore uses every configured worker up to the local
 * head count and saturates beyond it. This regression exercises counts below,
 * equal to, and above that boundary, including non-powers of two, and requires
 * exactly the same output and terminal state as one-worker execution.
 */
TEST(Test__GDNKernels, CPUGatedDeltaNetPrefillIsByteExactAcrossPositiveThreadCounts)
{
    static constexpr int rows = 9;
    static constexpr int n_heads = 4;
    static constexpr int d_k = 32;
    static constexpr int d_v = 128;
    static constexpr int qk_stride = n_heads * d_k;
    static constexpr int v_stride = n_heads * d_v;
    static constexpr int state_floats = CPUGDNStateLayout(n_heads,d_k,d_v).floats();

    std::vector<float> q(static_cast<size_t>(rows) * qk_stride);
    std::vector<float> k(q.size());
    std::vector<float> v(static_cast<size_t>(rows) * v_stride);
    std::vector<float> alpha(static_cast<size_t>(rows) * n_heads);
    std::vector<float> beta(alpha.size());
    std::vector<float> a_log(static_cast<size_t>(n_heads));
    std::vector<float> dt_bias(static_cast<size_t>(n_heads));
    std::vector<float> initial_state(static_cast<size_t>(state_floats));

    for (size_t i = 0; i < q.size(); ++i)
    {
        q[i] = 0.0019f * static_cast<float>(static_cast<int>(i % 31) - 15);
        k[i] = -0.0023f * static_cast<float>(static_cast<int>(i % 37) - 18);
    }
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = 0.0027f * static_cast<float>(static_cast<int>(i % 29) - 14);
    for (size_t i = 0; i < alpha.size(); ++i)
    {
        alpha[i] = -0.13f + 0.0021f * static_cast<float>(i % 41);
        beta[i] = 0.09f - 0.0017f * static_cast<float>(i % 43);
    }
    for (int head = 0; head < n_heads; ++head)
    {
        a_log[static_cast<size_t>(head)] = -0.31f - 0.007f * head;
        dt_bias[static_cast<size_t>(head)] = 0.012f * (head - 2);
    }
    for (int i = 0; i < state_floats; ++i)
    {
        initial_state[static_cast<size_t>(i)] =
            0.00013f * static_cast<float>((i % 47) - 23);
    }

    for (const bool use_qk_l2norm : {false, true})
    {
        clearCPUGDNTestHistory(initial_state,n_heads,d_k,d_v);
        std::vector<float> reference_state = initial_state;
        std::vector<float> reference_output(
            static_cast<size_t>(rows) * v_stride,
            0.0f);
        {
            llaminar::v2::ThreadCountGuard one_worker(1);
            CPUGatedDeltaNet reference_kernel;
            ASSERT_TRUE(reference_kernel.chunk_forward(
                q.data(), k.data(), v.data(),
                alpha.data(), beta.data(), a_log.data(), dt_bias.data(),
                reference_output.data(), reference_state.data(),
                rows, n_heads, d_k, d_v,
                /*chunk_size=*/64, use_qk_l2norm));
        }

        for (const int thread_count : {2, 3, 4, 5, 7, 8, 16, 31})
        {
            clearCPUGDNTestHistory(initial_state,n_heads,d_k,d_v);
            std::vector<float> candidate_state = initial_state;
            std::vector<float> candidate_output(reference_output.size(), 0.0f);
            {
                llaminar::v2::ThreadCountGuard workers(thread_count);
                CPUGatedDeltaNet candidate_kernel;
                ASSERT_TRUE(candidate_kernel.chunk_forward(
                    q.data(), k.data(), v.data(),
                    alpha.data(), beta.data(), a_log.data(), dt_bias.data(),
                    candidate_output.data(), candidate_state.data(),
                    rows, n_heads, d_k, d_v,
                    /*chunk_size=*/64, use_qk_l2norm));
            }

            const std::string context =
                "CPU GDN threads=" + std::to_string(thread_count) +
                " l2=" + (use_qk_l2norm ? "true" : "false");
            expectByteExactFP32(
                candidate_output.data(),
                reference_output.data(),
                reference_output.size(),
                context + " output");
            expectByteExactFP32(
                candidate_state.data(),
                reference_state.data(),
                reference_state.size(),
                context + " terminal state");
        }
    }
}

TEST(Test__GDNKernels, CPURecurrenceStageMergedQKVVerifierCaptureMatchesSerialDecode)
{
    ensureCPUBackendForWorkspace();
    static constexpr int seq_len = 2;
    static constexpr int n_k_heads = 2;
    static constexpr int n_heads = 4;
    static constexpr int d_k = 8;
    static constexpr int d_v = 8;
    static constexpr int q_src_dim = n_k_heads * d_k;
    static constexpr int k_src_dim = n_k_heads * d_k;
    static constexpr int v_dim = n_heads * d_v;
    static constexpr int qkv_stride = q_src_dim + k_src_dim + v_dim;
    static constexpr int state_floats = CPUGDNStateLayout(n_heads,d_k,d_v).floats();
    static constexpr int output_stride = n_heads * d_v;

    /*
     * Qwen GDN graph stages pass Q, K, and V as the same merged QKV tensor.
     * The verifier path runs a two-row chunk and restores a captured row,
     * while true decode runs the same stage one row at a time.  This test keeps
     * n_k_heads != n_heads so the CPU deinterleave path exercises modular
     * Q/K tiling instead of the simple zero-copy identity case.
     */
    std::vector<float> merged(static_cast<size_t>(seq_len) * qkv_stride);
    std::vector<float> alpha(static_cast<size_t>(seq_len) * n_heads);
    std::vector<float> beta(static_cast<size_t>(seq_len) * n_heads);
    std::vector<float> a_log(n_heads);
    std::vector<float> dt_bias(n_heads);
    std::vector<float> initial_state(state_floats);

    for (size_t i = 0; i < merged.size(); ++i)
        merged[i] = 0.004f * static_cast<float>((i % 37) - 18);
    for (size_t i = 0; i < alpha.size(); ++i)
    {
        alpha[i] = -0.18f + 0.011f * static_cast<float>(i % 19);
        beta[i] = 0.09f - 0.007f * static_cast<float>(i % 23);
    }
    for (int h = 0; h < n_heads; ++h)
    {
        a_log[static_cast<size_t>(h)] = -0.45f - 0.015f * static_cast<float>(h);
        dt_bias[static_cast<size_t>(h)] = 0.025f * static_cast<float>((h % 5) - 2);
    }
    for (int i = 0; i < state_floats; ++i)
        initial_state[static_cast<size_t>(i)] =
            0.0003f * static_cast<float>((i % 31) - 15);

    auto merged_all = makeFP32(
        {static_cast<size_t>(seq_len), static_cast<size_t>(qkv_stride)},
        merged.data());
    auto alpha_all = makeFP32(
        {static_cast<size_t>(seq_len), static_cast<size_t>(n_heads)},
        alpha.data());
    auto beta_all = makeFP32(
        {static_cast<size_t>(seq_len), static_cast<size_t>(n_heads)},
        beta.data());
    auto a_log_t = makeFP32({static_cast<size_t>(n_heads)}, a_log.data());
    auto dt_bias_t = makeFP32({static_cast<size_t>(n_heads)}, dt_bias.data());
    auto verifier_output = makeFP32(
        {static_cast<size_t>(seq_len), static_cast<size_t>(output_stride)});

    clearCPUGDNTestHistory(initial_state,n_heads,d_k,d_v);
    std::vector<float> verifier_state = initial_state;
    auto ctx = makeCPUContext();

    CPUGatedDeltaNet verifier_kernel;
    GDNRecurrenceStage::Params verifier_p;
    verifier_p.device_id = DeviceId::cpu();
    verifier_p.kernel = &verifier_kernel;
    verifier_p.Q = merged_all.get();
    verifier_p.K = merged_all.get();
    verifier_p.V = merged_all.get();
    verifier_p.alpha = alpha_all.get();
    verifier_p.beta = beta_all.get();
    verifier_p.A_log = a_log_t.get();
    verifier_p.dt_bias = dt_bias_t.get();
    verifier_p.output = verifier_output.get();
    verifier_p.recurrence_state = verifier_state.data();
    verifier_p.seq_len = seq_len;
    verifier_p.n_heads = n_heads;
    verifier_p.n_k_heads = n_k_heads;
    verifier_p.d_k = d_k;
    verifier_p.d_v = d_v;
    verifier_p.use_qk_l2norm = true;
    verifier_p.verifier_state_capture_rows = seq_len;
    verifier_p.speculative_state_slot_rows = seq_len;

    GDNRecurrenceStage verifier_stage(verifier_p);
    const WorkspaceRequirements verifier_reqs =
        verifier_stage.getWorkspaceRequirements(seq_len);
    DeviceWorkspaceManager verifier_workspace(
        DeviceId::cpu(),
        verifier_reqs.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(verifier_workspace.allocate(verifier_reqs));
    verifier_stage.bindWorkspace(&verifier_workspace);
    ASSERT_TRUE(verifier_stage.execute(ctx.get()));
    EXPECT_EQ(verifier_state, initial_state)
        << "Verifier chunk capture must not mutate live recurrence state";
    ASSERT_TRUE(verifier_stage.restoreVerifierStateCaptureRow(1, nullptr));

    clearCPUGDNTestHistory(initial_state,n_heads,d_k,d_v);
    std::vector<float> serial_state = initial_state;
    std::vector<float> serial_output(static_cast<size_t>(seq_len) * output_stride);
    CPUGatedDeltaNet serial_kernel;
    for (int row = 0; row < seq_len; ++row)
    {
        auto merged_row = makeFP32(
            {1, static_cast<size_t>(qkv_stride)},
            merged.data() + static_cast<size_t>(row) * qkv_stride);
        auto alpha_row = makeFP32(
            {1, static_cast<size_t>(n_heads)},
            alpha.data() + static_cast<size_t>(row) * n_heads);
        auto beta_row = makeFP32(
            {1, static_cast<size_t>(n_heads)},
            beta.data() + static_cast<size_t>(row) * n_heads);
        auto output_row = makeFP32({1, static_cast<size_t>(output_stride)});

        GDNRecurrenceStage::Params serial_p = verifier_p;
        serial_p.kernel = &serial_kernel;
        serial_p.Q = merged_row.get();
        serial_p.K = merged_row.get();
        serial_p.V = merged_row.get();
        serial_p.alpha = alpha_row.get();
        serial_p.beta = beta_row.get();
        serial_p.output = output_row.get();
        serial_p.recurrence_state = serial_state.data();
        serial_p.seq_len = 1;
        serial_p.verifier_state_capture_rows = 0;
        serial_p.speculative_state_slot_rows = 0;

        GDNRecurrenceStage serial_stage(serial_p);
        ASSERT_TRUE(serial_stage.execute(ctx.get())) << "row=" << row;
        std::copy_n(output_row->data(),
                    output_stride,
                    serial_output.data() + static_cast<size_t>(row) * output_stride);
    }

    expectByteExactFP32(
        verifier_state.data(),
        serial_state.data(),
        serial_state.size(),
        "CPU merged-QKV restored verifier state");
    const float *verifier_out = verifier_output->data();
    expectByteExactFP32(
        verifier_out,
        serial_output.data(),
        serial_output.size(),
        "CPU merged-QKV verifier output");
}

/**
 * @brief Live recurrence state may never alias immutable verifier snapshots.
 *
 * Direct snapshot materialization relies on the previous row remaining intact
 * while the next row is produced. Rejecting overlap at the kernel boundary
 * makes accidental live-state mutation and snapshot self-overwrite impossible.
 */
TEST(Test__GDNKernels, CPUMergedQKVVerifierRejectsOverlappingStateAndSnapshots)
{
    static constexpr int seq_len = 2;
    static constexpr int n_heads = 2;
    static constexpr int d_k = 8;
    static constexpr int d_v = 8;
    static constexpr int qkv_stride =
        2 * n_heads * d_k + n_heads * d_v;
    static constexpr int state_floats = CPUGDNStateLayout(n_heads,d_k,d_v).floats();

    std::vector<float> merged_qkv(
        static_cast<size_t>(seq_len) * qkv_stride,
        0.01f);
    std::vector<float> alpha(
        static_cast<size_t>(seq_len) * n_heads,
        -0.2f);
    std::vector<float> beta(
        static_cast<size_t>(seq_len) * n_heads,
        0.1f);
    std::vector<float> a_log(n_heads, -0.4f);
    std::vector<float> dt_bias(n_heads, 0.0f);
    std::vector<float> output(
        static_cast<size_t>(seq_len) * n_heads * d_v,
        0.0f);
    std::vector<float> state_and_snapshot_capacity(
        static_cast<size_t>(seq_len) * state_floats,
        0.005f);
    const std::vector<float> original = state_and_snapshot_capacity;

    CPUGatedDeltaNet kernel;
    EXPECT_FALSE(kernel.chunkForwardMergedQKVWithStateSnapshots(
        merged_qkv.data(),
        qkv_stride,
        alpha.data(),
        beta.data(),
        a_log.data(),
        dt_bias.data(),
        output.data(),
        state_and_snapshot_capacity.data(),
        seq_len,
        n_heads,
        n_heads,
        d_k,
        d_v,
        /*global_v_head_offset=*/0,
        /*chunk_size=*/64,
        /*use_qk_l2norm=*/true,
        state_and_snapshot_capacity.data(),
        state_floats,
        seq_len));
    EXPECT_EQ(state_and_snapshot_capacity, original);
}

TEST(Test__GDNKernels, Recurrence_GPUDeinterleaveRequiresBoundWorkspaceBeforeKernelDispatch)
{
#ifdef HAVE_ROCM
    static constexpr int seq_len = 2;
    static constexpr int n_heads = 4;
    static constexpr int n_k_heads = 2;
    static constexpr int d_k = 8;
    static constexpr int d_v = 8;

    const int qkv_cols = n_k_heads * d_k * 2 + n_heads * d_v;
    FP32Tensor merged_qkv({seq_len, qkv_cols}, DeviceId::rocm(0));
    FP32Tensor alpha({seq_len, n_heads}, DeviceId::rocm(0));
    FP32Tensor beta({seq_len, n_heads}, DeviceId::rocm(0));
    FP32Tensor a_log({1, n_heads}, DeviceId::rocm(0));
    FP32Tensor dt_bias({1, n_heads}, DeviceId::rocm(0));
    FP32Tensor output({seq_len, n_heads * d_v}, DeviceId::rocm(0));
    std::vector<float> recurrence_state(static_cast<size_t>(n_heads * d_k * d_v), 0.0f);

    MockGatedDeltaNet kernel;
    EXPECT_CALL(kernel, deinterleave_qkv_device(_, _, _, _, _, _, _, _, _, _)).Times(0);
    EXPECT_CALL(kernel, chunk_forward(_, _, _, _, _, _, _, _, _, _, _, _, _, _, _)).Times(0);

    GDNRecurrenceStage::Params p;
    p.device_id = DeviceId::rocm(0);
    p.seq_len = seq_len;
    p.n_heads = n_heads;
    p.n_k_heads = n_k_heads;
    p.d_k = d_k;
    p.d_v = d_v;
    p.global_v_head_offset = 1;
    p.Q = &merged_qkv;
    p.K = &merged_qkv;
    p.V = &merged_qkv;
    p.alpha = &alpha;
    p.beta = &beta;
    p.A_log = &a_log;
    p.dt_bias = &dt_bias;
    p.output = &output;
    p.recurrence_state = recurrence_state.data();
    p.kernel = &kernel;

    GDNRecurrenceStage stage(p);
    llaminar2::testing::MockDeviceContext ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);
    int stream_token = 0;
    stage.setGPUStream(&stream_token);

    EXPECT_FALSE(stage.execute(&ctx))
        << "Graph-stage GPU deinterleave must require the declared workspace buffer "
           "instead of falling through to backend-owned scratch allocation";
#else
    GTEST_SKIP() << "ROCm backend not compiled";
#endif
}

/** @brief Device-free prepared-engine probe with owned descriptor storage. */
template <int Tag>
class CountingProjectionGemm : public ITensorGemm
{
public:
    /** @brief Configure the engine contract and the value written per projection. */
    explicit CountingProjectionGemm(float fill_value,
                                    bool supports_fused = false,
                                    bool fused_success = false,
                                    std::optional<uint8_t> native_codebook = std::nullopt,
                                    std::optional<TensorType> floating_type = std::nullopt)
        : fill_value_(fill_value),
          supports_fused_(supports_fused),
          fused_success_(fused_success),
          native_codebook_(native_codebook),
          floating_type_(floating_type)
    {
    }

    bool supports_device(int) const override { return true; }
    bool supports_fused_projection() const override { return supports_fused_; }
    bool exportNativeQuantisedMatrixDesc(DeviceNativeQuantisedMatrixDesc &out) override
    {
        out = {};
        if (!native_codebook_.has_value())
            return false;

        out.payload = native_payload_.data();
        out.scales = &native_scale_;
        out.n = 1;
        out.k = 32;
        out.blocks_per_row = 1;
        out.codebook_id = native_codebook_.value();
        return out.valid();
    }

    bool exportContiguousFloatingPointWeights(
        ContiguousFloatingPointWeightDescriptor &out) const override
    {
        out = {};
        if (!floating_type_.has_value())
            return false;

        const TensorType type = floating_type_.value();
        const size_t element_bytes = type == TensorType::FP32
                                         ? sizeof(float)
                                         : sizeof(uint16_t);
        out.data = floating_weight_.data();
        out.type = type;
        out.n = 1;
        out.k = 1;
        out.bytes = element_bytes;
        return out.valid();
    }

    bool multiply_tensor(
        const TensorBase *,
        TensorBase *C,
        int m,
        int n,
        int k,
        bool,
        float,
        float,
        const TensorBase *,
        const IMPIContext *,
        int,
        DeviceWorkspaceManager *,
        int) override
    {
        (void)k;
        ++multiply_calls;
        auto *output = dynamic_cast<FP32Tensor *>(C);
        if (!output)
            return false;
        float *values = output->mutable_data();
        for (int i = 0; i < m * n; ++i)
            values[i] = fill_value_;
        return true;
    }

    bool multiply_fused_tensor(
        const TensorBase *,
        const std::vector<TensorProjectionDesc> &projections,
        int m,
        int,
        const IMPIContext * = nullptr,
        DeviceWorkspaceManager * = nullptr) override
    {
        ++fused_calls;
        fused_projection_count += static_cast<int>(projections.size());
        if (!fused_success_)
            return false;

        for (const auto &projection : projections)
        {
            auto *typed_kernel = dynamic_cast<CountingProjectionGemm<Tag> *>(projection.kernel);
            auto *output = dynamic_cast<FP32Tensor *>(projection.output);
            if (!typed_kernel || !output)
                return false;

            float *values = output->mutable_data();
            for (int i = 0; i < m * projection.n; ++i)
                values[i] = typed_kernel->fill_value_;
        }
        return true;
    }

    /** @brief Record verifier submission through the same prepared descriptors. */
    bool multiply_fused_verifier_rows_decode_equivalent(
        const TensorBase *input,
        const std::vector<TensorProjectionDesc> &projections,
        int m, int k, const IMPIContext *mpi,
        DeviceWorkspaceManager *workspace) override
    {
        ++verifier_calls;
        return multiply_fused_tensor(input, projections, m, k, mpi, workspace);
    }

    int multiply_calls = 0;
    int fused_calls = 0;
    int fused_projection_count = 0;
    int verifier_calls = 0;

private:
    std::array<uint8_t, 32> native_payload_{};
    uint16_t native_scale_ = 0;
    std::array<uint8_t, sizeof(float)> floating_weight_{};
    float fill_value_;
    bool supports_fused_ = false;
    bool fused_success_ = false;
    std::optional<uint8_t> native_codebook_;
    std::optional<TensorType> floating_type_;
};

// ============================================================================
// C1: GDNProjectionStage Tests
// ============================================================================

TEST(Test__GDNKernels, Projection_TypeAndBackend)
{
    GDNProjectionStage::Params p;
    GDNProjectionStage stage(p);
    EXPECT_EQ(stage.type(), ComputeStageType::GDN_PROJECTION);
    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::CPU));
#ifdef HAVE_CUDA
    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::GPU_CUDA));
#else
    EXPECT_FALSE(stage.supportsBackend(ComputeBackendType::GPU_CUDA));
#endif
}

TEST(Test__GDNKernels, Projection_NullPointers_Fails)
{
    auto ctx = makeCPUContext();
    GDNProjectionStage::Params p;
    GDNProjectionStage stage(p);
    EXPECT_FALSE(stage.execute(ctx.get()));
}

TEST(Test__GDNKernels, Projection_EstimatedFlops)
{
    GDNProjectionStage::Params p;
    p.m = 10;
    p.k = 512;
    p.n_qkv = 768;
    p.n_z = 256;
    p.n_a = 16;
    p.n_b = 16;
    GDNProjectionStage stage(p);

    // Flops = 2 * M * K * (n_qkv + n_z + n_a + n_b)
    const size_t expected = 2ull * 10 * 512 * (768 + 256 + 16 + 16);
    EXPECT_EQ(stage.estimatedFlops(), expected);
}

TEST(Test__GDNKernels, Projection_DumpInfo)
{
    auto input = makeFP32({4, 64});
    auto w_qkv = makeFP32({64, 96});
    auto out_qkv = makeFP32({4, 96});
    auto w_z = makeFP32({64, 32});
    auto out_z = makeFP32({4, 32});
    auto w_a = makeFP32({64, 4});
    auto out_a = makeFP32({4, 4});
    auto w_b = makeFP32({64, 4});
    auto out_b = makeFP32({4, 4});

    GDNProjectionStage::Params p;
    p.input = input.get();
    p.w_qkv = w_qkv.get();
    p.output_qkv = out_qkv.get();
    p.w_z = w_z.get();
    p.output_z = out_z.get();
    p.w_a = w_a.get();
    p.output_a = out_a.get();
    p.w_b = w_b.get();
    p.output_b = out_b.get();

    GDNProjectionStage stage(p);
    auto info = stage.buildDumpInfoImpl();

    ASSERT_EQ(info.inputs.size(), 1u);
    EXPECT_STREQ(info.inputs.front().name, "input");
    ASSERT_EQ(info.weights.size(), 4u);
    EXPECT_STREQ(info.weights[0].name, "w_qkv");
    EXPECT_STREQ(info.weights[1].name, "w_z");
    EXPECT_STREQ(info.weights[2].name, "w_a");
    EXPECT_STREQ(info.weights[3].name, "w_b");
    EXPECT_EQ(info.outputs.size(), 4u); // 4 outputs
}

TEST(Test__GDNKernels, Projection_BufferContract)
{
    GDNProjectionStage::Params p;
    p.input_buffer_id = BufferId::HIDDEN_STATE;
    p.output_qkv_buffer_id = BufferId::Q_PROJ;
    p.output_z_buffer_id = BufferId::K_PROJ;

    GDNProjectionStage stage(p);
    auto contract = stage.bufferContract();
    // Should have at least the configured IDs
    SUCCEED(); // Contract creation doesn't crash
}

TEST(Test__GDNKernels, Projection_MixedKernelTypesRejectMissingFusedContracts)
{
    auto ctx = makeCPUContext();

    auto input = makeFP32Seq({2, 3});
    auto w_qkv = makeFP32({3, 4});
    auto out_qkv = makeFP32({2, 4});
    auto w_z = makeFP32({3, 2});
    auto out_z = makeFP32({2, 2});
    auto w_a = makeFP32({3, 1});
    auto out_a = makeFP32({2, 1});
    auto w_b = makeFP32({3, 1});
    auto out_b = makeFP32({2, 1});

    CountingProjectionGemm<0> qkv_gemm(1.0f);
    CountingProjectionGemm<0> z_gemm(2.0f);
    CountingProjectionGemm<1> a_gemm(3.0f);
    CountingProjectionGemm<1> b_gemm(4.0f);

    GDNProjectionStage::Params p;
    p.input = input.get();
    p.m = 2;
    p.k = 3;
    p.w_qkv = w_qkv.get();
    p.output_qkv = out_qkv.get();
    p.n_qkv = 4;
    p.w_z = w_z.get();
    p.output_z = out_z.get();
    p.n_z = 2;
    p.w_a = w_a.get();
    p.output_a = out_a.get();
    p.n_a = 1;
    p.w_b = w_b.get();
    p.output_b = out_b.get();
    p.n_b = 1;
    p.gemm_qkv = &qkv_gemm;
    p.gemm_z = &z_gemm;
    p.gemm_a = &a_gemm;
    p.gemm_b = &b_gemm;

    GDNProjectionStage stage(p);
    EXPECT_FALSE(stage.execute(ctx.get()));

    EXPECT_EQ(qkv_gemm.fused_calls, 0);
    EXPECT_EQ(z_gemm.fused_calls, 0);
    EXPECT_EQ(a_gemm.fused_calls, 0);
    EXPECT_EQ(b_gemm.fused_calls, 0);
    EXPECT_EQ(qkv_gemm.multiply_calls, 0);
    EXPECT_EQ(z_gemm.multiply_calls, 0);
    EXPECT_EQ(a_gemm.multiply_calls, 0);
    EXPECT_EQ(b_gemm.multiply_calls, 0);
}

TEST(Test__GDNKernels, Projection_MixedKernelTypesFuseSupportedSubgroups)
{
    auto ctx = makeCPUContext();

    auto input = makeFP32Seq({2, 3});
    auto w_qkv = makeFP32({3, 4});
    auto out_qkv = makeFP32({2, 4});
    auto w_z = makeFP32({3, 2});
    auto out_z = makeFP32({2, 2});
    auto w_a = makeFP32({3, 1});
    auto out_a = makeFP32({2, 1});
    auto w_b = makeFP32({3, 1});
    auto out_b = makeFP32({2, 1});

    CountingProjectionGemm<0> qkv_gemm(1.0f, true, true);
    CountingProjectionGemm<0> z_gemm(2.0f, true, true);
    CountingProjectionGemm<1> a_gemm(3.0f, true, true);
    CountingProjectionGemm<1> b_gemm(4.0f, true, true);

    GDNProjectionStage::Params p;
    p.input = input.get();
    p.m = 2;
    p.k = 3;
    p.w_qkv = w_qkv.get();
    p.output_qkv = out_qkv.get();
    p.n_qkv = 4;
    p.w_z = w_z.get();
    p.output_z = out_z.get();
    p.n_z = 2;
    p.w_a = w_a.get();
    p.output_a = out_a.get();
    p.n_a = 1;
    p.w_b = w_b.get();
    p.output_b = out_b.get();
    p.n_b = 1;
    p.gemm_qkv = &qkv_gemm;
    p.gemm_z = &z_gemm;
    p.gemm_a = &a_gemm;
    p.gemm_b = &b_gemm;

    GDNProjectionStage stage(p);
    EXPECT_TRUE(stage.execute(ctx.get()));

    EXPECT_EQ(qkv_gemm.fused_calls, 1);
    EXPECT_EQ(qkv_gemm.fused_projection_count, 2);
    EXPECT_EQ(z_gemm.fused_calls, 0);
    EXPECT_EQ(qkv_gemm.multiply_calls, 0);
    EXPECT_EQ(z_gemm.multiply_calls, 0);
    EXPECT_EQ(a_gemm.fused_calls, 1);
    EXPECT_EQ(a_gemm.fused_projection_count, 2);
    EXPECT_EQ(b_gemm.fused_calls, 0);
    EXPECT_EQ(a_gemm.multiply_calls, 0);
    EXPECT_EQ(b_gemm.multiply_calls, 0);

    EXPECT_FLOAT_EQ(out_qkv->data()[0], 1.0f);
    EXPECT_FLOAT_EQ(out_z->data()[0], 2.0f);
    EXPECT_FLOAT_EQ(out_a->data()[0], 3.0f);
    EXPECT_FLOAT_EQ(out_b->data()[0], 4.0f);
}

TEST(Test__GDNKernels, Projection_MixedNativeCodebooksShareOnePreparedGroup)
{
    for (bool verifier : {false, true})
    {
        SCOPED_TRACE(verifier ? "verifier" : "ordinary");
        auto ctx = makeCPUContext();

        auto input = makeFP32Seq({2, 3});
        auto w_qkv = makeFP32({3, 4});
        auto out_qkv = makeFP32({2, 4});
        auto w_z = makeFP32({3, 2});
        auto out_z = makeFP32({2, 2});
        auto w_a = makeFP32({3, 1});
        auto out_a = makeFP32({2, 1});
        auto w_b = makeFP32({3, 1});
        auto out_b = makeFP32({2, 1});

        CountingProjectionGemm<0> qkv_gemm(1.0f, true, true, 5);
        CountingProjectionGemm<0> z_gemm(2.0f, true, true, 7);
        CountingProjectionGemm<0> a_gemm(3.0f, true, true, 4);
        CountingProjectionGemm<0> b_gemm(4.0f, true, true, 0);

        GDNProjectionStage::Params p;
        p.input = input.get();
        p.m = 2;
        p.force_decode_equivalent_verifier_prefill = verifier;
        p.k = 3;
        p.w_qkv = w_qkv.get();
        p.output_qkv = out_qkv.get();
        p.n_qkv = 4;
        p.w_z = w_z.get();
        p.output_z = out_z.get();
        p.n_z = 2;
        p.w_a = w_a.get();
        p.output_a = out_a.get();
        p.n_a = 1;
        p.w_b = w_b.get();
        p.output_b = out_b.get();
        p.n_b = 1;
        p.gemm_qkv = &qkv_gemm;
        p.gemm_z = &z_gemm;
        p.gemm_a = &a_gemm;
        p.gemm_b = &b_gemm;

        GDNProjectionStage stage(p);
        EXPECT_TRUE(stage.execute(ctx.get()));

        EXPECT_EQ(qkv_gemm.fused_calls, 1);
        EXPECT_EQ(qkv_gemm.fused_projection_count, 4);
        EXPECT_EQ(z_gemm.fused_calls, 0);
        EXPECT_EQ(z_gemm.fused_projection_count, 0);
        EXPECT_EQ(qkv_gemm.verifier_calls, verifier ? 1 : 0);
        EXPECT_EQ(a_gemm.fused_calls, 0);
        EXPECT_EQ(b_gemm.fused_calls, 0);
        EXPECT_EQ(qkv_gemm.multiply_calls, 0);
        EXPECT_EQ(z_gemm.multiply_calls, 0);
        EXPECT_EQ(a_gemm.multiply_calls, 0);
        EXPECT_EQ(b_gemm.multiply_calls, 0);

        EXPECT_FLOAT_EQ(out_qkv->data()[0], 1.0f);
        EXPECT_FLOAT_EQ(out_z->data()[0], 2.0f);
        EXPECT_FLOAT_EQ(out_a->data()[0], 3.0f);
        EXPECT_FLOAT_EQ(out_b->data()[0], 4.0f);
    }
}

TEST(Test__GDNKernels, Projection_FailedCompatibleGroupIsNeverRetried)
{
    for (bool verifier : {false, true})
    {
        SCOPED_TRACE(verifier ? "verifier" : "ordinary");
        auto ctx = makeCPUContext();

        auto input = makeFP32Seq({2, 3});
        auto w_qkv = makeFP32({3, 4});
        auto out_qkv = makeFP32({2, 4});
        auto w_z = makeFP32({3, 2});
        auto out_z = makeFP32({2, 2});
        auto w_a = makeFP32({3, 1});
        auto out_a = makeFP32({2, 1});
        auto w_b = makeFP32({3, 1});
        auto out_b = makeFP32({2, 1});

        CountingProjectionGemm<0> qkv_gemm(1.0f, true, false, 5);
        CountingProjectionGemm<0> z_gemm(2.0f, true, false, 5);
        CountingProjectionGemm<0> a_gemm(3.0f, true, false, 5);
        CountingProjectionGemm<0> b_gemm(4.0f, true, false, 5);

        GDNProjectionStage::Params p;
        p.input = input.get();
        p.m = 2;
        p.force_decode_equivalent_verifier_prefill = verifier;
        p.k = 3;
        p.w_qkv = w_qkv.get();
        p.output_qkv = out_qkv.get();
        p.n_qkv = 4;
        p.w_z = w_z.get();
        p.output_z = out_z.get();
        p.n_z = 2;
        p.w_a = w_a.get();
        p.output_a = out_a.get();
        p.n_a = 1;
        p.w_b = w_b.get();
        p.output_b = out_b.get();
        p.n_b = 1;
        p.gemm_qkv = &qkv_gemm;
        p.gemm_z = &z_gemm;
        p.gemm_a = &a_gemm;
        p.gemm_b = &b_gemm;

        GDNProjectionStage stage(p);
        EXPECT_FALSE(stage.execute(ctx.get()));

        EXPECT_EQ(qkv_gemm.fused_calls, 1);
        EXPECT_EQ(qkv_gemm.fused_projection_count, 4);
        EXPECT_EQ(z_gemm.fused_calls, 0);
        EXPECT_EQ(z_gemm.fused_projection_count, 0);
        EXPECT_EQ(qkv_gemm.verifier_calls, verifier ? 1 : 0);
        EXPECT_EQ(a_gemm.fused_calls, 0);
        EXPECT_EQ(b_gemm.fused_calls, 0);
        EXPECT_EQ(qkv_gemm.multiply_calls, 0);
        EXPECT_EQ(z_gemm.multiply_calls, 0);
        EXPECT_EQ(a_gemm.multiply_calls, 0);
        EXPECT_EQ(b_gemm.multiply_calls, 0);

    }
}

TEST(Test__GDNKernels, Projection_SplitsOneFloatingKernelClassByPhysicalWeightType)
{
    auto ctx = makeCPUContext();

    auto input = makeFP32Seq({2, 3});
    auto w_qkv = makeFP32({3, 4});
    auto out_qkv = makeFP32({2, 4});
    auto w_z = makeFP32({3, 2});
    auto out_z = makeFP32({2, 2});
    auto w_a = makeFP32({3, 1});
    auto out_a = makeFP32({2, 1});
    auto w_b = makeFP32({3, 1});
    auto out_b = makeFP32({2, 1});

    /*
     * CUDA and ROCm deliberately use one implementation class for all three
     * floating weight types.  This fixture mirrors the real Qwen3.5 layout:
     * BF16 qkv/z weights followed by FP32 alpha/beta weights.  The stage must
     * dispatch two fused groups even though every engine has the same dynamic
     * C++ type.
     */
    CountingProjectionGemm<0> qkv_gemm(
        1.0f, true, true, std::nullopt, TensorType::BF16);
    CountingProjectionGemm<0> z_gemm(
        2.0f, true, true, std::nullopt, TensorType::BF16);
    CountingProjectionGemm<0> a_gemm(
        3.0f, true, true, std::nullopt, TensorType::FP32);
    CountingProjectionGemm<0> b_gemm(
        4.0f, true, true, std::nullopt, TensorType::FP32);

    GDNProjectionStage::Params p;
    p.input = input.get();
    p.m = 2;
    p.k = 3;
    p.w_qkv = w_qkv.get();
    p.output_qkv = out_qkv.get();
    p.n_qkv = 4;
    p.w_z = w_z.get();
    p.output_z = out_z.get();
    p.n_z = 2;
    p.w_a = w_a.get();
    p.output_a = out_a.get();
    p.n_a = 1;
    p.w_b = w_b.get();
    p.output_b = out_b.get();
    p.n_b = 1;
    p.gemm_qkv = &qkv_gemm;
    p.gemm_z = &z_gemm;
    p.gemm_a = &a_gemm;
    p.gemm_b = &b_gemm;

    GDNProjectionStage stage(p);
    ASSERT_TRUE(stage.execute(ctx.get()));

    EXPECT_EQ(qkv_gemm.fused_calls, 1);
    EXPECT_EQ(qkv_gemm.fused_projection_count, 2);
    EXPECT_EQ(z_gemm.fused_calls, 0);
    EXPECT_EQ(a_gemm.fused_calls, 1);
    EXPECT_EQ(a_gemm.fused_projection_count, 2);
    EXPECT_EQ(b_gemm.fused_calls, 0);
    EXPECT_EQ(qkv_gemm.multiply_calls, 0);
    EXPECT_EQ(z_gemm.multiply_calls, 0);
    EXPECT_EQ(a_gemm.multiply_calls, 0);
    EXPECT_EQ(b_gemm.multiply_calls, 0);

    EXPECT_FLOAT_EQ(out_qkv->data()[0], 1.0f);
    EXPECT_FLOAT_EQ(out_z->data()[0], 2.0f);
    EXPECT_FLOAT_EQ(out_a->data()[0], 3.0f);
    EXPECT_FLOAT_EQ(out_b->data()[0], 4.0f);
}

TEST(Test__GDNKernels, Projection_FusedSubgroupFailureHardFails)
{
    auto ctx = makeCPUContext();

    auto input = makeFP32Seq({2, 3});
    auto w_qkv = makeFP32({3, 4});
    auto out_qkv = makeFP32({2, 4});
    auto w_z = makeFP32({3, 2});
    auto out_z = makeFP32({2, 2});
    auto w_a = makeFP32({3, 1});
    auto out_a = makeFP32({2, 1});
    auto w_b = makeFP32({3, 1});
    auto out_b = makeFP32({2, 1});

    CountingProjectionGemm<0> qkv_gemm(1.0f, true, false);
    CountingProjectionGemm<0> z_gemm(2.0f, true, false);
    CountingProjectionGemm<1> a_gemm(3.0f);
    CountingProjectionGemm<1> b_gemm(4.0f);

    GDNProjectionStage::Params p;
    p.input = input.get();
    p.m = 2;
    p.k = 3;
    p.w_qkv = w_qkv.get();
    p.output_qkv = out_qkv.get();
    p.n_qkv = 4;
    p.w_z = w_z.get();
    p.output_z = out_z.get();
    p.n_z = 2;
    p.w_a = w_a.get();
    p.output_a = out_a.get();
    p.n_a = 1;
    p.w_b = w_b.get();
    p.output_b = out_b.get();
    p.n_b = 1;
    p.gemm_qkv = &qkv_gemm;
    p.gemm_z = &z_gemm;
    p.gemm_a = &a_gemm;
    p.gemm_b = &b_gemm;

    GDNProjectionStage stage(p);
    EXPECT_FALSE(stage.execute(ctx.get()));

    EXPECT_EQ(qkv_gemm.fused_calls, 1);
    EXPECT_EQ(qkv_gemm.fused_projection_count, 2);
    EXPECT_EQ(qkv_gemm.multiply_calls, 0);
    EXPECT_EQ(z_gemm.multiply_calls, 0);
    EXPECT_EQ(a_gemm.multiply_calls, 0);
    EXPECT_EQ(b_gemm.multiply_calls, 0);
}

TEST(Test__GDNKernels, Projection_Qwen36NodeTPPrefillShapeResolvesPreparedMixedFusedGroups)
{
    auto ctx = makeCPUContext();

    const int M = 9;
    const int K = 5120;
    const int N_QKV = 7168;
    const int N_Z = 3072;
    const int N_ALPHA = 24;
    const int N_BETA = 24;

    auto input = test::TestTensorFactory::createFP32Random(
        {static_cast<size_t>(M), static_cast<size_t>(K)}, -1.0f, 1.0f, 42);
    auto w_qkv = test::TestTensorFactory::createQ5_KRandom(
        {static_cast<size_t>(N_QKV), static_cast<size_t>(K)});
    auto w_z = test::TestTensorFactory::createQ4_KRandom(
        {static_cast<size_t>(N_Z), static_cast<size_t>(K)});
    auto w_a = test::TestTensorFactory::createFP32Random(
        {static_cast<size_t>(N_ALPHA), static_cast<size_t>(K)}, -0.1f, 0.1f, 43);
    auto w_b = test::TestTensorFactory::createFP32Random(
        {static_cast<size_t>(N_BETA), static_cast<size_t>(K)}, -0.1f, 0.1f, 44);

    auto out_qkv = test::TestTensorFactory::createFP32Zeros(
        {static_cast<size_t>(M), static_cast<size_t>(N_QKV)});
    auto out_z = test::TestTensorFactory::createFP32Zeros(
        {static_cast<size_t>(M), static_cast<size_t>(N_Z)});
    auto out_a = test::TestTensorFactory::createFP32Zeros(
        {static_cast<size_t>(M), static_cast<size_t>(N_ALPHA)});
    auto out_b = test::TestTensorFactory::createFP32Zeros(
        {static_cast<size_t>(M), static_cast<size_t>(N_BETA)});

    constexpr ModelContextId model_id{3600};
    PreparedWeightStore store(model_id);
    auto qkv_binding = test::makePreparedWeightTestBinding(
        w_qkv.get(), DeviceId::cpu(), "blk.0.gdn_qkv_proj.weight", model_id);
    auto z_binding = test::makePreparedWeightTestBinding(
        w_z.get(), DeviceId::cpu(), "blk.0.gdn_z_proj.weight", model_id);
    auto a_binding = test::makePreparedWeightTestBinding(
        w_a.get(), DeviceId::cpu(), "blk.0.gdn_alpha_proj.weight", model_id);
    auto b_binding = test::makePreparedWeightTestBinding(
        w_b.get(), DeviceId::cpu(), "blk.0.gdn_beta_proj.weight", model_id);

    test::admitCPUPreparedStoreForTest(store, {w_qkv.get(), w_z.get(), w_a.get(), w_b.get()});
    auto qkv_ref = store.prepareGemm(qkv_binding);
    auto z_ref = store.prepareGemm(z_binding);
    auto a_ref = store.prepareGemm(a_binding);
    auto b_ref = store.prepareGemm(b_binding);
    ASSERT_NE(store.gemmKernel(qkv_ref), nullptr);
    ASSERT_NE(store.gemmKernel(z_ref), nullptr);
    ASSERT_NE(store.gemmKernel(a_ref), nullptr);
    ASSERT_NE(store.gemmKernel(b_ref), nullptr);

    w_qkv->release_raw_data();
    w_z->release_raw_data();

    GDNProjectionStage::Params p;
    p.input = input.get();
    p.m = M;
    p.k = K;
    p.w_qkv = w_qkv.get();
    p.output_qkv = out_qkv.get();
    p.n_qkv = N_QKV;
    p.w_z = w_z.get();
    p.output_z = out_z.get();
    p.n_z = N_Z;
    p.w_a = w_a.get();
    p.output_a = out_a.get();
    p.n_a = N_ALPHA;
    p.w_b = w_b.get();
    p.output_b = out_b.get();
    p.n_b = N_BETA;
    p.prepared_ref_qkv = qkv_ref;
    p.prepared_ref_z = z_ref;
    p.prepared_ref_a = a_ref;
    p.prepared_ref_b = b_ref;
    p.prepared_store = &store;

    GDNProjectionStage stage(p);
    test::CPUStageTestWorkspace workspace(stage, M);
    ASSERT_TRUE(stage.execute(ctx.get()));

    auto assertFiniteNonzero = [](const TensorBase *tensor, int rows, int cols, const char *name)
    {
        const float *data = tensor->data();
        bool any_nonzero = false;
        for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i)
        {
            ASSERT_TRUE(std::isfinite(data[i])) << name << " non-finite at " << i;
            any_nonzero = any_nonzero || data[i] != 0.0f;
        }
        EXPECT_TRUE(any_nonzero) << name << " is all zero";
    };

    assertFiniteNonzero(out_qkv.get(), M, N_QKV, "qkv");
    assertFiniteNonzero(out_z.get(), M, N_Z, "z");
    assertFiniteNonzero(out_a.get(), M, N_ALPHA, "alpha");
    assertFiniteNonzero(out_b.get(), M, N_BETA, "beta");
}

// ============================================================================
// C2: ShortConv1dStage Tests
// ============================================================================

TEST(Test__GDNKernels, Conv1d_TypeAndBackend)
{
    ShortConv1dStage::Params p;
    p.kernel = &g_cpu_conv;
    ShortConv1dStage stage(p);
    EXPECT_EQ(stage.type(), ComputeStageType::SHORT_CONV1D);
    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::CPU));
}

TEST(Test__GDNKernels, Conv1d_NullPointers_Fails)
{
    auto ctx = makeCPUContext();
    ShortConv1dStage::Params p;
    p.kernel = &g_cpu_conv;
    ShortConv1dStage stage(p);
    EXPECT_FALSE(stage.execute(ctx.get()));
}

TEST(Test__GDNKernels, Conv1d_Decode_IdentityWeight)
{
    // With kernel_size=2 and weight=[0, 1], the conv1d just passes through
    // the current input (modulo SiLU activation)
    const int channels = 4;
    const int kernel_size = 2;
    const int state_len = kernel_size - 1; // 1

    std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f};
    auto input = makeFP32({1, static_cast<size_t>(channels)}, input_data.data());
    auto output = makeFP32({1, static_cast<size_t>(channels)});

    // Weight: [0, 1] for each channel — passes through the current input
    std::vector<float> weight_data(channels * kernel_size, 0.0f);
    for (int c = 0; c < channels; ++c)
        weight_data[c * kernel_size + (kernel_size - 1)] = 1.0f;
    auto weight = makeFP32({static_cast<size_t>(channels), static_cast<size_t>(kernel_size)}, weight_data.data());

    std::vector<float> conv_state(channels * state_len, 0.0f);

    auto ctx = makeCPUContext();

    ShortConv1dStage::Params p;
    p.kernel = &g_cpu_conv;
    p.input = input.get();
    p.output = output.get();
    p.weight = weight.get();
    p.seq_len = 1;
    p.channels = channels;
    p.kernel_size = kernel_size;
    p.conv_state = conv_state.data();

    ShortConv1dStage stage(p);
    ASSERT_TRUE(stage.execute(ctx.get()));

    const float *out = output->data();
    for (int c = 0; c < channels; ++c)
    {
        EXPECT_NEAR(out[c], silu(input_data[c]), 1e-5f)
            << "Channel " << c;
    }
}

TEST(Test__GDNKernels, Conv1d_Decode_WithState)
{
    // kernel_size=4, channels=2, single decode step
    // state = [channels, kernel_size-1] = [2, 3]
    // Computes: conv_output = sum(state[c,k] * w[c,k]) + input[c] * w[c,3]
    // Then SiLU

    const int channels = 2;
    const int kernel_size = 4;
    const int state_len = kernel_size - 1; // 3

    // Weight for channel 0: [1, 0, 0, 1], channel 1: [0, 0, 1, 2]
    std::vector<float> weight_data = {1, 0, 0, 1, 0, 0, 1, 2};
    auto weight = makeFP32({static_cast<size_t>(channels), static_cast<size_t>(kernel_size)}, weight_data.data());

    // State for channel 0: [0.5, 0.3, 0.1], channel 1: [0.2, 0.4, 0.6]
    std::vector<float> conv_state = {0.5f, 0.3f, 0.1f, 0.2f, 0.4f, 0.6f};

    std::vector<float> input_data = {2.0f, 1.0f};
    auto input = makeFP32({1, static_cast<size_t>(channels)}, input_data.data());
    auto output = makeFP32({1, static_cast<size_t>(channels)});

    auto ctx = makeCPUContext();

    ShortConv1dStage::Params p;
    p.kernel = &g_cpu_conv;
    p.input = input.get();
    p.output = output.get();
    p.weight = weight.get();
    p.seq_len = 1;
    p.channels = channels;
    p.kernel_size = kernel_size;
    p.conv_state = conv_state.data();

    ShortConv1dStage stage(p);
    ASSERT_TRUE(stage.execute(ctx.get()));

    // Channel 0: w=[1,0,0,1], state=[0.5,0.3,0.1], new=2.0
    //   raw = 1*0.5 + 0*0.3 + 0*0.1 + 1*2.0 = 2.5
    //   expected = silu(2.5)
    // Channel 1: w=[0,0,1,2], state=[0.2,0.4,0.6], new=1.0
    //   raw = 0*0.2 + 0*0.4 + 1*0.6 + 2*1.0 = 2.6
    //   expected = silu(2.6)

    const float *out = output->data();
    EXPECT_NEAR(out[0], silu(2.5f), 1e-5f);
    EXPECT_NEAR(out[1], silu(2.6f), 1e-5f);

    // After decode, state should be shifted: channel 0: [0.3, 0.1, 2.0], channel 1: [0.4, 0.6, 1.0]
    EXPECT_NEAR(conv_state[0], 0.3f, 1e-6f);
    EXPECT_NEAR(conv_state[1], 0.1f, 1e-6f);
    EXPECT_NEAR(conv_state[2], 2.0f, 1e-6f);
    EXPECT_NEAR(conv_state[3], 0.4f, 1e-6f);
    EXPECT_NEAR(conv_state[4], 0.6f, 1e-6f);
    EXPECT_NEAR(conv_state[5], 1.0f, 1e-6f);
}

TEST(Test__GDNKernels, Conv1d_Prefill_Causal)
{
    // Verify that prefill conv1d is causal: output[t] depends only on input[0..t]
    // kernel_size=3, channels=1, seq_len=4
    const int channels = 1;
    const int kernel_size = 3;
    const int seq_len = 4;

    // Weight: [1, 2, 3] (kernel for channel 0)
    std::vector<float> weight_data = {1.0f, 2.0f, 3.0f};
    auto weight = makeFP32({1, 3}, weight_data.data());

    // Input: [1, 2, 3, 4] — single channel, layout [seq_len, channels]
    std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f};
    auto input = makeFP32({static_cast<size_t>(seq_len), 1}, input_data.data());
    auto output = makeFP32({static_cast<size_t>(seq_len), 1});

    auto ctx = makeCPUContext();

    ShortConv1dStage::Params p;
    p.kernel = &g_cpu_conv;
    p.input = input.get();
    p.output = output.get();
    p.weight = weight.get();
    p.seq_len = seq_len;
    p.channels = channels;
    p.kernel_size = kernel_size;
    // No conv_state for prefill-only test

    ShortConv1dStage stage(p);
    ASSERT_TRUE(stage.execute(ctx.get()));

    const float *out = output->data();

    // Causal conv with zero-padding on the left:
    // t=0: pad=[0,0], current=1 → sum = w[0]*0 + w[1]*0 + w[2]*1 = 3*1 = 3
    // t=1: pad=[0], current=[1,2] → sum = w[0]*0 + w[1]*1 + w[2]*2 = 2+6 = 8
    // t=2: current=[1,2,3] → sum = w[0]*1 + w[1]*2 + w[2]*3 = 1+4+9 = 14
    // t=3: current=[2,3,4] → sum = w[0]*2 + w[1]*3 + w[2]*4 = 2+6+12 = 20
    EXPECT_NEAR(out[0], silu(3.0f), 1e-5f);
    EXPECT_NEAR(out[1], silu(8.0f), 1e-5f);
    EXPECT_NEAR(out[2], silu(14.0f), 1e-5f);
    EXPECT_NEAR(out[3], silu(20.0f), 1e-5f);
}

TEST(Test__GDNKernels, Conv1d_Prefill_StoresState)
{
    // After prefill, conv_state should contain the last (kernel_size-1) inputs
    const int channels = 2;
    const int kernel_size = 3;
    const int seq_len = 5;
    const int state_len = kernel_size - 1;

    auto weight = makeFP32Const({static_cast<size_t>(channels), static_cast<size_t>(kernel_size)}, 1.0f);

    // Input: [seq_len, channels] with sequential values
    std::vector<float> input_data(seq_len * channels);
    for (int t = 0; t < seq_len; ++t)
        for (int c = 0; c < channels; ++c)
            input_data[t * channels + c] = static_cast<float>(t * channels + c + 1);

    auto input = makeFP32({static_cast<size_t>(seq_len), static_cast<size_t>(channels)}, input_data.data());
    auto output = makeFP32({static_cast<size_t>(seq_len), static_cast<size_t>(channels)});

    std::vector<float> conv_state(channels * state_len, 0.0f);

    auto ctx = makeCPUContext();

    ShortConv1dStage::Params p;
    p.kernel = &g_cpu_conv;
    p.input = input.get();
    p.output = output.get();
    p.weight = weight.get();
    p.seq_len = seq_len;
    p.channels = channels;
    p.kernel_size = kernel_size;
    p.conv_state = conv_state.data();

    ShortConv1dStage stage(p);
    ASSERT_TRUE(stage.execute(ctx.get()));

    // State should have the last 2 timesteps (t=3 and t=4)
    // t=3: [7, 8], t=4: [9, 10]
    // state layout: [channels, state_len] = [2, 2]
    // channel 0: state[0,0]=input[3,0]=7, state[0,1]=input[4,0]=9
    // channel 1: state[1,0]=input[3,1]=8, state[1,1]=input[4,1]=10
    EXPECT_NEAR(conv_state[0], 7.0f, 1e-6f);  // ch0, t=3
    EXPECT_NEAR(conv_state[1], 9.0f, 1e-6f);  // ch0, t=4
    EXPECT_NEAR(conv_state[2], 8.0f, 1e-6f);  // ch1, t=3
    EXPECT_NEAR(conv_state[3], 10.0f, 1e-6f); // ch1, t=4
}

TEST(Test__GDNKernels, Conv1d_PrefillThenDecode_Consistency)
{
    // Running prefill then decode should give the same result as
    // running a longer prefill that includes the decode token.
    const int channels = 3;
    const int kernel_size = 4;
    const int prefill_len = 6;
    const int state_len = kernel_size - 1;

    auto weight = makeFP32Random({static_cast<size_t>(channels), static_cast<size_t>(kernel_size)}, 0.0f, 0.5f, 123);

    // Full sequence: prefill tokens + 1 decode token
    std::vector<float> full_input((prefill_len + 1) * channels);
    std::mt19937 gen(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto &v : full_input)
        v = dist(gen);

    // Path 1: Full prefill of length prefill_len+1
    auto input_full = makeFP32({static_cast<size_t>(prefill_len + 1), static_cast<size_t>(channels)}, full_input.data());
    auto output_full = makeFP32({static_cast<size_t>(prefill_len + 1), static_cast<size_t>(channels)});

    auto ctx = makeCPUContext();
    {
        ShortConv1dStage::Params p;
        p.kernel = &g_cpu_conv;
        p.input = input_full.get();
        p.output = output_full.get();
        p.weight = weight.get();
        p.seq_len = prefill_len + 1;
        p.channels = channels;
        p.kernel_size = kernel_size;
        ShortConv1dStage stage(p);
        ASSERT_TRUE(stage.execute(ctx.get()));
    }

    // Path 2: Prefill of length prefill_len, then decode of 1 token
    auto input_prefill = makeFP32({static_cast<size_t>(prefill_len), static_cast<size_t>(channels)}, full_input.data());
    auto output_prefill = makeFP32({static_cast<size_t>(prefill_len), static_cast<size_t>(channels)});
    std::vector<float> conv_state(channels * state_len, 0.0f);

    {
        ShortConv1dStage::Params p;
        p.kernel = &g_cpu_conv;
        p.input = input_prefill.get();
        p.output = output_prefill.get();
        p.weight = weight.get();
        p.seq_len = prefill_len;
        p.channels = channels;
        p.kernel_size = kernel_size;
        p.conv_state = conv_state.data();
        ShortConv1dStage stage(p);
        ASSERT_TRUE(stage.execute(ctx.get()));
    }

    // Decode the last token
    auto input_decode = makeFP32({1, static_cast<size_t>(channels)}, full_input.data() + prefill_len * channels);
    auto output_decode = makeFP32({1, static_cast<size_t>(channels)});

    {
        ShortConv1dStage::Params p;
        p.kernel = &g_cpu_conv;
        p.input = input_decode.get();
        p.output = output_decode.get();
        p.weight = weight.get();
        p.seq_len = 1;
        p.channels = channels;
        p.kernel_size = kernel_size;
        p.conv_state = conv_state.data();
        ShortConv1dStage stage(p);
        ASSERT_TRUE(stage.execute(ctx.get()));
    }

    // The decode output should match the last timestep of the full prefill
    const float *full_out = output_full->data();
    const float *decode_out = output_decode->data();
    for (int c = 0; c < channels; ++c)
    {
        EXPECT_NEAR(decode_out[c], full_out[prefill_len * channels + c], 1e-5f)
            << "Channel " << c << " mismatch between prefill+decode and full prefill";
    }
}

TEST(Test__GDNKernels, Conv1d_Decode_NoState_Fails)
{
    auto input = makeFP32({1, 4});
    auto output = makeFP32({1, 4});
    auto weight = makeFP32({4, 4});
    auto ctx = makeCPUContext();

    ShortConv1dStage::Params p;
    p.kernel = &g_cpu_conv;
    p.input = input.get();
    p.output = output.get();
    p.weight = weight.get();
    p.seq_len = 1;
    p.channels = 4;
    p.kernel_size = 4;
    p.conv_state = nullptr; // No state!

    ShortConv1dStage stage(p);
    EXPECT_FALSE(stage.execute(ctx.get()));
}

// ============================================================================
// C3-C5: GDNRecurrenceStage Tests
// ============================================================================

TEST(Test__GDNKernels, Recurrence_TypeAndBackend)
{
    GDNRecurrenceStage::Params p;
    p.kernel = &g_cpu_gdn;
    GDNRecurrenceStage stage(p);
    EXPECT_EQ(stage.type(), ComputeStageType::GDN_RECURRENCE);
    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::CPU));
}

TEST(Test__GDNKernels, Recurrence_NullPointers_Fails)
{
    auto ctx = makeCPUContext();
    GDNRecurrenceStage::Params p;
    p.kernel = &g_cpu_gdn;
    GDNRecurrenceStage stage(p);
    EXPECT_FALSE(stage.execute(ctx.get()));
}

/**
 * @brief Proves GPU-shaped stages delegate null host state to device owners.
 *
 * This is intentionally a hardware-free unit test. CPU tensors expose null
 * GPU data pointers and the recording kernel performs no device work; the
 * mock contexts merely select the CUDA and ROCm branches in the stage. The
 * contract under test is that a GPU stage must reach the backend with a null
 * `recurrence_state`, because the real GPU kernels own the only live state.
 */
TEST(Test__GDNKernels, Recurrence_DeviceOwnedGPUStateDoesNotRequireHostPointer)
{
    constexpr int n_heads = 2;
    constexpr int d_k = 4;
    constexpr int d_v = 4;

    auto q = makeFP32({1, static_cast<size_t>(n_heads * d_k)});
    auto k = makeFP32({1, static_cast<size_t>(n_heads * d_k)});
    auto v = makeFP32({1, static_cast<size_t>(n_heads * d_v)});
    auto alpha = makeFP32({1, static_cast<size_t>(n_heads)});
    auto beta = makeFP32({1, static_cast<size_t>(n_heads)});
    auto a_log = makeFP32({static_cast<size_t>(n_heads)});
    auto dt_bias = makeFP32({static_cast<size_t>(n_heads)});
    auto output = makeFP32({1, static_cast<size_t>(n_heads * d_v)});

    const std::array<std::pair<DeviceId, ComputeBackendType>, 2> gpu_backends{{
        {DeviceId::cuda(0), ComputeBackendType::GPU_CUDA},
        {DeviceId::rocm(0), ComputeBackendType::GPU_ROCM},
    }};

    for (const auto &[device, backend] : gpu_backends)
    {
        MockGatedDeltaNet kernel;
        EXPECT_CALL(kernel,
                    recurrent_step(_, _, _, _, _, _, _, _, nullptr,
                                   n_heads, d_k, d_v, true))
            .WillOnce(Return(true));

        GDNRecurrenceStage::Params p;
        p.device_id = device;
        p.Q = q.get();
        p.K = k.get();
        p.V = v.get();
        p.alpha = alpha.get();
        p.beta = beta.get();
        p.A_log = a_log.get();
        p.dt_bias = dt_bias.get();
        p.output = output.get();
        p.recurrence_state = nullptr;
        p.seq_len = 1;
        p.n_heads = n_heads;
        p.d_k = d_k;
        p.d_v = d_v;
        p.kernel = &kernel;

        GDNRecurrenceStage stage(p);
        int stream_token = 0;
        stage.setGPUStream(&stream_token);
        llaminar2::testing::MockDeviceContext ctx(device, backend);
        EXPECT_TRUE(stage.execute(&ctx)) << "device=" << device.toString();
    }
}

TEST(Test__GDNKernels, Recurrence_Decode_ZeroState)
{
    // With zero initial state and specific inputs, verify output
    const int n_heads = 2;
    const int d_k = 4;
    const int d_v = 4;

    // Q, K, V: [1, n_heads * dim]
    auto Q = makeFP32Random({1, static_cast<size_t>(n_heads * d_k)}, 0.0f, 0.5f, 1);
    auto K = makeFP32Random({1, static_cast<size_t>(n_heads * d_k)}, 0.0f, 0.5f, 2);
    auto V = makeFP32Random({1, static_cast<size_t>(n_heads * d_v)}, 0.0f, 0.5f, 3);
    auto alpha = makeFP32Const({1, static_cast<size_t>(n_heads)}, 0.0f); // softplus(0 + dtbias)
    auto beta = makeFP32Const({1, static_cast<size_t>(n_heads)}, 0.0f);  // sigmoid(0) = 0.5
    auto A_log = makeFP32Const({static_cast<size_t>(n_heads)}, 0.0f);    // -exp(0) = -1
    auto dt_bias = makeFP32Const({static_cast<size_t>(n_heads)}, 0.0f);
    auto output = makeFP32({1, static_cast<size_t>(n_heads * d_v)});

    // Zero state
    std::vector<float> state(CPUGDNStateLayout(n_heads,d_k,d_v).floats(), 0.0f);

    auto ctx = makeCPUContext();

    GDNRecurrenceStage::Params p;
    p.kernel = &g_cpu_gdn;
    p.Q = Q.get();
    p.K = K.get();
    p.V = V.get();
    p.alpha = alpha.get();
    p.beta = beta.get();
    p.A_log = A_log.get();
    p.dt_bias = dt_bias.get();
    p.output = output.get();
    p.recurrence_state = state.data();
    p.seq_len = 1;
    p.n_heads = n_heads;
    p.d_k = d_k;
    p.d_v = d_v;
    p.use_qk_l2norm = false; // Disable for deterministic test

    GDNRecurrenceStage stage(p);
    ASSERT_TRUE(stage.execute(ctx.get()));

    // With zero state:
    // g = -exp(0) * softplus(0 + 0) = -1 * softplus(0) = -1 * ln(2) ≈ -0.6931
    // decay = exp(g) ≈ 0.5
    // S is zero, so after decay still zero
    // kv_mem = S * k = 0
    // delta = (v - 0) * sigmoid(0) = v * 0.5
    // S += outer(k, v * 0.5)
    // o = S * q = outer(k, v*0.5) * q = k*(q·k_after_l2norm)*v*0.5... but with use_qk_l2norm=false
    // Actually: o_h[v] = sum_j S[j,v] * q_h[j] where S[j,v] = k[j] * delta[v]
    //         = sum_j k[j] * v[v] * 0.5 * q[j] * scale
    //         = (sum_j k[j] * q[j] * scale) * v[v] * 0.5
    // This is a scalar * v[v] * 0.5

    // Just verify output is not all zeros (state was updated)
    const float *out = output->data();
    float sum = 0.0f;
    for (int i = 0; i < n_heads * d_v; ++i)
        sum += std::abs(out[i]);
    EXPECT_GT(sum, 0.0f) << "Output should not be all zeros after recurrence with non-zero inputs";

    // Verify state was updated (should no longer be zero)
    float state_sum = 0.0f;
    for (size_t i = 0; i < state.size(); ++i)
        state_sum += std::abs(state[i]);
    EXPECT_GT(state_sum, 0.0f) << "Recurrence state should be updated";
}

TEST(Test__GDNKernels, Recurrence_Decode_StateDecay)
{
    // Verify that with beta=0 (no update), the state decays exponentially
    const int n_heads = 1;
    const int d_k = 2;
    const int d_v = 2;

    auto Q = makeFP32Const({1, static_cast<size_t>(n_heads * d_k)}, 1.0f);
    auto K = makeFP32Const({1, static_cast<size_t>(n_heads * d_k)}, 1.0f);
    auto V = makeFP32Const({1, static_cast<size_t>(n_heads * d_v)}, 1.0f);
    auto alpha = makeFP32Const({1, 1}, 0.0f);
    auto beta = makeFP32Const({1, 1}, -100.0f); // sigmoid(-100) ≈ 0, no update
    // GGUF stores -exp(A_log_raw), so for raw_param=0: stored = -exp(0) = -1.0
    auto A_log = makeFP32Const({1}, -1.0f); // GGUF pre-exponentiated: -exp(0) = -1
    auto dt_bias = makeFP32Const({1}, 0.0f);
    auto output = makeFP32({1, static_cast<size_t>(n_heads * d_v)});

    // Initial state: all 1.0
    auto state = encodeCPUGDNTestState(std::vector<float>(d_k*d_v,1.0f),1,d_k,d_v);

    auto ctx = makeCPUContext();

    GDNRecurrenceStage::Params p;
    p.kernel = &g_cpu_gdn;
    p.Q = Q.get();
    p.K = K.get();
    p.V = V.get();
    p.alpha = alpha.get();
    p.beta = beta.get();
    p.A_log = A_log.get();
    p.dt_bias = dt_bias.get();
    p.output = output.get();
    p.recurrence_state = state.data();
    p.seq_len = 1;
    p.n_heads = n_heads;
    p.d_k = d_k;
    p.d_v = d_v;
    p.use_qk_l2norm = false;

    GDNRecurrenceStage stage(p);
    ASSERT_TRUE(stage.execute(ctx.get()));

    // g = A_log * softplus(0) = -1.0 * ln(2) ≈ -0.6931
    // decay = exp(g) ≈ 0.5
    // beta_sig ≈ 0, so delta ≈ 0 and state is only decayed
    // State should be approximately 0.5 (decayed from 1.0)
    const auto dense_state = materializeCPUGDNTestState(state,n_heads,d_k,d_v);
    const float expected_decay = std::exp(-std::log(2.0f)); // 0.5
    for (int i = 0; i < d_k * d_v; ++i)
    {
        EXPECT_NEAR(dense_state[i], expected_decay, 0.01f)
            << "State[" << i << "] should have decayed by exp(g)";
    }
}

TEST(Test__GDNKernels, Recurrence_Decode_SingleHeadReference)
{
    // Reference test: manually compute the recurrence for a single head
    // and compare with the stage output
    const int n_heads = 1;
    const int d_k = 3;
    const int d_v = 3;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d_k));

    // Hand-chosen values
    std::vector<float> q_data = {1.0f, 0.0f, 0.0f}; // unit vector along dim 0
    std::vector<float> k_data = {0.0f, 1.0f, 0.0f}; // unit vector along dim 1
    std::vector<float> v_data = {0.5f, 0.5f, 0.5f}; // uniform

    auto Q = makeFP32({1, 3}, q_data.data());
    auto K = makeFP32({1, 3}, k_data.data());
    auto V = makeFP32({1, 3}, v_data.data());

    // Set gates to produce known values
    // alpha=100 → softplus(100+0) ≈ 100, g = A_log*softplus = -1.0*100 = -100 → decay ≈ 0
    // This effectively zeroes the old state before update
    auto alpha = makeFP32Const({1, 1}, 100.0f);
    // beta=100 → sigmoid(100) ≈ 1.0
    auto beta = makeFP32Const({1, 1}, 100.0f);
    // GGUF stores -exp(A_log_raw), so for raw_param=0: stored = -exp(0) = -1.0
    auto A_log = makeFP32Const({1}, -1.0f);
    auto dt_bias = makeFP32Const({1}, 0.0f);
    auto output = makeFP32({1, 3});

    auto state = encodeCPUGDNTestState(std::vector<float>(d_k*d_v,0.5f),1,d_k,d_v); // Initial state

    auto ctx = makeCPUContext();

    GDNRecurrenceStage::Params p;
    p.kernel = &g_cpu_gdn;
    p.Q = Q.get();
    p.K = K.get();
    p.V = V.get();
    p.alpha = alpha.get();
    p.beta = beta.get();
    p.A_log = A_log.get();
    p.dt_bias = dt_bias.get();
    p.output = output.get();
    p.recurrence_state = state.data();
    p.seq_len = 1;
    p.n_heads = 1;
    p.d_k = d_k;
    p.d_v = d_v;
    p.use_qk_l2norm = false;

    GDNRecurrenceStage stage(p);
    ASSERT_TRUE(stage.execute(ctx.get()));

    // Manual computation:
    // g = A_log * softplus(alpha + dt_bias) = -1.0 * softplus(100) ≈ -100
    // decay = exp(-100) ≈ 0
    // S decayed ≈ 0 (state effectively zeroed)
    // kv_mem = S * k = 0 (S is zeroed, k=[0,1,0])
    // delta = (v - kv_mem) * beta = (0.5,0.5,0.5) * 1.0 = (0.5,0.5,0.5)
    // S += outer(k, delta) = k=[0,1,0]^T * delta=[0.5,0.5,0.5]
    //   S[0,:] = 0, S[1,:] = [0.5,0.5,0.5], S[2,:] = 0
    // q_scaled = q * scale = [scale, 0, 0]
    // o = S * q_scaled = sum_j S[j,:] * q_scaled[j] = S[0,:]*scale + 0 + 0 = 0
    const float *out = output->data();
    for (int v = 0; v < d_v; ++v)
    {
        EXPECT_NEAR(out[v], 0.0f, 0.01f)
            << "Output[" << v << "] — q selects dim 0 of S which is 0 (k was along dim 1)";
    }
}

TEST(Test__GDNKernels, Recurrence_Prefill_MatchesSequentialDecode)
{
    // Prefill of seq_len tokens should give identical output to running
    // seq_len sequential decode steps
    const int n_heads = 2;
    const int d_k = 4;
    const int d_v = 4;
    const int seq_len = 8;

    auto Q = makeFP32Random({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * d_k)}, 0.0f, 0.3f, 100);
    auto K = makeFP32Random({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * d_k)}, 0.0f, 0.3f, 200);
    auto V = makeFP32Random({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * d_v)}, 0.0f, 0.3f, 300);
    auto alpha = makeFP32Random({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads)}, 0.0f, 0.5f, 400);
    auto beta_raw = makeFP32Random({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads)}, 0.0f, 0.5f, 500);
    auto A_log = makeFP32Const({static_cast<size_t>(n_heads)}, 1.0f);
    auto dt_bias = makeFP32Const({static_cast<size_t>(n_heads)}, 0.5f);

    // Path 1: Prefill
    auto output_prefill = makeFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * d_v)});
    std::vector<float> state_prefill(CPUGDNStateLayout(n_heads,d_k,d_v).floats(), 0.0f);

    auto ctx = makeCPUContext();
    {
        GDNRecurrenceStage::Params p;
        p.kernel = &g_cpu_gdn;
        p.Q = Q.get();
        p.K = K.get();
        p.V = V.get();
        p.alpha = alpha.get();
        p.beta = beta_raw.get();
        p.A_log = A_log.get();
        p.dt_bias = dt_bias.get();
        p.output = output_prefill.get();
        p.recurrence_state = state_prefill.data();
        p.seq_len = seq_len;
        p.n_heads = n_heads;
        p.d_k = d_k;
        p.d_v = d_v;
        p.use_qk_l2norm = false;

        GDNRecurrenceStage stage(p);
        ASSERT_TRUE(stage.execute(ctx.get()));
    }

    // Path 2: Sequential decode steps
    auto output_decode = makeFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * d_v)});
    std::vector<float> state_decode(CPUGDNStateLayout(n_heads,d_k,d_v).floats(), 0.0f);

    const float *q_data = Q->data();
    const float *k_data = K->data();
    const float *v_data = V->data();
    const float *a_data = alpha->data();
    const float *b_data = beta_raw->data();

    for (int t = 0; t < seq_len; ++t)
    {
        // Create single-step tensors pointing to time t
        auto q_t = makeFP32({1, static_cast<size_t>(n_heads * d_k)}, q_data + t * n_heads * d_k);
        auto k_t = makeFP32({1, static_cast<size_t>(n_heads * d_k)}, k_data + t * n_heads * d_k);
        auto v_t = makeFP32({1, static_cast<size_t>(n_heads * d_v)}, v_data + t * n_heads * d_v);
        auto a_t = makeFP32({1, static_cast<size_t>(n_heads)}, a_data + t * n_heads);
        auto b_t = makeFP32({1, static_cast<size_t>(n_heads)}, b_data + t * n_heads);

        auto out_t = makeFP32({1, static_cast<size_t>(n_heads * d_v)});

        GDNRecurrenceStage::Params p;
        p.kernel = &g_cpu_gdn;
        p.Q = q_t.get();
        p.K = k_t.get();
        p.V = v_t.get();
        p.alpha = a_t.get();
        p.beta = b_t.get();
        p.A_log = A_log.get();
        p.dt_bias = dt_bias.get();
        p.output = out_t.get();
        p.recurrence_state = state_decode.data();
        p.seq_len = 1;
        p.n_heads = n_heads;
        p.d_k = d_k;
        p.d_v = d_v;
        p.use_qk_l2norm = false;

        GDNRecurrenceStage stage(p);
        ASSERT_TRUE(stage.execute(ctx.get()));

        // Copy output for timestep t
        std::memcpy(output_decode->mutable_data() + t * n_heads * d_v,
                    out_t->data(), n_heads * d_v * sizeof(float));
    }

    // Compare: prefill output should match sequential decode output
    const float *pf = output_prefill->data();
    const float *dc = output_decode->data();
    for (int i = 0; i < seq_len * n_heads * d_v; ++i)
    {
        EXPECT_NEAR(pf[i], dc[i], 1e-4f)
            << "Mismatch at index " << i << " (t=" << i / (n_heads * d_v) << ")";
    }

    // Final states should also match
    for (size_t i = 0; i < state_prefill.size(); ++i)
    {
        EXPECT_NEAR(state_prefill[i], state_decode[i], 1e-4f)
            << "State mismatch at index " << i;
    }
}

TEST(Test__GDNKernels, Recurrence_ChunkForwardFromNonZeroStateMatchesSequentialDecode)
{
    const int n_heads = 2;
    const int d_k = 4;
    const int d_v = 4;
    const int prompt_len = 5;
    const int suffix_len = 2;
    const int total_len = prompt_len + suffix_len;
    const int qk_stride = n_heads * d_k;
    const int v_stride = n_heads * d_v;

    auto Q = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(qk_stride)}, 0.0f, 0.3f, 110);
    auto K = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(qk_stride)}, 0.0f, 0.3f, 210);
    auto V = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(v_stride)}, 0.0f, 0.3f, 310);
    auto alpha = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads)}, 0.0f, 0.5f, 410);
    auto beta_raw = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads)}, 0.0f, 0.5f, 510);
    auto A_log = makeFP32Const({static_cast<size_t>(n_heads)}, 1.0f);
    auto dt_bias = makeFP32Const({static_cast<size_t>(n_heads)}, 0.5f);

    auto prompt_output = makeFP32({static_cast<size_t>(prompt_len), static_cast<size_t>(v_stride)});
    auto suffix_output = makeFP32({static_cast<size_t>(suffix_len), static_cast<size_t>(v_stride)});
    std::vector<float> chunk_state(CPUGDNStateLayout(n_heads,d_k,d_v).floats(), 0.0f);

    ASSERT_TRUE(g_cpu_gdn.chunk_forward(
        Q->data(), K->data(), V->data(),
        alpha->data(), beta_raw->data(),
        A_log->data(), dt_bias->data(),
        prompt_output->mutable_data(), chunk_state.data(),
        prompt_len, n_heads, d_k, d_v,
        /*chunk_size=*/64, /*use_qk_l2norm=*/false));

    ASSERT_TRUE(g_cpu_gdn.chunk_forward(
        Q->data() + static_cast<size_t>(prompt_len) * qk_stride,
        K->data() + static_cast<size_t>(prompt_len) * qk_stride,
        V->data() + static_cast<size_t>(prompt_len) * v_stride,
        alpha->data() + static_cast<size_t>(prompt_len) * n_heads,
        beta_raw->data() + static_cast<size_t>(prompt_len) * n_heads,
        A_log->data(), dt_bias->data(),
        suffix_output->mutable_data(), chunk_state.data(),
        suffix_len, n_heads, d_k, d_v,
        /*chunk_size=*/64, /*use_qk_l2norm=*/false));

    auto ref_output = makeFP32({static_cast<size_t>(total_len), static_cast<size_t>(v_stride)});
    std::vector<float> ref_state(CPUGDNStateLayout(n_heads,d_k,d_v).floats(), 0.0f);
    for (int t = 0; t < total_len; ++t)
    {
        ASSERT_TRUE(g_cpu_gdn.recurrent_step(
            Q->data() + static_cast<size_t>(t) * qk_stride,
            K->data() + static_cast<size_t>(t) * qk_stride,
            V->data() + static_cast<size_t>(t) * v_stride,
            alpha->data() + static_cast<size_t>(t) * n_heads,
            beta_raw->data() + static_cast<size_t>(t) * n_heads,
            A_log->data(), dt_bias->data(),
            ref_output->mutable_data() + static_cast<size_t>(t) * v_stride,
            ref_state.data(),
            n_heads, d_k, d_v,
            /*use_qk_l2norm=*/false));
    }

    const float *suffix = suffix_output->data();
    const float *ref = ref_output->data() + static_cast<size_t>(prompt_len) * v_stride;
    for (int i = 0; i < suffix_len * v_stride; ++i)
    {
        EXPECT_NEAR(suffix[i], ref[i], 1e-4f)
            << "suffix output mismatch at index " << i;
    }
    for (size_t i = 0; i < ref_state.size(); ++i)
    {
        EXPECT_NEAR(chunk_state[i], ref_state[i], 1e-4f)
            << "state mismatch at index " << i;
    }
}

TEST(Test__GDNKernels, ShortConv_PaddedPrefillStateMatchesUnpaddedDecode)
{
    const int real_len = 5;
    const int bucket_len = 8;
    const int channels = 3;
    const int kernel_size = 4;
    const int state_len = kernel_size - 1;

    std::vector<float> bucket_input(static_cast<size_t>(bucket_len * channels));
    for (int t = 0; t < bucket_len; ++t)
    {
        for (int c = 0; c < channels; ++c)
        {
            bucket_input[static_cast<size_t>(t * channels + c)] =
                t < real_len ? 0.1f * static_cast<float>(1 + t * channels + c)
                             : 100.0f + static_cast<float>(t * channels + c);
        }
    }
    std::vector<float> real_input(bucket_input.begin(), bucket_input.begin() + real_len * channels);
    std::vector<float> decode_input = {0.33f, -0.21f, 0.17f};
    std::vector<float> weight(static_cast<size_t>(channels * kernel_size));
    std::vector<float> bias(static_cast<size_t>(channels));
    for (int i = 0; i < channels * kernel_size; ++i)
        weight[static_cast<size_t>(i)] = 0.05f * static_cast<float>((i % 5) + 1);
    for (int c = 0; c < channels; ++c)
        bias[static_cast<size_t>(c)] = -0.02f * static_cast<float>(c + 1);

    auto padded_in = makeFP32({static_cast<size_t>(bucket_len), static_cast<size_t>(channels)}, bucket_input.data());
    auto padded_out = makeFP32({static_cast<size_t>(bucket_len), static_cast<size_t>(channels)});
    auto real_in = makeFP32({static_cast<size_t>(real_len), static_cast<size_t>(channels)}, real_input.data());
    auto real_out = makeFP32({static_cast<size_t>(real_len), static_cast<size_t>(channels)});
    auto decode_in = makeFP32({1, static_cast<size_t>(channels)}, decode_input.data());
    auto padded_decode_out = makeFP32({1, static_cast<size_t>(channels)});
    auto ref_decode_out = makeFP32({1, static_cast<size_t>(channels)});
    auto weight_t = makeFP32({static_cast<size_t>(channels), static_cast<size_t>(kernel_size)}, weight.data());
    auto bias_t = makeFP32({static_cast<size_t>(channels)}, bias.data());
    std::vector<float> padded_state(static_cast<size_t>(channels * state_len), 0.0f);
    std::vector<float> ref_state(static_cast<size_t>(channels * state_len), 0.0f);
    auto ctx = makeCPUContext();

    ShortConv1dStage::Params padded_params;
    padded_params.device_id = DeviceId::cpu();
    padded_params.input = padded_in.get();
    padded_params.output = padded_out.get();
    padded_params.weight = weight_t.get();
    padded_params.bias = bias_t.get();
    padded_params.conv_state = padded_state.data();
    padded_params.seq_len = bucket_len;
    padded_params.channels = channels;
    padded_params.kernel_size = kernel_size;
    padded_params.kernel = &g_cpu_conv;
    ShortConv1dStage padded_stage(padded_params);
    IComputeStage::PrefillReplayParams replay;
    replay.real_seq_len = real_len;
    replay.bucket_seq_len = bucket_len;
    padded_stage.updatePrefillReplayParams(replay);
    ASSERT_TRUE(padded_stage.execute(ctx.get()));

    ShortConv1dStage::Params ref_params = padded_params;
    ref_params.input = real_in.get();
    ref_params.output = real_out.get();
    ref_params.conv_state = ref_state.data();
    ref_params.seq_len = real_len;
    ShortConv1dStage ref_stage(ref_params);
    ASSERT_TRUE(ref_stage.execute(ctx.get()));

    ShortConv1dStage::Params padded_decode = padded_params;
    padded_decode.input = decode_in.get();
    padded_decode.output = padded_decode_out.get();
    padded_decode.seq_len = 1;
    ShortConv1dStage padded_decode_stage(padded_decode);
    ASSERT_TRUE(padded_decode_stage.execute(ctx.get()));

    ShortConv1dStage::Params ref_decode = ref_params;
    ref_decode.input = decode_in.get();
    ref_decode.output = ref_decode_out.get();
    ref_decode.seq_len = 1;
    ShortConv1dStage ref_decode_stage(ref_decode);
    ASSERT_TRUE(ref_decode_stage.execute(ctx.get()));

    const float *padded_decode_data = padded_decode_out->data();
    const float *ref_decode_data = ref_decode_out->data();
    for (int c = 0; c < channels; ++c)
    {
        EXPECT_NEAR(padded_decode_data[c], ref_decode_data[c], 1e-6f)
            << "decode output mismatch at channel " << c;
    }
    for (size_t i = 0; i < ref_state.size(); ++i)
    {
        EXPECT_NEAR(padded_state[i], ref_state[i], 1e-6f)
            << "conv state mismatch at index " << i;
    }

    const float *padded_prefill = padded_out->data();
    for (int i = real_len * channels; i < bucket_len * channels; ++i)
        EXPECT_EQ(padded_prefill[i], 0.0f) << "padded output row must be inert";
}

TEST(Test__GDNKernels, ShortConv_ChunkForwardFromNonZeroStateMatchesSequentialDecode)
{
    const int channels = 19;
    const int kernel_size = 4;
    const int state_len = kernel_size - 1;
    const int prompt_len = 5;
    const int suffix_len = 2;
    const int next_len = 1;
    const int total_len = prompt_len + suffix_len + next_len;

    auto input = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(channels)}, 0.0f, 0.2f, 1401);
    auto weight = makeFP32Random({static_cast<size_t>(channels), static_cast<size_t>(kernel_size)}, 0.0f, 0.06f, 1402);
    auto bias = makeFP32Random({static_cast<size_t>(channels)}, 0.0f, 0.02f, 1403);
    auto prompt_out = makeFP32({static_cast<size_t>(prompt_len), static_cast<size_t>(channels)});
    auto suffix_out = makeFP32({static_cast<size_t>(suffix_len), static_cast<size_t>(channels)});
    auto next_out = makeFP32({static_cast<size_t>(next_len), static_cast<size_t>(channels)});
    auto ref_out = makeFP32({static_cast<size_t>(total_len), static_cast<size_t>(channels)});
    std::vector<float> chunk_state(static_cast<size_t>(channels * state_len), 0.0f);
    std::vector<float> ref_state(static_cast<size_t>(channels * state_len), 0.0f);

    ASSERT_TRUE(g_cpu_conv.forward(
        input->data(), weight->data(), bias->data(),
        prompt_out->mutable_data(), chunk_state.data(),
        prompt_len, channels, kernel_size,
        /*apply_silu=*/true));
    ASSERT_TRUE(g_cpu_conv.forward(
        input->data() + static_cast<size_t>(prompt_len) * channels,
        weight->data(), bias->data(),
        suffix_out->mutable_data(), chunk_state.data(),
        suffix_len, channels, kernel_size,
        /*apply_silu=*/true));
    const int next_row = prompt_len + suffix_len;
    ASSERT_TRUE(g_cpu_conv.forward(
        input->data() + static_cast<size_t>(next_row) * channels,
        weight->data(), bias->data(),
        next_out->mutable_data(), chunk_state.data(),
        next_len, channels, kernel_size,
        /*apply_silu=*/true));

    for (int t = 0; t < total_len; ++t)
    {
        ASSERT_TRUE(g_cpu_conv.forward(
            input->data() + static_cast<size_t>(t) * channels,
            weight->data(), bias->data(),
            ref_out->mutable_data() + static_cast<size_t>(t) * channels,
            ref_state.data(),
            1, channels, kernel_size,
            /*apply_silu=*/true));
    }

    const float *suffix = suffix_out->data();
    const float *next = next_out->data();
    const float *ref = ref_out->data();
    for (int i = 0; i < suffix_len * channels; ++i)
    {
        EXPECT_NEAR(suffix[i], ref[static_cast<size_t>(prompt_len) * channels + i], 1e-6f)
            << "suffix output mismatch at index " << i;
    }
    for (int c = 0; c < channels; ++c)
    {
        EXPECT_NEAR(next[c], ref[static_cast<size_t>(next_row) * channels + c], 1e-6f)
            << "next output mismatch at channel " << c;
    }
    for (size_t i = 0; i < ref_state.size(); ++i)
    {
        EXPECT_NEAR(chunk_state[i], ref_state[i], 1e-6f)
            << "conv state mismatch at index " << i;
    }
}

TEST(Test__GDNKernels, Recurrence_PaddedPrefillStateMatchesUnpaddedDecode)
{
    const int real_len = 5;
    const int bucket_len = 8;
    const int n_heads = 2;
    const int d_k = 4;
    const int d_v = 3;
    const int qk_dim = n_heads * d_k;
    const int v_dim = n_heads * d_v;

    auto fill_sequence = [](std::vector<float> &values, float scale, int real_len, int row_width)
    {
        for (int row = 0; row < static_cast<int>(values.size()) / row_width; ++row)
        {
            for (int col = 0; col < row_width; ++col)
            {
                values[static_cast<size_t>(row * row_width + col)] =
                    row < real_len ? scale * static_cast<float>((row + 1) * (col + 2))
                                   : 50.0f + scale * static_cast<float>(row * row_width + col);
            }
        }
    };

    std::vector<float> Q_bucket(static_cast<size_t>(bucket_len * qk_dim));
    std::vector<float> K_bucket(static_cast<size_t>(bucket_len * qk_dim));
    std::vector<float> V_bucket(static_cast<size_t>(bucket_len * v_dim));
    std::vector<float> alpha_bucket(static_cast<size_t>(bucket_len * n_heads));
    std::vector<float> beta_bucket(static_cast<size_t>(bucket_len * n_heads));
    fill_sequence(Q_bucket, 0.011f, real_len, qk_dim);
    fill_sequence(K_bucket, -0.009f, real_len, qk_dim);
    fill_sequence(V_bucket, 0.013f, real_len, v_dim);
    fill_sequence(alpha_bucket, 0.017f, real_len, n_heads);
    fill_sequence(beta_bucket, -0.015f, real_len, n_heads);

    std::vector<float> Q_real(Q_bucket.begin(), Q_bucket.begin() + real_len * qk_dim);
    std::vector<float> K_real(K_bucket.begin(), K_bucket.begin() + real_len * qk_dim);
    std::vector<float> V_real(V_bucket.begin(), V_bucket.begin() + real_len * v_dim);
    std::vector<float> alpha_real(alpha_bucket.begin(), alpha_bucket.begin() + real_len * n_heads);
    std::vector<float> beta_real(beta_bucket.begin(), beta_bucket.begin() + real_len * n_heads);
    std::vector<float> Q_decode(qk_dim), K_decode(qk_dim), V_decode(v_dim), alpha_decode(n_heads), beta_decode(n_heads);
    for (int i = 0; i < qk_dim; ++i)
    {
        Q_decode[static_cast<size_t>(i)] = 0.02f * static_cast<float>(i + 1);
        K_decode[static_cast<size_t>(i)] = -0.018f * static_cast<float>(i + 2);
    }
    for (int i = 0; i < v_dim; ++i)
        V_decode[static_cast<size_t>(i)] = 0.014f * static_cast<float>(i + 3);
    for (int h = 0; h < n_heads; ++h)
    {
        alpha_decode[static_cast<size_t>(h)] = 0.07f * static_cast<float>(h + 1);
        beta_decode[static_cast<size_t>(h)] = -0.04f * static_cast<float>(h + 1);
    }

    auto A_log = makeFP32Const({static_cast<size_t>(n_heads)}, -0.5f);
    auto dt_bias = makeFP32Const({static_cast<size_t>(n_heads)}, 0.1f);
    auto padded_q = makeFP32({static_cast<size_t>(bucket_len), static_cast<size_t>(qk_dim)}, Q_bucket.data());
    auto padded_k = makeFP32({static_cast<size_t>(bucket_len), static_cast<size_t>(qk_dim)}, K_bucket.data());
    auto padded_v = makeFP32({static_cast<size_t>(bucket_len), static_cast<size_t>(v_dim)}, V_bucket.data());
    auto padded_alpha = makeFP32({static_cast<size_t>(bucket_len), static_cast<size_t>(n_heads)}, alpha_bucket.data());
    auto padded_beta = makeFP32({static_cast<size_t>(bucket_len), static_cast<size_t>(n_heads)}, beta_bucket.data());
    auto padded_out = makeFP32({static_cast<size_t>(bucket_len), static_cast<size_t>(v_dim)});
    auto real_q = makeFP32({static_cast<size_t>(real_len), static_cast<size_t>(qk_dim)}, Q_real.data());
    auto real_k = makeFP32({static_cast<size_t>(real_len), static_cast<size_t>(qk_dim)}, K_real.data());
    auto real_v = makeFP32({static_cast<size_t>(real_len), static_cast<size_t>(v_dim)}, V_real.data());
    auto real_alpha = makeFP32({static_cast<size_t>(real_len), static_cast<size_t>(n_heads)}, alpha_real.data());
    auto real_beta = makeFP32({static_cast<size_t>(real_len), static_cast<size_t>(n_heads)}, beta_real.data());
    auto real_out = makeFP32({static_cast<size_t>(real_len), static_cast<size_t>(v_dim)});
    auto decode_q = makeFP32({1, static_cast<size_t>(qk_dim)}, Q_decode.data());
    auto decode_k = makeFP32({1, static_cast<size_t>(qk_dim)}, K_decode.data());
    auto decode_v = makeFP32({1, static_cast<size_t>(v_dim)}, V_decode.data());
    auto decode_alpha = makeFP32({1, static_cast<size_t>(n_heads)}, alpha_decode.data());
    auto decode_beta = makeFP32({1, static_cast<size_t>(n_heads)}, beta_decode.data());
    auto padded_decode_out = makeFP32({1, static_cast<size_t>(v_dim)});
    auto ref_decode_out = makeFP32({1, static_cast<size_t>(v_dim)});
    std::vector<float> padded_state(CPUGDNStateLayout(n_heads,d_k,d_v).floats(), 0.0f);
    std::vector<float> ref_state(CPUGDNStateLayout(n_heads,d_k,d_v).floats(), 0.0f);
    auto ctx = makeCPUContext();

    GDNRecurrenceStage::Params padded_params;
    padded_params.device_id = DeviceId::cpu();
    padded_params.Q = padded_q.get();
    padded_params.K = padded_k.get();
    padded_params.V = padded_v.get();
    padded_params.alpha = padded_alpha.get();
    padded_params.beta = padded_beta.get();
    padded_params.A_log = A_log.get();
    padded_params.dt_bias = dt_bias.get();
    padded_params.output = padded_out.get();
    padded_params.recurrence_state = padded_state.data();
    padded_params.seq_len = bucket_len;
    padded_params.n_heads = n_heads;
    padded_params.d_k = d_k;
    padded_params.d_v = d_v;
    padded_params.chunk_size = 64;
    padded_params.kernel = &g_cpu_gdn;
    GDNRecurrenceStage padded_stage(padded_params);
    IComputeStage::PrefillReplayParams replay;
    replay.real_seq_len = real_len;
    replay.bucket_seq_len = bucket_len;
    padded_stage.updatePrefillReplayParams(replay);
    ASSERT_TRUE(padded_stage.execute(ctx.get()));

    GDNRecurrenceStage::Params ref_params = padded_params;
    ref_params.Q = real_q.get();
    ref_params.K = real_k.get();
    ref_params.V = real_v.get();
    ref_params.alpha = real_alpha.get();
    ref_params.beta = real_beta.get();
    ref_params.output = real_out.get();
    ref_params.recurrence_state = ref_state.data();
    ref_params.seq_len = real_len;
    GDNRecurrenceStage ref_stage(ref_params);
    ASSERT_TRUE(ref_stage.execute(ctx.get()));

    GDNRecurrenceStage::Params padded_decode = padded_params;
    padded_decode.Q = decode_q.get();
    padded_decode.K = decode_k.get();
    padded_decode.V = decode_v.get();
    padded_decode.alpha = decode_alpha.get();
    padded_decode.beta = decode_beta.get();
    padded_decode.output = padded_decode_out.get();
    padded_decode.seq_len = 1;
    GDNRecurrenceStage padded_decode_stage(padded_decode);
    ASSERT_TRUE(padded_decode_stage.execute(ctx.get()));

    GDNRecurrenceStage::Params ref_decode = padded_decode;
    ref_decode.output = ref_decode_out.get();
    ref_decode.recurrence_state = ref_state.data();
    GDNRecurrenceStage ref_decode_stage(ref_decode);
    ASSERT_TRUE(ref_decode_stage.execute(ctx.get()));

    const float *padded_decode_data = padded_decode_out->data();
    const float *ref_decode_data = ref_decode_out->data();
    for (int i = 0; i < v_dim; ++i)
    {
        EXPECT_NEAR(padded_decode_data[i], ref_decode_data[i], 1e-5f)
            << "decode output mismatch at column " << i;
    }
    for (size_t i = 0; i < ref_state.size(); ++i)
    {
        EXPECT_NEAR(padded_state[i], ref_state[i], 1e-5f)
            << "recurrence state mismatch at index " << i;
    }

    const float *padded_prefill = padded_out->data();
    for (int i = real_len * v_dim; i < bucket_len * v_dim; ++i)
        EXPECT_EQ(padded_prefill[i], 0.0f) << "padded recurrence output row must be inert";
}

#ifdef HAVE_ROCM
TEST(Test__GDNKernels, ROCmMergedQKVDeinterleaveUsesModularQKTiling)
{
    int device_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
    if (device_count <= 0)
        GTEST_SKIP() << "No ROCm device available";

    const DeviceId device = DeviceId::rocm(0);
    ASSERT_EQ(hipSetDevice(0), hipSuccess);

    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
    struct StreamGuard
    {
        hipStream_t stream = nullptr;
        ~StreamGuard()
        {
            if (stream)
                (void)hipStreamDestroy(stream);
        }
    } stream_guard{stream};

    constexpr int seq_len = 1;
    constexpr int n_k_heads = 2;
    constexpr int n_v_heads = 6;
    constexpr int d_k = 2;
    constexpr int d_v = 2;
    constexpr int q_src_dim = n_k_heads * d_k;
    constexpr int k_src_dim = n_k_heads * d_k;
    constexpr int v_dim = n_v_heads * d_v;
    constexpr int qkv_cols = q_src_dim + k_src_dim + v_dim;
    constexpr int q_dst_dim = n_v_heads * d_k;
    constexpr int k_dst_dim = n_v_heads * d_k;
    constexpr int scratch_elems = q_dst_dim + k_dst_dim + v_dim;

    std::vector<float> merged_host(static_cast<size_t>(qkv_cols), 0.0f);
    // Q heads: [10, 11], [20, 21]
    merged_host[0] = 10.0f;
    merged_host[1] = 11.0f;
    merged_host[2] = 20.0f;
    merged_host[3] = 21.0f;
    // K heads: [30, 31], [40, 41]
    merged_host[4] = 30.0f;
    merged_host[5] = 31.0f;
    merged_host[6] = 40.0f;
    merged_host[7] = 41.0f;
    for (int i = 0; i < v_dim; ++i)
        merged_host[static_cast<size_t>(q_src_dim + k_src_dim + i)] = 100.0f + static_cast<float>(i);

    auto merged = makeFP32({seq_len, qkv_cols}, merged_host.data());
    auto scratch = makeFP32({static_cast<size_t>(scratch_elems)});
    ASSERT_TRUE(merged->ensureOnDevice(device, stream));
    ASSERT_TRUE(scratch->allocateOnDevice(device, stream));

    auto *d_merged = static_cast<const float *>(merged->gpu_data_ptr());
    auto *d_scratch = static_cast<float *>(scratch->gpu_data_ptr());
    ASSERT_NE(d_merged, nullptr);
    ASSERT_NE(d_scratch, nullptr);

    ROCmGatedDeltaNet kernel(0);
    kernel.setGPUStream(stream);
    kernel.bindDeinterleaveWorkspace(d_scratch, scratch_elems);

    float *d_q = nullptr;
    float *d_k_out = nullptr;
    float *d_v_out = nullptr;
    ASSERT_TRUE(kernel.deinterleave_qkv_device(
        d_merged, d_q, d_k_out, d_v_out,
        DeviceRequestRowRanges::fullyActive(seq_len), n_k_heads, n_v_heads, d_k, d_v,
        /*global_v_head_offset=*/0));
    ASSERT_EQ(d_q, d_scratch);
    ASSERT_EQ(d_k_out, d_scratch + q_dst_dim);
    ASSERT_EQ(d_v_out, d_scratch + q_dst_dim + k_dst_dim);

    TransferEngine::publishDeviceWrite(scratch, device, stream);
    ASSERT_TRUE(scratch->ensureOnHost(stream));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    const std::vector<float> expected_q = {
        10.0f, 11.0f,
        20.0f, 21.0f,
        10.0f, 11.0f,
        20.0f, 21.0f,
        10.0f, 11.0f,
        20.0f, 21.0f,
    };
    const std::vector<float> expected_k = {
        30.0f, 31.0f,
        40.0f, 41.0f,
        30.0f, 31.0f,
        40.0f, 41.0f,
        30.0f, 31.0f,
        40.0f, 41.0f,
    };

    const float *data = scratch->data();
    for (size_t i = 0; i < expected_q.size(); ++i)
        EXPECT_FLOAT_EQ(data[i], expected_q[i]) << "Q modular tiling mismatch at " << i;
    for (size_t i = 0; i < expected_k.size(); ++i)
        EXPECT_FLOAT_EQ(data[static_cast<size_t>(q_dst_dim) + i], expected_k[i])
            << "K modular tiling mismatch at " << i;
    for (int i = 0; i < v_dim; ++i)
        EXPECT_FLOAT_EQ(data[static_cast<size_t>(q_dst_dim + k_dst_dim + i)],
                        100.0f + static_cast<float>(i))
            << "V straight-copy mismatch at " << i;
}

TEST(Test__GDNKernels, ROCmSequentialDecodeMatchesCPUReferenceQwen36Shape)
{
    int device_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
    if (device_count <= 0)
        GTEST_SKIP() << "No ROCm device available";

    const DeviceId device = DeviceId::rocm(0);
    ASSERT_EQ(hipSetDevice(0), hipSuccess);

    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
    struct StreamGuard
    {
        hipStream_t stream = nullptr;
        ~StreamGuard()
        {
            if (stream)
                (void)hipStreamDestroy(stream);
        }
    } stream_guard{stream};

    const int seq_len = 4;
    const int n_heads = 16;
    const int d_k = 128;
    const int d_v = 128;
    const int qk_stride = n_heads * d_k;
    const int v_stride = n_heads * d_v;
    const size_t state_elems = static_cast<size_t>(n_heads) * d_k * d_v;

    auto Q = makeFP32Random({static_cast<size_t>(seq_len), static_cast<size_t>(qk_stride)}, 0.0f, 0.08f, 1901);
    auto K = makeFP32Random({static_cast<size_t>(seq_len), static_cast<size_t>(qk_stride)}, 0.0f, 0.08f, 1902);
    auto V = makeFP32Random({static_cast<size_t>(seq_len), static_cast<size_t>(v_stride)}, 0.0f, 0.08f, 1903);
    auto alpha = makeFP32Random({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads)}, -0.2f, 0.25f, 1904);
    auto beta = makeFP32Random({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads)}, 0.0f, 0.25f, 1905);
    auto A_log = makeFP32Const({static_cast<size_t>(n_heads)}, -0.5f);
    auto dt_bias = makeFP32Const({static_cast<size_t>(n_heads)}, 0.1f);
    auto output = makeFP32({static_cast<size_t>(seq_len), static_cast<size_t>(v_stride)});

    GDNReferenceResult reference;
    ASSERT_TRUE(computeCPUSequentialGDNReference(
        *Q, *K, *V, *alpha, *beta, *A_log, *dt_bias,
        seq_len, n_heads, d_k, d_v,
        /*use_qk_l2norm=*/true,
        reference));

    ASSERT_TRUE(Q->ensureOnDevice(device, stream));
    ASSERT_TRUE(K->ensureOnDevice(device, stream));
    ASSERT_TRUE(V->ensureOnDevice(device, stream));
    ASSERT_TRUE(alpha->ensureOnDevice(device, stream));
    ASSERT_TRUE(beta->ensureOnDevice(device, stream));
    ASSERT_TRUE(A_log->ensureOnDevice(device, stream));
    ASSERT_TRUE(dt_bias->ensureOnDevice(device, stream));
    ASSERT_TRUE(output->allocateOnDevice(device, stream));

    auto *d_Q = static_cast<const float *>(Q->gpu_data_ptr());
    auto *d_K = static_cast<const float *>(K->gpu_data_ptr());
    auto *d_V = static_cast<const float *>(V->gpu_data_ptr());
    auto *d_alpha = static_cast<const float *>(alpha->gpu_data_ptr());
    auto *d_beta = static_cast<const float *>(beta->gpu_data_ptr());
    auto *d_A_log = static_cast<const float *>(A_log->gpu_data_ptr());
    auto *d_dt_bias = static_cast<const float *>(dt_bias->gpu_data_ptr());
    auto *d_output = static_cast<float *>(output->gpu_data_ptr());

    ASSERT_NE(d_Q, nullptr);
    ASSERT_NE(d_K, nullptr);
    ASSERT_NE(d_V, nullptr);
    ASSERT_NE(d_alpha, nullptr);
    ASSERT_NE(d_beta, nullptr);
    ASSERT_NE(d_A_log, nullptr);
    ASSERT_NE(d_dt_bias, nullptr);
    ASSERT_NE(d_output, nullptr);

    ROCmGatedDeltaNet kernel(0);
    kernel.setGPUStream(stream);
    ScopedROCmKernelState kernel_state(kernel, state_elems, stream);
    for (int t = 0; t < seq_len; ++t)
    {
        ASSERT_TRUE(kernel.recurrent_step(
            d_Q + static_cast<size_t>(t) * qk_stride,
            d_K + static_cast<size_t>(t) * qk_stride,
            d_V + static_cast<size_t>(t) * v_stride,
            d_alpha + static_cast<size_t>(t) * n_heads,
            d_beta + static_cast<size_t>(t) * n_heads,
            d_A_log,
            d_dt_bias,
            d_output + static_cast<size_t>(t) * v_stride,
            nullptr,
            n_heads, d_k, d_v,
            /*use_qk_l2norm=*/true));
    }

    TransferEngine::publishDeviceWrite(output, device, stream);
    ASSERT_TRUE(output->ensureOnHost(stream));
    std::vector<float> device_state(state_elems, 0.0f);
    ASSERT_TRUE(kernel.exportState(device_state.data(), nullptr, stream));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    const float *out_data = output->data();
    std::vector<float> device_output(out_data, out_data + static_cast<size_t>(seq_len) * v_stride);
    expectVectorsNear(device_output, reference.output, "ROCm GDN sequential output", 5e-4f, 5e-4);
    expectVectorsNear(device_state, materializeCPUGDNTestState(reference.state,n_heads,d_k,d_v), "ROCm GDN sequential state", 5e-4f, 5e-4);
}

TEST(Test__GDNKernels, ROCmPrefillThenDecodeMatchesCPUReferenceQwen36DenseShape)
{
    int device_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
    if (device_count <= 0)
        GTEST_SKIP() << "No ROCm device available";

    const DeviceId device = DeviceId::rocm(0);
    ASSERT_EQ(hipSetDevice(0), hipSuccess);

    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
    struct StreamGuard
    {
        hipStream_t stream = nullptr;
        ~StreamGuard()
        {
            if (stream)
                (void)hipStreamDestroy(stream);
        }
    } stream_guard{stream};

    const int prefill_len = 9;
    const int decode_len = 3;
    const int total_len = prefill_len + decode_len;
    const int n_heads = 48;
    const int d_k = 128;
    const int d_v = 128;
    const int qk_stride = n_heads * d_k;
    const int v_stride = n_heads * d_v;
    const size_t output_elems =
        static_cast<size_t>(total_len) * static_cast<size_t>(v_stride);
    const size_t state_elems = static_cast<size_t>(n_heads) * d_k * d_v;

    auto Q = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(qk_stride)}, 0.0f, 0.08f, 2901);
    auto K = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(qk_stride)}, 0.0f, 0.08f, 2902);
    auto V = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(v_stride)}, 0.0f, 0.08f, 2903);
    auto alpha = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads)}, -0.2f, 0.25f, 2904);
    auto beta = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads)}, 0.0f, 0.25f, 2905);
    auto A_log = makeFP32Const({static_cast<size_t>(n_heads)}, -0.5f);
    auto dt_bias = makeFP32Const({static_cast<size_t>(n_heads)}, 0.1f);
    auto output = makeFP32({static_cast<size_t>(total_len), static_cast<size_t>(v_stride)});

    GDNReferenceResult reference;
    ASSERT_TRUE(computeCPUSequentialGDNReference(
        *Q, *K, *V, *alpha, *beta, *A_log, *dt_bias,
        total_len, n_heads, d_k, d_v,
        /*use_qk_l2norm=*/true,
        reference));

    ASSERT_TRUE(Q->ensureOnDevice(device, stream));
    ASSERT_TRUE(K->ensureOnDevice(device, stream));
    ASSERT_TRUE(V->ensureOnDevice(device, stream));
    ASSERT_TRUE(alpha->ensureOnDevice(device, stream));
    ASSERT_TRUE(beta->ensureOnDevice(device, stream));
    ASSERT_TRUE(A_log->ensureOnDevice(device, stream));
    ASSERT_TRUE(dt_bias->ensureOnDevice(device, stream));
    ASSERT_TRUE(output->allocateOnDevice(device, stream));

    auto *d_Q = static_cast<const float *>(Q->gpu_data_ptr());
    auto *d_K = static_cast<const float *>(K->gpu_data_ptr());
    auto *d_V = static_cast<const float *>(V->gpu_data_ptr());
    auto *d_alpha = static_cast<const float *>(alpha->gpu_data_ptr());
    auto *d_beta = static_cast<const float *>(beta->gpu_data_ptr());
    auto *d_A_log = static_cast<const float *>(A_log->gpu_data_ptr());
    auto *d_dt_bias = static_cast<const float *>(dt_bias->gpu_data_ptr());
    auto *d_output = static_cast<float *>(output->gpu_data_ptr());

    ASSERT_NE(d_Q, nullptr);
    ASSERT_NE(d_K, nullptr);
    ASSERT_NE(d_V, nullptr);
    ASSERT_NE(d_alpha, nullptr);
    ASSERT_NE(d_beta, nullptr);
    ASSERT_NE(d_A_log, nullptr);
    ASSERT_NE(d_dt_bias, nullptr);
    ASSERT_NE(d_output, nullptr);

    ROCmGatedDeltaNet kernel(0);
    kernel.setGPUStream(stream);
    ScopedROCmKernelState kernel_state(kernel, state_elems, stream);
    ASSERT_TRUE(kernel.chunk_forward(
        d_Q, d_K, d_V, d_alpha, d_beta, d_A_log, d_dt_bias,
        d_output, nullptr,
        prefill_len, n_heads, d_k, d_v,
        /*chunk_size=*/64, /*use_qk_l2norm=*/true));
    for (int t = prefill_len; t < total_len; ++t)
    {
        ASSERT_TRUE(kernel.recurrent_step(
            d_Q + static_cast<size_t>(t) * qk_stride,
            d_K + static_cast<size_t>(t) * qk_stride,
            d_V + static_cast<size_t>(t) * v_stride,
            d_alpha + static_cast<size_t>(t) * n_heads,
            d_beta + static_cast<size_t>(t) * n_heads,
            d_A_log,
            d_dt_bias,
            d_output + static_cast<size_t>(t) * v_stride,
            nullptr,
            n_heads, d_k, d_v,
            /*use_qk_l2norm=*/true));
    }

    TransferEngine::publishDeviceWrite(output, device, stream);
    ASSERT_TRUE(output->ensureOnHost(stream));
    std::vector<float> device_state(state_elems, 0.0f);
    ASSERT_TRUE(kernel.exportState(device_state.data(), nullptr, stream));
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    const float *out_data = output->data();
    std::vector<float> device_output(out_data, out_data + output_elems);
    expectVectorsNear(device_output, reference.output, "ROCm GDN prefill+decode output Qwen3.6 dense shape", 7e-4f, 7e-4);
    expectVectorsNear(device_state, materializeCPUGDNTestState(reference.state,n_heads,d_k,d_v), "ROCm GDN prefill+decode state Qwen3.6 dense shape", 7e-4f, 7e-4);
}

TEST(Test__GDNKernels, ROCmPrefillMatchesSequentialDecodeQwen35Shape)
{
    int device_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
    if (device_count <= 0)
        GTEST_SKIP() << "No ROCm device available";

    const DeviceId device = DeviceId::rocm(0);
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    ScopedROCmIntegrationStream stream;

    const int n_heads = 16;
    const int d_k = 128;
    const int d_v = 128;
    const int prefill_len = 37;
    const int total_len = prefill_len + 1;
    const size_t qk_elems = static_cast<size_t>(total_len) * n_heads * d_k;
    const size_t v_elems = static_cast<size_t>(total_len) * n_heads * d_v;
    const size_t gate_elems = static_cast<size_t>(total_len) * n_heads;
    const size_t output_elems = static_cast<size_t>(total_len) * n_heads * d_v;
    const size_t state_elems =
        static_cast<size_t>(n_heads) * d_k * d_v;

    // Use production head dimensions with deterministic small-magnitude inputs
    // so the ROCm prefill recurrence can be compared against decode exactly.
    auto Q = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads * d_k)}, 0.0f, 0.03f, 1101);
    auto K = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads * d_k)}, 0.0f, 0.03f, 1102);
    auto V = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads * d_v)}, 0.0f, 0.03f, 1103);
    auto alpha = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads)}, -0.15f, 0.2f, 1104);
    auto beta = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads)}, 0.0f, 0.2f, 1105);
    auto A_log = makeFP32Const({static_cast<size_t>(n_heads)}, -0.5f);
    auto dt_bias = makeFP32Const({static_cast<size_t>(n_heads)}, 0.1f);
    auto prefill_out = makeFP32({static_cast<size_t>(total_len), static_cast<size_t>(n_heads * d_v)});
    auto decode_out = makeFP32({static_cast<size_t>(total_len), static_cast<size_t>(n_heads * d_v)});

    ASSERT_EQ(Q->numel(), qk_elems);
    ASSERT_EQ(K->numel(), qk_elems);
    ASSERT_EQ(V->numel(), v_elems);
    ASSERT_EQ(alpha->numel(), gate_elems);
    ASSERT_EQ(beta->numel(), gate_elems);
    ASSERT_EQ(prefill_out->numel(), output_elems);
    ASSERT_EQ(decode_out->numel(), output_elems);

    // Directly exercise the ROCm kernel implementation, bypassing stage
    // orchestration so this test only covers recurrence state compatibility.
    ASSERT_TRUE(Q->ensureOnDevice(device));
    ASSERT_TRUE(K->ensureOnDevice(device));
    ASSERT_TRUE(V->ensureOnDevice(device));
    ASSERT_TRUE(alpha->ensureOnDevice(device));
    ASSERT_TRUE(beta->ensureOnDevice(device));
    ASSERT_TRUE(A_log->ensureOnDevice(device));
    ASSERT_TRUE(dt_bias->ensureOnDevice(device));
    ASSERT_TRUE(prefill_out->allocateOnDevice(device));
    ASSERT_TRUE(decode_out->allocateOnDevice(device));

    auto *d_Q = static_cast<const float *>(Q->gpu_data_ptr());
    auto *d_K = static_cast<const float *>(K->gpu_data_ptr());
    auto *d_V = static_cast<const float *>(V->gpu_data_ptr());
    auto *d_alpha = static_cast<const float *>(alpha->gpu_data_ptr());
    auto *d_beta = static_cast<const float *>(beta->gpu_data_ptr());
    auto *d_A_log = static_cast<const float *>(A_log->gpu_data_ptr());
    auto *d_dt_bias = static_cast<const float *>(dt_bias->gpu_data_ptr());
    auto *d_prefill = static_cast<float *>(prefill_out->gpu_data_ptr());
    auto *d_decode = static_cast<float *>(decode_out->gpu_data_ptr());

    ASSERT_NE(d_Q, nullptr);
    ASSERT_NE(d_K, nullptr);
    ASSERT_NE(d_V, nullptr);
    ASSERT_NE(d_alpha, nullptr);
    ASSERT_NE(d_beta, nullptr);
    ASSERT_NE(d_A_log, nullptr);
    ASSERT_NE(d_dt_bias, nullptr);
    ASSERT_NE(d_prefill, nullptr);
    ASSERT_NE(d_decode, nullptr);

    // Path 1: prefill the prompt history, then decode one more token using the
    // same ROCm kernel instance. This locks down the hidden GPU recurrence
    // state that production decode consumes after prefill.
    ROCmGatedDeltaNet prefill_kernel(0);
    prefill_kernel.setGPUStream(stream.get());
    ScopedROCmKernelState prefill_state(
        prefill_kernel, state_elems, stream.get());
    ASSERT_TRUE(prefill_kernel.chunk_forward(
        d_Q, d_K, d_V, d_alpha, d_beta, d_A_log, d_dt_bias,
        d_prefill, nullptr, prefill_len, n_heads, d_k, d_v,
        /*chunk_size=*/64, /*use_qk_l2norm=*/true));
    const int qk_stride = n_heads * d_k;
    const int v_stride = n_heads * d_v;
    ASSERT_TRUE(prefill_kernel.recurrent_step(
        d_Q + static_cast<size_t>(prefill_len) * qk_stride,
        d_K + static_cast<size_t>(prefill_len) * qk_stride,
        d_V + static_cast<size_t>(prefill_len) * v_stride,
        d_alpha + static_cast<size_t>(prefill_len) * n_heads,
        d_beta + static_cast<size_t>(prefill_len) * n_heads,
        d_A_log,
        d_dt_bias,
        d_prefill + static_cast<size_t>(prefill_len) * v_stride,
        nullptr,
        n_heads, d_k, d_v,
        /*use_qk_l2norm=*/true));

    // Path 2: independent decode kernel receives every token one at a time.
    // Its outputs should match both the prefill history and the first decode
    // token if prefill state writeback has the same semantics as recurrent_step().
    ROCmGatedDeltaNet decode_kernel(0);
    decode_kernel.setGPUStream(stream.get());
    ScopedROCmKernelState decode_state(
        decode_kernel, state_elems, stream.get());
    for (int t = 0; t < total_len; ++t)
    {
        ASSERT_TRUE(decode_kernel.recurrent_step(
            d_Q + static_cast<size_t>(t) * qk_stride,
            d_K + static_cast<size_t>(t) * qk_stride,
            d_V + static_cast<size_t>(t) * v_stride,
            d_alpha + static_cast<size_t>(t) * n_heads,
            d_beta + static_cast<size_t>(t) * n_heads,
            d_A_log,
            d_dt_bias,
            d_decode + static_cast<size_t>(t) * v_stride,
            nullptr,
            n_heads, d_k, d_v,
            /*use_qk_l2norm=*/true));
    }

    TransferEngine::publishDeviceWrite(prefill_out, device, stream.get());
    TransferEngine::publishDeviceWrite(decode_out, device, stream.get());
    ASSERT_TRUE(prefill_out->ensureOnHost(stream.get()));
    ASSERT_TRUE(decode_out->ensureOnHost(stream.get()));
    ASSERT_EQ(hipStreamSynchronize(stream.get()), hipSuccess);

    // Compare both an absolute bound and a relative norm so a localized state
    // mismatch and a broad scale drift both fail loudly.
    const float *prefill = prefill_out->data();
    const float *decode = decode_out->data();
    float max_abs_diff = 0.0f;
    double sum_sq_diff = 0.0;
    double sum_sq_ref = 0.0;
    for (size_t i = 0; i < output_elems; ++i)
    {
        const float diff = std::abs(prefill[i] - decode[i]);
        max_abs_diff = std::max(max_abs_diff, diff);
        sum_sq_diff += static_cast<double>(diff) * diff;
        sum_sq_ref += static_cast<double>(decode[i]) * decode[i];
    }

    const double rel_l2 = std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-30));
    EXPECT_LT(max_abs_diff, 2e-4f) << "ROCm GDN prefill must match recurrent decode at Qwen35 shape";
    EXPECT_LT(rel_l2, 1e-4) << "ROCm GDN prefill must produce decode-compatible recurrent state";
}

TEST(Test__GDNKernels, ROCmChunkForwardFromNonZeroStateMatchesSequentialDecodeQwen35Shape)
{
    int device_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
    if (device_count <= 0)
        GTEST_SKIP() << "No ROCm device available";

    const DeviceId device = DeviceId::rocm(0);
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    ScopedROCmIntegrationStream stream;

    const int n_heads = 16;
    const int d_k = 128;
    const int d_v = 128;
    const int prompt_len = 11;
    const int suffix_len = 2;
    const int next_len = 1;
    const int total_len = prompt_len + suffix_len + next_len;
    const int qk_stride = n_heads * d_k;
    const int v_stride = n_heads * d_v;
    const size_t qk_elems = static_cast<size_t>(total_len) * qk_stride;
    const size_t v_elems = static_cast<size_t>(total_len) * v_stride;
    const size_t gate_elems = static_cast<size_t>(total_len) * n_heads;
    const size_t state_elems =
        static_cast<size_t>(n_heads) * d_k * d_v;

    auto Q = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(qk_stride)}, 0.0f, 0.03f, 1301);
    auto K = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(qk_stride)}, 0.0f, 0.03f, 1302);
    auto V = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(v_stride)}, 0.0f, 0.03f, 1303);
    auto alpha = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads)}, -0.15f, 0.2f, 1304);
    auto beta = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads)}, 0.0f, 0.2f, 1305);
    auto A_log = makeFP32Const({static_cast<size_t>(n_heads)}, -0.5f);
    auto dt_bias = makeFP32Const({static_cast<size_t>(n_heads)}, 0.1f);
    auto prompt_out = makeFP32({static_cast<size_t>(prompt_len), static_cast<size_t>(v_stride)});
    auto suffix_out = makeFP32({static_cast<size_t>(suffix_len), static_cast<size_t>(v_stride)});
    auto next_out = makeFP32({static_cast<size_t>(next_len), static_cast<size_t>(v_stride)});
    auto ref_out = makeFP32({static_cast<size_t>(total_len), static_cast<size_t>(v_stride)});

    ASSERT_EQ(Q->numel(), qk_elems);
    ASSERT_EQ(K->numel(), qk_elems);
    ASSERT_EQ(V->numel(), v_elems);
    ASSERT_EQ(alpha->numel(), gate_elems);
    ASSERT_EQ(beta->numel(), gate_elems);

    ASSERT_TRUE(Q->ensureOnDevice(device));
    ASSERT_TRUE(K->ensureOnDevice(device));
    ASSERT_TRUE(V->ensureOnDevice(device));
    ASSERT_TRUE(alpha->ensureOnDevice(device));
    ASSERT_TRUE(beta->ensureOnDevice(device));
    ASSERT_TRUE(A_log->ensureOnDevice(device));
    ASSERT_TRUE(dt_bias->ensureOnDevice(device));
    ASSERT_TRUE(prompt_out->allocateOnDevice(device));
    ASSERT_TRUE(suffix_out->allocateOnDevice(device));
    ASSERT_TRUE(next_out->allocateOnDevice(device));
    ASSERT_TRUE(ref_out->allocateOnDevice(device));

    auto *d_Q = static_cast<const float *>(Q->gpu_data_ptr());
    auto *d_K = static_cast<const float *>(K->gpu_data_ptr());
    auto *d_V = static_cast<const float *>(V->gpu_data_ptr());
    auto *d_alpha = static_cast<const float *>(alpha->gpu_data_ptr());
    auto *d_beta = static_cast<const float *>(beta->gpu_data_ptr());
    auto *d_A_log = static_cast<const float *>(A_log->gpu_data_ptr());
    auto *d_dt_bias = static_cast<const float *>(dt_bias->gpu_data_ptr());
    auto *d_prompt = static_cast<float *>(prompt_out->gpu_data_ptr());
    auto *d_suffix = static_cast<float *>(suffix_out->gpu_data_ptr());
    auto *d_next = static_cast<float *>(next_out->gpu_data_ptr());
    auto *d_ref = static_cast<float *>(ref_out->gpu_data_ptr());

    ASSERT_NE(d_Q, nullptr);
    ASSERT_NE(d_K, nullptr);
    ASSERT_NE(d_V, nullptr);
    ASSERT_NE(d_alpha, nullptr);
    ASSERT_NE(d_beta, nullptr);
    ASSERT_NE(d_A_log, nullptr);
    ASSERT_NE(d_dt_bias, nullptr);
    ASSERT_NE(d_prompt, nullptr);
    ASSERT_NE(d_suffix, nullptr);
    ASSERT_NE(d_next, nullptr);
    ASSERT_NE(d_ref, nullptr);

    ROCmGatedDeltaNet chunk_kernel(0);
    chunk_kernel.setGPUStream(stream.get());
    ScopedROCmKernelState chunk_state(
        chunk_kernel, state_elems, stream.get());
    ASSERT_TRUE(chunk_kernel.chunk_forward(
        d_Q, d_K, d_V, d_alpha, d_beta, d_A_log, d_dt_bias,
        d_prompt, nullptr, prompt_len, n_heads, d_k, d_v,
        /*chunk_size=*/64, /*use_qk_l2norm=*/true));
    ASSERT_TRUE(chunk_kernel.chunk_forward(
        d_Q + static_cast<size_t>(prompt_len) * qk_stride,
        d_K + static_cast<size_t>(prompt_len) * qk_stride,
        d_V + static_cast<size_t>(prompt_len) * v_stride,
        d_alpha + static_cast<size_t>(prompt_len) * n_heads,
        d_beta + static_cast<size_t>(prompt_len) * n_heads,
        d_A_log, d_dt_bias,
        d_suffix, nullptr, suffix_len, n_heads, d_k, d_v,
        /*chunk_size=*/64, /*use_qk_l2norm=*/true));
    const int next_row = prompt_len + suffix_len;
    ASSERT_TRUE(chunk_kernel.recurrent_step(
        d_Q + static_cast<size_t>(next_row) * qk_stride,
        d_K + static_cast<size_t>(next_row) * qk_stride,
        d_V + static_cast<size_t>(next_row) * v_stride,
        d_alpha + static_cast<size_t>(next_row) * n_heads,
        d_beta + static_cast<size_t>(next_row) * n_heads,
        d_A_log, d_dt_bias,
        d_next, nullptr,
        n_heads, d_k, d_v,
        /*use_qk_l2norm=*/true));

    ROCmGatedDeltaNet ref_kernel(0);
    ref_kernel.setGPUStream(stream.get());
    ScopedROCmKernelState ref_state(
        ref_kernel, state_elems, stream.get());
    for (int t = 0; t < total_len; ++t)
    {
        ASSERT_TRUE(ref_kernel.recurrent_step(
            d_Q + static_cast<size_t>(t) * qk_stride,
            d_K + static_cast<size_t>(t) * qk_stride,
            d_V + static_cast<size_t>(t) * v_stride,
            d_alpha + static_cast<size_t>(t) * n_heads,
            d_beta + static_cast<size_t>(t) * n_heads,
            d_A_log, d_dt_bias,
            d_ref + static_cast<size_t>(t) * v_stride,
            nullptr,
            n_heads, d_k, d_v,
            /*use_qk_l2norm=*/true));
    }

    TransferEngine::publishDeviceWrite(suffix_out, device, stream.get());
    TransferEngine::publishDeviceWrite(next_out, device, stream.get());
    TransferEngine::publishDeviceWrite(ref_out, device, stream.get());
    ASSERT_TRUE(suffix_out->ensureOnHost(stream.get()));
    ASSERT_TRUE(next_out->ensureOnHost(stream.get()));
    ASSERT_TRUE(ref_out->ensureOnHost(stream.get()));
    ASSERT_EQ(hipStreamSynchronize(stream.get()), hipSuccess);

    const float *suffix = suffix_out->data();
    const float *next = next_out->data();
    const float *ref = ref_out->data();

    float max_abs_diff = 0.0f;
    double sum_sq_diff = 0.0;
    double sum_sq_ref = 0.0;
    for (int i = 0; i < suffix_len * v_stride; ++i)
    {
        const float expected = ref[static_cast<size_t>(prompt_len) * v_stride + i];
        const float diff = std::abs(suffix[i] - expected);
        max_abs_diff = std::max(max_abs_diff, diff);
        sum_sq_diff += static_cast<double>(diff) * diff;
        sum_sq_ref += static_cast<double>(expected) * expected;
    }
    for (int i = 0; i < v_stride; ++i)
    {
        const float expected = ref[static_cast<size_t>(next_row) * v_stride + i];
        const float diff = std::abs(next[i] - expected);
        max_abs_diff = std::max(max_abs_diff, diff);
        sum_sq_diff += static_cast<double>(diff) * diff;
        sum_sq_ref += static_cast<double>(expected) * expected;
    }

    const double rel_l2 = std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-30));
    EXPECT_LT(max_abs_diff, 2e-4f) << "ROCm GDN suffix chunk from nonzero state must match sequential decode";
    EXPECT_LT(rel_l2, 1e-4) << "ROCm GDN suffix chunk from nonzero state must preserve decode-compatible state";
}

TEST(Test__GDNKernels, ROCmPaddedGDNRealLengthStateMatchesUnpaddedDecodeAcrossReplayLengths)
{
    int device_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
    if (device_count <= 0)
        GTEST_SKIP() << "No ROCm device available";

    const DeviceId device = DeviceId::rocm(0);
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    ScopedROCmIntegrationStream stream;

    const int n_heads = 16;
    const int d_k = 128;
    const int d_v = 128;
    const int bucket_len = 41;
    const int decode_row = bucket_len;
    const int total_len = bucket_len + 1;
    const int qk_stride = n_heads * d_k;
    const int v_stride = n_heads * d_v;
    const size_t qk_elems = static_cast<size_t>(total_len) * qk_stride;
    const size_t v_elems = static_cast<size_t>(total_len) * v_stride;
    const size_t gate_elems = static_cast<size_t>(total_len) * n_heads;
    const size_t output_elems = static_cast<size_t>(total_len) * v_stride;
    const size_t state_elems =
        static_cast<size_t>(n_heads) * d_k * d_v;

    auto Q = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(qk_stride)}, 0.0f, 0.025f, 2101);
    auto K = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(qk_stride)}, 0.0f, 0.025f, 2102);
    auto V = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(v_stride)}, 0.0f, 0.025f, 2103);
    auto alpha = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads)}, -0.1f, 0.15f, 2104);
    auto beta = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(n_heads)}, 0.0f, 0.15f, 2105);
    auto A_log = makeFP32Const({static_cast<size_t>(n_heads)}, -0.5f);
    auto dt_bias = makeFP32Const({static_cast<size_t>(n_heads)}, 0.1f);
    auto padded_out = makeFP32({static_cast<size_t>(total_len), static_cast<size_t>(v_stride)});
    auto ref_out = makeFP32({static_cast<size_t>(total_len), static_cast<size_t>(v_stride)});

    ASSERT_EQ(Q->numel(), qk_elems);
    ASSERT_EQ(K->numel(), qk_elems);
    ASSERT_EQ(V->numel(), v_elems);
    ASSERT_EQ(alpha->numel(), gate_elems);
    ASSERT_EQ(beta->numel(), gate_elems);
    ASSERT_EQ(padded_out->numel(), output_elems);
    ASSERT_EQ(ref_out->numel(), output_elems);

    ASSERT_TRUE(Q->ensureOnDevice(device));
    ASSERT_TRUE(K->ensureOnDevice(device));
    ASSERT_TRUE(V->ensureOnDevice(device));
    ASSERT_TRUE(alpha->ensureOnDevice(device));
    ASSERT_TRUE(beta->ensureOnDevice(device));
    ASSERT_TRUE(A_log->ensureOnDevice(device));
    ASSERT_TRUE(dt_bias->ensureOnDevice(device));
    ASSERT_TRUE(padded_out->allocateOnDevice(device));
    ASSERT_TRUE(ref_out->allocateOnDevice(device));

    auto *d_Q = static_cast<const float *>(Q->gpu_data_ptr());
    auto *d_K = static_cast<const float *>(K->gpu_data_ptr());
    auto *d_V = static_cast<const float *>(V->gpu_data_ptr());
    auto *d_alpha = static_cast<const float *>(alpha->gpu_data_ptr());
    auto *d_beta = static_cast<const float *>(beta->gpu_data_ptr());
    auto *d_A_log = static_cast<const float *>(A_log->gpu_data_ptr());
    auto *d_dt_bias = static_cast<const float *>(dt_bias->gpu_data_ptr());
    auto *d_padded = static_cast<float *>(padded_out->gpu_data_ptr());
    auto *d_ref = static_cast<float *>(ref_out->gpu_data_ptr());

    int *d_effective_len = nullptr;
    ASSERT_EQ(hipMalloc(&d_effective_len, sizeof(int)), hipSuccess);

    for (int real_len : {37, 31})
    {
        ASSERT_EQ(hipMemcpy(d_effective_len, &real_len, sizeof(int), hipMemcpyHostToDevice), hipSuccess);

        ROCmGatedDeltaNet padded_kernel(0);
        padded_kernel.setGPUStream(stream.get());
        ScopedROCmKernelState padded_state(
            padded_kernel, state_elems, stream.get());
        ASSERT_TRUE(padded_kernel.chunkForwardWithEffectiveSeqLen(
            d_Q, d_K, d_V, d_alpha, d_beta, d_A_log, d_dt_bias,
            d_padded, nullptr, bucket_len, n_heads, d_k, d_v,
            /*chunk_size=*/64, /*use_qk_l2norm=*/true,
            d_effective_len));
        ASSERT_TRUE(padded_kernel.recurrent_step(
            d_Q + static_cast<size_t>(decode_row) * qk_stride,
            d_K + static_cast<size_t>(decode_row) * qk_stride,
            d_V + static_cast<size_t>(decode_row) * v_stride,
            d_alpha + static_cast<size_t>(decode_row) * n_heads,
            d_beta + static_cast<size_t>(decode_row) * n_heads,
            d_A_log,
            d_dt_bias,
            d_padded + static_cast<size_t>(decode_row) * v_stride,
            nullptr,
            n_heads, d_k, d_v,
            /*use_qk_l2norm=*/true));

        ROCmGatedDeltaNet ref_kernel(0);
        ref_kernel.setGPUStream(stream.get());
        ScopedROCmKernelState ref_state(
            ref_kernel, state_elems, stream.get());
        ASSERT_TRUE(ref_kernel.chunk_forward(
            d_Q, d_K, d_V, d_alpha, d_beta, d_A_log, d_dt_bias,
            d_ref, nullptr, real_len, n_heads, d_k, d_v,
            /*chunk_size=*/64, /*use_qk_l2norm=*/true));
        ASSERT_TRUE(ref_kernel.recurrent_step(
            d_Q + static_cast<size_t>(decode_row) * qk_stride,
            d_K + static_cast<size_t>(decode_row) * qk_stride,
            d_V + static_cast<size_t>(decode_row) * v_stride,
            d_alpha + static_cast<size_t>(decode_row) * n_heads,
            d_beta + static_cast<size_t>(decode_row) * n_heads,
            d_A_log,
            d_dt_bias,
            d_ref + static_cast<size_t>(decode_row) * v_stride,
            nullptr,
            n_heads, d_k, d_v,
            /*use_qk_l2norm=*/true));

        TransferEngine::publishDeviceWrite(padded_out, device, stream.get());
        TransferEngine::publishDeviceWrite(ref_out, device, stream.get());
        ASSERT_TRUE(padded_out->ensureOnHost(stream.get()));
        ASSERT_TRUE(ref_out->ensureOnHost(stream.get()));
        ASSERT_EQ(hipStreamSynchronize(stream.get()), hipSuccess);

        const float *padded = padded_out->data() + static_cast<size_t>(decode_row) * v_stride;
        const float *ref = ref_out->data() + static_cast<size_t>(decode_row) * v_stride;
        float max_abs_diff = 0.0f;
        double sum_sq_diff = 0.0;
        double sum_sq_ref = 0.0;
        for (int i = 0; i < v_stride; ++i)
        {
            const float diff = std::abs(padded[i] - ref[i]);
            max_abs_diff = std::max(max_abs_diff, diff);
            sum_sq_diff += static_cast<double>(diff) * diff;
            sum_sq_ref += static_cast<double>(ref[i]) * ref[i];
        }
        const double rel_l2 = std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-30));
        EXPECT_LT(max_abs_diff, 2e-4f) << "real_len=" << real_len;
        EXPECT_LT(rel_l2, 1e-4) << "real_len=" << real_len;
    }

    (void)hipFree(d_effective_len);
}

TEST(Test__GDNKernels, ROCmPaddedShortConvRealLengthStateMatchesUnpaddedDecodeAcrossReplayLengths)
{
    int device_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
    if (device_count <= 0)
        GTEST_SKIP() << "No ROCm device available";

    const DeviceId device = DeviceId::rocm(0);
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    ScopedROCmIntegrationStream stream;

    const int channels = 32;
    const int kernel_size = 4;
    const int bucket_len = 17;
    const int decode_row = bucket_len;
    const int total_len = bucket_len + 1;
    const size_t state_elems =
        static_cast<size_t>(channels) * (kernel_size - 1);
    auto input = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(channels)}, 0.0f, 0.04f, 2201);
    auto weight = makeFP32Random({static_cast<size_t>(channels), static_cast<size_t>(kernel_size)}, 0.0f, 0.03f, 2202);
    auto bias = makeFP32Random({static_cast<size_t>(channels)}, 0.0f, 0.01f, 2203);
    auto padded_out = makeFP32({static_cast<size_t>(total_len), static_cast<size_t>(channels)});
    auto ref_out = makeFP32({static_cast<size_t>(total_len), static_cast<size_t>(channels)});

    ASSERT_TRUE(input->ensureOnDevice(device));
    ASSERT_TRUE(weight->ensureOnDevice(device));
    ASSERT_TRUE(bias->ensureOnDevice(device));
    ASSERT_TRUE(padded_out->allocateOnDevice(device));
    ASSERT_TRUE(ref_out->allocateOnDevice(device));

    auto *d_input = static_cast<const float *>(input->gpu_data_ptr());
    auto *d_weight = static_cast<const float *>(weight->gpu_data_ptr());
    auto *d_bias = static_cast<const float *>(bias->gpu_data_ptr());
    auto *d_padded = static_cast<float *>(padded_out->gpu_data_ptr());
    auto *d_ref = static_cast<float *>(ref_out->gpu_data_ptr());

    int *d_effective_len = nullptr;
    ASSERT_EQ(hipMalloc(&d_effective_len, sizeof(int)), hipSuccess);

    for (int real_len : {13, 9})
    {
        ASSERT_EQ(hipMemcpy(d_effective_len, &real_len, sizeof(int), hipMemcpyHostToDevice), hipSuccess);

        ROCmShortConvolution padded_kernel(0);
        padded_kernel.setGPUStream(stream.get());
        ScopedROCmKernelState padded_state(
            padded_kernel, state_elems, stream.get());
        ASSERT_TRUE(padded_kernel.forwardWithEffectiveSeqLen(
            d_input, d_weight, d_bias,
            d_padded, nullptr,
            bucket_len, channels, kernel_size,
            d_effective_len,
            /*apply_silu=*/true));
        ASSERT_TRUE(padded_kernel.forward(
            d_input + static_cast<size_t>(decode_row) * channels,
            d_weight,
            d_bias,
            d_padded + static_cast<size_t>(decode_row) * channels,
            nullptr,
            1, channels, kernel_size,
            /*apply_silu=*/true));

        ROCmShortConvolution ref_kernel(0);
        ref_kernel.setGPUStream(stream.get());
        ScopedROCmKernelState ref_state(
            ref_kernel, state_elems, stream.get());
        ASSERT_TRUE(ref_kernel.forward(
            d_input, d_weight, d_bias,
            d_ref, nullptr,
            real_len, channels, kernel_size,
            /*apply_silu=*/true));
        ASSERT_TRUE(ref_kernel.forward(
            d_input + static_cast<size_t>(decode_row) * channels,
            d_weight,
            d_bias,
            d_ref + static_cast<size_t>(decode_row) * channels,
            nullptr,
            1, channels, kernel_size,
            /*apply_silu=*/true));

        TransferEngine::publishDeviceWrite(padded_out, device, stream.get());
        TransferEngine::publishDeviceWrite(ref_out, device, stream.get());
        ASSERT_TRUE(padded_out->ensureOnHost(stream.get()));
        ASSERT_TRUE(ref_out->ensureOnHost(stream.get()));
        ASSERT_EQ(hipStreamSynchronize(stream.get()), hipSuccess);

        const float *padded = padded_out->data() + static_cast<size_t>(decode_row) * channels;
        const float *ref = ref_out->data() + static_cast<size_t>(decode_row) * channels;
        for (int channel = 0; channel < channels; ++channel)
        {
            EXPECT_NEAR(padded[channel], ref[channel], 1e-5f)
                << "real_len=" << real_len << " channel=" << channel;
        }
    }

    (void)hipFree(d_effective_len);
}

TEST(Test__GDNKernels, ROCmShortConvChunkForwardFromNonZeroStateMatchesSequentialDecode)
{
    int device_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
    if (device_count <= 0)
        GTEST_SKIP() << "No ROCm device available";

    const DeviceId device = DeviceId::rocm(0);
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    ScopedROCmIntegrationStream stream;

    const int channels = 64;
    const int kernel_size = 4;
    const int prompt_len = 11;
    const int suffix_len = 2;
    const int next_len = 1;
    const int total_len = prompt_len + suffix_len + next_len;
    const size_t state_elems =
        static_cast<size_t>(channels) * (kernel_size - 1);

    auto input = makeFP32Random({static_cast<size_t>(total_len), static_cast<size_t>(channels)}, 0.0f, 0.08f, 2401);
    auto weight = makeFP32Random({static_cast<size_t>(channels), static_cast<size_t>(kernel_size)}, 0.0f, 0.05f, 2402);
    auto bias = makeFP32Random({static_cast<size_t>(channels)}, 0.0f, 0.01f, 2403);
    auto prompt_out = makeFP32({static_cast<size_t>(prompt_len), static_cast<size_t>(channels)});
    auto suffix_out = makeFP32({static_cast<size_t>(suffix_len), static_cast<size_t>(channels)});
    auto next_out = makeFP32({static_cast<size_t>(next_len), static_cast<size_t>(channels)});
    auto ref_out = makeFP32({static_cast<size_t>(total_len), static_cast<size_t>(channels)});

    ASSERT_TRUE(input->ensureOnDevice(device));
    ASSERT_TRUE(weight->ensureOnDevice(device));
    ASSERT_TRUE(bias->ensureOnDevice(device));
    ASSERT_TRUE(prompt_out->allocateOnDevice(device));
    ASSERT_TRUE(suffix_out->allocateOnDevice(device));
    ASSERT_TRUE(next_out->allocateOnDevice(device));
    ASSERT_TRUE(ref_out->allocateOnDevice(device));

    auto *d_input = static_cast<const float *>(input->gpu_data_ptr());
    auto *d_weight = static_cast<const float *>(weight->gpu_data_ptr());
    auto *d_bias = static_cast<const float *>(bias->gpu_data_ptr());
    auto *d_prompt = static_cast<float *>(prompt_out->gpu_data_ptr());
    auto *d_suffix = static_cast<float *>(suffix_out->gpu_data_ptr());
    auto *d_next = static_cast<float *>(next_out->gpu_data_ptr());
    auto *d_ref = static_cast<float *>(ref_out->gpu_data_ptr());
    ASSERT_NE(d_input, nullptr);
    ASSERT_NE(d_weight, nullptr);
    ASSERT_NE(d_bias, nullptr);
    ASSERT_NE(d_prompt, nullptr);
    ASSERT_NE(d_suffix, nullptr);
    ASSERT_NE(d_next, nullptr);
    ASSERT_NE(d_ref, nullptr);

    ROCmShortConvolution chunk_kernel(0);
    chunk_kernel.setGPUStream(stream.get());
    ScopedROCmKernelState chunk_state(
        chunk_kernel, state_elems, stream.get());
    ASSERT_TRUE(chunk_kernel.forward(
        d_input, d_weight, d_bias,
        d_prompt, nullptr,
        prompt_len, channels, kernel_size,
        /*apply_silu=*/true));
    ASSERT_TRUE(chunk_kernel.forward(
        d_input + static_cast<size_t>(prompt_len) * channels,
        d_weight, d_bias,
        d_suffix, nullptr,
        suffix_len, channels, kernel_size,
        /*apply_silu=*/true));
    const int next_row = prompt_len + suffix_len;
    ASSERT_TRUE(chunk_kernel.forward(
        d_input + static_cast<size_t>(next_row) * channels,
        d_weight, d_bias,
        d_next, nullptr,
        next_len, channels, kernel_size,
        /*apply_silu=*/true));

    ROCmShortConvolution ref_kernel(0);
    ref_kernel.setGPUStream(stream.get());
    ScopedROCmKernelState ref_state(
        ref_kernel, state_elems, stream.get());
    for (int t = 0; t < total_len; ++t)
    {
        ASSERT_TRUE(ref_kernel.forward(
            d_input + static_cast<size_t>(t) * channels,
            d_weight, d_bias,
            d_ref + static_cast<size_t>(t) * channels,
            nullptr,
            1, channels, kernel_size,
            /*apply_silu=*/true));
    }

    TransferEngine::publishDeviceWrite(suffix_out, device, stream.get());
    TransferEngine::publishDeviceWrite(next_out, device, stream.get());
    TransferEngine::publishDeviceWrite(ref_out, device, stream.get());
    ASSERT_TRUE(suffix_out->ensureOnHost(stream.get()));
    ASSERT_TRUE(next_out->ensureOnHost(stream.get()));
    ASSERT_TRUE(ref_out->ensureOnHost(stream.get()));
    ASSERT_EQ(hipStreamSynchronize(stream.get()), hipSuccess);

    const float *suffix = suffix_out->data();
    const float *next = next_out->data();
    const float *ref = ref_out->data();
    for (int i = 0; i < suffix_len * channels; ++i)
    {
        EXPECT_NEAR(suffix[i], ref[static_cast<size_t>(prompt_len) * channels + i], 1e-5f)
            << "suffix output mismatch at index " << i;
    }
    for (int c = 0; c < channels; ++c)
    {
        EXPECT_NEAR(next[c], ref[static_cast<size_t>(next_row) * channels + c], 1e-5f)
            << "next output mismatch at channel " << c;
    }
}

TEST(Test__GDNKernels, ROCmProjectionDecodeAllNativeCodebooksMatchesReference)
{
    int device_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&device_count), hipSuccess);
    if (device_count <= 0)
        GTEST_SKIP() << "No ROCm device available";

    const DeviceId device = DeviceId::rocm(0);
    ASSERT_EQ(hipSetDevice(0), hipSuccess);
    ScopedROCmIntegrationStream stream;

    ScopedEnvVar concurrent_decode("LLAMINAR_ROCM_CONCURRENT_DECODE");
    ScopedEnvVar gdn_concurrent_decode("LLAMINAR_ROCM_GDN_CONCURRENT_DECODE");
    ScopedEnvVar forced_kb("LLAMINAR_ROCM_NATIVE_QUANTISED_GEMV_KB");
    concurrent_decode.set("0");
    gdn_concurrent_decode.set("0");
    forced_kb.set("8");

    const int M = 1;
    const int K = 256;
    const int n_heads = 16;
    const int d_k = 32;
    const int d_v = 32;
    const int n_qkv = 2 * n_heads * d_k + n_heads * d_v;
    const int n_z = n_heads * d_v;
    const int n_a = n_heads;
    const int n_b = n_heads;
    const std::array<int, 4> projection_sizes = {n_qkv, n_z, n_a, n_b};

    for (const auto &fmt : ALL_GDN_PROJECTION_CODEBOOKS)
    {
        std::array<std::unique_ptr<GDNProjectionBundle>, 4> bundles;
        WorkspaceRequirements combined_requirements;

        for (size_t projection = 0; projection < bundles.size(); ++projection)
        {
            auto bundle = std::make_unique<GDNProjectionBundle>();
            const int rows = projection_sizes[projection];
            bundle->weights = fmt.create(static_cast<size_t>(rows), static_cast<size_t>(K));
            ASSERT_NE(bundle->weights, nullptr)
                << fmt.name << ": failed to create projection " << projection << " weights";

            bundle->weights_fp32.resize(static_cast<size_t>(rows) * K);
            bundle->weights->to_fp32(bundle->weights_fp32.data());

            ASSERT_TRUE(rocm::packNativeQuantised(bundle->weights.get(), bundle->packed))
                << fmt.name << ": native-quantised pack failed for projection " << projection;
            ASSERT_FALSE(bundle->packed.native_quantised_payload.empty())
                << fmt.name << ": native-quantised payload missing for projection " << projection;

            bundle->kernel = std::make_unique<rocm::ROCmQuantisedGemmKernel>(&bundle->packed, 0);
            bundle->kernel->setGPUStream(stream.get());
            combined_requirements.merge(bundle->kernel->getWorkspaceRequirements(M, rows, K));
            bundles[projection] = std::move(bundle);
        }

        DeviceWorkspaceManager workspace(device, 128 * 1024 * 1024);
        ASSERT_TRUE(workspace.allocate(combined_requirements))
            << fmt.name << ": failed to allocate GDN projection workspace";
        for (auto &bundle : bundles)
            bundle->kernel->bindWorkspace(&workspace);

        auto input = test::TestTensorFactory::createFP32Random(
            {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.75f, 0.75f, 2601);
        auto out_qkv = test::TestTensorFactory::createFP32({static_cast<size_t>(M), static_cast<size_t>(n_qkv)});
        auto out_z = test::TestTensorFactory::createFP32({static_cast<size_t>(M), static_cast<size_t>(n_z)});
        auto out_a = test::TestTensorFactory::createFP32({static_cast<size_t>(M), static_cast<size_t>(n_a)});
        auto out_b = test::TestTensorFactory::createFP32({static_cast<size_t>(M), static_cast<size_t>(n_b)});

        ASSERT_TRUE(input->ensureOnDevice(device, stream.get()));
        ASSERT_TRUE(out_qkv->allocateOnDevice(device));
        ASSERT_TRUE(out_z->allocateOnDevice(device));
        ASSERT_TRUE(out_a->allocateOnDevice(device));
        ASSERT_TRUE(out_b->allocateOnDevice(device));

        std::vector<ITensorGemm::TensorProjectionDesc> projections = {
            {bundles[0]->kernel.get(), out_qkv.get(), n_qkv, nullptr, "qkv"},
            {bundles[1]->kernel.get(), out_z.get(), n_z, nullptr, "z"},
            {bundles[2]->kernel.get(), out_a.get(), n_a, nullptr, "alpha"},
            {bundles[3]->kernel.get(), out_b.get(), n_b, nullptr, "beta"},
        };

        ASSERT_TRUE(bundles[0]->kernel->multiply_fused_tensor(
            input.get(), projections, M, K, nullptr, &workspace))
            << fmt.name << ": fused GDN projection failed";
        TransferEngine::publishDeviceWrite(out_qkv, device, stream.get());
        TransferEngine::publishDeviceWrite(out_z, device, stream.get());
        TransferEngine::publishDeviceWrite(out_a, device, stream.get());
        TransferEngine::publishDeviceWrite(out_b, device, stream.get());

        const float *input_host = input->data();
        std::vector<float> expected;
        expected.reserve(static_cast<size_t>(n_qkv + n_z + n_a + n_b));
        for (size_t projection = 0; projection < bundles.size(); ++projection)
        {
            appendCpuGDNProjectionReference(
                input_host,
                bundles[projection]->weights_fp32,
                projection_sizes[projection],
                K,
                expected);
        }

        std::vector<float> actual;
        actual.reserve(expected.size());
        appendTensorData(out_qkv.get(), n_qkv, actual);
        appendTensorData(out_z.get(), n_z, actual);
        appendTensorData(out_a.get(), n_a, actual);
        appendTensorData(out_b.get(), n_b, actual);

        ASSERT_EQ(actual.size(), expected.size());
        const float cosine = vectorCosine(actual, expected);
        const float rel_l2 = vectorRelativeL2(actual, expected);
        const float max_abs = vectorMaxAbsDiff(actual, expected);
        const float max_ref_abs = vectorMaxAbsValue(expected);
        const float max_abs_ratio = max_abs / std::max(max_ref_abs, 1e-6f);

        LOG_INFO("[GDNProjectionNativeQuantised] " << fmt.name
                                              << " cosine=" << cosine
                                              << " rel_l2=" << rel_l2
                                              << " max_abs=" << max_abs
                                              << " max_abs_ratio=" << max_abs_ratio);

        EXPECT_GT(cosine, fmt.min_cosine)
            << fmt.name << ": GDN fused projection accuracy below threshold";
        EXPECT_LT(rel_l2, 0.05f)
            << fmt.name << ": GDN fused projection relative error too large";
        EXPECT_LT(max_abs_ratio, 0.02f)
            << fmt.name << ": GDN fused projection localized error too large";

        for (auto &bundle : bundles)
            bundle->kernel->unbindWorkspace();
    }
}
#endif

TEST(Test__GDNKernels, Recurrence_L2Norm)
{
    // Verify L2 normalization works correctly
    const int n_heads = 1;
    const int d_k = 4;
    const int d_v = 4;

    // Q with norm != 1: [3, 4, 0, 0] → norm = 5 → normalized = [0.6, 0.8, 0, 0]
    std::vector<float> q_data = {3.0f, 4.0f, 0.0f, 0.0f};
    std::vector<float> k_data = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> v_data = {1.0f, 1.0f, 1.0f, 1.0f};

    auto Q = makeFP32({1, 4}, q_data.data());
    auto K = makeFP32({1, 4}, k_data.data());
    auto V = makeFP32({1, 4}, v_data.data());

    // Large negative gate → decay ≈ 0 (fresh state each step)
    auto alpha = makeFP32Const({1, 1}, 100.0f);
    auto beta = makeFP32Const({1, 1}, 100.0f); // sigmoid ≈ 1
    auto A_log = makeFP32Const({1}, 0.0f);
    auto dt_bias = makeFP32Const({1}, 0.0f);

    // Run with L2 norm enabled
    auto output_l2 = makeFP32({1, 4});
    std::vector<float> state_l2(CPUGDNStateLayout(1,d_k,d_v).floats(), 0.0f);

    auto ctx = makeCPUContext();
    {
        GDNRecurrenceStage::Params p;
        p.kernel = &g_cpu_gdn;
        p.Q = Q.get();
        p.K = K.get();
        p.V = V.get();
        p.alpha = alpha.get();
        p.beta = beta.get();
        p.A_log = A_log.get();
        p.dt_bias = dt_bias.get();
        p.output = output_l2.get();
        p.recurrence_state = state_l2.data();
        p.seq_len = 1;
        p.n_heads = 1;
        p.d_k = d_k;
        p.d_v = d_v;
        p.use_qk_l2norm = true;

        GDNRecurrenceStage stage(p);
        ASSERT_TRUE(stage.execute(ctx.get()));
    }

    // Run without L2 norm
    auto output_no_l2 = makeFP32({1, 4});
    std::vector<float> state_no_l2(CPUGDNStateLayout(1,d_k,d_v).floats(), 0.0f);

    // Re-create tensors (data was modified by l2norm)
    auto Q2 = makeFP32({1, 4}, q_data.data());
    auto K2 = makeFP32({1, 4}, k_data.data());
    {
        GDNRecurrenceStage::Params p;
        p.kernel = &g_cpu_gdn;
        p.Q = Q2.get();
        p.K = K2.get();
        p.V = V.get();
        p.alpha = alpha.get();
        p.beta = beta.get();
        p.A_log = A_log.get();
        p.dt_bias = dt_bias.get();
        p.output = output_no_l2.get();
        p.recurrence_state = state_no_l2.data();
        p.seq_len = 1;
        p.n_heads = 1;
        p.d_k = d_k;
        p.d_v = d_v;
        p.use_qk_l2norm = false;

        GDNRecurrenceStage stage(p);
        ASSERT_TRUE(stage.execute(ctx.get()));
    }

    // Outputs should differ because L2 norm changes the effective Q/K magnitudes
    const float *l2_out = output_l2->data();
    const float *no_l2_out = output_no_l2->data();
    bool differ = false;
    for (int i = 0; i < d_v; ++i)
    {
        if (std::abs(l2_out[i] - no_l2_out[i]) > 1e-6f)
            differ = true;
    }
    EXPECT_TRUE(differ) << "L2 normalization should change the output";
}

TEST(Test__GDNKernels, Recurrence_EstimatedFlops)
{
    GDNRecurrenceStage::Params p;
    p.kernel = &g_cpu_gdn;
    p.seq_len = 10;
    p.n_heads = 4;
    p.d_k = 128;
    p.d_v = 128;
    GDNRecurrenceStage stage(p);

    // 10 * 4 * (4*128*128 + 128) = 10 * 4 * 65664 = 2626560
    EXPECT_EQ(stage.estimatedFlops(), 10ull * 4 * (4 * 128 * 128 + 128));
}

TEST(Test__GDNKernels, Recurrence_NoState_Fails)
{
    auto Q = makeFP32({1, 8});
    auto K = makeFP32({1, 8});
    auto V = makeFP32({1, 8});
    auto alpha = makeFP32({1, 2});
    auto beta = makeFP32({1, 2});
    auto A_log = makeFP32({2});
    auto dt_bias = makeFP32({2});
    auto output = makeFP32({1, 8});

    auto ctx = makeCPUContext();

    GDNRecurrenceStage::Params p;
    p.kernel = &g_cpu_gdn;
    p.Q = Q.get();
    p.K = K.get();
    p.V = V.get();
    p.alpha = alpha.get();
    p.beta = beta.get();
    p.A_log = A_log.get();
    p.dt_bias = dt_bias.get();
    p.output = output.get();
    p.recurrence_state = nullptr;
    p.seq_len = 1;
    p.n_heads = 2;
    p.d_k = 4;
    p.d_v = 4;

    GDNRecurrenceStage stage(p);
    EXPECT_FALSE(stage.execute(ctx.get()));
}

// ============================================================================
// C6: GDN State Management Integration
// ============================================================================

TEST(Test__GDNKernels, StateIntegration_HybridCacheManager)
{
    // Verify that HybridCacheManager provides GDNLayerState with correct dimensions
    // and that we can pass state pointers to the stages
    HybridCacheManager::Config config;
    config.n_layers = 4;
    config.layer_types = {"gdn", "gdn", "gdn", "full_attention"};
    config.n_heads = 2;
    config.head_dim = 4;
    config.conv_kernel_size = 4;

    HybridCacheManager manager(config, nullptr);

    // GDN layers should have state
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(manager.getLayerStateType(i), LayerStateType::GDN_STATE);
        auto *state = manager.getGDNState(i);
        ASSERT_NE(state, nullptr);
        EXPECT_EQ(state->n_heads, 2);
        EXPECT_EQ(state->head_dim, 4);
        EXPECT_EQ(state->conv_kernel_size, 4);

        // Recurrence state: [n_heads, head_dim, head_dim] = [2, 4, 4] = 32
        EXPECT_EQ(state->recurrence_state.size(), 194u);

        // Conv state: [n_heads, conv_kernel-1, head_dim] = [2, 3, 4] = 24
        EXPECT_EQ(state->conv_state.size(), 24u);
    }

    // Full attention layer should not have GDN state
    EXPECT_EQ(manager.getLayerStateType(3), LayerStateType::KV_CACHE);
    EXPECT_EQ(manager.getGDNState(3), nullptr);
}

TEST(Test__GDNKernels, StateIntegration_PassToRecurrenceStage)
{
    // Create a HybridCacheManager and pass its state to GDNRecurrenceStage
    HybridCacheManager::Config config;
    config.n_layers = 1;
    config.layer_types = {"gdn"};
    config.n_heads = 2;
    config.head_dim = 4;
    config.conv_kernel_size = 4;

    HybridCacheManager manager(config, nullptr);
    auto *gdn_state = manager.getGDNState(0);
    ASSERT_NE(gdn_state, nullptr);

    // Create minimal inputs
    auto Q = makeFP32Random({1, 8}, 0.0f, 0.3f, 42);
    auto K = makeFP32Random({1, 8}, 0.0f, 0.3f, 43);
    auto V = makeFP32Random({1, 8}, 0.0f, 0.3f, 44);
    auto alpha = makeFP32Const({1, 2}, 0.0f);
    auto beta_raw = makeFP32Const({1, 2}, 0.0f);
    auto A_log = makeFP32Const({2}, 0.0f);
    auto dt_bias = makeFP32Const({2}, 0.0f);
    auto output = makeFP32({1, 8});

    auto ctx = makeCPUContext();

    GDNRecurrenceStage::Params p;
    p.kernel = &g_cpu_gdn;
    p.Q = Q.get();
    p.K = K.get();
    p.V = V.get();
    p.alpha = alpha.get();
    p.beta = beta_raw.get();
    p.A_log = A_log.get();
    p.dt_bias = dt_bias.get();
    p.output = output.get();
    p.recurrence_state = gdn_state->recurrence_state.data();
    p.seq_len = 1;
    p.n_heads = 2;
    p.d_k = 4;
    p.d_v = 4;
    p.use_qk_l2norm = false;

    GDNRecurrenceStage stage(p);
    ASSERT_TRUE(stage.execute(ctx.get()));

    // State should be modified
    float state_sum = 0.0f;
    for (float v : gdn_state->recurrence_state)
        state_sum += std::abs(v);
    EXPECT_GT(state_sum, 0.0f) << "GDNLayerState recurrence_state should be updated";
}

TEST(Test__GDNKernels, StateIntegration_PassToConv1dStage)
{
    // Create a HybridCacheManager and pass its conv state to ShortConv1dStage
    HybridCacheManager::Config config;
    config.n_layers = 1;
    config.layer_types = {"gdn"};
    config.n_heads = 2;
    config.head_dim = 4;
    config.conv_kernel_size = 4;

    HybridCacheManager manager(config, nullptr);
    auto *gdn_state = manager.getGDNState(0);
    ASSERT_NE(gdn_state, nullptr);

    // Conv state layout: [channels, kernel_size-1]
    // For GDNLayerState: [n_heads, conv_kernel-1, head_dim] but the ShortConv1d
    // operates on channels = QKV_dim. For this test, we just verify the state
    // pointer can be used.
    const int channels = 4; // simplified for test
    const int kernel_size = 4;

    auto input = makeFP32Random({1, static_cast<size_t>(channels)}, 0.0f, 0.5f, 42);
    auto output = makeFP32({1, static_cast<size_t>(channels)});
    auto weight = makeFP32Random({static_cast<size_t>(channels), static_cast<size_t>(kernel_size)}, 0.0f, 0.3f, 43);

    // Use a separate state buffer sized for the test
    std::vector<float> test_conv_state(channels * (kernel_size - 1), 0.0f);

    auto ctx = makeCPUContext();

    ShortConv1dStage::Params p;
    p.kernel = &g_cpu_conv;
    p.input = input.get();
    p.output = output.get();
    p.weight = weight.get();
    p.seq_len = 1;
    p.channels = channels;
    p.kernel_size = kernel_size;
    p.conv_state = test_conv_state.data();

    ShortConv1dStage stage(p);
    ASSERT_TRUE(stage.execute(ctx.get()));

    // After decode, the new input should be stored in the state
    bool state_updated = false;
    for (float v : test_conv_state)
    {
        if (std::abs(v) > 1e-8f)
        {
            state_updated = true;
            break;
        }
    }
    EXPECT_TRUE(state_updated) << "Conv state should be updated after decode step";
}

TEST(Test__GDNKernels, StateIntegration_ResetClearsState)
{
    HybridCacheManager::Config config;
    config.n_layers = 2;
    config.layer_types = {"gdn", "gdn"};
    config.n_heads = 2;
    config.head_dim = 4;
    config.conv_kernel_size = 4;

    HybridCacheManager manager(config, nullptr);

    // Set some non-zero values
    auto *state0 = manager.getGDNState(0);
    auto *state1 = manager.getGDNState(1);
    ASSERT_NE(state0, nullptr);
    ASSERT_NE(state1, nullptr);

    for (auto &v : state0->recurrence_state)
        v = 1.0f;
    for (auto &v : state0->conv_state)
        v = 1.0f;
    for (auto &v : state1->recurrence_state)
        v = 2.0f;
    for (auto &v : state1->conv_state)
        v = 2.0f;

    // Reset should zero everything
    manager.reset();

    for (float v : state0->recurrence_state)
        EXPECT_EQ(v, 0.0f);
    for (float v : state0->conv_state)
        EXPECT_EQ(v, 0.0f);
    for (float v : state1->recurrence_state)
        EXPECT_EQ(v, 0.0f);
    for (float v : state1->conv_state)
        EXPECT_EQ(v, 0.0f);
}

// ============================================================================
// Integration: Conv1d output feeds into recurrence
// ============================================================================

TEST(Test__GDNKernels, Pipeline_Conv1dThenRecurrence)
{
    // End-to-end: conv1d → split QKV → recurrence
    // Verifies that output dimensions chain correctly
    const int seq_len = 4;
    const int n_heads = 2;
    const int d_k = 4;
    const int d_v = 4;
    const int qkv_dim = 2 * n_heads * d_k + n_heads * d_v; // 24
    const int kernel_size = 3;

    // Create conv1d input and weight
    auto conv_input = makeFP32Random({static_cast<size_t>(seq_len), static_cast<size_t>(qkv_dim)}, 0.0f, 0.5f, 1);
    auto conv_output = makeFP32({static_cast<size_t>(seq_len), static_cast<size_t>(qkv_dim)});
    auto conv_weight = makeFP32Random({static_cast<size_t>(qkv_dim), static_cast<size_t>(kernel_size)}, 0.0f, 0.3f, 2);

    auto ctx = makeCPUContext();

    // Step 1: Conv1d
    {
        ShortConv1dStage::Params p;
        p.kernel = &g_cpu_conv;
        p.input = conv_input.get();
        p.output = conv_output.get();
        p.weight = conv_weight.get();
        p.seq_len = seq_len;
        p.channels = qkv_dim;
        p.kernel_size = kernel_size;

        ShortConv1dStage stage(p);
        ASSERT_TRUE(stage.execute(ctx.get()));
    }

    // Step 2: Split conv output into Q, K, V
    // Q: first n_heads*d_k dims, K: next n_heads*d_k, V: last n_heads*d_v
    const int q_dim = n_heads * d_k; // 8
    const int k_dim = n_heads * d_k; // 8
    const int v_dim = n_heads * d_v; // 8

    auto Q = makeFP32({static_cast<size_t>(seq_len), static_cast<size_t>(q_dim)});
    auto K = makeFP32({static_cast<size_t>(seq_len), static_cast<size_t>(k_dim)});
    auto V = makeFP32({static_cast<size_t>(seq_len), static_cast<size_t>(v_dim)});

    const float *conv_out = conv_output->data();
    for (int t = 0; t < seq_len; ++t)
    {
        std::memcpy(Q->mutable_data() + t * q_dim, conv_out + t * qkv_dim, q_dim * sizeof(float));
        std::memcpy(K->mutable_data() + t * q_dim, conv_out + t * qkv_dim + q_dim, k_dim * sizeof(float));
        std::memcpy(V->mutable_data() + t * v_dim, conv_out + t * qkv_dim + q_dim + k_dim, v_dim * sizeof(float));
    }

    // Step 3: Recurrence
    auto alpha = makeFP32Const({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads)}, 0.0f);
    auto beta_raw = makeFP32Const({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads)}, 0.0f);
    auto A_log = makeFP32Const({static_cast<size_t>(n_heads)}, 1.0f);
    auto dt_bias = makeFP32Const({static_cast<size_t>(n_heads)}, 0.0f);
    auto rec_output = makeFP32({static_cast<size_t>(seq_len), static_cast<size_t>(n_heads * d_v)});
    std::vector<float> state(CPUGDNStateLayout(n_heads,d_k,d_v).floats(), 0.0f);

    {
        GDNRecurrenceStage::Params p;
        p.kernel = &g_cpu_gdn;
        p.Q = Q.get();
        p.K = K.get();
        p.V = V.get();
        p.alpha = alpha.get();
        p.beta = beta_raw.get();
        p.A_log = A_log.get();
        p.dt_bias = dt_bias.get();
        p.output = rec_output.get();
        p.recurrence_state = state.data();
        p.seq_len = seq_len;
        p.n_heads = n_heads;
        p.d_k = d_k;
        p.d_v = d_v;
        p.use_qk_l2norm = false;

        GDNRecurrenceStage stage(p);
        ASSERT_TRUE(stage.execute(ctx.get()));
    }

    // Verify output has reasonable values (not NaN/Inf)
    const float *out = rec_output->data();
    for (int i = 0; i < seq_len * n_heads * d_v; ++i)
    {
        EXPECT_FALSE(std::isnan(out[i])) << "NaN at index " << i;
        EXPECT_FALSE(std::isinf(out[i])) << "Inf at index " << i;
    }
}

// ============================================================================
// Mock-based delegation tests
// ============================================================================

TEST(Test__GDNKernels, Conv1d_NullKernel_Fails)
{
    auto input = makeFP32({1, 4});
    auto output = makeFP32({1, 4});
    auto weight = makeFP32({4, 4});
    std::vector<float> state(4 * 3, 0.0f);
    auto ctx = makeCPUContext();

    ShortConv1dStage::Params p;
    p.input = input.get();
    p.output = output.get();
    p.weight = weight.get();
    p.seq_len = 1;
    p.channels = 4;
    p.kernel_size = 4;
    p.conv_state = state.data();
    p.kernel = nullptr; // Explicitly null

    ShortConv1dStage stage(p);
    EXPECT_FALSE(stage.execute(ctx.get()));
}

TEST(Test__GDNKernels, Conv1d_DelegatesToKernel)
{
    // Verify the stage delegates to ITensorShortConvolution::forward()
    auto input = makeFP32({1, 4}, std::vector<float>{1, 2, 3, 4}.data());
    auto output = makeFP32({1, 4});
    auto weight = makeFP32({4, 2}, std::vector<float>{1, 0, 1, 0, 1, 0, 1, 0}.data());
    std::vector<float> state(4 * 1, 0.0f);
    auto ctx = makeCPUContext();

    MockShortConvolution mock;
    EXPECT_CALL(mock, forward(_, _, _, _, _, 1, 4, 2, true))
        .WillOnce(Return(true));

    ShortConv1dStage::Params p;
    p.kernel = &mock;
    p.input = input.get();
    p.output = output.get();
    p.weight = weight.get();
    p.seq_len = 1;
    p.channels = 4;
    p.kernel_size = 2;
    p.conv_state = state.data();

    ShortConv1dStage stage(p);
    EXPECT_TRUE(stage.execute(ctx.get()));
}

TEST(Test__GDNKernels, Conv1d_KernelFailurePropagates)
{
    auto input = makeFP32({1, 4});
    auto output = makeFP32({1, 4});
    auto weight = makeFP32({4, 2});
    std::vector<float> state(4 * 1, 0.0f);
    auto ctx = makeCPUContext();

    MockShortConvolution mock;
    EXPECT_CALL(mock, forward(_, _, _, _, _, _, _, _, _))
        .WillOnce(Return(false));

    ShortConv1dStage::Params p;
    p.kernel = &mock;
    p.input = input.get();
    p.output = output.get();
    p.weight = weight.get();
    p.seq_len = 1;
    p.channels = 4;
    p.kernel_size = 2;
    p.conv_state = state.data();

    ShortConv1dStage stage(p);
    EXPECT_FALSE(stage.execute(ctx.get()));
}

TEST(Test__GDNKernels, Recurrence_NullKernel_Fails)
{
    auto Q = makeFP32({1, 8});
    auto K = makeFP32({1, 8});
    auto V = makeFP32({1, 8});
    auto alpha = makeFP32({1, 2});
    auto beta = makeFP32({1, 2});
    auto A_log = makeFP32({2});
    auto dt_bias = makeFP32({2});
    auto output = makeFP32({1, 8});
    std::vector<float> state(CPUGDNStateLayout(2,4,4).floats(), 0.0f);
    auto ctx = makeCPUContext();

    GDNRecurrenceStage::Params p;
    p.kernel = nullptr; // Explicitly null
    p.Q = Q.get();
    p.K = K.get();
    p.V = V.get();
    p.alpha = alpha.get();
    p.beta = beta.get();
    p.A_log = A_log.get();
    p.dt_bias = dt_bias.get();
    p.output = output.get();
    p.recurrence_state = state.data();
    p.seq_len = 1;
    p.n_heads = 2;
    p.d_k = 4;
    p.d_v = 4;

    GDNRecurrenceStage stage(p);
    EXPECT_FALSE(stage.execute(ctx.get()));
}

TEST(Test__GDNKernels, Recurrence_Decode_DelegatesToRecurrentStep)
{
    // seq_len=1 should call recurrent_step, not chunk_forward
    auto Q = makeFP32Random({1, 8}, 0.0f, 0.3f, 42);
    auto K = makeFP32Random({1, 8}, 0.0f, 0.3f, 43);
    auto V = makeFP32Random({1, 8}, 0.0f, 0.3f, 44);
    auto alpha = makeFP32Const({1, 2}, 0.0f);
    auto beta = makeFP32Const({1, 2}, 0.0f);
    auto A_log = makeFP32Const({2}, 0.0f);
    auto dt_bias = makeFP32Const({2}, 0.0f);
    auto output = makeFP32({1, 8});
    std::vector<float> state(CPUGDNStateLayout(2,4,4).floats(), 0.0f);
    auto ctx = makeCPUContext();

    MockGatedDeltaNet mock;
    EXPECT_CALL(mock, recurrent_step(_, _, _, _, _, _, _, _, _, 2, 4, 4, _))
        .WillOnce(Return(true));
    // chunk_forward should NOT be called
    EXPECT_CALL(mock, chunk_forward(_, _, _, _, _, _, _, _, _, _, _, _, _, _, _))
        .Times(0);

    GDNRecurrenceStage::Params p;
    p.kernel = &mock;
    p.Q = Q.get();
    p.K = K.get();
    p.V = V.get();
    p.alpha = alpha.get();
    p.beta = beta.get();
    p.A_log = A_log.get();
    p.dt_bias = dt_bias.get();
    p.output = output.get();
    p.recurrence_state = state.data();
    p.seq_len = 1;
    p.n_heads = 2;
    p.d_k = 4;
    p.d_v = 4;

    GDNRecurrenceStage stage(p);
    EXPECT_TRUE(stage.execute(ctx.get()));
}

TEST(Test__GDNKernels, Recurrence_Prefill_DelegatesToChunkForward)
{
    // seq_len>1 should call chunk_forward, not recurrent_step
    auto Q = makeFP32Random({4, 8}, 0.0f, 0.3f, 42);
    auto K = makeFP32Random({4, 8}, 0.0f, 0.3f, 43);
    auto V = makeFP32Random({4, 8}, 0.0f, 0.3f, 44);
    auto alpha = makeFP32Const({4, 2}, 0.0f);
    auto beta = makeFP32Const({4, 2}, 0.0f);
    auto A_log = makeFP32Const({2}, 0.0f);
    auto dt_bias = makeFP32Const({2}, 0.0f);
    auto output = makeFP32({4, 8});
    std::vector<float> state(CPUGDNStateLayout(2,4,4).floats(), 0.0f);
    auto ctx = makeCPUContext();

    MockGatedDeltaNet mock;
    EXPECT_CALL(mock, chunk_forward(_, _, _, _, _, _, _, _, _, 4, 2, 4, 4, _, _))
        .WillOnce(Return(true));
    // recurrent_step should NOT be called
    EXPECT_CALL(mock, recurrent_step(_, _, _, _, _, _, _, _, _, _, _, _, _))
        .Times(0);

    GDNRecurrenceStage::Params p;
    p.kernel = &mock;
    p.Q = Q.get();
    p.K = K.get();
    p.V = V.get();
    p.alpha = alpha.get();
    p.beta = beta.get();
    p.A_log = A_log.get();
    p.dt_bias = dt_bias.get();
    p.output = output.get();
    p.recurrence_state = state.data();
    p.seq_len = 4;
    p.n_heads = 2;
    p.d_k = 4;
    p.d_v = 4;

    GDNRecurrenceStage stage(p);
    EXPECT_TRUE(stage.execute(ctx.get()));
}

/**
 * @brief A merged CPU graph input must use the mandatory direct-layout API.
 *
 * This is the stage-level architecture regression for the removed host
 * materialization path. It verifies the complete TP mapping geometry passed to
 * the backend and requires PerfStats to identify the production route.
 */
TEST(Test__GDNKernels, Recurrence_CPUMergedQKVUsesMandatoryDirectKernel)
{
    ScopedPerfStatsEnv perfstats;
    static constexpr int rows = 4;
    static constexpr int n_k_heads = 2;
    static constexpr int n_heads = 4;
    static constexpr int d_k = 4;
    static constexpr int d_v = 4;
    static constexpr int global_v_head_offset = 1;
    static constexpr int qkv_stride =
        2 * n_k_heads * d_k + n_heads * d_v;

    auto merged = makeFP32Random(
        {rows, qkv_stride}, 0.0f, 0.3f, 42);
    auto alpha = makeFP32Const({rows, n_heads}, 0.0f);
    auto beta = makeFP32Const({rows, n_heads}, 0.0f);
    auto a_log = makeFP32Const({n_heads}, -0.5f);
    auto dt_bias = makeFP32Const({n_heads}, 0.0f);
    auto output = makeFP32({rows, n_heads * d_v});
    std::vector<float> state(CPUGDNStateLayout(n_heads,d_k,d_v).floats(), 0.0f);
    auto ctx = makeCPUContext();

    MockGatedDeltaNet mock;
    EXPECT_CALL(mock, chunk_forward(_, _, _, _, _, _, _, _, _, _, _, _, _, _, _))
        .Times(0);
    EXPECT_CALL(mock, recurrent_step(_, _, _, _, _, _, _, _, _, _, _, _, _))
        .Times(0);

    GDNRecurrenceStage::Params params;
    params.device_id = DeviceId::cpu();
    params.kernel = &mock;
    params.Q = merged.get();
    params.K = merged.get();
    params.V = merged.get();
    params.alpha = alpha.get();
    params.beta = beta.get();
    params.A_log = a_log.get();
    params.dt_bias = dt_bias.get();
    params.output = output.get();
    params.recurrence_state = state.data();
    params.seq_len = rows;
    params.n_k_heads = n_k_heads;
    params.n_heads = n_heads;
    params.d_k = d_k;
    params.d_v = d_v;
    params.global_v_head_offset = global_v_head_offset;

    GDNRecurrenceStage stage(params);
    ASSERT_TRUE(stage.execute(ctx.get()));
    EXPECT_EQ(mock.merged_qkv_calls, 1);
    EXPECT_EQ(mock.last_merged_qkv_stride, qkv_stride);
    EXPECT_EQ(mock.last_merged_seq_len, rows);
    EXPECT_EQ(mock.last_merged_n_k_heads, n_k_heads);
    EXPECT_EQ(mock.last_merged_n_heads, n_heads);
    EXPECT_EQ(mock.last_merged_d_k, d_k);
    EXPECT_EQ(mock.last_merged_d_v, d_v);
    EXPECT_EQ(
        mock.last_merged_global_v_head_offset,
        global_v_head_offset);

    const auto records = PerfStatsCollector::snapshot(
        {"gdn_recurrence_cpu_detail.direct_merged_prefill"});
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records.front().count, 1u);
}

TEST(Test__GDNKernels, Recurrence_KernelFailurePropagates)
{
    auto Q = makeFP32Random({1, 8}, 0.0f, 0.3f, 42);
    auto K = makeFP32Random({1, 8}, 0.0f, 0.3f, 43);
    auto V = makeFP32Random({1, 8}, 0.0f, 0.3f, 44);
    auto alpha = makeFP32Const({1, 2}, 0.0f);
    auto beta = makeFP32Const({1, 2}, 0.0f);
    auto A_log = makeFP32Const({2}, 0.0f);
    auto dt_bias = makeFP32Const({2}, 0.0f);
    auto output = makeFP32({1, 8});
    std::vector<float> state(CPUGDNStateLayout(2,4,4).floats(), 0.0f);
    auto ctx = makeCPUContext();

    MockGatedDeltaNet mock;
    EXPECT_CALL(mock, recurrent_step(_, _, _, _, _, _, _, _, _, _, _, _, _))
        .WillOnce(Return(false));

    GDNRecurrenceStage::Params p;
    p.kernel = &mock;
    p.Q = Q.get();
    p.K = K.get();
    p.V = V.get();
    p.alpha = alpha.get();
    p.beta = beta.get();
    p.A_log = A_log.get();
    p.dt_bias = dt_bias.get();
    p.output = output.get();
    p.recurrence_state = state.data();
    p.seq_len = 1;
    p.n_heads = 2;
    p.d_k = 4;
    p.d_v = 4;

    GDNRecurrenceStage stage(p);
    EXPECT_FALSE(stage.execute(ctx.get()));
}

/**
 * @brief CPU request-batched short-conv stays byte exact across continuation.
 *
 * The grouped kernel runs in-place over two padded request rows while writing
 * flat verifier-state snapshots.  Independent serial one-token kernels are
 * the oracle.  The test publishes unequal accepted prefixes in one request-bank
 * operation, then continues both requests to prove the selected states survive
 * instead of being reconstructed, overwritten, or shared with request zero.
 */
TEST(Test__GDNKernels, CPUShortConvUnequalRequestBatchMatchesSerialDecodeBytes)
{
    ScopedPerfStatsEnv perfstats;
    constexpr int request_count = 2;
    constexpr int request_width = 5;
    constexpr int channels = 19;
    constexpr int kernel_size = 4;
    constexpr int state_floats = channels * (kernel_size - 1);
    const std::array<int, request_count> real_rows = {5, 3};
    const std::array<int, request_count> accepted_rows = {3, 2};

    std::vector<float> weight(static_cast<size_t>(channels) * kernel_size);
    std::vector<float> bias(channels);
    std::vector<float> input(
        static_cast<size_t>(request_count) * request_width * channels);
    std::vector<float> request_zero_state(state_floats);
    for (size_t i = 0; i < weight.size(); ++i)
        weight[i] = 0.003f * static_cast<float>(static_cast<int>(i % 31) - 15);
    for (int i = 0; i < channels; ++i)
        bias[static_cast<size_t>(i)] =
            0.002f * static_cast<float>((i % 9) - 4);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = 0.004f * static_cast<float>(static_cast<int>(i % 37) - 18);
    for (int i = 0; i < state_floats; ++i)
        request_zero_state[static_cast<size_t>(i)] =
            0.001f * static_cast<float>((i % 23) - 11);

    CPUShortConvolution grouped;
    std::array<CPUShortConvolution, request_count> serial;
    std::array<std::vector<float>, request_count> serial_state = {
        request_zero_state,
        std::vector<float>(state_floats, 0.0f)};
    std::array<std::vector<float>, request_count> serial_published_state =
        serial_state;
    std::vector<float> expected(input.size(), 0.0f);
    for (int request = 0; request < request_count; ++request)
    {
        for (int row = 0; row < real_rows[request]; ++row)
        {
            const int flat_row = request * request_width + row;
            ASSERT_TRUE(serial[request].forward(
                input.data() + static_cast<size_t>(flat_row) * channels,
                weight.data(), bias.data(),
                expected.data() + static_cast<size_t>(flat_row) * channels,
                serial_state[request].data(),
                /*seq_len=*/1, channels, kernel_size,
                /*apply_silu=*/true));
            if (row + 1 == accepted_rows[request])
                serial_published_state[request] = serial_state[request];
        }
    }

    std::vector<float> grouped_in_place = input;
    std::vector<float> grouped_request_zero_state = request_zero_state;
    std::vector<float> verifier_capture(
        static_cast<size_t>(request_count) * request_width * state_floats,
        -777.0f);
    std::vector<float> speculative_work(
        static_cast<size_t>(request_count) * state_floats,
        -888.0f);
    grouped.bindVerifierStateCaptureWorkspace(
        verifier_capture.data(),
        request_count * request_width,
        state_floats);
    grouped.bindSpeculativeStateWorkspace(
        speculative_work.data(),
        static_cast<int>(speculative_work.size()));
    ASSERT_TRUE(grouped.forwardBatchedRequestsWithHostSeqLens(
        grouped_in_place.data(), weight.data(), bias.data(),
        grouped_in_place.data(), grouped_request_zero_state.data(),
        request_count * request_width,
        request_count,
        request_width,
        channels,
        kernel_size,
        real_rows.data(),
        /*apply_silu=*/true));
    expectByteExactFP32(
        grouped_in_place.data(), expected.data(), expected.size(),
        "CPU request-batched short-conv prefill");
    expectByteExactFP32(
        grouped_request_zero_state.data(), request_zero_state.data(),
        request_zero_state.size(),
        "CPU speculative short-conv leaves live request-zero state unchanged");

    const std::array<int, request_count> restore_rows = {
        accepted_rows[0] - 1,
        request_width + accepted_rows[1] - 1};
    for (int request = 0; request < request_count; ++request)
    {
        expectByteExactFP32(
            verifier_capture.data() +
                static_cast<size_t>(restore_rows[request]) * state_floats,
            serial_published_state[request].data(),
            state_floats,
            "CPU short-conv flattened accepted snapshot");
    }
    std::array<int, request_count> invalid_restore_rows = restore_rows;
    invalid_restore_rows[1] = request_count * request_width;
    EXPECT_FALSE(grouped.restoreVerifierStateCaptureRows(
        grouped_request_zero_state.data(),
        invalid_restore_rows.data(),
        request_count,
        /*stream=*/nullptr));
    expectByteExactFP32(
        grouped_request_zero_state.data(), request_zero_state.data(),
        request_zero_state.size(),
        "CPU rejected short-conv publication is atomic");
    ASSERT_TRUE(grouped.restoreVerifierStateCaptureRows(
        grouped_request_zero_state.data(),
        restore_rows.data(),
        request_count,
        /*stream=*/nullptr));
    expectByteExactFP32(
        grouped_request_zero_state.data(),
        serial_published_state[0].data(),
        state_floats,
        "CPU request-zero short-conv published state");
    grouped.bindVerifierStateCaptureWorkspace(nullptr, 0, 0);
    grouped.bindSpeculativeStateWorkspace(nullptr, 0);
    serial_state = serial_published_state;

    std::array<int, request_count> continuation_rows = {1, 1};
    std::vector<float> continuation_input(
        static_cast<size_t>(request_count) * channels);
    std::vector<float> continuation_expected(continuation_input.size(), 0.0f);
    std::vector<float> continuation_actual(continuation_input.size(), 0.0f);
    for (size_t i = 0; i < continuation_input.size(); ++i)
        continuation_input[i] =
            -0.003f * static_cast<float>(static_cast<int>(i % 29) - 14);
    for (int request = 0; request < request_count; ++request)
    {
        ASSERT_TRUE(serial[request].forward(
            continuation_input.data() + static_cast<size_t>(request) * channels,
            weight.data(), bias.data(),
            continuation_expected.data() + static_cast<size_t>(request) * channels,
            serial_state[request].data(),
            /*seq_len=*/1, channels, kernel_size,
            /*apply_silu=*/true));
    }
    ASSERT_TRUE(grouped.forwardBatchedRequestsWithHostSeqLens(
        continuation_input.data(), weight.data(), bias.data(),
        continuation_actual.data(), grouped_request_zero_state.data(),
        request_count,
        request_count,
        /*request_seq_len=*/1,
        channels,
        kernel_size,
        continuation_rows.data(),
        /*apply_silu=*/true));
    expectByteExactFP32(
        continuation_actual.data(), continuation_expected.data(),
        continuation_expected.size(),
        "CPU request-batched short-conv continuation");

    bool grouped_counter = false;
    for (const auto &record : PerfStatsCollector::snapshot(
             {"kernel.cpu_shortconv_request_batched_grouped_calls"}))
    {
        const auto policy = record.tags.find("execution_policy");
        grouped_counter = grouped_counter ||
                          (policy != record.tags.end() &&
                           policy->second == "request_channel_block_grouped");
    }
    EXPECT_TRUE(grouped_counter);

    bool publication_counter = false;
    for (const auto &record : PerfStatsCollector::snapshot(
             {"kernel.cpu_shortconv_request_batched_state_publications"}))
    {
        const auto policy = record.tags.find("publication_policy");
        publication_counter = publication_counter ||
                              (policy != record.tags.end() &&
                               policy->second == "request_bank_snapshot_copy");
    }
    EXPECT_TRUE(publication_counter);
}

/**
 * @brief CPU merged-QKV capture/publication is byte exact and state-persistent.
 */
TEST(Test__GDNKernels, CPUMergedGDNUnequalRequestBatchMatchesSerialDecodeBytes)
{
    ScopedPerfStatsEnv perfstats;
    constexpr int request_count = 2;
    constexpr int request_width = 4;
    constexpr int n_k_heads = 2;
    constexpr int n_heads = 3;
    constexpr int d_k = 4;
    constexpr int d_v = 3;
    constexpr int global_v_head_offset = 1;
    constexpr int q_src_dim = n_k_heads * d_k;
    constexpr int k_src_dim = n_k_heads * d_k;
    constexpr int v_dim = n_heads * d_v;
    constexpr int qkv_stride = q_src_dim + k_src_dim + v_dim;
    constexpr int state_floats = CPUGDNStateLayout(n_heads,d_k,d_v).floats();
    const std::array<int, request_count> real_rows = {4, 2};
    const std::array<int, request_count> accepted_rows = {3, 1};

    std::vector<float> merged(
        static_cast<size_t>(request_count) * request_width * qkv_stride);
    std::vector<float> alpha(
        static_cast<size_t>(request_count) * request_width * n_heads);
    std::vector<float> beta(alpha.size());
    std::vector<float> a_log(n_heads);
    std::vector<float> dt_bias(n_heads);
    std::vector<float> request_zero_state(state_floats);
    for (size_t i = 0; i < merged.size(); ++i)
        merged[i] = 0.006f * static_cast<float>(static_cast<int>(i % 41) - 20);
    for (size_t i = 0; i < alpha.size(); ++i)
    {
        alpha[i] = -0.17f + 0.003f * static_cast<float>(i % 29);
        beta[i] = 0.21f - 0.004f * static_cast<float>(i % 31);
    }
    for (int head = 0; head < n_heads; ++head)
    {
        a_log[static_cast<size_t>(head)] =
            -0.4f - 0.03f * static_cast<float>(head);
        dt_bias[static_cast<size_t>(head)] =
            0.02f * static_cast<float>(head - 1);
    }
    for (int i = 0; i < state_floats; ++i)
        request_zero_state[static_cast<size_t>(i)] =
            0.0007f * static_cast<float>((i % 17) - 8);

    clearCPUGDNTestHistory(request_zero_state,n_heads,d_k,d_v);
    CPUGatedDeltaNet grouped;
    std::array<CPUGatedDeltaNet, request_count> serial;
    std::array<std::vector<float>, request_count> serial_state = {
        request_zero_state,
        std::vector<float>(state_floats, 0.0f)};
    std::array<std::vector<float>, request_count> serial_published_state =
        serial_state;
    std::vector<float> expected(
        static_cast<size_t>(request_count) * request_width * v_dim,
        0.0f);

    auto run_serial_row = [&](int request,
                              int row,
                              const float *merged_rows,
                              int row_width,
                              const float *alpha_rows,
                              const float *beta_rows,
                              float *output_rows)
    {
        std::array<float, n_heads * d_k> q{};
        std::array<float, n_heads * d_k> k{};
        std::array<float, n_heads * d_v> v{};
        const int flat_row = request * row_width + row;
        const float *source =
            merged_rows + static_cast<size_t>(flat_row) * qkv_stride;
        for (int head = 0; head < n_heads; ++head)
        {
            const int qk_head =
                (head + global_v_head_offset) % n_k_heads;
            std::memcpy(
                q.data() + static_cast<size_t>(head) * d_k,
                source + static_cast<size_t>(qk_head) * d_k,
                static_cast<size_t>(d_k) * sizeof(float));
            std::memcpy(
                k.data() + static_cast<size_t>(head) * d_k,
                source + q_src_dim + static_cast<size_t>(qk_head) * d_k,
                static_cast<size_t>(d_k) * sizeof(float));
            std::memcpy(
                v.data() + static_cast<size_t>(head) * d_v,
                source + q_src_dim + k_src_dim +
                    static_cast<size_t>(head) * d_v,
                static_cast<size_t>(d_v) * sizeof(float));
        }
        ASSERT_TRUE(serial[request].recurrent_step(
            q.data(), k.data(), v.data(),
            alpha_rows + static_cast<size_t>(flat_row) * n_heads,
            beta_rows + static_cast<size_t>(flat_row) * n_heads,
            a_log.data(), dt_bias.data(),
            output_rows + static_cast<size_t>(flat_row) * v_dim,
            serial_state[request].data(),
            n_heads, d_k, d_v,
            /*use_qk_l2norm=*/true));
    };

    std::vector<float> serial_candidates(static_cast<size_t>(request_count) * request_width * state_floats);
    for (int request = 0; request < request_count; ++request)
    {
        for (int row = 0; row < real_rows[request]; ++row)
        {
            run_serial_row(
                request, row, merged.data(), request_width,
                alpha.data(), beta.data(), expected.data());
            std::copy(serial_state[request].begin(), serial_state[request].end(),
                serial_candidates.begin() + static_cast<size_t>(request * request_width + row) * state_floats);
            if (row + 1 == accepted_rows[request])
                serial_published_state[request] = serial_state[request];
        }
    }

    std::vector<float> actual(expected.size(), -123.0f);
    std::vector<float> grouped_request_zero_state = request_zero_state;
    std::vector<float> verifier_capture(
        static_cast<size_t>(request_count) * request_width * state_floats,
        -777.0f);
    CPUGDNCompactTestCapture compact_capture(grouped, n_heads, d_k, d_v, request_width, request_count);
    ASSERT_TRUE(grouped.chunkForwardBatchedMergedQKVWithHostSeqLens(
        merged.data(), qkv_stride,
        alpha.data(), beta.data(),
        a_log.data(), dt_bias.data(),
        actual.data(), grouped_request_zero_state.data(),
        request_count * request_width,
        request_count,
        request_width,
        n_k_heads,
        n_heads,
        d_k,
        d_v,
        global_v_head_offset,
        /*use_qk_l2norm=*/true,
        real_rows.data()));
    expectByteExactFP32(
        actual.data(), expected.data(), expected.size(),
        "CPU merged-QKV request-batched GDN prefill");
    expectByteExactFP32(
        grouped_request_zero_state.data(), request_zero_state.data(),
        request_zero_state.size(),
        "CPU speculative GDN leaves live request-zero state unchanged");

    for (int request = 0; request < request_count; ++request)
        for (int row = 0; row < request_width; ++row)
        {
            const int flat = request * request_width + row;
            float *observed = verifier_capture.data() + static_cast<size_t>(flat) * state_floats;
            if (row < real_rows[request])
            {
                ASSERT_TRUE(grouped.restoreVerifierStateCaptureRow(observed, flat, nullptr));
                expectByteExactFP32(observed, serial_candidates.data() + static_cast<size_t>(flat) * state_floats,
                    state_floats, "CPU compact request candidate state");
            }
            else EXPECT_FALSE(grouped.restoreVerifierStateCaptureRow(observed, flat, nullptr));
        }

    const std::array<int, request_count> restore_rows = {
        accepted_rows[0] - 1,
        request_width + accepted_rows[1] - 1};
    for (int request = 0; request < request_count; ++request)
    {
        expectByteExactFP32(
            verifier_capture.data() +
                static_cast<size_t>(restore_rows[request]) * state_floats,
            serial_published_state[request].data(),
            state_floats,
            "CPU GDN flattened accepted snapshot");
    }
    std::array<int, request_count> invalid_restore_rows = restore_rows;
    invalid_restore_rows[1] = request_count * request_width;
    EXPECT_FALSE(grouped.restoreVerifierStateCaptureRows(
        grouped_request_zero_state.data(),
        invalid_restore_rows.data(),
        request_count,
        /*stream=*/nullptr));
    expectByteExactFP32(
        grouped_request_zero_state.data(), request_zero_state.data(),
        request_zero_state.size(),
        "CPU rejected GDN publication is atomic");
    ASSERT_TRUE(grouped.restoreVerifierStateCaptureRows(
        grouped_request_zero_state.data(),
        restore_rows.data(),
        request_count,
        /*stream=*/nullptr));
    expectByteExactFP32(
        grouped_request_zero_state.data(),
        serial_published_state[0].data(),
        state_floats,
        "CPU request-zero GDN published state");
    grouped.bindVerifierStateCaptureWorkspace(nullptr, 0, 0);
    grouped.bindCPUSharedStateCapture(nullptr,0,0);
    serial_state = serial_published_state;

    std::array<int, request_count> continuation_rows = {1, 1};
    std::vector<float> continuation_merged(
        static_cast<size_t>(request_count) * qkv_stride);
    std::vector<float> continuation_alpha(
        static_cast<size_t>(request_count) * n_heads);
    std::vector<float> continuation_beta(continuation_alpha.size());
    for (size_t i = 0; i < continuation_merged.size(); ++i)
        continuation_merged[i] =
            -0.005f * static_cast<float>(static_cast<int>(i % 37) - 18);
    for (size_t i = 0; i < continuation_alpha.size(); ++i)
    {
        continuation_alpha[i] = -0.11f + 0.002f * static_cast<float>(i);
        continuation_beta[i] = 0.13f - 0.003f * static_cast<float>(i);
    }
    std::vector<float> continuation_expected(
        static_cast<size_t>(request_count) * v_dim, 0.0f);
    std::vector<float> continuation_actual(continuation_expected.size(), 0.0f);
    for (int request = 0; request < request_count; ++request)
    {
        run_serial_row(
            request, /*row=*/0,
            continuation_merged.data(), /*row_width=*/1,
            continuation_alpha.data(), continuation_beta.data(),
            continuation_expected.data());
    }
    ASSERT_TRUE(grouped.chunkForwardBatchedMergedQKVWithHostSeqLens(
        continuation_merged.data(), qkv_stride,
        continuation_alpha.data(), continuation_beta.data(),
        a_log.data(), dt_bias.data(),
        continuation_actual.data(), grouped_request_zero_state.data(),
        request_count,
        request_count,
        /*request_seq_len=*/1,
        n_k_heads,
        n_heads,
        d_k,
        d_v,
        global_v_head_offset,
        /*use_qk_l2norm=*/true,
        continuation_rows.data()));
    expectByteExactFP32(
        continuation_actual.data(), continuation_expected.data(),
        continuation_expected.size(),
        "CPU merged-QKV request-batched GDN continuation");

    bool grouped_counter = false;
    for (const auto &record : PerfStatsCollector::snapshot(
             {"kernel.cpu_gdn_request_batched_grouped_calls"}))
    {
        const auto policy = record.tags.find("execution_policy");
        grouped_counter = grouped_counter ||
                          (policy != record.tags.end() &&
                           policy->second == "request_head_fixed_epoch");
    }
    EXPECT_TRUE(grouped_counter);

    bool publication_counter = false;
    for (const auto &record : PerfStatsCollector::snapshot(
             {"kernel.cpu_gdn_request_batched_state_publications"}))
    {
        const auto policy = record.tags.find("publication_policy");
        publication_counter = publication_counter ||
                              (policy != record.tags.end() &&
                               policy->second == "request_bank_snapshot_copy");
    }
    EXPECT_TRUE(publication_counter);
}

/** @brief Real CPU four-source stage, tiny head-consistent geometry, no GPU startup. */
TEST(Test__GDNKernels, Projection_QKVTwoTermFourDistinctSourcesSmallCPU)
{
    llaminar::v2::ThreadCountGuard threads(1);
    auto context = makeCPUContext();
    test::GDNQKVBundleFixture fixture(DeviceId::cpu(), *context, nullptr, nullptr,
        64, {128, 64, 2, 2});
    fixture.prove();
}

/** @brief Expanded QKV source support still owns a distinct real native engine. */
TEST(Test__GDNKernels, Projection_QKVTwoTermMixedNativeSourcesSmallCPU)
{
    llaminar::v2::ThreadCountGuard threads(1);
    auto context = makeCPUContext();
    test::GDNQKVBundleFixture fixture(DeviceId::cpu(), *context, nullptr, nullptr,
        64, {128, 64, 2, 2}, TensorType::Q4_0);
    fixture.prove();
}

/**
 * @brief Compact capture rejects incomplete admission before mutating live bytes.
 */
TEST(Test__GDNKernels, CPUCompactCaptureRejectsUndersizedSlotsAndInvalidBindingAtomically)
{
    constexpr int rows=2,heads=1,dk=3,dv=5;
    const CPUGDNStateLayout layout(heads,dk,dv);
    const std::vector<float> q(rows*dk,0.125f),k(rows*dk,0.25f),v(rows*dv,0.375f),
        alpha(rows,0.1f),beta(rows,0.2f),a(heads,-0.3f),bias(heads,0.05f);
    CPUGatedDeltaNet kernel;
    CPUGDNCompactTestCapture capture(kernel,heads,dk,dv,rows);
    std::vector<float> state(layout.floats(),0.0f),output(rows*dv,-1234.0f);
    const auto initial=state,poison=output;
    kernel.bindCPUSharedStateCapture(capture.slots.data(),capture.slots.size()-1,rows);
    EXPECT_FALSE(kernel.chunk_forward(q.data(),k.data(),v.data(),alpha.data(),beta.data(),
        a.data(),bias.data(),output.data(),state.data(),rows,heads,dk,dv,8,true));
    expectByteExactFP32(state.data(),initial.data(),initial.size(),"undersized compact admission state");
    expectByteExactFP32(output.data(),poison.data(),poison.size(),"undersized compact admission output");
    EXPECT_FALSE(kernel.restoreVerifierStateCaptureRow(state.data(),0,nullptr));
    EXPECT_THROW(kernel.bindCPUSharedStateCapture(capture.slots.data(),capture.slots.size(),0),std::invalid_argument);
    EXPECT_THROW(kernel.bindCPUSharedStateCapture(nullptr,capture.slots.size(),rows),std::invalid_argument);
}

/**
 * @brief Ragged transactions retain every live candidate and reject empty rows.
 */
TEST(Test__GDNKernels, CPUCompactCaptureEmptyAndRaggedRequestsMatchEverySerialCandidate)
{
    constexpr int requests = 3, width = 3, heads = 2, dk = 7, dv = 5;
    const CPUGDNStateLayout layout(heads, dk, dv);
    const std::array<int, requests> live = {0, 3, 1};
    std::vector<float> q(requests * width * heads * dk), k(q.size()),
        v(requests * width * heads * dv), alpha(requests * width * heads), beta(alpha.size()),
        a(heads, -0.3f), bias(heads, 0.1f), output(v.size(), -1234.0f), expected(v.size(), 0.0f),
        state(layout.floats(), 0.0f), observed(layout.floats(), -777.0f);
    for (size_t i = 0; i < q.size(); ++i) { q[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 32.0f; k[i] = q[i] * 0.5f; }
    for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<float>(static_cast<int>(i % 19) - 9) / 64.0f;
    CPUGatedDeltaNet grouped;
    CPUGDNCompactTestCapture capture(grouped, heads, dk, dv, width, requests);
    ASSERT_TRUE(grouped.chunkForwardBatchedRequestsWithHostSeqLens(q.data(), k.data(), v.data(),
        alpha.data(), beta.data(), a.data(), bias.data(), output.data(), state.data(),
        requests * width, requests, width, heads, dk, dv, 8, true, live.data()));
    for (int request = 0; request < requests; ++request)
    {
        CPUGatedDeltaNet serial;
        std::vector<float> serial_state(layout.floats(), 0.0f);
        for (int row = 0; row < width; ++row)
        {
            const int flat = request * width + row;
            if (row >= live[request])
            {
                const auto poison = observed;
                EXPECT_FALSE(grouped.restoreVerifierStateCaptureRow(observed.data(), flat, nullptr));
                expectByteExactFP32(observed.data(), poison.data(), poison.size(), "inactive compact observation is atomic");
                continue;
            }
            ASSERT_TRUE(serial.recurrent_step(q.data() + flat * heads * dk, k.data() + flat * heads * dk,
                v.data() + flat * heads * dv, alpha.data() + flat * heads, beta.data() + flat * heads,
                a.data(), bias.data(), expected.data() + flat * heads * dv, serial_state.data(), heads, dk, dv, true));
            ASSERT_TRUE(grouped.restoreVerifierStateCaptureRow(observed.data(), flat, nullptr));
            expectByteExactFP32(observed.data(), serial_state.data(), observed.size(), "ragged compact candidate");
        }
    }
    expectByteExactFP32(output.data(), expected.data(), expected.size(), "empty/ragged compact outputs");
    const auto initial = state;
    const std::array<int, requests> invalid = {0, 5, 6};
    EXPECT_FALSE(grouped.restoreVerifierStateCaptureRows(state.data(), invalid.data(), requests, nullptr));
    expectByteExactFP32(state.data(), initial.data(), initial.size(), "empty request publication rejection is atomic");
    const std::array<int, requests> accepted = {-1, 5, 6};
    ASSERT_TRUE(grouped.restoreVerifierStateCaptureRows(state.data(), accepted.data(), requests, nullptr));
    expectByteExactFP32(state.data(), initial.data(), initial.size(), "empty request preserves public request zero");
}

/** @brief Failed execution, rebind, and unbind retire every prior compact candidate. */
TEST(Test__GDNKernels, CPUCompactStageRejectsStaleCandidatesAfterLifecycleChanges)
{
    ensureCPUBackendForWorkspace();
    RecordingGatedDeltaNet kernel;
    const CPUGDNStateLayout layout(2, 4, 4);
    std::vector<float> state(layout.floats(), 0.0f);
    GDNRecurrenceStage::Params p;
    p.device_id = DeviceId::cpu(); p.kernel = &kernel;
    p.seq_len = 2; p.n_heads = 2; p.n_k_heads = 2; p.d_k = 4; p.d_v = 4;
    p.verifier_state_capture_rows = 2; p.speculative_state_slot_rows = 2;
    p.recurrence_state = state.data();
    GDNRecurrenceStage stage(p);
    const auto requirements = stage.getWorkspaceRequirements(2);
    DeviceWorkspaceManager workspace(DeviceId::cpu(), requirements.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(workspace.allocate(requirements));
    stage.bindWorkspace(&workspace);
    float *slots = kernel.compact_slots;
    ASSERT_NE(slots, nullptr);
    seedCPUGDNCompactTestTransaction(slots, 2, 4, 4, 2, 1000.0f);
    ASSERT_TRUE(stage.planCPUVerifierStateRestoreRow(1).ready());
    const auto initial = state;
    EXPECT_FALSE(stage.execute(nullptr));
    EXPECT_FALSE(stage.planCPUVerifierStateRestoreRow(1).ready());
    expectByteExactFP32(state.data(), initial.data(), state.size(), "failed execution preserves live state");
    seedCPUGDNCompactTestTransaction(slots, 2, 4, 4, 2, 2000.0f);
    ASSERT_TRUE(stage.planCPUVerifierStateRestoreRow(1).ready());
    stage.bindWorkspace(&workspace);
    EXPECT_FALSE(stage.planCPUVerifierStateRestoreRow(1).ready());
    seedCPUGDNCompactTestTransaction(slots, 2, 4, 4, 2, 3000.0f);
    ASSERT_TRUE(stage.planCPUVerifierStateRestoreRow(1).ready());
    stage.unbindWorkspace();
    EXPECT_FALSE(stage.planCPUVerifierStateRestoreRow(1).ready());
    expectByteExactFP32(state.data(), initial.data(), state.size(), "binding changes preserve live state");
}

/**
 * @brief Real request-grouped stage publication scatters independent compact prefixes.
 *
 * The production stage owns the arena binding and generation, the production
 * publisher validates the whole ragged batch, and serial recurrent_step is the
 * byte oracle. Empty request zero and a later invalid request expose accidental
 * primary-bank writes and partial publication. Continuation uses the retained
 * request bank after capture detachment, never a reconstructed live state.
 */
TEST(Test__GDNKernels, CPUCompactStageMultiRequestPublicationMatchesSerialContinuation)
{
    llaminar::v2::ThreadCountGuard threads(1);
    ensureCPUBackendForWorkspace();
    constexpr int requests = 3, width = 3, heads = 2, dk = 7, dv = 5;
    constexpr int qstride = heads * dk, vstride = heads * dv;
    const CPUGDNStateLayout layout(heads, dk, dv);
    const std::vector<int> live{0, 3, 1};
    const std::array<int, requests> accepted{0, 2, 1};
    std::vector<float> q(requests * width * qstride), k(q.size()),
        v(requests * width * vstride), alpha(requests * width * heads), beta(alpha.size()),
        a(heads, -0.3f), bias(heads, 0.05f), state(layout.floats(), 0.0f);
    for (size_t i = 0; i < q.size(); ++i)
    {
        q[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 64.0f;
        k[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 128.0f;
    }
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = static_cast<float>(static_cast<int>(i % 31) - 15) / 64.0f;
    for (size_t i = 0; i < alpha.size(); ++i)
    {
        alpha[i] = static_cast<float>(static_cast<int>(i % 11) - 5) / 32.0f;
        beta[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 32.0f;
    }
    auto qt = makeFP32({requests * width, qstride}, q.data());
    auto kt = makeFP32({requests * width, qstride}, k.data());
    auto vt = makeFP32({requests * width, vstride}, v.data());
    auto at = makeFP32({requests * width, heads}, alpha.data());
    auto bt = makeFP32({requests * width, heads}, beta.data());
    auto alog = makeFP32({heads}, a.data());
    auto dt = makeFP32({heads}, bias.data());
    auto output = makeFP32({requests * width, vstride});
    auto context = makeCPUContext();
    CPUGatedDeltaNet grouped;
    GDNRecurrenceStage::Params params;
    params.device_id = DeviceId::cpu(); params.kernel = &grouped;
    params.Q = qt.get(); params.K = kt.get(); params.V = vt.get();
    params.alpha = at.get(); params.beta = bt.get(); params.A_log = alog.get(); params.dt_bias = dt.get();
    params.output = output.get(); params.recurrence_state = state.data();
    params.seq_len = requests * width; params.request_count = requests; params.request_seq_len = width;
    params.request_seq_lens_host = &live;
    params.n_heads = params.n_k_heads = heads; params.d_k = dk; params.d_v = dv;
    params.verifier_state_capture_rows = requests * width;
    params.speculative_state_slot_rows = requests * width;
    params.use_qk_l2norm = true;
    std::unique_ptr<DeviceWorkspaceManager> workspace; // Outlives every stage borrow, including assertion exits.
    GDNRecurrenceStage stage(params);
    const auto requirements = stage.getWorkspaceRequirements(requests * width);
    ASSERT_EQ(requirements.buffers.size(), 1u);
    workspace = std::make_unique<DeviceWorkspaceManager>(
        DeviceId::cpu(), requirements.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(workspace->allocate(requirements));
    stage.bindWorkspace(workspace.get());
    ASSERT_TRUE(stage.execute(context.get()));
    auto bank = grouped.cpuRequestStateBankView();
    ASSERT_TRUE(bank.contains(requests, layout.floats()));
    const std::vector<float> bank_before(bank.storage.begin(), bank.storage.end());
    const auto primary_before = state;
    const auto &slot_name = requirements.buffers.front().name;
    const auto *slots = static_cast<const std::byte *>(workspace->getBuffer(slot_name));
    const size_t slot_bytes = workspace->getBufferSize(slot_name);
    ASSERT_NE(slots, nullptr);
    const std::vector<std::byte> candidates(slots, slots + slot_bytes);

    std::array<CPUGatedDeltaNet, requests> serial;
    std::array<std::vector<float>, requests> serial_state;
    std::array<std::vector<float>, requests> published_state;
    std::vector<float> expected(v.size(), 0.0f);
    for (int request = 0; request < requests; ++request)
    {
        serial_state[request].assign(layout.floats(), 0.0f);
        published_state[request] = serial_state[request];
        for (int row = 0; row < live[request]; ++row)
        {
            const int flat = request * width + row;
            ASSERT_TRUE(serial[request].recurrent_step(q.data() + flat * qstride, k.data() + flat * qstride,
                v.data() + flat * vstride, alpha.data() + flat * heads, beta.data() + flat * heads,
                a.data(), bias.data(), expected.data() + flat * vstride, serial_state[request].data(),
                heads, dk, dv, true));
            if (row + 1 == accepted[request]) published_state[request] = serial_state[request];
        }
    }
    expectByteExactFP32(output->data(), expected.data(), expected.size(), "real compact request stage outputs");
    MTPSpecStepPlanBatch batch;
    batch.ok = true; batch.request_count = requests;
    for (int request = 0; request < requests; ++request)
    {
        MTPSpecStepPlan step;
        step.request_index = request; step.request_id = 42 + request;
        step.draft_count = width - 1; step.target_rows = width;
        step.accepted_count = accepted[request];
        batch.steps.push_back(step);
    }
    const std::array<int, requests> bad_rows{-1, width + 1, 2 * width + 2};
    const auto rejected = publishAcceptedMTPSpecStateFromVerifierRows(
        batch, bad_rows.data(), {&stage}, DeviceId::cpu(), nullptr, true);
    EXPECT_FALSE(rejected.ok);
    expectByteExactFP32(bank.storage.data(), bank_before.data(), bank_before.size(), "late bad row preserves every request");
    expectByteExactFP32(state.data(), primary_before.data(), state.size(), "late bad row preserves primary state");
    EXPECT_EQ(std::memcmp(slots, candidates.data(), slot_bytes), 0);
    const std::array<int, requests> selected{-1, width + 1, 2 * width};
    const auto result = publishAcceptedMTPSpecStateFromVerifierRows(
        batch, selected.data(), {&stage}, DeviceId::cpu(), nullptr, true);
    ASSERT_TRUE(result.ok) << result.error;
    for (int request = 0; request < requests; ++request)
        expectByteExactFP32(bank.storage.data() + request * layout.floats(), published_state[request].data(),
            layout.floats(), "stage compact accepted request state");
    expectByteExactFP32(state.data(), published_state[0].data(), state.size(), "empty primary request remains unchanged");
    EXPECT_EQ(std::memcmp(slots, candidates.data(), slot_bytes), 0);
    // Detachment retires only the three per-head protocol words. Check every
    // remaining byte, including header padding and unused retained capacity,
    // against the original immutable candidate allocation.
    auto retired_candidates = candidates;
    const size_t head_floats = CPUSharedGDNSnapshots::headFloats(layout, width);
    const std::array<uint32_t, 3> retired_protocol{};
    ASSERT_LE(static_cast<size_t>(requests * heads) * head_floats * sizeof(float), slot_bytes);
    for (int request = 0; request < requests; ++request)
        for (int head = 0; head < heads; ++head)
        {
            const size_t offset = (static_cast<size_t>(request) * heads + head) * head_floats * sizeof(float);
            std::memcpy(retired_candidates.data() + offset, retired_protocol.data(), sizeof(retired_protocol));
        }
    const auto expect_retired_candidates = [&]()
    {
        EXPECT_EQ(std::memcmp(slots, retired_candidates.data(), slot_bytes), 0)
            << "Retirement may change protocol words but never retained payload or padding";
        for (int request = 0; request < requests; ++request)
            for (int head = 0; head < heads; ++head)
            {
                const size_t offset = (static_cast<size_t>(request) * heads + head) * head_floats;
                std::array<uint32_t, 3> protocol;
                std::memcpy(protocol.data(), slots + offset * sizeof(float), sizeof(protocol));
                EXPECT_EQ(protocol, retired_protocol);
                CPUSharedGDNSnapshots view(layout,
                    static_cast<float *>(workspace->getBuffer(slot_name)) + offset, width);
                for (int row = 0; row < width; ++row)
                    EXPECT_FALSE(view.validRow(row)) << "Retired request=" << request << " head=" << head << " row=" << row;
            }
    };
    stage.unbindWorkspace();
    expect_retired_candidates();
    serial_state = published_state;
    const std::array<int, requests> continuation_live{1, 1, 1};
    std::vector<float> continuation_expected(requests * vstride), continuation_actual(requests * vstride);
    for (int request = 0; request < requests; ++request)
        ASSERT_TRUE(serial[request].recurrent_step(q.data() + request * qstride, k.data() + request * qstride,
            v.data() + request * vstride, alpha.data() + request * heads, beta.data() + request * heads,
            a.data(), bias.data(), continuation_expected.data() + request * vstride,
            serial_state[request].data(), heads, dk, dv, true));
    ASSERT_TRUE(grouped.chunkForwardBatchedRequestsWithHostSeqLens(q.data(), k.data(), v.data(), alpha.data(), beta.data(),
        a.data(), bias.data(), continuation_actual.data(), state.data(), requests, requests, 1,
        heads, dk, dv, 8, true, continuation_live.data()));
    expectByteExactFP32(continuation_actual.data(), continuation_expected.data(), continuation_expected.size(),
        "accepted compact request continuation outputs");
    bank = grouped.cpuRequestStateBankView();
    for (int request = 0; request < requests; ++request)
        expectByteExactFP32(bank.storage.data() + request * layout.floats(), serial_state[request].data(),
            layout.floats(), "accepted compact request continuation state");
    expectByteExactFP32(state.data(), serial_state[0].data(), state.size(), "continued primary state matches request zero");
    expect_retired_candidates();
}

/**
 * @brief Captured capacity fixes compact addressing across large-small-large replay.
 *
 * Nine rows cross an epoch boundary and make the second head's compact base differ
 * from a two-row view. Every candidate is materialized and checked against serial
 * decode; after the small replay, old high-row candidates must be invalid.
 */
TEST(Test__GDNKernels, CPUCompactStageLargeSmallLargeReplayUsesFixedAdmittedCapacity)
{
    ensureCPUBackendForWorkspace();
    constexpr int capacity = 9, heads = 2, dk = 7, dv = 5;
    const CPUGDNStateLayout layout(heads, dk, dv);
    std::vector<float> q(capacity * heads * dk), k(q.size()), v(capacity * heads * dv),
        alpha(capacity * heads), beta(alpha.size()), a(heads, -0.3f), bias(heads, 0.05f),
        initial(layout.floats(), 0.0f), state = initial;
    for (size_t i = 0; i < q.size(); ++i)
    {
        q[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 64.0f;
        k[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 128.0f;
    }
    for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<float>(static_cast<int>(i % 31) - 15) / 64.0f;
    auto qt = makeFP32({capacity, heads * dk}, q.data());
    auto kt = makeFP32({capacity, heads * dk}, k.data());
    auto vt = makeFP32({capacity, heads * dv}, v.data());
    auto at = makeFP32({capacity, heads}, alpha.data());
    auto bt = makeFP32({capacity, heads}, beta.data());
    auto a_t = makeFP32({heads}, a.data());
    auto bias_t = makeFP32({heads}, bias.data());
    auto output = makeFP32({capacity, heads * dv});
    auto context = makeCPUContext();
    CPUGatedDeltaNet grouped;
    GDNRecurrenceStage::Params p;
    p.device_id = DeviceId::cpu(); p.kernel = &grouped;
    p.Q = qt.get(); p.K = kt.get(); p.V = vt.get();
    p.alpha = at.get(); p.beta = bt.get(); p.A_log = a_t.get(); p.dt_bias = bias_t.get();
    p.output = output.get(); p.recurrence_state = state.data();
    p.seq_len = capacity; p.n_heads = heads; p.n_k_heads = heads; p.d_k = dk; p.d_v = dv;
    p.verifier_state_capture_rows = capacity; p.speculative_state_slot_rows = capacity;
    p.use_qk_l2norm = true;
    GDNRecurrenceStage stage(p);
    const auto requirements = stage.getWorkspaceRequirements(capacity);
    DeviceWorkspaceManager workspace(DeviceId::cpu(), requirements.total_bytes_with_alignment() + 1024);
    ASSERT_TRUE(workspace.allocate(requirements));
    stage.bindWorkspace(&workspace);
    for (const int live : {capacity, 2, capacity})
    {
        SCOPED_TRACE(::testing::Message() << "live=" << live);
        std::copy(initial.begin(), initial.end(), state.begin());
        stage.updateDynamicParams(0, live);
        ASSERT_TRUE(stage.execute(context.get()));
        expectByteExactFP32(state.data(), initial.data(), state.size(), "compact replay preserves live input");
        CPUGatedDeltaNet serial;
        auto serial_state = initial;
        std::vector<float> expected(live * heads * dv);
        for (int row = 0; row < live; ++row)
        {
            ASSERT_TRUE(serial.recurrent_step(q.data() + row * heads * dk, k.data() + row * heads * dk,
                v.data() + row * heads * dv, alpha.data() + row * heads, beta.data() + row * heads,
                a.data(), bias.data(), expected.data() + row * heads * dv, serial_state.data(), heads, dk, dv, true));
            ASSERT_TRUE(stage.restoreVerifierStateCaptureRow(row, nullptr));
            expectByteExactFP32(state.data(), serial_state.data(), state.size(), "compact replay candidate bytes");
        }
        expectByteExactFP32(output->data(), expected.data(), expected.size(), "compact replay output bytes");
        if (live < capacity)
            for (int row = live; row < capacity; ++row)
                EXPECT_FALSE(stage.planCPUVerifierStateRestoreRow(row).ready()) << "stale row=" << row;
    }
}

/**
 * @brief Pure compact plans reject a canonical live-state alias anywhere in slots.
 *
 * No mutable work allocation exists. A valid plan changes neither retained input
 * nor live state, and a malformed destination at the end of the full logical
 * slot extent is rejected before any output bytes are written.
 */
TEST(Test__GDNKernels, CPUCompactStageRejectsLiveSlotAliasBeforePublication)
{
    ensureCPUBackendForWorkspace();
    RecordingGatedDeltaNet kernel;
    const CPUGDNStateLayout layout(2,4,4);
    std::vector<float> state(layout.floats(),-1234.0f);
    GDNRecurrenceStage::Params params;
    params.device_id=DeviceId::cpu(); params.kernel=&kernel;
    params.seq_len=2; params.n_heads=2; params.n_k_heads=2; params.d_k=4; params.d_v=4;
    params.verifier_state_capture_rows=2; params.speculative_state_slot_rows=2;
    params.recurrence_state=state.data();
    GDNRecurrenceStage stage(params);
    const auto requirements=stage.getWorkspaceRequirements(2);
    ASSERT_EQ(requirements.buffers.size(),1U);
    DeviceWorkspaceManager workspace(DeviceId::cpu(),requirements.total_bytes_with_alignment()+1024);
    ASSERT_TRUE(workspace.allocate(requirements));
    stage.bindWorkspace(&workspace);
    float *slots=kernel.compact_slots;
    ASSERT_NE(slots,nullptr);
    seedCPUGDNCompactTestTransaction(slots,2,4,4,2,1000.0f);
    const std::vector<float> slots_before(slots,slots+kernel.compact_slot_floats);
    const auto live_before=state;
    const auto pure_plan=stage.planCPUVerifierStateRestoreRow(1);
    ASSERT_TRUE(pure_plan.ready());
    ASSERT_TRUE(pure_plan.shared_gdn_prefix.has_value());
    EXPECT_EQ(pure_plan.source,slots);
    EXPECT_EQ(pure_plan.destination,state.data());
    expectByteExactFP32(slots,slots_before.data(),slots_before.size(),"valid plan preserves immutable slots");
    expectByteExactFP32(state.data(),live_before.data(),state.size(),"valid plan preserves canonical live state");
    auto &malformed=const_cast<GDNRecurrenceStage::Params &>(stage.getParams());
    malformed.recurrence_state=slots+kernel.compact_slot_floats-1;
    const auto rejected=stage.planCPUVerifierStateRestoreRow(1);
    EXPECT_EQ(rejected.status,CPUVerifierStateRestorePlanStatus::Invalid);
    expectByteExactFP32(slots,slots_before.data(),slots_before.size(),"rejected alias preserves every slot byte");
    expectByteExactFP32(state.data(),live_before.data(),state.size(),"rejected alias preserves original live state");
}

/**
 * @brief Aligned equal-sized payloads never advertise rows beyond logical admission.
 *
 * The 1/2-row tiny geometry shares a physical span. The 8/9-row geometry also
 * shares a span while moving the raw-log base by one checkpoint, so reverse byte
 * inference could silently corrupt replay identity. Fixed declared capacity
 * survives small/large parameter updates and rejects a physically fitting extra
 * row before any production recurrence output or canonical state is changed.
 */
TEST(Test__GDNKernels, CPUCompactAlignedLogicalCapacityIgnoresPhysicalPadding)
{
    ensureCPUBackendForWorkspace();
    for(const int requests : {1,3})
        for(const int declared : {1,8})
        {
            const int dk=declared==1 ? 1 : 2,dv=dk,heads=2;
            SCOPED_TRACE(::testing::Message()<<"requests="<<requests<<" declared="<<declared);
            RecordingGatedDeltaNet recorder;
            const CPUGDNStateLayout layout(heads,dk,dv);
            const CPUSharedGDNLogicalCapacity capacity(requests*declared,requests);
            ASSERT_EQ(CPUSharedGDNSnapshots::headFloats(layout,declared),
                CPUSharedGDNSnapshots::headFloats(layout,declared+1));
            std::vector<float> state(layout.floats(),0.0f);
            GDNRecurrenceStage::Params params;
            params.device_id=DeviceId::cpu(); params.kernel=&recorder;
            params.seq_len=requests; params.request_count=requests; params.request_seq_len=1;
            params.n_heads=heads; params.n_k_heads=heads; params.d_k=dk; params.d_v=dv;
            params.speculative_state_slot_rows=capacity.flatRows(); params.recurrence_state=state.data();
            GDNRecurrenceStage stage(params);
            const auto requirements=stage.getWorkspaceRequirements(1);
            ASSERT_EQ(requirements.buffers.size(),1u);
            EXPECT_EQ(requirements.buffers.front().size_bytes,capacity.slotFloats(layout)*sizeof(float));
            DeviceWorkspaceManager workspace(DeviceId::cpu(),requirements.total_bytes_with_alignment()+1024);
            ASSERT_TRUE(workspace.allocate(requirements));
            for(const int live_width : {declared,1,declared,declared+1})
            {
                stage.updateDynamicParams(0,live_width);
                stage.bindWorkspace(&workspace);
                EXPECT_EQ(recorder.capture_rows,capacity.flatRows());
                EXPECT_EQ(recorder.compact_rows,capacity.flatRows());
                EXPECT_EQ(recorder.compact_slot_floats,capacity.slotFloats(layout));
            }
            // Exercise the production admission check with the same exact
            // manager-owned payload, rather than only inspecting mock metadata.
            CPUGatedDeltaNet kernel;
            kernel.bindVerifierStateCaptureWorkspace(recorder.compact_slots,capacity.flatRows(),layout.floats());
            kernel.bindCPUSharedStateCapture(recorder.compact_slots,recorder.compact_slot_floats,capacity.flatRows());
            const int attempted_width=declared+1,rows=requests*attempted_width;
            std::vector<float> q(rows*heads*dk,0.125f),k(q.size(),0.25f),v(rows*heads*dv,0.375f),
                gates(rows*heads,0.1f),a(heads,-0.3f),bias(heads,0.0f),output(v.size(),-1234.0f);
            const auto before=state,poison=output;
            bool admitted=false;
            if(requests==1)
                admitted=kernel.chunk_forward(q.data(),k.data(),v.data(),gates.data(),gates.data(),a.data(),bias.data(),
                    output.data(),state.data(),rows,heads,dk,dv,8,false);
            else
            {
                const std::vector<int> lengths(requests,attempted_width);
                admitted=kernel.chunkForwardBatchedRequestsWithHostSeqLens(q.data(),k.data(),v.data(),gates.data(),gates.data(),
                    a.data(),bias.data(),output.data(),state.data(),rows,requests,attempted_width,heads,dk,dv,8,false,lengths.data());
            }
            EXPECT_FALSE(admitted);
            EXPECT_EQ(state,before);
            EXPECT_EQ(output,poison);
        }
}

/** @brief Production counters prove fused initial retention and boundary derivation. */
TEST(Test__GDNKernels, CPUCompactFusedRetentionCountersExcludeCompleteCopyPasses)
{
    ScopedPerfStatsEnv perfstats;
    constexpr int rows=9,heads=2,dk=7,dv=65;
    const CPUGDNStateLayout layout(heads,dk,dv);
    CPUGatedDeltaNet kernel;
    CPUGDNCompactTestCapture capture(kernel,heads,dk,dv,rows);
    std::vector<float> q(rows*heads*dk,0.125f),k(q.size(),0.25f),v(rows*heads*dv,0.375f),
        gates(rows*heads,0.1f),a(heads,-0.3f),bias(heads,0.0f),state(layout.floats(),0.0f),output(v.size());
    const auto initial=state;
    ASSERT_TRUE(kernel.chunk_forward(q.data(),k.data(),v.data(),gates.data(),gates.data(),a.data(),bias.data(),
        output.data(),state.data(),rows,heads,dk,dv,8,false));
    EXPECT_EQ(state,initial);
    const auto expect_counter=[](const char *name,double expected)
    {
        const auto records=PerfStatsCollector::snapshot({std::string("kernel.")+name});
        EXPECT_FALSE(records.empty())<<name;
        double value=0;
        for(const auto &record : records) value+=record.value;
        EXPECT_DOUBLE_EQ(value,expected)<<name;
    };
    const double matrix_bytes=static_cast<double>(heads)*dk*dv*sizeof(float);
    expect_counter("cpu_gdn_shared_candidate_rows",heads*rows);
    expect_counter("cpu_gdn_shared_initial_checkpoint_fused_stores",heads);
    expect_counter("cpu_gdn_shared_initial_checkpoint_fused_store_bytes",matrix_bytes);
    expect_counter("cpu_gdn_shared_derived_checkpoint_writes",heads);
    expect_counter("cpu_gdn_shared_derived_checkpoint_write_bytes",matrix_bytes);
    expect_counter("cpu_gdn_shared_explicit_checkpoint_copy_passes",0);
    expect_counter("cpu_gdn_shared_explicit_checkpoint_copy_bytes",0);
    expect_counter("cpu_gdn_shared_mutable_bank_copy_bytes",0);
}

namespace llaminar2
{
    /** @brief Test-only access to the real private collective choice boundary. */
    class CPUGDNObservationTestPeer
    {
    public:
        /**
         * @brief Participate in the existing owner boundary without model work.
         * @param kernel Actual CPU owner whose transient choice is being sealed.
         * @return This team member's immutable choice for its current call.
         */
        static bool seal(CPUGatedDeltaNet &kernel) { return kernel.beginEpochCounterObservations(); }
    };
}

/** @brief Actual CPU owners preserve all fifteen counters across team/call lifecycles. */
TEST(Test__GDNKernels, CPUCompactCounterBatchesPreserveCountsAcrossTeamsAndRequests)
{
    ScopedPerfStatsEnv perfstats;
    ScopedEnvVar filter("LLAMINAR_PERF_STATS_FILTER");
    struct TeamScope
    {
        int threads=omp_get_max_threads(),dynamic=omp_get_dynamic();
        ~TeamScope() { omp_set_num_threads(threads); omp_set_dynamic(dynamic); }
    } team_scope;
    omp_set_dynamic(0);
    enum class Entry { Recurrent, Merged, Requests };
    constexpr int heads=5,dk=7,dv=17,width=4,requests=3;
    const CPUGDNStateLayout layout(heads,dk,dv);
    const std::array<const char *,15> names{
        "cpu_gdn_epoch_projection_groups","cpu_gdn_epoch_grouped_projection_rows","cpu_gdn_epoch_checkpoint_flushes",
        "cpu_gdn_shared_candidate_rows","cpu_gdn_shared_checkpoint_copies","cpu_gdn_shared_checkpoint_copy_bytes",
        "cpu_gdn_shared_initial_checkpoint_fused_stores","cpu_gdn_shared_initial_checkpoint_fused_store_bytes",
        "cpu_gdn_shared_derived_checkpoint_writes","cpu_gdn_shared_derived_checkpoint_write_bytes",
        "cpu_gdn_shared_explicit_checkpoint_copy_passes","cpu_gdn_shared_explicit_checkpoint_copy_bytes",
        "cpu_gdn_shared_raw_log_records","cpu_gdn_shared_raw_log_copy_bytes","cpu_gdn_shared_mutable_bank_copy_bytes"};
    const auto configure=[&](const char *domain) {
        filter.set(domain); mutableDebugEnv().reload(); PerfStatsCollector::reset();
    };
    {
        // Head helpers may report completed work to their caller, but must
        // never acquire the process-wide collector from an OpenMP head loop.
        // This enabled-domain guard catches restored per-head publication even
        // when its final totals would look identical to a correctly batched call.
        configure("kernel"); ASSERT_TRUE(PerfStatsCollector::isDomainEnabled("kernel"));
        const CPUGDNStateLayout local_layout(1,dk,dv);
        std::vector<float> initial(local_layout.headFloats(),0.0f),ordinary_state(initial.size()),
            query(width*dk,0.125f),key(query.size(),0.25f),value(width*dv,0.375f),
            decay(width,0.75f),beta(width,0.25f),ordinary_output(width*dv),retained_output(width*dv);
        initial[0]=7.0f;
        for (int index=0;index<local_layout.matrixFloats();++index)
            initial[1+index]=static_cast<float>(index%11-5)/128.0f;
        const auto initial_before=initial;
        const auto ordinary=cpu_gdn_epoch::run(local_layout,initial.data(),ordinary_state.data(),
            query.data(),key.data(),value.data(),decay.data(),beta.data(),width,dk,dv,1,
            ordinary_output.data(),dv);
        EXPECT_EQ(ordinary.heads,1u); EXPECT_EQ(ordinary.shared_heads,0u);
        EXPECT_EQ(ordinary.projection_groups,2u); EXPECT_EQ(ordinary.grouped_rows,3u);
        EXPECT_EQ(ordinary.checkpoint_flushes,1u); EXPECT_EQ(ordinary.shared_flushes,0u);
        EXPECT_EQ(ordinary.raw_records,0u); EXPECT_EQ(ordinary.candidate_rows,0u);
        ASSERT_TRUE(PerfStatsCollector::snapshot().empty());
        std::vector<float> slots(CPUSharedGDNSnapshots::headFloats(local_layout,width),-777.0f);
        CPUSharedGDNSnapshots transaction(local_layout,slots.data(),width);
        const auto retained=cpu_gdn_epoch::runShared(local_layout,initial.data(),query.data(),key.data(),
            value.data(),decay.data(),beta.data(),width,dk,dv,1,retained_output.data(),dv,transaction);
        EXPECT_EQ(retained.heads,1u); EXPECT_EQ(retained.shared_heads,1u);
        EXPECT_EQ(retained.projection_groups,2u); EXPECT_EQ(retained.grouped_rows,3u);
        EXPECT_EQ(retained.checkpoint_flushes,1u); EXPECT_EQ(retained.shared_flushes,1u);
        EXPECT_EQ(retained.raw_records,11u); EXPECT_EQ(retained.candidate_rows,4u);
        ASSERT_TRUE(PerfStatsCollector::snapshot().empty());
        EXPECT_EQ(0,std::memcmp(initial.data(),initial_before.data(),initial.size()*sizeof(float)));
        EXPECT_EQ(0,std::memcmp(ordinary_output.data(),retained_output.data(),ordinary_output.size()*sizeof(float)));
        std::vector<float> accepted(local_layout.headFloats());
        transaction.materialize(width-1,accepted.data());
        EXPECT_EQ(0,std::memcmp(ordinary_state.data(),accepted.data(),accepted.size()*sizeof(float)));
    }
    for (const int workers : {1,3})
    for (const bool existing_team : {false,true})
    for (const bool retained : {false,true})
    for (const auto entry : {Entry::Recurrent,Entry::Merged,Entry::Requests})
    {
        SCOPED_TRACE(::testing::Message()<<"workers="<<workers<<" existing_team="<<existing_team
            <<" retained="<<retained<<" entry="<<static_cast<int>(entry));
        omp_set_num_threads(workers);
        const int request_count=entry==Entry::Requests ? requests : 1;
        const int rows=entry==Entry::Recurrent ? 1 : width;
        const int flat_rows=request_count*rows;
        const int stride=2*heads*dk+heads*dv;
        CPUGatedDeltaNet kernel;
        std::vector<float> state(layout.floats(),0.0f),q(flat_rows*heads*dk),k(q.size()),
            v(flat_rows*heads*dv),merged(flat_rows*stride),gates(flat_rows*heads,0.1f),
            a(heads,-0.3f),bias(heads,0.0f),output(v.size(),-1234.0f);
        for (int head=0;head<heads;++head)
            state[static_cast<size_t>(head)*layout.headFloats()]=std::array<float,5>{0,1,2,6,7}[head];
        const auto initial=state;
        for (int i=0;i<flat_rows*stride;++i) merged[i]=static_cast<float>((i*19)%67-33)/128.0f;
        for (int t=0;t<flat_rows;++t) {
            std::copy_n(merged.data()+t*stride,heads*dk,q.data()+t*heads*dk);
            std::copy_n(merged.data()+t*stride+heads*dk,heads*dk,k.data()+t*heads*dk);
            std::copy_n(merged.data()+t*stride+2*heads*dk,heads*dv,v.data()+t*heads*dv);
        }
        std::unique_ptr<CPUGDNCompactTestCapture> capture;
        if (retained) capture=std::make_unique<CPUGDNCompactTestCapture>(kernel,heads,dk,dv,rows,request_count);
        std::array<int,requests> lengths{width,0,1},empty{};
        const auto invoke=[&](const int *live) {
            if (entry==Entry::Recurrent)
                return kernel.recurrent_step(q.data(),k.data(),v.data(),gates.data(),gates.data(),a.data(),bias.data(),
                    output.data(),state.data(),heads,dk,dv,false);
            if (entry==Entry::Merged)
                return kernel.chunkForwardMergedQKV(merged.data(),stride,gates.data(),gates.data(),a.data(),bias.data(),
                    output.data(),state.data(),rows,heads,heads,dk,dv,0,8,false);
            return kernel.chunkForwardBatchedMergedQKVWithHostSeqLens(merged.data(),stride,gates.data(),gates.data(),
                a.data(),bias.data(),output.data(),state.data(),flat_rows,request_count,rows,heads,heads,dk,dv,0,false,live);
        };
        // Cold admission and scratch materialization precede any existing-team
        // call. Ragged warmup uses no live rows, so no candidate can be counted.
        configure("mtp"); ASSERT_FALSE(PerfStatsCollector::isDomainEnabled("kernel"));
        ASSERT_TRUE(invoke(entry==Entry::Requests ? empty.data() : lengths.data()));
        state=initial;
        for (int repeat=0;repeat<2;++repeat)
        {
            state=initial;
            CPUFixedEpochObservations expected{};
            const auto bank=kernel.cpuRequestStateBankView();
            for (int request=0;request<request_count;++request)
            {
                const int live=entry==Entry::Requests ? lengths[request] : rows;
                if (!live) continue;
                for (int head=0;head<heads;++head)
                {
                    const float *source=request==0 ? state.data() : bank.storage.data()+static_cast<size_t>(request)*layout.floats();
                    const int phase=static_cast<int>(source[static_cast<size_t>(head)*layout.headFloats()]);
                    ++expected.heads;
                    expected.projection_groups+=live==1 ? 1 : std::array<unsigned,8>{1,1,1,1,1,2,2,2}[phase];
                    expected.grouped_rows+=live==1 ? 0 : std::array<unsigned,8>{4,4,4,4,4,3,4,3}[phase];
                    expected.checkpoint_flushes+=(phase+live)/8;
                    if (retained) {
                        ++expected.shared_heads; expected.candidate_rows+=live;
                        expected.raw_records+=phase+live; expected.shared_flushes+=(phase+live)/8;
                    }
                }
            }
            configure("kernel");
            std::atomic<bool> complete{true};
            if (existing_team) {
#pragma omp parallel num_threads(workers)
                { if (!invoke(lengths.data())) complete.store(false,std::memory_order_relaxed); }
            } else complete.store(invoke(lengths.data()),std::memory_order_relaxed);
            ASSERT_TRUE(complete.load(std::memory_order_relaxed));
            if (retained) ASSERT_EQ(0,std::memcmp(state.data(),initial.data(),state.size()*sizeof(float)));
            const double matrix_bytes=static_cast<double>(dk)*dv*sizeof(float);
            const std::array<double,15> values{
                static_cast<double>(expected.projection_groups),static_cast<double>(expected.grouped_rows),static_cast<double>(expected.checkpoint_flushes),
                static_cast<double>(expected.candidate_rows),static_cast<double>(expected.shared_heads),expected.shared_heads*matrix_bytes,
                static_cast<double>(expected.shared_heads),expected.shared_heads*matrix_bytes,static_cast<double>(expected.shared_flushes),
                expected.shared_flushes*matrix_bytes,0,0,static_cast<double>(expected.raw_records),
                static_cast<double>(expected.raw_records)*layout.recordFloats()*sizeof(float),0};
            const auto records=PerfStatsCollector::snapshot({"kernel"});
            for (size_t index=0;index<names.size();++index)
            {
                const auto found=std::find_if(records.begin(),records.end(),[&](const auto &r){return r.name==names[index];});
                if (index>=3 && !retained) { EXPECT_EQ(found,records.end())<<names[index]; continue; }
                ASSERT_NE(found,records.end())<<names[index];
                EXPECT_EQ(found->count,index<3 ? expected.heads : expected.shared_heads)<<names[index];
                EXPECT_DOUBLE_EQ(found->value,values[index])<<names[index];
            }
            // Failure before admission and empty participants publish no head
            // observations. Reset also proves no old record pointer is retained.
            const auto saved_state=state;
            state[0]=-1.0f;
            EXPECT_FALSE(invoke(lengths.data())); state=saved_state;
            const auto after_failure=PerfStatsCollector::snapshot({"kernel"});
            for (const auto &record : records)
            {
                const auto found=std::find_if(after_failure.begin(),after_failure.end(),[&](const auto &r){return r.name==record.name&&r.tags==record.tags;});
                ASSERT_NE(found,after_failure.end()); EXPECT_EQ(found->count,record.count); EXPECT_DOUBLE_EQ(found->value,record.value);
            }
        }
        if (entry==Entry::Requests)
        {
            configure("kernel"); ASSERT_TRUE(invoke(empty.data()));
            for (const auto &record : PerfStatsCollector::snapshot({"kernel"}))
                EXPECT_EQ(std::find(names.begin(),names.end(),record.name),names.end());
        }
    }
    // Exercise a policy reload only after all team members have sealed and
    // copied their choice. Peers are parked while one owner updates the filter;
    // no thread mutates DebugEnv or the environment during active model work.
    for (const bool initially_enabled : {false,true})
    {
        configure(initially_enabled ? "kernel" : "mtp");
        CPUGatedDeltaNet owner;
        std::array<int,3> choices{-1,-1,-1};
        bool filter_updated=false,opposite_policy=false;
#pragma omp parallel num_threads(3)
        {
            const bool selected=CPUGDNObservationTestPeer::seal(owner);
#pragma omp barrier
#pragma omp single
            {
                filter_updated=::setenv("LLAMINAR_PERF_STATS_FILTER",initially_enabled ? "mtp" : "kernel",1)==0;
                // Only the collector is reloaded. Numeric workers are paused;
                // its already-published readers never inspect getenv here.
                PerfStatsCollector::reloadConfigurationFromEnvironment();
                opposite_policy=PerfStatsCollector::isDomainEnabled("kernel")!=initially_enabled;
            }
            choices[omp_get_thread_num()]=selected ? 1 : 0;
        }
        ASSERT_TRUE(filter_updated); ASSERT_TRUE(opposite_policy);
        for (const auto choice : choices) EXPECT_EQ(choice,initially_enabled ? 1 : 0);
    }
}

#if LLAMINAR_COMPILED_WITH_NEON
/**
 * @test Native NEON short-convolution leaves reproduce the exact FMA program.
 *
 * The test reference mirrors the NEON prefill leaf lane-for-lane: k-major
 * transposed weights and explicit std::fma in increasing k order, with the
 * same causal state reads. apply_silu=false keeps the comparison byte-exact;
 * the SiLU path is covered by the shared NEON polynomial helpers and the
 * existing scalar-reference tolerance tests.
 */
TEST(CPUGDNKernels, ShortConvNeonPrefillAndDecodeExactReference)
{
    constexpr int seq_len = 9, channels = 13, kernel_size = 4;
    constexpr int state_len = kernel_size - 1;
    std::vector<float> input(seq_len * channels), weight(channels * kernel_size), bias(channels);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = std::sin(float(i) * 0.71f) * 2.0f;
    for (std::size_t i = 0; i < weight.size(); ++i) weight[i] = std::cos(float(i) * 0.37f) * 0.5f;
    for (int c = 0; c < channels; ++c) bias[c] = 0.1f * c - 0.6f;

    std::vector<float> output_test(seq_len * channels, 0.0f), reference(seq_len * channels, 0.0f);
    std::vector<float> state_test(channels * state_len, 0.0f), state_ref(channels * state_len, 0.0f);
    std::vector<float> wt(static_cast<std::size_t>(kernel_size) * channels);
    for (int k = 0; k < kernel_size; ++k)
        for (int c = 0; c < channels; ++c)
            wt[static_cast<std::size_t>(k) * channels + c] = weight[static_cast<std::size_t>(c) * kernel_size + k];
    for (int c = 0; c < channels; ++c)
        for (int t = seq_len - 1; t >= 0; --t)
        {
            float sum = bias[c];
            for (int k = 0; k < kernel_size; ++k)
            {
                const int input_t = t - state_len + k;
                if (input_t >= 0)
                    sum = std::fma(wt[static_cast<std::size_t>(k) * channels + c],
                                   input[static_cast<std::size_t>(input_t) * channels + c], sum);
                else
                    sum = std::fma(wt[static_cast<std::size_t>(k) * channels + c],
                                   state_ref[static_cast<std::size_t>(c) * state_len + state_len + input_t], sum);
            }
            reference[static_cast<std::size_t>(t) * channels + c] = sum;
        }
    for (int c = 0; c < channels; ++c)
        for (int s = 0; s < state_len; ++s)
        {
            const int src_t = seq_len - state_len + s;
            state_ref[static_cast<std::size_t>(c) * state_len + s] = (src_t >= 0)
                ? input[static_cast<std::size_t>(src_t) * channels + c]
                : state_ref[static_cast<std::size_t>(c) * state_len + state_len + src_t];
        }

    CPUShortConvolution conv;
    ASSERT_TRUE(conv.forward(input.data(), weight.data(), bias.data(), output_test.data(),
                             state_test.data(), seq_len, channels, kernel_size, false));
    EXPECT_EQ(std::memcmp(output_test.data(), reference.data(), reference.size() * sizeof(float)), 0)
        << "NEON prefill FMA bytes";
    EXPECT_EQ(std::memcmp(state_test.data(), state_ref.data(), state_ref.size() * sizeof(float)), 0)
        << "NEON prefill state bytes";

    // Decode: one token from the produced state; the explicit FMA chain in
    // increasing tap order shared by every ISA's decode and the SIMD prefill.
    std::vector<float> one_input(channels), decode_out(channels), decode_ref(channels);
    for (int c = 0; c < channels; ++c) one_input[c] = std::cos(float(c) * 0.53f);
    std::vector<float> decode_state(state_test), decode_state_ref(state_test);
    for (int c = 0; c < channels; ++c)
    {
        const float *w = weight.data() + static_cast<std::size_t>(c) * kernel_size;
        float sum = bias[c];
        for (int k = 0; k < state_len; ++k)
            sum = std::fma(w[k], decode_state_ref[static_cast<std::size_t>(c) * state_len + k], sum);
        sum = std::fma(w[state_len], one_input[c], sum);
        decode_ref[c] = sum;
        for (int k = 0; k < state_len - 1; ++k)
            decode_state_ref[static_cast<std::size_t>(c) * state_len + k] =
                decode_state_ref[static_cast<std::size_t>(c) * state_len + k + 1];
        if (state_len > 0)
            decode_state_ref[static_cast<std::size_t>(c) * state_len + state_len - 1] = one_input[c];
    }
    ASSERT_TRUE(conv.forward(one_input.data(), weight.data(), bias.data(), decode_out.data(),
                             decode_state.data(), 1, channels, kernel_size, false));
    EXPECT_EQ(std::memcmp(decode_out.data(), decode_ref.data(), channels * sizeof(float)), 0)
        << "NEON decode bytes";
    EXPECT_EQ(std::memcmp(decode_state.data(), decode_state_ref.data(), decode_state_ref.size() * sizeof(float)), 0)
        << "NEON decode state bytes";
}
#endif

/** @test A causal window wider than the SIMD prefill programs hold is rejected before any write. */
TEST(Test__GDNKernels, ShortConvPrefillRejectsWindowWiderThanSIMDRegisters)
{
    const int seq_len = 3, channels = 5, kernel_size = 9;
    std::vector<float> input(static_cast<std::size_t>(seq_len * channels), 1.0f);
    std::vector<float> weight(static_cast<std::size_t>(channels * kernel_size), 0.5f);
    std::vector<float> output(input.size(), -7.0f);
    std::vector<float> state(static_cast<std::size_t>(channels * (kernel_size - 1)), 2.0f);
    const auto state_before = state;
    CPUShortConvolution conv;
    EXPECT_FALSE(conv.forward(input.data(), weight.data(), nullptr, output.data(), state.data(),
                              seq_len, channels, kernel_size, false));
    EXPECT_TRUE(std::all_of(output.begin(), output.end(), [](float v) { return v == -7.0f; }));
    EXPECT_EQ(state, state_before);
}

/** @test Requests with different numbers of rows, one after the other without padding, have the bytes of each request alone. */
TEST(Test__GDNKernels, CPURequestsOfDifferentLengthsEqualTheirRunAlone)
{
    using namespace llaminar2;
    constexpr int kKeyHeads = 2, kHeads = 4, kKey = 16, kValue = 16, kKernel = 4;
    constexpr int kChannels = 2 * kKeyHeads * kKey + kHeads * kValue;
    const std::vector<int> live{4, 2, 0, 1, 3};
    const int requests = static_cast<int>(live.size()), total = std::accumulate(live.begin(), live.end(), 0);
    std::mt19937 random(9200);
    std::uniform_real_distribution<float> uniform(-0.8f, 0.8f);
    const auto values = [&](std::size_t count) {
        std::vector<float> result(count);
        for (float &value : result) value = uniform(random);
        return result;
    };
    const auto weight = values(kChannels * kKernel), bias = values(kChannels), input = values(static_cast<std::size_t>(total) * kChannels);
    const auto alpha = values(static_cast<std::size_t>(total) * kHeads), beta = values(static_cast<std::size_t>(total) * kHeads);
    const auto a_log = values(kHeads), dt_bias = values(kHeads);
    const std::size_t conv_floats = kChannels * (kKernel - 1);
    const std::size_t state_floats = static_cast<std::size_t>(gdnRecurrenceStateFloats(GDNStateStorage::CPUFixedEpoch, kHeads, kKey, kValue));
    std::vector<std::vector<float>> conv_start, start(static_cast<std::size_t>(requests), std::vector<float>(state_floats, 0.0f));
    for (int request = 0; request < requests; ++request) conv_start.push_back(values(conv_floats));

    struct Result { std::vector<float> convolution, output; std::vector<std::vector<float>> conv_states, states; };
    // Two rounds, so that the second one starts from states that are not zero.
    const auto run = [&](std::span<const int> which, int stride) {
        CPUShortConvolution convolution;
        CPUGatedDeltaNet recurrence;
        Result result;
        std::vector<float *> conv_rows, rows;
        std::vector<int> lengths;
        std::vector<float> own_input, own_alpha, own_beta;
        for (const int request : which) { result.conv_states.push_back(conv_start[request]); result.states.push_back(start[request]); }
        for (std::size_t i = 0; i < which.size(); ++i)
        {
            const int first = std::accumulate(live.begin(), live.begin() + which[i], 0), count = live[which[i]];
            conv_rows.push_back(result.conv_states[i].data());
            rows.push_back(result.states[i].data());
            lengths.push_back(count);
            own_input.insert(own_input.end(), input.begin() + first * kChannels, input.begin() + (first + count) * kChannels);
            own_alpha.insert(own_alpha.end(), alpha.begin() + first * kHeads, alpha.begin() + (first + count) * kHeads);
            own_beta.insert(own_beta.end(), beta.begin() + first * kHeads, beta.begin() + (first + count) * kHeads);
        }
        const int count = std::accumulate(lengths.begin(), lengths.end(), 0), group = static_cast<int>(which.size());
        for (int round = 0; round < 2; ++round)
        {
            std::vector<float> between(static_cast<std::size_t>(count) * kChannels, -1.0f), output(static_cast<std::size_t>(count) * kHeads * kValue, -1.0f);
            EXPECT_TRUE(convolution.bindServingRowStates(&conv_rows));
            EXPECT_TRUE(recurrence.bindServingRowStates(&rows));
            EXPECT_TRUE(convolution.forwardBatchedRequestsWithHostSeqLens(own_input.data(), weight.data(), bias.data(), between.data(), conv_rows[0],
                count, group, stride, kChannels, kKernel, lengths.data(), true));
            EXPECT_TRUE(recurrence.chunkForwardBatchedMergedQKVWithHostSeqLens(between.data(), kChannels, own_alpha.data(), own_beta.data(), a_log.data(),
                dt_bias.data(), output.data(), rows[0], count, group, stride, kKeyHeads, kHeads, kKey, kValue, 0, true, lengths.data()));
            EXPECT_TRUE(convolution.bindServingRowStates(nullptr));
            EXPECT_TRUE(recurrence.bindServingRowStates(nullptr));
            result.convolution = std::move(between);
            result.output = std::move(output);
        }
        return result;
    };
    std::vector<int> all(static_cast<std::size_t>(requests));
    std::iota(all.begin(), all.end(), 0);
    const auto together = run(all, 0);
    for (int request = 0, first = 0; request < requests; first += live[request++])
    {
        SCOPED_TRACE("request " + std::to_string(request) + " rows " + std::to_string(live[request]));
        if (live[request] == 0)
        {
            EXPECT_EQ(together.states[request], start[request]);
            EXPECT_EQ(together.conv_states[request], conv_start[request]);
            continue;
        }
        const auto alone = run(std::span<const int>(&all[static_cast<std::size_t>(request)], 1), live[request]);
        const auto equal = [](const float *got, const std::vector<float> &want, const char *what) {
            EXPECT_EQ(std::memcmp(got, want.data(), want.size() * sizeof(float)), 0) << what;
        };
        equal(together.convolution.data() + first * kChannels, alone.convolution, "convolution");
        equal(together.output.data() + first * kHeads * kValue, alone.output, "recurrence");
        equal(together.states[request].data(), alone.states[0], "recurrent state");
        equal(together.conv_states[request].data(), alone.conv_states[0], "convolution state");
    }
}

/** @test Contradicting row numbers are refused, with and without a stride. */
TEST(Test__GDNKernels, HostRequestRowsRefuseContradictions)
{
    llaminar2::HostRequestRows rows;
    const std::vector<int> live{4, 2, 0, 1, 3};
    ASSERT_TRUE(rows.assign(10, 0, live));
    EXPECT_EQ(rows.width(), 4);
    const std::vector<int> owners{0, 0, 0, 0, 1, 1, 3, 4, 4, 4};
    for (int row = 0; row < 10; ++row) EXPECT_EQ(rows.requestOf(row), owners[static_cast<std::size_t>(row)]) << row;
    ASSERT_TRUE(rows.assign(20, 4, live));
    EXPECT_EQ(rows.first(4), 16);
    EXPECT_EQ(rows.extent(1), 4);
    EXPECT_FALSE(rows.assign(11, 0, live)) << "a row without an owner";
    EXPECT_FALSE(rows.assign(9, 0, live));
    EXPECT_FALSE(rows.assign(15, 3, live)) << "more rows than the stride";
    EXPECT_FALSE(rows.assign(1, 0, std::vector<int>{2, -1}));
    EXPECT_FALSE(rows.assign(0, 0, std::vector<int>{0, 0}));
}
