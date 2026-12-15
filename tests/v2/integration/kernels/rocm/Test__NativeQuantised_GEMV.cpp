/**
 * @file Test__NativeQuantised_GEMV.cpp
 * @brief Integration tests for native-quantised GEMV kernel — GPU accuracy comparison
 *
 * Tests the complete native-quantised GEMV pipeline on GPU for all quantized formats:
 *   1. Create random quantized weights
 *   2. Pack with packWeightsToROCm() → produces native-quantised payload/scales
 *   3. Create ROCmQuantisedGemmKernel with workspace
 *   4. Run M=1 GEMV (multiply_tensor) on GPU
 *   5. Compute FP32 reference on CPU: dequantize weights → dense FP32 matmul
 *   6. Compare GPU vs CPU via cosine similarity and max absolute error
 *
 * Accuracy expectations:
 * - Q6_K and IQ2_S preserve original half d and their signed subscales or raw
 *   scale byte in the existing four metadata bytes. The focused source-factor
 *   regressions hold activation Q8 exactly representable so an
 *   independent original-source equation exposes extra weight-scale rounding.
 * - Expected cosine similarity > 0.99 for all formats.
 * - Lower BPW formats (Q2_K, IQ2) inherently have more quantization noise, so
 *   the comparison is against their own dequantized reference (not FP32 weights).
 *
 * @note Requires ROCm device. Tests are skipped if no GPU is available.
 * @note Run with build_v2_integration.
 */

#include <gtest/gtest.h>
#include "tensors/IQQuantTables.h"
#include "transfer/TransferEngine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "kernels/rocm/gemm/ROCmNativeQuantisedBlockMetadata.h"
#include "kernels/rocm/gemm/ROCmQuantisedGemmKernel.h"
#include "kernels/rocm/gemm/ROCmWeightPacker.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "tensors/Tensors.h"
#include "tensors/FP16Utils.h"
#include "utils/DebugEnv.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"
#include "utils/PrefillGraphBucketDefaults.h"
#include "../../../utils/TestTensorFactory.h"
#include "../../../utils/VerifierRowTestInventory.h"

#ifdef HAVE_ROCM
#include <hip/hip_runtime.h>
#include "backends/rocm/HIPGraphCapture.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"

extern "C" void rocmGemv_native_quantised_set_tuning_overrides(int kb, int target_waves_per_cu);
extern "C" void rocmGemv_native_quantised_reset_tuning_overrides();
extern "C" void rocmGemv_native_quantised_set_decode_equivalent_m1_config(int enabled);
extern "C" bool rocmQuantGemm_quantizeActivationsBlockwiseWithSums(
    const float *d_A_fp32,
    int8_t *d_A_int8,
    float *d_scales_blockwise,
    int32_t *d_sums_blockwise,
    int M, int K,
    int rocm_device_id, void *stream,
    int block_size);
extern "C" bool rocmGemv_native_quantised_fp32(
    const int8_t *d_A_int8,
    const uint8_t *d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float *d_C_fp32,
    const float *d_scale_A,
    float *d_partial_fp32,
    int N, int K,
    uint8_t codebook_id,
    int device_id, void *stream,
    const float *d_scale_A_blockwise);
extern "C" bool rocmGemv_native_quantised_small_m_fp32_with_sums(
    const int8_t *d_A_int8,
    const uint8_t *d_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_meta,
    float *d_C_fp32,
    const float *d_scale_A_blockwise,
    const int32_t *d_sum_A_blockwise,
    float *d_partial_fp32,
    int M, int N, int K,
    uint8_t codebook_id,
    int device_id, void *stream);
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
        {
            max_err = std::max(max_err, std::fabs(a[i] - b[i]));
        }
        return max_err;
    }

    float relativeL2Error(const float *a, const float *b, size_t n)
    {
        double sum_sq_diff = 0.0;
        double sum_sq_ref = 0.0;
        for (size_t i = 0; i < n; ++i)
        {
            const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sum_sq_diff += diff * diff;
            sum_sq_ref += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return static_cast<float>(std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-30)));
    }

    /**
     * @brief Symmetric KL divergence after treating two buffers as logits.
     *
     * The small-M verifier GEMV tests compare against serial decode outputs.
     * Cosine and relative L2 catch geometry and magnitude drift; this catches
     * distribution drift in the way the verifier sampler will consume logits.
     */
    float symmetricKLDivergenceFromLogits(const float *a, const float *b, size_t n)
    {
        if (n == 0)
            return 0.0f;

        const float max_a = *std::max_element(a, a + n);
        const float max_b = *std::max_element(b, b + n);
        double sum_a = 0.0;
        double sum_b = 0.0;
        for (size_t i = 0; i < n; ++i)
        {
            sum_a += std::exp(static_cast<double>(a[i] - max_a));
            sum_b += std::exp(static_cast<double>(b[i] - max_b));
        }

        constexpr double kEps = 1.0e-30;
        double kl_ab = 0.0;
        double kl_ba = 0.0;
        for (size_t i = 0; i < n; ++i)
        {
            const double pa =
                std::max(std::exp(static_cast<double>(a[i] - max_a)) / sum_a, kEps);
            const double pb =
                std::max(std::exp(static_cast<double>(b[i] - max_b)) / sum_b, kEps);
            kl_ab += pa * std::log(pa / pb);
            kl_ba += pb * std::log(pb / pa);
        }
        return static_cast<float>(0.5 * (kl_ab + kl_ba));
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

    /**
     * @brief Assert that grouped ROCm verifier rows exactly match serial decode.
     *
     * The grouped verifier path publishes rows into live MTP state, so ordinary
     * cosine/L2 tolerances are only useful as breadcrumbs after a failure.  The
     * pass condition is byte-for-byte equality with the backend's own M=1 decode
     * GEMV for each FP32 output element.
     */
    void expectBitwiseEqualFloatRows(
        const std::string &label,
        const float *actual,
        const float *expected,
        size_t count,
        size_t row_width)
    {
        ASSERT_NE(actual, nullptr) << label << " actual rows are null";
        ASSERT_NE(expected, nullptr) << label << " expected rows are null";
        ASSERT_GT(count, 0u) << label << " row buffer is empty";

        if (std::memcmp(actual, expected, count * sizeof(float)) == 0)
            return;

        size_t first_mismatch = 0;
        uint32_t actual_bits = 0;
        uint32_t expected_bits = 0;
        for (; first_mismatch < count; ++first_mismatch)
        {
            std::memcpy(&actual_bits, actual + first_mismatch, sizeof(actual_bits));
            std::memcpy(&expected_bits, expected + first_mismatch, sizeof(expected_bits));
            if (actual_bits != expected_bits)
                break;
        }

        const size_t safe_row_width = row_width == 0 ? count : row_width;
        const size_t mismatch_row = first_mismatch / safe_row_width;
        const size_t mismatch_col = first_mismatch % safe_row_width;
        ADD_FAILURE()
            << label << " is not bitwise serial-decode equivalent"
            << " first_mismatch=" << first_mismatch
            << " row=" << mismatch_row
            << " col=" << mismatch_col
            << " actual=" << (first_mismatch < count ? actual[first_mismatch] : 0.0f)
            << " expected=" << (first_mismatch < count ? expected[first_mismatch] : 0.0f)
            << " actual_bits=0x" << std::hex << actual_bits
            << " expected_bits=0x" << expected_bits << std::dec
            << " max_abs=" << maxAbsError(actual, expected, count)
            << " rel_l2=" << relativeL2Error(actual, expected, count)
            << " cosine=" << cosineSimilarity(actual, expected, count)
            << " symmetric_kl=" << symmetricKLDivergenceFromLogits(actual, expected, count);
    }

    /// CPU FP32 reference GEMV: output[j] = sum_k(input[k] * W_dequant[j][k])
    /// W is stored as [N, K] i.e. row j has K elements.
    void cpuFP32Gemv(const float *input_fp32, // [K]
                     const float *W_dequant,  // [N × K] row-major
                     float *output,           // [N]
                     int N, int K)
    {
        for (int j = 0; j < N; ++j)
        {
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
            {
                acc += static_cast<double>(input_fp32[k]) *
                       static_cast<double>(W_dequant[j * K + k]);
            }
            output[j] = static_cast<float>(acc);
        }
    }

    std::unique_ptr<Q4_KTensor> createQ4KWithNonzeroMins(size_t N, size_t K)
    {
        constexpr size_t BLOCK_SIZE = Q4_KBlock::BLOCK_SIZE;
        const size_t blocks_per_row = (K + BLOCK_SIZE - 1) / BLOCK_SIZE;
        std::vector<uint8_t> raw_data(N * blocks_per_row * sizeof(Q4_KBlock));
        auto *blocks = reinterpret_cast<Q4_KBlock *>(raw_data.data());

        std::mt19937 rng(0x4B36);
        std::uniform_int_distribution<int> nibble_dist(0, 15);

        for (size_t row = 0; row < N; ++row)
        {
            for (size_t sb = 0; sb < blocks_per_row; ++sb)
            {
                Q4_KBlock &block = blocks[row * blocks_per_row + sb];
                const float scale = 0.0025f + 0.00005f * static_cast<float>((row + sb) % 17);
                const float min_scale = 0.00045f + 0.00003f * static_cast<float>((row * 3 + sb) % 11);
                block.d = fp32_to_fp16(scale);
                block.dmin = fp32_to_fp16(min_scale);

                // 0x44 decodes to nonzero scale and min selectors in both halves of
                // the Q4_K superblock, giving this regression real asymmetric
                // min-correction work rather than the friendlier zero-min fixture.
                std::memset(block.scales, 0x44, sizeof(block.scales));

                for (uint8_t &q : block.qs)
                {
                    const int lo = nibble_dist(rng);
                    const int hi = nibble_dist(rng);
                    q = static_cast<uint8_t>((hi << 4) | lo);
                }
            }
        }

        return std::make_unique<Q4_KTensor>(std::vector<size_t>{N, K}, raw_data);
    }

    class ScopedDebugEnvOverride
    {
    public:
        ScopedDebugEnvOverride(const char *name, const char *value)
            : name_(name)
        {
            if (const char *old = std::getenv(name))
            {
                had_old_ = true;
                old_value_ = old;
            }
            setenv(name, value, 1);
            mutableDebugEnv().reload();
        }

        ~ScopedDebugEnvOverride()
        {
            if (had_old_)
                setenv(name_.c_str(), old_value_.c_str(), 1);
            else
                unsetenv(name_.c_str());
            mutableDebugEnv().reload();
        }

        ScopedDebugEnvOverride(const ScopedDebugEnvOverride &) = delete;
        ScopedDebugEnvOverride &operator=(const ScopedDebugEnvOverride &) = delete;

    private:
        std::string name_;
        bool had_old_ = false;
        std::string old_value_;
    };

    void cpuQ4LikeNativeQuantisedGemvFromPacked(const int8_t *a_int8,
                                          const float *a_scales_blockwise,
                                          const std::vector<uint8_t> &payload,
                                          const std::vector<uint16_t> &scales,
                                          const std::vector<uint16_t> &mins,
                                          float *output,
                                          int N,
                                          int K)
    {
        constexpr int BLOCK_SIZE = 32;
        constexpr int PAYLOAD_BYTES = 16;
        const int blocks_per_row = (K + BLOCK_SIZE - 1) / BLOCK_SIZE;

        for (int n = 0; n < N; ++n)
        {
            float acc = 0.0f;
            for (int b = 0; b < blocks_per_row; ++b)
            {
                const size_t linear = static_cast<size_t>(b) * static_cast<size_t>(N) +
                                      static_cast<size_t>(n);
                const uint8_t *block_payload = payload.data() + linear * PAYLOAD_BYTES;
                const float block_scale = fp16_to_fp32(scales[linear]);
                const float block_min = fp16_to_fp32(mins[linear]);
                const float activation_scale = a_scales_blockwise[b];
                const int8_t *a_block = a_int8 + static_cast<size_t>(b) * BLOCK_SIZE;

                int32_t dot = 0;
                int32_t sum_a = 0;
                for (int i = 0; i < 16; ++i)
                {
                    const int32_t a = static_cast<int32_t>(a_block[i]);
                    const int32_t q = static_cast<int32_t>(block_payload[i] & 0x0F);
                    dot += a * q;
                    sum_a += a;
                }
                for (int i = 0; i < 16; ++i)
                {
                    const int32_t a = static_cast<int32_t>(a_block[i + 16]);
                    const int32_t q = static_cast<int32_t>(block_payload[i] >> 4);
                    dot += a * q;
                    sum_a += a;
                }

                acc += (static_cast<float>(dot) * block_scale +
                        static_cast<float>(sum_a) * block_min) *
                       activation_scale;
            }
            output[n] = acc;
        }
    }

    // =============================================================================
    // Format descriptors
    // =============================================================================

    struct GEMVFormatSpec
    {
        std::string name;
        bool is_superblock; ///< K must be multiple of 256
        float min_cosine;   ///< Minimum expected cosine similarity

        std::function<std::unique_ptr<TensorBase>(size_t N, size_t K)> create;
        bool direct_native_pack = false; ///< Use packNativeQuantised even if the default packer prefers INT8-VNNI.
    };

    // Cosine thresholds:
    // - Higher BPW formats have less quantization noise → higher cosine vs. dequantized reference
    // - The comparison is native-quantised GPU vs. FP32-dequantized CPU GEMV with the SAME quantized weights
    // - Main error source: INT8 activation quantization (FP32→INT8→scale_A)
    // - IQ2/IQ3 grid formats have additional decode approximation but should still be > 0.98

    static const std::vector<GEMVFormatSpec> ALL_GEMV_FORMATS = {
        // Tier 1: Simple 32-element blocks
        {"Q4_0", false, 0.990f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ4_0Random({N, K}); }},
        {"Q8_0", false, 0.990f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ8_0Random({N, K}); }, true},
        {"Q8_1", false, 0.990f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ8_1Random({N, K}); }, true},
        {"IQ4_NL", false, 0.990f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createIQ4_NLRandom({N, K}); }},
        // IQ4_NL geometry with the doubled-E2M1 lookup (physical codebook 25).
        {"MXFP4", false, 0.990f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createMXFP4Random({N, K}); }},
        {"Q4_1", false, 0.990f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ4_1Random({N, K}); }},
        {"Q5_0", false, 0.990f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ5_0Random({N, K}); }},
        {"Q5_1", false, 0.990f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ5_1Random({N, K}); }},

        // Tier 1 super-block
        {"IQ4_XS", true, 0.985f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createIQ4_XSRandom({N, K}); }},

        // Tier 2: K-quant super-blocks
        {"Q4_K", true, 0.985f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ4_KRandom({N, K}); }},
        {"Q5_K", true, 0.985f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ5_KRandom({N, K}); }},
        {"Q6_K", true, 0.990f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ6_KRandom({N, K}); }},
        {"Q3_K", true, 0.980f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ3_KRandom({N, K}); }},
        {"Q2_K", true, 0.970f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ2_KRandom({N, K}); }},
        {"Q2_0", false, 0.970f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ2_0Random({N, K}); }},
        {"Q8_K", true, 0.990f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createQ8_KRandom({N, K}); }, true},

        // Tier 3: IQ grid-index super-blocks
        {"IQ3_S", true, 0.975f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createIQ3_SRandom({N, K}); }},
        {"IQ3_XXS", true, 0.970f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createIQ3_XXSRandom({N, K}); }},
        {"IQ2_S", true, 0.960f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createIQ2_SRandom({N, K}); }},
        {"IQ2_XS", true, 0.960f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createIQ2_XSRandom({N, K}); }},
        {"IQ2_XXS", true, 0.950f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createIQ2_XXSRandom({N, K}); }},

        // Tier 4: IQ1 ultra-low-bit grid-index super-blocks
        {"IQ1_S", true, 0.930f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createIQ1_SRandom({N, K}); }},
        {"IQ1_M", true, 0.930f,
         [](size_t N, size_t K)
         { return TestTensorFactory::createIQ1_MRandom({N, K}); }},
    };

    // =============================================================================
    // Test fixture
    // =============================================================================

    class NativeQuantisedGEMVTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
#ifdef HAVE_ROCM
            int device_count = 0;
            hipError_t err = hipGetDeviceCount(&device_count);
            has_rocm_device_ = (err == hipSuccess && device_count > 0);
            if (has_rocm_device_)
            {
                hipDeviceProp_t props;
                (void)hipGetDeviceProperties(&props, 0);
                LOG_INFO("[NativeQuantised_GEMV] ROCm device: " << props.name
                                                           << " (" << props.gcnArchName << ")");
                ASSERT_EQ(
                    hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking),
                    hipSuccess);
            }
#else
            has_rocm_device_ = false;
#endif
        }

        void TearDown() override
        {
#ifdef HAVE_ROCM
            workspace_.reset();
            if (stream_)
            {
                EXPECT_EQ(hipStreamDestroy(stream_), hipSuccess);
                stream_ = nullptr;
            }
#endif
        }

        bool has_rocm_device_ = false;

#ifdef HAVE_ROCM
        hipStream_t stream_ = nullptr;

        bool packForNativeQuantisedGemv(const GEMVFormatSpec &fmt,
                                   const TensorBase *weights,
                                   ROCmPackedWeights &packed)
        {
            if (fmt.direct_native_pack)
                return packNativeQuantised(weights, packed);
            return packWeightsToROCm(weights, packed);
        }

        class NativeQuantisedTuningOverrideGuard
        {
        public:
            explicit NativeQuantisedTuningOverrideGuard(int kb)
            {
                rocmGemv_native_quantised_set_tuning_overrides(kb, -1);
            }

            ~NativeQuantisedTuningOverrideGuard()
            {
                rocmGemv_native_quantised_reset_tuning_overrides();
            }
        };

        /**
         * @brief Forces every grouped verifier launch to reuse the generated M=1 policy.
         *
         * This is the production dense verifier contract: grouped rows may
         * amortize work, but every row must remain numerically equivalent to a
         * serial M=1 decode GEMV under the same split-K policy.
         */
        class NativeQuantisedDecodeEquivalentM1PolicyGuard
        {
        public:
            NativeQuantisedDecodeEquivalentM1PolicyGuard()
            {
                rocmGemv_native_quantised_set_decode_equivalent_m1_config(1);
            }

            ~NativeQuantisedDecodeEquivalentM1PolicyGuard()
            {
                rocmGemv_native_quantised_set_decode_equivalent_m1_config(0);
            }
        };

        std::unique_ptr<DeviceWorkspaceManager> workspace_;

        bool setupWorkspace(ROCmQuantisedGemmKernel &kernel, int M, int N, int K)
        {
            auto reqs = kernel.getWorkspaceRequirements(M, N, K);
            workspace_ = std::make_unique<DeviceWorkspaceManager>(
                DeviceId::rocm(0), 64 * 1024 * 1024); // 64MB
            if (!workspace_->allocate(reqs))
            {
                LOG_ERROR("Failed to allocate workspace");
                return false;
            }
            kernel.bindWorkspace(workspace_.get());
            kernel.setGPUStream(stream_);
            return true;
        }

        void cleanupWorkspace(ROCmQuantisedGemmKernel &kernel)
        {
            if (workspace_)
            {
                kernel.unbindWorkspace();
            }
        }

        /// Upload input/output to GPU, run multiply_tensor, mark output device-dirty.
        /// This ensures the M=1 GEMV fast path is used (requires use_gpu_path=true).
        bool runGemvOnGpu(ROCmQuantisedGemmKernel &kernel,
                          TensorBase *input, TensorBase *output,
                          int M, int N, int K)
        {
            const auto device = DeviceId::rocm(0);
            if (!input->ensureOnDevice(device, stream_) ||
                !output->ensureOnDevice(device, stream_))
                return false;
            bool ok = kernel.multiply_tensor(input, output, M, N, K);
            if (ok)
                TransferEngine::publishCurrentDeviceWrite(output, stream_);
            return ok;
        }
#endif
    };

    // =============================================================================
    // Parameterized test: GEMV accuracy for all formats
    // =============================================================================

    class NativeQuantisedGEMVFormatTest
        : public NativeQuantisedGEMVTest,
          public ::testing::WithParamInterface<GEMVFormatSpec>
    {
    };

    TEST_P(NativeQuantisedGEMVFormatTest, M1_GEMV_MatchesFP32Reference)
    {
#ifndef HAVE_ROCM
        GTEST_SKIP() << "HAVE_ROCM not defined";
#else
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        const auto &fmt = GetParam();
        const int M = 1;
        // Moderate dimensions — large enough to exercise the kernel,
        // small enough for fast CI. K must be multiple of 256 for super-block.
        const int N = 128;
        const int K = fmt.is_superblock ? 256 : 128;

        // 1. Create quantized weights
        auto weights = fmt.create(static_cast<size_t>(N), static_cast<size_t>(K));
        ASSERT_NE(weights, nullptr) << "Failed to create " << fmt.name << " tensor";

        // 2. Dequantize weights to FP32 for CPU reference
        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        weights->to_fp32(W_fp32.data());

        // 3. Pack for ROCm
        ROCmPackedWeights packed;
        ASSERT_TRUE(packForNativeQuantisedGemv(fmt, weights.get(), packed))
            << "packWeightsToROCm failed for " << fmt.name;
        ASSERT_FALSE(packed.native_quantised_payload.empty())
            << fmt.name << ": native-quantised payload was not populated";

        // 4. Create kernel + workspace
        ROCmQuantisedGemmKernel kernel(&packed, 0);
        ASSERT_TRUE(setupWorkspace(kernel, M, N, K));

        // 5. Create random FP32 input [1, K]
        auto input = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(M), static_cast<size_t>(K)});
        auto output_gpu = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(N)});

        // 6. Run GPU GEMV (uses native-quantised for M=1 with alpha=1, beta=0)
        ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output_gpu.get(), M, N, K))
            << fmt.name << ": multiply_tensor failed";

        // 7. CPU FP32 reference
        std::vector<float> ref(static_cast<size_t>(N));
        cpuFP32Gemv(input->data(), W_fp32.data(), ref.data(), N, K);

        // 8. Compare
        const float *gpu_ptr = output_gpu->data();
        float cos = cosineSimilarity(gpu_ptr, ref.data(), static_cast<size_t>(N));
        float mae = maxAbsError(gpu_ptr, ref.data(), static_cast<size_t>(N));

        LOG_INFO("[NativeQuantised_GEMV] " << fmt.name
                                      << " N=" << N << " K=" << K
                                      << " cosine=" << cos
                                      << " max_abs_error=" << mae);

        EXPECT_GT(cos, fmt.min_cosine)
            << fmt.name << ": cosine similarity " << cos
            << " below threshold " << fmt.min_cosine;

        // NaN/Inf check
        for (int j = 0; j < N; ++j)
        {
            EXPECT_FALSE(std::isnan(gpu_ptr[j]))
                << fmt.name << ": output[" << j << "] is NaN";
            EXPECT_FALSE(std::isinf(gpu_ptr[j]))
                << fmt.name << ": output[" << j << "] is Inf";
        }

        cleanupWorkspace(kernel);
#endif
    }

    INSTANTIATE_TEST_SUITE_P(
        AllFormats,
        NativeQuantisedGEMVFormatTest,
        ::testing::ValuesIn(ALL_GEMV_FORMATS),
        [](const ::testing::TestParamInfo<GEMVFormatSpec> &info)
        {
            return info.param.name;
        });

    // =============================================================================
    // Larger matrix test (representative model dimension)
    // =============================================================================

#ifdef HAVE_ROCM

    /**
     * @test Verify native-quantised GEMV accuracy at Qwen2.5-0.5B model dimensions.
     *
     * Tests Q4_0 (representative simple format) with:
     *   N=896 (d_model), K=896 — self-attention projection shape
     */
    TEST_F(NativeQuantisedGEMVTest, Q4_0_ModelDimension_896x896)
    {
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        const int M = 1, N = 896, K = 896;

        auto weights = TestTensorFactory::createQ4_0Random(
            {static_cast<size_t>(N), static_cast<size_t>(K)});

        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        weights->to_fp32(W_fp32.data());

        ROCmPackedWeights packed;
        ASSERT_TRUE(packWeightsToROCm(weights.get(), packed));

        ROCmQuantisedGemmKernel kernel(&packed, 0);
        ASSERT_TRUE(setupWorkspace(kernel, M, N, K));

        auto input = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(M), static_cast<size_t>(K)});
        auto output_gpu = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(N)});

        ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output_gpu.get(), M, N, K));

        std::vector<float> ref(static_cast<size_t>(N));
        cpuFP32Gemv(input->data(), W_fp32.data(), ref.data(), N, K);

        const float *gpu_ptr = output_gpu->data();
        float cos = cosineSimilarity(gpu_ptr, ref.data(), static_cast<size_t>(N));
        LOG_INFO("[NativeQuantised_GEMV] Q4_0 model-dim 896×896 cosine=" << cos);
        EXPECT_GT(cos, 0.99f);

        cleanupWorkspace(kernel);
    }

    TEST_F(NativeQuantisedGEMVTest, Q4_0_Decode_AlphaBetaAccumulatesExistingOutput)
    {
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        const int M = 1, N = 896, K = 896;
        const float alpha = 0.375f;
        const float beta = 1.0f;

        auto weights = TestTensorFactory::createQ4_0Random(
            {static_cast<size_t>(N), static_cast<size_t>(K)});

        ROCmPackedWeights packed;
        ASSERT_TRUE(packWeightsToROCm(weights.get(), packed));
        ASSERT_FALSE(packed.native_quantised_payload.empty());

        ROCmQuantisedGemmKernel kernel(&packed, 0);
        ASSERT_TRUE(setupWorkspace(kernel, M, N, K));

        auto input = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(M), static_cast<size_t>(K)});
        auto output_base = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(N)});
        auto output_accum = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(N)});

        std::vector<float> initial(static_cast<size_t>(N));
        for (int col = 0; col < N; ++col)
        {
            initial[col] = 0.03125f * static_cast<float>((col % 23) - 11);
            output_accum->mutable_data()[col] = initial[col];
        }

        const auto device = DeviceId::rocm(0);
        ASSERT_TRUE(input->ensureOnDevice(device));
        ASSERT_TRUE(output_base->allocateOnDevice(device));
        ASSERT_TRUE(output_accum->ensureOnDevice(device));

        ASSERT_TRUE(kernel.multiply_tensor(input.get(), output_base.get(), M, N, K));
        ASSERT_TRUE(kernel.multiply_tensor(input.get(), output_accum.get(), M, N, K,
                                           true, alpha, beta));
        ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);

        TransferEngine::publishCurrentDeviceWrite(output_base, stream_);
        TransferEngine::publishCurrentDeviceWrite(output_accum, stream_);

        const float *base = output_base->data();
        const float *accum = output_accum->data();
        std::vector<float> expected(static_cast<size_t>(N));
        float max_abs_diff = 0.0f;
        for (int col = 0; col < N; ++col)
        {
            expected[col] = alpha * base[col] + beta * initial[col];
            max_abs_diff = std::max(max_abs_diff, std::fabs(accum[col] - expected[col]));
        }

        const float cos = cosineSimilarity(accum, expected.data(), static_cast<size_t>(N));
        LOG_INFO("[NativeQuantised_GEMV] Q4_0 decode alpha/beta accumulation cosine=" << cos
                                                                                 << " max_abs_diff=" << max_abs_diff);
        EXPECT_GT(cos, 0.99999f);
        EXPECT_LT(max_abs_diff, 2e-3f);

        cleanupWorkspace(kernel);
    }

    TEST_F(NativeQuantisedGEMVTest, Q4_0_FusedSwiGLUDown_Decode_AlphaBetaAccumulatesExistingOutput)
    {
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        const int M = 1, N = 256, K = 896;
        const float alpha = 0.625f;
        const float beta = 1.0f;

        auto weights = TestTensorFactory::createQ4_0Random(
            {static_cast<size_t>(N), static_cast<size_t>(K)});

        ROCmPackedWeights packed;
        ASSERT_TRUE(packWeightsToROCm(weights.get(), packed));
        ASSERT_FALSE(packed.native_quantised_payload.empty());

        ROCmQuantisedGemmKernel kernel(&packed, 0);
        ASSERT_TRUE(setupWorkspace(kernel, M, N, K));

        auto gate = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.75f, 0.75f, 301);
        auto up = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.75f, 0.75f, 302);
        auto output_base = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(N)});
        auto output_accum = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(N)});

        std::vector<float> initial(static_cast<size_t>(N));
        for (int col = 0; col < N; ++col)
        {
            initial[col] = 0.0625f * static_cast<float>((col % 17) - 8);
            output_accum->mutable_data()[col] = initial[col];
        }

        const auto device = DeviceId::rocm(0);
        ASSERT_TRUE(gate->ensureOnDevice(device));
        ASSERT_TRUE(up->ensureOnDevice(device));
        ASSERT_TRUE(output_base->allocateOnDevice(device));
        ASSERT_TRUE(output_accum->ensureOnDevice(device));

        ASSERT_TRUE(kernel.multiply_tensor_with_fused_swiglu(
            gate.get(), up.get(), output_base.get(), M, N, K));
        ASSERT_TRUE(kernel.multiply_tensor_with_fused_swiglu(
            gate.get(), up.get(), output_accum.get(), M, N, K, alpha, beta));
        ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);

        TransferEngine::publishCurrentDeviceWrite(output_base, stream_);
        TransferEngine::publishCurrentDeviceWrite(output_accum, stream_);

        const float *base = output_base->data();
        const float *accum = output_accum->data();
        std::vector<float> expected(static_cast<size_t>(N));
        float max_abs_diff = 0.0f;
        for (int col = 0; col < N; ++col)
        {
            expected[col] = alpha * base[col] + beta * initial[col];
            max_abs_diff = std::max(max_abs_diff, std::fabs(accum[col] - expected[col]));
        }

        const float cos = cosineSimilarity(accum, expected.data(), static_cast<size_t>(N));
        LOG_INFO("[NativeQuantised_GEMV] Q4_0 fused SwiGLU/down decode alpha/beta accumulation cosine=" << cos
                                                                                                   << " max_abs_diff=" << max_abs_diff);
        EXPECT_GT(cos, 0.99999f);
        EXPECT_LT(max_abs_diff, 2e-3f);

        cleanupWorkspace(kernel);
    }

    /**
     * @test Optimized Q6 GEMV consumes original factors with unchanged Q8 inputs.
     * @details Two nonzero activation values127 in one32-value block quantize
     * exactly with scale1. Each raw Q6 code is1, so low/high integer dots are
     * independently127 or-127. Original d*(3,5) products are reconstructed in
     * double solely to round the independent two FP32 dot terms and their sum.
     * Halfway-derived, half-subnormal, negative, and above-half-range source
     * scales distinguish old preparation. Both M1 and grouped M2 use the real
     * production quantizer/GEMV interfaces, not a test-only projection kernel.
     */
    TEST_F(NativeQuantisedGEMVTest, Q6_K_SourceScaleFactorsMatchOriginalSourceEquation)
    {
#ifndef HAVE_ROCM
        GTEST_SKIP() << "HAVE_ROCM not defined";
#else
        if (!has_rocm_device_) GTEST_SKIP() << "No ROCm device available";
        constexpr int N = 64;
        constexpr int K = 256;
        constexpr uint16_t words[] = {0x3c01, 0x0401, 0x0001, 0x7bff, 0xbc01, 0x8401, 0x8001, 0xfbff};
        std::vector<uint8_t> raw(static_cast<size_t>(N) * sizeof(Q6_KBlock));
        auto *blocks = reinterpret_cast<Q6_KBlock *>(raw.data());
        for (int row = 0; row < N; ++row)
        {
            auto &block = blocks[row];
            std::memset(&block, 0, sizeof(block));
            block.d = words[row % 8];
            std::memset(block.ql, 0x11, sizeof(block.ql));
            std::memset(block.qh, 0xaa, sizeof(block.qh));
            for (int pair = 0; pair < 8; ++pair)
            {
                block.scales[2 * pair] = 3;
                block.scales[2 * pair + 1] = 5;
            }
        }
        Q6_KTensor source({static_cast<size_t>(N), static_cast<size_t>(K)}, raw);
        ROCmPackedWeights packed;
        ASSERT_TRUE(packNativeQuantised(&source, packed));
        ASSERT_EQ(packed.native_quantised_codebook_id, 8);
        ROCmQuantisedGemmKernel kernel(&packed, 0);
        NativeQuantisedDecodeEquivalentM1PolicyGuard serial_policy;
        for (const int M : {1, 2})
        {
            ASSERT_TRUE(setupWorkspace(kernel, M, N, K));
            auto input = TestTensorFactory::createFP32({static_cast<size_t>(M), static_cast<size_t>(K)});
            auto output = TestTensorFactory::createFP32({static_cast<size_t>(M), static_cast<size_t>(N)});
            std::fill_n(input->mutable_data(), static_cast<size_t>(M) * K, 0.0f);
            std::vector<float> expected(static_cast<size_t>(M) * N);
            for (int row = 0; row < M; ++row)
            {
                const int sign = row == 0 ? 1 : -1;
                input->mutable_data()[static_cast<size_t>(row) * K] = static_cast<float>(127 * sign);
                input->mutable_data()[static_cast<size_t>(row) * K + 16] = static_cast<float>(127 * sign);
                for (int column = 0; column < N; ++column)
                {
                    const double d = static_cast<double>(fp16_to_fp32(words[column % 8]));
                    const float low = static_cast<float>(d * static_cast<double>(3 * 127 * sign));
                    const float high = static_cast<float>(d * static_cast<double>(5 * 127 * sign));
                    expected[static_cast<size_t>(row) * N + column] =
                        static_cast<float>(static_cast<double>(low) + static_cast<double>(high));
                }
            }
            // Declared after every tensor/host vector so failure joins first.
            struct ObservationJoin
            {
                hipStream_t stream;
                /** @brief Complete exact-stream work before all borrowed buffers retire. */
                ~ObservationJoin() { EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess); }
            } observation{stream_};
            ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output.get(), M, N, K));
            ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
            const float *actual = output->data();
            ASSERT_NE(actual, nullptr);
            expectBitwiseEqualFloatRows("Q6 source-scale original equation M=" + std::to_string(M),
                actual, expected.data(), expected.size(), N);
            cleanupWorkspace(kernel);
        }
#endif
    }

    /**
     * @test Verify native-quantised GEMV for Q6_K (dual-scale format) at model dimensions.
     *
     * Q6_K is the most complex Tier 2 format with dual-scale accumulation.
     * Uses K=3584 (Qwen2.5-7B d_model) to test large super-block processing.
     */
    TEST_F(NativeQuantisedGEMVTest, Q6_K_ModelDimension_3584x3584)
    {
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        const int M = 1, N = 3584, K = 3584;

        auto weights = TestTensorFactory::createQ6_KRandom(
            {static_cast<size_t>(N), static_cast<size_t>(K)});

        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        weights->to_fp32(W_fp32.data());

        ROCmPackedWeights packed;
        ASSERT_TRUE(packWeightsToROCm(weights.get(), packed));

        ROCmQuantisedGemmKernel kernel(&packed, 0);
        ASSERT_TRUE(setupWorkspace(kernel, M, N, K));

        auto input = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(M), static_cast<size_t>(K)});
        auto output_gpu = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(N)});

        ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output_gpu.get(), M, N, K));

        std::vector<float> ref(static_cast<size_t>(N));
        cpuFP32Gemv(input->data(), W_fp32.data(), ref.data(), N, K);

        const float *gpu_ptr = output_gpu->data();
        float cos = cosineSimilarity(gpu_ptr, ref.data(), static_cast<size_t>(N));
        LOG_INFO("[NativeQuantised_GEMV] Q6_K model-dim 3584×3584 cosine=" << cos);
        EXPECT_GT(cos, 0.99f);

        cleanupWorkspace(kernel);
    }

    TEST_F(NativeQuantisedGEMVTest, Q4_K_Qwen36GDNTimeProjection_MatchesPackedNativeContract)
    {
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        constexpr std::array<int, 2> kVerifierRows = {1, 3};
        const int max_M = 3;
        const int N = 1024;
        const int K = 5120;
        const int blocks_per_row = K / 32;

        auto weights = createQ4KWithNonzeroMins(
            static_cast<size_t>(N), static_cast<size_t>(K));
        ASSERT_NE(weights, nullptr);

        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        weights->to_fp32(W_fp32.data());

        ROCmPackedWeights packed;
        ASSERT_TRUE(packWeightsToROCm(weights.get(), packed));
        ASSERT_FALSE(packed.native_quantised_payload.empty());
        ASSERT_FALSE(packed.native_quantised_scales.empty());
        ASSERT_FALSE(packed.native_quantised_mins.empty());
        ASSERT_EQ(packed.native_quantised_codebook_id, 5)
            << "Q4_K must reuse the Q4_1 native-quantised codebook.";
        const std::vector<uint8_t> host_payload = packed.native_quantised_payload;
        const std::vector<uint16_t> host_scales = packed.native_quantised_scales;
        const std::vector<uint16_t> host_mins = packed.native_quantised_mins;

        ROCmQuantisedGemmKernel kernel(&packed, 0);
        ASSERT_TRUE(setupWorkspace(kernel, max_M, N, K));

        for (const int M : kVerifierRows)
        {
            auto input = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.75f, 0.75f, 3605 + M);
            auto output_gpu = TestTensorFactory::createFP32(
                {static_cast<size_t>(M), static_cast<size_t>(N)});

            ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output_gpu.get(), M, N, K))
                << "Q4_K packed-contract run M=" << M;
            ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);

            const void *d_quant_a = workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A);
            const void *d_scales_a = workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE);
            ASSERT_NE(d_quant_a, nullptr);
            ASSERT_NE(d_scales_a, nullptr);

            std::vector<int8_t> quant_a(static_cast<size_t>(M) * static_cast<size_t>(K));
            std::vector<float> scales_a(static_cast<size_t>(M) * static_cast<size_t>(blocks_per_row));
            ASSERT_EQ(hipMemcpyAsync(quant_a.data(), d_quant_a,
                                     quant_a.size() * sizeof(int8_t),
                                     hipMemcpyDeviceToHost, stream_),
                      hipSuccess);
            ASSERT_EQ(hipMemcpyAsync(scales_a.data(), d_scales_a,
                                     scales_a.size() * sizeof(float),
                                     hipMemcpyDeviceToHost, stream_),
                      hipSuccess);

            auto *output_fp32 = dynamic_cast<FP32Tensor *>(output_gpu.get());
            ASSERT_NE(output_fp32, nullptr);
            const void *d_output = output_fp32->gpu_data_ptr();
            ASSERT_NE(d_output, nullptr);
            std::vector<float> gpu_output(static_cast<size_t>(M) * static_cast<size_t>(N));
            ASSERT_EQ(hipMemcpyAsync(gpu_output.data(), d_output,
                                     gpu_output.size() * sizeof(float),
                                     hipMemcpyDeviceToHost, stream_),
                      hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);

            std::vector<float> native_contract_ref(static_cast<size_t>(M) * static_cast<size_t>(N));
            std::vector<float> fp32_ref(static_cast<size_t>(M) * static_cast<size_t>(N));
            for (int row = 0; row < M; ++row)
            {
                cpuQ4LikeNativeQuantisedGemvFromPacked(
                    quant_a.data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                    scales_a.data() + static_cast<size_t>(row) * static_cast<size_t>(blocks_per_row),
                    host_payload, host_scales, host_mins,
                    native_contract_ref.data() + static_cast<size_t>(row) * static_cast<size_t>(N),
                    N, K);
                cpuFP32Gemv(
                    input->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                    W_fp32.data(),
                    fp32_ref.data() + static_cast<size_t>(row) * static_cast<size_t>(N),
                    N, K);
            }

            const size_t out_count = static_cast<size_t>(M) * static_cast<size_t>(N);
            const float native_cos = cosineSimilarity(
                gpu_output.data(), native_contract_ref.data(), out_count);
            const float native_rel_l2 = relativeL2Error(
                gpu_output.data(), native_contract_ref.data(), out_count);
            const float native_max_abs = maxAbsError(
                gpu_output.data(), native_contract_ref.data(), out_count);
            const float fp32_cos = cosineSimilarity(
                gpu_output.data(), fp32_ref.data(), out_count);

            LOG_INFO("[NativeQuantised_GEMV] Q4_K Qwen3.6 GDN time exact-contract"
                     << " M=" << M
                     << " native_cos=" << native_cos
                     << " native_rel_l2=" << native_rel_l2
                     << " native_max_abs=" << native_max_abs
                     << " fp32_cos=" << fp32_cos);

            EXPECT_GT(native_cos, 0.999999f) << "M=" << M;
            EXPECT_LT(native_rel_l2, 2e-5f) << "M=" << M;
            EXPECT_LT(native_max_abs, 2e-3f) << "M=" << M;
            EXPECT_GT(fp32_cos, 0.9997f)
                << "The full-FP32 reference may be lower than the packed native "
                   "contract because this path intentionally quantizes activations. M=" << M;
        }

        cleanupWorkspace(kernel);
    }

    /**
     * @test NativeQuantised GEMV is bitwise stable across repeated runs.
     *
     * Guards the production M=1 contract itself, rather than relying on a
     * grouped-verifier test to infer what serial decode did. This shape and
     * forced KB exercise the persistent-partial, fixed-order reducer (KB > 1)
     * and PerfStats proves that exact route was launched on every repetition.
     */
    TEST_F(NativeQuantisedGEMVTest, Q4_0_SerialM1OrderedKPartitionIsBitwiseStableAndPublished)
    {
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        ScopedDebugEnvOverride perf_env("LLAMINAR_PERF_STATS_JSON", "1");
        NativeQuantisedTuningOverrideGuard force_kb(/*kb=*/4);
        PerfStatsCollector::reset();

        constexpr int M = 1;
        constexpr int N = 3584;
        constexpr int K = 3584;
        constexpr int kRepeatRuns = 5;

        auto weights = TestTensorFactory::createQ4_0Random(
            {static_cast<size_t>(N), static_cast<size_t>(K)});
        ROCmPackedWeights packed;
        ASSERT_TRUE(packWeightsToROCm(weights.get(), packed));
        ASSERT_FALSE(packed.native_quantised_payload.empty());

        ROCmQuantisedGemmKernel kernel(&packed, 0);
        ASSERT_TRUE(setupWorkspace(kernel, M, N, K));

        auto input = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(M), static_cast<size_t>(K)});
        auto output_gpu = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(N)});

        std::vector<float> reference;
        for (int run = 0; run < kRepeatRuns; ++run)
        {
            ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output_gpu.get(), M, N, K))
                << "run=" << run;

            const float *gpu_ptr = output_gpu->data();
            std::vector<float> snapshot(gpu_ptr, gpu_ptr + static_cast<size_t>(N));

            if (run == 0)
            {
                reference = std::move(snapshot);
                continue;
            }

            const size_t mismatch = firstBitwiseMismatchIndex(reference, snapshot);
            EXPECT_EQ(mismatch, reference.size())
                << "run=" << run
                << " first_mismatch=" << mismatch;

            if (mismatch != reference.size())
            {
                ADD_FAILURE()
                    << "reference=" << reference[mismatch]
                    << " candidate=" << snapshot[mismatch];
                break;
            }
        }

        const auto records = PerfStatsCollector::snapshot({"kernel"});
        const auto route = std::find_if(
            records.begin(),
            records.end(),
            [=](const PerfStatRecord &record)
            {
                return record.name == "rocm_native_quantised_small_m_launch" &&
                       record.tags.count("m") != 0 &&
                       record.tags.at("m") == "1" &&
                       record.tags.count("n") != 0 &&
                       record.tags.at("n") == std::to_string(N) &&
                       record.tags.count("k") != 0 &&
                       record.tags.at("k") == std::to_string(K) &&
                       record.tags.count("kb") != 0 &&
                       record.tags.at("kb") == "4" &&
                       record.tags.count("path") != 0 &&
                       record.tags.at("path") == "split_reduce";
            });
        ASSERT_NE(route, records.end())
            << "serial M=1 must publish its fixed-order K-partition route\n"
            << PerfStatsCollector::summaryString({"kernel"}, 0);
        EXPECT_GE(route->value, static_cast<double>(kRepeatRuns));

        cleanupWorkspace(kernel);
        PerfStatsCollector::reset();
    }

    TEST_F(NativeQuantisedGEMVTest, VerifierRowsUseOrderedKPartitionWithoutGraphCapture)
    {
#ifndef HAVE_ROCM
        GTEST_SKIP() << "HAVE_ROCM not defined";
#else
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        ScopedDebugEnvOverride graphs_env("LLAMINAR_GPU_GRAPHS", "0");
        ScopedDebugEnvOverride perf_env("LLAMINAR_PERF_STATS_JSON", "1");
        NativeQuantisedTuningOverrideGuard force_kb(/*kb=*/4);
        PerfStatsCollector::reset();
        ASSERT_TRUE(PerfStatsCollector::isEnabled());
        EXPECT_FALSE(debugEnv().execution.gpu_graphs);

        constexpr int M = 2;
        constexpr int N = 512;
        constexpr int K = 2048;

        auto weights = TestTensorFactory::createQ4_0Random({N, K}, 94001u);
        ROCmPackedWeights packed;
        ASSERT_TRUE(packWeightsToROCm(weights.get(), packed));
        ASSERT_FALSE(packed.native_quantised_payload.empty());

        ROCmQuantisedGemmKernel kernel(&packed, 0);
        ASSERT_TRUE(setupWorkspace(kernel, M, N, K));

        auto input = TestTensorFactory::createFP32Random({M, K}, -1.0f, 1.0f, 94002u);
        auto output_gpu = TestTensorFactory::createFP32({M, N});
        auto verifier_scope = kernel.beginVerifierDecodeEquivalentScope();
        ASSERT_NE(verifier_scope, nullptr);
        ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output_gpu.get(), M, N, K));
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        const auto records = PerfStatsCollector::snapshot({"kernel"});
        bool found_split_reduce = false;
        for (const auto &record : records)
        {
            if (record.name != "rocm_native_quantised_small_m_launch")
                continue;
            auto tag = [&](const char *key) -> std::string
            {
                const auto it = record.tags.find(key);
                return it == record.tags.end() ? std::string{} : it->second;
            };
            if (tag("m") != "2" || tag("n") != std::to_string(N) ||
                tag("k") != std::to_string(K) || tag("codebook") != "0")
            {
                continue;
            }
            found_split_reduce = found_split_reduce || tag("path") == "split_reduce";
        }

        EXPECT_TRUE(found_split_reduce)
            << "ROCm native-quantised small-M GEMV must use ordered K-partition reduction"
            << "\n"
            << PerfStatsCollector::summaryString({"kernel"}, 0);

        cleanupWorkspace(kernel);
        PerfStatsCollector::reset();
#endif
    }

    TEST_F(NativeQuantisedGEMVTest, VerifierRowsUnderGpuGraphsUseOrderedKPartition)
    {
#ifndef HAVE_ROCM
        GTEST_SKIP() << "HAVE_ROCM not defined";
#else
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        ScopedDebugEnvOverride graphs_env("LLAMINAR_GPU_GRAPHS", "1");
        ScopedDebugEnvOverride perf_env("LLAMINAR_PERF_STATS_JSON", "1");
        NativeQuantisedTuningOverrideGuard force_kb(/*kb=*/4);
        PerfStatsCollector::reset();
        ASSERT_TRUE(PerfStatsCollector::isEnabled());
        EXPECT_TRUE(debugEnv().execution.gpu_graphs);

        constexpr int M = 2;
        constexpr int N = 512;
        constexpr int K = 2048;

        auto weights = TestTensorFactory::createQ4_0Random({N, K}, 95001u);
        ROCmPackedWeights packed;
        ASSERT_TRUE(packWeightsToROCm(weights.get(), packed));
        ASSERT_FALSE(packed.native_quantised_payload.empty());

        ROCmQuantisedGemmKernel kernel(&packed, 0);
        ASSERT_TRUE(setupWorkspace(kernel, M, N, K));

        auto input = TestTensorFactory::createFP32Random({M, K}, -1.0f, 1.0f, 95002u);
        auto output_gpu = TestTensorFactory::createFP32({M, N});
        auto verifier_scope = kernel.beginVerifierDecodeEquivalentScope();
        ASSERT_NE(verifier_scope, nullptr);
        ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output_gpu.get(), M, N, K));
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        const auto records = PerfStatsCollector::snapshot({"kernel"});
        bool found_split_reduce = false;
        for (const auto &record : records)
        {
            if (record.name != "rocm_native_quantised_small_m_launch")
                continue;
            auto tag = [&](const char *key) -> std::string
            {
                const auto it = record.tags.find(key);
                return it == record.tags.end() ? std::string{} : it->second;
            };
            if (tag("m") != "2" || tag("n") != std::to_string(N) ||
                tag("k") != std::to_string(K) || tag("codebook") != "0")
            {
                continue;
            }
            found_split_reduce = found_split_reduce || tag("path") == "split_reduce";
        }

        EXPECT_TRUE(found_split_reduce)
            << "ROCm GPU-graph small-M GEMV must use declared workspace K-partition reduction"
            << "\n"
            << PerfStatsCollector::summaryString({"kernel"}, 0);

        cleanupWorkspace(kernel);
        PerfStatsCollector::reset();
#endif
    }

    TEST_F(NativeQuantisedGEMVTest, RuntimeM_AllNativeFormatsDirectAndSplitKMatchSerialGEMVsAndCapture)
    {
#ifndef HAVE_ROCM
        GTEST_SKIP() << "HAVE_ROCM not defined";
#else
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        NativeQuantisedDecodeEquivalentM1PolicyGuard force_decode_equivalent_policy;
        constexpr int N = 384;
        constexpr int K = 512;
        const auto device = DeviceId::rocm(0);

        for (int forced_kb : {1, 4})
        {
            NativeQuantisedTuningOverrideGuard force_matching_serial_kb(forced_kb);
            for (const auto &fmt : ALL_GEMV_FORMATS)
            {
                SCOPED_TRACE(
                    fmt.name + " forced_kb=" + std::to_string(forced_kb));
            auto weights = fmt.create(N, K);
            ASSERT_NE(weights, nullptr) << fmt.name << " weights";

            ROCmPackedWeights packed;
            ASSERT_TRUE(packForNativeQuantisedGemv(fmt, weights.get(), packed))
                << fmt.name << " native-quantised pack";
            ROCmQuantisedGemmKernel kernel(&packed, 0);
            ASSERT_TRUE(setupWorkspace(
                kernel,
                kGroupedVerifierRuntimeRows.back(),
                N,
                K))
                << fmt.name << " workspace";

            DeviceNativeQuantisedMatrixDesc desc;
            if (!kernel.exportNativeQuantisedMatrixDesc(desc))
            {
                desc = {};
                desc.payload = packed.d_native_quantised_payload;
                desc.scales = packed.d_native_quantised_scales;
                desc.mins = packed.d_native_quantised_mins;
                desc.emins = packed.d_native_quantised_emins;
                desc.n = N;
                desc.k = K;
                desc.blocks_per_row = packed.native_quantised_blocks_per_row;
                desc.codebook_id = packed.native_quantised_codebook_id;
            }
            ASSERT_TRUE(desc.valid())
                << fmt.name << " native-quantised descriptor or packed upload descriptor";

            hipStream_t stream = nullptr;
            ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess)
                << fmt.name << " explicit HIP stream";
            kernel.setGPUStream(stream);

            auto *d_A_int8 = static_cast<int8_t *>(
                workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
            auto *d_scales_A = static_cast<float *>(
                workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
            auto *d_sums_A = static_cast<int32_t *>(
                workspace_->getBuffer(GemmWorkspaceBuffers::SUMS_A_BLOCKWISE));
            auto *d_partial = static_cast<float *>(
                workspace_->getBuffer(GemmWorkspaceBuffers::ROCM_SCATTER_PARTIAL));
            ASSERT_NE(d_A_int8, nullptr) << fmt.name << " quantized activation workspace";
            ASSERT_NE(d_scales_A, nullptr) << fmt.name << " blockwise scale workspace";
            ASSERT_NE(d_sums_A, nullptr) << fmt.name << " blockwise sum workspace";
            ASSERT_NE(d_partial, nullptr) << fmt.name << " scatter partial workspace";

            for (const int M : kGroupedVerifierRuntimeRows)
            {
                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)},
                    -1.0f,
                    1.0f,
                    55000u + static_cast<uint32_t>(M));
                auto output_specialized = TestTensorFactory::createFP32(
                    {static_cast<size_t>(M), static_cast<size_t>(N)});
                auto output_serial = TestTensorFactory::createFP32(
                    {static_cast<size_t>(M), static_cast<size_t>(N)});

                ASSERT_TRUE(input->ensureOnDevice(device))
                    << fmt.name << " input upload M=" << M;
                ASSERT_TRUE(output_specialized->ensureOnDevice(device))
                    << fmt.name << " specialized output allocation M=" << M;
                ASSERT_TRUE(output_serial->ensureOnDevice(device))
                    << fmt.name << " serial output allocation M=" << M;

                const float *d_input = static_cast<const float *>(input->gpu_data_ptr());
                float *d_output_specialized = static_cast<float *>(output_specialized->gpu_data_ptr());
                float *d_output_serial = static_cast<float *>(output_serial->gpu_data_ptr());
                ASSERT_NE(d_input, nullptr);
                ASSERT_NE(d_output_specialized, nullptr);
                ASSERT_NE(d_output_serial, nullptr);

                ASSERT_TRUE(rocmQuantGemm_quantizeActivationsBlockwiseWithSums(
                    d_input,
                    d_A_int8,
                    d_scales_A,
                    d_sums_A,
                    M,
                    K,
                    0,
                    stream,
                    32))
                    << fmt.name << " blockwise activation quantization M=" << M;

                hipGraph_t graph = nullptr;
                hipGraphExec_t executable = nullptr;
                ASSERT_EQ(
                    hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
                    hipSuccess)
                    << fmt.name << " capture begin M=" << M;
                ASSERT_TRUE(rocmGemv_native_quantised_small_m_fp32_with_sums(
                    d_A_int8,
                    static_cast<const uint8_t *>(desc.payload), ::llaminar2::native_quantised_scale::metadataPlanes(desc),
                    d_output_specialized,
                    d_scales_A,
                    d_sums_A,
                    d_partial,
                    M,
                    N,
                    K,
                    desc.codebook_id,
                    0,
                    stream))
                    << fmt.name << " captured runtime-M GEMV M=" << M;
                ASSERT_EQ(hipStreamEndCapture(stream, &graph), hipSuccess)
                    << fmt.name << " capture end M=" << M;
                ASSERT_NE(graph, nullptr) << fmt.name << " captured graph M=" << M;
                ASSERT_EQ(
                    hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
                    hipSuccess)
                    << fmt.name << " graph instantiate M=" << M;
                ASSERT_EQ(hipGraphLaunch(executable, stream), hipSuccess)
                    << fmt.name << " graph replay M=" << M;

                for (int row = 0; row < M; ++row)
                {
                    const int blocks_per_row = K / 32;
                    const int8_t *row_A =
                        d_A_int8 + static_cast<size_t>(row) * static_cast<size_t>(K);
                    const float *row_scales =
                        d_scales_A + static_cast<size_t>(row) * static_cast<size_t>(blocks_per_row);
                    float *row_output =
                        d_output_serial + static_cast<size_t>(row) * static_cast<size_t>(N);
                    ASSERT_TRUE(rocmGemv_native_quantised_fp32(
                        row_A,
                        static_cast<const uint8_t *>(desc.payload), ::llaminar2::native_quantised_scale::metadataPlanes(desc),
                        row_output,
                        nullptr,
                        d_partial,
                        N,
                        K,
                        desc.codebook_id,
                        0,
                        stream,
                        row_scales))
                        << fmt.name << " serial GEMV row " << row << " M=" << M;
                }

                ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess)
                    << fmt.name << " stream sync M=" << M;
                TransferEngine::publishCurrentDeviceWrite(output_specialized, stream);
                TransferEngine::publishCurrentDeviceWrite(output_serial, stream);

                const float *specialized = output_specialized->data();
                const float *serial = output_serial->data();
                const size_t count = static_cast<size_t>(M) * static_cast<size_t>(N);
                expectBitwiseEqualFloatRows(
                    fmt.name + " ROCm native-quantised grouped verifier rows M=" +
                        std::to_string(M),
                    specialized,
                    serial,
                    count,
                    static_cast<size_t>(N));

                ASSERT_EQ(hipGraphExecDestroy(executable), hipSuccess)
                    << fmt.name << " graph executable destroy M=" << M;
                ASSERT_EQ(hipGraphDestroy(graph), hipSuccess)
                    << fmt.name << " graph destroy M=" << M;
            }

            ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
            kernel.clearGPUStreamBinding();
            ASSERT_EQ(hipStreamDestroy(stream), hipSuccess);
            cleanupWorkspace(kernel);
            }
        }
#endif
    }

    /**
     * @test Verify IQ3_S (Tier 3 grid format) at model-like dimensions.
     *
     * IQ3_S uses 512-entry uint32_t grid LUT and 9-bit grid indices.
     * Tests K=3584 to exercise multiple super-blocks.
     */
    TEST_F(NativeQuantisedGEMVTest, IQ3_S_ModelDimension_3584x3584)
    {
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        const int M = 1, N = 3584, K = 3584;

        auto weights = TestTensorFactory::createIQ3_SRandom(
            {static_cast<size_t>(N), static_cast<size_t>(K)});

        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        weights->to_fp32(W_fp32.data());

        ROCmPackedWeights packed;
        ASSERT_TRUE(packWeightsToROCm(weights.get(), packed));

        ROCmQuantisedGemmKernel kernel(&packed, 0);
        ASSERT_TRUE(setupWorkspace(kernel, M, N, K));

        auto input = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(M), static_cast<size_t>(K)});
        auto output_gpu = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(N)});

        ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output_gpu.get(), M, N, K));

        std::vector<float> ref(static_cast<size_t>(N));
        cpuFP32Gemv(input->data(), W_fp32.data(), ref.data(), N, K);

        const float *gpu_ptr = output_gpu->data();
        float cos = cosineSimilarity(gpu_ptr, ref.data(), static_cast<size_t>(N));
        LOG_INFO("[NativeQuantised_GEMV] IQ3_S model-dim 3584×3584 cosine=" << cos);
        EXPECT_GT(cos, 0.975f);

        cleanupWorkspace(kernel);
    }

    /**
     * @test Verify IQ2_XXS (extreme low-bit Tier 3 format) at model-like dimensions.
     *
     * IQ2_XXS is 2.1 bpw — the lowest BPW format currently supported.
     * This is the format most likely to show bugs due to its complex decode.
     */
    TEST_F(NativeQuantisedGEMVTest, IQ2_XXS_ModelDimension_3584x3584)
    {
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        const int M = 1, N = 3584, K = 3584;

        auto weights = TestTensorFactory::createIQ2_XXSRandom(
            {static_cast<size_t>(N), static_cast<size_t>(K)});

        std::vector<float> W_fp32(static_cast<size_t>(N) * K);
        weights->to_fp32(W_fp32.data());

        ROCmPackedWeights packed;
        ASSERT_TRUE(packWeightsToROCm(weights.get(), packed));

        ROCmQuantisedGemmKernel kernel(&packed, 0);
        ASSERT_TRUE(setupWorkspace(kernel, M, N, K));

        auto input = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(M), static_cast<size_t>(K)});
        auto output_gpu = TestTensorFactory::createFP32(
            {static_cast<size_t>(M), static_cast<size_t>(N)});

        ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output_gpu.get(), M, N, K));

        std::vector<float> ref(static_cast<size_t>(N));
        cpuFP32Gemv(input->data(), W_fp32.data(), ref.data(), N, K);

        const float *gpu_ptr = output_gpu->data();
        float cos = cosineSimilarity(gpu_ptr, ref.data(), static_cast<size_t>(N));
        LOG_INFO("[NativeQuantised_GEMV] IQ2_XXS model-dim 3584×3584 cosine=" << cos);
        EXPECT_GT(cos, 0.95f);

        cleanupWorkspace(kernel);
    }

    // =============================================================================
    // Summary test: run every quantized format at moderate dimensions and print table
    // =============================================================================

    /**
     * @test Comprehensive accuracy sweep: every quantized format in one test
     *
     * Runs each format through M=1 GEMV with N=128, K varies by format.
     * Prints a summary table at the end with cosine similarity and max abs error.
     */
    TEST_F(NativeQuantisedGEMVTest, AccuracySweep_AllQuantizedFormats)
    {
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        struct Result
        {
            std::string name;
            float cosine;
            float max_abs_err;
            bool passed;
        };

        std::vector<Result> results;
        const int M = 1;
        const int N = 128;

        for (const auto &fmt : ALL_GEMV_FORMATS)
        {
            const int K = fmt.is_superblock ? 256 : 128;

            auto weights = fmt.create(static_cast<size_t>(N), static_cast<size_t>(K));
            if (!weights)
            {
                results.push_back({fmt.name, 0.0f, 999.0f, false});
                continue;
            }

            std::vector<float> W_fp32(static_cast<size_t>(N) * K);
            weights->to_fp32(W_fp32.data());

            ROCmPackedWeights packed;
            if (!packForNativeQuantisedGemv(fmt, weights.get(), packed) ||
                packed.native_quantised_payload.empty())
            {
                results.push_back({fmt.name, 0.0f, 999.0f, false});
                continue;
            }

            ROCmQuantisedGemmKernel kernel(&packed, 0);
            if (!setupWorkspace(kernel, M, N, K))
            {
                results.push_back({fmt.name, 0.0f, 999.0f, false});
                continue;
            }

            auto input = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(M), static_cast<size_t>(K)});
            auto output_gpu = TestTensorFactory::createFP32(
                {static_cast<size_t>(M), static_cast<size_t>(N)});

            bool ok = runGemvOnGpu(kernel, input.get(), output_gpu.get(), M, N, K);
            if (!ok)
            {
                cleanupWorkspace(kernel);
                results.push_back({fmt.name, 0.0f, 999.0f, false});
                continue;
            }

            std::vector<float> ref(static_cast<size_t>(N));
            cpuFP32Gemv(input->data(), W_fp32.data(), ref.data(), N, K);

            const float *gpu_ptr = output_gpu->data();
            float cos = cosineSimilarity(gpu_ptr, ref.data(), static_cast<size_t>(N));
            float mae = maxAbsError(gpu_ptr, ref.data(), static_cast<size_t>(N));

            cleanupWorkspace(kernel);
            results.push_back({fmt.name, cos, mae, cos > fmt.min_cosine});
        }

        // Print summary table
        LOG_INFO("╔════════════════════════════════════════════════════════════╗");
        LOG_INFO("║     NATIVE-QUANTISED GEMV ACCURACY SWEEP (M=1, N=128)        ║");
        LOG_INFO("╠═══════════╦══════════════╦══════════════╦════════════════╣");
        LOG_INFO("║  Format   ║    Cosine    ║  Max AbsErr  ║    Status     ║");
        LOG_INFO("╠═══════════╬══════════════╬══════════════╬════════════════╣");

        int pass_count = 0;
        for (const auto &r : results)
        {
            char line[256];
            snprintf(line, sizeof(line),
                     "║ %-9s ║ %10.6f   ║ %10.6f   ║     %s      ║",
                     r.name.c_str(), r.cosine, r.max_abs_err,
                     r.passed ? " ✓ " : " ✗ ");
            LOG_INFO(line);
            if (r.passed)
                pass_count++;
        }

        LOG_INFO("╚═══════════╩══════════════╩══════════════╩════════════════╝");
        LOG_INFO("[NativeQuantised_GEMV] Passed " << pass_count << "/" << results.size());

        // Soft assertion: log failures but let individual parameterized tests be the hard gate
        for (const auto &r : results)
        {
            EXPECT_TRUE(r.passed)
                << r.name << ": cosine=" << r.cosine << " max_abs_err=" << r.max_abs_err;
        }
    }

    TEST_F(NativeQuantisedGEMVTest, SplitK_KB8MatchesKB1_AllNativeCodebooks)
    {
        if (!has_rocm_device_)
        {
            GTEST_SKIP() << "No ROCm device available";
        }

        const int M = 1;
        const int N = 256;
        const int K = 1024;

        for (const auto &fmt : ALL_GEMV_FORMATS)
        {
            auto weights = fmt.create(static_cast<size_t>(N), static_cast<size_t>(K));
            ASSERT_NE(weights, nullptr) << fmt.name << ": failed to create weights";

            ROCmPackedWeights packed;
            ASSERT_TRUE(packForNativeQuantisedGemv(fmt, weights.get(), packed))
                << fmt.name << ": native-quantised packing failed";
            ASSERT_FALSE(packed.native_quantised_payload.empty())
                << fmt.name << ": native-quantised payload was not populated";

            ROCmQuantisedGemmKernel kernel(&packed, 0);
            ASSERT_TRUE(setupWorkspace(kernel, M, N, K))
                << fmt.name << ": workspace allocation failed";

            auto input = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.75f, 0.75f, 1701);
            auto output_kb1 = TestTensorFactory::createFP32(
                {static_cast<size_t>(M), static_cast<size_t>(N)});
            auto output_kb8 = TestTensorFactory::createFP32(
                {static_cast<size_t>(M), static_cast<size_t>(N)});

            {
                NativeQuantisedTuningOverrideGuard guard(1);
                ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output_kb1.get(), M, N, K))
                    << fmt.name << ": KB=1 native-quantised GEMV failed";
            }
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

            {
                NativeQuantisedTuningOverrideGuard guard(8);
                ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output_kb8.get(), M, N, K))
                    << fmt.name << ": KB=8 native-quantised GEMV failed";
            }
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

            const float *direct = output_kb1->data();
            const float *split = output_kb8->data();
            const float cosine = cosineSimilarity(split, direct, static_cast<size_t>(N));
            const float rel_l2 = relativeL2Error(split, direct, static_cast<size_t>(N));
            const float max_abs = maxAbsError(split, direct, static_cast<size_t>(N));

            LOG_INFO("[NativeQuantised_GEMV] " << fmt.name
                                           << " KB=8 vs KB=1 cosine=" << cosine
                                           << " rel_l2=" << rel_l2
                                           << " max_abs=" << max_abs);

            EXPECT_GT(cosine, 0.99999f) << fmt.name << ": split-K changed decode direction";
            EXPECT_LT(rel_l2, 5e-4f) << fmt.name << ": split-K relative error too large";
            EXPECT_LT(max_abs, 5e-2f) << fmt.name << ": split-K max absolute error too large";

            cleanupWorkspace(kernel);
        }
    }

/** @brief Original IQ2_S factors and unchanged Q8 must survive actual optimized capture. */
TEST_F(NativeQuantisedGEMVTest, IQ2_S_SourceFactorsMatchCapturedOriginalEquation)
    {
#ifndef HAVE_ROCM
        GTEST_SKIP() << "HAVE_ROCM not defined";
#else
        if (!has_rocm_device_) GTEST_SKIP() << "No ROCm device available";
        constexpr int N = 67, K = 288, source_first = 3;
        constexpr int superblocks = (K + 255) / 256;
        constexpr uint16_t words[] = {
            0x3c01, 0x0001, 0x8001, 0x03ff, 0x0401, 0x7bff,
            0xfbff, 0xbc01, 0x8000, 0x0000};
        std::vector<uint8_t> raw(static_cast<size_t>(N + source_first) * superblocks * sizeof(IQ2_SBlock));
        auto *blocks = reinterpret_cast<IQ2_SBlock *>(raw.data());
        for (int row = 0; row < N + source_first; ++row)
            for (int sb = 0; sb < superblocks; ++sb)
            {
                auto &block = blocks[row * superblocks + sb];
                std::memset(&block, 0, sizeof(block));
                block.d = words[(row + sb) % 10];
                for (int subblock = 0; subblock < 8; ++subblock)
                {
                    block.scales[subblock] = static_cast<uint8_t>(row * 37 + sb * 53 + subblock * 17);
                    block.qh[subblock] = static_cast<uint8_t>(row * 11 + subblock * 7);
                    for (int group = 0; group < 4; ++group)
                    {
                        block.qs[subblock * 4 + group] = static_cast<uint8_t>(row * 19 + subblock * 13 + group * 23);
                        block.qs[32 + subblock * 4 + group] = static_cast<uint8_t>((row + group + sb) & 1 ? 0xff : 0);
                    }
                }
            }
        auto parent = std::make_shared<IQ2_STensor>(
            std::vector<size_t>{static_cast<size_t>(N + source_first), K}, raw);
        auto source = parent->create_view({N, K}, static_cast<size_t>(source_first) * K);
        ROCmPackedWeights packed;
        ASSERT_TRUE(packNativeQuantised(source.get(), packed));
        ASSERT_EQ(packed.native_quantised_codebook_id, 13);
        ROCmQuantisedGemmKernel kernel(&packed, 0);
        NativeQuantisedDecodeEquivalentM1PolicyGuard serial_policy;
        for (const int M : {1, 2, 3, 17, 512})
        {
            ASSERT_TRUE(setupWorkspace(kernel, M, N, K));
            auto input = TestTensorFactory::createFP32({static_cast<size_t>(M), K});
            auto output = TestTensorFactory::createFP32({static_cast<size_t>(M), N});
            std::fill_n(input->mutable_data(), static_cast<size_t>(M) * K, 0.0f);
            std::vector<float> published(static_cast<size_t>(M) * K);
            std::vector<float> expected(static_cast<size_t>(M) * N);
            std::vector<int8_t> observed_q8(static_cast<size_t>(M) * K);
            std::vector<float> observed_q8_scales(static_cast<size_t>(M) * (K / 32));
            HIPGraphCapture graph(stream_, 0);
            struct ObservationJoin
            {
                hipStream_t stream;
                /** @brief Join before graph, tensors and borrowed DMA vectors retire. */
                ~ObservationJoin() { EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess); }
            } observation{stream_};
            // Bind all production pointer/launch state before recording. The
            // observation guard already protects failure-edge tensor/DMA life.
            ASSERT_TRUE(runGemvOnGpu(kernel, input.get(), output.get(), M, N, K));
            ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
            {
                ScopedBackendGraphCapture recording(graph, "IQ2_S_original_source_projection");
                ASSERT_TRUE(recording.begin());
                const bool captured = kernel.multiply_tensor(input.get(), output.get(), M, N, K);
                recording.finish();
                ASSERT_TRUE(captured);
            }
            ASSERT_TRUE(graph.instantiate());
            for (const int active_block : {0, 1, 7, 8, 0})
            {
                std::fill(published.begin(), published.end(), 0.0f);
                for (int row = 0; row < M; ++row)
                {
                    const int sign = ((row + active_block) & 1) ? -1 : 1;
                    published[static_cast<size_t>(row) * K + active_block * 32] = static_cast<float>(127 * sign);
                    published[static_cast<size_t>(row) * K + active_block * 32 + 16] = static_cast<float>(127 * sign);
                    for (int column = 0; column < N; ++column)
                    {
                        const auto &original = blocks[(source_first + column) * superblocks + active_block / 8];
                        const int subblock = active_block % 8;
                        const uint8_t coefficients = original.scales[subblock];
                        const double base = static_cast<double>(fp16_to_fp32(original.d));
                        int dots[2]{};
                        for (int half = 0; half < 2; ++half)
                        {
                            const int group = half * 2;
                            const int index = original.qs[subblock * 4 + group] |
                                (((original.qh[subblock] >> (2 * group)) & 3) << 8);
                            const int magnitude = static_cast<int>(iq2s_grid[index] & 0xffu);
                            const int weight_sign = (original.qs[32 + subblock * 4 + group] & 1) ? -1 : 1;
                            dots[half] = magnitude * weight_sign * 127 * sign;
                        }
                        const double low_scale = (base * (0.5 + (coefficients & 15))) * 0.25;
                        const double high_scale = (base * (0.5 + (coefficients >> 4))) * 0.25;
                        // Independent double evaluation with explicit FP32
                        // publication at each dot product and pair/add edge.
                        volatile float low = static_cast<float>(low_scale * dots[0]);
                        volatile float high = static_cast<float>(high_scale * dots[1]);
                        volatile float pair = static_cast<float>(static_cast<double>(low) + high);
                        expected[static_cast<size_t>(row) * N + column] =
                            static_cast<float>(0.0 + static_cast<double>(pair));
                    }
                }
                ASSERT_EQ(hipMemcpyAsync(input->gpu_data_ptr(), published.data(), published.size() * sizeof(float),
                    hipMemcpyHostToDevice, stream_), hipSuccess);
                TransferEngine::publishCurrentDeviceWrite(input.get(), stream_);
                ASSERT_EQ(hipMemsetAsync(output->gpu_data_ptr(), 0xff, expected.size() * sizeof(float), stream_), hipSuccess);
                ASSERT_TRUE(graph.launch());
                TransferEngine::publishCurrentDeviceWrite(output.get(), stream_);
                const void *q8 = workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A);
                const void *q8_scales = workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE);
                ASSERT_NE(q8, nullptr);
                ASSERT_NE(q8_scales, nullptr);
                ASSERT_EQ(hipMemcpyAsync(observed_q8.data(), q8, observed_q8.size(),
                    hipMemcpyDeviceToHost, stream_), hipSuccess);
                ASSERT_EQ(hipMemcpyAsync(observed_q8_scales.data(), q8_scales,
                    observed_q8_scales.size() * sizeof(float), hipMemcpyDeviceToHost, stream_), hipSuccess);
                ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
                for (size_t index = 0; index < observed_q8.size(); ++index)
                    ASSERT_EQ(observed_q8[index], static_cast<int8_t>(published[index])) << "Q8 index=" << index;
                for (size_t index = 0; index < observed_q8_scales.size(); ++index)
                    ASSERT_EQ(observed_q8_scales[index], 1.0f) << "Q8 scale index=" << index;
                const float *actual = output->data();
                ASSERT_NE(actual, nullptr);
                expectBitwiseEqualFloatRows("IQ2_S captured original equation M=" + std::to_string(M) +
                    " block=" + std::to_string(active_block), actual, expected.data(), expected.size(), N);
            }
            cleanupWorkspace(kernel);
        }
#endif
    }

#endif // HAVE_ROCM

} // anonymous namespace
