/**
 * @file Test__CPUQuantizedGemmParity.cpp
 * @brief Comprehensive GEMM/GEMV parity tests for all quantized formats across thread counts.
 *
 * For each of the 20 supported quantized formats, verifies the VNNI GEMM kernel at:
 *   - M=1 (GEMV decode path), M=9 (small prefill, odd M), M=64 (large prefill)
 *   - N=512 (standard, multiple VNNI chunks), N=32 (ldc<64), N=16 (TP-sharded, ldc<64)
 *   - Every OMP thread count from 1 to 56 (both even and odd)
 *
 * Validates:
 *   - Relative L2 error vs FP32 reference (format-specific threshold)
 *   - Cosine similarity vs FP32 reference (format-specific threshold)
 *   - No NaN/Inf values in output
 *   - No all-zero output rows (catches buffer overflow corruption)
 *
 * The small-N shapes (N=16, N=32) specifically regression-test the 2-row GEMM
 * microkernel overflow bug where _mm512_storeu_ps wrote 64 floats per row,
 * corrupting adjacent rows when ldc < 64. The fix forces the safe small-N
 * dispatch path (tmp[64] + memcpy) whenever ldc < 64.
 *
 * @note Run with:  ctest -R V2_Unit_CPUQuantizedGemmParity
 */

#include "../../utils/NativeQuantisedTestPartialStorage.h"
#include <gtest/gtest.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "tensors/Tensors.h"
#include "../../utils/TestTensorFactory.h"
#include "../../utils/CPUProjectionTestWorkspace.h"
#include "v2/kernels/cpu/gemm/FloatingPointGemmKernel.h"
#include "v2/kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "v2/kernels/cpu/gemm/CPUProjectionQ8Publication.h"
#include <iostream>
#include <numeric>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{

    // =========================================================================
    // Format configuration: name, L2 threshold, cosine threshold
    // =========================================================================

    struct FormatConfig
    {
        const char *name;
        float l2_threshold;
        float cosine_threshold;
    };

    static const std::vector<FormatConfig> FORMAT_TABLE = {
        // Per-block formats (32-element blocks, deferred VNNI packing)
        {"Q8_0", 0.01f, 0.999f},
        {"Q8_1", 0.01f, 0.999f},
        {"Q4_0", 0.01f, 0.999f},
        {"IQ4_NL", 0.01f, 0.999f},
        {"MXFP4", 0.01f, 0.999f},
        {"Q2_0", 0.05f, 0.990f},
        {"Q4_1", 0.01f, 0.999f},
        {"Q5_0", 0.01f, 0.999f},
        {"Q5_1", 0.01f, 0.999f},

        // Superblock formats (256-element blocks, permanent interleaved)
        {"Q6_K", 0.01f, 0.999f},
        {"Q5_K", 0.01f, 0.999f},
        {"Q4_K", 0.01f, 0.999f},
        {"Q3_K", 0.02f, 0.998f},
        {"Q2_K", 0.05f, 0.990f},

        // IQ formats (importance quantized, superblock path)
        {"IQ4_XS", 0.01f, 0.999f},
        {"IQ3_S", 0.05f, 0.990f},
        {"IQ3_XXS", 0.05f, 0.990f},
        {"IQ2_S", 0.10f, 0.970f},
        {"IQ2_XS", 0.10f, 0.970f},
        {"IQ2_XXS", 0.10f, 0.970f},
        {"IQ1_S", 0.15f, 0.940f},
        {"IQ1_M", 0.15f, 0.940f},
    };

    // =========================================================================
    // Shape configurations
    // =========================================================================

    struct ShapeConfig
    {
        int M, N, K;
        const char *label;
    };

    // K=512 is divisible by both 32 (per-block) and 256 (superblock).
    // N=16,32 exercise the ldc<64 overflow protection path.
    // M=1 (GEMV), M=2..4 (MTP verifier small-M), M=9
    // (odd GEMM, GDN bug shape), M=64 (large GEMM).
    static const std::vector<ShapeConfig> SHAPE_TABLE = {
        {1, 512, 512, "GEMV_N512"},
        {1, 32, 512, "GEMV_N32"},
        {2, 512, 512, "GEMM_M2_N512"},
        {2, 32, 512, "GEMM_M2_N32"},
        {3, 512, 512, "GEMM_M3_N512"},
        {3, 32, 512, "GEMM_M3_N32"},
        {4, 512, 512, "GEMM_M4_N512"},
        {4, 32, 512, "GEMM_M4_N32"},
        {9, 512, 512, "GEMM_M9_N512"},
        {9, 32, 512, "GEMM_M9_N32"},
        {9, 16, 512, "GEMM_M9_N16"},
        {64, 512, 512, "GEMM_M64_N512"},
    };

    // =========================================================================
    // Thread count range
    // =========================================================================

    static constexpr int MIN_THREADS = 1;
    // CMake also reserves this many physical cores for the full fixture. Keep
    // the intentional thread-totality sweep and scheduler demand inseparable.
    static constexpr int MAX_THREADS = LLAMINAR_TEST_CPU_GEMM_MAX_THREADS;
    static_assert(MAX_THREADS >= MIN_THREADS);

    // =========================================================================
    // Weight factory: creates quantized weights by format name
    // =========================================================================

    std::unique_ptr<TensorBase> createWeights(const std::string &fmt, size_t N, size_t K)
    {
        if (fmt == "Q8_0")
            return TestTensorFactory::createQ8_0Random({N, K});
        if (fmt == "Q8_1")
            return TestTensorFactory::createQ8_1Random({N, K});
        if (fmt == "Q4_0")
            return TestTensorFactory::createQ4_0Random({N, K});
        if (fmt == "IQ4_NL")
            return TestTensorFactory::createIQ4_NLRandom({N, K});
        if (fmt == "Q4_1")
            return TestTensorFactory::createQ4_1Random({N, K});
        if (fmt == "Q5_0")
            return TestTensorFactory::createQ5_0Random({N, K});
        if (fmt == "Q5_1")
            return TestTensorFactory::createQ5_1Random({N, K});
        if (fmt == "Q6_K")
            return TestTensorFactory::createQ6_KRandom({N, K});
        if (fmt == "Q5_K")
            return TestTensorFactory::createQ5_KRandom({N, K});
        if (fmt == "Q4_K")
            return TestTensorFactory::createQ4_KRandom({N, K});
        if (fmt == "Q3_K")
            return TestTensorFactory::createQ3_KRandom({N, K});
        if (fmt == "Q2_K")
            return TestTensorFactory::createQ2_KRandom({N, K});
        if (fmt == "IQ4_XS")
            return TestTensorFactory::createIQ4_XSRandom({N, K});
        if (fmt == "IQ3_S")
            return TestTensorFactory::createIQ3_SRandom({N, K});
        if (fmt == "IQ3_XXS")
            return TestTensorFactory::createIQ3_XXSRandom({N, K});
        if (fmt == "IQ2_S")
            return TestTensorFactory::createIQ2_SRandom({N, K});
        if (fmt == "IQ2_XS")
            return TestTensorFactory::createIQ2_XSRandom({N, K});
        if (fmt == "IQ2_XXS")
            return TestTensorFactory::createIQ2_XXSRandom({N, K});
        if (fmt == "IQ1_S")
            return TestTensorFactory::createIQ1_SRandom({N, K});
        if (fmt == "IQ1_M")
            return TestTensorFactory::createIQ1_MRandom({N, K});
        if (fmt == "MXFP4")
            return TestTensorFactory::createMXFP4Random({N, K});
        if (fmt == "Q2_0")
            return TestTensorFactory::createQ2_0Random({N, K});
        return nullptr;
    }

    /**
     * @brief Execute one quantized parity cell through production dispatch.
     *
     * Positive OpenMP thread-count totality is part of the installed
     * NativeQuantised policy contract.  The `M=1` cells therefore use `Auto`
     * dispatch while this unit test sweeps every width from one through 56.
     * Forcing the frozen serial oracle here would conceal a missing generated
     * rule or an invalid learned task-ownership schedule.  Ordinary `M>1`
     * cells enter the public GEMM method and exercise the total production
     * prefill heuristic.
     *
     * @param kernel Tensor GEMM created from the quantized test weights.
     * @param input FP32 activation tensor with `M * K` values.
     * @param output FP32 destination tensor with `M * N` values.
     * @param M Number of activation rows.
     * @param N Number of output columns.
     * @param K Number of input columns.
     * @return True when the requested test operation completed.
     */
    bool multiplyQuantizedParityCell(
        ITensorGemm *kernel,
        const TensorBase *input,
        TensorBase *output,
        int M,
        int N,
        int K)
    {
        if (M != 1)
        {
            CPUProjectionTestWorkspace workspace(M, K, cpuProjectionTestRequirements(M, {kernel}));
            return kernel->multiply_tensor(input, output, M, N, K,
                true, 1.f, 0.f, nullptr, nullptr, -1, workspace.get());
        }

        using namespace llaminar2::cpu::native_quantised;
        auto *native_quantised =
            dynamic_cast<CPUNativeQuantisedGemmKernel *>(kernel);
        if (native_quantised == nullptr)
            return false;

        const int k_blocks = (K + 31) / 32;
        std::vector<Q8_1Block> quantized_input(
            static_cast<size_t>(k_blocks));
        quantize_activations_to_q8_1(
            input->data(),
            quantized_input.data(),
            /*M=*/1,
            K,
            k_blocks);
        gemv_native_quantised_preq(
            native_quantised->packedWeights(),
            quantized_input.data(),
            output->mutable_data(), llaminar2::test::NativeQuantisedTestPartialStorage(native_quantised->packedWeights(), 1).span(),
            ISAPath::AUTO,
            DecodeSchedulePolicy::Auto);
        return true;
    }

    // =========================================================================
    // Metrics
    // =========================================================================

    float computeRelativeL2(const float *a, const float *b, size_t n)
    {
        double sum_sq_diff = 0.0, sum_sq_ref = 0.0;
        for (size_t i = 0; i < n; ++i)
        {
            double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sum_sq_diff += diff * diff;
            sum_sq_ref += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (sum_sq_ref > 0) ? static_cast<float>(std::sqrt(sum_sq_diff / sum_sq_ref)) : 0.0f;
    }

    float computeCosineSimilarity(const float *a, const float *b, size_t n)
    {
        double dot = 0, norm_a = 0, norm_b = 0;
        for (size_t i = 0; i < n; ++i)
        {
            dot += (double)a[i] * (double)b[i];
            norm_a += (double)a[i] * (double)a[i];
            norm_b += (double)b[i] * (double)b[i];
        }
        if (norm_a < 1e-15 || norm_b < 1e-15)
            return 0.0f;
        return static_cast<float>(dot / (std::sqrt(norm_a) * std::sqrt(norm_b)));
    }

    // =========================================================================
    // Parameterized test fixture (one instance per format)
    // =========================================================================

    class CPUQuantizedGemmParity : public ::testing::TestWithParam<std::string>
    {
    protected:
        int saved_threads_ = 0;

        void SetUp() override
        {
            saved_threads_ = omp_get_max_threads();
        }

        void TearDown() override
        {
            omp_set_num_threads(saved_threads_);
        }

        const FormatConfig &getConfig() const
        {
            const std::string &name = GetParam();
            for (const auto &cfg : FORMAT_TABLE)
                if (cfg.name == name)
                    return cfg;
            // Should never happen — INSTANTIATE_TEST_SUITE_P uses FORMAT_TABLE names
            static FormatConfig fallback{"UNKNOWN", 0.01f, 0.999f};
            return fallback;
        }
    };

    // =========================================================================
    // Main test: sweep shapes × thread counts for one format
    // =========================================================================

    TEST_P(CPUQuantizedGemmParity, ThreadSweep)
    {
        const auto &cfg = getConfig();
        const std::string &fmt = GetParam();
        constexpr int K = 512;

        int total_checks = 0;

        // Group shapes by N so we create/pack weight tensors only once per N.
        // The VNNI kernel always operates on packed.N columns, so weights must
        // be created with exactly the N dimension needed for each shape group.
        for (int N : {512, 32, 16})
        {
            // Create and pack weights once per N
            auto weights = createWeights(fmt, N, K);
            ASSERT_NE(weights, nullptr) << fmt << " createWeights [" << N << "x" << K << "]";

            auto fp32_weights = TestTensorFactory::createFP32({(size_t)N, (size_t)K});
            weights->to_fp32(fp32_weights->mutable_data());

            auto quantized_gemm = weights->createGemm();
            ASSERT_NE(quantized_gemm, nullptr) << fmt << " createGemm [" << N << "x" << K << "]";

            gemm::FloatingPointGemmKernel fp32_gemm(fp32_weights.get());

            // Process each shape with this N
            for (const auto &shape : SHAPE_TABLE)
            {
                if (shape.N != N)
                    continue;

                SCOPED_TRACE(shape.label);

                const int M = shape.M;

                // Create input once per shape
                auto input = TestTensorFactory::createFP32Random(
                    {(size_t)M, (size_t)K}, -1.0f, 1.0f, 42);

                // Compute FP32 reference at original thread count (thread-independent)
                omp_set_num_threads(saved_threads_);
                auto ref_output = TestTensorFactory::createFP32Zeros({(size_t)M, (size_t)N});
                bool ref_ok = fp32_gemm.multiply_tensor(
                    input.get(), ref_output.get(), M, N, K);
                ASSERT_TRUE(ref_ok) << "FP32 reference failed for " << fmt << " " << shape.label;

                const float *C_ref = ref_output->data();

                // Pre-allocate quantized output (reused across thread counts)
                auto quant_output = TestTensorFactory::createFP32Zeros({(size_t)M, (size_t)N});

                // Track min/max metrics across all thread counts for summary
                float worst_l2 = 0.0f;
                float worst_cosine = 1.0f;

                // Sweep every thread count from 1 to 56
                for (int t = MIN_THREADS; t <= MAX_THREADS; ++t)
                {
                    omp_set_num_threads(t);
                    ++total_checks;

                    // Zero output buffer for this run
                    std::memset(quant_output->mutable_data(), 0, (size_t)M * N * sizeof(float));

                    bool ok = multiplyQuantizedParityCell(
                        quantized_gemm.get(),
                        input.get(),
                        quant_output.get(),
                        M,
                        N,
                        K);
                    EXPECT_TRUE(ok) << fmt << " " << shape.label << " t=" << t
                                    << " multiply_tensor returned false";
                    if (!ok)
                        continue;

                    const float *C_q = quant_output->data();
                    const size_t total = (size_t)M * N;

                    // --- NaN/Inf check ---
                    bool has_anomaly = false;
                    for (size_t i = 0; i < total; ++i)
                    {
                        if (std::isnan(C_q[i]) || std::isinf(C_q[i]))
                        {
                            EXPECT_TRUE(false)
                                << fmt << " " << shape.label << " t=" << t
                                << " NaN/Inf at [" << i / N << "," << i % N << "]";
                            has_anomaly = true;
                            break;
                        }
                    }
                    if (has_anomaly)
                        continue;

                    // --- All-zero row check (catches buffer overflow corruption) ---
                    if (M > 1)
                    {
                        for (int m = 0; m < M; ++m)
                        {
                            bool all_zero = true;
                            for (int n = 0; n < N; ++n)
                            {
                                if (C_q[m * N + n] != 0.0f)
                                {
                                    all_zero = false;
                                    break;
                                }
                            }
                            EXPECT_FALSE(all_zero)
                                << fmt << " " << shape.label << " t=" << t
                                << " row " << m << " all zeros (buffer overflow?)";
                        }
                    }

                    // --- Relative L2 error ---
                    float l2 = computeRelativeL2(C_q, C_ref, total);
                    EXPECT_LT(l2, cfg.l2_threshold)
                        << fmt << " " << shape.label << " t=" << t
                        << " L2=" << (l2 * 100.0f) << "% exceeds "
                        << (cfg.l2_threshold * 100.0f) << "% threshold";

                    // --- Cosine similarity ---
                    float cos_sim = computeCosineSimilarity(C_q, C_ref, total);
                    EXPECT_GT(cos_sim, cfg.cosine_threshold)
                        << fmt << " " << shape.label << " t=" << t
                        << " cosine=" << cos_sim << " below "
                        << cfg.cosine_threshold << " threshold";

                    worst_l2 = std::max(worst_l2, l2);
                    worst_cosine = std::min(worst_cosine, cos_sim);
                }

                // Per-shape summary line
                std::cout << "  " << std::left << std::setw(18) << shape.label
                          << " L2_max=" << std::fixed << std::setprecision(4)
                          << (worst_l2 * 100.0f) << "%"
                          << "  cos_min=" << std::setprecision(6) << worst_cosine
                          << "  (threads 1-" << MAX_THREADS << ")" << std::endl;
            }
        }

        std::cout << "[" << fmt << "] " << total_checks << " checks PASSED"
                  << " (L2<" << (cfg.l2_threshold * 100.0f) << "%"
                  << " cosine>" << cfg.cosine_threshold << ")" << std::endl;
    }

    // =========================================================================
    // Patterned input tests: corruption sentinels and sign patterns
    // =========================================================================

    // Input patterns to test. Each creates an FP32 activation tensor with a
    // specific fill strategy designed to expose different classes of bugs.
    struct InputPattern
    {
        const char *name;
        // Fill the activation tensor (M × K) according to this pattern
        std::function<void(FP32Tensor *, size_t M, size_t K)> fill;
        // If true, odd-numbered rows of A are zero and C's odd rows must be
        // exactly zero (cross-row contamination sentinel)
        bool has_zero_sentinel_rows;
        // Minimum M required for this pattern
        int min_M;
    };

    static const std::vector<InputPattern> PATTERN_TABLE = {
        // --- Patterns valid for any M (including GEMV M=1) ---
        {"all_ones",
         [](FP32Tensor *t, size_t, size_t)
         { TestTensorFactory::fillValue(t, 1.0f); },
         false, 1},
        {"all_neg_ones",
         [](FP32Tensor *t, size_t, size_t)
         { TestTensorFactory::fillValue(t, -1.0f); },
         false, 1},
        {"checkerboard",
         [](FP32Tensor *t, size_t, size_t)
         { TestTensorFactory::fillCheckerboard(t, 0.5f); },
         false, 1},

        // --- Patterns requiring M≥2 (row-alternating with zero sentinels) ---
        {"alternating_1_0",
         [](FP32Tensor *t, size_t, size_t)
         { TestTensorFactory::fillAlternatingRows(t, 1.0f, 0.0f); },
         true, 2},
        {"alternating_neg1_0",
         [](FP32Tensor *t, size_t, size_t)
         { TestTensorFactory::fillAlternatingRows(t, -1.0f, 0.0f); },
         true, 2},
        {"alternating_0_1",
         [](FP32Tensor *t, size_t, size_t)
         { TestTensorFactory::fillAlternatingRows(t, 0.0f, 1.0f); },
         false, 2}, // even rows are the zero sentinels here
    };

    TEST_P(CPUQuantizedGemmParity, PatternedInputs)
    {
        const auto &cfg = getConfig();
        const std::string &fmt = GetParam();
        constexpr int K = 512;

        int total_checks = 0;

        for (int N : {512, 32, 16})
        {
            auto weights = createWeights(fmt, N, K);
            ASSERT_NE(weights, nullptr);

            auto fp32_weights = TestTensorFactory::createFP32({(size_t)N, (size_t)K});
            weights->to_fp32(fp32_weights->mutable_data());

            auto quantized_gemm = weights->createGemm();
            ASSERT_NE(quantized_gemm, nullptr);

            gemm::FloatingPointGemmKernel fp32_gemm(fp32_weights.get());

            for (const auto &shape : SHAPE_TABLE)
            {
                if (shape.N != N)
                    continue;

                for (const auto &pattern : PATTERN_TABLE)
                {
                    if (shape.M < pattern.min_M)
                        continue;
                    SCOPED_TRACE(std::string(shape.label) + "/" + pattern.name);
                    const int M = shape.M;

                    auto input = TestTensorFactory::createFP32({(size_t)M, (size_t)K});
                    pattern.fill(input.get(), M, K);

                    // FP32 reference
                    omp_set_num_threads(saved_threads_);
                    auto ref_output = TestTensorFactory::createFP32Zeros({(size_t)M, (size_t)N});
                    ASSERT_TRUE(fp32_gemm.multiply_tensor(input.get(), ref_output.get(), M, N, K));
                    const float *C_ref = ref_output->data();

                    auto quant_output = TestTensorFactory::createFP32Zeros({(size_t)M, (size_t)N});

                    float worst_l2 = 0.0f;
                    float worst_cosine = 1.0f;
                    int sentinel_violations = 0;

                    for (int t = MIN_THREADS; t <= MAX_THREADS; ++t)
                    {
                        omp_set_num_threads(t);
                        ++total_checks;

                        std::memset(quant_output->mutable_data(), 0, (size_t)M * N * sizeof(float));

                        bool ok = multiplyQuantizedParityCell(
                            quantized_gemm.get(),
                            input.get(),
                            quant_output.get(),
                            M,
                            N,
                            K);
                        EXPECT_TRUE(ok) << fmt << " " << pattern.name
                                        << " " << shape.label << " t=" << t;
                        if (!ok)
                            continue;

                        const float *C_q = quant_output->data();
                        const size_t total = (size_t)M * N;

                        // NaN/Inf check
                        for (size_t i = 0; i < total; ++i)
                        {
                            if (std::isnan(C_q[i]) || std::isinf(C_q[i]))
                            {
                                EXPECT_TRUE(false)
                                    << fmt << " " << pattern.name << " " << shape.label
                                    << " t=" << t << " NaN/Inf at [" << i / N << "," << i % N << "]";
                                break;
                            }
                        }

                        // Zero-row sentinel check: zero input rows must yield zero output rows.
                        // This is an EXACT check — any non-zero value is cross-row contamination.
                        for (int m = 0; m < M; ++m)
                        {
                            bool input_row_is_zero;
                            if (pattern.has_zero_sentinel_rows)
                                input_row_is_zero = (m % 2 == 1); // odd rows are zero
                            else if (std::string(pattern.name) == "alternating_0_1")
                                input_row_is_zero = (m % 2 == 0); // even rows are zero
                            else
                                continue; // no sentinel rows for this pattern

                            if (!input_row_is_zero)
                                continue;

                            for (int n = 0; n < N; ++n)
                            {
                                if (C_q[m * N + n] != 0.0f)
                                {
                                    ++sentinel_violations;
                                    EXPECT_EQ(C_q[m * N + n], 0.0f)
                                        << fmt << " " << pattern.name << " " << shape.label
                                        << " t=" << t << " sentinel row " << m
                                        << " col " << n << " is non-zero (CORRUPTION)";
                                    break; // one failure per row is enough
                                }
                            }
                        }

                        // L2 + cosine on non-zero rows
                        // Patterned (constant) inputs have inherently higher L2 than random
                        // because quantization errors are correlated, not statistically canceling.
                        // Use 2x relaxed L2 threshold; the primary value of this test is the
                        // zero-row sentinel check, not tight numerical bounds.
                        float l2 = computeRelativeL2(C_q, C_ref, total);
                        float cos_sim = computeCosineSimilarity(C_q, C_ref, total);

                        EXPECT_LT(l2, cfg.l2_threshold * 2.0f)
                            << fmt << " " << pattern.name << " " << shape.label << " t=" << t;
                        EXPECT_GT(cos_sim, cfg.cosine_threshold)
                            << fmt << " " << pattern.name << " " << shape.label << " t=" << t;

                        worst_l2 = std::max(worst_l2, l2);
                        worst_cosine = std::min(worst_cosine, cos_sim);
                    }

                    std::cout << "  " << std::left << std::setw(12) << shape.label
                              << "/" << std::setw(20) << pattern.name
                              << " L2_max=" << std::fixed << std::setprecision(4)
                              << (worst_l2 * 100.0f) << "%"
                              << "  cos_min=" << std::setprecision(6) << worst_cosine;
                    if (sentinel_violations > 0)
                        std::cout << "  SENTINEL_VIOLATIONS=" << sentinel_violations;
                    std::cout << std::endl;
                }
            }
        }

        std::cout << "[" << fmt << "/patterned] " << total_checks << " checks PASSED" << std::endl;
    }

    TEST(CPUQuantizedGemmParityRegression, Q5KQwen36NodeTPGDNPrefillShape)
    {
        const int M = 9;
        const int N = 7168;
        const int K = 5120;

        auto weights = TestTensorFactory::createQ5_KRandom(
            {static_cast<size_t>(N), static_cast<size_t>(K)});
        ASSERT_NE(weights, nullptr);

        auto gemm = weights->createGemm();
        ASSERT_NE(gemm, nullptr);

        auto input = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(M), static_cast<size_t>(K)}, -1.0f, 1.0f, 42);
        auto output = TestTensorFactory::createFP32Zeros(
            {static_cast<size_t>(M), static_cast<size_t>(N)});

        CPUProjectionTestWorkspace workspace(M, K, cpuProjectionTestRequirements(M, {gemm.get()}));
        const int saved_threads = omp_get_max_threads();
        for (int threads : {1, std::max(1, saved_threads)})
        {
            SCOPED_TRACE(::testing::Message() << "threads=" << threads);
            omp_set_num_threads(threads);
            std::memset(output->mutable_data(), 0,
                        static_cast<size_t>(M) * N * sizeof(float));

            ASSERT_TRUE(gemm->multiply_tensor(input.get(), output.get(), M, N, K,
                true, 1.f, 0.f, nullptr, nullptr, -1, workspace.get()));

            const float *out = output->data();
            for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i)
            {
                ASSERT_TRUE(std::isfinite(out[i]))
                    << "non-finite output at flat index " << i;
            }

            for (int row = 0; row < M; ++row)
            {
                bool all_zero = true;
                for (int col = 0; col < N; ++col)
                {
                    if (out[static_cast<size_t>(row) * N + col] != 0.0f)
                    {
                        all_zero = false;
                        break;
                    }
                }
                EXPECT_FALSE(all_zero) << "row " << row << " is all zero";
            }
        }
        omp_set_num_threads(saved_threads);
    }

#if !defined(__aarch64__)
    // x86 cache-tiled prefill geometry; ARM native shared-row tiles have no tile config.
    /** @brief One row gives the same bytes on one thread and on a team, on both sides of the size that selects between them. */
    TEST(CPUQuantizedGemmParityRegression, OneRowOwnershipDoesNotChangeItsBytes)
    {
        using namespace llaminar2::cpu::native_quantised;
        constexpr auto edge = kNativeQuantisedRowTeamBytes;
        EXPECT_TRUE(nativeQuantisedRowStaysSerial(1, 32, 64 * edge)) << "one task cannot be shared";
        EXPECT_TRUE(nativeQuantisedRowStaysSerial(16, 32, edge - 1));
        EXPECT_FALSE(nativeQuantisedRowStaysSerial(16, 32, edge));
        EXPECT_FALSE(nativeQuantisedRowStaysSerial(32, 32, 1)) << "a task for every worker is always shared";
        EXPECT_FALSE(nativeQuantisedRowStaysSerial(1, 1, 1));

        const int saved_threads = omp_get_max_threads();
        bool below = false, above = false;
        for (const auto &[N, K] : {std::pair{64, 4096}, std::pair{192, 1024}, std::pair{448, 1024}, std::pair{520, 2048}, std::pair{1024, 4096}})
        {
            SCOPED_TRACE(::testing::Message() << N << "x" << K);
            const auto weights = TestTensorFactory::createQ8_0Random({static_cast<size_t>(N), static_cast<size_t>(K)});
            const auto gemm = weights->createGemm();
            auto *kernel = dynamic_cast<CPUNativeQuantisedGemmKernel *>(gemm.get());
            ASSERT_NE(kernel, nullptr);
            const auto &packed = kernel->packedWeights();
            const auto input = TestTensorFactory::createFP32Random({1, static_cast<size_t>(K)});
            std::vector<Q8_1Block> activation(static_cast<size_t>(K) / 32);
            quantize_activations_to_q8_1(input->data(), activation.data(), 1, K, K / 32);
            for (const int threads : {1, 2, 5, 16, 31})
            {
                omp_set_num_threads(threads);
                // Without a K partition and with fewer blocks than threads, the size decides.
                if (N / 64 >= 2 && (N + 63) / 64 < threads && serialTileConfigForPackedMatrix(packed, N, K, threads).k_tiles <= 1)
                    (packed.native_interleaved.size() < edge ? below : above) = true;
                NativeQuantisedTestPartialStorage partial(packed, 1);
                std::vector<float> chosen(N, -1.f), team(N, -2.f);
                gemv_native_quantised_preq(packed, activation.data(), chosen.data(), partial.span());
#pragma omp parallel
                gemv_native_quantised_preq(packed, activation.data(), team.data(), partial.span());
                EXPECT_EQ(std::memcmp(chosen.data(), team.data(), team.size() * sizeof(float)), 0) << threads << " threads";
            }
        }
        omp_set_num_threads(saved_threads);
        EXPECT_TRUE(below && above) << "the shapes must reach the decision on both sides of the threshold";
    }

    /**
     * @brief Prove ordinary prefill geometry is total for positive team sizes.
     *
     * Decode and grouped decode use generated selectors, while ordinary
     * prefill intentionally retains this runtime geometry policy. Keeping its
     * positive-thread contract explicit prevents a future topology-dependent
     * divide-by-zero or empty launch from hiding behind the trained paths.
     */
    TEST(CPUQuantizedGemmParityRegression, PrefillTileGeometryHasPositiveThreadTotality)
    {
        using namespace llaminar2::cpu::native_quantised;
        constexpr int thread_counts[] = {
            1,
            2,
            3,
            7,
            27,
            28,
            31,
            56,
            112,
            255,
            std::numeric_limits<int>::max(),
        };
        constexpr int m_values[] = {2, 3, 4, 8, 15, 16, 31, 128, 512};
        constexpr int shapes[][2] = {
            {16, 256},
            {896, 896},
            {5120, 17408},
            {248320, 7168},
        };
        using namespace native_quantised_formats;
        const std::array prepared_formats{&Q4_0, &Q4_1, &Q8_0, &Q5_0, &Q5_1, &Q6_K};

        for (const int threads : thread_counts)
        {
            for (const int M : m_values)
            {
                for (const auto &shape : shapes)
                {
                    for (const auto *format : prepared_formats)
                    {
                        const NativeQuantisedPreparedFootprint footprint =
                            preparedFootprintForFormat(*format);
                        SCOPED_TRACE(
                            ::testing::Message()
                            << "threads=" << threads << " M=" << M
                            << " N=" << shape[0] << " K=" << shape[1]
                            << " prepared_stride="
                            << footprint.weight_bytes_per_n_chunk_k_block);
                        const NativeQuantisedTileConfig config =
                            computeTileConfig(
                                shape[0], shape[1], M, footprint, threads);
                        EXPECT_GT(config.n_block_chunks, 0);
                        EXPECT_GE(config.k_tile_blocks, 0);
                        EXPECT_GT(config.m_unroll, 0);
                        EXPECT_GT(config.omp_min_tasks, 0);
                        EXPECT_GE(config.k_tiles, 0);
                    }
                }
            }
        }

        const NativeQuantisedPreparedFootprint footprint =
            preparedFootprintForFormat(native_quantised_formats::Q4_0);
        EXPECT_THROW(
            (void)computeTileConfig(896, 896, 32, footprint, 0),
            std::invalid_argument);
        EXPECT_THROW(
            (void)computeTileConfig(896, 896, 32, footprint, -1),
            std::invalid_argument);
    }

    /**
     * @brief Prove cache tiling uses prepared bytes, encoding, depth, and topology.
     *
     * A fixed injected 1 MiB, 16-way L2 makes every expected block count
     * deterministic. The cases cover symmetric/asymmetric nibble and INT8,
     * file-density Q5, the shallow/deep native-Q6 transition, and odd tile lengths that
     * must not be rounded to an invented cross-block alignment.
     */
    TEST(CPUQuantizedGemmParityRegression, PrefillTileGeometryUsesExactPreparedFootprint)
    {
        using namespace llaminar2::cpu::native_quantised;

        constexpr CPUCacheGeometry cache{
            .private_l2_bytes = 1024u * 1024u,
            .shared_l3_bytes = 32u * 1024u * 1024u,
            .private_l2_ways = 16,
            .shared_l3_ways = 16,
        };
        constexpr int N = 4096;
        constexpr int K = 16384;
        constexpr int M = 32;
        constexpr int threads = 28;

        const NativeQuantisedPreparedFootprint nibble_symmetric_footprint =
            preparedFootprintForFormat(native_quantised_formats::Q4_0);
        const NativeQuantisedPreparedFootprint nibble_asymmetric_footprint =
            preparedFootprintForFormat(native_quantised_formats::Q4_1);
        const NativeQuantisedPreparedFootprint signed_q8_footprint =
            preparedFootprintForFormat(native_quantised_formats::Q8_0);
        const auto q5_symmetric_footprint = preparedFootprintForFormat(native_quantised_formats::Q5_0);
        const auto q5_asymmetric_footprint = preparedFootprintForFormat(native_quantised_formats::Q5_1);
        const NativeQuantisedPreparedFootprint q6_footprint =
            preparedFootprintForFormat(native_quantised_formats::Q6_K);

        EXPECT_EQ(
            nibble_symmetric_footprint.encoding,
            CPUNativeQuantisedEncoding::NibbleLUT);
        EXPECT_FALSE(nibble_symmetric_footprint.is_asymmetric);
        EXPECT_EQ(
            nibble_asymmetric_footprint.encoding,
            CPUNativeQuantisedEncoding::NibbleLUT);
        EXPECT_TRUE(nibble_asymmetric_footprint.is_asymmetric);
        EXPECT_EQ(
            signed_q8_footprint.encoding,
            CPUNativeQuantisedEncoding::SignedInt8SingleScale);
        EXPECT_FALSE(signed_q8_footprint.is_asymmetric);
        EXPECT_EQ(
            q6_footprint.encoding,
            CPUNativeQuantisedEncoding::Q6KNativeDualScale);

        EXPECT_EQ(
            prefillL2ResidencyFraction(nibble_symmetric_footprint, M),
            (NativeQuantisedL2ResidencyFraction{1, 4}));
        EXPECT_EQ(
            prefillL2ResidencyFraction(q6_footprint, 4),
            (NativeQuantisedL2ResidencyFraction{1, 8}));
        EXPECT_EQ(
            prefillL2ResidencyFraction(q6_footprint, 8),
            (NativeQuantisedL2ResidencyFraction{3, 4}));

        const NativeQuantisedTileConfig nibble_symmetric = computeTileConfig(
            N,
            K,
            M,
            nibble_symmetric_footprint,
            threads,
            cache);
        const NativeQuantisedTileConfig nibble_asymmetric = computeTileConfig(
            N,
            K,
            M,
            nibble_asymmetric_footprint,
            threads,
            cache);
        const NativeQuantisedTileConfig signed_q8 = computeTileConfig(
            N,
            K,
            M,
            signed_q8_footprint,
            threads,
            cache);
        const NativeQuantisedTileConfig q6_shallow = computeTileConfig(
            N, K, 4, q6_footprint, threads, cache);
        const NativeQuantisedTileConfig q6_deep = computeTileConfig(
            N, K, M, q6_footprint, threads, cache);

        // Compute the expected capacity independently from the two live rows:
        // one reserved L2 way, two outputs, and two activation blocks per K unit.
        const auto blocksIn = [&](const NativeQuantisedPreparedFootprint &footprint, std::uint64_t budget) {
            return (budget - 2u * footprint.output_bytes_per_row_n_chunk) /
                   (footprint.weight_bytes_per_n_chunk_k_block + 2u * footprint.activation_bytes_per_row_k_block);
        };
        constexpr auto usable_l2 = cache.private_l2_bytes * 15u / 16u;
        constexpr auto default_budget = usable_l2 / 4u;
        EXPECT_EQ(nibble_symmetric.k_tile_blocks, blocksIn(nibble_symmetric_footprint, default_budget));
        EXPECT_EQ(nibble_asymmetric.k_tile_blocks, blocksIn(nibble_asymmetric_footprint, default_budget));
        EXPECT_EQ(signed_q8.k_tile_blocks, blocksIn(signed_q8_footprint, default_budget));
        EXPECT_EQ(q6_shallow.k_tile_blocks, blocksIn(q6_footprint, usable_l2 / 8u));
        EXPECT_EQ(q6_deep.k_tile_blocks, blocksIn(q6_footprint, usable_l2 * 3u / 4u));
        for (const auto &footprint : {q5_symmetric_footprint, q5_asymmetric_footprint})
        {
            EXPECT_EQ(footprint.encoding, CPUNativeQuantisedEncoding::Q5NativeSingleScale);
            const auto compact = computeTileConfig(N, K, M, footprint, threads, cache);
            EXPECT_EQ(compact.k_tile_blocks, blocksIn(footprint, default_budget));
            EXPECT_GT(compact.k_tile_blocks, signed_q8.k_tile_blocks);
        }

        // Small full-K panels remain represented by zero (no tiling).
        EXPECT_EQ(
            computeTileConfig(
                N,
                /*K=*/1024,
                M,
                nibble_symmetric_footprint,
                threads,
                cache)
                .k_tile_blocks,
            0);

        NativeQuantisedPreparedFootprint invalid_footprint{};
        EXPECT_THROW(
            (void)computeTileConfig(
                N, K, M, invalid_footprint, threads, cache),
            std::invalid_argument);

        NativeQuantisedPreparedFootprint invalid_encoding =
            signed_q8_footprint;
        invalid_encoding.encoding =
            static_cast<CPUNativeQuantisedEncoding>(255);
        EXPECT_THROW(
            (void)computeTileConfig(
                N, K, M, invalid_encoding, threads, cache),
            std::invalid_argument);

        CPUCacheGeometry invalid_cache = cache;
        invalid_cache.private_l2_ways = 0;
        EXPECT_THROW(
            (void)computeTileConfig(
                N,
                K,
                M,
                preparedFootprintForFormat(native_quantised_formats::Q4_0),
                threads,
                invalid_cache),
            std::invalid_argument);
    }
#endif

    /**
     * @test Prefill Q8_0 6-row half-chunk multi-projection and fused SwiGLU-Down
     *       match serial M=1 decode outputs byte-for-byte across policies and threads.
     */
    TEST(CPUQuantizedGemmParityRegression, PrefillQ8HalfChunk6RowAndFusedMultiProjectionMatchesSerialM1Replay)
    {
        using namespace llaminar2::cpu::native_quantised;
        const int saved_threads = omp_get_max_threads();
        const int max_t = std::min(16, std::max(1, omp_get_num_procs()));
        const std::vector<int> thread_counts = {1, std::min(4, max_t), max_t};

        for (const auto policy : {CPUProjectionNumericalPolicy::BackendNative,
                                  CPUProjectionNumericalPolicy::GPUAlignedExpert})
        {
            for (const int K : {256, 2048, 4096})
            {
                const int M = 55; // Exercises 48-row sub-strip + 7-row tail (6 + 1) and row-band splitting.
                const int N0 = 97;
                const int N1 = 128;
                auto w0 = TestTensorFactory::createQ8_0Random({static_cast<size_t>(N0), static_cast<size_t>(K)});
                auto w1 = TestTensorFactory::createQ8_0Random({static_cast<size_t>(N1), static_cast<size_t>(K)});
                auto w_dn = TestTensorFactory::createQ8_0Random({static_cast<size_t>(N0), static_cast<size_t>(K)});
                auto k0 = std::make_unique<CPUNativeQuantisedGemmKernel>(w0.get(), 0, -1, policy);
                auto k1 = std::make_unique<CPUNativeQuantisedGemmKernel>(w1.get(), 0, -1, policy);
                auto k_dn = std::make_unique<CPUNativeQuantisedGemmKernel>(w_dn.get(), 0, -1, policy);
                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)}, -1.0f, 1.0f, 101u + static_cast<uint32_t>(K));
                auto up_in = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)}, -1.0f, 1.0f, 202u + static_cast<uint32_t>(K));
                auto bias0 = TestTensorFactory::createFP32Random({static_cast<size_t>(N0)}, -0.25f, 0.25f, 303u);

                for (const int threads : thread_counts)
                {
                    SCOPED_TRACE("policy=" + std::to_string(static_cast<int>(policy)) +
                                 " K=" + std::to_string(K) + " threads=" + std::to_string(threads));
                    omp_set_num_threads(threads);

                    CPUProjectionTestWorkspace ws(M, K, cpuProjectionTestRequirements(M, {k0.get(), k1.get(), k_dn.get()}));
                    auto fused0 = TestTensorFactory::createFP32Zeros({static_cast<size_t>(M), static_cast<size_t>(N0)});
                    auto fused1 = TestTensorFactory::createFP32Zeros({static_cast<size_t>(M), static_cast<size_t>(N1)});
                    std::vector<ITensorGemm::TensorProjectionDesc> descs = {
                        {k0.get(), fused0.get(), N0, bias0.get(), "p0"},
                        {k1.get(), fused1.get(), N1, nullptr, "p1"}};
                    ASSERT_TRUE(k0->multiply_fused_tensor(input.get(), descs, M, K, nullptr, ws.get()));

                    auto swiglu_out = TestTensorFactory::createFP32Zeros({static_cast<size_t>(M), static_cast<size_t>(N0)});
                    ASSERT_TRUE(k_dn->multiply_tensor_with_fused_swiglu(
                        input.get(), up_in.get(), swiglu_out.get(), M, N0, K, 1.0f, 0.0f, ws.get()));

                    // Compare every row byte-for-byte against serial M=1 calls at the same thread count.
                    auto row_in = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(K)});
                    auto row_up = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(K)});
                    auto ref0 = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(N0)});
                    auto ref1 = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(N1)});
                    auto ref_sw = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(N0)});
                    CPUProjectionTestWorkspace ws1(1, K, cpuProjectionTestRequirements(1, {k0.get(), k1.get(), k_dn.get()}));
                    for (int r = 0; r < M; ++r)
                    {
                        std::memcpy(row_in->mutable_data(), input->data() + static_cast<size_t>(r) * K,
                                    static_cast<size_t>(K) * sizeof(float));
                        std::memcpy(row_up->mutable_data(), up_in->data() + static_cast<size_t>(r) * K,
                                    static_cast<size_t>(K) * sizeof(float));
                        ASSERT_TRUE(k0->multiply_tensor(row_in.get(), ref0.get(), 1, N0, K, true, 1.0f, 0.0f,
                                                        bias0.get(), nullptr, -1, ws1.get()));
                        ASSERT_TRUE(k1->multiply_tensor(row_in.get(), ref1.get(), 1, N1, K, true, 1.0f, 0.0f,
                                                        nullptr, nullptr, -1, ws1.get()));
                        ASSERT_TRUE(k_dn->multiply_tensor_with_fused_swiglu(
                            row_in.get(), row_up.get(), ref_sw.get(), 1, N0, K, 1.0f, 0.0f, ws1.get()));
                        ASSERT_EQ(0, std::memcmp(fused0->data() + static_cast<size_t>(r) * N0, ref0->data(),
                                                 static_cast<size_t>(N0) * sizeof(float))) << "fused0 row " << r;
                        ASSERT_EQ(0, std::memcmp(fused1->data() + static_cast<size_t>(r) * N1, ref1->data(),
                                                 static_cast<size_t>(N1) * sizeof(float))) << "fused1 row " << r;
                        ASSERT_EQ(0, std::memcmp(swiglu_out->data() + static_cast<size_t>(r) * N0, ref_sw->data(),
                                                 static_cast<size_t>(N0) * sizeof(float))) << "swiglu row " << r;
                    }
                }
            }
        }
        omp_set_num_threads(saved_threads);
    }

    /**
     * @test Zero-barrier Zipf grouped MoE prefill (Q4_K/Q5_K/Q6_K/Q8_0 + mixed + precomputed
     *       Q6_K low-half sums) and single-expert contiguous Q8_0 SharedExpertFFN prefill
     *       produce bit-exact outputs matching serial M=1 per-row execution.
     */
    TEST(CPUQuantizedGemmParityRegression, PrefillGroupedMoEZeroBarrierAndSingleSharedQ8Replay)
    {
        using namespace llaminar2::cpu::native_quantised;
        const int saved_threads = omp_get_max_threads();
        const int max_t = std::min(16, std::max(1, omp_get_num_procs()));
        const std::vector<int> thread_counts = {1, std::min(4, max_t), max_t};

        constexpr int kHidden = 512;
        constexpr int kInter = 256;
        constexpr int kInBlocks = kHidden / Q8_1Block::BLOCK_SIZE;
        constexpr int kActBlocks = kInter / Q8_1Block::BLOCK_SIZE;

        auto makeWeight = [](const std::string &fmt, size_t n, size_t k) -> std::unique_ptr<TensorBase> {
            if (fmt == "Q4_K") return TestTensorFactory::createQ4_KRandom({n, k});
            if (fmt == "Q5_K") return TestTensorFactory::createQ5_KRandom({n, k});
            if (fmt == "Q6_K") return TestTensorFactory::createQ6_KRandom({n, k});
            return TestTensorFactory::createQ8_0Random({n, k});
        };

        struct MixSpec { const char *name; const char *gu_fmt; const char *dn_fmt; std::vector<int> expert_rows; float swiglu_limit; };
        const std::vector<MixSpec> specs = {
            // Single-expert contiguous Q8_0 (SharedExpertFFN half-chunk path, M=131 -> 2x48 + 35 tail).
            {"SharedQ8_Single", "Q8_0", "Q8_0", {131}, 0.0f},
            // Skewed Zipf routed MoE hitting cold whole-expert (1..48), 1-band hot (55), and multi-band outlier (165).
            {"Zipf_Q4K_Q6K", "Q4_K", "Q6_K", {1, 2, 3, 4, 5, 6, 7, 13, 48, 55, 165}, 0.0f},
            {"Zipf_Q5K_Q5K", "Q5_K", "Q5_K", {1, 4, 7, 48, 53, 165}, 7.0f},
            {"Zipf_Q6K_Q6K", "Q6_K", "Q6_K", {1, 3, 4, 15, 48, 61, 165}, 0.0f},
            {"Zipf_Q8_0",    "Q8_0", "Q8_0", {1, 2, 5, 6, 17, 48, 57, 165}, 0.0f},
        };

        uint32_t seed = 4242u;
        for (const auto policy : {CPUProjectionNumericalPolicy::BackendNative,
                                  CPUProjectionNumericalPolicy::GPUAlignedExpert})
        {
            for (const auto &spec : specs)
            {
                const size_t num_experts = spec.expert_rows.size();
                int route_rows = 0;
                for (int r : spec.expert_rows) route_rows += r;
                const int unique_rows = (num_experts == 1u) ? route_rows : 173;

                auto unique_fp32 = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(unique_rows), static_cast<size_t>(kHidden)}, -1.0f, 1.0f, ++seed);
                std::vector<Q8_1Block> unique_q8(static_cast<size_t>(unique_rows) * kInBlocks);
                quantize_activations_to_q8_1(unique_fp32->data(), unique_q8.data(), unique_rows, kHidden, kInBlocks, policy);

                std::vector<int> router_indices(static_cast<size_t>(route_rows));
                if (num_experts == 1u)
                {
                    std::iota(router_indices.begin(), router_indices.end(), 0);
                }
                else
                {
                    for (int i = 0; i < route_rows; ++i)
                        router_indices[static_cast<size_t>(i)] = (i * 37 + 11) % unique_rows;
                }

                std::vector<std::unique_ptr<TensorBase>> weights;
                std::vector<std::unique_ptr<CPUNativeQuantisedGemmKernel>> g_k, u_k, d_k;
                for (size_t e = 0; e < num_experts; ++e)
                {
                    weights.push_back(makeWeight(spec.gu_fmt, kInter, kHidden));
                    g_k.push_back(std::make_unique<CPUNativeQuantisedGemmKernel>(weights.back().get(), 0, -1, policy));
                    weights.push_back(makeWeight(spec.gu_fmt, kInter, kHidden));
                    u_k.push_back(std::make_unique<CPUNativeQuantisedGemmKernel>(weights.back().get(), 0, -1, policy));
                    weights.push_back(makeWeight(spec.dn_fmt, kHidden, kInter));
                    d_k.push_back(std::make_unique<CPUNativeQuantisedGemmKernel>(weights.back().get(), 0, -1, policy));
                }

                for (const int threads : thread_counts)
                {
                    SCOPED_TRACE(std::string(spec.name) + " policy=" + std::to_string(static_cast<int>(policy)) +
                                 " threads=" + std::to_string(threads));
                    omp_set_num_threads(threads);

                    std::vector<Q8_1Block> act_q8(static_cast<size_t>(route_rows) * kActBlocks);
                    std::vector<float> got_out(static_cast<size_t>(route_rows) * kHidden, 0.0f);
                    std::vector<float> dummy_gu(static_cast<size_t>(route_rows) * kInter, 0.0f);

                    std::vector<CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc> gu_descs;
                    std::vector<CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc> dn_descs;
                    int cursor = 0;
                    for (size_t e = 0; e < num_experts; ++e)
                    {
                        const int er = spec.expert_rows[e];
                        gu_descs.push_back({.kernel = g_k[e].get(), .input_q8 = unique_q8.data(),
                                            .output = dummy_gu.data() + static_cast<size_t>(cursor) * kInter,
                                            .rows = er, .n = kInter, .ldc = kInter,
                                            .purpose = ProjectionRowsPurpose::Prefill});
                        gu_descs.push_back({.kernel = u_k[e].get(), .input_q8 = unique_q8.data(),
                                            .output = dummy_gu.data() + static_cast<size_t>(cursor) * kInter,
                                            .rows = er, .n = kInter, .ldc = kInter,
                                            .purpose = ProjectionRowsPurpose::Prefill});
                        dn_descs.push_back({.kernel = d_k[e].get(),
                                            .input_q8 = act_q8.data() + static_cast<size_t>(cursor) * kActBlocks,
                                            .output = got_out.data() + static_cast<size_t>(cursor) * kHidden,
                                            .rows = er, .n = kHidden, .ldc = kHidden,
                                            .purpose = ProjectionRowsPurpose::Prefill});
                        cursor += er;
                    }

                    ASSERT_TRUE(CPUNativeQuantisedGemmKernel::execute_moe_grouped_fused_ffn(
                        gu_descs, unique_q8.data(), unique_rows, kInBlocks, router_indices,
                        kHidden, act_q8.data(), route_rows, kInter, kActBlocks, dn_descs,
                        std::nullopt, spec.swiglu_limit));

                    // Build exact serial M=1 reference per route row at the same thread count.
                    std::vector<float> ref_out(static_cast<size_t>(route_rows) * kHidden, 0.0f);
                    std::vector<float> g1(kInter), u1(kInter);
                    std::vector<Q8_1Block> a1(kActBlocks);
                    cursor = 0;
                    for (size_t e = 0; e < num_experts; ++e)
                    {
                        const int er = spec.expert_rows[e];
                        for (int r = 0; r < er; ++r)
                        {
                            const int urow = router_indices[static_cast<size_t>(cursor + r)];
                            const Q8_1Block *in1 = unique_q8.data() + static_cast<size_t>(urow) * kInBlocks;
                            std::array<CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc, 2> gu1 = {{
                                {.kernel = g_k[e].get(), .input_q8 = in1, .output = g1.data(), .rows = 1, .n = kInter, .ldc = kInter},
                                {.kernel = u_k[e].get(), .input_q8 = in1, .output = u1.data(), .rows = 1, .n = kInter, .ldc = kInter}}};
                            std::array<CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc, 1> dn1 = {{
                                {.kernel = d_k[e].get(), .input_q8 = a1.data(),
                                 .output = ref_out.data() + static_cast<size_t>(cursor + r) * kHidden,
                                 .rows = 1, .n = kHidden, .ldc = kHidden}}};
                            std::array<int, 1> idx1 = {0};
                            ASSERT_TRUE(CPUNativeQuantisedGemmKernel::execute_moe_grouped_fused_ffn(
                                gu1, in1, 1, kInBlocks, idx1, kHidden, a1.data(), 1, kInter, kActBlocks,
                                dn1, std::nullopt, spec.swiglu_limit));
                        }
                        cursor += er;
                    }

                    ASSERT_EQ(0, std::memcmp(got_out.data(), ref_out.data(), got_out.size() * sizeof(float)))
                        << "Byte mismatch in " << spec.name;
                }
            }
        }
        omp_set_num_threads(saved_threads);
    }

    /**
     * @test Dense AVX-512 codebook-panel prefill (`multiply_tensor`, `multiply_fused_tensor`
     *       including mixed Q8_0 + non-Q8 bundles, and `multiply_tensor_with_fused_swiglu`)
     *       is 0-ULP byte-identical to serial M=1 decode across all 18 non-Q8 codebooks,
     *       both numerical policies, K=256 (k_tiles=1) & K=2048 (k_tiles>1), and thread counts.
     */
    TEST(CPUQuantizedGemmParityRegression, PrefillDenseCodebookPanelsMatchesSerialM1Replay)
    {
        using namespace llaminar2::cpu::native_quantised;
        const int saved_threads = omp_get_max_threads();
        const int max_t = std::min(16, std::max(1, omp_get_num_procs()));
        const std::vector<int> thread_counts = {1, std::min(4, max_t), max_t};

        struct PairSpec { const char *name; const char *fmt0; const char *fmt1; const char *dn_fmt; };
        const std::vector<PairSpec> specs = {
            {"Q8_0+Q6_K_Q6_K",     "Q8_0",    "Q6_K",    "Q6_K"},
            {"Q5_K+Q4_K_Q5_K",     "Q5_K",    "Q4_K",    "Q5_K"},
            {"IQ4_XS+IQ3_S_IQ4_XS","IQ4_XS",  "IQ3_S",   "IQ4_XS"},
            {"IQ4_NL+Q4_0_Q5_0",   "IQ4_NL",  "Q4_0",    "Q5_0"},
            {"Q4_1+Q5_1_Q4_K",     "Q4_1",    "Q5_1",    "Q4_K"},
            {"Q3_K+Q2_K_Q3_K",     "Q3_K",    "Q2_K",    "Q3_K"},
            {"IQ3_XXS+IQ2_S_IQ2_XS","IQ3_XXS","IQ2_S",   "IQ2_XS"},
            {"IQ2_XXS+IQ1_S_IQ1_M","IQ2_XXS", "IQ1_S",   "IQ1_M"},
        };

        for (const auto policy : {CPUProjectionNumericalPolicy::BackendNative,
                                  CPUProjectionNumericalPolicy::GPUAlignedExpert})
        {
            for (const int K : {256, 2048})
            {
                const int M = 39; // Hits M>=16 dense L1 panel + 6-row tiles + 3-row tail.
                const int N0 = 97;
                const int N1 = 128;
                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)}, -1.0f, 1.0f, 505u + static_cast<uint32_t>(K));
                auto up_in = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)}, -1.0f, 1.0f, 606u + static_cast<uint32_t>(K));
                auto bias0 = TestTensorFactory::createFP32Random({static_cast<size_t>(N0)}, -0.25f, 0.25f, 707u);

                for (const auto &spec : specs)
                {
                    auto w0 = createWeights(spec.fmt0, static_cast<size_t>(N0), static_cast<size_t>(K));
                    auto w1 = createWeights(spec.fmt1, static_cast<size_t>(N1), static_cast<size_t>(K));
                    auto w_dn = createWeights(spec.dn_fmt, static_cast<size_t>(N0), static_cast<size_t>(K));
                    ASSERT_NE(w0, nullptr);
                    ASSERT_NE(w1, nullptr);
                    ASSERT_NE(w_dn, nullptr);
                    auto k0 = std::make_unique<CPUNativeQuantisedGemmKernel>(w0.get(), 0, -1, policy);
                    auto k1 = std::make_unique<CPUNativeQuantisedGemmKernel>(w1.get(), 0, -1, policy);
                    auto k_dn = std::make_unique<CPUNativeQuantisedGemmKernel>(w_dn.get(), 0, -1, policy);

                    for (const int threads : thread_counts)
                    {
                        SCOPED_TRACE(std::string(spec.name) + " policy=" + std::to_string(static_cast<int>(policy)) +
                                     " K=" + std::to_string(K) + " threads=" + std::to_string(threads));
                        omp_set_num_threads(threads);

                        CPUProjectionTestWorkspace ws(M, K, cpuProjectionTestRequirements(M, {k0.get(), k1.get(), k_dn.get()}));
                        auto direct0 = TestTensorFactory::createFP32Zeros({static_cast<size_t>(M), static_cast<size_t>(N0)});
                        auto fused0 = TestTensorFactory::createFP32Zeros({static_cast<size_t>(M), static_cast<size_t>(N0)});
                        auto fused1 = TestTensorFactory::createFP32Zeros({static_cast<size_t>(M), static_cast<size_t>(N1)});
                        auto swiglu_out = TestTensorFactory::createFP32Zeros({static_cast<size_t>(M), static_cast<size_t>(N0)});

                        ASSERT_TRUE(k0->multiply_tensor(input.get(), direct0.get(), M, N0, K, true, 1.0f, 0.0f,
                                                        bias0.get(), nullptr, -1, ws.get()));
                        std::vector<ITensorGemm::TensorProjectionDesc> descs = {
                            {k0.get(), fused0.get(), N0, bias0.get(), "p0"},
                            {k1.get(), fused1.get(), N1, nullptr, "p1"}};
                        ASSERT_TRUE(k0->multiply_fused_tensor(input.get(), descs, M, K, nullptr, ws.get()));
                        ASSERT_TRUE(k_dn->multiply_tensor_with_fused_swiglu(
                            input.get(), up_in.get(), swiglu_out.get(), M, N0, K, 1.0f, 0.0f, ws.get()));

                        ASSERT_EQ(0, std::memcmp(direct0->data(), fused0->data(),
                                                 static_cast<size_t>(M) * N0 * sizeof(float))) << "direct != fused0";

                        // Verify every row byte-for-byte against serial M=1 at the same thread count.
                        auto row_in = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(K)});
                        auto row_up = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(K)});
                        auto ref0 = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(N0)});
                        auto ref1 = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(N1)});
                        auto ref_sw = TestTensorFactory::createFP32Zeros({1u, static_cast<size_t>(N0)});
                        CPUProjectionTestWorkspace ws1(1, K, cpuProjectionTestRequirements(1, {k0.get(), k1.get(), k_dn.get()}));
                        for (int r = 0; r < M; ++r)
                        {
                            std::memcpy(row_in->mutable_data(), input->data() + static_cast<size_t>(r) * K,
                                        static_cast<size_t>(K) * sizeof(float));
                            std::memcpy(row_up->mutable_data(), up_in->data() + static_cast<size_t>(r) * K,
                                        static_cast<size_t>(K) * sizeof(float));
                            ASSERT_TRUE(k0->multiply_tensor(row_in.get(), ref0.get(), 1, N0, K, true, 1.0f, 0.0f,
                                                            bias0.get(), nullptr, -1, ws1.get()));
                            ASSERT_TRUE(k1->multiply_tensor(row_in.get(), ref1.get(), 1, N1, K, true, 1.0f, 0.0f,
                                                            nullptr, nullptr, -1, ws1.get()));
                            ASSERT_TRUE(k_dn->multiply_tensor_with_fused_swiglu(
                                row_in.get(), row_up.get(), ref_sw.get(), 1, N0, K, 1.0f, 0.0f, ws1.get()));
                            ASSERT_EQ(0, std::memcmp(fused0->data() + static_cast<size_t>(r) * N0, ref0->data(),
                                                     static_cast<size_t>(N0) * sizeof(float))) << "fused0 row " << r;
                            ASSERT_EQ(0, std::memcmp(fused1->data() + static_cast<size_t>(r) * N1, ref1->data(),
                                                     static_cast<size_t>(N1) * sizeof(float))) << "fused1 row " << r;
                            ASSERT_EQ(0, std::memcmp(swiglu_out->data() + static_cast<size_t>(r) * N0, ref_sw->data(),
                                                     static_cast<size_t>(N0) * sizeof(float))) << "swiglu row " << r;
                        }
                    }
                }
            }
        }
        omp_set_num_threads(saved_threads);
    }

    /**
     * @test Grouped MoE & single-expert SharedExpertFFN prefill across ALL newly paneled
     *       codebooks (IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/Q2_K/IQ3_XXS/IQ3_S/Q3_K/IQ4_XS/
     *       IQ4_NL/Q4_0/Q4_1/Q5_0/Q5_1 + Q5_K/Q6_K shared) matches serial M=1 byte-for-byte.
     */
    TEST(CPUQuantizedGemmParityRegression, PrefillGroupedMoEAllCodebookPanelsMatchesSerialM1Replay)
    {
        using namespace llaminar2::cpu::native_quantised;
        const int saved_threads = omp_get_max_threads();
        const int max_t = std::min(16, std::max(1, omp_get_num_procs()));
        const std::vector<int> thread_counts = {1, max_t};

        constexpr int kHidden = 512;
        constexpr int kInter = 256;
        constexpr int kInBlocks = kHidden / Q8_1Block::BLOCK_SIZE;
        constexpr int kActBlocks = kInter / Q8_1Block::BLOCK_SIZE;

        struct MixSpec { const char *name; const char *gu_fmt; const char *dn_fmt; std::vector<int> expert_rows; };
        const std::vector<MixSpec> specs = {
            // Single-expert paneled SharedExpertFFN paths (non-Q8_0)
            {"Shared_Q5K",         "Q5_K",    "Q5_K",    {107}},
            {"Shared_Q6K",         "Q6_K",    "Q6_K",    {107}},
            {"Shared_Q5K_Q6K",     "Q5_K",    "Q6_K",    {107}},
            // Zipf routed MoE covering all newly paneled IQ* and K/block codebooks across cold/hot/arbitrary-row strips
            {"Zipf_IQ1_S",         "IQ1_S",   "IQ1_S",   {1, 3, 7, 19, 55, 73}},
            {"Zipf_IQ1_M",         "IQ1_M",   "IQ1_M",   {1, 3, 7, 19, 55, 73}},
            {"Zipf_IQ2_XXS",       "IQ2_XXS", "IQ2_XXS", {1, 3, 7, 19, 55, 73}},
            {"Zipf_IQ2_XS",        "IQ2_XS",  "IQ2_XS",  {1, 3, 7, 19, 55, 73}},
            {"Zipf_IQ2_S",         "IQ2_S",   "IQ2_S",   {1, 3, 7, 19, 55, 73}},
            {"Zipf_Q2_K",          "Q2_K",    "Q2_K",    {1, 3, 7, 19, 55, 73}},
            {"Zipf_IQ3_XXS",       "IQ3_XXS", "IQ3_XXS", {1, 3, 7, 19, 55, 73}},
            {"Zipf_IQ3_S",         "IQ3_S",   "IQ3_S",   {1, 3, 7, 19, 55, 73}},
            {"Zipf_Q3_K",          "Q3_K",    "Q3_K",    {1, 3, 7, 19, 55, 73}},
            {"Zipf_IQ4_XS",        "IQ4_XS",  "IQ4_XS",  {1, 3, 4, 19, 55, 73}},
            {"Zipf_IQ4_NL_Q4_0",   "IQ4_NL",  "Q4_0",    {1, 3, 4, 19, 55, 73}},
            {"Zipf_Q4_1_Q5_0",     "Q4_1",    "Q5_0",    {1, 3, 4, 19, 55, 73}},
            {"Zipf_Q5_1_IQ2_XS",   "Q5_1",    "IQ2_XS",  {1, 3, 7, 19, 55, 73}},
        };

        uint32_t seed = 8181u;
        for (const auto policy : {CPUProjectionNumericalPolicy::BackendNative,
                                  CPUProjectionNumericalPolicy::GPUAlignedExpert})
        {
            for (const auto &spec : specs)
            {
                const size_t num_experts = spec.expert_rows.size();
                int route_rows = 0;
                for (int r : spec.expert_rows) route_rows += r;
                const int unique_rows = (num_experts == 1u) ? route_rows : 97;

                auto unique_fp32 = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(unique_rows), static_cast<size_t>(kHidden)}, -1.0f, 1.0f, ++seed);
                std::vector<Q8_1Block> unique_q8(static_cast<size_t>(unique_rows) * kInBlocks);
                quantize_activations_to_q8_1(unique_fp32->data(), unique_q8.data(), unique_rows, kHidden, kInBlocks, policy);

                std::vector<int> router_indices(static_cast<size_t>(route_rows));
                if (num_experts == 1u)
                {
                    std::iota(router_indices.begin(), router_indices.end(), 0);
                }
                else
                {
                    for (int i = 0; i < route_rows; ++i)
                        router_indices[static_cast<size_t>(i)] = (i * 29 + 7) % unique_rows;
                }

                std::vector<std::unique_ptr<TensorBase>> weights;
                std::vector<std::unique_ptr<CPUNativeQuantisedGemmKernel>> g_k, u_k, d_k;
                for (size_t e = 0; e < num_experts; ++e)
                {
                    weights.push_back(createWeights(spec.gu_fmt, kInter, kHidden));
                    g_k.push_back(std::make_unique<CPUNativeQuantisedGemmKernel>(weights.back().get(), 0, -1, policy));
                    weights.push_back(createWeights(spec.gu_fmt, kInter, kHidden));
                    u_k.push_back(std::make_unique<CPUNativeQuantisedGemmKernel>(weights.back().get(), 0, -1, policy));
                    weights.push_back(createWeights(spec.dn_fmt, kHidden, kInter));
                    d_k.push_back(std::make_unique<CPUNativeQuantisedGemmKernel>(weights.back().get(), 0, -1, policy));
                }

                for (const int threads : thread_counts)
                {
                    SCOPED_TRACE(std::string(spec.name) + " policy=" + std::to_string(static_cast<int>(policy)) +
                                 " threads=" + std::to_string(threads));
                    omp_set_num_threads(threads);

                    std::vector<Q8_1Block> act_q8(static_cast<size_t>(route_rows) * kActBlocks);
                    std::vector<float> got_out(static_cast<size_t>(route_rows) * kHidden, 0.0f);
                    std::vector<float> dummy_gu(static_cast<size_t>(route_rows) * kInter, 0.0f);

                    std::vector<CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc> gu_descs;
                    std::vector<CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc> dn_descs;
                    int cursor = 0;
                    for (size_t e = 0; e < num_experts; ++e)
                    {
                        const int er = spec.expert_rows[e];
                        gu_descs.push_back({.kernel = g_k[e].get(), .input_q8 = unique_q8.data(),
                                            .output = dummy_gu.data() + static_cast<size_t>(cursor) * kInter,
                                            .rows = er, .n = kInter, .ldc = kInter,
                                            .purpose = ProjectionRowsPurpose::Prefill});
                        gu_descs.push_back({.kernel = u_k[e].get(), .input_q8 = unique_q8.data(),
                                            .output = dummy_gu.data() + static_cast<size_t>(cursor) * kInter,
                                            .rows = er, .n = kInter, .ldc = kInter,
                                            .purpose = ProjectionRowsPurpose::Prefill});
                        dn_descs.push_back({.kernel = d_k[e].get(),
                                            .input_q8 = act_q8.data() + static_cast<size_t>(cursor) * kActBlocks,
                                            .output = got_out.data() + static_cast<size_t>(cursor) * kHidden,
                                            .rows = er, .n = kHidden, .ldc = kHidden,
                                            .purpose = ProjectionRowsPurpose::Prefill});
                        cursor += er;
                    }

                    ASSERT_TRUE(CPUNativeQuantisedGemmKernel::execute_moe_grouped_fused_ffn(
                        gu_descs, unique_q8.data(), unique_rows, kInBlocks, router_indices,
                        kHidden, act_q8.data(), route_rows, kInter, kActBlocks, dn_descs,
                        std::nullopt, 0.0f));

                    std::vector<float> ref_out(static_cast<size_t>(route_rows) * kHidden, 0.0f);
                    std::vector<float> g1(kInter), u1(kInter);
                    std::vector<Q8_1Block> a1(kActBlocks);
                    cursor = 0;
                    for (size_t e = 0; e < num_experts; ++e)
                    {
                        const int er = spec.expert_rows[e];
                        for (int r = 0; r < er; ++r)
                        {
                            const int urow = router_indices[static_cast<size_t>(cursor + r)];
                            const Q8_1Block *in1 = unique_q8.data() + static_cast<size_t>(urow) * kInBlocks;
                            std::array<CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc, 2> gu1 = {{
                                {.kernel = g_k[e].get(), .input_q8 = in1, .output = g1.data(), .rows = 1, .n = kInter, .ldc = kInter},
                                {.kernel = u_k[e].get(), .input_q8 = in1, .output = u1.data(), .rows = 1, .n = kInter, .ldc = kInter}}};
                            std::array<CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc, 1> dn1 = {{
                                {.kernel = d_k[e].get(), .input_q8 = a1.data(),
                                 .output = ref_out.data() + static_cast<size_t>(cursor + r) * kHidden,
                                 .rows = 1, .n = kHidden, .ldc = kHidden}}};
                            std::array<int, 1> idx1 = {0};
                            ASSERT_TRUE(CPUNativeQuantisedGemmKernel::execute_moe_grouped_fused_ffn(
                                gu1, in1, 1, kInBlocks, idx1, kHidden, a1.data(), 1, kInter, kActBlocks,
                                dn1, std::nullopt, 0.0f));
                        }
                        cursor += er;
                    }

                    ASSERT_EQ(0, std::memcmp(got_out.data(), ref_out.data(), got_out.size() * sizeof(float)))
                        << "Byte mismatch in " << spec.name;
                }
            }
        }
        omp_set_num_threads(saved_threads);
    }

    /**
     * @test TwoTermQ8 (`multiply_q8_residual_corrected`, both direct and HCResidualDownInput)
     *       AVX-512 codebook-panel prefill is 0-ULP byte-identical to serial M=1 replay across
     *       non-Q8 HC codebooks (`Q6_K`, `Q4_K`, `Q5_K`, `IQ4_XS`, `Q3_K`, `Q2_K`, `IQ3_S`,
     *       `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`), partial live counts, nonfinite
     *       rejection, and thread counts.
     */
    TEST(CPUQuantizedGemmParityRegression, PrefillTwoTermQ8CodebookPanelsMatchesReferenceReplay)
    {
        using namespace llaminar2::cpu::native_quantised;
        const int saved_threads = omp_get_max_threads();
        const int max_t = std::min(16, std::max(1, omp_get_num_procs()));
        const std::vector<int> thread_counts = {1, std::min(4, max_t), max_t};
        const std::vector<const char *> fmts = {
            "Q6_K", "Q4_K", "Q5_K", "IQ4_XS", "Q3_K", "Q2_K",
            "IQ3_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_S", "IQ1_M"};

        constexpr int kM = 37; // Hits live >= 8 panel path + 6-row tiles + 1-row tail + partial live.
        constexpr int kK = 256;
        const std::vector<int> ns = {97, 256}; // Exercises both valid < 64 tail and full 64-col chunks.

        auto raw_in = TestTensorFactory::createFP32Random({kM, kK}, -1.5f, 1.5f, 909u);
        for (int r = 0; r < kM; ++r)
            raw_in->mutable_data()[static_cast<size_t>(r) * kK] *= 13.5f; // Exercises residual Q8 term.

        for (const char *fmt : fmts)
        {
            for (const int N : ns)
            {
                auto weight = createWeights(fmt, static_cast<size_t>(N), static_cast<size_t>(kK));
                ASSERT_NE(weight, nullptr) << fmt;
                CPUNativeQuantisedGemmKernel kernel(weight.get(), 0, -1, CPUProjectionNumericalPolicy::BackendNative);
                auto reqs = kernel.q8ResidualCorrectionWorkspaceRequirements(kM, N, kK);
                CPUProjectionTestWorkspace ws(reqs);

                // Serial M=1 reference for both direct and HCResidualDownInput overloads.
                FP32Tensor row1({1, kK}, DeviceId::cpu());
                FP32Tensor act1({1, kK}, DeviceId::cpu());
                FP32Tensor out1({1, static_cast<size_t>(N)}, DeviceId::cpu());
                std::vector<float> ref_direct(static_cast<size_t>(kM) * N, 0.0f);
                std::vector<float> ref_hc_out(static_cast<size_t>(kM) * N, 0.0f);
                std::vector<float> ref_hc_act(static_cast<size_t>(kM) * kK, 0.0f);
                omp_set_num_threads(1);
                for (int r = 0; r < kM; ++r)
                {
                    std::memcpy(row1.mutable_data(), raw_in->data() + static_cast<size_t>(r) * kK, kK * sizeof(float));
                    kernel.multiply_q8_residual_corrected(&row1, &out1, DeviceRowRange::fullyActive(1), N, kK, ws.get());
                    std::memcpy(ref_direct.data() + static_cast<size_t>(r) * N, out1.data(), N * sizeof(float));

                    HCResidualDownInput hc1{row1, act1, std::nullopt, nullptr};
                    kernel.multiply_q8_residual_corrected(hc1, &out1, DeviceRowRange::fullyActive(1), N, kK, ws.get());
                    std::memcpy(ref_hc_out.data() + static_cast<size_t>(r) * N, out1.data(), N * sizeof(float));
                    std::memcpy(ref_hc_act.data() + static_cast<size_t>(r) * kK, act1.data(), kK * sizeof(float));
                }

                FP32Tensor got_out({kM, static_cast<size_t>(N)}, DeviceId::cpu());
                FP32Tensor got_act({kM, kK}, DeviceId::cpu());
                for (const int threads : thread_counts)
                {
                    SCOPED_TRACE(std::string(fmt) + " N=" + std::to_string(N) + " threads=" + std::to_string(threads));
                    omp_set_num_threads(threads);
                    for (const int live : {kM, 19, 0})
                    {
                        std::fill_n(got_out.mutable_data(), got_out.numel(), -7777.0f);
                        kernel.multiply_q8_residual_corrected(
                            raw_in.get(), &got_out, DeviceRowRange::deviceCounted(kM, &live), N, kK, ws.get());
                        if (live > 0)
                        {
                            ASSERT_EQ(0, std::memcmp(got_out.data(), ref_direct.data(),
                                                     static_cast<size_t>(live) * N * sizeof(float)));
                        }
                        for (size_t i = static_cast<size_t>(live) * N; i < got_out.numel(); ++i)
                            ASSERT_EQ(got_out.data()[i], -7777.0f);

                        std::fill_n(got_out.mutable_data(), got_out.numel(), -8888.0f);
                        std::fill_n(got_act.mutable_data(), got_act.numel(), -9999.0f);
                        HCResidualDownInput hc{*raw_in, got_act, std::nullopt, nullptr};
                        kernel.multiply_q8_residual_corrected(
                            hc, &got_out, DeviceRowRange::deviceCounted(kM, &live), N, kK, ws.get());
                        if (live > 0)
                        {
                            ASSERT_EQ(0, std::memcmp(got_out.data(), ref_hc_out.data(),
                                                     static_cast<size_t>(live) * N * sizeof(float)));
                            ASSERT_EQ(0, std::memcmp(got_act.data(), ref_hc_act.data(),
                                                     static_cast<size_t>(live) * kK * sizeof(float)));
                        }
                        for (size_t i = static_cast<size_t>(live) * N; i < got_out.numel(); ++i)
                            ASSERT_EQ(got_out.data()[i], -8888.0f);
                    }
                }

                // Nonfinite activation must reject cleanly without mutating output.
                if (N == 97)
                {
                    FP32Tensor bad_in({kM, kK}, DeviceId::cpu());
                    std::memcpy(bad_in.mutable_data(), raw_in->data(), bad_in.numel() * sizeof(float));
                    bad_in.mutable_data()[13 * kK + 7] = std::numeric_limits<float>::infinity();
                    std::fill_n(got_out.mutable_data(), got_out.numel(), -5555.0f);
                    EXPECT_THROW(
                        kernel.multiply_q8_residual_corrected(
                            &bad_in, &got_out, DeviceRowRange::fullyActive(kM), N, kK, ws.get()),
                        std::invalid_argument);
                    for (size_t i = 0; i < got_out.numel(); ++i)
                        ASSERT_EQ(got_out.data()[i], -5555.0f);
                }
            }
        }
        omp_set_num_threads(saved_threads);
    }

    // =========================================================================
    // Instantiate for all 21 quantized formats
    // =========================================================================

    INSTANTIATE_TEST_SUITE_P(
        AllFormats,
        CPUQuantizedGemmParity,
        ::testing::Values(
            "Q8_0", "Q8_1", "Q4_0", "IQ4_NL", "Q4_1", "Q5_0", "Q5_1",
            "Q6_K", "Q5_K", "Q4_K", "Q3_K", "Q2_K",
            "IQ4_XS", "IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS",
            "IQ1_S", "IQ1_M", "MXFP4", "Q2_0"),
        [](const ::testing::TestParamInfo<std::string> &info)
        {
            // CTest shards the slow PatternedInputs cases without maintaining a
            // second format inventory. Every parameter belongs to one group.
            constexpr int groups = LLAMINAR_TEST_CPU_GEMM_PATTERN_GROUPS;
            static_assert(groups > 0);
            return "Group" + std::to_string(info.index % groups) + "_" + info.param;
        });

} // anonymous namespace
