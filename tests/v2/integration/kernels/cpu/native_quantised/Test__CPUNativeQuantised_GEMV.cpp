/**
 * @file Test__CPUNativeQuantised_GEMV.cpp
 * @brief Integration tests for CPU NativeQuantised GEMV/GEMM correctness.
 *
 * Tests all supported formats against a CPU FP32 reference (double-precision
 * accumulation). General projections retain their per-format numerical gates;
 * grouped MTP and ExpertOverlay additionally require serial-row byte identity.
 * Compact-format ordered reductions have an independent scalar decoder oracle
 * for one-block, multi-block and trailing-empty partitions on both x86 CPU ISAs.
 * Coded source metadata must reject incomplete headers before publication;
 * SIMD readers must also isolate live outputs from inactive columns in a sealed
 * partial chunk.
 * Opaque source words must reject reserved bits instead of masking them into
 * valid coefficients. Model-free publication admission has its own executable
 * (Test__CPUNativeQuantisedPublicationAdmission.cpp) so its death children do not
 * initialize this model-backed test owner's MPI environment.
 * Rejection is fatal, not rollback of earlier vector stores;
 * the outer stage may publish only a successfully completed operation.
 *
 * @note Run with Integration build: ctest -R V2_Integration_CPUNativeQuantised_GEMV
 */
#include "../../../../utils/NativeQuantisedTestPartialStorage.h"
#include <bit>
#include <gtest/gtest.h>
#include <mpi.h>
#include <omp.h>
#include <array>
#include <atomic>
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include "kernels/cpu/rotation/ActivationRotation.h"
#ifdef HAVE_ONEDNN
#include "kernels/cpu/gemm/FloatingPointGemmKernel.h"
#endif
#include "kernels/cpu/gemm/CPUNativeOrderedKTile.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAMX.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAVX512.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAVX2.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "loaders/ModelLoader.h"
#include "tensors/Tensors.h"
#include "utils/DebugEnv.h"
#include "utils/Logger.h"
#include "utils/OpenMPUtils.h"
#include "utils/PerfStatsCollector.h"
#include "fort.hpp"

#include "utils/QuantizedVerifierFormats.h"
#include "utils/NativeQuantisedEquivalenceInventory.h"
#include "utils/VerifierRowTestInventory.h"
#include "utils/CPUProjectionTestWorkspace.h"
#include "utils/NativeQuantisedPreparedByteFixture.h"
#include <iostream>

using namespace llaminar2;
using namespace llaminar2::cpu::native_quantised;
using namespace llaminar2::test;

namespace
{
    /** @brief Borrow fixture geometry into a producer-owned, unsealed byte generation.
     * @param fixture Original canonical source and complete seeded bytes.
     * @param extent Byte extent to publish, including deliberately malformed cases.
     * @return Owner suitable for exercising the actual publication seal.
     */
    CPUNativeQuantisedPackedWeights codedMetadataOwner(
        const NativeQuantisedPreparedByteFixture &fixture, std::size_t extent)
    {
        const auto layout = fixture.view();
        CPUNativeQuantisedPackedWeights packed;
        packed.N = layout.N; packed.K = layout.K; packed.N_padded = layout.N_padded;
        packed.blocks_per_row = layout.blocks_per_row; packed.payload_bytes = layout.source_payload_bytes;
        packed.codebook_id = layout.codebook_id; packed.is_superblock = layout.is_superblock;
        packed.is_asymmetric = layout.is_asymmetric; packed.encoding = layout.encoding;
        packed.numerical_policy = layout.numerical_policy; packed.data_stride = layout.data_stride;
        packed.interleaved_block_stride = layout.interleaved_block_stride;
        packed.native_interleaved.resize(extent);
        const auto owned = packed.native_interleaved.beginRewrite();
        std::copy_n(fixture.bytes.begin(), std::min(extent, fixture.bytes.size()), owned.begin());
        return packed;
    }

    /** @test Exact-width codes have no reserved bits to poison; the seal must
     * reject a truncated, absent or oversized coded header extent instead. */
    TEST(CPUNativeSourceMetadata, CodedHeadersRequireExactExtent)
    {
        for (const auto *source : {&native_quantised_formats::IQ2_S, &native_quantised_formats::IQ3_S,
                                   &native_quantised_formats::IQ4_XS})
            for (const int n : {64, 97})
                for (const int k : {32, 256, 288})
                {
                    SCOPED_TRACE(::testing::Message() << "codebook=" << int(source->codebook_id) << " N=" << n << " K=" << k);
                    NativeQuantisedPreparedByteFixture fixture(*source, n, k);
                    fixture.seedPayloadAndMetadata();
                    const auto layout = fixture.view();
                    ASSERT_TRUE(layout.superblockCoded());
                    const auto size = fixture.bytes.size();
                    const auto header = layout.geometry().headerOffset(layout.N_padded / 64 - 1, layout.blocks_per_row - 1);
                    ASSERT_LT(header, size);
                    for (const auto invalid : {header, size - 1, size + 1})
                    {
                        auto malformed = codedMetadataOwner(fixture, invalid);
                        EXPECT_THROW(malformed.sealPublication(), std::invalid_argument);
                        EXPECT_FALSE(malformed.publicationSealed());
                    }
                    auto valid = codedMetadataOwner(fixture, size);
                    EXPECT_NO_THROW(valid.sealPublication());
                    EXPECT_TRUE(valid.publicationSealed());
                }
    }

    /** @test Nonzero, in-domain padding codes and headers must not affect any live
     * column or output guard. Exercise both x86 reader widths when compiled. */
    TEST(CPUNativeSourceMetadata, CodedPaddingCannotInfluenceLiveColumns)
    {
        for (const auto *source : {&native_quantised_formats::IQ2_S, &native_quantised_formats::IQ3_S,
                                   &native_quantised_formats::IQ4_XS})
            for (const int n : {33, 61, 97})
            {
                SCOPED_TRACE(::testing::Message() << "codebook=" << int(source->codebook_id) << " N=" << n);
                // One full K superblock followed by a ragged one.
                constexpr int k = 288, blocks = k / 32;
                NativeQuantisedPreparedByteFixture fixture(*source, n, k);
                fixture.seedPayloadAndMetadata();
                auto clean = codedMetadataOwner(fixture, fixture.bytes.size());
                clean.sealPublication();
                const auto layout = clean.readView();
                ASSERT_TRUE(layout.superblockCoded());
                const auto book = superblockMetadataCodebook(layout.encoding, layout.codebook_id);
                const auto code_offset = preparedCodedPlaneOffset(layout.encoding, layout.data_stride);
                const auto last = layout.N_padded / 64 - 1;
                for (int b = 0; b < blocks; ++b)
                    for (int col = n % 64; col < 64; ++col)
                    {
                        coded_metadata::storeCode(fixture.bytes.data() + layout.geometry().blockOffset(last, b) + code_offset,
                            book, col, 0xff);
                        coded_metadata::storeSuperblockWord(fixture.bytes.data() + layout.geometry().headerOffset(last, b),
                            book, col, 0x38003c00u); // Both half words finite.
                    }
                auto dirty = codedMetadataOwner(fixture, fixture.bytes.size());
                dirty.sealPublication();
                Q8_1Block activation[blocks]{};
                for (auto &a : activation)
                {
                    a.d = 0x3c00;
                    std::fill(std::begin(a.qs), std::end(a.qs), std::int8_t{1});
                    a.sum_qs = 32;
                }
                const auto project = [&](ISAPath isa) {
                    std::array<float, 2 * 64> clean_out, dirty_out;
                    clean_out.fill(123.0f);
                    dirty_out.fill(123.0f);
                    std::array<float, 2 * 64 * blocks> partial{};
                    gemv_native_quantised_preq(clean, activation, clean_out.data(), partial, isa);
                    gemv_native_quantised_preq(dirty, activation, dirty_out.data(), partial, isa);
                    EXPECT_EQ(std::memcmp(clean_out.data(), dirty_out.data(), sizeof(clean_out)), 0);
                    for (std::size_t col = n; col < clean_out.size(); ++col)
                    {
                        EXPECT_EQ(clean_out[col], 123.0f);
                        EXPECT_EQ(dirty_out[col], 123.0f);
                    }
                };
#if defined(__aarch64__) && defined(__ARM_NEON)
                project(ISAPath::AUTO);
#else
                project(ISAPath::AVX2);
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
                project(ISAPath::AVX512);
#endif
#endif
            }
    }

#if !defined(__aarch64__)
    // x86 dots broadcast four original signed activation bytes without requantization.
    /** Prove integer activation packing independently of serial/grouped kernel agreement. */
    TEST(CPUActivationWordPacking, AllSignedBytesAndOffsetsMatchScalar)
    {
        Q8_1Block block{};
        block.d = 0x3456;
        block.sum_qs = -321;
        for (int offset = 0; offset <= 28; ++offset)
        for (int lane = 0; lane < 4; ++lane)
        for (int value = -128; value <= 127; ++value)
        {
            // Distinct neighboring lanes catch word-wide carries, lane swaps,
            // alignment assumptions and accidental changes to scale metadata.
            for (int i = 0; i < 32; ++i)
                block.qs[i] = static_cast<int8_t>((i * 73 + 19) % 256 - 128);
            block.qs[offset + lane] = static_cast<int8_t>(value);
            const auto before = block;
            const int32_t word = nativeActivationWord(block, offset);
            ASSERT_EQ(std::memcmp(&word, block.qs + offset, sizeof(word)), 0)
                << "offset=" << offset << " lane=" << lane << " value=" << value;
            ASSERT_EQ(std::memcmp(&block, &before, sizeof(block)), 0);
        }
    }
#endif

    std::filesystem::path qwen36DenseModelPath()
    {
        if (const char *env = std::getenv("LLAMINAR_QWEN36_DENSE_MODEL"))
            return std::filesystem::path(env);
        return std::filesystem::path("/opt/llaminar-models/Qwen3.6-27B-Q4_K_S.gguf");
    }

    // =========================================================================
    // MPI global environment: init once, finalize on exit, abort on crash
    // =========================================================================
    void mpi_abort_signal_handler(int sig)
    {
        const char *msg = "\n[FATAL] Signal caught in integration test — calling MPI_Abort\n";
        [[maybe_unused]] auto _ = write(STDERR_FILENO, msg, strlen(msg));
        MPI_Abort(MPI_COMM_WORLD, sig);
        _exit(128 + sig);
    }

    class MPIEnvironment : public ::testing::Environment
    {
    public:
        void SetUp() override
        {
            int initialized = 0;
            MPI_Initialized(&initialized);
            if (!initialized)
                MPI_Init(nullptr, nullptr);
            std::signal(SIGSEGV, mpi_abort_signal_handler);
            std::signal(SIGABRT, mpi_abort_signal_handler);
            std::signal(SIGFPE, mpi_abort_signal_handler);
        }
        void TearDown() override
        {
            int finalized = 0;
            MPI_Finalized(&finalized);
            if (!finalized)
                MPI_Finalize();
        }
    };

    static auto *g_mpi_env [[maybe_unused]] =
        ::testing::AddGlobalTestEnvironment(new MPIEnvironment);

    /**
     * @brief Temporarily override one environment variable and reload CPU VNNI knobs.
     *
     * The NativeQuantised tile selector reads `LLAMINAR_CPU_VNNI_*` through DebugEnv,
     * so tests that force a dispatch lane must update both the process
     * environment and the cached debug-env snapshot.  Restoring in the destructor
     * keeps later all-format sweeps on the production auto-selected policy.
     */
    class ScopedCPUVNNIEnv
    {
    public:
        ScopedCPUVNNIEnv(const char *name, const char *value)
            : name_(name),
              had_old_(std::getenv(name) != nullptr),
              old_value_(had_old_ ? std::getenv(name) : "")
        {
            setenv(name_.c_str(), value, 1);
            mutableDebugEnv().cpu_vnni.reload();
        }

        ~ScopedCPUVNNIEnv()
        {
            if (had_old_)
                setenv(name_.c_str(), old_value_.c_str(), 1);
            else
                unsetenv(name_.c_str());
            mutableDebugEnv().cpu_vnni.reload();
        }

        ScopedCPUVNNIEnv(const ScopedCPUVNNIEnv &) = delete;
        ScopedCPUVNNIEnv &operator=(const ScopedCPUVNNIEnv &) = delete;

    private:
        std::string name_;
        bool had_old_;
        std::string old_value_;
    };

    /**
     * @brief Temporarily bind OpenMP execution to an exact positive thread count.
     *
     * The M-totality sweep executes thousands of independent production M=1
     * oracle rows. One physical worker keeps that diagnostic oracle cheap while
     * still exercising the same NativeQuantised entry points and arithmetic. Other
     * integration tests in this file retain the machine's full thread topology
     * to certify work-sharing and scaling behavior.
     */
    class ScopedOMPThreadCount final
    {
    public:
        /** Set a fixed OpenMP team size until this scope exits. */
        explicit ScopedOMPThreadCount(int threads)
            : previous_threads_(omp_get_max_threads()),
              previous_dynamic_(omp_get_dynamic())
        {
            if (threads <= 0)
                throw std::invalid_argument(
                    "ScopedOMPThreadCount requires a positive thread count");
            omp_set_dynamic(0);
            omp_set_num_threads(threads);
        }

        /** Restore the calling test process's OpenMP policy. */
        ~ScopedOMPThreadCount()
        {
            omp_set_num_threads(previous_threads_);
            omp_set_dynamic(previous_dynamic_);
        }

        ScopedOMPThreadCount(const ScopedOMPThreadCount &) = delete;
        ScopedOMPThreadCount &operator=(const ScopedOMPThreadCount &) = delete;

    private:
        int previous_threads_ = 1;
        int previous_dynamic_ = 0;
    };

    /**
     * @brief Physical CPU prefill route observed for one production launch.
     *
     * Correct values alone cannot prove that a regression exercised the
     * economical grouped kernel under review. This record mirrors the route
     * dimensions emitted by `gemm_native_quantised_preq()` so tests can assert the
     * exact candidate, K partition, ISA regime, and thread topology that ran.
     */
    struct ObservedCPUPrefillRoute
    {
        bool found = false;          ///< Whether a matching launch was emitted.
        std::string route;           ///< Physical grouped implementation name.
        int k_tiles = 0;             ///< Number of serial-equivalent K tiles.
        int k_tile_blocks = 0;       ///< Quantized K blocks in each tile.
        int n_block_chunks = 0;      ///< Consecutive 64-column chunks per task.
        uint64_t count = 0;          ///< Number of matching physical launches.
    };

    /**
     * @brief Find the production prefill route for one exact tensor geometry.
     *
     * @param M Runtime input-row count.
     * @param N Logical output-column count.
     * @param K Logical reduction dimension.
     * @param codebook Normalized NativeQuantised execution codebook.
     * @return Aggregated route evidence for the matching physical launch.
     */
    ObservedCPUPrefillRoute findObservedCPUPrefillRoute(
        int M,
        int N,
        int K,
        uint8_t codebook)
    {
        ObservedCPUPrefillRoute result;
        for (const auto &record : PerfStatsCollector::snapshot(
                 {"kernel.cpu_native_quantised_prefill_gemm_launch"}))
        {
            if (record.domain != "kernel" ||
                record.name != "cpu_native_quantised_prefill_gemm_launch" ||
                record.kind != PerfStatRecord::Kind::Counter)
            {
                continue;
            }
            const auto tag = [&](const char *name) -> std::string
            {
                const auto iterator = record.tags.find(name);
                return iterator == record.tags.end()
                           ? std::string{}
                           : iterator->second;
            };
            if (tag("m") != std::to_string(M) ||
                tag("n") != std::to_string(N) ||
                tag("k") != std::to_string(K) ||
                tag("codebook") != std::to_string(codebook))
            {
                continue;
            }
            result.found = true;
            result.route = tag("route");
            result.k_tiles = std::stoi(tag("k_tiles"));
            result.k_tile_blocks = std::stoi(tag("k_tile_blocks"));
            result.n_block_chunks = std::stoi(tag("n_block_chunks"));
            result.count += record.count;
        }
        return result;
    }

    // =========================================================================
    // FP32 CPU reference GEMV (double-precision accumulation)
    // =========================================================================

    /**
     * @brief Ground-truth GEMV: C[N] = dequant(B)[N×K] @ A[K]
     *
     * Dequantizes weights to FP32 using IINT8Unpackable, then computes
     * dot product with double precision to minimize reference error.
     */
    void cpuFP32GemvReference(const TensorBase *weights, const float *A,
                              float *C, int N, int K)
    {
        const IINT8Unpackable *unpackable = dynamic_cast<const IINT8Unpackable *>(weights);
        ASSERT_NE(unpackable, nullptr);

        const int K_blocks = (K + 31) / 32;

        // Dequantize and compute row-by-row
        for (int n = 0; n < N; ++n)
        {
            double acc = 0.0;
            for (int kb = 0; kb < K_blocks; ++kb)
            {
                int8_t vals[32];
                unpackable->unpack_block_to_int8(n, kb, vals);
                float scale = unpackable->get_block_scale(n, kb);
                float min_val = unpackable->get_block_min(n, kb);

                for (int i = 0; i < 32; ++i)
                {
                    int k_idx = kb * 32 + i;
                    if (k_idx >= K)
                        break;
                    // Dequantize: fp_val = scale * int_val + min
                    double fp_weight = static_cast<double>(scale) * static_cast<double>(vals[i]) + static_cast<double>(min_val);
                    acc += fp_weight * static_cast<double>(A[k_idx]);
                }
            }
            C[n] = static_cast<float>(acc);
        }
    }

    /**
     * @brief FP32 GEMM reference (calls GEMV per row)
     */
    void cpuFP32GemmReference(const TensorBase *weights, const float *A,
                              float *C, int M, int N, int K)
    {
        for (int m = 0; m < M; ++m)
        {
            cpuFP32GemvReference(weights, A + m * K, C + m * N, N, K);
        }
    }

    // =========================================================================
    // Metrics
    // =========================================================================

    float cosineSimilarity(const float *a, const float *b, size_t n)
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

    float maxAbsError(const float *a, const float *b, size_t n)
    {
        float max_err = 0.0f;
        for (size_t i = 0; i < n; ++i)
        {
            float err = std::fabs(a[i] - b[i]);
            if (err > max_err)
                max_err = err;
        }
        return max_err;
    }

    /**
     * @brief Assert byte-for-byte equality with a serial M=1 decode witness.
     *
     * Grouped verifier rows can be published into live MTP state, so the CPU
     * grouped path must reproduce the serial decode float stream exactly.  A
     * tolerance-based check is useful for model-level drift, but it can hide a
     * one-ulp reduction-order bug that later changes sampler decisions.
     */
    void expectBitwiseEqualFloatRows(
        const std::string &label,
        const float *actual,
        const float *expected,
        size_t count,
        size_t row_width)
    {
        ASSERT_NE(actual, nullptr) << label;
        ASSERT_NE(expected, nullptr) << label;
        ASSERT_GT(count, 0u) << label;
        if (std::memcmp(actual, expected, count * sizeof(float)) == 0)
            return;

        size_t first_mismatch = 0;
        std::uint32_t actual_bits = 0;
        std::uint32_t expected_bits = 0;
        for (; first_mismatch < count; ++first_mismatch)
        {
            std::memcpy(&actual_bits, actual + first_mismatch, sizeof(actual_bits));
            std::memcpy(&expected_bits, expected + first_mismatch, sizeof(expected_bits));
            if (actual_bits != expected_bits)
                break;
        }

        const size_t safe_row_width = row_width == 0 ? count : row_width;
        ADD_FAILURE()
            << label
            << " first_mismatch=" << first_mismatch
            << " row=" << (first_mismatch / safe_row_width)
            << " col=" << (first_mismatch % safe_row_width)
            << " actual=" << (first_mismatch < count ? actual[first_mismatch] : 0.0f)
            << " expected=" << (first_mismatch < count ? expected[first_mismatch] : 0.0f)
            << " actual_bits=0x" << std::hex << actual_bits
            << " expected_bits=0x" << expected_bits << std::dec
            << " max_abs=" << maxAbsError(actual, expected, count)
            << " cosine=" << cosineSimilarity(actual, expected, count);
    }

    /**
     * @brief Helper: call multiply_tensor via temporary FP32Tensors wrapping raw float*.
     */
    bool multiplyViaTensor(ITensorGemm &kernel, const float *A_data, float *C_data,
                           int M, int N, int K)
    {
        FP32Tensor A_tensor(std::vector<size_t>{(size_t)M, (size_t)K});
        std::memcpy(A_tensor.mutable_data(), A_data, (size_t)M * K * sizeof(float));
        FP32Tensor C_tensor(std::vector<size_t>{(size_t)M, (size_t)N});
        CPUProjectionTestWorkspace workspace(M, K, cpuProjectionTestRequirements(M, {&kernel}));
        bool ok = kernel.multiply_tensor(&A_tensor, &C_tensor, M, N, K,
            true, 1.f, 0.f, nullptr, nullptr, -1, workspace.get());
        if (ok)
            std::memcpy(C_data, C_tensor.data(), (size_t)M * N * sizeof(float));
        return ok;
    }

    // =========================================================================
    // Shape definitions (Qwen2.5 models)
    // =========================================================================

    struct GEMVShape
    {
        std::string name;
        std::string category;
        int N;
        int K;
    };

    // Shapes used during inference: Attention projs, FFN, LM Head
    static const std::vector<GEMVShape> GEMV_SHAPES = {
        // Qwen2.5-0.5B (hidden=896, intermediate=4864, heads=14, kv=2, hd=64)
        {"0.5B_Q_proj", "Attention", 896, 896},
        {"0.5B_K_proj", "Attention", 128, 896},
        {"0.5B_V_proj", "Attention", 128, 896},
        {"0.5B_Wo_proj", "Attention", 896, 896},
        {"0.5B_FFN_Gate", "FFN", 4864, 896},
        {"0.5B_FFN_Up", "FFN", 4864, 896},
        {"0.5B_FFN_Down", "FFN", 896, 4864},
        {"0.5B_LM_Head", "LM_Head", 151936, 896},

        // Qwen2.5-1.5B (hidden=1536, intermediate=8960, heads=12, kv=2, hd=128)
        {"1.5B_Q_proj", "Attention", 1536, 1536},
        {"1.5B_K_proj", "Attention", 256, 1536},
        {"1.5B_V_proj", "Attention", 256, 1536},
        {"1.5B_Wo_proj", "Attention", 1536, 1536},
        {"1.5B_FFN_Gate", "FFN", 8960, 1536},
        {"1.5B_FFN_Up", "FFN", 8960, 1536},
        {"1.5B_FFN_Down", "FFN", 1536, 8960},

        // Qwen2.5-3B (hidden=2048, intermediate=11008, heads=16, kv=2, hd=128)
        {"3B_Q_proj", "Attention", 2048, 2048},
        {"3B_K_proj", "Attention", 256, 2048},
        {"3B_V_proj", "Attention", 256, 2048},
        {"3B_Wo_proj", "Attention", 2048, 2048},
        {"3B_FFN_Gate", "FFN", 11008, 2048},
        {"3B_FFN_Up", "FFN", 11008, 2048},
        {"3B_FFN_Down", "FFN", 2048, 11008},
        {"3B_LM_Head", "LM_Head", 151936, 2048},
    };

    // =========================================================================
    // Format definitions
    // =========================================================================

    struct FormatSpec
    {
        std::string name;
        float cosine_threshold; // minimum acceptable cosine similarity
    };

    // Phase 1 formats: Q4_0 and IQ4_NL (directly supported in decode)
    static const std::vector<FormatSpec> PHASE1_FORMATS = {
        {"Q4_0", 0.990f},
        {"IQ4_NL", 0.985f},
    };

    // =========================================================================
    // Test fixture
    // =========================================================================

#if defined(__aarch64__)
    constexpr int kCompactLanes = 4; ///< One NEON quad per compact multi-scale step.
#else
    constexpr int kCompactLanes = 8; ///< AVX2 compact multi-scale width.
#endif

    class CPUNativeQuantisedGemvTest : public ::testing::Test
    {
    protected:
    };

    // =========================================================================
    // Correctness test: Q4_0 small matrix
    // =========================================================================

#if defined(__aarch64__)
    /** Exhaust the signed-byte dot domain for each compiled NEON instruction family. */
    template <class Ops>
    void verifyNEONCompactDot()
    {
        for (int weight = -127; weight <= 127; ++weight)
        {
            const auto w = std::bit_cast<typename Ops::I>(vdupq_n_s8(static_cast<int8_t>(weight)));
            for (int activation = -128; activation <= 127; ++activation)
            {
                const auto a = std::bit_cast<typename Ops::I>(vdupq_n_s8(static_cast<int8_t>(activation)));
                const auto result = Ops::dot(typename Ops::I{} + 37, w, a);
                for (int lane = 0; lane < 4; ++lane)
                    ASSERT_EQ(result[lane], 37 + 4 * weight * activation)
                        << "weight=" << weight << " activation=" << activation << " lane=" << lane;
            }
        }
    }

    TEST_F(CPUNativeQuantisedGemvTest, CompactMultiScaleNEONDotExhaustiveSignedByteDomain)
    {
        verifyNEONCompactDot<multi_scale::NEONMultiScaleOps<multi_scale::NEONByteDot::ASIMD>>();
#if defined(__ARM_FEATURE_DOTPROD)
        verifyNEONCompactDot<multi_scale::NEONMultiScaleOps<multi_scale::NEONByteDot::DotProd>>();
#endif
    }
#else
    TEST_F(CPUNativeQuantisedGemvTest, CompactMultiScaleAVX2DotExhaustiveSignedByteDomain)
    {
        using Ops = multi_scale::SIMD<8>;
        // Exhaust the proven maddubs domain, including activation -128 and
        // same-sign maximal pairs that expose INT16 saturation or sign bugs.
        for (int weight = -127; weight <= 127; ++weight)
        {
            const auto w = std::bit_cast<Ops::I>(_mm256_set1_epi8(static_cast<char>(weight)));
            for (int activation = -128; activation <= 127; ++activation)
            {
                const auto a = std::bit_cast<Ops::I>(_mm256_set1_epi8(static_cast<char>(activation)));
                const auto result = Ops::dot(Ops::I{} + 37, w, a);
                for (int lane = 0; lane < 8; ++lane)
                    ASSERT_EQ(result[lane], 37 + 4 * weight * activation)
                        << "weight=" << weight << " activation=" << activation << " lane=" << lane;
            }
        }
    }
#endif

    /** Compare every immutable lookup entry against direct scalar byte loads. */
    template <int Lanes, std::size_t Entries, class Ops = multi_scale::SIMD<Lanes>>
    void verifyCompactGridPairs(const std::uint64_t (&table)[Entries])
    {
        for (std::size_t entry = 0; entry < Entries; ++entry)
        {
            typename Ops::I indices{}, low{}, high{};
            for (int lane = 0; lane < Lanes; ++lane)
                indices[lane] = static_cast<int>((entry + lane * 137) % Entries);
            Ops::gridPair(table, indices, low, high);
            for (int lane = 0; lane < Lanes; ++lane)
            {
                const auto expected = table[indices[lane]];
                ASSERT_EQ(static_cast<std::uint32_t>(low[lane]),
                          static_cast<std::uint32_t>(expected));
                ASSERT_EQ(static_cast<std::uint32_t>(high[lane]),
                          static_cast<std::uint32_t>(expected >> 32));
            }
        }
    }

    /** Both physical widths retain every immutable IQ1/IQ2 lookup byte. */
    TEST_F(CPUNativeQuantisedGemvTest, CompactGridPairsMatchEveryScalarEntry)
    {
#if defined(__aarch64__)
        using ASIMD = multi_scale::NEONMultiScaleOps<multi_scale::NEONByteDot::ASIMD>;
        verifyCompactGridPairs<4, std::size(iq2s_grid), ASIMD>(iq2s_grid);
        verifyCompactGridPairs<4, std::size(iq2xs_grid), ASIMD>(iq2xs_grid);
        verifyCompactGridPairs<4, std::size(iq1s_grid), ASIMD>(iq1s_grid);
#else
        verifyCompactGridPairs<8>(iq2s_grid);
        verifyCompactGridPairs<8>(iq2xs_grid);
        verifyCompactGridPairs<8>(iq1s_grid);
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
        verifyCompactGridPairs<16>(iq2s_grid);
        verifyCompactGridPairs<16>(iq2xs_grid);
        verifyCompactGridPairs<16>(iq1s_grid);
#endif
    }

    /** Exhaust the eight sign bits and byte offsets independently of table decoding. */
    template <int Lanes, int Byte, class Ops = multi_scale::SIMD<Lanes>>
    void verifyCompactGridSigns()
    {
        for (int pattern = 0; pattern < 256; ++pattern)
        {
            typename Ops::I metadata{}, weights{};
            std::array<std::int8_t, Lanes * 4> expected0{}, expected1{};
            for (int lane = 0; lane < Lanes; ++lane)
            {
                const unsigned signs = (pattern + 17 * lane) & 255;
                metadata[lane] = static_cast<int>(signs << (Byte * 8));
                std::array<std::int8_t, 4> values{};
                for (int byte = 0; byte < 4; ++byte)
                {
                    values[byte] = static_cast<std::int8_t>((pattern + lane * 31 + byte * 13) % 255 - 127);
                    expected0[lane * 4 + byte] = static_cast<std::int8_t>(
                        (signs & (1u << byte)) ? -values[byte] : values[byte]);
                    expected1[lane * 4 + byte] = static_cast<std::int8_t>(
                        (signs & (1u << (byte + 4))) ? -values[byte] : values[byte]);
                }
                std::memcpy(&weights[lane], values.data(), 4);
            }
            const auto repeated = Ops::template repeatByte<Byte>(metadata);
            const auto low = Ops::template signGrid<0>(weights, repeated);
            const auto high = Ops::template signGrid<1>(weights, repeated);
            ASSERT_EQ(std::memcmp(&low, expected0.data(), sizeof(low)), 0);
            ASSERT_EQ(std::memcmp(&high, expected1.data(), sizeof(high)), 0);
        }
    }

    /** Sign application is an integer-only permutation for AVX2 and AVX512. */
    TEST_F(CPUNativeQuantisedGemvTest, CompactGridSignsMatchEveryByteMask)
    {
#if defined(__aarch64__)
        using ASIMD = multi_scale::NEONMultiScaleOps<multi_scale::NEONByteDot::ASIMD>;
        verifyCompactGridSigns<4, 0, ASIMD>();
        verifyCompactGridSigns<4, 1, ASIMD>();
        verifyCompactGridSigns<4, 2, ASIMD>();
        verifyCompactGridSigns<4, 3, ASIMD>();
#else
        verifyCompactGridSigns<8, 0>();
        verifyCompactGridSigns<8, 1>();
        verifyCompactGridSigns<8, 2>();
        verifyCompactGridSigns<8, 3>();
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
        verifyCompactGridSigns<16, 0>();
        verifyCompactGridSigns<16, 1>();
        verifyCompactGridSigns<16, 2>();
        verifyCompactGridSigns<16, 3>();
#endif
    }

    TEST_F(CPUNativeQuantisedGemvTest, Q4_0_SmallMatrix)
    {
        const int N = 128;
        const int K = 128;

        // Create random Q4_0 weights
        auto weights = TestTensorFactory::createQ4_0Random({(size_t)N, (size_t)K});
        ASSERT_NE(weights, nullptr);

        // Create kernel
        CPUNativeQuantisedGemmKernel kernel(weights.get());
        ASSERT_TRUE(kernel.isValid());

        // Random activations
        std::vector<float> A(K);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto &v : A)
            v = dist(rng);

        // Compute via NativeQuantised
        std::vector<float> C_native(N, 0.0f);
        ASSERT_TRUE(multiplyViaTensor(kernel, A.data(), C_native.data(), 1, N, K));

        // Compute FP32 reference
        std::vector<float> C_ref(N, 0.0f);
        cpuFP32GemvReference(weights.get(), A.data(), C_ref.data(), N, K);

        // Compare
        float cos_sim = cosineSimilarity(C_native.data(), C_ref.data(), N);
        float max_err = maxAbsError(C_native.data(), C_ref.data(), N);

        EXPECT_GE(cos_sim, 0.990f)
            << "Q4_0 SmallMatrix: cosine=" << cos_sim << " max_err=" << max_err;
    }

    TEST_F(CPUNativeQuantisedGemvTest, IQ4_NL_SmallMatrix)
    {
        const int N = 128;
        const int K = 128;

        auto weights = TestTensorFactory::createIQ4_NLRandom({(size_t)N, (size_t)K});
        ASSERT_NE(weights, nullptr);

        CPUNativeQuantisedGemmKernel kernel(weights.get());
        ASSERT_TRUE(kernel.isValid());

        std::vector<float> A(K);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto &v : A)
            v = dist(rng);

        std::vector<float> C_native(N, 0.0f);
        ASSERT_TRUE(multiplyViaTensor(kernel, A.data(), C_native.data(), 1, N, K));

        std::vector<float> C_ref(N, 0.0f);
        cpuFP32GemvReference(weights.get(), A.data(), C_ref.data(), N, K);

        float cos_sim = cosineSimilarity(C_native.data(), C_ref.data(), N);
        float max_err = maxAbsError(C_native.data(), C_ref.data(), N);

        EXPECT_GE(cos_sim, 0.985f)
            << "IQ4_NL SmallMatrix: cosine=" << cos_sim << " max_err=" << max_err;
    }

    // =========================================================================
    // Correctness test: M>1 GEMM
    // =========================================================================

    TEST_F(CPUNativeQuantisedGemvTest, Q4_0_GEMM_M4)
    {
        const int M = 4;
        const int N = 256;
        const int K = 256;

        auto weights = TestTensorFactory::createQ4_0Random({(size_t)N, (size_t)K});
        ASSERT_NE(weights, nullptr);

        CPUNativeQuantisedGemmKernel kernel(weights.get());
        ASSERT_TRUE(kernel.isValid());

        std::vector<float> A(M * K);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto &v : A)
            v = dist(rng);

        std::vector<float> C_native(M * N, 0.0f);
        ASSERT_TRUE(multiplyViaTensor(kernel, A.data(), C_native.data(), M, N, K));

        std::vector<float> C_ref(M * N, 0.0f);
        cpuFP32GemmReference(weights.get(), A.data(), C_ref.data(), M, N, K);

        for (int m = 0; m < M; ++m)
        {
            float cos_sim = cosineSimilarity(
                C_native.data() + m * N, C_ref.data() + m * N, N);
            EXPECT_GE(cos_sim, 0.990f) << "Q4_0 GEMM row " << m << ": cosine=" << cos_sim;
        }
    }

    // =========================================================================
    // Full shape sweep (all Qwen shapes × all formats)
    // =========================================================================

    TEST_F(CPUNativeQuantisedGemvTest, AccuracySweep_Q4_0_AllShapes)
    {
        const FormatSpec &fmt = PHASE1_FORMATS[0]; // Q4_0
        ASSERT_EQ(fmt.name, "Q4_0");

        fort::utf8_table table;
        table.set_border_style(FT_DOUBLE2_STYLE);
        table << fort::header << "Shape" << "Category" << "N" << "K"
              << "Cosine" << "Max Err" << "Status" << fort::endr;

        table.column(0).set_cell_text_align(fort::text_align::left);
        table.column(4).set_cell_text_align(fort::text_align::right);
        table.column(5).set_cell_text_align(fort::text_align::right);
        table.column(6).set_cell_text_align(fort::text_align::center);

        int pass_count = 0;
        int total = 0;

        for (const auto &shape : GEMV_SHAPES)
        {
            // Skip very large shapes during integration testing
            if (shape.N > 32000)
            {
                continue;
            }

            auto weights = TestTensorFactory::createQ4_0Random(
                {(size_t)shape.N, (size_t)shape.K});
            if (!weights)
            {
                table << shape.name << shape.category << shape.N << shape.K
                      << "-" << "-" << "SKIP" << fort::endr;
                continue;
            }

            CPUNativeQuantisedGemmKernel kernel(weights.get());
            if (!kernel.isValid())
            {
                table << shape.name << shape.category << shape.N << shape.K
                      << "-" << "-" << "PACK FAIL" << fort::endr;
                continue;
            }

            std::vector<float> A(shape.K);
            std::mt19937 rng(42);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (auto &v : A)
                v = dist(rng);

            std::vector<float> C_native(shape.N, 0.0f);
            multiplyViaTensor(kernel, A.data(), C_native.data(), 1, shape.N, shape.K);

            std::vector<float> C_ref(shape.N, 0.0f);
            cpuFP32GemvReference(weights.get(), A.data(), C_ref.data(), shape.N, shape.K);

            float cos_sim = cosineSimilarity(C_native.data(), C_ref.data(), shape.N);
            float max_err = maxAbsError(C_native.data(), C_ref.data(), shape.N);

            bool pass = cos_sim >= fmt.cosine_threshold;
            if (pass)
                pass_count++;
            total++;

            char cos_buf[32], err_buf[32];
            std::snprintf(cos_buf, sizeof(cos_buf), "%.6f", cos_sim);
            std::snprintf(err_buf, sizeof(err_buf), "%.6f", max_err);

            table << shape.name << shape.category << shape.N << shape.K
                  << cos_buf << err_buf << (pass ? "\xe2\x9c\x93" : "\xe2\x9c\x97")
                  << fort::endr;

            EXPECT_GE(cos_sim, fmt.cosine_threshold)
                << "Shape " << shape.name << ": cosine=" << cos_sim;
        }

        table << fort::separator;
        table << "TOTAL" << "" << "" << ""
              << "" << "" << std::to_string(pass_count) + "/" + std::to_string(total)
              << fort::endr;

        std::cout << "\n=== CPU NativeQuantised " << fmt.name << " GEMV Accuracy Sweep ===\n";
        std::cout << table.to_string() << std::endl;
    }

    TEST_F(CPUNativeQuantisedGemvTest, AccuracySweep_IQ4_NL_AllShapes)
    {
        const FormatSpec &fmt = PHASE1_FORMATS[1]; // IQ4_NL
        ASSERT_EQ(fmt.name, "IQ4_NL");

        fort::utf8_table table;
        table.set_border_style(FT_DOUBLE2_STYLE);
        table << fort::header << "Shape" << "Category" << "N" << "K"
              << "Cosine" << "Max Err" << "Status" << fort::endr;

        table.column(0).set_cell_text_align(fort::text_align::left);
        table.column(4).set_cell_text_align(fort::text_align::right);
        table.column(5).set_cell_text_align(fort::text_align::right);
        table.column(6).set_cell_text_align(fort::text_align::center);

        int pass_count = 0;
        int total = 0;

        for (const auto &shape : GEMV_SHAPES)
        {
            if (shape.N > 32000)
                continue;

            auto weights = TestTensorFactory::createIQ4_NLRandom(
                {(size_t)shape.N, (size_t)shape.K});
            if (!weights)
            {
                table << shape.name << shape.category << shape.N << shape.K
                      << "-" << "-" << "SKIP" << fort::endr;
                continue;
            }

            CPUNativeQuantisedGemmKernel kernel(weights.get());
            if (!kernel.isValid())
            {
                table << shape.name << shape.category << shape.N << shape.K
                      << "-" << "-" << "PACK FAIL" << fort::endr;
                continue;
            }

            std::vector<float> A(shape.K);
            std::mt19937 rng(42);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (auto &v : A)
                v = dist(rng);

            std::vector<float> C_native(shape.N, 0.0f);
            multiplyViaTensor(kernel, A.data(), C_native.data(), 1, shape.N, shape.K);

            std::vector<float> C_ref(shape.N, 0.0f);
            cpuFP32GemvReference(weights.get(), A.data(), C_ref.data(), shape.N, shape.K);

            float cos_sim = cosineSimilarity(C_native.data(), C_ref.data(), shape.N);
            float max_err = maxAbsError(C_native.data(), C_ref.data(), shape.N);

            bool pass = cos_sim >= fmt.cosine_threshold;
            if (pass)
                pass_count++;
            total++;

            char cos_buf[32], err_buf[32];
            std::snprintf(cos_buf, sizeof(cos_buf), "%.6f", cos_sim);
            std::snprintf(err_buf, sizeof(err_buf), "%.6f", max_err);

            table << shape.name << shape.category << shape.N << shape.K
                  << cos_buf << err_buf << (pass ? "\xe2\x9c\x93" : "\xe2\x9c\x97")
                  << fort::endr;

            EXPECT_GE(cos_sim, fmt.cosine_threshold)
                << "Shape " << shape.name << ": cosine=" << cos_sim;
        }

        table << fort::separator;
        table << "TOTAL" << "" << "" << ""
              << "" << "" << std::to_string(pass_count) + "/" + std::to_string(total)
              << fort::endr;

        std::cout << "\n=== CPU NativeQuantised " << fmt.name << " GEMV Accuracy Sweep ===\n";
        std::cout << table.to_string() << std::endl;
    }

    // =========================================================================
    // Comparison vs existing CPUNativeQuantisedGemmKernel (INT8 requantize path)
    // =========================================================================

    TEST_F(CPUNativeQuantisedGemvTest, CompareVsQuantisedGemmKernel_Q4_0)
    {
        // Compare NativeQuantised vs existing CPUNativeQuantisedGemmKernel on a medium shape
        const int N = 896;
        const int K = 896;

        auto weights = TestTensorFactory::createQ4_0Random({(size_t)N, (size_t)K});
        ASSERT_NE(weights, nullptr);

        // NativeQuantised kernel
        CPUNativeQuantisedGemmKernel native_kernel(weights.get());
        ASSERT_TRUE(native_kernel.isValid());

        // Existing CPUNativeQuantisedGemmKernel (INT8 requantize path)
        auto existing_kernel = std::make_unique<llaminar2::cpu::native_quantised::CPUNativeQuantisedGemmKernel>(weights.get());

        // Random activations
        std::vector<float> A(K);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto &v : A)
            v = dist(rng);

        // FP32 reference
        std::vector<float> C_ref(N, 0.0f);
        cpuFP32GemvReference(weights.get(), A.data(), C_ref.data(), N, K);

        // NativeQuantised result
        std::vector<float> C_native(N, 0.0f);
        multiplyViaTensor(native_kernel, A.data(), C_native.data(), 1, N, K);

        // Existing Q8_1 result
        std::vector<float> C_existing(N, 0.0f);
        multiplyViaTensor(*existing_kernel, A.data(), C_existing.data(), 1, N, K);

        float cos_native = cosineSimilarity(C_native.data(), C_ref.data(), N);
        float cos_existing = cosineSimilarity(C_existing.data(), C_ref.data(), N);
        float mae_native = maxAbsError(C_native.data(), C_ref.data(), N);
        float mae_existing = maxAbsError(C_existing.data(), C_ref.data(), N);

        std::cout << "\n=== NativeQuantised vs CPUNativeQuantisedGemmKernel (Q4_0 896×896) ===\n"
                  << "  NativeQuantised:      cosine=" << cos_native << " max_err=" << mae_native << "\n"
                  << "  QuantisedGemm:   cosine=" << cos_existing << " max_err=" << mae_existing << "\n";

        // NativeQuantised should be at least as accurate as the INT8 requantize path
        // (it preserves native precision rather than double-quantizing through INT8)
        EXPECT_GE(cos_native, 0.990f);
        EXPECT_GE(cos_existing, 0.990f);
    }

    TEST_F(CPUNativeQuantisedGemvTest, Q4_0_FusedSwiGLUDown_SharedKernelConcurrentDecode)
    {
        const int N = 128;
        const int K = 256;
        const int workers = 8;
        const int iterations = 16;

        auto weights = TestTensorFactory::createQ4_0Random({static_cast<size_t>(N), static_cast<size_t>(K)});
        ASSERT_NE(weights, nullptr);

        CPUNativeQuantisedGemmKernel shared_kernel(weights.get());
        ASSERT_TRUE(shared_kernel.isValid());

        std::vector<std::unique_ptr<FP32Tensor>> gates;
        std::vector<std::unique_ptr<FP32Tensor>> ups;
        std::vector<std::vector<float>> expected;
        gates.reserve(workers);
        ups.reserve(workers);
        expected.resize(workers);
        const auto requirements = shared_kernel.getWorkspaceRequirements(3);
        CPUProjectionTestWorkspace reference_workspace(3, K, requirements);
        std::vector<std::unique_ptr<CPUProjectionTestWorkspace>> workspaces;
        for (int worker = 0; worker < workers; ++worker)
            workspaces.push_back(std::make_unique<CPUProjectionTestWorkspace>(3, K, requirements));

        CPUNativeQuantisedGemmKernel reference_kernel(weights.get());
        ASSERT_TRUE(reference_kernel.isValid());
        for (int worker = 0; worker < workers; ++worker)
        {
            const int m = 1 + (worker % 3);
            gates.push_back(TestTensorFactory::createFP32Random(
                {static_cast<size_t>(m), static_cast<size_t>(K)}, -0.75f, 0.75f, 1000 + worker));
            ups.push_back(TestTensorFactory::createFP32Random(
                {static_cast<size_t>(m), static_cast<size_t>(K)}, -0.75f, 0.75f, 2000 + worker));

            FP32Tensor output({static_cast<size_t>(m), static_cast<size_t>(N)});
            ASSERT_TRUE(reference_kernel.multiply_tensor_with_fused_swiglu(
                gates.back().get(), ups.back().get(), &output, m, N, K,
                1.0f, 0.0f, reference_workspace.get()));
            expected[worker].assign(output.data(), output.data() + output.numel());
        }

        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<bool> failed{false};
        std::vector<std::thread> threads;
        threads.reserve(workers);

        for (int worker = 0; worker < workers; ++worker)
        {
            threads.emplace_back([&, worker]()
                                 {
                                     const int m = 1 + (worker % 3);
                                     FP32Tensor output({static_cast<size_t>(m), static_cast<size_t>(N)});
                                     ready.fetch_add(1, std::memory_order_release);
                                     while (!go.load(std::memory_order_acquire))
                                         std::this_thread::yield();

                                     for (int iter = 0; iter < iterations; ++iter)
                                     {
                                         if (!shared_kernel.multiply_tensor_with_fused_swiglu(
                                                 gates[worker].get(), ups[worker].get(), &output, m, N, K,
                                                 1.0f, 0.0f, workspaces[worker]->get()))
                                         {
                                             failed.store(true, std::memory_order_release);
                                             return;
                                         }

                                         const float *actual = output.data();
                                         const auto &ref = expected[worker];
                                         for (size_t i = 0; i < ref.size(); ++i)
                                         {
                                             if (std::fabs(actual[i] - ref[i]) > 1e-5f)
                                             {
                                                 failed.store(true, std::memory_order_release);
                                                 return;
                                             }
                                         }
                                     } });
        }

        while (ready.load(std::memory_order_acquire) != workers)
            std::this_thread::yield();
        go.store(true, std::memory_order_release);
        for (auto &thread : threads)
            thread.join();

        EXPECT_FALSE(failed.load(std::memory_order_acquire));
    }

    TEST_F(CPUNativeQuantisedGemvTest, Q4_K_FusedExpertDownMatchesSerialDecodeChunks)
    {
        constexpr int experts = 3;
        const int N = 512;
        const int K = 512;

        std::array<std::unique_ptr<TensorBase>, experts> weights;
        std::array<std::unique_ptr<CPUNativeQuantisedGemmKernel>, experts> kernels;
        std::array<std::unique_ptr<FP32Tensor>, experts> inputs;
        std::array<std::vector<float>, experts> fused_outputs;
        std::array<std::vector<float>, experts> serial_outputs;
        std::array<ITensorGemm::FusedExpertDownDesc, experts> descs;

        for (int expert = 0; expert < experts; ++expert)
        {
            weights[expert] = TestTensorFactory::createQ4_KRandom(
                {static_cast<size_t>(N), static_cast<size_t>(K)});
            ASSERT_NE(weights[expert], nullptr);

            kernels[expert] = std::make_unique<CPUNativeQuantisedGemmKernel>(weights[expert].get());
            ASSERT_TRUE(kernels[expert]->isValid());

            inputs[expert] = TestTensorFactory::createFP32Random(
                {1, static_cast<size_t>(K)}, -0.75f, 0.75f,
                static_cast<uint32_t>(3300 + expert));
            ASSERT_NE(inputs[expert], nullptr);

            fused_outputs[expert].assign(N, 0.0f);
            serial_outputs[expert].assign(N, 0.0f);
            ASSERT_TRUE(multiplyViaTensor(
                *kernels[expert],
                inputs[expert]->data(),
                serial_outputs[expert].data(),
                1,
                N,
                K));

            descs[expert] = {
                kernels[expert].get(),
                inputs[expert]->data(),
                fused_outputs[expert].data(),
                N};
        }

        WorkspaceRequirements requirements;
        for (const auto &kernel : kernels)
            requirements.merge(kernel->getWorkspaceRequirements(experts));
        CPUProjectionTestWorkspace workspace(experts, K, requirements);
        ASSERT_TRUE(kernels[0]->multiply_fused_expert_down(descs.data(), experts, 1, K, workspace.get()));

        for (int expert = 0; expert < experts; ++expert)
        {
            expectBitwiseEqualFloatRows(
                "Q4_K fused expert-down expert " + std::to_string(expert),
                fused_outputs[expert].data(),
                serial_outputs[expert].data(),
                static_cast<size_t>(N),
                static_cast<size_t>(N));
        }
    }

    // =========================================================================
    // All-format support: factory dispatch + threshold table
    // =========================================================================

    /**
     * @brief Create random quantized weights for a given format name.
     * Returns nullptr if format is not supported.
     */
    std::unique_ptr<TensorBase> createWeightsForFormat(
        const std::string &fmt_name, size_t N, size_t K)
    {
        for (const auto &format : quantizedVerifierFormats())
        {
            if (fmt_name == format.label)
                return format.create({N, K}, 42u);
        }
        return nullptr;
    }

    /** @brief Diagnostic FP32-reference threshold for one native tensor type. */
    float allFormatCosineThreshold(TensorType type)
    {
        switch (type)
        {
        case TensorType::IQ4_NL:
        case TensorType::IQ4_XS:
            return 0.985f;
        case TensorType::Q3_K:
            return 0.980f;
        case TensorType::Q2_K:
            return 0.960f;
        case TensorType::IQ3_S:
            return 0.970f;
        case TensorType::IQ3_XXS:
            return 0.960f;
        case TensorType::IQ2_S:
            return 0.920f;
        case TensorType::IQ2_XS:
            return 0.900f;
        case TensorType::IQ2_XXS:
            return 0.880f;
        case TensorType::IQ1_S:
        case TensorType::IQ1_M:
            return 0.800f;
        case TensorType::Q8_0:
        case TensorType::Q8_1:
        case TensorType::Q8_K:
            return 0.999f;
        default:
            return 0.990f;
        }
    }

    /**
     * @brief Canonical all-format matrix augmented with reference diagnostics.
     */
    const std::vector<FormatSpec> ALL_FORMATS = []
    {
        std::vector<FormatSpec> formats;
        formats.reserve(quantizedVerifierFormats().size());
        for (const auto &format : quantizedVerifierFormats())
            formats.push_back({format.label, allFormatCosineThreshold(format.tensor_type)});
        return formats;
    }();

    /**
     * @brief Prove a complete GPU-aligned expert tree for every codebook.
     * @param K Quantized input width, including short and uneven partition spans.
     * @param purpose Explicit prompt or decode intent; never inferred from M.
     * @param workers Positive physical worker budget for the focused geometry.
     *
     * A Qwen MoE down projection with K=512 contains exactly sixteen Q8
     * blocks, so every canonical device-ordered partition owns one physical
     * block.  The economical two-row CPU implementation may elide partition
     * bookkeeping in that geometry, but it must still retain every explicit
     * binary32 multiply/add boundary.  GCC once contracted those boundaries
     * into an FMA only after the AVX2 helper was inlined, making M=2 differ
     * from two serial decode rows while broader stage tests happened to select
     * another task geometry.
     *
     * One OpenMP worker deliberately makes the public layer-batched API choose
     * its local ordered-tree implementation.  CTest registers the same source
     * once for AVX2 and once for AVX-512; all supported source formats and MTP
     * depths, including the depth-15 and dispatch-totality witnesses, compare
     * every output byte against independent production M=1 calls.
     */
    void verifyGPUAlignedExpertPartitionsAllFormats(
        int K, ProjectionRowsPurpose purpose = ProjectionRowsPurpose::Decode,
        int workers = 1)
    {
        constexpr int N = 64;
        constexpr std::array<int, 5> runtime_rows = {1, 2, 3, 15, 65};
        constexpr auto policy =
            CPUProjectionNumericalPolicy::GPUAlignedExpert;

        ScopedOMPThreadCount worker_budget(workers);
        const auto &formats = quantizedMoEVerifierFormats();
        ASSERT_EQ(formats.size(), quantizedVerifierFormats().size())
            << "The expert arithmetic regression must cover every canonical "
               "quantized source format";

        for (size_t format_index = 0;
             format_index < formats.size();
             ++format_index)
        {
            const auto &format = formats[format_index];
            SCOPED_TRACE(format.label);
            auto weights = format.create(
                {static_cast<size_t>(N), static_cast<size_t>(K)},
                static_cast<uint32_t>(0xA510u + format_index * 131u));
            ASSERT_NE(weights, nullptr);

            CPUNativeQuantisedGemmKernel kernel(
                weights.get(), 0, -1, policy);
            ASSERT_TRUE(kernel.isValid());
            const auto &packed = kernel.packedWeights();
            ASSERT_EQ(
                packed.numerical_policy,
                CPUProjectionNumericalPolicy::GPUAlignedExpert);
            const int blocks_per_row = packed.blocks_per_row;
            ASSERT_EQ(blocks_per_row, K / Q8_1Block::BLOCK_SIZE);

            for (int M : runtime_rows)
            {
                SCOPED_TRACE(std::string("M=") + std::to_string(M));
                std::vector<float> input(
                    static_cast<size_t>(M) * static_cast<size_t>(K));
                for (size_t index = 0; index < input.size(); ++index)
                {
                    const int centered = static_cast<int>(
                        (index * 37u + index / 11u +
                         format_index * 17u) % 257u) - 128;
                    input[index] =
                        static_cast<float>(centered) * 0.006125f +
                        static_cast<float>(
                            static_cast<int>(index % 7u) - 3) *
                            0.000091f;
                }

                std::vector<Q8_1Block> quantized(
                    static_cast<size_t>(M) *
                    static_cast<size_t>(blocks_per_row));
                quantize_activations_to_q8_1(
                    input.data(),
                    quantized.data(),
                    M,
                    K,
                    blocks_per_row,
                    policy);

                std::vector<float> grouped(
                    static_cast<size_t>(M) * static_cast<size_t>(N),
                    0.0f);
                std::vector<float> serial(grouped.size(), 0.0f);
                std::vector<float> serial_fp32_input(grouped.size(), 0.0f);
                std::vector<Q8_1Block> serial_q8(blocks_per_row);
                CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc
                    descriptor{
                        .kernel = &kernel,
                        .input_q8 = quantized.data(),
                        .output = grouped.data(),
                        .bias = nullptr,
                        .rows = M,
                        .n = N,
                        .ldc = N,
                        .verifier_schedule = purpose == ProjectionRowsPurpose::Prefill
                            ? VerifierRowsPolicy::Auto : VerifierRowsPolicy::Pairwise,
                        .purpose = purpose,
                    };
                ASSERT_TRUE(
                    CPUNativeQuantisedGemmKernel::
                        multiply_batched_preq_decode_equivalent(
                            &descriptor, 1, K,
                            llaminar2::test::NativeQuantisedTestPartialStorage(&descriptor, 1, M).span()));

                for (int row = 0; row < M; ++row)
                {
                    gemv_native_quantised_preq(
                        packed,
                        quantized.data() +
                            static_cast<size_t>(row) * blocks_per_row,
                        serial.data() + static_cast<size_t>(row) * N, llaminar2::test::NativeQuantisedTestPartialStorage(packed, 1).span(),
                        ISAPath::AUTO);
                    // The ordinary entrypoint must publish the same Q8 bytes
                    // as grouped execution. Prequantized-only comparisons
                    // missed its accidental use of BackendNative rounding.
                    gemv_native_quantised(
                        packed,
                        input.data() + static_cast<size_t>(row) * K,
                        serial_fp32_input.data() + static_cast<size_t>(row) * N, llaminar2::test::NativeQuantisedTestPartialStorage(packed, 1).span(), serial_q8);
                }
                expectBitwiseEqualFloatRows(
                    std::string(format.label) + " serial FP32-input policy",
                    serial_fp32_input.data(), serial.data(), serial.size(), N);
                ASSERT_TRUE(std::any_of(
                    serial.begin(),
                    serial.end(),
                    [](float value)
                    {
                        return std::isfinite(value) && value != 0.0f;
                    })) << format.label << " produced a degenerate witness";
                expectBitwiseEqualFloatRows(
                    std::string(format.label) +
                        " GPU-aligned ordered-partition grouped rows",
                    grouped.data(),
                    serial.data(),
                    grouped.size(),
                    N);
            }
        }
    }

    /** Preserve the one-block specialization and its historical contraction witness. */
    TEST_F(CPUNativeQuantisedGemvTest, GPUAlignedExpertOneBlockPartitionsAllFormatsRuntimeMMatchSerialDecode)
    {
        verifyGPUAlignedExpertPartitionsAllFormats(512);
    }

    /** Multi-block partials must retain both their inner sum and the outer left fold. */
    TEST_F(CPUNativeQuantisedGemvTest, GPUAlignedExpertMultiBlockPartitionsAllFormatsRuntimeMMatchSerialDecode)
    {
        for (const int k : {768, 2048})
        {
            SCOPED_TRACE(k);
            verifyGPUAlignedExpertPartitionsAllFormats(k);
        }
    }

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    /** @test The ordered grouped producer publishes bitwise serial values into strided live rows. */
    TEST_F(CPUNativeQuantisedGemvTest, OrderedGroupedTailPublishesOnlyLiveColumnsAllFormats)
    {
        constexpr auto policy = CPUProjectionNumericalPolicy::GPUAlignedExpert;
        constexpr float guard = -991.25f;
        // AVX-512 WideRows owns one four-row tile followed by a three-row tile.
        // Pairwise owns three pairs followed by one serial lane.
        constexpr int rows = 7;
        const bool use_avx512 = activeISALevel() >= ISALevel::AVX512;
        const ScopedOMPThreadCount workers(1);
        for (int inner : {512, 768, 2048})
        {
            const int blocks = inner / Q8_1Block::BLOCK_SIZE;
            const auto input = TestTensorFactory::createFP32Random({rows, static_cast<size_t>(inner)},
                -0.875f, 0.875f, 91811);
            std::vector<Q8_1Block> activation(static_cast<size_t>(rows) * blocks);
            quantize_activations_to_q8_1(input->data(), activation.data(), rows, inner, blocks, policy);
            for (const auto &format : quantizedMoEVerifierFormats())
            for (int columns : {1, 9, 17, 63, 65, 81, 127})
            {
                SCOPED_TRACE(format.label);
                SCOPED_TRACE(inner);
                SCOPED_TRACE(columns);
                auto weights = format.create({static_cast<size_t>(columns), static_cast<size_t>(inner)}, 91813);
                CPUNativeQuantisedGemmKernel kernel(weights.get(), 0, -1, policy);
                ASSERT_TRUE(kernel.isValid());
                const auto &packed = kernel.packedWeights();
                std::vector<float> reference(static_cast<size_t>(rows) * columns);
                llaminar2::test::NativeQuantisedTestPartialStorage serial_workspace(packed, 1);
                for (int row = 0; row < rows; ++row)
                    gemv_native_quantised_preq(packed, activation.data() + static_cast<size_t>(row) * blocks,
                        reference.data() + static_cast<size_t>(row) * columns, serial_workspace.span(), ISAPath::AUTO);
                const int stride = columns + 9;
                std::vector<float> output(static_cast<size_t>(rows) * stride + 1, guard);
                for (auto schedule : {VerifierRowsPolicy::Pairwise, VerifierRowsPolicy::WideRows})
                {
                    if (schedule == VerifierRowsPolicy::WideRows && !use_avx512)
                        continue;
                    SCOPED_TRACE(verifierRowsPolicyName(schedule));
                    std::fill(output.begin(), output.end(), guard);
                    const CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc descriptor{
                        .kernel = &kernel, .input_q8 = activation.data(), .output = output.data() + 1,
                        .rows = rows, .n = columns, .ldc = stride, .verifier_schedule = schedule};
                    ASSERT_TRUE(CPUNativeQuantisedGemmKernel::multiply_batched_preq_decode_equivalent(
                        &descriptor, 1, inner,
                        llaminar2::test::NativeQuantisedTestPartialStorage(&descriptor, 1, rows).span()));
                    EXPECT_EQ(output.front(), guard);
                    for (int row = 0; row < rows; ++row)
                    {
                        const auto offset = 1 + static_cast<size_t>(row) * stride;
                        EXPECT_EQ(std::memcmp(output.data() + offset,
                            reference.data() + static_cast<size_t>(row) * columns, columns * sizeof(float)), 0);
                        EXPECT_TRUE(std::all_of(output.begin() + offset + columns,
                            output.begin() + offset + stride, [](float value) { return value == guard; }));
                    }
                }
            }
        }
    }

    /** @test Live tail stores preserve the ordered fold and every adjacent destination byte. */
    TEST_F(CPUNativeQuantisedGemvTest, OrderedKTilePublicationWritesOnlyLiveColumns)
    {
        constexpr int width = 64;
        constexpr float guard = -991.25f;
        std::array<float, 3 * width> partials{};
        for (int column = 0; column < width; ++column)
        {
            partials[column] = 16777216.0f;
            partials[width + column] = -16777216.0f;
            partials[2 * width + column] = static_cast<float>(column - 18) * 0.125f;
        }
        const bool use_avx512 = activeISALevel() >= ISALevel::AVX512;
        for (const auto policy : {CPUProjectionNumericalPolicy::BackendNative,
                 CPUProjectionNumericalPolicy::GPUAlignedExpert})
            for (int live = 1; live <= width; ++live)
            {
                SCOPED_TRACE(live);
                std::array<float, width + 2> destination;
                destination.fill(guard);
                reduceNativeQuantisedKTilePartialsExact(partials.data(), destination.data() + 1,
                    live, 3, use_avx512, policy);
                EXPECT_EQ(destination.front(), guard);
                for (int column = 0; column < live; ++column)
                    EXPECT_EQ(destination[column + 1], partials[2 * width + column]);
                for (int index = live + 1; index < static_cast<int>(destination.size()); ++index)
                    EXPECT_EQ(destination[index], guard);
            }
    }
#endif

    /** Prompt scheduling retains every format's serial arithmetic for odd worker/M tails. */
    TEST_F(CPUNativeQuantisedGemvTest, ExpertPrefillSchedulingAllFormatsMatchesSerialDecode)
    {
        for (int workers : {1, 3, 7})
        for (int k : {512, 768, 2048})
        {
            SCOPED_TRACE(workers);
            SCOPED_TRACE(k);
            verifyGPUAlignedExpertPartitionsAllFormats(k, ProjectionRowsPurpose::Prefill, workers);
        }
    }

    /** An equally large MTP batch must never silently acquire prompt scheduling. */
    TEST_F(CPUNativeQuantisedGemvTest, ExpertPrefillSchedulingDoesNotChangeVerifierPolicy)
    {
        ScopedOMPThreadCount worker_budget(7);
        for (const auto &format : quantizedMoEVerifierFormats())
        {
            SCOPED_TRACE(format.label);
            auto weights = format.create({64, 2048}, 0x71EAu);
            CPUNativeQuantisedGemmKernel kernel(weights.get(), 0, -1,
                CPUProjectionNumericalPolicy::GPUAlignedExpert);
            const auto &packed = kernel.packedWeights();
            for (int rows : {2, 3, 15, 65, 512})
            {
                SCOPED_TRACE(rows);
                FusedVerifierRowsDesc descriptor{.packed = &packed, .N = 64, .ldc = 64, .rows = rows};
                const auto decode = planNativeQuantisedFusedRows({&descriptor, 1}, rows, 7);
#if defined(__aarch64__)
                // ARM register tiles follow only the verifier schedule. An ordinary
                // Prefill member takes the prefill panel program instead: when its
                // source and rows admit packed panels it streams them from the
                // admitted slab (decode once per weight strip for all rows). An
                // equally large MTP batch never acquires that prompt scheduling.
                descriptor.purpose = ProjectionRowsPurpose::Prefill;
                const auto prefill = planNativeQuantisedFusedRows({&descriptor, 1}, rows, 7);
                const bool panel = llaminar2::cpu::native_quantised::neon_execution::usesPooledPackedPrefill(packed, rows, 7);
                // Seven workers: only the measured parallel panel sources qualify (Q5_0 serializes).
                EXPECT_EQ(panel, rows >= llaminar2::cpu::native_quantised::neon_panel::min_pooled_rows &&
                    (std::string(format.label) == "Q5_K" || std::string(format.label) == "IQ3_S"));
                EXPECT_EQ(prefill.panels[0], panel);
                EXPECT_EQ(prefill.tiles[0], panel ? NEONProjectionRowTile::Pair : decode.tiles[0]);
                EXPECT_EQ(prefill.sharedPartialFloats(), panel
                    ? 7u * llaminar2::cpu::native_quantised::neon_panel::workerFloats(rows, packed.K, packed.numerical_policy)
                    : 0u);
                descriptor.purpose = ProjectionRowsPurpose::MTPVerifier;
                const auto verifier = planNativeQuantisedFusedRows({&descriptor, 1}, rows, 7);
                EXPECT_FALSE(verifier.panels[0]);
                EXPECT_EQ(verifier.tiles[0], decode.tiles[0]);
                EXPECT_EQ(verifier.sharedPartialFloats(), 0u);
                descriptor.purpose = static_cast<ProjectionRowsPurpose>(-1);
                EXPECT_THROW(planNativeQuantisedFusedRows({&descriptor, 1}, rows, 7), std::invalid_argument);
#else
                const auto expected_decode = selectVerifierRowsPolicy(packed, rows, 64, 2048,
                    activeISALevel(), 7, decode.projections[0].k_tiles);
                EXPECT_EQ(decode.projections[0].effective_verifier_schedule, expected_decode);
                descriptor.purpose = ProjectionRowsPurpose::Prefill;
                const auto prefill = planNativeQuantisedFusedRows({&descriptor, 1}, rows, 7);
                EXPECT_EQ(prefill.projections[0].k_tiles, decode.projections[0].k_tiles);
                EXPECT_EQ(prefill.projections[0].k_blocks_per_tile,
                    decode.projections[0].k_blocks_per_tile);
                EXPECT_EQ(prefill.projections[0].effective_verifier_schedule,
                    packed.usesCompactMultiScale()
                        ? selectSerialKPartPrefillRowsPolicy(prefill.use_avx512, rows)
                        : expected_decode);
                // An ordinary Prefill member with an x86 panel source streams
                // pooled packed panels from two rows whenever its route borrows
                // no partial bank: one slot of a whole 64-column chunk (AVX-512)
                // or eight columns (AVX2) per worker. Decode and an equally large
                // MTP batch never acquire that prompt scheduling.
                namespace panel = llaminar2::cpu::native_quantised::x86_panel;
                const auto panel_format = panel::formatFor(packed.encoding, packed.codebook_id);
                const bool bankless = prefill.partial_route == NativeQuantisedFusedPartialRoute::FullK ||
                    prefill.partial_route == NativeQuantisedFusedPartialRoute::OutputTileLocal;
                const bool pooled = panel_format != panel::Format::None && rows >= panel::min_pooled_rows && bankless;
                EXPECT_EQ(prefill.projections[0].packed_panel, pooled);
                EXPECT_FALSE(decode.projections[0].packed_panel);
                if (pooled)
                    EXPECT_EQ(prefill.sharedPartialFloats(), 7u * panel::workerFloats(panel_format,
                        panel::pooledStrip(prefill.use_avx512 ? 16 : 8), rows, packed.blocks_per_row,
                        std::max(1, prefill.projections[0].k_tiles)));
                descriptor.purpose = ProjectionRowsPurpose::MTPVerifier;
                const auto verifier = planNativeQuantisedFusedRows({&descriptor, 1}, rows, 7);
                EXPECT_FALSE(verifier.projections[0].packed_panel);
                EXPECT_EQ(verifier.panel_workers, 0);
                descriptor.purpose = ProjectionRowsPurpose::Prefill;
                descriptor.verifier_schedule = VerifierRowsPolicy::Pairwise;
                EXPECT_EQ(planNativeQuantisedFusedRows({&descriptor, 1}, rows, 7)
                    .projections[0].effective_verifier_schedule, VerifierRowsPolicy::Pairwise);
                EXPECT_FALSE(planNativeQuantisedFusedRows({&descriptor, 1}, rows, 7).projections[0].packed_panel);
                descriptor.purpose = static_cast<ProjectionRowsPurpose>(-1);
                EXPECT_THROW(planNativeQuantisedFusedRows({&descriptor, 1}, rows, 7), std::invalid_argument);
#endif
            }
        }
    }

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    /** @test Every prepared x86 decoder owns only its live serial tail across K continuations. */
    TEST_F(CPUNativeQuantisedGemvTest, SerialBoundedOutputAllFormats)
    {
        constexpr int width = 64, columns = width + 3;
        constexpr int inner = 512, blocks = inner / Q8_1Block::BLOCK_SIZE;
        constexpr float guard = -113.25f;
        const auto input = TestTensorFactory::createFP32Random({inner}, -0.5f, 0.5f, 91743);
        for (const auto policy : {CPUProjectionNumericalPolicy::BackendNative,
                                  CPUProjectionNumericalPolicy::GPUAlignedExpert})
        {
            SCOPED_TRACE(static_cast<int>(policy));
            std::array<Q8_1Block, blocks> activation{};
            quantize_activations_to_q8_1(input->data(), activation.data(), 1, inner, blocks, policy);
            for (const auto &format : quantizedMoEVerifierFormats())
            {
                SCOPED_TRACE(format.label);
                auto weights = format.create({columns, inner}, 91751);
                CPUNativeQuantisedGemmKernel kernel(weights.get(), 0, -1, policy);
                ASSERT_TRUE(kernel.isValid());
                const auto &packed = kernel.packedWeights();
                const auto lut256 = packed.usesNibbleLUT()
                    ? build_decode_lut_avx2_for_codebook(packed.codebook_id) : _mm256_setzero_si256();
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                const bool use_avx512 = activeISALevel() >= ISALevel::AVX512;
                const auto lut512 = use_avx512 && packed.usesNibbleLUT()
                    ? build_decode_lut(packed.codebook_id) : _mm512_setzero_si512();
#endif
                const auto leaf = [&]<bool Bounded>(float *out, int chunk, int first,
                    int end, bool accumulate, int live) {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                    if (use_avx512)
                    {
                        if (packed.usesNibbleLUT())
                            return gemv_native_quantised_avx512_chunk_native<Bounded>(
                                packed, activation.data(), out, chunk, first, end, lut512, accumulate, live);
                        return gemv_native_quantised_avx512_chunk_non_nibble<Bounded>(
                            packed, activation.data(), out, chunk, first, end, accumulate, live);
                    }
#endif
                    if (packed.usesNibbleLUT())
                        return gemv_avx2_chunk_native<Bounded>(
                            packed, activation.data(), out, chunk, first, end, lut256, accumulate, live);
                    return gemv_avx2_chunk_non_nibble<Bounded>(
                        packed, activation.data(), out, chunk, first, end, accumulate, live);
                };
                std::array<float, 2 * width> full{};
                for (int chunk = 0; chunk < 2; ++chunk)
                    leaf.template operator()<false>(full.data() + chunk * width, chunk, 0, blocks, false, width);
                std::array<float, columns + 2> row;
                row.fill(guard);
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (use_avx512)
                    gemv_native_quantised_avx512_block(packed, activation.data(), row.data() + 1,
                        0, 2, blocks, columns, lut512);
                else
#endif
                    gemv_avx2_block(packed, activation.data(), row.data() + 1,
                        0, 2, blocks, columns, lut256);
                EXPECT_EQ(std::memcmp(row.data() + 1, full.data(), columns * sizeof(float)), 0);
                EXPECT_EQ(row.front(), guard);
                EXPECT_EQ(row.back(), guard);

                for (int live : {1, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64})
                {
                    SCOPED_TRACE(live);
                    std::array<float, width + 2> continued;
                    continued.fill(guard);
                    leaf.template operator()<true>(continued.data() + 1, 0, 0, blocks / 2, false, live);
                    leaf.template operator()<true>(continued.data() + 1, 0, blocks / 2, blocks, true, live);
                    EXPECT_EQ(std::memcmp(continued.data() + 1, full.data(), live * sizeof(float)), 0);
                    EXPECT_EQ(continued.front(), guard);
                    for (int col = live + 1; col < static_cast<int>(continued.size()); ++col)
                        EXPECT_EQ(continued[col], guard);
                }
            }
        }
    }

    /** @test Shared-weight x86 leaves resume and publish only their two live output prefixes. */
    TEST_F(CPUNativeQuantisedGemvTest, PairedBoundedOutputAllFormats)
    {
        constexpr int width = 64, inner = 512, blocks = inner / Q8_1Block::BLOCK_SIZE;
        constexpr float guard = -93.125f;
        const auto input = TestTensorFactory::createFP32Random({2, inner}, -0.75f, 0.75f, 91791);
        for (const auto policy : {CPUProjectionNumericalPolicy::BackendNative,
                                  CPUProjectionNumericalPolicy::GPUAlignedExpert})
        {
            SCOPED_TRACE(static_cast<int>(policy));
            std::array<Q8_1Block, 2 * blocks> activation{};
            quantize_activations_to_q8_1(input->data(), activation.data(), 2, inner, blocks, policy);
            for (const auto &format : quantizedMoEVerifierFormats())
            {
                SCOPED_TRACE(format.label);
                auto weights = format.create({width, inner}, 91795);
                CPUNativeQuantisedGemmKernel kernel(weights.get(), 0, -1, policy);
                ASSERT_TRUE(kernel.isValid());
                const auto &packed = kernel.packedWeights();
                const auto lut256 = packed.usesNibbleLUT()
                    ? build_decode_lut_avx2_for_codebook(packed.codebook_id) : _mm256_setzero_si256();
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                const bool use_avx512 = activeISALevel() >= ISALevel::AVX512;
                const auto lut512 = use_avx512 && packed.usesNibbleLUT()
                    ? build_decode_lut(packed.codebook_id) : _mm512_setzero_si512();
#else
                const bool use_avx512 = false;
#endif
                const auto run = [&](float *a, float *b, int first, int end, bool accumulate, int live) {
                    publishNativeQuantisedTwoRows(packed, activation.data(), activation.data() + blocks,
                        a, b, 0, first, end, accumulate, live, use_avx512,
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                        lut512,
#endif
                        lut256);
                };
                std::array<std::array<float, width>, 2> full{};
                run(full[0].data(), full[1].data(), 0, blocks, false, width);
                for (int live : {1, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64})
                {
                    SCOPED_TRACE(live);
                    std::array<std::array<float, width + 2>, 2> actual;
                    for (auto &row : actual) row.fill(guard);
                    run(actual[0].data() + 1, actual[1].data() + 1, 0, blocks / 2, false, live);
                    run(actual[0].data() + 1, actual[1].data() + 1, blocks / 2, blocks, true, live);
                    for (int row = 0; row < 2; ++row)
                    {
                        EXPECT_EQ(std::memcmp(actual[row].data() + 1, full[row].data(), live * sizeof(float)), 0);
                        EXPECT_EQ(actual[row].front(), guard);
                        for (int col = live + 1; col < static_cast<int>(actual[row].size()); ++col)
                            EXPECT_EQ(actual[row][col], guard);
                    }
                }
            }
        }
    }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    /** @test The three- and four-row weight-sharing leaves publish only live AVX512 columns. */
    TEST_F(CPUNativeQuantisedGemvTest, WideBoundedOutputAllFormats)
    {
        ASSERT_GE(activeISALevel(), ISALevel::AVX512);
        constexpr int width = 64, inner = 512, blocks = inner / Q8_1Block::BLOCK_SIZE;
        constexpr float guard = -79.625f;
        const auto input = TestTensorFactory::createFP32Random({4, inner}, -0.875f, 0.875f, 91801);
        for (const auto policy : {CPUProjectionNumericalPolicy::BackendNative,
                                  CPUProjectionNumericalPolicy::GPUAlignedExpert})
        {
            SCOPED_TRACE(static_cast<int>(policy));
            std::array<Q8_1Block, 4 * blocks> activation{};
            quantize_activations_to_q8_1(input->data(), activation.data(), 4, inner, blocks, policy);
            const std::array<const Q8_1Block *, 4> inputs{
                activation.data(), activation.data() + blocks, activation.data() + 2 * blocks,
                activation.data() + 3 * blocks};
            for (const auto &format : quantizedMoEVerifierFormats())
            {
                SCOPED_TRACE(format.label);
                auto weights = format.create({width, inner}, 91803);
                CPUNativeQuantisedGemmKernel kernel(weights.get(), 0, -1, policy);
                ASSERT_TRUE(kernel.isValid());
                const auto &packed = kernel.packedWeights();
                const auto lut = packed.usesNibbleLUT() ? build_decode_lut(packed.codebook_id) : _mm512_setzero_si512();
                for (int rows : {3, 4})
                {
                    SCOPED_TRACE(rows);
                    std::array<std::array<float, width>, 4> reference{};
                    const std::array outputs{reference[0].data(), reference[1].data(), reference[2].data(), reference[3].data()};
                    publishNativeQuantisedAVX512WideRows(packed, inputs.data(), outputs.data(),
                        rows, 0, 0, blocks, false, width, lut);
                    for (int live : {1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64})
                    {
                        SCOPED_TRACE(live);
                        std::array<std::array<float, width + 2>, 4> result;
                        for (auto &row : result) row.fill(guard);
                        const std::array destination{result[0].data() + 1, result[1].data() + 1,
                            result[2].data() + 1, result[3].data() + 1};
                        publishNativeQuantisedAVX512WideRows(packed, inputs.data(), destination.data(),
                            rows, 0, 0, blocks / 2, false, live, lut);
                        publishNativeQuantisedAVX512WideRows(packed, inputs.data(), destination.data(),
                            rows, 0, blocks / 2, blocks, true, live, lut);
                        for (int row = 0; row < rows; ++row)
                        {
                            EXPECT_EQ(std::memcmp(destination[row], outputs[row], live * sizeof(float)), 0);
                            EXPECT_EQ(result[row].front(), guard);
                            for (int col = live + 1; col < static_cast<int>(result[row].size()); ++col)
                                EXPECT_EQ(result[row][col], guard);
                        }
                        if (rows == 3)
                            EXPECT_TRUE(std::all_of(result[3].begin(), result[3].end(),
                                [](float x) { return x == guard; }));
                    }
                }
            }
        }
    }
#endif

    /** @test Every compact decoder publishes and resumes a partial vector in its own destination. */
    TEST_F(CPUNativeQuantisedGemvTest, CompactBoundedOutputRetainsOrderedArithmetic)
    {
        constexpr int width = 64, inner = 512, blocks = inner / Q8_1Block::BLOCK_SIZE;
        constexpr float guard = -113.25f;
        const auto input = TestTensorFactory::createFP32Random({inner}, -0.5f, 0.5f, 91707);
        std::array<Q8_1Block, blocks> quantized{};
        quantize_activations_to_q8_1(input->data(), quantized.data(), 1, inner, blocks,
            CPUProjectionNumericalPolicy::GPUAlignedExpert);
        const std::array<const Q8_1Block *, 1> activation{quantized.data()};

        for (const auto &format : quantizedMoEVerifierFormats())
        {
            if (format.source_codebook_id != 9 && format.source_codebook_id != 10 &&
                format.source_codebook_id != 13 && format.source_codebook_id != 14 &&
                format.source_codebook_id != 17)
                continue;
            SCOPED_TRACE(format.label);
            auto weights = format.create({width, inner}, 91721);
            CPUNativeQuantisedGemmKernel kernel(weights.get(), 0, -1,
                CPUProjectionNumericalPolicy::GPUAlignedExpert);
            ASSERT_TRUE(kernel.isValid());
            const auto &packed = kernel.packedWeights();
            ASSERT_TRUE(packed.usesCompactMultiScale());

            const auto exercise = [&]<int Lanes>() {
                std::array<float, width> reference{}, ordered_reference{};
                multi_scale::dispatch<Lanes>(packed, activation, std::array{reference.data()}, 0, 0, blocks, false);
                multi_scale::dispatchOrdered<Lanes>(packed, activation, std::array{ordered_reference.data()},
                    0, blocks, 8, blocks / 8);
                for (int columns : {1, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64})
                {
                    SCOPED_TRACE(columns);
                    std::array<float, width + 2> continued, ordered;
                    continued.fill(guard);
                    ordered.fill(guard);
                    const std::array destination{continued.data() + 1};
                    multi_scale::dispatch<Lanes>(packed, activation, destination, 0, 0, blocks / 2, false, columns);
                    multi_scale::dispatch<Lanes>(packed, activation, destination, 0, blocks / 2, blocks, true, columns);
                    multi_scale::dispatchOrdered<Lanes>(packed, activation, std::array{ordered.data() + 1},
                        0, blocks, 8, blocks / 8, columns);
                    EXPECT_EQ(std::memcmp(continued.data() + 1, reference.data(), columns * sizeof(float)), 0);
                    EXPECT_EQ(std::memcmp(ordered.data() + 1, ordered_reference.data(), columns * sizeof(float)), 0);
                    EXPECT_EQ(continued.front(), guard);
                    EXPECT_EQ(ordered.front(), guard);
                    for (int column = columns + 1; column < static_cast<int>(continued.size()); ++column)
                    {
                        EXPECT_EQ(continued[column], guard);
                        EXPECT_EQ(ordered[column], guard);
                    }
                }
                constexpr int ragged = width + 3;
                auto ragged_weights = format.create({ragged, inner}, 91739);
                CPUNativeQuantisedGemmKernel ragged_kernel(ragged_weights.get(), 0, -1,
                    CPUProjectionNumericalPolicy::GPUAlignedExpert);
                ASSERT_TRUE(ragged_kernel.isValid());
                const auto &ragged_packed = ragged_kernel.packedWeights();
                std::array<float, 2 * width> padded_reference{};
                for (int chunk = 0; chunk < 2; ++chunk)
                    multi_scale::dispatch<Lanes>(ragged_packed, activation, std::array{padded_reference.data() + chunk * width},
                        chunk, 0, blocks, false);
                std::array<float, ragged + 2> actual;
                actual.fill(guard);
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if constexpr (Lanes == 16)
                    gemv_native_quantised_avx512_block(ragged_packed, activation[0], actual.data() + 1,
                        0, 2, blocks, ragged, _mm512_setzero_si512());
                else
#endif
                    gemv_avx2_block(ragged_packed, activation[0], actual.data() + 1,
                        0, 2, blocks, ragged, _mm256_setzero_si256());
                EXPECT_EQ(std::memcmp(actual.data() + 1, padded_reference.data(), ragged * sizeof(float)), 0);
                EXPECT_EQ(actual.front(), guard);
                EXPECT_EQ(actual.back(), guard);
            };
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (activeISALevel() >= ISALevel::AVX512)
                exercise.template operator()<16>();
            else
#endif
                exercise.template operator()<8>();
        }
    }
#endif

    /** Independent scalar decoder proves the fused tree, not just two shared SIMD paths. */
    TEST_F(CPUNativeQuantisedGemvTest, CompactOrderedPartitionsMatchIndependentScalarDecoder)
    {
        for (const auto &format : quantizedMoEVerifierFormats())
        {
            if (format.source_codebook_id != 9 && format.source_codebook_id != 10 &&
                format.source_codebook_id != 13 && format.source_codebook_id != 14 &&
                format.source_codebook_id != 17)
                continue;
            SCOPED_TRACE(format.label);
            for (const int k : {256, 512, 768, 2048})
            {
                SCOPED_TRACE(k);
                auto weights = format.create({64u, static_cast<size_t>(k)}, 0xC013u + k);
                ASSERT_NE(weights, nullptr);
                CPUNativeQuantisedGemmKernel kernel(weights.get(), 0, -1,
                    CPUProjectionNumericalPolicy::GPUAlignedExpert);
                ASSERT_TRUE(kernel.isValid());
                const auto &packed = kernel.packedWeights();
                ASSERT_TRUE(packed.usesCompactMultiScale());
                const int blocks = packed.blocks_per_row;
                std::vector<Q8_1Block> activation(static_cast<size_t>(blocks) * 4);
                for (size_t block = 0; block < activation.size(); ++block)
                {
                    auto &a = activation[block];
                    a.d = 0x2400;
                    a.sum_qs = 0;
                    for (int lane = 0; lane < 32; ++lane)
                    {
                        a.qs[lane] = static_cast<int8_t>((block * 31 + lane * 53) % 256 - 128);
                        a.sum_qs += a.qs[lane];
                    }
                }
                // Exercise the one-block tree and the general tree,
                // including its empty tail when there are fewer than 16 blocks.
                for (const int partitions :
                     {blocks, MoEProjectionNumericalContract::ordered_k_partitions})
                {
                    SCOPED_TRACE(partitions);
                    const int span = (blocks + partitions - 1) / partitions;
                    std::array<float, 256> expected{}, actual{};
                    for (int row = 0; row < 4; ++row)
                    for (int column = 0; column < 64; ++column)
                    {
                        float total = 0;
                        for (int partition = 0; partition < partitions; ++partition)
                        {
                            float partial = 0;
                            for (int block = partition * span;
                                 block < std::min((partition + 1) * span, blocks); ++block)
                                partial += multi_scale::scalarReferenceBlock(
                                    packed, activation[static_cast<size_t>(row) * blocks + block],
                                    0, block, column);
                            total = partition == 0 ? partial : total + partial;
                        }
                        expected[row * 64 + column] = total;
                    }
                    const auto prove_rows = [&]<size_t Rows>() {
                        SCOPED_TRACE(Rows);
                        std::array<const Q8_1Block *, Rows> inputs;
                        std::array<float *, Rows> outputs;
                        for (size_t row = 0; row < Rows; ++row)
                        {
                            inputs[row] = activation.data() + row * blocks;
                            outputs[row] = actual.data() + row * 64;
                        }
                        actual.fill(-12345.0f);
                        multi_scale::dispatchOrdered<kCompactLanes, Rows>(packed, inputs, outputs,
                            0, blocks, partitions, span);
                        expectBitwiseEqualFloatRows(format.label,
                            actual.data(), expected.data(), Rows * 64, 64);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                        actual.fill(-12345.0f);
                        multi_scale::dispatchOrdered<4, Rows,
                            multi_scale::NEONMultiScaleOps<multi_scale::NEONByteDot::DotProd>>(
                            packed, inputs, outputs, 0, blocks, partitions, span);
                        expectBitwiseEqualFloatRows(format.label,
                            actual.data(), expected.data(), Rows * 64, 64);
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
                        actual.fill(-12345.0f);
                        multi_scale::dispatchOrdered<16, Rows>(packed, inputs, outputs,
                            0, blocks, partitions, span);
                        expectBitwiseEqualFloatRows(format.label,
                            actual.data(), expected.data(), Rows * 64, 64);
#endif
                    };
                    prove_rows.template operator()<1>();
                    prove_rows.template operator()<2>();
                    prove_rows.template operator()<3>();
                    prove_rows.template operator()<4>();
                    const auto invalid = [&](int length, int count, int width) {
                        multi_scale::dispatchOrdered<kCompactLanes, 2>(packed,
                            {activation.data(), activation.data() + blocks},
                            {actual.data(), actual.data() + 64}, 0, length, count, width);
                    };
                    EXPECT_THROW(invalid(blocks, 0, span), std::invalid_argument);
                    EXPECT_THROW(invalid(blocks, partitions, 0), std::invalid_argument);
                    EXPECT_THROW(invalid(blocks + 1, partitions, span), std::invalid_argument);
                    EXPECT_THROW(invalid(blocks, 1, 1), std::invalid_argument);
                }
            }
        }
    }

    /**
     * Fixed-count K tiles leave empty trailing tiles on a short K: their start
     * is clamped to the matrix end by orderedKTileBegin(). That empty interval
     * must publish zero (or retain the accumulator) without reading activation
     * or weights. Reversed and out-of-matrix intervals must still be rejected.
     */
    TEST_F(CPUNativeQuantisedGemvTest, CompactEmptyTrailingKTilePublishesWithoutReading)
    {
        for (const auto &format : quantizedMoEVerifierFormats())
        {
            auto weights = format.create({64u, 768u}, 0xE47Fu);
            CPUNativeQuantisedGemmKernel kernel(weights.get(), 0, -1,
                CPUProjectionNumericalPolicy::GPUAlignedExpert);
            const auto &packed = kernel.packedWeights();
            if (!packed.usesCompactMultiScale())
                continue;
            SCOPED_TRACE(format.label);
            const int blocks = packed.blocks_per_row;
            const auto prove_empty = [&]<int Lanes, size_t Rows>() {
                SCOPED_TRACE(Lanes);
                SCOPED_TRACE(Rows);
                std::array<float, 64 * Rows> output{};
                std::array<const Q8_1Block *, Rows> activation{};
                std::array<float *, Rows> outputs{};
                for (size_t row = 0; row < Rows; ++row)
                    outputs[row] = output.data() + row * 64;
                const auto run = [&](int begin, int end, bool accumulate) {
                    multi_scale::dispatch<Lanes>(packed, activation, outputs,
                        0, begin, end, accumulate);
                };
                // K=768 has 24 blocks: fixed-width tiles 12..15 are empty.
                // Use the production producer's clamp, never a reversed range.
                // Null activation rows make any accidental input read fatal.
                for (const int tile : {12, 13, 15})
                {
                    const int begin = orderedKTileBegin(tile, 2, blocks);
                    ASSERT_EQ(begin, blocks);
                    output.fill(-7.0f);
                    ASSERT_NO_THROW(run(begin, blocks, false));
                    for (const float value : output)
                        ASSERT_EQ(std::bit_cast<uint32_t>(value), 0u);
                    output.fill(-0.0f);
                    ASSERT_NO_THROW(run(begin, blocks, true));
                    for (const float value : output)
                        ASSERT_EQ(std::bit_cast<uint32_t>(value), 0x80000000u);
                }
                EXPECT_THROW(run(blocks + 2, blocks, false), std::invalid_argument);
                EXPECT_THROW(run(1, 0, false), std::invalid_argument);
                EXPECT_THROW(run(blocks + 1, blocks + 1, false), std::invalid_argument);
                EXPECT_THROW(run(blocks - 1, blocks + 1, false), std::invalid_argument);
                EXPECT_THROW(run(-1, 1, false), std::invalid_argument);
            };
            // AVX2 single-row Q5_K uses the single-scale leaf; multiple rows
            // use the generic multi-scale traversal. Both admit the same empty.
            prove_empty.template operator()<kCompactLanes, 1>();
            prove_empty.template operator()<kCompactLanes, 2>();
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
            prove_empty.template operator()<16, 1>();
            prove_empty.template operator()<16, 2>();
#endif
        }
    }

    TEST_F(CPUNativeQuantisedGemvTest, MTP_FusedExpertDown_AllFormatsMatchSerialDecodeRows)
    {
        constexpr int N = 256;
        constexpr int K = 256;

        setenv("LLAMINAR_PERF_STATS_JSON", "/tmp/llaminar_cpu_native_quantised_fused_expert_down.json", 1);
        PerfStatsCollector::reset();

        std::vector<std::unique_ptr<TensorBase>> weights;
        std::vector<std::unique_ptr<CPUNativeQuantisedGemmKernel>> kernels;
        std::vector<std::unique_ptr<FP32Tensor>> inputs;
        std::vector<std::vector<float>> fused_outputs;
        std::vector<std::vector<float>> serial_outputs;
        std::vector<ITensorGemm::FusedExpertDownDesc> descs;
        weights.reserve(ALL_FORMATS.size());
        kernels.reserve(ALL_FORMATS.size());
        inputs.reserve(ALL_FORMATS.size());
        fused_outputs.reserve(ALL_FORMATS.size());
        serial_outputs.reserve(ALL_FORMATS.size());
        descs.reserve(ALL_FORMATS.size());

        for (size_t format_index = 0; format_index < ALL_FORMATS.size(); ++format_index)
        {
            const auto &fmt = ALL_FORMATS[format_index];
            weights.push_back(createWeightsForFormat(fmt.name, N, K));
            ASSERT_NE(weights.back(), nullptr) << fmt.name << " fused expert-down weights";

            kernels.push_back(std::make_unique<CPUNativeQuantisedGemmKernel>(weights.back().get()));
            ASSERT_TRUE(kernels.back()->isValid()) << fmt.name << " fused expert-down pack";

            inputs.push_back(TestTensorFactory::createFP32Random(
                {1u, static_cast<size_t>(K)},
                -0.75f,
                0.75f,
                static_cast<uint32_t>(4300 + format_index)));
            ASSERT_NE(inputs.back(), nullptr) << fmt.name << " fused expert-down input";

            fused_outputs.emplace_back(static_cast<size_t>(N), 0.0f);
            serial_outputs.emplace_back(static_cast<size_t>(N), 0.0f);
            ASSERT_TRUE(multiplyViaTensor(
                *kernels.back(),
                inputs.back()->data(),
                serial_outputs.back().data(),
                1,
                N,
                K))
                << fmt.name << " serial expert-down decode";

            descs.push_back({
                kernels.back().get(),
                inputs.back()->data(),
                fused_outputs.back().data(),
                N});
        }

        WorkspaceRequirements requirements;
        for (const auto &kernel : kernels)
            requirements.merge(kernel->getWorkspaceRequirements(static_cast<int>(descs.size())));
        CPUProjectionTestWorkspace workspace(static_cast<int>(descs.size()), K, requirements);
        ASSERT_TRUE(kernels.front()->multiply_fused_expert_down(
            descs.data(),
            static_cast<int>(descs.size()),
            1,
            K, workspace.get()));

        for (size_t format_index = 0; format_index < ALL_FORMATS.size(); ++format_index)
        {
            expectBitwiseEqualFloatRows(
                "CPU fused expert-down " + ALL_FORMATS[format_index].name,
                fused_outputs[format_index].data(),
                serial_outputs[format_index].data(),
                static_cast<size_t>(N),
                static_cast<size_t>(N));
        }

        const auto records =
            PerfStatsCollector::snapshot({"kernel.cpu_native_quantised_fused_expert_down_calls"});
        uint64_t fused_expert_down_calls = 0;
        for (const auto &record : records)
        {
            if (record.domain != "kernel" ||
                record.name != "cpu_native_quantised_fused_expert_down_calls" ||
                record.kind != PerfStatRecord::Kind::Counter)
                continue;
            EXPECT_EQ(record.tags.at("m"), "1");
            EXPECT_EQ(record.tags.at("k"), std::to_string(K));
            EXPECT_EQ(record.tags.at("experts"), std::to_string(ALL_FORMATS.size()));
            fused_expert_down_calls += record.count;
        }
        EXPECT_EQ(fused_expert_down_calls, 1u)
            << "The CPU all-format expert-down sweep must use the fused multi-input path";

        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }

    // =========================================================================
    // Smoke tests for each newly supported format (small matrix)
    // =========================================================================

    /**
     * @brief Shared smoke-test logic: pack + GEMV + compare against FP32 ref.
     */
    void smokeTestFormat(const std::string &fmt_name, float threshold)
    {
        const int N = 256;
        const int K = 256;

        auto weights = createWeightsForFormat(fmt_name, N, K);
        ASSERT_NE(weights, nullptr) << "Failed to create " << fmt_name << " weights";

        CPUNativeQuantisedGemmKernel kernel(weights.get());
        ASSERT_TRUE(kernel.isValid()) << fmt_name << " failed to pack";

        std::vector<float> A(K);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto &v : A)
            v = dist(rng);

        std::vector<float> C_native(N, 0.0f);
        ASSERT_TRUE(multiplyViaTensor(kernel, A.data(), C_native.data(), 1, N, K));

        std::vector<float> C_ref(N, 0.0f);
        cpuFP32GemvReference(weights.get(), A.data(), C_ref.data(), N, K);

        float cos_sim = cosineSimilarity(C_native.data(), C_ref.data(), N);
        float max_err = maxAbsError(C_native.data(), C_ref.data(), N);

        std::cout << "  " << fmt_name << ": cosine=" << cos_sim
                  << " max_err=" << max_err << "\n";

        EXPECT_GE(cos_sim, threshold)
            << fmt_name << " SmallMatrix: cosine=" << cos_sim << " max_err=" << max_err;
    }

    TEST_F(CPUNativeQuantisedGemvTest, Q4_1_SmallMatrix) { smokeTestFormat("Q4_1", 0.990f); }
    TEST_F(CPUNativeQuantisedGemvTest, IQ4_XS_SmallMatrix) { smokeTestFormat("IQ4_XS", 0.985f); }
    TEST_F(CPUNativeQuantisedGemvTest, Q5_0_SmallMatrix) { smokeTestFormat("Q5_0", 0.990f); }
    TEST_F(CPUNativeQuantisedGemvTest, Q5_1_SmallMatrix) { smokeTestFormat("Q5_1", 0.990f); }
    TEST_F(CPUNativeQuantisedGemvTest, Q4_K_SmallMatrix) { smokeTestFormat("Q4_K", 0.990f); }
    TEST_F(CPUNativeQuantisedGemvTest, Q5_K_SmallMatrix) { smokeTestFormat("Q5_K", 0.990f); }
    TEST_F(CPUNativeQuantisedGemvTest, Q6_K_SmallMatrix) { smokeTestFormat("Q6_K", 0.990f); }
    TEST_F(CPUNativeQuantisedGemvTest, Q3_K_SmallMatrix) { smokeTestFormat("Q3_K", 0.980f); }
    TEST_F(CPUNativeQuantisedGemvTest, Q2_K_SmallMatrix) { smokeTestFormat("Q2_K", 0.960f); }
    TEST_F(CPUNativeQuantisedGemvTest, IQ3_S_SmallMatrix) { smokeTestFormat("IQ3_S", 0.970f); }
    TEST_F(CPUNativeQuantisedGemvTest, IQ3_XXS_SmallMatrix) { smokeTestFormat("IQ3_XXS", 0.960f); }
    TEST_F(CPUNativeQuantisedGemvTest, IQ2_S_SmallMatrix) { smokeTestFormat("IQ2_S", 0.920f); }
    TEST_F(CPUNativeQuantisedGemvTest, IQ2_XS_SmallMatrix) { smokeTestFormat("IQ2_XS", 0.900f); }
    TEST_F(CPUNativeQuantisedGemvTest, IQ2_XXS_SmallMatrix) { smokeTestFormat("IQ2_XXS", 0.880f); }
    TEST_F(CPUNativeQuantisedGemvTest, IQ1_S_SmallMatrix) { smokeTestFormat("IQ1_S", 0.800f); }
    TEST_F(CPUNativeQuantisedGemvTest, IQ1_M_SmallMatrix) { smokeTestFormat("IQ1_M", 0.800f); }
    TEST_F(CPUNativeQuantisedGemvTest, MXFP4_SmallMatrix) { smokeTestFormat("MXFP4", 0.985f); }
    TEST_F(CPUNativeQuantisedGemvTest, Q8_0_SmallMatrix) { smokeTestFormat("Q8_0", 0.999f); }
    TEST_F(CPUNativeQuantisedGemvTest, Q8_1_SmallMatrix) { smokeTestFormat("Q8_1", 0.999f); }

    /**
     * @brief Prove the complete alpha/beta/bias contract uses one grouped product.
     *
     * A historical general-epilogue branch allocated one output row and replayed
     * M independent GEMVs. Besides being uneconomical, beta=0 accidentally added
     * the product to stale destination bytes. This all-format regression compares
     * the native grouped result with an explicitly constructed epilogue and uses
     * both decode and grouped row counts so row replay cannot return unnoticed.
     */
    TEST_F(CPUNativeQuantisedGemvTest, GeneralEpilogue_AllFormatsMatchesGroupedProduct)
    {
        constexpr int N = 64;
        constexpr int K = 256;
        constexpr float alpha = -0.75f;
        constexpr float beta = 0.25f;
        constexpr std::array<int, 4> row_counts = {1, 2, 4, 17};

        for (const auto &format : ALL_FORMATS)
        {
            auto weights = createWeightsForFormat(format.name, N, K);
            ASSERT_NE(weights, nullptr) << format.name;
            CPUNativeQuantisedGemmKernel kernel(weights.get());
            ASSERT_TRUE(kernel.isValid()) << format.name;

            FP32Tensor bias({static_cast<size_t>(N)});
            for (int column = 0; column < N; ++column)
                bias.mutable_data()[column] =
                    static_cast<float>((column % 11) - 5) * 0.03125f;

            for (int M : row_counts)
            {
                FP32Tensor input(
                    {static_cast<size_t>(M), static_cast<size_t>(K)});
                for (size_t i = 0; i < input.numel(); ++i)
                    input.mutable_data()[i] =
                        static_cast<float>((static_cast<int>(i % 29) - 14)) /
                        16.0f;

                FP32Tensor product(
                    {static_cast<size_t>(M), static_cast<size_t>(N)});
                auto requirements = kernel.getWorkspaceRequirements(M, N, K);
                kernel.appendOutputAccumulationWorkspaceRequirements(requirements, M, N);
                CPUProjectionTestWorkspace workspace(M, K, requirements);
                ASSERT_TRUE(kernel.multiply_tensor(
                    &input, &product, M, N, K,
                    true, 1.0f, 0.0f, nullptr, nullptr, -1, workspace.get()));

                FP32Tensor actual(
                    {static_cast<size_t>(M), static_cast<size_t>(N)});
                std::vector<float> prior(actual.numel());
                std::vector<float> expected(actual.numel());
                for (size_t i = 0; i < actual.numel(); ++i)
                {
                    prior[i] =
                        static_cast<float>((static_cast<int>(i % 17) - 8)) /
                        32.0f;
                    actual.mutable_data()[i] = prior[i];
                    // Canonical epilogue: fma(alpha, product, round(beta*prior)),
                    // then the separately rounded bias pass.
                    volatile float scaled_prior = beta * prior[i];
                    expected[i] =
                        std::fma(alpha, product.data()[i], scaled_prior) +
                        bias.data()[i % static_cast<size_t>(N)];
                }

                ASSERT_TRUE(kernel.multiply_tensor(
                    &input, &actual, M, N, K,
                    true, alpha, beta, &bias, nullptr, -1, workspace.get()));
                expectBitwiseEqualFloatRows(
                    "CPU NativeQuantised general epilogue " + format.name +
                        " M=" + std::to_string(M),
                    actual.data(),
                    expected.data(),
                    actual.numel(),
                    static_cast<size_t>(N));
            }
        }
    }

    /**
     * @brief Reject invalid fusion contracts without executing a hidden fallback.
     *
     * The NativeQuantised anchor owns one quantize-once grouped operation. A foreign
     * kernel in that bundle cannot be reconstructed as individual projections,
     * and an oversized descriptor set cannot be silently truncated. Both are
     * fatal contract misses for the calling stage.
     */
    TEST_F(CPUNativeQuantisedGemvTest, FusedProjectionRejectsInvalidBundleWithoutReplay)
    {
        class CountingForeignGemm final : public ITensorGemm
        {
        public:
            bool supports_device(int device_idx) const override
            {
                return device_idx == -1;
            }

            bool multiply_tensor(
                const TensorBase *, TensorBase *,
                int, int, int,
                bool, float, float,
                const TensorBase *,
                const IMPIContext *,
                int,
                DeviceWorkspaceManager *,
                int) override
            {
                ++calls;
                return true;
            }

            int calls = 0;
        };

        constexpr int M = 2;
        constexpr int N = 64;
        constexpr int K = 256;
        auto weights = createWeightsForFormat("Q4_K", N, K);
        ASSERT_NE(weights, nullptr);
        CPUNativeQuantisedGemmKernel anchor(weights.get());
        ASSERT_TRUE(anchor.isValid());
        CountingForeignGemm foreign;
        FP32Tensor input({static_cast<size_t>(M), static_cast<size_t>(K)});
        FP32Tensor output({static_cast<size_t>(M), static_cast<size_t>(N)});
        std::fill_n(output.mutable_data(),output.numel(),-917.25f);
        const std::vector<float> unchanged(output.data(),output.data()+output.numel());

        std::vector<ITensorGemm::TensorProjectionDesc> mixed = {
            {&foreign, &output, N, nullptr, "foreign"}};
        EXPECT_FALSE(foreign.multiply_fused_tensor(&input, mixed, M, K));
        EXPECT_EQ(foreign.calls, 0)
            << "The ITensorGemm default must reject fusion instead of replaying projections";
        EXPECT_FALSE(anchor.multiply_fused_tensor(&input, mixed, M, K));
        EXPECT_EQ(foreign.calls, 0)
            << "A rejected fused contract must not replay the foreign kernel";

        EXPECT_EQ(std::memcmp(output.data(),unchanged.data(),output.size_bytes()),0);

        // Planning/execution share this code-owned capacity. Seventeen members
        // are now valid after routed-expert bundles grew, so that historical
        // literal incorrectly reached the legitimate workspace admission gate.
        constexpr size_t oversized_count=static_cast<size_t>(NativeQuantisedFusedRowsPlan::capacity)+1;
        std::vector<ITensorGemm::TensorProjectionDesc> oversized;
        oversized.reserve(oversized_count);
        for (size_t i = 0; i < oversized_count; ++i)
            oversized.emplace_back(&anchor, &output, N, nullptr, "oversized");
        EXPECT_FALSE(anchor.multiply_fused_tensor(&input, oversized, M, K));
        EXPECT_EQ(std::memcmp(output.data(),unchanged.data(),output.size_bytes()),0);
        EXPECT_EQ(foreign.calls,0);
    }

    TEST_F(CPUNativeQuantisedGemvTest, MTP_SmallM_FusedProjection_AllFormats)
    {
        const int K = 256;
        const auto &verifier_rows = kGroupedVerifierRuntimeRows;
        const int N0 = 384;
        const int N1 = 256;

        setenv("LLAMINAR_PERF_STATS_JSON", "/tmp/llaminar_cpu_native_quantised_mtp_smallm.json", 1);
        PerfStatsCollector::reset();

        for (const auto &fmt : ALL_FORMATS)
        {
            auto weights0 = createWeightsForFormat(fmt.name, N0, K);
            auto weights1 = createWeightsForFormat(fmt.name, N1, K);
            ASSERT_NE(weights0, nullptr) << "Failed to create " << fmt.name << " first projection";
            ASSERT_NE(weights1, nullptr) << "Failed to create " << fmt.name << " second projection";

            CPUNativeQuantisedGemmKernel kernel0(weights0.get());
            CPUNativeQuantisedGemmKernel kernel1(weights1.get());
            ASSERT_TRUE(kernel0.isValid()) << fmt.name << " first projection failed to pack";
            ASSERT_TRUE(kernel1.isValid()) << fmt.name << " second projection failed to pack";

            for (int M : verifier_rows)
            {
                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)}, -1.0f, 1.0f,
                    static_cast<uint32_t>(1000 + M + K + N0 + fmt.name.size()));
                ASSERT_NE(input, nullptr);

                FP32Tensor fused0({static_cast<size_t>(M), static_cast<size_t>(N0)});
                FP32Tensor fused1({static_cast<size_t>(M), static_cast<size_t>(N1)});
                FP32Tensor separate0({static_cast<size_t>(M), static_cast<size_t>(N0)});
                FP32Tensor separate1({static_cast<size_t>(M), static_cast<size_t>(N1)});

                std::vector<ITensorGemm::TensorProjectionDesc> projections = {
                    {&kernel0, &fused0, N0, nullptr, "mtp_proj0"},
                    {&kernel1, &fused1, N1, nullptr, "mtp_proj1"}};

                CPUProjectionTestWorkspace workspace(M, K, cpuProjectionTestRequirements(M, {&kernel0, &kernel1}));
                ASSERT_TRUE(kernel0.multiply_fused_tensor(input.get(), projections, M, K, nullptr, workspace.get()))
                    << fmt.name << " fused projection failed at M=" << M;
                ASSERT_TRUE(kernel0.multiply_tensor(input.get(), &separate0, M, N0, K,
                    true, 1.f, 0.f, nullptr, nullptr, -1, workspace.get()))
                    << fmt.name << " separate projection 0 failed at M=" << M;
                ASSERT_TRUE(kernel1.multiply_tensor(input.get(), &separate1, M, N1, K,
                    true, 1.f, 0.f, nullptr, nullptr, -1, workspace.get()))
                    << fmt.name << " separate projection 1 failed at M=" << M;

                const size_t count0 = static_cast<size_t>(M) * N0;
                const size_t count1 = static_cast<size_t>(M) * N1;
                const float cos0 = cosineSimilarity(fused0.data(), separate0.data(), count0);
                const float cos1 = cosineSimilarity(fused1.data(), separate1.data(), count1);
                const float err0 = maxAbsError(fused0.data(), separate0.data(), count0);
                const float err1 = maxAbsError(fused1.data(), separate1.data(), count1);

                EXPECT_GE(cos0, 0.9999f)
                    << fmt.name << " projection 0 fused/separate mismatch at M=" << M
                    << " max_err=" << err0;
                EXPECT_GE(cos1, 0.9999f)
                    << fmt.name << " projection 1 fused/separate mismatch at M=" << M
                    << " max_err=" << err1;
                EXPECT_LE(err0, 1e-4f)
                    << fmt.name << " projection 0 fused/separate max error at M=" << M;
                EXPECT_LE(err1, 1e-4f)
                    << fmt.name << " projection 1 fused/separate max error at M=" << M;
            }
        }

        const auto records = PerfStatsCollector::snapshot({"kernel.cpu_native_quantised_small_m_fused_projection_calls"});
        uint64_t total_count = 0;
        for (const auto &record : records)
            total_count += record.count;
        EXPECT_EQ(total_count, ALL_FORMATS.size() * verifier_rows.size())
            << "Every format and canonical runtime M should use the CPU fused projection route";
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }

    TEST_F(CPUNativeQuantisedGemvTest, MTP_SmallM_AllFormatsMatchSerialDecodeRows)
    {
        const int K = 256;
        const int N0 = 384;
        const int N1 = 320;
        const auto &verifier_rows = kGroupedVerifierRuntimeRows;

        setenv("LLAMINAR_PERF_STATS_JSON", "/tmp/llaminar_cpu_native_quantised_grouped_verifier.json", 1);
        PerfStatsCollector::reset();

        /*
         * A full format cross-product only repeats the descriptor scheduler:
         * each projection is independently type-erased after validation. Pair
         * every format with its successor instead. The cyclic pairing places
         * every codebook in both descriptor positions while leaving enough
         * budget to certify every runtime M contiguously.
         */
        for (size_t format_index = 0; format_index < ALL_FORMATS.size(); ++format_index)
        {
            const auto &fmt0 = ALL_FORMATS[format_index];
            const auto &fmt1 = ALL_FORMATS[(format_index + 1) % ALL_FORMATS.size()];
            SCOPED_TRACE(fmt0.name + std::string("_proj0/") + fmt1.name + "_proj1");

            auto weights0 = createWeightsForFormat(fmt0.name, N0, K);
            auto weights1 = createWeightsForFormat(fmt1.name, N1, K);
            ASSERT_NE(weights0, nullptr) << "Failed to create " << fmt0.name << " weights";
            ASSERT_NE(weights1, nullptr) << "Failed to create " << fmt1.name << " weights";

            CPUNativeQuantisedGemmKernel kernel0(weights0.get());
            CPUNativeQuantisedGemmKernel kernel1(weights1.get());
            ASSERT_TRUE(kernel0.isValid()) << fmt0.name << " failed to pack";
            ASSERT_TRUE(kernel1.isValid()) << fmt1.name << " failed to pack";

            for (int M : verifier_rows)
            {
                SCOPED_TRACE(std::string("M=") + std::to_string(M));
                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)}, -1.0f, 1.0f,
                    static_cast<uint32_t>(1700 + M + format_index * 257));
                ASSERT_NE(input, nullptr);

                FP32Tensor batched0({static_cast<size_t>(M), static_cast<size_t>(N0)});
                FP32Tensor batched1({static_cast<size_t>(M), static_cast<size_t>(N1)});
                std::vector<ITensorGemm::TensorProjectionDesc> projections = {
                    {&kernel0, &batched0, N0, nullptr, "mtp_verifier_projection0"},
                    {&kernel1, &batched1, N1, nullptr, "mtp_verifier_projection1"}};
                CPUProjectionTestWorkspace workspace(M, K, cpuProjectionTestRequirements(M, {&kernel0, &kernel1}));
                ASSERT_TRUE(kernel0.multiply_fused_verifier_rows_decode_equivalent(
                    input.get(), projections, M, K, nullptr, workspace.get()))
                    << fmt0.name << "/" << fmt1.name
                    << " grouped verifier GEMM hook failed at M=" << M;

                std::vector<float> serial0(
                    static_cast<size_t>(M) * static_cast<size_t>(N0),
                    0.0f);
                std::vector<float> serial1(
                    static_cast<size_t>(M) * static_cast<size_t>(N1),
                    0.0f);
                for (int row = 0; row < M; ++row)
                {
                    ASSERT_TRUE(multiplyViaTensor(
                        kernel0,
                        input->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                        serial0.data() + static_cast<size_t>(row) * static_cast<size_t>(N0),
                        1,
                        N0,
                        K))
                        << fmt0.name << " serial decode GEMV failed at M=" << M
                        << " row=" << row;
                    ASSERT_TRUE(multiplyViaTensor(
                        kernel1,
                        input->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                        serial1.data() + static_cast<size_t>(row) * static_cast<size_t>(N1),
                        1,
                        N1,
                        K))
                        << fmt1.name << " serial decode GEMV failed at M=" << M
                        << " row=" << row;
                }

                expectBitwiseEqualFloatRows(
                    fmt0.name + std::string("/") + fmt1.name +
                        " CPU grouped verifier projection0 M=" + std::to_string(M),
                    batched0.data(),
                    serial0.data(),
                    serial0.size(),
                    static_cast<size_t>(N0));
                expectBitwiseEqualFloatRows(
                    fmt0.name + std::string("/") + fmt1.name +
                        " CPU grouped verifier projection1 M=" + std::to_string(M),
                    batched1.data(),
                    serial1.data(),
                    serial1.size(),
                    static_cast<size_t>(N1));
            }
        }

        const auto records = PerfStatsCollector::snapshot({
            "kernel.cpu_native_quantised_fused_grouped_verifier_projection_calls",
            "kernel.cpu_native_quantised_grouped_verifier_projection_calls",
            "kernel.cpu_native_quantised_fused_verifier_rows_projection_launch"});
        uint64_t fused_grouped_verifier_calls = 0;
        uint64_t per_projection_grouped_calls = 0;
        uint64_t layer_global_projection_launches = 0;
        for (const auto &record : records)
        {
            if (record.domain == "kernel" &&
                record.name == "cpu_native_quantised_fused_grouped_verifier_projection_calls" &&
                record.kind == PerfStatRecord::Kind::Counter)
            {
                EXPECT_EQ(record.tags.at("k"), std::to_string(K));
                EXPECT_EQ(record.tags.at("projections"), "2");
                const int m_tag = std::stoi(record.tags.at("m"));
                EXPECT_NE(
                    std::find(
                        verifier_rows.begin(), verifier_rows.end(), m_tag),
                    verifier_rows.end());
                fused_grouped_verifier_calls += record.count;
            }
            if (record.domain == "kernel" &&
                record.name == "cpu_native_quantised_grouped_verifier_projection_calls" &&
                record.kind == PerfStatRecord::Kind::Counter)
            {
                per_projection_grouped_calls += record.count;
            }
            if (record.domain == "kernel" &&
                record.name ==
                    "cpu_native_quantised_fused_verifier_rows_projection_launch" &&
                record.kind == PerfStatRecord::Kind::Counter)
            {
                EXPECT_EQ(record.tags.at("k"), std::to_string(K));
                EXPECT_EQ(record.tags.at("bundle_scheduler"),
                          "layer_global_full_k");
                EXPECT_EQ(record.tags.at("reduction_tasks"), "0");
                EXPECT_GT(std::stoll(record.tags.at("producer_tasks")), 0);
                EXPECT_GT(std::stoi(record.tags.at("n_block_chunks")), 0);

                const std::string &route = record.tags.at("route");
                const std::string &task_grid = record.tags.at("task_grid");
                const int row_tile =
                    std::stoi(record.tags.at("physical_row_tile"));
                if (route.rfind("grouped_neon_", 0) == 0)
                {
                    // ARM native shared-row tiles (two or four physical rows).
                    // An I8MM build must prove its automatic row-pair SMMLA ran.
                    const std::string family =
                        LLAMINAR_COMPILED_WITH_NEON_I8MM && activeISALevel() == ISALevel::NEONDotProd
                        ? "grouped_neon_i8mm_" : "grouped_neon_full_k_";
                    EXPECT_EQ(task_grid, "row_tile_n_block");
                    EXPECT_EQ(route, family + (row_tile == 2 ? "pair_rows" : "four_rows"));
                    EXPECT_EQ(record.tags.at("isa"),
                              family == "grouped_neon_i8mm_" ? "NEON_I8MM"
                              : activeISALevel() == ISALevel::NEONDotProd ? "NEON_DOTPROD" : "NEON");
                    EXPECT_TRUE(row_tile == 2 || row_tile == 4) << row_tile;
                }
                else if (route == "grouped_full_k_row_chunk_grid")
                {
                    EXPECT_EQ(task_grid, "row_n_chunk");
                    EXPECT_EQ(row_tile, 1);
                    EXPECT_EQ(record.tags.at("n_block_chunks"), "1");
                }
                else if (route == "grouped_full_k_two_row_n_major")
                {
                    EXPECT_EQ(task_grid, "n_block_all_rows");
                    EXPECT_EQ(row_tile, 2);
                }
                else if (route == "grouped_full_k_wide_rows")
                {
                    EXPECT_EQ(task_grid, "row_tile_n_block");
                    EXPECT_EQ(row_tile, 4);
                }
                else
                {
                    EXPECT_EQ(route, "grouped_full_k_pair_grid");
                    EXPECT_EQ(task_grid, "row_tile_n_block");
                    EXPECT_EQ(row_tile, 2);
                }
                layer_global_projection_launches += record.count;
            }
        }
        EXPECT_EQ(
            fused_grouped_verifier_calls,
            ALL_FORMATS.size() * verifier_rows.size())
            << "Every CPU NativeQuantised mixed-format projection bundle and certified runtime-M "
               "shape must enter the fused grouped verifier path";
        EXPECT_EQ(per_projection_grouped_calls, 0u)
            << "Mixed-format CPU verifier bundles must not quietly drop to the "
               "per-projection grouped route";
        EXPECT_EQ(
            layer_global_projection_launches,
            2u * ALL_FORMATS.size() * verifier_rows.size())
            << "Every full-K projection in the all-format verifier sweep must "
               "execute under the one-region layer-global scheduler";
        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }

#if !defined(__aarch64__)
    // Forces or inspects x86 schedules/telemetry; ARM native rows are covered by the NEON gates.
    /**
     * @test Prove every forceable full-K fused task grid is serial-row exact.
     *
     * Generated dispatch may select any physical grouped schedule admitted by
     * the candidate registry. Testing only today's Auto winners would leave a
     * latent correctness hole whenever a replacement corpus chose a different
     * N-major or row-tile geometry. This matrix therefore forces every full-K
     * family over every codebook and every canonical grouped runtime M. Two
     * differently shaped, cyclically mixed-format projections share one null
     * descriptor input, exactly as the production quantize-once bundle does.
     *
     * Each result is compared byte-for-byte with independent production M=1
     * rows. PerfStats additionally proves that the requested policy, physical
     * row tile, N-block width, task coordinate system, and layer-global bundle
     * scheduler all agree; a nominal candidate alias cannot satisfy the test.
     */
    TEST_F(
        CPUNativeQuantisedGemvTest,
        MTP_FusedFullKForcedPoliciesAllFormatsRuntimeMMatchSerialDecodeRows)
    {
        constexpr int K = 256;
        constexpr int N0 = 1024;
        constexpr int N1 = 960;
        constexpr std::array<VerifierRowsPolicy, 8> policies = {{
            VerifierRowsPolicy::Pairwise,
            VerifierRowsPolicy::FullKRowChunkGrid,
            VerifierRowsPolicy::FullKTwoRowNbc1,
            VerifierRowsPolicy::FullKTwoRowNbc2,
            VerifierRowsPolicy::FullKTwoRowPairGridNbc1,
            VerifierRowsPolicy::FullKTwoRowPairGridNbc2,
            VerifierRowsPolicy::FullKTwoRowPairGridNbc4,
            VerifierRowsPolicy::FullKTwoRowPairGridNbc8,
        }};
        const auto &verifier_rows = kGroupedVerifierRuntimeRows;

        /*
         * Eight workers exercise real task distribution while keeping this
         * exhaustive policy matrix independent of the developer machine's
         * socket width. Thread-totality is certified separately.
         */
        ScopedOMPThreadCount thread_scope(8);
        setenv(
            "LLAMINAR_PERF_STATS_JSON",
            "/tmp/llaminar_cpu_native_quantised_forced_full_k_fused.json",
            1);
        PerfStatsCollector::reset();

        uint64_t expected_projection_launches = 0;
        for (size_t format_index = 0;
             format_index < ALL_FORMATS.size();
             ++format_index)
        {
            const auto &fmt0 = ALL_FORMATS[format_index];
            const auto &fmt1 =
                ALL_FORMATS[(format_index + 1) % ALL_FORMATS.size()];
            SCOPED_TRACE(fmt0.name + std::string("/") + fmt1.name);

            auto weights0 = createWeightsForFormat(fmt0.name, N0, K);
            auto weights1 = createWeightsForFormat(fmt1.name, N1, K);
            ASSERT_NE(weights0, nullptr);
            ASSERT_NE(weights1, nullptr);
            CPUNativeQuantisedGemmKernel kernel0(weights0.get());
            CPUNativeQuantisedGemmKernel kernel1(weights1.get());
            ASSERT_TRUE(kernel0.isValid());
            ASSERT_TRUE(kernel1.isValid());
            const auto &packed0 = kernel0.packedWeights();
            const auto &packed1 = kernel1.packedWeights();
            ASSERT_EQ(packed0.blocks_per_row, packed1.blocks_per_row);

            for (const int M : verifier_rows)
            {
                SCOPED_TRACE(std::string("M=") + std::to_string(M));
                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)},
                    -1.0f,
                    1.0f,
                    static_cast<uint32_t>(
                        0xF011u + format_index * 977u + M * 131u));
                ASSERT_NE(input, nullptr);

                std::vector<Q8_1Block> quantized_rows(
                    static_cast<size_t>(M) * packed0.blocks_per_row);
                quantize_activations_to_q8_1(
                    input->data(),
                    quantized_rows.data(),
                    M,
                    K,
                    packed0.blocks_per_row);
                std::vector<float> serial0(
                    static_cast<size_t>(M) * N0, 0.0f);
                std::vector<float> serial1(
                    static_cast<size_t>(M) * N1, 0.0f);
                for (int row = 0; row < M; ++row)
                {
                    const Q8_1Block *row_input =
                        quantized_rows.data() +
                        static_cast<size_t>(row) * packed0.blocks_per_row;
                    gemv_native_quantised_preq(
                        packed0,
                        row_input,
                        serial0.data() + static_cast<size_t>(row) * N0, llaminar2::test::NativeQuantisedTestPartialStorage(packed0, 1).span());
                    gemv_native_quantised_preq(
                        packed1,
                        row_input,
                        serial1.data() + static_cast<size_t>(row) * N1, llaminar2::test::NativeQuantisedTestPartialStorage(packed1, 1).span());
                }

                for (const VerifierRowsPolicy policy : policies)
                {
                    SCOPED_TRACE(
                        std::string("policy=") +
                        verifierRowsPolicyName(policy));
                    std::vector<float> grouped0(
                        static_cast<size_t>(M) * N0, 0.0f);
                    std::vector<float> grouped1(
                        static_cast<size_t>(M) * N1, 0.0f);
                    std::array<FusedVerifierRowsDesc, 2> descriptors = {{
                        {
                            .packed = &packed0,
                            .output = grouped0.data(),
                            .bias = nullptr,
                            .N = N0,
                            .ldc = N0,
                            .rows = M,
                            .input = nullptr,
                            .decode_schedule = DecodeSchedulePolicy::Auto,
                            .verifier_schedule = policy,
                        },
                        {
                            .packed = &packed1,
                            .output = grouped1.data(),
                            .bias = nullptr,
                            .N = N1,
                            .ldc = N1,
                            .rows = M,
                            .input = nullptr,
                            .decode_schedule = DecodeSchedulePolicy::Auto,
                            .verifier_schedule = policy,
                        },
                    }};
                    ASSERT_TRUE(gemm_native_quantised_fused_verifier_rows_preq(
                        quantized_rows.data(),
                        descriptors.data(),
                        llaminar2::test::NativeQuantisedTestPartialStorage(descriptors.data(), descriptors.size(), M).span(),
                        static_cast<int>(descriptors.size()),
                        M,
                        packed0.blocks_per_row));
                    expected_projection_launches += descriptors.size();

                    expectBitwiseEqualFloatRows(
                        fmt0.name + " forced " +
                            verifierRowsPolicyName(policy) + " M=" +
                            std::to_string(M),
                        grouped0.data(),
                        serial0.data(),
                        grouped0.size(),
                        N0);
                    expectBitwiseEqualFloatRows(
                        fmt1.name + " forced " +
                            verifierRowsPolicyName(policy) + " M=" +
                            std::to_string(M),
                        grouped1.data(),
                        serial1.data(),
                        grouped1.size(),
                        N1);
                }

#if LLAMINAR_COMPILED_WITH_AVX512
                if (activeISALevel() >= ISALevel::AVX512 && M >= 3)
                {
                    constexpr VerifierRowsPolicy policy =
                        VerifierRowsPolicy::WideRows;
                    std::vector<float> grouped0(
                        static_cast<size_t>(M) * N0, 0.0f);
                    std::vector<float> grouped1(
                        static_cast<size_t>(M) * N1, 0.0f);
                    std::array<FusedVerifierRowsDesc, 2> descriptors = {{
                        {
                            .packed = &packed0,
                            .output = grouped0.data(),
                            .N = N0,
                            .ldc = N0,
                            .rows = M,
                            .verifier_schedule = policy,
                        },
                        {
                            .packed = &packed1,
                            .output = grouped1.data(),
                            .N = N1,
                            .ldc = N1,
                            .rows = M,
                            .verifier_schedule = policy,
                        },
                    }};
                    ASSERT_TRUE(gemm_native_quantised_fused_verifier_rows_preq(
                        quantized_rows.data(),
                        descriptors.data(),
                        llaminar2::test::NativeQuantisedTestPartialStorage(descriptors.data(), descriptors.size(), M).span(),
                        static_cast<int>(descriptors.size()),
                        M,
                        packed0.blocks_per_row));
                    expected_projection_launches += descriptors.size();
                    expectBitwiseEqualFloatRows(
                        fmt0.name + " forced WideRows M=" +
                            std::to_string(M),
                        grouped0.data(),
                        serial0.data(),
                        grouped0.size(),
                        N0);
                    expectBitwiseEqualFloatRows(
                        fmt1.name + " forced WideRows M=" +
                            std::to_string(M),
                        grouped1.data(),
                        serial1.data(),
                        grouped1.size(),
                        N1);
                }
#endif
            }
        }

        uint64_t observed_projection_launches = 0;
        for (const auto &record : PerfStatsCollector::snapshot(
                 {"kernel.cpu_native_quantised_fused_verifier_rows_projection_launch"}))
        {
            ASSERT_EQ(record.domain, "kernel");
            ASSERT_EQ(
                record.name,
                "cpu_native_quantised_fused_verifier_rows_projection_launch");
            ASSERT_EQ(record.kind, PerfStatRecord::Kind::Counter);
            EXPECT_EQ(record.tags.at("bundle_scheduler"),
                      "layer_global_full_k");
            EXPECT_LE(std::stoi(record.tags.at("k_tiles")), 1)
                << "Both legacy full-K identities (0 and 1) must remain on "
                   "the layer-global scheduler";
            EXPECT_EQ(record.tags.at("reduction_tasks"), "0");
            EXPECT_GT(std::stoi(record.tags.at("ambient_n_block_chunks")), 0);
            EXPECT_GT(std::stoi(record.tags.at("n_block_chunks")), 0);
            EXPECT_GT(std::stoll(record.tags.at("producer_tasks")), 0);

            const std::string &policy =
                record.tags.at("requested_verifier_policy");
            const std::string &route = record.tags.at("route");
            const std::string &task_grid = record.tags.at("task_grid");
            const int row_tile =
                std::stoi(record.tags.at("physical_row_tile"));
            if (policy == "FullKRowChunkGrid")
            {
                EXPECT_EQ(route, "grouped_full_k_row_chunk_grid");
                EXPECT_EQ(task_grid, "row_n_chunk");
                EXPECT_EQ(row_tile, 1);
                EXPECT_EQ(record.tags.at("n_block_chunks"), "1");
            }
            else if (policy == "FullKTwoRowNbc1" ||
                     policy == "FullKTwoRowNbc2")
            {
                EXPECT_EQ(route, "grouped_full_k_two_row_n_major");
                EXPECT_EQ(task_grid, "n_block_all_rows");
                EXPECT_EQ(row_tile, 2);
            }
            else
            {
                EXPECT_TRUE(
                    policy == "Pairwise" || policy == "WideRows" ||
                    policy.find("FullKTwoRowPairGridNbc") == 0);
                EXPECT_EQ(
                    route,
                    policy == "WideRows"
                        ? "grouped_full_k_wide_rows"
                        : "grouped_full_k_pair_grid");
                EXPECT_EQ(task_grid, "row_tile_n_block");
                EXPECT_EQ(row_tile, policy == "WideRows" ? 4 : 2);
            }
            observed_projection_launches += record.count;
        }
        EXPECT_EQ(observed_projection_launches, expected_projection_launches);

        // Prove the optimized physical assignment ran. An all-format byte
        // match alone would not detect reverting to cache-defeating striping.
        std::set<int> workshare_chunks;
        uint64_t bundle_launches = 0;
        for (const auto &record : PerfStatsCollector::snapshot(
                 {"kernel.cpu_native_quantised_fused_full_k_workshare"}))
        {
            const int chunk = std::stoi(record.tags.at("task_chunk"));
            const int shared = std::stoi(record.tags.at("shared_weight_tasks"));
            const int tasks = std::stoi(record.tags.at("parallel_tasks"));
            const int threads = std::stoi(record.tags.at("threads"));
            EXPECT_GE(chunk, 1);
            EXPECT_LE(chunk, shared);
            EXPECT_GE((tasks + chunk - 1) / chunk, std::min(tasks, threads));
            workshare_chunks.insert(chunk);
            bundle_launches += record.count;
        }
        EXPECT_EQ(bundle_launches * 2, expected_projection_launches);
        EXPECT_TRUE(workshare_chunks.contains(1));
        ASSERT_FALSE(workshare_chunks.empty());
        EXPECT_GT(*workshare_chunks.rbegin(), 1);

        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }
#endif // x86 NativeQuantised scheduler contract

    /**
     * @test Prove a replicated MTP head matches uneven serial TP shards.
     *
     * Mirrored terminal-head ownership removes the tiny logits allgather by
     * keeping the complete weight and output on every rank. That ownership
     * change must not alter the generated launch policy or the K-reduction tree
     * used by the ordinary vocabulary-sharded serial oracle. For every CPU
     * NativeQuantised codebook, this regression executes the real full-width M=1 and
     * grouped-verifier entry points inside an output-partition equivalence scope,
     * then compares each output byte with three independently packed TP=3
     * kernels. N=512 deliberately produces 171/171/170 columns, proving every
     * codebook accepts a shorter final partition without changing arithmetic.
     */
    TEST_F(CPUNativeQuantisedGemvTest,
           MirroredMTPHeadAllFormatsMatchUnevenTP3SerialShards)
    {
        constexpr int N = 512;
        constexpr int serial_partition_n = 171;
        constexpr int tail_partition_n = 170;
        constexpr int K = 256;
        constexpr std::array<int, 5> row_counts = {1, 2, 4, 8, 16};
        ScopedOMPThreadCount thread_scope(1);

        setenv(
            "LLAMINAR_PERF_STATS_JSON",
            "/tmp/llaminar_cpu_native_quantised_mirrored_mtp_head.json",
            1);
        PerfStatsCollector::reset();

        for (size_t format_index = 0;
             format_index < ALL_FORMATS.size();
             ++format_index)
        {
            const auto &format = ALL_FORMATS[format_index];
            SCOPED_TRACE(format.name);
            auto weights = createWeightsForFormat(format.name, N, K);
            ASSERT_NE(weights, nullptr) << format.name;

            CPUNativeQuantisedGemmKernel mirrored_kernel(weights.get());
            CPUNativeQuantisedGemmKernel shard0_kernel(
                weights.get(), 0, serial_partition_n);
            CPUNativeQuantisedGemmKernel shard1_kernel(
                weights.get(), serial_partition_n, 2 * serial_partition_n);
            CPUNativeQuantisedGemmKernel shard2_kernel(
                weights.get(), 2 * serial_partition_n, N);
            ASSERT_TRUE(mirrored_kernel.isValid()) << format.name;
            ASSERT_TRUE(shard0_kernel.isValid()) << format.name;
            ASSERT_TRUE(shard1_kernel.isValid()) << format.name;
            ASSERT_TRUE(shard2_kernel.isValid()) << format.name;

            for (const int M : row_counts)
            {
                SCOPED_TRACE(std::string("M=") + std::to_string(M));
                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)},
                    -1.0f,
                    1.0f,
                    static_cast<uint32_t>(
                        0xA500u + format_index * 193u + M * 17u));
                ASSERT_NE(input, nullptr);

                FP32Tensor mirrored_output(
                    {static_cast<size_t>(M), static_cast<size_t>(N)});
                auto requirements = cpuProjectionTestRequirements(M, {&shard0_kernel, &shard1_kernel, &shard2_kernel});
                {
                    const auto scope = mirrored_kernel.beginOutputPartitionEquivalenceScope(N, serial_partition_n);
                    requirements.merge(mirrored_kernel.getWorkspaceRequirements(M));
                }
                CPUProjectionTestWorkspace workspace(M, K, requirements);
                FP32Tensor shard0_output(
                    {static_cast<size_t>(M),
                     static_cast<size_t>(serial_partition_n)});
                FP32Tensor shard1_output(
                    {static_cast<size_t>(M),
                     static_cast<size_t>(serial_partition_n)});
                FP32Tensor shard2_output(
                    {static_cast<size_t>(M),
                     static_cast<size_t>(tail_partition_n)});

                {
                    auto partition_scope =
                        mirrored_kernel.beginOutputPartitionEquivalenceScope(
                            N, serial_partition_n);
                    ASSERT_NE(partition_scope, nullptr);
                    EXPECT_EQ(
                        cpuNativeQuantisedSerialOutputPartitionN(),
                        serial_partition_n);

                    if (M == 1)
                    {
                        ASSERT_TRUE(mirrored_kernel.multiply_tensor(
                            input.get(), &mirrored_output, M, N, K,
                            true, 1.f, 0.f, nullptr, nullptr, -1, workspace.get()));
                    }
                    else
                    {
                        std::vector<ITensorGemm::TensorProjectionDesc>
                            mirrored_projection = {{
                                &mirrored_kernel,
                                &mirrored_output,
                                N,
                                nullptr,
                                "mirrored_mtp_lm_head"}};
                        ASSERT_TRUE(
                            mirrored_kernel
                                .multiply_fused_verifier_rows_decode_equivalent(
                                    input.get(),
                                    mirrored_projection,
                                    M,
                                    K, nullptr, workspace.get()));
                    }
                }
                EXPECT_EQ(cpuNativeQuantisedSerialOutputPartitionN(), 0)
                    << "The serial-partition policy must not escape its LM-head transaction";

                auto execute_shard = [&](CPUNativeQuantisedGemmKernel &kernel,
                                         FP32Tensor &output,
                                         int shard_width,
                                         const char *name)
                {
                    if (M == 1)
                    {
                        return kernel.multiply_tensor(
                            input.get(),
                            &output,
                            M,
                            shard_width,
                            K, true, 1.f, 0.f, nullptr, nullptr, -1, workspace.get());
                    }
                    std::vector<ITensorGemm::TensorProjectionDesc> projection = {{
                        &kernel,
                        &output,
                        shard_width,
                        nullptr,
                        name}};
                    return kernel.multiply_fused_verifier_rows_decode_equivalent(
                        input.get(), projection, M, K, nullptr, workspace.get());
                };
                ASSERT_TRUE(execute_shard(
                    shard0_kernel,
                    shard0_output,
                    serial_partition_n,
                    "serial_tp_shard0"));
                ASSERT_TRUE(execute_shard(
                    shard1_kernel,
                    shard1_output,
                    serial_partition_n,
                    "serial_tp_shard1"));
                ASSERT_TRUE(execute_shard(
                    shard2_kernel,
                    shard2_output,
                    tail_partition_n,
                    "serial_tp_shard2"));

                for (int row = 0; row < M; ++row)
                {
                    const float *const mirrored_row =
                        mirrored_output.data() + static_cast<size_t>(row) * N;
                    const float *const shard0_row =
                        shard0_output.data() +
                        static_cast<size_t>(row) * serial_partition_n;
                    const float *const shard1_row =
                        shard1_output.data() +
                        static_cast<size_t>(row) * serial_partition_n;
                    const float *const shard2_row =
                        shard2_output.data() +
                        static_cast<size_t>(row) * tail_partition_n;
                    EXPECT_EQ(
                        std::memcmp(
                            mirrored_row,
                            shard0_row,
                            static_cast<size_t>(serial_partition_n) *
                                sizeof(float)),
                        0)
                        << format.name << " mirrored shard 0 differs at M="
                        << M << " row=" << row;
                    EXPECT_EQ(
                        std::memcmp(
                            mirrored_row + serial_partition_n,
                            shard1_row,
                            static_cast<size_t>(serial_partition_n) *
                                sizeof(float)),
                        0)
                        << format.name << " mirrored shard 1 differs at M="
                        << M << " row=" << row;
                    EXPECT_EQ(
                        std::memcmp(
                            mirrored_row + 2 * serial_partition_n,
                            shard2_row,
                            static_cast<size_t>(tail_partition_n) *
                                sizeof(float)),
                        0)
                        << format.name << " mirrored tail shard differs at M="
                        << M << " row=" << row;
                }
            }
        }

#if !defined(__aarch64__)
        // x86 decode/verifier launch telemetry; the bytes above are ISA-neutral.
        bool saw_mirrored_decode = false;
        bool saw_mirrored_grouped = false;
        for (const auto &record : PerfStatsCollector::snapshot({
                 "kernel.cpu_native_quantised_decode_launch",
                 "kernel.cpu_native_quantised_verifier_rows_launch"}))
        {
            const auto n = record.tags.find("n");
            const auto policy_n = record.tags.find("policy_n");
            if (n == record.tags.end() ||
                policy_n == record.tags.end() ||
                n->second != std::to_string(N))
            {
                continue;
            }
            EXPECT_EQ(policy_n->second, std::to_string(serial_partition_n));
            saw_mirrored_decode =
                saw_mirrored_decode ||
                record.name == "cpu_native_quantised_decode_launch";
            saw_mirrored_grouped =
                saw_mirrored_grouped ||
                record.name == "cpu_native_quantised_verifier_rows_launch";
        }
        EXPECT_TRUE(saw_mirrored_decode);
        EXPECT_TRUE(saw_mirrored_grouped);
#endif

        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }

#if !defined(__aarch64__)
    // Forces or inspects x86 schedules/telemetry; ARM native rows are covered by the NEON gates.
    /**
     * @test Four-row prefill retains every serial byte and padded-row guard.
     *
     * A wider tile shares decoded weights, never accumulators. Sweep every
     * codebook, row-tail length, non-aligned N, and several physical team sizes.
     * Runtime AVX2 must reject this explicitly AVX-512 schedule rather than
     * silently measuring two pairwise launches under its name.
     */
    TEST_F(CPUNativeQuantisedGemvTest,
           NativeQuantisedPrefillFourRowsAllFormatsMatchSerialRows)
    {
        constexpr int K = 256;
        constexpr int max_rows = 128;
        constexpr float guard = -12345.0f;
        const bool avx512 = activeISALevel() >= ISALevel::AVX512;
        ScopedCPUVNNIEnv full_k("LLAMINAR_CPU_VNNI_K_TILE_BLOCKS", "8");
        auto input = TestTensorFactory::createFP32Random({max_rows, K}, -1.0f, 1.0f, 0x4F52);
        std::vector<Q8_1Block> quantized(max_rows * (K / 32));
        quantize_activations_to_q8_1(input->data(), quantized.data(), max_rows, K, K / 32);
        setenv("LLAMINAR_PERF_STATS_JSON", "1", 1);
        PerfStatsCollector::reset();
        for (const auto &format : ALL_FORMATS)
        for (int n : {65, 1089})
        {
            SCOPED_TRACE(format.name + " N=" + std::to_string(n));
            auto weights = createWeightsForFormat(format.name, n, K);
            CPUNativeQuantisedGemmKernel kernel(weights.get());
            ASSERT_TRUE(kernel.isValid());
            const auto &packed = kernel.packedWeights();
            NativeQuantisedTestPartialStorage scratch(packed, max_rows);
            const int stride = n + 7;
            std::vector<float> serial(max_rows * n);
            std::vector<float> output(max_rows * stride + 64, guard);
            {
                ScopedOMPThreadCount one_worker(1);
                for (int row = 0; row < max_rows; ++row)
                    gemv_native_quantised_preq(packed, quantized.data() + row * (K / 32),
                        serial.data() + row * n, scratch.span());
            }
            for (int workers : {1, 3, 7})
            {
                ScopedOMPThreadCount team(workers);
                for (int rows : {3, 4, 5, 7, 16, 31, max_rows})
                for (int nbc : {1, 4})
                {
                    SCOPED_TRACE("M=" + std::to_string(rows) +
                        " workers=" + std::to_string(workers) + " nbc=" + std::to_string(nbc));
                    const auto run = [&]() {
                        gemm_native_quantised_preq(packed, quantized.data(), output.data(),
                            scratch.span(), rows, stride, ISAPath::AUTO,
                            VerifierRowsPolicy::Pairwise, PrefillSchedulePolicy::FourRowGrid, nbc);
                    };
                    if (!avx512)
                    {
                        EXPECT_THROW(run(), std::invalid_argument);
                        continue;
                    }
                    std::fill(output.begin(), output.end(), guard);
                    run();
                    for (int row = 0; row < rows; ++row)
                    {
                        expectBitwiseEqualFloatRows(format.name, output.data() + row * stride,
                            serial.data() + row * n, n, n);
                        for (int column = n; column < stride; ++column)
                            ASSERT_EQ(output[row * stride + column], guard);
                    }
                    for (size_t i = rows * stride; i < output.size(); ++i)
                        ASSERT_EQ(output[i], guard);
                }
            }
        }
        const auto launches = PerfStatsCollector::snapshot({"kernel.cpu_native_quantised_pair_grid_execution"});
        if (avx512)
        {
            ASSERT_FALSE(launches.empty());
            for (const auto &launch : launches)
            {
                EXPECT_EQ(launch.tags.at("row_tile"), "4");
                const int rows = std::stoi(launch.tags.at("m"));
                const int n = std::stoi(launch.tags.at("n"));
                const int nbc = std::stoi(launch.tags.at("n_block_chunks"));
                EXPECT_EQ(std::stoi(launch.tags.at("parallel_tasks")),
                    ((rows + 3) / 4) * (((n + 63) / 64 + nbc - 1) / nbc));
            }
        }
        else
            EXPECT_TRUE(launches.empty());
        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }
#endif // x86 NativeQuantised scheduler contract

#if !defined(__aarch64__)
    // Forces or inspects x86 schedules/telemetry; ARM native rows are covered by the NEON gates.
    /**
     * @test Prove production full-K prefill candidates are batch invariant.
     *
     * The ordinary M>1 NativeQuantised GEMM is a separate launcher from the
     * dedicated verifier-row kernel. A learned large-M policy may vary N task
     * granularity without changing arithmetic. This sweep forces every
     * reviewed N-block candidate while fixing one full-K tile; the independent
     * cache-tile regression below proves that materialized K boundaries also
     * retain the same per-block FP32 sequence. Both execute the real production
     * launcher and compare every result byte with independent M1 decode rows.
     */
    TEST_F(CPUNativeQuantisedGemvTest,
           NativeQuantisedPrefillFullKAllFormatsRuntimeMMatchesSerialDecode)
    {
        constexpr int N = 1024;
        constexpr int K = 256;
        constexpr std::array<int, 5> n_block_candidates = {1, 2, 4, 8, 16};
        const auto &runtime_rows = kGroupedVerifierRuntimeRows;
        const std::string full_k_blocks = std::to_string(K / 32);

        setenv(
            "LLAMINAR_PERF_STATS_JSON",
            "/tmp/llaminar_cpu_native_quantised_prefill_full_k.json",
            1);
        PerfStatsCollector::reset();

        for (size_t format_index = 0;
             format_index < ALL_FORMATS.size();
             ++format_index)
        {
            const auto &format = ALL_FORMATS[format_index];
            SCOPED_TRACE(format.name);
            auto weights = createWeightsForFormat(format.name, N, K);
            ASSERT_NE(weights, nullptr) << format.name;
            CPUNativeQuantisedGemmKernel kernel(weights.get());
            ASSERT_TRUE(kernel.isValid()) << format.name;
            const auto &packed = kernel.packedWeights();

            for (int M : runtime_rows)
            {
                SCOPED_TRACE(std::string("M=") + std::to_string(M));
                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)},
                    -1.0f,
                    1.0f,
                    static_cast<uint32_t>(
                        0x6A00u + format_index * 977u + M * 131u));
                ASSERT_NE(input, nullptr);

                std::vector<float> serial(
                    static_cast<size_t>(M) * N,
                    0.0f);
                for (int row = 0; row < M; ++row)
                {
                    ASSERT_TRUE(multiplyViaTensor(
                        kernel,
                        input->data() + static_cast<size_t>(row) * K,
                        serial.data() + static_cast<size_t>(row) * N,
                        1,
                        N,
                        K))
                        << format.name << " serial M1 row " << row;
                }

                const int k_blocks = packed.blocks_per_row;
                std::vector<Q8_1Block> quantized_rows(
                    static_cast<size_t>(M) * k_blocks);
                quantize_activations_to_q8_1(
                    input->data(),
                    quantized_rows.data(),
                    M,
                    K,
                    k_blocks);

                /*
                 * Exercise the actual inference entry once before forcing any
                 * diagnostic candidate. Production Auto must remain total with
                 * no generated prefill policy installed; the explicit calls
                 * below prove the rest of the byte-exact candidate surface.
                 */
                std::vector<float> auto_grouped(
                    static_cast<size_t>(M) * N,
                    0.0f);
                ASSERT_TRUE(multiplyViaTensor(
                    kernel,
                    input->data(),
                    auto_grouped.data(),
                    M,
                    N,
                    K));
                expectBitwiseEqualFloatRows(
                    format.name + " heuristic production full-K prefill M=" +
                        std::to_string(M),
                    auto_grouped.data(),
                    serial.data(),
                    auto_grouped.size(),
                    static_cast<size_t>(N));

                const auto run_candidate = [&](
                                               int n_block_chunks,
                                               PrefillSchedulePolicy schedule,
                                               const char *schedule_name)
                {
                    SCOPED_TRACE(
                        std::string("n_block_chunks=") +
                        std::to_string(n_block_chunks));
                    SCOPED_TRACE(std::string("schedule=") + schedule_name);
                    const std::string n_block_text =
                        std::to_string(n_block_chunks);
                    ScopedCPUVNNIEnv force_n_blocks(
                        "LLAMINAR_CPU_VNNI_N_BLOCK_CHUNKS",
                        n_block_text.c_str());
                    ScopedCPUVNNIEnv force_full_k(
                        "LLAMINAR_CPU_VNNI_K_TILE_BLOCKS",
                        full_k_blocks.c_str());

                    std::vector<float> grouped(
                        static_cast<size_t>(M) * N,
                        0.0f);
                    gemm_native_quantised_preq(
                        packed,
                        quantized_rows.data(),
                        grouped.data(), llaminar2::test::NativeQuantisedTestPartialStorage(packed, M).span(),
                        M,
                        N,
                        ISAPath::AUTO,
                        VerifierRowsPolicy::Pairwise,
                        schedule);
                    expectBitwiseEqualFloatRows(
                        format.name + " production full-K prefill M=" +
                            std::to_string(M) + " nbc=" +
                            std::to_string(n_block_chunks) + " schedule=" +
                            schedule_name,
                        grouped.data(),
                        serial.data(),
                        grouped.size(),
                        static_cast<size_t>(N));
                };
                run_candidate(
                    1,
                    PrefillSchedulePolicy::RowChunkGrid,
                    "row_chunk_grid");
                for (PrefillSchedulePolicy schedule : {
                         PrefillSchedulePolicy::TwoRowNMajor,
                         PrefillSchedulePolicy::TwoRowPairGrid})
                {
                    const char *schedule_name =
                        schedule == PrefillSchedulePolicy::TwoRowPairGrid
                            ? "two_row_pair_grid"
                            : "two_row_n_major";
                    for (int n_block_chunks : n_block_candidates)
                        run_candidate(
                            n_block_chunks, schedule, schedule_name);
                }
            }
        }

        const auto records = PerfStatsCollector::snapshot(
            {"kernel.cpu_native_quantised_prefill_gemm_launch"});
        uint64_t launch_count = 0;
        std::set<int> observed_n_block_chunks;
        std::set<std::string> observed_routes;
        for (const auto &record : records)
        {
            if (record.domain != "kernel" ||
                record.name != "cpu_native_quantised_prefill_gemm_launch" ||
                record.kind != PerfStatRecord::Kind::Counter)
            {
                continue;
            }
            EXPECT_EQ(record.tags.at("k"), std::to_string(K));
            EXPECT_EQ(record.tags.at("k_tile_blocks"), full_k_blocks);
            EXPECT_EQ(record.tags.at("k_tiles"), "1");
            EXPECT_TRUE(
                record.tags.at("route") == "row_chunk_grid" ||
                record.tags.at("route") == "two_row_n_major" ||
                record.tags.at("route") == "two_row_pair_grid" ||
                record.tags.at("route") == "four_row_grid" ||
                record.tags.at("route") == "packed_panel" ||
                record.tags.at("route") == "l1_codebook_panel");
            if (record.tags.at("route") == "packed_panel")
            {
                EXPECT_EQ(record.tags.at("requested_policy"), "Auto");
                EXPECT_EQ(record.tags.at("task_grid"), "n_strip_all_rows");
                EXPECT_GE(std::stoi(record.tags.at("m")), x86_panel::min_rows);
            }
            if (record.tags.at("route") == "l1_codebook_panel")
            {
                EXPECT_EQ(record.tags.at("requested_policy"), "Auto");
                EXPECT_EQ(record.tags.at("effective_policy"), "L1CodebookPanel");
                EXPECT_EQ(record.tags.at("task_grid"), "full_chunk_row_bands");
                EXPECT_GE(
                    std::stoi(record.tags.at("m")),
                    record.tags.at("isa") == "AMX"
                        ? 6
                        : (record.tags.at("isa") == "AVX2" ? 8 : 16));
            }
            EXPECT_GT(std::stoi(record.tags.at("parallel_tasks")), 0);
            if (record.tags.at("route") == "two_row_pair_grid")
                EXPECT_EQ(record.tags.at("row_tile"), "2");
            observed_routes.insert(record.tags.at("route"));
            observed_n_block_chunks.insert(
                std::stoi(record.tags.at("n_block_chunks")));
            launch_count += record.count;
        }
        EXPECT_TRUE(std::ranges::includes(
            observed_n_block_chunks,
            std::set<int>(n_block_candidates.begin(), n_block_candidates.end())))
            << "The diagnostic override must still exercise every reviewed "
               "full-K N-block candidate";
        EXPECT_TRUE(std::ranges::includes(
            observed_routes,
            std::set<std::string>{
                "row_chunk_grid", "two_row_n_major", "two_row_pair_grid"}))
            << "The all-format sweep must execute every full-K task topology";
        EXPECT_EQ(
            launch_count,
            ALL_FORMATS.size() * runtime_rows.size() *
                (2u * n_block_candidates.size() + 2u))
            << "Every full-K candidate and heuristic Auto decision must publish "
               "one production M>1 route";

        const auto pair_grid_records = PerfStatsCollector::snapshot(
            {"kernel.cpu_native_quantised_pair_grid_execution"});
        uint64_t pair_grid_execution_count = 0;
        std::set<int> physically_executed_n_block_chunks;
        for (const auto &record : pair_grid_records)
        {
            if (record.domain != "kernel" ||
                record.name != "cpu_native_quantised_pair_grid_execution" ||
                record.kind != PerfStatRecord::Kind::Counter)
            {
                continue;
            }
            const int m = std::stoi(record.tags.at("m"));
            const int n = std::stoi(record.tags.at("n"));
            const int nbc = std::stoi(record.tags.at("n_block_chunks"));
            const int row_tile = record.tags.count("row_tile")
                ? std::stoi(record.tags.at("row_tile"))
                : 2;
            const int expected_tasks =
                ((m + row_tile - 1) / row_tile) * (((n + 63) / 64 + nbc - 1) / nbc);
            EXPECT_EQ(
                std::stoi(record.tags.at("parallel_tasks")),
                expected_tasks);
            physically_executed_n_block_chunks.insert(nbc);
            pair_grid_execution_count += record.count;
        }
        EXPECT_TRUE(std::ranges::includes(
            physically_executed_n_block_chunks,
            std::set<int>(n_block_candidates.begin(), n_block_candidates.end())))
            << "The all-format sweep must prove the physical pair-grid task "
               "granularity, not only the outer requested-route label";
        EXPECT_GE(
            pair_grid_execution_count,
            ALL_FORMATS.size() * runtime_rows.size() *
                n_block_candidates.size())
            << "Every forced pair-grid candidate must publish its physical "
               "execution geometry";

        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }
#endif // x86 NativeQuantised scheduler contract

    /**
     * @test Production wave balancing is byte-exact for all formats and row tails.
     *
     * Odd worker budgets and partial 64-column chunks exercise both complete
     * and underfilled waves. The serial oracle is built once per physical
     * worker regime, then every M reuses its matching prefix. Guard columns
     * must remain untouched even when adjacent row pairs belong to other workers.
     */
    TEST_F(CPUNativeQuantisedGemvTest,
           NativeQuantisedPrefillWaveBalancingAllFormatsMatchesSerialRows)
    {
        constexpr int K = 256;
        constexpr int maximum_rows = 128;
        constexpr float guard = -12345.5f;
        for (int workers : {3, 7})
        {
            ScopedOMPThreadCount team(workers);
            for (int N : {193, 513})
            for (const auto &format : ALL_FORMATS)
            {
                SCOPED_TRACE(format.name + " N=" + std::to_string(N) +
                             " workers=" + std::to_string(workers));
                auto weights = createWeightsForFormat(format.name, N, K);
                ASSERT_NE(weights, nullptr);
                CPUNativeQuantisedGemmKernel kernel(weights.get());
                ASSERT_TRUE(kernel.isValid());
                auto input = TestTensorFactory::createFP32Random(
                    {maximum_rows, K}, -1.0f, 1.0f, 0x52ACu);
                std::vector<float> serial(static_cast<size_t>(maximum_rows) * N);
                for (int row = 0; row < maximum_rows; ++row)
                    ASSERT_TRUE(multiplyViaTensor(kernel,
                        input->data() + static_cast<size_t>(row) * K,
                        serial.data() + static_cast<size_t>(row) * N, 1, N, K));

                const auto &packed = kernel.packedWeights();
                std::vector<Q8_1Block> quantized(
                    static_cast<size_t>(maximum_rows) * packed.blocks_per_row);
                quantize_activations_to_q8_1(input->data(), quantized.data(),
                    maximum_rows, K, packed.blocks_per_row);
                NativeQuantisedTestPartialStorage scratch(packed, maximum_rows);
                const int stride = N + 5;
                std::vector<float> output(static_cast<size_t>(maximum_rows) * stride);
                std::vector<int> row_counts;
                for (int rows = 1; rows <= 33; ++rows)
                    row_counts.push_back(rows);
                row_counts.insert(row_counts.end(), {63, 64, 127, 128});
                for (int rows : row_counts)
                {
                    SCOPED_TRACE("M=" + std::to_string(rows));
                    std::fill(output.begin(), output.end(), guard);
                    gemm_native_quantised_preq(packed, quantized.data(), output.data(),
                        scratch.span(), rows, stride);
                    for (int row = 0; row < rows; ++row)
                    {
                        ASSERT_EQ(std::memcmp(
                            output.data() + static_cast<size_t>(row) * stride,
                            serial.data() + static_cast<size_t>(row) * N,
                            static_cast<size_t>(N) * sizeof(float)), 0)
                            << "row=" << row;
                        for (int col = N; col < stride; ++col)
                            ASSERT_EQ(output[static_cast<size_t>(row) * stride + col], guard);
                    }
                    for (size_t tail = static_cast<size_t>(rows) * stride;
                         tail < output.size(); ++tail)
                        ASSERT_EQ(output[tail], guard);
                }
            }
        }
    }

#if !defined(__aarch64__)
    // Forces or inspects x86 schedules/telemetry; ARM native rows are covered by the NEON gates.
    /**
     * @test Prove every cache-tile boundary preserves serial-row FP32 bytes.
     *
     * Production ordinary prefill may traverse K in cache-resident tiles so a
     * prepared B panel can be reused across M rows.  A tile boundary stores the
     * live FP32 accumulator and the next tile reloads it before consuming the
     * immediately following K block.  This must be an ownership boundary only:
     * it may not alter the per-row FMA sequence certified by serial decode.
     *
     * The sweep exercises every source format, odd and even grouped depths,
     * one-block through full-K boundaries, non-divisor tail tiles, and the real
     * production launcher.  PerfStats proves that each requested boundary was
     * actually executed instead of normalized to the already-certified full-K
     * route.  A one-worker team isolates arithmetic order from task scheduling;
     * the separate full-K topology suite owns parallel N/M work sharing.
     * Fused projections must honor those same continuation panels, including
     * odd row counts and compact column tails. A second projection reverses
     * its activation rows and uses a padded output stride so stale panel state
     * or a mistaken shared input cannot accidentally satisfy the oracle.
     */
    TEST_F(
        CPUNativeQuantisedGemvTest,
        NativeQuantisedPrefillCacheKTilesAllFormatsRemainSerialRowByteExact)
    {
        constexpr int N = 65;
        constexpr int K = 512;
        constexpr int K_BLOCKS = K / Q8_1Block::BLOCK_SIZE;
        constexpr int MAX_M = 31;
        constexpr std::array<int, 7> runtime_rows = {
            2, 3, 4, 8, 15, 16, MAX_M,
        };
        constexpr std::array<int, 9> k_tile_candidates = {
            1, 2, 3, 4, 5, 7, 8, 15, K_BLOCKS,
        };

        ScopedOMPThreadCount one_worker(1);
        setenv("LLAMINAR_PERF_STATS_JSON", "1", 1);

        std::mt19937 rng(0xCACE71E5u);
        std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
        std::vector<float> input(static_cast<size_t>(MAX_M) * K);
        for (float &value : input)
            value = distribution(rng);

        for (const auto &format : ALL_FORMATS)
        {
            SCOPED_TRACE(format.name);
            auto weights = createWeightsForFormat(format.name, N, K);
            ASSERT_NE(weights, nullptr) << format.name;
            CPUNativeQuantisedGemmKernel kernel(weights.get());
            ASSERT_TRUE(kernel.isValid()) << format.name;
            const auto &packed = kernel.packedWeights();
            ASSERT_EQ(packed.blocks_per_row, K_BLOCKS);

            std::vector<Q8_1Block> quantized_rows(
                static_cast<size_t>(MAX_M) * K_BLOCKS);
            quantize_activations_to_q8_1(
                input.data(),
                quantized_rows.data(),
                MAX_M,
                K,
                K_BLOCKS);

            std::vector<float> serial(static_cast<size_t>(MAX_M) * N, 0.0f);
            for (int row = 0; row < MAX_M; ++row)
            {
                gemv_native_quantised_preq(
                    packed,
                    quantized_rows.data() +
                        static_cast<size_t>(row) * K_BLOCKS,
                    serial.data() + static_cast<size_t>(row) * N, llaminar2::test::NativeQuantisedTestPartialStorage(packed, 1).span(),
                    ISAPath::AUTO);
            }

            std::vector<Q8_1Block> reversed_rows(quantized_rows.size());
            for (int row = 0; row < MAX_M; ++row)
                std::copy_n(quantized_rows.data() + (MAX_M - 1 - row) * K_BLOCKS,
                            K_BLOCKS, reversed_rows.data() + row * K_BLOCKS);

            for (const int M : runtime_rows)
            {
                SCOPED_TRACE(std::string("M=") + std::to_string(M));
                for (const int k_tile_blocks : k_tile_candidates)
                {
                    SCOPED_TRACE(
                        std::string("k_tile_blocks=") +
                        std::to_string(k_tile_blocks));
                    ScopedCPUVNNIEnv force_n_blocks(
                        "LLAMINAR_CPU_VNNI_N_BLOCK_CHUNKS", "1");
                    const std::string tile_text =
                        std::to_string(k_tile_blocks);
                    ScopedCPUVNNIEnv force_k_tile(
                        "LLAMINAR_CPU_VNNI_K_TILE_BLOCKS",
                        tile_text.c_str());

                    std::vector<float> grouped(
                        static_cast<size_t>(M) * N,
                        0.0f);
                    PerfStatsCollector::reset();
                    gemm_native_quantised_preq(
                        packed,
                        quantized_rows.data(),
                        grouped.data(), llaminar2::test::NativeQuantisedTestPartialStorage(packed, M).span(),
                        M,
                        N,
                        ISAPath::AUTO,
                        VerifierRowsPolicy::Pairwise,
                        PrefillSchedulePolicy::TwoRowNMajor);

                    const ObservedCPUPrefillRoute route =
                        findObservedCPUPrefillRoute(
                            M, N, K, packed.codebook_id);
                    ASSERT_TRUE(route.found);
                    EXPECT_EQ(route.route, "two_row_n_major");
                    EXPECT_EQ(route.n_block_chunks, 1);
                    EXPECT_EQ(route.k_tile_blocks, k_tile_blocks);
                    EXPECT_EQ(
                        route.k_tiles,
                        (K_BLOCKS + k_tile_blocks - 1) / k_tile_blocks);
                    EXPECT_EQ(route.count, 1u);

                    expectBitwiseEqualFloatRows(
                        format.name + " cache-tiled prefill M=" +
                            std::to_string(M) + " K-tile=" + tile_text,
                        grouped.data(),
                        serial.data(),
                        grouped.size(),
                        static_cast<size_t>(N));

                    constexpr int PADDED_N = N + 7;
                    constexpr float guard = -12345.0f;
                    std::vector<float> fused(static_cast<size_t>(M) * N, guard);
                    std::vector<float> reversed(static_cast<size_t>(M) * PADDED_N, guard);
                    const std::array<FusedVerifierRowsDesc, 2> projections = {{
                        {.packed = &packed, .output = fused.data(), .N = N, .ldc = N,
                         .verifier_schedule = VerifierRowsPolicy::FullKTwoRowNbc1},
                        {.packed = &packed, .output = reversed.data(), .N = N,
                         .ldc = PADDED_N, .input = reversed_rows.data(),
                         .verifier_schedule = VerifierRowsPolicy::FullKTwoRowNbc1},
                    }};
                    PerfStatsCollector::reset();
                    ASSERT_TRUE(gemm_native_quantised_fused_verifier_rows_preq(
                        quantized_rows.data(), projections.data(), llaminar2::test::NativeQuantisedTestPartialStorage(projections.data(), projections.size(), M).span(), projections.size(),
                        M, K_BLOCKS));
                    expectBitwiseEqualFloatRows(
                        format.name + " cache-tiled fused M=" + std::to_string(M),
                        fused.data(), serial.data(), fused.size(), N);
                    for (int row = 0; row < M; ++row)
                    {
                        expectBitwiseEqualFloatRows(
                            format.name + " reversed cache-tiled fused row=" + std::to_string(row),
                            reversed.data() + row * PADDED_N,
                            serial.data() + (MAX_M - 1 - row) * N, N, N);
                        for (int column = N; column < PADDED_N; ++column)
                            EXPECT_EQ(reversed[row * PADDED_N + column], guard);
                    }
                    uint64_t projection_launches = 0;
                    for (const auto &record : PerfStatsCollector::snapshot(
                             {"kernel.cpu_native_quantised_fused_verifier_rows_projection_launch"}))
                    {
                        ASSERT_EQ(record.tags.at("route"), "grouped_full_k_two_row_n_major");
                        EXPECT_EQ(std::stoi(record.tags.at("k_tile_blocks")), k_tile_blocks);
                        projection_launches += record.count;
                    }
                    EXPECT_EQ(projection_launches, projections.size());
                }
            }
        }
        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }
#endif // x86 NativeQuantised scheduler contract
    /**
     * @test Prove CPU production prefill is serial-row exact over canonical M.
     *
     * Grouped-verifier tests already exhaust M=2..16. This companion sweep uses
     * the shared cross-backend ordinary-prefill inventory: every M through 256,
     * then the lower edge, upper edge, and exact threshold of every larger graph
     * bucket through 4096. Exact-M and padded-bucket launches both use production
     * Auto dispatch. Every active FP32 word is compared with an independent M=1
     * result, rather than sampling only the first or final row.
     *
     * A compact `N=17, K=256` surface is legal for every codebook, retains an N
     * tail, and keeps this CPU integration gate economical. Larger N/K surfaces
     * and every physical full-K/K-partition schedule are certified separately
     * above; this test owns M totality and row-index correctness.
     */
    TEST_F(
        CPUNativeQuantisedGemvTest,
        NativeQuantisedPrefillProductionAutoAllFormatsAllRowsByteExactAcrossMAndBuckets)
    {
        constexpr int N = 17;
        constexpr int K = 256;
        const auto row_cases = nativeQuantisedPrefillBucketEquivalenceCases();
        ASSERT_FALSE(row_cases.empty());
        const int maximum_bucket_rows = std::max_element(
            row_cases.begin(),
            row_cases.end(),
            [](const auto &lhs, const auto &rhs)
            {
                return lhs.bucket_rows < rhs.bucket_rows;
            })->bucket_rows;
        ASSERT_EQ(maximum_bucket_rows, 4096);

        ScopedOMPThreadCount one_oracle_worker(1);
        setenv("LLAMINAR_PERF_STATS_JSON", "1", 1);
        PerfStatsCollector::reset();

        auto input = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(maximum_bucket_rows),
             static_cast<size_t>(K)},
            -0.75f,
            0.75f,
            0x4D54504Du);
        ASSERT_NE(input, nullptr);

        uint64_t expected_prefill_launches_per_format = 0;
        for (const auto &test_case : row_cases)
        {
            expected_prefill_launches_per_format +=
                test_case.active_rows == test_case.bucket_rows ? 1u : 2u;
        }

        // Formats whose prepared encoding has an x86 decode-once panel. Every
        // launch here has at least 17 live rows and one worker; AMX-only panel
        // formats (MXFP4, Q2_0) enter the AMX L1 panel once rows reach their
        // policy-aware crossover threshold.
        [[maybe_unused]] size_t panel_formats = 0;
        [[maybe_unused]] uint64_t expected_panel_launches = 0;
        for (const auto &format : ALL_FORMATS)
        {
            SCOPED_TRACE(format.name);
            auto weights = createWeightsForFormat(format.name, N, K);
            ASSERT_NE(weights, nullptr) << format.name;
            CPUNativeQuantisedGemmKernel kernel(weights.get());
            ASSERT_TRUE(kernel.isValid()) << format.name;
#if !defined(__aarch64__)
            const bool has_always_panel =
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                (activeISALevel() >= ISALevel::AVX512 &&
                 ((kernel.packedWeights().usesSignedInt8SingleScale() &&
                   !kernel.packedWeights().is_asymmetric) ||
                  codebook_panels::supportsCodebookPanelAVX512(kernel.packedWeights()))) ||
#endif
#if defined(__AVX2__)
                (activeISALevel() == ISALevel::AVX2 &&
                 codebook_panels_avx2::supportsCodebookPanelAVX2(kernel.packedWeights())) ||
#endif
                (x86_panel::formatFor(kernel.packedWeights().encoding,
                    kernel.packedWeights().codebook_id) != x86_panel::Format::None);
            const bool has_amx_only_panel = !has_always_panel &&
#if LLAMINAR_COMPILED_WITH_AMX
                codebook_panels_amx::canUseCodebookPanelAMX(
                    kernel.packedWeights(), activeISALevel());
#else
                false;
#endif
            panel_formats += (has_always_panel || has_amx_only_panel) ? 1u : 0u;
            if (has_always_panel)
            {
                expected_panel_launches += expected_prefill_launches_per_format;
            }
            else if (has_amx_only_panel)
            {
                const int min_amx_rows = codebook_panels_amx::codebookPanelMinRowsAMX(kernel.packedWeights());
                for (const auto &tc : row_cases)
                {
                    if (tc.active_rows >= min_amx_rows)
                        ++expected_panel_launches;
                    if (tc.bucket_rows != tc.active_rows && tc.bucket_rows >= min_amx_rows)
                        ++expected_panel_launches;
                }
            }
#endif

            std::vector<float> serial(
                static_cast<size_t>(maximum_bucket_rows) * N,
                0.0f);
            for (int row = 0; row < maximum_bucket_rows; ++row)
            {
                ASSERT_TRUE(multiplyViaTensor(
                    kernel,
                    input->data() + static_cast<size_t>(row) * K,
                    serial.data() + static_cast<size_t>(row) * N,
                    1,
                    N,
                    K))
                    << format.name << " serial M1 row=" << row;
            }

            std::vector<float> grouped(
                static_cast<size_t>(maximum_bucket_rows) * N,
                0.0f);
            for (const auto &test_case : row_cases)
            {
                SCOPED_TRACE(
                    std::string("active_m=") +
                    std::to_string(test_case.active_rows) +
                    " bucket_m=" +
                    std::to_string(test_case.bucket_rows));
                const size_t active_values =
                    static_cast<size_t>(test_case.active_rows) * N;

                ASSERT_TRUE(multiplyViaTensor(
                    kernel,
                    input->data(),
                    grouped.data(),
                    test_case.active_rows,
                    N,
                    K));
                expectBitwiseEqualFloatRows(
                    format.name + " exact-M production prefill M=" +
                        std::to_string(test_case.active_rows),
                    grouped.data(),
                    serial.data(),
                    active_values,
                    static_cast<size_t>(N));

                if (test_case.bucket_rows == test_case.active_rows)
                    continue;
                ASSERT_TRUE(multiplyViaTensor(
                    kernel,
                    input->data(),
                    grouped.data(),
                    test_case.bucket_rows,
                    N,
                    K));
                expectBitwiseEqualFloatRows(
                    format.name + " padded production prefill active M=" +
                        std::to_string(test_case.active_rows) + " bucket M=" +
                        std::to_string(test_case.bucket_rows),
                    grouped.data(),
                    serial.data(),
                    active_values,
                    static_cast<size_t>(N));
            }
        }

#if !defined(__aarch64__)
        // x86 prefill launch telemetry; the byte-exact sweep above is ISA-neutral.
        uint64_t observed_prefill_launches = 0;
        uint64_t observed_panel_launches = 0;
        for (const auto &record : PerfStatsCollector::snapshot(
                 {"kernel.cpu_native_quantised_prefill_gemm_launch"}))
        {
            if (record.domain != "kernel" ||
                record.name != "cpu_native_quantised_prefill_gemm_launch" ||
                record.kind != PerfStatRecord::Kind::Counter)
            {
                continue;
            }
            EXPECT_EQ(record.tags.at("n"), std::to_string(N));
            EXPECT_EQ(record.tags.at("k"), std::to_string(K));
            EXPECT_GE(std::stoi(record.tags.at("m")), 17);
            if (record.tags.at("route") == "packed_panel")
            {
                // The decode-once panel replaces only ordinary Auto prefill.
                EXPECT_EQ(record.tags.at("requested_policy"), "Auto");
                EXPECT_EQ(record.tags.at("task_grid"), "n_strip_all_rows");
                EXPECT_EQ(record.tags.at("threads"), "1");
                observed_panel_launches += record.count;
            }
            else if (record.tags.at("route") == "l1_codebook_panel")
            {
                EXPECT_EQ(record.tags.at("requested_policy"), "Auto");
                EXPECT_EQ(record.tags.at("effective_policy"), "L1CodebookPanel");
                EXPECT_EQ(record.tags.at("task_grid"), "full_chunk_row_bands");
                EXPECT_EQ(record.tags.at("threads"), "1");
                observed_panel_launches += record.count;
            }
            else
                EXPECT_TRUE(
                    record.tags.at("route") == "row_chunk_grid" ||
                    record.tags.at("route") == "two_row_n_major" ||
                    record.tags.at("route") == "two_row_pair_grid" ||
                    record.tags.at("route") == "decode_equivalent_kpart_rows")
                    << "route=" << record.tags.at("route");
            observed_prefill_launches += record.count;
        }
        EXPECT_EQ(
            observed_prefill_launches,
            ALL_FORMATS.size() * expected_prefill_launches_per_format)
            << "Every CPU all-format M-totality cell must execute one real "
               "production grouped prefill route";
        EXPECT_GT(panel_formats, 0u);
        EXPECT_EQ(observed_panel_launches, expected_panel_launches)
            << "Exactly the eligible panel launches (all >= 16 live rows on AVX2/AVX-512, or >= AMX threshold for AMX-only formats) take the packed panel";

        #endif
        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }

#if !defined(__aarch64__)
    // Forces or inspects x86 schedules/telemetry; ARM native rows are covered by the NEON gates.
    /**
     * @test Prove partial 64-column chunks remain inside each logical output row.
     *
     * The economical full-K prefill kernel shares one packed-weight chunk
     * across two M rows. Its physical AVX2/AVX512 microkernels always publish
     * 64 floats, while a model projection may end at any logical N. A direct
     * store for the final partial chunk corrupts the next row and eventually
     * writes past the output allocation. The fresh CPU prefill sealed-v2
     * geometry `N=608, K=704, M=64` exposed that defect first at flat output
     * index 608.
     *
     * This regression deliberately exercises:
     *
     * - every source format and normalized execution codebook;
     * - even M, odd M, and the exact long-M sealed failure;
     * - logical tail widths immediately below, at, and above 32 columns; and
     * - all five learned N-block schedules on a wide shape where none of them
     *   normalizes to the separate row-chunk-grid route.
     *
     * Serial M1 runs consume the exact same prequantized activation rows. Guard
     * regions around the logical output make both prefix underflow and suffix
     * overflow observable independently of allocator behavior.
     */
    TEST_F(CPUNativeQuantisedGemvTest,
           NativeQuantisedPrefillFullKAllFormatsPartialNChunksStayWithinRows)
    {
        constexpr int K = 704;
        constexpr float guard_value = -123456.75f;
        constexpr size_t guard_values = 64;
        const std::array<int, 5> narrow_tail_ns = {577, 607, 608, 609, 639};
        const std::array<int, 2> short_runtime_rows = {2, 3};
        const std::array<int, 1> narrow_candidates = {1};
        const std::array<int, 5> wide_candidates = {1, 2, 4, 8, 16};

        /*
         * The original sealed collector ran one 28-core socket per MPI rank.
         * Route normalization depends on thread count, so retain that topology
         * here; a whole-machine default could silently choose row_chunk_grid
         * for N=608 and fail to cover the repaired two-row implementation.
         */
        llaminar::v2::ThreadCountGuard socket_thread_regime(28);

        setenv(
            "LLAMINAR_PERF_STATS_JSON",
            "/tmp/llaminar_cpu_native_quantised_prefill_partial_n.json",
            1);

        const auto run_shape = [&](
                                   int N,
                                   const auto &runtime_rows,
                                   const auto &n_block_candidates)
        {
            for (size_t format_index = 0;
                 format_index < ALL_FORMATS.size();
                 ++format_index)
            {
                const auto &format = ALL_FORMATS[format_index];
                SCOPED_TRACE(format.name);
                SCOPED_TRACE(std::string("N=") + std::to_string(N));
                auto weights = createWeightsForFormat(format.name, N, K);
                ASSERT_NE(weights, nullptr) << format.name;
                CPUNativeQuantisedGemmKernel kernel(weights.get());
                ASSERT_TRUE(kernel.isValid()) << format.name;
                const auto &packed = kernel.packedWeights();
                const int k_blocks = packed.blocks_per_row;
                const std::string full_k_blocks = std::to_string(k_blocks);

                for (int M : runtime_rows)
                {
                    SCOPED_TRACE(std::string("M=") + std::to_string(M));
                    std::mt19937 rng(static_cast<uint32_t>(
                        0xD17Au + format_index * 977u + M * 131u + N));
                    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
                    std::vector<float> input(static_cast<size_t>(M) * K);
                    for (float &value : input)
                        value = distribution(rng);

                    std::vector<Q8_1Block> quantized_rows(
                        static_cast<size_t>(M) * k_blocks);
                    quantize_activations_to_q8_1(
                        input.data(),
                        quantized_rows.data(),
                        M,
                        K,
                        k_blocks);

                    std::vector<float> serial(
                        static_cast<size_t>(M) * N,
                        0.0f);
                    for (int row = 0; row < M; ++row)
                    {
                        gemv_native_quantised_preq(
                            packed,
                            quantized_rows.data() +
                                static_cast<size_t>(row) * k_blocks,
                            serial.data() + static_cast<size_t>(row) * N, llaminar2::test::NativeQuantisedTestPartialStorage(packed, 1).span(),
                            ISAPath::AUTO);
                    }

                    for (PrefillSchedulePolicy schedule : {
                             PrefillSchedulePolicy::TwoRowNMajor,
                             PrefillSchedulePolicy::TwoRowPairGrid})
                    {
                        const char *expected_route =
                            schedule == PrefillSchedulePolicy::TwoRowPairGrid
                                ? "two_row_pair_grid"
                                : "two_row_n_major";
                        SCOPED_TRACE(
                            std::string("schedule=") + expected_route);
                        for (int n_block_chunks : n_block_candidates)
                        {
                            SCOPED_TRACE(
                                std::string("n_block_chunks=") +
                                std::to_string(n_block_chunks));
                            const std::string n_block_text =
                                std::to_string(n_block_chunks);
                            ScopedCPUVNNIEnv force_n_blocks(
                                "LLAMINAR_CPU_VNNI_N_BLOCK_CHUNKS",
                                n_block_text.c_str());
                            ScopedCPUVNNIEnv force_full_k(
                                "LLAMINAR_CPU_VNNI_K_TILE_BLOCKS",
                                full_k_blocks.c_str());

                            const size_t logical_values =
                                static_cast<size_t>(M) * N;
                            std::vector<float> guarded_output(
                                guard_values + logical_values + guard_values,
                                guard_value);
                            float *grouped =
                                guarded_output.data() + guard_values;

                            PerfStatsCollector::reset();
                            gemm_native_quantised_preq(
                                packed,
                                quantized_rows.data(),
                                grouped, llaminar2::test::NativeQuantisedTestPartialStorage(packed, M).span(),
                                M,
                                N,
                                ISAPath::AUTO,
                                VerifierRowsPolicy::Pairwise,
                                schedule);

                            const ObservedCPUPrefillRoute route =
                                findObservedCPUPrefillRoute(
                                    M, N, K, packed.codebook_id);
                            ASSERT_TRUE(route.found);
                            EXPECT_EQ(route.route, expected_route);
                            EXPECT_EQ(route.n_block_chunks, n_block_chunks);
                            EXPECT_EQ(route.k_tiles, 1);
                            EXPECT_EQ(route.k_tile_blocks, k_blocks);
                            EXPECT_EQ(route.count, 1u);

                            expectBitwiseEqualFloatRows(
                                format.name + " partial-N full-K prefill M=" +
                                    std::to_string(M) + " N=" +
                                    std::to_string(N) + " nbc=" +
                                    std::to_string(n_block_chunks) +
                                    " schedule=" + expected_route,
                                grouped,
                                serial.data(),
                                logical_values,
                                static_cast<size_t>(N));

                            EXPECT_TRUE(std::all_of(
                                guarded_output.begin(),
                                guarded_output.begin() + guard_values,
                                [guard_value](float value)
                                { return value == guard_value; }))
                                << "Grouped prefill wrote before the logical output";
                            EXPECT_TRUE(std::all_of(
                                guarded_output.begin() + guard_values +
                                    logical_values,
                                guarded_output.end(),
                                [guard_value](float value)
                                { return value == guard_value; }))
                                << "Grouped prefill wrote past the logical output";
                        }
                    }
                }
            }
        };

        for (int N : narrow_tail_ns)
            run_shape(N, short_runtime_rows, narrow_candidates);

        /* Reproduce the exact fresh sealed-v2 failure for every format. */
        const std::array<int, 1> sealed_runtime_rows = {64};
        run_shape(608, sealed_runtime_rows, narrow_candidates);

        /*
         * N=7200 has 113 physical chunks. Even nbc=16 retains eight output
         * tasks on the 28-core blessed host, keeping every learned N-block
         * schedule on the two-row production route while ending at 32 columns.
         */
        run_shape(7200, short_runtime_rows, wide_candidates);

        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }
#endif // x86 NativeQuantised scheduler contract

#if !defined(__aarch64__)
    // x86 serial K partitioning; ARM native rows own full-K trees (see the NEON batch gates).
    /**
     * @test Prove grouped prefill inherits production serial K partitioning.
     *
     * Small-N, long-K projections such as Qwen2.5 3B FFN-down use K-parallel
     * serial decode. A grouped full-K accumulation is deterministic but cannot
     * be byte-identical because it changes FP32 parenthesization. This focused
     * all-format regression uses the real Qwen 1.5B FFN-down geometry, which is
     * one of the finite serial-K-part production shapes exercised by the
     * ordinary-prefill heuristic. The selected Pairwise or WideRows kernel
     * must compute independent tile partials and reduce them in exactly the
     * same order as M individual decode rows.
     */
    TEST_F(CPUNativeQuantisedGemvTest,
           NativeQuantisedPrefillKPartAllFormatsRuntimeMMatchesSerialDecode)
    {
        constexpr int N = 1536;
        constexpr int K = 8960;
        constexpr std::array<int, 4> runtime_rows = {2, 5, 15, 64};
        // The 24 N tasks must be fewer than the team in either cache regime
        // so the serial control actually splits K. CMake binds this width to
        // every selecting CTest registration's processor reservation.
        constexpr int kpart_workers = LLAMINAR_TEST_NATIVE_PAYLOAD_KPART_THREADS;
        static_assert(kpart_workers > N / 64);
        ScopedOMPThreadCount kpart_team(kpart_workers);
        constexpr std::array<VerifierRowsPolicy, 7> full_k_policies = {{
            VerifierRowsPolicy::FullKRowChunkGrid,
            VerifierRowsPolicy::FullKTwoRowNbc1,
            VerifierRowsPolicy::FullKTwoRowNbc2,
            VerifierRowsPolicy::FullKTwoRowPairGridNbc1,
            VerifierRowsPolicy::FullKTwoRowPairGridNbc2,
            VerifierRowsPolicy::FullKTwoRowPairGridNbc4,
            VerifierRowsPolicy::FullKTwoRowPairGridNbc8,
        }};

        setenv(
            "LLAMINAR_PERF_STATS_JSON",
            "/tmp/llaminar_cpu_native_quantised_prefill_kpart.json",
            1);
        PerfStatsCollector::reset();

        for (size_t format_index = 0;
             format_index < ALL_FORMATS.size();
             ++format_index)
        {
            const auto &format = ALL_FORMATS[format_index];
            SCOPED_TRACE(format.name);
            auto weights = createWeightsForFormat(format.name, N, K);
            ASSERT_NE(weights, nullptr) << format.name;
            CPUNativeQuantisedGemmKernel kernel(weights.get());
            ASSERT_TRUE(kernel.isValid()) << format.name;
            const auto &packed = kernel.packedWeights();
            const NativeQuantisedTileConfig serial_config = computeTileConfig(
                N,
                K,
                1,
                packed.preparedFootprint(),
                omp_get_max_threads());
            ASSERT_GT(serial_config.k_tiles, 1)
                << "regression geometry must exercise serial K partitioning";

            for (int M : runtime_rows)
            {
                SCOPED_TRACE(std::string("M=") + std::to_string(M));
                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)},
                    -1.0f,
                    1.0f,
                    static_cast<uint32_t>(
                        0x7B00u + format_index * 977u + M * 131u));
                ASSERT_NE(input, nullptr);

                const int k_blocks = packed.blocks_per_row;
                std::vector<Q8_1Block> quantized_rows(
                    static_cast<size_t>(M) * k_blocks);
                quantize_activations_to_q8_1(
                    input->data(),
                    quantized_rows.data(),
                    M,
                    K,
                    k_blocks);
                std::vector<float> serial(static_cast<size_t>(M) * N, 0.0f);
                for (int row = 0; row < M; ++row)
                {
                    gemv_native_quantised_preq(
                        packed,
                        quantized_rows.data() +
                            static_cast<size_t>(row) * k_blocks,
                        serial.data() + static_cast<size_t>(row) * N, llaminar2::test::NativeQuantisedTestPartialStorage(packed, 1).span());
                }

                std::vector<float> grouped(static_cast<size_t>(M) * N, 0.0f);
                for (const VerifierRowsPolicy policy : full_k_policies)
                {
                    EXPECT_THROW(
                        gemm_native_quantised_preq_decode_equivalent_rows(
                            packed,
                            quantized_rows.data(),
                            grouped.data(), llaminar2::test::NativeQuantisedTestPartialStorage(packed, M).span(),
                            M,
                            N,
                            ISAPath::AUTO,
                            policy),
                        std::invalid_argument)
                        << format.name << " M=" << M << " policy="
                        << verifierRowsPolicyName(policy)
                        << " must reject full-K arithmetic when serial M=1 "
                           "owns multiple K partitions";
                }
                ASSERT_TRUE(multiplyViaTensor(
                    kernel,
                    input->data(),
                    grouped.data(),
                    M,
                    N,
                    K));
                expectBitwiseEqualFloatRows(
                    format.name + " production Auto serial-K-part prefill M=" +
                        std::to_string(M),
                    grouped.data(),
                    serial.data(),
                    grouped.size(),
                    static_cast<size_t>(N));

                std::fill(grouped.begin(), grouped.end(), 0.0f);
                gemm_native_quantised_preq(
                    packed,
                    quantized_rows.data(),
                    grouped.data(), llaminar2::test::NativeQuantisedTestPartialStorage(packed, M).span(),
                    M,
                    N,
                    ISAPath::AUTO,
                    VerifierRowsPolicy::Pairwise);
                expectBitwiseEqualFloatRows(
                    format.name + " production serial-K-part prefill M=" +
                        std::to_string(M),
                    grouped.data(),
                    serial.data(),
                    grouped.size(),
                    static_cast<size_t>(N));
            }
        }

        const auto records = PerfStatsCollector::snapshot(
            {"kernel.cpu_native_quantised_prefill_gemm_launch"});
        uint64_t kpart_launches = 0;
        uint64_t pairwise_launches = 0;
        uint64_t wide_rows_launches = 0;
        uint64_t packed_panel_launches = 0;
        for (const auto &record : records)
        {
            if (record.domain != "kernel" ||
                record.name != "cpu_native_quantised_prefill_gemm_launch" ||
                record.kind != PerfStatRecord::Kind::Counter)
            {
                continue;
            }
            EXPECT_GT(std::stoi(record.tags.at("k_tiles")), 1);
            if (record.tags.at("route") == "packed_panel")
            {
                // Only ordinary Auto prefill may substitute an N strip and
                // fold the same serial K partitions in its worker slot.
                EXPECT_EQ(record.tags.at("requested_policy"), "Auto");
                EXPECT_EQ(record.tags.at("task_grid"), "n_strip_all_rows");
                EXPECT_EQ(record.tags.at("m"), "64");
                packed_panel_launches += record.count;
                kpart_launches += record.count;
                continue;
            }
            if (record.tags.at("route") == "l1_codebook_panel")
            {
                EXPECT_EQ(record.tags.at("requested_policy"), "Auto");
                EXPECT_EQ(record.tags.at("effective_policy"), "L1CodebookPanel");
                EXPECT_EQ(record.tags.at("task_grid"), "full_chunk_row_bands");
                EXPECT_GE(
                    std::stoi(record.tags.at("m")),
                    record.tags.at("isa") == "AMX"
                        ? 6
                        : (record.tags.at("isa") == "AVX2" ? 8 : 16));
                packed_panel_launches += record.count;
                kpart_launches += record.count;
                continue;
            }
            EXPECT_EQ(record.tags.at("route"), "decode_equivalent_kpart_rows");
            EXPECT_TRUE(
                record.tags.at("effective_policy") == "Pairwise" ||
                record.tags.at("effective_policy") == "WideRows");
            if (record.tags.at("effective_policy") == "WideRows")
                wide_rows_launches += record.count;
            else
                pairwise_launches += record.count;
            kpart_launches += record.count;
        }
        const uint64_t cells = ALL_FORMATS.size() * runtime_rows.size();
#if LLAMINAR_COMPILED_WITH_AVX512
        if (activeISALevel() >= ISALevel::AVX512)
        {
            const uint64_t m2_cells = ALL_FORMATS.size();
            EXPECT_EQ(wide_rows_launches + packed_panel_launches, cells - m2_cells)
                << "Auto uses the packed panel for eligible formats or the existing AVX-512 WideRows route";
            EXPECT_EQ(pairwise_launches, cells + m2_cells)
                << "The diagnostic call exercises Pairwise for every cell, and "
                   "M2 explicitly selects its unique forceable Pairwise route";
        }
        else
#endif
        {
            EXPECT_EQ(wide_rows_launches, 0u);
            EXPECT_EQ(pairwise_launches + packed_panel_launches, cells * 2u)
                << "Packed panels may replace only Auto; explicit AVX2 K-part schedules remain Pairwise";
        }
        EXPECT_EQ(
            kpart_launches,
            cells * 2u);

        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }
#endif

#if !defined(__aarch64__)
    // Forces or inspects x86 schedules/telemetry; ARM native rows are covered by the NEON gates.
    /**
     * @test Prove the bounded wide-row tile over every runtime M and format.
     *
     * The production selector learns a physical row tile, not a speculative
     * depth specialization. A WideRows decision must therefore compose four-row
     * tiles and 1/2/3-row tails for M=5 and above. This regression forces that
     * candidate through both the ordinary full-K launch and the K-part launch,
     * then compares every FP32 byte with independent production M=1 decode.
     * Unsupported AVX2 and M=2 requests must fail before launch rather than
     * silently executing Pairwise under a different requested identity.
     */
    TEST_F(CPUNativeQuantisedGemvTest,
           MTP_ForcedWideRows_AllFormatsRuntimeMMatchSerialDecodeRows)
    {
        constexpr int N = 130;
        const auto &verifier_rows = kGroupedVerifierRuntimeRows;

        auto run_k_tile_regime = [&](int K, int forced_k_tiles)
        {
            SCOPED_TRACE(
                std::string("K=") + std::to_string(K) +
                " k_tiles=" + std::to_string(forced_k_tiles));
            ScopedCPUVNNIEnv force_k_tiles(
                "LLAMINAR_CPU_VNNI_K_TILES",
                std::to_string(forced_k_tiles).c_str());
            setenv(
                "LLAMINAR_PERF_STATS_JSON",
                "/tmp/llaminar_cpu_native_quantised_forced_wide_runtime_m.json",
                1);
            PerfStatsCollector::reset();

            for (size_t format_index = 0; format_index < ALL_FORMATS.size(); ++format_index)
            {
                const auto &fmt = ALL_FORMATS[format_index];
                SCOPED_TRACE(fmt.name);
                auto weights = createWeightsForFormat(fmt.name, N, K);
                ASSERT_NE(weights, nullptr) << fmt.name;
                CPUNativeQuantisedGemmKernel kernel(weights.get());
                ASSERT_TRUE(kernel.isValid()) << fmt.name;
                const auto &packed = kernel.packedWeights();

                for (int M : verifier_rows)
                {
                    SCOPED_TRACE(std::string("M=") + std::to_string(M));
                    auto input = TestTensorFactory::createFP32Random(
                        {static_cast<size_t>(M), static_cast<size_t>(K)},
                        -1.0f,
                        1.0f,
                        static_cast<uint32_t>(
                            0x5100u + M * 131u + K + format_index * 977u));
                    ASSERT_NE(input, nullptr);

                    std::vector<Q8_1Block> quantized_rows(
                        static_cast<size_t>(M) * packed.blocks_per_row);
                    quantize_activations_to_q8_1(
                        input->data(),
                        quantized_rows.data(),
                        M,
                        K,
                        packed.blocks_per_row);

                    std::vector<float> grouped(
                        static_cast<size_t>(M) * N,
                        0.0f);
                    std::vector<float> serial(
                        static_cast<size_t>(M) * N,
                        0.0f);
                    const bool wide_rows_supported =
                        activeISALevel() == ISALevel::AVX512 && M >= 3;
                    if (!wide_rows_supported)
                    {
                        EXPECT_THROW(
                            gemm_native_quantised_preq_decode_equivalent_rows(
                                packed,
                                quantized_rows.data(),
                                grouped.data(), llaminar2::test::NativeQuantisedTestPartialStorage(packed, M).span(),
                                M,
                                N,
                                ISAPath::AUTO,
                                VerifierRowsPolicy::WideRows),
                            std::invalid_argument)
                            << fmt.name << " M=" << M
                            << " must reject an unsupported WideRows request";
                        continue;
                    }
                    gemm_native_quantised_preq_decode_equivalent_rows(
                        packed,
                        quantized_rows.data(),
                        grouped.data(), llaminar2::test::NativeQuantisedTestPartialStorage(packed, M).span(),
                        M,
                        N,
                        ISAPath::AUTO,
                        VerifierRowsPolicy::WideRows);
                    for (int row = 0; row < M; ++row)
                    {
                        gemv_native_quantised_preq(
                            packed,
                            quantized_rows.data() +
                                static_cast<size_t>(row) * packed.blocks_per_row,
                            serial.data() + static_cast<size_t>(row) * N, llaminar2::test::NativeQuantisedTestPartialStorage(packed, 1).span(),
                            ISAPath::AUTO);
                    }
                    expectBitwiseEqualFloatRows(
                        fmt.name + std::string(" forced WideRows M=") +
                            std::to_string(M) + " K=" + std::to_string(K),
                        grouped.data(),
                        serial.data(),
                        grouped.size(),
                        N);
                }
            }

            uint64_t observed_calls = 0;
            for (const auto &record : PerfStatsCollector::snapshot(
                     {"kernel.cpu_native_quantised_verifier_rows_launch"}))
            {
                if (record.domain != "kernel" ||
                    record.name != "cpu_native_quantised_verifier_rows_launch" ||
                    record.kind != PerfStatRecord::Kind::Counter)
                {
                    continue;
                }
                EXPECT_EQ(record.tags.at("requested_policy"), "WideRows");
                EXPECT_EQ(
                    record.tags.at("k_tiles"),
                    std::to_string(forced_k_tiles));
                EXPECT_GE(std::stoi(record.tags.at("m")), 3);
                EXPECT_EQ(record.tags.at("effective_policy"), "WideRows");
                observed_calls += record.count;
            }
            const uint64_t supported_rows =
                activeISALevel() == ISALevel::AVX512
                    ? verifier_rows.size() - 1
                    : 0;
            EXPECT_EQ(
                observed_calls,
                ALL_FORMATS.size() * supported_rows);

            PerfStatsCollector::reset();
            unsetenv("LLAMINAR_PERF_STATS_JSON");
        };

        run_k_tile_regime(/*K=*/256, /*forced_k_tiles=*/1);
        run_k_tile_regime(/*K=*/4096, /*forced_k_tiles=*/4);
    }
#endif // x86 NativeQuantised scheduler contract

#if !defined(__aarch64__)
    // Forces or inspects x86 schedules/telemetry; ARM native rows are covered by the NEON gates.
    TEST_F(CPUNativeQuantisedGemvTest, MTP_FusedVerifierKParallel_AllFormatsMatchSerialDecodeRows)
    {
        constexpr int K = 4096;
        constexpr int N0 = 384;
        constexpr int N1 = 320;
        const auto &verifier_rows = kGroupedVerifierRuntimeRows;

        /*
         * This correctness matrix invokes many independent M=1 tensor oracles.
         * Eight workers still exercise the real OpenMP K-partition scheduler,
         * while avoiding thousands of whole-socket fork/join transactions that
         * add no arithmetic or ownership coverage.
         */
        ScopedOMPThreadCount thread_scope(8);
        ScopedCPUVNNIEnv force_k_tiles("LLAMINAR_CPU_VNNI_K_TILES", "4");
        setenv("LLAMINAR_PERF_STATS_JSON", "/tmp/llaminar_cpu_native_quantised_kparallel_grouped_verifier.json", 1);
        PerfStatsCollector::reset();
        ASSERT_EQ(debugEnv().cpu_vnni.k_tiles, 4)
            << "This regression must force the CPU NativeQuantised K-parallel "
               "grouped verifier lane";

        for (const auto &fmt : ALL_FORMATS)
        {
            SCOPED_TRACE(fmt.name);

            auto weights0 = createWeightsForFormat(fmt.name, N0, K);
            auto weights1 = createWeightsForFormat(fmt.name, N1, K);
            ASSERT_NE(weights0, nullptr) << fmt.name << " projection0 weights";
            ASSERT_NE(weights1, nullptr) << fmt.name << " projection1 weights";

            CPUNativeQuantisedGemmKernel kernel0(weights0.get());
            CPUNativeQuantisedGemmKernel kernel1(weights1.get());
            ASSERT_TRUE(kernel0.isValid()) << fmt.name << " projection0 pack";
            ASSERT_TRUE(kernel1.isValid()) << fmt.name << " projection1 pack";

            for (int M : verifier_rows)
            {
                SCOPED_TRACE(std::string("M=") + std::to_string(M));

                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)},
                    -0.75f,
                    0.75f,
                    static_cast<uint32_t>(5100 + M * 17 + fmt.name.size() * 131));
                ASSERT_NE(input, nullptr);

                FP32Tensor grouped0({static_cast<size_t>(M), static_cast<size_t>(N0)});
                FP32Tensor grouped1({static_cast<size_t>(M), static_cast<size_t>(N1)});
                std::vector<ITensorGemm::TensorProjectionDesc> projections = {
                    {&kernel0, &grouped0, N0, nullptr, "mtp_verifier_kparallel_projection0"},
                    {&kernel1, &grouped1, N1, nullptr, "mtp_verifier_kparallel_projection1"}};

                CPUProjectionTestWorkspace workspace(M, K, cpuProjectionTestRequirements(M, {&kernel0, &kernel1}));
                ASSERT_TRUE(kernel0.multiply_fused_verifier_rows_decode_equivalent(
                    input.get(),
                    projections,
                    M,
                    K, nullptr, workspace.get()))
                    << fmt.name << " K-parallel grouped verifier projections failed";

                std::vector<float> serial0(
                    static_cast<size_t>(M) * static_cast<size_t>(N0),
                    0.0f);
                std::vector<float> serial1(
                    static_cast<size_t>(M) * static_cast<size_t>(N1),
                    0.0f);
                for (int row = 0; row < M; ++row)
                {
                    ASSERT_TRUE(multiplyViaTensor(
                        kernel0,
                        input->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                        serial0.data() + static_cast<size_t>(row) * static_cast<size_t>(N0),
                        1,
                        N0,
                        K))
                        << fmt.name << " projection0 serial decode failed at M=" << M
                        << " row=" << row;
                    ASSERT_TRUE(multiplyViaTensor(
                        kernel1,
                        input->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                        serial1.data() + static_cast<size_t>(row) * static_cast<size_t>(N1),
                        1,
                        N1,
                        K))
                        << fmt.name << " projection1 serial decode failed at M=" << M
                        << " row=" << row;
                }

                expectBitwiseEqualFloatRows(
                    fmt.name + std::string(" CPU K-parallel grouped verifier projection0 M=") +
                        std::to_string(M),
                    grouped0.data(),
                    serial0.data(),
                    serial0.size(),
                    static_cast<size_t>(N0));
                expectBitwiseEqualFloatRows(
                    fmt.name + std::string(" CPU K-parallel grouped verifier projection1 M=") +
                        std::to_string(M),
                    grouped1.data(),
                    serial1.data(),
                    serial1.size(),
                    static_cast<size_t>(N1));
            }
        }

        const auto records = PerfStatsCollector::snapshot({
            "kernel.cpu_native_quantised_fused_grouped_verifier_projection_calls",
            "kernel.cpu_native_quantised_fused_verifier_rows_projection_launch"});
        uint64_t fused_grouped_verifier_calls = 0;
        uint64_t grouped_k_parallel_projection_launches = 0;
        for (const auto &record : records)
        {
            if (record.domain == "kernel" &&
                record.name == "cpu_native_quantised_fused_grouped_verifier_projection_calls" &&
                record.kind == PerfStatRecord::Kind::Counter)
            {
                EXPECT_EQ(record.tags.at("k"), std::to_string(K));
                EXPECT_EQ(record.tags.at("projections"), "2");
                fused_grouped_verifier_calls += record.count;
            }
            if (record.domain == "kernel" &&
                record.name ==
                    "cpu_native_quantised_fused_verifier_rows_projection_launch" &&
                record.kind == PerfStatRecord::Kind::Counter)
            {
                EXPECT_EQ(record.tags.at("k"), std::to_string(K));
                EXPECT_EQ(record.tags.at("k_tiles"), "4");
                const int tagged_m = std::stoi(record.tags.at("m"));
                const int tagged_n = std::stoi(record.tags.at("n"));
                const int row_tile =
                    record.tags.at("effective_verifier_policy") == "WideRows"
                        ? 4
                        : 2;
                const int n_chunks = (tagged_n + 63) / 64;
                EXPECT_EQ(
                    record.tags.at("physical_row_tile"),
                    std::to_string(row_tile));
                EXPECT_EQ(
                    record.tags.at("isa"),
                    activeISALevel() == ISALevel::AVX512 ? "AVX512" : "AVX2");
                EXPECT_EQ(
                    record.tags.at("route"),
                    "grouped_k_parallel_row_tiles");
                EXPECT_EQ(
                    record.tags.at("task_grid"),
                    "row_tile_n_chunk_k_tile");
                EXPECT_EQ(record.tags.at("n_block_chunks"), "1");
                EXPECT_GT(
                    std::stoi(record.tags.at("ambient_n_block_chunks")),
                    0);
                EXPECT_EQ(
                    std::stoll(record.tags.at("producer_tasks")),
                    static_cast<long long>(
                        (tagged_m + row_tile - 1) / row_tile) *
                        n_chunks * 4);
                EXPECT_EQ(
                    std::stoll(record.tags.at("reduction_tasks")),
                    static_cast<long long>(tagged_m) * n_chunks);
                EXPECT_EQ(
                    record.tags.at("bundle_scheduler"),
                    "projection_ordered");
                EXPECT_NE(
                    std::find(
                        verifier_rows.begin(), verifier_rows.end(), tagged_m),
                    verifier_rows.end());
                grouped_k_parallel_projection_launches += record.count;
            }
        }
        EXPECT_EQ(
            fused_grouped_verifier_calls,
            ALL_FORMATS.size() * verifier_rows.size())
            << "Every CPU NativeQuantised format and certified runtime-M shape must enter the "
               "fused grouped verifier route under forced K-parallel tiling";
        EXPECT_EQ(
            grouped_k_parallel_projection_launches,
            ALL_FORMATS.size() * verifier_rows.size() * 2)
            << "Each projection must use a shared physical row tile; a one-row "
               "K-part scheduler is not an economical grouped verifier path";

        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }
#endif // x86 NativeQuantised scheduler contract

#if !defined(__aarch64__)
    // Forces or inspects x86 schedules/telemetry; ARM native rows are covered by the NEON gates.
    /**
     * @test Prove every forceable K-partitioned fused row tile is byte exact.
     *
     * Long-K decode uses independent K partials and a fixed increasing-order
     * reduction. Pairwise and AVX-512 WideRows share packed-weight decode over
     * two or four rows respectively, but neither may alter that M=1 partial
     * layout or reduction tree. This matrix forces both candidates for every
     * codebook and canonical runtime M through the real projection-bundle
     * scheduler, then compares all bytes with independent serial decode rows.
     *
     * WideRows is deliberately requested on unsupported AVX2 and M=2 cells as
     * well. Those calls must throw before launch, proving the trainer cannot
     * label a Pairwise execution as a WideRows observation.
     */
    TEST_F(
        CPUNativeQuantisedGemvTest,
        MTP_FusedKPartForcedPoliciesAllFormatsRuntimeMMatchSerialDecodeRows)
    {
        constexpr int K = 4096;
        constexpr int N0 = 384;
        constexpr int N1 = 320;
        constexpr int forced_k_tiles = 4;
        constexpr std::array<VerifierRowsPolicy, 2> policies = {{
            VerifierRowsPolicy::Pairwise,
            VerifierRowsPolicy::WideRows,
        }};
        const auto &verifier_rows = kGroupedVerifierRuntimeRows;

        ScopedOMPThreadCount thread_scope(8);
        ScopedCPUVNNIEnv force_k_tiles(
            "LLAMINAR_CPU_VNNI_K_TILES", "4");
        setenv(
            "LLAMINAR_PERF_STATS_JSON",
            "/tmp/llaminar_cpu_native_quantised_forced_kpart_fused.json",
            1);
        PerfStatsCollector::reset();

        uint64_t expected_projection_launches = 0;
        for (size_t format_index = 0;
             format_index < ALL_FORMATS.size();
             ++format_index)
        {
            const auto &fmt0 = ALL_FORMATS[format_index];
            const auto &fmt1 =
                ALL_FORMATS[(format_index + 1) % ALL_FORMATS.size()];
            SCOPED_TRACE(fmt0.name + std::string("/") + fmt1.name);

            auto weights0 = createWeightsForFormat(fmt0.name, N0, K);
            auto weights1 = createWeightsForFormat(fmt1.name, N1, K);
            ASSERT_NE(weights0, nullptr);
            ASSERT_NE(weights1, nullptr);
            CPUNativeQuantisedGemmKernel kernel0(weights0.get());
            CPUNativeQuantisedGemmKernel kernel1(weights1.get());
            ASSERT_TRUE(kernel0.isValid());
            ASSERT_TRUE(kernel1.isValid());
            const auto &packed0 = kernel0.packedWeights();
            const auto &packed1 = kernel1.packedWeights();
            ASSERT_EQ(packed0.blocks_per_row, packed1.blocks_per_row);

            for (const int M : verifier_rows)
            {
                SCOPED_TRACE(std::string("M=") + std::to_string(M));
                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)},
                    -0.75f,
                    0.75f,
                    static_cast<uint32_t>(
                        0xCA77u + format_index * 977u + M * 131u));
                ASSERT_NE(input, nullptr);

                std::vector<Q8_1Block> quantized_rows(
                    static_cast<size_t>(M) * packed0.blocks_per_row);
                quantize_activations_to_q8_1(
                    input->data(),
                    quantized_rows.data(),
                    M,
                    K,
                    packed0.blocks_per_row);
                std::vector<float> serial0(
                    static_cast<size_t>(M) * N0, 0.0f);
                std::vector<float> serial1(
                    static_cast<size_t>(M) * N1, 0.0f);
                for (int row = 0; row < M; ++row)
                {
                    const Q8_1Block *row_input =
                        quantized_rows.data() +
                        static_cast<size_t>(row) * packed0.blocks_per_row;
                    gemv_native_quantised_preq(
                        packed0,
                        row_input,
                        serial0.data() + static_cast<size_t>(row) * N0, llaminar2::test::NativeQuantisedTestPartialStorage(packed0, 1).span());
                    gemv_native_quantised_preq(
                        packed1,
                        row_input,
                        serial1.data() + static_cast<size_t>(row) * N1, llaminar2::test::NativeQuantisedTestPartialStorage(packed1, 1).span());
                }

                for (const VerifierRowsPolicy policy : policies)
                {
                    SCOPED_TRACE(
                        std::string("policy=") +
                        verifierRowsPolicyName(policy));
                    std::vector<float> grouped0(
                        static_cast<size_t>(M) * N0, 0.0f);
                    std::vector<float> grouped1(
                        static_cast<size_t>(M) * N1, 0.0f);
                    std::array<FusedVerifierRowsDesc, 2> descriptors = {{
                        {
                            .packed = &packed0,
                            .output = grouped0.data(),
                            .N = N0,
                            .ldc = N0,
                            .rows = M,
                            .verifier_schedule = policy,
                        },
                        {
                            .packed = &packed1,
                            .output = grouped1.data(),
                            .N = N1,
                            .ldc = N1,
                            .rows = M,
                            .verifier_schedule = policy,
                        },
                    }};
                    const bool supported =
                        policy == VerifierRowsPolicy::Pairwise ||
                        (activeISALevel() == ISALevel::AVX512 && M >= 3);
                    if (!supported)
                    {
                        EXPECT_THROW(
                            gemm_native_quantised_fused_verifier_rows_preq(
                                quantized_rows.data(),
                                descriptors.data(),
                                llaminar2::test::NativeQuantisedTestPartialStorage(descriptors.data(), descriptors.size(), M).span(),
                                static_cast<int>(descriptors.size()),
                                M,
                                packed0.blocks_per_row),
                            std::invalid_argument);
                        continue;
                    }

                    ASSERT_TRUE(gemm_native_quantised_fused_verifier_rows_preq(
                        quantized_rows.data(),
                        descriptors.data(),
                        llaminar2::test::NativeQuantisedTestPartialStorage(descriptors.data(), descriptors.size(), M).span(),
                        static_cast<int>(descriptors.size()),
                        M,
                        packed0.blocks_per_row));
                    expected_projection_launches += descriptors.size();
                    expectBitwiseEqualFloatRows(
                        fmt0.name + " K-part " +
                            verifierRowsPolicyName(policy) + " M=" +
                            std::to_string(M),
                        grouped0.data(),
                        serial0.data(),
                        grouped0.size(),
                        N0);
                    expectBitwiseEqualFloatRows(
                        fmt1.name + " K-part " +
                            verifierRowsPolicyName(policy) + " M=" +
                            std::to_string(M),
                        grouped1.data(),
                        serial1.data(),
                        grouped1.size(),
                        N1);
                }
            }
        }

        uint64_t observed_projection_launches = 0;
        for (const auto &record : PerfStatsCollector::snapshot(
                 {"kernel.cpu_native_quantised_fused_verifier_rows_projection_launch"}))
        {
            ASSERT_EQ(record.domain, "kernel");
            ASSERT_EQ(
                record.name,
                "cpu_native_quantised_fused_verifier_rows_projection_launch");
            ASSERT_EQ(record.kind, PerfStatRecord::Kind::Counter);
            EXPECT_EQ(record.tags.at("k_tiles"),
                      std::to_string(forced_k_tiles));
            EXPECT_EQ(record.tags.at("route"),
                      "grouped_k_parallel_row_tiles");
            EXPECT_EQ(record.tags.at("task_grid"),
                      "row_tile_n_chunk_k_tile");
            EXPECT_EQ(record.tags.at("n_block_chunks"), "1");
            EXPECT_GT(std::stoi(record.tags.at("ambient_n_block_chunks")), 0);
            EXPECT_EQ(record.tags.at("bundle_scheduler"),
                      "projection_ordered");

            const int M = std::stoi(record.tags.at("m"));
            const int N = std::stoi(record.tags.at("n"));
            const int n_chunks = (N + 63) / 64;
            const std::string &policy =
                record.tags.at("requested_verifier_policy");
            ASSERT_TRUE(policy == "Pairwise" || policy == "WideRows");
            const int row_tile = policy == "WideRows" ? 4 : 2;
            EXPECT_EQ(record.tags.at("effective_verifier_policy"), policy);
            EXPECT_EQ(std::stoi(record.tags.at("physical_row_tile")),
                      row_tile);
            EXPECT_EQ(
                std::stoll(record.tags.at("producer_tasks")),
                static_cast<long long>((M + row_tile - 1) / row_tile) *
                    n_chunks * forced_k_tiles);
            EXPECT_EQ(
                std::stoll(record.tags.at("reduction_tasks")),
                static_cast<long long>(M) * n_chunks);
            observed_projection_launches += record.count;
        }
        EXPECT_EQ(observed_projection_launches, expected_projection_launches);

        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }
#endif // x86 NativeQuantised scheduler contract

#ifdef HAVE_ONEDNN
    TEST_F(CPUNativeQuantisedGemvTest, MTP_FP32FloatingVerifierRowsMatchSerialDecodeAndUseGroupedCounters)
    {
        const int K = 256;
        const int N0 = 192;
        const int N1 = 128;
        const int NDown = 160;
        const auto &verifier_rows = kGroupedVerifierRuntimeRows;

        setenv("LLAMINAR_PERF_STATS_JSON", "/tmp/llaminar_cpu_fp32_grouped_verifier.json", 1);
        PerfStatsCollector::reset();

        auto weights0 = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(N0), static_cast<size_t>(K)}, -0.2f, 0.2f, 8101);
        auto weights1 = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(N1), static_cast<size_t>(K)}, -0.2f, 0.2f, 8102);
        auto weights_down = TestTensorFactory::createFP32Random(
            {static_cast<size_t>(NDown), static_cast<size_t>(K)}, -0.2f, 0.2f, 8103);
        ASSERT_NE(weights0, nullptr);
        ASSERT_NE(weights1, nullptr);
        ASSERT_NE(weights_down, nullptr);

        gemm::FloatingPointGemmKernel kernel0(weights0.get());
        gemm::FloatingPointGemmKernel kernel1(weights1.get());
        gemm::FloatingPointGemmKernel down_kernel(weights_down.get());

        for (int M : verifier_rows)
        {
            SCOPED_TRACE(std::string("FP32 M=") + std::to_string(M));
            auto input = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.75f, 0.75f,
                static_cast<uint32_t>(8200 + M));
            ASSERT_NE(input, nullptr);

            FP32Tensor grouped0({static_cast<size_t>(M), static_cast<size_t>(N0)});
            FP32Tensor grouped1({static_cast<size_t>(M), static_cast<size_t>(N1)});
            std::vector<ITensorGemm::TensorProjectionDesc> grouped_projections = {
                {&kernel0, &grouped0, N0, nullptr, "fp32_proj0"},
                {&kernel1, &grouped1, N1, nullptr, "fp32_proj1"}};
            ASSERT_TRUE(kernel0.multiply_fused_verifier_rows_decode_equivalent(
                input.get(), grouped_projections, M, K))
                << "CPU FP32 grouped verifier projection failed";

            std::vector<float> serial0(static_cast<size_t>(M) * static_cast<size_t>(N0), 0.0f);
            std::vector<float> serial1(static_cast<size_t>(M) * static_cast<size_t>(N1), 0.0f);
            for (int row = 0; row < M; ++row)
            {
                FP32Tensor row_input({size_t{1}, static_cast<size_t>(K)});
                std::memcpy(
                    row_input.mutable_data(),
                    input->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                    static_cast<size_t>(K) * sizeof(float));
                FP32Tensor row0({size_t{1}, static_cast<size_t>(N0)});
                FP32Tensor row1({size_t{1}, static_cast<size_t>(N1)});
                std::vector<ITensorGemm::TensorProjectionDesc> row_projections = {
                    {&kernel0, &row0, N0, nullptr, "fp32_proj0_serial"},
                    {&kernel1, &row1, N1, nullptr, "fp32_proj1_serial"}};

                ASSERT_TRUE(kernel0.multiply_fused_tensor(&row_input, row_projections, 1, K))
                    << "CPU FP32 serial decode projection failed for row " << row;
                std::memcpy(
                    serial0.data() + static_cast<size_t>(row) * static_cast<size_t>(N0),
                    row0.data(),
                    static_cast<size_t>(N0) * sizeof(float));
                std::memcpy(
                    serial1.data() + static_cast<size_t>(row) * static_cast<size_t>(N1),
                    row1.data(),
                    static_cast<size_t>(N1) * sizeof(float));
            }

            EXPECT_EQ(
                std::memcmp(grouped0.data(), serial0.data(), serial0.size() * sizeof(float)),
                0)
                << "CPU FP32 projection 0 grouped verifier rows must be bitwise serial-decode equivalent";
            EXPECT_EQ(
                std::memcmp(grouped1.data(), serial1.data(), serial1.size() * sizeof(float)),
                0)
                << "CPU FP32 projection 1 grouped verifier rows must be bitwise serial-decode equivalent";

            auto gate = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.6f, 0.6f,
                static_cast<uint32_t>(8300 + M));
            auto up = TestTensorFactory::createFP32Random(
                {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.6f, 0.6f,
                static_cast<uint32_t>(8400 + M));
            ASSERT_NE(gate, nullptr);
            ASSERT_NE(up, nullptr);

            CPUProjectionTestWorkspace down_workspace(M, K);
            FP32Tensor grouped_down({static_cast<size_t>(M), static_cast<size_t>(NDown)});
            ASSERT_TRUE(down_kernel.multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                gate.get(), up.get(), &grouped_down, M, NDown, K,
                1.0f, 0.0f, down_workspace.get()))
                << "CPU FP32 grouped verifier SwiGLU-down projection failed";

            std::vector<float> serial_down(static_cast<size_t>(M) * static_cast<size_t>(NDown), 0.0f);
            std::vector<float> swiglu_row(static_cast<size_t>(K), 0.0f);
            for (int row = 0; row < M; ++row)
            {
                primitives::compute_swiglu(
                    gate->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                    up->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                    swiglu_row.data(),
                    K);
                FP32Tensor row_swiglu({size_t{1}, static_cast<size_t>(K)});
                std::memcpy(row_swiglu.mutable_data(), swiglu_row.data(), static_cast<size_t>(K) * sizeof(float));
                FP32Tensor row_down({size_t{1}, static_cast<size_t>(NDown)});
                ASSERT_TRUE(down_kernel.multiply_tensor(&row_swiglu, &row_down, 1, NDown, K))
                    << "CPU FP32 serial SwiGLU-down projection failed for row " << row;
                std::memcpy(
                    serial_down.data() + static_cast<size_t>(row) * static_cast<size_t>(NDown),
                    row_down.data(),
                    static_cast<size_t>(NDown) * sizeof(float));
            }

            EXPECT_EQ(
                std::memcmp(grouped_down.data(), serial_down.data(), serial_down.size() * sizeof(float)),
                0)
                << "CPU FP32 grouped SwiGLU-down rows must be bitwise serial-decode equivalent";
        }

        uint64_t projection_calls = 0;
        for (const auto &record : PerfStatsCollector::snapshot({"kernel.cpu_fp32_grouped_verifier_projection_calls"}))
        {
            if (record.domain == "kernel" &&
                record.name == "cpu_fp32_grouped_verifier_projection_calls" &&
                record.kind == PerfStatRecord::Kind::Counter)
            {
                EXPECT_EQ(record.tags.at("k"), std::to_string(K));
                EXPECT_EQ(record.tags.at("projections"), "2");
                projection_calls += record.count;
            }
        }
        EXPECT_EQ(projection_calls, verifier_rows.size())
            << "CPU FP32 projection verifier must enter the grouped path for every runtime M";

        uint64_t swiglu_calls = 0;
        for (const auto &record : PerfStatsCollector::snapshot({"kernel.cpu_fp32_grouped_verifier_swiglu_down_calls"}))
        {
            if (record.domain == "kernel" &&
                record.name == "cpu_fp32_grouped_verifier_swiglu_down_calls" &&
                record.kind == PerfStatRecord::Kind::Counter)
            {
                EXPECT_EQ(record.tags.at("k"), std::to_string(K));
                EXPECT_EQ(record.tags.at("n"), std::to_string(NDown));
                swiglu_calls += record.count;
            }
        }
        EXPECT_EQ(swiglu_calls, verifier_rows.size())
            << "CPU FP32 SwiGLU-down verifier must enter the grouped path for every runtime M";

        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }

    TEST_F(CPUNativeQuantisedGemvTest, MTP_FP16BF16FloatingVerifierRowsMatchSerialDecodeAndUseGroupedCounters)
    {
        /**
         * MTP publication can only trust grouped verifier rows when every row
         * is bitwise identical to the backend's own one-row decode contract.
         * This regression sweeps the two 16-bit floating tensor formats through
         * the CPU floating GEMM grouped verifier hook.  The hook must execute a
         * real grouped implementation and report its perfstats counter; a
         * hidden serial replay or unsupported false return would fail here.
         */
        const int K = 192;
        const int N0 = 96;
        const int N1 = 64;
        const int NDown = 80;
        const auto &verifier_rows = kGroupedVerifierRuntimeRows;

        setenv("LLAMINAR_PERF_STATS_JSON", "/tmp/llaminar_cpu_fp16_bf16_grouped_verifier.json", 1);
        PerfStatsCollector::reset();

        auto run_fp16_case = [&]()
        {
            auto weights0 = TestTensorFactory::createFP16Random(
                {static_cast<size_t>(N0), static_cast<size_t>(K)}, -0.25f, 0.25f, 9101);
            auto weights1 = TestTensorFactory::createFP16Random(
                {static_cast<size_t>(N1), static_cast<size_t>(K)}, -0.25f, 0.25f, 9102);
            auto weights_down = TestTensorFactory::createFP16Random(
                {static_cast<size_t>(NDown), static_cast<size_t>(K)}, -0.25f, 0.25f, 9103);
            ASSERT_NE(weights0, nullptr);
            ASSERT_NE(weights1, nullptr);
            ASSERT_NE(weights_down, nullptr);

            gemm::FloatingPointGemmKernel kernel0(weights0.get());
            gemm::FloatingPointGemmKernel kernel1(weights1.get());
            gemm::FloatingPointGemmKernel down_kernel(weights_down.get());

            for (int M : verifier_rows)
            {
                SCOPED_TRACE(std::string("FP16 M=") + std::to_string(M));
                auto input = TestTensorFactory::createFP16Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.75f, 0.75f,
                    static_cast<uint32_t>(9200 + M));
                ASSERT_NE(input, nullptr);

                FP32Tensor grouped0({static_cast<size_t>(M), static_cast<size_t>(N0)});
                FP32Tensor grouped1({static_cast<size_t>(M), static_cast<size_t>(N1)});
                std::vector<ITensorGemm::TensorProjectionDesc> grouped_projections = {
                    {&kernel0, &grouped0, N0, nullptr, "fp16_proj0"},
                    {&kernel1, &grouped1, N1, nullptr, "fp16_proj1"}};
                ASSERT_TRUE(kernel0.multiply_fused_verifier_rows_decode_equivalent(
                    input.get(), grouped_projections, M, K));

                std::vector<float> serial0(static_cast<size_t>(M) * static_cast<size_t>(N0), 0.0f);
                std::vector<float> serial1(static_cast<size_t>(M) * static_cast<size_t>(N1), 0.0f);
                for (int row = 0; row < M; ++row)
                {
                    std::vector<uint16_t> row_bits(static_cast<size_t>(K));
                    std::memcpy(
                        row_bits.data(),
                        input->typed_data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                        static_cast<size_t>(K) * sizeof(uint16_t));
                    FP16Tensor row_input({size_t{1}, static_cast<size_t>(K)}, row_bits);
                    FP32Tensor row0({size_t{1}, static_cast<size_t>(N0)});
                    FP32Tensor row1({size_t{1}, static_cast<size_t>(N1)});

                    ASSERT_TRUE(kernel0.multiply_tensor(&row_input, &row0, 1, N0, K));
                    ASSERT_TRUE(kernel1.multiply_tensor(&row_input, &row1, 1, N1, K));
                    std::memcpy(
                        serial0.data() + static_cast<size_t>(row) * static_cast<size_t>(N0),
                        row0.data(),
                        static_cast<size_t>(N0) * sizeof(float));
                    std::memcpy(
                        serial1.data() + static_cast<size_t>(row) * static_cast<size_t>(N1),
                        row1.data(),
                        static_cast<size_t>(N1) * sizeof(float));
                }

                EXPECT_EQ(std::memcmp(grouped0.data(), serial0.data(), serial0.size() * sizeof(float)), 0);
                EXPECT_EQ(std::memcmp(grouped1.data(), serial1.data(), serial1.size() * sizeof(float)), 0);

                auto gate = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.6f, 0.6f,
                    static_cast<uint32_t>(9500 + M));
                auto up = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.6f, 0.6f,
                    static_cast<uint32_t>(9600 + M));
                ASSERT_NE(gate, nullptr);
                ASSERT_NE(up, nullptr);

                CPUProjectionTestWorkspace down_workspace(M, K);
                FP32Tensor grouped_down({static_cast<size_t>(M), static_cast<size_t>(NDown)});
                ASSERT_TRUE(down_kernel.multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                    gate.get(), up.get(), &grouped_down, M, NDown, K,
                    1.0f, 0.0f, down_workspace.get()))
                    << "CPU FP16 grouped verifier SwiGLU/down failed";

                std::vector<float> serial_down(static_cast<size_t>(M) * static_cast<size_t>(NDown), 0.0f);
                for (int row = 0; row < M; ++row)
                {
                    FP32Tensor gate_row({size_t{1}, static_cast<size_t>(K)});
                    FP32Tensor up_row({size_t{1}, static_cast<size_t>(K)});
                    FP32Tensor down_row({size_t{1}, static_cast<size_t>(NDown)});
                    std::memcpy(
                        gate_row.mutable_data(),
                        gate->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                        static_cast<size_t>(K) * sizeof(float));
                    std::memcpy(
                        up_row.mutable_data(),
                        up->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                        static_cast<size_t>(K) * sizeof(float));
                    ASSERT_TRUE(down_kernel.multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                        &gate_row, &up_row, &down_row, 1, NDown, K,
                        1.0f, 0.0f, down_workspace.get()))
                        << "CPU FP16 serial verifier SwiGLU/down failed for row " << row;
                    std::memcpy(
                        serial_down.data() + static_cast<size_t>(row) * static_cast<size_t>(NDown),
                        down_row.data(),
                        static_cast<size_t>(NDown) * sizeof(float));
                }

                EXPECT_EQ(
                    std::memcmp(grouped_down.data(), serial_down.data(), serial_down.size() * sizeof(float)),
                    0)
                    << "CPU FP16 grouped SwiGLU/down rows must be bitwise serial-decode equivalent";
            }
        };

        auto run_bf16_case = [&]()
        {
            auto weights0 = TestTensorFactory::createBF16Random(
                {static_cast<size_t>(N0), static_cast<size_t>(K)}, -0.25f, 0.25f, 9301);
            auto weights1 = TestTensorFactory::createBF16Random(
                {static_cast<size_t>(N1), static_cast<size_t>(K)}, -0.25f, 0.25f, 9302);
            auto weights_down = TestTensorFactory::createBF16Random(
                {static_cast<size_t>(NDown), static_cast<size_t>(K)}, -0.25f, 0.25f, 9303);
            ASSERT_NE(weights0, nullptr);
            ASSERT_NE(weights1, nullptr);
            ASSERT_NE(weights_down, nullptr);

            gemm::FloatingPointGemmKernel kernel0(weights0.get());
            gemm::FloatingPointGemmKernel kernel1(weights1.get());
            gemm::FloatingPointGemmKernel down_kernel(weights_down.get());

            for (int M : verifier_rows)
            {
                SCOPED_TRACE(std::string("BF16 M=") + std::to_string(M));
                auto input = TestTensorFactory::createBF16Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.75f, 0.75f,
                    static_cast<uint32_t>(9400 + M));
                ASSERT_NE(input, nullptr);

                FP32Tensor grouped0({static_cast<size_t>(M), static_cast<size_t>(N0)});
                FP32Tensor grouped1({static_cast<size_t>(M), static_cast<size_t>(N1)});
                std::vector<ITensorGemm::TensorProjectionDesc> grouped_projections = {
                    {&kernel0, &grouped0, N0, nullptr, "bf16_proj0"},
                    {&kernel1, &grouped1, N1, nullptr, "bf16_proj1"}};
                ASSERT_TRUE(kernel0.multiply_fused_verifier_rows_decode_equivalent(
                    input.get(), grouped_projections, M, K));

                std::vector<float> serial0(static_cast<size_t>(M) * static_cast<size_t>(N0), 0.0f);
                std::vector<float> serial1(static_cast<size_t>(M) * static_cast<size_t>(N1), 0.0f);
                for (int row = 0; row < M; ++row)
                {
                    std::vector<uint16_t> row_bits(static_cast<size_t>(K));
                    std::memcpy(
                        row_bits.data(),
                        input->typed_data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                        static_cast<size_t>(K) * sizeof(uint16_t));
                    BF16Tensor row_input({size_t{1}, static_cast<size_t>(K)}, row_bits);
                    FP32Tensor row0({size_t{1}, static_cast<size_t>(N0)});
                    FP32Tensor row1({size_t{1}, static_cast<size_t>(N1)});

                    ASSERT_TRUE(kernel0.multiply_tensor(&row_input, &row0, 1, N0, K));
                    ASSERT_TRUE(kernel1.multiply_tensor(&row_input, &row1, 1, N1, K));
                    std::memcpy(
                        serial0.data() + static_cast<size_t>(row) * static_cast<size_t>(N0),
                        row0.data(),
                        static_cast<size_t>(N0) * sizeof(float));
                    std::memcpy(
                        serial1.data() + static_cast<size_t>(row) * static_cast<size_t>(N1),
                        row1.data(),
                        static_cast<size_t>(N1) * sizeof(float));
                }

                EXPECT_EQ(std::memcmp(grouped0.data(), serial0.data(), serial0.size() * sizeof(float)), 0);
                EXPECT_EQ(std::memcmp(grouped1.data(), serial1.data(), serial1.size() * sizeof(float)), 0);

                auto gate = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.6f, 0.6f,
                    static_cast<uint32_t>(9700 + M));
                auto up = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(K)}, -0.6f, 0.6f,
                    static_cast<uint32_t>(9800 + M));
                ASSERT_NE(gate, nullptr);
                ASSERT_NE(up, nullptr);

                CPUProjectionTestWorkspace down_workspace(M, K);
                FP32Tensor grouped_down({static_cast<size_t>(M), static_cast<size_t>(NDown)});
                ASSERT_TRUE(down_kernel.multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                    gate.get(), up.get(), &grouped_down, M, NDown, K,
                    1.0f, 0.0f, down_workspace.get()))
                    << "CPU BF16 grouped verifier SwiGLU/down failed";

                std::vector<float> serial_down(static_cast<size_t>(M) * static_cast<size_t>(NDown), 0.0f);
                for (int row = 0; row < M; ++row)
                {
                    FP32Tensor gate_row({size_t{1}, static_cast<size_t>(K)});
                    FP32Tensor up_row({size_t{1}, static_cast<size_t>(K)});
                    FP32Tensor down_row({size_t{1}, static_cast<size_t>(NDown)});
                    std::memcpy(
                        gate_row.mutable_data(),
                        gate->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                        static_cast<size_t>(K) * sizeof(float));
                    std::memcpy(
                        up_row.mutable_data(),
                        up->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                        static_cast<size_t>(K) * sizeof(float));
                    ASSERT_TRUE(down_kernel.multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                        &gate_row, &up_row, &down_row, 1, NDown, K,
                        1.0f, 0.0f, down_workspace.get()))
                        << "CPU BF16 serial verifier SwiGLU/down failed for row " << row;
                    std::memcpy(
                        serial_down.data() + static_cast<size_t>(row) * static_cast<size_t>(NDown),
                        down_row.data(),
                        static_cast<size_t>(NDown) * sizeof(float));
                }

                EXPECT_EQ(
                    std::memcmp(grouped_down.data(), serial_down.data(), serial_down.size() * sizeof(float)),
                    0)
                    << "CPU BF16 grouped SwiGLU/down rows must be bitwise serial-decode equivalent";
            }
        };

        run_fp16_case();
        run_bf16_case();

        uint64_t fp16_calls = 0;
        uint64_t bf16_calls = 0;
        for (const auto &record : PerfStatsCollector::snapshot({"kernel.cpu_floating_grouped_verifier_projection_calls"}))
        {
            if (record.domain != "kernel" ||
                record.name != "cpu_floating_grouped_verifier_projection_calls" ||
                record.kind != PerfStatRecord::Kind::Counter)
            {
                continue;
            }
            EXPECT_EQ(record.tags.at("k"), std::to_string(K));
            EXPECT_EQ(record.tags.at("projections"), "2");
            if (record.tags.at("dtype") == "fp16")
                fp16_calls += record.count;
            else if (record.tags.at("dtype") == "bf16")
                bf16_calls += record.count;
        }
        EXPECT_EQ(fp16_calls, verifier_rows.size());
        EXPECT_EQ(bf16_calls, verifier_rows.size());

        uint64_t fp16_swiglu_calls = 0;
        uint64_t bf16_swiglu_calls = 0;
        for (const auto &record : PerfStatsCollector::snapshot({"kernel.cpu_floating_grouped_verifier_swiglu_down_calls"}))
        {
            if (record.domain != "kernel" ||
                record.name != "cpu_floating_grouped_verifier_swiglu_down_calls" ||
                record.kind != PerfStatRecord::Kind::Counter ||
                record.tags.at("n") != std::to_string(NDown) ||
                record.tags.at("k") != std::to_string(K))
            {
                continue;
            }
            const int m_tag = std::stoi(record.tags.at("m"));
            if (std::find(
                    verifier_rows.begin(), verifier_rows.end(), m_tag) ==
                verifier_rows.end())
                continue;
            if (record.tags.at("dtype") == "fp16")
                fp16_swiglu_calls += record.count;
            else if (record.tags.at("dtype") == "bf16")
                bf16_swiglu_calls += record.count;
        }
        EXPECT_EQ(fp16_swiglu_calls, verifier_rows.size());
        EXPECT_EQ(bf16_swiglu_calls, verifier_rows.size());

        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }

    /**
     * @brief Prove dense GPU-aligned floating experts use one CPU/GPU arithmetic tree.
     *
     * The historical floating MoE device tests used diagonal matrices, which
     * removed reduction-order ambiguity and therefore could not detect a CPU
     * expert changing its answer after promotion. This regression uses dense
     * K>256 matrices, multiple rows, and every floating storage precision. It
     * checks gate, up, deterministic SwiGLU, and down checkpoints against the
     * canonical 256-lane tree consumed by CUDA and ROCm.
     */
    TEST_F(
        CPUNativeQuantisedGemvTest,
        GPUAlignedFloatingExpertsAllFormatsMatchCanonicalDenseTree)
    {
        constexpr int M = 3;
        constexpr int DModel = 517;
        constexpr int Intermediate = 263;
        constexpr int OutputWidth = 41;

        struct FormatCase
        {
            TensorType type;
            const char *label;
        };
        constexpr std::array<FormatCase, 3> formats{{
            {TensorType::FP16, "FP16"},
            {TensorType::BF16, "BF16"},
            {TensorType::FP32, "FP32"},
        }};

        auto make_weight = [](
                               TensorType type,
                               const std::vector<size_t> &shape,
                               const std::vector<float> &values)
            -> std::unique_ptr<TensorBase>
        {
            switch (type)
            {
            case TensorType::FP16:
            {
                auto tensor = TestTensorFactory::createFP16(shape);
                tensor->from_fp32(values.data(), values.size());
                return tensor;
            }
            case TensorType::BF16:
            {
                auto tensor = TestTensorFactory::createBF16(shape);
                tensor->from_fp32(values.data(), values.size());
                return tensor;
            }
            case TensorType::FP32:
            {
                auto tensor = TestTensorFactory::createFP32(shape);
                std::copy(
                    values.begin(), values.end(), tensor->mutable_data());
                return tensor;
            }
            default:
                throw std::invalid_argument(
                    "GPU-aligned floating expert test received non-floating type");
            }
        };

        std::vector<float> input_values(
            static_cast<size_t>(M) * DModel);
        for (size_t index = 0; index < input_values.size(); ++index)
        {
            const int centered =
                static_cast<int>((index * 29u + index / 7u) % 67u) - 33;
            input_values[index] =
                static_cast<float>(centered) * 0.015625f;
        }
        FP32Tensor input({static_cast<size_t>(M),
                          static_cast<size_t>(DModel)});
        std::copy(
            input_values.begin(), input_values.end(), input.mutable_data());

        auto dense_values = [](size_t count, uint32_t seed)
        {
            std::vector<float> values(count);
            for (size_t index = 0; index < count; ++index)
            {
                const int centered = static_cast<int>(
                    (index * 37u + seed * 17u + index / 11u) % 97u) - 48;
                values[index] = static_cast<float>(centered) * 0.00390625f;
            }
            return values;
        };

        for (size_t format_index = 0;
             format_index < formats.size();
             ++format_index)
        {
            const auto &format = formats[format_index];
            SCOPED_TRACE(format.label);
            auto gate_source = dense_values(
                static_cast<size_t>(Intermediate) * DModel,
                110u + static_cast<uint32_t>(format_index));
            auto up_source = dense_values(
                static_cast<size_t>(Intermediate) * DModel,
                210u + static_cast<uint32_t>(format_index));
            auto down_source = dense_values(
                static_cast<size_t>(OutputWidth) * Intermediate,
                310u + static_cast<uint32_t>(format_index));
            auto gate_weight = make_weight(
                format.type,
                {static_cast<size_t>(Intermediate),
                 static_cast<size_t>(DModel)},
                gate_source);
            auto up_weight = make_weight(
                format.type,
                {static_cast<size_t>(Intermediate),
                 static_cast<size_t>(DModel)},
                up_source);
            auto down_weight = make_weight(
                format.type,
                {static_cast<size_t>(OutputWidth),
                 static_cast<size_t>(Intermediate)},
                down_source);

            std::vector<float> rounded_gate(gate_source.size());
            std::vector<float> rounded_up(up_source.size());
            std::vector<float> rounded_down(down_source.size());
            gate_weight->to_fp32(rounded_gate.data());
            up_weight->to_fp32(rounded_up.data());
            down_weight->to_fp32(rounded_down.data());

            using Policy = gemm::FloatingPointGemmKernel::NumericalPolicy;
            gemm::FloatingPointGemmKernel gate_kernel(
                gate_weight.get(), Policy::GPUAlignedExpert);
            gemm::FloatingPointGemmKernel up_kernel(
                up_weight.get(), Policy::GPUAlignedExpert);
            gemm::FloatingPointGemmKernel down_kernel(
                down_weight.get(), Policy::GPUAlignedExpert);
            FP32Tensor observed_gate({static_cast<size_t>(M),
                                      static_cast<size_t>(Intermediate)});
            FP32Tensor observed_up({static_cast<size_t>(M),
                                    static_cast<size_t>(Intermediate)});
            FP32Tensor observed_down({static_cast<size_t>(M),
                                      static_cast<size_t>(OutputWidth)});
            CPUProjectionTestWorkspace down_workspace(M, Intermediate);
            ASSERT_TRUE(gate_kernel.multiply_tensor(
                &input, &observed_gate, M, Intermediate, DModel));
            ASSERT_TRUE(up_kernel.multiply_tensor(
                &input, &observed_up, M, Intermediate, DModel));
            ASSERT_TRUE(down_kernel.multiply_tensor_with_fused_swiglu(
                &observed_gate,
                &observed_up,
                &observed_down,
                M,
                OutputWidth,
                Intermediate, 1.0f, 0.0f, down_workspace.get()));

            /*
             * Production sparse execution enters a projection bundle rather
             * than calling each GEMM directly. Exercise both the ordinary M=1
             * capable bundle and the grouped-verifier entry point: neither may
             * discard the GPU-aligned expert engine's cross-tier numerical policy while
             * selecting a faster CPU primitive.
             */
            FP32Tensor bundled_gate({static_cast<size_t>(M),
                                     static_cast<size_t>(Intermediate)});
            FP32Tensor bundled_up({static_cast<size_t>(M),
                                   static_cast<size_t>(Intermediate)});
            std::vector<ITensorGemm::TensorProjectionDesc>
                bundled_projections{
                    {&gate_kernel,
                     &bundled_gate,
                     Intermediate,
                     nullptr,
                     "gpu_aligned_gate"},
                    {&up_kernel,
                     &bundled_up,
                     Intermediate,
                     nullptr,
                     "gpu_aligned_up"},
                };
            ASSERT_TRUE(gate_kernel.multiply_fused_tensor(
                &input,
                bundled_projections,
                M,
                DModel));

            FP32Tensor verifier_gate({static_cast<size_t>(M),
                                      static_cast<size_t>(Intermediate)});
            FP32Tensor verifier_up({static_cast<size_t>(M),
                                    static_cast<size_t>(Intermediate)});
            std::vector<ITensorGemm::TensorProjectionDesc>
                verifier_projections{
                    {&gate_kernel,
                     &verifier_gate,
                     Intermediate,
                     nullptr,
                     "gpu_aligned_verifier_gate"},
                    {&up_kernel,
                     &verifier_up,
                     Intermediate,
                     nullptr,
                     "gpu_aligned_verifier_up"},
                };
            ASSERT_TRUE(
                gate_kernel.multiply_fused_verifier_rows_decode_equivalent(
                    &input,
                    verifier_projections,
                    M,
                    DModel));
            FP32Tensor verifier_down({static_cast<size_t>(M),
                                      static_cast<size_t>(OutputWidth)});
            ASSERT_TRUE(
                down_kernel.
                    multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                        &verifier_gate,
                        &verifier_up,
                        &verifier_down,
                        M,
                        OutputWidth,
                        Intermediate, 1.0f, 0.0f, down_workspace.get()));

            std::vector<float> expected_gate(
                static_cast<size_t>(M) * Intermediate);
            std::vector<float> expected_up(expected_gate.size());
            for (int row = 0; row < M; ++row)
            {
                for (int column = 0; column < Intermediate; ++column)
                {
                    std::array<float, 1> gate_result{};
                    std::array<float, 1> up_result{};
                    floating_expert_numerical_contract::dotRows<1>(
                        1,
                        DModel,
                        [&](int, int k)
                        {
                            return input_values[
                                static_cast<size_t>(row) * DModel + k];
                        },
                        [&](int k)
                        {
                            return rounded_gate[
                                static_cast<size_t>(column) * DModel + k];
                        },
                        gate_result);
                    floating_expert_numerical_contract::dotRows<1>(
                        1,
                        DModel,
                        [&](int, int k)
                        {
                            return input_values[
                                static_cast<size_t>(row) * DModel + k];
                        },
                        [&](int k)
                        {
                            return rounded_up[
                                static_cast<size_t>(column) * DModel + k];
                        },
                        up_result);
                    expected_gate[
                        static_cast<size_t>(row) * Intermediate + column] =
                        gate_result[0];
                    expected_up[
                        static_cast<size_t>(row) * Intermediate + column] =
                        up_result[0];
                }
            }

            std::vector<float> expected_down(
                static_cast<size_t>(M) * OutputWidth);
            for (int row = 0; row < M; ++row)
            {
                for (int column = 0; column < OutputWidth; ++column)
                {
                    std::array<float, 1> result{};
                    floating_expert_numerical_contract::dotRows<1>(
                        1,
                        Intermediate,
                        [&](int, int k)
                        {
                            const size_t index =
                                static_cast<size_t>(row) * Intermediate + k;
                            return floating_expert_numerical_contract::
                                swigluValue(
                                    expected_gate[index],
                                    expected_up[index]);
                        },
                        [&](int k)
                        {
                            return rounded_down[
                                static_cast<size_t>(column) * Intermediate +
                                k];
                        },
                        result);
                    expected_down[
                        static_cast<size_t>(row) * OutputWidth + column] =
                        result[0];
                }
            }

            EXPECT_EQ(
                std::memcmp(
                    observed_gate.data(),
                    expected_gate.data(),
                    expected_gate.size() * sizeof(float)),
                0);
            EXPECT_EQ(
                std::memcmp(
                    observed_up.data(),
                    expected_up.data(),
                    expected_up.size() * sizeof(float)),
                0);
            EXPECT_EQ(
                std::memcmp(
                    bundled_gate.data(),
                    expected_gate.data(),
                    expected_gate.size() * sizeof(float)),
                0);
            EXPECT_EQ(
                std::memcmp(
                    bundled_up.data(),
                    expected_up.data(),
                    expected_up.size() * sizeof(float)),
                0);
            EXPECT_EQ(
                std::memcmp(
                    verifier_gate.data(),
                    expected_gate.data(),
                    expected_gate.size() * sizeof(float)),
                0);
            EXPECT_EQ(
                std::memcmp(
                    verifier_up.data(),
                    expected_up.data(),
                    expected_up.size() * sizeof(float)),
                0);
            EXPECT_EQ(
                std::memcmp(
                    observed_down.data(),
                    expected_down.data(),
                    expected_down.size() * sizeof(float)),
                0);
            EXPECT_EQ(
                std::memcmp(
                    verifier_down.data(),
                    expected_down.data(),
                    expected_down.size() * sizeof(float)),
                0);
        }
    }
#endif

    TEST_F(CPUNativeQuantisedGemvTest, MTP_VerifierPolicyIsTotalAcrossPositiveThreadRegimes)
    {
        /**
         * Exact overlays remain scoped to their measured OpenMP width, while
         * the learned generic tree evaluates wave geometry with the positive
         * runtime team size. Exercise non-power-of-two, measured, physical
         * core, SMT-sized, and oversized teams through the production resolver.
         */
        const int N = 128;
        const int K = 256;
        const int M = 3;

        auto weights = createWeightsForFormat("Q8_K", N, K);
        ASSERT_NE(weights, nullptr);

        CPUNativeQuantisedGemmKernel kernel(weights.get());
        ASSERT_TRUE(kernel.isValid());
        const auto &packed = kernel.packedWeights();
        const int original_threads = omp_get_max_threads();
        for (const int threads : {1, 3, 7, 27, 28, 31, 56, 112})
        {
            SCOPED_TRACE(::testing::Message() << "threads=" << threads);
            omp_set_num_threads(threads);
#if defined(__aarch64__)
            // ARM native planning is total for every positive team width.
            FusedVerifierRowsDesc descriptor{.packed = &packed, .N = N, .ldc = N, .rows = M};
            EXPECT_NO_THROW((void)planNativeQuantisedFusedRows({&descriptor, 1}, M, threads));
#else
            EXPECT_NO_THROW((void)selectVerifierRowsPolicy(packed, M, N, K));
#endif
        }
        omp_set_num_threads(original_threads);
    }

#if !defined(__aarch64__)
    // Forces or inspects x86 schedules/telemetry; ARM native rows are covered by the NEON gates.
    TEST_F(CPUNativeQuantisedGemvTest, MTP_VerifierRoutePublishesBuildAndRuntimeISA)
    {
        /**
         * The trainer treats build ISA and effective runtime ISA as policy-key
         * dimensions. This regression exercises the production grouped entry
         * point, checks byte equality against serial M=1 rows, and then proves
         * the route counter publishes the same dimensions consumed by the
         * strong-evidence adapter.
         */
        constexpr int M = 3;
        constexpr int N = 128;
        constexpr int K = 256;
        auto weights = createWeightsForFormat("Q8_K", N, K);
        ASSERT_NE(weights, nullptr);
        CPUNativeQuantisedGemmKernel kernel(weights.get());
        ASSERT_TRUE(kernel.isValid());
        const auto &packed = kernel.packedWeights();

        std::mt19937 rng(0x15A5u);
        std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
        std::vector<float> input(static_cast<size_t>(M) * K);
        for (float &value : input)
            value = distribution(rng);

        std::vector<Q8_1Block> quantized(
            static_cast<size_t>(M) * packed.blocks_per_row);
        quantize_activations_to_q8_1(
            input.data(),
            quantized.data(),
            M,
            K,
            packed.blocks_per_row);
        std::vector<float> grouped(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> serial(static_cast<size_t>(M) * N, 0.0f);

        setenv("LLAMINAR_PERF_STATS_JSON", "1", 1);
        PerfStatsCollector::reset();
        const VerifierRowsPolicy requested_policy =
            activeISALevel() == ISALevel::AVX512
                ? VerifierRowsPolicy::WideRows
                : VerifierRowsPolicy::Pairwise;
        gemm_native_quantised_preq_decode_equivalent_rows(
            packed,
            quantized.data(),
            grouped.data(), llaminar2::test::NativeQuantisedTestPartialStorage(packed, M).span(),
            M,
            N,
            ISAPath::AUTO,
            requested_policy);
        for (int row = 0; row < M; ++row)
        {
            gemv_native_quantised_preq(
                packed,
                quantized.data() +
                    static_cast<size_t>(row) * packed.blocks_per_row,
                serial.data() + static_cast<size_t>(row) * N, llaminar2::test::NativeQuantisedTestPartialStorage(packed, 1).span(),
                ISAPath::AUTO);
        }
        expectBitwiseEqualFloatRows(
            "CPU ISA-aware verifier telemetry probe",
            grouped.data(),
            serial.data(),
            grouped.size(),
            N);

        const char *expected_runtime_isa =
            activeISALevel() == ISALevel::AVX512 ? "AVX512" : "AVX2";
        const char *expected_policy =
            activeISALevel() == ISALevel::AVX512 ? "WideRows" : "Pairwise";
        uint64_t route_count = 0;
        for (const auto &record : PerfStatsCollector::snapshot(
                 {"kernel.cpu_native_quantised_verifier_rows_launch"}))
        {
            if (record.name != "cpu_native_quantised_verifier_rows_launch")
                continue;
            EXPECT_EQ(record.tags.at("build_isa"),
                      compiledNativeQuantisedBuildISAName());
            EXPECT_EQ(record.tags.at("isa"), expected_runtime_isa);
            EXPECT_EQ(record.tags.at("requested_policy"), expected_policy);
            EXPECT_EQ(record.tags.at("effective_policy"), expected_policy);
            EXPECT_EQ(record.tags.at("threads"),
                      std::to_string(omp_get_max_threads()));
            route_count += record.count;
        }
        EXPECT_EQ(route_count, 1u);
        PerfStatsCollector::reset();
        unsetenv("LLAMINAR_PERF_STATS_JSON");
    }
#endif // x86 NativeQuantised scheduler contract

    TEST_F(CPUNativeQuantisedGemvTest, MTP_SmallM_Qwen36ShapesMatchSerialDecodeRows)
    {
        struct Shape
        {
            const char *name;
            const char *format;
            int N;
            int K;
        };

        static const std::array<Shape, 9> shapes = {{
            {"DenseGDNInner_Q4_K", "Q4_K", 10240, 5120},
            {"DenseGDNZ_Q4_K", "Q4_K", 6144, 5120},
            {"DenseGDNOut_Q4_K", "Q4_K", 5120, 6144},
            /*
             * Qwen3.6 Q4_K_S stores several output projections as Q5_K even
             * when adjacent in-projections are Q4_K.  The grouped verifier
             * path must prove the exact production codebook, not just a shape
             * alias, because Q5_K uses the asymmetric K-quant decode path.
             */
            {"DenseGDNOut_Q5_K", "Q5_K", 5120, 6144},
            {"DenseAttentionWo_Q4_K", "Q4_K", 5120, 6144},
            {"DenseFFNDown_Q5_K", "Q5_K", 5120, 17408},
            {"MoEGateUp_IQ2_S", "IQ2_S", 512, 256},
            {"MoEDown_IQ4_XS", "IQ4_XS", 256, 512},
            {"MoEBlock_IQ3_S", "IQ3_S", 7168, 5120},
        }};
        static const std::array<int, 3> verifier_rows = {2, 3, 4};

        for (const auto &shape : shapes)
        {
            SCOPED_TRACE(shape.name);
            auto weights = createWeightsForFormat(
                shape.format,
                static_cast<size_t>(shape.N),
                static_cast<size_t>(shape.K));
            ASSERT_NE(weights, nullptr) << "Failed to create " << shape.format
                                        << " weights for " << shape.name;

            CPUNativeQuantisedGemmKernel kernel(weights.get());
            ASSERT_TRUE(kernel.isValid()) << shape.name << " failed to pack";

            for (const int M : verifier_rows)
            {
                SCOPED_TRACE(std::string("M=") + std::to_string(M));
                auto input = TestTensorFactory::createFP32Random(
                    {static_cast<size_t>(M), static_cast<size_t>(shape.K)}, -1.0f, 1.0f,
                    static_cast<uint32_t>(2200 + shape.N + shape.K + M));
                ASSERT_NE(input, nullptr);

                FP32Tensor batched({static_cast<size_t>(M), static_cast<size_t>(shape.N)});
                std::vector<ITensorGemm::TensorProjectionDesc> projections = {
                    {&kernel, &batched, shape.N, nullptr, "qwen36_verifier_projection"}};
                CPUProjectionTestWorkspace workspace(M, shape.K, kernel.getWorkspaceRequirements(M));
                ASSERT_TRUE(kernel.multiply_fused_verifier_rows_decode_equivalent(
                    input.get(), projections, M, shape.K, nullptr, workspace.get()))
                    << shape.name << " grouped verifier GEMM hook failed";

                std::vector<float> serial(
                    static_cast<size_t>(M) * static_cast<size_t>(shape.N), 0.0f);
                for (int row = 0; row < M; ++row)
                {
                    ASSERT_TRUE(multiplyViaTensor(
                        kernel,
                        input->data() + static_cast<size_t>(row) * static_cast<size_t>(shape.K),
                        serial.data() + static_cast<size_t>(row) * static_cast<size_t>(shape.N),
                        1,
                        shape.N,
                        shape.K))
                        << shape.name << " serial decode GEMV failed at row=" << row;
                }

                expectBitwiseEqualFloatRows(
                    std::string(shape.name) + " CPU grouped verifier rows M=" +
                        std::to_string(M),
                    batched.data(),
                    serial.data(),
                    static_cast<size_t>(M) * static_cast<size_t>(shape.N),
                    static_cast<size_t>(shape.N));
            }
        }
    }

    TEST_F(CPUNativeQuantisedGemvTest, MTP_RealQwen36GDNOutputWeightsMatchSerialDecodeRows)
    {
        const auto model_path = qwen36DenseModelPath();
        if (!std::filesystem::exists(model_path))
        {
            GTEST_SKIP() << "Qwen3.6 dense GGUF not found at " << model_path
                         << "; set LLAMINAR_QWEN36_DENSE_MODEL to run this real-weight regression";
        }

        ModelLoader loader;
        loader.setUseMmap(true);
        ASSERT_TRUE(loader.loadModel(model_path.string()))
            << "Failed to load Qwen3.6 dense model header from " << model_path;

        /*
         * The full CPU grouped-verifier parity regression first diverged at
         * these GDN output projections.  This focused test proves the exact
         * production weights and codebooks against the serial decode GEMV path
         * before we blame graph state wiring.
         */
        const std::array<const char *, 2> tensors = {
            "blk.6.ssm_out.weight",
            "blk.24.ssm_out.weight"};
        struct ActivationCase
        {
            const char *label;
            float min_value;
            float max_value;
            uint32_t seed_base;
        };
        const std::array<ActivationCase, 4> activation_cases = {{
            {"small_gdn_like", -0.25f, 0.25f, 3600u},
            {"medium_hidden", -1.0f, 1.0f, 3700u},
            {"wide_hidden", -3.0f, 3.0f, 3800u},
            {"positive_skew", -0.1f, 2.0f, 3900u},
        }};

        for (const char *tensor_name : tensors)
        {
            SCOPED_TRACE(tensor_name);
            auto weights = loader.loadTensor(tensor_name, DeviceId::cpu(), WeightPrecision::NATIVE);
            ASSERT_NE(weights, nullptr) << "Failed to load " << tensor_name;
            ASSERT_GE(weights->shape().size(), 2u);

            const int N = static_cast<int>(weights->shape()[0]);
            const int K = static_cast<int>(weights->shape()[1]);
            ASSERT_EQ(N, 5120);
            ASSERT_EQ(K, 6144);

            CPUNativeQuantisedGemmKernel kernel(weights.get());
            ASSERT_TRUE(kernel.isValid()) << tensor_name << " failed NativeQuantised packing";

            for (int M : {2, 3, 4})
            {
                SCOPED_TRACE(std::string("M=") + std::to_string(M));
                for (const ActivationCase &activation_case : activation_cases)
                {
                    SCOPED_TRACE(activation_case.label);
                    auto input = TestTensorFactory::createFP32Random(
                        {static_cast<size_t>(M), static_cast<size_t>(K)},
                        activation_case.min_value,
                        activation_case.max_value,
                        activation_case.seed_base + static_cast<uint32_t>(M));
                    ASSERT_NE(input, nullptr);

                    FP32Tensor grouped({static_cast<size_t>(M), static_cast<size_t>(N)});
                    std::vector<ITensorGemm::TensorProjectionDesc> projections = {
                        {&kernel, &grouped, N, nullptr, "qwen36_gdn_out"}};
                    CPUProjectionTestWorkspace workspace(M, K, kernel.getWorkspaceRequirements(M));
                    ASSERT_TRUE(kernel.multiply_fused_verifier_rows_decode_equivalent(
                        input.get(), projections, M, K, nullptr, workspace.get()))
                        << tensor_name << " grouped verifier GEMM hook failed";

                    std::vector<float> serial(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
                    for (int row = 0; row < M; ++row)
                    {
                        ASSERT_TRUE(multiplyViaTensor(
                            kernel,
                            input->data() + static_cast<size_t>(row) * static_cast<size_t>(K),
                            serial.data() + static_cast<size_t>(row) * static_cast<size_t>(N),
                            1,
                            N,
                            K))
                            << tensor_name << " serial decode GEMV failed at row=" << row;
                    }

                    expectBitwiseEqualFloatRows(
                        std::string(tensor_name) + " CPU real-weight grouped verifier rows M=" +
                            std::to_string(M) + " activation=" + activation_case.label,
                        grouped.data(),
                        serial.data(),
                        static_cast<size_t>(M) * static_cast<size_t>(N),
                        static_cast<size_t>(N));
                }
            }
        }
    }

    // =========================================================================
    // Full shape sweep across ALL formats
    // =========================================================================

    TEST_F(CPUNativeQuantisedGemvTest, AccuracySweep_AllFormats)
    {
        // Subset of shapes for efficiency: 0.5B attention + FFN
        static const std::vector<GEMVShape> SWEEP_SHAPES = {
            {"0.5B_Q_proj", "Attention", 896, 896},
            {"0.5B_K_proj", "Attention", 128, 896},
            {"0.5B_FFN_Gate", "FFN", 4864, 896},
            {"0.5B_FFN_Down", "FFN", 896, 4864},
        };

        fort::utf8_table table;
        table.set_border_style(FT_DOUBLE2_STYLE);
        table << fort::header << "Format" << "Path" << "Shape" << "N" << "K"
              << "Cosine" << "Max Err" << "Status" << fort::endr;

        table.column(0).set_cell_text_align(fort::text_align::left);
        table.column(1).set_cell_text_align(fort::text_align::left);
        table.column(5).set_cell_text_align(fort::text_align::right);
        table.column(6).set_cell_text_align(fort::text_align::right);
        table.column(7).set_cell_text_align(fort::text_align::center);

        int pass_count = 0;
        int fail_count = 0;
        int skip_count = 0;

        for (const auto &fmt : ALL_FORMATS)
        {
            // Determine path label
            std::string path_label;
            if (fmt.name == "Q4_0" || fmt.name == "IQ4_NL" ||
                fmt.name == "Q4_1" || fmt.name == "IQ4_XS")
                path_label = "NibbleLUT";
            else
                path_label = "INT8";

            for (const auto &shape : SWEEP_SHAPES)
            {
                auto weights = createWeightsForFormat(fmt.name, shape.N, shape.K);
                if (!weights)
                {
                    table << fmt.name << path_label << shape.name << shape.N << shape.K
                          << "-" << "-" << "SKIP" << fort::endr;
                    skip_count++;
                    continue;
                }

                CPUNativeQuantisedGemmKernel kernel(weights.get());
                if (!kernel.isValid())
                {
                    table << fmt.name << path_label << shape.name << shape.N << shape.K
                          << "-" << "-" << "PACK FAIL" << fort::endr;
                    fail_count++;
                    EXPECT_TRUE(false) << fmt.name << " pack failed for " << shape.name;
                    continue;
                }

                std::vector<float> A(shape.K);
                std::mt19937 rng(42);
                std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
                for (auto &v : A)
                    v = dist(rng);

                std::vector<float> C_native(shape.N, 0.0f);
                multiplyViaTensor(kernel, A.data(), C_native.data(), 1, shape.N, shape.K);

                std::vector<float> C_ref(shape.N, 0.0f);
                cpuFP32GemvReference(weights.get(), A.data(), C_ref.data(), shape.N, shape.K);

                float cos_sim = cosineSimilarity(C_native.data(), C_ref.data(), shape.N);
                float max_err = maxAbsError(C_native.data(), C_ref.data(), shape.N);

                bool pass = cos_sim >= fmt.cosine_threshold;
                if (pass)
                    pass_count++;
                else
                    fail_count++;

                char cos_buf[32], err_buf[32];
                std::snprintf(cos_buf, sizeof(cos_buf), "%.6f", cos_sim);
                std::snprintf(err_buf, sizeof(err_buf), "%.6f", max_err);

                table << fmt.name << path_label << shape.name << shape.N << shape.K
                      << cos_buf << err_buf << (pass ? "\xe2\x9c\x93" : "\xe2\x9c\x97")
                      << fort::endr;

                EXPECT_GE(cos_sim, fmt.cosine_threshold)
                    << fmt.name << " " << shape.name << ": cosine=" << cos_sim;
            }

            table << fort::separator;
        }

        table << "TOTAL" << "" << "" << "" << ""
              << "" << "" << std::to_string(pass_count) + "/" + std::to_string(pass_count + fail_count)
              << fort::endr;

        std::cout << "\n=== CPU NativeQuantised ALL FORMATS Accuracy Sweep ===\n";
        std::cout << table.to_string() << std::endl;
    }

    // =========================================================================
    // GEMM correctness for asymmetric formats (M>1)
    // =========================================================================

    TEST_F(CPUNativeQuantisedGemvTest, Q4_1_GEMM_M4)
    {
        const int M = 4;
        const int N = 256;
        const int K = 256;

        auto weights = TestTensorFactory::createQ4_1Random({(size_t)N, (size_t)K});
        ASSERT_NE(weights, nullptr);

        CPUNativeQuantisedGemmKernel kernel(weights.get());
        ASSERT_TRUE(kernel.isValid());

        std::vector<float> A(M * K);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto &v : A)
            v = dist(rng);

        std::vector<float> C_native(M * N, 0.0f);
        ASSERT_TRUE(multiplyViaTensor(kernel, A.data(), C_native.data(), M, N, K));

        std::vector<float> C_ref(M * N, 0.0f);
        cpuFP32GemmReference(weights.get(), A.data(), C_ref.data(), M, N, K);

        for (int m = 0; m < M; ++m)
        {
            float cos_sim = cosineSimilarity(
                C_native.data() + m * N, C_ref.data() + m * N, N);
            EXPECT_GE(cos_sim, 0.990f) << "Q4_1 GEMM row " << m << ": cosine=" << cos_sim;
        }
    }

    TEST_F(CPUNativeQuantisedGemvTest, Q5_0_GEMM_M4)
    {
        const int M = 4;
        const int N = 256;
        const int K = 256;

        auto weights = TestTensorFactory::createQ5_0Random({(size_t)N, (size_t)K});
        ASSERT_NE(weights, nullptr);

        CPUNativeQuantisedGemmKernel kernel(weights.get());
        ASSERT_TRUE(kernel.isValid());

        std::vector<float> A(M * K);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto &v : A)
            v = dist(rng);

        std::vector<float> C_native(M * N, 0.0f);
        ASSERT_TRUE(multiplyViaTensor(kernel, A.data(), C_native.data(), M, N, K));

        std::vector<float> C_ref(M * N, 0.0f);
        cpuFP32GemmReference(weights.get(), A.data(), C_ref.data(), M, N, K);

        for (int m = 0; m < M; ++m)
        {
            float cos_sim = cosineSimilarity(
                C_native.data() + m * N, C_ref.data() + m * N, N);
            EXPECT_GE(cos_sim, 0.990f) << "Q5_0 GEMM row " << m << ": cosine=" << cos_sim;
        }
    }

    TEST_F(CPUNativeQuantisedGemvTest, Q6_K_GEMM_M4)
    {
        const int M = 4;
        const int N = 256;
        const int K = 256;

        auto weights = TestTensorFactory::createQ6_KRandom({(size_t)N, (size_t)K});
        ASSERT_NE(weights, nullptr);

        CPUNativeQuantisedGemmKernel kernel(weights.get());
        ASSERT_TRUE(kernel.isValid());

        std::vector<float> A(M * K);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto &v : A)
            v = dist(rng);

        std::vector<float> C_native(M * N, 0.0f);
        ASSERT_TRUE(multiplyViaTensor(kernel, A.data(), C_native.data(), M, N, K));

        std::vector<float> C_ref(M * N, 0.0f);
        cpuFP32GemmReference(weights.get(), A.data(), C_ref.data(), M, N, K);

        for (int m = 0; m < M; ++m)
        {
            float cos_sim = cosineSimilarity(
                C_native.data() + m * N, C_ref.data() + m * N, N);
            EXPECT_GE(cos_sim, 0.990f) << "Q6_K GEMM row " << m << ": cosine=" << cos_sim;
        }
    }

    TEST_F(CPUNativeQuantisedGemvTest, Q8_0_GEMM_M4)
    {
        const int M = 4;
        const int N = 256;
        const int K = 256;

        auto weights = TestTensorFactory::createQ8_0Random({(size_t)N, (size_t)K});
        ASSERT_NE(weights, nullptr);

        CPUNativeQuantisedGemmKernel kernel(weights.get());
        ASSERT_TRUE(kernel.isValid());

        std::vector<float> A(M * K);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto &v : A)
            v = dist(rng);

        std::vector<float> C_native(M * N, 0.0f);
        ASSERT_TRUE(multiplyViaTensor(kernel, A.data(), C_native.data(), M, N, K));

        std::vector<float> C_ref(M * N, 0.0f);
        cpuFP32GemmReference(weights.get(), A.data(), C_ref.data(), M, N, K);

        for (int m = 0; m < M; ++m)
        {
            float cos_sim = cosineSimilarity(
                C_native.data() + m * N, C_ref.data() + m * N, N);
            EXPECT_GE(cos_sim, 0.999f) << "Q8_0 GEMM row " << m << ": cosine=" << cos_sim;
        }
    }


    /** @test Every native format accepts M1 on the real grouped APIs and retains serial-row bytes through M3. */
    TEST_F(CPUNativeQuantisedGemvTest, MTP_M1ProjectionAndSwiGLUAllFormatsAreSerialByteExact)
    {
        constexpr int K = 256, N = 64;
        for (const int workers : {1, 3})
        {
            ScopedOMPThreadCount team(workers);
            for (const auto &format : ALL_FORMATS)
            for (const auto policy : {CPUProjectionNumericalPolicy::BackendNative,
                                      CPUProjectionNumericalPolicy::GPUAlignedExpert})
            {
                SCOPED_TRACE(format.name + "/workers=" + std::to_string(workers) +
                    "/policy=" + std::to_string(static_cast<int>(policy)));
                auto weights = createWeightsForFormat(format.name, N, K);
                ASSERT_NE(weights, nullptr);
                CPUNativeQuantisedGemmKernel kernel(weights.get(), 0, -1, policy);
                ASSERT_TRUE(kernel.isValid());
                CPUProjectionTestWorkspace workspace(3, K, cpuProjectionTestRequirements(3, {&kernel}));
                for (const int M : {1, 2, 3})
                {
                    SCOPED_TRACE("M=" + std::to_string(M));
                    auto input = TestTensorFactory::createFP32Random(
                        {static_cast<size_t>(M), size_t{K}}, -0.7f, 0.7f, 7141 + M);
                    auto gate = TestTensorFactory::createFP32Random(
                        {static_cast<size_t>(M), size_t{K}}, -0.6f, 0.6f, 8151 + M);
                    ASSERT_NE(input, nullptr);
                    ASSERT_NE(gate, nullptr);
                    FP32Tensor grouped({static_cast<size_t>(M), size_t{N}});
                    FP32Tensor second({static_cast<size_t>(M), size_t{N}});
                    FP32Tensor swiglu({static_cast<size_t>(M), size_t{N}});
                    std::vector<float> serial(static_cast<size_t>(M) * N);
                    std::vector<float> serial_swiglu(static_cast<size_t>(M) * N);
                    for (int row = 0; row < M; ++row)
                    {
                        FP32Tensor input_row({1, K}), gate_row({1, K}), output_row({1, N}), swiglu_row({1, N});
                        std::memcpy(input_row.mutable_data(), input->data() + static_cast<size_t>(row) * K, K * sizeof(float));
                        std::memcpy(gate_row.mutable_data(), gate->data() + static_cast<size_t>(row) * K, K * sizeof(float));
                        ASSERT_TRUE(kernel.multiply_tensor(&input_row, &output_row, 1, N, K,
                            true, 1.0f, 0.0f, nullptr, nullptr, -1, workspace.get()));
                        ASSERT_TRUE(kernel.multiply_tensor_with_fused_swiglu(&gate_row, &input_row, &swiglu_row,
                            1, N, K, 1.0f, 0.0f, workspace.get()));
                        std::memcpy(serial.data() + static_cast<size_t>(row) * N, output_row.data(), N * sizeof(float));
                        std::memcpy(serial_swiglu.data() + static_cast<size_t>(row) * N, swiglu_row.data(), N * sizeof(float));
                    }
                    // The one-descriptor HC path and genuine fused descriptor
                    // path both retain their existing kernels at every M.
                    for (const int projections : {1, 2})
                    {
                        std::vector<ITensorGemm::TensorProjectionDesc> descriptors{
                            {&kernel, &grouped, N, nullptr, "original_projection"}};
                        if (projections == 2)
                            descriptors.emplace_back(&kernel, &second, N, nullptr, "second_projection");
                        auto scope = kernel.beginVerifierDecodeEquivalentScope(DeviceRowRange::fullyActive(M));
                        ASSERT_TRUE(kernel.multiply_fused_verifier_rows_decode_equivalent(
                            input.get(), descriptors, M, K, nullptr, workspace.get()));
                        EXPECT_EQ(std::memcmp(grouped.data(), serial.data(), serial.size() * sizeof(float)), 0);
                        if (projections == 2)
                        {
                            EXPECT_EQ(std::memcmp(second.data(), serial.data(), serial.size() * sizeof(float)), 0);
                        }
                    }
                    ASSERT_TRUE(kernel.multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                        gate.get(), input.get(), &swiglu, M, N, K, 1.0f, 0.0f, workspace.get()));
                    EXPECT_EQ(std::memcmp(swiglu.data(), serial_swiglu.data(), serial_swiglu.size() * sizeof(float)), 0);

                    // This public verifier entry does not widen the inner
                    // multi-row policy inventory. The actual M1 primitive is
                    // selected before that table, whose own guard stays strict.
#if !defined(__aarch64__)
                    // x86 keeps its learned multi-row table strict. ARM's
                    // grouped entry has no table: every native row tile owns the
                    // same full-K tree, so it is total for M >= 1.
                    if (M == 1)
                    {
                        std::vector<Q8_1Block> q8(K / 32);
                        quantize_activations_to_q8_1(input->data(), q8.data(), 1, K, K / 32, policy);
                        const std::vector<float> before_inner(grouped.data(), grouped.data() + grouped.numel());
                        EXPECT_THROW(gemm_native_quantised_preq_decode_equivalent_rows(
                            kernel.packedWeights(), q8.data(), grouped.mutable_data(), {}, 1, N), std::invalid_argument);
                        EXPECT_EQ(std::memcmp(grouped.data(), before_inner.data(), before_inner.size() * sizeof(float)), 0);
                    }
#endif

                    // Physical M0/-1 is invalid on CPU. Rejection precedes any
                    // output or admitted workspace access, even with a valid engine.
                    const std::vector<float> before(grouped.data(), grouped.data() + grouped.numel());
                    const std::vector<float> before_swiglu(swiglu.data(), swiglu.data() + swiglu.numel());
                    std::vector<ITensorGemm::TensorProjectionDesc> descriptor{
                        {&kernel, &grouped, N, nullptr, "invalid_physical_rows"}};
                    for (const int invalid : {0, -1})
                    {
                        EXPECT_FALSE(kernel.multiply_fused_verifier_rows_decode_equivalent(
                            input.get(), descriptor, invalid, K, nullptr, nullptr));
                        EXPECT_FALSE(kernel.multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                            gate.get(), input.get(), &swiglu, invalid, N, K, 1.0f, 0.0f, nullptr));
                        EXPECT_EQ(std::memcmp(grouped.data(), before.data(), before.size() * sizeof(float)), 0);
                        EXPECT_EQ(std::memcmp(swiglu.data(), before_swiglu.data(), before_swiglu.size() * sizeof(float)), 0);
                    }
                }
            }
        }
    }


    /** @test Complete grouped descriptor validation rejects malformed extents before any bank/output mutation. */
    TEST_F(CPUNativeQuantisedGemvTest, MTP_VerifierProjectionRejectsMalformedExtentsBeforeWrites)
    {
        ScopedOMPThreadCount team(1);
        constexpr int K = 256, N = 64;
        auto weights = createWeightsForFormat("Q8_0", N, K);
        auto foreign_weights = createWeightsForFormat("Q8_0", N, 2 * K);
        ASSERT_NE(weights, nullptr);
        ASSERT_NE(foreign_weights, nullptr);
        CPUNativeQuantisedGemmKernel kernel(weights.get()), foreign(foreign_weights.get());
        ASSERT_TRUE(kernel.isValid());
        ASSERT_TRUE(foreign.isValid());
        enum class InvalidExtent { Input, AnchorK, ProjectionN, ProjectionK, Output, Bias };
        for (const int M : {1, 3})
        {
            // Every short logical view retains a larger actual parent. Even a
            // deliberately omitted guard therefore stays within allocated RAM;
            // the test detects invalid writes instead of relying on UB/crashes.
            auto input_root = std::make_shared<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M) * 2 * K});
            auto bias_root = std::make_shared<FP32Tensor>(std::vector<size_t>{N + 1});
            std::array<std::shared_ptr<FP32Tensor>, 2> output_roots{
                std::make_shared<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M) * (N + 1)}),
                std::make_shared<FP32Tensor>(std::vector<size_t>{static_cast<size_t>(M) * (N + 1)})};
            for (size_t i = 0; i < input_root->numel(); ++i)
                input_root->mutable_data()[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 32.0f;
            std::fill_n(bias_root->mutable_data(), bias_root->numel(), 0.25f);
            const auto input = input_root->create_view({static_cast<size_t>(M), size_t{K}});
            const auto short_input = input_root->create_view({static_cast<size_t>(M) * K - 1});
            const auto bias = bias_root->create_view({N});
            const auto short_bias = bias_root->create_view({N - 1});
            ASSERT_TRUE(input);
            ASSERT_TRUE(short_input);
            ASSERT_TRUE(bias);
            ASSERT_TRUE(short_bias);
            std::array<std::shared_ptr<TensorBase>, 2> output, short_output;
            for (size_t i = 0; i < output.size(); ++i)
            {
                output[i] = output_roots[i]->create_view({static_cast<size_t>(M), size_t{N}});
                short_output[i] = output_roots[i]->create_view({static_cast<size_t>(M) * N - 1});
                ASSERT_TRUE(output[i]);
                ASSERT_TRUE(short_output[i]);
            }
            CPUProjectionTestWorkspace workspace(M, 2 * K, cpuProjectionTestRequirements(M, {&kernel, &foreign}));
            auto q8 = CPUInvocationWorkspace::available<Q8_1Block>(workspace.get(), kCPUProjectionQ8);
            ASSERT_FALSE(q8.empty());
            const std::vector<float> original_input(input_root->data(), input_root->data() + input_root->numel());
            const std::vector<float> original_bias(bias_root->data(), bias_root->data() + bias_root->numel());
            for (const int projections : {1, 2})
            for (int invalid_index = 0; invalid_index < projections; ++invalid_index)
            for (const auto invalid : {InvalidExtent::Input, InvalidExtent::AnchorK, InvalidExtent::ProjectionN,
                                      InvalidExtent::ProjectionK, InvalidExtent::Output, InvalidExtent::Bias})
            {
                SCOPED_TRACE("M=" + std::to_string(M) + "/projections=" + std::to_string(projections) +
                    "/index=" + std::to_string(invalid_index) + "/invalid=" + std::to_string(static_cast<int>(invalid)));
                std::array<std::vector<float>, 2> before;
                for (size_t i = 0; i < output.size(); ++i)
                {
                    std::fill_n(output_roots[i]->mutable_data(), output_roots[i]->numel(), -37.0f - static_cast<float>(i));
                    before[i].assign(output_roots[i]->data(), output_roots[i]->data() + output_roots[i]->numel());
                }
                std::memset(q8.data(), 0xa7, q8.size_bytes());
                std::vector<uint8_t> before_q8(q8.size_bytes());
                std::memcpy(before_q8.data(), q8.data(), q8.size_bytes());
                std::vector<ITensorGemm::TensorProjectionDesc> descriptors;
                for (int i = 0; i < projections; ++i)
                    descriptors.emplace_back(&kernel, output[i].get(), N, bias.get(), "checked_projection");
                const TensorBase *actual_input = input.get();
                int actual_k = K;
                switch (invalid)
                {
                case InvalidExtent::Input: actual_input = short_input.get(); break;
                case InvalidExtent::AnchorK: actual_k = K - 32; break;
                case InvalidExtent::ProjectionN: descriptors[invalid_index].n = N - 1; break;
                case InvalidExtent::ProjectionK: descriptors[invalid_index].kernel = &foreign; break;
                case InvalidExtent::Output: descriptors[invalid_index].output = short_output[invalid_index].get(); break;
                case InvalidExtent::Bias: descriptors[invalid_index].bias = short_bias.get(); break;
                }
                EXPECT_FALSE(kernel.multiply_fused_verifier_rows_decode_equivalent(
                    actual_input, descriptors, M, actual_k, nullptr, workspace.get()));
                for (size_t i = 0; i < output.size(); ++i)
                    EXPECT_EQ(std::memcmp(output_roots[i]->data(), before[i].data(), before[i].size() * sizeof(float)), 0);
                EXPECT_EQ(std::memcmp(q8.data(), before_q8.data(), before_q8.size()), 0);
                EXPECT_EQ(std::memcmp(input_root->data(), original_input.data(), original_input.size() * sizeof(float)), 0);
                EXPECT_EQ(std::memcmp(bias_root->data(), original_bias.data(), original_bias.size() * sizeof(float)), 0);
            }
            std::vector<ITensorGemm::TensorProjectionDesc> valid{
                {&kernel, output[0].get(), N, bias.get(), "valid_projection0"},
                {&kernel, output[1].get(), N, bias.get(), "valid_projection1"}};
            ASSERT_TRUE(kernel.multiply_fused_verifier_rows_decode_equivalent(
                input.get(), valid, M, K, nullptr, workspace.get()));
            for (int row = 0; row < M; ++row)
            {
                FP32Tensor input_row({1, K}), serial({1, N});
                std::memcpy(input_row.mutable_data(), input->data() + static_cast<size_t>(row) * K, K * sizeof(float));
                ASSERT_TRUE(kernel.multiply_tensor(&input_row, &serial, 1, N, K,
                    true, 1.0f, 0.0f, bias.get(), nullptr, -1, workspace.get()));
                for (const auto &destination : output)
                    EXPECT_EQ(std::memcmp(destination->data() + static_cast<size_t>(row) * N, serial.data(), N * sizeof(float)), 0);
            }
        }
    }



} // anonymous namespace
