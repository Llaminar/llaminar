/**
 * @file FloatingPointGemmKernel.h
 * @brief ITensorGemm implementation for floating-point GEMM using OneDNN
 *
 * Provides optimized GEMM for homogeneous floating-point type combinations:
 * - FP32 weights × FP32 activations → FP32 output
 * - FP16 weights × FP16 activations → FP32 output
 * - BF16 weights × BF16 activations → FP32 output
 *
 * Quantized weights use CPUNativeQuantisedGemmKernel's canonical packed layout.
 * Explicit FP16RNE engines consume half-rounded A and prepared half B through
 * SIMD register conversions and a fixed256-lane FP32 tree for every runtime M.
 * They allocate no activation mirror and retain immutable policy in service views.
 * Decode work selection preserves original request/row coordinates through
 * each SIMD tile. Unauthored query rows never enter casts, products or epilogues.
 * Service-measurement execution handles may alias an existing prepared
 * engine's immutable tensor. Each invocation receives participant-owned
 * SwiGLU scratch; shared prepared engines retain no mutable arena binding.
 * Bounded loading may supply an already-final CPU tensor. That engine retains
 * its actual storage owner without copying and forbids retiring those live
 * bytes as if they were a disposable source window.
 * A backend-native fused FP32 transaction whose members all take the skinny
 * decode primitive runs every member's tasks in one OpenMP workshare, so the
 * call forks one team rather than one per member, with unchanged arithmetic.
 *
 * @author David Sanftenberg
 * @date 2025-11-26
 */

#pragma once
#include "kernels/common/FloatingProjectionRows.h"

#include "memory/CPUWeightStoragePlacement.h"

#ifndef HAVE_ONEDNN
#error "OneDNN support is required for FloatingPointGemmKernel"
#endif

/**
 * @brief Whether this translation unit's envelope compiles the FMLAL half
 *        operand leaf (the NEON_I8MM envelope declares FP16FML).
 *
 * Device-free contracts assert the selection mapping against this predicate:
 * an envelope without it dispatches the scalar schedule and never selects the
 * leaf; an envelope with it requires the executing CPU to advertise FEAT_FHM
 * before the leaf runs.
 */
inline constexpr bool fmlalLeafCompiledInEnvelope() noexcept
{
#if defined(LLAMINAR_COMPILED_WITH_FP16FML)
    return LLAMINAR_COMPILED_WITH_FP16FML != 0;
#else
    return false;
#endif
}

#include <oneapi/dnnl/dnnl.hpp>
#include <atomic>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <unordered_map>
#include <type_traits>
#if defined(__aarch64__)
// Owns the shared FPCR profile admission (ARMFloatingPointProfile) used below
// in every AArch64 envelope, not only the FMLAL one.
#include "utils/ARMCPUFeatures.h"
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_FML)
#include <arm_neon.h>
#include <atomic>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include "../../../utils/CPUFeatures.h"
#include "../../FloatingActivationOperandPrecision.h"
/**
 * @brief Test-visible route evidence for the FMLAL leaf, evidence-only by
 *        default.
 *
 * The probe counts ONE admitted live FMLAL dispatch (once per public multiply
 * call, on the calling thread, after pointer/geometry validation and only
 * when at least one row span carries live FMLAL vector work). It stays off
 * unless a contract enables it, so production and clean timing carry a load,
 * never a write; device-free contracts enable it, assert the resolved-route
 * count, and disable it again. Compiled only with the leaf; envelopes without
 * it report zero.
 */
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_FML)
inline std::atomic<unsigned long long> &fmlalLeafCounter() noexcept
{
    static std::atomic<unsigned long long> counter{0};
    return counter;
}
inline std::atomic<bool> &fmlalLeafProbeEnabled() noexcept
{
    static std::atomic<bool> enabled{false};
    return enabled;
}
inline unsigned long long fmlalLeafInvocations() noexcept
{
    return fmlalLeafCounter().load(std::memory_order_relaxed);
}
#else
inline constexpr unsigned long long fmlalLeafInvocations() noexcept { return 0; }
#endif

/**
 * @brief The FPCR profile the FMLAL leaf's ambient conversion contract runs
 *        under: RNE rounding with flush-to-zero off for binary32 and
 *        binary16, the IEEE binary16 format (AHP off) and NaN propagation
 *        (DN off, so NaN operands keep the sign/payload of the scalar
 *        schedule's exact widening).
 *
 * FPCR.FZ16 is bit 19; bit 26 is AHP (the alternative half-precision
 * format), which would change every FCVT conversion's result format and is
 * therefore part of the same admission.
 */
#if defined(__aarch64__)
inline bool fmlalFpcrProfileAdmitted(std::uint64_t fpcr) noexcept
{
    // The one shared AArch64 profile authority (also admitted by the native
    // quantized NEON projection entries).
    return llaminar2::cpu::ARMFloatingPointProfile::admitted(fpcr);
}
#else
inline constexpr bool fmlalFpcrProfileAdmitted(std::uint64_t) noexcept { return true; }
#endif


#include "../../../tensors/TensorKernels.h"
#include "../../../tensors/Tensors.h"
#include "../../../tensors/FP16Utils.h"
#include "../../../tensors/SIMDHelpers.h"
#include "../../../utils/KernelProfiler.h"
#include "../../../utils/Logger.h"
#include "../../../utils/OpenMPUtils.h"
#include "../../../utils/PerfStatsCollector.h"
#include "../../common/FloatingExpertNumericalContract.h"
#include "../../common/FloatingOutputPartitionScope.h"
#include "../CPUInvocationWorkspace.h"
#include "../primitives/SwiGLUPrimitives.h"
#include "../primitives/SoftmaxPrimitives_New.h"
#include "CPUBF16BlockedGemmAVX512.h"
#include "CPUBF16BlockedGemmAVX2.h"

namespace llaminar2
{
    namespace gemm
    {
        /**
         * @brief Capture original CPU row selection before entering an OpenMP team.
         * @param rows Physical matrix capacity, unchanged by mutable publications.
         * @return Borrowed selection or no selection for an ordinary complete matrix.
         * @throws std::invalid_argument For corrupt or disagreeing host publications.
         * @details Thread-local launch scopes belong to the submitting thread;
         * workers receive this immutable value through their enclosing workshare.
         */
        inline std::optional<FloatingProjectionRows> cpuFloatingProjectionRows(int rows)
        {
            if(rows<=0||!currentProjectionRowWork(rows))return std::nullopt;
            const auto *prefix=ITensorGemm::VerifierKernelModeScope::prefixForFloating(rows);
            const auto *requests=ITensorGemm::VerifierKernelModeScope::requestsFor(rows);
            if(!prefix&&!requests&&!currentProjectionRowWork(rows))return std::nullopt;
            auto selection=FloatingProjectionRows::bind(rows,prefix,requests);
            selection.validateHostPublications();
            return selection;
        }

        // ========== OneDNN Engine/Stream Singletons ==========

        /**
         * @brief Get thread-local OneDNN CPU engine
         */
        inline dnnl::engine &onednn_engine()
        {
            static thread_local dnnl::engine engine_instance(dnnl::engine::kind::cpu, 0);
            return engine_instance;
        }

        /**
         * @brief Get thread-local OneDNN execution stream
         */
        inline dnnl::stream &onednn_stream()
        {
            static thread_local dnnl::stream stream_instance(onednn_engine());
            return stream_instance;
        }

        // ========== OneDNN GEMM Primitives ==========

        /**
         * @brief Publish a skinny-matmul element with row-independent rounding.
         *
         * Serial decode rounds alpha*dot before adding bias. A vectorized
         * grouped epilogue may otherwise contract those two operations while
         * the scalar epilogue does not. Keep that product in a register across
         * an explicit compiler boundary, then apply the beta contribution as
         * one explicit FMA. No bias means no extra +0, preserving signed zero.
         *
         * @param dot Completed ordered dot product.
         * @param alpha Dot-product multiplier.
         * @param beta Previous-output multiplier; zero suppresses its read.
         * @param previous Address of the existing output element.
         * @param bias Optional address of this column's additive bias.
         * @return Exactly rounded output, independent of physical row grouping.
         */
        inline float completeSkinnyMatmulValue(float dot, float alpha, float beta,
                                               const float *previous, const float *bias = nullptr)
        {
            float value = alpha * dot;
            if (bias)
            {
#if defined(__aarch64__)
                // The AArch64 FP/SIMD register constraint is 'w' on both
                // compilers; 'x' is an x86-only spelling AppleClang rejects.
                asm volatile("" : "+w"(value));
#elif defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+x"(value));
#else
                volatile float rounded = value;
                value = rounded;
#endif
                value += *bias;
            }
            if (beta != 0.0f)
                value = std::fma(beta, *previous, value);
            return value;
        }

        /** @brief Row height of the decode-equivalent skinny FP32 tile. */
        inline constexpr int kSkinnyFP32RowTile = 4;

        /** @brief Fixed K-partition count for narrow wide-K FP32 projections (e.g. HC inject / DSv4 hc_*_fn / indexer.proj). */
        inline constexpr int kSkinnyFP32FixedKTiles = 4;
        /** @brief Maximum output width admitted by K-tiled stack partials for tiny N (e.g. N=4). */
        inline constexpr int kSkinnyFP32FixedTreeSmallN = 8;
        /** @brief Maximum output width admitted by the fixed-K 16-lane SIMD tree (covers DSv4 N=24/64). */
        inline constexpr int kSkinnyFP32FixedTreeMaxN = 64;
        /** @brief Cache-line float stride per partial slot (64 bytes) to eliminate multi-core false sharing. */
        inline constexpr int kSkinnyFP32PartialStrideFloats = 16;

        /**
         * @brief Return whether an FP32 transposed skinny projection uses the fixed 4x16 SIMD tree.
         *
         * Covers narrow wide-K projections like QFN `hc_inject` (`N=4, K=10240`) as well as
         * DeepSeek-V4 hyper-connection projections (`N=24, K=16384`; `N=4, K=16384`) and
         * lightning-indexer projections (`N=64, K=4096`) while leaving narrower-K GDN projections
         * (`N=24/48, K<=3072`) untouched. Every path keeps the exact 4x16 reduction tree so
         * results are bitwise identical across Scalar, AVX2, AVX-512, every thread count, and
         * M=1 vs grouped verifier / prefill execution.
         */
        inline constexpr bool usesFixedTreeSkinnyFP32(int N, int K, bool transpose_B) noexcept
        {
            return transpose_B && N > 0 && (K % 64) == 0 &&
                   ((N <= kSkinnyFP32FixedTreeSmallN && K >= 2048) ||
                    (N <= kSkinnyFP32FixedTreeMaxN && K >= 4096));
        }

        /**
         * @brief Evaluate one 16-element-aligned `[begin, end)` FP32 dot tile with fixed 16-lane order.
         * @pre `(end - begin) % 16 == 0`.
         * @return Deterministic sum of lanes `0..15`, bit-identical across Scalar, AVX2, and AVX-512.
         */
        inline float dotFP32Fixed16LaneRange(
            const float *a, const float *b, int begin, int end, ISALevel isa) noexcept
        {
            alignas(64) float lanes[16] = {};
#if defined(__AVX512F__)
            if (isa == ISALevel::AVX512)
            {
                __m512 acc = _mm512_setzero_ps();
                for (int i = begin; i < end; i += 16)
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
                _mm512_store_ps(lanes, acc);
            }
            else
#endif
#if defined(__AVX2__) && defined(__FMA__)
            if (isa >= ISALevel::AVX2)
            {
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                for (int i = begin; i < end; i += 16)
                {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
                }
                _mm256_store_ps(lanes, acc0);
                _mm256_store_ps(lanes + 8, acc1);
            }
            else
#endif
            {
                (void)isa;
                for (int i = begin; i < end; i += 16)
                {
                    for (int l = 0; l < 16; ++l)
                        lanes[l] = std::fma(a[i + l], b[i + l], lanes[l]);
                }
            }
            float sum = lanes[0];
            for (int l = 1; l < 16; ++l)
                sum += lanes[l];
            return sum;
        }

        /** @brief Evaluate a complete `[0, K)` FP32 dot in the exact fixed 8x16 partition tree. */
        inline float dotFP32FixedTreeComplete(
            const float *a, const float *b, int K, ISALevel isa) noexcept
        {
            const int tile_k = K / kSkinnyFP32FixedKTiles;
            float total = 0.0f;
            for (int t = 0; t < kSkinnyFP32FixedKTiles; ++t)
                total += dotFP32Fixed16LaneRange(a, b, t * tile_k, (t + 1) * tile_k, isa);
            return total;
        }

        /**
         * @brief Compute one skinny FP32 tile's dot products in serial decode order.
         *
         * Each of the @p tile_rows activation rows owns an independent scalar
         * accumulator that walks K with explicit std::fma from zero, which is
         * the exact M=1 decode expression. The shared weight row is loaded once
         * per K step for every row in the tile. Implicit `acc += a * b` would
         * leave contraction to each loop shape; AArch64 GCC fused the one-row
         * loop but not the shared-weight tile, breaking serial/grouped byte
         * equality. Explicit per-width accumulators keep the compiler from
         * choosing a different vector/FMA schedule for a runtime row loop.
         * K is deliberately not vectorized or repartitioned: changing its
         * reduction order would risk recurrent-state drift in GDN/short-conv
         * publication.
         *
         * @param a0 First activation row of the tile; rows are K floats apart.
         * @param b_row Contiguous K-element weight row of one output column.
         * @param tile_rows Active rows in the tile, from 1 to kSkinnyFP32RowTile.
         * @param K Dot-product length.
         * @param accumulators Receives one completed dot product per tile row.
         */
        inline void skinnyFP32TileDot(const float *a0, const float *b_row, int tile_rows, int K,
                                      float (&accumulators)[kSkinnyFP32RowTile])
        {
            if (tile_rows == 1)
            {
                float acc0 = 0.0f;
                for (int kk = 0; kk < K; ++kk)
                    acc0 = std::fma(a0[kk], b_row[kk], acc0);
                accumulators[0] = acc0;
            }
            else if (tile_rows == 2)
            {
                const float *a1 = a0 + K;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                for (int kk = 0; kk < K; ++kk)
                {
                    const float b = b_row[kk];
                    acc0 = std::fma(a0[kk], b, acc0);
                    acc1 = std::fma(a1[kk], b, acc1);
                }
                accumulators[0] = acc0;
                accumulators[1] = acc1;
            }
            else if (tile_rows == 3)
            {
                const float *a1 = a0 + K;
                const float *a2 = a1 + K;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                float acc2 = 0.0f;
                for (int kk = 0; kk < K; ++kk)
                {
                    const float b = b_row[kk];
                    acc0 = std::fma(a0[kk], b, acc0);
                    acc1 = std::fma(a1[kk], b, acc1);
                    acc2 = std::fma(a2[kk], b, acc2);
                }
                accumulators[0] = acc0;
                accumulators[1] = acc1;
                accumulators[2] = acc2;
            }
            else
            {
                const float *a1 = a0 + K;
                const float *a2 = a1 + K;
                const float *a3 = a2 + K;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                float acc2 = 0.0f;
                float acc3 = 0.0f;
                for (int kk = 0; kk < K; ++kk)
                {
                    const float b = b_row[kk];
                    acc0 = std::fma(a0[kk], b, acc0);
                    acc1 = std::fma(a1[kk], b, acc1);
                    acc2 = std::fma(a2[kk], b, acc2);
                    acc3 = std::fma(a3[kk], b, acc3);
                }
                accumulators[0] = acc0;
                accumulators[1] = acc1;
                accumulators[2] = acc2;
                accumulators[3] = acc3;
            }
        }

        /** @brief Row height of the wide tile; the same row order as the four-row tile. */
        inline constexpr int kSkinnyFP32WideRowTile = 8;

        /**
         * @brief Eight independent rows against one weight row, each in serial decode order.
         *
         * One row's ordered FMA chain is latency-bound. Eight chains keep the
         * FMA pipes busy without vectorizing or splitting any row's K sum, so
         * every accumulator equals skinnyFP32TileDot() for the same row.
         */
        inline void skinnyFP32WideTileDot(const float *a, const float *b_row, int K,
                                          float (&accumulators)[kSkinnyFP32WideRowTile])
        {
            const float *a0 = a, *a1 = a0 + K, *a2 = a1 + K, *a3 = a2 + K;
            const float *a4 = a3 + K, *a5 = a4 + K, *a6 = a5 + K, *a7 = a6 + K;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int kk = 0; kk < K; ++kk)
            {
                const float b = b_row[kk];
                s0 = std::fma(a0[kk], b, s0);
                s1 = std::fma(a1[kk], b, s1);
                s2 = std::fma(a2[kk], b, s2);
                s3 = std::fma(a3[kk], b, s3);
                s4 = std::fma(a4[kk], b, s4);
                s5 = std::fma(a5[kk], b, s5);
                s6 = std::fma(a6[kk], b, s6);
                s7 = std::fma(a7[kk], b, s7);
            }
            const float sums[kSkinnyFP32WideRowTile] = {s0, s1, s2, s3, s4, s5, s6, s7};
            std::copy(std::begin(sums), std::end(sums), accumulators);
        }

        /** @brief One to eight rows against one weight row, each in serial decode order. */
        inline void skinnyFP32TileRows(const float *a, const float *b_row, int rows, int K,
                                       float (&accumulators)[kSkinnyFP32WideRowTile])
        {
            if (rows == kSkinnyFP32WideRowTile)
                return skinnyFP32WideTileDot(a, b_row, K, accumulators);
            for (int first = 0; first < rows; first += kSkinnyFP32RowTile)
            {
                float part[kSkinnyFP32RowTile] = {};
                const int count = std::min(kSkinnyFP32RowTile, rows - first);
                skinnyFP32TileDot(a + static_cast<size_t>(first) * K, b_row, count, K, part);
                std::copy_n(part, count, accumulators + first);
            }
        }

        /** @brief Tile height that still gives every worker a task. Only economy depends on it. */
        inline int skinnyFP32TileHeight(int M, int columns, int workers, bool selected_rows) noexcept
        {
            const int64_t wide_tasks = static_cast<int64_t>(M / kSkinnyFP32WideRowTile) * columns;
            return !selected_rows && wide_tasks > 0 && wide_tasks >= workers ? kSkinnyFP32WideRowTile
                                                                             : kSkinnyFP32RowTile;
        }

        /**
         * @brief Multiply small FP32 matrices in serial-decode arithmetic order.
         *
         * Independent row accumulators share a weight row when the resulting
         * task grid still occupies the available OpenMP team. No K reduction
         * is vectorized or repartitioned, so grouping changes reuse rather
         * than the numerical contract. Narrow GDN projections obey the same
         * rule as wide matrices instead of an unrelated column-count cutoff.
         *
         * @param A Row-major M-by-K input.
         * @param B N-by-K weights when transposed, otherwise K-by-N.
         * @param C Row-major M-by-N result, also read when beta is nonzero.
         * @param M Input rows, including zero-sized work.
         * @param N Output columns, including zero-sized work.
         * @param K Dot-product length; zero retains the epilogue semantics.
         * @param transpose_B Whether each output column has a contiguous weight row.
         * @param alpha Multiplier applied after the complete ordered dot product.
         * @param beta Multiplier of the preceding output, zero disables its read.
         * @param bias Optional N-element bias added before the beta contribution.
         * @return False for invalid dimensions or pointers; true after publication.
         */
        inline bool run_fp32_skinny_matmul(const float *A,
                                           const float *B,
                                           float *C,
                                           int M,
                                           int N,
                                           int K,
                                           bool transpose_B,
                                           float alpha = 1.0f,
                                           float beta = 0.0f,
                                           const float *bias = nullptr,
                                           const FloatingProjectionRows *selection = nullptr)
        {
            if (!A || !B || !C || M < 0 || N < 0 || K < 0)
            {
                LOG_ERROR("[FloatingPointGemmKernel] Invalid skinny FP32 matmul pointers/dims: "
                          << "A=" << static_cast<const void *>(A)
                          << " B=" << static_cast<const void *>(B)
                          << " C=" << static_cast<void *>(C)
                          << " M=" << M << " N=" << N << " K=" << K);
                return false;
            }

            const auto scoped_selection=cpuFloatingProjectionRows(M);
            if(!selection&&scoped_selection)selection=&*scoped_selection;

            if(selection) {
                if(selection->physicalRows()!=M)throw std::invalid_argument("Floating projection selection exceeds matrix rows");
                selection->validateHostPublications();
            }

            if (usesFixedTreeSkinnyFP32(N, K, transpose_B))
            {
                const ISALevel isa = activeISALevel();
                const int tile_k = K / kSkinnyFP32FixedKTiles;
                constexpr int kStackMaxRows = 16;

                auto storeOut = [&](int row, int col, float acc) noexcept {
                    float *output = C + static_cast<size_t>(row) * N + col;
                    *output = completeSkinnyMatmulValue(acc, alpha, beta, output,
                                                        bias ? bias + col : nullptr);
                };

                // Tiny-N (N <= 8) standalone small-M: parallelize across K-tiles so all cores saturate DRAM.
                if (N <= kSkinnyFP32FixedTreeSmallN && M <= kStackMaxRows && !omp_in_parallel())
                {
                    alignas(64) float tile_partials[kStackMaxRows * kSkinnyFP32FixedTreeSmallN *
                                                    kSkinnyFP32FixedKTiles * kSkinnyFP32PartialStrideFloats];
                    const int total_tasks = M * N * kSkinnyFP32FixedKTiles;
                    auto run_k_tiles = [&]()
                    {
#pragma omp for schedule(static)
                        for (int task = 0; task < total_tasks; ++task)
                        {
                            const int tile = task % kSkinnyFP32FixedKTiles;
                            const int rc = task / kSkinnyFP32FixedKTiles;
                            const int col = rc % N;
                            const int row = rc / N;
                            if (selection && !selection->hostRowIsActive(row))
                                continue;
                            tile_partials[task * kSkinnyFP32PartialStrideFloats] = dotFP32Fixed16LaneRange(
                                A + static_cast<size_t>(row) * K,
                                B + static_cast<size_t>(col) * K,
                                tile * tile_k, (tile + 1) * tile_k, isa);
                        }
                    };
                    OMP_WORKSHARE_REGION(run_k_tiles);
                    for (int row = 0; row < M; ++row)
                    {
                        if (selection && !selection->hostRowIsActive(row))
                            continue;
                        for (int col = 0; col < N; ++col)
                        {
                            const int base = (row * N + col) * kSkinnyFP32FixedKTiles;
                            float acc = 0.0f;
                            for (int tile = 0; tile < kSkinnyFP32FixedKTiles; ++tile)
                                acc += tile_partials[(base + tile) * kSkinnyFP32PartialStrideFloats];
                            storeOut(row, col, acc);
                        }
                    }
                    return true;
                }

#if defined(__AVX512F__)
                if (isa == ISALevel::AVX512 && N >= 4)
                {
                    // Exact 0-ULP 4x16 fixed-tree register-blocked micro-tile: Rx4 (R in 1..4) -> up to 16 ZMMs, 0 spills!
                    auto runRx4AVX512 = [&]<int R>(int r0, int c0) noexcept {
                        const float *a_ptr[R];
                        for (int r = 0; r < R; ++r)
                            a_ptr[r] = A + static_cast<size_t>(r0 + r) * K;
                        const float *b0 = B + static_cast<size_t>(c0 + 0) * K;
                        const float *b1 = B + static_cast<size_t>(c0 + 1) * K;
                        const float *b2 = B + static_cast<size_t>(c0 + 2) * K;
                        const float *b3 = B + static_cast<size_t>(c0 + 3) * K;
                        float total[R][4] = {};
                        for (int t = 0; t < kSkinnyFP32FixedKTiles; ++t)
                        {
                            const int begin = t * tile_k;
                            const int end = begin + tile_k;
                            __m512 acc[R][4];
#pragma GCC unroll 4
                            for (int r = 0; r < R; ++r)
                            {
                                acc[r][0] = _mm512_setzero_ps();
                                acc[r][1] = _mm512_setzero_ps();
                                acc[r][2] = _mm512_setzero_ps();
                                acc[r][3] = _mm512_setzero_ps();
                            }
                            for (int i = begin; i < end; i += 16)
                            {
                                const __m512 bv0 = _mm512_loadu_ps(b0 + i);
                                const __m512 bv1 = _mm512_loadu_ps(b1 + i);
                                const __m512 bv2 = _mm512_loadu_ps(b2 + i);
                                const __m512 bv3 = _mm512_loadu_ps(b3 + i);
#pragma GCC unroll 4
                                for (int r = 0; r < R; ++r)
                                {
                                    const __m512 av = _mm512_loadu_ps(a_ptr[r] + i);
                                    acc[r][0] = _mm512_fmadd_ps(av, bv0, acc[r][0]);
                                    acc[r][1] = _mm512_fmadd_ps(av, bv1, acc[r][1]);
                                    acc[r][2] = _mm512_fmadd_ps(av, bv2, acc[r][2]);
                                    acc[r][3] = _mm512_fmadd_ps(av, bv3, acc[r][3]);
                                }
                            }
                            alignas(64) float lanes[16];
                            for (int r = 0; r < R; ++r)
                                for (int c = 0; c < 4; ++c)
                                {
                                    _mm512_store_ps(lanes, acc[r][c]);
                                    float sum = lanes[0];
                                    for (int l = 1; l < 16; ++l)
                                        sum += lanes[l];
                                    total[r][c] += sum;
                                }
                        }
                        for (int r = 0; r < R; ++r)
                            for (int c = 0; c < 4; ++c)
                                storeOut(r0 + r, c0 + c, total[r][c]);
                    };

                    const int col_quads = N / 4;
                    const int tail_start = col_quads * 4;
                    const int row_strips = (M + 3) / 4;
                    const int quad_tasks = row_strips * col_quads;
                    const int tail_tasks = M * (N - tail_start);
                    auto avx512_work = [&]()
                    {
#pragma omp for schedule(static) nowait
                        for (int task = 0; task < quad_tasks; ++task)
                        {
                            const int rs = task / col_quads;
                            const int cq = task % col_quads;
                            const int r0 = rs * 4;
                            const int mr = std::min(4, M - r0);
                            const int c0 = cq * 4;
                            bool all_active = true;
                            if (selection)
                            {
                                for (int r = 0; r < mr; ++r)
                                    if (!selection->hostRowIsActive(r0 + r))
                                        all_active = false;
                            }
                            if (!all_active)
                            {
                                for (int r = 0; r < mr; ++r)
                                {
                                    if (!selection->hostRowIsActive(r0 + r))
                                        continue;
                                    runRx4AVX512.template operator()<1>(r0 + r, c0);
                                }
                                continue;
                            }
                            switch (mr)
                            {
                            case 4: runRx4AVX512.template operator()<4>(r0, c0); break;
                            case 3: runRx4AVX512.template operator()<3>(r0, c0); break;
                            case 2: runRx4AVX512.template operator()<2>(r0, c0); break;
                            default: runRx4AVX512.template operator()<1>(r0, c0); break;
                            }
                        }
                        if (tail_tasks > 0)
                        {
                            const int tail_cols = N - tail_start;
#pragma omp for schedule(static) nowait
                            for (int task = 0; task < tail_tasks; ++task)
                            {
                                const int row = task / tail_cols;
                                const int col = tail_start + (task % tail_cols);
                                if (selection && !selection->hostRowIsActive(row))
                                    continue;
                                storeOut(row, col, dotFP32FixedTreeComplete(
                                    A + static_cast<size_t>(row) * K,
                                    B + static_cast<size_t>(col) * K, K, isa));
                            }
                        }
#pragma omp barrier
                    };
                    OMP_WORKSHARE_REGION(avx512_work);
                    return true;
                }
#endif
#if defined(__AVX2__) && defined(__FMA__)
                if (isa == ISALevel::AVX2 && N >= 2)
                {
                    // Exact 0-ULP 4x16 fixed-tree register-blocked AVX2 micro-tiles:
                    //   M==1 & N>=4: 1x4 (8 YMM accs, 0 spills, 100% DRAM BW)
                    //   M>=2:        Rx2 (R in 1..3 -> up to 12 YMM accs + 2 b + 1 a = 15 YMMs, 0 spills, 100% FMA pipe!)
                    auto run1x4AVX2 = [&](int row, int c0) noexcept {
                        const float *a_row = A + static_cast<size_t>(row) * K;
                        const float *b0 = B + static_cast<size_t>(c0 + 0) * K;
                        const float *b1 = B + static_cast<size_t>(c0 + 1) * K;
                        const float *b2 = B + static_cast<size_t>(c0 + 2) * K;
                        const float *b3 = B + static_cast<size_t>(c0 + 3) * K;
                        float total[4] = {};
                        for (int t = 0; t < kSkinnyFP32FixedKTiles; ++t)
                        {
                            const int begin = t * tile_k;
                            const int end = begin + tile_k;
                            __m256 a0l = _mm256_setzero_ps(), a0h = _mm256_setzero_ps();
                            __m256 a1l = _mm256_setzero_ps(), a1h = _mm256_setzero_ps();
                            __m256 a2l = _mm256_setzero_ps(), a2h = _mm256_setzero_ps();
                            __m256 a3l = _mm256_setzero_ps(), a3h = _mm256_setzero_ps();
                            for (int i = begin; i < end; i += 16)
                            {
                                const __m256 avl = _mm256_loadu_ps(a_row + i);
                                a0l = _mm256_fmadd_ps(avl, _mm256_loadu_ps(b0 + i), a0l);
                                a1l = _mm256_fmadd_ps(avl, _mm256_loadu_ps(b1 + i), a1l);
                                a2l = _mm256_fmadd_ps(avl, _mm256_loadu_ps(b2 + i), a2l);
                                a3l = _mm256_fmadd_ps(avl, _mm256_loadu_ps(b3 + i), a3l);
                                const __m256 avh = _mm256_loadu_ps(a_row + i + 8);
                                a0h = _mm256_fmadd_ps(avh, _mm256_loadu_ps(b0 + i + 8), a0h);
                                a1h = _mm256_fmadd_ps(avh, _mm256_loadu_ps(b1 + i + 8), a1h);
                                a2h = _mm256_fmadd_ps(avh, _mm256_loadu_ps(b2 + i + 8), a2h);
                                a3h = _mm256_fmadd_ps(avh, _mm256_loadu_ps(b3 + i + 8), a3h);
                            }
                            alignas(32) float lanes[4][16];
                            _mm256_store_ps(lanes[0], a0l); _mm256_store_ps(lanes[0] + 8, a0h);
                            _mm256_store_ps(lanes[1], a1l); _mm256_store_ps(lanes[1] + 8, a1h);
                            _mm256_store_ps(lanes[2], a2l); _mm256_store_ps(lanes[2] + 8, a2h);
                            _mm256_store_ps(lanes[3], a3l); _mm256_store_ps(lanes[3] + 8, a3h);
                            for (int c = 0; c < 4; ++c)
                            {
                                float sum = lanes[c][0];
                                for (int l = 1; l < 16; ++l)
                                    sum += lanes[c][l];
                                total[c] += sum;
                            }
                        }
                        for (int c = 0; c < 4; ++c)
                            storeOut(row, c0 + c, total[c]);
                    };

                    auto runRx2AVX2 = [&]<int R>(int r0, int c0) noexcept {
                        const float *a_ptr[R];
                        for (int r = 0; r < R; ++r)
                            a_ptr[r] = A + static_cast<size_t>(r0 + r) * K;
                        const float *b0 = B + static_cast<size_t>(c0 + 0) * K;
                        const float *b1 = B + static_cast<size_t>(c0 + 1) * K;
                        float total[R][2] = {};
                        for (int t = 0; t < kSkinnyFP32FixedKTiles; ++t)
                        {
                            const int begin = t * tile_k;
                            const int end = begin + tile_k;
                            __m256 lo[R][2], hi[R][2];
#pragma GCC unroll 3
                            for (int r = 0; r < R; ++r)
                            {
                                lo[r][0] = _mm256_setzero_ps(); hi[r][0] = _mm256_setzero_ps();
                                lo[r][1] = _mm256_setzero_ps(); hi[r][1] = _mm256_setzero_ps();
                            }
                            for (int i = begin; i < end; i += 16)
                            {
                                const __m256 b0l = _mm256_loadu_ps(b0 + i);
                                const __m256 b1l = _mm256_loadu_ps(b1 + i);
#pragma GCC unroll 3
                                for (int r = 0; r < R; ++r)
                                {
                                    const __m256 avl = _mm256_loadu_ps(a_ptr[r] + i);
                                    lo[r][0] = _mm256_fmadd_ps(avl, b0l, lo[r][0]);
                                    lo[r][1] = _mm256_fmadd_ps(avl, b1l, lo[r][1]);
                                }
                                const __m256 b0h = _mm256_loadu_ps(b0 + i + 8);
                                const __m256 b1h = _mm256_loadu_ps(b1 + i + 8);
#pragma GCC unroll 3
                                for (int r = 0; r < R; ++r)
                                {
                                    const __m256 avh = _mm256_loadu_ps(a_ptr[r] + i + 8);
                                    hi[r][0] = _mm256_fmadd_ps(avh, b0h, hi[r][0]);
                                    hi[r][1] = _mm256_fmadd_ps(avh, b1h, hi[r][1]);
                                }
                            }
                            alignas(32) float lanes[16];
                            for (int r = 0; r < R; ++r)
                                for (int c = 0; c < 2; ++c)
                                {
                                    _mm256_store_ps(lanes, lo[r][c]);
                                    _mm256_store_ps(lanes + 8, hi[r][c]);
                                    float sum = lanes[0];
                                    for (int l = 1; l < 16; ++l)
                                        sum += lanes[l];
                                    total[r][c] += sum;
                                }
                        }
                        for (int r = 0; r < R; ++r)
                            for (int c = 0; c < 2; ++c)
                                storeOut(r0 + r, c0 + c, total[r][c]);
                    };

                    if (M == 1 && N >= 4)
                    {
                        const int col_quads = N / 4;
                        const int tail_start = col_quads * 4;
                        auto m1_avx2_work = [&]()
                        {
                            const bool active = !selection || selection->hostRowIsActive(0);
                            if (active)
                            {
#pragma omp for schedule(static) nowait
                                for (int cq = 0; cq < col_quads; ++cq)
                                    run1x4AVX2(0, cq * 4);
                                if (tail_start < N)
                                {
#pragma omp for schedule(static) nowait
                                    for (int col = tail_start; col < N; ++col)
                                        storeOut(0, col, dotFP32FixedTreeComplete(A, B + static_cast<size_t>(col) * K, K, isa));
                                }
                            }
#pragma omp barrier
                        };
                        OMP_WORKSHARE_REGION(m1_avx2_work);
                        return true;
                    }

                    const int col_pairs = N / 2;
                    const int tail_start = col_pairs * 2;
                    const int row_strips = (M + 2) / 3;
                    const int pair_tasks = row_strips * col_pairs;
                    auto avx2_work = [&]()
                    {
#pragma omp for schedule(static) nowait
                        for (int task = 0; task < pair_tasks; ++task)
                        {
                            const int rs = task / col_pairs;
                            const int cp = task % col_pairs;
                            const int r0 = rs * 3;
                            const int mr = std::min(3, M - r0);
                            const int c0 = cp * 2;
                            bool all_active = true;
                            if (selection)
                            {
                                for (int r = 0; r < mr; ++r)
                                    if (!selection->hostRowIsActive(r0 + r))
                                        all_active = false;
                            }
                            if (!all_active)
                            {
                                for (int r = 0; r < mr; ++r)
                                    if (selection->hostRowIsActive(r0 + r))
                                        runRx2AVX2.template operator()<1>(r0 + r, c0);
                                continue;
                            }
                            switch (mr)
                            {
                            case 3: runRx2AVX2.template operator()<3>(r0, c0); break;
                            case 2: runRx2AVX2.template operator()<2>(r0, c0); break;
                            default: runRx2AVX2.template operator()<1>(r0, c0); break;
                            }
                        }
                        if (tail_start < N)
                        {
#pragma omp for schedule(static) nowait
                            for (int row = 0; row < M; ++row)
                            {
                                if (selection && !selection->hostRowIsActive(row))
                                    continue;
                                storeOut(row, tail_start, dotFP32FixedTreeComplete(
                                    A + static_cast<size_t>(row) * K,
                                    B + static_cast<size_t>(tail_start) * K, K, isa));
                            }
                        }
#pragma omp barrier
                    };
                    OMP_WORKSHARE_REGION(avx2_work);
                    return true;
                }
#endif
                // Scalar / narrow fallback (also covers N < 4 on AVX-512, N == 1 on AVX2, and AArch64).
                auto fixed_tree_fallback = [&]()
                {
#pragma omp for collapse(2) schedule(static)
                    for (int row = 0; row < M; ++row)
                    {
                        for (int col = 0; col < N; ++col)
                        {
                            if (selection && !selection->hostRowIsActive(row))
                                continue;
                            storeOut(row, col, dotFP32FixedTreeComplete(
                                A + static_cast<size_t>(row) * K,
                                B + static_cast<size_t>(col) * K, K, isa));
                        }
                    }
                };
                OMP_WORKSHARE_REGION(fixed_tree_fallback);
                return true;
            }

            /*
             * MTP verifier rows need decode-equivalent FP32 accumulation, so
             * every row keeps the scalar kk order of one-row decode (see
             * skinnyFP32TileDot). The ordinary row/column loop below is
             * correct, but it reloads the same B row once per verifier row.
             * This grouped-column path tiles runtime M in fixed four- or
             * eight-row groups and reuses that B row; the fixed tiles bound
             * register pressure.
             */
            const int workers = omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads();
            const int tile_height = skinnyFP32TileHeight(M, N, workers, selection != nullptr);
            const int row_tiles = selection ? selection->hostTiles(tile_height) : (M + tile_height - 1) / tile_height;
            const int64_t scalar_tasks = static_cast<int64_t>(M) * N;
            const int64_t grouped_tasks = static_cast<int64_t>(row_tiles) * N;
            // Reuse is economical only if it does not discard useful worker
            // parallelism. This admits narrow MTP projections such as N=48,
            // while retaining the fine grid for truly undersubscribed work.
            if (transpose_B && M >= 2 &&
                grouped_tasks >= std::min<int64_t>(scalar_tasks, workers))
            {
                auto grouped_column_work = [&]()
                {
#pragma omp for collapse(2) schedule(static)
                    for (int row_tile = 0; row_tile < row_tiles; ++row_tile)
                    {
                        for (int col = 0; col < N; ++col)
                        {
                            const auto span=selection ? selection->hostTileSpan(row_tile,tile_height) :
                                ProjectionRowSpan{row_tile*tile_height,std::min(M,(row_tile+1)*tile_height)};
                            const int first_row=span.first;
                            const int tile_rows=span.size();
                            if(tile_rows==0)continue;
                            float accumulators[kSkinnyFP32WideRowTile] = {};
                            skinnyFP32TileRows(A + static_cast<size_t>(first_row) * K,
                                               B + static_cast<size_t>(col) * K,
                                               tile_rows, K, accumulators);

                            for (int tile_row = 0; tile_row < tile_rows; ++tile_row)
                            {
                                const size_t output_index =
                                    static_cast<size_t>(first_row + tile_row) * N + col;
                                C[output_index] = completeSkinnyMatmulValue(
                                    accumulators[tile_row], alpha, beta, C + output_index,
                                    bias ? bias + col : nullptr);
                            }
                        }
                    }
                };
                OMP_WORKSHARE_REGION(grouped_column_work);
                return true;
            }

            auto work = [&]()
            {
#pragma omp for collapse(2) schedule(static)
                for (int row = 0; row < M; ++row)
                {
                    for (int col = 0; col < N; ++col)
                    {
                        if(selection && !selection->hostRowIsActive(row))continue;
                        float acc = 0.0f;
                        const float *a_row = A + static_cast<size_t>(row) * K;
                        if (transpose_B)
                        {
                            const float *b_row = B + static_cast<size_t>(col) * K;
                            for (int kk = 0; kk < K; ++kk)
                                acc = std::fma(a_row[kk], b_row[kk], acc);
                        }
                        else
                        {
                            for (int kk = 0; kk < K; ++kk)
                                acc = std::fma(a_row[kk], B[static_cast<size_t>(kk) * N + col], acc);
                        }

                        float *output = C + static_cast<size_t>(row) * N + col;
                        *output = completeSkinnyMatmulValue(acc, alpha, beta, output,
                            bias ? bias + col : nullptr);
                    }
                }
            };
            OMP_WORKSHARE_REGION(work);
            return true;
        }

        /** @brief One member of a pooled skinny FP32 projection transaction. */
        struct SkinnyFP32Member
        {
            const float *B = nullptr;    ///< N-by-K weights, one contiguous row per output column.
            float *C = nullptr;          ///< Row-major M-by-N output, also read when beta is nonzero.
            int N = 0;                   ///< Output columns of this member.
            const float *bias = nullptr; ///< Optional N-element bias.
        };

        /** @brief Largest member count one pooled skinny FP32 transaction admits. */
        inline constexpr int kSkinnyFP32MaxPooledMembers = 8;

        /**
         * @brief Multiply several transposed-weight skinny FP32 projections of one input in one team fork.
         *
         * Calling run_fp32_skinny_matmul once per member forks and joins one
         * OpenMP team per member. Here every member's (row tile, column) task
         * joins one static workshare instead, so a fused call costs exactly one
         * fork. Every output element is still the same skinnyFP32TileDot
         * accumulator and completeSkinnyMatmulValue epilogue, so the pooled
         * outputs are byte-identical to the per-member calls for every M,
         * N, member count and worker count; only the task partition changes.
         *
         * @param A Row-major M-by-K input shared by all members.
         * @param members Member weights/outputs; they must not alias A or each other.
         * @param member_count Number of members, from 1 to kSkinnyFP32MaxPooledMembers.
         * @param M Input rows.
         * @param K Shared dot-product length.
         * @param alpha Multiplier applied after the complete ordered dot product.
         * @param beta Multiplier of the preceding output; zero disables its read.
         * @return False for invalid dimensions or pointers; true after publication.
         * @throws std::invalid_argument For an oversized member count or overlapping storage.
         */
        inline bool run_fp32_skinny_matmul_members(const float *A,
                                                   const SkinnyFP32Member *members,
                                                   int member_count,
                                                   int M,
                                                   int K,
                                                   float alpha = 1.0f,
                                                   float beta = 0.0f)
        {
            if (member_count < 1 || member_count > kSkinnyFP32MaxPooledMembers || !members)
                throw std::invalid_argument("Pooled skinny FP32 projection needs 1..8 members");
            if (!A || M < 0 || K < 0)
            {
                LOG_ERROR("[FloatingPointGemmKernel] Invalid pooled skinny FP32 input: "
                          << "A=" << static_cast<const void *>(A) << " M=" << M << " K=" << K);
                return false;
            }
            // Column offsets of each member in the flattened task grid. The
            // fixed array keeps the call free of heap allocation.
            std::array<int, kSkinnyFP32MaxPooledMembers + 1> offsets{};
            const auto *input_begin = reinterpret_cast<const std::byte *>(A);
            const auto *input_end = input_begin + static_cast<size_t>(M) * K * sizeof(float);
            for (int member = 0; member < member_count; ++member)
            {
                const auto &current = members[member];
                if (!current.B || !current.C || current.N < 0)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] Invalid pooled skinny FP32 member " << member
                              << ": B=" << static_cast<const void *>(current.B)
                              << " C=" << static_cast<void *>(current.C) << " N=" << current.N);
                    return false;
                }
                // Per-member calls run sequentially, so a later member could
                // observe an earlier member's output. One pooled workshare
                // has no such order; overlapping storage is a contract error.
                const auto *output_begin = reinterpret_cast<const std::byte *>(current.C);
                const auto *output_end = output_begin + static_cast<size_t>(M) * current.N * sizeof(float);
                if (output_begin < input_end && input_begin < output_end)
                    throw std::invalid_argument("Pooled skinny FP32 output overlaps its input");
                for (int other = 0; other < member; ++other)
                {
                    const auto *other_begin = reinterpret_cast<const std::byte *>(members[other].C);
                    const auto *other_end = other_begin + static_cast<size_t>(M) * members[other].N * sizeof(float);
                    if (output_begin < other_end && other_begin < output_end)
                        throw std::invalid_argument("Pooled skinny FP32 member outputs overlap");
                }
                offsets[static_cast<size_t>(member) + 1] = offsets[static_cast<size_t>(member)] + current.N;
            }
            const int total_columns = offsets[static_cast<size_t>(member_count)];

            const auto selection = cpuFloatingProjectionRows(M);
            if (selection)
            {
                if (selection->physicalRows() != M)
                    throw std::invalid_argument("Floating projection selection exceeds matrix rows");
                selection->validateHostPublications();
            }
            const int tile_height = skinnyFP32TileHeight(M, total_columns,
                omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads(), selection.has_value());
            const int row_tiles = selection ? selection->hostTiles(tile_height)
                                            : (M + tile_height - 1) / tile_height;
            if (row_tiles == 0 || total_columns == 0)
                return true;

            auto pooled_work = [&]()
            {
#pragma omp for collapse(2) schedule(static)
                for (int row_tile = 0; row_tile < row_tiles; ++row_tile)
                {
                    for (int column = 0; column < total_columns; ++column)
                    {
                        const auto span = selection
                            ? selection->hostTileSpan(row_tile, tile_height)
                            : ProjectionRowSpan{row_tile * tile_height,
                                                std::min(M, (row_tile + 1) * tile_height)};
                        const int first_row = span.first;
                        const int tile_rows = span.size();
                        if (tile_rows == 0)
                            continue;
                        int member = 0;
                        while (column >= offsets[static_cast<size_t>(member) + 1])
                            ++member;
                        const auto &owner = members[member];
                        const int col = column - offsets[static_cast<size_t>(member)];
                        float accumulators[kSkinnyFP32WideRowTile] = {};
                        if (usesFixedTreeSkinnyFP32(owner.N, K, /*transpose_B=*/true))
                        {
                            const ISALevel isa = activeISALevel();
                            const float *b_col = owner.B + static_cast<size_t>(col) * K;
                            for (int tile_row = 0; tile_row < tile_rows; ++tile_row)
                                accumulators[tile_row] = dotFP32FixedTreeComplete(
                                    A + static_cast<size_t>(first_row + tile_row) * K, b_col, K, isa);
                        }
                        else
                        {
                            skinnyFP32TileRows(A + static_cast<size_t>(first_row) * K,
                                               owner.B + static_cast<size_t>(col) * K,
                                               tile_rows, K, accumulators);
                        }
                        for (int tile_row = 0; tile_row < tile_rows; ++tile_row)
                        {
                            const size_t output_index =
                                static_cast<size_t>(first_row + tile_row) * owner.N + col;
                            owner.C[output_index] = completeSkinnyMatmulValue(
                                accumulators[tile_row], alpha, beta, owner.C + output_index,
                                owner.bias ? owner.bias + col : nullptr);
                        }
                    }
                }
            };
            OMP_WORKSHARE_REGION(pooled_work);
            return true;
        }

        /**
         * @brief Execute a decode-equivalent small-M GEMM for 16-bit float storage.
         *
         * MTP verifier publication compares grouped candidate rows against the
         * exact M=1 decode path.  Library BF16/FP16 GEMMs are allowed to choose
         * different vector widths or reduction trees when M changes, so verifier
         * rows use this deliberately simple primitive.  It converts each 16-bit
         * activation/weight element to FP32 at the same point in the K loop and
         * accumulates in scalar FP32, matching the serial decode dot-product
         * order while still grouping rows and columns inside one OpenMP region.
         */
        template <typename DecodeFn>
        inline bool run_16bit_skinny_matmul(const uint16_t *A,
                                            const uint16_t *B,
                                            float *C,
                                            int M,
                                            int N,
                                            int K,
                                            bool transpose_B,
                                            DecodeFn decode,
                                            float alpha = 1.0f,
                                            float beta = 0.0f)
        {
            if (!A || !B || !C || M < 0 || N < 0 || K < 0)
            {
                LOG_ERROR("[FloatingPointGemmKernel] Invalid skinny 16-bit matmul pointers/dims: "
                          << "A=" << static_cast<const void *>(A)
                          << " B=" << static_cast<const void *>(B)
                          << " C=" << static_cast<void *>(C)
                          << " M=" << M << " N=" << N << " K=" << K);
                return false;
            }

            /*
             * Four-row tiles reuse each decoded weight value without joining
             * the per-row accumulators. Every accumulator still visits K in
             * increasing order, exactly as the one-row decode primitive does.
             */
            const auto selection=cpuFloatingProjectionRows(M);
            constexpr int kVerifierRowTile = 4;
            const int row_tiles = selection ? selection->hostTiles(kVerifierRowTile) : (M + kVerifierRowTile - 1) / kVerifierRowTile;
            auto work = [&]()
            {
#pragma omp for collapse(2) schedule(static)
                for (int row_tile = 0; row_tile < row_tiles; ++row_tile)
                {
                    for (int col = 0; col < N; ++col)
                    {
                        const auto span=selection ? selection->hostTileSpan(row_tile,kVerifierRowTile) :
                            ProjectionRowSpan{row_tile*kVerifierRowTile,std::min(M,(row_tile+1)*kVerifierRowTile)};
                        const int first_row=span.first;
                        const int tile_rows=span.size();
                        if(tile_rows==0)continue;
                        float accumulators[kVerifierRowTile] = {};
                        for (int kk = 0; kk < K; ++kk)
                        {
                            const uint16_t b_bits = transpose_B
                                                        ? B[static_cast<size_t>(col) * K + kk]
                                                        : B[static_cast<size_t>(kk) * N + col];
                            const float b = decode(b_bits);
                            for (int tile_row = 0; tile_row < tile_rows; ++tile_row)
                            {
                                const uint16_t *a_row =
                                    A + static_cast<size_t>(first_row + tile_row) * K;
                                accumulators[tile_row] = std::fma(decode(a_row[kk]), b, accumulators[tile_row]);
                            }
                        }

                        for (int tile_row = 0; tile_row < tile_rows; ++tile_row)
                        {
                            const size_t output_index =
                                static_cast<size_t>(first_row + tile_row) * N + col;
                            C[output_index] = completeSkinnyMatmulValue(
                                accumulators[tile_row], alpha, beta, C + output_index);
                        }
                    }
                }
            };
            OMP_WORKSHARE_REGION(work);
            return true;
        }

        inline bool run_fp16_skinny_matmul(const uint16_t *A,
                                           const uint16_t *B,
                                           float *C,
                                           int M,
                                           int N,
                                           int K,
                                           bool transpose_B,
                                           float alpha = 1.0f,
                                           float beta = 0.0f)
        {
            return run_16bit_skinny_matmul(
                A, B, C, M, N, K, transpose_B,
                [](uint16_t value)
                {
                    return fp16_to_fp32(value);
                },
                alpha,
                beta);
        }

        inline bool run_bf16_skinny_matmul(const uint16_t *A,
                                           const uint16_t *B,
                                           float *C,
                                           int M,
                                           int N,
                                           int K,
                                           bool transpose_B,
                                           float alpha = 1.0f,
                                           float beta = 0.0f)
        {
            return run_16bit_skinny_matmul(
                A, B, C, M, N, K, transpose_B,
                [](uint16_t value)
                {
                    return simd::bf16_to_fp32(value);
                },
                alpha,
                beta);
        }

        /**
         * @brief Decode-equivalent small-M GEMM for FP32 activations and 16-bit weights.
         *
         * Floating FP16/BF16 model weights still commonly feed FP32 hidden rows
         * in verifier publication code.  This helper is the CPU counterpart to
         * the GPU fp32x16 verifier kernels: it keeps A in FP32, converts each
         * 16-bit weight element inside the scalar K loop, and therefore gives
         * M=1 and grouped runtime-M rows one shared reduction contract.
         */
        template <typename DecodeFn>
        inline bool run_fp32x16_skinny_matmul(const float *A,
                                              const uint16_t *B,
                                              float *C,
                                              int M,
                                              int N,
                                              int K,
                                              bool transpose_B,
                                              DecodeFn decode,
                                              float alpha = 1.0f,
                                              float beta = 0.0f,
                                              const FloatingProjectionRows *selection = nullptr)
        {
            if (!A || !B || !C || M < 0 || N < 0 || K < 0)
            {
                LOG_ERROR("[FloatingPointGemmKernel] Invalid skinny FP32x16 matmul pointers/dims: "
                          << "A=" << static_cast<const void *>(A)
                          << " B=" << static_cast<const void *>(B)
                          << " C=" << static_cast<void *>(C)
                          << " M=" << M << " N=" << N << " K=" << K);
                return false;
            }

            const auto scoped_selection=cpuFloatingProjectionRows(M);
            if(!selection&&scoped_selection)selection=&*scoped_selection;

            if(selection) {
                if(selection->physicalRows()!=M)throw std::invalid_argument("Floating projection selection exceeds matrix rows");
                selection->validateHostPublications();
            }

            /*
             * Match the homogeneous 16-bit primitive above: a fixed four-row
             * tile shares each decoded weight while preserving one independent
             * scalar K reduction per verifier row.
             */
            constexpr int kVerifierRowTile = 4;
            const int row_tiles =
                selection ? selection->hostTiles(kVerifierRowTile) : (M + kVerifierRowTile - 1) / kVerifierRowTile;
            auto work = [&]()
            {
#pragma omp for collapse(2) schedule(static)
                for (int row_tile = 0; row_tile < row_tiles; ++row_tile)
                {
                    for (int col = 0; col < N; ++col)
                    {
                        const auto span=selection ? selection->hostTileSpan(row_tile,kVerifierRowTile) :
                                ProjectionRowSpan{row_tile*kVerifierRowTile,std::min(M,(row_tile+1)*kVerifierRowTile)};
                            const int first_row=span.first;
                            const int tile_rows=span.size();
                            if(tile_rows==0)continue;
                        float accumulators[kVerifierRowTile] = {};
                        for (int kk = 0; kk < K; ++kk)
                        {
                            const uint16_t b_bits = transpose_B
                                                        ? B[static_cast<size_t>(col) * K + kk]
                                                        : B[static_cast<size_t>(kk) * N + col];
                            const float b = decode(b_bits);
                            for (int tile_row = 0; tile_row < tile_rows; ++tile_row)
                            {
                                const float *a_row =
                                    A + static_cast<size_t>(first_row + tile_row) * K;
                                accumulators[tile_row] = std::fma(a_row[kk], b, accumulators[tile_row]);
                            }
                        }

                        for (int tile_row = 0; tile_row < tile_rows; ++tile_row)
                        {
                            const size_t output_index =
                                static_cast<size_t>(first_row + tile_row) * N + col;
                            C[output_index] = completeSkinnyMatmulValue(
                                accumulators[tile_row], alpha, beta, C + output_index);
                        }
                    }
                }
            };
            OMP_WORKSHARE_REGION(work);
            return true;
        }

        // Forward-declared here; defined after the 256-lane SIMD tree helpers below so
        // transposed FP16/BF16 weights execute the exact fixed-256-lane AVX-512 / AVX2 /
        // Scalar tree (including 16x16 L1d-blocked prefill and 4x4 micro-tiles) with
        // 0-ULP serial-row byte equivalence.
        inline bool run_fp32xfp16_skinny_matmul(const float *A,
                                                const uint16_t *B,
                                                float *C,
                                                int M,
                                                int N,
                                                int K,
                                                bool transpose_B,
                                                float alpha = 1.0f,
                                                float beta = 0.0f,
                                                const FloatingProjectionRows *selection = nullptr);

        inline bool run_fp32xbf16_skinny_matmul(const float *A,
                                                const uint16_t *B,
                                                float *C,
                                                int M,
                                                int N,
                                                int K,
                                                bool transpose_B,
                                                float alpha = 1.0f,
                                                float beta = 0.0f,
                                                const FloatingProjectionRows *selection = nullptr,
                                                bool decode_equivalent = false);

        /**
         * @brief Round one scalar FP32 operand through IEEE binary16 RNE.
         *
         * SIMD paths use F16C/AVX512 conversions in registers. This bitwise scalar
         * implementation also rounds subnormal ties, independent of MXCSR/FTZ;
         * it is used only by the actual Scalar ISA implementation. No clipping
         * or activation-Q8 policy is applied to floating operands.
         * @param value Original FP32 operand.
         * @return Exactly widened binary16 RNE value, including signed zero.
         */
        inline float roundFloatingOperandHalfRNE(float value) noexcept
        {
            uint32_t bits; std::memcpy(&bits, &value, sizeof(bits));
            const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
            const uint32_t mantissa = bits & 0x7fffffu;
            int exponent = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
            uint16_t half;
            if (((bits >> 23) & 0xffu) == 0xffu)
                half = static_cast<uint16_t>(sign | 0x7c00u | (mantissa ? ((mantissa >> 13) | 0x200u) : 0u));
            else if (exponent <= 0)
            {
                if (exponent < -10) half = sign;
                else
                {
                    const uint32_t significand = mantissa | 0x800000u;
                    const int shift = 14 - exponent;
                    const uint32_t low = significand & ((uint32_t{1} << shift) - 1u);
                    const uint32_t tie = uint32_t{1} << (shift - 1);
                    const uint32_t truncated = significand >> shift;
                    half = static_cast<uint16_t>(sign | (truncated + (low > tie || (low == tie && (truncated & 1u)))));
                }
            }
            else if (exponent >= 31) half = static_cast<uint16_t>(sign | 0x7c00u);
            else
            {
                uint32_t rounded = mantissa + 0xfffu + ((mantissa >> 13) & 1u);
                if (rounded >= 0x800000u) { ++exponent; rounded = 0; }
                half = static_cast<uint16_t>(sign | (exponent << 10) | (rounded >> 13));
            }
            return fp16_to_fp32(half);
        }

        /**
         * @brief Decode one GPU-aligned floating-expert weight without changing bits.
         *
         * @tparam WeightType Native floating tensor storage type.
         * @param weights Contiguous row-major weight storage.
         * @param index Element index in that storage.
         * @return The exactly represented FP32 value used by device kernels.
         */
        template <TensorType WeightType>
        inline float load_gpu_aligned_expert_weight_scalar(
            const void *weights,
            std::size_t index) noexcept
        {
            static_assert(
                WeightType == TensorType::FP32 ||
                    WeightType == TensorType::FP16 ||
                    WeightType == TensorType::BF16,
                "GPU-aligned expert weights must use a floating storage type");
            if constexpr (WeightType == TensorType::FP32)
                return static_cast<const float *>(weights)[index];
            else if constexpr (WeightType == TensorType::FP16)
                return fp16_to_fp32(
                    static_cast<const std::uint16_t *>(weights)[index]);
            else
                return simd::bf16_to_fp32(
                    static_cast<const std::uint16_t *>(weights)[index]);
        }

#if defined(__AVX512F__) && defined(__AVX512BW__)
        /**
         * @brief Load sixteen contiguous GPU-aligned expert weights as exact FP32 lanes.
         *
         * BF16 conversion is the format's exact left shift. FP16 uses the ISA's
         * IEEE conversion instruction; both produce the same finite binary32
         * words as the CUDA/HIP load helpers. Masked tail lanes become positive
         * zero, matching the initialized inactive GPU reduction lanes.
         *
         * @tparam WeightType Native floating tensor storage type.
         * @param weights Contiguous row-major weight storage.
         * @param index First element index.
         * @param mask Active lanes for a partial K tail.
         * @return Sixteen FP32 weight lanes.
         */
        template <TensorType WeightType>
        inline __m512 load_gpu_aligned_expert_weight_avx512(
            const void *weights,
            std::size_t index,
            __mmask16 mask) noexcept
        {
            static_assert(
                WeightType == TensorType::FP32 ||
                    WeightType == TensorType::FP16 ||
                    WeightType == TensorType::BF16,
                "GPU-aligned expert weights must use a floating storage type");
            if constexpr (WeightType == TensorType::FP32)
            {
                return _mm512_maskz_loadu_ps(
                    mask,
                    static_cast<const float *>(weights) + index);
            }
            else
            {
                const __m256i packed = _mm256_maskz_loadu_epi16(
                    mask,
                    static_cast<const std::uint16_t *>(weights) + index);
                if constexpr (WeightType == TensorType::FP16)
                    return _mm512_cvtph_ps(packed);
                else
                    return _mm512_castsi512_ps(
                        _mm512_slli_epi32(
                            _mm512_cvtepu16_epi32(packed), 16));
            }
        }

        /**
         * @brief Reduce the 256 logical GPU lanes with the identical add tree.
         *
         * Wide instructions process independent nodes from one tree level; a
         * store/load boundary separates levels. The last four levels use the
         * scalar explicit-rounding primitive. Consequently vector width changes
         * throughput without changing a single parenthesization or FP32 edge.
         *
         * @param partials Exactly 256 lane accumulators.
         * @return Root word of the fixed reduction tree.
         */
        inline float reduce_gpu_aligned_expert_partials_avx512(
            float *partials) noexcept
        {
            constexpr int kLanes =
                floating_expert_numerical_contract::kReductionLanes;
            for (int stride = kLanes / 2; stride >= 16; stride >>= 1)
            {
                for (int lane = 0; lane < stride; lane += 16)
                {
                    const __m512 lhs = _mm512_load_ps(partials + lane);
                    const __m512 rhs =
                        _mm512_load_ps(partials + lane + stride);
                    _mm512_store_ps(
                        partials + lane,
                        _mm512_add_ps(lhs, rhs));
                }
            }
            for (int stride = 8; stride > 0; stride >>= 1)
            {
                for (int lane = 0; lane < stride; ++lane)
                {
                    partials[lane] = device_fp32_contract::add(
                        partials[lane], partials[lane + stride]);
                }
            }
            return partials[0];
        }

        /**
         * @brief Compute one output column for a fixed number of rows with
         *        enough independent AVX-512 chains to cover FMA latency.
         *
         * The device contract owns 256 independent logical accumulators.  A
         * naive CPU translation completes all K contributions for one vector
         * of sixteen lanes before starting the next vector, leaving only
         * `Rows` dependent FMA chains in flight.  This schedule advances up to
         * sixteen chains together.  Each individual lane still observes the
         * identical increasing `base` order, and the final reduction uses the
         * unchanged device tree, so the optimization cannot alter a result bit.
         *
         * @tparam WeightType Native floating tensor storage type.
         * @tparam Rows Compile-time row count in `[1,4]`.
         * @tparam HalfRNE Round original FP32 A to binary16 RNE in SIMD registers.
         * @tparam HalfStorage Read already-physical-half A without another conversion.
         * @param activations First activation row for this tile.
         * @param weights Complete row-major transposed weight tensor.
         * @param weight_row Element offset of the selected output column.
         * @param k Reduction width and activation-row stride.
         * @param reduced Exact tree root for each row.
         */
        template <TensorType WeightType, int Rows, bool HalfRNE = false, bool HalfStorage = false>
        inline void dot_gpu_aligned_expert_rows_avx512(
            const std::conditional_t<HalfStorage, uint16_t, float> *activations,
            const void *weights,
            std::size_t weight_row,
            int k,
            float *reduced) noexcept
        {
            static_assert(Rows >= 1 && Rows <= 4);
            constexpr int kLanes =
                floating_expert_numerical_contract::kReductionLanes;
            constexpr int kVectorLanes = 16;

            // Fast M=1 decode path: keep all 16 ZMM lane accumulators live in
            // registers across the entire K loop, process full 256-element stripes
            // with zero branches/masks, and run the exact 256-lane binary reduction
            // tree in registers (zero 1 KiB stack zero-init or reload traffic).
            if constexpr (Rows == 1)
            {
                __m512 acc[16];
#pragma GCC unroll 16
                for (int b = 0; b < 16; ++b)
                    acc[b] = _mm512_setzero_ps();

                auto load_weight_full = [&](std::size_t idx) noexcept -> __m512 {
                    if constexpr (WeightType == TensorType::FP32)
                        return _mm512_loadu_ps(static_cast<const float *>(weights) + idx);
                    else if constexpr (WeightType == TensorType::FP16)
                        return _mm512_cvtph_ps(_mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(static_cast<const std::uint16_t *>(weights) + idx)));
                    else
                        return _mm512_castsi512_ps(_mm512_slli_epi32(
                            _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(static_cast<const std::uint16_t *>(weights) + idx))),
                            16));
                };

                int base = 0;
                for (; base + kLanes <= k; base += kLanes)
                {
#pragma GCC unroll 16
                    for (int block = 0; block < 16; ++block)
                    {
                        const int first_k = base + block * kVectorLanes;
                        const __m512 w = load_weight_full(weight_row + static_cast<std::size_t>(first_k));
                        __m512 a;
                        if constexpr (HalfStorage)
                        {
                            a = _mm512_cvtph_ps(_mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(activations + first_k)));
                        }
                        else
                        {
                            a = _mm512_loadu_ps(activations + first_k);
                            if constexpr (HalfRNE)
                                a = _mm512_cvtph_ps(_mm512_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                        }
                        acc[block] = _mm512_fmadd_ps(a, w, acc[block]);
                    }
                }
                if (base < k)
                {
#pragma GCC unroll 16
                    for (int block = 0; block < 16; ++block)
                    {
                        const int first_k = base + block * kVectorLanes;
                        if (first_k >= k)
                            continue;
                        const int valid = std::min(kVectorLanes, k - first_k);
                        const __mmask16 mask =
                            valid == kVectorLanes
                                ? static_cast<__mmask16>(0xffffu)
                                : static_cast<__mmask16>((std::uint32_t{1} << valid) - 1u);
                        const __m512 w = load_gpu_aligned_expert_weight_avx512<WeightType>(
                            weights, weight_row + static_cast<std::size_t>(first_k), mask);
                        __m512 a;
                        if constexpr (HalfStorage)
                            a = load_gpu_aligned_expert_weight_avx512<TensorType::FP16>(activations + first_k, 0, mask);
                        else
                        {
                            a = _mm512_maskz_loadu_ps(mask, activations + first_k);
                            if constexpr (HalfRNE)
                                a = _mm512_cvtph_ps(_mm512_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                        }
                        acc[block] = _mm512_fmadd_ps(a, w, acc[block]);
                    }
                }

                // Exact 256-lane binary add tree in registers (identical parenthesization
                // to reduce_gpu_aligned_expert_partials_avx512).
#pragma GCC unroll 8
                for (int i = 0; i < 8; ++i)
                    acc[i] = _mm512_add_ps(acc[i], acc[i + 8]);
#pragma GCC unroll 4
                for (int i = 0; i < 4; ++i)
                    acc[i] = _mm512_add_ps(acc[i], acc[i + 4]);
                acc[0] = _mm512_add_ps(acc[0], acc[2]);
                acc[1] = _mm512_add_ps(acc[1], acc[3]);
                acc[0] = _mm512_add_ps(acc[0], acc[1]);

                alignas(64) float tail16[16];
                _mm512_store_ps(tail16, acc[0]);
                for (int stride = 8; stride > 0; stride >>= 1)
                    for (int lane = 0; lane < stride; ++lane)
                        tail16[lane] = device_fp32_contract::add(tail16[lane], tail16[lane + stride]);
                reduced[0] = tail16[0];
                return;
            }

            // Bound live accumulators to sixteen, leaving ample registers for
            // the current weights, activation, masks, and address arithmetic.
            constexpr int kLaneBlocksPerTile = 16 / Rows;
            alignas(64) float partials[Rows][kLanes] = {};

            for (int lane_tile = 0; lane_tile < kLanes;
                 lane_tile += kVectorLanes * kLaneBlocksPerTile)
            {
                __m512 accumulators[Rows][kLaneBlocksPerTile];
                // These dimensions are compile-time constants.  Explicit
                // unrolling is required here: otherwise GCC leaves the array
                // compiler-indexed and reloads every accumulator from the
                // stack inside the FMA loop.
#pragma GCC unroll 4
                for (int row = 0; row < Rows; ++row)
                {
#pragma GCC unroll 16
                    for (int block = 0; block < kLaneBlocksPerTile; ++block)
                        accumulators[row][block] = _mm512_setzero_ps();
                }

                // Advancing base outside the lane-block loop exposes the
                // independent chains together and reads neighboring cache
                // lines before moving to the next 256-lane K stripe.
                for (int base = 0; base < k; base += kLanes)
                {
#pragma GCC unroll 16
                    for (int block = 0; block < kLaneBlocksPerTile; ++block)
                    {
                        const int lane_block =
                            lane_tile + block * kVectorLanes;
                        if (lane_block >= kLanes)
                            continue;
                        const int first_k = base + lane_block;
                        if (first_k >= k)
                            continue;
                        const int valid = std::min(kVectorLanes, k - first_k);
                        const __mmask16 mask =
                            valid == kVectorLanes
                                ? static_cast<__mmask16>(0xffffu)
                                : static_cast<__mmask16>(
                                      (std::uint32_t{1} << valid) - 1u);
                        const __m512 weight_values =
                            load_gpu_aligned_expert_weight_avx512<WeightType>(
                                weights,
                                weight_row +
                                    static_cast<std::size_t>(first_k),
                                mask);
#pragma GCC unroll 4
                        for (int row = 0; row < Rows; ++row)
                        {
                            const auto *activation_values =
                                activations +
                                static_cast<std::size_t>(row) * k +
                                static_cast<std::size_t>(first_k);
                            __m512 activation;
                            if constexpr (HalfStorage)
                                activation = load_gpu_aligned_expert_weight_avx512<TensorType::FP16>(activation_values, 0, mask);
                            else
                            {
                                activation = _mm512_maskz_loadu_ps(mask, activation_values);
                                if constexpr (HalfRNE)
                                    activation = _mm512_cvtph_ps(_mm512_cvtps_ph(activation, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                            }
                            accumulators[row][block] = _mm512_fmadd_ps(
                                activation, weight_values, accumulators[row][block]);
                        }
                    }
                }

#pragma GCC unroll 4
                for (int row = 0; row < Rows; ++row)
                {
#pragma GCC unroll 16
                    for (int block = 0; block < kLaneBlocksPerTile; ++block)
                    {
                        const int lane_block =
                            lane_tile + block * kVectorLanes;
                        if (lane_block < kLanes)
                        {
                            _mm512_store_ps(
                                partials[row] + lane_block,
                                accumulators[row][block]);
                        }
                    }
                }
            }

            for (int row = 0; row < Rows; ++row)
            {
                reduced[row] =
                    reduce_gpu_aligned_expert_partials_avx512(partials[row]);
            }
        }

        /**
         * @brief Compute a 4-row x 4-column prefill tile under the exact 256-lane
         *        GPU-aligned FP32 reduction tree on AVX-512.
         *
         * Keeps 16 ZMM accumulators (`4 rows x 4 cols`) live per 16-lane block so
         * activation loads and `HalfRNE` conversions are amortized 4x across columns
         * and FP16/BF16 weight conversions are amortized 4x across rows, while
         * executing the exact same per-lane ascending-K FMA sequence and 256-lane
         * binary reduction tree as @ref dot_gpu_aligned_expert_rows_avx512.
         */
        template <TensorType WeightType, bool HalfRNE = false, bool HalfStorage = false>
        __attribute__((noinline)) void dot_gpu_aligned_expert_4x4_avx512_general(
            const std::conditional_t<HalfStorage, uint16_t, float> *activations,
            const void *weights,
            std::size_t first_weight_row,
            int k,
            float reduced[4][4]) noexcept
        {
            constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
            constexpr int kVectorLanes = 16;
            alignas(64) float partials[4][4][kLanes];

            auto load_weight_full = [&](std::size_t idx) noexcept -> __m512 {
                if constexpr (WeightType == TensorType::FP32)
                    return _mm512_loadu_ps(static_cast<const float *>(weights) + idx);
                else if constexpr (WeightType == TensorType::FP16)
                    return _mm512_cvtph_ps(_mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(static_cast<const std::uint16_t *>(weights) + idx)));
                else
                    return _mm512_castsi512_ps(_mm512_slli_epi32(
                        _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(static_cast<const std::uint16_t *>(weights) + idx))),
                        16));
            };

            const std::size_t k_stride = static_cast<std::size_t>(k);
            for (int lane_offset = 0; lane_offset < kLanes; lane_offset += kVectorLanes)
            {
                __m512 acc[4][4];
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r)
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                        acc[r][c] = _mm512_setzero_ps();

                int base = 0;
                for (; base + lane_offset + kVectorLanes <= k; base += kLanes)
                {
                    const int first_k = base + lane_offset;
                    __m512 a[4];
#pragma GCC unroll 4
                    for (int r = 0; r < 4; ++r)
                    {
                        const auto *ap = activations + static_cast<std::size_t>(r) * k_stride + static_cast<std::size_t>(first_k);
                        if constexpr (HalfStorage)
                        {
                            a[r] = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(ap)));
                        }
                        else
                        {
                            a[r] = _mm512_loadu_ps(ap);
                            if constexpr (HalfRNE)
                                a[r] = _mm512_cvtph_ps(_mm512_cvtps_ph(a[r], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                        }
                    }
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                    {
                        const __m512 w = load_weight_full(
                            first_weight_row + static_cast<std::size_t>(c) * k_stride + static_cast<std::size_t>(first_k));
#pragma GCC unroll 4
                        for (int r = 0; r < 4; ++r)
                            acc[r][c] = _mm512_fmadd_ps(a[r], w, acc[r][c]);
                    }
                }
                const int tail_k = base + lane_offset;
                if (tail_k < k)
                {
                    const int valid = k - tail_k;
                    const __mmask16 mask = static_cast<__mmask16>((std::uint32_t{1} << valid) - 1u);
                    __m512 a[4];
#pragma GCC unroll 4
                    for (int r = 0; r < 4; ++r)
                    {
                        const auto *ap = activations + static_cast<std::size_t>(r) * k_stride + static_cast<std::size_t>(tail_k);
                        if constexpr (HalfStorage)
                            a[r] = load_gpu_aligned_expert_weight_avx512<TensorType::FP16>(ap, 0, mask);
                        else
                        {
                            a[r] = _mm512_maskz_loadu_ps(mask, ap);
                            if constexpr (HalfRNE)
                                a[r] = _mm512_cvtph_ps(_mm512_cvtps_ph(a[r], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                        }
                    }
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                    {
                        const __m512 w = load_gpu_aligned_expert_weight_avx512<WeightType>(
                            weights,
                            first_weight_row + static_cast<std::size_t>(c) * k_stride + static_cast<std::size_t>(tail_k),
                            mask);
#pragma GCC unroll 4
                        for (int r = 0; r < 4; ++r)
                            acc[r][c] = _mm512_fmadd_ps(a[r], w, acc[r][c]);
                    }
                }
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r)
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                        _mm512_store_ps(partials[r][c] + lane_offset, acc[r][c]);
            }

            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                {
                    reduced[r][c] = bf16_avx512::reduce256ExactBinaryTree(
                        _mm512_load_ps(partials[r][c] +   0), _mm512_load_ps(partials[r][c] +  16),
                        _mm512_load_ps(partials[r][c] +  32), _mm512_load_ps(partials[r][c] +  48),
                        _mm512_load_ps(partials[r][c] +  64), _mm512_load_ps(partials[r][c] +  80),
                        _mm512_load_ps(partials[r][c] +  96), _mm512_load_ps(partials[r][c] + 112),
                        _mm512_load_ps(partials[r][c] + 128), _mm512_load_ps(partials[r][c] + 144),
                        _mm512_load_ps(partials[r][c] + 160), _mm512_load_ps(partials[r][c] + 176),
                        _mm512_load_ps(partials[r][c] + 192), _mm512_load_ps(partials[r][c] + 208),
                        _mm512_load_ps(partials[r][c] + 224), _mm512_load_ps(partials[r][c] + 240));
                }
        }

        template <TensorType WeightType, bool HalfRNE = false, bool HalfStorage = false>
        inline void dot_gpu_aligned_expert_4x4_avx512(
            const std::conditional_t<HalfStorage, uint16_t, float> *activations,
            const void *weights,
            std::size_t first_weight_row,
            int k,
            float reduced[4][4]) noexcept
        {
            constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
            if (k == kLanes)
            {
                bf16_avx512::dot4x4Exact256K256HoldWAVX512<WeightType, HalfRNE, HalfStorage>(
                    activations, weights, first_weight_row, reduced);
                return;
            }
            dot_gpu_aligned_expert_4x4_avx512_general<WeightType, HalfRNE, HalfStorage>(
                activations, weights, first_weight_row, k, reduced);
        }

        /**
         * @brief Compute 4 consecutive output columns for M=1 under the exact 256-lane
         *        GPU-aligned FP32 binary tree on AVX-512.
         */
        template <TensorType WeightType, bool HalfRNE = false, bool HalfStorage = false>
        inline void dot_gpu_aligned_expert_1x4_avx512(
            const std::conditional_t<HalfStorage, uint16_t, float> *activations,
            const void *weights,
            std::size_t first_weight_row,
            int k,
            float reduced[4]) noexcept
        {
            bf16_avx512::dot_gpu_aligned_expert_1x4_avx512_inreg<WeightType, HalfRNE, HalfStorage>(
                activations, weights, first_weight_row, k, reduced);
        }
#endif

#if defined(__AVX2__)
        /**
         * @brief Load eight contiguous GPU-aligned expert weights as exact FP32 lanes.
         *
         * AVX2 has no masked 16-bit load, so the uncommon partial-K tail is
         * copied into a zeroed stack word before conversion. Production Qwen
         * expert dimensions are multiples of 256 and remain on the direct-load
         * branch. The conversion instructions preserve the same finite FP32
         * words as the scalar and device loaders.
         *
         * @tparam WeightType Native floating tensor storage type.
         * @tparam HalfRNE Round FP32 A to half in registers, preserving the fixed FP32 tree.
         * @tparam HalfStorage A already has physical half storage; widen exact words.
         * @param weights Contiguous row-major weight storage.
         * @param index First element index.
         * @param valid Number of active lanes in `[1,8]`.
         * @return Eight FP32 weight lanes with inactive lanes set to zero.
         */
        template <TensorType WeightType>
        inline __m256 load_gpu_aligned_expert_weight_avx2(
            const void *weights,
            std::size_t index,
            int valid) noexcept
        {
            static_assert(
                WeightType == TensorType::FP32 ||
                    WeightType == TensorType::FP16 ||
                    WeightType == TensorType::BF16,
                "GPU-aligned expert weights must use a floating storage type");
            if constexpr (WeightType == TensorType::FP32)
            {
                if (valid == 8)
                {
                    return _mm256_loadu_ps(
                        static_cast<const float *>(weights) + index);
                }
                alignas(32) float tail[8] = {};
                std::memcpy(
                    tail,
                    static_cast<const float *>(weights) + index,
                    static_cast<std::size_t>(valid) * sizeof(float));
                return _mm256_load_ps(tail);
            }
            else
            {
                __m128i packed{};
                if (valid == 8)
                {
                    packed = _mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(
                            static_cast<const std::uint16_t *>(weights) +
                            index));
                }
                else
                {
                    alignas(16) std::uint16_t tail[8] = {};
                    std::memcpy(
                        tail,
                        static_cast<const std::uint16_t *>(weights) + index,
                        static_cast<std::size_t>(valid) *
                            sizeof(std::uint16_t));
                    packed = _mm_load_si128(
                        reinterpret_cast<const __m128i *>(tail));
                }
                if constexpr (WeightType == TensorType::FP16)
                    return _mm256_cvtph_ps(packed);
                else
                    return _mm256_castsi256_ps(
                        _mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(packed), 16));
            }
        }

        /**
         * @brief Load eight FP32 activations without crossing a K-row tail.
         * @param activations Address of the first active activation.
         * @param valid Number of active lanes in `[1,8]`.
         * @return Eight activation lanes with inactive lanes set to zero.
         */
        inline __m256 load_gpu_aligned_expert_activation_avx2(
            const float *activations,
            int valid) noexcept
        {
            if (valid == 8)
                return _mm256_loadu_ps(activations);
            alignas(32) float tail[8] = {};
            std::memcpy(
                tail,
                activations,
                static_cast<std::size_t>(valid) * sizeof(float));
            return _mm256_load_ps(tail);
        }

        /**
         * @brief Reduce the 256 logical GPU lanes using AVX2 tree nodes.
         * @param partials Exactly 256 lane accumulators.
         * @return Root word of the fixed reduction tree.
         */
        inline float reduce_gpu_aligned_expert_partials_avx2(
            float *partials) noexcept
        {
            constexpr int kLanes =
                floating_expert_numerical_contract::kReductionLanes;
            for (int stride = kLanes / 2; stride >= 8; stride >>= 1)
            {
                for (int lane = 0; lane < stride; lane += 8)
                {
                    const __m256 lhs = _mm256_load_ps(partials + lane);
                    const __m256 rhs =
                        _mm256_load_ps(partials + lane + stride);
                    _mm256_store_ps(
                        partials + lane,
                        _mm256_add_ps(lhs, rhs));
                }
            }
            for (int stride = 4; stride > 0; stride >>= 1)
            {
                for (int lane = 0; lane < stride; ++lane)
                {
                    partials[lane] = device_fp32_contract::add(
                        partials[lane], partials[lane + stride]);
                }
            }
            return partials[0];
        }

        /**
         * @brief Compute one output column with a latency-covering AVX2
         *        schedule while retaining the exact 256-lane device tree.
         *
         * AVX2 has half the vector register file available to the AVX-512
         * implementation, so it keeps eight accumulator chains live.  The
         * compile-time row count divides that budget between independent rows;
         * this avoids spills while preserving each lane's K accumulation order.
         *
         * @tparam WeightType Native floating tensor storage type.
         * @tparam HalfRNE Round FP32 A to half in registers, preserving the fixed FP32 tree.
         * @tparam HalfStorage A already has physical half storage; widen exact words.
         * @tparam Rows Compile-time row count in `[1,4]`.
         * @tparam HalfRNE Round original FP32 A to binary16 RNE in SIMD registers.
         * @tparam HalfStorage Read already-physical-half A without another conversion.
         * @param activations First activation row for this tile.
         * @param weights Complete row-major transposed weight tensor.
         * @param weight_row Element offset of the selected output column.
         * @param k Reduction width and activation-row stride.
         * @param reduced Exact tree root for each row.
         */
        template <TensorType WeightType, int Rows, bool HalfRNE = false, bool HalfStorage = false>
        inline void dot_gpu_aligned_expert_rows_avx2(
            const std::conditional_t<HalfStorage, uint16_t, float> *activations,
            const void *weights,
            std::size_t weight_row,
            int k,
            float *reduced) noexcept
        {
            static_assert(Rows >= 1 && Rows <= 4);
            constexpr int kLanes =
                floating_expert_numerical_contract::kReductionLanes;
            constexpr int kVectorLanes = 8;
            alignas(32) float partials[Rows][kLanes] = {};

            // Single linear DRAM pass when k > kLanes and (k % kLanes) == 0:
            // visits base = 0, 256, 512, ... outer over L1d partials[Rows][256] (1-4 KiB),
            // eliminating 4x-16x strided weight re-reads while remaining 0-ULP bit-identical.
            if (k > kLanes && (k % kLanes) == 0)
            {
                const std::size_t elem_bytes = (WeightType == TensorType::FP32) ? 4u : 2u;
                for (int base = 0; base < k; base += kLanes)
                {
                    const bool first_base = (base == 0);
                    const char *const w_pf = (base + kLanes < k)
                        ? (static_cast<const char *>(weights) + (weight_row + static_cast<std::size_t>(base + kLanes)) * elem_bytes)
                        : nullptr;
                    for (int lane = 0; lane < kLanes; lane += 32)
                    {
                        if (w_pf)
                            _mm_prefetch(w_pf + static_cast<std::size_t>(lane) * elem_bytes, _MM_HINT_T0);
                        const std::size_t k_off = static_cast<std::size_t>(base + lane);
                        const __m256 w0 = load_gpu_aligned_expert_weight_avx2<WeightType>(weights, weight_row + k_off + 0, 8);
                        const __m256 w1 = load_gpu_aligned_expert_weight_avx2<WeightType>(weights, weight_row + k_off + 8, 8);
                        const __m256 w2 = load_gpu_aligned_expert_weight_avx2<WeightType>(weights, weight_row + k_off + 16, 8);
                        const __m256 w3 = load_gpu_aligned_expert_weight_avx2<WeightType>(weights, weight_row + k_off + 24, 8);
#pragma GCC unroll 4
                        for (int row = 0; row < Rows; ++row)
                        {
                            const auto *ap = activations + static_cast<std::size_t>(row) * static_cast<std::size_t>(k) + k_off;
                            auto load_a = [&](int off) noexcept -> __m256 {
                                if constexpr (HalfStorage)
                                    return load_gpu_aligned_expert_weight_avx2<TensorType::FP16>(ap, static_cast<std::size_t>(off), 8);
                                else
                                {
                                    __m256 v = _mm256_loadu_ps(ap + off);
                                    if constexpr (HalfRNE)
                                        v = _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                                    return v;
                                }
                            };
                            __m256 p0 = first_base ? _mm256_setzero_ps() : _mm256_load_ps(partials[row] + lane + 0);
                            __m256 p1 = first_base ? _mm256_setzero_ps() : _mm256_load_ps(partials[row] + lane + 8);
                            __m256 p2 = first_base ? _mm256_setzero_ps() : _mm256_load_ps(partials[row] + lane + 16);
                            __m256 p3 = first_base ? _mm256_setzero_ps() : _mm256_load_ps(partials[row] + lane + 24);
                            _mm256_store_ps(partials[row] + lane + 0, _mm256_fmadd_ps(load_a(0), w0, p0));
                            _mm256_store_ps(partials[row] + lane + 8, _mm256_fmadd_ps(load_a(8), w1, p1));
                            _mm256_store_ps(partials[row] + lane + 16, _mm256_fmadd_ps(load_a(16), w2, p2));
                            _mm256_store_ps(partials[row] + lane + 24, _mm256_fmadd_ps(load_a(24), w3, p3));
                        }
                    }
                }
                for (int row = 0; row < Rows; ++row)
                    reduced[row] = reduce_gpu_aligned_expert_partials_avx2(partials[row]);
                return;
            }

            constexpr int kLaneBlocksPerTile = 8 / Rows;

            for (int lane_tile = 0; lane_tile < kLanes;
                 lane_tile += kVectorLanes * kLaneBlocksPerTile)
            {
                __m256 accumulators[Rows][kLaneBlocksPerTile];
                // As above, unroll both fixed dimensions so the eight live
                // chains remain YMM registers rather than stack slots.
#pragma GCC unroll 4
                for (int row = 0; row < Rows; ++row)
                {
#pragma GCC unroll 8
                    for (int block = 0; block < kLaneBlocksPerTile; ++block)
                        accumulators[row][block] = _mm256_setzero_ps();
                }

                for (int base = 0; base < k; base += kLanes)
                {
#pragma GCC unroll 8
                    for (int block = 0; block < kLaneBlocksPerTile; ++block)
                    {
                        const int lane_block =
                            lane_tile + block * kVectorLanes;
                        if (lane_block >= kLanes)
                            continue;
                        const int first_k = base + lane_block;
                        if (first_k >= k)
                            continue;
                        const int valid = std::min(kVectorLanes, k - first_k);
                        const __m256 weight_values =
                            load_gpu_aligned_expert_weight_avx2<WeightType>(
                                weights,
                                weight_row +
                                    static_cast<std::size_t>(first_k),
                                valid);
#pragma GCC unroll 4
                        for (int row = 0; row < Rows; ++row)
                        {
                            const auto *activation_values =
                                activations +
                                static_cast<std::size_t>(row) * k +
                                static_cast<std::size_t>(first_k);
                            __m256 activation;
                            if constexpr (HalfStorage)
                                activation = load_gpu_aligned_expert_weight_avx2<TensorType::FP16>(activation_values, 0, valid);
                            else
                            {
                                activation = load_gpu_aligned_expert_activation_avx2(activation_values, valid);
                                if constexpr (HalfRNE)
                                    activation = _mm256_cvtph_ps(_mm256_cvtps_ph(activation, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                            }
                            accumulators[row][block] = _mm256_fmadd_ps(
                                activation, weight_values, accumulators[row][block]);
                        }
                    }
                }

#pragma GCC unroll 4
                for (int row = 0; row < Rows; ++row)
                {
#pragma GCC unroll 8
                    for (int block = 0; block < kLaneBlocksPerTile; ++block)
                    {
                        const int lane_block =
                            lane_tile + block * kVectorLanes;
                        if (lane_block < kLanes)
                        {
                            _mm256_store_ps(
                                partials[row] + lane_block,
                                accumulators[row][block]);
                        }
                    }
                }
            }

            for (int row = 0; row < Rows; ++row)
            {
                reduced[row] =
                    reduce_gpu_aligned_expert_partials_avx2(partials[row]);
            }
        }

        /**
         * @brief M=1 4-column AVX2 GPU-aligned expert GEMV (1 linear DRAM pass, 0-ULP exact).
         * Shares each activation load across 4 consecutive output columns while streaming
         * weights linearly through L1d partials[4][256] (4 KiB).
         */
        template <TensorType WeightType, bool HalfRNE = false, bool HalfStorage = false>
        inline void dot_gpu_aligned_expert_1x4_avx2(
            const std::conditional_t<HalfStorage, uint16_t, float> *activations,
            const void *weights,
            std::size_t first_weight_row,
            int k,
            float reduced[4]) noexcept
        {
            constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
            const std::size_t stride = static_cast<std::size_t>(k);
            const std::size_t elem_bytes = (WeightType == TensorType::FP32) ? 4u : 2u;
            const char *const wb = static_cast<const char *>(weights);
            const std::size_t w0_row = first_weight_row;
            const std::size_t w1_row = first_weight_row + stride;
            const std::size_t w2_row = first_weight_row + stride * 2u;
            const std::size_t w3_row = first_weight_row + stride * 3u;

            auto load_act8 = [&](std::size_t k_off) __attribute__((always_inline)) -> __m256 {
                if constexpr (HalfStorage)
                    return load_gpu_aligned_expert_weight_avx2<TensorType::FP16>(activations, k_off, 8);
                else
                {
                    __m256 a = _mm256_loadu_ps(activations + k_off);
                    if constexpr (HalfRNE)
                        a = _mm256_cvtph_ps(_mm256_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                    return a;
                }
            };

            // Zero-stack in-register exact 256-lane binary reduction tree when k == 256
            // (e.g. DSpark markov_w2 BF16 [129280, 256]): eliminates 4 KiB stack store/reload.
            // Each leaf uses explicit `fmadd(a, w, +0.0f)` with a zero-cost register barrier so
            // `-ffp-contract=fast` cannot fuse `p0 + p1` into `fma(a0, w0, a1*w1)` (1-ULP drift)
            // and `-0.0f` matches `dot_gpu_aligned_expert_rows_avx2` bit-for-bit.
            const __m256 z = _mm256_setzero_ps();
            if (k == kLanes)
            {
                auto reduce8 = [](__m256 v) __attribute__((always_inline)) -> float {
                    const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                    const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                    const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                    return _mm_cvtss_f32(s1);
                };
                auto exact_prod = [&](__m256 a, __m256 w) __attribute__((always_inline)) -> __m256 {
                    __m256 p = _mm256_fmadd_ps(a, w, z);
                    __asm__("" : "+x"(p));
                    return p;
                };
                __m256 a_cache[32];
                for (int g = 0; g < 32; ++g)
                    a_cache[g] = load_act8(static_cast<std::size_t>(g) * 8u);
                const std::size_t rows4[4] = {w0_row, w1_row, w2_row, w3_row};
                for (int c = 0; c < 4; ++c)
                {
                    const std::size_t wr = rows4[c];
                    auto p64 = [&](int g) __attribute__((always_inline)) -> __m256 {
                        const __m256 p0 = exact_prod(a_cache[g],
                            load_gpu_aligned_expert_weight_avx2<WeightType>(weights, wr + static_cast<std::size_t>(g) * 8u, 8));
                        const __m256 p1 = exact_prod(a_cache[g + 16],
                            load_gpu_aligned_expert_weight_avx2<WeightType>(weights, wr + static_cast<std::size_t>(g + 16) * 8u, 8));
                        const __m256 p2 = exact_prod(a_cache[g + 8],
                            load_gpu_aligned_expert_weight_avx2<WeightType>(weights, wr + static_cast<std::size_t>(g + 8) * 8u, 8));
                        const __m256 p3 = exact_prod(a_cache[g + 24],
                            load_gpu_aligned_expert_weight_avx2<WeightType>(weights, wr + static_cast<std::size_t>(g + 24) * 8u, 8));
                        return _mm256_add_ps(_mm256_add_ps(p0, p1), _mm256_add_ps(p2, p3));
                    };
                    const __m256 q0 = _mm256_add_ps(p64(0), p64(4));
                    const __m256 q2 = _mm256_add_ps(p64(2), p64(6));
                    const __m256 u0 = _mm256_add_ps(q0, q2);
                    const __m256 q1 = _mm256_add_ps(p64(1), p64(5));
                    const __m256 q3 = _mm256_add_ps(p64(3), p64(7));
                    const __m256 u1 = _mm256_add_ps(q1, q3);
                    reduced[c] = reduce8(_mm256_add_ps(u0, u1));
                }
                return;
            }

            alignas(32) float partials[4][kLanes];

            auto emit_pf = [&](int target_base, int lane) __attribute__((always_inline)) {
                const std::size_t pfo = static_cast<std::size_t>(target_base + lane);
                _mm_prefetch(wb + (w0_row + pfo) * elem_bytes, _MM_HINT_T0);
                _mm_prefetch(wb + (w1_row + pfo) * elem_bytes, _MM_HINT_T0);
                _mm_prefetch(wb + (w2_row + pfo) * elem_bytes, _MM_HINT_T0);
                _mm_prefetch(wb + (w3_row + pfo) * elem_bytes, _MM_HINT_T0);
            };

            auto load_act_pair = [&](std::size_t k_off, __m256 &a0, __m256 &a1) __attribute__((always_inline)) {
                a0 = load_act8(k_off + 0);
                a1 = load_act8(k_off + 8);
            };

            constexpr int kPfMask = (WeightType == TensorType::FP32) ? 15 : 31;

            // base == 0: branch-free initial product store (fmadd(..., +0.0f) preserves +0.0f contract)
            for (int lane = 0; lane < kLanes; lane += 16)
            {
                if (kLanes < k && (lane & kPfMask) == 0)
                    emit_pf(kLanes, lane);
                const std::size_t k_off = static_cast<std::size_t>(lane);
                __m256 a0, a1;
                load_act_pair(k_off, a0, a1);
                auto init_col = [&](int c, std::size_t wr) noexcept {
                    _mm256_store_ps(partials[c] + lane + 0,
                        _mm256_fmadd_ps(a0, load_gpu_aligned_expert_weight_avx2<WeightType>(weights, wr + k_off + 0, 8), z));
                    _mm256_store_ps(partials[c] + lane + 8,
                        _mm256_fmadd_ps(a1, load_gpu_aligned_expert_weight_avx2<WeightType>(weights, wr + k_off + 8, 8), z));
                };
                init_col(0, w0_row);
                init_col(1, w1_row);
                init_col(2, w2_row);
                init_col(3, w3_row);
            }

            // base >= kLanes: branch-free FMA streaming
            for (int base = kLanes; base < k; base += kLanes)
            {
                const int next_base = base + kLanes;
                const bool has_next = (next_base < k);
                for (int lane = 0; lane < kLanes; lane += 16)
                {
                    if (has_next && (lane & kPfMask) == 0)
                        emit_pf(next_base, lane);
                    const std::size_t k_off = static_cast<std::size_t>(base + lane);
                    __m256 a0, a1;
                    load_act_pair(k_off, a0, a1);
                    auto step_col = [&](int c, std::size_t wr) noexcept {
                        const __m256 w0 = load_gpu_aligned_expert_weight_avx2<WeightType>(weights, wr + k_off + 0, 8);
                        const __m256 w1 = load_gpu_aligned_expert_weight_avx2<WeightType>(weights, wr + k_off + 8, 8);
                        _mm256_store_ps(partials[c] + lane + 0, _mm256_fmadd_ps(a0, w0, _mm256_load_ps(partials[c] + lane + 0)));
                        _mm256_store_ps(partials[c] + lane + 8, _mm256_fmadd_ps(a1, w1, _mm256_load_ps(partials[c] + lane + 8)));
                    };
                    step_col(0, w0_row);
                    step_col(1, w1_row);
                    step_col(2, w2_row);
                    step_col(3, w3_row);
                }
            }
            for (int c = 0; c < 4; ++c)
                reduced[c] = reduce_gpu_aligned_expert_partials_avx2(partials[c]);
        }

        /**
         * @brief Zero-spill Rx2 (Rows in [1,4] x 2 columns) AVX2 GPU-aligned expert kernel.
         * Keeps all 2*Rows accumulators in YMM registers (<= 12 live YMMs -> 0 spills) with
         * lane_block outer and base inner for compute-bound prefill/verifier reuse.
         */
        template <TensorType WeightType, int Rows, bool HalfRNE = false, bool HalfStorage = false>
        inline void dot_gpu_aligned_expert_rx2_avx2(
            const std::conditional_t<HalfStorage, uint16_t, float> *activations,
            const void *weights,
            std::size_t first_weight_row,
            int k,
            float reduced[Rows][2]) noexcept
        {
            static_assert(Rows >= 1 && Rows <= 4);
            constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
            const std::size_t stride = static_cast<std::size_t>(k);
            const std::size_t w0_row = first_weight_row;
            const std::size_t w1_row = first_weight_row + stride;
            alignas(32) float partials[Rows][2][kLanes];

            for (int lane = 0; lane < kLanes; lane += 8)
            {
                __m256 acc0[Rows], acc1[Rows];
#pragma GCC unroll 4
                for (int r = 0; r < Rows; ++r)
                {
                    acc0[r] = _mm256_setzero_ps();
                    acc1[r] = _mm256_setzero_ps();
                }
                for (int base = 0; base < k; base += kLanes)
                {
                    const std::size_t k_off = static_cast<std::size_t>(base + lane);
                    const __m256 w0 = load_gpu_aligned_expert_weight_avx2<WeightType>(weights, w0_row + k_off, 8);
                    const __m256 w1 = load_gpu_aligned_expert_weight_avx2<WeightType>(weights, w1_row + k_off, 8);
#pragma GCC unroll 4
                    for (int r = 0; r < Rows; ++r)
                    {
                        const auto *ap = activations + static_cast<std::size_t>(r) * stride + k_off;
                        __m256 av;
                        if constexpr (HalfStorage)
                            av = load_gpu_aligned_expert_weight_avx2<TensorType::FP16>(ap, 0, 8);
                        else
                        {
                            av = _mm256_loadu_ps(ap);
                            if constexpr (HalfRNE)
                                av = _mm256_cvtph_ps(_mm256_cvtps_ph(av, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                        }
                        acc0[r] = _mm256_fmadd_ps(av, w0, acc0[r]);
                        acc1[r] = _mm256_fmadd_ps(av, w1, acc1[r]);
                    }
                }
#pragma GCC unroll 4
                for (int r = 0; r < Rows; ++r)
                {
                    _mm256_store_ps(partials[r][0] + lane, acc0[r]);
                    _mm256_store_ps(partials[r][1] + lane, acc1[r]);
                }
            }
#pragma GCC unroll 4
            for (int r = 0; r < Rows; ++r)
            {
                reduced[r][0] = reduce_gpu_aligned_expert_partials_avx2(partials[r][0]);
                reduced[r][1] = reduce_gpu_aligned_expert_partials_avx2(partials[r][1]);
            }
        }
        /** @brief Reduce 128 already stride-128-folded GPU lanes using exact AVX2 tree order. */
        inline float reduce_gpu_aligned_expert_partials128_avx2(float *partials) noexcept
        {
            for (int stride = 64; stride >= 8; stride >>= 1)
            {
                for (int lane = 0; lane < stride; lane += 8)
                {
                    const __m256 lhs = _mm256_load_ps(partials + lane);
                    const __m256 rhs = _mm256_load_ps(partials + lane + stride);
                    _mm256_store_ps(partials + lane, _mm256_add_ps(lhs, rhs));
                }
            }
            for (int stride = 4; stride > 0; stride >>= 1)
            {
                for (int lane = 0; lane < stride; ++lane)
                    partials[lane] = device_fp32_contract::add(partials[lane], partials[lane + stride]);
            }
            return partials[0];
        }

        /**
         * @brief Zero-spill Rx4 (R in [1,3] x 4 cols) AVX2 GPU-aligned expert kernel over
         *        lane-packed FP32 A and W tiles.
         *
         * Eliminates redundant HalfRNE / FP16->FP32 conversions and 4 KiB L1d set aliasing,
         * folds the stride-128 reduction pass online into a 6 KiB L1d buffer, and executes
         * the exact 256-lane ascending FMA chain + binary reduction tree (0-ULP exact).
         */
        template <int Rows, int FixedBase = 0>
        __attribute__((noinline)) void dot_gpu_aligned_expert_rx4_packed_avx2(
            const float *__restrict a_tile_packed,
            const float *__restrict w_quad_packed,
            int n_base_arg,
            float reduced[Rows][4]) noexcept
        {
            static_assert(Rows >= 1 && Rows <= 3);
            constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
            constexpr int kHalfLanes = kLanes / 2;
            constexpr int kLaneGroups = kLanes / 8;
            constexpr int kHalfGroups = kLaneGroups / 2;
            const int n_base = (FixedBase > 0) ? FixedBase : n_base_arg;
            alignas(32) float partials[Rows][4][kHalfLanes];

            const float *ap = a_tile_packed;
            const float *wp = w_quad_packed;
            for (int lg = 0; lg < kLaneGroups; ++lg)
            {
                __m256 acc0[Rows], acc1[Rows], acc2[Rows], acc3[Rows];
#pragma GCC unroll 3
                for (int r = 0; r < Rows; ++r)
                {
                    acc0[r] = _mm256_setzero_ps();
                    acc1[r] = _mm256_setzero_ps();
                    acc2[r] = _mm256_setzero_ps();
                    acc3[r] = _mm256_setzero_ps();
                }
                auto step_b = [&](int b) noexcept {
                    const float *const ab = ap + b * (Rows * 8);
                    const float *const wb = wp + b * (4 * 8);
                    __m256 av[Rows];
#pragma GCC unroll 3
                    for (int r = 0; r < Rows; ++r)
                        av[r] = _mm256_load_ps(ab + r * 8);
                    __m256 w = _mm256_load_ps(wb + 0);
#pragma GCC unroll 3
                    for (int r = 0; r < Rows; ++r) acc0[r] = _mm256_fmadd_ps(av[r], w, acc0[r]);
                    w = _mm256_load_ps(wb + 8);
#pragma GCC unroll 3
                    for (int r = 0; r < Rows; ++r) acc1[r] = _mm256_fmadd_ps(av[r], w, acc1[r]);
                    w = _mm256_load_ps(wb + 16);
#pragma GCC unroll 3
                    for (int r = 0; r < Rows; ++r) acc2[r] = _mm256_fmadd_ps(av[r], w, acc2[r]);
                    w = _mm256_load_ps(wb + 24);
#pragma GCC unroll 3
                    for (int r = 0; r < Rows; ++r) acc3[r] = _mm256_fmadd_ps(av[r], w, acc3[r]);
                };
                if constexpr (FixedBase == 8)
                {
#pragma GCC unroll 8
                    for (int b = 0; b < 8; ++b)
                        step_b(b);
                }
                else
                {
                    for (int b = 0; b < n_base; ++b)
                        step_b(b);
                }
                ap += n_base * (Rows * 8);
                wp += n_base * (4 * 8);
                if (lg < kHalfGroups)
                {
                    const int lane = lg * 8;
#pragma GCC unroll 3
                    for (int r = 0; r < Rows; ++r)
                    {
                        _mm256_store_ps(partials[r][0] + lane, acc0[r]);
                        _mm256_store_ps(partials[r][1] + lane, acc1[r]);
                        _mm256_store_ps(partials[r][2] + lane, acc2[r]);
                        _mm256_store_ps(partials[r][3] + lane, acc3[r]);
                    }
                }
                else
                {
                    const int lane = (lg - kHalfGroups) * 8;
#pragma GCC unroll 3
                    for (int r = 0; r < Rows; ++r)
                    {
                        _mm256_store_ps(partials[r][0] + lane, _mm256_add_ps(_mm256_load_ps(partials[r][0] + lane), acc0[r]));
                        _mm256_store_ps(partials[r][1] + lane, _mm256_add_ps(_mm256_load_ps(partials[r][1] + lane), acc1[r]));
                        _mm256_store_ps(partials[r][2] + lane, _mm256_add_ps(_mm256_load_ps(partials[r][2] + lane), acc2[r]));
                        _mm256_store_ps(partials[r][3] + lane, _mm256_add_ps(_mm256_load_ps(partials[r][3] + lane), acc3[r]));
                    }
                }
            }
#pragma GCC unroll 3
            for (int r = 0; r < Rows; ++r)
            {
                reduced[r][0] = reduce_gpu_aligned_expert_partials128_avx2(partials[r][0]);
                reduced[r][1] = reduce_gpu_aligned_expert_partials128_avx2(partials[r][1]);
                reduced[r][2] = reduce_gpu_aligned_expert_partials128_avx2(partials[r][2]);
                reduced[r][3] = reduce_gpu_aligned_expert_partials128_avx2(partials[r][3]);
            }
        }
#endif

        /**
         * @brief Execute the fixed GPU-aligned expert FP32 dot-product program.
         *
         * GPU ExpertOverlay kernels reduce 256 strided K lanes through a fixed
         * binary tree. CPU-resident GPU-aligned experts emulate that exact program;
         * otherwise promotion changes the logical model and recursive MTP
         * amplifies the placement-dependent perturbation. AVX-512 computes 16
         * independent logical lanes at once. It never vector-reduces K, so its
         * result remains byte-identical to the scalar oracle and both GPU
         * backends. AVX2 computes eight independent lanes per instruction;
         * runtime dispatch uses the process-wide typed ISA authority.
         *
         * @tparam WeightType Native floating tensor storage type.
         * @tparam HalfRNE Round FP32 A to half in registers, preserving the fixed FP32 tree.
         * @tparam HalfStorage A already has physical half storage; widen exact words.
         * @param A Row-major FP32 activations `[M,K]`.
         * @param B Row-major transposed weights `[N,K]`.
         * @param C Row-major FP32 output `[M,N]`.
         * @param M Runtime row count.
         * @param N Output width.
         * @param K Reduction width.
         * @param alpha Output scale.
         * @param beta Existing-output scale.
         * @param bias Optional FP32 output-column bias.
         * @return True after every output word is published.
         */
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_FML)
        /**
        * @brief FMLAL core of the GPU-aligned expert schedule (ARM NEON).
        *
        * @tparam WeightType Native floating tensor storage type; the FMLAL
        *        leaf serves FP16 weights (FP32/BF16 weights keep the scalar
        *        schedule).
        * @tparam Rows Compile-time row-tile capacity (1..4), matching the x86
        *        schedule.
        * @tparam HalfRNE Round original FP32 A to binary16 RNE in registers.
        * @tparam HalfStorage A already has physical half storage; no A
        *        conversion is needed.
        *
        * An FP16xFP16 product fits binary32 exactly, so one FMLAL is the same
        * single-rounded binary32 fused multiply-add the scalar schedule
        * performs through device_fp32_contract::fusedMultiplyAdd on exactly
        * widened operands: lane l accumulates k = l, l+256, ... in k-ascending
        * order and the 256 partials reduce through the fixed tree unchanged.
        * Weights stream as halves without a widening pass.
        *
        * Rounding controls, stated explicitly: FPCR.FZ16 does not participate
        * — the FP16 operands are consumed exactly (binary16 subnormals widen
        * to normal binary32 values, so no half-precision flush can change a
        * product), and the accumulation is binary32 arithmetic governed by
        * FPCR.FZ, the same control the scalar std::fma contract runs under.
        * Default process state (FZ off, RNE) gives identical bytes on both
        * paths.
        *
        * @param activations Admitted A operand (FP32 or physical half rows).
        * @param weights Weight row base (column-major K-contiguous rows).
        * @param weight_row First K element of this output column's weight row.
        * @param k Reduction width.
        * @param reduced Destination for one reduced word per row.
        */
        template <TensorType WeightType, int Rows, bool HalfRNE, bool HalfStorage>
        inline void dot_gpu_aligned_expert_rows_neon(
            const std::conditional_t<HalfStorage, uint16_t, float> *activations,
            const void *weights,
            std::size_t weight_row,
            int k,
            float *reduced) noexcept
        {
            static_assert(Rows >= 1 && Rows <= 4);
            static_assert(WeightType == TensorType::FP16,
                "the FMLAL leaf serves FP16 weights; other storages keep the scalar schedule");
            // Conversion-contract admission (F3): the full blocks convert A
            // with FCVTN/FCVTN2, whose rounding follows FPCR.RMode and whose
            // subnormal handling follows FPCR.FZ/FZ16. The scalar tail and the
            // scalar schedule use explicit bitwise RNE. Both are the same
            // contract only under the process profile this leaf admits, so a
            // worker running with any other profile fails fatally here rather
            // than silently changing bytes. No global FPCR writes anywhere.
            const std::uint64_t fpcr = llaminar2::cpu::ARMFloatingPointProfile::current();
            if (!fmlalFpcrProfileAdmitted(fpcr))
            {
                LOG_ERROR("FloatingPointGemmKernel - FMLAL leaf requires the "
                          "process FP profile RNE with FZ/FZ16/AHP/DN off; observed "
                          "FPCR=0x" << std::hex << fpcr << std::dec);
                std::abort();
            }
            constexpr int kLanes =
                floating_expert_numerical_contract::kReductionLanes;
            constexpr int kVectorLanes = 16;
            constexpr int kLaneBlocksPerTile = kLanes / kVectorLanes;
            alignas(16) float partials[Rows][kLanes] = {};
            const auto *weight_halves =
                static_cast<const std::uint16_t *>(weights);

            for (int lane_tile = 0; lane_tile < kLanes;
                 lane_tile += kVectorLanes)
            {
                float32x4_t accumulators[Rows][4];
#pragma GCC unroll 4
                for (int row = 0; row < Rows; ++row)
                {
#pragma GCC unroll 4
                    for (int block = 0; block < 4; ++block)
                        accumulators[row][block] = vdupq_n_f32(0.0f);
                }

                for (int base = 0; base < k; base += kLanes)
                {
                    const int first_k = base + lane_tile;
                    if (first_k >= k)
                        continue;
                    const int valid = std::min(kVectorLanes, k - first_k);
                    if (valid == kVectorLanes)
                    {
#pragma GCC unroll 4
                        for (int row = 0; row < Rows; ++row)
                        {
                            const auto *activation_values =
                                activations +
                                static_cast<std::size_t>(row) * k +
                                static_cast<std::size_t>(first_k);
                            float16x8_t activation_low, activation_high;
                            if constexpr (HalfStorage)
                            {
                                activation_low = vreinterpretq_f16_u16(
                                    vld1q_u16(activation_values));
                                activation_high = vreinterpretq_f16_u16(
                                    vld1q_u16(activation_values + 8));
                            }
                            else
                            {
                                // FP32 A converts to binary16 RNE exactly as
                                // the scalar schedule's
                                // roundFloatingOperandHalfRNE does (AArch64
                                // FCVT rounds to nearest-even under the
                                // process FP environment).
                                const float32x4_t row0 = vld1q_f32(activation_values);
                                const float32x4_t row1 = vld1q_f32(activation_values + 4);
                                const float32x4_t row2 = vld1q_f32(activation_values + 8);
                                const float32x4_t row3 = vld1q_f32(activation_values + 12);
                                activation_low = vcvt_high_f16_f32(
                                    vcvt_f16_f32(row0), row1);
                                activation_high = vcvt_high_f16_f32(
                                    vcvt_f16_f32(row2), row3);
                            }
                            const float16x8_t weight_low = vreinterpretq_f16_u16(
                                vld1q_u16(weight_halves + weight_row +
                                          static_cast<std::size_t>(first_k)));
                            const float16x8_t weight_high = vreinterpretq_f16_u16(
                                vld1q_u16(weight_halves + weight_row +
                                          static_cast<std::size_t>(first_k) + 8));
                            // Lane i of accumulator block b carries tree lane
                            // lane_tile + 4*b + i, whose chain is k = base +
                            // lane_tile + 4*b + i and its successors at +256.
                            accumulators[row][0] = vfmlalq_low_f16(
                                accumulators[row][0], activation_low, weight_low);
                            accumulators[row][1] = vfmlalq_high_f16(
                                accumulators[row][1], activation_low, weight_low);
                            accumulators[row][2] = vfmlalq_low_f16(
                                accumulators[row][2], activation_high, weight_high);
                            accumulators[row][3] = vfmlalq_high_f16(
                                accumulators[row][3], activation_high, weight_high);
                        }
                    }
                    else
                    {
                        // The K tail: the same single-rounded binary32 FMA per
                        // element the scalar schedule performs, folded back
                        // into the same accumulator lanes through one bounded
                        // scratch vector (no runtime lane-index intrinsics).
#pragma GCC unroll 4
                        for (int row = 0; row < Rows; ++row)
                        {
                            const auto *activation_values =
                                activations +
                                static_cast<std::size_t>(row) * k +
                                static_cast<std::size_t>(first_k);
#pragma GCC unroll 4
                            for (int block = 0; block < 4; ++block)
                            {
                                alignas(16) float lanes[4];
                                vst1q_f32(lanes, accumulators[row][block]);
#pragma GCC unroll 4
                                for (int j = 0; j < 4; ++j)
                                {
                                    const int i = block * 4 + j;
                                    if (i >= valid) continue;
                                    lanes[j] = device_fp32_contract::fusedMultiplyAdd(
                                        HalfStorage
                                            ? fp16_to_fp32(activation_values[i])
                                            : (HalfRNE
                                                    ? roundFloatingOperandHalfRNE(activation_values[i])
                                                    : activation_values[i]),
                                        fp16_to_fp32(
                                            weight_halves[weight_row +
                                                          static_cast<std::size_t>(first_k) + i]),
                                        lanes[j]);
                                }
                                accumulators[row][block] = vld1q_f32(lanes);
                            }
                        }
                    }
                }

#pragma GCC unroll 4
                for (int row = 0; row < Rows; ++row)
                {
#pragma GCC unroll 4
                    for (int block = 0; block < 4; ++block)
                        vst1q_f32(partials[row] + lane_tile + block * 4,
                                  accumulators[row][block]);
                }
            }

#pragma GCC unroll 4
            for (int row = 0; row < Rows; ++row)
            {
                for (int stride = kLanes / 2; stride >= 16; stride >>= 1)
                {
                    for (int lane = 0; lane < stride; lane += 4)
                    {
                        const float32x4_t lhs = vld1q_f32(partials[row] + lane);
                        const float32x4_t rhs =
                            vld1q_f32(partials[row] + lane + stride);
                        vst1q_f32(partials[row] + lane,
                                  vaddq_f32(lhs, rhs));
                    }
                }
                for (int stride = 8; stride > 0; stride >>= 1)
                {
                    for (int lane = 0; lane < stride; ++lane)
                    {
                        partials[row][lane] = device_fp32_contract::add(
                            partials[row][lane], partials[row][lane + stride]);
                    }
                }
                reduced[row] = partials[row][0];
            }
        }
#endif

        template <TensorType WeightType, ISALevel ISA, bool HalfRNE = false, bool HalfStorage = false, bool SkinnyEpilogue = false>
        inline bool run_gpu_aligned_expert_fp32_matmul_isa(
            const std::conditional_t<HalfStorage, uint16_t, float> *A,
            const void *B,
            float *C,
            int M,
            int N,
            int K,
            float alpha = 1.0f,
            float beta = 0.0f,
            const float *bias = nullptr,
            const FloatingProjectionRows *explicit_selection = nullptr)
        {
            static_assert(
                WeightType == TensorType::FP32 ||
                    WeightType == TensorType::FP16 ||
                    WeightType == TensorType::BF16,
                "GPU-aligned expert weights must use a floating storage type");
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_FML)
            static_assert(
                ISA == ISALevel::Scalar || ISA == ISALevel::AVX2 ||
                    ISA == ISALevel::AVX512 || ISA == ISALevel::NEON ||
                    ISA == ISALevel::NEONDotProd,
                "GPU-aligned expert matmul needs a concrete ISA implementation");
#else
            static_assert(
                ISA == ISALevel::Scalar || ISA == ISALevel::AVX2 ||
                    ISA == ISALevel::AVX512,
                "GPU-aligned expert matmul needs a concrete ISA implementation");
#endif
            if (!A || !B || !C || M < 0 || N < 0 || K <= 0)
            {
                LOG_ERROR("[FloatingPointGemmKernel] Invalid GPU-aligned expert matmul geometry"
                          << " A=" << static_cast<const void *>(A)
                          << " B=" << B
                          << " C=" << static_cast<void *>(C)
                          << " M=" << M << " N=" << N << " K=" << K);
                return false;
            }

            const auto scoped_selection = cpuFloatingProjectionRows(M);
            const FloatingProjectionRows *selection = explicit_selection
                                                          ? explicit_selection
                                                          : (scoped_selection ? &*scoped_selection : nullptr);
            if (selection)
            {
                if (selection->physicalRows() != M)
                    throw std::invalid_argument("Floating projection selection exceeds matrix rows");
                selection->validateHostPublications();
                // Dense all-active verifier/draft selections (e.g. DSpark M=1..6) can take the
                // fast multi-column SIMD paths directly without masked-row overhead.
                bool all_active = true;
                for (int r = 0; r < M; ++r)
                {
                    if (!selection->hostRowIsActive(r))
                    {
                        all_active = false;
                        break;
                    }
                }
                if (all_active)
                    selection = nullptr;
            }
            constexpr int kRowTile = 4;
            constexpr int kLanes =
                floating_expert_numerical_contract::kReductionLanes;
            static_assert(kLanes == 256,
                          "CPU SIMD schedules implement the 256-lane device tree");
            const int row_tiles = selection ? selection->hostTiles(kRowTile) : (M + kRowTile - 1) / kRowTile;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_FML)
            if constexpr ((ISA == ISALevel::NEON || ISA == ISALevel::NEONDotProd) &&
                          WeightType == TensorType::FP16 && (HalfRNE || HalfStorage))
            {
                // Route-probe evidence, counted once per dispatch on the
                // calling thread and only for ADMITTED LIVE FMLAL execution:
                // evidence-only by default (the probe is off unless a
                // contract enables it), K carries at least one full 16-lane
                // block, N is positive, and — only after the cheap gate —
                // at least one row span is non-empty. Clean timing carries a
                // load, not a write.
                if (K >= 16 && N > 0 && M > 0 &&
                    fmlalLeafProbeEnabled().load(std::memory_order_relaxed))
                {
                    bool live = false;
                    for (int row_tile = 0; row_tile < row_tiles && !live; ++row_tile)
                    {
                        const auto span = selection
                            ? selection->hostTileSpan(row_tile, kRowTile)
                            : ProjectionRowSpan{row_tile * kRowTile,
                                                std::min(M, (row_tile + 1) * kRowTile)};
                        live = span.size() > 0;
                    }
                    if (live)
                        fmlalLeafCounter().fetch_add(1, std::memory_order_relaxed);
                }
            }
#endif
            auto run_tile_col = [&](int row_tile, int column)
            {
                        const auto span=selection ? selection->hostTileSpan(row_tile,kRowTile) :
                            ProjectionRowSpan{row_tile*kRowTile,std::min(M,(row_tile+1)*kRowTile)};
                        const int first_row=span.first;
                        const int tile_rows=span.size();
                        if(tile_rows==0)return;
                        std::array<float, kRowTile> reduced{};
#if defined(__AVX512F__) && defined(__AVX512BW__)
                        if constexpr (ISA == ISALevel::AVX512)
                        {
                            const std::size_t weight_row =
                                static_cast<std::size_t>(column) * K;
                            const auto *tile_activations =
                                A + static_cast<std::size_t>(first_row) * K;
                            // Specializing the small runtime row tail lets the
                            // scheduler keep several independent logical-lane
                            // chains live without changing their arithmetic.
                            switch (tile_rows)
                            {
                                case 1:
                                    dot_gpu_aligned_expert_rows_avx512<
                                        WeightType,
                                        1, HalfRNE, HalfStorage>(tile_activations,
                                           B,
                                           weight_row,
                                           K,
                                           reduced.data());
                                    break;
                                case 2:
                                    dot_gpu_aligned_expert_rows_avx512<
                                        WeightType,
                                        2, HalfRNE, HalfStorage>(tile_activations,
                                           B,
                                           weight_row,
                                           K,
                                           reduced.data());
                                    break;
                                case 3:
                                    dot_gpu_aligned_expert_rows_avx512<
                                        WeightType,
                                        3, HalfRNE, HalfStorage>(tile_activations,
                                           B,
                                           weight_row,
                                           K,
                                           reduced.data());
                                    break;
                                case 4:
                                    dot_gpu_aligned_expert_rows_avx512<
                                        WeightType,
                                        4, HalfRNE, HalfStorage>(tile_activations,
                                           B,
                                           weight_row,
                                           K,
                                           reduced.data());
                                    break;
                            }
                        }
                        else
#endif
#if defined(__AVX2__)
                        if constexpr (ISA == ISALevel::AVX2)
                        {
                            const std::size_t weight_row =
                                static_cast<std::size_t>(column) * K;
                            const auto *tile_activations =
                                A + static_cast<std::size_t>(first_row) * K;
                            switch (tile_rows)
                            {
                                case 1:
                                    dot_gpu_aligned_expert_rows_avx2<
                                        WeightType,
                                        1, HalfRNE, HalfStorage>(tile_activations,
                                           B,
                                           weight_row,
                                           K,
                                           reduced.data());
                                    break;
                                case 2:
                                    dot_gpu_aligned_expert_rows_avx2<
                                        WeightType,
                                        2, HalfRNE, HalfStorage>(tile_activations,
                                           B,
                                           weight_row,
                                           K,
                                           reduced.data());
                                    break;
                                case 3:
                                    dot_gpu_aligned_expert_rows_avx2<
                                        WeightType,
                                        3, HalfRNE, HalfStorage>(tile_activations,
                                           B,
                                           weight_row,
                                           K,
                                           reduced.data());
                                    break;
                                case 4:
                                    dot_gpu_aligned_expert_rows_avx2<
                                        WeightType,
                                        4, HalfRNE, HalfStorage>(tile_activations,
                                           B,
                                           weight_row,
                                           K,
                                           reduced.data());
                                    break;
                            }
                        }
                        else
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_FML)
                        // The FMLAL leaf's operand domain: FP16 weights with
                        // half-rounded or physical-half A. <FP16, false,
                        // false> keeps the mixed-policy scalar schedule (its
                        // full blocks must not narrow unconverted FP32 A).
                        if constexpr ((ISA == ISALevel::NEON ||
                                       ISA == ISALevel::NEONDotProd) &&
                                      WeightType == TensorType::FP16 &&
                                      (HalfRNE || HalfStorage))
                        {
                            const std::size_t weight_row =
                                static_cast<std::size_t>(column) * K;
                            const auto *tile_activations =
                                A + static_cast<std::size_t>(first_row) * K;
                            switch (tile_rows)
                            {
                                case 1:
                                    dot_gpu_aligned_expert_rows_neon<
                                        WeightType,
                                        1, HalfRNE, HalfStorage>(tile_activations,
                                           B,
                                           weight_row,
                                           K,
                                           reduced.data());
                                    break;
                                case 2:
                                    dot_gpu_aligned_expert_rows_neon<
                                        WeightType,
                                        2, HalfRNE, HalfStorage>(tile_activations,
                                           B,
                                           weight_row,
                                           K,
                                           reduced.data());
                                    break;
                                case 3:
                                    dot_gpu_aligned_expert_rows_neon<
                                        WeightType,
                                        3, HalfRNE, HalfStorage>(tile_activations,
                                           B,
                                           weight_row,
                                           K,
                                           reduced.data());
                                    break;
                                case 4:
                                    dot_gpu_aligned_expert_rows_neon<
                                        WeightType,
                                        4, HalfRNE, HalfStorage>(tile_activations,
                                           B,
                                           weight_row,
                                           K,
                                           reduced.data());
                                    break;
                            }
                        }
                        else
#endif
                        {
                            floating_expert_numerical_contract::dotRows<
                                kRowTile>(
                                tile_rows,
                                K,
                                [&](int tile_row, int k)
                                {
                                    const auto value = A[static_cast<std::size_t>(first_row + tile_row) * K + static_cast<std::size_t>(k)];
                                    if constexpr (HalfStorage) return fp16_to_fp32(value);
                                    else if constexpr (HalfRNE) return roundFloatingOperandHalfRNE(value);
                                    else return value;
                                },
                                [&](int k)
                                {
                                    return load_gpu_aligned_expert_weight_scalar<
                                        WeightType>(
                                        B,
                                        static_cast<std::size_t>(column) * K +
                                            static_cast<std::size_t>(k));
                                },
                                reduced);
                        }

                        const float bias_value = bias ? bias[column] : 0.0f;
                        for (int tile_row = 0; tile_row < tile_rows;
                             ++tile_row)
                        {
                            const std::size_t output_index =
                                static_cast<std::size_t>(
                                    first_row + tile_row) * N +
                                static_cast<std::size_t>(column);
                            if constexpr (HalfRNE || SkinnyEpilogue)
                            {
                                C[output_index] = completeSkinnyMatmulValue(
                                    reduced[static_cast<std::size_t>(tile_row)], alpha, beta,
                                    C + output_index, bias ? bias + column : nullptr);
                            }
                            else
                            {
                                float value = std::fma(alpha, reduced[static_cast<std::size_t>(tile_row)], bias_value);
                                if (beta != 0.0f) value = std::fma(beta, C[output_index], value);
                                C[output_index] = value;
                            }
                        }
            };

            // Fast M=1 AVX2 4-column GEMV and M>=4 AVX2 4x2 zero-spill prefill GEMM:
            // eliminates strided weight passes and saturates Zen 2 / Haswell+ FMA pipes
            // while keeping the exact 0-ULP 256-lane binary reduction tree.
#if defined(__AVX2__)
            if constexpr (ISA == ISALevel::AVX2)
            {
                if (M == 1 && !selection && N >= 16 && (K % kLanes) == 0)
                {
                    const int col_quads = N / 4;
                    constexpr std::size_t elem_bytes = (WeightType == TensorType::FP32) ? 4u : 2u;
                    const char *const b_bytes = static_cast<const char *>(B);
                    auto m1_quad_work = [&]()
                    {
#pragma omp for schedule(static)
                        for (int q = 0; q < col_quads; ++q)
                        {
                            const int col0 = q * 4;
                            if (K == kLanes && q + 2 < col_quads)
                            {
                                const std::size_t pf_base = static_cast<std::size_t>(col0 + 8) * static_cast<std::size_t>(K) * elem_bytes;
                                const std::size_t row_bytes = static_cast<std::size_t>(K) * elem_bytes;
                                for (int c = 0; c < 4; ++c)
                                {
                                    _mm_prefetch(b_bytes + pf_base + static_cast<std::size_t>(c) * row_bytes, _MM_HINT_T0);
                                    _mm_prefetch(b_bytes + pf_base + static_cast<std::size_t>(c) * row_bytes + 256u, _MM_HINT_T0);
                                }
                            }
                            float out4[4];
                            dot_gpu_aligned_expert_1x4_avx2<WeightType, HalfRNE, HalfStorage>(
                                A, B, static_cast<std::size_t>(col0) * static_cast<std::size_t>(K), K, out4);
                            for (int c = 0; c < 4; ++c)
                            {
                                const int col = col0 + c;
                                if constexpr (HalfRNE || SkinnyEpilogue)
                                    C[col] = completeSkinnyMatmulValue(out4[c], alpha, beta, C + col, bias ? bias + col : nullptr);
                                else
                                {
                                    const float bias_value = bias ? bias[col] : 0.0f;
                                    float value = std::fma(alpha, out4[c], bias_value);
                                    if (beta != 0.0f) value = std::fma(beta, C[col], value);
                                    C[col] = value;
                                }
                            }
                        }
                        if (col_quads * 4 < N)
                        {
#pragma omp single
                            {
                                for (int col = col_quads * 4; col < N; ++col)
                                    run_tile_col(0, col);
                            }
                        }
                    };
                    OMP_WORKSHARE_REGION(m1_quad_work);
                    return true;
                }
                if (M >= 4 && !selection && N >= 16 && (K % kLanes) == 0 && K <= 4096)
                {
                    // Pre-packed lane-major 3x4 AVX2 prefill/verifier path: rounds HalfRNE / widens FP16/BF16
                    // sequentially (`b` outer, `lg` inner -> zero 1024 B stride cache-line amplification),
                    // pre-packs B once when it fits the detected L3 budget, and derives the A row band
                    // dynamically from detected private L2 size so A_band + B_quad stay private-L2-hot
                    // across all AVX2 CPUs (256 KiB Haswell/Skylake, 512 KiB Zen 2/3, 1-2 MiB Zen 4/5).
                    // Works seamlessly both inside and outside retained OpenMP teams via copyprivate.
                    const auto &cache_obs = cpu_cache_observation();
                    const std::size_t l2_bytes = cache_obs.private_l2_bytes
                        ? static_cast<std::size_t>(cache_obs.private_l2_bytes)
                        : static_cast<std::size_t>(cpu_l2_cache_size());
                    const std::size_t l3_bytes = cache_obs.shared_l3_bytes
                        ? static_cast<std::size_t>(cache_obs.shared_l3_bytes)
                        : static_cast<std::size_t>(cpu_l3_cache_size());
                    const std::size_t l2_band_budget = (std::max<std::size_t>(l2_bytes, 256u * 1024u) * 38u) / 100u;
                    const std::size_t tile_bytes = static_cast<std::size_t>(3 * K) * sizeof(float);
                    const int kBandTiles = std::clamp<int>(static_cast<int>(l2_band_budget / std::max<std::size_t>(1u, tile_bytes)), 2, 16);
                    const int kBandRows = kBandTiles * 3;
                    constexpr int kLaneGroups = kLanes / 8;
                    const int n_base = K / kLanes;
                    const int col_quads = N / 4;
                    const std::size_t b_pack_floats = static_cast<std::size_t>(col_quads) * static_cast<std::size_t>(4 * K) + 16u;
                    const std::size_t prepack_cap_floats = std::max<std::size_t>(4u * 1024u * 1024u, (l3_bytes * 2u) / sizeof(float));
                    const bool prepack_b_once = (M > kBandRows) && (b_pack_floats <= prepack_cap_floats);
                    const std::size_t band_floats = static_cast<std::size_t>(std::min(M, kBandRows)) * static_cast<std::size_t>(K) + 16u;

                    auto publish_val = [&](int row, int col, float raw_v) noexcept {
                        const std::size_t idx = static_cast<std::size_t>(row) * N + static_cast<std::size_t>(col);
                        if constexpr (HalfRNE || SkinnyEpilogue)
                            C[idx] = completeSkinnyMatmulValue(raw_v, alpha, beta, C + idx, bias ? bias + col : nullptr);
                        else
                        {
                            const float bv = bias ? bias[col] : 0.0f;
                            float val = std::fma(alpha, raw_v, bv);
                            if (beta != 0.0f) val = std::fma(beta, C[idx], val);
                            C[idx] = val;
                        }
                    };

                    auto packed_3x4_work = [&]()
                    {
                        float *a_band_ptr = nullptr;
                        float *b_pack_ptr = nullptr;
#pragma omp single copyprivate(a_band_ptr, b_pack_ptr)
                        {
                            thread_local std::vector<float> a_band_storage;
                            thread_local std::vector<float> b_pack_storage;
                            if (a_band_storage.size() < band_floats)
                                a_band_storage.resize(band_floats);
                            if (prepack_b_once && b_pack_storage.size() < b_pack_floats)
                                b_pack_storage.resize(b_pack_floats);
                            const std::uintptr_t raw_addr = reinterpret_cast<std::uintptr_t>(a_band_storage.data());
                            a_band_ptr = reinterpret_cast<float *>((raw_addr + 31u) & ~std::uintptr_t{31u});
                            b_pack_ptr = prepack_b_once
                                ? reinterpret_cast<float *>((reinterpret_cast<std::uintptr_t>(b_pack_storage.data()) + 31u) & ~std::uintptr_t{31u})
                                : nullptr;
                        }

                        alignas(32) float w_quad_local[4 * 4096];
                        const std::size_t w_lg_stride = static_cast<std::size_t>(n_base) * 32u;
                        const std::size_t quad_stride = static_cast<std::size_t>(4 * K);
                        auto pack_one_quad = [&](int q, float *dst_quad) noexcept {
                            const int col0 = q * 4;
                            for (int c = 0; c < 4; ++c)
                            {
                                const std::size_t w_row = static_cast<std::size_t>(col0 + c) * static_cast<std::size_t>(K);
                                for (int b = 0; b < n_base; ++b)
                                {
                                    const std::size_t w_blk = w_row + static_cast<std::size_t>(b * kLanes);
                                    float *wp = dst_quad + static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(c) * 8u;
                                    for (int lg = 0; lg < kLaneGroups; ++lg, wp += w_lg_stride)
                                        _mm256_store_ps(wp, load_gpu_aligned_expert_weight_avx2<WeightType>(B, w_blk + static_cast<std::size_t>(lg * 8), 8));
                                }
                            }
                        };
                        if (prepack_b_once)
                        {
#pragma omp for schedule(static)
                            for (int q = 0; q < col_quads; ++q)
                                pack_one_quad(q, b_pack_ptr + static_cast<std::size_t>(q) * quad_stride);
                        }
                        for (int rb = 0; rb < M; rb += kBandRows)
                        {
                            const int br = std::min(kBandRows, M - rb);
                            const int n_tiles = (br + 2) / 3;
                            const std::size_t tile_stride = static_cast<std::size_t>(3 * K);
#pragma omp for schedule(static)
                            for (int t = 0; t < n_tiles; ++t)
                            {
                                const int r0 = rb + t * 3;
                                const int rows = std::min(3, M - r0);
                                float *const tile_dst = a_band_ptr + static_cast<std::size_t>(t) * tile_stride;
                                const std::size_t row_pack_stride = static_cast<std::size_t>(rows) * 8u;
                                const std::size_t lg_pack_stride = static_cast<std::size_t>(n_base) * row_pack_stride;
                                for (int r = 0; r < rows; ++r)
                                {
                                    const auto *const a_row = A + static_cast<std::size_t>(r0 + r) * static_cast<std::size_t>(K);
                                    for (int b = 0; b < n_base; ++b)
                                    {
                                        const auto *const a_blk = a_row + static_cast<std::size_t>(b * kLanes);
                                        float *dst = tile_dst + static_cast<std::size_t>(b) * row_pack_stride + static_cast<std::size_t>(r) * 8u;
                                        for (int lg = 0; lg < kLaneGroups; ++lg, dst += lg_pack_stride)
                                        {
                                            __m256 av;
                                            if constexpr (HalfStorage)
                                                av = load_gpu_aligned_expert_weight_avx2<TensorType::FP16>(a_blk, static_cast<std::size_t>(lg * 8), 8);
                                            else
                                            {
                                                av = _mm256_loadu_ps(a_blk + lg * 8);
                                                if constexpr (HalfRNE)
                                                    av = _mm256_cvtph_ps(_mm256_cvtps_ph(av, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                                            }
                                            _mm256_store_ps(dst, av);
                                        }
                                    }
                                }
                            }
#pragma omp for schedule(static)
                            for (int q = 0; q < col_quads; ++q)
                            {
                                const int col0 = q * 4;
                                const float *w_quad_pack = prepack_b_once
                                    ? (b_pack_ptr + static_cast<std::size_t>(q) * quad_stride)
                                    : (pack_one_quad(q, w_quad_local), w_quad_local);
                                for (int t = 0; t < n_tiles; ++t)
                                {
                                    const int r0 = rb + t * 3;
                                    const int rows = std::min(3, M - r0);
                                    const float *at = a_band_ptr + static_cast<std::size_t>(t) * tile_stride;
                                    if (rows == 3)
                                    {
                                        float out[3][4];
                                        if (n_base == 8)
                                            dot_gpu_aligned_expert_rx4_packed_avx2<3, 8>(at, w_quad_pack, 8, out);
                                        else
                                            dot_gpu_aligned_expert_rx4_packed_avx2<3, 0>(at, w_quad_pack, n_base, out);
                                        for (int r = 0; r < 3; ++r)
                                            for (int c = 0; c < 4; ++c)
                                                publish_val(r0 + r, col0 + c, out[r][c]);
                                    }
                                    else if (rows == 2)
                                    {
                                        float out[2][4];
                                        if (n_base == 8)
                                            dot_gpu_aligned_expert_rx4_packed_avx2<2, 8>(at, w_quad_pack, 8, out);
                                        else
                                            dot_gpu_aligned_expert_rx4_packed_avx2<2, 0>(at, w_quad_pack, n_base, out);
                                        for (int r = 0; r < 2; ++r)
                                            for (int c = 0; c < 4; ++c)
                                                publish_val(r0 + r, col0 + c, out[r][c]);
                                    }
                                    else
                                    {
                                        float out[1][4];
                                        if (n_base == 8)
                                            dot_gpu_aligned_expert_rx4_packed_avx2<1, 8>(at, w_quad_pack, 8, out);
                                        else
                                            dot_gpu_aligned_expert_rx4_packed_avx2<1, 0>(at, w_quad_pack, n_base, out);
                                        for (int c = 0; c < 4; ++c)
                                            publish_val(r0, col0 + c, out[0][c]);
                                    }
                                }
                            }
                        }
                        if (col_quads * 4 < N)
                        {
#pragma omp single
                            {
                                for (int col = col_quads * 4; col < N; ++col)
                                    for (int mt = 0; mt < row_tiles; ++mt)
                                        run_tile_col(mt, col);
                            }
                        }
                    };
                    OMP_WORKSHARE_REGION(packed_3x4_work);
                    return true;
                }
                if (M >= 4 && !selection && N >= 8 && (K % kLanes) == 0)
                {
                    const int col_pairs = N / 2;
                    const int m_tiles = (M + 3) / 4;
                    constexpr int kRowTileBlock = 8; // 32 rows (~256 KiB at K=2048) stays L2-resident across all N!
                    const int row_blocks = (m_tiles + kRowTileBlock - 1) / kRowTileBlock;
                    const int total_blocks = row_blocks * col_pairs;
                    auto rx2_work = [&]()
                    {
                        auto publish_val = [&](int row, int col, float raw_v) noexcept {
                            const std::size_t idx = static_cast<std::size_t>(row) * N + static_cast<std::size_t>(col);
                            if constexpr (HalfRNE || SkinnyEpilogue)
                                C[idx] = completeSkinnyMatmulValue(raw_v, alpha, beta, C + idx, bias ? bias + col : nullptr);
                            else
                            {
                                const float bv = bias ? bias[col] : 0.0f;
                                float val = std::fma(alpha, raw_v, bv);
                                if (beta != 0.0f) val = std::fma(beta, C[idx], val);
                                C[idx] = val;
                            }
                        };
#pragma omp for schedule(static)
                        for (int blk = 0; blk < total_blocks; ++blk)
                        {
                            const int rb = blk / col_pairs;
                            const int cp = blk % col_pairs;
                            const int col0 = cp * 2;
                            const std::size_t w_off = static_cast<std::size_t>(col0) * static_cast<std::size_t>(K);
                            const int mt_begin = rb * kRowTileBlock;
                            const int mt_end = std::min(m_tiles, mt_begin + kRowTileBlock);
                            for (int mt = mt_begin; mt < mt_end; ++mt)
                            {
                                const int r0 = mt * 4;
                                const int rows = std::min(4, M - r0);
                                const auto *a_ptr = A + static_cast<std::size_t>(r0) * static_cast<std::size_t>(K);
                                auto run_r = [&]<int R>() noexcept {
                                    float out[R][2];
                                    dot_gpu_aligned_expert_rx2_avx2<WeightType, R, HalfRNE, HalfStorage>(
                                        a_ptr, B, w_off, K, out);
                                    for (int r = 0; r < R; ++r)
                                    {
                                        publish_val(r0 + r, col0 + 0, out[r][0]);
                                        publish_val(r0 + r, col0 + 1, out[r][1]);
                                    }
                                };
                                switch (rows)
                                {
                                case 4: run_r.template operator()<4>(); break;
                                case 3: run_r.template operator()<3>(); break;
                                case 2: run_r.template operator()<2>(); break;
                                default: run_r.template operator()<1>(); break;
                                }
                            }
                        }
                        if (col_pairs * 2 < N)
                        {
#pragma omp single
                            {
                                for (int mt = 0; mt < m_tiles; ++mt)
                                    run_tile_col(mt, col_pairs * 2);
                            }
                        }
                    };
                    OMP_WORKSHARE_REGION(rx2_work);
                    return true;
                }
            }
#endif

            // Fast M=1 AVX-512 4-column GEMV: amortizes activation loads & HalfRNE 4x across
            // consecutive columns while keeping the exact 0-ULP 256-lane binary reduction tree.
#if defined(__AVX512F__) && defined(__AVX512BW__)
            if constexpr (ISA == ISALevel::AVX512)
            {
                if (M == 1 && !selection && N >= 16 && (K % kLanes) == 0)
                {
                    const int col_quads = N / 4;
                    constexpr std::size_t elem_bytes = (WeightType == TensorType::FP32) ? 4u : 2u;
                    const char *const b_bytes = static_cast<const char *>(B);
                    const bool fast_k256_stripe =
                        (K == kLanes && alpha == 1.0f && beta == 0.0f && bias == nullptr);
                    auto m1_quad_work = [&]()
                    {
                        if (fast_k256_stripe)
                        {
                            const int nt = std::max(1, omp_get_num_threads());
                            const int tid = omp_get_thread_num();
                            const int base = col_quads / nt;
                            const int rem = col_quads % nt;
                            const int q_begin = tid * base + std::min(tid, rem);
                            const int q_end = q_begin + base + (tid < rem ? 1 : 0);
                            if (q_begin < q_end)
                            {
                                constexpr bool kNormalizeNegZero = !(HalfRNE || SkinnyEpilogue);
                                bf16_avx512::runStripeExact256K256HoldAAVX512<
                                    WeightType, HalfRNE, HalfStorage, kNormalizeNegZero>(
                                    A, B, C, q_begin, q_end, col_quads);
                            }
                            if (col_quads * 4 < N && tid == 0)
                            {
                                for (int col = col_quads * 4; col < N; ++col)
                                    run_tile_col(0, col);
                            }
#pragma omp barrier
                            return;
                        }
#pragma omp for schedule(static)
                        for (int q = 0; q < col_quads; ++q)
                        {
                            const int col0 = q * 4;
                            if (K == kLanes && q + 2 < col_quads)
                            {
                                const std::size_t pf_base = static_cast<std::size_t>(col0 + 8) * static_cast<std::size_t>(K) * elem_bytes;
                                const std::size_t row_bytes = static_cast<std::size_t>(K) * elem_bytes;
                                for (int c = 0; c < 4; ++c)
                                {
                                    _mm_prefetch(b_bytes + pf_base + static_cast<std::size_t>(c) * row_bytes, _MM_HINT_T0);
                                    _mm_prefetch(b_bytes + pf_base + static_cast<std::size_t>(c) * row_bytes + 256u, _MM_HINT_T0);
                                }
                            }
                            float out4[4];
                            dot_gpu_aligned_expert_1x4_avx512<WeightType, HalfRNE, HalfStorage>(
                                A, B, static_cast<std::size_t>(col0) * static_cast<std::size_t>(K), K, out4);
                            for (int c = 0; c < 4; ++c)
                            {
                                const int col = col0 + c;
                                if constexpr (HalfRNE || SkinnyEpilogue)
                                    C[col] = completeSkinnyMatmulValue(out4[c], alpha, beta, C + col, bias ? bias + col : nullptr);
                                else
                                {
                                    const float bias_value = bias ? bias[col] : 0.0f;
                                    float value = std::fma(alpha, out4[c], bias_value);
                                    if (beta != 0.0f) value = std::fma(beta, C[col], value);
                                    C[col] = value;
                                }
                            }
                        }
                        if (col_quads * 4 < N)
                        {
#pragma omp single
                            {
                                for (int col = col_quads * 4; col < N; ++col)
                                    run_tile_col(0, col);
                            }
                        }
                    };
                    OMP_WORKSHARE_REGION(m1_quad_work);
                    return true;
                }
            }
#endif

            // For M >= 5 (DSpark draft/verifier & prefill) and wide N (e.g. FP16/BF16 routers,
            // BF16 PLE projections, and QSA key projections), use L1d-resident 6x16 blocking
            // with 6x4 AVX-512 micro-tiles (24 ZMMs, 0 spills), padded lg-outer sequential
            // pre-pack of A (<=1024-row L3-resident chunks, shared across retained OpenMP teams
            // via copyprivate) and hoisted lg-outer sequential pre-pack of B (16 cols = ~130 KiB
            // L2-hot, +16-float stride pad per lg eliminating 8 KiB L1d conflict misses).
#if defined(__AVX512F__) && defined(__AVX512BW__)
            if constexpr (ISA == ISALevel::AVX512 && !HalfStorage)
            {
                constexpr int kMaxStackRoundedK = 8192;
                constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
                constexpr int kMTile = 6;
                constexpr int kNTile = 16;
                constexpr int kMaxMChunk = 1024;
                if (M >= 5 && N >= 32 && K <= kMaxStackRoundedK && (K % kLanes) == 0 && !selection)
                {
                    const int n_tiles = N / kNTile;
                    const int k_steps = K / kLanes;
                    const std::size_t k_stride = static_cast<std::size_t>(K);
                    const int full_n = n_tiles * kNTile;
                    const int workers = std::max(1, omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads());
                    static constexpr int kTreeOrder16[16] = {
                        0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};

                    const int max_chunk_m_tiles = (std::min(M, kMaxMChunk) + kMTile - 1) / kMTile;
                    const std::size_t a_lg_stride = static_cast<std::size_t>(k_steps) * kMTile * 16u + 16u;
                    const std::size_t a_mt_floats = 16u * a_lg_stride;

                    auto prefill_2d_work = [&]()
                    {
                        float *a_pack_base = nullptr;
#pragma omp single copyprivate(a_pack_base)
                        {
                            thread_local std::vector<float> shared_a_pack;
                            const std::size_t need_a = static_cast<std::size_t>(max_chunk_m_tiles) * a_mt_floats + 16u;
                            if (shared_a_pack.size() < need_a)
                                shared_a_pack.resize(need_a);
                            a_pack_base = reinterpret_cast<float *>(
                                (reinterpret_cast<std::uintptr_t>(shared_a_pack.data()) + 63u) & ~std::uintptr_t(63u));
                        }

                        thread_local std::vector<float> b_pack_vec;
                        const std::size_t b_lg_stride = static_cast<std::size_t>(k_steps) * kNTile * 16u + 16u;
                        const std::size_t need_b = 16u * b_lg_stride + 16u;
                        if (b_pack_vec.size() < need_b)
                            b_pack_vec.resize(need_b);
                        float *const b_pack = reinterpret_cast<float *>(
                            (reinterpret_cast<std::uintptr_t>(b_pack_vec.data()) + 63u) & ~std::uintptr_t(63u));

                        // 4 fold levels x 4 col-blocks x 25 padded slots (24 live 6x4 vectors + 1 pad) = 25 KiB < 32 KiB L1d.
                        alignas(64) float fold_stack[4][4][25][16];

                        for (int m_chunk0 = 0; m_chunk0 < M; m_chunk0 += kMaxMChunk)
                        {
                            const int chunk_m = std::min(kMaxMChunk, M - m_chunk0);
                            const int chunk_m_tiles = (chunk_m + kMTile - 1) / kMTile;

#pragma omp for schedule(static)
                            for (int mt = 0; mt < chunk_m_tiles; ++mt)
                            {
                                float *const dst_mt = a_pack_base + static_cast<std::size_t>(mt) * a_mt_floats;
                                const int r0 = m_chunk0 + mt * kMTile;
                                const float *row_ptrs[kMTile];
                                for (int r = 0; r < kMTile; ++r)
                                    row_ptrs[r] = A + static_cast<std::size_t>(std::min(r0 + r, M - 1)) * k_stride;
                                // Loop lg outer for 100% sequential 64-byte stores (zero 16-way L1d scatter).
                                for (int lg = 0; lg < 16; ++lg)
                                {
                                    const std::size_t lane_off = static_cast<std::size_t>(lg) * 16u;
                                    float *const dst_lg = dst_mt + static_cast<std::size_t>(lg) * a_lg_stride;
                                    for (int step = 0; step < k_steps; ++step)
                                    {
                                        const std::size_t k_off = static_cast<std::size_t>(step) * kLanes + lane_off;
                                        float *const dst_step = dst_lg + static_cast<std::size_t>(step) * (kMTile * 16u);
                                        for (int r = 0; r < kMTile; ++r)
                                        {
                                            __m512 v = _mm512_loadu_ps(row_ptrs[r] + k_off);
                                            if constexpr (HalfRNE)
                                            {
                                                v = _mm512_cvtph_ps(
                                                    _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                                            }
                                            _mm512_store_ps(dst_step + static_cast<std::size_t>(r) * 16u, v);
                                        }
                                    }
                                }
                            }
                            // Implicit barrier publishes a_pack_base across all workers.

                            const int target_tasks = workers * 3;
                            const int m_bands = (n_tiles >= target_tasks)
                                ? 1
                                : std::clamp((target_tasks + n_tiles - 1) / n_tiles, 1, std::max(1, chunk_m_tiles));
                            const int total_band_tasks = n_tiles * m_bands;
                            const int base_mt = chunk_m_tiles / m_bands;
                            const int rem_mt = chunk_m_tiles % m_bands;

#pragma omp for schedule(static)
                            for (int task = 0; task < total_band_tasks; ++task)
                            {
                                const int nt = task / m_bands;
                                const int mb = task % m_bands;
                                const int mt_begin = mb * base_mt + std::min(mb, rem_mt);
                                const int mt_count = base_mt + (mb < rem_mt ? 1 : 0);
                                if (mt_count <= 0)
                                    continue;
                                const int col0 = nt * kNTile;

                                // Hoisted lg-outer sequential conversion of B[col0..col0+15, 0..K-1] into padded L2-hot b_pack.
                                for (int lg = 0; lg < 16; ++lg)
                                {
                                    const std::size_t lane_off = static_cast<std::size_t>(lg) * 16u;
                                    float *const dst_lg = b_pack + static_cast<std::size_t>(lg) * b_lg_stride;
                                    for (int step = 0; step < k_steps; ++step)
                                    {
                                        const std::size_t k_off = static_cast<std::size_t>(step) * kLanes + lane_off;
                                        float *const dst_step = dst_lg + static_cast<std::size_t>(step) * (kNTile * 16u);
                                        for (int c = 0; c < kNTile; ++c)
                                        {
                                            const std::size_t idx =
                                                static_cast<std::size_t>(col0 + c) * k_stride + k_off;
                                            __m512 w;
                                            if constexpr (WeightType == TensorType::FP32)
                                            {
                                                w = _mm512_loadu_ps(static_cast<const float *>(B) + idx);
                                            }
                                            else if constexpr (WeightType == TensorType::FP16)
                                            {
                                                w = _mm512_cvtph_ps(_mm256_loadu_si256(
                                                    reinterpret_cast<const __m256i *>(
                                                        static_cast<const std::uint16_t *>(B) + idx)));
                                            }
                                            else
                                            {
                                                w = _mm512_castsi512_ps(_mm512_slli_epi32(
                                                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                                        reinterpret_cast<const __m256i *>(
                                                            static_cast<const std::uint16_t *>(B) + idx))),
                                                    16));
                                            }
                                            _mm512_store_ps(dst_step + static_cast<std::size_t>(c) * 16u, w);
                                        }
                                    }
                                }

                                for (int mt = mt_begin; mt < mt_begin + mt_count; ++mt)
                                {
                                    const int row0 = m_chunk0 + mt * kMTile;
                                    const int live_r = std::min(kMTile, M - row0);
                                    const float *const a_mt = a_pack_base + static_cast<std::size_t>(mt) * a_mt_floats;

                                    for (int step_idx = 0; step_idx < 16; ++step_idx)
                                    {
                                        const int lg = kTreeOrder16[step_idx];
                                        const float *const a_lg = a_mt + static_cast<std::size_t>(lg) * a_lg_stride;
                                        const float *const b_lg = b_pack + static_cast<std::size_t>(lg) * b_lg_stride;
                                        const int fl = __builtin_ctz(~static_cast<unsigned>(step_idx));

                                        for (int ci = 0; ci < 4; ++ci)
                                        {
                                            const int bc = ci * 4;
                                            __m512 acc[6][4];
#pragma GCC unroll 6
                                            for (int r = 0; r < 6; ++r)
#pragma GCC unroll 4
                                                for (int c = 0; c < 4; ++c)
                                                    acc[r][c] = _mm512_setzero_ps();

                                            for (int step = 0; step < k_steps; ++step)
                                            {
                                                const float *const a_step = a_lg + static_cast<std::size_t>(step) * (kMTile * 16u);
                                                const float *const b_step =
                                                    b_lg + (static_cast<std::size_t>(step) * kNTile + static_cast<std::size_t>(bc)) * 16u;
                                                const __m512 a0 = _mm512_load_ps(a_step + 0);
                                                const __m512 a1 = _mm512_load_ps(a_step + 16);
                                                const __m512 a2 = _mm512_load_ps(a_step + 32);
                                                const __m512 a3 = _mm512_load_ps(a_step + 48);
                                                const __m512 a4 = _mm512_load_ps(a_step + 64);
                                                const __m512 a5 = _mm512_load_ps(a_step + 80);
#pragma GCC unroll 4
                                                for (int c = 0; c < 4; ++c)
                                                {
                                                    const __m512 w = _mm512_load_ps(b_step + static_cast<std::size_t>(c) * 16u);
                                                    acc[0][c] = _mm512_fmadd_ps(a0, w, acc[0][c]);
                                                    acc[1][c] = _mm512_fmadd_ps(a1, w, acc[1][c]);
                                                    acc[2][c] = _mm512_fmadd_ps(a2, w, acc[2][c]);
                                                    acc[3][c] = _mm512_fmadd_ps(a3, w, acc[3][c]);
                                                    acc[4][c] = _mm512_fmadd_ps(a4, w, acc[4][c]);
                                                    acc[5][c] = _mm512_fmadd_ps(a5, w, acc[5][c]);
                                                }
                                            }

                                            if (fl == 0)
                                            {
#pragma GCC unroll 6
                                                for (int r = 0; r < 6; ++r)
#pragma GCC unroll 4
                                                    for (int c = 0; c < 4; ++c)
                                                        _mm512_store_ps(fold_stack[0][ci][r * 4 + c], acc[r][c]);
                                            }
                                            else if (fl == 1)
                                            {
#pragma GCC unroll 6
                                                for (int r = 0; r < 6; ++r)
#pragma GCC unroll 4
                                                    for (int c = 0; c < 4; ++c)
                                                        _mm512_store_ps(
                                                            fold_stack[1][ci][r * 4 + c],
                                                            _mm512_add_ps(_mm512_load_ps(fold_stack[0][ci][r * 4 + c]), acc[r][c]));
                                            }
                                            else if (fl == 2)
                                            {
#pragma GCC unroll 6
                                                for (int r = 0; r < 6; ++r)
#pragma GCC unroll 4
                                                    for (int c = 0; c < 4; ++c)
                                                    {
                                                        const int s = r * 4 + c;
                                                        __m512 t = _mm512_add_ps(_mm512_load_ps(fold_stack[0][ci][s]), acc[r][c]);
                                                        _mm512_store_ps(
                                                            fold_stack[2][ci][s],
                                                            _mm512_add_ps(_mm512_load_ps(fold_stack[1][ci][s]), t));
                                                    }
                                            }
                                            else if (fl == 3)
                                            {
#pragma GCC unroll 6
                                                for (int r = 0; r < 6; ++r)
#pragma GCC unroll 4
                                                    for (int c = 0; c < 4; ++c)
                                                    {
                                                        const int s = r * 4 + c;
                                                        __m512 t = _mm512_add_ps(_mm512_load_ps(fold_stack[0][ci][s]), acc[r][c]);
                                                        t = _mm512_add_ps(_mm512_load_ps(fold_stack[1][ci][s]), t);
                                                        _mm512_store_ps(
                                                            fold_stack[3][ci][s],
                                                            _mm512_add_ps(_mm512_load_ps(fold_stack[2][ci][s]), t));
                                                    }
                                            }
                                            else
                                            {
                                                for (int r = 0; r < live_r; ++r)
                                                {
                                                    const std::size_t row_out = static_cast<std::size_t>(row0 + r) * N;
                                                    for (int c = 0; c < 4; ++c)
                                                    {
                                                        const int s = r * 4 + c;
                                                        __m512 cur = _mm512_add_ps(_mm512_load_ps(fold_stack[0][ci][s]), acc[r][c]);
                                                        cur = _mm512_add_ps(_mm512_load_ps(fold_stack[1][ci][s]), cur);
                                                        cur = _mm512_add_ps(_mm512_load_ps(fold_stack[2][ci][s]), cur);
                                                        cur = _mm512_add_ps(_mm512_load_ps(fold_stack[3][ci][s]), cur);
                                                        alignas(64) float tail16[16];
                                                        _mm512_store_ps(tail16, cur);
                                                        for (int stride = 8; stride > 0; stride >>= 1)
                                                            for (int lane = 0; lane < stride; ++lane)
                                                                tail16[lane] = device_fp32_contract::add(
                                                                    tail16[lane], tail16[lane + stride]);
                                                        const int cc = col0 + bc + c;
                                                        const std::size_t out_idx = row_out + static_cast<std::size_t>(cc);
                                                        if constexpr (HalfRNE || SkinnyEpilogue)
                                                        {
                                                            C[out_idx] = completeSkinnyMatmulValue(
                                                                tail16[0], alpha, beta, C + out_idx, bias ? bias + cc : nullptr);
                                                        }
                                                        else
                                                        {
                                                            const float bias_value = bias ? bias[cc] : 0.0f;
                                                            float value = std::fma(alpha, tail16[0], bias_value);
                                                            if (beta != 0.0f) value = std::fma(beta, C[out_idx], value);
                                                            C[out_idx] = value;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    };
                    OMP_WORKSHARE_REGION(prefill_2d_work);

                    // Tail columns (N % 16 != 0) across all M rows.
                    if (full_n < N)
                    {
                        const int tail_cols = N - full_n;
                        const int tail_tasks = row_tiles * tail_cols;
                        auto tail_col_work = [&]()
                        {
#pragma omp for schedule(static)
                            for (int t = 0; t < tail_tasks; ++t)
                                run_tile_col(t / tail_cols, full_n + (t % tail_cols));
                        };
                        OMP_WORKSHARE_REGION(tail_col_work);
                    }
                    return true;
                }
            }
#endif
            // General fallback for non-FP16 or small-M / selected-row invocations.
            constexpr int kPrefillColBlock = 8;
            const int workers = std::max(1, omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads());
            const int col_blocks = (N + kPrefillColBlock - 1) / kPrefillColBlock;
            const bool use_col_block_outer = (row_tiles >= 8 && col_blocks >= workers);

            auto run_tile_col_range = [&](int row_tile, int col_begin, int col_end)
            {
                int column = col_begin;
#if defined(__AVX512F__) && defined(__AVX512BW__)
                if constexpr (ISA == ISALevel::AVX512)
                {
                    const auto span = selection
                        ? selection->hostTileSpan(row_tile, kRowTile)
                        : ProjectionRowSpan{row_tile * kRowTile,
                                            std::min(M, (row_tile + 1) * kRowTile)};
                    if (span.size() == 4)
                    {
                        const int first_row = span.first;
                        const auto *tile_activations = A + static_cast<std::size_t>(first_row) * K;
                        for (; column + 4 <= col_end; column += 4)
                        {
                            float reduced4x4[4][4];
                            dot_gpu_aligned_expert_4x4_avx512<WeightType, HalfRNE, HalfStorage>(
                                tile_activations, B, static_cast<std::size_t>(column) * K, K, reduced4x4);
                            for (int r = 0; r < 4; ++r)
                            {
                                const std::size_t row_out = static_cast<std::size_t>(first_row + r) * N;
                                for (int c = 0; c < 4; ++c)
                                {
                                    const int col = column + c;
                                    const std::size_t output_index = row_out + static_cast<std::size_t>(col);
                                    if constexpr (HalfRNE || SkinnyEpilogue)
                                    {
                                        C[output_index] = completeSkinnyMatmulValue(
                                            reduced4x4[r][c], alpha, beta,
                                            C + output_index, bias ? bias + col : nullptr);
                                    }
                                    else
                                    {
                                        const float bias_value = bias ? bias[col] : 0.0f;
                                        float value = std::fma(alpha, reduced4x4[r][c], bias_value);
                                        if (beta != 0.0f) value = std::fma(beta, C[output_index], value);
                                        C[output_index] = value;
                                    }
                                }
                            }
                        }
                    }
                }
#endif
                for (; column < col_end; ++column)
                    run_tile_col(row_tile, column);
            };

            auto work = [&]()
            {
                if (use_col_block_outer)
                {
#pragma omp for schedule(static)
                    for (int cb = 0; cb < col_blocks; ++cb)
                    {
                        const int col_begin = cb * kPrefillColBlock;
                        const int col_end = std::min(col_begin + kPrefillColBlock, N);
                        for (int row_tile = 0; row_tile < row_tiles; ++row_tile)
                            run_tile_col_range(row_tile, col_begin, col_end);
                    }
                }
                else
                {
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    if constexpr (ISA == ISALevel::AVX512)
                    {
                        const int col_tiles = (N + 3) / 4;
                        if (row_tiles >= 1 && row_tiles * col_tiles >= workers)
                        {
#pragma omp for collapse(2) schedule(static)
                            for (int row_tile = 0; row_tile < row_tiles; ++row_tile)
                                for (int ct = 0; ct < col_tiles; ++ct)
                                    run_tile_col_range(row_tile, ct * 4, std::min(ct * 4 + 4, N));
                            return;
                        }
                    }
#endif
#pragma omp for collapse(2) schedule(static)
                    for (int row_tile = 0; row_tile < row_tiles; ++row_tile)
                        for (int column = 0; column < N; ++column)
                            run_tile_col(row_tile, column);
                }
            };
            OMP_WORKSHARE_REGION(work);
            return true;
        }

        /**
         * @brief Execute the portable scalar GPU-aligned expert schedule.
         * @tparam WeightType Native floating tensor storage type.
         * @tparam HalfRNE Round FP32 A to half in registers, preserving the fixed FP32 tree.
         * @tparam HalfStorage A already has physical half storage; widen exact words.
         */
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_FML)
        /**
        * @brief Execute the NEON FMLAL GPU-aligned expert schedule.
        * @tparam WeightType Native floating tensor storage type.
        * @tparam HalfRNE Round FP32 A to half in registers, preserving the fixed FP32 tree.
        * @tparam HalfStorage A already has physical half storage; no conversion needed.
        */
        template <TensorType WeightType, bool HalfRNE = false, bool HalfStorage = false, bool SkinnyEpilogue = false>
        inline bool run_gpu_aligned_expert_fp32_matmul_neon(
            const std::conditional_t<HalfStorage, uint16_t, float> *A,
            const void *B,
            float *C,
            int M,
            int N,
            int K,
            float alpha = 1.0f,
            float beta = 0.0f,
            const float *bias = nullptr,
            const FloatingProjectionRows *selection = nullptr)
        {
            return run_gpu_aligned_expert_fp32_matmul_isa<
                WeightType, ISALevel::NEONDotProd, HalfRNE, HalfStorage, SkinnyEpilogue>(
                A, B, C, M, N, K, alpha, beta, bias, selection);
        }
#endif

        template <TensorType WeightType, bool HalfRNE = false, bool HalfStorage = false, bool SkinnyEpilogue = false>
        inline bool run_gpu_aligned_expert_fp32_matmul_scalar(
            const std::conditional_t<HalfStorage, uint16_t, float> *A,
            const void *B,
            float *C,
            int M,
            int N,
            int K,
            float alpha = 1.0f,
            float beta = 0.0f,
            const float *bias = nullptr,
            const FloatingProjectionRows *selection = nullptr)
        {
            return run_gpu_aligned_expert_fp32_matmul_isa<
                WeightType, ISALevel::Scalar, HalfRNE, HalfStorage, SkinnyEpilogue>(
                A, B, C, M, N, K, alpha, beta, bias, selection);
        }

#if defined(__AVX2__)
        /**
         * @brief Execute the AVX2 GPU-aligned expert schedule.
         * @tparam WeightType Native floating tensor storage type.
         * @tparam HalfRNE Round FP32 A to half in registers, preserving the fixed FP32 tree.
         * @tparam HalfStorage A already has physical half storage; widen exact words.
         */
        template <TensorType WeightType, bool HalfRNE = false, bool HalfStorage = false, bool SkinnyEpilogue = false>
        inline bool run_gpu_aligned_expert_fp32_matmul_avx2(
            const std::conditional_t<HalfStorage, uint16_t, float> *A,
            const void *B,
            float *C,
            int M,
            int N,
            int K,
            float alpha = 1.0f,
            float beta = 0.0f,
            const float *bias = nullptr,
            const FloatingProjectionRows *selection = nullptr)
        {
            return run_gpu_aligned_expert_fp32_matmul_isa<
                WeightType, ISALevel::AVX2, HalfRNE, HalfStorage, SkinnyEpilogue>(
                A, B, C, M, N, K, alpha, beta, bias, selection);
        }
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
        /**
         * @brief Execute the AVX-512 GPU-aligned expert schedule.
         * @tparam WeightType Native floating tensor storage type.
         * @tparam HalfRNE Round FP32 A to half in registers, preserving the fixed FP32 tree.
         * @tparam HalfStorage A already has physical half storage; widen exact words.
         */
        template <TensorType WeightType, bool HalfRNE = false, bool HalfStorage = false, bool SkinnyEpilogue = false>
        inline bool run_gpu_aligned_expert_fp32_matmul_avx512(
            const std::conditional_t<HalfStorage, uint16_t, float> *A,
            const void *B,
            float *C,
            int M,
            int N,
            int K,
            float alpha = 1.0f,
            float beta = 0.0f,
            const float *bias = nullptr,
            const FloatingProjectionRows *selection = nullptr)
        {
            return run_gpu_aligned_expert_fp32_matmul_isa<
                WeightType, ISALevel::AVX512, HalfRNE, HalfStorage, SkinnyEpilogue>(
                A, B, C, M, N, K, alpha, beta, bias, selection);
        }
#endif

        /**
         * @brief Dispatch once to the process-selected GPU-aligned expert ISA.
         *
         * Dispatch happens before opening the OpenMP team, rather than once per
         * output column. This is the repository's scalar/AVX2/AVX-512 pattern:
         * the build controls the maximum compiled ISA and `activeISALevel()`
         * selects one complete implementation for the process.
         *
         * @tparam WeightType Native floating tensor storage type.
         * @tparam HalfRNE Round FP32 A to half in registers, preserving the fixed FP32 tree.
         * @tparam HalfStorage A already has physical half storage; widen exact words.
         * @return True after the selected exact-tree implementation completes.
         */
        template <TensorType WeightType, bool HalfRNE = false, bool HalfStorage = false, bool SkinnyEpilogue = false>
        inline bool run_gpu_aligned_expert_fp32_matmul(
            const std::conditional_t<HalfStorage, uint16_t, float> *A,
            const void *B,
            float *C,
            int M,
            int N,
            int K,
            float alpha = 1.0f,
            float beta = 0.0f,
            const float *bias = nullptr,
            const FloatingProjectionRows *selection = nullptr)
        {
            switch (activeISALevel())
            {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_FML)
            case ISALevel::NEON:
            case ISALevel::NEONDotProd:
                // The FMLAL leaf exists only in the envelope that declares
                // FP16FML; startup admission verifies the executing CPU
                // advertises FEAT_FHM before any leaf instruction runs, so a
                // mismatch fails fatally instead of faulting on an unimplemented
                // instruction. Route-probe evidence is counted where the leaf
                // is actually selected for admitted live work (see the isa
                // body), never here on the pre-validation path.
                cpu::ARMCPUCapabilities::native().require(cpu::ARMCPUFeature::FP16FML);
                return run_gpu_aligned_expert_fp32_matmul_neon<WeightType, HalfRNE, HalfStorage, SkinnyEpilogue>(
                    A, B, C, M, N, K, alpha, beta, bias, selection);
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
            case ISALevel::AVX512:
                return run_gpu_aligned_expert_fp32_matmul_avx512<WeightType, HalfRNE, HalfStorage, SkinnyEpilogue>(
                    A, B, C, M, N, K, alpha, beta, bias, selection);
#endif
#if defined(__AVX2__)
            case ISALevel::AVX2:
                return run_gpu_aligned_expert_fp32_matmul_avx2<WeightType, HalfRNE, HalfStorage, SkinnyEpilogue>(
                    A, B, C, M, N, K, alpha, beta, bias, selection);
#endif
            case ISALevel::Scalar:
            default:
                return run_gpu_aligned_expert_fp32_matmul_scalar<WeightType, HalfRNE, HalfStorage, SkinnyEpilogue>(
                    A, B, C, M, N, K, alpha, beta, bias, selection);
            }
        }

        inline bool run_fp32xfp16_skinny_matmul(const float *A,
                                                const uint16_t *B,
                                                float *C,
                                                int M,
                                                int N,
                                                int K,
                                                bool transpose_B,
                                                float alpha,
                                                float beta,
                                                const FloatingProjectionRows *selection)
        {
            if (transpose_B && K > 0)
            {
                return run_gpu_aligned_expert_fp32_matmul<TensorType::FP16, false, false, true>(
                    A, B, C, M, N, K, alpha, beta, nullptr, selection);
            }
            return run_fp32x16_skinny_matmul(
                A, B, C, M, N, K, transpose_B,
                [](uint16_t value)
                {
                    return fp16_to_fp32(value);
                },
                alpha,
                beta, selection);
        }

        inline bool run_fp32xbf16_skinny_matmul(const float *A,
                                                const uint16_t *B,
                                                float *C,
                                                int M,
                                                int N,
                                                int K,
                                                bool transpose_B,
                                                float alpha,
                                                float beta,
                                                const FloatingProjectionRows *selection,
                                                bool decode_equivalent)
        {
            (void)decode_equivalent;
            if (transpose_B && K > 0)
            {
                return run_gpu_aligned_expert_fp32_matmul<TensorType::BF16, false, false, true>(
                    A, B, C, M, N, K, alpha, beta, nullptr, selection);
            }
            return run_fp32x16_skinny_matmul(
                A, B, C, M, N, K, transpose_B,
                [](uint16_t value)
                {
                    return simd::bf16_to_fp32(value);
                },
                alpha,
                beta, selection);
        }

        /**
         * @brief Round FP32 elements in `[start, end)` to exact binary16-RNE values held in FP32.
         *
         * Produces the exact same bit patterns as inline `HalfRNE` conversion inside
         * @ref dot_gpu_aligned_expert_rows_avx512, @ref dot_gpu_aligned_expert_rows_avx2, and
         * @ref roundFloatingOperandHalfRNE, allowing multi-column M=1 projections (router,
         * GDN alpha/beta) to convert the shared activation row once instead of per column.
         */
        inline void round_fp32_to_fp16_rne_as_fp32_range(
            const float *src,
            float *dst,
            int start,
            int end,
            ISALevel isa) noexcept
        {
            int i = start;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                for (; i + 16 <= end; i += 16)
                {
                    const __m512 v = _mm512_loadu_ps(src + i);
                    _mm512_storeu_ps(
                        dst + i,
                        _mm512_cvtph_ps(_mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                }
            }
#endif
#if defined(__AVX2__) && defined(__F16C__)
            if (isa >= ISALevel::AVX2)
            {
                for (; i + 8 <= end; i += 8)
                {
                    const __m256 v = _mm256_loadu_ps(src + i);
                    _mm256_storeu_ps(
                        dst + i,
                        _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                }
            }
#endif
            (void)isa;
            for (; i < end; ++i)
                dst[i] = roundFloatingOperandHalfRNE(src[i]);
        }

        /**
         * @brief Evaluate one M=1 column under the exact 256-lane GPU-aligned FP32 tree.
         *
         * Callers with `HalfRNE` contract pre-round @p a_fp32 once via
         * @ref round_fp32_to_fp16_rne_as_fp32_range, keeping every FMA operand and tree edge
         * bit-for-bit identical to @ref run_gpu_aligned_expert_fp32_matmul while eliminating
         * per-column activation conversion overhead and OpenMP barrier overhead.
         */
        template <TensorType WeightType, bool HalfRNE = false>
        inline float dot_gpu_aligned_expert_one_row(
            const float *a_fp32,
            const void *weights,
            std::size_t weight_row,
            int k,
            ISALevel isa) noexcept
        {
            float out = 0.0f;
#if defined(__AVX512F__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512)
            {
                if (k >= floating_expert_numerical_contract::kReductionLanes &&
                    (k % floating_expert_numerical_contract::kReductionLanes) == 0)
                {
                    return bf16_avx512::dot1x1Exact256LaneSequentialAVX512<WeightType, HalfRNE, false>(
                        a_fp32, weights, weight_row, k, false);
                }
                dot_gpu_aligned_expert_rows_avx512<WeightType, 1, HalfRNE, false>(
                    a_fp32, weights, weight_row, k, &out);
                return out;
            }
#endif
#if defined(__AVX2__)
            if (isa >= ISALevel::AVX2)
            {
                dot_gpu_aligned_expert_rows_avx2<WeightType, 1, HalfRNE, false>(
                    a_fp32, weights, weight_row, k, &out);
                return out;
            }
#endif
            (void)isa;
            std::array<float, 1> reduced{};
            floating_expert_numerical_contract::dotRows<1>(
                1, k,
                [&](int, int idx) {
                    if constexpr (HalfRNE)
                        return roundFloatingOperandHalfRNE(a_fp32[idx]);
                    else
                        return a_fp32[idx];
                },
                [&](int idx) {
                    return load_gpu_aligned_expert_weight_scalar<WeightType>(
                        weights, weight_row + static_cast<std::size_t>(idx));
                },
                reduced);
            return reduced[0];
        }

        /**
         * @brief Whether backend-native FP32 matmul uses the decode-equivalent skinny primitive.
         * @param M Runtime row count.
         * @param N Output columns.
         * @param transpose_B Whether each output column has a contiguous weight row.
         * @return True for transposed one-row decode, narrow transposed outputs and small shapes.
         *
         * A narrow projection keeps one arithmetic order at every row count.
         * Prefill may split a prompt anywhere (session chunks, a restored
         * prefix), so a row-count switch to another reduction order would make
         * the output depend on that split. GDN alpha/beta (N=16..48) is the
         * main user.
         */
        inline bool fp32MatmulUsesSkinnyPrimitive(int M, int N, bool transpose_B) noexcept
        {
            return transpose_B ? (M == 1 || N <= 64) : (M <= 64 && N <= 64);
        }

        /**
         * @brief Execute a row-independent oneDNN primitive safely inside a retained OpenMP team.
         *
         * Outside an OpenMP parallel region, executes `[0, M)` directly so oneDNN uses its
         * own thread team. Inside a retained OpenMP team (`inLexicalWorkshare()`), partitions
         * disjoint row ranges `[r0, r1)` across the active team threads via each thread's
         * `thread_local` oneDNN engine/stream when `M >= nt` and nested OpenMP is inactive
         * (zero extra forks, full multi-core throughput), or serializes onto one thread via
         * `#pragma omp single copyprivate` otherwise. Always finishes on a full team barrier
         * so subsequent stages in the retained wave observe every written output element.
         */
        template <typename SliceFn>
        inline bool run_onednn_retained_team_rows(int M, SliceFn &&slice_fn)
        {
            if (!::llaminar::v2::inLexicalWorkshare())
                return slice_fn(0, M);

            const int nt = omp_get_num_threads();
            const int tid = omp_get_thread_num();
            if (nt <= 1 || M < nt ||
                (omp_get_max_active_levels() > 1 &&
                 omp_get_active_level() < omp_get_max_active_levels()))
            {
                bool ok = true;
#pragma omp single copyprivate(ok)
                {
                    ok = (M > 0) ? slice_fn(0, M) : true;
                }
                return ok;
            }

            std::atomic<bool> team_ok_storage{true};
            std::atomic<bool> *team_ok = nullptr;
#pragma omp single copyprivate(team_ok)
            {
                team_ok = &team_ok_storage;
            }
            const int r0 = (M * tid) / nt;
            const int r1 = (M * (tid + 1)) / nt;
            if (!slice_fn(r0, r1 - r0))
                team_ok->store(false, std::memory_order_relaxed);
#pragma omp barrier
            const bool ok = team_ok->load(std::memory_order_acquire);
#pragma omp barrier
            return ok;
        }

        /**
         * @brief Execute FP32 matrix multiplication using OneDNN with optional fused bias
         *
         * @param A Input matrix A [M, K] (FP32, row-major)
         * @param B Input matrix B [K, N] or [N, K] if transpose_B (FP32)
         * @param C Output matrix C [M, N] (FP32, row-major)
         * @param M Number of rows in A and C
         * @param N Number of columns in B and C
         * @param K Number of columns in A and rows in B
         * @param transpose_B Whether B is transposed (stored as [N, K])
         * @param alpha Scale factor for A*B
         * @param beta Scale factor for existing C (for accumulation)
         * @param bias Optional bias vector [N] to fuse into GEMM (nullptr = no bias)
         * @return true on success
         */
        inline bool run_onednn_fp32_matmul(const float *A,
                                           const float *B,
                                           float *C,
                                           int M,
                                           int N,
                                           int K,
                                           bool transpose_B,
                                           float alpha = 1.0f,
                                           float beta = 0.0f,
                                           const float *bias = nullptr)
        {
            const KernelType profile_type = (M == 1) ? KernelType::GEMV_FP32 : KernelType::GEMM_FP32;
            KERNEL_PROFILE_SCOPE(profile_type);

            if (!A || !B || !C)
            {
                LOG_ERROR("OneDNN FP32 matmul received null pointer: "
                          << "A=" << static_cast<const void *>(A)
                          << " B=" << static_cast<const void *>(B)
                          << " C=" << static_cast<const void *>(C)
                          << " M=" << M << " N=" << N << " K=" << K);
                return false;
            }

            /*
             * Public M=1 decode is the arithmetic oracle for MTP verifier
             * publication, so transposed-weight decode uses the local skinny
             * primitive. Dedicated grouped-verifier entrypoints below invoke
             * the same row-tiled primitive explicitly for every runtime M.
             * Ordinary M>1 GEMM with wide outputs remains on oneDNN; inferring verifier semantics
             * from a historical `M<=4` size range would conflate execution mode
             * with shape and break as soon as speculative depth grows.
             */
            if (fp32MatmulUsesSkinnyPrimitive(M, N, transpose_B) ||
                usesFixedTreeSkinnyFP32(N, K, transpose_B))
                return run_fp32_skinny_matmul(A, B, C, M, N, K, transpose_B, alpha, beta, bias);

            return run_onednn_retained_team_rows(M, [&](int row_begin, int local_m) -> bool {
                using dt = dnnl::memory::data_type;
                using tag = dnnl::memory::format_tag;
                const float *A_slice = A + static_cast<size_t>(row_begin) * static_cast<size_t>(K);
                float *C_slice = C + static_cast<size_t>(row_begin) * static_cast<size_t>(N);

                try
                {
                    struct CachedFP32MatmulEntry
                    {
                        int m = 0, n = 0, k = 0;
                        bool transpose_b = false;
                        bool has_bias = false;
                        uint32_t alpha_bits = 0, beta_bits = 0;
                        bool valid = false;
                        dnnl::memory::desc src_md;
                        dnnl::memory::desc weight_md;
                        dnnl::memory::desc bias_md;
                        dnnl::memory::desc dst_md;
                        dnnl::matmul prim;
                    };
                    constexpr int kCacheSlots = 16;
                    static thread_local std::array<CachedFP32MatmulEntry, kCacheSlots> prim_cache{};
                    static thread_local int prim_cache_next = 0;

                    uint32_t alpha_bits = 0, beta_bits = 0;
                    std::memcpy(&alpha_bits, &alpha, sizeof(alpha_bits));
                    std::memcpy(&beta_bits, &beta, sizeof(beta_bits));
                    const bool has_bias = (bias != nullptr);

                    CachedFP32MatmulEntry *entry = nullptr;
                    for (auto &slot : prim_cache)
                    {
                        if (slot.valid && slot.m == local_m && slot.n == N && slot.k == K &&
                            slot.transpose_b == transpose_B && slot.has_bias == has_bias &&
                            slot.alpha_bits == alpha_bits && slot.beta_bits == beta_bits)
                        {
                            entry = &slot;
                            break;
                        }
                    }
                    if (!entry)
                    {
                        entry = &prim_cache[static_cast<size_t>(prim_cache_next % kCacheSlots)];
                        prim_cache_next = (prim_cache_next + 1) % kCacheSlots;
                        dnnl::memory::dims src_dims = {local_m, K};
                        dnnl::memory::dims weight_dims = {K, N};
                        dnnl::memory::dims dst_dims = {local_m, N};

                        entry->src_md = dnnl::memory::desc(src_dims, dt::f32, tag::ab);
                        entry->weight_md = dnnl::memory::desc(weight_dims, dt::f32, transpose_B ? tag::ba : tag::ab);
                        entry->dst_md = dnnl::memory::desc(dst_dims, dt::f32, tag::ab);
                        if (has_bias)
                        {
                            dnnl::memory::dims bias_dims = {1, N};
                            entry->bias_md = dnnl::memory::desc(bias_dims, dt::f32, tag::ab);
                        }

                        dnnl::primitive_attr attr;
                        dnnl::post_ops ops;
                        if (alpha != 1.0f)
                            ops.append_eltwise(dnnl::algorithm::eltwise_linear, alpha, 0.0f);
                        if (beta != 0.0f)
                            ops.append_sum(beta);
                        attr.set_post_ops(ops);

                        dnnl::matmul::primitive_desc matmul_pd = has_bias
                            ? dnnl::matmul::primitive_desc(onednn_engine(), entry->src_md, entry->weight_md, entry->bias_md, entry->dst_md, attr)
                            : dnnl::matmul::primitive_desc(onednn_engine(), entry->src_md, entry->weight_md, entry->dst_md, attr);
                        entry->prim = dnnl::matmul(matmul_pd);
                        entry->m = local_m;
                        entry->n = N;
                        entry->k = K;
                        entry->transpose_b = transpose_B;
                        entry->has_bias = has_bias;
                        entry->alpha_bits = alpha_bits;
                        entry->beta_bits = beta_bits;
                        entry->valid = true;
                    }

                    dnnl::memory src_mem(entry->src_md, onednn_engine(), const_cast<float *>(A_slice));
                    dnnl::memory weight_mem(entry->weight_md, onednn_engine(), const_cast<float *>(B));
                    dnnl::memory dst_mem(entry->dst_md, onednn_engine(), C_slice);

                    std::unordered_map<int, dnnl::memory> args;
                    args.reserve(has_bias ? 4u : 3u);
                    args.insert({DNNL_ARG_SRC, src_mem});
                    args.insert({DNNL_ARG_WEIGHTS, weight_mem});
                    args.insert({DNNL_ARG_DST, dst_mem});
                    if (has_bias)
                    {
                        dnnl::memory bias_mem(entry->bias_md, onednn_engine(), const_cast<float *>(bias));
                        args.insert({DNNL_ARG_BIAS, bias_mem});
                    }

                    entry->prim.execute(onednn_stream(), args);
                    onednn_stream().wait();
                }
                catch (const dnnl::error &e)
                {
                    LOG_ERROR("OneDNN FP32 matmul failed: status=" << e.status << " message=" << e.what());
                    return false;
                }
                catch (const std::exception &e)
                {
                    LOG_ERROR("OneDNN FP32 matmul failed: " << e.what());
                    return false;
                }

                return true;
            });
        }

        /**
         * @brief Execute BF16 matrix multiplication using OneDNN (bf16×bf16→f32)
         *
         * @param A Input matrix A [M, K] (BF16 as uint16_t, row-major)
         * @param B Input matrix B [K, N] (BF16 as uint16_t, row-major)
         * @param C Output matrix C [M, N] (FP32, row-major)
         * @param M Number of rows in A and C
         * @param N Number of columns in B and C
         * @param K Number of columns in A and rows in B
         * @param transpose_B Whether B is transposed
         * @param alpha Scale factor for A*B
         * @param beta Scale factor for existing C
         * @return true on success
         */
        inline bool run_onednn_bf16_matmul(const uint16_t *A,
                                           const uint16_t *B,
                                           float *C,
                                           int M,
                                           int N,
                                           int K,
                                           bool transpose_B = false,
                                           float alpha = 1.0f,
                                           float beta = 0.0f)
        {
            const KernelType profile_type = (M == 1) ? KernelType::GEMV_FP32 : KernelType::GEMM_FP32;
            KERNEL_PROFILE_SCOPE(profile_type);

            if (B && transpose_B && M == 1)
            {
                return run_bf16_skinny_matmul(A, B, C, M, N, K, transpose_B, alpha, beta);
            }

            return run_onednn_retained_team_rows(M, [&](int row_begin, int local_m) -> bool {
                using dt = dnnl::memory::data_type;
                using tag = dnnl::memory::format_tag;
                const uint16_t *A_slice = A + static_cast<size_t>(row_begin) * static_cast<size_t>(K);
                float *C_slice = C + static_cast<size_t>(row_begin) * static_cast<size_t>(N);

                try
                {
                    dnnl::memory::dims src_dims = {local_m, K};
                    dnnl::memory::dims weight_dims = {K, N};
                    dnnl::memory::dims dst_dims = {local_m, N};

                    auto src_md = dnnl::memory::desc(src_dims, dt::bf16, tag::ab);
                    auto weight_md = dnnl::memory::desc(weight_dims, dt::bf16, transpose_B ? tag::ba : tag::ab);
                    auto dst_md = dnnl::memory::desc(dst_dims, dt::f32, tag::ab);

                    dnnl::primitive_attr attr;
                    dnnl::post_ops ops;

                    // Use eltwise linear for alpha scaling: f(x) = alpha * x + 0
                    if (alpha != 1.0f)
                    {
                        ops.append_eltwise(dnnl::algorithm::eltwise_linear, alpha, 0.0f);
                    }
                    if (beta != 0.0f)
                    {
                        ops.append_sum(beta);
                    }
                    attr.set_post_ops(ops);

                    dnnl::matmul::primitive_desc matmul_pd(onednn_engine(), src_md, weight_md, dst_md, attr);

                    dnnl::memory src_mem(src_md, onednn_engine(), const_cast<uint16_t *>(A_slice));
                    dnnl::memory weight_mem(weight_md, onednn_engine(), const_cast<uint16_t *>(B));
                    dnnl::memory dst_mem(dst_md, onednn_engine(), C_slice);

                    std::unordered_map<int, dnnl::memory> args;
                    args.insert({DNNL_ARG_SRC, src_mem});
                    args.insert({DNNL_ARG_WEIGHTS, weight_mem});
                    args.insert({DNNL_ARG_DST, dst_mem});

                    dnnl::matmul(matmul_pd).execute(onednn_stream(), args);
                    onednn_stream().wait();
                }
                catch (const dnnl::error &e)
                {
                    LOG_ERROR("OneDNN BF16 matmul failed: status=" << e.status << " message=" << e.what());
                    return false;
                }

                return true;
            });
        }

        /**
         * @brief Execute FP16 matrix multiplication using OneDNN (fp16×fp16→f32)
         *
         * @param A Input matrix A [M, K] (FP16 as uint16_t, row-major)
         * @param B Input matrix B [K, N] (FP16 as uint16_t, row-major)
         * @param C Output matrix C [M, N] (FP32, row-major)
         * @param M Number of rows in A and C
         * @param N Number of columns in B and C
         * @param K Number of columns in A and rows in B
         * @param transpose_B Whether B is transposed
         * @param alpha Scale factor for A*B
         * @param beta Scale factor for existing C
         * @return true on success
         */
        inline bool run_onednn_fp16_matmul(const uint16_t *A,
                                           const uint16_t *B,
                                           float *C,
                                           int M,
                                           int N,
                                           int K,
                                           bool transpose_B = false,
                                           float alpha = 1.0f,
                                           float beta = 0.0f)
        {
            const KernelType profile_type = (M == 1) ? KernelType::GEMV_FP32 : KernelType::GEMM_FP32;
            KERNEL_PROFILE_SCOPE(profile_type);

            if (B && transpose_B && M == 1)
            {
                return run_fp16_skinny_matmul(A, B, C, M, N, K, transpose_B, alpha, beta);
            }

            return run_onednn_retained_team_rows(M, [&](int row_begin, int local_m) -> bool {
                using dt = dnnl::memory::data_type;
                using tag = dnnl::memory::format_tag;
                const uint16_t *A_slice = A + static_cast<size_t>(row_begin) * static_cast<size_t>(K);
                float *C_slice = C + static_cast<size_t>(row_begin) * static_cast<size_t>(N);

                try
                {
                    dnnl::memory::dims src_dims = {local_m, K};
                    dnnl::memory::dims weight_dims = {K, N};
                    dnnl::memory::dims dst_dims = {local_m, N};

                    auto src_md = dnnl::memory::desc(src_dims, dt::f16, tag::ab);
                    auto weight_md = dnnl::memory::desc(weight_dims, dt::f16, transpose_B ? tag::ba : tag::ab);
                    auto dst_md = dnnl::memory::desc(dst_dims, dt::f32, tag::ab);

                    dnnl::primitive_attr attr;
                    dnnl::post_ops ops;

                    // Use eltwise linear for alpha scaling: f(x) = alpha * x + 0
                    if (alpha != 1.0f)
                    {
                        ops.append_eltwise(dnnl::algorithm::eltwise_linear, alpha, 0.0f);
                    }
                    if (beta != 0.0f)
                    {
                        ops.append_sum(beta);
                    }
                    attr.set_post_ops(ops);

                    dnnl::matmul::primitive_desc matmul_pd(onednn_engine(), src_md, weight_md, dst_md, attr);

                    dnnl::memory src_mem(src_md, onednn_engine(), const_cast<uint16_t *>(A_slice));
                    dnnl::memory weight_mem(weight_md, onednn_engine(), const_cast<uint16_t *>(B));
                    dnnl::memory dst_mem(dst_md, onednn_engine(), C_slice);

                    std::unordered_map<int, dnnl::memory> args;
                    args.insert({DNNL_ARG_SRC, src_mem});
                    args.insert({DNNL_ARG_WEIGHTS, weight_mem});
                    args.insert({DNNL_ARG_DST, dst_mem});

                    dnnl::matmul(matmul_pd).execute(onednn_stream(), args);
                    onednn_stream().wait();
                }
                catch (const dnnl::error &e)
                {
                    LOG_WARN("OneDNN FP16 matmul failed (likely unsupported hardware): status=" << e.status
                                                                                                << " message=" << e.what());
                    return false;
                }

                return true;
            });
        }

        // ========== Strided OneDNN GEMM Primitives ==========

        /**
         * @brief Execute FP32 strided matrix multiplication using OneDNN
         *
         * Supports non-contiguous memory layouts via custom strides.
         * Essential for multi-head attention where Q/K/V heads are interleaved.
         *
         * @param A Input matrix A [M, K] with leading dimension lda
         * @param B Input matrix B [N, K] if transpose_B, else [K, N], with leading dimension ldb
         * @param C Output matrix C [M, N] with leading dimension ldc
         * @param M Number of rows in A and C
         * @param N Number of rows in B (if transpose_B) or columns in B
         * @param K Number of columns in A
         * @param lda Leading dimension of A (stride between rows)
         * @param ldb Leading dimension of B (stride between rows)
         * @param ldc Leading dimension of C (stride between rows)
         * @param transpose_B Whether B is transposed (stored as [N, K])
         * @param alpha Scale factor for A*B
         * @param beta Scale factor for existing C (for accumulation)
         * @return true on success
         */
        inline bool run_onednn_fp32_matmul_strided(const float *A,
                                                   const float *B,
                                                   float *C,
                                                   int M,
                                                   int N,
                                                   int K,
                                                   int lda,
                                                   int ldb,
                                                   int ldc,
                                                   bool transpose_B,
                                                   float alpha = 1.0f,
                                                   float beta = 0.0f)
        {
            const KernelType profile_type = (M == 1) ? KernelType::GEMV_FP32 : KernelType::GEMM_FP32;
            KERNEL_PROFILE_SCOPE(profile_type);

            return run_onednn_retained_team_rows(M, [&](int row_begin, int local_m) -> bool {
                using dt = dnnl::memory::data_type;
                const float *A_slice = A + static_cast<size_t>(row_begin) * static_cast<size_t>(lda);
                float *C_slice = C + static_cast<size_t>(row_begin) * static_cast<size_t>(ldc);

                try
                {
                    // Memory dimensions (logical shape)
                    dnnl::memory::dims src_dims = {local_m, K};
                    dnnl::memory::dims dst_dims = {local_m, N};

                    // Strides for row-major layout: {stride_between_rows, stride_between_cols}
                    // For row-major: stride_between_cols = 1, stride_between_rows = lda
                    dnnl::memory::dims src_strides = {lda, 1};
                    dnnl::memory::dims dst_strides = {ldc, 1};

                    // Weight dimensions and strides depend on transpose_B
                    dnnl::memory::dims weight_dims;
                    dnnl::memory::dims weight_strides;

                    if (transpose_B)
                    {
                        // B is stored as [N, K] (each row is a K-vector)
                        // We want to compute A @ B^T, so logical weight shape is [K, N]
                        weight_dims = {K, N};
                        // B^T: to get element at logical [k, n], we access B[n, k] = B[n * ldb + k]
                        // OneDNN strides for transposed: {1, ldb} means:
                        //   - stride along K (first dim) = 1
                        //   - stride along N (second dim) = ldb
                        weight_strides = {1, ldb};
                    }
                    else
                    {
                        // B is stored as [K, N], logical shape is [K, N]
                        weight_dims = {K, N};
                        weight_strides = {ldb, 1};
                    }

                    auto src_md = dnnl::memory::desc(src_dims, dt::f32, src_strides);
                    auto weight_md = dnnl::memory::desc(weight_dims, dt::f32, weight_strides);
                    auto dst_md = dnnl::memory::desc(dst_dims, dt::f32, dst_strides);

                    dnnl::primitive_attr attr;
                    dnnl::post_ops ops;

                    // Use eltwise linear for alpha scaling: f(x) = alpha * x + 0
                    // This is more robust than set_scales_mask for simple scalar multiplication
                    if (alpha != 1.0f)
                    {
                        ops.append_eltwise(dnnl::algorithm::eltwise_linear, alpha, 0.0f);
                    }

                    if (beta != 0.0f)
                    {
                        ops.append_sum(beta);
                    }
                    attr.set_post_ops(ops);

                    dnnl::matmul::primitive_desc matmul_pd(onednn_engine(), src_md, weight_md, dst_md, attr);

                    dnnl::memory src_mem(src_md, onednn_engine(), const_cast<float *>(A_slice));
                    dnnl::memory weight_mem(weight_md, onednn_engine(), const_cast<float *>(B));
                    dnnl::memory dst_mem(dst_md, onednn_engine(), C_slice);

                    std::unordered_map<int, dnnl::memory> args;
                    args.insert({DNNL_ARG_SRC, src_mem});
                    args.insert({DNNL_ARG_WEIGHTS, weight_mem});
                    args.insert({DNNL_ARG_DST, dst_mem});

                    dnnl::matmul(matmul_pd).execute(onednn_stream(), args);
                    onednn_stream().wait();
                }
                catch (const dnnl::error &e)
                {
                    LOG_ERROR("OneDNN FP32 strided matmul failed: status=" << e.status << " message=" << e.what());
                    return false;
                }
                catch (const std::exception &e)
                {
                    LOG_ERROR("OneDNN FP32 strided matmul failed: " << e.what());
                    return false;
                }

                return true;
            });
        }

        /**
         * @brief Execute BF16 strided matrix multiplication using OneDNN
         */
        inline bool run_onednn_bf16_matmul_strided(const uint16_t *A,
                                                   const uint16_t *B,
                                                   float *C,
                                                   int M,
                                                   int N,
                                                   int K,
                                                   int lda,
                                                   int ldb,
                                                   int ldc,
                                                   bool transpose_B,
                                                   float alpha = 1.0f,
                                                   float beta = 0.0f)
        {
            return run_onednn_retained_team_rows(M, [&](int row_begin, int local_m) -> bool {
                using dt = dnnl::memory::data_type;
                const uint16_t *A_slice = A + static_cast<size_t>(row_begin) * static_cast<size_t>(lda);
                float *C_slice = C + static_cast<size_t>(row_begin) * static_cast<size_t>(ldc);

                try
                {
                    dnnl::memory::dims src_dims = {local_m, K};
                    dnnl::memory::dims dst_dims = {local_m, N};
                    dnnl::memory::dims src_strides = {lda, 1};
                    dnnl::memory::dims dst_strides = {ldc, 1};

                    dnnl::memory::dims weight_dims;
                    dnnl::memory::dims weight_strides;

                    if (transpose_B)
                    {
                        weight_dims = {K, N};
                        weight_strides = {1, ldb};
                    }
                    else
                    {
                        weight_dims = {K, N};
                        weight_strides = {ldb, 1};
                    }

                    auto src_md = dnnl::memory::desc(src_dims, dt::bf16, src_strides);
                    auto weight_md = dnnl::memory::desc(weight_dims, dt::bf16, weight_strides);
                    auto dst_md = dnnl::memory::desc(dst_dims, dt::f32, dst_strides);

                    dnnl::primitive_attr attr;
                    dnnl::post_ops ops;

                    // Use eltwise linear for alpha scaling
                    if (alpha != 1.0f)
                    {
                        ops.append_eltwise(dnnl::algorithm::eltwise_linear, alpha, 0.0f);
                    }
                    if (beta != 0.0f)
                    {
                        ops.append_sum(beta);
                    }
                    attr.set_post_ops(ops);

                    dnnl::matmul::primitive_desc matmul_pd(onednn_engine(), src_md, weight_md, dst_md, attr);

                    dnnl::memory src_mem(src_md, onednn_engine(), const_cast<uint16_t *>(A_slice));
                    dnnl::memory weight_mem(weight_md, onednn_engine(), const_cast<uint16_t *>(B));
                    dnnl::memory dst_mem(dst_md, onednn_engine(), C_slice);

                    std::unordered_map<int, dnnl::memory> args;
                    args.insert({DNNL_ARG_SRC, src_mem});
                    args.insert({DNNL_ARG_WEIGHTS, weight_mem});
                    args.insert({DNNL_ARG_DST, dst_mem});

                    dnnl::matmul(matmul_pd).execute(onednn_stream(), args);
                    onednn_stream().wait();
                }
                catch (const dnnl::error &e)
                {
                    LOG_ERROR("OneDNN BF16 strided matmul failed: status=" << e.status << " message=" << e.what());
                    return false;
                }

                return true;
            });
        }

        /**
         * @brief Execute FP16 strided matrix multiplication using OneDNN
         */
        inline bool run_onednn_fp16_matmul_strided(const uint16_t *A,
                                                   const uint16_t *B,
                                                   float *C,
                                                   int M,
                                                   int N,
                                                   int K,
                                                   int lda,
                                                   int ldb,
                                                   int ldc,
                                                   bool transpose_B,
                                                   float alpha = 1.0f,
                                                   float beta = 0.0f)
        {
            return run_onednn_retained_team_rows(M, [&](int row_begin, int local_m) -> bool {
                using dt = dnnl::memory::data_type;
                const uint16_t *A_slice = A + static_cast<size_t>(row_begin) * static_cast<size_t>(lda);
                float *C_slice = C + static_cast<size_t>(row_begin) * static_cast<size_t>(ldc);

                try
                {
                    dnnl::memory::dims src_dims = {local_m, K};
                    dnnl::memory::dims dst_dims = {local_m, N};
                    dnnl::memory::dims src_strides = {lda, 1};
                    dnnl::memory::dims dst_strides = {ldc, 1};

                    dnnl::memory::dims weight_dims;
                    dnnl::memory::dims weight_strides;

                    if (transpose_B)
                    {
                        weight_dims = {K, N};
                        weight_strides = {1, ldb};
                    }
                    else
                    {
                        weight_dims = {K, N};
                        weight_strides = {ldb, 1};
                    }

                    auto src_md = dnnl::memory::desc(src_dims, dt::f16, src_strides);
                    auto weight_md = dnnl::memory::desc(weight_dims, dt::f16, weight_strides);
                    auto dst_md = dnnl::memory::desc(dst_dims, dt::f32, dst_strides);

                    dnnl::primitive_attr attr;
                    dnnl::post_ops ops;

                    // Use eltwise linear for alpha scaling
                    if (alpha != 1.0f)
                    {
                        ops.append_eltwise(dnnl::algorithm::eltwise_linear, alpha, 0.0f);
                    }
                    if (beta != 0.0f)
                    {
                        ops.append_sum(beta);
                    }
                    attr.set_post_ops(ops);

                    dnnl::matmul::primitive_desc matmul_pd(onednn_engine(), src_md, weight_md, dst_md, attr);

                    dnnl::memory src_mem(src_md, onednn_engine(), const_cast<uint16_t *>(A_slice));
                    dnnl::memory weight_mem(weight_md, onednn_engine(), const_cast<uint16_t *>(B));
                    dnnl::memory dst_mem(dst_md, onednn_engine(), C_slice);

                    std::unordered_map<int, dnnl::memory> args;
                    args.insert({DNNL_ARG_SRC, src_mem});
                    args.insert({DNNL_ARG_WEIGHTS, weight_mem});
                    args.insert({DNNL_ARG_DST, dst_mem});

                    dnnl::matmul(matmul_pd).execute(onednn_stream(), args);
                    onednn_stream().wait();
                }
                catch (const dnnl::error &e)
                {
                    LOG_WARN("OneDNN FP16 strided matmul failed: status=" << e.status << " message=" << e.what());
                    return false;
                }

                return true;
            });
        }

        /**
         * @brief Execute mixed FP32×BF16 strided matrix multiplication using OneDNN
         *
         * Used for attention: FP32 scores × BF16 V → FP32 output
         */
        inline bool run_onednn_fp32_bf16_matmul_strided(const float *A,
                                                        const uint16_t *B,
                                                        float *C,
                                                        int M,
                                                        int N,
                                                        int K,
                                                        int lda,
                                                        int ldb,
                                                        int ldc,
                                                        bool transpose_B,
                                                        float alpha = 1.0f,
                                                        float beta = 0.0f)
        {
            return run_onednn_retained_team_rows(M, [&](int row_begin, int local_m) -> bool {
                using dt = dnnl::memory::data_type;
                const float *A_slice = A + static_cast<size_t>(row_begin) * static_cast<size_t>(lda);
                float *C_slice = C + static_cast<size_t>(row_begin) * static_cast<size_t>(ldc);

                try
                {
                    dnnl::memory::dims src_dims = {local_m, K};
                    dnnl::memory::dims dst_dims = {local_m, N};
                    dnnl::memory::dims src_strides = {lda, 1};
                    dnnl::memory::dims dst_strides = {ldc, 1};

                    dnnl::memory::dims weight_dims;
                    dnnl::memory::dims weight_strides;

                    if (transpose_B)
                    {
                        weight_dims = {K, N};
                        weight_strides = {1, ldb};
                    }
                    else
                    {
                        weight_dims = {K, N};
                        weight_strides = {ldb, 1};
                    }

                    // Mixed precision: FP32 source, BF16 weights, FP32 output
                    auto src_md = dnnl::memory::desc(src_dims, dt::f32, src_strides);
                    auto weight_md = dnnl::memory::desc(weight_dims, dt::bf16, weight_strides);
                    auto dst_md = dnnl::memory::desc(dst_dims, dt::f32, dst_strides);

                    dnnl::primitive_attr attr;
                    dnnl::post_ops ops;

                    // Use eltwise linear for alpha scaling
                    if (alpha != 1.0f)
                    {
                        ops.append_eltwise(dnnl::algorithm::eltwise_linear, alpha, 0.0f);
                    }
                    if (beta != 0.0f)
                    {
                        ops.append_sum(beta);
                    }
                    attr.set_post_ops(ops);

                    dnnl::matmul::primitive_desc matmul_pd(onednn_engine(), src_md, weight_md, dst_md, attr);

                    dnnl::memory src_mem(src_md, onednn_engine(), const_cast<float *>(A_slice));
                    dnnl::memory weight_mem(weight_md, onednn_engine(), const_cast<uint16_t *>(B));
                    dnnl::memory dst_mem(dst_md, onednn_engine(), C_slice);

                    std::unordered_map<int, dnnl::memory> args;
                    args.insert({DNNL_ARG_SRC, src_mem});
                    args.insert({DNNL_ARG_WEIGHTS, weight_mem});
                    args.insert({DNNL_ARG_DST, dst_mem});

                    dnnl::matmul(matmul_pd).execute(onednn_stream(), args);
                    onednn_stream().wait();
                }
                catch (const dnnl::error &e)
                {
                    LOG_WARN("OneDNN FP32×BF16 strided matmul failed: status=" << e.status << " message=" << e.what());
                    return false;
                }

                return true;
            });
        }

        /**
         * @brief Execute mixed FP32×FP16 strided matrix multiplication using OneDNN
         *
         * Used for attention: FP32 scores × FP16 V → FP32 output
         */
        inline bool run_onednn_fp32_fp16_matmul_strided(const float *A,
                                                        const uint16_t *B,
                                                        float *C,
                                                        int M,
                                                        int N,
                                                        int K,
                                                        int lda,
                                                        int ldb,
                                                        int ldc,
                                                        bool transpose_B,
                                                        float alpha = 1.0f,
                                                        float beta = 0.0f)
        {
            return run_onednn_retained_team_rows(M, [&](int row_begin, int local_m) -> bool {
                using dt = dnnl::memory::data_type;
                const float *A_slice = A + static_cast<size_t>(row_begin) * static_cast<size_t>(lda);
                float *C_slice = C + static_cast<size_t>(row_begin) * static_cast<size_t>(ldc);

                try
                {
                    dnnl::memory::dims src_dims = {local_m, K};
                    dnnl::memory::dims dst_dims = {local_m, N};
                    dnnl::memory::dims src_strides = {lda, 1};
                    dnnl::memory::dims dst_strides = {ldc, 1};

                    dnnl::memory::dims weight_dims;
                    dnnl::memory::dims weight_strides;

                    if (transpose_B)
                    {
                        weight_dims = {K, N};
                        weight_strides = {1, ldb};
                    }
                    else
                    {
                        weight_dims = {K, N};
                        weight_strides = {ldb, 1};
                    }

                    // Mixed precision: FP32 source, FP16 weights, FP32 output
                    auto src_md = dnnl::memory::desc(src_dims, dt::f32, src_strides);
                    auto weight_md = dnnl::memory::desc(weight_dims, dt::f16, weight_strides);
                    auto dst_md = dnnl::memory::desc(dst_dims, dt::f32, dst_strides);

                    dnnl::primitive_attr attr;
                    dnnl::post_ops ops;

                    // Use eltwise linear for alpha scaling
                    if (alpha != 1.0f)
                    {
                        ops.append_eltwise(dnnl::algorithm::eltwise_linear, alpha, 0.0f);
                    }
                    if (beta != 0.0f)
                    {
                        ops.append_sum(beta);
                    }
                    attr.set_post_ops(ops);

                    dnnl::matmul::primitive_desc matmul_pd(onednn_engine(), src_md, weight_md, dst_md, attr);

                    dnnl::memory src_mem(src_md, onednn_engine(), const_cast<float *>(A_slice));
                    dnnl::memory weight_mem(weight_md, onednn_engine(), const_cast<uint16_t *>(B));
                    dnnl::memory dst_mem(dst_md, onednn_engine(), C_slice);

                    std::unordered_map<int, dnnl::memory> args;
                    args.insert({DNNL_ARG_SRC, src_mem});
                    args.insert({DNNL_ARG_WEIGHTS, weight_mem});
                    args.insert({DNNL_ARG_DST, dst_mem});

                    dnnl::matmul(matmul_pd).execute(onednn_stream(), args);
                    onednn_stream().wait();
                }
                catch (const dnnl::error &e)
                {
                    LOG_WARN("OneDNN FP32×FP16 strided matmul failed: status=" << e.status << " message=" << e.what());
                    return false;
                }

                return true;
            });
        }

        /**
         * @brief Execute Softmax using OneDNN
         *
         * Computes y = softmax(x) along the last dimension (axis=1).
         * Supports in-place operation (src == dst).
         */
        inline void run_onednn_softmax(float *data, int rows, int cols, int stride)
        {
            (void)run_onednn_retained_team_rows(rows, [&](int row_begin, int local_rows) -> bool {
                using dt = dnnl::memory::data_type;
                float *data_slice = data + static_cast<size_t>(row_begin) * static_cast<size_t>(stride);

                try
                {
                    // Logical dimensions: {local_rows, cols}
                    dnnl::memory::dims dims = {local_rows, cols};

                    // Strides: {stride, 1}
                    // OneDNN expects strides to match the memory layout
                    dnnl::memory::dims strides = {stride, 1};

                    auto md = dnnl::memory::desc(dims, dt::f32, strides);

                    // Create memory object wrapping the data
                    dnnl::memory mem(md, onednn_engine(), data_slice);

                    // Softmax primitive descriptor
                    // axis = 1 (columns)
                    auto softmax_pd = dnnl::softmax_forward::primitive_desc(
                        onednn_engine(),
                        dnnl::prop_kind::forward_inference,
                        dnnl::algorithm::softmax_accurate,
                        md,
                        md,
                        1);

                    // Execute
                    dnnl::softmax_forward(softmax_pd).execute(onednn_stream(), {
                                                                                   {DNNL_ARG_SRC, mem}, {DNNL_ARG_DST, mem} // In-place
                                                                               });

                    onednn_stream().wait();
                }
                catch (const dnnl::error &e)
                {
                    LOG_ERROR("OneDNN softmax failed: status=" << e.status << " message=" << e.what());
                    return false;
                }
                return true;
            });
        }

        // ========== Floating-Point GEMM Kernel ==========

        /**
         * @brief ITensorGemm implementation for floating-point GEMM
         *
         * Supports only homogeneous floating-point type combinations:
         * - FP32 weights × FP32 activations
         * - FP16 weights × FP16 activations
         * - BF16 weights × BF16 activations
         *
         * For quantized weight GEMM, use CPUQuantisedGemmKernel instead.
         */
        class FloatingPointGemmKernel : public ITensorGemm, public CPUInvocationWorkspaceConsumer
        {
        private:
            /** @brief Distinguish disposable source bytes from retained execution bytes. */
            enum class WeightStorageRelation { BorrowedSource, DetachedCopy, RetainedFinal };

            /** @brief Restrict final-storage construction to its validating named factory. */
            struct FinalCPUStorageTag {};

            /**
             * @brief Validate an owning CPU matrix before retaining it as final storage.
             * @param tensor Fully populated FP32, FP16 or BF16 CPU tensor.
             * @throws std::invalid_argument For absent, borrowed, mapped, released,
             *         non-CPU, non-matrix or inconsistent physical storage.
             * @details Source views and mapped GGUF payloads are not final roots.
             * The tensor's original allocation lease remains its sole authority.
             */
            static void validateFinalCPUStorage(const std::shared_ptr<const TensorBase> &tensor)
            {
                if (!tensor || !tensor->home_device().is_cpu() ||
                    tensor->current_device().has_value() || !tensor->isHostAuthoritative() ||
                    tensor->is_view() || tensor->is_mmap_data() || tensor->isMapped() ||
                    tensor->transferStorageOwner() != tensor.get() || !tensor->raw_data() ||
                    tensor->shape().size() != 2u)
                    throw std::invalid_argument("Final CPU floating weights require a live owning CPU matrix");

                const size_t n = tensor->shape()[0], k = tensor->shape()[1];
                const size_t max_dimension = static_cast<size_t>(std::numeric_limits<int>::max());
                if (!n || !k || n > max_dimension || k > max_dimension ||
                    n > std::numeric_limits<size_t>::max() / k)
                    throw std::invalid_argument("Final CPU floating weight geometry is invalid");

                size_t element_bytes = 0;
                const void *native_data = nullptr;
                if (tensor->native_type() == TensorType::FP32)
                {
                    if (const auto *fp32 = dynamic_cast<const FP32Tensor *>(tensor.get()))
                    { element_bytes = sizeof(float); native_data = fp32->typed_data(); }
                }
                else if (tensor->native_type() == TensorType::FP16)
                {
                    if (const auto *fp16 = dynamic_cast<const FP16Tensor *>(tensor.get()))
                    { element_bytes = sizeof(uint16_t); native_data = fp16->typed_data(); }
                }
                else if (tensor->native_type() == TensorType::BF16)
                {
                    if (const auto *bf16 = dynamic_cast<const BF16Tensor *>(tensor.get()))
                    { element_bytes = sizeof(uint16_t); native_data = bf16->typed_data(); }
                }
                if (!element_bytes || native_data != tensor->raw_data() ||
                    n * k > std::numeric_limits<size_t>::max() / element_bytes ||
                    tensor->size_bytes() != n * k * element_bytes)
                    throw std::invalid_argument("Final CPU floating weight type and storage disagree");
            }

            /**
             * @brief Retain the caller's exact final owner without allocating weight storage.
             * @param weight_tensor Validated final CPU matrix and its original lease.
             * @param numerical_policy Immutable reduction policy.
             * @param operand_precision Immutable activation operand policy.
             */
            FloatingPointGemmKernel(FinalCPUStorageTag,
                std::shared_ptr<const TensorBase> weight_tensor,
                CPUProjectionNumericalPolicy numerical_policy,
                FloatingActivationOperandPrecision operand_precision)
                : weight_tensor_lifetime_(std::move(weight_tensor)),
                  weight_tensor_(weight_tensor_lifetime_.get()),
                  numerical_policy_(numerical_policy), operand_precision_(operand_precision),
                  storage_relation_(WeightStorageRelation::RetainedFinal)
            {
                validateFinalCPUStorage(weight_tensor_lifetime_);
                validateBoundWeight();
            }

            /**
             * @brief Copy one expert view into engine-owned execution storage.
             *
             * A prepared expert may outlive the graph-frozen loader tensor and
             * may later become a recyclable ExpertOverlay physical slot. Keeping
             * a shared pointer to a view is insufficient because the loader is
             * allowed to retire the parent's native vector after preparation.
             * This method preserves the native bytes exactly—no conversion or
             * arithmetic occurs—and returns an owning, contiguous tensor whose
             * lifetime is identical to the GEMM engine's lifetime.
             *
             * @param source Live FP32, FP16, or BF16 expert matrix.
             * @param placement Final native storage placement before copying source bytes.
             * @return Independent owning tensor containing the exact bytes.
             * @throws std::invalid_argument for null, non-matrix, unsupported,
             *         released, or internally inconsistent source storage.
             */
            static std::shared_ptr<const TensorBase>
            cloneExpertExecutionStorage(
                const std::shared_ptr<const TensorBase> &source,
                CPUWeightStoragePlacement placement)
            {
                if (!source || source->shape().size() != 2u ||
                    !source->raw_data())
                {
                    throw std::invalid_argument(
                        "Prepared floating expert requires a live 2-D source tensor");
                }

                std::shared_ptr<TensorBase> owned;
                // Allocate the final native storage before its first write;
                // tensor adoption preserves the page mapping without a copy.
                const auto copy_storage = [&]<typename T>() {
                    if (source->size_bytes() % sizeof(T) != 0)
                        throw std::invalid_argument("Floating expert byte count is not element-aligned");
                    auto storage = placement.allocate<T>(source->size_bytes() / sizeof(T));
                    std::memcpy(storage.data(), source->raw_data(), source->size_bytes());
                    return storage;
                };
                switch (source->native_type())
                {
                case TensorType::FP32:
                    owned = std::make_shared<FP32Tensor>(source->shape(), copy_storage.template operator()<float>());
                    break;
                case TensorType::FP16:
                    owned = std::make_shared<FP16Tensor>(source->shape(), copy_storage.template operator()<uint16_t>());
                    break;
                case TensorType::BF16:
                    owned = std::make_shared<BF16Tensor>(source->shape(), copy_storage.template operator()<uint16_t>());
                    break;
                default:
                    throw std::invalid_argument(
                        "Prepared floating expert supports only FP32, FP16, and BF16");
                }

                if (!owned->raw_mutable_data() ||
                    owned->size_bytes() != source->size_bytes())
                {
                    throw std::logic_error(
                        "Prepared floating expert allocation does not match source storage");
                }

                // No conversion or second copy: FP16/BF16 native bits remain exact.
                return owned;
            }

        public:
            /**
             * @brief Shared arithmetic identity for prepared expert engines.
             *
             * Keeping this compatibility name avoids duplicating an enum: the
             * quantized and floating engines consume the same typed policy.
             */
            using NumericalPolicy = CPUProjectionNumericalPolicy;

            /**
             * @brief Construct a kernel that borrows a floating-point weight tensor.
             *
             * The caller must keep `weight_tensor` alive for the complete kernel
             * lifetime. Long-lived prepared-expert registries must use the
             * shared-ownership overload below instead.
             *
             * @param weight_tensor Borrowed weight tensor (FP32, FP16, or BF16).
             * @param numerical_policy Backend-native or GPU-aligned expert arithmetic.
             * @param operand_precision Immutable Native/FP32/FP16RNE operand identity.
             */
            explicit FloatingPointGemmKernel(
                const TensorBase *weight_tensor,
                NumericalPolicy numerical_policy = NumericalPolicy::BackendNative,
                FloatingActivationOperandPrecision operand_precision = FloatingActivationOperandPrecision::Native)
                : weight_tensor_(weight_tensor),
                  numerical_policy_(numerical_policy), operand_precision_(operand_precision)
            {
                validateBoundWeight();
            }

            /**
             * @brief Construct a kernel with engine-owned expert weight bytes.
             *
             * The native bytes are copied exactly into a contiguous owning tensor.
             * This mirrors packed CPU and GPU prepared-engine semantics: once the
             * constructor returns, loader/source storage is no longer an input to
             * inference and may be reclaimed independently.
             *
             * @param weight_tensor Shared weight tensor (FP32, FP16, or BF16).
             * @param numerical_policy Backend-native or GPU-aligned expert arithmetic.
             * @param operand_precision Immutable Native/FP32/FP16RNE operand identity.
             * @param placement Final CPU storage placement, certified before the native copy.
             */
            explicit FloatingPointGemmKernel(
                std::shared_ptr<const TensorBase> weight_tensor,
                NumericalPolicy numerical_policy = NumericalPolicy::BackendNative,
                CPUWeightStoragePlacement placement = CPUWeightStoragePlacement::local(),
                FloatingActivationOperandPrecision operand_precision = FloatingActivationOperandPrecision::Native)
                : weight_tensor_lifetime_(
                      cloneExpertExecutionStorage(weight_tensor, placement)),
                  weight_tensor_(weight_tensor_lifetime_.get()),
                  numerical_policy_(numerical_policy), operand_precision_(operand_precision),
                  owned_weight_bytes_(weight_tensor_lifetime_->size_bytes()),
                  storage_relation_(WeightStorageRelation::DetachedCopy)
            {
                validateBoundWeight();
            }

            /**
             * @brief Bind one already-admitted final CPU tensor without a second weight root.
             * @param final_tensor Fully populated owning CPU matrix; views are rejected.
             * @param numerical_policy Immutable backend-native or GPU-aligned arithmetic.
             * @param operand_precision Immutable native/FP32/FP16RNE operand identity.
             * @return Engine retaining the same tensor and original allocation lease.
             * @throws std::invalid_argument For invalid storage or incompatible policy.
             * @details This tensor remains live execution storage. Source retirement
             * must discard only the bounded input window, never these final bytes.
             */
            static std::shared_ptr<FloatingPointGemmKernel> fromFinalCPUStorage(
                std::shared_ptr<const TensorBase> final_tensor,
                NumericalPolicy numerical_policy = NumericalPolicy::BackendNative,
                FloatingActivationOperandPrecision operand_precision = FloatingActivationOperandPrecision::Native)
            {
                return std::shared_ptr<FloatingPointGemmKernel>(new FloatingPointGemmKernel(
                    FinalCPUStorageTag{}, std::move(final_tensor), numerical_policy, operand_precision));
            }

            /** @return Exact retained execution tensor, shared without copying its storage. */
            const std::shared_ptr<const TensorBase> &retainedFinalWeightTensor() const noexcept
            {
                return weight_tensor_lifetime_;
            }

            ~FloatingPointGemmKernel() override = default;

            /** @return Immutable arithmetic identity retained by service aliases. */
            FloatingActivationOperandPrecision operandPrecision() const noexcept { return operand_precision_; }
            /** @return Public immutable floating activation policy used by fusion/planning. */
            FloatingActivationOperandPrecision floatingActivationOperandPrecision() const noexcept override { return operand_precision_; }


            /**
             * @brief Fork execution bindings while retaining the exact prepared tensor.
             *
             * The aliasing shared pointer pins the source engine, not a copied
             * or repacked tensor. Scratch is supplied by each invocation, never
             * retained or rebound on the serving engine. Arithmetic policy is
             * immutable and is preserved exactly.
             *
             * @param source Fully prepared CPU floating-point expert engine.
             * @throws std::invalid_argument For a missing source or tensor.
             */
            explicit FloatingPointGemmKernel(
                std::shared_ptr<const FloatingPointGemmKernel> source)
                : weight_tensor_lifetime_(source, source ? source->weight_tensor_ : nullptr),
                  weight_tensor_(weight_tensor_lifetime_.get()),
                  numerical_policy_(source ? source->numerical_policy_ : NumericalPolicy::BackendNative),
                  operand_precision_(source ? source->operand_precision_ : FloatingActivationOperandPrecision::Native),
                  storage_relation_(source ? source->storage_relation_ : WeightStorageRelation::BorrowedSource)
            {
                if (!source || !weight_tensor_)
                    throw std::invalid_argument("CPU floating execution view requires a prepared source");
                validateBoundWeight();
            }

            /**
             * @return Bound output width, or zero for an unbound diagnostic kernel.
             *
             * Preparation and workspace admission consume the same tensor
             * geometry as execution. Service views retain that tensor through
             * their source lease; they do not carry a second geometry cache.
             */
            int get_n() const override
            {
                return weight_tensor_ ? static_cast<int>(weight_tensor_->rows()) : 0;
            }

            /** @return Bound input width used to size the invocation's SwiGLU tile. */
            int get_k() const override
            {
                return weight_tensor_ ? static_cast<int>(weight_tensor_->cols()) : 0;
            }

            /**
             * @brief Require the per-column serial reduction for a mirrored output.
             * @param actual_columns Prepared physical N.
             * @param serial_columns Regular TP shard width, at most physical N.
             * @return Thread-local scope; shared prepared engines remain immutable.
             */
            std::unique_ptr<OutputPartitionEquivalenceScope>
            beginOutputPartitionEquivalenceScope(int actual_columns, int serial_columns) override
            {
                return FloatingOutputPartitionScope::begin(*this, actual_columns, serial_columns);
            }

            /** @brief Export the engine's exact live row-major CPU weights. */
            bool exportContiguousFloatingPointWeights(
                ContiguousFloatingPointWeightDescriptor &out) const override
            {
                out = {};
                if (!weight_tensor_)
                    return false;
                out = {
                    .data = weight_tensor_->raw_data(),
                    .type = weight_type_,
                    .n = get_n(),
                    .k = get_k(),
                    .bytes = weight_tensor_->size_bytes(),
                };
                return out.valid();
            }

            /** @brief Expose a retired slot's final row-major storage. */
            std::span<std::uint8_t>
            exportRetiredCPUFloatingPointStorage() noexcept override
            {
                if (!weight_tensor_)
                    return {};
                void *bytes =
                    const_cast<TensorBase *>(weight_tensor_)->raw_mutable_data();
                return bytes
                           ? std::span<std::uint8_t>(
                                 static_cast<std::uint8_t *>(bytes),
                                 weight_tensor_->size_bytes())
                           : std::span<std::uint8_t>{};
            }

            /**
             * @brief Confirm that expert preparation detached from loader bytes.
             * @return True only when preparation copied to independent storage.
             *         A retained final tensor is still the engine's live input;
             *         sharing its owner never authorizes destructive retirement.
             */
            bool canReleaseSourceWeightTensor() const override
            {
                return storage_relation_ == WeightStorageRelation::DetachedCopy;
            }

            /**
             * @return Bytes allocated by this prepared engine, without counting
             *         borrowed dense tensors or shared execution views twice.
             *
             * The authority owns admission and claims; this immutable allocation
             * geometry only verifies the constructor consumed its planned BOM.
             */
            size_t packedWeightBytes() const override
            {
                return owned_weight_bytes_;
            }

            /**
             * @brief Check device support (CPU-only for OneDNN)
             */
            bool supports_device(int device_idx) const override
            {
                return device_idx == -1; // CPU only
            }

            // IKernelSnapshotCapable interface
            KernelSnapshotInfo getKernelSnapshotInfo() const override
            {
                // Determine weight dtype from bound tensor
                KernelBufferDtype weight_dtype = KernelBufferDtype::FP32;
                if (weight_type_ == TensorType::FP16)
                    weight_dtype = KernelBufferDtype::FP16;
                else if (weight_type_ == TensorType::BF16)
                    weight_dtype = KernelBufferDtype::BF16;

                return KernelSnapshotInfo::gemm()
                    .withInput("A", "input activations [m, k]", weight_dtype)
                    .withWeight("B", "weight matrix [n, k]", weight_dtype)
                    .withOutput("C", "output matrix [m, n]", weight_dtype)
                    .withScalar("m", "batch dimension", KernelBufferDtype::INT32)
                    .withScalar("n", "output features", KernelBufferDtype::INT32)
                    .withScalar("k", "input features", KernelBufferDtype::INT32)
                    .withScalar("alpha", "output scale factor")
                    .withScalar("beta", "accumulate scale factor");
            }

            // ========== Tensor-Based Interface: multiply_tensor() ==========

            /**
             * @brief Tensor-based GEMM with runtime type checking
             *
             * Validates the activation/weight pair before dispatch.
             * Supported combinations:
             * - FP32 activation × FP32 weight
             * - FP16 activation × FP16 weight
             * - BF16 activation × BF16 weight
             * - FP32 activation × FP16/BF16 weight
             *
             * @return true on success, false if type combination not supported
             */
            bool multiply_tensor(
                const TensorBase *A, TensorBase *C,
                bool transpose_B = true,
                float alpha = 1.0f, float beta = 0.0f,
                const TensorBase *bias = nullptr,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1,
                DeviceWorkspaceManager *workspace = nullptr,
                int activation_row_offset = 0) override
            {
                (void)mpi_ctx;
                (void)device_idx;
                (void)workspace; // CPU kernel doesn't need external workspace

                if (!weight_tensor_ || !A || !C)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] Null tensor pointer");
                    return false;
                }

                const TensorType act_type = A->native_type();
                const auto &a_shape = A->shape();
                const auto &c_shape = C->shape();

                int m = static_cast<int>(a_shape[0]);
                int k = static_cast<int>(a_shape.size() > 1 ? a_shape[1] : 1);
                int n = static_cast<int>(c_shape.size() > 1 ? c_shape[1] : c_shape[0]);

                const bool mixed_fp32_activation =
                    act_type == TensorType::FP32 &&
                    (weight_type_ == TensorType::FP16 ||
                     weight_type_ == TensorType::BF16);
                if (act_type != weight_type_ && !mixed_fp32_activation)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] Unsupported activation/weight pair: activation="
                              << static_cast<int>(act_type)
                              << " weight=" << static_cast<int>(weight_type_));
                    return false;
                }

                if(const auto *work=currentProjectionRowWork(m)) {
                    if(m!=1)
                        throw std::invalid_argument("Selected floating decode rows require explicit grouped decode arithmetic");
                    if(!work->resolveHost().contains(0))return true;
                }

                // Extract bias pointer (FP32 fused bias only for now)
                const float *bias_ptr = bias ? bias->data() : nullptr;

                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return executeHalfOperands(A, C, m, n, k, transpose_B, alpha, beta, bias, activation_row_offset);

                const size_t row_offset = static_cast<size_t>(activation_row_offset) * k;

                switch (weight_type_)
                {
                case TensorType::FP32:
                {
                    const float *A_data = A->data() + row_offset;
                    float *C_data = C->mutable_data();
                    const float *B_data = weight_tensor_->data();
                    if (numerical_policy_ == NumericalPolicy::GPUAlignedExpert)
                    {
                        if (!transpose_B)
                        {
                            LOG_ERROR("[FloatingPointGemmKernel] GPU-aligned floating experts require row-major transposed weights");
                            return false;
                        }
                        return run_gpu_aligned_expert_fp32_matmul<
                            TensorType::FP32>(
                            A_data,
                            B_data,
                            C_data,
                            m,
                            n,
                            k,
                            alpha,
                            beta,
                            bias_ptr);
                    }
                    // A replicated head must not let a changed physical N pick
                    // another oneDNN reduction. Keep the serial per-column tree.
                    if (FloatingOutputPartitionScope::requiresFixedColumns(*this, n))
                        return run_fp32_skinny_matmul(
                            A_data, B_data, C_data, m, n, k, transpose_B, alpha, beta, bias_ptr);
                    // OneDNN FP32 matmul supports fused bias natively.
                    return run_onednn_fp32_matmul(A_data, B_data, C_data, m, n, k, transpose_B, alpha, beta, bias_ptr);
                }

                case TensorType::FP16:
                {
                    const auto *B_fp16 = dynamic_cast<const FP16Tensor *>(weight_tensor_);
                    if (!B_fp16)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Failed to cast FP16 weights");
                        return false;
                    }
                    float *C_data = C->mutable_data();
                    if (bias_ptr)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Bias is unsupported for FP16 weights");
                        return false;
                    }
                    if (mixed_fp32_activation)
                    {
                        if (numerical_policy_ == NumericalPolicy::GPUAlignedExpert)
                        {
                            if (!transpose_B)
                            {
                                LOG_ERROR("[FloatingPointGemmKernel] GPU-aligned floating experts require row-major transposed weights");
                                return false;
                            }
                            return run_gpu_aligned_expert_fp32_matmul<
                                TensorType::FP16>(
                                A->data() + row_offset,
                                B_fp16->typed_data(),
                                C_data,
                                m,
                                n,
                                k,
                                alpha,
                                beta);
                        }
#if defined(__AVX512F__) && defined(__AVX512BW__)
                        if (activeISALevel() >= ISALevel::AVX512 && m >= 16 && transpose_B &&
                            alpha == 1.0f && beta == 0.0f &&
                            !FloatingOutputPartitionScope::requiresFixedColumns(*this, n) &&
                            !cpuFloatingProjectionRows(m))
                        {
                            const bf16_avx512::BlockedFP16BF16ProjectionDesc desc{
                                B_fp16->typed_data(), C_data, n, 0, 0};
                            if (bf16_avx512::run_fp32x16_blocked_bundle_prefill_avx512<TensorType::FP16>(
                                    A->data() + row_offset, &desc, 1, m, k))
                                return true;
                        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
                        if (activeISALevel() == ISALevel::AVX2 && m >= 16 && transpose_B &&
                            alpha == 1.0f && beta == 0.0f &&
                            !FloatingOutputPartitionScope::requiresFixedColumns(*this, n) &&
                            !cpuFloatingProjectionRows(m))
                        {
                            const bf16_avx2::BlockedFP16BF16ProjectionDescAVX2 desc{
                                B_fp16->typed_data(), C_data, n, 0, 0};
                            if (bf16_avx2::run_fp32x16_blocked_bundle_prefill_avx2<TensorType::FP16>(
                                    A->data() + row_offset, &desc, 1, m, k))
                                return true;
                        }
#endif
                        return run_fp32xfp16_skinny_matmul(
                            A->data() + row_offset,
                            B_fp16->typed_data(),
                            C_data,
                            m,
                            n,
                            k,
                            transpose_B,
                            alpha,
                            beta);
                    }
                    const auto *A_fp16 =
                        dynamic_cast<const FP16Tensor *>(A);
                    if (!A_fp16)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Failed to cast FP16 activations");
                        return false;
                    }
                    return run_onednn_fp16_matmul(
                        A_fp16->typed_data() + row_offset,
                        B_fp16->typed_data(),
                        C_data,
                        m,
                        n,
                        k,
                        transpose_B,
                        alpha,
                        beta);
                }

                case TensorType::BF16:
                {
                    const auto *B_bf16 = dynamic_cast<const BF16Tensor *>(weight_tensor_);
                    if (!B_bf16)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Failed to cast BF16 weights");
                        return false;
                    }
                    float *C_data = C->mutable_data();
                    if (bias_ptr)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Bias is unsupported for BF16 weights");
                        return false;
                    }
                    if (mixed_fp32_activation)
                    {
                        if (numerical_policy_ == NumericalPolicy::GPUAlignedExpert)
                        {
                            if (!transpose_B)
                            {
                                LOG_ERROR("[FloatingPointGemmKernel] GPU-aligned floating experts require row-major transposed weights");
                                return false;
                            }
                            return run_gpu_aligned_expert_fp32_matmul<
                                TensorType::BF16>(
                                A->data() + row_offset,
                                B_bf16->typed_data(),
                                C_data,
                                m,
                                n,
                                k,
                                alpha,
                                beta);
                        }
#if defined(__AVX512F__) && defined(__AVX512BW__)
                        if (activeISALevel() >= ISALevel::AVX512 && m >= 16 && transpose_B &&
                            alpha == 1.0f && beta == 0.0f &&
                            !FloatingOutputPartitionScope::requiresFixedColumns(*this, n) &&
                            !cpuFloatingProjectionRows(m))
                        {
                            const bf16_avx512::BlockedFP16BF16ProjectionDesc desc{
                                B_bf16->typed_data(), C_data, n, 0, 0};
                            if (bf16_avx512::run_fp32x16_blocked_bundle_prefill_avx512<TensorType::BF16>(
                                    A->data() + row_offset, &desc, 1, m, k))
                                return true;
                        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
                        if (activeISALevel() == ISALevel::AVX2 && m >= 16 && transpose_B &&
                            alpha == 1.0f && beta == 0.0f &&
                            !FloatingOutputPartitionScope::requiresFixedColumns(*this, n) &&
                            !cpuFloatingProjectionRows(m))
                        {
                            const bf16_avx2::BlockedFP16BF16ProjectionDescAVX2 desc{
                                B_bf16->typed_data(), C_data, n, 0, 0};
                            if (bf16_avx2::run_fp32x16_blocked_bundle_prefill_avx2<TensorType::BF16>(
                                    A->data() + row_offset, &desc, 1, m, k))
                                return true;
                        }
#endif
                        return run_fp32xbf16_skinny_matmul(
                            A->data() + row_offset,
                            B_bf16->typed_data(),
                            C_data,
                            m,
                            n,
                            k,
                            transpose_B,
                            alpha,
                            beta);
                    }
                    const auto *A_bf16 =
                        dynamic_cast<const BF16Tensor *>(A);
                    if (!A_bf16)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Failed to cast BF16 activations");
                        return false;
                    }
                    return run_onednn_bf16_matmul(
                        A_bf16->typed_data() + row_offset,
                        B_bf16->typed_data(),
                        C_data,
                        m,
                        n,
                        k,
                        transpose_B,
                        alpha,
                        beta);
                }

                default:
                    LOG_ERROR("[FloatingPointGemmKernel] Unsupported weight type: " << static_cast<int>(weight_type_));
                    return false;
                }
            }

            /**
             * @brief Tensor-based GEMM with explicit dimensions
             *
             * This overload uses caller-provided m, n, k instead of inferring from tensor shapes.
             * Essential for pre-allocated buffers where tensor shape > actual data size.
             *
             * @param A Input activations tensor [>=m, >=k]
             * @param C Output tensor [>=m, >=n]
             * @param m Number of rows to process
             * @param n Number of output columns
             * @param k Number of input columns
             * @param transpose_B Whether B is transposed (typical: true for weights)
             * @param alpha Scale factor
             * @param beta Accumulate factor
             * @param bias Optional bias tensor [n] to add after GEMM (nullptr = no bias)
             * @param mpi_ctx MPI context
             * @param device_idx Device index
             *
             * @return true on success
             */
            bool multiply_tensor(
                const TensorBase *A, TensorBase *C,
                int m, int n, int k,
                bool transpose_B = true,
                float alpha = 1.0f, float beta = 0.0f,
                const TensorBase *bias = nullptr,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1,
                DeviceWorkspaceManager *workspace = nullptr,
                int activation_row_offset = 0) override
            {
                (void)mpi_ctx;
                (void)device_idx;
                (void)workspace; // CPU kernel doesn't need external workspace

                if (!weight_tensor_ || !A || !C)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] Null tensor pointer");
                    return false;
                }

                const TensorType act_type = A->native_type();

                const bool mixed_fp32_activation =
                    act_type == TensorType::FP32 &&
                    (weight_type_ == TensorType::FP16 ||
                     weight_type_ == TensorType::BF16);
                if (act_type != weight_type_ && !mixed_fp32_activation)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] Unsupported activation/weight pair: activation="
                              << static_cast<int>(act_type)
                              << " weight=" << static_cast<int>(weight_type_));
                    return false;
                }

                if(const auto *work=currentProjectionRowWork(m)) {
                    if(m!=1)
                        throw std::invalid_argument("Selected floating decode rows require explicit grouped decode arithmetic");
                    if(!work->resolveHost().contains(0))return true;
                }

                // Extract bias pointer (FP32 fused bias only for now)
                const float *bias_ptr = bias ? bias->data() : nullptr;

                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return executeHalfOperands(A, C, m, n, k, transpose_B, alpha, beta, bias, activation_row_offset);

                const size_t row_offset = static_cast<size_t>(activation_row_offset) * k;

                switch (weight_type_)
                {
                case TensorType::FP32:
                {
                    const float *A_data = A->data() + row_offset;
                    float *C_data = C->mutable_data();
                    const float *B_data = weight_tensor_->data();
                    if (numerical_policy_ == NumericalPolicy::GPUAlignedExpert)
                    {
                        if (!transpose_B)
                        {
                            LOG_ERROR("[FloatingPointGemmKernel] GPU-aligned floating experts require row-major transposed weights");
                            return false;
                        }
                        return run_gpu_aligned_expert_fp32_matmul<
                            TensorType::FP32>(
                            A_data,
                            B_data,
                            C_data,
                            m,
                            n,
                            k,
                            alpha,
                            beta,
                            bias_ptr);
                    }
                    // A replicated head must not let a changed physical N pick
                    // another oneDNN reduction. Keep the serial per-column tree.
                    if (FloatingOutputPartitionScope::requiresFixedColumns(*this, n))
                        return run_fp32_skinny_matmul(
                            A_data, B_data, C_data, m, n, k, transpose_B, alpha, beta, bias_ptr);
                    // OneDNN FP32 matmul supports fused bias natively.
                    return run_onednn_fp32_matmul(A_data, B_data, C_data, m, n, k, transpose_B, alpha, beta, bias_ptr);
                }

                case TensorType::FP16:
                {
                    const auto *B_fp16 = dynamic_cast<const FP16Tensor *>(weight_tensor_);
                    if (!B_fp16)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Failed to cast FP16 weights");
                        return false;
                    }
                    float *C_data = C->mutable_data();
                    if (bias_ptr)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Bias is unsupported for FP16 weights");
                        return false;
                    }
                    if (mixed_fp32_activation)
                    {
                        if (numerical_policy_ == NumericalPolicy::GPUAlignedExpert)
                        {
                            if (!transpose_B)
                            {
                                LOG_ERROR("[FloatingPointGemmKernel] GPU-aligned floating experts require row-major transposed weights");
                                return false;
                            }
                            return run_gpu_aligned_expert_fp32_matmul<
                                TensorType::FP16>(
                                A->data() + row_offset,
                                B_fp16->typed_data(),
                                C_data,
                                m,
                                n,
                                k,
                                alpha,
                                beta);
                        }
#if defined(__AVX512F__) && defined(__AVX512BW__)
                        if (activeISALevel() >= ISALevel::AVX512 && m >= 16 && transpose_B &&
                            alpha == 1.0f && beta == 0.0f &&
                            !FloatingOutputPartitionScope::requiresFixedColumns(*this, n) &&
                            !cpuFloatingProjectionRows(m))
                        {
                            const bf16_avx512::BlockedFP16BF16ProjectionDesc desc{
                                B_fp16->typed_data(), C_data, n, 0, 0};
                            if (bf16_avx512::run_fp32x16_blocked_bundle_prefill_avx512<TensorType::FP16>(
                                    A->data() + row_offset, &desc, 1, m, k))
                                return true;
                        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
                        if (activeISALevel() == ISALevel::AVX2 && m >= 16 && transpose_B &&
                            alpha == 1.0f && beta == 0.0f &&
                            !FloatingOutputPartitionScope::requiresFixedColumns(*this, n) &&
                            !cpuFloatingProjectionRows(m))
                        {
                            const bf16_avx2::BlockedFP16BF16ProjectionDescAVX2 desc{
                                B_fp16->typed_data(), C_data, n, 0, 0};
                            if (bf16_avx2::run_fp32x16_blocked_bundle_prefill_avx2<TensorType::FP16>(
                                    A->data() + row_offset, &desc, 1, m, k))
                                return true;
                        }
#endif
                        return run_fp32xfp16_skinny_matmul(
                            A->data() + row_offset,
                            B_fp16->typed_data(),
                            C_data,
                            m,
                            n,
                            k,
                            transpose_B,
                            alpha,
                            beta);
                    }
                    const auto *A_fp16 =
                        dynamic_cast<const FP16Tensor *>(A);
                    if (!A_fp16)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Failed to cast FP16 activations");
                        return false;
                    }
                    return run_onednn_fp16_matmul(
                        A_fp16->typed_data() + row_offset,
                        B_fp16->typed_data(),
                        C_data,
                        m,
                        n,
                        k,
                        transpose_B,
                        alpha,
                        beta);
                }

                case TensorType::BF16:
                {
                    const auto *B_bf16 = dynamic_cast<const BF16Tensor *>(weight_tensor_);
                    if (!B_bf16)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Failed to cast BF16 weights");
                        return false;
                    }
                    float *C_data = C->mutable_data();
                    if (bias_ptr)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Bias is unsupported for BF16 weights");
                        return false;
                    }
                    if (mixed_fp32_activation)
                    {
                        if (numerical_policy_ == NumericalPolicy::GPUAlignedExpert)
                        {
                            if (!transpose_B)
                            {
                                LOG_ERROR("[FloatingPointGemmKernel] GPU-aligned floating experts require row-major transposed weights");
                                return false;
                            }
                            return run_gpu_aligned_expert_fp32_matmul<
                                TensorType::BF16>(
                                A->data() + row_offset,
                                B_bf16->typed_data(),
                                C_data,
                                m,
                                n,
                                k,
                                alpha,
                                beta);
                        }
#if defined(__AVX512F__) && defined(__AVX512BW__)
                        if (activeISALevel() >= ISALevel::AVX512 && m >= 16 && transpose_B &&
                            alpha == 1.0f && beta == 0.0f &&
                            !FloatingOutputPartitionScope::requiresFixedColumns(*this, n) &&
                            !cpuFloatingProjectionRows(m))
                        {
                            const bf16_avx512::BlockedFP16BF16ProjectionDesc desc{
                                B_bf16->typed_data(), C_data, n, 0, 0};
                            if (bf16_avx512::run_fp32x16_blocked_bundle_prefill_avx512<TensorType::BF16>(
                                    A->data() + row_offset, &desc, 1, m, k))
                                return true;
                        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
                        if (activeISALevel() == ISALevel::AVX2 && m >= 16 && transpose_B &&
                            alpha == 1.0f && beta == 0.0f &&
                            !FloatingOutputPartitionScope::requiresFixedColumns(*this, n) &&
                            !cpuFloatingProjectionRows(m))
                        {
                            const bf16_avx2::BlockedFP16BF16ProjectionDescAVX2 desc{
                                B_bf16->typed_data(), C_data, n, 0, 0};
                            if (bf16_avx2::run_fp32x16_blocked_bundle_prefill_avx2<TensorType::BF16>(
                                    A->data() + row_offset, &desc, 1, m, k))
                                return true;
                        }
#endif
                        return run_fp32xbf16_skinny_matmul(
                            A->data() + row_offset,
                            B_bf16->typed_data(),
                            C_data,
                            m,
                            n,
                            k,
                            transpose_B,
                            alpha,
                            beta);
                    }
                    const auto *A_bf16 =
                        dynamic_cast<const BF16Tensor *>(A);
                    if (!A_bf16)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Failed to cast BF16 activations");
                        return false;
                    }
                    return run_onednn_bf16_matmul(
                        A_bf16->typed_data() + row_offset,
                        B_bf16->typed_data(),
                        C_data,
                        m,
                        n,
                        k,
                        transpose_B,
                        alpha,
                        beta);
                }

                default:
                    LOG_ERROR("[FloatingPointGemmKernel] Unsupported weight type: " << static_cast<int>(weight_type_));
                    return false;
                }
            }

            /**
             * @brief Execute the ordinary CPU floating-point SwiGLU/down path.
             *
             * Shared experts produce FP32 gate and up activations regardless of
             * the stored down-projection format. The generic ITensorGemm
             * fallback cannot express that mixed-input contract, so returning
             * false here used to make every ordinary FP32 shared-expert stage
             * fail after fallbacks were correctly removed from the stage.
             *
             * The implementation materializes one admitted invocation-owned SwiGLU
             * tile and then dispatches the down projection by weight format.
             * M=1 uses the skinny kernel used by serial decode. FP32 M>1 uses
             * oneDNN's matrix path, while FP16/BF16 retain the mixed-input
             * skinny kernels because their activation rows remain FP32.
             */
            bool multiply_tensor_with_fused_swiglu(
                const TensorBase *gate,
                const TensorBase *up,
                TensorBase *output,
                int m, int n, int k,
                float alpha = 1.0f, float beta = 0.0f,
                DeviceWorkspaceManager *workspace = nullptr) override
            {
                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return false; // Explicit half operands are linear-projection engines, not attention/shared-SwiGLU policies.

                (void)workspace;
                if (!weight_tensor_ || !gate || !up || !output ||
                    m <= 0 || n <= 0 || k <= 0)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] fused SwiGLU rejected invalid tensors or shape"
                              << " weight=" << (weight_tensor_ != nullptr)
                              << " gate=" << (gate != nullptr)
                              << " up=" << (up != nullptr)
                              << " output=" << (output != nullptr)
                              << " m=" << m << " n=" << n << " k=" << k);
                    return false;
                }
                if (gate->native_type() != TensorType::FP32 ||
                    up->native_type() != TensorType::FP32 ||
                    output->native_type() != TensorType::FP32)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] fused SwiGLU requires FP32 gate, up, and output tensors");
                    return false;
                }

                const size_t input_elements =
                    static_cast<size_t>(m) * static_cast<size_t>(k);
                const size_t output_elements =
                    static_cast<size_t>(m) * static_cast<size_t>(n);
                if (gate->numel() < input_elements ||
                    up->numel() < input_elements ||
                    output->numel() < output_elements)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] fused SwiGLU tensor capacity mismatch");
                    return false;
                }

                const float *gate_data = gate->data();
                const float *up_data = up->data();
                float *out_data = output->mutable_data();
                if (!gate_data || !up_data || !out_data)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] fused SwiGLU requires host-visible tensors");
                    return false;
                }

                auto swiglu_scratch = CPUInvocationWorkspace::require<float>(
                    workspace, kCPUSwiGLUInput, input_elements);
                if (numerical_policy_ == NumericalPolicy::GPUAlignedExpert)
                {
                    /*
                     * Materialize each SwiGLU word once through the exact
                     * CPU/CUDA/ROCm polynomial. GPU output blocks recompute
                     * this pure value independently, so reuse changes cost but
                     * not the published arithmetic program.
                     */
                    if (::llaminar::v2::inLexicalWorkshare() || (m > 1 && input_elements >= 4096u))
                    {
                        float *const sw_dst = swiglu_scratch.data();
                        auto sw_work = [=]()
                        {
#pragma omp for schedule(static)
                            for (std::size_t index = 0; index < input_elements; ++index)
                            {
                                sw_dst[index] =
                                    floating_expert_numerical_contract::swigluValue(
                                        gate_data[index], up_data[index]);
                            }
                        };
                        OMP_WORKSHARE_REGION(sw_work);
                    }
                    else
                    {
                        for (std::size_t index = 0; index < input_elements; ++index)
                        {
                            swiglu_scratch[index] =
                                floating_expert_numerical_contract::swigluValue(
                                    gate_data[index], up_data[index]);
                        }
                    }
                    return runGPUAlignedExpertDownProjection(
                        swiglu_scratch.data(),
                        out_data,
                        m,
                        n,
                        k,
                        alpha,
                        beta);
                }
#if defined(__AVX512F__) && defined(__AVX512BW__)
                if ((weight_type_ == TensorType::BF16 || weight_type_ == TensorType::FP16) &&
                    activeISALevel() >= ISALevel::AVX512 && m >= 16 && n >= 32 &&
                    alpha == 1.0f && beta == 0.0f && !omp_in_parallel() &&
                    !FloatingOutputPartitionScope::requiresFixedColumns(*this, n) &&
                    !cpuFloatingProjectionRows(m))
                {
                    if (weight_type_ == TensorType::BF16)
                    {
                        const auto *weights = dynamic_cast<const BF16Tensor *>(weight_tensor_);
                        if (weights && bf16_avx512::run_fp32x16_blocked_swiglu_down_prefill_avx512<TensorType::BF16>(
                                           gate_data, up_data, weights->typed_data(), out_data, m, n, k))
                            return true;
                    }
                    else
                    {
                        const auto *weights = dynamic_cast<const FP16Tensor *>(weight_tensor_);
                        if (weights && bf16_avx512::run_fp32x16_blocked_swiglu_down_prefill_avx512<TensorType::FP16>(
                                           gate_data, up_data, weights->typed_data(), out_data, m, n, k))
                            return true;
                    }
                }
#endif
                if (m == 1 && !::llaminar::v2::inLexicalWorkshare())
                {
                    primitives::compute_swiglu_serial(
                        gate_data,
                        up_data,
                        swiglu_scratch.data(),
                        static_cast<int>(input_elements));
                }
                else
                {
                    primitives::compute_swiglu(
                        gate_data,
                        up_data,
                        swiglu_scratch.data(),
                        static_cast<int>(input_elements));
                }

                switch (weight_type_)
                {
                case TensorType::FP32:
                    if (m == 1)
                    {
                        return run_fp32_skinny_matmul(
                            swiglu_scratch.data(),
                            weight_tensor_->data(),
                            out_data,
                            m,
                            n,
                            k,
                            /*transpose_B=*/true,
                            alpha,
                            beta,
                            nullptr);
                    }
                    return run_onednn_fp32_matmul(
                        swiglu_scratch.data(),
                        weight_tensor_->data(),
                        out_data,
                        m,
                        n,
                        k,
                        /*transpose_B=*/true,
                        alpha,
                        beta,
                        nullptr);

                case TensorType::FP16:
                {
                    const auto *weights =
                        dynamic_cast<const FP16Tensor *>(weight_tensor_);
#if defined(__AVX2__) && defined(__FMA__)
                    if (weights && activeISALevel() == ISALevel::AVX2 && m >= 16 &&
                        alpha == 1.0f && beta == 0.0f &&
                        !FloatingOutputPartitionScope::requiresFixedColumns(*this, n) &&
                        !cpuFloatingProjectionRows(m))
                    {
                        const bf16_avx2::BlockedFP16BF16ProjectionDescAVX2 desc{
                            weights->typed_data(), out_data, n, 0, 0};
                        if (bf16_avx2::run_fp32x16_blocked_bundle_prefill_avx2<TensorType::FP16>(
                                swiglu_scratch.data(), &desc, 1, m, k))
                            return true;
                    }
#endif
                    return weights && run_fp32xfp16_skinny_matmul(
                                          swiglu_scratch.data(),
                                          weights->typed_data(),
                                          out_data,
                                          m,
                                          n,
                                          k,
                                          /*transpose_B=*/true,
                                          alpha,
                                          beta);
                }

                case TensorType::BF16:
                {
                    const auto *weights =
                        dynamic_cast<const BF16Tensor *>(weight_tensor_);
#if defined(__AVX2__) && defined(__FMA__)
                    if (weights && activeISALevel() == ISALevel::AVX2 && m >= 16 &&
                        alpha == 1.0f && beta == 0.0f &&
                        !FloatingOutputPartitionScope::requiresFixedColumns(*this, n) &&
                        !cpuFloatingProjectionRows(m))
                    {
                        const bf16_avx2::BlockedFP16BF16ProjectionDescAVX2 desc{
                            weights->typed_data(), out_data, n, 0, 0};
                        if (bf16_avx2::run_fp32x16_blocked_bundle_prefill_avx2<TensorType::BF16>(
                                swiglu_scratch.data(), &desc, 1, m, k))
                            return true;
                    }
#endif
                    return weights && run_fp32xbf16_skinny_matmul(
                                          swiglu_scratch.data(),
                                          weights->typed_data(),
                                          out_data,
                                          m,
                                          n,
                                          k,
                                          /*transpose_B=*/true,
                                          alpha,
                                          beta);
                }

                default:
                    LOG_ERROR("[FloatingPointGemmKernel] fused SwiGLU unsupported weight type "
                              << static_cast<int>(weight_type_));
                    return false;
                }
            }

            /**
             * @brief Grouped verifier SwiGLU + FP32 down projection.
             *
             * The verifier graph may carry an arbitrary runtime-M candidate batch, but state
             * publication must remain equivalent to serial decode.  This path
             * computes all SwiGLU rows with the shared CPU primitive, then uses
             * run_fp32_skinny_matmul(): work is parallelized over rows/columns
             * while each dot product walks K in the same order as one-token
             * decode.  It is therefore grouped, but not a hidden row replay.
             */
            bool multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                const TensorBase *gate,
                const TensorBase *up,
                TensorBase *output,
                int m, int n, int k,
                float alpha = 1.0f, float beta = 0.0f,
                DeviceWorkspaceManager *workspace = nullptr) override
            {
                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return false; // Explicit half operands are linear-projection engines, not attention/shared-SwiGLU policies.

                (void)workspace;
                if (!weight_tensor_ || !gate || !up || !output ||
                    m < 1 || n <= 0 || k <= 0)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] grouped verifier SwiGLU rejected: weight="
                              << (weight_tensor_ != nullptr)
                              << " gate=" << (gate != nullptr)
                              << " up=" << (up != nullptr)
                              << " output=" << (output != nullptr)
                              << " m=" << m << " n=" << n << " k=" << k);
                    return false;
                }
                if (alpha != 1.0f || beta != 0.0f)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] grouped verifier SwiGLU only supports alpha=1,beta=0; got alpha="
                              << alpha << " beta=" << beta);
                    return false;
                }
                if (gate->native_type() != TensorType::FP32 ||
                    up->native_type() != TensorType::FP32)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] grouped verifier SwiGLU requires FP32 gate/up tensors");
                    return false;
                }
                if (output->native_type() != TensorType::FP32)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] grouped verifier SwiGLU output must be FP32");
                    return false;
                }

                const float *gate_data = gate->data();
                const float *up_data = up->data();
                float *out_data = output->mutable_data();
                if (!gate_data || !up_data || !out_data)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] grouped verifier SwiGLU requires host-visible FP32 tensors");
                    return false;
                }

                const size_t elements =
                    static_cast<size_t>(m) * static_cast<size_t>(k);
                auto swiglu_scratch = CPUInvocationWorkspace::require<float>(
                    workspace, kCPUSwiGLUInput, elements);
                const bool perf_enabled =
                    PerfStatsCollector::isDomainEnabled("kernel");
                auto perf_start = perf_enabled ? PerfStatsCollector::Clock::now()
                                               : PerfStatsCollector::Clock::time_point{};
                if (numerical_policy_ == NumericalPolicy::GPUAlignedExpert)
                {
                    for (std::size_t index = 0; index < elements; ++index)
                    {
                        swiglu_scratch[index] =
                            floating_expert_numerical_contract::swigluValue(
                                gate_data[index], up_data[index]);
                    }
                }
                else
                {
                    primitives::compute_swiglu(
                        gate_data,
                        up_data,
                        swiglu_scratch.data(),
                        static_cast<int>(elements));
                }
                recordVerifierTiming(
                    "cpu_fp32_verifier_swiglu_compute",
                    perf_start,
                    m,
                    n,
                    k,
                    1);

                perf_start = perf_enabled ? PerfStatsCollector::Clock::now()
                                          : PerfStatsCollector::Clock::time_point{};
                bool down_ok = false;
                const char *dtype_tag = "fp32";
                if (numerical_policy_ == NumericalPolicy::GPUAlignedExpert)
                {
                    down_ok = runGPUAlignedExpertDownProjection(
                        swiglu_scratch.data(),
                        out_data,
                        m,
                        n,
                        k,
                        alpha,
                        beta);
                    if (weight_type_ == TensorType::FP16)
                        dtype_tag = "fp16";
                    else if (weight_type_ == TensorType::BF16)
                        dtype_tag = "bf16";
                }
                else if (weight_type_ == TensorType::FP32)
                {
                    down_ok = run_fp32_skinny_matmul(
                        swiglu_scratch.data(),
                        weight_tensor_->data(),
                        out_data,
                        m,
                        n,
                        k,
                        /*transpose_B=*/true,
                        alpha,
                        beta,
                        nullptr);
                }
                else if (weight_type_ == TensorType::FP16)
                {
                    const auto *weights_fp16 = dynamic_cast<const FP16Tensor *>(weight_tensor_);
                    dtype_tag = "fp16";
                    down_ok = weights_fp16 && run_fp32xfp16_skinny_matmul(
                                                 swiglu_scratch.data(),
                                                 weights_fp16->typed_data(),
                                                 out_data,
                                                 m,
                                                 n,
                                                 k,
                                                 /*transpose_B=*/true,
                                                 alpha,
                                                 beta);
                }
                else if (weight_type_ == TensorType::BF16)
                {
                    const auto *weights_bf16 = dynamic_cast<const BF16Tensor *>(weight_tensor_);
                    dtype_tag = "bf16";
                    down_ok = weights_bf16 && run_fp32xbf16_skinny_matmul(
                                                 swiglu_scratch.data(),
                                                 weights_bf16->typed_data(),
                                                 out_data,
                                                 m,
                                                 n,
                                                 k,
                                                 /*transpose_B=*/true,
                                                 alpha,
                                                 beta,
                                                 /*selection=*/nullptr,
                                                 /*decode_equivalent=*/true);
                }

                if (!down_ok)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] grouped verifier SwiGLU down projection failed dtype="
                              << dtype_tag);
                    return false;
                }
                recordVerifierTiming(
                    "cpu_fp32_verifier_swiglu_down_matmul",
                    perf_start,
                    m,
                    n,
                    k,
                    1);

                if (PerfStatsCollector::isDomainEnabled("kernel"))
                {
                    PerfStatsCollector::addCounter(
                        "kernel",
                        "cpu_floating_grouped_verifier_swiglu_down_calls",
                        1.0,
                        "gemm",
                        "cpu",
                        PerfStatsCollector::Tags{
                            {"dtype", dtype_tag},
                            {"m", std::to_string(m)},
                            {"n", std::to_string(n)},
                            {"k", std::to_string(k)}});
                    if (weight_type_ == TensorType::FP32)
                    {
                        PerfStatsCollector::addCounter(
                            "kernel",
                            "cpu_fp32_grouped_verifier_swiglu_down_calls",
                            1.0,
                            "gemm",
                            "cpu",
                            PerfStatsCollector::Tags{
                                {"m", std::to_string(m)},
                                {"n", std::to_string(n)},
                                {"k", std::to_string(k)}});
                    }
                }
                return true;
            }

            /**
             * @brief Report the first-class CPU floating projection-bundle path.
             *
             * Floating projections do not share activation quantization, but the
             * bundle still owns validation and execution as one typed operation.
             * This prevents stages from rebuilding a failed bundle through the
             * polymorphic single-projection entry point.
             */
            bool supports_fused_projection() const override { return true; }

            /**
             * @brief Execute a homogeneous floating-point projection bundle.
             *
             * Every descriptor is authenticated before the first output is
             * touched. Backend-native engines invoke the format-specific CPU
             * primitive directly. GPU-aligned expert engines instead execute the
             * shared 256-lane CPU/CUDA/ROCm numerical contract; bundle fusion
             * must not erase the placement-invariant policy carried by each
             * prepared engine.
             *
             * @param input Shared activation matrix with shape at least `[m,k]`.
             * @param projections Homogeneous FP32, FP16, or BF16 projections.
             * @param m Runtime row count.
             * @param k Shared reduction width.
             * @param mpi_ctx Unused for this rank-local CPU implementation.
             * @param workspace Unused because oneDNN owns its internal scratch.
             * @return true only after every projection completed successfully.
             */
            bool multiply_fused_tensor(
                const TensorBase *input,
                const std::vector<TensorProjectionDesc> &projections,
                int m,
                int k,
                const IMPIContext *mpi_ctx = nullptr,
                DeviceWorkspaceManager *workspace = nullptr) override
            {
                for (const auto &projection : projections)
                    if (projection.original_output_slice)
                        throw std::invalid_argument("Floating fused original-output-slice arithmetic is not implemented; ordinary BLAS must not be replaced by verifier arithmetic");

                for (const auto &projection : projections)
                {
                    const auto *engine = dynamic_cast<const FloatingPointGemmKernel *>(projection.kernel);
                    if (!engine || engine->operand_precision_ != operand_precision_)
                        return false; // Reject the entire mixed transaction before any output write.
                }
                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return executeHalfBundle(input, projections, m, k);

                (void)mpi_ctx;
                (void)workspace;

                // Mirrored outputs use the same per-column primitive as the
                // verifier, even during a multi-row ordinary prefill call.
                if (std::any_of(projections.begin(), projections.end(), [](const auto &projection) {
                        return projection.kernel && FloatingOutputPartitionScope::requiresFixedColumns(
                            *projection.kernel, projection.n);
                    }))
                    return multiply_fused_verifier_rows_decode_equivalent(
                        input, projections, m, k, mpi_ctx, workspace);

                const bool mixed_fp32_activation =
                    input && input->native_type() == TensorType::FP32 &&
                    (weight_type_ == TensorType::FP16 ||
                     weight_type_ == TensorType::BF16);
                if (!weight_tensor_ || !input || projections.empty() ||
                    m <= 0 || k <= 0 ||
                    (input->native_type() != weight_type_ &&
                     !mixed_fp32_activation) ||
                    (numerical_policy_ == NumericalPolicy::GPUAlignedExpert &&
                     input->native_type() != TensorType::FP32) ||
                    input->numel() < static_cast<size_t>(m) * k)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] Invalid fused projection bundle"
                              << " activation="
                              << (input
                                      ? static_cast<int>(input->native_type())
                                      : -1)
                              << " weight="
                              << static_cast<int>(weight_type_)
                              << " m=" << m << " k=" << k
                              << " projections=" << projections.size());
                    return false;
                }

                // Validate the complete transaction before any projection writes.
                for (size_t index = 0; index < projections.size(); ++index)
                {
                    const auto &projection = projections[index];
                    const auto *kernel =
                        dynamic_cast<const FloatingPointGemmKernel *>(
                            projection.kernel);
                    if (!kernel || !kernel->weight_tensor_ ||
                        kernel->weight_type_ != weight_type_ ||
                        kernel->numerical_policy_ != numerical_policy_ ||
                        !projection.output || projection.n <= 0 ||
                        projection.output->native_type() != TensorType::FP32 ||
                        projection.output->numel() <
                            static_cast<size_t>(m) * projection.n ||
                        (projection.bias &&
                         (weight_type_ != TensorType::FP32 ||
                          projection.bias->native_type() != TensorType::FP32 ||
                          projection.bias->numel() <
                              static_cast<size_t>(projection.n))))
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Fused projection contract "
                                  "mismatch at descriptor " << index);
                        return false;
                    }
                }

                if (weight_type_ == TensorType::FP32 &&
                    numerical_policy_ == NumericalPolicy::BackendNative &&
                    projections.size() >= 2 &&
                    projections.size() <= static_cast<size_t>(kSkinnyFP32MaxPooledMembers) &&
                    std::all_of(projections.begin(), projections.end(), [m](const auto &projection) {
                        return fp32MatmulUsesSkinnyPrimitive(m, projection.n, /*transpose_B=*/true);
                    }))
                {
                    // Every member would take run_fp32_skinny_matmul through
                    // run_onednn_fp32_matmul. Run them as one pooled workshare:
                    // one team fork per fused call, byte-identical outputs.
                    std::array<SkinnyFP32Member, kSkinnyFP32MaxPooledMembers> members{};
                    for (size_t index = 0; index < projections.size(); ++index)
                    {
                        const auto &projection = projections[index];
                        const auto *kernel = static_cast<const FloatingPointGemmKernel *>(projection.kernel);
                        float *output = projection.output->mutable_data();
                        if (!output)
                            return false;
                        members[index] = SkinnyFP32Member{
                            kernel->weight_tensor_->data(), output, projection.n,
                            projection.bias ? projection.bias->data() : nullptr};
                    }
                    KERNEL_PROFILE_SCOPE(m == 1 ? KernelType::GEMV_FP32 : KernelType::GEMM_FP32);
                    if (!run_fp32_skinny_matmul_members(input->data(), members.data(),
                                                        static_cast<int>(projections.size()), m, k))
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Pooled fused FP32 projection execution failed");
                        return false;
                    }
                    recordFusedProjectionCall(m, k, projections.size());
                    return true;
                }

#if defined(__AVX512F__) && defined(__AVX512BW__)
                if (mixed_fp32_activation &&
                    numerical_policy_ == NumericalPolicy::BackendNative &&
                    activeISALevel() >= ISALevel::AVX512 &&
                    projections.size() <= 16u &&
                    !cpuFloatingProjectionRows(m))
                {
                    if (m >= 16)
                    {
                        std::array<bf16_avx512::BlockedFP16BF16ProjectionDesc, 16> descs{};
                        bool all_valid = true;
                        for (size_t index = 0; index < projections.size(); ++index)
                        {
                            const auto &projection = projections[index];
                            const auto *kernel = static_cast<const FloatingPointGemmKernel *>(projection.kernel);
                            float *output = projection.output->mutable_data();
                            const uint16_t *wptr = nullptr;
                            if (weight_type_ == TensorType::BF16)
                            {
                                const auto *tw = dynamic_cast<const BF16Tensor *>(kernel->weight_tensor_);
                                wptr = tw ? tw->typed_data() : nullptr;
                            }
                            else
                            {
                                const auto *tw = dynamic_cast<const FP16Tensor *>(kernel->weight_tensor_);
                                wptr = tw ? tw->typed_data() : nullptr;
                            }
                            if (!output || !wptr)
                            {
                                all_valid = false;
                                break;
                            }
                            descs[index] = {wptr, output, projection.n, 0, 0};
                        }
                        if (all_valid)
                        {
                            const bool ok = (weight_type_ == TensorType::BF16)
                                ? bf16_avx512::run_fp32x16_blocked_bundle_prefill_avx512<TensorType::BF16>(
                                      input->data(), descs.data(), static_cast<int>(projections.size()), m, k)
                                : bf16_avx512::run_fp32x16_blocked_bundle_prefill_avx512<TensorType::FP16>(
                                      input->data(), descs.data(), static_cast<int>(projections.size()), m, k);
                            if (ok)
                            {
                                recordFusedProjectionCall(m, k, projections.size());
                                return true;
                            }
                        }
                    }
                    else if (m == 1 && projections.size() >= 2u && (k % 256) == 0)
                    {
                        struct M1FP16BF16Member
                        {
                            const uint16_t *weight = nullptr;
                            float *output = nullptr;
                            int n = 0;
                            int quads = 0;
                            int prefix_quads = 0;
                        };
                        std::array<M1FP16BF16Member, 16> members{};
                        int total_quads = 0;
                        bool all_valid = true;
                        for (size_t index = 0; index < projections.size(); ++index)
                        {
                            const auto &projection = projections[index];
                            const auto *kernel = static_cast<const FloatingPointGemmKernel *>(projection.kernel);
                            float *output = projection.output->mutable_data();
                            const uint16_t *wptr = nullptr;
                            if (weight_type_ == TensorType::BF16)
                            {
                                const auto *tw = dynamic_cast<const BF16Tensor *>(kernel->weight_tensor_);
                                wptr = tw ? tw->typed_data() : nullptr;
                            }
                            else
                            {
                                const auto *tw = dynamic_cast<const FP16Tensor *>(kernel->weight_tensor_);
                                wptr = tw ? tw->typed_data() : nullptr;
                            }
                            if (!output || !wptr || (projection.n % 4) != 0)
                            {
                                all_valid = false;
                                break;
                            }
                            const int q = projection.n / 4;
                            members[index] = {wptr, output, projection.n, q, total_quads};
                            total_quads += q;
                        }
                        if (all_valid && total_quads > 0)
                        {
                            const float *a_ptr = input->data();
                            const int num_m = static_cast<int>(projections.size());
                            const M1FP16BF16Member *const m_ptr = members.data();
                            const bool is_bf16 = (weight_type_ == TensorType::BF16);
                            auto pooled_m1 = [=]()
                            {
#pragma omp for schedule(static)
                                for (int q = 0; q < total_quads; ++q)
                                {
                                    int p = 0;
                                    while (p + 1 < num_m && q >= m_ptr[p + 1].prefix_quads)
                                        ++p;
                                    const auto &mem = m_ptr[p];
                                    const int col0 = (q - mem.prefix_quads) * 4;
                                    float out4[4];
                                    if (is_bf16)
                                        dot_gpu_aligned_expert_1x4_avx512<TensorType::BF16, false, false>(
                                            a_ptr, mem.weight, static_cast<std::size_t>(col0) * static_cast<std::size_t>(k), k, out4);
                                    else
                                        dot_gpu_aligned_expert_1x4_avx512<TensorType::FP16, false, false>(
                                            a_ptr, mem.weight, static_cast<std::size_t>(col0) * static_cast<std::size_t>(k), k, out4);
                                    for (int c = 0; c < 4; ++c)
                                        mem.output[col0 + c] = completeSkinnyMatmulValue(out4[c], 1.0f, 0.0f, mem.output + col0 + c, nullptr);
                                }
                            };
                            OMP_WORKSHARE_REGION(pooled_m1);
                            recordFusedProjectionCall(m, k, projections.size());
                            return true;
                        }
                    }
                }
#endif
#if defined(__AVX2__) && defined(__FMA__)
                if (mixed_fp32_activation &&
                    numerical_policy_ == NumericalPolicy::BackendNative &&
                    activeISALevel() == ISALevel::AVX2 &&
                    projections.size() <= 16u &&
                    !cpuFloatingProjectionRows(m))
                {
                    if (m >= 16)
                    {
                        std::array<bf16_avx2::BlockedFP16BF16ProjectionDescAVX2, 16> descs{};
                        bool all_valid = true;
                        for (size_t index = 0; index < projections.size(); ++index)
                        {
                            const auto &projection = projections[index];
                            const auto *kernel = static_cast<const FloatingPointGemmKernel *>(projection.kernel);
                            if (FloatingOutputPartitionScope::requiresFixedColumns(*kernel, projection.n))
                            {
                                all_valid = false;
                                break;
                            }
                            float *output = projection.output->mutable_data();
                            const uint16_t *wptr = nullptr;
                            if (weight_type_ == TensorType::BF16)
                            {
                                const auto *tw = dynamic_cast<const BF16Tensor *>(kernel->weight_tensor_);
                                wptr = tw ? tw->typed_data() : nullptr;
                            }
                            else
                            {
                                const auto *tw = dynamic_cast<const FP16Tensor *>(kernel->weight_tensor_);
                                wptr = tw ? tw->typed_data() : nullptr;
                            }
                            if (!output || !wptr)
                            {
                                all_valid = false;
                                break;
                            }
                            descs[index] = {wptr, output, projection.n, 0, 0};
                        }
                        if (all_valid)
                        {
                            const bool ok = (weight_type_ == TensorType::BF16)
                                ? bf16_avx2::run_fp32x16_blocked_bundle_prefill_avx2<TensorType::BF16>(
                                      input->data(), descs.data(), static_cast<int>(projections.size()), m, k)
                                : bf16_avx2::run_fp32x16_blocked_bundle_prefill_avx2<TensorType::FP16>(
                                      input->data(), descs.data(), static_cast<int>(projections.size()), m, k);
                            if (ok)
                            {
                                recordFusedProjectionCall(m, k, projections.size());
                                return true;
                            }
                        }
                    }
                    else if (m == 1 && projections.size() >= 2u && (k % 256) == 0)
                    {
                        struct M1FP16BF16MemberAVX2
                        {
                            const uint16_t *weight = nullptr;
                            float *output = nullptr;
                            int n = 0;
                            int quads = 0;
                            int prefix_quads = 0;
                        };
                        std::array<M1FP16BF16MemberAVX2, 16> members{};
                        int total_quads = 0;
                        bool all_valid = true;
                        for (size_t index = 0; index < projections.size(); ++index)
                        {
                            const auto &projection = projections[index];
                            const auto *kernel = static_cast<const FloatingPointGemmKernel *>(projection.kernel);
                            float *output = projection.output->mutable_data();
                            const uint16_t *wptr = nullptr;
                            if (weight_type_ == TensorType::BF16)
                            {
                                const auto *tw = dynamic_cast<const BF16Tensor *>(kernel->weight_tensor_);
                                wptr = tw ? tw->typed_data() : nullptr;
                            }
                            else
                            {
                                const auto *tw = dynamic_cast<const FP16Tensor *>(kernel->weight_tensor_);
                                wptr = tw ? tw->typed_data() : nullptr;
                            }
                            if (!output || !wptr || (projection.n % 4) != 0)
                            {
                                all_valid = false;
                                break;
                            }
                            const int q = projection.n / 4;
                            members[index] = {wptr, output, projection.n, q, total_quads};
                            total_quads += q;
                        }
                        if (all_valid && total_quads > 0)
                        {
                            const float *a_ptr = input->data();
                            const int num_m = static_cast<int>(projections.size());
                            const M1FP16BF16MemberAVX2 *const m_ptr = members.data();
                            const bool is_bf16 = (weight_type_ == TensorType::BF16);
                            auto pooled_m1 = [=]()
                            {
#pragma omp for schedule(static)
                                for (int q = 0; q < total_quads; ++q)
                                {
                                    int p = 0;
                                    while (p + 1 < num_m && q >= m_ptr[p + 1].prefix_quads)
                                        ++p;
                                    const auto &mem = m_ptr[p];
                                    const int col0 = (q - mem.prefix_quads) * 4;
                                    float out4[4];
                                    if (is_bf16)
                                        dot_gpu_aligned_expert_1x4_avx2<TensorType::BF16, false, false>(
                                            a_ptr, mem.weight, static_cast<std::size_t>(col0) * static_cast<std::size_t>(k), k, out4);
                                    else
                                        dot_gpu_aligned_expert_1x4_avx2<TensorType::FP16, false, false>(
                                            a_ptr, mem.weight, static_cast<std::size_t>(col0) * static_cast<std::size_t>(k), k, out4);
                                    for (int c = 0; c < 4; ++c)
                                        mem.output[col0 + c] = completeSkinnyMatmulValue(out4[c], 1.0f, 0.0f, mem.output + col0 + c, nullptr);
                                }
                            };
                            OMP_WORKSHARE_REGION(pooled_m1);
                            recordFusedProjectionCall(m, k, projections.size());
                            return true;
                        }
                    }
                }
#endif

                for (const auto &projection : projections)
                {
                    auto *kernel = static_cast<FloatingPointGemmKernel *>(
                        projection.kernel);
                    float *output = projection.output->mutable_data();
                    if (!output)
                        return false;

                    bool succeeded = false;
                    switch (weight_type_)
                    {
                    case TensorType::FP32:
                        succeeded =
                            numerical_policy_ == NumericalPolicy::GPUAlignedExpert
                                ? run_gpu_aligned_expert_fp32_matmul<
                                      TensorType::FP32>(
                                      input->data(),
                                      kernel->weight_tensor_->data(),
                                      output,
                                      m,
                                      projection.n,
                                      k,
                                      /*alpha=*/1.0f,
                                      /*beta=*/0.0f,
                                      projection.bias
                                          ? projection.bias->data()
                                          : nullptr)
                                : run_onednn_fp32_matmul(
                                      input->data(),
                                      kernel->weight_tensor_->data(),
                                      output,
                                      m,
                                      projection.n,
                                      k,
                                      /*transpose_B=*/true,
                                      /*alpha=*/1.0f,
                                      /*beta=*/0.0f,
                                      projection.bias
                                          ? projection.bias->data()
                                          : nullptr);
                        break;
                    case TensorType::FP16:
                    {
                        const auto *typed_weight =
                            dynamic_cast<const FP16Tensor *>(
                                kernel->weight_tensor_);
                        if (mixed_fp32_activation)
                        {
                            succeeded = typed_weight &&
                                (numerical_policy_ ==
                                         NumericalPolicy::GPUAlignedExpert
                                     ? run_gpu_aligned_expert_fp32_matmul<
                                           TensorType::FP16>(
                                           input->data(),
                                           typed_weight->typed_data(),
                                           output,
                                           m,
                                           projection.n,
                                           k)
                                     : run_fp32xfp16_skinny_matmul(
                                           input->data(),
                                           typed_weight->typed_data(),
                                           output,
                                           m,
                                           projection.n,
                                           k,
                                           /*transpose_B=*/true,
                                           /*alpha=*/1.0f,
                                           /*beta=*/0.0f));
                        }
                        else
                        {
                            const auto *typed_input =
                                dynamic_cast<const FP16Tensor *>(input);
                            succeeded = typed_input && typed_weight &&
                                run_onednn_fp16_matmul(
                                    typed_input->typed_data(),
                                    typed_weight->typed_data(),
                                    output,
                                    m,
                                    projection.n,
                                    k,
                                    /*transpose_B=*/true,
                                    /*alpha=*/1.0f,
                                    /*beta=*/0.0f);
                        }
                        break;
                    }
                    case TensorType::BF16:
                    {
                        const auto *typed_weight =
                            dynamic_cast<const BF16Tensor *>(
                                kernel->weight_tensor_);
                        if (mixed_fp32_activation)
                        {
                            succeeded = typed_weight &&
                                (numerical_policy_ ==
                                         NumericalPolicy::GPUAlignedExpert
                                     ? run_gpu_aligned_expert_fp32_matmul<
                                           TensorType::BF16>(
                                           input->data(),
                                           typed_weight->typed_data(),
                                           output,
                                           m,
                                           projection.n,
                                           k)
                                     : run_fp32xbf16_skinny_matmul(
                                           input->data(),
                                           typed_weight->typed_data(),
                                           output,
                                           m,
                                           projection.n,
                                           k,
                                           /*transpose_B=*/true,
                                           /*alpha=*/1.0f,
                                           /*beta=*/0.0f));
                        }
                        else
                        {
                            const auto *typed_input =
                                dynamic_cast<const BF16Tensor *>(input);
                            succeeded = typed_input && typed_weight &&
                                run_onednn_bf16_matmul(
                                    typed_input->typed_data(),
                                    typed_weight->typed_data(),
                                    output,
                                    m,
                                    projection.n,
                                    k,
                                    /*transpose_B=*/true,
                                    /*alpha=*/1.0f,
                                    /*beta=*/0.0f);
                        }
                        break;
                    }
                    default:
                        return false;
                    }

                    if (!succeeded)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] Fused projection "
                                  "execution failed for "
                                  << (projection.name ? projection.name
                                                      : "unnamed"));
                        return false;
                    }
                }

                recordFusedProjectionCall(m, k, projections.size());
                return true;
            }

            /**
             * @brief Count one completed fused floating projection call.
             * @param m Runtime row count.
             * @param k Shared reduction width.
             * @param projections Number of fused members.
             */
            static void recordFusedProjectionCall(int m, int k, size_t projections)
            {
                if (!PerfStatsCollector::isDomainEnabled("kernel"))
                    return;
                PerfStatsCollector::addCounter(
                    "kernel",
                    "cpu_floating_fused_projection_calls",
                    1.0,
                    "gemm",
                    "cpu",
                    {{"m", std::to_string(m)},
                     {"k", std::to_string(k)},
                     {"projections", std::to_string(projections)}});
            }

            /**
             * @brief Group verifier rows while preserving serial decode dot-product order.
             *
             * Phase 9.8 verifier graphs evaluate runtime-M candidate rows together,
             * but publication-capable recurrent state must match the row-by-row
             * decode contract.  FP32, FP16, and BF16 weights use skinny
             * primitives that parallelize over rows and output columns in one
             * OpenMP region, while every dot product still walks K in the same
             * order as the M=1 decode GEMV.  This is intentionally not a hidden
             * serial row loop.
             */
            /** @brief Bind request-local holes only for the source-preserving native floating primitives. */
            std::unique_ptr<VerifierKernelModeScope> beginFloatingRequestRowsScope(DeviceRequestRowRanges rows) override
            {
                if(operand_precision_!=FloatingActivationOperandPrecision::Native ||
                    numerical_policy_!=NumericalPolicy::BackendNative ||
                    (weight_type_!=TensorType::FP32 && weight_type_!=TensorType::FP16 && weight_type_!=TensorType::BF16))
                    throw std::invalid_argument("Counted CPU floating requests require native FP32/FP16/BF16 policy");
                return makeFloatingRequestRowsScope(rows);
            }

            bool multiply_fused_verifier_rows_decode_equivalent(
                const TensorBase *input,
                const std::vector<TensorProjectionDesc> &projections,
                int m, int k,
                const IMPIContext *mpi_ctx = nullptr,
                DeviceWorkspaceManager *workspace = nullptr) override
            {
                for (const auto &projection : projections)
                    if (projection.original_output_slice)
                        throw std::invalid_argument("Floating fused original-output-slice arithmetic is not implemented; ordinary BLAS must not be replaced by verifier arithmetic");

                for (const auto &projection : projections)
                {
                    const auto *engine = dynamic_cast<const FloatingPointGemmKernel *>(projection.kernel);
                    if (!engine || engine->operand_precision_ != operand_precision_)
                        return false; // Reject the entire mixed transaction before any output write.
                }
                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return executeHalfBundle(input, projections, m, k);

                (void)mpi_ctx;
                (void)workspace;

                // M=1 is also a valid verifier extent (no accepted drafts).
                // It uses the same primitive, not a separate replay path.
                if (!weight_tensor_ || !input || m < 1 || k <= 0 || projections.empty())
                {
                    LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection rejected: weight="
                              << (weight_tensor_ != nullptr) << " input=" << (input != nullptr)
                              << " m=" << m << " k=" << k
                              << " projections=" << projections.size());
                    return false;
                }

                const auto *request_rows=VerifierKernelModeScope::requestsFor(m);
                if(request_rows && input->native_type()!=TensorType::FP32)
                    throw std::invalid_argument("Counted floating requests require FP32 activation rows");
                const auto selection=FloatingProjectionRows::bind(m,VerifierKernelModeScope::prefixForFloating(m),request_rows);
                selection.validateHostPublications();

                const bool mixed_fp32_activation =
                    input->native_type() == TensorType::FP32 &&
                    (weight_type_ == TensorType::FP16 ||
                     weight_type_ == TensorType::BF16);
                if (input->native_type() != weight_type_ &&
                    !mixed_fp32_activation)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection rejected: unsupported activation type "
                              << static_cast<int>(input->native_type())
                              << " for weight type "
                              << static_cast<int>(weight_type_));
                    return false;
                }
                if (numerical_policy_ == NumericalPolicy::GPUAlignedExpert &&
                    input->native_type() != TensorType::FP32)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] grouped GPU-aligned expert projection requires FP32 transported rows");
                    return false;
                }

                const float *input_fp32 = nullptr;
                const uint16_t *input_fp16 = nullptr;
                const uint16_t *input_bf16 = nullptr;
                const char *dtype_tag = "unknown";
                const char *timing_name = "cpu_floating_verifier_projection_matmul";

                switch (weight_type_)
                {
                case TensorType::FP32:
                    input_fp32 = input->data();
                    dtype_tag = "fp32";
                    timing_name = "cpu_fp32_verifier_projection_matmul";
                    if (!input_fp32)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection rejected: input has no host FP32 data");
                        return false;
                    }
                    break;
                case TensorType::FP16:
                {
                    if (mixed_fp32_activation)
                    {
                        input_fp32 = input->data();
                        dtype_tag = "fp32xfp16";
                        timing_name =
                            "cpu_fp32xfp16_verifier_projection_matmul";
                        if (!input_fp32)
                        {
                            LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection rejected: input has no host FP32 data");
                            return false;
                        }
                    }
                    else
                    {
                        const auto *typed =
                            dynamic_cast<const FP16Tensor *>(input);
                        input_fp16 = typed ? typed->typed_data() : nullptr;
                        dtype_tag = "fp16";
                        timing_name =
                            "cpu_fp16_verifier_projection_matmul";
                        if (!input_fp16)
                        {
                            LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection rejected: input has no host FP16 data");
                            return false;
                        }
                    }
                    break;
                }
                case TensorType::BF16:
                {
                    if (mixed_fp32_activation)
                    {
                        input_fp32 = input->data();
                        dtype_tag = "fp32xbf16";
                        timing_name =
                            "cpu_fp32xbf16_verifier_projection_matmul";
                        if (!input_fp32)
                        {
                            LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection rejected: input has no host FP32 data");
                            return false;
                        }
                    }
                    else
                    {
                        const auto *typed =
                            dynamic_cast<const BF16Tensor *>(input);
                        input_bf16 = typed ? typed->typed_data() : nullptr;
                        dtype_tag = "bf16";
                        timing_name =
                            "cpu_bf16_verifier_projection_matmul";
                        if (!input_bf16)
                        {
                            LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection rejected: input has no host BF16 data");
                            return false;
                        }
                    }
                    break;
                }
                default:
                    LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection unsupported weight type "
                              << static_cast<int>(weight_type_));
                    return false;
                }

                for (size_t i = 0; i < projections.size(); ++i)
                {
                    const auto &proj = projections[i];
                    auto *fp = dynamic_cast<FloatingPointGemmKernel *>(proj.kernel);
                    if (!fp || !fp->weight_tensor_ || fp->weight_type_ != weight_type_ ||
                        fp->numerical_policy_ != numerical_policy_ ||
                        !proj.output || proj.n <= 0)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection rejected at projection "
                                  << i << ": fp=" << (fp != nullptr)
                                  << " weight=" << (fp && fp->weight_tensor_)
                                  << " same_type=" << (fp && fp->weight_type_ == weight_type_)
                                  << " output=" << (proj.output != nullptr)
                                  << " n=" << proj.n);
                        return false;
                    }
                    if (proj.output->native_type() != TensorType::FP32)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection rejected at projection "
                                  << i << ": output must be FP32, got "
                                  << static_cast<int>(proj.output->native_type()));
                        return false;
                    }

                    float *out_data = proj.output->mutable_data();
                    if (!out_data)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection rejected at projection "
                                  << i << ": output has no host FP32 data");
                        return false;
                    }

                    const float *bias_ptr = proj.bias ? proj.bias->data() : nullptr;
                    if (proj.bias && !bias_ptr)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection rejected at projection "
                                  << i << ": bias has no host FP32 data");
                        return false;
                    }
                    if (proj.bias && weight_type_ != TensorType::FP32)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] grouped verifier FP16/BF16 projection does not support bias yet");
                        return false;
                    }

                    const bool perf_enabled =
                        PerfStatsCollector::isDomainEnabled("kernel");
                    const auto perf_start = perf_enabled ? PerfStatsCollector::Clock::now()
                                                         : PerfStatsCollector::Clock::time_point{};
                    bool projection_ok = false;
                    if (weight_type_ == TensorType::FP32)
                    {
                        projection_ok =
                            numerical_policy_ == NumericalPolicy::GPUAlignedExpert
                                ? run_gpu_aligned_expert_fp32_matmul<
                                      TensorType::FP32>(
                                      input_fp32,
                                      fp->weight_tensor_->data(),
                                      out_data,
                                      m,
                                      proj.n,
                                      k,
                                      /*alpha=*/1.0f,
                                      /*beta=*/0.0f,
                                      bias_ptr)
                                : run_fp32_skinny_matmul(
                                      input_fp32,
                                      fp->weight_tensor_->data(),
                                      out_data,
                                      m,
                                      proj.n,
                                      k,
                                      /*transpose_B=*/true,
                                      /*alpha=*/1.0f,
                                      /*beta=*/0.0f,
                                      bias_ptr, &selection);
                    }
                    else if (weight_type_ == TensorType::FP16)
                    {
                        const auto *weight_fp16 = dynamic_cast<const FP16Tensor *>(fp->weight_tensor_);
                        projection_ok = weight_fp16 &&
                            (mixed_fp32_activation
                                 ? (numerical_policy_ ==
                                            NumericalPolicy::GPUAlignedExpert
                                        ? run_gpu_aligned_expert_fp32_matmul<
                                              TensorType::FP16>(
                                              input_fp32,
                                              weight_fp16->typed_data(),
                                              out_data,
                                              m,
                                              proj.n,
                                              k)
                                        : run_fp32xfp16_skinny_matmul(
                                              input_fp32,
                                              weight_fp16->typed_data(),
                                              out_data,
                                              m,
                                              proj.n,
                                              k,
                                              /*transpose_B=*/true,1.0f,0.0f,&selection))
                                 : run_fp16_skinny_matmul(
                                       input_fp16,
                                       weight_fp16->typed_data(),
                                       out_data,
                                       m,
                                       proj.n,
                                       k,
                                       /*transpose_B=*/true));
                    }
                    else if (weight_type_ == TensorType::BF16)
                    {
                        const auto *weight_bf16 = dynamic_cast<const BF16Tensor *>(fp->weight_tensor_);
                        projection_ok = weight_bf16 &&
                            (mixed_fp32_activation
                                 ? (numerical_policy_ ==
                                            NumericalPolicy::GPUAlignedExpert
                                        ? run_gpu_aligned_expert_fp32_matmul<
                                              TensorType::BF16>(
                                              input_fp32,
                                              weight_bf16->typed_data(),
                                              out_data,
                                              m,
                                              proj.n,
                                              k)
                                        : run_fp32xbf16_skinny_matmul(
                                              input_fp32,
                                              weight_bf16->typed_data(),
                                              out_data,
                                              m,
                                              proj.n,
                                              k,
                                              /*transpose_B=*/true, 1.0f, 0.0f, &selection,
                                              /*decode_equivalent=*/true))
                                 : run_bf16_skinny_matmul(
                                       input_bf16,
                                       weight_bf16->typed_data(),
                                       out_data,
                                       m,
                                       proj.n,
                                       k,
                                       /*transpose_B=*/true));
                    }

                    if (!projection_ok)
                    {
                        LOG_ERROR("[FloatingPointGemmKernel] grouped verifier projection failed at projection "
                                  << i << " n=" << proj.n
                                  << " dtype=" << dtype_tag);
                        return false;
                    }
                    recordVerifierTiming(
                        timing_name,
                        perf_start,
                        m,
                        proj.n,
                        k,
                        static_cast<int>(projections.size()));
                }

                if (PerfStatsCollector::isDomainEnabled("kernel"))
                {
                    PerfStatsCollector::addCounter(
                        "kernel",
                        "cpu_floating_grouped_verifier_projection_calls",
                        1.0,
                        "gemm",
                        "cpu",
                        PerfStatsCollector::Tags{
                            {"dtype", dtype_tag},
                            {"m", std::to_string(m)},
                            {"k", std::to_string(k)},
                            {"projections", std::to_string(projections.size())}});

                    if (weight_type_ != TensorType::FP32)
                    {
                        return true;
                    }

                    PerfStatsCollector::addCounter(
                        "kernel",
                        "cpu_fp32_grouped_verifier_projection_calls",
                        1.0,
                        "gemm",
                        "cpu",
                        PerfStatsCollector::Tags{
                            {"m", std::to_string(m)},
                            {"k", std::to_string(k)},
                            {"projections", std::to_string(projections.size())}});
                }
                return true;
            }

            /**
             * @brief Record coarse CPU FP32 verifier timing samples.
             *
             * The timers sit around grouped verifier projection families rather
             * than inside every dot product.  They are enabled only when the
             * structured perf collector is active, and they preserve enough shape
             * tags to compare FP32 GDN projection cost with NativeQuantised cost.
             */
            static void recordVerifierTiming(
                const char *name,
                PerfStatsCollector::Clock::time_point start,
                int m,
                int n,
                int k,
                int projections)
            {
                if (!PerfStatsCollector::isDomainEnabled("kernel"))
                    return;

                const auto end = PerfStatsCollector::Clock::now();
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
                PerfStatsCollector::Tags tags{
                    {"m", std::to_string(m)},
                    {"k", std::to_string(k)},
                    {"projections", std::to_string(projections)}};
                if (n > 0)
                    tags.emplace("n", std::to_string(n));
                PerfStatsCollector::recordTimingNs(
                    "kernel",
                    name ? name : "cpu_fp32_verifier_unknown",
                    ns > 0 ? static_cast<uint64_t>(ns) : 0,
                    "gemm",
                    "cpu",
                    std::move(tags));
            }

            // ========== Typed Activation Interface ==========

            /**
             * @brief Typed activation GEMM (FP16×FP16 or BF16×BF16)
             */
            bool multiply_activations_typed_impl(
                const void *A, const void *B, float *C,
                int m, int n, int k,
                bool transpose_B,
                float alpha, float beta,
                const IMPIContext *mpi_ctx,
                int device_idx,
                ActivationFormat format_A, ActivationFormat format_B)
            {
                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return false; // Explicit half operands are linear-projection engines, not attention/shared-SwiGLU policies.

                (void)mpi_ctx;
                (void)device_idx;

                // FP16 × FP16
                if (format_A == ActivationFormat::FP16 && format_B == ActivationFormat::FP16)
                {
                    const uint16_t *A_ptr = static_cast<const uint16_t *>(A);
                    const uint16_t *B_ptr = static_cast<const uint16_t *>(B);

                    if (!B_ptr && weight_tensor_)
                    {
                        if (weight_type_ != TensorType::FP16)
                        {
                            LOG_ERROR("[FloatingPointGemmKernel] FP16 activation requires FP16 weights");
                            return false;
                        }
                        const auto *fp16_tensor = dynamic_cast<const FP16Tensor *>(weight_tensor_);
                        B_ptr = fp16_tensor ? fp16_tensor->typed_data() : nullptr;
                    }

                    if (!B_ptr)
                        return false;
                    return run_onednn_fp16_matmul(A_ptr, B_ptr, C, m, n, k, transpose_B, alpha, beta);
                }

                // BF16 × BF16
                if (format_A == ActivationFormat::BF16 && format_B == ActivationFormat::BF16)
                {
                    const uint16_t *A_ptr = static_cast<const uint16_t *>(A);
                    const uint16_t *B_ptr = static_cast<const uint16_t *>(B);

                    if (!B_ptr && weight_tensor_)
                    {
                        if (weight_type_ != TensorType::BF16)
                        {
                            LOG_ERROR("[FloatingPointGemmKernel] BF16 activation requires BF16 weights");
                            return false;
                        }
                        const auto *bf16_tensor = dynamic_cast<const BF16Tensor *>(weight_tensor_);
                        B_ptr = bf16_tensor ? bf16_tensor->typed_data() : nullptr;
                    }

                    if (!B_ptr)
                        return false;
                    return run_onednn_bf16_matmul(A_ptr, B_ptr, C, m, n, k, transpose_B, alpha, beta);
                }

                LOG_ERROR("[FloatingPointGemmKernel] Unsupported activation format combination");
                return false;
            }

            bool multiply_with_softmax_typed_impl(
                const void *A, const void *B, float *C,
                int m, int n, int k,
                float scale,
                bool transpose_B,
                int softmax_axis,
                const float *mask,
                bool is_causal,
                const IMPIContext *mpi_ctx,
                int device_idx,
                ActivationFormat format_A, ActivationFormat format_B)
            {
                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return false; // Explicit half operands are linear-projection engines, not attention/shared-SwiGLU policies.

                // 1. GEMM with scale
                if (!multiply_activations_typed_impl(A, B, C, m, n, k, transpose_B, scale, 0.0f, mpi_ctx, device_idx, format_A, format_B))
                {
                    return false;
                }

                // 2. Add mask
                if (mask)
                {
                    auto add_mask_work = [&]()
                    {
#pragma omp for collapse(2) schedule(static)
                        for (int i = 0; i < m; ++i)
                        {
                            for (int j = 0; j < n; ++j)
                            {
                                C[i * n + j] += mask[i * n + j];
                            }
                        }
                    };
                    OMP_WORKSHARE_REGION(add_mask_work);
                }

                // 3. Causal mask
                if (is_causal)
                {
                    auto causal_mask_work = [&]()
                    {
#pragma omp for schedule(static)
                        for (int i = 0; i < m; ++i)
                        {
                            for (int j = i + 1; j < n; ++j)
                            {
                                C[i * n + j] = -std::numeric_limits<float>::infinity();
                            }
                        }
                    };
                    OMP_WORKSHARE_REGION(causal_mask_work);
                }

                // 4. Softmax
                // Use our robust primitives that handle -inf correctly
                primitives::softmax_row_major_fp32(C, m, n, false, 1.0f, true);

                return true;
            }

            bool multiply_activations(
                const float *A, const float *B, float *C,
                int m, int n, int k,
                bool transpose_B, float alpha, float beta,
                const IMPIContext *mpi_ctx, int device_idx)
            {
                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return false; // This prepared mode owns typed linear tensor projections only.

                if (!B && weight_tensor_)
                {
                    return run_onednn_fp32_matmul(A, nullptr, C, m, n, k, transpose_B, alpha, beta);
                }
                return run_onednn_fp32_matmul(A, B, C, m, n, k, transpose_B, alpha, beta);
            }

            /**
             * @brief Tensor-based activation×activation GEMM with type-aware dispatch
             *
             * Handles all input tensor type combinations:
             * - FP32 × FP32: Direct FP32 matmul
             * - BF16 × BF16: OneDNN bf16bf16f32
             * - FP16 × FP16: OneDNN fp16fp16f32
             * - Q8_1 × Q8_1: Dequant to FP32, then FP32 matmul (attention scores always FP32)
             *
             * Output is always written to C via mutable_data() (FP32 for attention scores).
             */
            bool multiply_activations_tensor(
                const TensorBase *A, const TensorBase *B, TensorBase *C,
                bool transpose_B = true,
                float alpha = 1.0f, float beta = 0.0f,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1) override
            {
                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return false; // This prepared mode owns typed linear tensor projections only.

                const auto &a_shape = A->shape();
                const auto &b_shape = B->shape();
                int m = static_cast<int>(a_shape[0]);
                int k = static_cast<int>(a_shape.size() > 1 ? a_shape[1] : 1);
                int n = transpose_B ? static_cast<int>(b_shape[0]) : static_cast<int>(b_shape.size() > 1 ? b_shape[1] : 1);

                const TensorType a_type = A->native_type();
                const TensorType b_type = B->native_type();

                // FP32 path (most common for attention)
                if (a_type == TensorType::FP32 && b_type == TensorType::FP32)
                {
                    return run_onednn_fp32_matmul(
                        A->data(), B->data(), C->mutable_data(),
                        m, n, k, transpose_B, alpha, beta);
                }

                // BF16 path
                if (a_type == TensorType::BF16 && b_type == TensorType::BF16)
                {
                    const auto *A_bf16 = dynamic_cast<const BF16Tensor *>(A);
                    const auto *B_bf16 = dynamic_cast<const BF16Tensor *>(B);
                    if (A_bf16 && B_bf16)
                    {
                        return run_onednn_bf16_matmul(
                            A_bf16->typed_data(), B_bf16->typed_data(), C->mutable_data(),
                            m, n, k, transpose_B, alpha, beta);
                    }
                }

                // FP16 path
                if (a_type == TensorType::FP16 && b_type == TensorType::FP16)
                {
                    const auto *A_fp16 = dynamic_cast<const FP16Tensor *>(A);
                    const auto *B_fp16 = dynamic_cast<const FP16Tensor *>(B);
                    if (A_fp16 && B_fp16)
                    {
                        return run_onednn_fp16_matmul(
                            A_fp16->typed_data(), B_fp16->typed_data(), C->mutable_data(),
                            m, n, k, transpose_B, alpha, beta);
                    }
                }

                // Q8_1 path: Use fp32_data() for explicit dequantization
                // Attention scores are always FP32 (softmax needs FP32 precision)
                if (a_type == TensorType::Q8_1 && b_type == TensorType::Q8_1)
                {
                    return run_onednn_fp32_matmul(
                        A->fp32_data(), B->fp32_data(), C->mutable_data(),
                        m, n, k, transpose_B, alpha, beta);
                }

                // Fallback: Convert to FP32 via data()
                return run_onednn_fp32_matmul(
                    A->data(), B->data(), C->mutable_data(),
                    m, n, k, transpose_B, alpha, beta);
            }

            bool multiply_with_softmax(
                const float *A, const float *B, float *C,
                int m, int n, int k,
                bool transpose_B, int softmax_axis, const float *mask,
                const IMPIContext *mpi_ctx, int device_idx)
            {
                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return false; // This prepared mode owns typed linear tensor projections only.

                // 1. GEMM: C = A * B
                // Direct weight GEMM via stored weight tensor
                if (!run_onednn_fp32_matmul(A, nullptr, C, m, n, k, transpose_B, 1.0f, 0.0f))
                {
                    return false;
                }

                // 2. Add mask if provided
                if (mask)
                {
                    auto add_mask_work = [&]()
                    {
#pragma omp for collapse(2) schedule(static)
                        for (int i = 0; i < m; ++i)
                        {
                            for (int j = 0; j < n; ++j)
                            {
                                C[i * n + j] += mask[i * n + j];
                            }
                        }
                    };
                    OMP_WORKSHARE_REGION(add_mask_work);
                }

                // 3. Softmax
                // Assuming contiguous C for now, or stride=n
                // Use our robust primitives that handle -inf correctly
                primitives::softmax_row_major_fp32(C, m, n, false, 1.0f, true);

                return true;
            }

            /**
             * @brief Fused strided GEMM + softmax for attention Q@K^T computation
             *
             * Computes: C = Softmax(scale * A @ B^T + mask)
             * Used by CpuAttentionKernelT for Q@K^T with causal masking
             */
            bool multiply_with_softmax_strided_typed_impl(
                const void *A, const void *B, float *C,
                int m, int n, int k,
                int lda, int ldb, int ldc,
                float scale,
                bool transpose_B,
                int softmax_axis,
                const float *mask,
                bool is_causal,
                const IMPIContext *mpi_ctx,
                int device_idx,
                ActivationFormat format_A,
                ActivationFormat format_B) override
            {
                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return false; // Explicit half operands are linear-projection engines, not attention/shared-SwiGLU policies.

                (void)mpi_ctx;
                (void)device_idx;
                (void)softmax_axis; // We always do row-wise softmax

                // Step 1: Strided GEMM with scaling
                bool gemm_ok = false;

                // Handle homogeneous formats
                if (format_A == format_B)
                {
                    switch (format_A)
                    {
                    case ActivationFormat::FP32:
                        gemm_ok = run_onednn_fp32_matmul_strided(
                            static_cast<const float *>(A),
                            static_cast<const float *>(B),
                            C, m, n, k, lda, ldb, ldc, transpose_B, scale, 0.0f);
                        break;

                    case ActivationFormat::BF16:
                        gemm_ok = run_onednn_bf16_matmul_strided(
                            static_cast<const uint16_t *>(A),
                            static_cast<const uint16_t *>(B),
                            C, m, n, k, lda, ldb, ldc, transpose_B, scale, 0.0f);
                        break;

                    case ActivationFormat::FP16:
                        gemm_ok = run_onednn_fp16_matmul_strided(
                            static_cast<const uint16_t *>(A),
                            static_cast<const uint16_t *>(B),
                            C, m, n, k, lda, ldb, ldc, transpose_B, scale, 0.0f);
                        break;

                    default:
                        LOG_ERROR("[FloatingPointGemmKernel] Unsupported format for fused GEMM+softmax: "
                                  << static_cast<int>(format_A));
                        return false;
                    }
                }
                else
                {
                    LOG_ERROR("[FloatingPointGemmKernel] Fused GEMM+softmax requires matching formats: A="
                              << static_cast<int>(format_A) << " B=" << static_cast<int>(format_B));
                    return false;
                }

                if (!gemm_ok)
                {
                    return false;
                }

                // Step 2: Apply mask if provided (add to scores)
                // The mask has shape [m, n] with stride ldc
                if (mask)
                {
                    for (int row = 0; row < m; ++row)
                    {
                        for (int col = 0; col < n; ++col)
                        {
                            C[row * ldc + col] += mask[row * n + col];
                        }
                    }
                }

                // Step 3: Apply causal mask (set future positions to -inf)
                if (is_causal)
                {
                    for (int row = 0; row < m; ++row)
                    {
                        for (int col = row + 1; col < n; ++col)
                        {
                            C[row * ldc + col] = -std::numeric_limits<float>::infinity();
                        }
                    }
                }

                // Step 4: Apply row-wise softmax
                // Use our robust primitives that handle -inf correctly (unlike OneDNN)
                if (ldc == n)
                {
                    primitives::softmax_row_major_fp32(C, m, n, false, 1.0f, true);
                }
                else
                {
                    auto softmax_row_work = [&]()
                    {
#pragma omp for schedule(static)
                        for (int r = 0; r < m; ++r)
                        {
                            primitives::softmax_row_fp32(C + r * ldc, n, false, 1.0f, -1);
                        }
                    };
                    OMP_WORKSHARE_REGION(softmax_row_work);
                }

                return true;
            }

            bool multiply_activations_strided(
                const float *A, const float *B, float *C,
                int m, int n, int k,
                int lda, int ldb, int ldc,
                bool transpose_B, float alpha, float beta,
                const IMPIContext *mpi_ctx, int device_idx) override
            {
                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return false; // This prepared mode owns typed linear tensor projections only.

                (void)mpi_ctx;
                (void)device_idx;

                return run_onednn_fp32_matmul_strided(A, B, C, m, n, k, lda, ldb, ldc, transpose_B, alpha, beta);
            }

            bool multiply_activations_strided_typed_impl(
                const void *A, const void *B, float *C,
                int m, int n, int k,
                int lda, int ldb, int ldc,
                bool transpose_B, float alpha, float beta,
                const IMPIContext *mpi_ctx, int device_idx,
                ActivationFormat format_A, ActivationFormat format_B) override
            {
                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                    return false; // Explicit half operands are linear-projection engines, not attention/shared-SwiGLU policies.

                (void)mpi_ctx;
                (void)device_idx;

                // Handle homogeneous formats (same type for A and B)
                if (format_A == format_B)
                {
                    switch (format_A)
                    {
                    case ActivationFormat::FP32:
                        return run_onednn_fp32_matmul_strided(
                            static_cast<const float *>(A),
                            static_cast<const float *>(B),
                            C, m, n, k, lda, ldb, ldc, transpose_B, alpha, beta);

                    case ActivationFormat::BF16:
                        return run_onednn_bf16_matmul_strided(
                            static_cast<const uint16_t *>(A),
                            static_cast<const uint16_t *>(B),
                            C, m, n, k, lda, ldb, ldc, transpose_B, alpha, beta);

                    case ActivationFormat::FP16:
                        return run_onednn_fp16_matmul_strided(
                            static_cast<const uint16_t *>(A),
                            static_cast<const uint16_t *>(B),
                            C, m, n, k, lda, ldb, ldc, transpose_B, alpha, beta);

                    default:
                        LOG_ERROR("[FloatingPointGemmKernel] Unsupported homogeneous format: "
                                  << static_cast<int>(format_A));
                        return false;
                    }
                }

                // Handle mixed-precision formats (FP32 scores × typed V for attention)
                if (format_A == ActivationFormat::FP32)
                {
                    switch (format_B)
                    {
                    case ActivationFormat::BF16:
                        return run_onednn_fp32_bf16_matmul_strided(
                            static_cast<const float *>(A),
                            static_cast<const uint16_t *>(B),
                            C, m, n, k, lda, ldb, ldc, transpose_B, alpha, beta);

                    case ActivationFormat::FP16:
                        return run_onednn_fp32_fp16_matmul_strided(
                            static_cast<const float *>(A),
                            static_cast<const uint16_t *>(B),
                            C, m, n, k, lda, ldb, ldc, transpose_B, alpha, beta);

                    default:
                        LOG_ERROR("[FloatingPointGemmKernel] Unsupported mixed format: FP32×"
                                  << static_cast<int>(format_B));
                        return false;
                    }
                }

                LOG_ERROR("[FloatingPointGemmKernel] Unsupported format combination: A="
                          << static_cast<int>(format_A) << " B=" << static_cast<int>(format_B));
                return false;
            }

        private:
            /**
             * @brief Validate complete explicit-half linear geometry before any write.
             * @return True for exact row-major FP32/FP16 A, half B and FP32 C extents.
             */
            bool validHalfOperands(const TensorBase *input, const TensorBase *output,
                int m, int n, int k, bool transpose, const TensorBase *bias, int row_offset) const
            {
                return input && output && weight_tensor_ && weight_type_ == TensorType::FP16 &&
                    transpose && m > 0 && n > 0 && k > 0 && row_offset >= 0 && n <= get_n() && k == get_k() &&
                    (input->native_type() == TensorType::FP32 || input->native_type() == TensorType::FP16) &&
                    output->native_type() == TensorType::FP32 && input->cols() == static_cast<size_t>(k) &&
                    static_cast<size_t>(row_offset) <= input->numel() / k &&
                    static_cast<size_t>(m) <= input->numel() / k - static_cast<size_t>(row_offset) &&
                    static_cast<size_t>(m) <= output->numel() / static_cast<size_t>(n) &&
                    input->raw_data() && output->raw_data() && weight_tensor_->raw_data() &&
                    dynamic_cast<const FP16Tensor *>(weight_tensor_) &&
                    (input->native_type() != TensorType::FP16 || dynamic_cast<const FP16Tensor *>(input)) &&
                    (!bias || (bias->native_type() == TensorType::FP32 && bias->numel() >= static_cast<size_t>(n) && bias->raw_data()));
            }

            /**
             * @brief Execute physical half A/B with FP32 lanes and an M-independent tree.
             * @param input Original FP32 input or already physical-half storage.
             * @param output FP32 destination; inactive capacity is not read/written.
             * @param m Exact live row count; @p n and @p k are exact matrix dimensions.
             * @param transpose Must be true for prepared N-by-K model weights.
             * @param alpha Dot-product scaling; @p beta scales an existing FP32 output.
             * @param bias Optional FP32 bias, applied after the complete dot.
             * @param row_offset First live source row; no pointer rebinding or temporary bank.
             * @return False before any write on an unsupported/incomplete contract.
             */
            bool executeHalfOperands(const TensorBase *input, TensorBase *output,
                int m, int n, int k, bool transpose, float alpha, float beta,
                const TensorBase *bias, int row_offset) const
            {
                if (!validHalfOperands(input, output, m, n, k, transpose, bias, row_offset)) return false;
                const auto *weight = dynamic_cast<const FP16Tensor *>(weight_tensor_);
                if (!weight) return false;
                // Disabled CPU statistics must not construct allocating tag maps.
                if ((!omp_in_parallel() || omp_get_thread_num() == 0) &&
                    PerfStatsCollector::isDomainEnabled("kernel"))
                {
                    PerfStatsCollector::addCounter("kernel", "cpu_fp16_operand_compute32_calls", 1.0, "gemm", "cpu",
                        {{"m",std::to_string(m)},{"n",std::to_string(n)},{"k",std::to_string(k)},
                         {"isa",isaLevelName(activeISALevel())},{"activation_rounding","half_rne"},{"weights","fp16"},{"accumulation","fp32"},{"output","fp32"},
                         {"reduction","fixed_256_lane_tree"},{"activation_storage",input->native_type()==TensorType::FP16?"fp16":"fp32"}});
                }
                const size_t offset = static_cast<size_t>(row_offset) * k;
                if (input->native_type() == TensorType::FP32)
                    return run_gpu_aligned_expert_fp32_matmul<TensorType::FP16, true>(
                        input->data()+offset, weight->typed_data(), output->mutable_data(), m,n,k,alpha,beta,bias?bias->data():nullptr);
                const auto *half = dynamic_cast<const FP16Tensor *>(input);
                return half && run_gpu_aligned_expert_fp32_matmul<TensorType::FP16, true, true>(
                    half->typed_data()+offset, weight->typed_data(), output->mutable_data(), m,n,k,alpha,beta,bias?bias->data():nullptr);
            }

            /**
             * @brief Validate an entire immutable half bundle, then publish each output.
             * @return False without writes on any precision/type/extent mismatch.
             */
            bool executeHalfBundle(const TensorBase *input, const std::vector<TensorProjectionDesc> &projections,
                int m, int k) const
            {
                if (projections.empty()) return false;
                for (const auto &p : projections)
                {
                    const auto *engine = dynamic_cast<const FloatingPointGemmKernel *>(p.kernel);
                    if (!engine || engine->operand_precision_ != operand_precision_ ||
                        !engine->validHalfOperands(input,p.output,m,p.n,k,true,p.bias,0)) return false;
                }
                for (const auto &p : projections)
                {
                    const auto *engine = static_cast<const FloatingPointGemmKernel *>(p.kernel);
                    if (!engine->executeHalfOperands(input,p.output,m,p.n,k,true,1.f,0.f,p.bias,0)) return false;
                }
                return true;
            }

            /**
             * @brief Down-project precomputed SwiGLU rows with the GPU tree.
             *
             * @param swiglu Row-major placement-invariant SwiGLU values `[M,K]`.
             * @param output Row-major FP32 destination `[M,N]`.
             * @param m Runtime row count.
             * @param n Output width.
             * @param k Reduction width.
             * @param alpha Output scale.
             * @param beta Existing-output scale.
             * @return True after the format-specific tree completed.
             */
            bool runGPUAlignedExpertDownProjection(
                const float *swiglu,
                float *output,
                int m,
                int n,
                int k,
                float alpha,
                float beta) const
            {
                switch (weight_type_)
                {
                case TensorType::FP32:
                {
                    const float *weights = weight_tensor_->data();
                    return weights &&
                           run_gpu_aligned_expert_fp32_matmul<
                               TensorType::FP32>(
                               swiglu,
                               weights,
                               output,
                               m,
                               n,
                               k,
                               alpha,
                               beta);
                }
                case TensorType::FP16:
                {
                    const auto *weights =
                        dynamic_cast<const FP16Tensor *>(weight_tensor_);
                    return weights &&
                           run_gpu_aligned_expert_fp32_matmul<
                               TensorType::FP16>(
                               swiglu,
                               weights->typed_data(),
                               output,
                               m,
                               n,
                               k,
                               alpha,
                               beta);
                }
                case TensorType::BF16:
                {
                    const auto *weights =
                        dynamic_cast<const BF16Tensor *>(weight_tensor_);
                    return weights &&
                           run_gpu_aligned_expert_fp32_matmul<
                               TensorType::BF16>(
                               swiglu,
                               weights->typed_data(),
                               output,
                               m,
                               n,
                               k,
                               alpha,
                               beta);
                }
                default:
                    return false;
                }
            }

            /**
             * @brief Validate the type recorded by either ownership constructor.
             *
             * A null tensor remains representable for legacy diagnostic callers;
             * execution methods reject it before dereference. Any non-null tensor
             * must use one of the floating formats implemented by this kernel.
             */
            void validateBoundWeight()
            {
                if (operand_precision_ != FloatingActivationOperandPrecision::Native &&
                    operand_precision_ != FloatingActivationOperandPrecision::FP32 &&
                    operand_precision_ != FloatingActivationOperandPrecision::FP16RNE)
                    throw std::invalid_argument("Unknown CPU floating operand policy");
                if (!weight_tensor_)
                {
                    if (operand_precision_ != FloatingActivationOperandPrecision::Native)
                        throw std::invalid_argument("Explicit CPU floating operand policy requires prepared weights");
                    return;
                }

                weight_type_ = weight_tensor_->native_type();
                if ((operand_precision_ == FloatingActivationOperandPrecision::FP16RNE && weight_type_ != TensorType::FP16) ||
                    (operand_precision_ == FloatingActivationOperandPrecision::FP32 && weight_type_ != TensorType::FP32))
                    throw std::invalid_argument("CPU explicit floating operand policy and prepared storage disagree");

                if (weight_type_ != TensorType::FP32 &&
                    weight_type_ != TensorType::FP16 &&
                    weight_type_ != TensorType::BF16)
                {
                    LOG_ERROR("[FloatingPointGemmKernel] Unsupported weight type: "
                              << static_cast<int>(weight_type_));
                    throw std::runtime_error(
                        "FloatingPointGemmKernel only supports FP32, FP16, or BF16 weights");
                }
            }

            /** Owns the exact contiguous bytes used by a prepared expert engine. */
            std::shared_ptr<const TensorBase> weight_tensor_lifetime_;
            const TensorBase *weight_tensor_ = nullptr; ///< Exact tensor used by GEMM.
            TensorType weight_type_ = TensorType::FP32;
            NumericalPolicy numerical_policy_ = NumericalPolicy::BackendNative;
            const FloatingActivationOperandPrecision operand_precision_ = FloatingActivationOperandPrecision::Native; ///< Sealed prepared operand identity.
            const size_t owned_weight_bytes_ = 0; ///< Zero for non-allocating execution views.
            const WeightStorageRelation storage_relation_ = WeightStorageRelation::BorrowedSource; ///< Source retirement follows actual storage identity.
        };

    } // namespace gemm
} // namespace llaminar2
