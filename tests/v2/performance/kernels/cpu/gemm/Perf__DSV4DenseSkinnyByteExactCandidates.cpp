/**
 * @file Perf__DSV4DenseSkinnyByteExactCandidates.cpp
 * @brief M7 test-only benchmark: how much faster can
 *        gemm::run_fp32xbf16_skinny_matmul produce the SAME bytes?
 *
 * Milestone M7 of ds-3 (see ~/ds-perf-findings/prefill-lane/ds-3/ROADMAP-2.md).
 * Everything in this file is a test-only benchmark. Nothing under src/ is
 * touched, nothing is selected in production, no dispatch or default changes.
 *
 * Production body: run_fp32xbf16_skinny_matmul (FloatingPointGemmKernel.h,
 * lines ~922-1040). For every (4-row tile, output column) it runs one
 * sequential scalar FMA chain over K; a thread advances four chains at a time.
 * Independent chains may be interleaved without changing one output byte,
 * because every output element keeps its own K-ascending FMA chain.
 * Reassociating one dot product would change bytes and is not used here.
 *
 * Main equality data is FINITE by construction and certified by the test: the
 * production output is censused and the test fails unless at least 99 % of the
 * words are finite and non-zero. Hard cases are kept (signed zeros,
 * denormals, tiny and large magnitudes, exact cancellation pairs) but the
 * operands are scaled (activations within +-4, BF16 weights within +-0.25) so
 * the K sums stay finite. A separate labelled overflow case (the original
 * 1e30-scale set) documents the review finding that it overflowed every word.
 *
 * Candidates (every output memcmp-compared against production over the FULL
 * output - row and column tails included - plus guard words around the
 * buffer):
 *   C1  no new layout: 4 rows x 4 columns per pass, scalar FMA, weights
 *       decoded in place exactly as production decodes them (independent
 *       chains; not a reassociation).
 *   C2  vector lanes without repacking: 16 rows per pass in one AVX-512
 *       register; needs gathers (A rows are K-strided), measured and
 *       reported with that caveat.
 *   C3  packed weights: columns grouped 16 wide in k-major order (BF16 kept),
 *       AVX-512 vector FMA with four accumulators; pack time and memory are
 *       reported separately from kernel time.
 * Candidate main bodies are new test-local code; every tail column/row range
 * is executed by the PRODUCTION function (into a scratch buffer for column
 * tails, then copied into the real N-stride layout), and every epilogue calls
 * gemm::completeSkinnyMatmulValue exactly as production does.
 *
 * Shapes (real M5 evidence: ds-3/m5/a-long/perf.json stage_cpu_detail +
 * DeepSeekV4Graph.cpp + the test-model GGUF tensor shapes; the decode head
 * shape from output.weight (129280, 4096)):
 *   q_b  (M, N=32768, K=1024) - 6 prefill calls per layer, 21.0 s total
 *   wo_b (M, N=4096,  K=8192) - 6 prefill calls per layer, 20.6 s total
 *   head (M, N=129280, K=4096) - the vocabulary head, decode M=1
 * All: transpose_B=true, alpha=1.0f, beta=0.0f, no bias, no row selection
 * (the production prefill path uses none on this route), FP32 activations,
 * BF16 weights.
 *
 * Timing rule (learned in M6): the first call of anything that allocates is
 * cold - every kernel is timed only after one untimed warm-up call on the
 * same buffers; best of 5 plus spread (max-min). Each timing row memcmp's
 * the timed kernel's output against production's (the real bytes_equal).
 * The long cases are DISABLED_ (repo convention) so the default run is the
 * equality set plus the M=882/M=1 32-thread timings, a few minutes.
 */

#include <gtest/gtest.h>
#include <omp.h>
#include <immintrin.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/cpu/gemm/FloatingPointGemmKernel.h"
#include "tensors/SIMDHelpers.h"
#include "utils/OpenMPUtils.h"

using namespace llaminar2;

namespace
{
    constexpr int kRowTile = 4;          // production row tile
    constexpr int kC1Cols = 4;           // C1: columns per pass
    constexpr int kC2Rows = 16;          // C2: rows per AVX-512 lane set
    constexpr int kC3Cols = 16;          // C3: grouped columns per pack
    constexpr int kGuardWords = 64;      // sentinel floats around every output
    constexpr float kGuard = 9182.5f;

    /** Restore the caller's OpenMP budget even after an assertion returns early. */
    class ThreadBudget final
    {
        int previous_;
    public:
        explicit ThreadBudget(int threads) : previous_(omp_get_max_threads())
        { omp_set_num_threads(threads); }
        ~ThreadBudget() { omp_set_num_threads(previous_); }
        ThreadBudget(const ThreadBudget &) = delete;
        ThreadBudget &operator=(const ThreadBudget &) = delete;
    };

    /** One dense shape reaching run_fp32xbf16_skinny_matmul (M5 evidence). */
    struct ShapeDesc
    {
        const char *name;
        int n;
        int k;
    };
    constexpr ShapeDesc kShapes[] = {
        {"q_b", 32768, 1024},
        {"wo_b", 4096, 8192},
    };
    /** The output head (decode M=1), weights (129280, 4096). */
    constexpr ShapeDesc kHeadShape = {"head", 129280, 4096};
    /** Column-tail compatibility shapes (N nudged away from the 16/4 alignment). */
    constexpr ShapeDesc kTailShapes[] = {
        {"q_b-n1", 32767, 1024},
        {"wo_b+3", 4099, 8192},
    };

    /** Deterministic xorshift64. */
    struct Xorshift
    {
        uint64_t state;
        explicit Xorshift(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ull) {}
        uint64_t next()
        {
            uint64_t x = state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            state = x;
            return x;
        }
        double uniform()
        {
            return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
        }
    };

    /** One deterministic value pattern; scale controls the magnitude range. */
    void fillPattern(float *a, size_t count, uint64_t seed, float scale,
                     const float *special, size_t special_count)
    {
        Xorshift xs(seed);
        for (size_t i = 0; i < count; ++i)
        {
            // Magnitudes mixed across orders so rounding differences cannot
            // hide behind one scale; signed zeros, denormals and both largest
            // magnitudes are injected at fixed positions.
            const float order = static_cast<float>(std::pow(10.0, -3.0 * (xs.next() % 5u)));
            float v = scale * order * static_cast<float>(xs.uniform());
            if ((i % 97u) == 0u)
                v = (i % 2u == 0u) ? -0.0f : 0.0f;
            if ((i % 113u) == 0u)
                v = (i % 2u == 0u) ? std::numeric_limits<float>::denorm_min()
                                   : -std::numeric_limits<float>::denorm_min();
            if ((i % 131u) == 0u)
                v = (i % 2u == 0u) ? scale : -scale;
            if (special && (i % 251u) == 0u)
                v = special[i % special_count];
            a[i] = v;
        }
        // Exact cancellation pairs (a[i+1] = -a[i]).
        for (size_t i = 0; i + 1 < count; ++i)
            if ((i % 8u) == 5u)
                a[i + 1] = -a[i];
    }

    /**
     * Main finite data: activations within +-4, BF16 weights within +-0.25
     * (B is rounded through the real fp32_to_bf16 RNE path). The K sum of a
     * dot product is bounded by K * 4 * 0.25 = K, so every word stays finite
     * even without the cancellation structure; the test still censuses the
     * production output and requires >= 99 % finite non-zero.
     */
    void fillFiniteA(float *a, size_t count, uint64_t seed)
    {
        const float specials[] = {0.5f, -0.5f, 2.0f, -2.0f, 0.0f};
        fillPattern(a, count, seed, 4.0f, specials, sizeof(specials) / sizeof(specials[0]));
    }

    void fillFiniteB(uint16_t *b, size_t count, uint64_t seed)
    {
        const float specials[] = {0.125f, -0.125f, 0.03125f, -0.03125f, 0.0f};
        std::vector<float> tmp(count);
        fillPattern(tmp.data(), count, seed, 0.25f, specials, sizeof(specials) / sizeof(specials[0]));
        for (size_t i = 0; i < count; ++i)
            b[i] = simd::fp32_to_bf16(tmp[i]);
        // Matching cancellation structure: B[k+1] = B[k] at the same
        // 8th-index positions as A (K is a multiple of 8 for all shapes).
        for (size_t i = 0; i + 1 < count; ++i)
            if ((i % 8u) == 5u)
                b[i + 1] = b[i];
    }

    /** The first M7 data set (scale 1e30): every product overflows. Keep as a labelled census. */
    void fillOverflowA(float *a, size_t count, uint64_t seed)
    {
        const float specials[] = {1.0e3f, -1.0e3f};
        fillPattern(a, count, seed, 1.0e30f, specials, 2);
    }

    void fillOverflowB(uint16_t *b, size_t count, uint64_t seed)
    {
        const float specials[] = {1.0e3f, -1.0e3f};
        std::vector<float> tmp(count);
        fillPattern(tmp.data(), count, seed, 1.0e30f, specials, 2);
        for (size_t i = 0; i < count; ++i)
            b[i] = simd::fp32_to_bf16(tmp[i]);
        for (size_t i = 0; i + 1 < count; ++i)
            if ((i % 8u) == 5u)
                b[i + 1] = b[i];
    }

    template <typename Fn>
    double timedCall(Fn &&fn)
    {
        const auto start = std::chrono::steady_clock::now();
        fn();
        const auto stop = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(stop - start).count();
    }

    /** Production, called exactly as production prefill calls it. */
    void productionKernel(const float *A, const uint16_t *B, float *C, int M, int N, int K)
    {
        const bool ok = gemm::run_fp32xbf16_skinny_matmul(A, B, C, M, N, K,
                                                          /*transpose_B=*/true,
                                                          /*alpha=*/1.0f, /*beta=*/0.0f);
        if (!ok)
            throw std::runtime_error("production run_fp32xbf16_skinny_matmul failed");
    }

    /**
     * C1: no new layout, four rows x four columns per pass (16 independent
     * scalar FMA chains), weights decoded in place exactly as production.
     * Column tail (N % 4) executes through the production function into a
     * scratch [M x tail] buffer, then copied into the real N-stride layout
     * (production itself is untouched).
     */
    void candidateC1(const float *A, const uint16_t *B, float *C, int M, int N, int K)
    {
        const int row_tiles = (M + kRowTile - 1) / kRowTile;
        const int n_groups = N / kC1Cols;
        auto work = [&]()
        {
#pragma omp for collapse(2) schedule(static)
            for (int rt = 0; rt < row_tiles; ++rt)
                for (int g = 0; g < n_groups; ++g)
                {
                    const int first = rt * kRowTile;
                    const int tile_rows = std::min(M, first + kRowTile) - first;
                    float acc[kRowTile][kC1Cols] = {};
                    for (int kk = 0; kk < K; ++kk)
                    {
                        float b[kC1Cols];
                        for (int c = 0; c < kC1Cols; ++c)
                            b[c] = simd::bf16_to_fp32(B[static_cast<size_t>(g * kC1Cols + c) * K + kk]);
                        for (int tr = 0; tr < tile_rows; ++tr)
                        {
                            const float a = A[static_cast<size_t>(first + tr) * K + kk];
                            for (int c = 0; c < kC1Cols; ++c)
                                acc[tr][c] = std::fma(a, b[c], acc[tr][c]);
                        }
                    }
                    for (int tr = 0; tr < tile_rows; ++tr)
                        for (int c = 0; c < kC1Cols; ++c)
                        {
                            const size_t idx = static_cast<size_t>(first + tr) * N + g * kC1Cols + c;
                            C[idx] = gemm::completeSkinnyMatmulValue(acc[tr][c], 1.0f, 0.0f, C + idx);
                        }
                }
        };
        OMP_WORKSHARE_REGION(work);
        const int tail = N % kC1Cols;
        if (tail != 0)
        {
            std::vector<float> scratch(static_cast<size_t>(M) * tail);
            gemm::run_fp32xbf16_skinny_matmul(A, B + static_cast<size_t>(N - tail) * K,
                                              scratch.data(), M, tail, K, true, 1.0f, 0.0f);
            for (int r = 0; r < M; ++r)
                for (int c = 0; c < tail; ++c)
                    C[static_cast<size_t>(r) * N + (N - tail) + c] = scratch[static_cast<size_t>(r) * tail + c];
        }
    }

    /**
     * C2: 16 rows per AVX-512 lane set, one scalar weight per K step; the 16
     * activation operands are gathered (A rows are K-strided; the alternative
     * 16-column B gather is equally strided). The gather caveat is reported
     * with the results.
     */
    void candidateC2(const float *A, const uint16_t *B, float *C, int M, int N, int K)
    {
#if defined(__AVX512F__)
        const int row_groups = M / kC2Rows;
        auto work = [&]()
        {
#pragma omp for collapse(2) schedule(static)
            for (int rg = 0; rg < row_groups; ++rg)
                for (int col = 0; col < N; ++col)
                {
                    const int first = rg * kC2Rows;
                    const __m512i base = _mm512_set_epi32(15 * K, 14 * K, 13 * K, 12 * K,
                                                          11 * K, 10 * K, 9 * K, 8 * K,
                                                          7 * K, 6 * K, 5 * K, 4 * K,
                                                          3 * K, 2 * K, 1 * K, 0 * K);
                    __m512 acc = _mm512_setzero_ps();
                    for (int kk = 0; kk < K; ++kk)
                    {
                        const float b = simd::bf16_to_fp32(B[static_cast<size_t>(col) * K + kk]);
                        const __m512i idx = _mm512_add_epi32(base, _mm512_set1_epi32(kk));
                        const __m512 a = _mm512_i32gather_ps(idx, A + static_cast<size_t>(first) * K, 4);
                        acc = _mm512_fmadd_ps(a, _mm512_set1_ps(b), acc);
                    }
                    alignas(64) float lanes[kC2Rows];
                    _mm512_store_ps(lanes, acc);
                    for (int tr = 0; tr < kC2Rows; ++tr)
                    {
                        const size_t idx = static_cast<size_t>(first + tr) * N + col;
                        C[idx] = gemm::completeSkinnyMatmulValue(lanes[tr], 1.0f, 0.0f, C + idx);
                    }
                }
        };
        OMP_WORKSHARE_REGION(work);
        const int tail_rows = M - row_groups * kC2Rows;
        if (tail_rows != 0)
            gemm::run_fp32xbf16_skinny_matmul(A + static_cast<size_t>(M - tail_rows) * K, B,
                                              C + static_cast<size_t>(M - tail_rows) * N,
                                              tail_rows, N, K, true, 1.0f, 0.0f);
#else
        (void)A; (void)B; (void)C; (void)M; (void)N; (void)K;
        throw std::runtime_error("C2 not built: __AVX512F__ is not defined");
#endif
    }

    /** Pack N x K BF16 (row-major [N][K]) into k-major 16-column groups. */
    void packBF16NxK(const uint16_t *src, uint16_t *dst, int N, int K)
    {
        const int groups = N / kC3Cols;
        auto work = [&]()
        {
#pragma omp for schedule(static)
            for (int g = 0; g < groups; ++g)
                for (int kk = 0; kk < K; ++kk)
                {
                    uint16_t *out = dst + (static_cast<size_t>(g) * K + kk) * kC3Cols;
                    for (int c = 0; c < kC3Cols; ++c)
                        out[c] = src[static_cast<size_t>(g * kC3Cols + c) * K + kk];
                }
        };
        OMP_WORKSHARE_REGION(work);
    }

    /**
     * C3: packed 16-column k-major weights, AVX-512 vector FMA with four
     * accumulators (one per row of the 4-row tile). Every lane is one
     * independent chain in unchanged K order; column tail via production.
     */
    void candidateC3(const uint16_t *packed, const float *A, const uint16_t *B, float *C,
                     int M, int N, int K)
    {
#if defined(__AVX512F__)
        const int row_tiles = (M + kRowTile - 1) / kRowTile;
        const int n_groups = N / kC3Cols;
        auto work = [&]()
        {
#pragma omp for collapse(2) schedule(static)
            for (int rt = 0; rt < row_tiles; ++rt)
                for (int g = 0; g < n_groups; ++g)
                {
                    const int first = rt * kRowTile;
                    const int tile_rows = std::min(M, first + kRowTile) - first;
                    __m512 acc[kRowTile];
                    for (int tr = 0; tr < kRowTile; ++tr)
                        acc[tr] = _mm512_setzero_ps();
                    for (int kk = 0; kk < K; ++kk)
                    {
                        const __m512i w = _mm512_cvtepu16_epi32(
                            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(
                                packed + (static_cast<size_t>(g) * K + kk) * kC3Cols)));
                        const __m512 bf = _mm512_castsi512_ps(_mm512_slli_epi32(w, 16));
                        for (int tr = 0; tr < tile_rows; ++tr)
                            acc[tr] = _mm512_fmadd_ps(
                                _mm512_set1_ps(A[static_cast<size_t>(first + tr) * K + kk]), bf, acc[tr]);
                    }
                    for (int tr = 0; tr < tile_rows; ++tr)
                    {
                        alignas(64) float lanes[kC3Cols];
                        _mm512_store_ps(lanes, acc[tr]);
                        for (int c = 0; c < kC3Cols; ++c)
                        {
                            const size_t idx = static_cast<size_t>(first + tr) * N + g * kC3Cols + c;
                            C[idx] = gemm::completeSkinnyMatmulValue(lanes[c], 1.0f, 0.0f, C + idx);
                        }
                    }
                }
        };
        OMP_WORKSHARE_REGION(work);
        const int tail = N % kC3Cols;
        if (tail != 0)
        {
            std::vector<float> scratch(static_cast<size_t>(M) * tail);
            gemm::run_fp32xbf16_skinny_matmul(A, B + static_cast<size_t>(N - tail) * K,
                                              scratch.data(), M, tail, K, true, 1.0f, 0.0f);
            for (int r = 0; r < M; ++r)
                for (int c = 0; c < tail; ++c)
                    C[static_cast<size_t>(r) * N + (N - tail) + c] = scratch[static_cast<size_t>(r) * tail + c];
        }
#else
        (void)packed; (void)A; (void)B; (void)C; (void)M; (void)N; (void)K;
        throw std::runtime_error("C3 not built: __AVX512F__ is not defined");
#endif
    }

    struct RunResult
    {
        double best_ms;
        double max_ms;
        double mean_ms;
    };

    template <typename Fn>
    RunResult bestOfFive(Fn &&kernel, const float *A, const uint16_t *B, float *C,
                         int M, int N, int K)
    {
        kernel(A, B, C, M, N, K); // untimed warm-up on the same buffers
        std::vector<double> samples;
        samples.reserve(5);
        for (int rep = 0; rep < 5; ++rep)
            samples.push_back(timedCall([&]() { kernel(A, B, C, M, N, K); }));
        const auto [lo, hi] = std::minmax_element(samples.begin(), samples.end());
        double sum = 0.0;
        for (double s : samples)
            sum += s;
        return {*lo, *hi, sum / samples.size()};
    }

    struct ShapeBuffers
    {
        ShapeDesc shape;
        int M;
        std::vector<float> A;
        std::vector<uint16_t> B;
        std::vector<float> C;      // guard words + output + guard words
        std::vector<uint16_t> packed;
        std::vector<float> reference; // production output copy (interior only)
    };

    ShapeBuffers makeBuffers(const ShapeDesc &shape, int M, uint64_t seed, int data_kind)
    {
        ShapeBuffers buf;
        buf.shape = shape;
        buf.M = M;
        buf.A.resize(static_cast<size_t>(M) * shape.k);
        buf.B.resize(static_cast<size_t>(shape.n) * shape.k);
        if (data_kind == 0)
        {
            fillFiniteA(buf.A.data(), buf.A.size(), seed);
            fillFiniteB(buf.B.data(), buf.B.size(), seed + 0x12345ull);
        }
        else
        {
            fillOverflowA(buf.A.data(), buf.A.size(), seed);
            fillOverflowB(buf.B.data(), buf.B.size(), seed + 0x12345ull);
        }
        buf.C.resize(static_cast<size_t>(M) * shape.n + 2 * kGuardWords, kGuard);
        buf.packed.resize(static_cast<size_t>(shape.n) * shape.k);
        return buf;
    }

    float *outputOf(ShapeBuffers &buf) { return buf.C.data() + kGuardWords; }

    /** Full-buffer byte comparison (interior + both guard regions); returns false and prints the first word. */
    bool byteEqual(const char *kernel_name, const char *shape_name, int M, int N,
                   const float *reference, const float *candidate_out)
    {
        for (int i = 0; i < kGuardWords; ++i)
            if (candidate_out[i - kGuardWords] != kGuard)
            {
                std::printf("NOT_EQUAL %s shape=%s M=%d guard_before word %d\n",
                            kernel_name, shape_name, M, i);
                return false;
            }
        const size_t words = static_cast<size_t>(M) * N;
        if (std::memcmp(candidate_out, reference, words * sizeof(float)) != 0)
        {
            size_t idx = 0;
            while (idx < words && std::memcmp(candidate_out + idx, reference + idx, sizeof(float)) == 0)
                ++idx;
            uint32_t got = 0, want = 0;
            std::memcpy(&got, candidate_out + idx, sizeof(float));
            std::memcpy(&want, reference + idx, sizeof(float));
            std::printf("NOT_EQUAL %s shape=%s M=%d word=%zu row=%zu col=%zu got=0x%08x want=0x%08x\n",
                        kernel_name, shape_name, M, idx, idx / N, idx % N, got, want);
            return false;
        }
        for (int i = 0; i < kGuardWords; ++i)
            if (candidate_out[words + i] != kGuard)
            {
                std::printf("NOT_EQUAL %s shape=%s M=%d guard_after word %d\n",
                            kernel_name, shape_name, M, i);
                return false;
            }
        return true;
    }

    /**
     * Census of the production output words: finite non-zero, zero (any sign),
     * inf (any sign), NaN. The main test fails unless >= 99 % finite non-zero.
     */
    void censusProduction(const char *shape_name, int M, int N, const float *out)
    {
        size_t words = static_cast<size_t>(M) * N;
        size_t finite_nonzero = 0, zero = 0, inf = 0, nan = 0;
        for (size_t i = 0; i < words; ++i)
        {
            const float v = out[i];
            if (std::isnan(v))
                ++nan;
            else if (std::isinf(v))
                ++inf;
            else if (v == 0.0f)
                ++zero;
            else
                ++finite_nonzero;
        }
        std::printf("CENSUS shape=%s M=%d words=%zu finite_nonzero=%zu (%.2f %%) zero=%zu inf=%zu nan=%zu\n",
                    shape_name, M, words, finite_nonzero,
                    100.0 * static_cast<double>(finite_nonzero) / static_cast<double>(words),
                    zero, inf, nan);
        EXPECT_GE(finite_nonzero * 100u, 99u * words)
            << "production output census for " << shape_name << " M=" << M
            << " is not >= 99 % finite non-zero (finite_nonzero=" << finite_nonzero
            << " inf=" << inf << " nan=" << nan << " zero=" << zero << ")";
    }

    void printHeader()
    {
        std::printf("\n%-8s %-8s %-7s %6s %10s %10s %10s  %s\n",
                    "kernel", "shape", "threads", "M", "best_ms", "mean_ms", "max_ms", "bytes_equal");
    }

    void printRow(const char *kernel, const char *shape, int threads, int M, const RunResult &r,
                  const char *equal)
    {
        std::printf("%-8s %-8s %-7d %6d %10.3f %10.3f %10.3f  %s\n",
                    kernel, shape, threads, M, r.best_ms, r.mean_ms, r.max_ms, equal);
    }

    /** One (shape, M, threads) timing: production then the requested candidates, each best-of-5. */
    void runTimingCase(const ShapeDesc &shape, int M, int threads,
                       bool with_c1, bool with_c2, bool with_c3)
    {
        ShapeBuffers buf = makeBuffers(shape, M, 0xabcdefull, 0);
        const float *A = buf.A.data();
        const uint16_t *B = buf.B.data();
        float *C = outputOf(buf);
        ThreadBudget budget(threads);
        // Production reference and its timing.
        const RunResult rp = bestOfFive(&productionKernel, A, B, C, M, shape.n, shape.k);
        buf.reference.assign(C, C + static_cast<size_t>(M) * shape.n);
        printRow("prod", shape.name, threads, M, rp, "ref");
        const auto compare = [&](const char *name, const RunResult &r)
        {
            const bool eq = byteEqual(name, shape.name, M, shape.n, buf.reference.data(), C);
            printRow(name, shape.name, threads, M, r, eq ? "yes" : "no");
        };
        if (with_c1)
        {
            const RunResult rc1 = bestOfFive(&candidateC1, A, B, C, M, shape.n, shape.k);
            compare("C1", rc1);
        }
        if (with_c2)
        {
            const RunResult rc2 = bestOfFive(&candidateC2, A, B, C, M, shape.n, shape.k);
            compare("C2", rc2);
        }
        if (with_c3)
        {
            const double pack_ms = timedCall([&]() { packBF16NxK(B, buf.packed.data(), shape.n, shape.k); });
            const uint16_t *packed = buf.packed.data();
            const RunResult rc3 = bestOfFive(
                [&](const float *a, const uint16_t *bb, float *cc, int m, int n, int k)
                { candidateC3(packed, a, bb, cc, m, n, k); },
                A, B, C, M, shape.n, shape.k);
            compare("C3", rc3);
            std::printf("pack %-8s %-7d %6d %10.3f ms  %9.3f MiB (grouped BF16, k-major 16-col)\n",
                        shape.name, threads, M, pack_ms,
                        static_cast<double>(shape.n) * shape.k * 2 / (1024.0 * 1024.0));
        }
    }

    /** Byte-equality of every candidate against production for one shape/M/threads. */
    void checkEqualityCase(const ShapeDesc &shape, int M, int threads, bool with_c3)
    {
        ShapeBuffers buf = makeBuffers(shape, M, 0xd5e4b11ull, 0);
        const float *A = buf.A.data();
        const uint16_t *B = buf.B.data();
        float *C = outputOf(buf);
        ThreadBudget budget(threads);
        productionKernel(A, B, C, M, shape.n, shape.k);
        censusProduction(shape.name, M, shape.n, C);
        buf.reference.assign(C, C + static_cast<size_t>(M) * shape.n);

        std::vector<float> cand(static_cast<size_t>(M) * shape.n + 2 * kGuardWords, kGuard);
        candidateC1(A, B, cand.data() + kGuardWords, M, shape.n, shape.k);
        EXPECT_TRUE(byteEqual("C1", shape.name, M, shape.n, buf.reference.data(), cand.data() + kGuardWords))
            << "C1 shape=" << shape.name << " M=" << M << " threads=" << threads;
        candidateC2(A, B, cand.data() + kGuardWords, M, shape.n, shape.k);
        EXPECT_TRUE(byteEqual("C2", shape.name, M, shape.n, buf.reference.data(), cand.data() + kGuardWords))
            << "C2 shape=" << shape.name << " M=" << M << " threads=" << threads;
        if (with_c3)
        {
            packBF16NxK(B, buf.packed.data(), shape.n, shape.k);
            candidateC3(buf.packed.data(), A, B, cand.data() + kGuardWords, M, shape.n, shape.k);
            EXPECT_TRUE(byteEqual("C3", shape.name, M, shape.n, buf.reference.data(), cand.data() + kGuardWords))
                << "C3 shape=" << shape.name << " M=" << M << " threads=" << threads;
        }
    }

} // namespace

/**
 * Byte-equality on the M7 test set with FINITE adversarial data (certified by
 * the census): both production shapes (plus N-nudged column-tail shapes and
 * the decode head), M in {1,2,3,4,5,7,882} (head: M in {1,5}), 1/8/32
 * threads, production alpha=1.0f, beta=0.0f, transpose_B=true and no row
 * selection (production uses none on this route). Every candidate output is
 * memcmp-compared with production over the full output plus guard words.
 */
TEST(DSV4DenseSkinny, ByteEqualityFullTestSet)
{
    const int threads_values[] = {1, 8, 32};
    const int m_values[] = {1, 2, 3, 4, 5, 7, 882};
    for (const ShapeDesc &shape : kShapes)
        for (int M : m_values)
            for (int threads : threads_values)
                checkEqualityCase(shape, M, threads, true);
    // Column tails: N nudged away from kC1Cols/kC3Cols alignment.
    for (const ShapeDesc &shape : kTailShapes)
        for (int M : {1, 7, 882})
            for (int threads : threads_values)
                checkEqualityCase(shape, M, threads, true);
    // Decode head (M=1) plus one grouped row.
    for (int M : {1, 5})
        for (int threads : threads_values)
            checkEqualityCase(kHeadShape, M, threads, true);
}

/**
 * The first M7 data set (1e30-scale operands) overflowed every output word -
 * found in review. This labelled census keeps the negative finding visible:
 * it asserts the first set is NOT a byte-equality test (0 % finite), and no
 * candidate result from it is reported anywhere.
 */
TEST(DSV4DenseSkinny, OverflowDataCensusSuperseded)
{
    ShapeDesc shape = kShapes[0];
    const int M = 7;
    ShapeBuffers buf = makeBuffers(shape, M, 0xd5e4b11ull, 1);
    const float *A = buf.A.data();
    const uint16_t *B = buf.B.data();
    float *C = outputOf(buf);
    ThreadBudget budget(32);
    productionKernel(A, B, C, M, shape.n, shape.k);
    size_t words = static_cast<size_t>(M) * shape.n;
    size_t finite = 0, inf = 0, nan = 0, zero = 0;
    for (size_t i = 0; i < words; ++i)
    {
        if (std::isnan(C[i])) ++nan;
        else if (std::isinf(C[i])) ++inf;
        else if (C[i] == 0.0f) ++zero;
        else ++finite;
    }
    std::printf("OVERFLOW_CENSUS shape=%s M=%d words=%zu finite=%zu inf=%zu nan=%zu zero=%zu\n",
                shape.name, M, words, finite, inf, nan, zero);
    ASSERT_EQ(finite, 0u) << "the 1e30-scale set must overflow every word (it is not an equality test)";
    ASSERT_GT(inf, 0u);
}

/** Timing at M=882 with 32 threads (default run; q_b and wo_b, all kernels). */
TEST(DSV4DenseSkinny, TimingM882_32Threads)
{
    printHeader();
    runTimingCase(kShapes[0], 882, 32, true, true, true);
    runTimingCase(kShapes[1], 882, 32, true, true, true);
}

/** Decode-shape timing M=1, 32 threads (q_b, wo_b, head); each row byte-compares its output. */
TEST(DSV4DenseSkinny, TimingM1_32Threads)
{
    printHeader();
    runTimingCase(kShapes[0], 1, 32, true, true, true);
    runTimingCase(kShapes[1], 1, 32, true, true, true);
    runTimingCase(kHeadShape, 1, 32, true, true, true);
}

/** Timing at M=6467, 32 threads (both shapes, all kernels). Long; DISABLED by default. */
TEST(DSV4DenseSkinny, DISABLED_TimingM6467_32Threads)
{
    printHeader();
    runTimingCase(kShapes[0], 6467, 32, true, true, true);
    runTimingCase(kShapes[1], 6467, 32, true, true, true);
}

/** Timing at M=6467, 8 threads. Long; DISABLED by default. */
TEST(DSV4DenseSkinny, DISABLED_TimingM6467_8Threads_q_b)
{
    printHeader();
    runTimingCase(kShapes[0], 6467, 8, true, true, true);
}

TEST(DSV4DenseSkinny, DISABLED_TimingM6467_8Threads_wo_b)
{
    printHeader();
    runTimingCase(kShapes[1], 6467, 8, true, true, true);
}

/** Timing at M=882, 8 threads and 1 thread. Long; DISABLED by default. */
TEST(DSV4DenseSkinny, DISABLED_TimingM882_8Threads)
{
    printHeader();
    runTimingCase(kShapes[0], 882, 8, true, true, true);
    runTimingCase(kShapes[1], 882, 8, true, true, true);
}

TEST(DSV4DenseSkinny, DISABLED_TimingM882_1Thread_q_b)
{
    printHeader();
    runTimingCase(kShapes[0], 882, 1, true, true, true);
}

TEST(DSV4DenseSkinny, DISABLED_TimingM882_1Thread_wo_b)
{
    printHeader();
    runTimingCase(kShapes[1], 882, 1, true, true, true);
}

/** Decode-shape timing M=1, 8 threads (head only; long); DISABLED by default. */
TEST(DSV4DenseSkinny, DISABLED_TimingM1_8Threads_head)
{
    printHeader();
    runTimingCase(kHeadShape, 1, 8, true, true, true);
}
