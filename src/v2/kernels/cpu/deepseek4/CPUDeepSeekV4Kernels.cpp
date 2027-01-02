/**
 * @file CPUDeepSeekV4Kernels.cpp
 * @brief CPU DeepSeek-V4 primitives: hyper-connections, compressor, indexer,
 *        sparse sink attention, grouped projection and sqrt-softplus routing.
 *
 * Every kernel distributes independent rows (or row x head tasks) through
 * nested-safe OpenMP worksharing; per-row arithmetic is sequential and fixed,
 * so results do not depend on worker count. Persistent attention state is
 * read from and written to packed records (DeepSeekV4KVFormat.h); the
 * current chunk's projections are read from its scratch, so only O(window)
 * raw rows and O(ratio) compressor state persist besides the pools. The
 * only heap use is the indexer's per-row (visible blocks) score vector.
 */
#include "kernels/cpu/attention/CPUPagedRows.h"
#include "kernels/cpu/attention/CPUTiledAttentionAMX.h"
#include "kernels/cpu/attention/CPUTiledAttentionConfig.h"
#include "kernels/cpu/attention/CPUTiledAttentionSIMD.h"
#include "../../deepseek4/DeepSeekV4Kernels.h"
#include "../../deepseek4/DeepSeekV4DSparkKernels.h"
#include "../../deepseek4/DeepSeekV4Math.h"
#include "../../deepseek4/DeepSeekV4VerifierCompressor.h"
#include "../../deepseek4/DeepSeekV4VerifierIndexer.h"
#include "../../deepseek4/DeepSeekV4NextNKernels.h"
#include "../../deepseek4/DeepSeekV4VerifierSparseAttention.h"
#include "../gemm/CPUSerialColumnDot.h"
#include "CPUPackedKeys.h"
#include "CPUDeepSeekV4TiledAttention.h"
#include "CPUResidualStreams.h"
#include "../../../utils/OpenMPUtils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::deepseek4
{
namespace
{
using namespace math;

/** @brief Throw a fatal configuration diagnostic. */
void require(bool condition, const char *message)
{
    if (!condition) throw std::invalid_argument(std::string("DeepSeekV4 CPU: ") + message);
}

/** @brief Validated host live row count. */
int liveRows(RowExtent extent)
{
    const int count = extent.liveRows ? *extent.liveRows : extent.rows;
    require(count >= 0 && count <= extent.rows, "live rows exceed admitted capacity");
    return count;
}

/** @brief Run @p function(task) for task in [0, count) with nested-safe worksharing. */
template <class Function>
void forTasks(int count, Function function)
{
    auto work = [&]() {
#pragma omp for schedule(static)
        for (int task = 0; task < count; ++task) function(task);
    };
    OMP_WORKSHARE_REGION(work);
}

/**
 * @brief First position of a chunk whose live rows carry contiguous positions.
 * @details Chunk-scratch readers address position p as row p - start; any
 * other row/position mapping is a fatal graph-construction defect.
 */
int contiguousStart(const std::int32_t *positions, int rows)
{
    const int start = positions[0];
    require(start >= 0, "positions must be non-negative");
    for (int r = 1; r < rows; ++r) require(positions[r] == start + r, "chunk positions must be contiguous");
    return start;
}

/** @brief Validate a quantization post-operation against the head geometry. */
void requireQuant(ActivationQuant quant, int headDim, int ropeDim)
{
    if (quant == ActivationQuant::FP8NopeBF16Rope)
        require(PackedKVEntryFormat{headDim, ropeDim}.valid(), "FP8 QAT requires nope width divisible by 64");
    else if (quant == ActivationQuant::HadamardE4M3)
        throw std::invalid_argument("DeepSeek-V4 E4M3 index queries require Hopper");
    else if (quant == ActivationQuant::HadamardFP4)
        require(PackedIndexerKeyFormat{headDim}.valid(), "Hadamard FP4 QAT requires a power-of-two width >= 32");
}

/** @return Workers of the enclosing team, or of the one that a workshare starts. */
int workerCount()
{
    return llaminar::v2::inLexicalWorkshare() ? omp_get_num_threads() : omp_get_max_threads();
}

/** @brief Precomputed RoPE inverse frequencies for one policy (avoids per-head powf). */
struct RopeFreqTable
{
    int pairs = 0;
    float freq[kMaxHeadDim / 2]{};

    explicit RopeFreqTable(const RopePolicy &policy) noexcept : pairs(policy.ropeDim / 2)
    {
        for (int p = 0; p < pairs; ++p)
            freq[p] = ropeFrequency(policy, p);
    }

    inline void cosSin(int position, bool inverse, float *cs_out) const noexcept
    {
        const float pos = static_cast<float>(position);
        for (int p = 0; p < pairs; ++p)
        {
            const float angle = pos * freq[p];
            cs_out[2 * p] = cosf(angle);
            cs_out[2 * p + 1] = inverse ? -sinf(angle) : sinf(angle);
        }
    }
};

#if defined(__GNUC__) && !defined(__clang__)
#define LLAMINAR_DSV4_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define LLAMINAR_DSV4_NO_CONTRACT
#endif

/** @brief Fold triangular causal work symmetrically across static OpenMP slices (bijection on [0, rows)). */
inline int foldCausalRow(int raw, int rows) noexcept
{
    return (raw & 1) ? (rows - 1 - (raw >> 1)) : (raw >> 1);
}

/** @brief Vectorized FP64 sum-of-squares (no FMA contraction) for RMSNorm in hcRead and headNormRope. */
LLAMINAR_DSV4_NO_CONTRACT inline double sumSquaresFP64(ISALevel isa, const float *x, int n) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    int i = 0;
    double ss = 0.0;
#if defined(__AVX512F__)
    if (isa >= ISALevel::AVX512 && n >= 8)
    {
        __m512d s0 = _mm512_setzero_pd();
        __m512d s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd();
        __m512d s3 = _mm512_setzero_pd();
        for (; i + 32 <= n; i += 32)
        {
            const __m512d d0 = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 0));
            const __m512d d1 = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 8));
            const __m512d d2 = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 16));
            const __m512d d3 = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 24));
            s0 = _mm512_add_pd(s0, _mm512_mul_pd(d0, d0));
            s1 = _mm512_add_pd(s1, _mm512_mul_pd(d1, d1));
            s2 = _mm512_add_pd(s2, _mm512_mul_pd(d2, d2));
            s3 = _mm512_add_pd(s3, _mm512_mul_pd(d3, d3));
        }
        s0 = _mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3));
        for (; i + 8 <= n; i += 8)
        {
            const __m512d d = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
            s0 = _mm512_add_pd(s0, _mm512_mul_pd(d, d));
        }
        ss = _mm512_reduce_add_pd(s0);
    }
    else
#endif
#if defined(__AVX2__)
    if (isa >= ISALevel::AVX2 && n >= 4)
    {
        __m256d s0 = _mm256_setzero_pd();
        __m256d s1 = _mm256_setzero_pd();
        __m256d s2 = _mm256_setzero_pd();
        __m256d s3 = _mm256_setzero_pd();
        for (; i + 16 <= n; i += 16)
        {
            const __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 0));
            const __m256d d1 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4));
            const __m256d d2 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 8));
            const __m256d d3 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 12));
            s0 = _mm256_add_pd(s0, _mm256_mul_pd(d0, d0));
            s1 = _mm256_add_pd(s1, _mm256_mul_pd(d1, d1));
            s2 = _mm256_add_pd(s2, _mm256_mul_pd(d2, d2));
            s3 = _mm256_add_pd(s3, _mm256_mul_pd(d3, d3));
        }
        s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
        for (; i + 4 <= n; i += 4)
        {
            const __m256d d = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
            s0 = _mm256_add_pd(s0, _mm256_mul_pd(d, d));
        }
        const __m128d lo = _mm256_castpd256_pd128(s0);
        const __m128d hi = _mm256_extractf128_pd(s0, 1);
        const __m128d sum2 = _mm_add_pd(lo, hi);
        ss = _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
    }
#endif
    (void)isa;
    for (; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    return ss;
}

/** @brief Exact elementwise `v[d] = (v[d] * inv) * (gain ? gain[d] : 1.0f)` (0-ULP identical across ISAs). */
LLAMINAR_DSV4_NO_CONTRACT inline void scaleGainInPlace(ISALevel isa, float *v, int n, float inv, const float *gain) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    int d = 0;
#if defined(__AVX512F__)
    if (isa >= ISALevel::AVX512)
    {
        const __m512 vinv = _mm512_set1_ps(inv);
        if (gain)
        {
            for (; d + 16 <= n; d += 16)
                _mm512_storeu_ps(v + d, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(v + d), vinv), _mm512_loadu_ps(gain + d)));
        }
        else
        {
            for (; d + 16 <= n; d += 16)
                _mm512_storeu_ps(v + d, _mm512_mul_ps(_mm512_loadu_ps(v + d), vinv));
        }
    }
    else
#endif
#if defined(__AVX2__)
    if (isa >= ISALevel::AVX2)
    {
        const __m256 vinv = _mm256_set1_ps(inv);
        if (gain)
        {
            for (; d + 8 <= n; d += 8)
                _mm256_storeu_ps(v + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(v + d), vinv), _mm256_loadu_ps(gain + d)));
        }
        else
        {
            for (; d + 8 <= n; d += 8)
                _mm256_storeu_ps(v + d, _mm256_mul_ps(_mm256_loadu_ps(v + d), vinv));
        }
    }
#endif
    (void)isa;
    if (gain)
        for (; d < n; ++d) v[d] = (v[d] * inv) * gain[d];
    else
        for (; d < n; ++d) v[d] = v[d] * inv;
}

/** @brief Rotate trailing rope channels using precomputed interleaved [cos, sin] (0-ULP identical across all ISAs & rotateTail). */
[[gnu::noinline]] LLAMINAR_DSV4_NO_CONTRACT void applyRopeTail(
    ISALevel isa, float *output, int dim, int pairs, const float *cs_tab) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float *tail = output + (dim - pairs * 2);
    int pair = 0;
#if defined(__AVX512F__)
    if (isa >= ISALevel::AVX512 && pairs >= 8)
    {
        for (; pair + 8 <= pairs; pair += 8)
        {
            const __m512 v = _mm512_loadu_ps(tail + 2 * pair);
            const __m512 x0 = _mm512_moveldup_ps(v);
            const __m512 x1 = _mm512_movehdup_ps(v);
            const __m512 cs = _mm512_loadu_ps(cs_tab + 2 * pair);
            const __m512 sc = _mm512_permute_ps(cs, 0xB1);
            const __m512 prod = _mm512_mul_ps(x1, sc);
            _mm512_storeu_ps(tail + 2 * pair, _mm512_fmaddsub_ps(x0, cs, prod));
        }
    }
    else
#endif
#if defined(__AVX2__) && defined(__FMA__)
    if (isa >= ISALevel::AVX2 && pairs >= 4)
    {
        for (; pair + 4 <= pairs; pair += 4)
        {
            const __m256 v = _mm256_loadu_ps(tail + 2 * pair);
            const __m256 x0 = _mm256_moveldup_ps(v);
            const __m256 x1 = _mm256_movehdup_ps(v);
            const __m256 cs = _mm256_loadu_ps(cs_tab + 2 * pair);
            const __m256 sc = _mm256_permute_ps(cs, 0xB1);
            const __m256 prod = _mm256_mul_ps(x1, sc);
            _mm256_storeu_ps(tail + 2 * pair, _mm256_fmaddsub_ps(x0, cs, prod));
        }
    }
#endif
    (void)isa;
    for (; pair < pairs; ++pair)
    {
        const float c = cs_tab[2 * pair];
        const float s = cs_tab[2 * pair + 1];
        const float x0 = tail[2 * pair];
        const float x1 = tail[2 * pair + 1];
        tail[2 * pair] = std::fma(x0, c, -(x1 * s));
        tail[2 * pair + 1] = std::fma(x0, s, x1 * c);
    }
}

/** @brief Exact 0-ULP SIMD Walsh-Hadamard transform (Sylvester order, scaled by n^-0.5). */
LLAMINAR_DSV4_NO_CONTRACT inline void hadamardSIMD(ISALevel isa, float *values, int n) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#if defined(__AVX512F__)
    if (isa >= ISALevel::AVX512 && n >= 16 && (n & 15) == 0)
    {
        auto stage1to8 = [](__m512 v) __attribute__((always_inline)) -> __m512 {
            // h = 1
            {
                const __m512 a = _mm512_moveldup_ps(v);
                const __m512 b = _mm512_movehdup_ps(v);
                v = _mm512_mask_mov_ps(_mm512_add_ps(a, b), __mmask16{0xAAAAu}, _mm512_sub_ps(a, b));
            }
            // h = 2
            {
                const __m512 a = _mm512_permute_ps(v, 0x44);
                const __m512 b = _mm512_permute_ps(v, 0xEE);
                v = _mm512_mask_mov_ps(_mm512_add_ps(a, b), __mmask16{0xCCCCu}, _mm512_sub_ps(a, b));
            }
            // h = 4
            {
                const __m512 a = _mm512_shuffle_f32x4(v, v, 0xA0);
                const __m512 b = _mm512_shuffle_f32x4(v, v, 0xF5);
                v = _mm512_mask_mov_ps(_mm512_add_ps(a, b), __mmask16{0xF0F0u}, _mm512_sub_ps(a, b));
            }
            // h = 8
            {
                const __m512 a = _mm512_shuffle_f32x4(v, v, 0x44);
                const __m512 b = _mm512_shuffle_f32x4(v, v, 0xEE);
                v = _mm512_mask_mov_ps(_mm512_add_ps(a, b), __mmask16{0xFF00u}, _mm512_sub_ps(a, b));
            }
            return v;
        };
        const __m512 vscale = _mm512_set1_ps(qat::hadamardScale(n));
        if (n == 128)
        {
            __m512 v[8];
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) v[k] = stage1to8(_mm512_loadu_ps(values + k * 16));
            auto bfly = [](__m512 &a, __m512 &b) __attribute__((always_inline)) {
                const __m512 sum = _mm512_add_ps(a, b);
                const __m512 diff = _mm512_sub_ps(a, b);
                a = sum;
                b = diff;
            };
            // h = 16
            bfly(v[0], v[1]); bfly(v[2], v[3]); bfly(v[4], v[5]); bfly(v[6], v[7]);
            // h = 32
            bfly(v[0], v[2]); bfly(v[1], v[3]); bfly(v[4], v[6]); bfly(v[5], v[7]);
            // h = 64
            bfly(v[0], v[4]); bfly(v[1], v[5]); bfly(v[2], v[6]); bfly(v[3], v[7]);
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) _mm512_storeu_ps(values + k * 16, _mm512_mul_ps(v[k], vscale));
            return;
        }
        for (int i = 0; i < n; i += 16)
            _mm512_storeu_ps(values + i, stage1to8(_mm512_loadu_ps(values + i)));
        for (int h = 16; h < n; h *= 2)
            for (int i = 0; i < n; i += 2 * h)
                for (int j = i; j < i + h; j += 16)
                {
                    const __m512 a = _mm512_loadu_ps(values + j);
                    const __m512 b = _mm512_loadu_ps(values + j + h);
                    _mm512_storeu_ps(values + j, _mm512_add_ps(a, b));
                    _mm512_storeu_ps(values + j + h, _mm512_sub_ps(a, b));
                }
        for (int i = 0; i < n; i += 16)
            _mm512_storeu_ps(values + i, _mm512_mul_ps(_mm512_loadu_ps(values + i), vscale));
        return;
    }
#endif
#if defined(__AVX2__)
    if (isa >= ISALevel::AVX2 && n >= 8 && (n & 7) == 0)
    {
        auto stage1to4 = [](__m256 v) __attribute__((always_inline)) -> __m256 {
            {
                const __m256 a = _mm256_moveldup_ps(v);
                const __m256 b = _mm256_movehdup_ps(v);
                v = _mm256_blend_ps(_mm256_add_ps(a, b), _mm256_sub_ps(a, b), 0xAA);
            }
            {
                const __m256 a = _mm256_permute_ps(v, 0x44);
                const __m256 b = _mm256_permute_ps(v, 0xEE);
                v = _mm256_blend_ps(_mm256_add_ps(a, b), _mm256_sub_ps(a, b), 0xCC);
            }
            {
                const __m256 a = _mm256_permute2f128_ps(v, v, 0x00);
                const __m256 b = _mm256_permute2f128_ps(v, v, 0x11);
                v = _mm256_blend_ps(_mm256_add_ps(a, b), _mm256_sub_ps(a, b), 0xF0);
            }
            return v;
        };
        for (int i = 0; i < n; i += 8)
            _mm256_storeu_ps(values + i, stage1to4(_mm256_loadu_ps(values + i)));
        for (int h = 8; h < n; h *= 2)
            for (int i = 0; i < n; i += 2 * h)
                for (int j = i; j < i + h; j += 8)
                {
                    const __m256 a = _mm256_loadu_ps(values + j);
                    const __m256 b = _mm256_loadu_ps(values + j + h);
                    _mm256_storeu_ps(values + j, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(values + j + h, _mm256_sub_ps(a, b));
                }
        const __m256 vscale = _mm256_set1_ps(qat::hadamardScale(n));
        for (int i = 0; i < n; i += 8)
            _mm256_storeu_ps(values + i, _mm256_mul_ps(_mm256_loadu_ps(values + i), vscale));
        return;
    }
#endif
    (void)isa;
    qat::hadamard(values, n);
}

/** @brief Exact 0-ULP SIMD QAT post-op (FP8NopeBF16Rope / HadamardFP4 / HadamardE4M3). */
LLAMINAR_DSV4_NO_CONTRACT inline void applyQatSIMD(
    ISALevel isa, ActivationQuant quant, float *values, int headDim, int ropeDim) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (quant == ActivationQuant::None)
        return;
    if (quant == ActivationQuant::FP8NopeBF16Rope)
    {
        const int nope = headDim - ropeDim;
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
            const __m512i sign_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
            const __m512 v448 = _mm512_set1_ps(448.0f);
            const __m512 vsub_thresh = _mm512_set1_ps(0.015625f);
            const __m512 v512 = _mm512_set1_ps(512.0f);
            const __m512 v_inv512 = _mm512_set1_ps(0.001953125f);
            const __m512i v257 = _mm512_set1_epi32(257);
            const __m512i v3 = _mm512_set1_epi32(3);
            const __m512i v121 = _mm512_set1_epi32(121);
            for (int b = 0; b < nope; b += kFP8BlockSize)
            {
                float *blk = values + b;
                const __m512 v0 = _mm512_loadu_ps(blk + 0);
                const __m512 v1 = _mm512_loadu_ps(blk + 16);
                const __m512 v2 = _mm512_loadu_ps(blk + 32);
                const __m512 v3v = _mm512_loadu_ps(blk + 48);
                auto abs_ps = [&](__m512 x) __attribute__((always_inline)) {
                    return _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), abs_mask));
                };
                // Put abs_ps first so x86 vmaxps treats NaN like fmaxf(0, abs).
                __m512 vmax = _mm512_max_ps(abs_ps(v0), _mm512_setzero_ps());
                vmax = _mm512_max_ps(abs_ps(v1), vmax);
                vmax = _mm512_max_ps(abs_ps(v2), vmax);
                vmax = _mm512_max_ps(abs_ps(v3v), vmax);
                const float amax = _mm512_reduce_max_ps(vmax);
                const int k = qat::fp8ScaleExponent(amax);
                const __m512 vinv = _mm512_set1_ps(qat::exp2i(-k));
                const __m512 vsc = _mm512_set1_ps(qat::exp2i(k));
                auto fq16 = [&](__m512 v) __attribute__((always_inline)) -> __m512 {
                    const __m512 x = _mm512_mul_ps(v, vinv);
                    const __m512i xi = _mm512_castps_si512(x);
                    const __m512i sign = _mm512_and_si512(xi, sign_mask);
                    const __m512 ax = _mm512_castsi512_ps(_mm512_and_si512(xi, abs_mask));
                    const __m512 a = _mm512_min_ps(ax, v448);
                    const __mmask16 is_sub = _mm512_cmp_ps_mask(a, vsub_thresh, _CMP_LT_OQ);
                    const __m512 mag_sub = _mm512_mul_ps(
                        _mm512_roundscale_ps(_mm512_mul_ps(a, v512), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                        v_inv512);
                    const __m512i e_biased = _mm512_max_epi32(_mm512_srli_epi32(_mm512_castps_si512(a), 23), v121);
                    const __m512 exp_up = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(v257, e_biased), 23));
                    const __m512 exp_dn = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(e_biased, v3), 23));
                    const __m512 mag_norm = _mm512_mul_ps(
                        _mm512_roundscale_ps(_mm512_mul_ps(a, exp_up), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                        exp_dn);
                    const __m512 mag = _mm512_mask_blend_ps(is_sub, mag_norm, mag_sub);
                    const __m512 signed_val = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(mag), sign));
                    return _mm512_mul_ps(signed_val, vsc);
                };
                _mm512_storeu_ps(blk + 0, fq16(v0));
                _mm512_storeu_ps(blk + 16, fq16(v1));
                _mm512_storeu_ps(blk + 32, fq16(v2));
                _mm512_storeu_ps(blk + 48, fq16(v3v));
            }
            const __m512i v7fff = _mm512_set1_epi32(0x7FFF);
            const __m512i v1 = _mm512_set1_epi32(1);
            const __m512i vhi = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
            int c = nope;
            for (; c + 16 <= headDim; c += 16)
            {
                const __m512i bits = _mm512_loadu_si512(values + c);
                const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), v1);
                const __m512i rounded = _mm512_and_si512(_mm512_add_epi32(_mm512_add_epi32(bits, v7fff), lsb), vhi);
                _mm512_storeu_si512(values + c, rounded);
            }
            for (; c < headDim; ++c) values[c] = qat::decodeBF16(qat::encodeBF16(values[c]));
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
            const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
            const __m256 v448 = _mm256_set1_ps(448.0f);
            const __m256 vsub_thresh = _mm256_set1_ps(0.015625f);
            const __m256 v512 = _mm256_set1_ps(512.0f);
            const __m256 v_inv512 = _mm256_set1_ps(0.001953125f);
            const __m256i v257 = _mm256_set1_epi32(257);
            const __m256i v3 = _mm256_set1_epi32(3);
            const __m256i v121 = _mm256_set1_epi32(121);
            for (int b = 0; b < nope; b += kFP8BlockSize)
            {
                float *blk = values + b;
                __m256 vmax = _mm256_setzero_ps();
                for (int i = 0; i < kFP8BlockSize; i += 8)
                {
                    const __m256 ax = _mm256_castsi256_ps(_mm256_and_si256(
                        _mm256_castps_si256(_mm256_loadu_ps(blk + i)), abs_mask));
                    vmax = _mm256_max_ps(ax, vmax);
                }
                const __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
                const __m128 m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                const float amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1)));
                const int k = qat::fp8ScaleExponent(amax);
                const __m256 vinv = _mm256_set1_ps(qat::exp2i(-k));
                const __m256 vsc = _mm256_set1_ps(qat::exp2i(k));
                for (int i = 0; i < kFP8BlockSize; i += 8)
                {
                    const __m256 x = _mm256_mul_ps(_mm256_loadu_ps(blk + i), vinv);
                    const __m256i xi = _mm256_castps_si256(x);
                    const __m256i sign = _mm256_and_si256(xi, sign_mask);
                    const __m256 ax = _mm256_castsi256_ps(_mm256_and_si256(xi, abs_mask));
                    const __m256 a = _mm256_min_ps(ax, v448);
                    const __m256 is_sub = _mm256_cmp_ps(a, vsub_thresh, _CMP_LT_OQ);
                    const __m256 mag_sub = _mm256_mul_ps(
                        _mm256_round_ps(_mm256_mul_ps(a, v512), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                        v_inv512);
                    const __m256i e_biased = _mm256_max_epi32(_mm256_srli_epi32(_mm256_castps_si256(a), 23), v121);
                    const __m256 exp_up = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(v257, e_biased), 23));
                    const __m256 exp_dn = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(e_biased, v3), 23));
                    const __m256 mag_norm = _mm256_mul_ps(
                        _mm256_round_ps(_mm256_mul_ps(a, exp_up), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                        exp_dn);
                    const __m256 mag = _mm256_blendv_ps(mag_norm, mag_sub, is_sub);
                    const __m256 signed_val = _mm256_castsi256_ps(_mm256_or_si256(_mm256_castps_si256(mag), sign));
                    _mm256_storeu_ps(blk + i, _mm256_mul_ps(signed_val, vsc));
                }
            }
            const __m256i v7fff = _mm256_set1_epi32(0x7FFF);
            const __m256i v1 = _mm256_set1_epi32(1);
            const __m256i vhi = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
            int c = nope;
            for (; c + 8 <= headDim; c += 8)
            {
                const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(values + c));
                const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), v1);
                const __m256i rounded = _mm256_and_si256(_mm256_add_epi32(_mm256_add_epi32(bits, v7fff), lsb), vhi);
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(values + c), rounded);
            }
            for (; c < headDim; ++c) values[c] = qat::decodeBF16(qat::encodeBF16(values[c]));
            return;
        }
#endif
        qat::apply(quant, values, headDim, ropeDim);
        return;
    }
    if (quant == ActivationQuant::HadamardE4M3)
    {
        hadamardSIMD(isa, values, headDim);
        return;
    }
    if (quant == ActivationQuant::HadamardFP4)
    {
        hadamardSIMD(isa, values, headDim);
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
            const __m512i sign_mask = _mm512_set1_epi32(static_cast<int>(0x80000000u));
            const __m512 v6 = _mm512_set1_ps(6.0f);
            const __m512 v4 = _mm512_set1_ps(4.0f);
            const __m512 v2 = _mm512_set1_ps(2.0f);
            const __m512 v1 = _mm512_set1_ps(1.0f);
            const __m512 v05 = _mm512_set1_ps(0.5f);
            for (int b = 0; b < headDim; b += kFP4BlockSize)
            {
                float *blk = values + b;
                const __m512 v0 = _mm512_loadu_ps(blk + 0);
                const __m512 v1v = _mm512_loadu_ps(blk + 16);
                const __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
                const __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1v), abs_mask));
                const float amax = _mm512_reduce_max_ps(_mm512_max_ps(a1, _mm512_max_ps(a0, _mm512_setzero_ps())));
                const int k = qat::fp4ScaleExponent(amax);
                const __m512 vinv = _mm512_set1_ps(qat::exp2i(-k));
                const __m512 vsc = _mm512_set1_ps(qat::exp2i(k));
                auto fq16 = [&](__m512 v) __attribute__((always_inline)) -> __m512 {
                    const __m512 x = _mm512_mul_ps(v, vinv);
                    const __m512i xi = _mm512_castps_si512(x);
                    const __m512i sign = _mm512_and_si512(xi, sign_mask);
                    const __m512 ax = _mm512_castsi512_ps(_mm512_and_si512(xi, abs_mask));
                    const __m512 a = _mm512_min_ps(ax, v6);
                    const __mmask16 lt2 = _mm512_cmp_ps_mask(a, v2, _CMP_LT_OQ);
                    const __mmask16 lt4 = _mm512_cmp_ps_mask(a, v4, _CMP_LT_OQ);
                    const __m512 s = _mm512_mask_blend_ps(lt2, _mm512_mask_blend_ps(lt4, v05, v1), v2);
                    const __m512 inv_s = _mm512_mask_blend_ps(lt2, _mm512_mask_blend_ps(lt4, v2, v1), v05);
                    const __m512 mag = _mm512_mul_ps(
                        _mm512_roundscale_ps(_mm512_mul_ps(a, s), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                        inv_s);
                    const __m512 signed_val = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(mag), sign));
                    return _mm512_mul_ps(signed_val, vsc);
                };
                _mm512_storeu_ps(blk + 0, fq16(v0));
                _mm512_storeu_ps(blk + 16, fq16(v1v));
            }
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
            const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
            const __m256 v6 = _mm256_set1_ps(6.0f);
            const __m256 v4 = _mm256_set1_ps(4.0f);
            const __m256 v2 = _mm256_set1_ps(2.0f);
            const __m256 v1 = _mm256_set1_ps(1.0f);
            const __m256 v05 = _mm256_set1_ps(0.5f);
            for (int b = 0; b < headDim; b += kFP4BlockSize)
            {
                float *blk = values + b;
                __m256 vmax = _mm256_setzero_ps();
                for (int i = 0; i < kFP4BlockSize; i += 8)
                {
                    const __m256 ax = _mm256_castsi256_ps(_mm256_and_si256(
                        _mm256_castps_si256(_mm256_loadu_ps(blk + i)), abs_mask));
                    vmax = _mm256_max_ps(ax, vmax);
                }
                const __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
                const __m128 m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                const float amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1)));
                const int k = qat::fp4ScaleExponent(amax);
                const __m256 vinv = _mm256_set1_ps(qat::exp2i(-k));
                const __m256 vsc = _mm256_set1_ps(qat::exp2i(k));
                for (int i = 0; i < kFP4BlockSize; i += 8)
                {
                    const __m256 x = _mm256_mul_ps(_mm256_loadu_ps(blk + i), vinv);
                    const __m256i xi = _mm256_castps_si256(x);
                    const __m256i sign = _mm256_and_si256(xi, sign_mask);
                    const __m256 ax = _mm256_castsi256_ps(_mm256_and_si256(xi, abs_mask));
                    const __m256 a = _mm256_min_ps(ax, v6);
                    const __m256 lt2 = _mm256_cmp_ps(a, v2, _CMP_LT_OQ);
                    const __m256 lt4 = _mm256_cmp_ps(a, v4, _CMP_LT_OQ);
                    const __m256 s = _mm256_blendv_ps(_mm256_blendv_ps(v05, v1, lt4), v2, lt2);
                    const __m256 inv_s = _mm256_blendv_ps(_mm256_blendv_ps(v2, v1, lt4), v05, lt2);
                    const __m256 mag = _mm256_mul_ps(
                        _mm256_round_ps(_mm256_mul_ps(a, s), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                        inv_s);
                    const __m256 signed_val = _mm256_castsi256_ps(_mm256_or_si256(_mm256_castps_si256(mag), sign));
                    _mm256_storeu_ps(blk + i, _mm256_mul_ps(signed_val, vsc));
                }
            }
            return;
        }
#endif
        for (int b = 0; b < headDim; b += kFP4BlockSize) qat::fakeQuantFP4Block(values + b, kFP4BlockSize);
    }
}

/**
 * @brief The pool blocks that one row selected, in slot order.
 * @details A negative slot holds no block and may stand anywhere in the row. The indexers leave them only at the end, so the
 * ids are read in place; only a row with a block behind an empty slot gets a packed copy.
 */
class SelectedBlocks
{
public:
    SelectedBlocks() = default;
    SelectedBlocks(const std::int32_t *slots, int topK) : slots_(slots)
    {
        const auto *const end = slots + topK;
        const auto *const empty = std::find_if(slots, end, [](std::int32_t id) { return id < 0; });
        count_ = static_cast<int>(empty - slots);
        if (std::all_of(empty, end, [](std::int32_t id) { return id < 0; })) return;
        std::copy_if(slots, end, std::back_inserter(packed_), [](std::int32_t id) { return id >= 0; });
        count_ = static_cast<int>(packed_.size());
    }
    int count() const { return count_; }
    std::int32_t operator[](int i) const { return packed_.empty() ? slots_[i] : packed_[static_cast<std::size_t>(i)]; }

private:
    const std::int32_t *slots_ = nullptr;
    int count_ = 0;
    std::vector<std::int32_t> packed_;
};

/**
 * @brief Attend with every head of @p rows rows, several heads of one row per task.
 * @details A decoded key costs about as much as two heads that attend to it, so a task shares its keys among as many
 * heads as it can without leaving workers idle.
 * @param position `position(row)` for the rotation.
 * @param keys `keys(row)` returns a pair: the number of keys, and `key(i, buffer)` as cpu_keys::attend takes it.
 */
template <class Position, class Keys>
void attendRows(int rows, int heads, int dim, float scale, const RopePolicy &rope, const float *query, const float *sinks,
    float *output, Position position, Keys keys)
{
    const auto isa = activeISALevel();
    const RopeFreqTable freqs(rope);
    const int width = cpu_keys::unitsPerTask(rows, heads, cpu_keys::kTaskHeads, 2, workerCount()), groups = (heads + width - 1) / width;
    const int total_tasks = rows * groups;
    auto run_task = [&](int task) {
        const int row = foldCausalRow(task / groups, rows), head = task % groups * width, count = std::min(width, heads - head);
        const auto offset = (static_cast<std::size_t>(row) * heads + head) * dim;
        const auto [visible, key] = keys(row);
        cpu_keys::attend(isa, query + offset, sinks + head, count, dim, scale, visible, key, output + offset);
        if (freqs.pairs > 0)
        {
            float cs_tab[kMaxHeadDim];
            freqs.cosSin(position(row), true, cs_tab);
            for (int h = 0; h < count; ++h)
                applyRopeTail(isa, output + offset + static_cast<std::size_t>(h) * dim, dim, freqs.pairs, cs_tab);
        }
    };
    if (total_tasks >= 32)
    {
        auto work = [&]() {
#pragma omp for schedule(dynamic, 4)
            for (int task = 0; task < total_tasks; ++task) run_task(task);
        };
        OMP_WORKSHARE_REGION(work);
    }
    else
    {
        forTasks(total_tasks, run_task);
    }
}

/** @brief Index queries of a few rows, their score scratch, and where their selection goes. */
struct IndexSelection
{
    int rows, heads, topK;
    const PackedIndexerKeyFormat &format;
    const float *query, *weights; ///< [rows, heads, headDim] and [rows, heads].
    float weightScale;
    float *scores; ///< [rows, stride]; every visible block of a row is written.
    std::size_t stride;
    std::int32_t *selected; ///< [rows, topK].
};

/** @brief Unpack 16 MXFP4 bytes (32 E2M1 nibbles) into 32 exact signed int8 (`2*e2m1 in [-12,12]`). */
inline void unpackMXFP4Block32I8(const std::uint8_t *src16, std::int8_t *dst32) noexcept
{
    alignas(16) static constexpr std::int8_t kLut[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12,
    };
#if defined(__AVX2__) || defined(__AVX512F__)
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i *>(kLut));
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src16));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo_v = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
    const __m128i hi_v = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst32 + 0), _mm_unpacklo_epi8(lo_v, hi_v));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst32 + 16), _mm_unpackhi_epi8(lo_v, hi_v));
#else
    for (int j = 0; j < 16; ++j)
    {
        const std::uint8_t pair = src16[j];
        dst32[2 * j + 0] = kLut[pair & 0xFu];
        dst32[2 * j + 1] = kLut[pair >> 4];
    }
#endif
}

/** @brief Unpack 16 MXFP4 bytes (32 E2M1 nibbles) into 32 unsigned-shifted bytes (`2*e2m1 + 12 in [0,24]`). */
inline void unpackMXFP4Block32U8Plus12(const std::uint8_t *src16, std::uint8_t *dst32) noexcept
{
    alignas(16) static constexpr std::uint8_t kLut[16] = {
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0,
    };
#if defined(__AVX2__) || defined(__AVX512F__)
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i *>(kLut));
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src16));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo_v = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
    const __m128i hi_v = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst32 + 0), _mm_unpacklo_epi8(lo_v, hi_v));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst32 + 16), _mm_unpackhi_epi8(lo_v, hi_v));
#else
    for (int j = 0; j < 16; ++j)
    {
        const std::uint8_t pair = src16[j];
        dst32[2 * j + 0] = kLut[pair & 0xFu];
        dst32[2 * j + 1] = kLut[pair >> 4];
    }
#endif
}

/**
 * @brief 0-ULP exact 3-ISA INT8 block-32 indexer (`AMX TDPBSSD` / `AVX-512 VNNI` / `AVX2 vpmaddubsw`)
 *        fused with single-team `DeepSelectTopK`.
 * @return True if all query blocks satisfied the exact FP4-QAT integer contract and execution completed;
 *         false to fall back to the FP32 `IndexTile` scorer (e.g. non-FP4-QAT synthetic test queries).
 */
template <class Visible, class Entry>
bool selectIndexBlocksExactINT8(ISALevel isa, const IndexSelection &a, int most, Visible visible, Entry entry)
{
    using namespace llaminar2::cpu::tiled_attention;
    const int dim = a.format.headDim;
    if (a.format.fp8() || a.rows <= 0 || a.heads <= 0 || dim <= 0 || (dim % kFP4BlockSize) != 0 ||
        dim > kMaxHeadDim || most <= 0)
        return false;
    const bool use_amx = amx::availableINT8(isa);
    if (!use_amx && isa < ISALevel::AVX2)
        return false;

    const int n_blocks = dim / kFP4BlockSize;
    const auto caches = detectedAttentionCaches();
    const auto plan = computeAttentionCacheTilingPlan(dim, /*use_bf16=*/false, caches);
    const int k_bk = std::clamp(plan.bk_int8, 32, 64);
    const int amx_m_cap = (caches.l2_bytes >= 1024u * 1024u) ? 256 : 128;
    const int target_m_slab = use_amx ? amx_m_cap : 64;
    const int max_rows_slab = std::max(1, target_m_slab / a.heads);
    const int rows_per_slab = std::max(1, std::min(a.rows, max_rows_slab));
    const int num_row_slabs = (a.rows + rows_per_slab - 1) / rows_per_slab;
    const int num_key_chunks = (most + k_bk - 1) / k_bk;
    const int scale_off = a.format.scaleOffset();
    const auto scoresOf = [&](int row) { return a.scores + static_cast<std::size_t>(row) * a.stride; };
    const int workers = cpu_tiled::tiledWorkerCount();

    auto quantizeQueryRange = [&](int r0, int nr,
                                  std::vector<std::int8_t> &q_i8_buf,
                                  std::vector<int> &q_basis_buf,
                                  std::vector<std::int32_t> &q_sum_buf) noexcept -> bool {
        const int m_slab = nr * a.heads;
        q_i8_buf.resize(static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(m_slab) * 32u);
        q_basis_buf.resize(static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(m_slab));
        if (!use_amx)
            q_sum_buf.resize(static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(m_slab));
        for (int ml = 0; ml < m_slab; ++ml)
        {
            const int m_global = r0 * a.heads + ml;
            const float *q_head = a.query + static_cast<std::size_t>(m_global) * static_cast<std::size_t>(dim);
            for (int b = 0; b < n_blocks; ++b)
            {
                const float *q_blk = q_head + b * kFP4BlockSize;
                int max_class = 0;
                for (int i = 0; i < kFP4BlockSize; ++i)
                    max_class = std::max(max_class, qat::indexerExponentClass(q_blk[i]));
                const int basis = qat::indexerQueryBasis(max_class);
                const std::size_t bm = static_cast<std::size_t>(b) * static_cast<std::size_t>(m_slab) + static_cast<std::size_t>(ml);
                q_basis_buf[bm] = basis;
                std::int8_t *dst_q = q_i8_buf.data() + bm * 32u;
                std::int32_t sum_i = 0;
                for (int i = 0; i < kFP4BlockSize; ++i)
                {
                    int qi = 0;
                    if (!qat::indexerQueryInteger(q_blk[i], basis, qi))
                        return false;
                    dst_q[i] = static_cast<std::int8_t>(qi);
                    sum_i += qi;
                }
                if (!use_amx)
                    q_sum_buf[bm] = sum_i;
            }
        }
        return true;
    };

    auto scoreChunkINT8 = [&](int r0, int nr, int kb, int bk,
                              const std::int8_t *q_i8_ptr,
                              const int *q_basis_ptr,
                              const std::int32_t *q_sum_ptr,
                              std::vector<std::int8_t> &a_slab_pad,
                              std::vector<std::int32_t> &c_i32,
                              std::vector<float> &dot_buf,
                              std::int8_t *key_i8,
                              std::uint8_t *key_u8,
                              std::int8_t *b_vnni,
                              float *key_scale,
                              float *row_score,
                              const std::uint8_t **entries) noexcept {
        const int m_slab = nr * a.heads;
        for (int k = 0; k < bk; ++k)
            entries[k] = entry(kb + k);

        std::memset(dot_buf.data(), 0, static_cast<std::size_t>(m_slab) * static_cast<std::size_t>(bk) * sizeof(float));

        for (int b = 0; b < n_blocks; ++b)
        {
            const int nib_off = b * (kFP4BlockSize / 2);
            const std::size_t b_off = static_cast<std::size_t>(b) * static_cast<std::size_t>(m_slab);
            if (use_amx)
            {
                for (int k = 0; k < bk; ++k)
                {
                    unpackMXFP4Block32I8(entries[k] + nib_off, key_i8 + k * 32);
                    key_scale[k] = qat::exp2i(static_cast<int>(entries[k][scale_off + b]) - 127);
                }
                amx::packINT8KeysBlock32ToVNNI4AMX(key_i8, bk, 32, b_vnni);
                const std::int8_t *a_ptr = q_i8_ptr + b_off * 32u;
                if ((m_slab % 16) != 0)
                {
                    const int m_pad = ((m_slab + 15) / 16) * 16;
                    if (a_slab_pad.size() < static_cast<std::size_t>(m_pad) * 32u)
                        a_slab_pad.resize(static_cast<std::size_t>(m_pad) * 32u);
                    std::memcpy(a_slab_pad.data(), a_ptr, static_cast<std::size_t>(m_slab) * 32u);
                    std::memset(a_slab_pad.data() + static_cast<std::size_t>(m_slab) * 32u, 0,
                                static_cast<std::size_t>(m_pad - m_slab) * 32u);
                    a_ptr = a_slab_pad.data();
                }
                amx::gemmINT8Block32AMX(a_ptr, b_vnni, m_slab, bk, c_i32.data(), bk);
            }
            else
            {
                for (int k = 0; k < bk; ++k)
                {
                    unpackMXFP4Block32U8Plus12(entries[k] + nib_off, key_u8 + k * 32);
                    key_scale[k] = qat::exp2i(static_cast<int>(entries[k][scale_off + b]) - 127);
                }
                llaminar2::cpu::tiled_attention::simd::gemmINT8Block32ExactSIMD(
                    isa, q_i8_ptr + b_off * 32u, 32, q_sum_ptr + b_off, m_slab,
                    key_u8, 32, bk, c_i32.data(), bk);
            }

            // Exact ascending-block fold: dot[m, k] = fmaRn(indexerBlockValue(C[m, k], basis), key_scale[k], dot[m, k]).
            const int *basis_b = q_basis_ptr + b_off;
            for (int m = 0; m < m_slab; ++m)
            {
                const int e = basis_b[m] - 151;
                const int first_e = e < -126 ? -126 : e;
                const float s1 = qat::exp2i(first_e);
                const float s2 = qat::exp2i(e - first_e);
                const std::int32_t *c_row = c_i32.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(bk);
                float *d_row = dot_buf.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(bk);
                int k = 0;
#if defined(__AVX512F__)
                if (isa >= ISALevel::AVX512)
                {
                    const __m512 vs1 = _mm512_set1_ps(s1);
                    const __m512 vs2 = _mm512_set1_ps(s2);
                    for (; k + 16 <= bk; k += 16)
                    {
                        const __m512 cf = _mm512_cvtepi32_ps(_mm512_loadu_si512(c_row + k));
                        const __m512 blk = _mm512_mul_ps(_mm512_mul_ps(cf, vs1), vs2);
                        const __m512 ksc = _mm512_loadu_ps(key_scale + k);
                        _mm512_storeu_ps(d_row + k, _mm512_fmadd_ps(blk, ksc, _mm512_loadu_ps(d_row + k)));
                    }
                }
                else
#endif
#if defined(__AVX2__) && defined(__FMA__)
                if (isa >= ISALevel::AVX2)
                {
                    const __m256 vs1 = _mm256_set1_ps(s1);
                    const __m256 vs2 = _mm256_set1_ps(s2);
                    for (; k + 8 <= bk; k += 8)
                    {
                        const __m256 cf = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(c_row + k)));
                        const __m256 blk = _mm256_mul_ps(_mm256_mul_ps(cf, vs1), vs2);
                        const __m256 ksc = _mm256_loadu_ps(key_scale + k);
                        _mm256_storeu_ps(d_row + k, _mm256_fmadd_ps(blk, ksc, _mm256_loadu_ps(d_row + k)));
                    }
                }
#endif
                for (; k < bk; ++k)
                {
                    const float blk = qat::mulRn(qat::mulRn(static_cast<float>(c_row[k]), s1), s2);
                    d_row[k] = qat::fmaRn(blk, key_scale[k], d_row[k]);
                }
            }
        }

        // Exact ascending-head ReLU-weighted accumulation into a.scores[row, kb .. kb + vis_bk).
        for (int rl = 0; rl < nr; ++rl)
        {
            const int row = r0 + rl;
            const int vis_bk = std::min(bk, std::max(0, visible(row) - kb));
            if (vis_bk <= 0)
                continue;
            std::memset(row_score, 0, static_cast<std::size_t>(vis_bk) * sizeof(float));
            const float *w_row = a.weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(a.heads);
            for (int h = 0; h < a.heads; ++h)
            {
                const float w = qat::mulRn(w_row[h], a.weightScale);
                const float *d_row = dot_buf.data() + static_cast<std::size_t>(rl * a.heads + h) * static_cast<std::size_t>(bk);
                int k = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
                if (isa >= ISALevel::AVX512)
                {
                    const __m512 vw = _mm512_set1_ps(w);
                    for (; k + 16 <= vis_bk; k += 16)
                    {
                        const __m512 d = _mm512_loadu_ps(d_row + k);
                        const __m512 r = cpu_keys::detail::relu(d);
                        _mm512_storeu_ps(row_score + k, _mm512_fmadd_ps(r, vw, _mm512_loadu_ps(row_score + k)));
                    }
                }
                else
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
                if (isa >= ISALevel::AVX2)
                {
                    const __m256 vw = _mm256_set1_ps(w);
                    for (; k + 8 <= vis_bk; k += 8)
                    {
                        const __m256 d = _mm256_loadu_ps(d_row + k);
                        const __m256 r = cpu_keys::detail::relu(d);
                        _mm256_storeu_ps(row_score + k, _mm256_fmadd_ps(r, vw, _mm256_loadu_ps(row_score + k)));
                    }
                }
#endif
                for (; k < vis_bk; ++k)
                    row_score[k] = qat::fmaRn(qat::reluBits(d_row[k]), w, row_score[k]);
            }
            std::memcpy(scoresOf(row) + kb, row_score, static_cast<std::size_t>(vis_bk) * sizeof(float));
        }
    };

    // Prefill path (num_row_slabs >= workers): each worker owns complete causal-folded row slabs
    // with L1-hot thread-private query tiles (zero cross-thread stack sharing, zero inner barriers!).
    if (num_row_slabs >= workers)
    {
        auto run_slabs = [&]() {
            amx::AttentionAMXRegionGuard amx_guard;
            const int max_m_slab = rows_per_slab * a.heads;
            const int max_m_pad = ((max_m_slab + 15) / 16) * 16;
            std::vector<std::int8_t> slab_q_i8;
            std::vector<int> slab_q_basis;
            std::vector<std::int32_t> slab_q_sum;
            std::vector<std::int8_t> a_slab_pad(use_amx && (max_m_slab % 16 != 0) ? static_cast<std::size_t>(max_m_pad) * 32u : 0u, 0);
            std::vector<std::int32_t> c_i32(static_cast<std::size_t>(max_m_slab) * static_cast<std::size_t>(k_bk));
            std::vector<float> dot_buf(static_cast<std::size_t>(max_m_slab) * static_cast<std::size_t>(k_bk));
            alignas(64) std::int8_t key_i8[64 * 32];
            alignas(64) std::uint8_t key_u8[64 * 32];
            alignas(64) std::int8_t b_vnni[4 * 512];
            alignas(64) float key_scale[64];
            alignas(64) float row_score[64];
            const std::uint8_t *entries[64];
            DeepSelectWorkspace ds_ws;

#pragma omp for schedule(dynamic, 1)
            for (int raw_slab = 0; raw_slab < num_row_slabs; ++raw_slab)
            {
                const int slab = foldCausalRow(raw_slab, num_row_slabs);
                const int r0 = slab * rows_per_slab;
                const int r1 = std::min(a.rows, r0 + rows_per_slab);
                const int nr = r1 - r0;
                int max_vis = 0;
                for (int r = r0; r < r1; ++r)
                    max_vis = std::max(max_vis, visible(r));

                if (max_vis > 0)
                {
                    if (quantizeQueryRange(r0, nr, slab_q_i8, slab_q_basis, slab_q_sum))
                    {
                        for (int kb = 0; kb < max_vis; kb += k_bk)
                        {
                            const int bk = std::min(k_bk, max_vis - kb);
                            scoreChunkINT8(r0, nr, kb, bk, slab_q_i8.data(), slab_q_basis.data(), slab_q_sum.data(),
                                           a_slab_pad, c_i32, dot_buf, key_i8, key_u8, b_vnni, key_scale, row_score, entries);
                        }
                    }
                    else
                    {
                        // Exact FP32 IndexTile fallback for non-FP4-QAT synthetic query rows in this slab.
                        constexpr int tileKeys = cpu_keys::kTileKeys;
                        cpu_keys::IndexTile tile;
                        for (int r = r0; r < r1; ++r)
                        {
                            const int end = visible(r);
                            const auto head = static_cast<std::size_t>(r) * a.heads;
                            for (int first = 0; first < end; first += tileKeys)
                            {
                                const int count = std::min(tileKeys, end - first);
                                const std::uint8_t *keys[tileKeys];
                                for (int k = 0; k < count; ++k) keys[k] = entry(first + k);
                                cpu_keys::gather(isa, a.format, keys, count, tile);
                                cpu_keys::scores(isa, a.query + head * dim, a.weights + head, a.heads, a.weightScale,
                                                 dim, tile, count, scoresOf(r) + first);
                            }
                        }
                    }
                }
                for (int r = r0; r < r1; ++r)
                {
                    ds_ws.selectFromScores(isa, scoresOf(r), visible(r), a.topK,
                                           a.selected + static_cast<std::size_t>(r) * static_cast<std::size_t>(a.topK));
                }
            }
        };
        OMP_WORKSHARE_REGION(run_slabs);
        return true;
    }

    // Small-row / decode path (num_row_slabs < workers): quantize tiny `a.rows * a.heads` query bank
    // before worksharing (deterministic & read-only inside both standalone and retained teams), then
    // split key chunks across all workers writing disjoint slices of caller-shared `a.scores`.
    std::vector<std::int8_t> small_q_i8;
    std::vector<int> small_q_basis;
    std::vector<std::int32_t> small_q_sum;
    if (!quantizeQueryRange(0, a.rows, small_q_i8, small_q_basis, small_q_sum))
        return false;

    auto run_small = [&]() {
        amx::AttentionAMXRegionGuard amx_guard;
        const int m_tot = a.rows * a.heads;
        const int m_pad = ((m_tot + 15) / 16) * 16;
        std::vector<std::int8_t> a_slab_pad(use_amx && (m_tot % 16 != 0) ? static_cast<std::size_t>(m_pad) * 32u : 0u, 0);
        std::vector<std::int32_t> c_i32(static_cast<std::size_t>(m_tot) * static_cast<std::size_t>(k_bk));
        std::vector<float> dot_buf(static_cast<std::size_t>(m_tot) * static_cast<std::size_t>(k_bk));
        alignas(64) std::int8_t key_i8[64 * 32];
        alignas(64) std::uint8_t key_u8[64 * 32];
        alignas(64) std::int8_t b_vnni[4 * 512];
        alignas(64) float key_scale[64];
        alignas(64) float row_score[64];
        const std::uint8_t *entries[64];

#pragma omp for schedule(static)
        for (int kc = 0; kc < num_key_chunks; ++kc)
        {
            const int kb = kc * k_bk;
            const int bk = std::min(k_bk, most - kb);
            scoreChunkINT8(0, a.rows, kb, bk, small_q_i8.data(), small_q_basis.data(), small_q_sum.data(),
                           a_slab_pad, c_i32, dot_buf, key_i8, key_u8, b_vnni, key_scale, row_score, entries);
        }

        DeepSelectWorkspace ds_ws;
#pragma omp for schedule(static)
        for (int raw = 0; raw < a.rows; ++raw)
        {
            const int row = foldCausalRow(raw, a.rows);
            ds_ws.selectFromScores(isa, scoresOf(row), visible(row), a.topK,
                                   a.selected + static_cast<std::size_t>(row) * static_cast<std::size_t>(a.topK));
        }
    };
    OMP_WORKSHARE_REGION(run_small);
    return true;
}

/**
 * @brief Score the visible blocks of every row and select the best ones.
 * @details With fewer rows than workers the blocks of a row are shared among them, because one decode row would otherwise
 * keep one worker busy while the others wait.
 * @param visible `visible(row)` is the number of blocks before the end of the row.
 * @param entry `entry(block)` is a packed key.
 */
template <class Visible, class Entry>
void selectIndexBlocks(const IndexSelection &a, Visible visible, Entry entry)
{
    constexpr int tileKeys = cpu_keys::kTileKeys;
    const auto isa = activeISALevel();
    const int dim = a.format.headDim;
    int most = 0;
    for (int row = 0; row < a.rows; ++row) most = std::max(most, visible(row));
    if (selectIndexBlocksExactINT8(isa, a, most, visible, entry))
        return;
    const auto scoresOf = [&](int row) { return a.scores + static_cast<std::size_t>(row) * a.stride; };
    const auto score = [&](int row, int firstBlock, int endBlock) {
        const auto head = static_cast<std::size_t>(row) * a.heads;
        const int end = std::min(endBlock, visible(row));
        cpu_keys::IndexTile tile;
        for (int first = firstBlock; first < end; first += tileKeys)
        {
            const int count = std::min(tileKeys, end - first);
            const std::uint8_t *keys[tileKeys];
            for (int k = 0; k < count; ++k) keys[k] = entry(first + k);
            cpu_keys::gather(isa, a.format, keys, count, tile);
            cpu_keys::scores(isa, a.query + head * dim, a.weights + head, a.heads, a.weightScale, dim, tile, count, scoresOf(row) + first);
        }
    };
    const auto select = [&](int row) {
        cpu_keys::selectBest(scoresOf(row), visible(row), a.topK, a.selected + static_cast<std::size_t>(row) * a.topK);
    };
    const int tiles = (most + tileKeys - 1) / tileKeys, width = cpu_keys::unitsPerTask(a.rows, tiles, tiles, 0, workerCount());
    const int parts = (tiles + width - 1) / width;
    if (parts <= 1)
    {
        forTasks(a.rows, [&](int raw) {
            const int row = foldCausalRow(raw, a.rows);
            score(row, 0, most);
            select(row);
        });
        return;
    }
    forTasks(a.rows * parts, [&](int task) {
        const int row = foldCausalRow(task / parts, a.rows);
        const int first = task % parts * width * tileKeys;
        score(row, first, first + width * tileKeys);
    });
    forTasks(a.rows, [&](int raw) { select(foldCausalRow(raw, a.rows)); });
}

/** @brief Check typed source/output spans as complete half-open byte ranges before a workshare. */
bool overlaps(std::span<const std::byte> x, std::span<const std::byte> y)
{
    const std::less<const void *> before;
    return !x.empty() && !y.empty() && before(x.data(), y.data() + y.size()) && before(y.data(), x.data() + x.size());
}

/**
 * @brief Pool one original compressed block, keeping the arithmetic independent of its storage owner.
 * @details A regular decode reader and the speculative bank reader differ only
 * in address translation. Preserve the literal serial channel loop, skip the
 * nonexistent left block of the first CSA record, and use one QAT/pack.
 */
template <class KV, class Score>
void writeCompressedRecord(const CompressorGeometry &g, int block, RopePolicy rope, float eps,
                            const float *gain, KV kvAt, Score scoreAt, std::uint8_t *entry)
{
    float out[kMaxHeadDim];
    const int d = g.headDim, first = block * g.ratio, entries = g.overlap() ? 2 * g.ratio : g.ratio;
    for (int c = 0; c < d; ++c)
    {
        // Entries: [previous block, first half] (overlap) then [this block, own half].
        float m = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < entries; ++e)
        {
            const bool prev = g.overlap() && e < g.ratio;
            const int p = prev ? first - g.ratio + e : first + (g.overlap() ? e - g.ratio : e);
            if (p < 0) continue;
            m = std::max(m, scoreAt(p, prev ? c : (g.overlap() ? d + c : c)));
        }
        float sum = 0.0f, acc = 0.0f;
        for (int e = 0; e < entries; ++e)
        {
            const bool prev = g.overlap() && e < g.ratio;
            const int p = prev ? first - g.ratio + e : first + (g.overlap() ? e - g.ratio : e);
            if (p < 0) continue;
            const int channel = prev ? c : (g.overlap() ? d + c : c);
            const float w = expf(scoreAt(p, channel) - m);
            sum += w;
            acc += w * kvAt(p, channel);
        }
        out[c] = acc / sum;
    }
    double ss = 0.0;
    for (int c = 0; c < d; ++c) ss += static_cast<double>(out[c]) * out[c];
    const float inv = 1.0f / sqrtf(static_cast<float>(ss / d) + eps);
    for (int c = 0; c < d; ++c) out[c] = out[c] * inv * gain[c];
    rotateTail(out, d, rope, first, false);
    if (g.stream == CompressedStream::Attention)
        qat::packKVEntry({d, g.ropeDim}, out, entry);
    else
    {
        qat::hadamard(out, d);
        qat::packIndexerKey({d}, out, entry);
    }
}

/**
 * @brief Project every live row with the serial chain of one output, several outputs at a time.
 * @details A task owns one tile of adjacent outputs of one group and computes it for all rows, so grouped verifier rows
 * share one read of the weights. Every product is rounded before it is added, as in the loop this replaced.
 */
template <cpu_serial_columns::Weight Format>
void projectGroups(const GroupedProjectionArgs &a)
{
    namespace columns = cpu_serial_columns;
    const auto isa = activeISALevel();
    const int rows = liveRows(a.extent), lanes = columns::lanes(isa), tiles = (a.rank + lanes - 1) / lanes;
    if (rows == 0) return;
    const auto outputs = static_cast<std::size_t>(a.groups) * a.rank;
    const auto stride = columns::rowBytes<Format>(a.groupWidth);
    forTasks(a.groups * tiles, [&](int task) {
        const int group = task / tiles, first = (task % tiles) * lanes;
        const auto output = static_cast<std::size_t>(group) * a.rank + first;
        const auto *weights = static_cast<const std::uint8_t *>(a.weight) + output * stride;
        columns::dot<Format, columns::Step::Separate>(isa, a.input + static_cast<std::size_t>(group) * a.groupWidth,
            static_cast<std::size_t>(a.groups) * a.groupWidth, rows, weights, stride,
            std::min(lanes, a.rank - first), a.groupWidth, a.output + output, outputs);
    });
}

class CPUDeepSeekV4Kernels final : public IDeepSeekV4Kernels
{
public:
    void hcRead(const HCReadArgs &a, void *) const override
    {
        require(a.trunk && a.mixes && a.scale && a.base && a.output && a.hidden > 0 && a.hc > 0 && a.hc <= cpu_streams::kMaxStreams,
                "hcRead requires trunk, mixes, scale, base and output");
        require(a.head || (a.post && a.comb), "hcRead block site requires post and comb outputs");
        const int rows = liveRows(a.extent);
        const int hc = a.hc;
        const int width = hc * a.hidden;
        const int mixWidth = a.head ? hc : (2 + hc) * hc;
        const auto isa = activeISALevel();
        forTasks(rows, [&](int r) {
            const float *x = a.trunk + static_cast<std::size_t>(r) * width;
            const double ss = sumSquaresFP64(isa, x, width);
            const float rs = 1.0f / sqrtf(static_cast<float>(ss / width) + a.normEps);
            const float *m = a.mixes + static_cast<std::size_t>(r) * mixWidth;
            float pre[cpu_streams::kMaxStreams];
            for (int j = 0; j < hc; ++j) pre[j] = sigmoid(m[j] * rs * a.scale[0] + a.base[j]) + a.hcEps;
            if (!a.head)
            {
                float *post = a.post + static_cast<std::size_t>(r) * hc;
                for (int j = 0; j < hc; ++j)
                    post[j] = 2.0f * sigmoid(m[hc + j] * rs * a.scale[1] + a.base[hc + j]);
                float *comb = a.comb + static_cast<std::size_t>(r) * hc * hc;
                for (int i = 0; i < hc * hc; ++i)
                    comb[i] = m[2 * hc + i] * rs * a.scale[2] + a.base[2 * hc + i];
                sinkhorn(comb, hc, a.sinkhornIters, a.hcEps);
            }
            float *out = a.output + static_cast<std::size_t>(r) * a.hidden;
            cpu_streams::mix(isa, x, hc, a.hidden, pre, out);
            if (a.mixed)
                std::copy(out, out + a.hidden, a.mixed + static_cast<std::size_t>(r) * a.hidden);
            if (a.gain)
            {
                const double s2 = sumSquaresFP64(isa, out, a.hidden);
                const float inv = 1.0f / sqrtf(static_cast<float>(s2 / a.hidden) + a.outputEps);
                scaleGainInPlace(isa, out, a.hidden, inv, a.gain);
            }
        });
    }

    void hcWrite(const HCWriteArgs &a, void *) const override
    {
        require(a.block && a.post && a.comb && a.trunk && a.output && a.hc > 0 && a.hc <= cpu_streams::kMaxStreams,
                "hcWrite requires block, post, comb, trunk and output");
        const int rows = liveRows(a.extent);
        const int hc = a.hc;
        const auto isa = activeISALevel();
        if (rows == 1 && a.hidden >= 512)
        {
            constexpr int kChunk = 256;
            const int chunks = (a.hidden + kChunk - 1) / kChunk;
            forTasks(chunks, [&](int c) {
                const int d0 = c * kChunk;
                const int d1 = std::min(a.hidden, d0 + kChunk);
                cpu_streams::writeRange(isa, a.trunk, hc, a.hidden, d0, d1, a.block, a.post, a.comb, a.output);
            });
            return;
        }
        forTasks(rows, [&](int r) {
            const std::size_t row = static_cast<std::size_t>(r), base = row * hc * a.hidden;
            cpu_streams::write(isa, a.trunk + base, hc, a.hidden, a.block + row * a.hidden, a.post + row * hc,
                a.comb + row * hc * hc, a.output + base);
        });
    }

    void hcExpand(const HCExpandArgs &a, void *) const override
    {
        require(a.input && a.output && a.input != a.output && a.image.valid(), "hcExpand requires valid, distinct operands");
        const int rows = liveRows(a.extent);
        forTasks(rows, [&](int r) {
            const int mapped = a.image.enabled() ? a.image.sourceRow(r) : 0;
            require(mapped >= 0, "image sentinel lies outside the admitted map or bank");
            const float *in = mapped ? a.image.bank + static_cast<std::size_t>(mapped - 1) * a.hidden :
                a.input + static_cast<std::size_t>(r) * a.hidden;
            float *out = a.output + static_cast<std::size_t>(r) * a.hc * a.hidden;
            for (int j = 0; j < a.hc; ++j) std::copy(in, in + a.hidden, out + static_cast<std::size_t>(j) * a.hidden);
        });
    }

    void headNormRope(const HeadNormRopeArgs &a, void *) const override
    {
        require(a.data && (a.positions || a.rope.ropeDim == 0) && a.headDim >= a.rope.ropeDim &&
                    a.rope.ropeDim % 2 == 0,
                "headNormRope requires data, positions (when rotating) and headDim >= ropeDim");
        requireQuant(a.quant, a.headDim, a.rope.ropeDim);
        const int rows = liveRows(a.extent);
        if (rows == 0) return;
        const auto isa = activeISALevel();
        const RopeFreqTable freqs(a.rope);
        const int workers = std::max(1, workerCount());
        const int head_chunk = (rows >= workers)
            ? a.heads
            : std::max(1, (a.heads + workers - 1) / workers);
        const int groups = (a.heads + head_chunk - 1) / head_chunk;
        forTasks(rows * groups, [&](int task) {
            const int r = task / groups;
            const int h0 = (task % groups) * head_chunk;
            const int h_end = std::min(a.heads, h0 + head_chunk);
            float cs_tab[kMaxHeadDim];
            if (freqs.pairs > 0)
                freqs.cosSin(a.positions[r], a.inverse, cs_tab);
            for (int h = h0; h < h_end; ++h)
            {
                float *v = a.data + (static_cast<std::size_t>(r) * a.heads + h) * a.headDim;
                if (a.normalize)
                {
                    const double ss = sumSquaresFP64(isa, v, a.headDim);
                    const float inv = 1.0f / sqrtf(static_cast<float>(ss / a.headDim) + a.eps);
                    scaleGainInPlace(isa, v, a.headDim, inv, a.gain);
                }
                if (freqs.pairs > 0)
                    applyRopeTail(isa, v, a.headDim, freqs.pairs, cs_tab);
                applyQatSIMD(isa, a.quant, v, a.headDim, a.rope.ropeDim);
            }
        });
    }

    void compressorStore(const CompressorStoreArgs &a, void *) const override
    {
        const auto &g = a.geometry;
        require(a.positions && a.kv && a.score && a.ape && a.stateKV && a.stateScore,
                "compressorStore requires positions, projections, ape and state");
        const int rows = liveRows(a.extent);
        if (rows == 0) return;
        const int start = contiguousStart(a.positions, rows);
        const int width = g.projectionWidth();
        const int states = g.stateRows();
        const int last = start + rows - 1;
        // Only the final stateRows() positions survive; each slot has one writer.
        forTasks(rows, [&](int r) {
            const int pos = start + r;
            if (pos <= last - states) return;
            const std::size_t slot = static_cast<std::size_t>(pos % states) * width;
            const float *kv = a.kv + static_cast<std::size_t>(r) * width;
            const float *sc = a.score + static_cast<std::size_t>(r) * width;
            const float *ape = a.ape + static_cast<std::size_t>(pos % g.ratio) * width;
            for (int c = 0; c < width; ++c)
            {
                a.stateKV[slot + c] = kv[c];
                a.stateScore[slot + c] = sc[c] + ape[c];
            }
        });
    }

    void compressorPool(const CompressorPoolArgs &a, void *) const override
    {
        const auto &g = a.geometry;
        require(a.positions && a.kv && a.score && a.ape && a.stateKV && a.stateScore && a.gain && (a.pool || a.pages),
                "compressorPool requires operands");
        require(g.headDim <= kMaxHeadDim && (g.stream == CompressedStream::Indexer
                    ? g.indexerStorage == IndexerStorage::MXFP4 && PackedIndexerKeyFormat{g.headDim}.valid()
                    : PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() && g.ropeDim == a.rope.ropeDim),
                "compressorPool record geometry is not representable");
        const int rows = liveRows(a.extent);
        if (rows == 0) return;
        const int start = contiguousStart(a.positions, rows);
        const int width = g.projectionWidth();
        const int states = g.stateRows();
        const int d = g.headDim;
        const std::size_t entryBytes = static_cast<std::size_t>(g.entryBytes());
        // Projection of position p: the chunk scratch, else the carried state.
        const auto kvAt = [&](int p, int channel) {
            return p >= start ? a.kv[static_cast<std::size_t>(p - start) * width + channel]
                              : a.stateKV[static_cast<std::size_t>(p % states) * width + channel];
        };
        const auto scoreAt = [&](int p, int channel) {
            return p >= start ? a.score[static_cast<std::size_t>(p - start) * width + channel] +
                                    a.ape[static_cast<std::size_t>(p % g.ratio) * width + channel]
                              : a.stateScore[static_cast<std::size_t>(p % states) * width + channel];
        };
        forTasks(rows, [&](int r) {
            const int pos = start + r;
            if ((pos + 1) % g.ratio != 0) return;
            const int block = pos / g.ratio;
            require(block < (a.pages ? a.pages->rows() : g.poolRows), "compressed pool capacity exceeded");
            float out[kMaxHeadDim];
            const int first = block * g.ratio;
            const int entries = g.overlap() ? 2 * g.ratio : g.ratio;
            for (int c = 0; c < d; ++c)
            {
                // Entries: [previous block, first half] (overlap) then [this block, own half].
                float m = -std::numeric_limits<float>::infinity();
                for (int e = 0; e < entries; ++e)
                {
                    const bool prev = g.overlap() && e < g.ratio;
                    const int p = prev ? first - g.ratio + e : first + (g.overlap() ? e - g.ratio : e);
                    if (p < 0) continue;
                    m = std::max(m, scoreAt(p, prev ? c : (g.overlap() ? d + c : c)));
                }
                float sum = 0.0f, acc = 0.0f;
                for (int e = 0; e < entries; ++e)
                {
                    const bool prev = g.overlap() && e < g.ratio;
                    const int p = prev ? first - g.ratio + e : first + (g.overlap() ? e - g.ratio : e);
                    if (p < 0) continue;
                    const int channel = prev ? c : (g.overlap() ? d + c : c);
                    const float w = expf(scoreAt(p, channel) - m);
                    sum += w;
                    acc += w * kvAt(p, channel);
                }
                out[c] = acc / sum;
            }
            double ss = 0.0;
            for (int c = 0; c < d; ++c) ss += static_cast<double>(out[c]) * out[c];
            const float inv = 1.0f / sqrtf(static_cast<float>(ss / d) + a.eps);
            for (int c = 0; c < d; ++c) out[c] = out[c] * inv * a.gain[c];
            rotateTail(out, d, a.rope, block * g.ratio, false);
            auto *entry = a.pages ? reinterpret_cast<std::uint8_t *>(a.pages->fresh(block))
                                  : a.pool + static_cast<std::size_t>(block) * entryBytes;
            if (g.stream == CompressedStream::Attention)
                qat::packKVEntry({d, g.ropeDim}, out, entry);
            else
            {
                qat::hadamard(out, d);
                qat::packIndexerKey({d}, out, entry);
            }
        });
    }

    void rawStore(const RawStoreArgs &a, void *) const override
    {
        require(a.positions && a.kv && a.ring && a.window > 0 && a.format.valid(), "rawStore requires operands");
        const int rows = liveRows(a.extent);
        if (rows == 0) return;
        const int start = contiguousStart(a.positions, rows);
        const int last = start + rows - 1;
        const std::size_t entryBytes = static_cast<std::size_t>(a.format.entryBytes());
        forTasks(rows, [&](int r) {
            const int pos = start + r;
            if (pos <= last - a.window) return;
            qat::packKVEntry(a.format, a.kv + static_cast<std::size_t>(r) * a.format.headDim,
                             a.ring + static_cast<std::size_t>(pos % a.window) * entryBytes);
        });
    }

    void indexerTopK(const IndexerTopKArgs &a, void *) const override
    {
        require(a.positions && a.query && a.weights && (a.pool || a.pages) && a.scores && a.scoreRows > 0 && a.selected && a.topK > 0 &&
                    a.format.valid() && !a.format.fp8(),
                "indexerTopK requires operands and score scratch");
        const int rows = liveRows(a.extent);
        const auto entryBytes = static_cast<std::size_t>(a.format.entryBytes());
        // The scratch has room for every key of the context, also when the keys lie in pages.
        const int blocks = !rows ? 0 : a.pages ? std::min(a.pages->rows(), (a.positions[rows - 1] + 1) / a.ratio) : a.poolRows;
        for (int first = 0; first < rows; first += a.scoreRows)
        {
            const auto head = static_cast<std::size_t>(first) * a.heads;
            selectIndexBlocks({.rows = std::min(a.scoreRows, rows - first), .heads = a.heads, .topK = a.topK, .format = a.format,
                                  .query = a.query + head * a.format.headDim, .weights = a.weights + head, .weightScale = a.weightScale,
                                  .scores = a.scores, .stride = static_cast<std::size_t>(blocks),
                                  .selected = a.selected + static_cast<std::size_t>(first) * a.topK},
                [&](int row) { return std::min((a.positions[first + row] + 1) / a.ratio, blocks); },
                [&](int block) { return a.pages ? reinterpret_cast<const std::uint8_t *>((*a.pages)(block))
                                                : a.pool + static_cast<std::size_t>(block) * entryBytes; });
        }
    }

    void sparseAttention(const SparseAttentionArgs &a, void *) const override
    {
        require(a.positions && a.query && a.chunkKV && a.rawRing && a.sinks && a.output && a.window > 0 &&
                    a.format.valid() && a.format.headDim <= kMaxHeadDim && a.format.ropeDim == a.rope.ropeDim,
                "sparseAttention requires operands and a representable record format");
        require(a.access == CompressedAccess::None || ((a.pool || a.pages) && a.ratio > 0),
                "compressed access requires a pool and ratio");
        require(a.access != CompressedAccess::Selected || (a.selected && a.topK > 0),
                "selected access requires indexer output");
        const int rows = liveRows(a.extent);
        if (rows == 0) return;
        const int start = contiguousStart(a.positions, rows);
        if (a.arithmetic == DeepSeekV4AttentionArithmetic::TileBF16WithFP32Totals &&
            rows >= 4 && a.heads >= 16)
        {
            const RopeFreqTable freqs(a.rope);
            cpu_tiled::runSparseAttentionTiled(a, rows, start, freqs, applyRopeTail);
            return;
        }
        const int dim = a.format.headDim;
        const auto isa = activeISALevel();
        const auto entryBytes = static_cast<std::size_t>(a.format.entryBytes());
        attendRows(rows, a.heads, dim, a.scale, a.rope, a.query, a.sinks, a.output, [&](int row) { return start + row; }, [&](int row) {
            const int position = start + row;
            // Image spans widen the raw window to the whole span (both
            // directions); span keys are in this chunk (spans never straddle).
            const auto span = imageSpanExtent(a.tokens, rows, row, a.imageIds);
            const int first = std::max(0, position - std::max(a.window - 1, span.left)), raw = position + span.right + 1 - first;
            const bool select = a.access == CompressedAccess::Selected;
            const auto chosen = select ? SelectedBlocks(a.selected + static_cast<std::size_t>(row) * a.topK, a.topK) : SelectedBlocks();
            const int pooled = select ? chosen.count()
                : a.access == CompressedAccess::All ? (position + 1) / a.ratio : 0;
            return std::pair{raw + pooled, [&a, isa, dim, entryBytes, start, first, raw, select, chosen](int i, float *buffer) -> const float * {
                if (i < raw && first + i >= start) return a.chunkKV + static_cast<std::size_t>(first + i - start) * dim;
                const int block = i < raw ? 0 : select ? chosen[i - raw] : i - raw;
                const auto *entry = i < raw ? a.rawRing + static_cast<std::size_t>((first + i) % a.window) * entryBytes
                    : a.pages ? reinterpret_cast<const std::uint8_t *>((*a.pages)(block))
                              : a.pool + static_cast<std::size_t>(block) * entryBytes;
                cpu_keys::decode(isa, a.format, entry, buffer);
                return buffer;
            }};
        });
    }

    void groupedProjection(const GroupedProjectionArgs &a, void *) const override
    {
        require(a.weight && a.input && a.output && a.groups > 0 && a.rank > 0 && a.groupWidth > 0,
                "groupedProjection requires operands");
        require(a.format != WeightFormat::Q8_0 || a.groupWidth % 32 == 0, "Q8_0 group width must be a multiple of 32");
        switch (a.format)
        {
        case WeightFormat::FP32: return projectGroups<cpu_serial_columns::Weight::FP32>(a);
        case WeightFormat::BF16: return projectGroups<cpu_serial_columns::Weight::BF16>(a);
        case WeightFormat::Q8_0: return projectGroups<cpu_serial_columns::Weight::Q8_0>(a);
        }
        require(false, "groupedProjection has an unknown weight format");
    }

    void route(const SqrtSoftplusRouteArgs &a, void *) const override
    {
        require(a.logits && a.ids && a.weights && a.topK > 0 && a.topK <= a.experts,
                "route requires logits, ids, weights and 0 < topK <= experts");
        require(a.hashTable ? (a.tokens && a.vocab > 0) : a.bias != nullptr,
                "score routing requires bias; hash routing requires tokens and table");
        const int rows = liveRows(a.extent);
        forTasks(rows, [&](int r) {
            const float *logit = a.logits + static_cast<std::size_t>(r) * a.experts;
            std::int32_t *ids = a.ids + static_cast<std::size_t>(r) * a.topK;
            float *w = a.weights + static_cast<std::size_t>(r) * a.topK;
            if (a.hashTable)
            {
                const int token = a.tokens[r];
                require(token >= 0 && token < a.vocab, "hash routing token out of range");
                for (int i = 0; i < a.topK; ++i)
                {
                    ids[i] = a.hashTable[static_cast<std::size_t>(token) * a.topK + i];
                    require(ids[i] >= 0 && ids[i] < a.experts, "hash routing expert id out of range");
                }
            }
            else
            {
                std::vector<std::pair<float, int>> biased(static_cast<std::size_t>(a.experts));
                for (int e = 0; e < a.experts; ++e) biased[e] = {sqrtSoftplus(logit[e]) + a.bias[e], e};
                std::partial_sort(biased.begin(), biased.begin() + a.topK, biased.end(),
                                  [](const auto &x, const auto &y) {
                                      return x.first > y.first || (x.first == y.first && x.second < y.second);
                                  });
                for (int i = 0; i < a.topK; ++i) ids[i] = biased[i].second;
            }
            float sum = 0.0f;
            for (int i = 0; i < a.topK; ++i)
            {
                w[i] = sqrtSoftplus(logit[ids[i]]);
                sum += w[i];
            }
            for (int i = 0; i < a.topK; ++i) w[i] = w[i] / sum * a.routeScale;
        });
    }

    void zeroBank(void *destination, std::size_t bytes, void *) const override
    {
        require(destination && bytes % 4 == 0, "zeroBank requires 4-byte aligned host storage");
        std::memset(destination, 0, bytes);
    }
};
} // namespace

void runCPUDeepSeekV4VerifierCompressor(const DeepSeekV4CPUVerifierCompressor &a)
{
    const auto in = a.frame.inputs();
    const auto &g = a.geometry;
    require(a.frame.valid() && (g.ratio == 4 || g.ratio == 128) && g.headDim > 0 && g.headDim <= kMaxHeadDim &&
            (g.stream == CompressedStream::Attention ? PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() && g.ropeDim == a.rope.ropeDim
                : g.stream == CompressedStream::Indexer && g.ratio == 4 && g.indexerStorage == IndexerStorage::MXFP4 &&
                  PackedIndexerKeyFormat{g.headDim}.valid()),
            "verifier compressor has foreign stream, input extent or packed geometry");
    const auto completed = a.frame.pendingPoolRows(g.ratio, in.size());
    const int width = g.projectionWidth();
    const auto bytes = static_cast<std::size_t>(g.entryBytes());
    const auto projected = static_cast<std::size_t>(in.size()) * width;
    const auto carry = static_cast<std::size_t>(g.stateRows()) * width;
    require(completed.end <= g.poolRows && a.pendingPool.size() == static_cast<std::size_t>(completed.size()) * bytes &&
            a.gain.size() == static_cast<std::size_t>(g.headDim) && a.ape.size() == static_cast<std::size_t>(g.ratio) * width &&
            a.pendingKV.size() == projected && a.pendingScore.size() == projected &&
            a.committedKV.size() == carry && a.committedScore.size() == carry,
            "verifier compressor needs exact disjoint carry, projection and completed-pool views");
    const auto scores = std::as_bytes(a.pendingScore), records = std::as_bytes(a.pendingPool);
    require(!overlaps(scores, records), "verifier compressor score and pool outputs alias");
    for (const auto source : {std::as_bytes(a.pendingKV), std::as_bytes(a.ape), std::as_bytes(a.gain),
            std::as_bytes(a.committedKV), std::as_bytes(a.committedScore)})
        require(!overlaps(source, scores) && !overlaps(source, records), "verifier compressor output aliases a read owner");
    // The projected KV already lives in pending backing. Materialize score +
    // APE exactly once, in the slot that the accepted-prefix copier will read.
    forTasks(in.size(), [&](int row) {
        float *score = a.pendingScore.data() + static_cast<std::size_t>(row) * width;
        const float *ape = a.ape.data() + static_cast<std::size_t>((in.begin + row) % g.ratio) * width;
        for (int c = 0; c < width; ++c) score[c] = score[c] + ape[c];
    });
    // Unlike ordinary chunk pooling, no tasks run for incomplete blocks. A
    // block can read past any number of previous tentative input rows without
    // the original ring having advanced or been shadow-copied.
    if (completed.size() == 0) return;
    forTasks(completed.size(), [&](int i) {
        const int block = completed.begin + i;
        const auto read = [&](std::span<const float> committed, std::span<const float> pending, int p, int c) {
            const auto address = a.frame.compressorInput(g.ratio, block, p);
            const auto owner = address.bank == DeepSeekV4VerifierBank::Committed ? committed : pending;
            return owner[static_cast<std::size_t>(address.row) * width + c];
        };
        const auto kvAt = [&](int p, int c) { return read(a.committedKV, a.pendingKV, p, c); };
        const auto scoreAt = [&](int p, int c) { return read(a.committedScore, a.pendingScore, p, c); };
        writeCompressedRecord(g, block, a.rope, a.eps, a.gain.data(), kvAt, scoreAt,
                              a.pendingPool.data() + static_cast<std::size_t>(i) * bytes);
    });
}

void runCPUDeepSeekV4VerifierIndexer(const DeepSeekV4CPUVerifierIndexer &a)
{
    constexpr int ratio = 4;
    const auto in = a.frame.inputs();
    require(a.frame.valid() && a.heads > 0 && a.topK > 0 && in.size() <= std::numeric_limits<int>::max() / a.heads &&
            a.format.valid() && !a.format.fp8() && a.format.headDim <= kMaxHeadDim, "verifier indexer requires exact rows, heads and key format");
    const auto completed = a.frame.pendingPoolRows(ratio, in.size());
    const auto entry = static_cast<std::size_t>(a.format.entryBytes());
    const auto queryHeads = static_cast<std::size_t>(in.size()) * a.heads;
    const auto candidates = static_cast<std::size_t>(in.size()) * a.topK;
    const auto rows = static_cast<std::size_t>(in.size()), blocks = a.scores.size() / rows;
    require(a.weights.size() == queryHeads && a.queries.size() == queryHeads * a.format.headDim &&
            a.scores.size() == rows * blocks && blocks >= static_cast<std::size_t>(completed.end) && a.selected.size() == candidates &&
            a.pool.committed.size() == static_cast<std::size_t>(completed.begin) * entry &&
            a.pool.pending.size() == static_cast<std::size_t>(completed.size()) * entry,
            "verifier indexer needs exact live sources, score rows and selection storage");
    const auto ids = std::as_bytes(a.selected), scores = std::as_bytes(a.scores);
    require(!overlaps(ids, scores) && !overlaps(std::as_bytes(a.pool.committed), std::as_bytes(a.pool.pending)),
            "verifier indexer has aliased physical owners");
    for (const auto source : {std::as_bytes(a.weights), std::as_bytes(a.queries),
            std::as_bytes(a.pool.committed), std::as_bytes(a.pool.pending)})
        require(!overlaps(ids, source) && !overlaps(scores, source), "verifier indexer selection aliases a read owner");
    selectIndexBlocks({.rows = in.size(), .heads = a.heads, .topK = a.topK, .format = a.format, .query = a.queries.data(),
                          .weights = a.weights.data(), .weightScale = a.weightScale, .scores = a.scores.data(), .stride = blocks,
                          .selected = a.selected.data()},
        [&](int row) { return (in.begin + row + 1) / ratio; },
        [&](int block) {
            // The last row sees every completed block, and a block has the same owner for all rows.
            const auto address = a.frame.pool(ratio, in.end - 1, block);
            const auto owner = address.bank == DeepSeekV4VerifierBank::Committed ? a.pool.committed : a.pool.pending;
            return owner.data() + static_cast<std::size_t>(address.row) * entry;
        });
}

void runCPUDeepSeekV4VerifierPackRaw(DeepSeekV4VerifierFrame frame, PackedKVEntryFormat format,
    std::span<const float> currentKeys, std::span<std::uint8_t> pendingRaw)
{
    const int rows = frame.inputs().size();
    require(frame.valid() && format.valid() && format.headDim <= kMaxHeadDim,
            "verifier raw packing requires exact live rows and original packed format");
    const auto stride = static_cast<std::size_t>(format.entryBytes());
    require(currentKeys.size() == static_cast<std::size_t>(rows) * format.headDim &&
            pendingRaw.size() == static_cast<std::size_t>(rows) * stride &&
            !overlaps(std::as_bytes(currentKeys), std::as_bytes(pendingRaw)),
            "verifier raw packing needs distinct rows, never a committed-ring view");
    forTasks(rows, [&](int row) {
        qat::packKVEntry(format, currentKeys.data() + static_cast<std::size_t>(row) * format.headDim,
                        pendingRaw.data() + static_cast<std::size_t>(row) * stride);
    });
}

void runCPUDeepSeekV4VerifierSparseAttention(const DeepSeekV4CPUVerifierSparseAttention &a)
{
    const auto in = a.frame.inputs();
    require(a.frame.valid() && a.heads > 0 && in.size() <= std::numeric_limits<int>::max() / a.heads &&
            a.format.valid() && a.format.headDim <= kMaxHeadDim && a.format.ropeDim == a.rope.ropeDim,
            "verifier sparse attention requires exact rows, heads and native key geometry");
    require((a.ratio == 0 || a.ratio == 4 || a.ratio == 128) &&
            (a.ratio == 4 ? a.topK > 0 : a.topK == 0), "verifier sparse attention has a foreign mask policy");
    const auto product = [](std::size_t x, std::size_t y) {
        require(y == 0 || x <= std::numeric_limits<std::size_t>::max() / y,
                "verifier sparse attention operand extent overflow");
        return x * y;
    };
    const int dim = a.format.headDim, tasks = in.size() * a.heads;
    const auto values = product(tasks, dim), entry = static_cast<std::size_t>(a.format.entryBytes());
    const auto completed = a.frame.pendingPoolRows(a.ratio, in.size());
    require(a.queries.size() == values && a.output.size() == values &&
            a.currentKeys.size() == product(in.size(), dim) && a.sinks.size() == static_cast<std::size_t>(a.heads) &&
            a.selected.size() == product(in.size(), a.topK) && a.raw.committed.size() == product(a.frame.rawWindow(), entry) &&
            a.raw.pending.size() == product(in.size() - 1, entry) &&
            a.pool.committed.size() == product(completed.begin, entry) && a.pool.pending.size() == product(completed.size(), entry),
            "verifier sparse attention must bind both original and exact pending key views");
    const auto target = std::as_bytes(a.output);
    for (const auto source : {std::as_bytes(a.queries), std::as_bytes(a.currentKeys), std::as_bytes(a.sinks),
            std::as_bytes(a.raw.committed), std::as_bytes(a.raw.pending), std::as_bytes(a.pool.committed),
            std::as_bytes(a.pool.pending), std::as_bytes(a.selected)})
        require(!overlaps(source, target), "verifier sparse attention output aliases a read owner");
    require(!overlaps(std::as_bytes(a.raw.committed), std::as_bytes(a.raw.pending)) &&
            !overlaps(std::as_bytes(a.pool.committed), std::as_bytes(a.pool.pending)),
            "verifier sparse attention pending keys may not borrow committed storage");
    // Validate CSA selection once per slot, not once per head; no worker may
    // throw from inside the OpenMP team or address an uncompleted pool row.
    if (a.ratio == 4)
        for (int r = 0; r < in.size(); ++r)
        {
            int previous = -1;
            bool padding = false;
            for (const int block : a.selected.subspan(static_cast<std::size_t>(r) * a.topK, a.topK))
            {
                if (block == -1) { padding = true; continue; }
                require(!padding && block > previous && block < (in.begin + r + 1) / a.ratio,
                        "verifier sparse attention selection is not the original sorted visible set");
                previous = block;
            }
        }
    const auto isa = activeISALevel();
    attendRows(in.size(), a.heads, dim, a.scale, a.rope, a.queries.data(), a.sinks.data(), a.output.data(),
        [&](int row) { return in.begin + row; }, [&](int row) {
        // Exact ordinary M=1 order: chronological packed history, own
        // current unmaterialized key, then original compressed pool order.
        const int position = in.begin + row, first = a.frame.rawPositions(position).begin, history = position - first;
        const auto chosen = a.selected.subspan(static_cast<std::size_t>(row) * a.topK, a.topK);
        const int pooled = a.ratio == 128 ? (position + 1) / a.ratio
            : a.ratio == 4 ? static_cast<int>(std::ranges::find(chosen, -1) - chosen.begin()) : 0;
        return std::pair{history + 1 + pooled, [&a, isa, dim, entry, row, position, first, history, chosen](int i, float *buffer) -> const float * {
            if (i == history) return a.currentKeys.data() + static_cast<std::size_t>(row) * dim;
            const bool raw = i < history;
            const int block = i - history - 1;
            const auto address = raw ? a.frame.raw(position, first + i) : a.frame.pool(a.ratio, position, a.ratio == 4 ? chosen[block] : block);
            const auto &banks = raw ? a.raw : a.pool;
            const auto bank = address.bank == DeepSeekV4VerifierBank::Committed ? banks.committed : banks.pending;
            cpu_keys::decode(isa, a.format, bank.data() + static_cast<std::size_t>(address.row) * entry, buffer);
            return buffer;
        }};
    });
}

void runCPUDeepSeekV4DSparkBlockAttention(const DSparkBlockAttentionArgs &a, std::span<float> decodedContext)
{
    const int queryRows = a.queryRows > 0 ? a.queryRows : a.blockRows;
    require(a.blockRows > 0 && queryRows > 0 && queryRows <= a.blockRows &&
            a.heads > 0 && a.window > 0 && a.format.valid() &&
            a.format.headDim <= kMaxHeadDim && a.format.ropeDim == a.rope.ropeDim &&
            a.blockRows <= std::numeric_limits<int>::max() / a.heads,
            "DSpark block attention geometry");
    require(a.positions && a.query && a.blockKV && a.ring && a.sinks && a.output && a.output != a.query,
            "DSpark block attention requires bound ring and distinct query/output operands");
    require(a.positions[0] >= 0 && a.positions[0] <= std::numeric_limits<int>::max() - (a.blockRows - 1),
            "DSpark block attention position overflow");
    const auto frontier = contiguousStart(a.positions, a.blockRows);
    const int live = std::min(frontier, a.window);
    const int dim = a.format.headDim;
    require(decodedContext.size() >= static_cast<std::size_t>(live) * dim,
            "DSpark block attention scratch does not cover live context");
    const auto stride = static_cast<std::size_t>(a.format.entryBytes());
    const auto isa = activeISALevel();
    const auto *const ring = a.ring + static_cast<std::size_t>(a.seat ? *a.seat : 0u) * a.window * stride;
    if (a.arithmetic == DeepSeekV4AttentionArithmetic::TileBF16WithFP32Totals &&
        a.heads >= 16 && (live + a.blockRows) >= 32)
    {
        const RopeFreqTable freqs(a.rope);
        cpu_tiled::runDSparkBlockAttentionTiled(a, queryRows, frontier, live, ring, decodedContext, freqs, applyRopeTail);
        return;
    }
    // The fold order is physical, even after wrap. Decode each retained key
    // once (not once per query/head); inactive slots are never read.
    if (live != 0)
        forTasks(live, [&](int slot) {
            cpu_keys::decode(isa, a.format, ring + slot * stride, decodedContext.data() + static_cast<std::size_t>(slot) * dim);
        });
    attendRows(queryRows, a.heads, dim, a.scale, a.rope, a.query, a.sinks, a.output, [&](int row) { return frontier + row; }, [&](int) {
        // Unlike target attention, even the first query sees all blockRows draft keys (Track 113 tight_rows).
        return std::pair{live + a.blockRows, [&, live, dim](int i, float *) -> const float * {
            return i < live ? decodedContext.data() + static_cast<std::size_t>(i) * dim : a.blockKV + static_cast<std::size_t>(i - live) * dim;
        }};
    });
}

void runCPUDeepSeekV4DSparkHCCapture(const DSparkHCCaptureArgs &a)
{
    require(a.rows >= 0 && a.hc > 0 && a.hidden > 0 && a.captures > 0 && a.capture >= 0 &&
            a.capture < a.captures && a.rows <= std::numeric_limits<int>::max() / a.hidden,
            "DSpark target capture geometry");
    if (a.rows == 0) return;
    require(a.trunk && a.output && a.trunk != a.output, "DSpark target capture requires distinct operands");
    forTasks(a.rows * a.hidden, [&](int task) {
        const int row = task / a.hidden, column = task % a.hidden;
        const auto start = static_cast<std::size_t>(row) * a.hc * a.hidden + column;
        float value = a.trunk[start];
        for (int copy = 1; copy < a.hc; ++copy) value += a.trunk[start + static_cast<std::size_t>(copy) * a.hidden];
        a.output[(static_cast<std::size_t>(row) * a.captures + a.capture) * a.hidden + column] =
            value / static_cast<float>(a.hc);
    });
}

void runCPUDeepSeekV4NextNJoin(const NextNJoinArgs &a)
{
    require(a.rows > 0 && a.hc > 0 && a.hidden > 0 && a.rows <= std::numeric_limits<int>::max() / a.hc && a.positions &&
            a.embedding && (a.leading || a.residuals) && (a.rows == 1 || a.residuals) && a.embeddingGain && a.hiddenGain && a.output,
            "NextN input join requires complete rows and gains");
    const auto normalize = [&](const float *in, const float *gain, float *out) {
        double ss = 0.0;
        for (int d = 0; d < a.hidden; ++d) ss += static_cast<double>(in[d]) * in[d];
        const float inv = 1.0f / sqrtf(static_cast<float>(ss / a.hidden) + a.normEps);
        for (int d = 0; d < a.hidden; ++d) out[d] = in[d] * inv * gain[d];
    };
    forTasks(a.rows, [&](int row) {
        const auto width = static_cast<std::size_t>(a.hidden);
        float *const out = a.output + static_cast<std::size_t>(row) * a.hc * 2 * width;
        const int source = a.leading ? row - 1 : row;
        const float *residual = source < 0 ? a.leading : a.residuals + static_cast<std::size_t>(source) * a.hc * width;
        normalize(a.embedding + static_cast<std::size_t>(row) * width, a.embeddingGain, out);
        if (a.positions[row] < 0)
        {
            // No residual precedes the first token. This row is never stored; its
            // embedding fills both halves so output checks still catch dead rows.
            for (int part = 1; part < 2 * a.hc; ++part) std::copy_n(out, width, out + static_cast<std::size_t>(part) * width);
            return;
        }
        for (int stream = 0; stream < a.hc; ++stream)
        {
            float *const joined = out + static_cast<std::size_t>(stream) * 2 * width;
            if (stream) std::copy_n(out, width, joined);
            normalize(residual + static_cast<std::size_t>(stream) * width, a.hiddenGain, joined + width);
        }
    });
}

void runCPUDeepSeekV4NextNStore(const NextNStoreArgs &a)
{
    require(a.rows > 0 && a.rows <= a.window && a.format.valid() && a.format.headDim <= kMaxHeadDim && a.positions &&
            a.latent && a.ring, "NextN store requires at most one window of exact rows");
    const int first = a.positions[0];
    require(first >= -1 && first <= std::numeric_limits<int>::max() - a.rows, "NextN store position range");
    for (int row = 1; row < a.rows; ++row) require(a.positions[row] == first + row, "NextN store rows must be contiguous");
    const auto stride = static_cast<std::size_t>(a.format.entryBytes());
    forTasks(a.rows, [&](int row) {
        const int position = a.positions[row];
        if (position < 0) return;
        qat::packKVEntry(a.format, a.latent + static_cast<std::size_t>(row) * a.format.headDim,
                         a.ring + static_cast<std::size_t>(position % a.window) * stride);
    });
}

void runCPUDeepSeekV4NextNAttention(const NextNAttentionArgs &a, std::span<float> decoded)
{
    require(a.heads > 0 && a.window > 1 && a.format.valid() && a.format.headDim <= kMaxHeadDim &&
            a.format.ropeDim == a.rope.ropeDim && a.step >= 0 && a.step < a.window && a.position >= a.step,
            "NextN attention geometry");
    require(a.query && a.key && a.ring && a.pending && a.sinks && a.output && a.output != a.query,
            "NextN attention requires bound context and distinct query/output operands");
    const int dim = a.format.headDim, committed = a.position - a.step;
    const int first = std::max(0, a.position - a.window + 1), live = a.position - first;
    require(decoded.size() >= static_cast<std::size_t>(live) * dim, "NextN attention scratch does not cover its window");
    const auto stride = static_cast<std::size_t>(a.format.entryBytes());
    const auto isa = activeISALevel();
    if (a.arithmetic == DeepSeekV4AttentionArithmetic::TileBF16WithFP32Totals &&
        a.heads >= 16 && (live + 1) >= 32)
    {
        const RopeFreqTable freqs(a.rope);
        cpu_tiled::runNextNAttentionTiled(a, first, committed, live, decoded, freqs, applyRopeTail);
    }
    else
    {
        // Same chronological key order as the target's own decode row. A proposal
        // record replaces the ring slot it would occupy without writing there.
        if (live != 0)
            forTasks(live, [&](int i) {
                const int key = first + i;
                const auto *record = key < committed ? a.ring + static_cast<std::size_t>(key % a.window) * stride
                                                     : a.pending + static_cast<std::size_t>(key - committed) * stride;
                cpu_keys::decode(isa, a.format, record, decoded.data() + static_cast<std::size_t>(i) * dim);
            });
        attendRows(1, a.heads, dim, a.scale, a.rope, a.query, a.sinks, a.output, [&](int) { return a.position; }, [&](int) {
            return std::pair{live + 1, [&, live, dim](int i, float *) -> const float * {
                return i < live ? decoded.data() + static_cast<std::size_t>(i) * dim : a.key;
            }};
        });
    }
    OMP_SINGLE([&]() {
        qat::packKVEntry(a.format, a.key, a.pending + static_cast<std::size_t>(a.step) * stride);
    });
}

std::unique_ptr<IDeepSeekV4Kernels> createCPUDeepSeekV4Kernels()
{
    return std::make_unique<CPUDeepSeekV4Kernels>();
}
} // namespace llaminar2::deepseek4
