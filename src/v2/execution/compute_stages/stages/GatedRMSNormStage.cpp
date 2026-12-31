/**
 * @file GatedRMSNormStage.cpp
 * @brief Implementation of gated RMS normalization stage
 */

#include "GatedRMSNormStage.h"
#include "../../../tensors/Tensors.h"
#include "../../../utils/CPUFeatures.h"
#include "../../../utils/Logger.h"
#include "../../../utils/OpenMPUtils.h"

#include <cmath>
#include <stdexcept>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__AVX2__)
#include "../../../kernels/cpu/simd/AVX2Helpers.h"
#endif

// GPU kernel declarations
#ifdef HAVE_CUDA
extern "C" bool cudaGDN_gated_rmsnorm(
    const float *input, const float *gate, const float *gamma,
    float *output,
    int seq_len, int d_model, int norm_dim, int gamma_period,
    float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation,
    int device_idx, void *stream, const llaminar2::ActivationQ8Target *q8);
#endif
#ifdef HAVE_ROCM
extern "C" bool rocmGDN_gated_rmsnorm(
    const float *input, const float *gate, const float *gamma,
    float *output,
    int seq_len, int d_model, int norm_dim, int gamma_period,
    float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation,
    int device_idx, void *stream);
#endif

namespace llaminar2
{

    // ========================================================================
    // Named ISA implementations: gated_rmsnorm_group
    // Per-group: RMS normalize, apply gamma (with optional +1), gate (with optional SiLU/Sigmoid)
    // ========================================================================

    void gated_rmsnorm_group_scalar(const float *input_data, const float *gate_data,
                                    const float *gamma_data, float *output_data,
                                    size_t offset, size_t norm_dim, size_t gamma_period,
                                    float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation)
    {
        const float *inp = input_data + offset;
        const float *gate = gate_data + offset;
        float *out = output_data + offset;
        float sum_sq = 0.0f;
        for (size_t j = 0; j < norm_dim; ++j)
        {
            const float v = inp[j];
            sum_sq += v * v;
        }
        const float rms = std::sqrt(sum_sq / static_cast<float>(norm_dim) + eps);
        const float inv_rms = 1.0f / rms;

        size_t gj = 0;
        for (size_t j = 0; j < norm_dim; ++j)
        {
            const float normalized = inp[j] * inv_rms;
            const float gamma_eff = subtract_one
                                        ? (1.0f + gamma_data[gj])
                                        : gamma_data[gj];
            if (++gj == gamma_period)
                gj = 0;
            const float gate_val = gate[j];
            const float gate_act = gate_activation == GatedNormActivation::Identity ? gate_val :
                (gate_activation == GatedNormActivation::SiLU ? gate_val : 1.0f) /
                    (1.0f + std::exp(-gate_val));
            out[j] = normalized * gamma_eff * gate_act;
        }
    }

#if defined(__AVX2__)
    template <GatedNormActivation Act>
    static inline __m256 eval_gate_avx2(__m256 vgate) noexcept
    {
        if constexpr (Act == GatedNormActivation::SiLU)
            return avx2::fast_silu(vgate);
        else if constexpr (Act == GatedNormActivation::Sigmoid)
            return avx2::fast_sigmoid(vgate);
        else
            return vgate;
    }

    /**
     * @brief AVX2 fast path for norm_dim == 128 && gamma_period == 128 with optional in-register +1.0f adjustment.
     * @details Preserves the exact sequential vsum_sq chain and rounding order of gated_rmsnorm_group_avx2.
     */
    template <GatedNormActivation Act, bool SubtractOne>
    static inline void gated_rmsnorm_128_avx2(
        const float *inp, const float *gate, const float *gamma_data,
        float *out, float eps) noexcept
    {
        __m256 vsum_sq = _mm256_setzero_ps();
        for (size_t j = 0; j < 128u; j += 8u)
        {
            const __m256 vv = _mm256_loadu_ps(inp + j);
            vsum_sq = _mm256_fmadd_ps(vv, vv, vsum_sq);
        }
        const float sum_sq = avx2::hsum_ps(vsum_sq);
        const float inv_rms = 1.0f / std::sqrt(sum_sq / 128.0f + eps);
        const __m256 vinv_rms = _mm256_set1_ps(inv_rms);
        const __m256 vone = _mm256_set1_ps(1.0f);

        for (size_t j = 0; j < 128u; j += 16u)
        {
            const __m256 vnorm0 = _mm256_mul_ps(_mm256_loadu_ps(inp + j), vinv_rms);
            const __m256 vnorm1 = _mm256_mul_ps(_mm256_loadu_ps(inp + j + 8u), vinv_rms);
            __m256 vg0 = _mm256_loadu_ps(gamma_data + j);
            __m256 vg1 = _mm256_loadu_ps(gamma_data + j + 8u);
            if constexpr (SubtractOne)
            {
                vg0 = _mm256_add_ps(vg0, vone);
                vg1 = _mm256_add_ps(vg1, vone);
            }
            const __m256 act0 = eval_gate_avx2<Act>(_mm256_loadu_ps(gate + j));
            const __m256 act1 = eval_gate_avx2<Act>(_mm256_loadu_ps(gate + j + 8u));
            _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_mul_ps(vnorm0, vg0), act0));
            _mm256_storeu_ps(out + j + 8u, _mm256_mul_ps(_mm256_mul_ps(vnorm1, vg1), act1));
        }
    }

    void gated_rmsnorm_group_avx2(const float *input_data, const float *gate_data,
                                  const float *gamma_data, float *output_data,
                                  size_t offset, size_t norm_dim, size_t gamma_period,
                                  float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation)
    {
        const float *inp = input_data + offset;
        const float *gate = gate_data + offset;
        float *out = output_data + offset;

        if (norm_dim == 128u && gamma_period == 128u)
        {
            auto dispatch_act = [&]<bool Sub1>() noexcept {
                if (gate_activation == GatedNormActivation::SiLU)
                    gated_rmsnorm_128_avx2<GatedNormActivation::SiLU, Sub1>(inp, gate, gamma_data, out, eps);
                else if (gate_activation == GatedNormActivation::Sigmoid)
                    gated_rmsnorm_128_avx2<GatedNormActivation::Sigmoid, Sub1>(inp, gate, gamma_data, out, eps);
                else
                    gated_rmsnorm_128_avx2<GatedNormActivation::Identity, Sub1>(inp, gate, gamma_data, out, eps);
            };
            if (subtract_one)
                dispatch_act.template operator()<true>();
            else
                dispatch_act.template operator()<false>();
            return;
        }

        __m256 vsum_sq = _mm256_setzero_ps();
        const size_t nd_vec = norm_dim & ~static_cast<size_t>(7);
        size_t j = 0;
        for (; j < nd_vec; j += 8)
        {
            __m256 vv = _mm256_loadu_ps(inp + j);
            vsum_sq = _mm256_fmadd_ps(vv, vv, vsum_sq);
        }
        float sum_sq = avx2::hsum_ps(vsum_sq);
        for (; j < norm_dim; ++j)
        {
            const float v = inp[j];
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(norm_dim) + eps);

        const __m256 vinv_rms = _mm256_set1_ps(inv_rms);
        const __m256 vone = _mm256_set1_ps(1.0f);
        const bool aligned_period = (gamma_period >= 8u && (gamma_period % 8u) == 0u);
        size_t gj = 0;
        j = 0;
        for (; j < nd_vec; j += 8)
        {
            __m256 vnorm = _mm256_mul_ps(_mm256_loadu_ps(inp + j), vinv_rms);
            __m256 vgamma = _mm256_loadu_ps(gamma_data + (aligned_period ? gj : (j % gamma_period)));
            if (aligned_period)
            {
                gj += 8u;
                if (gj == gamma_period)
                    gj = 0;
            }
            if (subtract_one)
                vgamma = _mm256_add_ps(vone, vgamma);
            __m256 vgate = _mm256_loadu_ps(gate + j);
            __m256 vgate_act;
            if (gate_activation == GatedNormActivation::SiLU)
                vgate_act = avx2::fast_silu(vgate);
            else if (gate_activation == GatedNormActivation::Sigmoid)
                vgate_act = avx2::fast_sigmoid(vgate);
            else
                vgate_act = vgate;
            _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_mul_ps(vnorm, vgamma), vgate_act));
        }
        for (; j < norm_dim; ++j)
        {
            const float normalized = inp[j] * inv_rms;
            const float gamma_eff = subtract_one ? (1.0f + gamma_data[j % gamma_period]) : gamma_data[j % gamma_period];
            const float gate_val = gate[j];
            const float gate_act = gate_activation == GatedNormActivation::Identity ? gate_val :
                (gate_activation == GatedNormActivation::SiLU ? gate_val : 1.0f) /
                    (1.0f + std::exp(-gate_val));
            out[j] = normalized * gamma_eff * gate_act;
        }
    }
#endif

#if defined(__AVX512F__)
    template <GatedNormActivation Act>
    static inline void eval_gate_pair_avx512(
        __m512 g0, __m512 g1, __m512 &act0, __m512 &act1) noexcept
    {
        if constexpr (Act == GatedNormActivation::Identity)
        {
            act0 = g0;
            act1 = g1;
            return;
        }
        const __m512 vone = _mm512_set1_ps(1.0f);
        const __m512 vneg1 = _mm512_set1_ps(-1.0f);
        const __m512 vn88 = _mm512_set1_ps(-88.0f);
        const __m512 vp88 = _mm512_set1_ps(88.0f);
        const __m512 vlog2e = _mm512_set1_ps(1.4426950408889634f);
        const __m512 vln2 = _mm512_set1_ps(0.6931471805599453f);
        const __m512 vc5 = _mm512_set1_ps(0.0013333558146428f);
        const __m512 vc4 = _mm512_set1_ps(0.0096181291076285f);
        const __m512 vc3 = _mm512_set1_ps(0.0555041086648216f);
        const __m512 vc2 = _mm512_set1_ps(0.2402265069591007f);
        const __m512i v127 = _mm512_set1_epi32(127);

        const __m512 neg0 = _mm512_max_ps(vn88, _mm512_min_ps(vp88, _mm512_mul_ps(g0, vneg1)));
        const __m512 neg1 = _mm512_max_ps(vn88, _mm512_min_ps(vp88, _mm512_mul_ps(g1, vneg1)));
        const __m512 sc0 = _mm512_mul_ps(neg0, vlog2e);
        const __m512 sc1 = _mm512_mul_ps(neg1, vlog2e);
        const __m512 vn0 = _mm512_roundscale_ps(sc0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m512 vn1 = _mm512_roundscale_ps(sc1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m512 vf0 = _mm512_sub_ps(sc0, vn0);
        const __m512 vf1 = _mm512_sub_ps(sc1, vn1);
        __m512 vp0 = _mm512_fmadd_ps(vc5, vf0, vc4);
        __m512 vp1 = _mm512_fmadd_ps(vc5, vf1, vc4);
        vp0 = _mm512_fmadd_ps(vp0, vf0, vc3);
        vp1 = _mm512_fmadd_ps(vp1, vf1, vc3);
        vp0 = _mm512_fmadd_ps(vp0, vf0, vc2);
        vp1 = _mm512_fmadd_ps(vp1, vf1, vc2);
        vp0 = _mm512_fmadd_ps(vp0, vf0, vln2);
        vp1 = _mm512_fmadd_ps(vp1, vf1, vln2);
        vp0 = _mm512_fmadd_ps(vp0, vf0, vone);
        vp1 = _mm512_fmadd_ps(vp1, vf1, vone);
        const __m512 v2n0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(vn0), v127), 23));
        const __m512 v2n1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(vn1), v127), 23));
        const __m512 vexp0 = _mm512_mul_ps(vp0, v2n0);
        const __m512 vexp1 = _mm512_mul_ps(vp1, v2n1);
        const __m512 vsig0 = _mm512_div_ps(vone, _mm512_add_ps(vone, vexp0));
        const __m512 vsig1 = _mm512_div_ps(vone, _mm512_add_ps(vone, vexp1));
        if constexpr (Act == GatedNormActivation::SiLU)
        {
            act0 = _mm512_mul_ps(g0, vsig0);
            act1 = _mm512_mul_ps(g1, vsig1);
        }
        else
        {
            act0 = vsig0;
            act1 = vsig1;
        }
    }

    /**
     * @brief AVX-512 fast path for norm_dim == 128 && gamma_period == 128.
     * @details Keeps input[0..127] live in 8 ZMMs (single load), reuses thread-hoisted
     *          gamma_eff[0..7], and evaluates gate activations in 2-wide interleaved pairs
     *          with 0-ULP bit-identical arithmetic to gated_rmsnorm_group_avx512.
     */
    template <GatedNormActivation Act>
    static inline void gated_rmsnorm_128_avx512(
        const float *inp, const float *gate, const __m512 (&gamma_eff)[8],
        float *out, float eps, bool prefetch_next = false) noexcept
    {
        const __m512 x0 = _mm512_loadu_ps(inp);
        const __m512 x1 = _mm512_loadu_ps(inp + 16u);
        const __m512 x2 = _mm512_loadu_ps(inp + 32u);
        const __m512 x3 = _mm512_loadu_ps(inp + 48u);
        const __m512 x4 = _mm512_loadu_ps(inp + 64u);
        const __m512 x5 = _mm512_loadu_ps(inp + 80u);
        const __m512 x6 = _mm512_loadu_ps(inp + 96u);
        const __m512 x7 = _mm512_loadu_ps(inp + 112u);

        // Preserve exact sequential FMA order for 0-ULP bit identity with serial M=1.
        __m512 vsum_sq = _mm512_setzero_ps();
        vsum_sq = _mm512_fmadd_ps(x0, x0, vsum_sq);
        vsum_sq = _mm512_fmadd_ps(x1, x1, vsum_sq);
        vsum_sq = _mm512_fmadd_ps(x2, x2, vsum_sq);
        vsum_sq = _mm512_fmadd_ps(x3, x3, vsum_sq);
        vsum_sq = _mm512_fmadd_ps(x4, x4, vsum_sq);
        vsum_sq = _mm512_fmadd_ps(x5, x5, vsum_sq);
        vsum_sq = _mm512_fmadd_ps(x6, x6, vsum_sq);
        vsum_sq = _mm512_fmadd_ps(x7, x7, vsum_sq);

        // Paced write-intent prefetch (PREFETCHW) on next group's output/in-place input
        // and read prefetch on next group's gate overlaps L2->L2 snoops with vdivps latency.
        if (prefetch_next)
        {
            __builtin_prefetch(out + 128u, 1, 3);
            __builtin_prefetch(out + 144u, 1, 3);
            __builtin_prefetch(gate + 128u, 0, 3);
            __builtin_prefetch(gate + 144u, 0, 3);
        }

        // Compute the first gate pair while reduce_add + sqrt + div resolves inv_rms.
        __m512 act0, act1;
        eval_gate_pair_avx512<Act>(_mm512_loadu_ps(gate), _mm512_loadu_ps(gate + 16u), act0, act1);

        const float sum_sq = _mm512_reduce_add_ps(vsum_sq);
        const __m512 vinv_rms = _mm512_set1_ps(1.0f / std::sqrt(sum_sq / 128.0f + eps));

        _mm512_storeu_ps(out, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(x0, vinv_rms), gamma_eff[0]), act0));
        _mm512_storeu_ps(out + 16u, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(x1, vinv_rms), gamma_eff[1]), act1));

        if (prefetch_next)
        {
            __builtin_prefetch(out + 160u, 1, 3);
            __builtin_prefetch(out + 176u, 1, 3);
            __builtin_prefetch(gate + 160u, 0, 3);
            __builtin_prefetch(gate + 176u, 0, 3);
        }
        eval_gate_pair_avx512<Act>(_mm512_loadu_ps(gate + 32u), _mm512_loadu_ps(gate + 48u), act0, act1);
        _mm512_storeu_ps(out + 32u, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(x2, vinv_rms), gamma_eff[2]), act0));
        _mm512_storeu_ps(out + 48u, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(x3, vinv_rms), gamma_eff[3]), act1));

        if (prefetch_next)
        {
            __builtin_prefetch(out + 192u, 1, 3);
            __builtin_prefetch(out + 208u, 1, 3);
            __builtin_prefetch(gate + 192u, 0, 3);
            __builtin_prefetch(gate + 208u, 0, 3);
        }
        eval_gate_pair_avx512<Act>(_mm512_loadu_ps(gate + 64u), _mm512_loadu_ps(gate + 80u), act0, act1);
        _mm512_storeu_ps(out + 64u, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(x4, vinv_rms), gamma_eff[4]), act0));
        _mm512_storeu_ps(out + 80u, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(x5, vinv_rms), gamma_eff[5]), act1));

        if (prefetch_next)
        {
            __builtin_prefetch(out + 224u, 1, 3);
            __builtin_prefetch(out + 240u, 1, 3);
            __builtin_prefetch(gate + 224u, 0, 3);
            __builtin_prefetch(gate + 240u, 0, 3);
        }
        eval_gate_pair_avx512<Act>(_mm512_loadu_ps(gate + 96u), _mm512_loadu_ps(gate + 112u), act0, act1);
        _mm512_storeu_ps(out + 96u, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(x6, vinv_rms), gamma_eff[6]), act0));
        _mm512_storeu_ps(out + 112u, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(x7, vinv_rms), gamma_eff[7]), act1));
    }

    void gated_rmsnorm_group_avx512(const float *input_data, const float *gate_data,
                                    const float *gamma_data, float *output_data,
                                    size_t offset, size_t norm_dim, size_t gamma_period,
                                    float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation)
    {
        const float *inp = input_data + offset;
        const float *gate = gate_data + offset;
        float *out = output_data + offset;

        if (norm_dim == 128u && gamma_period == 128u)
        {
            const __m512 vone = _mm512_set1_ps(1.0f);
            __m512 gamma_eff[8];
            for (size_t k = 0; k < 8u; ++k)
            {
                const __m512 vg = _mm512_loadu_ps(gamma_data + k * 16u);
                gamma_eff[k] = subtract_one ? _mm512_add_ps(vone, vg) : vg;
            }
            if (gate_activation == GatedNormActivation::SiLU)
                gated_rmsnorm_128_avx512<GatedNormActivation::SiLU>(inp, gate, gamma_eff, out, eps);
            else if (gate_activation == GatedNormActivation::Sigmoid)
                gated_rmsnorm_128_avx512<GatedNormActivation::Sigmoid>(inp, gate, gamma_eff, out, eps);
            else
                gated_rmsnorm_128_avx512<GatedNormActivation::Identity>(inp, gate, gamma_eff, out, eps);
            return;
        }

        __m512 vsum_sq = _mm512_setzero_ps();
        const size_t nd_vec = norm_dim & ~static_cast<size_t>(15);
        size_t j = 0;
        for (; j < nd_vec; j += 16)
        {
            __m512 vv = _mm512_loadu_ps(inp + j);
            vsum_sq = _mm512_fmadd_ps(vv, vv, vsum_sq);
        }
        float sum_sq = _mm512_reduce_add_ps(vsum_sq);
        for (; j < norm_dim; ++j)
        {
            const float v = inp[j];
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(norm_dim) + eps);

        const __m512 vinv_rms = _mm512_set1_ps(inv_rms);
        const __m512 vone = _mm512_set1_ps(1.0f);
        const __m512 vneg1 = _mm512_set1_ps(-1.0f);
        const bool aligned_period = (gamma_period >= 16u && (gamma_period % 16u) == 0u);
        size_t gj = 0;
        j = 0;
        for (; j < nd_vec; j += 16)
        {
            __m512 vnorm = _mm512_mul_ps(_mm512_loadu_ps(inp + j), vinv_rms);
            __m512 vgamma = _mm512_loadu_ps(gamma_data + (aligned_period ? gj : (j % gamma_period)));
            if (aligned_period)
            {
                gj += 16u;
                if (gj == gamma_period)
                    gj = 0;
            }
            if (subtract_one)
                vgamma = _mm512_add_ps(vone, vgamma);
            __m512 vgate = _mm512_loadu_ps(gate + j);
            __m512 vgate_act;
            if (gate_activation != GatedNormActivation::Identity)
            {
                __m512 neg_g = _mm512_mul_ps(vgate, vneg1);
                neg_g = _mm512_max_ps(_mm512_set1_ps(-88.0f), _mm512_min_ps(_mm512_set1_ps(88.0f), neg_g));
                const __m512 vlog2e = _mm512_set1_ps(1.4426950408889634f);
                const __m512 vln2 = _mm512_set1_ps(0.6931471805599453f);
                __m512 neg_g_scaled = _mm512_mul_ps(neg_g, vlog2e);
                __m512 vn = _mm512_roundscale_ps(neg_g_scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m512 vf = _mm512_sub_ps(neg_g_scaled, vn);
                __m512 vp = _mm512_fmadd_ps(_mm512_set1_ps(0.0013333558146428f), vf, _mm512_set1_ps(0.0096181291076285f));
                vp = _mm512_fmadd_ps(vp, vf, _mm512_set1_ps(0.0555041086648216f));
                vp = _mm512_fmadd_ps(vp, vf, _mm512_set1_ps(0.2402265069591007f));
                vp = _mm512_fmadd_ps(vp, vf, vln2);
                vp = _mm512_fmadd_ps(vp, vf, vone);
                __m512i vi_n = _mm512_add_epi32(_mm512_cvtps_epi32(vn), _mm512_set1_epi32(127));
                __m512 v2n = _mm512_castsi512_ps(_mm512_slli_epi32(vi_n, 23));
                __m512 vexp = _mm512_mul_ps(vp, v2n);
                __m512 vsig = _mm512_div_ps(vone, _mm512_add_ps(vone, vexp));
                vgate_act = gate_activation == GatedNormActivation::SiLU
                                ? _mm512_mul_ps(vgate, vsig) : vsig;
            }
            else
            {
                vgate_act = vgate;
            }
            _mm512_storeu_ps(out + j, _mm512_mul_ps(_mm512_mul_ps(vnorm, vgamma), vgate_act));
        }
        for (; j < norm_dim; ++j)
        {
            const float normalized = inp[j] * inv_rms;
            const float gamma_eff = subtract_one ? (1.0f + gamma_data[j % gamma_period]) : gamma_data[j % gamma_period];
            const float gate_val = gate[j];
            const float gate_act = gate_activation == GatedNormActivation::Identity ? gate_val :
                (gate_activation == GatedNormActivation::SiLU ? gate_val : 1.0f) /
                    (1.0f + std::exp(-gate_val));
            out[j] = normalized * gamma_eff * gate_act;
        }
    }
#endif

    inline void gated_rmsnorm_group_with_isa(
        const float *input_data, const float *gate_data,
        const float *gamma_data, float *output_data,
        size_t offset, size_t norm_dim, size_t gamma_period,
        float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation,
        ISALevel isa)
    {
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            gated_rmsnorm_group_avx512(input_data, gate_data, gamma_data, output_data,
                                       offset, norm_dim, gamma_period, eps, subtract_one, gate_activation);
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            gated_rmsnorm_group_avx2(input_data, gate_data, gamma_data, output_data,
                                     offset, norm_dim, gamma_period, eps, subtract_one, gate_activation);
            return;
        }
#endif
        (void)isa;
        gated_rmsnorm_group_scalar(input_data, gate_data, gamma_data, output_data,
                                   offset, norm_dim, gamma_period, eps, subtract_one, gate_activation);
    }

    inline void gated_rmsnorm_group(const float *input_data, const float *gate_data,
                                    const float *gamma_data, float *output_data,
                                    size_t offset, size_t norm_dim, size_t gamma_period,
                                    float eps, bool subtract_one, llaminar2::GatedNormActivation gate_activation)
    {
        gated_rmsnorm_group_with_isa(input_data, gate_data, gamma_data, output_data,
                                     offset, norm_dim, gamma_period, eps, subtract_one, gate_activation,
                                     activeISALevel());
    }

    void applyCPUGatedRMSNormGroup(
        const float *input_data, const float *gate_data,
        const float *gamma_data, float *output_data,
        size_t offset, size_t norm_dim, size_t gamma_period,
        float eps, bool subtract_one, GatedNormActivation gate_activation)
    {
        gated_rmsnorm_group(input_data, gate_data, gamma_data, output_data,
                            offset, norm_dim, gamma_period, eps, subtract_one, gate_activation);
    }

    GatedRMSNormStage::GatedRMSNormStage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
        if (!validGatedNormActivation(params_.gate_activation))
            throw std::invalid_argument("GatedRMSNormStage requires an explicit supported gate activation");
        if (params_.publish_q8)
        {
            if (!params_.device_id.is_cuda() || !params_.output || params_.output->native_type() != TensorType::FP32)
                throw std::invalid_argument("GatedRMSNormStage publishes INT8 rows from FP32 on CUDA only");
            publishQ8(params_.seq_len, params_.feature_dim);
        }
    }

    bool GatedRMSNormStage::execute(IDeviceContext *ctx)
    {
        if (!ensureContext(ctx, "GatedRMSNormStage"))
            return false;

        if (!ensureRequiredPointers("GatedRMSNormStage",
                                    {{"input", params_.input},
                                     {"gate", params_.gate},
                                     {"output", params_.output},
                                     {"gamma", const_cast<ITensor *>(params_.gamma)}}))
            return false;

        auto *input_base = requireTensorBasePtr(params_.input, "input");
        auto *gate_base = requireTensorBasePtr(params_.gate, "gate");
        auto *output_base = requireTensorBasePtr(params_.output, "output");
        auto *gamma_base = dynamic_cast<const TensorBase *>(params_.gamma);

        if (!input_base || !gate_base || !output_base || !gamma_base)
        {
            LOG_ERROR("[GatedRMSNormStage] Tensor cast failed");
            return false;
        }

        const int seq_len = (params_.seq_len > 0)
                                ? params_.seq_len
                                : static_cast<int>(input_base->rows());

        const size_t backing_dim = input_base->shape().size() > 1 ? input_base->shape()[1] : input_base->numel();
        const size_t d_model = params_.feature_dim > 0
                                   ? static_cast<size_t>(params_.feature_dim)
                                   : backing_dim;
        const size_t gate_dim = gate_base->shape().size() > 1 ? gate_base->shape()[1] : gate_base->numel();
        const size_t output_dim = output_base->shape().size() > 1 ? output_base->shape()[1] : output_base->numel();
        if (d_model == 0 || d_model > backing_dim || d_model > gate_dim || d_model > output_dim)
        {
            LOG_ERROR("[GatedRMSNormStage] Invalid feature width: feature_dim=" << d_model
                                                                                << " input_width=" << backing_dim
                                                                                << " gate_width=" << gate_dim
                                                                                << " output_width=" << output_dim);
            return false;
        }

        // Determine normalization dimension. When norm_dim > 0, normalize
        // over chunks of norm_dim (per-head normalization). Otherwise, full d_model.
        const size_t norm_dim = (params_.norm_dim > 0)
                                    ? static_cast<size_t>(params_.norm_dim)
                                    : d_model;
        if (norm_dim == 0 || (d_model % norm_dim) != 0)
        {
            LOG_ERROR("[GatedRMSNormStage] Invalid norm width: feature_dim=" << d_model
                                                                             << " norm_dim=" << norm_dim);
            return false;
        }
        const float eps = params_.eps;
        const bool subtract_one = params_.subtract_one;
        const llaminar2::GatedNormActivation gate_activation = params_.gate_activation;

        // Gamma weight may be smaller than norm_dim (e.g., [d_v=128] with full-row
        // norm over value_dim=2048). In this case, gamma cycles every gamma_period elements.
        const size_t gamma_numel = gamma_base->numel();
        const size_t gamma_period = (gamma_numel < norm_dim) ? gamma_numel : norm_dim;

        // GPU dispatch path — do NOT call data()/mutable_data() before this check!
        // Those calls trigger D2H transfers when tensors are GPU-authoritative,
        // then the GPU path re-uploads them (wasteful round-trip).
        if (params_.device_id.is_gpu())
        {
            // Coherence is handled by the executor via bufferContract():
            //   - Arena inputs (ATTN_OUTPUT, GDN_Z) via prepareForRead
            //   - Model weights (gamma) via contract.weight_tensors
            //   - Output (ATTN_OUTPUT) via prepareForWrite + markWritten
            const float *inp_gpu = static_cast<const float *>(input_base->active_data_ptr());
            const float *gate_gpu = static_cast<const float *>(gate_base->active_data_ptr());
            const float *gamma_gpu = static_cast<const float *>(gamma_base->active_data_ptr());
            float *out_gpu = static_cast<float *>(output_base->active_mutable_data_ptr());
            int dev_idx = params_.device_id.toKernelDeviceIndex();
            void *stream = gpuStream();

#ifdef HAVE_CUDA
            if (params_.device_id.is_cuda())
            {
                const ActivationQ8Target q8 = q8Target();
                bool ok = cudaGDN_gated_rmsnorm(
                    inp_gpu, gate_gpu, gamma_gpu, out_gpu,
                    seq_len, static_cast<int>(d_model),
                    static_cast<int>(norm_dim), static_cast<int>(gamma_period),
                    eps, subtract_one, gate_activation,
                    dev_idx, stream, publishes() ? &q8 : nullptr);
                if (ok && publishes())
                    PublishedActivationQ8::publish(out_gpu, q8, stream);
                if (!ok)
                {
                    LOG_ERROR("[GatedRMSNormStage] CUDA kernel failed");
                    return false;
                }
                return true;
            }
#endif
#ifdef HAVE_ROCM
            if (params_.device_id.is_rocm())
            {
                bool ok = rocmGDN_gated_rmsnorm(
                    inp_gpu, gate_gpu, gamma_gpu, out_gpu,
                    seq_len, static_cast<int>(d_model),
                    static_cast<int>(norm_dim), static_cast<int>(gamma_period),
                    eps, subtract_one, gate_activation,
                    dev_idx, stream);
                if (!ok)
                {
                    LOG_ERROR("[GatedRMSNormStage] ROCm kernel failed");
                    return false;
                }
                return true;
            }
#endif
        }

        // CPU path: extract host pointers (only reached when NOT on GPU)
        const float *input_data = input_base->data();
        const float *gate_data = gate_base->data();
        const float *gamma_data = gamma_base->data();
        float *output_data = output_base->mutable_data();

        if (!input_data || !gate_data || !gamma_data || !output_data)
        {
            LOG_ERROR("[GatedRMSNormStage] Null data pointer");
            return false;
        }

        const size_t n_groups = d_model / norm_dim;
        const int total_work = seq_len * static_cast<int>(n_groups);
        const ISALevel isa = activeISALevel();

        // Since d_model == n_groups * norm_dim, (t * d_model + g * norm_dim)
        // equals work_idx * norm_dim identically with zero integer divisions.
        const bool run_serial = (total_work <= 16 && !::llaminar::v2::inLexicalWorkshare());

#if defined(__AVX512F__)
        if (norm_dim == 128u && gamma_period == 128u && isa >= ISALevel::AVX512)
        {
            auto run_128_avx512 = [&]<GatedNormActivation Act>()
            {
                auto load_gamma = [&]()
                {
                    struct GammaRegs
                    {
                        __m512 v[8];
                    } regs;
                    const __m512 vone = _mm512_set1_ps(1.0f);
                    for (size_t k = 0; k < 8u; ++k)
                    {
                        const __m512 vg = _mm512_loadu_ps(gamma_data + k * 16u);
                        regs.v[k] = subtract_one ? _mm512_add_ps(vone, vg) : vg;
                    }
                    return regs;
                };
                if (run_serial)
                {
                    const auto g_regs = load_gamma();
                    for (int work_idx = 0; work_idx < total_work; ++work_idx)
                    {
                        const size_t off = static_cast<size_t>(work_idx) * 128u;
                        gated_rmsnorm_128_avx512<Act>(
                            input_data + off, gate_data + off, g_regs.v, output_data + off, eps,
                            work_idx + 1 < total_work);
                    }
                }
                else
                {
                    auto do_work = [&]()
                    {
                        const auto g_regs = load_gamma();
#pragma omp for schedule(static)
                        for (int work_idx = 0; work_idx < total_work; ++work_idx)
                        {
                            const size_t off = static_cast<size_t>(work_idx) * 128u;
                            gated_rmsnorm_128_avx512<Act>(
                                input_data + off, gate_data + off, g_regs.v, output_data + off, eps,
                                work_idx + 1 < total_work);
                        }
                    };
                    OMP_WORKSHARE_REGION(do_work);
                }
            };
            if (gate_activation == GatedNormActivation::SiLU)
                run_128_avx512.template operator()<GatedNormActivation::SiLU>();
            else if (gate_activation == GatedNormActivation::Sigmoid)
                run_128_avx512.template operator()<GatedNormActivation::Sigmoid>();
            else
                run_128_avx512.template operator()<GatedNormActivation::Identity>();
        }
        else
#endif
#if defined(__AVX2__)
        if (norm_dim == 128u && gamma_period == 128u && isa >= ISALevel::AVX2)
        {
            alignas(32) float gamma_eff[128];
            const float *gamma_ptr = gamma_data;
            if (subtract_one)
            {
                const __m256 vone = _mm256_set1_ps(1.0f);
                for (size_t j = 0; j < 128u; j += 8u)
                    _mm256_store_ps(gamma_eff + j, _mm256_add_ps(vone, _mm256_loadu_ps(gamma_data + j)));
                gamma_ptr = gamma_eff;
            }
            auto run_128_avx2 = [&]<GatedNormActivation Act>()
            {
                if (run_serial)
                {
                    for (int work_idx = 0; work_idx < total_work; ++work_idx)
                    {
                        const size_t off = static_cast<size_t>(work_idx) * 128u;
                        gated_rmsnorm_128_avx2<Act, false>(
                            input_data + off, gate_data + off, gamma_ptr, output_data + off, eps);
                    }
                }
                else
                {
                    auto do_work = [&]()
                    {
#pragma omp for schedule(static)
                        for (int work_idx = 0; work_idx < total_work; ++work_idx)
                        {
                            const size_t off = static_cast<size_t>(work_idx) * 128u;
                            gated_rmsnorm_128_avx2<Act, false>(
                                input_data + off, gate_data + off, gamma_ptr, output_data + off, eps);
                        }
                    };
                    OMP_WORKSHARE_REGION(do_work);
                }
            };
            if (gate_activation == GatedNormActivation::SiLU)
                run_128_avx2.template operator()<GatedNormActivation::SiLU>();
            else if (gate_activation == GatedNormActivation::Sigmoid)
                run_128_avx2.template operator()<GatedNormActivation::Sigmoid>();
            else
                run_128_avx2.template operator()<GatedNormActivation::Identity>();
        }
        else
#endif
        if (run_serial)
        {
            for (int work_idx = 0; work_idx < total_work; ++work_idx)
            {
                const size_t offset = static_cast<size_t>(work_idx) * norm_dim;
                gated_rmsnorm_group_with_isa(input_data, gate_data, gamma_data, output_data,
                                             offset, norm_dim, gamma_period, eps, subtract_one, gate_activation, isa);
            }
        }
        else
        {
            auto do_work = [&]()
            {
#pragma omp for schedule(static)
                for (int work_idx = 0; work_idx < total_work; ++work_idx)
                {
                    const size_t offset = static_cast<size_t>(work_idx) * norm_dim;
                    gated_rmsnorm_group_with_isa(input_data, gate_data, gamma_data, output_data,
                                                 offset, norm_dim, gamma_period, eps, subtract_one, gate_activation, isa);
                }
            };
            OMP_WORKSHARE_REGION(do_work);
        }

        LOG_DEBUG("[GatedRMSNormStage] Executed: seq_len=" << seq_len
                                                           << " d_model=" << d_model
                                                           << " norm_dim=" << norm_dim
                                                           << " n_groups=" << n_groups
                                                           << " gate_activation=" << static_cast<int>(params_.gate_activation)
                                                           << " subtract_one=" << params_.subtract_one);
        return true;
    }

    size_t GatedRMSNormStage::estimatedFlops() const
    {
        auto *input_base = dynamic_cast<TensorBase *>(params_.input);
        if (!input_base)
            return 0;
        // RMSNorm (~3 ops/element) + gate multiply (1 op/element)
        return input_base->numel() * 4;
    }

    size_t GatedRMSNormStage::estimatedMemoryBytes() const
    {
        auto *input_base = dynamic_cast<TensorBase *>(params_.input);
        if (!input_base)
            return 0;
        // Read input + gate + gamma, write output
        return input_base->numel() * 4 * sizeof(float);
    }

    bool GatedRMSNormStage::supportsBackend(ComputeBackendType backend) const
    {
        switch (backend)
        {
        case ComputeBackendType::CPU:
            return true;
#ifdef HAVE_CUDA
        case ComputeBackendType::GPU_CUDA:
            return true;
#endif
#ifdef HAVE_ROCM
        case ComputeBackendType::GPU_ROCM:
            return true;
#endif
        default:
            return false;
        }
    }

    StageDumpInfo GatedRMSNormStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;

        // Use actual seq_len dimensions, not the buffer capacity.
        // Output cols = same as input cols (norm doesn't change dimension).
        auto *out_base = dynamic_cast<const TensorBase *>(params_.output);
        if (out_base)
        {
            const size_t rows = params_.seq_len > 0
                                    ? static_cast<size_t>(params_.seq_len)
                                    : out_base->rows();
            const size_t cols = params_.feature_dim > 0
                                    ? static_cast<size_t>(params_.feature_dim)
                                    : out_base->cols();
            info.addOutput("output", params_.output, rows, cols);
        }

        return info;
    }

    StageBufferRequirements GatedRMSNormStage::getBufferRequirements() const
    {
        return {};
    }

    StageBufferContract GatedRMSNormStage::bufferContract() const
    {
        if (!params_.input_buffer_id || !params_.gate_buffer_id || !params_.output_buffer_id)
            return {};

        StageBufferContract contract;
        if (*params_.input_buffer_id == *params_.output_buffer_id)
        {
            contract.addInOut(*params_.input_buffer_id);
        }
        else
        {
            contract.addInput(*params_.input_buffer_id);
            contract.addOutput(*params_.output_buffer_id);
        }
        contract.addInput(*params_.gate_buffer_id);
        // gamma is a model weight, not arena-managed
        if (params_.gamma)
            contract.addWeight(const_cast<ITensor *>(params_.gamma));
        return contract;
    }

} // namespace llaminar2
