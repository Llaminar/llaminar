/**
 * @file CPUBF16BlockedGemmAVX512.h
 * @brief Zero-spill AVX-512 blocked prefill GEMM and exact 256-lane decode/verifier kernels for BF16/FP16 weights.
 *
 * Provides two orthogonal, spill-free AVX-512 kernel families for CPU floating-point weights:
 *  1. Exact 0-ULP 256-lane binary reduction tree kernels for M=1 decode and M=2..5 grouped verifier:
 *     - `dot1x1Exact256LaneSequentialAVX512`: single-pass contiguous 16-ZMM 1x1 dot (0 spills, 0 stack).
 *     - `dot1x4Exact256K256HoldAAVX512` & `dot4x4Exact256K256HoldWAVX512`: register-resident `K=256`
 *       (`hc_up`, `shared_down`) 1x4 hold-A and 4x4 hold-W kernels (0 spills, 0 stack, 1.0x A & W reuse).
 *     - `dot1x4Exact256Stream4ColAVX512`: `K>=512` 4-column simultaneous 1-pass streaming kernel
 *       (1.0x shared activation load across all 4 weight rows, branch-free `base==0`/`base>=256`,
 *       64B cache-line lookahead within the quad, in-register `reduce256ExactBinaryTree`).
 *  2. `run_fp32x16_blocked_*_prefill_avx512`: High-throughput `8x48` L1d-blocked AVX-512 FMA
 *     prefill GEMM (`Kc=128`, 24 ZMM accumulators + 3 B regs + 1 A broadcast = 28 ZMMs, zero spills)
 *     for ordinary `BackendNative` FP32 x BF16/FP16 linear projections, fused multi-projection
 *     bundles (e.g. GDN `qkv+z`, QSA `q+k+v`, shared `gate+up`), and fused SwiGLU + down projections.
 *     - Vectorized `8x16 -> 16x8` AVX-512 in-register transpose (`18` ZMMs -> zero spills) for both
 *       `A` and `B`, touching at most 8 rows per group (eliminating 4 KiB L1d 8-way conflict misses
 *       on `K = 2048 / 4096`).
 *     - Contiguous L2-hot `c_buf` accumulator buffer (stride 48 floats = 192 B, zero 4 KiB L1d
 *       set-conflict thrashing on `C` across `K / Kc` strips) scattered to `meta.output` once.
 *     - Cooperative 1.0x shared B-panel packing per `k0` strip when `m_bands > 1` (`N <= ~2048`),
 *       and private L1d B-panel packing with zero per-`k0` barriers when `m_bands == 1` (`N` wide).
 *     - Every output element executes the exact same ascending-K FMA sequence regardless of worker
 *       count or bundle grouping, preserving 0-ULP determinism across thread counts, fused vs direct
 *       calls, and request resets.
 */
#pragma once

#if defined(__AVX512F__) && defined(__AVX512BW__)

#include "tensors/Tensors.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/FloatingExpertNumericalContract.h"
#include "kernels/cpu/primitives/SwiGLUPrimitives.h"
#include "utils/OpenMPUtils.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>
#include <immintrin.h>

namespace llaminar2::gemm::bf16_avx512
{
    /** @brief Load 16 contiguous weights as exact FP32 lanes (FP32, FP16, or BF16). */
    template <TensorType WeightType>
    [[gnu::always_inline]] inline __m512 loadWeight16Full(const void *weights, std::size_t idx) noexcept
    {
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
    }

    /** @brief Load up to 16 masked weights as exact FP32 lanes with zero fill for inactive lanes. */
    template <TensorType WeightType>
    [[gnu::always_inline]] inline __m512 loadWeight16Masked(
        const void *weights, std::size_t idx, __mmask16 mask) noexcept
    {
        if constexpr (WeightType == TensorType::FP32)
            return _mm512_maskz_loadu_ps(mask, static_cast<const float *>(weights) + idx);
        else if constexpr (WeightType == TensorType::FP16)
            return _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(
                mask, static_cast<const std::uint16_t *>(weights) + idx));
        else
            return _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(
                    mask, static_cast<const std::uint16_t *>(weights) + idx)),
                16));
    }

    /** @brief Load 16 contiguous activations (FP32, HalfRNE, or physical FP16 HalfStorage). */
    template <bool HalfRNE, bool HalfStorage>
    [[gnu::always_inline]] inline __m512 loadAct16Full(
        const std::conditional_t<HalfStorage, std::uint16_t, float> *activations,
        int first_k) noexcept
    {
        if constexpr (HalfStorage)
        {
            return _mm512_cvtph_ps(_mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(activations + first_k)));
        }
        else
        {
            __m512 a = _mm512_loadu_ps(activations + first_k);
            if constexpr (HalfRNE)
                a = _mm512_cvtph_ps(_mm512_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            return a;
        }
    }

    /** @brief Load up to 16 masked activations with zero fill for inactive lanes. */
    template <bool HalfRNE, bool HalfStorage>
    [[gnu::always_inline]] inline __m512 loadAct16Masked(
        const std::conditional_t<HalfStorage, std::uint16_t, float> *activations,
        int first_k,
        __mmask16 mask) noexcept
    {
        if constexpr (HalfStorage)
        {
            return _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, activations + first_k));
        }
        else
        {
            __m512 a = _mm512_maskz_loadu_ps(mask, activations + first_k);
            if constexpr (HalfRNE)
                a = _mm512_cvtph_ps(_mm512_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            return a;
        }
    }

    /**
     * @brief Reduce 16 FP32 lanes in exact binary-tree order (`stride = 8, 4, 2, 1`).
     *
     * Matches `reduce_gpu_aligned_expert_partials_avx512`'s scalar tail bit-for-bit without
     * spilling a 64-byte `tail16` buffer through stack memory.
     */
    [[gnu::always_inline]] inline float reduce16ExactBinaryTree(__m512 v) noexcept
    {
        const __m256 lo8 = _mm512_castps512_ps256(v);
        const __m256 hi8 = _mm512_extractf32x8_ps(v, 1);
        const __m256 s8 = _mm256_add_ps(lo8, hi8);
        const __m128 lo4 = _mm256_castps256_ps128(s8);
        const __m128 hi4 = _mm256_extractf128_ps(s8, 1);
        const __m128 s4 = _mm_add_ps(lo4, hi4);
        const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        return _mm_cvtss_f32(s1);
    }

    /**
     * @brief Reduce 4x 16-lane FP32 vectors in exact binary-tree order (`stride = 8, 4, 2, 1`).
     *
     * Every floating-point addition preserves the exact left/right operand pairing of
     * `reduce16ExactBinaryTree` (`0-ULP`, bit-identical including signed zero), while collapsing
     * 4 independent horizontal reductions into 11 AVX-512 instructions returning `[r0, r1, r2, r3]`.
     */
    [[gnu::always_inline]] inline __m128 reduce4x16ExactBinaryTreeAVX512(
        __m512 v0, __m512 v1, __m512 v2, __m512 v3) noexcept
    {
        const __m512 s8_01 = _mm512_add_ps(
            _mm512_shuffle_f32x4(v0, v1, 0x44), _mm512_shuffle_f32x4(v0, v1, 0xEE));
        const __m512 s8_23 = _mm512_add_ps(
            _mm512_shuffle_f32x4(v2, v3, 0x44), _mm512_shuffle_f32x4(v2, v3, 0xEE));
        const __m512 s4 = _mm512_add_ps(
            _mm512_shuffle_f32x4(s8_01, s8_23, 0x88), _mm512_shuffle_f32x4(s8_01, s8_23, 0xDD));
        const __m512 s2 = _mm512_add_ps(s4, _mm512_permute_ps(s4, 0x4E));
        const __m512 s1 = _mm512_add_ps(s2, _mm512_permute_ps(s2, 0xB1));
        const __m512i idx = _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        return _mm512_castps512_ps128(_mm512_permutexvar_ps(idx, s1));
    }

    /** @brief Reduce 16 ZMM partial vectors (`256` FP32 lanes) in exact binary-tree order (`128..1`). */
    [[gnu::always_inline]] inline float reduce256ExactBinaryTree(
        __m512 a0, __m512 a1, __m512 a2, __m512 a3,
        __m512 a4, __m512 a5, __m512 a6, __m512 a7,
        __m512 a8, __m512 a9, __m512 a10, __m512 a11,
        __m512 a12, __m512 a13, __m512 a14, __m512 a15) noexcept
    {
        // Stride 128: lane b += lane b+8
        const __m512 s0 = _mm512_add_ps(a0, a8);
        const __m512 s1 = _mm512_add_ps(a1, a9);
        const __m512 s2 = _mm512_add_ps(a2, a10);
        const __m512 s3 = _mm512_add_ps(a3, a11);
        const __m512 s4 = _mm512_add_ps(a4, a12);
        const __m512 s5 = _mm512_add_ps(a5, a13);
        const __m512 s6 = _mm512_add_ps(a6, a14);
        const __m512 s7 = _mm512_add_ps(a7, a15);
        // Stride 64: (0,4), (1,5), (2,6), (3,7)
        const __m512 t0 = _mm512_add_ps(s0, s4);
        const __m512 t1 = _mm512_add_ps(s1, s5);
        const __m512 t2 = _mm512_add_ps(s2, s6);
        const __m512 t3 = _mm512_add_ps(s3, s7);
        // Stride 32: (0,2), (1,3)
        const __m512 u0 = _mm512_add_ps(t0, t2);
        const __m512 u1 = _mm512_add_ps(t1, t3);
        // Stride 16 -> 8 -> 4 -> 2 -> 1
        return reduce16ExactBinaryTree(_mm512_add_ps(u0, u1));
    }

    /** @brief Cold fallback for non-multiple-of-256 K under exact 256-lane binary tree. */
    template <TensorType WeightType, bool HalfRNE, bool HalfStorage>
    __attribute__((noinline)) float dot1x1Exact256LaneOddKAVX512(
        const std::conditional_t<HalfStorage, std::uint16_t, float> *activations,
        const void *weights,
        std::size_t weight_row,
        int k) noexcept
    {
        constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
        alignas(64) float partials[kLanes];
        for (int lane_off = 0; lane_off < kLanes; lane_off += 16)
        {
            __m512 acc = _mm512_setzero_ps();
            for (int base = 0; base < k; base += kLanes)
            {
                const int fk = base + lane_off;
                if (fk >= k)
                    break;
                const int valid = std::min(16, k - fk);
                if (valid == 16)
                {
                    acc = _mm512_fmadd_ps(
                        loadAct16Full<HalfRNE, HalfStorage>(activations, fk),
                        loadWeight16Full<WeightType>(weights, weight_row + static_cast<std::size_t>(fk)),
                        acc);
                }
                else
                {
                    const __mmask16 m = static_cast<__mmask16>((std::uint32_t{1} << valid) - 1u);
                    acc = _mm512_fmadd_ps(
                        loadAct16Masked<HalfRNE, HalfStorage>(activations, fk, m),
                        loadWeight16Masked<WeightType>(weights, weight_row + static_cast<std::size_t>(fk), m),
                        acc);
                }
            }
            _mm512_store_ps(partials + lane_off, acc);
        }
        return reduce256ExactBinaryTree(
            _mm512_load_ps(partials +   0), _mm512_load_ps(partials +  16),
            _mm512_load_ps(partials +  32), _mm512_load_ps(partials +  48),
            _mm512_load_ps(partials +  64), _mm512_load_ps(partials +  80),
            _mm512_load_ps(partials +  96), _mm512_load_ps(partials + 112),
            _mm512_load_ps(partials + 128), _mm512_load_ps(partials + 144),
            _mm512_load_ps(partials + 160), _mm512_load_ps(partials + 176),
            _mm512_load_ps(partials + 192), _mm512_load_ps(partials + 208),
            _mm512_load_ps(partials + 224), _mm512_load_ps(partials + 240));
    }

    /**
     * @brief Single-pass contiguous sequential 16-ZMM exact 256-lane dot product (0 spills, 0 stack).
     *
     * Streams one complete weight row in strict contiguous ascending cache-line order (`+0, +64, ...`)
     * so L1 DCU and L2 hardware streamers sustain peak DDR4 bandwidth without 4 KiB set-conflict
     * aliasing or multi-pass striding. Keeps all 16 partial-sum ZMM vectors live in registers
     * (`16` acc + `1` act + `1` weight = `18` ZMMs, 0 spills) and folds the exact 256-lane binary tree.
     */
    template <TensorType WeightType, bool HalfRNE, bool HalfStorage>
    __attribute__((noinline)) float dot1x1Exact256LaneSequentialAVX512(
        const std::conditional_t<HalfStorage, std::uint16_t, float> *activations,
        const void *weights,
        std::size_t weight_row,
        int k,
        bool prefetch_next_row) noexcept
    {
        constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
        constexpr std::size_t elem_sz = (WeightType == TensorType::FP32) ? 4u : 2u;
        const auto *wb = static_cast<const char *>(weights);

        if (__builtin_expect((k & (kLanes - 1)) != 0, 0))
            return dot1x1Exact256LaneOddKAVX512<WeightType, HalfRNE, HalfStorage>(activations, weights, weight_row, k);

        __m512 a0  = _mm512_setzero_ps(), a1  = _mm512_setzero_ps(), a2  = _mm512_setzero_ps(), a3  = _mm512_setzero_ps();
        __m512 a4  = _mm512_setzero_ps(), a5  = _mm512_setzero_ps(), a6  = _mm512_setzero_ps(), a7  = _mm512_setzero_ps();
        __m512 a8  = _mm512_setzero_ps(), a9  = _mm512_setzero_ps(), a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
        __m512 a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps(), a14 = _mm512_setzero_ps(), a15 = _mm512_setzero_ps();

        for (int base = 0; base < k; base += kLanes)
        {
            const std::size_t wb_off = weight_row + static_cast<std::size_t>(base);
            if (base + 2 * kLanes <= k)
            {
                const std::size_t pf = wb_off + static_cast<std::size_t>(2 * kLanes);
                _mm_prefetch(wb + (pf + 0u) * elem_sz, _MM_HINT_T0);
                _mm_prefetch(wb + (pf + 128u) * elem_sz, _MM_HINT_T0);
            }
            else if (prefetch_next_row && base + kLanes == k)
            {
                const std::size_t nr = weight_row + static_cast<std::size_t>(k);
                _mm_prefetch(wb + (nr + 0u) * elem_sz, _MM_HINT_T0);
                _mm_prefetch(wb + (nr + 128u) * elem_sz, _MM_HINT_T0);
            }

            a0  = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base +   0), loadWeight16Full<WeightType>(weights, wb_off +   0u), a0);
            a1  = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base +  16), loadWeight16Full<WeightType>(weights, wb_off +  16u), a1);
            a2  = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base +  32), loadWeight16Full<WeightType>(weights, wb_off +  32u), a2);
            a3  = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base +  48), loadWeight16Full<WeightType>(weights, wb_off +  48u), a3);
            a4  = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base +  64), loadWeight16Full<WeightType>(weights, wb_off +  64u), a4);
            a5  = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base +  80), loadWeight16Full<WeightType>(weights, wb_off +  80u), a5);
            a6  = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base +  96), loadWeight16Full<WeightType>(weights, wb_off +  96u), a6);
            a7  = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base + 112), loadWeight16Full<WeightType>(weights, wb_off + 112u), a7);
            a8  = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base + 128), loadWeight16Full<WeightType>(weights, wb_off + 128u), a8);
            a9  = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base + 144), loadWeight16Full<WeightType>(weights, wb_off + 144u), a9);
            a10 = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base + 160), loadWeight16Full<WeightType>(weights, wb_off + 160u), a10);
            a11 = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base + 176), loadWeight16Full<WeightType>(weights, wb_off + 176u), a11);
            a12 = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base + 192), loadWeight16Full<WeightType>(weights, wb_off + 192u), a12);
            a13 = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base + 208), loadWeight16Full<WeightType>(weights, wb_off + 208u), a13);
            a14 = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base + 224), loadWeight16Full<WeightType>(weights, wb_off + 224u), a14);
            a15 = _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(activations, base + 240), loadWeight16Full<WeightType>(weights, wb_off + 240u), a15);
        }

        return reduce256ExactBinaryTree(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15);
    }

    /**
     * @brief Exact 0-ULP K=256 1x4 AVX-512 kernel holding all 16 activation vectors in 16 ZMMs.
     *
     * Loads `activations[0..255]` ONCE across all 4 weight rows (`0` spills, `0` stack, `0-ULP` via
     * `_mm512_fmadd_ps(..., zero)` to prevent FP-contraction across reduction tree branches).
     */
    template <TensorType WeightType, bool HalfRNE, bool HalfStorage>
    __attribute__((noinline)) void dot1x4Exact256K256HoldAAVX512(
        const std::conditional_t<HalfStorage, std::uint16_t, float> *activations,
        const void *weights,
        std::size_t first_weight_row,
        float reduced[4]) noexcept
    {
        const __m512 z = _mm512_setzero_ps();
        const __m512 a0  = loadAct16Full<HalfRNE, HalfStorage>(activations,   0);
        const __m512 a1  = loadAct16Full<HalfRNE, HalfStorage>(activations,  16);
        const __m512 a2  = loadAct16Full<HalfRNE, HalfStorage>(activations,  32);
        const __m512 a3  = loadAct16Full<HalfRNE, HalfStorage>(activations,  48);
        const __m512 a4  = loadAct16Full<HalfRNE, HalfStorage>(activations,  64);
        const __m512 a5  = loadAct16Full<HalfRNE, HalfStorage>(activations,  80);
        const __m512 a6  = loadAct16Full<HalfRNE, HalfStorage>(activations,  96);
        const __m512 a7  = loadAct16Full<HalfRNE, HalfStorage>(activations, 112);
        const __m512 a8  = loadAct16Full<HalfRNE, HalfStorage>(activations, 128);
        const __m512 a9  = loadAct16Full<HalfRNE, HalfStorage>(activations, 144);
        const __m512 a10 = loadAct16Full<HalfRNE, HalfStorage>(activations, 160);
        const __m512 a11 = loadAct16Full<HalfRNE, HalfStorage>(activations, 176);
        const __m512 a12 = loadAct16Full<HalfRNE, HalfStorage>(activations, 192);
        const __m512 a13 = loadAct16Full<HalfRNE, HalfStorage>(activations, 208);
        const __m512 a14 = loadAct16Full<HalfRNE, HalfStorage>(activations, 224);
        const __m512 a15 = loadAct16Full<HalfRNE, HalfStorage>(activations, 240);
#pragma GCC unroll 1
        for (int c = 0; c < 4; ++c)
        {
            const std::size_t r = first_weight_row + static_cast<std::size_t>(c) * 256u;
            const __m512 t0 = _mm512_add_ps(
                _mm512_add_ps(_mm512_fmadd_ps(a0, loadWeight16Full<WeightType>(weights, r +   0u), z),
                              _mm512_fmadd_ps(a8, loadWeight16Full<WeightType>(weights, r + 128u), z)),
                _mm512_add_ps(_mm512_fmadd_ps(a4, loadWeight16Full<WeightType>(weights, r +  64u), z),
                              _mm512_fmadd_ps(a12, loadWeight16Full<WeightType>(weights, r + 192u), z)));
            const __m512 t2 = _mm512_add_ps(
                _mm512_add_ps(_mm512_fmadd_ps(a2,  loadWeight16Full<WeightType>(weights, r +  32u), z),
                              _mm512_fmadd_ps(a10, loadWeight16Full<WeightType>(weights, r + 160u), z)),
                _mm512_add_ps(_mm512_fmadd_ps(a6,  loadWeight16Full<WeightType>(weights, r +  96u), z),
                              _mm512_fmadd_ps(a14, loadWeight16Full<WeightType>(weights, r + 224u), z)));
            const __m512 u0 = _mm512_add_ps(t0, t2);
            const __m512 t1 = _mm512_add_ps(
                _mm512_add_ps(_mm512_fmadd_ps(a1,  loadWeight16Full<WeightType>(weights, r +  16u), z),
                              _mm512_fmadd_ps(a9,  loadWeight16Full<WeightType>(weights, r + 144u), z)),
                _mm512_add_ps(_mm512_fmadd_ps(a5,  loadWeight16Full<WeightType>(weights, r +  80u), z),
                              _mm512_fmadd_ps(a13, loadWeight16Full<WeightType>(weights, r + 208u), z)));
            const __m512 t3 = _mm512_add_ps(
                _mm512_add_ps(_mm512_fmadd_ps(a3,  loadWeight16Full<WeightType>(weights, r +  48u), z),
                              _mm512_fmadd_ps(a11, loadWeight16Full<WeightType>(weights, r + 176u), z)),
                _mm512_add_ps(_mm512_fmadd_ps(a7,  loadWeight16Full<WeightType>(weights, r + 112u), z),
                              _mm512_fmadd_ps(a15, loadWeight16Full<WeightType>(weights, r + 240u), z)));
            reduced[c] = reduce16ExactBinaryTree(_mm512_add_ps(u0, _mm512_add_ps(t1, t3)));
        }
    }

    /**
     * @brief Exact 0-ULP K=256 Hold-A AVX-512 stripe kernel (`[q_begin, q_end)` quads of 4 rows).
     *
     * Loads `activations[0..255]` ONCE into 16 ZMM registers for the entire thread stripe
     * (eliminating 517K redundant activation loads per `markov_w2 [129280, 256]` call),
     * collapses 4 output columns per iteration via `reduce4x16ExactBinaryTreeAVX512`, and
     * issues dual-distance L2 (`T1`, +10 quads = 20 KiB) + L1 (`T0`, +3 quads = 6 KiB) prefetches.
     */
    template <TensorType WeightType, bool HalfRNE, bool HalfStorage, bool NormalizeNegZero>
    __attribute__((noinline)) void runStripeExact256K256HoldAAVX512(
        const std::conditional_t<HalfStorage, std::uint16_t, float> *activations,
        const void *weights,
        float *output,
        int q_begin,
        int q_end,
        int total_quads) noexcept
    {
        constexpr std::size_t elem_sz = (WeightType == TensorType::FP32) ? 4u : 2u;
        constexpr std::size_t row_bytes = 256u * elem_sz;
        const char *const wb = static_cast<const char *>(weights);
        const __m512 z = _mm512_setzero_ps();
        const __m128 z128 = _mm_setzero_ps();
        const __m512 a0  = loadAct16Full<HalfRNE, HalfStorage>(activations,   0);
        const __m512 a1  = loadAct16Full<HalfRNE, HalfStorage>(activations,  16);
        const __m512 a2  = loadAct16Full<HalfRNE, HalfStorage>(activations,  32);
        const __m512 a3  = loadAct16Full<HalfRNE, HalfStorage>(activations,  48);
        const __m512 a4  = loadAct16Full<HalfRNE, HalfStorage>(activations,  64);
        const __m512 a5  = loadAct16Full<HalfRNE, HalfStorage>(activations,  80);
        const __m512 a6  = loadAct16Full<HalfRNE, HalfStorage>(activations,  96);
        const __m512 a7  = loadAct16Full<HalfRNE, HalfStorage>(activations, 112);
        const __m512 a8  = loadAct16Full<HalfRNE, HalfStorage>(activations, 128);
        const __m512 a9  = loadAct16Full<HalfRNE, HalfStorage>(activations, 144);
        const __m512 a10 = loadAct16Full<HalfRNE, HalfStorage>(activations, 160);
        const __m512 a11 = loadAct16Full<HalfRNE, HalfStorage>(activations, 176);
        const __m512 a12 = loadAct16Full<HalfRNE, HalfStorage>(activations, 192);
        const __m512 a13 = loadAct16Full<HalfRNE, HalfStorage>(activations, 208);
        const __m512 a14 = loadAct16Full<HalfRNE, HalfStorage>(activations, 224);
        const __m512 a15 = loadAct16Full<HalfRNE, HalfStorage>(activations, 240);

        auto eval_row = [&](std::size_t r) __attribute__((always_inline)) -> __m512 {
            const __m512 t0 = _mm512_add_ps(
                _mm512_add_ps(_mm512_fmadd_ps(a0,  loadWeight16Full<WeightType>(weights, r +   0u), z),
                              _mm512_fmadd_ps(a8,  loadWeight16Full<WeightType>(weights, r + 128u), z)),
                _mm512_add_ps(_mm512_fmadd_ps(a4,  loadWeight16Full<WeightType>(weights, r +  64u), z),
                              _mm512_fmadd_ps(a12, loadWeight16Full<WeightType>(weights, r + 192u), z)));
            const __m512 t2 = _mm512_add_ps(
                _mm512_add_ps(_mm512_fmadd_ps(a2,  loadWeight16Full<WeightType>(weights, r +  32u), z),
                              _mm512_fmadd_ps(a10, loadWeight16Full<WeightType>(weights, r + 160u), z)),
                _mm512_add_ps(_mm512_fmadd_ps(a6,  loadWeight16Full<WeightType>(weights, r +  96u), z),
                              _mm512_fmadd_ps(a14, loadWeight16Full<WeightType>(weights, r + 224u), z)));
            const __m512 u0 = _mm512_add_ps(t0, t2);
            const __m512 t1 = _mm512_add_ps(
                _mm512_add_ps(_mm512_fmadd_ps(a1,  loadWeight16Full<WeightType>(weights, r +  16u), z),
                              _mm512_fmadd_ps(a9,  loadWeight16Full<WeightType>(weights, r + 144u), z)),
                _mm512_add_ps(_mm512_fmadd_ps(a5,  loadWeight16Full<WeightType>(weights, r +  80u), z),
                              _mm512_fmadd_ps(a13, loadWeight16Full<WeightType>(weights, r + 208u), z)));
            const __m512 t3 = _mm512_add_ps(
                _mm512_add_ps(_mm512_fmadd_ps(a3,  loadWeight16Full<WeightType>(weights, r +  48u), z),
                              _mm512_fmadd_ps(a11, loadWeight16Full<WeightType>(weights, r + 176u), z)),
                _mm512_add_ps(_mm512_fmadd_ps(a7,  loadWeight16Full<WeightType>(weights, r + 112u), z),
                              _mm512_fmadd_ps(a15, loadWeight16Full<WeightType>(weights, r + 240u), z)));
            return _mm512_add_ps(u0, _mm512_add_ps(t1, t3));
        };

#pragma GCC unroll 1
        for (int q = q_begin; q < q_end; ++q)
        {
            if (q + 10 < total_quads)
            {
                const char *const p1 = wb + static_cast<std::size_t>((q + 10) * 4) * row_bytes;
                for (int c = 0; c < 4; ++c)
                {
                    const char *const pr = p1 + static_cast<std::size_t>(c) * row_bytes;
                    _mm_prefetch(pr + 0u, _MM_HINT_T1);
                    _mm_prefetch(pr + 256u, _MM_HINT_T1);
                }
            }
            if (q + 3 < total_quads)
            {
                const char *const p0 = wb + static_cast<std::size_t>((q + 3) * 4) * row_bytes;
                for (int c = 0; c < 4; ++c)
                {
                    const char *const pr = p0 + static_cast<std::size_t>(c) * row_bytes;
                    _mm_prefetch(pr + 0u, _MM_HINT_T0);
                    _mm_prefetch(pr + 256u, _MM_HINT_T0);
                }
            }
            const int col0 = q * 4;
            const std::size_t r0 = static_cast<std::size_t>(col0) * 256u;
            const __m512 v0 = eval_row(r0 + 0u * 256u);
            const __m512 v1 = eval_row(r0 + 1u * 256u);
            const __m512 v2 = eval_row(r0 + 2u * 256u);
            const __m512 v3 = eval_row(r0 + 3u * 256u);
            __m128 out4 = reduce4x16ExactBinaryTreeAVX512(v0, v1, v2, v3);
            if constexpr (NormalizeNegZero)
                out4 = _mm_add_ps(out4, z128);
            _mm_storeu_ps(output + col0, out4);
        }
    }

    /**
     * @brief Exact 0-ULP K=256 4x4 AVX-512 kernel holding all 16 weight vectors per col in 16 ZMMs.
     *
     * Eliminates both the 16 KiB `partials[4][4][256]` stack-clash probe and redundant BF16/FP16
     * unpack across all 4 verifier rows (`0` spills, `0` stack, `1.54x` faster on `hc_up`).
     */
    template <TensorType WeightType, bool HalfRNE, bool HalfStorage>
    __attribute__((noinline)) void dot4x4Exact256K256HoldWAVX512(
        const std::conditional_t<HalfStorage, std::uint16_t, float> *activations,
        const void *weights,
        std::size_t first_weight_row,
        float reduced[4][4]) noexcept
    {
        const __m512 z = _mm512_setzero_ps();
#pragma GCC unroll 1
        for (int c = 0; c < 4; ++c)
        {
            const std::size_t wr = first_weight_row + static_cast<std::size_t>(c) * 256u;
            const __m512 w0  = loadWeight16Full<WeightType>(weights, wr +   0u);
            const __m512 w1  = loadWeight16Full<WeightType>(weights, wr +  16u);
            const __m512 w2  = loadWeight16Full<WeightType>(weights, wr +  32u);
            const __m512 w3  = loadWeight16Full<WeightType>(weights, wr +  48u);
            const __m512 w4  = loadWeight16Full<WeightType>(weights, wr +  64u);
            const __m512 w5  = loadWeight16Full<WeightType>(weights, wr +  80u);
            const __m512 w6  = loadWeight16Full<WeightType>(weights, wr +  96u);
            const __m512 w7  = loadWeight16Full<WeightType>(weights, wr + 112u);
            const __m512 w8  = loadWeight16Full<WeightType>(weights, wr + 128u);
            const __m512 w9  = loadWeight16Full<WeightType>(weights, wr + 144u);
            const __m512 w10 = loadWeight16Full<WeightType>(weights, wr + 160u);
            const __m512 w11 = loadWeight16Full<WeightType>(weights, wr + 176u);
            const __m512 w12 = loadWeight16Full<WeightType>(weights, wr + 192u);
            const __m512 w13 = loadWeight16Full<WeightType>(weights, wr + 208u);
            const __m512 w14 = loadWeight16Full<WeightType>(weights, wr + 224u);
            const __m512 w15 = loadWeight16Full<WeightType>(weights, wr + 240u);
#pragma GCC unroll 1
            for (int r = 0; r < 4; ++r)
            {
                const auto *ar = activations + static_cast<std::size_t>(r) * 256u;
                const __m512 t0 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,   0), w0, z),
                                  _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 128), w8, z)),
                    _mm512_add_ps(_mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,  64), w4, z),
                                  _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 192), w12, z)));
                const __m512 t2 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,  32), w2, z),
                                  _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 160), w10, z)),
                    _mm512_add_ps(_mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,  96), w6, z),
                                  _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 224), w14, z)));
                const __m512 u0 = _mm512_add_ps(t0, t2);
                const __m512 t1 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,  16), w1, z),
                                  _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 144), w9, z)),
                    _mm512_add_ps(_mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,  80), w5, z),
                                  _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 208), w13, z)));
                const __m512 t3 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,  48), w3, z),
                                  _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 176), w11, z)),
                    _mm512_add_ps(_mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 112), w7, z),
                                  _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 240), w15, z)));
                reduced[r][c] = reduce16ExactBinaryTree(_mm512_add_ps(u0, _mm512_add_ps(t1, t3)));
            }
        }
    }

    /**
     * @brief Exact 0-ULP `k >= 512` (`k % 256 == 0`) 1x4 4-column simultaneous streaming kernel.
     *
     * Loads every 16-lane activation vector ONCE and shares it across all 4 weight columns
     * (critical on 2-socket shared-activation grouped verifier where reloading `a` 4x thrashes
     * L1d/L2 across 28 cores), splits `base == 0` from `base >= 256` to eliminate inner-loop
     * branching, prefetches every 64-byte cache line of `next_base` within the current quad,
     * and folds all 4 columns via pure in-register `reduce256ExactBinaryTree`.
     */
    template <TensorType WeightType, bool HalfRNE, bool HalfStorage>
    __attribute__((noinline)) void dot1x4Exact256Stream4ColAVX512(
        const std::conditional_t<HalfStorage, std::uint16_t, float> *activations,
        const void *weights,
        std::size_t first_weight_row,
        int k,
        float reduced[4]) noexcept
    {
        constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
        constexpr int kVectorLanes = 16;
        constexpr std::size_t elem_sz = (WeightType == TensorType::FP32) ? 4u : 2u;
        const auto *wb = static_cast<const char *>(weights);
        const std::size_t stride_k = static_cast<std::size_t>(k);

        alignas(64) float partials[4][kLanes];

        // base == 0: branch-free initial product store + next-segment 64B cache-line prefetch.
        const __m512 z = _mm512_setzero_ps();
        for (int lane = 0; lane < kLanes; lane += kVectorLanes)
        {
            const __m512 a = loadAct16Full<HalfRNE, HalfStorage>(activations, lane);
            const std::size_t wk = first_weight_row + static_cast<std::size_t>(lane);
            if (kLanes < k && (lane & 31) == 0)
            {
                const std::size_t pwk = first_weight_row + static_cast<std::size_t>(kLanes + lane);
                _mm_prefetch(wb + (pwk + 0u * stride_k) * elem_sz, _MM_HINT_T0);
                _mm_prefetch(wb + (pwk + 1u * stride_k) * elem_sz, _MM_HINT_T0);
                _mm_prefetch(wb + (pwk + 2u * stride_k) * elem_sz, _MM_HINT_T0);
                _mm_prefetch(wb + (pwk + 3u * stride_k) * elem_sz, _MM_HINT_T0);
            }
            _mm512_store_ps(partials[0] + lane, _mm512_fmadd_ps(a, loadWeight16Full<WeightType>(weights, wk + 0u * stride_k), z));
            _mm512_store_ps(partials[1] + lane, _mm512_fmadd_ps(a, loadWeight16Full<WeightType>(weights, wk + 1u * stride_k), z));
            _mm512_store_ps(partials[2] + lane, _mm512_fmadd_ps(a, loadWeight16Full<WeightType>(weights, wk + 2u * stride_k), z));
            _mm512_store_ps(partials[3] + lane, _mm512_fmadd_ps(a, loadWeight16Full<WeightType>(weights, wk + 3u * stride_k), z));
        }

        // base >= 256: branch-free ascending-K FMA pass with 1.0x activation reuse across 4 columns.
        for (int base = kLanes; base < k; base += kLanes)
        {
            const int next_base = base + kLanes;
            const bool do_pf = (next_base < k);
            for (int lane = 0; lane < kLanes; lane += kVectorLanes)
            {
                const int first_k = base + lane;
                const __m512 a = loadAct16Full<HalfRNE, HalfStorage>(activations, first_k);
                const std::size_t wk = first_weight_row + static_cast<std::size_t>(first_k);
                if (do_pf && (lane & 31) == 0)
                {
                    const std::size_t pwk = first_weight_row + static_cast<std::size_t>(next_base + lane);
                    _mm_prefetch(wb + (pwk + 0u * stride_k) * elem_sz, _MM_HINT_T0);
                    _mm_prefetch(wb + (pwk + 1u * stride_k) * elem_sz, _MM_HINT_T0);
                    _mm_prefetch(wb + (pwk + 2u * stride_k) * elem_sz, _MM_HINT_T0);
                    _mm_prefetch(wb + (pwk + 3u * stride_k) * elem_sz, _MM_HINT_T0);
                }
                _mm512_store_ps(partials[0] + lane,
                    _mm512_fmadd_ps(a, loadWeight16Full<WeightType>(weights, wk + 0u * stride_k), _mm512_load_ps(partials[0] + lane)));
                _mm512_store_ps(partials[1] + lane,
                    _mm512_fmadd_ps(a, loadWeight16Full<WeightType>(weights, wk + 1u * stride_k), _mm512_load_ps(partials[1] + lane)));
                _mm512_store_ps(partials[2] + lane,
                    _mm512_fmadd_ps(a, loadWeight16Full<WeightType>(weights, wk + 2u * stride_k), _mm512_load_ps(partials[2] + lane)));
                _mm512_store_ps(partials[3] + lane,
                    _mm512_fmadd_ps(a, loadWeight16Full<WeightType>(weights, wk + 3u * stride_k), _mm512_load_ps(partials[3] + lane)));
            }
        }

        for (int c = 0; c < 4; ++c)
        {
            reduced[c] = reduce256ExactBinaryTree(
                _mm512_load_ps(partials[c] +   0), _mm512_load_ps(partials[c] +  16),
                _mm512_load_ps(partials[c] +  32), _mm512_load_ps(partials[c] +  48),
                _mm512_load_ps(partials[c] +  64), _mm512_load_ps(partials[c] +  80),
                _mm512_load_ps(partials[c] +  96), _mm512_load_ps(partials[c] + 112),
                _mm512_load_ps(partials[c] + 128), _mm512_load_ps(partials[c] + 144),
                _mm512_load_ps(partials[c] + 160), _mm512_load_ps(partials[c] + 176),
                _mm512_load_ps(partials[c] + 192), _mm512_load_ps(partials[c] + 208),
                _mm512_load_ps(partials[c] + 224), _mm512_load_ps(partials[c] + 240));
        }
    }

    /**
     * @brief Exact 0-ULP 1x4 AVX-512 256-lane binary tree dispatcher.
     *
     * Routes `k == 256` (`hc_up`, `shared_down`) to zero-stack register-resident `holdA`,
     * `k >= 512` (`k % 256 == 0`) to 4-column simultaneous `1.0x`-activation streaming,
     * and odd `k` to exact masked `dot1x1Exact256LaneOddKAVX512`.
     */
    template <TensorType WeightType, bool HalfRNE, bool HalfStorage>
    inline void dot_gpu_aligned_expert_1x4_avx512_inreg(
        const std::conditional_t<HalfStorage, std::uint16_t, float> *activations,
        const void *weights,
        std::size_t first_weight_row,
        int k,
        float reduced[4]) noexcept
    {
        constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
        if (k == kLanes)
        {
            dot1x4Exact256K256HoldAAVX512<WeightType, HalfRNE, HalfStorage>(
                activations, weights, first_weight_row, reduced);
            return;
        }
        if (__builtin_expect(k > 0 && (k & (kLanes - 1)) == 0, 1))
        {
            dot1x4Exact256Stream4ColAVX512<WeightType, HalfRNE, HalfStorage>(
                activations, weights, first_weight_row, k, reduced);
            return;
        }
        const std::size_t stride_k = static_cast<std::size_t>(k);
        for (int c = 0; c < 4; ++c)
        {
            reduced[c] = dot1x1Exact256LaneOddKAVX512<WeightType, HalfRNE, HalfStorage>(
                activations, weights, first_weight_row + static_cast<std::size_t>(c) * stride_k, k);
        }
    }

    // =========================================================================
    // Peak-FMA Blocked 8x48 AVX-512 Prefill GEMM for BackendNative FP32 x BF16/FP16
    // =========================================================================

    constexpr int kBlockedMr = 8;
    constexpr int kBlockedNr = 48;
    constexpr int kBlockedKc = 128;

    /**
     * @brief Zero-spill in-register `8x16 -> 16x8` FP32 transpose (`18` ZMMs live, `0` spills).
     *
     * Given 8 input rows `r[0..7]` each containing 16 consecutive `k` elements, writes 16
     * transposed rows of 8 floats into `dst[kk * dst_row_stride + 0..7]`. Because each call
     * consumes exactly 8 source rows, it fits inside 8-way L1d without 4 KiB set-conflict misses
     * even when source row strides are multiples of 4096 bytes (`K = 2048` / `K = 4096`).
     */
    [[gnu::always_inline]] inline void transpose8x16StoreAVX512(
        const __m512 (&r)[8],
        float *dst,
        std::size_t dst_row_stride) noexcept
    {
        const __m512 u0 = _mm512_unpacklo_ps(r[0], r[1]);
        const __m512 u1 = _mm512_unpackhi_ps(r[0], r[1]);
        const __m512 u2 = _mm512_unpacklo_ps(r[2], r[3]);
        const __m512 u3 = _mm512_unpackhi_ps(r[2], r[3]);
        const __m512 u4 = _mm512_unpacklo_ps(r[4], r[5]);
        const __m512 u5 = _mm512_unpackhi_ps(r[4], r[5]);
        const __m512 u6 = _mm512_unpacklo_ps(r[6], r[7]);
        const __m512 u7 = _mm512_unpackhi_ps(r[6], r[7]);

        const __m512 v0 = _mm512_shuffle_ps(u0, u2, 0x44);
        const __m512 v1 = _mm512_shuffle_ps(u0, u2, 0xEE);
        const __m512 v2 = _mm512_shuffle_ps(u1, u3, 0x44);
        const __m512 v3 = _mm512_shuffle_ps(u1, u3, 0xEE);
        const __m512 v4 = _mm512_shuffle_ps(u4, u6, 0x44);
        const __m512 v5 = _mm512_shuffle_ps(u4, u6, 0xEE);
        const __m512 v6 = _mm512_shuffle_ps(u5, u7, 0x44);
        const __m512 v7 = _mm512_shuffle_ps(u5, u7, 0xEE);

        const __m512i idx_a = _mm512_setr_epi32(
            0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
        const __m512i idx_b = _mm512_setr_epi32(
            8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);

        auto emit_quad = [&](int i, __m512 lo, __m512 hi) noexcept {
            const __m512 za = _mm512_permutex2var_ps(lo, idx_a, hi);
            const __m512 zb = _mm512_permutex2var_ps(lo, idx_b, hi);
            _mm256_storeu_ps(dst + static_cast<std::size_t>(i + 0) * dst_row_stride, _mm512_castps512_ps256(za));
            _mm256_storeu_ps(dst + static_cast<std::size_t>(i + 4) * dst_row_stride, _mm512_extractf32x8_ps(za, 1));
            _mm256_storeu_ps(dst + static_cast<std::size_t>(i + 8) * dst_row_stride, _mm512_castps512_ps256(zb));
            _mm256_storeu_ps(dst + static_cast<std::size_t>(i + 12) * dst_row_stride, _mm512_extractf32x8_ps(zb, 1));
        };
        emit_quad(0, v0, v4);
        emit_quad(1, v1, v5);
        emit_quad(2, v2, v6);
        emit_quad(3, v3, v7);
    }

    /**
     * @brief Pack up to 48 rows of transposed BF16/FP16 B `[col0..col0+n_live-1, k0..k0+kc-1]`
     *        into a 64B-aligned L1d-resident `[kc][48]` FP32 panel (`0` ZMM spills, `0` 4 KiB aliasing).
     */
    template <TensorType WeightType>
    __attribute__((noinline)) void packBPanel48AVX512(
        const std::uint16_t *B,
        int col0,
        int n_live,
        int k0,
        int kc,
        int K,
        float (*b_pack)[kBlockedNr]) noexcept
    {
        const std::size_t k_stride = static_cast<std::size_t>(K);
        const int full_k = kc & ~15;

        if (n_live == kBlockedNr && full_k > 0)
        {
            for (int grp = 0; grp < 6; ++grp)
            {
                const int c_base = col0 + grp * 8;
                const int col_dst = grp * 8;
                for (int kk = 0; kk < full_k; kk += 16)
                {
                    const std::size_t k_off = static_cast<std::size_t>(k0 + kk);
                    __m512 rows8[8];
#pragma GCC unroll 8
                    for (int c = 0; c < 8; ++c)
                    {
                        rows8[c] = loadWeight16Full<WeightType>(
                            B, static_cast<std::size_t>(c_base + c) * k_stride + k_off);
                    }
                    transpose8x16StoreAVX512(rows8, &b_pack[kk][col_dst], static_cast<std::size_t>(kBlockedNr));
                }
            }
        }
        else if (full_k > 0)
        {
            for (int grp = 0; grp < 6; ++grp)
            {
                const int c_base = col0 + grp * 8;
                const int col_dst = grp * 8;
                const int g_live = std::clamp(n_live - grp * 8, 0, 8);
                const __m512 z = _mm512_setzero_ps();
                for (int kk = 0; kk < full_k; kk += 16)
                {
                    const std::size_t k_off = static_cast<std::size_t>(k0 + kk);
                    __m512 rows8[8];
#pragma GCC unroll 8
                    for (int c = 0; c < 8; ++c)
                    {
                        rows8[c] = (c < g_live)
                            ? loadWeight16Full<WeightType>(
                                  B, static_cast<std::size_t>(c_base + c) * k_stride + k_off)
                            : z;
                    }
                    transpose8x16StoreAVX512(rows8, &b_pack[kk][col_dst], static_cast<std::size_t>(kBlockedNr));
                }
            }
        }

        // Scalar tail for kc % 16 != 0 (uncommon in transformer shapes).
        for (int kk = full_k; kk < kc; ++kk)
        {
            const std::size_t k_off = static_cast<std::size_t>(k0 + kk);
            for (int c = 0; c < n_live; ++c)
            {
                const std::uint16_t raw = B[static_cast<std::size_t>(col0 + c) * k_stride + k_off];
                if constexpr (WeightType == TensorType::BF16)
                {
                    const std::uint32_t bits = static_cast<std::uint32_t>(raw) << 16u;
                    float f;
                    std::memcpy(&f, &bits, sizeof(f));
                    b_pack[kk][c] = f;
                }
                else
                {
                    b_pack[kk][c] = _mm512_cvtss_f32(_mm512_cvtph_ps(_mm256_set1_epi16(static_cast<short>(raw))));
                }
            }
            for (int c = n_live; c < kBlockedNr; ++c)
                b_pack[kk][c] = 0.0f;
        }
    }

    /**
     * @brief Vectorized pack of one 8-row tile of FP32 A `[row0..row0+live_r-1, k0..k0+kc-1]`
     *        into `[kc][8]` (`0` ZMM spills, `8` rows -> zero 4 KiB L1d conflict misses).
     */
    __attribute__((noinline)) inline void packATile8AVX512(
        const float *A,
        int row0,
        int live_r,
        int k0,
        int kc,
        int K,
        float *dst) noexcept
    {
        const std::size_t k_stride = static_cast<std::size_t>(K);
        const float *rp[kBlockedMr];
        for (int r = 0; r < live_r; ++r)
            rp[r] = A + static_cast<std::size_t>(row0 + r) * k_stride + static_cast<std::size_t>(k0);
        for (int r = live_r; r < kBlockedMr; ++r)
            rp[r] = rp[live_r - 1];

        const int full_k = kc & ~15;
        for (int kk = 0; kk < full_k; kk += 16)
        {
            __m512 rows8[8];
#pragma GCC unroll 8
            for (int r = 0; r < 8; ++r)
                rows8[r] = _mm512_loadu_ps(rp[r] + kk);
            transpose8x16StoreAVX512(rows8, dst + static_cast<std::size_t>(kk) * kBlockedMr, kBlockedMr);
        }
        for (int kk = full_k; kk < kc; ++kk)
        {
            float *d = dst + static_cast<std::size_t>(kk) * kBlockedMr;
#pragma GCC unroll 8
            for (int r = 0; r < kBlockedMr; ++r)
                d[r] = rp[r][kk];
        }
    }

    /**
     * @brief Zero-spill `R x 48` AVX-512 FMA microkernel (`R <= 8`, contiguous `c_tile[8][48]`).
     *
     * Uses `3*R <= 24` ZMM accumulators + `3` B-weight ZMMs + `1` A broadcast = `28` ZMMs (`0` spills
     * across all `R = 1..8`, `24/11 = 2.18` FMAs per load). Operates exclusively on a 64B-aligned
     * contiguous `c_tile[8][48]` (stride `192 B`) so `C` never suffers 4 KiB L1d set aliasing.
     */
    template <int R>
    __attribute__((noinline)) void microkernelRx48AVX512(
        const float *__restrict__ a_pack,
        const float (*__restrict__ b_pack)[kBlockedNr],
        int kc,
        float *__restrict__ c_tile,
        bool first_k) noexcept
    {
        static_assert(R >= 1 && R <= kBlockedMr);
        __m512 acc0[R], acc1[R], acc2[R];

        if (first_k)
        {
#pragma GCC unroll 8
            for (int r = 0; r < R; ++r)
            {
                acc0[r] = _mm512_setzero_ps();
                acc1[r] = _mm512_setzero_ps();
                acc2[r] = _mm512_setzero_ps();
            }
        }
        else
        {
#pragma GCC unroll 8
            for (int r = 0; r < R; ++r)
            {
                const float *cr = c_tile + static_cast<std::size_t>(r) * kBlockedNr;
                acc0[r] = _mm512_load_ps(cr + 0);
                acc1[r] = _mm512_load_ps(cr + 16);
                acc2[r] = _mm512_load_ps(cr + 32);
            }
        }

        const float *ap = a_pack;
        const float *bp = &b_pack[0][0];
        int kk = 0;
        for (; kk + 4 <= kc; kk += 4)
        {
#pragma GCC unroll 4
            for (int u = 0; u < 4; ++u)
            {
                const __m512 w0 = _mm512_load_ps(bp + u * kBlockedNr + 0);
                const __m512 w1 = _mm512_load_ps(bp + u * kBlockedNr + 16);
                const __m512 w2 = _mm512_load_ps(bp + u * kBlockedNr + 32);
                const float *au = ap + u * kBlockedMr;
#pragma GCC unroll 8
                for (int r = 0; r < R; ++r)
                {
                    const __m512 ar = _mm512_set1_ps(au[r]);
                    acc0[r] = _mm512_fmadd_ps(ar, w0, acc0[r]);
                    acc1[r] = _mm512_fmadd_ps(ar, w1, acc1[r]);
                    acc2[r] = _mm512_fmadd_ps(ar, w2, acc2[r]);
                }
            }
            ap += 4 * kBlockedMr;
            bp += 4 * kBlockedNr;
        }
        for (; kk < kc; ++kk)
        {
            const __m512 w0 = _mm512_load_ps(bp + 0);
            const __m512 w1 = _mm512_load_ps(bp + 16);
            const __m512 w2 = _mm512_load_ps(bp + 32);
#pragma GCC unroll 8
            for (int r = 0; r < R; ++r)
            {
                const __m512 ar = _mm512_set1_ps(ap[r]);
                acc0[r] = _mm512_fmadd_ps(ar, w0, acc0[r]);
                acc1[r] = _mm512_fmadd_ps(ar, w1, acc1[r]);
                acc2[r] = _mm512_fmadd_ps(ar, w2, acc2[r]);
            }
            ap += kBlockedMr;
            bp += kBlockedNr;
        }

#pragma GCC unroll 8
        for (int r = 0; r < R; ++r)
        {
            float *cr = c_tile + static_cast<std::size_t>(r) * kBlockedNr;
            _mm512_store_ps(cr + 0, acc0[r]);
            _mm512_store_ps(cr + 16, acc1[r]);
            _mm512_store_ps(cr + 32, acc2[r]);
        }
    }

    inline void dispatchMicrokernelRx48AVX512(
        int live_r,
        const float *a_pack,
        const float (*b_pack)[kBlockedNr],
        int kc,
        float *c_tile,
        bool first_k) noexcept
    {
        switch (live_r)
        {
        case 8: microkernelRx48AVX512<8>(a_pack, b_pack, kc, c_tile, first_k); break;
        case 7: microkernelRx48AVX512<7>(a_pack, b_pack, kc, c_tile, first_k); break;
        case 6: microkernelRx48AVX512<6>(a_pack, b_pack, kc, c_tile, first_k); break;
        case 5: microkernelRx48AVX512<5>(a_pack, b_pack, kc, c_tile, first_k); break;
        case 4: microkernelRx48AVX512<4>(a_pack, b_pack, kc, c_tile, first_k); break;
        case 3: microkernelRx48AVX512<3>(a_pack, b_pack, kc, c_tile, first_k); break;
        case 2: microkernelRx48AVX512<2>(a_pack, b_pack, kc, c_tile, first_k); break;
        case 1: microkernelRx48AVX512<1>(a_pack, b_pack, kc, c_tile, first_k); break;
        default: break;
        }
    }

    /** @brief Scatter one completed contiguous `live_r x n_live` C tile to `c_dst` once after K finishes. */
    inline void scatterCTileRx48AVX512(
        const float *c_tile,
        int live_r,
        float *c_dst,
        std::size_t ldc,
        int n_live) noexcept
    {
        if (n_live == kBlockedNr)
        {
            for (int r = 0; r < live_r; ++r)
            {
                const float *src = c_tile + static_cast<std::size_t>(r) * kBlockedNr;
                float *dst = c_dst + static_cast<std::size_t>(r) * ldc;
                _mm512_storeu_ps(dst + 0, _mm512_load_ps(src + 0));
                _mm512_storeu_ps(dst + 16, _mm512_load_ps(src + 16));
                _mm512_storeu_ps(dst + 32, _mm512_load_ps(src + 32));
            }
            return;
        }
        const __mmask16 m0 = (n_live >= 16) ? static_cast<__mmask16>(0xffffu)
                                            : static_cast<__mmask16>((1u << n_live) - 1u);
        const __mmask16 m1 = (n_live >= 32) ? static_cast<__mmask16>(0xffffu)
                           : (n_live > 16)  ? static_cast<__mmask16>((1u << (n_live - 16)) - 1u)
                                            : static_cast<__mmask16>(0u);
        const __mmask16 m2 = (n_live >= 48) ? static_cast<__mmask16>(0xffffu)
                           : (n_live > 32)  ? static_cast<__mmask16>((1u << (n_live - 32)) - 1u)
                                            : static_cast<__mmask16>(0u);
        for (int r = 0; r < live_r; ++r)
        {
            const float *src = c_tile + static_cast<std::size_t>(r) * kBlockedNr;
            float *dst = c_dst + static_cast<std::size_t>(r) * ldc;
            _mm512_mask_storeu_ps(dst + 0, m0, _mm512_load_ps(src + 0));
            if (m1)
                _mm512_mask_storeu_ps(dst + 16, m1, _mm512_load_ps(src + 16));
            if (m2)
                _mm512_mask_storeu_ps(dst + 32, m2, _mm512_load_ps(src + 32));
        }
    }

    struct BlockedFP16BF16ProjectionDesc
    {
        const std::uint16_t *weight = nullptr;
        float *output = nullptr;
        int n = 0;
        int n_tiles = 0;
        int prefix_n_tiles = 0;
    };

    /**
     * @brief Single-OMP blocked 8x48 AVX-512 prefill for 1..16 FP32 x BF16/FP16 projections sharing `A`.
     *
     * Guarantees 0-ULP bit-identical results between single-projection and fused-bundle calls
     * and across arbitrary worker counts because every `(row, col)` uses the exact same `Kc=128`
     * ascending-K FMA reduction order.
     */
    template <TensorType WeightType>
    inline bool run_fp32x16_blocked_bundle_prefill_avx512(
        const float *A,
        const BlockedFP16BF16ProjectionDesc *descs,
        int num_projs,
        int M,
        int K) noexcept
    {
        static_assert(WeightType == TensorType::BF16 || WeightType == TensorType::FP16);
        if (!A || !descs || num_projs <= 0 || M < 16 || K <= 0)
            return false;

        int total_n_tiles = 0;
        std::array<BlockedFP16BF16ProjectionDesc, 16> metas{};
        if (num_projs > static_cast<int>(metas.size()))
            return false;
        for (int p = 0; p < num_projs; ++p)
        {
            if (!descs[p].weight || !descs[p].output || descs[p].n <= 0)
                return false;
            const int nt = (descs[p].n + kBlockedNr - 1) / kBlockedNr;
            metas[static_cast<std::size_t>(p)] = {
                descs[p].weight, descs[p].output, descs[p].n, nt, total_n_tiles};
            total_n_tiles += nt;
        }
        if (total_n_tiles <= 0)
            return false;

        constexpr int kMaxMChunk = 512;
        const int workers = std::max(1, omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads());
        const bool use_shared_a = !omp_in_parallel();
        thread_local std::vector<float> shared_a_buf;
        thread_local std::vector<float> shared_b_buf;
        const BlockedFP16BF16ProjectionDesc *const metas_ptr = metas.data();

        for (int m0 = 0; m0 < M; m0 += kMaxMChunk)
        {
            const int chunk_m = std::min(kMaxMChunk, M - m0);
            const int m_tiles = (chunk_m + kBlockedMr - 1) / kBlockedMr;
            const std::size_t a_mt_stride = static_cast<std::size_t>(K) * kBlockedMr;
            float *a_pack_base = nullptr;
            if (use_shared_a)
            {
                const std::size_t need = static_cast<std::size_t>(m_tiles) * a_mt_stride + 16u;
                if (shared_a_buf.size() < need)
                    shared_a_buf.resize(need);
                a_pack_base = reinterpret_cast<float *>(
                    (reinterpret_cast<std::uintptr_t>(shared_a_buf.data()) + 63u) & ~std::uintptr_t(63u));
            }

            const int target_tasks = workers * 2;
            const int m_bands = (!use_shared_a || total_n_tiles >= target_tasks)
                ? 1
                : std::clamp((target_tasks + total_n_tiles - 1) / total_n_tiles, 1, std::max(1, m_tiles / 4));
            const bool use_shared_b = use_shared_a && (m_bands > 1);
            const std::size_t b_panel_floats = static_cast<std::size_t>(kBlockedKc) * kBlockedNr;
            float *shared_b_base = nullptr;
            if (use_shared_b)
            {
                const std::size_t need_b = static_cast<std::size_t>(total_n_tiles) * b_panel_floats + 16u;
                if (shared_b_buf.size() < need_b)
                    shared_b_buf.resize(need_b);
                shared_b_base = reinterpret_cast<float *>(
                    (reinterpret_cast<std::uintptr_t>(shared_b_buf.data()) + 63u) & ~std::uintptr_t(63u));
            }

            const int total_tasks = total_n_tiles * m_bands;
            const int base_mt = m_tiles / m_bands;
            const int rem_mt = m_tiles % m_bands;

            auto team_work = [=]()
            {
                if (use_shared_a)
                {
#pragma omp for schedule(static)
                    for (int mt = 0; mt < m_tiles; ++mt)
                    {
                        const int r0 = m0 + mt * kBlockedMr;
                        const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                        packATile8AVX512(A, r0, lr, 0, K, K, a_pack_base + static_cast<std::size_t>(mt) * a_mt_stride);
                    }
                    // Implicit barrier publishes packed A tiles across all workers.
                }

                thread_local std::vector<float> c_buf_storage;
                constexpr std::size_t kCTileFloats = static_cast<std::size_t>(kBlockedMr) * kBlockedNr;

                if (!use_shared_b)
                {
                    // Wide-N regime (m_bands == 1): 1.0x private L1d B-panel unpack, 0 per-k0 barriers.
                    const std::size_t need_c = static_cast<std::size_t>(m_tiles) * kCTileFloats + 16u;
                    if (c_buf_storage.size() < need_c)
                        c_buf_storage.resize(need_c);
                    float *const c_buf = reinterpret_cast<float *>(
                        (reinterpret_cast<std::uintptr_t>(c_buf_storage.data()) + 63u) & ~std::uintptr_t(63u));

                    alignas(64) float b_pack[kBlockedKc][kBlockedNr];
                    alignas(64) float a_local[kBlockedKc * kBlockedMr];

#pragma omp for schedule(dynamic, 1)
                    for (int nt_global = 0; nt_global < total_n_tiles; ++nt_global)
                    {
                        int p = 0;
                        while (p + 1 < num_projs && nt_global >= metas_ptr[p + 1].prefix_n_tiles)
                            ++p;
                        const auto &meta = metas_ptr[p];
                        const int col0 = (nt_global - meta.prefix_n_tiles) * kBlockedNr;
                        const int n_live = std::min(kBlockedNr, meta.n - col0);
                        const std::size_t ldc = static_cast<std::size_t>(meta.n);

                        for (int k0 = 0; k0 < K; k0 += kBlockedKc)
                        {
                            const int kc = std::min(kBlockedKc, K - k0);
                            const bool first_k = (k0 == 0);
                            packBPanel48AVX512<WeightType>(meta.weight, col0, n_live, k0, kc, K, b_pack);

                            for (int mt = 0; mt < m_tiles; ++mt)
                            {
                                const int r0 = m0 + mt * kBlockedMr;
                                const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                                const float *a_ptr = nullptr;
                                if (use_shared_a)
                                {
                                    a_ptr = a_pack_base + static_cast<std::size_t>(mt) * a_mt_stride +
                                            static_cast<std::size_t>(k0) * kBlockedMr;
                                }
                                else
                                {
                                    packATile8AVX512(A, r0, lr, k0, kc, K, a_local);
                                    a_ptr = a_local;
                                }
                                float *c_tile = c_buf + static_cast<std::size_t>(mt) * kCTileFloats;
                                dispatchMicrokernelRx48AVX512(lr, a_ptr, b_pack, kc, c_tile, first_k);
                            }
                        }

                        for (int mt = 0; mt < m_tiles; ++mt)
                        {
                            const int r0 = m0 + mt * kBlockedMr;
                            const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                            const float *c_tile = c_buf + static_cast<std::size_t>(mt) * kCTileFloats;
                            float *c_dst = meta.output + static_cast<std::size_t>(r0) * ldc + col0;
                            scatterCTileRx48AVX512(c_tile, lr, c_dst, ldc, n_live);
                        }
                    }
                }
                else
                {
                    // Narrow-N regime (m_bands > 1): pack each k0 strip of B ONCE cooperatively,
                    // then each worker executes its fixed static task slice into private L2 c_buf.
                    const int tid = omp_get_thread_num();
                    const int nt_team = std::max(1, omp_get_num_threads());
                    const int t_base = total_tasks / nt_team;
                    const int t_rem = total_tasks % nt_team;
                    const int task_begin = tid * t_base + std::min(tid, t_rem);
                    const int task_count = t_base + (tid < t_rem ? 1 : 0);
                    const int max_mt_per_task = base_mt + (rem_mt > 0 ? 1 : 0);
                    const std::size_t c_task_stride = static_cast<std::size_t>(max_mt_per_task) * kCTileFloats;
                    const std::size_t need_c = static_cast<std::size_t>(std::max(1, task_count)) * c_task_stride + 16u;
                    if (c_buf_storage.size() < need_c)
                        c_buf_storage.resize(need_c);
                    float *const c_buf = reinterpret_cast<float *>(
                        (reinterpret_cast<std::uintptr_t>(c_buf_storage.data()) + 63u) & ~std::uintptr_t(63u));

                    for (int k0 = 0; k0 < K; k0 += kBlockedKc)
                    {
                        const int kc = std::min(kBlockedKc, K - k0);
                        const bool first_k = (k0 == 0);
                        const bool last_k = (k0 + kBlockedKc >= K);

#pragma omp for schedule(static)
                        for (int nt_global = 0; nt_global < total_n_tiles; ++nt_global)
                        {
                            int p = 0;
                            while (p + 1 < num_projs && nt_global >= metas_ptr[p + 1].prefix_n_tiles)
                                ++p;
                            const auto &meta = metas_ptr[p];
                            const int col0 = (nt_global - meta.prefix_n_tiles) * kBlockedNr;
                            const int n_live = std::min(kBlockedNr, meta.n - col0);
                            auto *bp = reinterpret_cast<float (*)[kBlockedNr]>(
                                shared_b_base + static_cast<std::size_t>(nt_global) * b_panel_floats);
                            packBPanel48AVX512<WeightType>(meta.weight, col0, n_live, k0, kc, K, bp);
                        }
                        // Implicit barrier publishes this k0 strip of packed B across all m_bands.

                        for (int lt = 0; lt < task_count; ++lt)
                        {
                            const int task = task_begin + lt;
                            const int nt_global = task / m_bands;
                            const int mb = task % m_bands;
                            const int mt_begin = mb * base_mt + std::min(mb, rem_mt);
                            const int mt_count = base_mt + (mb < rem_mt ? 1 : 0);
                            if (mt_count <= 0)
                                continue;

                            const auto *bp = reinterpret_cast<const float (*)[kBlockedNr]>(
                                shared_b_base + static_cast<std::size_t>(nt_global) * b_panel_floats);
                            float *const c_task_base = c_buf + static_cast<std::size_t>(lt) * c_task_stride;

                            for (int mi = 0; mi < mt_count; ++mi)
                            {
                                const int mt = mt_begin + mi;
                                const int r0 = m0 + mt * kBlockedMr;
                                const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                                const float *a_ptr = a_pack_base + static_cast<std::size_t>(mt) * a_mt_stride +
                                                     static_cast<std::size_t>(k0) * kBlockedMr;
                                float *c_tile = c_task_base + static_cast<std::size_t>(mi) * kCTileFloats;
                                dispatchMicrokernelRx48AVX512(lr, a_ptr, bp, kc, c_tile, first_k);
                            }

                            if (last_k)
                            {
                                int p = 0;
                                while (p + 1 < num_projs && nt_global >= metas_ptr[p + 1].prefix_n_tiles)
                                    ++p;
                                const auto &meta = metas_ptr[p];
                                const int col0 = (nt_global - meta.prefix_n_tiles) * kBlockedNr;
                                const int n_live = std::min(kBlockedNr, meta.n - col0);
                                const std::size_t ldc = static_cast<std::size_t>(meta.n);
                                for (int mi = 0; mi < mt_count; ++mi)
                                {
                                    const int mt = mt_begin + mi;
                                    const int r0 = m0 + mt * kBlockedMr;
                                    const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                                    const float *c_tile = c_task_base + static_cast<std::size_t>(mi) * kCTileFloats;
                                    float *c_dst = meta.output + static_cast<std::size_t>(r0) * ldc + col0;
                                    scatterCTileRx48AVX512(c_tile, lr, c_dst, ldc, n_live);
                                }
                            }
                        }
                        if (!last_k)
                        {
#pragma omp barrier
                        }
                    }
                }
            };
            OMP_WORKSHARE_REGION(team_work);
        }
        return true;
    }

    /**
     * @brief Single-OMP fused SwiGLU + vectorized packed-A + blocked 8x48 AVX-512 BF16/FP16 down projection.
     *
     * Computes `silu(gate) * up` directly into packed `[mt][K][8]` activation tiles inside the same
     * OpenMP team as the down GEMM, eliminating both the full `[M, K]` SwiGLU DRAM round-trip and an
     * extra OpenMP barrier across all 40 shared-expert layers.
     */
    template <TensorType WeightType>
    inline bool run_fp32x16_blocked_swiglu_down_prefill_avx512(
        const float *gate,
        const float *up,
        const std::uint16_t *weight,
        float *output,
        int M,
        int N,
        int K) noexcept
    {
        static_assert(WeightType == TensorType::BF16 || WeightType == TensorType::FP16);
        if (!gate || !up || !weight || !output || M < 16 || N < 32 || K <= 0 || omp_in_parallel())
            return false;

        constexpr int kMaxMChunk = 512;
        const int workers = std::max(1, omp_get_max_threads());
        const int total_n_tiles = (N + kBlockedNr - 1) / kBlockedNr;
        thread_local std::vector<float> shared_a_buf;
        thread_local std::vector<float> shared_b_buf;

        for (int m0 = 0; m0 < M; m0 += kMaxMChunk)
        {
            const int chunk_m = std::min(kMaxMChunk, M - m0);
            const int m_tiles = (chunk_m + kBlockedMr - 1) / kBlockedMr;
            const std::size_t a_mt_stride = static_cast<std::size_t>(K) * kBlockedMr;
            const std::size_t need = static_cast<std::size_t>(m_tiles) * a_mt_stride + 16u;
            if (shared_a_buf.size() < need)
                shared_a_buf.resize(need);
            float *const a_pack_base = reinterpret_cast<float *>(
                (reinterpret_cast<std::uintptr_t>(shared_a_buf.data()) + 63u) & ~std::uintptr_t(63u));

            const int target_tasks = workers * 2;
            const int m_bands = (total_n_tiles >= target_tasks)
                ? 1
                : std::clamp((target_tasks + total_n_tiles - 1) / total_n_tiles, 1, std::max(1, m_tiles / 4));
            const bool use_shared_b = (m_bands > 1);
            const std::size_t b_panel_floats = static_cast<std::size_t>(kBlockedKc) * kBlockedNr;
            float *shared_b_base = nullptr;
            if (use_shared_b)
            {
                const std::size_t need_b = static_cast<std::size_t>(total_n_tiles) * b_panel_floats + 16u;
                if (shared_b_buf.size() < need_b)
                    shared_b_buf.resize(need_b);
                shared_b_base = reinterpret_cast<float *>(
                    (reinterpret_cast<std::uintptr_t>(shared_b_buf.data()) + 63u) & ~std::uintptr_t(63u));
            }

            const int total_tasks = total_n_tiles * m_bands;
            const int base_mt = m_tiles / m_bands;
            const int rem_mt = m_tiles % m_bands;
            const std::size_t ldc = static_cast<std::size_t>(N);
            const std::size_t k_stride = static_cast<std::size_t>(K);

            auto team_work = [=]()
            {
                alignas(64) float sw_row[kBlockedMr][64];
#pragma omp for schedule(static)
                for (int mt = 0; mt < m_tiles; ++mt)
                {
                    const int r0 = m0 + mt * kBlockedMr;
                    const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                    float *const dst_mt = a_pack_base + static_cast<std::size_t>(mt) * a_mt_stride;
                    for (int k0 = 0; k0 < K; k0 += 64)
                    {
                        const int cols = std::min(64, K - k0);
                        for (int r = 0; r < lr; ++r)
                        {
                            const std::size_t off = static_cast<std::size_t>(r0 + r) * k_stride + static_cast<std::size_t>(k0);
                            primitives::compute_swiglu_serial(gate + off, up + off, sw_row[r], cols);
                        }
                        for (int r = lr; r < kBlockedMr; ++r)
                            std::memcpy(sw_row[r], sw_row[lr - 1], static_cast<std::size_t>(cols) * sizeof(float));
                        const int full_cols = cols & ~15;
                        for (int kk = 0; kk < full_cols; kk += 16)
                        {
                            __m512 rows8[8];
#pragma GCC unroll 8
                            for (int r = 0; r < 8; ++r)
                                rows8[r] = _mm512_load_ps(sw_row[r] + kk);
                            transpose8x16StoreAVX512(rows8, dst_mt + static_cast<std::size_t>(k0 + kk) * kBlockedMr, kBlockedMr);
                        }
                        for (int kk = full_cols; kk < cols; ++kk)
                        {
                            float *d = dst_mt + static_cast<std::size_t>(k0 + kk) * kBlockedMr;
#pragma GCC unroll 8
                            for (int r = 0; r < kBlockedMr; ++r)
                                d[r] = sw_row[r][kk];
                        }
                    }
                }
                // Implicit barrier publishes fused SwiGLU packed A across all workers.

                thread_local std::vector<float> c_buf_storage;
                constexpr std::size_t kCTileFloats = static_cast<std::size_t>(kBlockedMr) * kBlockedNr;

                if (!use_shared_b)
                {
                    const std::size_t need_c = static_cast<std::size_t>(m_tiles) * kCTileFloats + 16u;
                    if (c_buf_storage.size() < need_c)
                        c_buf_storage.resize(need_c);
                    float *const c_buf = reinterpret_cast<float *>(
                        (reinterpret_cast<std::uintptr_t>(c_buf_storage.data()) + 63u) & ~std::uintptr_t(63u));
                    alignas(64) float b_pack[kBlockedKc][kBlockedNr];

#pragma omp for schedule(dynamic, 1)
                    for (int nt = 0; nt < total_n_tiles; ++nt)
                    {
                        const int col0 = nt * kBlockedNr;
                        const int n_live = std::min(kBlockedNr, N - col0);
                        for (int k0 = 0; k0 < K; k0 += kBlockedKc)
                        {
                            const int kc = std::min(kBlockedKc, K - k0);
                            const bool first_k = (k0 == 0);
                            packBPanel48AVX512<WeightType>(weight, col0, n_live, k0, kc, K, b_pack);

                            for (int mt = 0; mt < m_tiles; ++mt)
                            {
                                const int r0 = m0 + mt * kBlockedMr;
                                const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                                const float *a_ptr = a_pack_base + static_cast<std::size_t>(mt) * a_mt_stride +
                                                     static_cast<std::size_t>(k0) * kBlockedMr;
                                float *c_tile = c_buf + static_cast<std::size_t>(mt) * kCTileFloats;
                                dispatchMicrokernelRx48AVX512(lr, a_ptr, b_pack, kc, c_tile, first_k);
                            }
                        }
                        for (int mt = 0; mt < m_tiles; ++mt)
                        {
                            const int r0 = m0 + mt * kBlockedMr;
                            const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                            const float *c_tile = c_buf + static_cast<std::size_t>(mt) * kCTileFloats;
                            float *c_dst = output + static_cast<std::size_t>(r0) * ldc + col0;
                            scatterCTileRx48AVX512(c_tile, lr, c_dst, ldc, n_live);
                        }
                    }
                }
                else
                {
                    const int tid = omp_get_thread_num();
                    const int nt_team = std::max(1, omp_get_num_threads());
                    const int t_base = total_tasks / nt_team;
                    const int t_rem = total_tasks % nt_team;
                    const int task_begin = tid * t_base + std::min(tid, t_rem);
                    const int task_count = t_base + (tid < t_rem ? 1 : 0);
                    const int max_mt_per_task = base_mt + (rem_mt > 0 ? 1 : 0);
                    const std::size_t c_task_stride = static_cast<std::size_t>(max_mt_per_task) * kCTileFloats;
                    const std::size_t need_c = static_cast<std::size_t>(std::max(1, task_count)) * c_task_stride + 16u;
                    if (c_buf_storage.size() < need_c)
                        c_buf_storage.resize(need_c);
                    float *const c_buf = reinterpret_cast<float *>(
                        (reinterpret_cast<std::uintptr_t>(c_buf_storage.data()) + 63u) & ~std::uintptr_t(63u));

                    for (int k0 = 0; k0 < K; k0 += kBlockedKc)
                    {
                        const int kc = std::min(kBlockedKc, K - k0);
                        const bool first_k = (k0 == 0);
                        const bool last_k = (k0 + kBlockedKc >= K);

#pragma omp for schedule(static)
                        for (int nt = 0; nt < total_n_tiles; ++nt)
                        {
                            const int col0 = nt * kBlockedNr;
                            const int n_live = std::min(kBlockedNr, N - col0);
                            auto *bp = reinterpret_cast<float (*)[kBlockedNr]>(
                                shared_b_base + static_cast<std::size_t>(nt) * b_panel_floats);
                            packBPanel48AVX512<WeightType>(weight, col0, n_live, k0, kc, K, bp);
                        }

                        for (int lt = 0; lt < task_count; ++lt)
                        {
                            const int task = task_begin + lt;
                            const int nt = task / m_bands;
                            const int mb = task % m_bands;
                            const int mt_begin = mb * base_mt + std::min(mb, rem_mt);
                            const int mt_count = base_mt + (mb < rem_mt ? 1 : 0);
                            if (mt_count <= 0)
                                continue;

                            const auto *bp = reinterpret_cast<const float (*)[kBlockedNr]>(
                                shared_b_base + static_cast<std::size_t>(nt) * b_panel_floats);
                            float *const c_task_base = c_buf + static_cast<std::size_t>(lt) * c_task_stride;

                            for (int mi = 0; mi < mt_count; ++mi)
                            {
                                const int mt = mt_begin + mi;
                                const int r0 = m0 + mt * kBlockedMr;
                                const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                                const float *a_ptr = a_pack_base + static_cast<std::size_t>(mt) * a_mt_stride +
                                                     static_cast<std::size_t>(k0) * kBlockedMr;
                                float *c_tile = c_task_base + static_cast<std::size_t>(mi) * kCTileFloats;
                                dispatchMicrokernelRx48AVX512(lr, a_ptr, bp, kc, c_tile, first_k);
                            }

                            if (last_k)
                            {
                                const int col0 = nt * kBlockedNr;
                                const int n_live = std::min(kBlockedNr, N - col0);
                                for (int mi = 0; mi < mt_count; ++mi)
                                {
                                    const int mt = mt_begin + mi;
                                    const int r0 = m0 + mt * kBlockedMr;
                                    const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                                    const float *c_tile = c_task_base + static_cast<std::size_t>(mi) * kCTileFloats;
                                    float *c_dst = output + static_cast<std::size_t>(r0) * ldc + col0;
                                    scatterCTileRx48AVX512(c_tile, lr, c_dst, ldc, n_live);
                                }
                            }
                        }
                        if (!last_k)
                        {
#pragma omp barrier
                        }
                    }
                }
            };
            OMP_WORKSHARE_REGION(team_work);
        }
        return true;
    }

    // =========================================================================
    // Exact 0-ULP GPUAlignedExpert Floating-Point Routed MoE Engine (BF16/FP16)
    // =========================================================================

    /**
     * @brief Exact 0-ULP GPUAlignedExpert SwiGLU row helper (clamped or unclamped).
     */
    inline void applyExactGPUAlignedSwiGLURow(
        const float *gate,
        const float *up,
        float *dst,
        int intermediate,
        float clamp_limit) noexcept
    {
        if (clamp_limit > 0.0f)
        {
            for (int c = 0; c < intermediate; ++c)
                dst[c] = device_swiglu_contract::swigluValue(gate[c], up[c], clamp_limit);
        }
        else
        {
            primitives::compute_swiglu_gpu_aligned_expert_serial(gate, up, dst, intermediate);
        }
    }

    /**
     * @brief Single-pass 1x4 sequential 16-ZMM dot for thread-private L1d activations (`0` spills, `0` stack).
     *
     * Used ONLY when `activations` lives in a thread-private L1d buffer (`local_a`) where 4x
     * L1d reads of `a` cost ~0 cycles while sequential single-row DRAM weight streaming hits
     * peak hardware prefetcher bandwidth (`115–167 GB/s/socket`).
     */
    template <TensorType WeightType>
    __attribute__((noinline)) void dot1x4Exact256PrivateAAVX512(
        const float *activations,
        const std::uint16_t *weights,
        std::size_t first_weight_row,
        int k,
        float reduced[4],
        bool prefetch_next_quad = false) noexcept
    {
        constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
        if (k == kLanes)
        {
            dot1x4Exact256K256HoldAAVX512<WeightType, false, false>(activations, weights, first_weight_row, reduced);
            return;
        }
        const std::size_t stride_k = static_cast<std::size_t>(k);
        const auto *wb = reinterpret_cast<const char *>(weights);
        for (int c = 0; c < 4; ++c)
        {
            const std::size_t wr = first_weight_row + static_cast<std::size_t>(c) * stride_k;
            const bool has_pf = (c + 1 < 4) || prefetch_next_quad;
            const std::size_t pf_row = wr + stride_k;
            __m512 a0  = _mm512_setzero_ps(), a1  = _mm512_setzero_ps(), a2  = _mm512_setzero_ps(), a3  = _mm512_setzero_ps();
            __m512 a4  = _mm512_setzero_ps(), a5  = _mm512_setzero_ps(), a6  = _mm512_setzero_ps(), a7  = _mm512_setzero_ps();
            __m512 a8  = _mm512_setzero_ps(), a9  = _mm512_setzero_ps(), a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
            __m512 a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps(), a14 = _mm512_setzero_ps(), a15 = _mm512_setzero_ps();
            for (int base = 0; base < k; base += kLanes)
            {
                const std::size_t wo = wr + static_cast<std::size_t>(base);
                if (base + 2 * kLanes <= k)
                {
                    const std::size_t pf = wo + static_cast<std::size_t>(2 * kLanes);
                    _mm_prefetch(wb + (pf +   0u) * 2u, _MM_HINT_T0);
                    _mm_prefetch(wb + (pf + 128u) * 2u, _MM_HINT_T0);
                }
                else if (has_pf && base + kLanes == k)
                {
                    _mm_prefetch(wb + (pf_row +   0u) * 2u, _MM_HINT_T0);
                    _mm_prefetch(wb + (pf_row + 128u) * 2u, _MM_HINT_T0);
                }
                a0  = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base +   0), loadWeight16Full<WeightType>(weights, wo +   0u), a0);
                a1  = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base +  16), loadWeight16Full<WeightType>(weights, wo +  16u), a1);
                a2  = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base +  32), loadWeight16Full<WeightType>(weights, wo +  32u), a2);
                a3  = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base +  48), loadWeight16Full<WeightType>(weights, wo +  48u), a3);
                a4  = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base +  64), loadWeight16Full<WeightType>(weights, wo +  64u), a4);
                a5  = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base +  80), loadWeight16Full<WeightType>(weights, wo +  80u), a5);
                a6  = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base +  96), loadWeight16Full<WeightType>(weights, wo +  96u), a6);
                a7  = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base + 112), loadWeight16Full<WeightType>(weights, wo + 112u), a7);
                a8  = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base + 128), loadWeight16Full<WeightType>(weights, wo + 128u), a8);
                a9  = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base + 144), loadWeight16Full<WeightType>(weights, wo + 144u), a9);
                a10 = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base + 160), loadWeight16Full<WeightType>(weights, wo + 160u), a10);
                a11 = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base + 176), loadWeight16Full<WeightType>(weights, wo + 176u), a11);
                a12 = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base + 192), loadWeight16Full<WeightType>(weights, wo + 192u), a12);
                a13 = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base + 208), loadWeight16Full<WeightType>(weights, wo + 208u), a13);
                a14 = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base + 224), loadWeight16Full<WeightType>(weights, wo + 224u), a14);
                a15 = _mm512_fmadd_ps(_mm512_loadu_ps(activations + base + 240), loadWeight16Full<WeightType>(weights, wo + 240u), a15);
            }
            reduced[c] = reduce256ExactBinaryTree(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15);
        }
    }

    /**
     * @brief Exact 0-ULP K=256 contiguous column-slice Hold-A kernel (`0` spills, `1.0x` DRAM W).
     *
     * Loads `activations[0..255]` ONCE into 16 ZMM registers across an entire contiguous range
     * `[col_begin, col_end)` (`4`-column multiples) of weight rows, streaming `weights` linearly
     * with software prefetching and 4-way vectorized exact binary-tree reductions.
     */
    template <TensorType WeightType>
    __attribute__((noinline)) void runDownK256HoldASliceAVX512(
        const float *activations,
        const std::uint16_t *weights,
        int col_begin,
        int col_end,
        int n_cols,
        float *dst) noexcept
    {
        const __m512 z = _mm512_setzero_ps();
        const __m512 a0  = _mm512_loadu_ps(activations +   0);
        const __m512 a1  = _mm512_loadu_ps(activations +  16);
        const __m512 a2  = _mm512_loadu_ps(activations +  32);
        const __m512 a3  = _mm512_loadu_ps(activations +  48);
        const __m512 a4  = _mm512_loadu_ps(activations +  64);
        const __m512 a5  = _mm512_loadu_ps(activations +  80);
        const __m512 a6  = _mm512_loadu_ps(activations +  96);
        const __m512 a7  = _mm512_loadu_ps(activations + 112);
        const __m512 a8  = _mm512_loadu_ps(activations + 128);
        const __m512 a9  = _mm512_loadu_ps(activations + 144);
        const __m512 a10 = _mm512_loadu_ps(activations + 160);
        const __m512 a11 = _mm512_loadu_ps(activations + 176);
        const __m512 a12 = _mm512_loadu_ps(activations + 192);
        const __m512 a13 = _mm512_loadu_ps(activations + 208);
        const __m512 a14 = _mm512_loadu_ps(activations + 224);
        const auto *wb = reinterpret_cast<const char *>(weights);

        auto eval_col = [&](std::size_t r) noexcept -> __m512
        {
            const __m512 t0 = _mm512_add_ps(
                _mm512_add_ps(_mm512_fmadd_ps(a0,  loadWeight16Full<WeightType>(weights, r +   0u), z),
                              _mm512_fmadd_ps(a8,  loadWeight16Full<WeightType>(weights, r + 128u), z)),
                _mm512_add_ps(_mm512_fmadd_ps(a4,  loadWeight16Full<WeightType>(weights, r +  64u), z),
                              _mm512_fmadd_ps(a12, loadWeight16Full<WeightType>(weights, r + 192u), z)));
            const __m512 t2 = _mm512_add_ps(
                _mm512_add_ps(_mm512_fmadd_ps(a2,  loadWeight16Full<WeightType>(weights, r +  32u), z),
                              _mm512_fmadd_ps(a10, loadWeight16Full<WeightType>(weights, r + 160u), z)),
                _mm512_add_ps(_mm512_fmadd_ps(a6,  loadWeight16Full<WeightType>(weights, r +  96u), z),
                              _mm512_fmadd_ps(a14, loadWeight16Full<WeightType>(weights, r + 224u), z)));
            const __m512 u0 = _mm512_add_ps(t0, t2);
            const __m512 t1 = _mm512_add_ps(
                _mm512_add_ps(_mm512_fmadd_ps(a1,  loadWeight16Full<WeightType>(weights, r +  16u), z),
                              _mm512_fmadd_ps(a9,  loadWeight16Full<WeightType>(weights, r + 144u), z)),
                _mm512_add_ps(_mm512_fmadd_ps(a5,  loadWeight16Full<WeightType>(weights, r +  80u), z),
                              _mm512_fmadd_ps(a13, loadWeight16Full<WeightType>(weights, r + 208u), z)));
            const __m512 t3 = _mm512_add_ps(
                _mm512_add_ps(_mm512_fmadd_ps(a3,  loadWeight16Full<WeightType>(weights, r +  48u), z),
                              _mm512_fmadd_ps(a11, loadWeight16Full<WeightType>(weights, r + 176u), z)),
                _mm512_add_ps(_mm512_fmadd_ps(a7,  loadWeight16Full<WeightType>(weights, r + 112u), z),
                              _mm512_fmadd_ps(_mm512_loadu_ps(activations + 240), loadWeight16Full<WeightType>(weights, r + 240u), z)));
            return _mm512_add_ps(u0, _mm512_add_ps(t1, t3));
        };

#pragma GCC unroll 1
        for (int col = col_begin; col < col_end; ++col)
        {
            if (col + 8 < n_cols)
            {
                const std::size_t pf = static_cast<std::size_t>(col + 8) * 256u;
                _mm_prefetch(wb + (pf +   0u) * 2u, _MM_HINT_T0);
                _mm_prefetch(wb + (pf + 128u) * 2u, _MM_HINT_T0);
            }
            const std::size_t wr = static_cast<std::size_t>(col) * 256u;
            dst[col] = reduce16ExactBinaryTree(eval_col(wr));
        }
    }

    /**
     * @brief Exact 0-ULP `Rows x 4` K=256 Hold-W kernel (`Rows in {2, 3, 4}`, `1.0x` DRAM W, `0` spills).
     */
    template <TensorType WeightType, int Rows>
    __attribute__((noinline)) void dotRx4Exact256K256HoldWPtrsAVX512(
        const float *const *act_rows,
        const std::uint16_t *weights,
        std::size_t first_weight_row,
        float reduced[Rows][4]) noexcept
    {
        static_assert(Rows >= 2 && Rows <= 4);
        const __m512 z = _mm512_setzero_ps();
#pragma GCC unroll 1
        for (int c = 0; c < 4; ++c)
        {
            const std::size_t wr = first_weight_row + static_cast<std::size_t>(c) * 256u;
            const __m512 w0  = loadWeight16Full<WeightType>(weights, wr +   0u);
            const __m512 w1  = loadWeight16Full<WeightType>(weights, wr +  16u);
            const __m512 w2  = loadWeight16Full<WeightType>(weights, wr +  32u);
            const __m512 w3  = loadWeight16Full<WeightType>(weights, wr +  48u);
            const __m512 w4  = loadWeight16Full<WeightType>(weights, wr +  64u);
            const __m512 w5  = loadWeight16Full<WeightType>(weights, wr +  80u);
            const __m512 w6  = loadWeight16Full<WeightType>(weights, wr +  96u);
            const __m512 w7  = loadWeight16Full<WeightType>(weights, wr + 112u);
            const __m512 w8  = loadWeight16Full<WeightType>(weights, wr + 128u);
            const __m512 w9  = loadWeight16Full<WeightType>(weights, wr + 144u);
            const __m512 w10 = loadWeight16Full<WeightType>(weights, wr + 160u);
            const __m512 w11 = loadWeight16Full<WeightType>(weights, wr + 176u);
            const __m512 w12 = loadWeight16Full<WeightType>(weights, wr + 192u);
            const __m512 w13 = loadWeight16Full<WeightType>(weights, wr + 208u);
            const __m512 w14 = loadWeight16Full<WeightType>(weights, wr + 224u);
#pragma GCC unroll 1
            for (int r = 0; r < Rows; ++r)
            {
                const float *ar = act_rows[r];
                const __m512 t0 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +   0), w0, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 128), w8, z)),
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +  64), w4, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 192), w12, z)));
                const __m512 t2 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +  32), w2, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 160), w10, z)),
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +  96), w6, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 224), w14, z)));
                const __m512 u0 = _mm512_add_ps(t0, t2);
                const __m512 t1 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +  16), w1, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 144), w9, z)),
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +  80), w5, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 208), w13, z)));
                const __m512 t3 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +  48), w3, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 176), w11, z)),
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar + 112), w7, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 240), loadWeight16Full<WeightType>(weights, wr + 240u), z)));
                reduced[r][c] = reduce16ExactBinaryTree(_mm512_add_ps(u0, _mm512_add_ps(t1, t3)));
            }
        }
    }

    /**
     * @brief Exact 0-ULP `Rows x 4` general-K (`K >= 512`, `K % 256 == 0`) direct-pointer kernel (`Rows in {2, 3, 4}`).
     *
     * Eliminates both 2x/3x DRAM weight re-reads on `row_count = 2, 3` in MTP verifier batches AND
     * the 16 KiB `partials` stack-clash probe via a compact `<= 4 KiB` `kTreeOrder16` fold stack.
     * Keeps all `Rows*4` accumulators strictly in ZMM registers (`0` FMA-loop spills).
     */
    template <TensorType WeightType, int Rows>
    __attribute__((noinline)) void dotRx4Exact256GeneralPtrsAVX512(
        const float *const *act_rows,
        const std::uint16_t *weights,
        std::size_t first_weight_row,
        int k,
        float reduced[Rows][4]) noexcept
    {
        static_assert(Rows >= 2 && Rows <= 4);
        constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
        constexpr int kTreeOrder16[16] = {
            0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
        const std::size_t k_stride = static_cast<std::size_t>(k);
        alignas(64) float fold_levels[4][Rows * 4][16];

        for (int step_idx = 0; step_idx < 16; ++step_idx)
        {
            const int lane_offset = kTreeOrder16[step_idx] * 16;
            const int fl = __builtin_ctz(~static_cast<unsigned>(step_idx));
            __m512 acc[Rows][4];
#pragma GCC unroll 4
            for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = _mm512_setzero_ps();

            for (int base = 0; base < k; base += kLanes)
            {
                const int fk = base + lane_offset;
                const std::size_t wo = first_weight_row + static_cast<std::size_t>(fk);
                const __m512 w0 = loadWeight16Full<WeightType>(weights, wo + 0u * k_stride);
                const __m512 w1 = loadWeight16Full<WeightType>(weights, wo + 1u * k_stride);
                const __m512 w2 = loadWeight16Full<WeightType>(weights, wo + 2u * k_stride);
                const __m512 w3 = loadWeight16Full<WeightType>(weights, wo + 3u * k_stride);
#pragma GCC unroll 4
                for (int r = 0; r < Rows; ++r)
                {
                    const __m512 ar = _mm512_loadu_ps(act_rows[r] + fk);
                    acc[r][0] = _mm512_fmadd_ps(ar, w0, acc[r][0]);
                    acc[r][1] = _mm512_fmadd_ps(ar, w1, acc[r][1]);
                    acc[r][2] = _mm512_fmadd_ps(ar, w2, acc[r][2]);
                    acc[r][3] = _mm512_fmadd_ps(ar, w3, acc[r][3]);
                }
            }

            if (fl == 0)
            {
#pragma GCC unroll 4
                for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                        _mm512_store_ps(fold_levels[0][r * 4 + c], acc[r][c]);
            }
            else if (fl == 1)
            {
#pragma GCC unroll 4
                for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                        _mm512_store_ps(fold_levels[1][r * 4 + c],
                                        _mm512_add_ps(_mm512_load_ps(fold_levels[0][r * 4 + c]), acc[r][c]));
            }
            else if (fl == 2)
            {
#pragma GCC unroll 4
                for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                    {
                        const int s = r * 4 + c;
                        const __m512 t = _mm512_add_ps(_mm512_load_ps(fold_levels[0][s]), acc[r][c]);
                        _mm512_store_ps(fold_levels[2][s], _mm512_add_ps(_mm512_load_ps(fold_levels[1][s]), t));
                    }
            }
            else if (fl == 3)
            {
#pragma GCC unroll 4
                for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                    {
                        const int s = r * 4 + c;
                        __m512 t = _mm512_add_ps(_mm512_load_ps(fold_levels[0][s]), acc[r][c]);
                        t = _mm512_add_ps(_mm512_load_ps(fold_levels[1][s]), t);
                        _mm512_store_ps(fold_levels[3][s], _mm512_add_ps(_mm512_load_ps(fold_levels[2][s]), t));
                    }
            }
            else
            {
#pragma GCC unroll 4
                for (int r = 0; r < Rows; ++r)
                {
                    __m512 v[4];
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                    {
                        const int s = r * 4 + c;
                        __m512 cur = _mm512_add_ps(_mm512_load_ps(fold_levels[0][s]), acc[r][c]);
                        cur = _mm512_add_ps(_mm512_load_ps(fold_levels[1][s]), cur);
                        cur = _mm512_add_ps(_mm512_load_ps(fold_levels[2][s]), cur);
                        v[c] = _mm512_add_ps(_mm512_load_ps(fold_levels[3][s]), cur);
                    }
                    _mm_storeu_ps(reduced[r], reduce4x16ExactBinaryTreeAVX512(v[0], v[1], v[2], v[3]));
                }
            }
        }
    }

    /**
     * @brief Exact 0-ULP `M x 16` (`K == 256`) register-resident hold-W kernel (`0` spills, `1.0x` DRAM W).
     *
     * Loads all 16 weight vectors of each column `c` ONCE into 16 ZMM registers and sweeps all `live_rows`
     * (`1 <= live_rows <= 48`) 4 rows at a time via `reduce4x16ExactBinaryTreeAVX512` (`3.3x` fewer
     * horizontal reductions) before emitting contiguous 64-byte stores directly to `dst_rows[r] + col0`.
     */
    template <TensorType WeightType>
    __attribute__((noinline)) void dotMx16Exact256K256HoldWScatterAVX512(
        const float *act_rows,
        int live_rows,
        const std::uint16_t *weights,
        int col0,
        int n_cols,
        float *const *dst_rows) noexcept
    {
        alignas(64) float out_tile[48][16];
        const int live_c = std::min(16, n_cols - col0);
        const auto *wb = reinterpret_cast<const char *>(weights);

#pragma GCC unroll 1
        for (int c = 0; c < live_c; ++c)
        {
            const std::size_t wr = static_cast<std::size_t>(col0 + c) * 256u;
            if (col0 + c + 16 < n_cols)
            {
                const std::size_t pf = static_cast<std::size_t>(col0 + c + 16) * 256u;
                _mm_prefetch(wb + (pf +   0u) * 2u, _MM_HINT_T0);
                _mm_prefetch(wb + (pf +  64u) * 2u, _MM_HINT_T0);
                _mm_prefetch(wb + (pf + 128u) * 2u, _MM_HINT_T0);
                _mm_prefetch(wb + (pf + 192u) * 2u, _MM_HINT_T0);
            }
            const __m512 w0  = loadWeight16Full<WeightType>(weights, wr +   0u);
            const __m512 w1  = loadWeight16Full<WeightType>(weights, wr +  16u);
            const __m512 w2  = loadWeight16Full<WeightType>(weights, wr +  32u);
            const __m512 w3  = loadWeight16Full<WeightType>(weights, wr +  48u);
            const __m512 w4  = loadWeight16Full<WeightType>(weights, wr +  64u);
            const __m512 w5  = loadWeight16Full<WeightType>(weights, wr +  80u);
            const __m512 w6  = loadWeight16Full<WeightType>(weights, wr +  96u);
            const __m512 w7  = loadWeight16Full<WeightType>(weights, wr + 112u);
            const __m512 w8  = loadWeight16Full<WeightType>(weights, wr + 128u);
            const __m512 w9  = loadWeight16Full<WeightType>(weights, wr + 144u);
            const __m512 w10 = loadWeight16Full<WeightType>(weights, wr + 160u);
            const __m512 w11 = loadWeight16Full<WeightType>(weights, wr + 176u);
            const __m512 w12 = loadWeight16Full<WeightType>(weights, wr + 192u);
            const __m512 w13 = loadWeight16Full<WeightType>(weights, wr + 208u);
            const __m512 w14 = loadWeight16Full<WeightType>(weights, wr + 224u);
#pragma GCC unroll 1
            for (int r = 0; r < live_rows; ++r)
            {
                const __m512 z = _mm512_setzero_ps();
                const float *ar = act_rows + static_cast<std::size_t>(r) * 256u;
                const __m512 t0 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +   0), w0, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 128), w8, z)),
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +  64), w4, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 192), w12, z)));
                const __m512 t2 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +  32), w2, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 160), w10, z)),
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +  96), w6, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 224), w14, z)));
                const __m512 u0 = _mm512_add_ps(t0, t2);
                const __m512 t1 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +  16), w1, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 144), w9, z)),
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +  80), w5, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 208), w13, z)));
                const __m512 t3 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar +  48), w3, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 176), w11, z)),
                    _mm512_add_ps(_mm512_fmadd_ps(_mm512_loadu_ps(ar + 112), w7, z),
                                  _mm512_fmadd_ps(_mm512_loadu_ps(ar + 240), loadWeight16Full<WeightType>(weights, wr + 240u), z)));
                out_tile[r][c] = reduce16ExactBinaryTree(_mm512_add_ps(u0, _mm512_add_ps(t1, t3)));
            }
        }
        if (live_c == 16)
        {
            for (int r = 0; r < live_rows; ++r)
                _mm512_storeu_ps(dst_rows[r] + col0, _mm512_load_ps(out_tile[r]));
        }
        else
        {
            const __mmask16 m = static_cast<__mmask16>((std::uint32_t{1} << live_c) - 1u);
            for (int r = 0; r < live_rows; ++r)
                _mm512_mask_storeu_ps(dst_rows[r] + col0, m, _mm512_load_ps(out_tile[r]));
        }
    }

    /**
     * @brief Zero-spill compile-time `Rows x 4` exact 256-lane full-tree tile (`Rows in {1..6}`).
     *
     * Executes all 16 `kTreeOrder16` `lg` groups inside one function call (eliminating 16x call
     * overhead and keeping `Rows*4` accumulators strictly in ZMM registers with `0` stack spills
     * because `Rows` is a compile-time constant — zero runtime array indexing on `acc`!).
     */
    template <int Rows>
    __attribute__((noinline)) void runExactRx4ColQuadAVX512(
        const float *a_mt,
        std::size_t a_lg_stride,
        const float *b_pack,
        std::size_t b_lg_stride,
        int k_steps,
        float *out_row0,
        std::size_t out_ldc,
        float *const *scatter_dsts,
        int col0) noexcept
    {
        static_assert(Rows >= 1 && Rows <= 6);
        constexpr int kTreeOrder16[16] = {
            0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
        alignas(64) float fold_levels[4][Rows * 4][16];

        for (int step_idx = 0; step_idx < 16; ++step_idx)
        {
            const int lg = kTreeOrder16[step_idx];
            const int fl = __builtin_ctz(~static_cast<unsigned>(step_idx));
            const float *const a_lg = a_mt + static_cast<std::size_t>(lg) * a_lg_stride;
            const float *const b_lg = b_pack + static_cast<std::size_t>(lg) * b_lg_stride;

            __m512 acc[Rows][4];
#pragma GCC unroll 6
            for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                for (int c = 0; c < 4; ++c)
                    acc[r][c] = _mm512_setzero_ps();

            for (int step = 0; step < k_steps; ++step)
            {
                const float *const a_step = a_lg + static_cast<std::size_t>(step) * (6u * 16u);
                const float *const b_step = b_lg + static_cast<std::size_t>(step) * (4u * 16u);
                const __m512 w0 = _mm512_load_ps(b_step +  0);
                const __m512 w1 = _mm512_load_ps(b_step + 16);
                const __m512 w2 = _mm512_load_ps(b_step + 32);
                const __m512 w3 = _mm512_load_ps(b_step + 48);
#pragma GCC unroll 6
                for (int r = 0; r < Rows; ++r)
                {
                    const __m512 ar = _mm512_load_ps(a_step + static_cast<std::size_t>(r) * 16u);
                    acc[r][0] = _mm512_fmadd_ps(ar, w0, acc[r][0]);
                    acc[r][1] = _mm512_fmadd_ps(ar, w1, acc[r][1]);
                    acc[r][2] = _mm512_fmadd_ps(ar, w2, acc[r][2]);
                    acc[r][3] = _mm512_fmadd_ps(ar, w3, acc[r][3]);
                }
            }

            if (fl == 0)
            {
#pragma GCC unroll 6
                for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                        _mm512_store_ps(fold_levels[0][r * 4 + c], acc[r][c]);
            }
            else if (fl == 1)
            {
#pragma GCC unroll 6
                for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                        _mm512_store_ps(fold_levels[1][r * 4 + c],
                                        _mm512_add_ps(_mm512_load_ps(fold_levels[0][r * 4 + c]), acc[r][c]));
            }
            else if (fl == 2)
            {
#pragma GCC unroll 6
                for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                    {
                        const int s = r * 4 + c;
                        const __m512 t = _mm512_add_ps(_mm512_load_ps(fold_levels[0][s]), acc[r][c]);
                        _mm512_store_ps(fold_levels[2][s], _mm512_add_ps(_mm512_load_ps(fold_levels[1][s]), t));
                    }
            }
            else if (fl == 3)
            {
#pragma GCC unroll 6
                for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                    {
                        const int s = r * 4 + c;
                        __m512 t = _mm512_add_ps(_mm512_load_ps(fold_levels[0][s]), acc[r][c]);
                        t = _mm512_add_ps(_mm512_load_ps(fold_levels[1][s]), t);
                        _mm512_store_ps(fold_levels[3][s], _mm512_add_ps(_mm512_load_ps(fold_levels[2][s]), t));
                    }
            }
            else
            {
#pragma GCC unroll 6
                for (int r = 0; r < Rows; ++r)
                {
                    float *dst = scatter_dsts ? (scatter_dsts[r] + col0)
                                              : (out_row0 + static_cast<std::size_t>(r) * out_ldc + col0);
                    __m512 v[4];
#pragma GCC unroll 4
                    for (int c = 0; c < 4; ++c)
                    {
                        const int s = r * 4 + c;
                        __m512 cur = _mm512_add_ps(_mm512_load_ps(fold_levels[0][s]), acc[r][c]);
                        cur = _mm512_add_ps(_mm512_load_ps(fold_levels[1][s]), cur);
                        cur = _mm512_add_ps(_mm512_load_ps(fold_levels[2][s]), cur);
                        v[c] = _mm512_add_ps(_mm512_load_ps(fold_levels[3][s]), cur);
                    }
                    _mm_storeu_ps(dst, reduce4x16ExactBinaryTreeAVX512(v[0], v[1], v[2], v[3]));
                }
            }
        }
    }

    inline void dispatchExactRx4ColQuadAVX512(
        int live_r,
        const float *a_mt,
        std::size_t a_lg_stride,
        const float *b_pack,
        std::size_t b_lg_stride,
        int k_steps,
        float *out_row0,
        std::size_t out_ldc,
        float *const *scatter_dsts,
        int col0) noexcept
    {
        switch (live_r)
        {
        case 6: runExactRx4ColQuadAVX512<6>(a_mt, a_lg_stride, b_pack, b_lg_stride, k_steps, out_row0, out_ldc, scatter_dsts, col0); break;
        case 5: runExactRx4ColQuadAVX512<5>(a_mt, a_lg_stride, b_pack, b_lg_stride, k_steps, out_row0, out_ldc, scatter_dsts, col0); break;
        case 4: runExactRx4ColQuadAVX512<4>(a_mt, a_lg_stride, b_pack, b_lg_stride, k_steps, out_row0, out_ldc, scatter_dsts, col0); break;
        case 3: runExactRx4ColQuadAVX512<3>(a_mt, a_lg_stride, b_pack, b_lg_stride, k_steps, out_row0, out_ldc, scatter_dsts, col0); break;
        case 2: runExactRx4ColQuadAVX512<2>(a_mt, a_lg_stride, b_pack, b_lg_stride, k_steps, out_row0, out_ldc, scatter_dsts, col0); break;
        default: runExactRx4ColQuadAVX512<1>(a_mt, a_lg_stride, b_pack, b_lg_stride, k_steps, out_row0, out_ldc, scatter_dsts, col0); break;
        }
    }

    /**
     * @brief Exact 0-ULP GPUAlignedExpert projection for one core-owned chunk (`2 <= M_chunk <= 24`).
     *
     * Streams each of the 4 weight rows ONCE in strict contiguous ascending cache-line order
     * (`c=0..3`, `0..K-1`, zero 4 KiB L1d conflict misses, full hardware prefetcher DRAM bandwidth)
     * into L2-hot padded `b_pack[16 lg][k_steps][4][16]` (`33.8 KiB` for `K=2048`), then sweeps all
     * `m_tiles` with zero-spill compile-time `Rows x 4` kernels (`0` wasted padding FMAs).
     */
    template <TensorType WeightType>
    inline void runCoreOwnedExact6x4ProjectionAVX512(
        const float *a_pack,
        std::size_t a_lg_stride,
        std::size_t a_mt_floats,
        int m_chunk,
        const std::uint16_t *weights,
        int N,
        int K,
        float *out_dense,
        float *const *scatter_dsts) noexcept
    {
        constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
        const int k_steps = K / kLanes;
        const std::size_t k_stride = static_cast<std::size_t>(K);
        const int m_tiles = (m_chunk + 5) / 6;

        const std::size_t b_lg_stride = static_cast<std::size_t>(k_steps) * 4u * 16u + 16u;
        const std::size_t need_b = 16u * b_lg_stride + 16u;
        thread_local std::vector<float> b_pack_storage;
        if (b_pack_storage.size() < need_b)
            b_pack_storage.resize(need_b);
        float *const b_pack = reinterpret_cast<float *>(
            (reinterpret_cast<std::uintptr_t>(b_pack_storage.data()) + 63u) & ~std::uintptr_t(63u));
        const auto *wb = reinterpret_cast<const char *>(weights);

        for (int col0 = 0; col0 < N; col0 += 4)
        {
            // 1.0x contiguous linear streaming per weight row (eliminates 16x striding & 4 KiB aliasing!).
            for (int c = 0; c < 4; ++c)
            {
                const std::size_t wr = static_cast<std::size_t>(col0 + c) * k_stride;
                const bool has_next_row = (col0 + c + 4 < N);
                const std::size_t pf_wr = static_cast<std::size_t>(col0 + c + 4) * k_stride;
                for (int step = 0; step < k_steps; ++step)
                {
                    const std::size_t base = wr + static_cast<std::size_t>(step) * kLanes;
                    if (has_next_row)
                    {
                        const std::size_t pbase = pf_wr + static_cast<std::size_t>(step) * kLanes;
                        _mm_prefetch(wb + (pbase +   0u) * 2u, _MM_HINT_T0);
                        _mm_prefetch(wb + (pbase + 128u) * 2u, _MM_HINT_T0);
                    }
                    const std::size_t step_off = static_cast<std::size_t>(step) * (4u * 16u) + static_cast<std::size_t>(c) * 16u;
#pragma GCC unroll 4
                    for (int lg = 0; lg < 16; ++lg)
                    {
                        _mm512_store_ps(
                            b_pack + static_cast<std::size_t>(lg) * b_lg_stride + step_off,
                            loadWeight16Full<WeightType>(weights, base + static_cast<std::size_t>(lg) * 16u));
                    }
                }
            }

            for (int mt = 0; mt < m_tiles; ++mt)
            {
                const int r0 = mt * 6;
                const int lr = std::min(6, m_chunk - r0);
                dispatchExactRx4ColQuadAVX512(
                    lr,
                    a_pack + static_cast<std::size_t>(mt) * a_mt_floats,
                    a_lg_stride,
                    b_pack,
                    b_lg_stride,
                    k_steps,
                    out_dense ? (out_dense + static_cast<std::size_t>(r0) * static_cast<std::size_t>(N)) : nullptr,
                    static_cast<std::size_t>(N),
                    scatter_dsts ? (scatter_dsts + r0) : nullptr,
                    col0);
            }
        }
    }

    struct FloatingMoEOneRowExpertDesc
    {
        const std::uint16_t *w_gate = nullptr;
        const std::uint16_t *w_up = nullptr;
        const std::uint16_t *w_down = nullptr;
        float *gate_out = nullptr;
        float *up_out = nullptr;
        float *down_dst = nullptr;
    };

    /**
     * @brief Single-OMP exact 0-ULP M=1 decode fused FFN across all active BF16/FP16 routed experts.
     *
     * Collapses `24` per-layer OpenMP forks (`16` gate/up + `8` down) into ONE single OpenMP team
     * with private L1d `local_a` streaming, fused Gate+Up+SwiGLU (zero `gate_out`/`up_out` traffic),
     * and contiguous per-thread slice `K=256` Hold-A down (`sw` loaded ONCE per expert slice),
     * preserving exact 0-ULP `GPUAlignedExpert` arithmetic bit-for-bit.
     */
    template <TensorType WeightType>
    inline bool run_floating_moe_one_row_fused_ffn_avx512(
        const float *input_row,
        const FloatingMoEOneRowExpertDesc *experts,
        int num_active,
        int d_model,
        int intermediate,
        float clamp_limit) noexcept
    {
        static_assert(WeightType == TensorType::BF16 || WeightType == TensorType::FP16);
        constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
        if (!input_row || !experts || num_active <= 0 ||
            d_model <= 0 || intermediate <= 0 ||
            (d_model % kLanes) != 0 || (intermediate % kLanes) != 0 ||
            (d_model % 4) != 0 || (intermediate % 4) != 0)
            return false;

        const int gu_quads_per_exp = intermediate / 4;
        const int total_gu_quads = num_active * gu_quads_per_exp;
        const int dn_quads_per_exp = d_model / 4;
        const int total_dn_quads = num_active * dn_quads_per_exp;
        const bool use_private_a = (d_model <= 8192);
        const std::size_t i_stride = static_cast<std::size_t>(intermediate);

        thread_local std::vector<float> shared_swiglu_buf;
        const std::size_t need_sw = static_cast<std::size_t>(num_active) * i_stride + 16u;
        if (shared_swiglu_buf.size() < need_sw)
            shared_swiglu_buf.resize(need_sw);
        float *const shared_swiglu_ptr = reinterpret_cast<float *>(
            (reinterpret_cast<std::uintptr_t>(shared_swiglu_buf.data()) + 63u) & ~std::uintptr_t(63u));

        auto team_work = [=]()
        {
            alignas(64) float local_a[8192];
            const float *a_ptr = input_row;
            if (use_private_a)
            {
                std::memcpy(local_a, input_row, static_cast<std::size_t>(d_model) * sizeof(float));
                a_ptr = local_a;
            }

            // Phase 1: fused Gate + Up + exact SwiGLU directly into shared_swiglu_ptr.
#pragma omp for schedule(static)
            for (int q = 0; q < total_gu_quads; ++q)
            {
                const int e = q / gu_quads_per_exp;
                const int col0 = (q - e * gu_quads_per_exp) * 4;
                const auto &exp = experts[e];
                const std::size_t wo = static_cast<std::size_t>(col0) * static_cast<std::size_t>(d_model);
                const bool has_next = (col0 + 4 < intermediate);
                float g4[4], u4[4];
                if (use_private_a)
                {
                    dot1x4Exact256PrivateAAVX512<WeightType>(a_ptr, exp.w_gate, wo, d_model, g4, has_next);
                    dot1x4Exact256PrivateAAVX512<WeightType>(a_ptr, exp.w_up, wo, d_model, u4, has_next);
                }
                else
                {
                    dot_gpu_aligned_expert_1x4_avx512_inreg<WeightType, false, false>(a_ptr, exp.w_gate, wo, d_model, g4);
                    dot_gpu_aligned_expert_1x4_avx512_inreg<WeightType, false, false>(a_ptr, exp.w_up, wo, d_model, u4);
                }
                applyExactGPUAlignedSwiGLURow(
                    g4, u4,
                    shared_swiglu_ptr + static_cast<std::size_t>(e) * i_stride + col0,
                    4, clamp_limit);
            }
            // Implicit barrier publishes exact SwiGLU activations across all active experts.

            // Phase 2: contiguous per-thread slice down projection.
            if (intermediate == kLanes)
            {
                const int tid = omp_get_thread_num();
                const int nt = std::max(1, omp_get_num_threads());
                const int q_base = total_dn_quads / nt;
                const int q_rem = total_dn_quads % nt;
                int q_cur = tid * q_base + std::min(tid, q_rem);
                const int q_end = q_cur + q_base + (tid < q_rem ? 1 : 0);
                while (q_cur < q_end)
                {
                    const int e = q_cur / dn_quads_per_exp;
                    const int exp_end_q = (e + 1) * dn_quads_per_exp;
                    const int slice_end_q = std::min(q_end, exp_end_q);
                    const int col_begin = (q_cur - e * dn_quads_per_exp) * 4;
                    const int col_end = (slice_end_q - e * dn_quads_per_exp) * 4;
                    runDownK256HoldASliceAVX512<WeightType>(
                        shared_swiglu_ptr + static_cast<std::size_t>(e) * i_stride,
                        experts[e].w_down, col_begin, col_end, d_model, experts[e].down_dst);
                    q_cur = slice_end_q;
                }
            }
            else
            {
                const bool use_local_sw = (intermediate <= 4096);
                alignas(64) float sw_local[4096];
                int cached_e = -1;
#pragma omp for schedule(static)
                for (int q = 0; q < total_dn_quads; ++q)
                {
                    const int e = q / dn_quads_per_exp;
                    const int col0 = (q - e * dn_quads_per_exp) * 4;
                    const float *sw_ptr = shared_swiglu_ptr + static_cast<std::size_t>(e) * i_stride;
                    if (use_local_sw)
                    {
                        if (e != cached_e)
                        {
                            std::memcpy(sw_local, sw_ptr, i_stride * sizeof(float));
                            cached_e = e;
                        }
                        sw_ptr = sw_local;
                    }
                    float out4[4];
                    if (use_local_sw)
                    {
                        dot1x4Exact256PrivateAAVX512<WeightType>(
                            sw_ptr, experts[e].w_down,
                            static_cast<std::size_t>(col0) * i_stride,
                            intermediate, out4, col0 + 4 < d_model);
                    }
                    else
                    {
                        dot_gpu_aligned_expert_1x4_avx512_inreg<WeightType, false, false>(
                            sw_ptr, experts[e].w_down,
                            static_cast<std::size_t>(col0) * i_stride,
                            intermediate, out4);
                    }
                    std::memcpy(experts[e].down_dst + col0, out4, 4u * sizeof(float));
                }
            }
        };
        OMP_WORKSHARE_REGION(team_work);
        return true;
    }

    struct FloatingMoEGroupedExpertDesc
    {
        const std::uint16_t *w_gate = nullptr;
        const std::uint16_t *w_up = nullptr;
        const std::uint16_t *w_down = nullptr;
        int row_begin = 0;
        int row_count = 0;
    };

    /**
     * @brief Single-OMP exact 0-ULP GPUAlignedExpert grouped FFN for BF16/FP16 prefill & MTP verifier.
     *
     * Eliminates `600+` per-layer OpenMP forks, per-expert `gatherTokenBatch`, duplicate `A` packing,
     * SwiGLU DRAM round-trips, and post-down `std::copy_n` scatters while preserving exact 0-ULP
     * 256-lane CPU/CUDA/ROCm `GPUAlignedExpert` arithmetic bit-for-bit across all regimes:
     *  - Task-split per-expert (prefill: `num_active_experts >= 2 * workers && avg_rows >= 3`):
     *    Splits heavy experts (`row_count > 48`) into balanced `<= 48`-row tasks sharing hot weights in
     *    shared L3 cache, LPT-sorts descending by task row count (`0` tail imbalance!), and runs each
     *    task end-to-end in ONE pass (`1.0x` DRAM W, `6x4` zero-spill gate+up, L1d SwiGLU, 4-row
     *    vectorized `dotMx16` Hold-W scatter down).
     *  - Zero-gather 2-barrier tile-parallel (MTP verifier / small-M batches):
     *    Fuses Gate + Up + SwiGLU directly from `input_rows` via `expert_token_rows` with `1.0x`-DRAM
     *    `dotRx4` (`Rows=1..4`) -> single barrier -> `1.0x`-DRAM pooled Hold-A / Hold-W down directly
     *    into final canonical/grouped destinations.
     */
    template <TensorType WeightType>
    inline bool run_floating_moe_grouped_fused_ffn_avx512(
        const float *input_rows,
        const FloatingMoEGroupedExpertDesc *experts,
        int num_active_experts,
        const int *expert_token_rows,
        float *const *expert_down_dsts,
        int local_route_rows,
        int d_model,
        int intermediate,
        float clamp_limit) noexcept
    {
        static_assert(WeightType == TensorType::BF16 || WeightType == TensorType::FP16);
        constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
        if (!input_rows || !experts || !expert_token_rows || !expert_down_dsts ||
            num_active_experts <= 0 || local_route_rows <= 0 ||
            d_model <= 0 || intermediate <= 0 ||
            (d_model % kLanes) != 0 || (intermediate % kLanes) != 0 ||
            (d_model % 4) != 0 || (intermediate % 4) != 0)
            return false;

        const int workers = std::max(1, omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads());
        const bool split_by_expert =
            (num_active_experts >= workers * 2) && (local_route_rows >= num_active_experts * 3);

        if (split_by_expert)
        {
            constexpr int kMaxTaskRows = 48; // <= 8 tiles of 6 rows -> 1.0x DRAM W & <= 400 KiB L2 a_pack!
            struct ExpertTask
            {
                int expert_idx;
                int row_off;
                int row_count;
            };
            thread_local std::vector<ExpertTask> tasks;
            tasks.clear();
            tasks.reserve(static_cast<std::size_t>(num_active_experts) + 32u);
            for (int i = 0; i < num_active_experts; ++i)
            {
                const int total_r = experts[i].row_count;
                if (total_r <= 0)
                    continue;
                if (total_r <= kMaxTaskRows)
                {
                    tasks.push_back({i, 0, total_r});
                }
                else
                {
                    const int n_splits = (total_r + kMaxTaskRows - 1) / kMaxTaskRows;
                    const int base_r = total_r / n_splits;
                    const int rem_r = total_r % n_splits;
                    int off = 0;
                    for (int s = 0; s < n_splits; ++s)
                    {
                        const int rc = base_r + (s < rem_r ? 1 : 0);
                        tasks.push_back({i, off, rc});
                        off += rc;
                    }
                }
            }
            std::sort(tasks.begin(), tasks.end(), [](const ExpertTask &a, const ExpertTask &b) {
                return a.row_count > b.row_count;
            });
            const int num_tasks = static_cast<int>(tasks.size());
            const ExpertTask *const task_ptr = tasks.data();
            const std::size_t d_stride = static_cast<std::size_t>(d_model);
            const std::size_t i_stride = static_cast<std::size_t>(intermediate);
            const int k_steps_gu = d_model / kLanes;
            const int k_steps_dn = intermediate / kLanes;

            auto ep_work = [=]()
            {
                constexpr int kMaxMTiles = (kMaxTaskRows + 5) / 6;
                const std::size_t a_lg_stride_gu = static_cast<std::size_t>(k_steps_gu) * 6u * 16u + 16u;
                const std::size_t a_mt_floats_gu = 16u * a_lg_stride_gu;
                const std::size_t a_lg_stride_dn = static_cast<std::size_t>(k_steps_dn) * 6u * 16u + 16u;
                const std::size_t a_mt_floats_dn = 16u * a_lg_stride_dn;

                thread_local std::vector<float> a_pack_vec;
                thread_local std::vector<float> gate_vec;
                thread_local std::vector<float> up_vec;
                thread_local std::vector<float> sw_vec;
                const std::size_t need_ap =
                    static_cast<std::size_t>(kMaxMTiles) * std::max(a_mt_floats_gu, a_mt_floats_dn) + 16u;
                if (a_pack_vec.size() < need_ap) a_pack_vec.resize(need_ap);
                const std::size_t need_inter = static_cast<std::size_t>(kMaxTaskRows) * i_stride + 16u;
                if (gate_vec.size() < need_inter) gate_vec.resize(need_inter);
                if (up_vec.size() < need_inter) up_vec.resize(need_inter);
                if (sw_vec.size() < need_inter) sw_vec.resize(need_inter);

                float *const a_pack = reinterpret_cast<float *>(
                    (reinterpret_cast<std::uintptr_t>(a_pack_vec.data()) + 63u) & ~std::uintptr_t(63u));
                float *const gate_buf = reinterpret_cast<float *>(
                    (reinterpret_cast<std::uintptr_t>(gate_vec.data()) + 63u) & ~std::uintptr_t(63u));
                float *const up_buf = reinterpret_cast<float *>(
                    (reinterpret_cast<std::uintptr_t>(up_vec.data()) + 63u) & ~std::uintptr_t(63u));
                float *const sw_buf = reinterpret_cast<float *>(
                    (reinterpret_cast<std::uintptr_t>(sw_vec.data()) + 63u) & ~std::uintptr_t(63u));

#pragma omp for schedule(dynamic, 1)
                for (int ti = 0; ti < num_tasks; ++ti)
                {
                    const auto &tk = task_ptr[ti];
                    const auto &exp = experts[tk.expert_idx];
                    const int mc = tk.row_count;
                    const int *const tok_rows = expert_token_rows + exp.row_begin + tk.row_off;
                    float *const *const dst_rows = expert_down_dsts + exp.row_begin + tk.row_off;

                    // Step 1: Gate + Up (1.0x linear DRAM B-streaming for mc >= 2; private-A 1x4 for mc == 1).
                    if (mc == 1)
                    {
                        const float *ar = input_rows + static_cast<std::size_t>(tok_rows[0]) * d_stride;
                        alignas(64) float local_a1[8192];
                        const float *a1 = ar;
                        if (d_model <= 8192)
                        {
                            std::memcpy(local_a1, ar, d_stride * sizeof(float));
                            a1 = local_a1;
                        }
                        for (int col0 = 0; col0 < intermediate; col0 += 4)
                        {
                            const std::size_t wo = static_cast<std::size_t>(col0) * d_stride;
                            const bool hn = (col0 + 4 < intermediate);
                            if (d_model <= 8192)
                            {
                                dot1x4Exact256PrivateAAVX512<WeightType>(a1, exp.w_gate, wo, d_model, gate_buf + col0, hn);
                                dot1x4Exact256PrivateAAVX512<WeightType>(a1, exp.w_up, wo, d_model, up_buf + col0, hn);
                            }
                            else
                            {
                                dot_gpu_aligned_expert_1x4_avx512_inreg<WeightType, false, false>(
                                    a1, exp.w_gate, wo, d_model, gate_buf + col0);
                                dot_gpu_aligned_expert_1x4_avx512_inreg<WeightType, false, false>(
                                    a1, exp.w_up, wo, d_model, up_buf + col0);
                            }
                        }
                    }
                    else
                    {
                        const int m_tiles = (mc + 5) / 6;
                        for (int mt = 0; mt < m_tiles; ++mt)
                        {
                            const int r0 = mt * 6;
                            const float *rptrs[6];
                            for (int r = 0; r < 6; ++r)
                                rptrs[r] = input_rows + static_cast<std::size_t>(tok_rows[std::min(r0 + r, mc - 1)]) * d_stride;
                            float *const dst_mt = a_pack + static_cast<std::size_t>(mt) * a_mt_floats_gu;
                            for (int lg = 0; lg < 16; ++lg)
                            {
                                const std::size_t lane_off = static_cast<std::size_t>(lg) * 16u;
                                float *const dst_lg = dst_mt + static_cast<std::size_t>(lg) * a_lg_stride_gu;
                                for (int step = 0; step < k_steps_gu; ++step)
                                {
                                    const std::size_t k_off = static_cast<std::size_t>(step) * kLanes + lane_off;
                                    float *const dst_step = dst_lg + static_cast<std::size_t>(step) * (6u * 16u);
#pragma GCC unroll 6
                                    for (int r = 0; r < 6; ++r)
                                        _mm512_store_ps(dst_step + static_cast<std::size_t>(r) * 16u,
                                                        _mm512_loadu_ps(rptrs[r] + k_off));
                                }
                            }
                        }
                        runCoreOwnedExact6x4ProjectionAVX512<WeightType>(
                            a_pack, a_lg_stride_gu, a_mt_floats_gu, mc,
                            exp.w_gate, intermediate, d_model, gate_buf, nullptr);
                        runCoreOwnedExact6x4ProjectionAVX512<WeightType>(
                            a_pack, a_lg_stride_gu, a_mt_floats_gu, mc,
                            exp.w_up, intermediate, d_model, up_buf, nullptr);
                    }

                    // Step 2: Exact GPUAlignedExpert SwiGLU in private L1d/L2.
                    for (int r = 0; r < mc; ++r)
                    {
                        applyExactGPUAlignedSwiGLURow(
                            gate_buf + static_cast<std::size_t>(r) * i_stride,
                            up_buf + static_cast<std::size_t>(r) * i_stride,
                            sw_buf + static_cast<std::size_t>(r) * i_stride,
                            intermediate, clamp_limit);
                    }

                    // Step 3: Down projection writing directly to final route destinations.
                    if (intermediate == kLanes)
                    {
                        if (mc == 1)
                        {
                            runDownK256HoldASliceAVX512<WeightType>(
                                sw_buf, exp.w_down, 0, d_model, d_model, dst_rows[0]);
                        }
                        else
                        {
                            for (int col0 = 0; col0 < d_model; col0 += 16)
                            {
                                dotMx16Exact256K256HoldWScatterAVX512<WeightType>(
                                    sw_buf, mc, exp.w_down, col0, d_model, dst_rows);
                            }
                        }
                    }
                    else if (mc == 1)
                    {
                        for (int col0 = 0; col0 < d_model; col0 += 4)
                        {
                            dot1x4Exact256PrivateAAVX512<WeightType>(
                                sw_buf, exp.w_down, static_cast<std::size_t>(col0) * i_stride,
                                intermediate, dst_rows[0] + col0, col0 + 4 < d_model);
                        }
                    }
                    else
                    {
                        const int m_tiles = (mc + 5) / 6;
                        for (int mt = 0; mt < m_tiles; ++mt)
                        {
                            const int r0 = mt * 6;
                            const float *rptrs[6];
                            for (int r = 0; r < 6; ++r)
                                rptrs[r] = sw_buf + static_cast<std::size_t>(std::min(r0 + r, mc - 1)) * i_stride;
                            float *const dst_mt = a_pack + static_cast<std::size_t>(mt) * a_mt_floats_dn;
                            for (int lg = 0; lg < 16; ++lg)
                            {
                                const std::size_t lane_off = static_cast<std::size_t>(lg) * 16u;
                                float *const dst_lg = dst_mt + static_cast<std::size_t>(lg) * a_lg_stride_dn;
                                for (int step = 0; step < k_steps_dn; ++step)
                                {
                                    const std::size_t k_off = static_cast<std::size_t>(step) * kLanes + lane_off;
                                    float *const dst_step = dst_lg + static_cast<std::size_t>(step) * (6u * 16u);
#pragma GCC unroll 6
                                    for (int r = 0; r < 6; ++r)
                                        _mm512_store_ps(dst_step + static_cast<std::size_t>(r) * 16u,
                                                        _mm512_loadu_ps(rptrs[r] + k_off));
                                }
                            }
                        }
                        runCoreOwnedExact6x4ProjectionAVX512<WeightType>(
                            a_pack, a_lg_stride_dn, a_mt_floats_dn, mc,
                            exp.w_down, d_model, intermediate, nullptr, dst_rows);
                    }
                }
            };
            OMP_WORKSHARE_REGION(ep_work);
            return true;
        }

        // Zero-gather 2-barrier tile-parallel regime (MTP verifier / small-M batches).
        thread_local std::vector<float> sw_all_vec;
        const std::size_t d_stride = static_cast<std::size_t>(d_model);
        const std::size_t i_stride = static_cast<std::size_t>(intermediate);
        const std::size_t need_i = static_cast<std::size_t>(local_route_rows) * i_stride + 16u;
        if (sw_all_vec.size() < need_i) sw_all_vec.resize(need_i);
        float *const sw_all = reinterpret_cast<float *>(
            (reinterpret_cast<std::uintptr_t>(sw_all_vec.data()) + 63u) & ~std::uintptr_t(63u));

        const int gu_quads_per_exp = intermediate / 4;
        const int total_gu_quads = num_active_experts * gu_quads_per_exp;
        const int dn_quads_per_exp = d_model / 4;
        const int total_dn_quads = num_active_experts * dn_quads_per_exp;
        const bool can_private_a = (d_model <= 8192);

        auto tp_work = [=]()
        {
            // Step 1: Fused Gate + Up + exact SwiGLU directly from input_rows (1.0x DRAM W for all M_e!).
            alignas(64) float local_a[8192];
            int cached_tok = -1;
#pragma omp for schedule(static)
            for (int q = 0; q < total_gu_quads; ++q)
            {
                const int e = q / gu_quads_per_exp;
                const int col0 = (q - e * gu_quads_per_exp) * 4;
                const auto &exp = experts[e];
                const std::size_t wo = static_cast<std::size_t>(col0) * d_stride;
                const bool has_next = (col0 + 4 < intermediate);
                const int *const tok_rows = expert_token_rows + exp.row_begin;
                float *const sw_exp = sw_all + static_cast<std::size_t>(exp.row_begin) * i_stride;

                int r = 0;
                while (r < exp.row_count)
                {
                    const int chunk = std::min(4, exp.row_count - r);
                    if (chunk == 1)
                    {
                        const int trow = tok_rows[r];
                        const float *a_ptr = input_rows + static_cast<std::size_t>(trow) * d_stride;
                        if (can_private_a)
                        {
                            if (trow != cached_tok)
                            {
                                std::memcpy(local_a, a_ptr, d_stride * sizeof(float));
                                cached_tok = trow;
                            }
                            a_ptr = local_a;
                        }
                        float g4[4], u4[4];
                        if (can_private_a)
                        {
                            dot1x4Exact256PrivateAAVX512<WeightType>(a_ptr, exp.w_gate, wo, d_model, g4, has_next);
                            dot1x4Exact256PrivateAAVX512<WeightType>(a_ptr, exp.w_up, wo, d_model, u4, has_next);
                        }
                        else
                        {
                            dot_gpu_aligned_expert_1x4_avx512_inreg<WeightType, false, false>(
                                a_ptr, exp.w_gate, wo, d_model, g4);
                            dot_gpu_aligned_expert_1x4_avx512_inreg<WeightType, false, false>(
                                a_ptr, exp.w_up, wo, d_model, u4);
                        }
                        applyExactGPUAlignedSwiGLURow(
                            g4, u4, sw_exp + static_cast<std::size_t>(r) * i_stride + col0, 4, clamp_limit);
                    }
                    else
                    {
                        const float *rptrs[4];
                        for (int rr = 0; rr < chunk; ++rr)
                            rptrs[rr] = input_rows + static_cast<std::size_t>(tok_rows[r + rr]) * d_stride;
                        if (chunk == 2)
                        {
                            alignas(16) float g[2][4], u[2][4];
                            if (d_model == kLanes)
                            {
                                dotRx4Exact256K256HoldWPtrsAVX512<WeightType, 2>(rptrs, exp.w_gate, wo, g);
                                dotRx4Exact256K256HoldWPtrsAVX512<WeightType, 2>(rptrs, exp.w_up, wo, u);
                            }
                            else
                            {
                                dotRx4Exact256GeneralPtrsAVX512<WeightType, 2>(rptrs, exp.w_gate, wo, d_model, g);
                                dotRx4Exact256GeneralPtrsAVX512<WeightType, 2>(rptrs, exp.w_up, wo, d_model, u);
                            }
                            for (int rr = 0; rr < 2; ++rr)
                                applyExactGPUAlignedSwiGLURow(
                                    g[rr], u[rr], sw_exp + static_cast<std::size_t>(r + rr) * i_stride + col0, 4, clamp_limit);
                        }
                        else if (chunk == 3)
                        {
                            alignas(16) float g[3][4], u[3][4];
                            if (d_model == kLanes)
                            {
                                dotRx4Exact256K256HoldWPtrsAVX512<WeightType, 3>(rptrs, exp.w_gate, wo, g);
                                dotRx4Exact256K256HoldWPtrsAVX512<WeightType, 3>(rptrs, exp.w_up, wo, u);
                            }
                            else
                            {
                                dotRx4Exact256GeneralPtrsAVX512<WeightType, 3>(rptrs, exp.w_gate, wo, d_model, g);
                                dotRx4Exact256GeneralPtrsAVX512<WeightType, 3>(rptrs, exp.w_up, wo, d_model, u);
                            }
                            for (int rr = 0; rr < 3; ++rr)
                                applyExactGPUAlignedSwiGLURow(
                                    g[rr], u[rr], sw_exp + static_cast<std::size_t>(r + rr) * i_stride + col0, 4, clamp_limit);
                        }
                        else
                        {
                            alignas(16) float g[4][4], u[4][4];
                            if (d_model == kLanes)
                            {
                                dotRx4Exact256K256HoldWPtrsAVX512<WeightType, 4>(rptrs, exp.w_gate, wo, g);
                                dotRx4Exact256K256HoldWPtrsAVX512<WeightType, 4>(rptrs, exp.w_up, wo, u);
                            }
                            else
                            {
                                dotRx4Exact256GeneralPtrsAVX512<WeightType, 4>(rptrs, exp.w_gate, wo, d_model, g);
                                dotRx4Exact256GeneralPtrsAVX512<WeightType, 4>(rptrs, exp.w_up, wo, d_model, u);
                            }
                            for (int rr = 0; rr < 4; ++rr)
                                applyExactGPUAlignedSwiGLURow(
                                    g[rr], u[rr], sw_exp + static_cast<std::size_t>(r + rr) * i_stride + col0, 4, clamp_limit);
                        }
                    }
                    r += chunk;
                }
            }
            // Single implicit barrier publishes exact SwiGLU activations across all active experts.

            // Step 2: Pooled 1.0x-DRAM down directly into final route destinations.
            const int tid = omp_get_thread_num();
            const int nt = std::max(1, omp_get_num_threads());
            const int q_base = total_dn_quads / nt;
            const int q_rem = total_dn_quads % nt;
            int q_cur = tid * q_base + std::min(tid, q_rem);
            const int q_end = q_cur + q_base + (tid < q_rem ? 1 : 0);
            while (q_cur < q_end)
            {
                const int e = q_cur / dn_quads_per_exp;
                const int exp_end_q = (e + 1) * dn_quads_per_exp;
                const int slice_end_q = std::min(q_end, exp_end_q);
                const int col_begin = (q_cur - e * dn_quads_per_exp) * 4;
                const int col_end = (slice_end_q - e * dn_quads_per_exp) * 4;
                const auto &exp = experts[e];
                const float *const sw_base = sw_all + static_cast<std::size_t>(exp.row_begin) * i_stride;
                float *const *const dst_rows = expert_down_dsts + exp.row_begin;

                if (intermediate == kLanes && exp.row_count == 1)
                {
                    runDownK256HoldASliceAVX512<WeightType>(
                        sw_base, exp.w_down, col_begin, col_end, d_model, dst_rows[0]);
                }
                else
                {
                    for (int col0 = col_begin; col0 < col_end; col0 += 4)
                    {
                        const std::size_t wo = static_cast<std::size_t>(col0) * i_stride;
                        int r = 0;
                        while (r < exp.row_count)
                        {
                            const int chunk = std::min(4, exp.row_count - r);
                            if (chunk == 1)
                            {
                                float out4[4];
                                dot1x4Exact256PrivateAAVX512<WeightType>(
                                    sw_base + static_cast<std::size_t>(r) * i_stride,
                                    exp.w_down, wo, intermediate, out4, col0 + 4 < d_model);
                                std::memcpy(dst_rows[r] + col0, out4, 16u);
                            }
                            else
                            {
                                const float *rptrs[4];
                                for (int rr = 0; rr < chunk; ++rr)
                                    rptrs[rr] = sw_base + static_cast<std::size_t>(r + rr) * i_stride;
                                if (chunk == 2)
                                {
                                    alignas(16) float out2[2][4];
                                    if (intermediate == kLanes)
                                        dotRx4Exact256K256HoldWPtrsAVX512<WeightType, 2>(rptrs, exp.w_down, wo, out2);
                                    else
                                        dotRx4Exact256GeneralPtrsAVX512<WeightType, 2>(rptrs, exp.w_down, wo, intermediate, out2);
                                    for (int rr = 0; rr < 2; ++rr)
                                        std::memcpy(dst_rows[r + rr] + col0, out2[rr], 16u);
                                }
                                else if (chunk == 3)
                                {
                                    alignas(16) float out3[3][4];
                                    if (intermediate == kLanes)
                                        dotRx4Exact256K256HoldWPtrsAVX512<WeightType, 3>(rptrs, exp.w_down, wo, out3);
                                    else
                                        dotRx4Exact256GeneralPtrsAVX512<WeightType, 3>(rptrs, exp.w_down, wo, intermediate, out3);
                                    for (int rr = 0; rr < 3; ++rr)
                                        std::memcpy(dst_rows[r + rr] + col0, out3[rr], 16u);
                                }
                                else
                                {
                                    alignas(16) float out44[4][4];
                                    if (intermediate == kLanes)
                                        dotRx4Exact256K256HoldWPtrsAVX512<WeightType, 4>(rptrs, exp.w_down, wo, out44);
                                    else
                                        dotRx4Exact256GeneralPtrsAVX512<WeightType, 4>(rptrs, exp.w_down, wo, intermediate, out44);
                                    for (int rr = 0; rr < 4; ++rr)
                                        std::memcpy(dst_rows[r + rr] + col0, out44[rr], 16u);
                                }
                            }
                            r += chunk;
                        }
                    }
                }
                q_cur = slice_end_q;
            }
        };
        OMP_WORKSHARE_REGION(tp_work);
        return true;
    }
} // namespace llaminar2::gemm::bf16_avx512

#endif // defined(__AVX512F__) && defined(__AVX512BW__)
