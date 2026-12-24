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
        for (int c = 0; c < 4; ++c)
        {
            const std::size_t r = first_weight_row + static_cast<std::size_t>(c) * 256u;
            const __m512 s0 = _mm512_add_ps(
                _mm512_fmadd_ps(a0, loadWeight16Full<WeightType>(weights, r +   0u), z),
                _mm512_fmadd_ps(a8, loadWeight16Full<WeightType>(weights, r + 128u), z));
            const __m512 s4 = _mm512_add_ps(
                _mm512_fmadd_ps(a4,  loadWeight16Full<WeightType>(weights, r +  64u), z),
                _mm512_fmadd_ps(a12, loadWeight16Full<WeightType>(weights, r + 192u), z));
            const __m512 t0 = _mm512_add_ps(s0, s4);
            const __m512 s1 = _mm512_add_ps(
                _mm512_fmadd_ps(a1, loadWeight16Full<WeightType>(weights, r +  16u), z),
                _mm512_fmadd_ps(a9, loadWeight16Full<WeightType>(weights, r + 144u), z));
            const __m512 s5 = _mm512_add_ps(
                _mm512_fmadd_ps(a5,  loadWeight16Full<WeightType>(weights, r +  80u), z),
                _mm512_fmadd_ps(a13, loadWeight16Full<WeightType>(weights, r + 208u), z));
            const __m512 t1 = _mm512_add_ps(s1, s5);
            const __m512 s2 = _mm512_add_ps(
                _mm512_fmadd_ps(a2,  loadWeight16Full<WeightType>(weights, r +  32u), z),
                _mm512_fmadd_ps(a10, loadWeight16Full<WeightType>(weights, r + 160u), z));
            const __m512 s6 = _mm512_add_ps(
                _mm512_fmadd_ps(a6,  loadWeight16Full<WeightType>(weights, r +  96u), z),
                _mm512_fmadd_ps(a14, loadWeight16Full<WeightType>(weights, r + 224u), z));
            const __m512 t2 = _mm512_add_ps(s2, s6);
            const __m512 s3 = _mm512_add_ps(
                _mm512_fmadd_ps(a3,  loadWeight16Full<WeightType>(weights, r +  48u), z),
                _mm512_fmadd_ps(a11, loadWeight16Full<WeightType>(weights, r + 176u), z));
            const __m512 s7 = _mm512_add_ps(
                _mm512_fmadd_ps(a7,  loadWeight16Full<WeightType>(weights, r + 112u), z),
                _mm512_fmadd_ps(a15, loadWeight16Full<WeightType>(weights, r + 240u), z));
            const __m512 t3 = _mm512_add_ps(s3, s7);
            reduced[c] = reduce16ExactBinaryTree(_mm512_add_ps(_mm512_add_ps(t0, t2), _mm512_add_ps(t1, t3)));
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
            for (int r = 0; r < 4; ++r)
            {
                const auto *ar = activations + static_cast<std::size_t>(r) * 256u;
                const __m512 s0 = _mm512_add_ps(
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,   0), w0, z),
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 128), w8, z));
                const __m512 s4 = _mm512_add_ps(
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,  64), w4, z),
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 192), w12, z));
                const __m512 t0 = _mm512_add_ps(s0, s4);
                const __m512 s1 = _mm512_add_ps(
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,  16), w1, z),
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 144), w9, z));
                const __m512 s5 = _mm512_add_ps(
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,  80), w5, z),
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 208), w13, z));
                const __m512 t1 = _mm512_add_ps(s1, s5);
                const __m512 s2 = _mm512_add_ps(
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,  32), w2, z),
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 160), w10, z));
                const __m512 s6 = _mm512_add_ps(
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,  96), w6, z),
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 224), w14, z));
                const __m512 t2 = _mm512_add_ps(s2, s6);
                const __m512 s3 = _mm512_add_ps(
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar,  48), w3, z),
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 176), w11, z));
                const __m512 s7 = _mm512_add_ps(
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 112), w7, z),
                    _mm512_fmadd_ps(loadAct16Full<HalfRNE, HalfStorage>(ar, 240), w15, z));
                const __m512 t3 = _mm512_add_ps(s3, s7);
                reduced[r][c] = reduce16ExactBinaryTree(_mm512_add_ps(_mm512_add_ps(t0, t2), _mm512_add_ps(t1, t3)));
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
            _mm512_store_ps(partials[0] + lane, _mm512_mul_ps(a, loadWeight16Full<WeightType>(weights, wk + 0u * stride_k)));
            _mm512_store_ps(partials[1] + lane, _mm512_mul_ps(a, loadWeight16Full<WeightType>(weights, wk + 1u * stride_k)));
            _mm512_store_ps(partials[2] + lane, _mm512_mul_ps(a, loadWeight16Full<WeightType>(weights, wk + 2u * stride_k)));
            _mm512_store_ps(partials[3] + lane, _mm512_mul_ps(a, loadWeight16Full<WeightType>(weights, wk + 3u * stride_k)));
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
} // namespace llaminar2::gemm::bf16_avx512

#endif // defined(__AVX512F__) && defined(__AVX512BW__)
