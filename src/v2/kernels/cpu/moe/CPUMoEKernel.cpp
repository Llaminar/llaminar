/**
 * @file CPUMoEKernel.cpp
 * @brief CPU implementation of MoE kernel operations
 *
 * Typed FP16 router gates round hidden operands to half in SIMD registers,
 * accumulate/output FP32, and leave the original hidden/Q8 expert publication
 * untouched. Native BF16 gates widen their original words inside the existing
 * fixed-tree SIMD matmul and consume unchanged FP32 activations. No second
 * gate cache or activation mirror is introduced.
 * Owns CPU routing, placement-epoch operations and canonical Q8 input
 * publication. Ordinary and transported expert inputs share the same exact
 * block arithmetic; worksharing changes row ownership, never numerical order.
 * Publication provenance is revoked before mutation and becomes visible only
 * after the complete row workshare has joined. Optional worker diagnostics
 * observe completed quantization rows without controlling execution or allocating when off.
 * Serial workspace publication borrows no competing cache: setup moves its
 * declared physical backing into the kernel, which keeps that address across
 * partial and repeated publication until the final owner retires.
 */

#include "CPUMoEKernel.h"
#include "../../../execution/moe/MoEOverlayDeviceControllerABI.h"
#include "../../../execution/moe/MoEOverlayDeviceEpochProtocol.h"
#include "../../cpu/primitives/SoftmaxPrimitives_New.h"
#include "../../cpu/primitives/GPUAlignedExpertQ8Primitives.h"
#include "../../cpu/primitives/SwiGLUPrimitives.h"
#include "../../common/DeviceSwiGLUNumericalContract.h"
#include "../../cpu/primitives/VectorPrimitives.h"
#include "../gemm/CPUNativeQuantisedGemv.h"
#include "../gemm/FloatingPointGemmKernel.h"
#include "../../../utils/CPUFeatures.h"
#include "../../../utils/Logger.h"
#include "../../../utils/OpenMPUtils.h"
#include "../../../utils/PerfStatsCollector.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace llaminar2
{
    namespace
    {
        /** @return Whether the CPU router directly consumes this physical format. */
        constexpr bool isCPURouterFormat(TensorType type) noexcept
        {
            return type == TensorType::FP32 || type == TensorType::FP16 ||
                   type == TensorType::BF16;
        }

#if defined(__AVX2__)
        /** @brief Fold even/odd 8-lane chains bit-identically to serial AVX2 primitives::vec_dot. */
        [[nodiscard, gnu::always_inline]] inline float foldRouterDotAVX2(__m256 low, __m256 high) noexcept
        {
            const __m256 sum = _mm256_add_ps(low, high);
            __m128 folded = _mm_add_ps(
                _mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
            folded = _mm_add_ps(folded, _mm_movehdup_ps(folded));
            return _mm_cvtss_f32(
                _mm_add_ss(folded, _mm_movehl_ps(folded, folded)));
        }

        /**
         * @brief Zero-spill 3-row x 4-expert AVX2 FP32 router microkernel (12 YMM accumulators +
         *        3 activation regs + 1 weight reg = 16 YMMs, 0 spills, 1.71 FMAs/load).
         *        Accumulates one K-slice (`k_steps <= 32`, i.e., `<= 512` floats) of either the
         *        even-8 (`odd_offset == 0`) or odd-8 (`odd_offset == 8`) chain, preserving exact
         *        0-ULP parity with serial `primitives::vec_dot` on AVX2.
         */
        template <int R>
        __attribute__((noinline)) void routerFP32Chain3x4SliceAVX2(
            const float (*w_panel)[4][8],
            const float *rows,
            size_t row_stride,
            int k_steps,
            int odd_offset,
            float (*acc)[4][8]) noexcept
        {
            static_assert(R >= 1 && R <= 3);
            const float *const r0 = rows + odd_offset;
            const float *const r1 = (R >= 2) ? (r0 + row_stride) : r0;
            const float *const r2 = (R >= 3) ? (r1 + row_stride) : r0;
            __m256 c00 = _mm256_load_ps(acc[0][0]), c01 = _mm256_load_ps(acc[0][1]);
            __m256 c02 = _mm256_load_ps(acc[0][2]), c03 = _mm256_load_ps(acc[0][3]);
            __m256 c10 = (R >= 2) ? _mm256_load_ps(acc[1][0]) : _mm256_setzero_ps();
            __m256 c11 = (R >= 2) ? _mm256_load_ps(acc[1][1]) : _mm256_setzero_ps();
            __m256 c12 = (R >= 2) ? _mm256_load_ps(acc[1][2]) : _mm256_setzero_ps();
            __m256 c13 = (R >= 2) ? _mm256_load_ps(acc[1][3]) : _mm256_setzero_ps();
            __m256 c20 = (R >= 3) ? _mm256_load_ps(acc[2][0]) : _mm256_setzero_ps();
            __m256 c21 = (R >= 3) ? _mm256_load_ps(acc[2][1]) : _mm256_setzero_ps();
            __m256 c22 = (R >= 3) ? _mm256_load_ps(acc[2][2]) : _mm256_setzero_ps();
            __m256 c23 = (R >= 3) ? _mm256_load_ps(acc[2][3]) : _mm256_setzero_ps();

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (int ks = 0; ks < k_steps; ++ks)
            {
                const int off = ks * 16;
                const __m256 x0 = _mm256_loadu_ps(r0 + off);
                const __m256 x1 = (R >= 2) ? _mm256_loadu_ps(r1 + off) : _mm256_setzero_ps();
                const __m256 x2 = (R >= 3) ? _mm256_loadu_ps(r2 + off) : _mm256_setzero_ps();
                __m256 w = _mm256_load_ps(w_panel[ks][0]);
                c00 = _mm256_fmadd_ps(w, x0, c00);
                if constexpr (R >= 2) c10 = _mm256_fmadd_ps(w, x1, c10);
                if constexpr (R >= 3) c20 = _mm256_fmadd_ps(w, x2, c20);
                w = _mm256_load_ps(w_panel[ks][1]);
                c01 = _mm256_fmadd_ps(w, x0, c01);
                if constexpr (R >= 2) c11 = _mm256_fmadd_ps(w, x1, c11);
                if constexpr (R >= 3) c21 = _mm256_fmadd_ps(w, x2, c21);
                w = _mm256_load_ps(w_panel[ks][2]);
                c02 = _mm256_fmadd_ps(w, x0, c02);
                if constexpr (R >= 2) c12 = _mm256_fmadd_ps(w, x1, c12);
                if constexpr (R >= 3) c22 = _mm256_fmadd_ps(w, x2, c22);
                w = _mm256_load_ps(w_panel[ks][3]);
                c03 = _mm256_fmadd_ps(w, x0, c03);
                if constexpr (R >= 2) c13 = _mm256_fmadd_ps(w, x1, c13);
                if constexpr (R >= 3) c23 = _mm256_fmadd_ps(w, x2, c23);
            }
            _mm256_store_ps(acc[0][0], c00); _mm256_store_ps(acc[0][1], c01);
            _mm256_store_ps(acc[0][2], c02); _mm256_store_ps(acc[0][3], c03);
            if constexpr (R >= 2)
            {
                _mm256_store_ps(acc[1][0], c10); _mm256_store_ps(acc[1][1], c11);
                _mm256_store_ps(acc[1][2], c12); _mm256_store_ps(acc[1][3], c13);
            }
            if constexpr (R >= 3)
            {
                _mm256_store_ps(acc[2][0], c20); _mm256_store_ps(acc[2][1], c21);
                _mm256_store_ps(acc[2][2], c22); _mm256_store_ps(acc[2][3], c23);
            }
        }

        /** @brief Derive runtime L1d/L2-resident row band for the 3x4 AVX2 FP32 router.
         *  Keeps both `a_acc+b_acc` inside ~30% of L1d and `hidden[band x d_model]` inside
         *  ~50% of private L2 (rounded to a multiple of 3 rows for full 3x4 FMA tiles).
         */
        [[nodiscard]] inline int chooseRouterRowBandAVX2(int d_model) noexcept
        {
            static const std::pair<size_t, size_t> l1_l2 = []() noexcept -> std::pair<size_t, size_t> {
                const auto &obs = cpu_cache_observation();
                const size_t l1 = obs.private_l1d_bytes ? static_cast<size_t>(obs.private_l1d_bytes)
                                                        : static_cast<size_t>(cpu_l1_cache_size());
                const size_t l2 = obs.private_l2_bytes ? static_cast<size_t>(obs.private_l2_bytes)
                                                       : static_cast<size_t>(cpu_l2_cache_size());
                return {l1 > 0 ? l1 : size_t{32u * 1024u}, l2 > 0 ? l2 : size_t{256u * 1024u}};
            }();
            const size_t l1_acc_bytes = (l1_l2.first * 3u) / 10u;
            const int l1_rows = static_cast<int>(l1_acc_bytes / (4u * 8u * 2u * sizeof(float)));
            const size_t row_bytes = static_cast<size_t>(std::max(16, d_model)) * sizeof(float);
            const int l2_rows = static_cast<int>((l1_l2.second / 2u) / row_bytes);
            const int raw = std::clamp(std::min(l1_rows, l2_rows), 12, 48);
            return std::max(12, (raw / 3) * 3);
        }

        /** @brief L1d/L2-blocked 3x4 FP32 router pass for a 4-expert panel across one row band.
         *  Packs each 512-float K-slice (`8 KiB w_ev+w_od`) once into L1d and reuses it across
         *  all `rn <= 48` rows while `a_acc+b_acc` (`<=12 KiB`) stays in L1d and `hidden` band
         *  stays in private L2/L3 across all expert quads (45x less DRAM traffic on prefill!).
         */
        void routerFP32AllRows4ExpertsAVX2(
            const float *gate_fp32,
            const float *hidden,
            float *logits,
            int seq_len,
            int e_begin,
            int num_experts,
            int d_model) noexcept
        {
            constexpr int kKSlice = 512; // 32 steps x 16 floats -> 4 KiB w_ev + 4 KiB w_od in L1d
            constexpr int kMaxSteps = kKSlice / 16;
            constexpr int kMaxRowBand = 48;
            const int row_band = chooseRouterRowBandAVX2(d_model);
            const int n16 = d_model & ~15;
            const float *w0 = gate_fp32 + static_cast<size_t>(e_begin + 0) * d_model;
            const float *w1 = gate_fp32 + static_cast<size_t>(e_begin + 1) * d_model;
            const float *w2 = gate_fp32 + static_cast<size_t>(e_begin + 2) * d_model;
            const float *w3 = gate_fp32 + static_cast<size_t>(e_begin + 3) * d_model;

            alignas(32) float w_ev[kMaxSteps][4][8];
            alignas(32) float w_od[kMaxSteps][4][8];
            alignas(32) float a_acc[kMaxRowBand][4][8];
            alignas(32) float b_acc[kMaxRowBand][4][8];
            for (int r_begin = 0; r_begin < seq_len; r_begin += row_band)
            {
                const int rn = std::min(row_band, seq_len - r_begin);
                std::memset(a_acc, 0, static_cast<size_t>(rn) * 4u * 8u * sizeof(float));
                std::memset(b_acc, 0, static_cast<size_t>(rn) * 4u * 8u * sizeof(float));
                const float *const h_band = hidden + static_cast<size_t>(r_begin) * d_model;
                for (int k0 = 0; k0 < n16; k0 += kKSlice)
                {
                    const int kend = std::min(k0 + kKSlice, n16);
                    const int k_steps = (kend - k0) / 16;
                    for (int ks = 0; ks < k_steps; ++ks)
                    {
                        const int off = k0 + ks * 16;
                        _mm256_store_ps(w_ev[ks][0], _mm256_loadu_ps(w0 + off));
                        _mm256_store_ps(w_ev[ks][1], _mm256_loadu_ps(w1 + off));
                        _mm256_store_ps(w_ev[ks][2], _mm256_loadu_ps(w2 + off));
                        _mm256_store_ps(w_ev[ks][3], _mm256_loadu_ps(w3 + off));
                        _mm256_store_ps(w_od[ks][0], _mm256_loadu_ps(w0 + off + 8));
                        _mm256_store_ps(w_od[ks][1], _mm256_loadu_ps(w1 + off + 8));
                        _mm256_store_ps(w_od[ks][2], _mm256_loadu_ps(w2 + off + 8));
                        _mm256_store_ps(w_od[ks][3], _mm256_loadu_ps(w3 + off + 8));
                    }
                    int r = 0;
                    for (; r + 3 <= rn; r += 3)
                    {
                        const float *const rptr = h_band + static_cast<size_t>(r) * d_model + k0;
                        routerFP32Chain3x4SliceAVX2<3>(w_ev, rptr, static_cast<size_t>(d_model), k_steps, 0, a_acc + r);
                        routerFP32Chain3x4SliceAVX2<3>(w_od, rptr, static_cast<size_t>(d_model), k_steps, 8, b_acc + r);
                    }
                    const int rem = rn - r;
                    if (rem == 2)
                    {
                        const float *const rptr = h_band + static_cast<size_t>(r) * d_model + k0;
                        routerFP32Chain3x4SliceAVX2<2>(w_ev, rptr, static_cast<size_t>(d_model), k_steps, 0, a_acc + r);
                        routerFP32Chain3x4SliceAVX2<2>(w_od, rptr, static_cast<size_t>(d_model), k_steps, 8, b_acc + r);
                    }
                    else if (rem == 1)
                    {
                        const float *const rptr = h_band + static_cast<size_t>(r) * d_model + k0;
                        routerFP32Chain3x4SliceAVX2<1>(w_ev, rptr, static_cast<size_t>(d_model), k_steps, 0, a_acc + r);
                        routerFP32Chain3x4SliceAVX2<1>(w_od, rptr, static_cast<size_t>(d_model), k_steps, 8, b_acc + r);
                    }
                }
                for (int r = 0; r < rn; ++r)
                {
                    const float *const h_row = h_band + static_cast<size_t>(r) * d_model;
                    float *const dst = logits + static_cast<size_t>(r_begin + r) * num_experts + e_begin;
                    float v0 = foldRouterDotAVX2(_mm256_load_ps(a_acc[r][0]), _mm256_load_ps(b_acc[r][0]));
                    float v1 = foldRouterDotAVX2(_mm256_load_ps(a_acc[r][1]), _mm256_load_ps(b_acc[r][1]));
                    float v2 = foldRouterDotAVX2(_mm256_load_ps(a_acc[r][2]), _mm256_load_ps(b_acc[r][2]));
                    float v3 = foldRouterDotAVX2(_mm256_load_ps(a_acc[r][3]), _mm256_load_ps(b_acc[r][3]));
                    for (int tail = n16; tail < d_model; ++tail)
                    {
                        const float x = h_row[tail];
                        v0 += w0[tail] * x;
                        v1 += w1[tail] * x;
                        v2 += w2[tail] * x;
                        v3 += w3[tail] * x;
                    }
                    dst[0] = v0;
                    dst[1] = v1;
                    dst[2] = v2;
                    dst[3] = v3;
                }
            }
        }
#if defined(__AVX512F__)
        /** @brief Fold even/odd 16-lane chains bit-identically to serial AVX-512 primitives::vec_dot. */
        [[nodiscard, gnu::always_inline]] inline float foldRouterDotAVX512(__m512 low, __m512 high) noexcept
        {
            return _mm512_reduce_add_ps(_mm512_add_ps(low, high));
        }

        /**
         * @brief Zero-spill 5-row x 4-expert AVX-512 FP32 router microkernel (20 ZMM accumulators +
         *        5 activation regs + 1 weight reg = 26 ZMMs <= 32, 0 spills, 2.22 FMAs/load).
         *        Accumulates one K-slice of either the even-16 (`odd_offset == 0`) or odd-16
         *        (`odd_offset == 16`) chain, preserving exact 0-ULP parity with serial
         *        `primitives::vec_dot` on AVX-512.
         */
        template <int R>
        __attribute__((noinline)) void routerFP32Chain5x4SliceAVX512(
            const float (*w_panel)[4][16],
            const float *rows,
            size_t row_stride,
            int k_steps,
            int odd_offset,
            float (*acc)[4][16]) noexcept
        {
            static_assert(R >= 1 && R <= 5);
            const float *const r0 = rows + odd_offset;
            const float *const r1 = (R >= 2) ? (r0 + row_stride) : r0;
            const float *const r2 = (R >= 3) ? (r1 + row_stride) : r0;
            const float *const r3 = (R >= 4) ? (r2 + row_stride) : r0;
            const float *const r4 = (R >= 5) ? (r3 + row_stride) : r0;

            __m512 c00 = _mm512_load_ps(acc[0][0]), c01 = _mm512_load_ps(acc[0][1]);
            __m512 c02 = _mm512_load_ps(acc[0][2]), c03 = _mm512_load_ps(acc[0][3]);
            __m512 c10 = (R >= 2) ? _mm512_load_ps(acc[1][0]) : _mm512_setzero_ps();
            __m512 c11 = (R >= 2) ? _mm512_load_ps(acc[1][1]) : _mm512_setzero_ps();
            __m512 c12 = (R >= 2) ? _mm512_load_ps(acc[1][2]) : _mm512_setzero_ps();
            __m512 c13 = (R >= 2) ? _mm512_load_ps(acc[1][3]) : _mm512_setzero_ps();
            __m512 c20 = (R >= 3) ? _mm512_load_ps(acc[2][0]) : _mm512_setzero_ps();
            __m512 c21 = (R >= 3) ? _mm512_load_ps(acc[2][1]) : _mm512_setzero_ps();
            __m512 c22 = (R >= 3) ? _mm512_load_ps(acc[2][2]) : _mm512_setzero_ps();
            __m512 c23 = (R >= 3) ? _mm512_load_ps(acc[2][3]) : _mm512_setzero_ps();
            __m512 c30 = (R >= 4) ? _mm512_load_ps(acc[3][0]) : _mm512_setzero_ps();
            __m512 c31 = (R >= 4) ? _mm512_load_ps(acc[3][1]) : _mm512_setzero_ps();
            __m512 c32 = (R >= 4) ? _mm512_load_ps(acc[3][2]) : _mm512_setzero_ps();
            __m512 c33 = (R >= 4) ? _mm512_load_ps(acc[3][3]) : _mm512_setzero_ps();
            __m512 c40 = (R >= 5) ? _mm512_load_ps(acc[4][0]) : _mm512_setzero_ps();
            __m512 c41 = (R >= 5) ? _mm512_load_ps(acc[4][1]) : _mm512_setzero_ps();
            __m512 c42 = (R >= 5) ? _mm512_load_ps(acc[4][2]) : _mm512_setzero_ps();
            __m512 c43 = (R >= 5) ? _mm512_load_ps(acc[4][3]) : _mm512_setzero_ps();

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (int ks = 0; ks < k_steps; ++ks)
            {
                const int off = ks * 32;
                const __m512 x0 = _mm512_loadu_ps(r0 + off);
                const __m512 x1 = (R >= 2) ? _mm512_loadu_ps(r1 + off) : _mm512_setzero_ps();
                const __m512 x2 = (R >= 3) ? _mm512_loadu_ps(r2 + off) : _mm512_setzero_ps();
                const __m512 x3 = (R >= 4) ? _mm512_loadu_ps(r3 + off) : _mm512_setzero_ps();
                const __m512 x4 = (R >= 5) ? _mm512_loadu_ps(r4 + off) : _mm512_setzero_ps();

                __m512 w = _mm512_load_ps(w_panel[ks][0]);
                c00 = _mm512_fmadd_ps(w, x0, c00);
                if constexpr (R >= 2) c10 = _mm512_fmadd_ps(w, x1, c10);
                if constexpr (R >= 3) c20 = _mm512_fmadd_ps(w, x2, c20);
                if constexpr (R >= 4) c30 = _mm512_fmadd_ps(w, x3, c30);
                if constexpr (R >= 5) c40 = _mm512_fmadd_ps(w, x4, c40);

                w = _mm512_load_ps(w_panel[ks][1]);
                c01 = _mm512_fmadd_ps(w, x0, c01);
                if constexpr (R >= 2) c11 = _mm512_fmadd_ps(w, x1, c11);
                if constexpr (R >= 3) c21 = _mm512_fmadd_ps(w, x2, c21);
                if constexpr (R >= 4) c31 = _mm512_fmadd_ps(w, x3, c31);
                if constexpr (R >= 5) c41 = _mm512_fmadd_ps(w, x4, c41);

                w = _mm512_load_ps(w_panel[ks][2]);
                c02 = _mm512_fmadd_ps(w, x0, c02);
                if constexpr (R >= 2) c12 = _mm512_fmadd_ps(w, x1, c12);
                if constexpr (R >= 3) c22 = _mm512_fmadd_ps(w, x2, c22);
                if constexpr (R >= 4) c32 = _mm512_fmadd_ps(w, x3, c32);
                if constexpr (R >= 5) c42 = _mm512_fmadd_ps(w, x4, c42);

                w = _mm512_load_ps(w_panel[ks][3]);
                c03 = _mm512_fmadd_ps(w, x0, c03);
                if constexpr (R >= 2) c13 = _mm512_fmadd_ps(w, x1, c13);
                if constexpr (R >= 3) c23 = _mm512_fmadd_ps(w, x2, c23);
                if constexpr (R >= 4) c33 = _mm512_fmadd_ps(w, x3, c33);
                if constexpr (R >= 5) c43 = _mm512_fmadd_ps(w, x4, c43);
            }

            _mm512_store_ps(acc[0][0], c00); _mm512_store_ps(acc[0][1], c01);
            _mm512_store_ps(acc[0][2], c02); _mm512_store_ps(acc[0][3], c03);
            if constexpr (R >= 2)
            {
                _mm512_store_ps(acc[1][0], c10); _mm512_store_ps(acc[1][1], c11);
                _mm512_store_ps(acc[1][2], c12); _mm512_store_ps(acc[1][3], c13);
            }
            if constexpr (R >= 3)
            {
                _mm512_store_ps(acc[2][0], c20); _mm512_store_ps(acc[2][1], c21);
                _mm512_store_ps(acc[2][2], c22); _mm512_store_ps(acc[2][3], c23);
            }
            if constexpr (R >= 4)
            {
                _mm512_store_ps(acc[3][0], c30); _mm512_store_ps(acc[3][1], c31);
                _mm512_store_ps(acc[3][2], c32); _mm512_store_ps(acc[3][3], c33);
            }
            if constexpr (R >= 5)
            {
                _mm512_store_ps(acc[4][0], c40); _mm512_store_ps(acc[4][1], c41);
                _mm512_store_ps(acc[4][2], c42); _mm512_store_ps(acc[4][3], c43);
            }
        }

        /** @brief Derive runtime L1d/L2-resident `(row_band, k_steps)` for the 5x4 AVX-512 router.
         *  Keeps `w_ev+w_od` <= 25% of L1d, `a_acc+b_acc` <= 30% of L1d, and
         *  `hidden[row_band x d_model]` <= 50% of private L2 (rounded to a multiple of 5 rows).
         */
        [[nodiscard]] inline std::pair<int, int> chooseRouterTilingAVX512(int d_model) noexcept
        {
            static const std::pair<size_t, size_t> l1_l2 = []() noexcept -> std::pair<size_t, size_t> {
                const auto &obs = cpu_cache_observation();
                const size_t l1 = obs.private_l1d_bytes ? static_cast<size_t>(obs.private_l1d_bytes)
                                                        : static_cast<size_t>(cpu_l1_cache_size());
                const size_t l2 = obs.private_l2_bytes ? static_cast<size_t>(obs.private_l2_bytes)
                                                       : static_cast<size_t>(cpu_l2_cache_size());
                return {l1 > 0 ? l1 : size_t{32u * 1024u}, l2 > 0 ? l2 : size_t{512u * 1024u}};
            }();
            const int k_steps = std::clamp(
                static_cast<int>((l1_l2.first / 4u) / (4u * 16u * 2u * sizeof(float))), 8, 32);
            const size_t l1_acc_bytes = (l1_l2.first * 3u) / 10u;
            const int l1_rows = static_cast<int>(l1_acc_bytes / (4u * 16u * 2u * sizeof(float)));
            const size_t row_bytes = static_cast<size_t>(std::max(32, d_model)) * sizeof(float);
            const int l2_rows = static_cast<int>((l1_l2.second / 2u) / row_bytes);
            const int raw_rows = std::clamp(std::min(l1_rows, l2_rows), 10, 45);
            return {std::max(10, (raw_rows / 5) * 5), k_steps};
        }

        /** @brief L1d/L2-blocked 5x4 FP32 router pass for a 4-expert panel across one row band. */
        void routerFP32AllRows4ExpertsAVX512(
            const float *gate_fp32,
            const float *hidden,
            float *logits,
            int seq_len,
            int e_begin,
            int num_experts,
            int d_model) noexcept
        {
            constexpr int kMaxSteps = 32;
            constexpr int kMaxRowBand = 45;
            const auto [row_band, k_slice_steps] = chooseRouterTilingAVX512(d_model);
            const int k_slice = k_slice_steps * 32;
            const int n32 = d_model & ~31;
            const float *w0 = gate_fp32 + static_cast<size_t>(e_begin + 0) * d_model;
            const float *w1 = gate_fp32 + static_cast<size_t>(e_begin + 1) * d_model;
            const float *w2 = gate_fp32 + static_cast<size_t>(e_begin + 2) * d_model;
            const float *w3 = gate_fp32 + static_cast<size_t>(e_begin + 3) * d_model;

            alignas(64) float w_ev[kMaxSteps][4][16];
            alignas(64) float w_od[kMaxSteps][4][16];
            alignas(64) float a_acc[kMaxRowBand][4][16];
            alignas(64) float b_acc[kMaxRowBand][4][16];
            for (int r_begin = 0; r_begin < seq_len; r_begin += row_band)
            {
                const int rn = std::min(row_band, seq_len - r_begin);
                std::memset(a_acc, 0, static_cast<size_t>(rn) * 4u * 16u * sizeof(float));
                std::memset(b_acc, 0, static_cast<size_t>(rn) * 4u * 16u * sizeof(float));
                const float *const h_band = hidden + static_cast<size_t>(r_begin) * d_model;
                for (int k0 = 0; k0 < n32; k0 += k_slice)
                {
                    const int kend = std::min(k0 + k_slice, n32);
                    const int k_steps = (kend - k0) / 32;
                    for (int ks = 0; ks < k_steps; ++ks)
                    {
                        const int off = k0 + ks * 32;
                        _mm512_store_ps(w_ev[ks][0], _mm512_loadu_ps(w0 + off));
                        _mm512_store_ps(w_ev[ks][1], _mm512_loadu_ps(w1 + off));
                        _mm512_store_ps(w_ev[ks][2], _mm512_loadu_ps(w2 + off));
                        _mm512_store_ps(w_ev[ks][3], _mm512_loadu_ps(w3 + off));
                        _mm512_store_ps(w_od[ks][0], _mm512_loadu_ps(w0 + off + 16));
                        _mm512_store_ps(w_od[ks][1], _mm512_loadu_ps(w1 + off + 16));
                        _mm512_store_ps(w_od[ks][2], _mm512_loadu_ps(w2 + off + 16));
                        _mm512_store_ps(w_od[ks][3], _mm512_loadu_ps(w3 + off + 16));
                    }
                    int r = 0;
                    for (; r + 5 <= rn; r += 5)
                    {
                        const float *const rptr = h_band + static_cast<size_t>(r) * d_model + k0;
                        routerFP32Chain5x4SliceAVX512<5>(w_ev, rptr, static_cast<size_t>(d_model), k_steps, 0, a_acc + r);
                        routerFP32Chain5x4SliceAVX512<5>(w_od, rptr, static_cast<size_t>(d_model), k_steps, 16, b_acc + r);
                    }
                    const int rem = rn - r;
                    if (rem == 4)
                    {
                        const float *const rptr = h_band + static_cast<size_t>(r) * d_model + k0;
                        routerFP32Chain5x4SliceAVX512<4>(w_ev, rptr, static_cast<size_t>(d_model), k_steps, 0, a_acc + r);
                        routerFP32Chain5x4SliceAVX512<4>(w_od, rptr, static_cast<size_t>(d_model), k_steps, 16, b_acc + r);
                    }
                    else if (rem == 3)
                    {
                        const float *const rptr = h_band + static_cast<size_t>(r) * d_model + k0;
                        routerFP32Chain5x4SliceAVX512<3>(w_ev, rptr, static_cast<size_t>(d_model), k_steps, 0, a_acc + r);
                        routerFP32Chain5x4SliceAVX512<3>(w_od, rptr, static_cast<size_t>(d_model), k_steps, 16, b_acc + r);
                    }
                    else if (rem == 2)
                    {
                        const float *const rptr = h_band + static_cast<size_t>(r) * d_model + k0;
                        routerFP32Chain5x4SliceAVX512<2>(w_ev, rptr, static_cast<size_t>(d_model), k_steps, 0, a_acc + r);
                        routerFP32Chain5x4SliceAVX512<2>(w_od, rptr, static_cast<size_t>(d_model), k_steps, 16, b_acc + r);
                    }
                    else if (rem == 1)
                    {
                        const float *const rptr = h_band + static_cast<size_t>(r) * d_model + k0;
                        routerFP32Chain5x4SliceAVX512<1>(w_ev, rptr, static_cast<size_t>(d_model), k_steps, 0, a_acc + r);
                        routerFP32Chain5x4SliceAVX512<1>(w_od, rptr, static_cast<size_t>(d_model), k_steps, 16, b_acc + r);
                    }
                }
                for (int r = 0; r < rn; ++r)
                {
                    const float *const h_row = h_band + static_cast<size_t>(r) * d_model;
                    float *const dst = logits + static_cast<size_t>(r_begin + r) * num_experts + e_begin;
                    float v0 = foldRouterDotAVX512(_mm512_load_ps(a_acc[r][0]), _mm512_load_ps(b_acc[r][0]));
                    float v1 = foldRouterDotAVX512(_mm512_load_ps(a_acc[r][1]), _mm512_load_ps(b_acc[r][1]));
                    float v2 = foldRouterDotAVX512(_mm512_load_ps(a_acc[r][2]), _mm512_load_ps(b_acc[r][2]));
                    float v3 = foldRouterDotAVX512(_mm512_load_ps(a_acc[r][3]), _mm512_load_ps(b_acc[r][3]));
                    for (int tail = n32; tail < d_model; ++tail)
                    {
                        const float x = h_row[tail];
                        v0 += w0[tail] * x;
                        v1 += w1[tail] * x;
                        v2 += w2[tail] * x;
                        v3 += w3[tail] * x;
                    }
                    dst[0] = v0;
                    dst[1] = v1;
                    dst[2] = v2;
                    dst[3] = v3;
                }
            }
        }
#endif
#endif

        /** @brief Publish one complete CPU epoch-operation diagnostic. */
        void writeOverlayEpochStatus(
            DeviceMoEOverlayEpochStatus *status,
            DeviceMoEOverlayEpochOperation operation,
            DeviceMoEOverlayEpochStatusCode code,
            std::uint64_t epoch = 0u,
            std::uint64_t selector = 0u,
            std::uint32_t bank = kDeviceMoEOverlayInvalidBank,
            DeviceMoEOverlayEpochBankState state =
                DeviceMoEOverlayEpochBankState::Empty) noexcept
        {
            if (!status)
                return;
            *status = {
                .epoch = epoch,
                .selector = selector,
                .operation = static_cast<std::uint32_t>(operation),
                .code = static_cast<std::uint32_t>(code),
                .bank = bank,
                .observed_state = static_cast<std::uint32_t>(state),
            };
        }

        /** @return Current CPU selector reconstructed from atomic protocol reads. */
        std::uint64_t currentOverlaySelector(
            const MoEOverlayDeviceEpochProtocol &protocol) noexcept
        {
            const std::uint64_t generation =
                protocol.publicationGeneration();
            const std::uint32_t bank = protocol.publishedBank();
            if (generation == 0u || bank >= kDeviceMoEOverlayEpochBankCount)
                return 0u;
            return deviceMoEOverlayEpochSelector(generation, bank);
        }

        /** @return Bank retaining @p epoch in the authoritative CPU control block. */
        std::uint32_t overlayBankForEpoch(
            const MoEOverlayDeviceEpochProtocol &protocol,
            std::uint64_t epoch) noexcept
        {
            for (std::uint32_t bank = 0u;
                 bank < kDeviceMoEOverlayEpochBankCount;
                 ++bank)
            {
                if (protocol.bankEpoch(bank) == epoch)
                    return bank;
            }
            return kDeviceMoEOverlayInvalidBank;
        }

        /**
         * @brief CPU oracle for the node-local continuation admission barrier.
         *
         * The caller owns one extra `acquisitions_in_flight` guard for the whole
         * operation. This mirrors CUDA/HIP exactly: every participant protects
         * its local retiring bank before publishing arrival, then the immutable
         * publisher freezes the live topology admission once for all siblings.
         */
        bool resolveSynchronizedAdmission(
            const std::uint64_t *external_admission_epoch,
            DeviceMoEOverlayEpochAdmissionBarrierBinding barrier,
            std::uint64_t *required_epoch,
            std::uint64_t finite_epoch = 0u) noexcept
        {
            if (!external_admission_epoch || !barrier.record ||
                !required_epoch)
            {
                return false;
            }
            auto &record = *barrier.record;
            const std::uint32_t participant = barrier.participant_id;
            const std::uint32_t publisher = record.publisher_participant_id;
            const auto lane = record.memberIndex(participant, barrier.storage_bytes);
            auto *const arrivals = record.arrivals(barrier.storage_bytes);
            if (!arrivals || lane == UINT32_MAX ||
                record.memberIndex(publisher, barrier.storage_bytes) == UINT32_MAX)
            {
                return false;
            }

            auto own_arrival = std::atomic_ref<std::uint64_t>(
                arrivals[lane]);
            const std::uint64_t previous = own_arrival.load(
                std::memory_order_acquire);
            if (previous == std::numeric_limits<std::uint64_t>::max())
                return false;
            const std::uint64_t sequence = previous + 1u;
            own_arrival.store(sequence, std::memory_order_release);

            auto publication = std::atomic_ref<std::uint64_t>(
                record.publication_sequence);
            if (participant == publisher)
            {
                for (std::uint32_t member = 0u;
                     member < record.member_count;
                     ++member)
                {
                    auto arrival = std::atomic_ref<std::uint64_t>(
                        arrivals[member]);
                    while (arrival.load(std::memory_order_acquire) < sequence)
                        std::this_thread::yield();
                }

                const std::uint64_t published = publication.load(
                    std::memory_order_acquire);
                if (published ==
                        std::numeric_limits<std::uint64_t>::max() ||
                    published + 1u != sequence)
                {
                    if (published < sequence)
                    {
                        std::atomic_ref<std::uint64_t>(record.epoch).store(
                            0u, std::memory_order_release);
                        publication.store(
                            sequence, std::memory_order_release);
                    }
                    return false;
                }
                const std::uint64_t frozen = finite_epoch ? finite_epoch :
                    std::atomic_ref<std::uint64_t>(
                        *const_cast<std::uint64_t *>(
                            external_admission_epoch))
                        .load(std::memory_order_acquire);
                std::atomic_ref<std::uint64_t>(record.epoch).store(
                    frozen, std::memory_order_release);
                publication.store(sequence, std::memory_order_release);
            }
            else
            {
                std::uint64_t published = publication.load(
                    std::memory_order_acquire);
                while (published < sequence)
                {
                    std::this_thread::yield();
                    published = publication.load(std::memory_order_acquire);
                }
                if (published != sequence)
                    return false;
            }

            *required_epoch = std::atomic_ref<std::uint64_t>(record.epoch).load(
                std::memory_order_acquire);
            return *required_epoch != 0u;
        }
    } // namespace

    bool CPUMoEKernel::runMoEOverlayEpochParentAction(
        const MoEKernelLaunchContext &launch,DeviceMoEOverlayEpochControl *control,
        DeviceMoEOverlayEpochStatus *status,DeviceMoEOverlayEpochParentAction action)
    {
        (void)launch;
        if(!control || !status || !control->finite_parent)return false;
        MoEOverlayDeviceEpochProtocol protocol(*control);
        const bool success=action==DeviceMoEOverlayEpochParentAction::Arm
            ?protocol.armFiniteParent(*control->finite_parent)
            :action==DeviceMoEOverlayEpochParentAction::Close && protocol.closeFiniteParent(*control->finite_parent);
        writeOverlayEpochStatus(status,
            action==DeviceMoEOverlayEpochParentAction::Arm?DeviceMoEOverlayEpochOperation::ArmFiniteParent:
                DeviceMoEOverlayEpochOperation::CloseFiniteParent,
            success?DeviceMoEOverlayEpochStatusCode::Success:DeviceMoEOverlayEpochStatusCode::InvalidControl);
        return success;
    }

    bool CPUMoEKernel::acquireMoEOverlayEpoch(
        const MoEKernelLaunchContext &launch,
        DeviceMoEOverlayEpochControl *control,
        DeviceMoEOverlayEpochTicket *ticket,
        DeviceMoEOverlayEpochStatus *status,
        const std::uint64_t *external_admission_epoch,
        DeviceMoEOverlayEpochAdmissionBarrierBinding admission_barrier,
        MoEOverlayPeerPlacementEpochBinding peer_placement_epoch)
    {

        (void)launch;
        if(!status)return false;
        if(!control || peer_placement_epoch.valid()) {
            writeOverlayEpochStatus(status,DeviceMoEOverlayEpochOperation::Acquire,DeviceMoEOverlayEpochStatusCode::InvalidControl);
            return true;
        }
        if(!ticket || ticket->epoch || ticket->selector || ticket->parent_generation) {
            writeOverlayEpochStatus(status,DeviceMoEOverlayEpochOperation::Acquire,DeviceMoEOverlayEpochStatusCode::InvalidTicket);
            return true;
        }
        MoEOverlayDeviceEpochProtocol protocol(*control);
        auto *const parent=control->finite_parent;
        const bool synchronized=admission_barrier.record!=nullptr;
        const bool guarded=synchronized || parent!=nullptr;
        auto guard=std::atomic_ref<std::uint64_t>(control->acquisitions_in_flight);
        if(guarded)guard.fetch_add(1u);
        using ParentState=DeviceMoEOverlayEpochParentState;
        const auto parent_state=parent?std::atomic_ref<std::uint32_t>(parent->state).load():static_cast<std::uint32_t>(ParentState::Idle);
        const bool finite=parent_state!=static_cast<std::uint32_t>(ParentState::Idle);
        bool valid=!parent || (parent->control==control && parent->version==kDeviceMoEOverlayEpochParentVersion &&
            (!finite || parent_state==static_cast<std::uint32_t>(ParentState::Armed) || parent_state==static_cast<std::uint32_t>(ParentState::Active)));
        const auto finite_epoch=parent_state==static_cast<std::uint32_t>(ParentState::Active)?parent->ticket.epoch:0u;
        if(parent_state==static_cast<std::uint32_t>(ParentState::Active) &&
            (!parent->ticket.valid() || parent->ticket.parent_generation))valid=false;
        std::uint64_t admitted_epoch=finite_epoch;
        if(synchronized)valid=valid && resolveSynchronizedAdmission(external_admission_epoch,admission_barrier,&admitted_epoch,finite_epoch);
        else if(!admission_barrier.empty())valid=false;
        else if(!finite_epoch && external_admission_epoch)
            admitted_epoch=std::atomic_ref<std::uint64_t>(*const_cast<std::uint64_t*>(external_admission_epoch)).load(std::memory_order_acquire);
        const auto acquired=valid ? (finite?protocol.tryAcquireFiniteChild(*parent,admitted_epoch):protocol.tryAcquireAdmitted(admitted_epoch)):std::nullopt;
        if(guarded)guard.fetch_sub(1u);
        if(!acquired) {
            writeOverlayEpochStatus(status,DeviceMoEOverlayEpochOperation::Acquire,DeviceMoEOverlayEpochStatusCode::InvalidControl,
                admitted_epoch,0u,kDeviceMoEOverlayInvalidBank,DeviceMoEOverlayEpochBankState::Empty);
            return true;
        }
        *ticket=*acquired;
        writeOverlayEpochStatus(status,DeviceMoEOverlayEpochOperation::Acquire,DeviceMoEOverlayEpochStatusCode::Success,
            ticket->epoch,ticket->selector,ticket->bank(),protocol.bankState(ticket->bank()));
        return true;
    }

    bool CPUMoEKernel::releaseMoEOverlayEpoch(
        const MoEKernelLaunchContext &launch,
        DeviceMoEOverlayEpochControl *control,
        DeviceMoEOverlayEpochTicket *ticket,
        DeviceMoEOverlayEpochStatus *status)
    {
        (void)launch;
        if (!status)
            return false;
        if (!control)
        {
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::Release,
                DeviceMoEOverlayEpochStatusCode::InvalidControl);
            return true;
        }
        if (!ticket || !ticket->valid())
        {
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::Release,
                DeviceMoEOverlayEpochStatusCode::InvalidTicket);
            return true;
        }

        MoEOverlayDeviceEpochProtocol protocol(*control);
        const DeviceMoEOverlayEpochTicket released = *ticket;
        const bool released_reader = released.parent_generation
            ? control->finite_parent && protocol.releaseFiniteChild(*control->finite_parent,*ticket)
            : protocol.release(released);
        if (released_reader)
            *ticket = {};
        writeOverlayEpochStatus(
            status,
            DeviceMoEOverlayEpochOperation::Release,
            released_reader
                ? DeviceMoEOverlayEpochStatusCode::Success
                : DeviceMoEOverlayEpochStatusCode::ReaderUnderflow,
            released.epoch,
            released.selector,
            released.bank(),
            protocol.bankState(released.bank()));
        return true;
    }

    bool CPUMoEKernel::reserveMoEOverlayEpochCandidate(
        const MoEKernelLaunchContext &launch,
        DeviceMoEOverlayEpochControl *control,
        const std::uint64_t *candidate_epoch,
        DeviceMoEOverlayEpochStatus *status)
    {
        (void)launch;
        if (!status)
            return false;
        if (!control)
        {
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::ReserveCandidate,
                DeviceMoEOverlayEpochStatusCode::InvalidControl);
            return true;
        }
        if (!candidate_epoch || *candidate_epoch == 0u)
        {
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::ReserveCandidate,
                DeviceMoEOverlayEpochStatusCode::InvalidArgument);
            return true;
        }

        MoEOverlayDeviceEpochProtocol protocol(*control);
        try
        {
            const std::uint32_t reusable_bank =
                1u - protocol.publishedBank();
            if (protocol.bankState(reusable_bank) ==
                DeviceMoEOverlayEpochBankState::Retiring)
            {
                /* Match the GPU captured reserve contract: a later maintenance
                 * poll reclaims the predecessor itself after all readers and
                 * delayed admissions drain. */
                (void)protocol.tryRetire(
                    protocol.bankEpoch(reusable_bank));
            }
            const auto bank = protocol.reserveCandidate(*candidate_epoch);
            const auto code = bank.has_value()
                                  ? DeviceMoEOverlayEpochStatusCode::Success
                                  : DeviceMoEOverlayEpochStatusCode::Busy;
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::ReserveCandidate,
                code,
                *candidate_epoch,
                currentOverlaySelector(protocol),
                bank.value_or(kDeviceMoEOverlayInvalidBank),
                bank.has_value()
                    ? protocol.bankState(*bank)
                    : DeviceMoEOverlayEpochBankState::Empty);
        }
        catch (const std::invalid_argument &)
        {
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::ReserveCandidate,
                DeviceMoEOverlayEpochStatusCode::InvalidArgument,
                *candidate_epoch,
                currentOverlaySelector(protocol));
        }
        catch (const std::logic_error &)
        {
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::ReserveCandidate,
                DeviceMoEOverlayEpochStatusCode::InvalidControl,
                *candidate_epoch,
                currentOverlaySelector(protocol));
        }
        return true;
    }

    bool CPUMoEKernel::markMoEOverlayEpochCandidateReady(
        const MoEKernelLaunchContext &launch,
        DeviceMoEOverlayEpochControl *control,
        const std::uint64_t *candidate_epoch,
        DeviceMoEOverlayEpochStatus *status)
    {
        (void)launch;
        if (!status)
            return false;
        if (!control || !candidate_epoch || *candidate_epoch == 0u)
        {
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::MarkCandidateReady,
                control
                    ? DeviceMoEOverlayEpochStatusCode::InvalidArgument
                    : DeviceMoEOverlayEpochStatusCode::InvalidControl);
            return true;
        }

        MoEOverlayDeviceEpochProtocol protocol(*control);
        const std::uint32_t bank =
            overlayBankForEpoch(protocol, *candidate_epoch);
        try
        {
            protocol.markCandidateReady(*candidate_epoch);
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::MarkCandidateReady,
                DeviceMoEOverlayEpochStatusCode::Success,
                *candidate_epoch,
                currentOverlaySelector(protocol),
                bank,
                protocol.bankState(bank));
        }
        catch (const std::logic_error &)
        {
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::MarkCandidateReady,
                DeviceMoEOverlayEpochStatusCode::NotReady,
                *candidate_epoch,
                currentOverlaySelector(protocol),
                bank,
                protocol.bankState(bank));
        }
        return true;
    }

    bool CPUMoEKernel::publishMoEOverlayEpochCandidate(
        const MoEKernelLaunchContext &launch,
        DeviceMoEOverlayEpochControl *control,
        const std::uint64_t *candidate_epoch,
        DeviceMoEOverlayEpochStatus *status)
    {
        (void)launch;
        if (!status)
            return false;
        if (!control || !candidate_epoch || *candidate_epoch == 0u)
        {
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::PublishCandidate,
                control
                    ? DeviceMoEOverlayEpochStatusCode::InvalidArgument
                    : DeviceMoEOverlayEpochStatusCode::InvalidControl);
            return true;
        }

        MoEOverlayDeviceEpochProtocol protocol(*control);
        const std::uint32_t bank =
            overlayBankForEpoch(protocol, *candidate_epoch);
        try
        {
            const auto publication =
                protocol.publishReadyCandidate(*candidate_epoch);
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::PublishCandidate,
                DeviceMoEOverlayEpochStatusCode::Success,
                publication.published_epoch,
                deviceMoEOverlayEpochSelector(
                    publication.generation,
                    publication.published_bank),
                publication.published_bank,
                protocol.bankState(publication.published_bank));
        }
        catch (const std::logic_error &)
        {
            const bool generation_exhausted =
                protocol.publicationGeneration() ==
                (std::numeric_limits<std::uint64_t>::max() >> 1u);
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::PublishCandidate,
                generation_exhausted
                    ? DeviceMoEOverlayEpochStatusCode::GenerationOverflow
                    : DeviceMoEOverlayEpochStatusCode::NotReady,
                *candidate_epoch,
                currentOverlaySelector(protocol),
                bank,
                protocol.bankState(bank));
        }
        return true;
    }

    bool CPUMoEKernel::abortMoEOverlayEpochCandidate(
        const MoEKernelLaunchContext &launch,
        DeviceMoEOverlayEpochControl *control,
        const std::uint64_t *candidate_epoch,
        DeviceMoEOverlayEpochStatus *status)
    {
        (void)launch;
        if (!status)
            return false;
        if (!control || !candidate_epoch || *candidate_epoch == 0u)
        {
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::AbortCandidate,
                control
                    ? DeviceMoEOverlayEpochStatusCode::InvalidArgument
                    : DeviceMoEOverlayEpochStatusCode::InvalidControl);
            return true;
        }

        MoEOverlayDeviceEpochProtocol protocol(*control);
        const std::uint32_t bank =
            overlayBankForEpoch(protocol, *candidate_epoch);
        const bool aborted = protocol.abortCandidate(*candidate_epoch);
        writeOverlayEpochStatus(
            status,
            DeviceMoEOverlayEpochOperation::AbortCandidate,
            aborted
                ? DeviceMoEOverlayEpochStatusCode::Success
                : DeviceMoEOverlayEpochStatusCode::NotReady,
            *candidate_epoch,
            currentOverlaySelector(protocol),
            bank,
            protocol.bankState(bank));
        return true;
    }

    bool CPUMoEKernel::retireMoEOverlayEpoch(
        const MoEKernelLaunchContext &launch,
        DeviceMoEOverlayEpochControl *control,
        const std::uint64_t *retiring_epoch,
        DeviceMoEOverlayEpochStatus *status)
    {
        (void)launch;
        if (!status)
            return false;
        if (!control || !retiring_epoch || *retiring_epoch == 0u)
        {
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::Retire,
                control
                    ? DeviceMoEOverlayEpochStatusCode::InvalidArgument
                    : DeviceMoEOverlayEpochStatusCode::InvalidControl);
            return true;
        }

        MoEOverlayDeviceEpochProtocol protocol(*control);
        const std::uint32_t bank =
            overlayBankForEpoch(protocol, *retiring_epoch);
        try
        {
            const bool retired = protocol.tryRetire(*retiring_epoch);
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::Retire,
                retired
                    ? DeviceMoEOverlayEpochStatusCode::Success
                    : DeviceMoEOverlayEpochStatusCode::Busy,
                *retiring_epoch,
                currentOverlaySelector(protocol),
                bank,
                protocol.bankState(bank));
        }
        catch (const std::logic_error &)
        {
            writeOverlayEpochStatus(
                status,
                DeviceMoEOverlayEpochOperation::Retire,
                DeviceMoEOverlayEpochStatusCode::NotReady,
                *retiring_epoch,
                currentOverlaySelector(protocol),
                bank,
                protocol.bankState(bank));
        }
        return true;
    }

    void CPUMoEKernel::invalidateRouterQ8HiddenPublication() noexcept
    {
        router_q8_hidden_source_ = nullptr;
        router_q8_hidden_rows_ = 0;
        router_q8_hidden_d_model_ = 0;
        router_q8_hidden_valid_ = false;
    }

    bool CPUMoEKernel::publishRouterQ8Hidden(
        const float *source,
        int rows,
        int d_model)
    {
        OMP_SINGLE([&]() {
            invalidateRouterQ8HiddenPublication();
        });
        if (!source || rows < 1 || d_model <= 0)
            return false;

        const int blocks_per_row = (d_model + Q8_1Block::BLOCK_SIZE - 1) /
                                   Q8_1Block::BLOCK_SIZE;
        const size_t required_blocks = static_cast<size_t>(rows) * static_cast<size_t>(blocks_per_row);
        if (!router_q8_hidden_ || required_blocks > router_q8_hidden_->size())
            throw std::logic_error("CPU router publication requires a sufficient declared physical root");

        if (!quantizeRouterQ8Rows(
                source,
                rows,
                d_model,
                /*source_row_indices=*/nullptr,
                rows,
                router_q8_hidden_->data(),
                router_q8_hidden_->size()))
        {
            return false;
        }

        OMP_SINGLE([&]() {
            router_q8_hidden_source_ = source;
            router_q8_hidden_rows_ = rows;
            router_q8_hidden_d_model_ = d_model;
            router_q8_hidden_valid_ = true;
            if (PerfStatsCollector::isDomainEnabled("kernel"))
                PerfStatsCollector::addCounter(
                    "kernel",
                    "cpu_moe_router_q8_hidden_publication_calls",
                    1.0,
                    "moe",
                    "cpu",
                    {{"rows", std::to_string(rows)},
                     {"d_model", std::to_string(d_model)}});
        });
        return true;
    }

    bool CPUMoEKernel::quantizeRouterQ8Rows(
        const float *source,
        int source_rows,
        int d_model,
        const int *source_row_indices,
        int output_rows,
        Q8_1Block *destination,
        size_t destination_blocks)
    {
        if (!source || source_rows < 1 || d_model <= 0 ||
            output_rows < 1 || !destination)
        {
            return false;
        }

        const int blocks_per_row =
            (d_model + Q8_1Block::BLOCK_SIZE - 1) /
            Q8_1Block::BLOCK_SIZE;
        if (static_cast<size_t>(output_rows) >
            std::numeric_limits<size_t>::max() /
                static_cast<size_t>(blocks_per_row))
        {
            return false;
        }
        const size_t required_blocks =
            static_cast<size_t>(output_rows) *
            static_cast<size_t>(blocks_per_row);
        if (required_blocks > destination_blocks)
            return false;
        if (source_row_indices)
        {
            for (int output_row = 0; output_row < output_rows; ++output_row)
            {
                const int source_row = source_row_indices[output_row];
                if (source_row < 0 || source_row >= source_rows)
                    return false;
            }
        }

        /*
         * Every row is arithmetically independent, so distributing complete
         * rows cannot change a Q8_1 byte. Opening a team is a team-wide cost,
         * not a cost charged once per useful worker. Requiring 64 KiB per
         * worker kept a twenty-row verifier publication serial even though
         * the production-entrypoint benchmark measures roughly 42 us serial
         * versus 12 us parallel. Keep tiny publications serial and amortize
         * the launch over total active input bytes, never reserved capacity.
         * The threshold is independent of model, codebook and MTP depth.
         */
        const bool rows_are_block_aligned = (d_model % Q8_1Block::BLOCK_SIZE) == 0;
        auto quantize_row = [&](int output_row)
        {
            const int source_row = source_row_indices
                                       ? source_row_indices[output_row]
                                       : output_row;
            const float *row_source =
                source + static_cast<size_t>(source_row) *
                             static_cast<size_t>(d_model);
            Q8_1Block *row_q8 =
                destination +
                static_cast<size_t>(output_row) *
                    static_cast<size_t>(blocks_per_row);
            int block = 0;
#if defined(__AVX512F__)
            if (rows_are_block_aligned)
            {
                for (; block + 1 < blocks_per_row; block += 2)
                {
                    cpu::gpu_aligned_expert_q8::quantizeTwoBlocks(
                        row_source + static_cast<size_t>(block) * Q8_1Block::BLOCK_SIZE,
                        row_q8[block],
                        row_q8[block + 1]);
                }
            }
#endif
            for (; block < blocks_per_row; ++block)
            {
                const int block_start = block * Q8_1Block::BLOCK_SIZE;
                cpu::gpu_aligned_expert_q8::quantizeBlock(
                    row_source + block_start,
                    row_q8[block],
                    std::min(
                        static_cast<int>(Q8_1Block::BLOCK_SIZE),
                        d_model - block_start));
            }
        };

        constexpr size_t kMinimumValuesForTeam = 16384u;
        const int useful_workers =
            std::min(output_rows, omp_get_max_threads());
        const size_t total_values =
            static_cast<size_t>(output_rows) * static_cast<size_t>(d_model);
        const bool use_parallel_rows = useful_workers > 1 &&
                                       total_values >= kMinimumValuesForTeam;
        const bool observe_workers = PerfStatsCollector::isDomainEnabled("kernel");
        const auto publish_worker_rows = [&](int completed_rows)
        {
            if (observe_workers && completed_rows > 0)
                PerfStatsCollector::addCounter(
                    "kernel", "cpu_moe_router_q8_worker_rows",
                    completed_rows, "moe", "cpu",
                    {{"rows", std::to_string(output_rows)},
                     {"d_model", std::to_string(d_model)},
                     {"worker", std::to_string(omp_get_thread_num())},
                     {"workers", std::to_string(omp_get_num_threads())},
                     {"layout", source_row_indices ? "indexed" : "contiguous"}});
        };
        if (use_parallel_rows)
        {
            auto quantize_rows = [&]()
            {
                int completed_rows = 0;
#pragma omp for schedule(static)
                for (int row = 0; row < output_rows; ++row)
                {
                    quantize_row(row);
                    ++completed_rows;
                }
                publish_worker_rows(completed_rows);
            };
            OMP_WORKSHARE_REGION(quantize_rows);
        }
        else
        {
            for (int row = 0; row < output_rows; ++row)
                quantize_row(row);
            publish_worker_rows(output_rows);
        }
        return true;
    }

    bool CPUMoEKernel::unpackExactQ8WireToQ81Rows(
        const float *source,
        int source_rows,
        int d_model,
        const int *source_row_indices,
        int output_rows,
        Q8_1Block *destination,
        size_t destination_blocks)
    {
        if (!source || source_rows < 1 || d_model <= 0 ||
            (d_model % Q8_1Block::BLOCK_SIZE) != 0 ||
            output_rows < 1 || !destination)
        {
            return false;
        }

        const int blocks_per_row = d_model / Q8_1Block::BLOCK_SIZE;
        if (static_cast<size_t>(output_rows) >
            std::numeric_limits<size_t>::max() /
                static_cast<size_t>(blocks_per_row))
        {
            return false;
        }
        const size_t required_blocks =
            static_cast<size_t>(output_rows) *
            static_cast<size_t>(blocks_per_row);
        if (required_blocks > destination_blocks)
            return false;
        if (source_row_indices)
        {
            for (int output_row = 0; output_row < output_rows; ++output_row)
            {
                const int source_row = source_row_indices[output_row];
                if (source_row < 0 || source_row >= source_rows)
                    return false;
            }
        }

        auto unpack_row = [&](int output_row)
        {
            const int source_row = source_row_indices
                                       ? source_row_indices[output_row]
                                       : output_row;
            const auto *row_bytes = reinterpret_cast<const uint8_t *>(
                source + static_cast<size_t>(source_row) *
                             static_cast<size_t>(d_model));
            const auto *src_qs = reinterpret_cast<const int8_t *>(row_bytes);
            const auto *src_scales = reinterpret_cast<const float *>(
                row_bytes + static_cast<size_t>(d_model));
            Q8_1Block *row_q8 =
                destination +
                static_cast<size_t>(output_row) *
                    static_cast<size_t>(blocks_per_row);

#if defined(__AVX2__)
            if (cpu_supports_avx2())
            {
                const __m256i sign_bias = _mm256_set1_epi8(static_cast<char>(0x80));
                const __m256i zero = _mm256_setzero_si256();
                for (int b = 0; b < blocks_per_row; ++b)
                {
                    Q8_1Block &dst = row_q8[b];
                    dst.d = canonicalPreparedHalfBits(src_scales[b]);
                    const __m256i qv = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(src_qs + static_cast<size_t>(b) * 32u));
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst.qs), qv);
                    // Map signed int8 [-128,127] -> unsigned [0,255] via XOR 0x80, sum 32 bytes via psadbw, subtract 32*128.
                    const __m256i biased = _mm256_xor_si256(qv, sign_bias);
                    const __m256i sad = _mm256_sad_epu8(biased, zero);
                    const __m128i lo = _mm256_castsi256_si128(sad);
                    const __m128i hi = _mm256_extracti128_si256(sad, 1);
                    const __m128i sum2 = _mm_add_epi64(lo, hi);
                    const int64_t total_u8 =
                        _mm_cvtsi128_si64(sum2) +
                        _mm_cvtsi128_si64(_mm_srli_si128(sum2, 8));
                    dst.sum_qs = static_cast<int16_t>(total_u8 - 4096);
                }
                return;
            }
#elif defined(__ARM_NEON) || defined(__aarch64__)
            for (int b = 0; b < blocks_per_row; ++b)
            {
                Q8_1Block &dst = row_q8[b];
                dst.d = canonicalPreparedHalfBits(src_scales[b]);
                const int8_t *bq = src_qs + static_cast<size_t>(b) * 32u;
                const int8x16_t v0 = vld1q_s8(bq);
                const int8x16_t v1 = vld1q_s8(bq + 16);
                vst1q_s8(dst.qs, v0);
                vst1q_s8(dst.qs + 16, v1);
                const int16x8_t p0 = vpaddlq_s8(v0);
                const int16x8_t p1 = vpaddlq_s8(v1);
                const int16x8_t p = vaddq_s16(p0, p1);
                dst.sum_qs = static_cast<int16_t>(vaddvq_s16(p));
            }
            return;
#endif
            for (int b = 0; b < blocks_per_row; ++b)
            {
                Q8_1Block &dst = row_q8[b];
                dst.d = canonicalPreparedHalfBits(src_scales[b]);
                const int8_t *bq = src_qs + static_cast<size_t>(b) * 32u;
                std::memcpy(dst.qs, bq, 32u);
                int32_t s = 0;
                for (int i = 0; i < 32; ++i)
                    s += static_cast<int32_t>(bq[i]);
                dst.sum_qs = static_cast<int16_t>(s);
            }
        };

        constexpr size_t kMinimumValuesForTeam = 16384u;
        const int useful_workers = std::min(output_rows, omp_get_max_threads());
        const size_t total_values =
            static_cast<size_t>(output_rows) * static_cast<size_t>(d_model);
        if (useful_workers > 1 && total_values >= kMinimumValuesForTeam)
        {
            auto unpack_rows = [&]()
            {
#pragma omp for schedule(static)
                for (int row = 0; row < output_rows; ++row)
                    unpack_row(row);
            };
            OMP_WORKSHARE_REGION(unpack_rows);
        }
        else
        {
            for (int row = 0; row < output_rows; ++row)
                unpack_row(row);
        }
        return true;
    }

    const Q8_1Block *CPUMoEKernel::publishedRouterQ8Hidden(
        const float *source,
        int rows,
        int d_model) const noexcept
    {
        if (!router_q8_hidden_valid_ ||
            !source ||
            router_q8_hidden_source_ != source ||
            rows <= 0 ||
            router_q8_hidden_rows_ < rows ||
            d_model <= 0 ||
            router_q8_hidden_d_model_ != d_model ||
            (!router_q8_hidden_ || router_q8_hidden_->empty()))
        {
            return nullptr;
        }
        return router_q8_hidden_->data();
    }

    bool CPUMoEKernel::publishTransportedRouterQ8Hidden(
        const float *source,
        int rows,
        int d_model)
    {
        return publishRouterQ8Hidden(source, rows, d_model);
    }

    bool CPUMoEKernel::publishTransportedExactQ8RouterHidden(
        const float *source,
        int rows,
        int d_model)
    {
        invalidateRouterQ8HiddenPublication();
        if (!source || rows < 1 || d_model <= 0 ||
            (d_model % Q8_1Block::BLOCK_SIZE) != 0)
        {
            return false;
        }

        const int blocks_per_row = d_model / Q8_1Block::BLOCK_SIZE;
        const size_t required_blocks =
            static_cast<size_t>(rows) * static_cast<size_t>(blocks_per_row);
        if (!router_q8_hidden_ || required_blocks > router_q8_hidden_->size())
            throw std::logic_error("CPU router publication requires a sufficient declared physical root");

        if (!unpackExactQ8WireToQ81Rows(
                source,
                rows,
                d_model,
                /*source_row_indices=*/nullptr,
                rows,
                router_q8_hidden_->data(),
                router_q8_hidden_->size()))
        {
            return false;
        }

        router_q8_hidden_source_ = source;
        router_q8_hidden_rows_ = rows;
        router_q8_hidden_d_model_ = d_model;
        router_q8_hidden_valid_ = true;
        if (PerfStatsCollector::isDomainEnabled("kernel"))
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_moe_router_q8_hidden_publication_calls",
                1.0,
                "moe",
                "cpu",
                {{"rows", std::to_string(rows)},
                 {"d_model", std::to_string(d_model)},
                 {"wire", "exact_q8"}});
        return true;
    }

    Q8_1Block *CPUMoEKernel::routerQ8HiddenDestination(
        int rows,
        int d_model) noexcept
    {
        if (rows < 1 || d_model <= 0 || !router_q8_hidden_)
            return nullptr;
        const int blocks_per_row =
            (d_model + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
        const size_t required_blocks =
            static_cast<size_t>(rows) * static_cast<size_t>(blocks_per_row);
        if (required_blocks > router_q8_hidden_->size())
            return nullptr;
        return router_q8_hidden_->data();
    }

    void CPUMoEKernel::markRouterQ8HiddenPublished(
        const float *source,
        int rows,
        int d_model) noexcept
    {
        router_q8_hidden_source_ = source;
        router_q8_hidden_rows_ = rows;
        router_q8_hidden_d_model_ = d_model;
        router_q8_hidden_valid_ = (source != nullptr && rows >= 1 && d_model > 0);
        if (router_q8_hidden_valid_ && PerfStatsCollector::isDomainEnabled("kernel"))
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_moe_router_q8_hidden_publication_calls",
                1.0,
                "moe",
                "cpu",
                {{"rows", std::to_string(rows)},
                 {"d_model", std::to_string(d_model)}});
    }

    std::optional<CPUMoEKernel::RouterQ8ExpertMajorSchedule>
    CPUMoEKernel::RouterQ8ExpertMajorSchedule::fromOriginalRoutes(
        std::span<const int> source_rows,
        std::span<int> retired_expert_to_local,
        std::span<const int> original_to_local,
        std::span<const int> local_to_expert,
        int top_k,
        std::optional<std::span<const int>> compact_source_rows,
        int source_capacity)
    {
        const size_t rows = source_rows.size();
        if (top_k <= 0 || source_capacity < 0 ||
            rows > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            rows != retired_expert_to_local.size() || rows != local_to_expert.size() ||
            original_to_local.size() % static_cast<size_t>(top_k) != 0u)
            return std::nullopt;
        // Scratch is retired in-place. Reject every read/scratch overlap before
        // even the first marker write; comparing integer address intervals also
        // handles partial aliases between unrelated span views without C++
        // relational comparisons between distinct allocations.
        const auto scratch_overlaps = [&](std::span<const int> input)
        {
            if (retired_expert_to_local.empty() || input.empty())
                return false;
            constexpr auto limit = std::numeric_limits<std::uintptr_t>::max();
            if (input.size() > limit / sizeof(int))
                return true;
            const auto scratch_begin = reinterpret_cast<std::uintptr_t>(retired_expert_to_local.data());
            const auto input_begin = reinterpret_cast<std::uintptr_t>(input.data());
            const auto scratch_bytes = retired_expert_to_local.size() * sizeof(int);
            const auto input_bytes = input.size() * sizeof(int);
            if (scratch_begin > limit - scratch_bytes || input_begin > limit - input_bytes)
                return true;
            return scratch_begin <= input_begin
                ? input_begin - scratch_begin < scratch_bytes
                : scratch_begin - input_begin < input_bytes;
        };
        if (scratch_overlaps(source_rows) || scratch_overlaps(original_to_local) ||
            scratch_overlaps(local_to_expert) ||
            (compact_source_rows && scratch_overlaps(*compact_source_rows)))
            return std::nullopt;
        const size_t compact_rows = original_to_local.size() / static_cast<size_t>(top_k);
        if (compact_source_rows && compact_source_rows->size() != compact_rows)
            return std::nullopt;
        if (!compact_source_rows && compact_rows > static_cast<size_t>(source_capacity))
            return std::nullopt;
        const auto source_for_compact = [&](size_t row)
        {
            return compact_source_rows ? (*compact_source_rows)[row] : static_cast<int>(row);
        };
        for (size_t row = 0; row < compact_rows; ++row)
        {
            const int source = source_for_compact(row);
            if (source < 0 || source >= source_capacity ||
                (row > 0u && source_for_compact(row - 1u) >= source))
                return std::nullopt;
        }
        // This inverse check proves the original scratch is a permutation,
        // before it is retired. No new ownership/index buffer is introduced.
        for (size_t destination = 0; destination < rows; ++destination)
        {
            const int local = retired_expert_to_local[destination];
            if (local < 0 || static_cast<size_t>(local) >= rows ||
                local_to_expert[static_cast<size_t>(local)] != static_cast<int>(destination))
                return std::nullopt;
        }
        std::fill(retired_expert_to_local.begin(), retired_expert_to_local.end(), -1);
        size_t assigned = 0u;
        for (size_t row = 0; row < compact_rows; ++row)
        {
            const size_t begin = row * static_cast<size_t>(top_k);
            int representative = -1;
            for (int route = 0; route < top_k; ++route)
            {
                const int local = original_to_local[begin + static_cast<size_t>(route)];
                if (local == -1)
                    continue;
                if (local < 0 || static_cast<size_t>(local) >= rows)
                    return std::nullopt;
                const int destination = local_to_expert[static_cast<size_t>(local)];
                if (destination < 0 || static_cast<size_t>(destination) >= rows ||
                    retired_expert_to_local[static_cast<size_t>(destination)] != -1 ||
                    source_rows[static_cast<size_t>(destination)] != source_for_compact(row))
                    return std::nullopt;
                if (representative < 0)
                    representative = destination;
                retired_expert_to_local[static_cast<size_t>(destination)] = representative;
                ++assigned;
            }
        }
        if (assigned != rows)
            return std::nullopt;
        return RouterQ8ExpertMajorSchedule(source_rows, retired_expert_to_local);
    }

    bool CPUMoEKernel::publishTransportedRouterQ8HiddenExpertMajor(
        const float *source,
        int source_rows,
        int d_model,
        RouterQ8ExpertMajorSchedule schedule,
        std::span<Q8_1Block> destination)
    {
        const auto revoke_publication = [&]() { invalidateRouterQ8HiddenPublication(); };
        OMP_SINGLE(revoke_publication);
        const size_t rows = schedule.source_rows_.size();
        if (d_model <= 0 || source_rows < 0 ||
            rows != schedule.representatives_.size() ||
            rows > static_cast<size_t>(std::numeric_limits<int>::max()))
            return false;
        if (rows == 0u)
            return true;
        const size_t blocks = (static_cast<size_t>(d_model) + 31u) / 32u;
        if (!source || source_rows == 0 || !destination.data() ||
            rows > destination.size() / blocks)
            return false;

        size_t unique_rows = 0u;
        for (size_t row = 0; row < rows; ++row)
        {
            const int source_row = schedule.source_rows_[row];
            const int representative = schedule.representatives_[row];
            if (source_row < 0 || source_row >= source_rows ||
                representative < 0 || static_cast<size_t>(representative) >= rows ||
                schedule.representatives_[static_cast<size_t>(representative)] != representative ||
                schedule.source_rows_[static_cast<size_t>(representative)] != source_row)
                return false;
            if (static_cast<size_t>(representative) == row)
                ++unique_rows;
        }

        const size_t copy_rows = rows - unique_rows;
        // Quantization and copying have distinct live work. Repeated expert
        // indices must not make a four-source verifier open a large team merely
        // because it has many destinations. Copy threshold is active Q8 bytes.
        constexpr size_t kMinimumQuantizedValuesForTeam = 16384u;
        constexpr size_t kMinimumCopiedBytesForTeam = 256u * 1024u;
        // A collective caller already inside a team must retain worksharing
        // even for tiny unique work. This opens no nested team and prevents
        // every existing worker from repeating the serial stores.
        const bool use_parallel = omp_in_parallel() || (omp_get_max_threads() > 1 &&
            (unique_rows * static_cast<size_t>(d_model) >= kMinimumQuantizedValuesForTeam ||
             copy_rows * blocks * sizeof(Q8_1Block) >= kMinimumCopiedBytesForTeam));
        const bool observe_workers = PerfStatsCollector::isDomainEnabled("kernel");
        const auto publish_worker_rows = [&](int completed_rows)
        {
            if (observe_workers && completed_rows > 0)
                PerfStatsCollector::addCounter(
                    "kernel", "cpu_moe_router_q8_worker_rows", completed_rows,
                    "moe", "cpu", {{"rows", std::to_string(rows)},
                    {"d_model", std::to_string(d_model)},
                    {"worker", std::to_string(omp_get_thread_num())},
                    {"workers", std::to_string(omp_get_num_threads())},
                    {"layout", "indexed"}});
        };
        const auto quantize_row = [&](size_t row)
        {
            const float *input = source + static_cast<size_t>(schedule.source_rows_[row]) *
                static_cast<size_t>(d_model);
            Q8_1Block *output = destination.data() + row * blocks;
            size_t block = 0;
#if defined(__AVX512F__)
            if (d_model % Q8_1Block::BLOCK_SIZE == 0)
                for (; block + 1u < blocks; block += 2u)
                    cpu::gpu_aligned_expert_q8::quantizeTwoBlocks(
                        input + block * 32u, output[block], output[block + 1u]);
#endif
            for (; block < blocks; ++block)
                cpu::gpu_aligned_expert_q8::quantizeBlock(
                    input + block * 32u, output[block],
                    std::min(32, d_model - static_cast<int>(block * 32u)));
        };
        const auto copy_row = [&](size_t row)
        {
            const size_t owner = static_cast<size_t>(schedule.representatives_[row]);
            if (owner != row)
                std::copy_n(destination.data() + owner * blocks, blocks,
                            destination.data() + row * blocks);
        };
        if (use_parallel)
        {
            const auto work = [&]()
            {
                int completed_rows = 0;
#pragma omp for schedule(static)
                for (size_t row = 0; row < rows; ++row)
                    if (schedule.representatives_[row] == static_cast<int>(row))
                    {
                        quantize_row(row);
                        ++completed_rows;
                    }
                // The first workshare's implicit barrier publishes every root
                // before any worker consumes one. Destinations remain disjoint.
#pragma omp for schedule(static)
                for (size_t row = 0; row < rows; ++row)
                    copy_row(row);
                publish_worker_rows(completed_rows);
            };
            OMP_WORKSHARE_REGION(work);
        }
        else
        {
            for (size_t row = 0; row < rows; ++row)
                if (schedule.representatives_[row] == static_cast<int>(row))
                    quantize_row(row);
            for (size_t row = 0; row < rows; ++row)
                copy_row(row);
            publish_worker_rows(static_cast<int>(unique_rows));
        }
        const auto publish_call = [&]()
        {
            if (observe_workers)
                PerfStatsCollector::addCounter(
                    "kernel", "cpu_moe_transport_router_q8_expert_major_publication_calls",
                    1.0, "moe", "cpu", {{"source_rows", std::to_string(source_rows)},
                    {"route_rows", std::to_string(rows)}, {"d_model", std::to_string(d_model)}});
        };
        OMP_SINGLE(publish_call);
        return true;
    }

    bool CPUMoEKernel::reserveRouterQ8HiddenCapacity(
        int rows,
        int d_model)
    {
        invalidateRouterQ8HiddenPublication();
        if (rows <= 0 || d_model <= 0)
            return false;
        const size_t blocks_per_row =
            (static_cast<size_t>(d_model) + Q8_1Block::BLOCK_SIZE - 1u) /
            Q8_1Block::BLOCK_SIZE;
        if (static_cast<size_t>(rows) >
            std::numeric_limits<size_t>::max() / blocks_per_row)
        {
            return false;
        }
        const size_t required_blocks = static_cast<size_t>(rows) * blocks_per_row;
        return router_q8_hidden_ && required_blocks <= router_q8_hidden_->size();
    }

    void CPUMoEKernel::bindRouterQ8HiddenStorage(
        std::shared_ptr<AlignedVector<Q8_1Block>> storage)
    {
        if (!storage || storage->empty())
            throw std::invalid_argument("CPU router publication requires positive declared capacity");
        // Rebinding the same graph-local producer/consumer pair preserves the
        // publication; a different physical domain starts with no valid rows.
        if (router_q8_hidden_ == storage)
            return;
        invalidateRouterQ8HiddenPublication();
        router_q8_hidden_ = std::move(storage);
    }

    bool CPUMoEKernel::route(
        const float *hidden, const float *gate_weights,
        int seq_len, int d_model, int num_experts, int top_k,
        bool normalize_weights, MoERoutingResult &result)
    {
        return routePrepared(hidden, gate_weights, TensorType::FP32,
            seq_len,d_model,num_experts,top_k,normalize_weights,result);
    }

    bool CPUMoEKernel::routePrepared(
        const float *hidden,
        const void *gate_weights, TensorType gate_type,
        int seq_len, int d_model,
        int num_experts, int top_k,
        bool normalize_weights,
        MoERoutingResult &result)
    {
        if (!hidden || !gate_weights || seq_len <= 0 || d_model <= 0 ||
            num_experts <= 0 || top_k <= 0 || top_k > num_experts ||
            !isCPURouterFormat(gate_type))
        {
            OMP_SINGLE([&]() { invalidateRouterQ8HiddenPublication(); });
            LOG_ERROR("[CPUMoEKernel::route] invalid routing pointer or dimensions");
            return false;
        }

        // Validate physical Q8 root BEFORE opening any OpenMP parallel region so
        // contract exceptions never unwind across an OpenMP team boundary.
        const int q8_blocks_per_row =
            (d_model + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
        const size_t q8_required_blocks =
            static_cast<size_t>(seq_len) * static_cast<size_t>(q8_blocks_per_row);
        if (!router_q8_hidden_ || q8_required_blocks > router_q8_hidden_->size())
        {
            OMP_SINGLE([&]() { invalidateRouterQ8HiddenPublication(); });
            throw std::logic_error("CPU router publication requires a sufficient declared physical root");
        }

        const int row_tiles = seq_len / 4 + (seq_len % 4 != 0);
        std::atomic<bool> route_ok{true};
        auto full_route = [&]()
        {
            /*
             * Publish every routed row before routing so the immediately following
             * native expert stage never repeats this activation transform once per
             * selected expert. The publication vector grows to the runtime request
             * shape; speculative depth is not a four-row ABI.
             */
            if (!publishRouterQ8Hidden(hidden, seq_len, d_model))
            {
                OMP_SINGLE([&]() {
                    LOG_ERROR("[CPUMoEKernel::route] failed to publish verifier Q8_1 hidden rows");
                });
                route_ok.store(false, std::memory_order_relaxed);
                return;
            }

            // DeepSeek-V4 hash-routed layers select experts deterministically from token_ids
            // via hash_table[token * top_k + k]; the other (num_experts - top_k) logits are
            // never read (unless an image token uses image_bias, stage_dump snapshots logits,
            // or StageVerifier buffer validation inspects full router_logits).
            // Evaluate ONLY the top_k hashed expert rows with the exact 0-ULP per-row dot
            // kernel across all 3 CPU router formats (BF16, FP32, FP16 — 42.7x fewer FLOPs &
            // DRAM reads for E=256, top_k=6, bit-identical!).
            const bool can_hash_shortcircuit =
                !router_scoring_.isSoftmax() &&
                router_scoring_.hash_table != nullptr &&
                router_scoring_.token_ids != nullptr &&
                top_k <= 16 &&
                (gate_type == TensorType::BF16 ||
                 gate_type == TensorType::FP32 ||
                 gate_type == TensorType::FP16) &&
                !debugEnv().stage_dump.enabled &&
                !debugEnv().validation.validate_buffers &&
                [&]() -> bool {
                    if (!router_scoring_.image_bias)
                        return true;
                    for (int r = 0; r < seq_len; ++r)
                        if (router_scoring_.isImageToken(router_scoring_.token_ids[r]))
                            return false;
                    return true;
                }();

            OMP_SINGLE([&]() {
                result.expert_indices.resize(static_cast<size_t>(seq_len) * top_k);
                result.expert_weights.resize(static_cast<size_t>(seq_len) * top_k);
                if (!can_hash_shortcircuit)
                    result.router_logits.resize(static_cast<size_t>(seq_len) * num_experts);
                else
                    result.router_logits.clear();
            });

            /*
             * One schedule serves both serial decode and grouped verification.
             * Parallelizing only the outer row loop leaves almost the whole socket
             * idle at the production MTP depths: M=3 engages three workers while
             * each worker streams a complete 2 MiB Qwen3.6-35B gate matrix. Flatten
             * the independent (row tile, expert) dots across the whole team so
             * every positive M retains the M=1 router's expert parallelism.
             *
             * Four adjacent rows share each gate-weight load and expose independent
             * FMA chains. Their per-row reduction trees are identical to M=1; the
             * remaining one to three rows use the original scalar-output primitive.
             * Work remains parallel across experts even for one-row decode.
             * The first workshare writes each independent logit. Its implicit barrier
             * publishes the complete matrix before the second workshare assigns
             * whole rows to workers. Softmax, partial_sort, top-k summation, and
             * normalization then retain their serial per-row operation order. The
             * schedule changes ownership only; it cannot change any row's bytes.
             */
            if (can_hash_shortcircuit)
            {
                const ISALevel isa = activeISALevel();
                const float *const gate_fp32 =
                    (gate_type == TensorType::FP32) ? static_cast<const float *>(gate_weights) : nullptr;
                auto eval_hash_dot = [&](const float *hidden_row, int expert) noexcept -> float {
                    if (gate_type == TensorType::BF16)
                        return gemm::dot_gpu_aligned_expert_one_row<TensorType::BF16>(
                            hidden_row, gate_weights, static_cast<size_t>(expert) * d_model, d_model, isa);
                    if (gate_type == TensorType::FP16)
                        return gemm::dot_gpu_aligned_expert_one_row<TensorType::FP16, true>(
                            hidden_row, gate_weights, static_cast<size_t>(expert) * d_model, d_model, isa);
                    return primitives::vec_dot(gate_fp32 + static_cast<size_t>(expert) * d_model, hidden_row, d_model);
                };
                if (seq_len == 1 && top_k > 1)
                {
                    // Single-row decode: parallelize across the top_k expert dots inside the team.
                    const int token = router_scoring_.token_ids[0];
                    const float *const hidden_row = hidden;
#pragma omp for schedule(static)
                    for (int k = 0; k < top_k; ++k)
                    {
                        const int expert = router_scoring_.hash_table[static_cast<size_t>(token) * top_k + k];
                        result.expert_indices[static_cast<size_t>(k)] = expert;
                        const float x = eval_hash_dot(hidden_row, expert);
                        result.expert_weights[static_cast<size_t>(k)] =
                            std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x)));
                    }
#pragma omp single
                    {
                        float sum = 0.0f;
                        for (int k = 0; k < top_k; ++k)
                            sum += result.expert_weights[static_cast<size_t>(k)];
                        for (int k = 0; k < top_k; ++k)
                            result.expert_weights[static_cast<size_t>(k)] =
                                result.expert_weights[static_cast<size_t>(k)] / sum * router_scoring_.route_scale;
                    }
                    return;
                }
#pragma omp for schedule(static)
                for (int row = 0; row < seq_len; ++row)
                {
                    const int token = router_scoring_.token_ids[row];
                    const float *const hidden_row = hidden + static_cast<size_t>(row) * d_model;
                    float scores[16];
                    float sum = 0.0f;
                    for (int k = 0; k < top_k; ++k)
                    {
                        const int expert = router_scoring_.hash_table[static_cast<size_t>(token) * top_k + k];
                        const size_t route_index = static_cast<size_t>(row) * top_k + k;
                        result.expert_indices[route_index] = expert;
                        const float x = eval_hash_dot(hidden_row, expert);
                        const float s = std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x)));
                        scores[k] = s;
                        sum += s;
                    }
                    for (int k = 0; k < top_k; ++k)
                    {
                        const size_t route_index = static_cast<size_t>(row) * top_k + k;
                        result.expert_weights[route_index] = scores[k] / sum * router_scoring_.route_scale;
                    }
                }
                return;
            }

            // Half dots reuse one fixed SIMD schedule across every live M. This
            // joined dot phase precedes the unchanged per-row finalization phase;
            // no hidden roundtrip, activation bank, or duplicate gate cache exists.
            if (gate_type == TensorType::FP16)
            {
                if (!gemm::run_gpu_aligned_expert_fp32_matmul<TensorType::FP16, true>(
                        hidden, gate_weights, result.router_logits.data(), seq_len, num_experts, d_model))
                {
                    route_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                // Disabled CPU statistics must not construct allocating tag maps.
                if (omp_get_thread_num() == 0 && PerfStatsCollector::isDomainEnabled("kernel"))
                {
                    PerfStatsCollector::addCounter("kernel", "cpu_moe_fp16_operand_router_calls", 1.0,
                        "router", "cpu", {{"rows",std::to_string(seq_len)},{"num_experts",std::to_string(num_experts)},
                        {"hidden_operand","half_rne"},{"gate_weights","fp16"},{"accumulation","fp32"},
                        {"expert_q8_source","original_fp32_hidden"},{"reduction","fixed_256_lane_tree"}});
                }
            }

            if (gate_type == TensorType::BF16)
            {
                // Native BF16 is a source representation, not the FP16 operand
                // policy. Widen weights in registers and keep original FP32 A.
                // The existing fixed tree is identical for serial and grouped M.
                if (!gemm::run_gpu_aligned_expert_fp32_matmul<TensorType::BF16>(
                        hidden, gate_weights, result.router_logits.data(),
                        seq_len, num_experts, d_model))
                {
                    route_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                if (omp_get_thread_num() == 0 && PerfStatsCollector::isDomainEnabled("kernel"))
                    PerfStatsCollector::addCounter("kernel", "cpu_moe_bf16_router_calls", 1.0,
                        "router", "cpu", {{"rows", std::to_string(seq_len)},
                        {"num_experts", std::to_string(num_experts)},
                        {"hidden_operand", "fp32"}, {"gate_weights", "bf16"},
                        {"accumulation", "fp32"}, {"reduction", "fixed_256_lane_tree"}});
            }
            if (gate_type == TensorType::FP32)
            {
                const float *const gate_fp32 = static_cast<const float *>(gate_weights);
                bool simd_routed = false;
#if defined(__AVX512F__)
                // AVX-512 FMA-bound 5x4 L1d/L2-blocked FP32 router (20 ZMM accumulators, 0 spills,
                // runtime L1d/L2 tiling, 0-ULP bit-identical to serial AVX-512 primitives::vec_dot).
                if (activeISALevel() >= ISALevel::AVX512 &&
                    seq_len >= 6 && num_experts >= 8 && d_model >= 32)
                {
                    simd_routed = true;
                    const int expert_quads = num_experts / 4;
                    const int tail_start = expert_quads * 4;
                    const int outer_row_band = chooseRouterTilingAVX512(d_model).first;
                    for (int r0 = 0; r0 < seq_len; r0 += outer_row_band)
                    {
                        const int rn = std::min(outer_row_band, seq_len - r0);
                        const float *const h_slice = hidden + static_cast<size_t>(r0) * d_model;
                        float *const l_slice = result.router_logits.data() + static_cast<size_t>(r0) * num_experts;
#pragma omp for schedule(static) nowait
                        for (int eq = 0; eq < expert_quads; ++eq)
                        {
                            routerFP32AllRows4ExpertsAVX512(
                                gate_fp32, h_slice, l_slice,
                                rn, eq * 4, num_experts, d_model);
                        }
                    }
                    if (tail_start < num_experts)
                    {
#pragma omp for schedule(static) nowait
                        for (int expert = tail_start; expert < num_experts; ++expert)
                        {
                            const float *weights = gate_fp32 + static_cast<size_t>(expert) * d_model;
                            for (int row = 0; row < seq_len; ++row)
                                result.router_logits[static_cast<size_t>(row) * num_experts + expert] =
                                    primitives::vec_dot(weights, hidden + static_cast<size_t>(row) * d_model, d_model);
                        }
                    }
#pragma omp barrier
                }
#endif
#if defined(__AVX2__)
                // AVX2 FMA-bound 3x4 L1d/L2-blocked FP32 router (12 YMM accumulators, 0 spills,
                // zero 4 KiB L1d aliasing, 0-ULP bit-identical to serial AVX2 primitives::vec_dot).
                // Outer L2-sized row-band loop keeps each `hidden` slice hot across all expert quads
                // while each worker's static expert-quad slice stays resident in private L2/L3.
                if (!simd_routed && activeISALevel() == ISALevel::AVX2 &&
                    seq_len >= 6 && num_experts >= 8 && d_model >= 16)
                {
                    simd_routed = true;
                    const int expert_quads = num_experts / 4;
                    const int tail_start = expert_quads * 4;
                    const int outer_row_band = chooseRouterRowBandAVX2(d_model);
                    for (int r0 = 0; r0 < seq_len; r0 += outer_row_band)
                    {
                        const int rn = std::min(outer_row_band, seq_len - r0);
                        const float *const h_slice = hidden + static_cast<size_t>(r0) * d_model;
                        float *const l_slice = result.router_logits.data() + static_cast<size_t>(r0) * num_experts;
#pragma omp for schedule(static) nowait
                        for (int eq = 0; eq < expert_quads; ++eq)
                        {
                            routerFP32AllRows4ExpertsAVX2(
                                gate_fp32, h_slice, l_slice,
                                rn, eq * 4, num_experts, d_model);
                        }
                    }
                    if (tail_start < num_experts)
                    {
#pragma omp for schedule(static) nowait
                        for (int expert = tail_start; expert < num_experts; ++expert)
                        {
                            const float *weights = gate_fp32 + static_cast<size_t>(expert) * d_model;
                            for (int row = 0; row < seq_len; ++row)
                                result.router_logits[static_cast<size_t>(row) * num_experts + expert] =
                                    primitives::vec_dot(weights, hidden + static_cast<size_t>(row) * d_model, d_model);
                        }
                    }
#pragma omp barrier
                }
#endif
                // For remaining M >= 4 cases (small M=4..5, NEON, Scalar), block experts into
                // L2-resident groups and sweep L2-bounded activation row-tile panels so weights
                // and activations stay in private L2 instead of streaming from L3/DRAM.
                const size_t l2_bytes = []() noexcept -> size_t {
                    const auto &obs = cpu_cache_observation();
                    const size_t l2 = obs.private_l2_bytes ? static_cast<size_t>(obs.private_l2_bytes)
                                                           : static_cast<size_t>(cpu_l2_cache_size());
                    return l2 > 0 ? l2 : size_t{256u * 1024u};
                }();
                const size_t row_bytes = static_cast<size_t>(std::max(16, d_model)) * sizeof(float);
                const int kExpertBlock = std::clamp(
                    static_cast<int>((l2_bytes / 4u) / row_bytes) & ~1, 4, 16);
                const int expert_blocks = (num_experts + kExpertBlock - 1) / kExpertBlock;
                const int active_workers = std::max(1, omp_get_num_threads());
                if (simd_routed)
                {
                }
                else if (seq_len >= 4 && expert_blocks >= active_workers)
                {
                    // 2D L2-resident blocking derived from runtime L2 capacity.
                    const int kRowTileBlock = std::clamp(
                        static_cast<int>((l2_bytes / 2u) / (4u * row_bytes)), 4, 16);
                    const int row_tile_blocks = (seq_len >= kRowTileBlock * 4)
                        ? ((row_tiles + kRowTileBlock - 1) / kRowTileBlock)
                        : 1;
                    for (int rb = 0; rb < row_tile_blocks; ++rb)
                    {
                        const int t_begin = (row_tile_blocks == 1) ? 0 : rb * kRowTileBlock;
                        const int t_end = (row_tile_blocks == 1) ? row_tiles : std::min(t_begin + kRowTileBlock, row_tiles);
#pragma omp for schedule(static) nowait
                        for (int eb = 0; eb < expert_blocks; ++eb)
                        {
                            const int e_begin = eb * kExpertBlock;
                            const int e_end = std::min(e_begin + kExpertBlock, num_experts);
                            for (int tile = t_begin; tile < t_end; ++tile)
                            {
                                const int first_row = tile * 4;
                                const bool full4 = (seq_len - first_row >= 4);
                                int expert = e_begin;
                                if (full4)
                                {
                                    for (; expert + 2 <= e_end; expert += 2)
                                    {
                                        primitives::vec_dot_four_rows_two_weights(
                                            gate_fp32 + static_cast<size_t>(expert) * d_model,
                                            gate_fp32 + static_cast<size_t>(expert + 1) * d_model,
                                            hidden + static_cast<size_t>(first_row) * d_model,
                                            d_model, static_cast<size_t>(d_model),
                                            result.router_logits.data() +
                                                static_cast<size_t>(first_row) * num_experts + expert,
                                            static_cast<size_t>(num_experts));
                                    }
                                    for (; expert < e_end; ++expert)
                                    {
                                        primitives::vec_dot_four_rows(
                                            gate_fp32 + static_cast<size_t>(expert) * d_model,
                                            hidden + static_cast<size_t>(first_row) * d_model,
                                            d_model, static_cast<size_t>(d_model),
                                            result.router_logits.data() +
                                                static_cast<size_t>(first_row) * num_experts + expert,
                                            static_cast<size_t>(num_experts));
                                    }
                                }
                                else
                                {
                                    for (; expert < e_end; ++expert)
                                    {
                                        const float *weights = gate_fp32 + static_cast<size_t>(expert) * d_model;
                                        for (int row = first_row; row < seq_len; ++row)
                                            result.router_logits[
                                                static_cast<size_t>(row) * num_experts + expert] =
                                                primitives::vec_dot(weights,
                                                    hidden + static_cast<size_t>(row) * d_model,
                                                    d_model);
                                    }
                                }
                            }
                        }
                    }
#pragma omp barrier
                }
                else
                {
#pragma omp for collapse(2) schedule(static)
                    for (int tile = 0; tile < row_tiles; ++tile)
                    {
                        for (int expert = 0; expert < num_experts; ++expert)
                        {
                            const int first_row = tile * 4;
                            const float *weights = gate_fp32 +
                                static_cast<size_t>(expert) * d_model;
                            if (seq_len - first_row >= 4)
                            {
                                primitives::vec_dot_four_rows(
                                    weights,
                                    hidden + static_cast<size_t>(first_row) * d_model,
                                    d_model, static_cast<size_t>(d_model),
                                    result.router_logits.data() +
                                        static_cast<size_t>(first_row) * num_experts + expert,
                                    static_cast<size_t>(num_experts));
                            }
                            else
                            {
                                for (int row = first_row; row < seq_len; ++row)
                                    result.router_logits[
                                        static_cast<size_t>(row) * num_experts + expert] =
                                        primitives::vec_dot(weights,
                                            hidden + static_cast<size_t>(row) * d_model,
                                            d_model);
                            }
                        }
                    }
                }
            }

#pragma omp for schedule(static)
            for (int row = 0; row < seq_len; ++row)
            {
                float *probabilities =
                    result.router_logits.data() +
                    static_cast<size_t>(row) * num_experts;
                if (!router_scoring_.isSoftmax())
                {
                    // DeepSeek-V4: s = sqrt(softplus(logit)); select by s + bias
                    // (or the token's hash row); weights are the unbiased s,
                    // normalized and scaled. Ties break to the lower expert id.
                    for (int e = 0; e < num_experts; ++e)
                    {
                        const float x = probabilities[e];
                        probabilities[e] = std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x)));
                    }
                    thread_local std::vector<int> chosen;
                    chosen.resize(static_cast<size_t>(top_k));
                    const bool image_row = router_scoring_.image_bias && router_scoring_.token_ids &&
                        router_scoring_.isImageToken(router_scoring_.token_ids[row]);
                    if (router_scoring_.hash_table && !image_row)
                    {
                        const int token = router_scoring_.token_ids[row];
                        for (int k = 0; k < top_k; ++k)
                            chosen[k] = router_scoring_.hash_table[static_cast<size_t>(token) * top_k + k];
                    }
                    else
                    {
                        thread_local std::vector<int> order;
                        order.resize(static_cast<size_t>(num_experts));
                        std::iota(order.begin(), order.end(), 0);
                        const float *bias = image_row ? router_scoring_.image_bias : router_scoring_.selection_bias;
                        std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                            [probabilities, bias](int left, int right) {
                                const float l = probabilities[left] + bias[left];
                                const float r = probabilities[right] + bias[right];
                                return l > r || (l == r && left < right);
                            });
                        std::copy(order.begin(), order.begin() + top_k, chosen.begin());
                    }
                    float sum = 0.0f;
                    for (int k = 0; k < top_k; ++k) sum += probabilities[chosen[k]];
                    for (int k = 0; k < top_k; ++k)
                    {
                        const size_t route_index = static_cast<size_t>(row) * top_k + k;
                        result.expert_indices[route_index] = chosen[k];
                        result.expert_weights[route_index] =
                            probabilities[chosen[k]] / sum * router_scoring_.route_scale;
                    }
                    continue;
                }
                primitives::softmax_row_fp32(probabilities, num_experts);

                /*
                 * The vector is private to one OpenMP worker and retains its
                 * capacity across calls. Consequently, warmed decode and MTP
                 * routing perform no per-transaction heap allocation.
                 */
                thread_local std::vector<int> indices;
                indices.resize(static_cast<size_t>(num_experts));
                std::iota(indices.begin(), indices.end(), 0);
                std::partial_sort(
                    indices.begin(),
                    indices.begin() + top_k,
                    indices.end(),
                    [probabilities](int left, int right)
                    {
                        return probabilities[left] > probabilities[right];
                    });

                float topk_sum = 0.0f;
                for (int k = 0; k < top_k; ++k)
                    topk_sum += probabilities[indices[k]];

                for (int k = 0; k < top_k; ++k)
                {
                    const size_t route_index =
                        static_cast<size_t>(row) * top_k + k;
                    result.expert_indices[route_index] = indices[k];
                    result.expert_weights[route_index] =
                        normalize_weights
                            ? probabilities[indices[k]] / topk_sum
                            : probabilities[indices[k]];
                }
            }
        };
        OMP_WORKSHARE_REGION(full_route);
        if (!route_ok.load(std::memory_order_relaxed))
            return false;

        if (seq_len > 1 && omp_get_thread_num() == 0 && PerfStatsCollector::isDomainEnabled("kernel"))
        {
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_moe_grouped_router_calls",
                1.0,
                "verifier",
                "cpu",
                {{"rows", std::to_string(seq_len)},
                 {"num_experts", std::to_string(num_experts)},
                 {"schedule", "four_row_expert_then_row_finalize"},
                 {"arithmetic_order", "serial_decode_per_row"}});
        }

        return true;
    }

    bool CPUMoEKernel::routeWithTensors(
        ITensor *hidden,
        ITensor *gate_weights,
        int seq_len,
        int d_model,
        int num_experts,
        int top_k,
        bool normalize_weights,
        ITensor *output_indices,
        ITensor *output_weights,
        MoERoutingResult &host_result)
    {
        if (!hidden || !gate_weights || !output_indices || !output_weights)
        {
            LOG_ERROR("[CPUMoEKernel::routeWithTensors] missing routing tensor");
            return false;
        }

        if (seq_len <= 0 || d_model <= 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts ||
            hidden->native_type() != TensorType::FP32 ||
            !isCPURouterFormat(gate_weights->native_type()) ||
            output_indices->native_type() != TensorType::FP32 || output_weights->native_type() != TensorType::FP32 ||
            hidden->numel() / static_cast<size_t>(d_model) < static_cast<size_t>(seq_len) ||
            gate_weights->numel() / static_cast<size_t>(d_model) < static_cast<size_t>(num_experts) ||
            output_indices->numel() / static_cast<size_t>(top_k) < static_cast<size_t>(seq_len) ||
            output_weights->numel() / static_cast<size_t>(top_k) < static_cast<size_t>(seq_len))
        {
            LOG_ERROR("[CPUMoEKernel::routeWithTensors] invalid router format or live geometry: "
                      << "hidden=" << hidden->dtype_name() << ", gate=" << gate_weights->dtype_name()
                      << ", indices=" << output_indices->dtype_name() << ", weights=" << output_weights->dtype_name()
                      << ", rows=" << seq_len << ", width=" << d_model
                      << ", experts=" << num_experts << ", top_k=" << top_k);
            return false;
        }
        const auto *half_gate = dynamic_cast<const FP16Tensor *>(gate_weights);
        const auto *bfloat_gate = dynamic_cast<const BF16Tensor *>(gate_weights);
        if (gate_weights->native_type() != TensorType::FP32 &&
            ((!half_gate && !bfloat_gate) || hidden->cols() != static_cast<size_t>(d_model) ||
             gate_weights->cols() != static_cast<size_t>(d_model)))
        {
            LOG_ERROR("[CPUMoEKernel::routeWithTensors] native 16-bit router requires typed contiguous matrix rows");
            return false;
        }
        const void *gate_data = half_gate ? static_cast<const void *>(half_gate->typed_data())
                              : bfloat_gate ? static_cast<const void *>(bfloat_gate->typed_data())
                                         : static_cast<const void *>(gate_weights->data());
        if (!routePrepared(hidden->data(),
                   gate_data, gate_weights->native_type(),
                   seq_len,
                   d_model,
                   num_experts,
                   top_k,
                   normalize_weights,
                   host_result))
        {
            return false;
        }

        const size_t route_count =
            static_cast<size_t>(seq_len) * static_cast<size_t>(top_k);
        if (output_indices->numel() < route_count ||
            output_weights->numel() < route_count)
        {
            LOG_ERROR("[CPUMoEKernel::routeWithTensors] output capacity is too small");
            return false;
        }

        float *indices = output_indices->mutable_data();
        float *weights = output_weights->mutable_data();
        OMP_SINGLE([&]() {
            for (size_t route_index = 0; route_index < route_count; ++route_index)
            {
                indices[route_index] =
                    static_cast<float>(host_result.expert_indices[route_index]);
                weights[route_index] = host_result.expert_weights[route_index];
            }
        });
        return true;
    }

    void CPUMoEKernel::gatherTokenBatch(
        const float *hidden,
        float *batch_buffer,
        const int *token_indices,
        int num_tokens, int d_model)
    {
        for (int i = 0; i < num_tokens; ++i)
        {
            const float *src = hidden + token_indices[i] * d_model;
            std::copy(src, src + d_model, batch_buffer + i * d_model);
        }
    }

    void CPUMoEKernel::scatterAddWeighted(
        float *output,
        const float *expert_output,
        const int *token_indices,
        const float *weights,
        int num_tokens, int d_model)
    {
        for (int i = 0; i < num_tokens; ++i)
        {
            primitives::vec_axpy(
                output + token_indices[i] * d_model,
                expert_output + i * d_model,
                weights[i], d_model);
        }
    }

    namespace
    {
        inline void applySharedExpertGateScaleRow(
            float *shared_row,
            float gate,
            int d_model,
            ISALevel isa) noexcept
        {
            int j = 0;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                const __m512 vgate = _mm512_set1_ps(gate);
                for (; j + 64 <= d_model; j += 64)
                {
                    if (j + 192 <= d_model)
                    {
                        __builtin_prefetch(shared_row + j + 128, 1, 3);
                        __builtin_prefetch(shared_row + j + 144, 1, 3);
                        __builtin_prefetch(shared_row + j + 160, 1, 3);
                        __builtin_prefetch(shared_row + j + 176, 1, 3);
                    }
                    _mm512_storeu_ps(shared_row + j, _mm512_mul_ps(vgate, _mm512_loadu_ps(shared_row + j)));
                    _mm512_storeu_ps(shared_row + j + 16, _mm512_mul_ps(vgate, _mm512_loadu_ps(shared_row + j + 16)));
                    _mm512_storeu_ps(shared_row + j + 32, _mm512_mul_ps(vgate, _mm512_loadu_ps(shared_row + j + 32)));
                    _mm512_storeu_ps(shared_row + j + 48, _mm512_mul_ps(vgate, _mm512_loadu_ps(shared_row + j + 48)));
                }
                for (; j + 16 <= d_model; j += 16)
                    _mm512_storeu_ps(shared_row + j, _mm512_mul_ps(vgate, _mm512_loadu_ps(shared_row + j)));
            }
#endif
#if defined(__AVX2__)
            if (isa >= ISALevel::AVX2)
            {
                const __m256 vgate = _mm256_set1_ps(gate);
                for (; j + 32 <= d_model; j += 32)
                {
                    _mm256_storeu_ps(shared_row + j, _mm256_mul_ps(vgate, _mm256_loadu_ps(shared_row + j)));
                    _mm256_storeu_ps(shared_row + j + 8, _mm256_mul_ps(vgate, _mm256_loadu_ps(shared_row + j + 8)));
                    _mm256_storeu_ps(shared_row + j + 16, _mm256_mul_ps(vgate, _mm256_loadu_ps(shared_row + j + 16)));
                    _mm256_storeu_ps(shared_row + j + 24, _mm256_mul_ps(vgate, _mm256_loadu_ps(shared_row + j + 24)));
                }
                for (; j + 8 <= d_model; j += 8)
                    _mm256_storeu_ps(shared_row + j, _mm256_mul_ps(vgate, _mm256_loadu_ps(shared_row + j)));
            }
#endif
            (void)isa;
            for (; j < d_model; ++j)
                shared_row[j] *= gate;
        }

        inline void applySharedExpertGateAddRow(
            float *shared_row,
            const float *residual_row,
            float *combined_row,
            float gate,
            int d_model,
            ISALevel isa) noexcept
        {
            int j = 0;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                const __m512 vgate = _mm512_set1_ps(gate);
                for (; j + 64 <= d_model; j += 64)
                {
                    if (j + 192 <= d_model)
                    {
                        // Write-intent PREFETCHW on in-place shared_row and DRAM-cold combined_row
                        // avoids Shared->Modified upgrades and overlaps RFO latency across 4 cache lines.
                        __builtin_prefetch(shared_row + j + 128, 1, 3);
                        __builtin_prefetch(combined_row + j + 128, 1, 3);
                        __builtin_prefetch(residual_row + j + 128, 0, 3);
                        __builtin_prefetch(shared_row + j + 160, 1, 3);
                        __builtin_prefetch(combined_row + j + 160, 1, 3);
                        __builtin_prefetch(residual_row + j + 160, 0, 3);
                    }
                    // Keep multiply and add separate to match the IEEE-754
                    // two-rounding contract of IMoEKernel::sharedExpertGateAddFromTensors.
                    const __m512 g0 = _mm512_mul_ps(vgate, _mm512_loadu_ps(shared_row + j));
                    const __m512 g1 = _mm512_mul_ps(vgate, _mm512_loadu_ps(shared_row + j + 16));
                    const __m512 g2 = _mm512_mul_ps(vgate, _mm512_loadu_ps(shared_row + j + 32));
                    const __m512 g3 = _mm512_mul_ps(vgate, _mm512_loadu_ps(shared_row + j + 48));
                    const __m512 r0 = _mm512_loadu_ps(residual_row + j);
                    const __m512 r1 = _mm512_loadu_ps(residual_row + j + 16);
                    const __m512 r2 = _mm512_loadu_ps(residual_row + j + 32);
                    const __m512 r3 = _mm512_loadu_ps(residual_row + j + 48);
                    _mm512_storeu_ps(shared_row + j, g0);
                    _mm512_storeu_ps(shared_row + j + 16, g1);
                    _mm512_storeu_ps(shared_row + j + 32, g2);
                    _mm512_storeu_ps(shared_row + j + 48, g3);
                    _mm512_storeu_ps(combined_row + j, _mm512_add_ps(r0, g0));
                    _mm512_storeu_ps(combined_row + j + 16, _mm512_add_ps(r1, g1));
                    _mm512_storeu_ps(combined_row + j + 32, _mm512_add_ps(r2, g2));
                    _mm512_storeu_ps(combined_row + j + 48, _mm512_add_ps(r3, g3));
                }
                for (; j + 16 <= d_model; j += 16)
                {
                    const __m512 gated = _mm512_mul_ps(vgate, _mm512_loadu_ps(shared_row + j));
                    _mm512_storeu_ps(shared_row + j, gated);
                    _mm512_storeu_ps(combined_row + j,
                                     _mm512_add_ps(_mm512_loadu_ps(residual_row + j), gated));
                }
            }
#endif
#if defined(__AVX2__)
            if (isa >= ISALevel::AVX2)
            {
                const __m256 vgate = _mm256_set1_ps(gate);
                for (; j + 32 <= d_model; j += 32)
                {
                    const __m256 g0 = _mm256_mul_ps(vgate, _mm256_loadu_ps(shared_row + j));
                    const __m256 g1 = _mm256_mul_ps(vgate, _mm256_loadu_ps(shared_row + j + 8));
                    const __m256 g2 = _mm256_mul_ps(vgate, _mm256_loadu_ps(shared_row + j + 16));
                    const __m256 g3 = _mm256_mul_ps(vgate, _mm256_loadu_ps(shared_row + j + 24));
                    const __m256 r0 = _mm256_loadu_ps(residual_row + j);
                    const __m256 r1 = _mm256_loadu_ps(residual_row + j + 8);
                    const __m256 r2 = _mm256_loadu_ps(residual_row + j + 16);
                    const __m256 r3 = _mm256_loadu_ps(residual_row + j + 24);
                    _mm256_storeu_ps(shared_row + j, g0);
                    _mm256_storeu_ps(shared_row + j + 8, g1);
                    _mm256_storeu_ps(shared_row + j + 16, g2);
                    _mm256_storeu_ps(shared_row + j + 24, g3);
                    _mm256_storeu_ps(combined_row + j, _mm256_add_ps(r0, g0));
                    _mm256_storeu_ps(combined_row + j + 8, _mm256_add_ps(r1, g1));
                    _mm256_storeu_ps(combined_row + j + 16, _mm256_add_ps(r2, g2));
                    _mm256_storeu_ps(combined_row + j + 24, _mm256_add_ps(r3, g3));
                }
                for (; j + 8 <= d_model; j += 8)
                {
                    const __m256 gated = _mm256_mul_ps(vgate, _mm256_loadu_ps(shared_row + j));
                    _mm256_storeu_ps(shared_row + j, gated);
                    _mm256_storeu_ps(combined_row + j,
                                     _mm256_add_ps(_mm256_loadu_ps(residual_row + j), gated));
                }
            }
#endif
            (void)isa;
            for (; j < d_model; ++j)
            {
                const float gated = gate * shared_row[j];
                shared_row[j] = gated;
                combined_row[j] = residual_row[j] + gated;
            }
        }
    } // namespace

    void CPUMoEKernel::sharedExpertGate(
        const float *input,
        const float *gate_inp,
        float *shared_output,
        int seq_len, int d_model)
    {
        const ISALevel isa = activeISALevel();
        const size_t stride = static_cast<size_t>(d_model);

        auto run_row = [=](int t) noexcept
        {
            const size_t row_offset = static_cast<size_t>(t) * stride;
            const float dot = primitives::vec_dot(gate_inp, input + row_offset, d_model);
            const float gate = 1.0f / (1.0f + std::exp(-dot));
            applySharedExpertGateScaleRow(shared_output + row_offset, gate, d_model, isa);
        };

        if (!omp_in_parallel() && seq_len <= 2)
        {
            for (int t = 0; t < seq_len; ++t)
                run_row(t);
            return;
        }

        // Process one row per step per thread: gate_inp (8 KB) stays L1d-resident while
        // keeping concurrent DRAM input streams at 1/core (28 << 96 DDR4 banks on 28-core
        // Cascade Lake), avoiding the 4-row 112-stream DRAM bank thrashing seen at t=28.
        auto do_work = [=]()
        {
#pragma omp for schedule(static)
            for (int t = 0; t < seq_len; ++t)
                run_row(t);
        };
        OMP_WORKSHARE_REGION(do_work);
    }

    void CPUMoEKernel::sharedExpertGateAddFromTensors(
        ITensor *input, ITensor *gate_inp, ITensor *shared_output,
        ITensor *routed_residual, ITensor *combined_output,
        int seq_len, int d_model)
    {
        const float *input_data = input->data();
        const float *gate_data = gate_inp->data();
        float *shared_data = shared_output->mutable_data();
        const float *residual_data = routed_residual->data();
        float *combined_data = combined_output->mutable_data();
        const ISALevel isa = activeISALevel();
        const size_t stride = static_cast<size_t>(d_model);

        auto run_row = [=](int t) noexcept
        {
            const size_t row_offset = static_cast<size_t>(t) * stride;
            const float dot = primitives::vec_dot(gate_data, input_data + row_offset, d_model);
            const float gate = 1.0f / (1.0f + std::exp(-dot));
            applySharedExpertGateAddRow(
                shared_data + row_offset,
                residual_data + row_offset,
                combined_data + row_offset,
                gate,
                d_model,
                isa);
        };

        if (!omp_in_parallel() && seq_len <= 2)
        {
            for (int t = 0; t < seq_len; ++t)
                run_row(t);
            return;
        }

        // Single-row streaming keeps gate_data (8 KB) hot in L1d and holds active DRAM
        // read streams well below socket DDR4 bank capacity at high core counts (t=28).
        auto do_work = [=]()
        {
#pragma omp for schedule(static)
            for (int t = 0; t < seq_len; ++t)
                run_row(t);
        };
        OMP_WORKSHARE_REGION(do_work);
    }

    void CPUMoEKernel::swiGLU(float *gate, const float *up, int count)
    {
        if (swiglu_limit_ > 0.0f)
        {
            // `up` is read-only here; clamp both operands through the shared
            // contract while producing the activation in place of `gate`.
            for (int i = 0; i < count; ++i)
                gate[i] = device_swiglu_contract::swigluValue(gate[i], up[i], swiglu_limit_);
            return;
        }
        primitives::compute_swiglu_gpu_aligned_expert(gate, up, gate, count);
    }

    bool CPUMoEKernel::clampSwiGLUOperands(ITensor *gate, ITensor *up, int count, float limit)
    {
        if (limit <= 0.0f)
            return true;
        auto *gate_tensor = dynamic_cast<FP32Tensor *>(gate);
        auto *up_tensor = dynamic_cast<FP32Tensor *>(up);
        if (!gate_tensor || !up_tensor || count < 0 ||
            gate_tensor->numel() < static_cast<size_t>(count) || up_tensor->numel() < static_cast<size_t>(count))
            return false;
        float *g = gate_tensor->mutable_data();
        float *u = up_tensor->mutable_data();
        // Element-wise and order-free: exact min/max, so any partition is byte-identical.
        auto clamp = [&]()
        {
#pragma omp for schedule(static)
            for (int i = 0; i < count; ++i)
                device_swiglu_contract::clampOperands(g[i], u[i], limit);
        };
        OMP_WORKSHARE_REGION(clamp);
        return true;
    }

} // namespace llaminar2
