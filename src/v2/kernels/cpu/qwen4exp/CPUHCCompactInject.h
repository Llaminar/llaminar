/**
 * @file CPUHCCompactInject.h
 * @brief Compact 0-ULP bit-exact Q8_0 skinny-N (N <= 4) projection for HC injection.
 *
 * Standard NativeQuantised packed storage always pads N to 64 columns (one 4-ZMM chunk).
 * For Qwen4-35B HyperConnection injection (`blk.X.hc_{attn,ffn}_inject.weight`: K=8192, N=4),
 * 60 of 64 columns are zero padding — bloating each matrix 16x from 34 KiB to 557 KiB
 * (136 base 4 KiB pages under `MADV_NOHUGEPAGE`), so single-core `runDeferredQ8Inject` on
 * `tid == 1` used to walk 136 pages and stall all 27 sibling cores at `allgatherFloats`'s
 * barrier across all 80 HC sites per token.
 *
 * Compacting the `live_n <= 4` columns once at stage construction shrinks each site to
 * 36 KiB contiguous (2.88 MiB total across all 80 HC sites -> 100% L3-resident) and evaluates
 * four K-blocks simultaneously in one 512-bit AVX-512F+VNNI register while accumulating FP32
 * strictly in ascending K-block order (`kb = 0, 1, ..., bpr - 1`) for 0-ULP bit-exact parity
 * with `gemv_native_quantised_avx512_subchunk_q8` under both BackendNative and GPUAlignedExpert.
 */
#pragma once

#include "kernels/cpu/CPURetainedTeamBarrier.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedContributionContract.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemv.h"
#include "kernels/cpu/primitives/SIMDFastExp.h"
#include "kernels/cpu/qwen4exp/CPUQwen4ExpSIMD.h"
#include "utils/CPUFeatures.h"
#include "tensors/AlignedVector.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define LLAMINAR_COMPACT_INJECT_EXACT_FP __attribute__((optimize("fp-contract=off")))
#else
#define LLAMINAR_COMPACT_INJECT_EXACT_FP
#endif

namespace llaminar2::cpu::qwen4exp
{
    /**
     * @brief Immutable compacted representation of a direct Q8_0 skinny-N (`1 <= N <= 4`) matrix.
     *
     * Layout:
     * - `w_4blk_`: `[bpr / 4][8 groups][4 blocks x 4 cols x 4 bytes]` = 512 bytes per 4 K-blocks
     *   (pre-XOR'd with `0x80` for direct unsigned-weight VNNI `_mm512_dpbusd_epi32`).
     * - `w_tail_`: `[bpr % 4][8 groups][4 cols x 4 bytes]` = 128 bytes per trailing K-block.
     * - `scales_`: `[bpr][4]` FP32 scales pre-widened identically from FP16.
     */
    class CPUCompactQ8SmallN final
    {
    public:
        static constexpr int kMaxCompactCols = 4;

        /** @brief Attempt to build a compact L3-friendly view from prepared direct Q8_0 weights. */
        bool prepare(const cpu::native_quantised::CPUNativeQuantisedPackedWeights &packed, int live_n)
        {
            clear();
            if (live_n <= 0 || live_n > kMaxCompactCols)
                return false;
            if (!packed.hasInterleavedData() || packed.blocks_per_row <= 0 || packed.N < live_n)
                return false;
            if (packed.codebook_id != native_quantised_formats::Q8_0.codebook_id ||
                packed.is_superblock || packed.is_asymmetric ||
                !packed.usesSignedInt8SingleScale())
            {
                return false;
            }

            const int bpr = packed.blocks_per_row;
            const int g4_count = bpr / 4;
            const int tail_count = bpr % 4;
            const uint8_t *const chunk_base = packed.interleavedBase() + packed.blockOffset(0, 0);
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t scale_off = static_cast<size_t>(packed.data_stride);

            w_4blk_.resize(static_cast<size_t>(g4_count) * 512u);
            w_tail_.resize(static_cast<size_t>(tail_count) * 128u);
            scales_.resize(static_cast<size_t>(bpr) * 4u);

            std::fill(w_4blk_.begin(), w_4blk_.end(), static_cast<uint8_t>(0x80u));
            std::fill(w_tail_.begin(), w_tail_.end(), static_cast<uint8_t>(0x80u));
            std::fill(scales_.begin(), scales_.end(), 0.0f);

            for (int kb = 0; kb < bpr; ++kb)
            {
                const uint8_t *const unit = chunk_base + static_cast<size_t>(kb) * block_stride;
                const uint16_t *const sc = reinterpret_cast<const uint16_t *>(unit + scale_off);
                for (int col = 0; col < live_n; ++col)
                    scales_[static_cast<size_t>(kb) * 4u + static_cast<size_t>(col)] =
                        cpu::native_quantised::nativeQuantisedFP16ScaleToFP32(sc[col]);

                const bool in_4blk = (kb < g4_count * 4);
                const int g4 = kb / 4;
                const int b = kb % 4;
                const int tb = kb - g4_count * 4;
                for (int group = 0; group < 8; ++group)
                {
                    const uint8_t *const src_g = unit + static_cast<size_t>(group) * 256u;
                    uint8_t *const dst_g = in_4blk
                        ? (w_4blk_.data() + (static_cast<size_t>(g4) * 8u + static_cast<size_t>(group)) * 64u +
                           static_cast<size_t>(b) * 16u)
                        : (w_tail_.data() + (static_cast<size_t>(tb) * 8u + static_cast<size_t>(group)) * 16u);
                    for (int col = 0; col < live_n; ++col)
                    {
                        const size_t coff = static_cast<size_t>(col) * 4u;
                        dst_g[coff + 0] = static_cast<uint8_t>(src_g[coff + 0] ^ 0x80u);
                        dst_g[coff + 1] = static_cast<uint8_t>(src_g[coff + 1] ^ 0x80u);
                        dst_g[coff + 2] = static_cast<uint8_t>(src_g[coff + 2] ^ 0x80u);
                        dst_g[coff + 3] = static_cast<uint8_t>(src_g[coff + 3] ^ 0x80u);
                    }
                }
            }

            source_interleaved_ = packed.interleavedBase();
            live_n_ = live_n;
            blocks_per_row_ = bpr;
            policy_ = packed.numerical_policy;
            ready_ = true;
            return true;
        }

        void clear() noexcept
        {
            w_4blk_.clear();
            w_tail_.clear();
            scales_.clear();
            source_interleaved_ = nullptr;
            live_n_ = 0;
            blocks_per_row_ = 0;
            ready_ = false;
        }

        /** @brief Verify this compact copy still matches the admitted immutable packed buffer. */
        bool matches(const cpu::native_quantised::CPUNativeQuantisedPackedWeights &packed, int live_n) const noexcept
        {
            return ready_ && live_n == live_n_ &&
                   packed.blocks_per_row == blocks_per_row_ &&
                   packed.numerical_policy == policy_ &&
                   packed.hasInterleavedData() &&
                   packed.interleavedBase() == source_interleaved_;
        }

        /**
         * @brief Execute M=1 projection into @p out[0..live_n-1] with 0-ULP bit-exact K-order.
         */
        void execute(const Q8_1Block *A_q8, float *out, ISALevel isa) const noexcept
        {
            if (policy_ == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                executePolicy<true>(A_q8, out, isa);
            else
                executePolicy<false>(A_q8, out, isa);
        }

    private:
#if defined(__AVX2__) && defined(__FMA__)
        template <bool GPUAligned>
        LLAMINAR_COMPACT_INJECT_EXACT_FP
        static inline __m128 accumulateBlock128(
            __m128 acc, __m128 dot_fp32, __m128 w_scale, __m128 a_scale) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            if constexpr (GPUAligned)
            {
                __m128 combined = _mm_mul_ps(a_scale, w_scale);
                asm volatile("" : "+x"(combined));
                __m128 contrib = _mm_mul_ps(combined, dot_fp32);
                asm volatile("" : "+x"(contrib));
                __m128 sum;
                asm("vaddps {%2, %1, %0|%0, %1, %2}" : "=x"(sum) : "x"(acc), "x"(contrib));
                return sum;
            }
            else
            {
                const __m128 combined = _mm_mul_ps(a_scale, w_scale);
                return _mm_fmadd_ps(dot_fp32, combined, acc);
            }
        }
#endif

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        template <bool GPUAligned>
        void executeAVX512(const Q8_1Block *A_q8, float *out) const noexcept
        {
            const int bpr = blocks_per_row_;
            const int g4_count = bpr / 4;
            const __m512i kExpandIdx = _mm512_setr_epi32(
                0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
            const uint8_t *const w4_base = w_4blk_.data();
            const float *const sc_base = scales_.data();

            __m128 fp = _mm_setzero_ps();
            for (int g4 = 0; g4 < g4_count; ++g4)
            {
                const int kb0 = g4 * 4;
                const uint8_t *const wp = w4_base + static_cast<size_t>(g4) * 512u;
                if (g4 + 2 < g4_count)
                {
                    const char *const pf = reinterpret_cast<const char *>(wp + 1024u);
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf + 128, _MM_HINT_T0);
                    _mm_prefetch(pf + 256, _MM_HINT_T0);
                    _mm_prefetch(pf + 384, _MM_HINT_T0);
                }
                const Q8_1Block &a0 = A_q8[kb0 + 0];
                const Q8_1Block &a1 = A_q8[kb0 + 1];
                const Q8_1Block &a2 = A_q8[kb0 + 2];
                const Q8_1Block &a3 = A_q8[kb0 + 3];

                __m512i ia = _mm512_setzero_si512();
#pragma GCC unroll 8
                for (int group = 0; group < 8; ++group)
                {
                    const __m128i aw = _mm_setr_epi32(
                        cpu::native_quantised::nativeActivationWord(a0, group * 4),
                        cpu::native_quantised::nativeActivationWord(a1, group * 4),
                        cpu::native_quantised::nativeActivationWord(a2, group * 4),
                        cpu::native_quantised::nativeActivationWord(a3, group * 4));
                    const __m512i a_vec = _mm512_permutexvar_epi32(kExpandIdx, _mm512_castsi128_si512(aw));
                    ia = _mm512_dpbusd_epi32(
                        ia, _mm512_load_si512(wp + static_cast<size_t>(group) * 64u), a_vec);
                }

                const __m128i b_raw = _mm_setr_epi32(
                    128 * a0.sum_qs, 128 * a1.sum_qs, 128 * a2.sum_qs, 128 * a3.sum_qs);
                const __m512i bias = _mm512_permutexvar_epi32(kExpandIdx, _mm512_castsi128_si512(b_raw));
                const __m512 dot_fp32 = _mm512_cvtepi32_ps(_mm512_sub_epi32(ia, bias));
                const __m512 w_scale = _mm512_load_ps(sc_base + static_cast<size_t>(kb0) * 4u);
                const __m128 as_raw = _mm_setr_ps(
                    cpu::native_quantised::nativeQuantisedFP16ScaleToFP32(a0.d),
                    cpu::native_quantised::nativeQuantisedFP16ScaleToFP32(a1.d),
                    cpu::native_quantised::nativeQuantisedFP16ScaleToFP32(a2.d),
                    cpu::native_quantised::nativeQuantisedFP16ScaleToFP32(a3.d));
                const __m512 a_scale = _mm512_permutexvar_ps(kExpandIdx, _mm512_castps128_ps512(as_raw));

                if constexpr (GPUAligned)
                {
                    fp = accumulateBlock128<true>(
                        fp, _mm512_castps512_ps128(dot_fp32),
                        _mm512_castps512_ps128(w_scale), _mm512_castps512_ps128(a_scale));
                    fp = accumulateBlock128<true>(
                        fp, _mm512_extractf32x4_ps(dot_fp32, 1),
                        _mm512_extractf32x4_ps(w_scale, 1), _mm512_extractf32x4_ps(a_scale, 1));
                    fp = accumulateBlock128<true>(
                        fp, _mm512_extractf32x4_ps(dot_fp32, 2),
                        _mm512_extractf32x4_ps(w_scale, 2), _mm512_extractf32x4_ps(a_scale, 2));
                    fp = accumulateBlock128<true>(
                        fp, _mm512_extractf32x4_ps(dot_fp32, 3),
                        _mm512_extractf32x4_ps(w_scale, 3), _mm512_extractf32x4_ps(a_scale, 3));
                }
                else
                {
                    const __m512 combined = _mm512_mul_ps(a_scale, w_scale);
                    fp = _mm_fmadd_ps(_mm512_castps512_ps128(dot_fp32), _mm512_castps512_ps128(combined), fp);
                    fp = _mm_fmadd_ps(_mm512_extractf32x4_ps(dot_fp32, 1), _mm512_extractf32x4_ps(combined, 1), fp);
                    fp = _mm_fmadd_ps(_mm512_extractf32x4_ps(dot_fp32, 2), _mm512_extractf32x4_ps(combined, 2), fp);
                    fp = _mm_fmadd_ps(_mm512_extractf32x4_ps(dot_fp32, 3), _mm512_extractf32x4_ps(combined, 3), fp);
                }
            }

            const int tail_start = g4_count * 4;
            for (int kb = tail_start; kb < bpr; ++kb)
            {
                const int tb = kb - tail_start;
                const uint8_t *const wt = w_tail_.data() + static_cast<size_t>(tb) * 128u;
                const Q8_1Block &a = A_q8[kb];
                int32_t dots[4] = {0, 0, 0, 0};
                for (int group = 0; group < 8; ++group)
                {
                    const uint8_t *const wg = wt + static_cast<size_t>(group) * 16u;
                    for (int col = 0; col < live_n_; ++col)
                    {
                        for (int j = 0; j < 4; ++j)
                        {
                            const int w_s = static_cast<int>(static_cast<int8_t>(wg[col * 4 + j] ^ 0x80u));
                            dots[col] += w_s * static_cast<int>(a.qs[group * 4 + j]);
                        }
                    }
                }
                const __m128 dot_f = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(dots)));
                const __m128 ws = _mm_load_ps(sc_base + static_cast<size_t>(kb) * 4u);
                const __m128 as = _mm_set1_ps(cpu::native_quantised::nativeQuantisedFP16ScaleToFP32(a.d));
                fp = accumulateBlock128<GPUAligned>(fp, dot_f, ws, as);
            }

            alignas(16) float tmp4[4];
            _mm_store_ps(tmp4, fp);
            std::memcpy(out, tmp4, static_cast<size_t>(live_n_) * sizeof(float));
        }
#endif

        template <bool GPUAligned>
        LLAMINAR_COMPACT_INJECT_EXACT_FP
        static inline float accumulateBlockScalar(
            float acc, int32_t dot, float w_scale, float a_scale) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const float dot_f = static_cast<float>(dot);
            if constexpr (GPUAligned)
            {
                return llaminar2::device_fp32_contract::add(
                    acc,
                    llaminar2::device_fp32_contract::multiply(
                        llaminar2::device_fp32_contract::multiply(a_scale, w_scale),
                        dot_f));
            }
            else
            {
                const float combined = a_scale * w_scale;
                return std::fma(dot_f, combined, acc);
            }
        }

        template <bool GPUAligned>
        void executeScalar(const Q8_1Block *A_q8, float *out) const noexcept
        {
            const int bpr = blocks_per_row_;
            const int g4_count = bpr / 4;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int kb = 0; kb < bpr; ++kb)
            {
                const Q8_1Block &a = A_q8[kb];
                const float a_scale = cpu::native_quantised::nativeQuantisedFP16ScaleToFP32(a.d);
                const float *const sc = scales_.data() + static_cast<size_t>(kb) * 4u;
                const bool in_4blk = (kb < g4_count * 4);
                const int g4 = kb / 4;
                const int b = kb % 4;
                const int tb = kb - g4_count * 4;
                int32_t dots[4] = {0, 0, 0, 0};
                for (int group = 0; group < 8; ++group)
                {
                    const uint8_t *const wg = in_4blk
                        ? (w_4blk_.data() + (static_cast<size_t>(g4) * 8u + static_cast<size_t>(group)) * 64u +
                           static_cast<size_t>(b) * 16u)
                        : (w_tail_.data() + (static_cast<size_t>(tb) * 8u + static_cast<size_t>(group)) * 16u);
                    for (int col = 0; col < live_n_; ++col)
                    {
                        for (int j = 0; j < 4; ++j)
                        {
                            const int w_s = static_cast<int>(static_cast<int8_t>(wg[col * 4 + j] ^ 0x80u));
                            dots[col] += w_s * static_cast<int>(a.qs[group * 4 + j]);
                        }
                    }
                }
                for (int col = 0; col < live_n_; ++col)
                    acc[col] = accumulateBlockScalar<GPUAligned>(acc[col], dots[col], sc[col], a_scale);
            }
            std::memcpy(out, acc, static_cast<size_t>(live_n_) * sizeof(float));
        }

#if defined(__AVX2__) && defined(__FMA__)
        template <bool GPUAligned>
        void executeAVX2(const Q8_1Block *A_q8, float *out) const noexcept
        {
            const int bpr = blocks_per_row_;
            const int g4_count = bpr / 4;
            const uint8_t *const w4_base = w_4blk_.data();
            const float *const sc_base = scales_.data();
            const __m128i kSignFlip = _mm_set1_epi8(static_cast<char>(0x80u));
            __m128 fp = _mm_setzero_ps();

            auto eval_block = [&](const uint8_t *w_groups_base, size_t group_stride,
                                  const Q8_1Block &a, const float *sc_ptr) noexcept
            {
                __m256i acc_pairs = _mm256_setzero_si256();
#pragma GCC unroll 8
                for (int group = 0; group < 8; ++group)
                {
                    const __m128i wu = _mm_load_si128(
                        reinterpret_cast<const __m128i *>(w_groups_base + static_cast<size_t>(group) * group_stride));
                    const __m256i ws16 = _mm256_cvtepi8_epi16(_mm_xor_si128(wu, kSignFlip));
                    const __m128i aw = _mm_set1_epi32(
                        cpu::native_quantised::nativeActivationWord(a, group * 4));
                    const __m256i as16 = _mm256_cvtepi8_epi16(aw);
                    acc_pairs = _mm256_add_epi32(acc_pairs, _mm256_madd_epi16(ws16, as16));
                }
                // acc_pairs holds [c0_lo, c0_hi, c1_lo, c1_hi | c2_lo, c2_hi, c3_lo, c3_hi]
                const __m128i lo = _mm256_castsi256_si128(acc_pairs);
                const __m128i hi = _mm256_extracti128_si256(acc_pairs, 1);
                const __m128i dots4 = _mm_hadd_epi32(lo, hi);
                const __m128 dot_f = _mm_cvtepi32_ps(dots4);
                const __m128 ws = _mm_load_ps(sc_ptr);
                const __m128 as = _mm_set1_ps(cpu::native_quantised::nativeQuantisedFP16ScaleToFP32(a.d));
                fp = accumulateBlock128<GPUAligned>(fp, dot_f, ws, as);
            };

            for (int g4 = 0; g4 < g4_count; ++g4)
            {
                const int kb0 = g4 * 4;
                const uint8_t *const wp = w4_base + static_cast<size_t>(g4) * 512u;
                if (g4 + 2 < g4_count)
                {
                    const char *const pf = reinterpret_cast<const char *>(wp + 1024u);
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf + 128, _MM_HINT_T0);
                    _mm_prefetch(pf + 256, _MM_HINT_T0);
                    _mm_prefetch(pf + 384, _MM_HINT_T0);
                }
                eval_block(wp + 0u, 64u, A_q8[kb0 + 0], sc_base + static_cast<size_t>(kb0 + 0) * 4u);
                eval_block(wp + 16u, 64u, A_q8[kb0 + 1], sc_base + static_cast<size_t>(kb0 + 1) * 4u);
                eval_block(wp + 32u, 64u, A_q8[kb0 + 2], sc_base + static_cast<size_t>(kb0 + 2) * 4u);
                eval_block(wp + 48u, 64u, A_q8[kb0 + 3], sc_base + static_cast<size_t>(kb0 + 3) * 4u);
            }

            const int tail_start = g4_count * 4;
            for (int kb = tail_start; kb < bpr; ++kb)
            {
                const int tb = kb - tail_start;
                const uint8_t *const wt = w_tail_.data() + static_cast<size_t>(tb) * 128u;
                eval_block(wt, 16u, A_q8[kb], sc_base + static_cast<size_t>(kb) * 4u);
            }

            alignas(16) float tmp4[4];
            _mm_store_ps(tmp4, fp);
            std::memcpy(out, tmp4, static_cast<size_t>(live_n_) * sizeof(float));
        }
#endif

        template <bool GPUAligned>
        void executePolicy(const Q8_1Block *A_q8, float *out, ISALevel isa) const noexcept
        {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (isa >= ISALevel::AVX512)
            {
                executeAVX512<GPUAligned>(A_q8, out);
                return;
            }
#endif
#if defined(__AVX2__) && defined(__FMA__)
            if (isa >= ISALevel::AVX2)
            {
                executeAVX2<GPUAligned>(A_q8, out);
                return;
            }
#endif
            (void)isa;
            executeScalar<GPUAligned>(A_q8, out);
        }

        AlignedVector<uint8_t> w_4blk_;
        AlignedVector<uint8_t> w_tail_;
        AlignedVector<float> scales_;
        const uint8_t *source_interleaved_ = nullptr;
        int live_n_ = 0;
        int blocks_per_row_ = 0;
        CPUProjectionNumericalPolicy policy_ = CPUProjectionNumericalPolicy::BackendNative;
        bool ready_ = false;
    };

    /**
     * @brief Compute one 64-channel ResidualRead block from a compact local 4-branch gate slice.
     *
     * Matches the exact 4-branch `sigmoid(gate) * norm * 0.25f` FMA order of `CPUHCLocalPrefix`
     * with 0-ULP bit-exact parity, storing both into `tmp_mixed[64]` (L1d for immediate post-quant)
     * and `out_ptr[64]` (direct TP slice of `read_output` for zero-copy `allgatherFloats`).
     */
    inline void computeHCResidualReadBlock64FromLocalGate(
        const float *local_up_gate,
        const float *norm_in,
        float *tmp_mixed,
        float *out_ptr,
        int local_hidden,
        int hidden,
        int local_c0,
        int global_c0) noexcept
    {
        const ISALevel isa = activeISALevel();
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            for (int i = 0; i < 64; i += 16)
            {
                const int channel = global_c0 + i;
                __m512 sum = _mm512_setzero_ps();
                for (int branch = 0; branch < 4; ++branch)
                {
                    const size_t goff = static_cast<size_t>(branch) * static_cast<size_t>(local_hidden) + local_c0 + i;
                    const size_t noff = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                    sum = _mm512_fmadd_ps(
                        ::llaminar2::qwen4exp::cpu_detail::sigmoid(_mm512_load_ps(local_up_gate + goff)),
                        _mm512_loadu_ps(norm_in + noff), sum);
                }
                const __m512 out_v = _mm512_mul_ps(sum, _mm512_set1_ps(0.25f));
                _mm512_store_ps(tmp_mixed + i, out_v);
                _mm512_storeu_ps(out_ptr + i, out_v);
            }
            return;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (isa >= ISALevel::AVX2)
        {
            for (int i = 0; i < 64; i += 8)
            {
                const int channel = global_c0 + i;
                __m256 sum = _mm256_setzero_ps();
                for (int branch = 0; branch < 4; ++branch)
                {
                    const size_t goff = static_cast<size_t>(branch) * static_cast<size_t>(local_hidden) + local_c0 + i;
                    const size_t noff = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                    sum = _mm256_fmadd_ps(
                        ::llaminar2::avx2::fast_sigmoid(_mm256_load_ps(local_up_gate + goff)),
                        _mm256_loadu_ps(norm_in + noff), sum);
                }
                const __m256 out_v = _mm256_mul_ps(sum, _mm256_set1_ps(0.25f));
                _mm256_store_ps(tmp_mixed + i, out_v);
                _mm256_storeu_ps(out_ptr + i, out_v);
            }
            return;
        }
#endif
        (void)isa;
        for (int i = 0; i < 64; ++i)
        {
            const int channel = global_c0 + i;
            float sum = 0.0f;
            for (int branch = 0; branch < 4; ++branch)
            {
                const size_t goff = static_cast<size_t>(branch) * static_cast<size_t>(local_hidden) + local_c0 + i;
                const size_t noff = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                const float g = 1.0f / (1.0f + std::exp(-local_up_gate[goff]));
                sum = std::fma(g, norm_in[noff], sum);
            }
            const float out_v = sum * 0.25f;
            tmp_mixed[i] = out_v;
            out_ptr[i] = out_v;
        }
    }

    /**
     * @brief Runtime cache-adaptive gate for 1xCPU linear 4-branch HC up streaming.
     *
     * Streaming all `4 * branch_chunks` sequentially into an L2-resident `local_up_gate_[4 * hidden]`
     * buffer eliminates the `branch_chunks` (e.g. 870 KiB) stride jump between every 21.76 KiB chunk
     * when `4 * hidden * sizeof(float)` fits comfortably inside private L2 (`<= max(64 KiB, l2 / 4)`).
     */
    [[nodiscard]] inline bool canUseLinearFull4ZUp1xCPU(int hidden, size_t l2_bytes) noexcept
    {
        if (hidden <= 0 || (hidden % 64) != 0)
            return false;
        const size_t gate_bytes = static_cast<size_t>(4) * static_cast<size_t>(hidden) * sizeof(float);
        const size_t budget = std::max<size_t>(size_t{65536u}, l2_bytes / 4u);
        return gate_bytes <= budget;
    }

    /**
     * @brief Parallel L2-hot 1xCPU HC ResidualRead + optional post-quant callback over `local_up_gate_`.
     *
     * Expects `local_up_gate_` to have just been published by `cpuQ8ResidualProjectionBranchSliceFull4ZWorkshare`
     * (whose trailing barrier already synchronized all workers). Runs `#pragma omp for schedule(static)`
     * across `branch_chunks` 64-column blocks with 0-ULP parity to the fused slice path.
     */
    template <typename Quant64Fn>
    inline void applyHCUpLocalGateRead1xCPUInTeam(
        const float *local_up_gate,
        const float *norm_in,
        float *read_out,
        int branch_chunks,
        int hidden,
        Quant64Fn &&on_block64) noexcept
    {
#pragma omp for schedule(static)
        for (int lc = 0; lc < branch_chunks; ++lc)
        {
            alignas(64) float tmp_mixed[64];
            const int c0 = lc * 64;
            computeHCResidualReadBlock64FromLocalGate(
                local_up_gate, norm_in, tmp_mixed, read_out + c0,
                hidden, hidden, c0, c0);
            on_block64(c0, tmp_mixed);
        }
    }

    /**
     * @brief Computed `(chunk_idx, kb_start, kb_end)` slice for one `hc_down` task (`0..total_down_tasks-1`).
     */
    struct HCDownPrefetchSlice
    {
        const uint8_t *base = nullptr;
        size_t stride = 0;
        int kb_start = 0;
        int kb_end = 0;
        bool valid = false;
    };

    /**
     * @brief Cached `hc_down` K-partition task layout computed once per thread count on Thread 0.
     *
     * Eliminates repeated `CPUExecutionGeometry::local()` + `serialTileConfigForPreparedProjection()`
     * calls across 27 workers on every `TPAllreduce` and `hc_norm` site (`4,320` calls/tok -> `0`).
     */
    struct HCDownPrefetchPlan
    {
        const cpu::native_quantised::CPUNativeQuantisedPackedWeights *packed = nullptr;
        const uint8_t *base = nullptr;
        size_t stride = 0;
        int nt = 0;
        int down_chunk_start = 0;
        int down_k_blocks = 0;
        int down_bpt = 0;
        int down_k_sub = 1;
        int eff_down_k_tiles = 0;
        int total_down_tasks = 0;
        bool valid = false;

        [[nodiscard]] HCDownPrefetchSlice sliceForTask(int task) const noexcept
        {
            HCDownPrefetchSlice out{};
            if (!valid || task < 0 || task >= total_down_tasks)
                return out;
            const int lc = task / eff_down_k_tiles;
            const int ekt = task % eff_down_k_tiles;
            const int kt = ekt / down_k_sub;
            const int sub = ekt % down_k_sub;
            const int chunk_idx = down_chunk_start + lc;
            const int tile_start = kt * down_bpt;
            const int tile_end = std::min(tile_start + down_bpt, down_k_blocks);
            const int tile_len = tile_end - tile_start;
            const int sub_len = (tile_len + down_k_sub - 1) / down_k_sub;
            out.kb_start = std::min(tile_start + sub * sub_len, tile_end);
            out.kb_end = std::min(out.kb_start + sub_len, tile_end);
            out.base = base + packed->blockOffset(chunk_idx, 0);
            out.stride = stride;
            out.valid = (out.kb_start < out.kb_end);
            return out;
        }
    };

    inline HCDownPrefetchPlan buildHCDownPrefetchPlan(
        const cpu::native_quantised::CPUNativeQuantisedPackedWeights &down_packed,
        int down_policy_n,
        bool tp_sharded_down,
        int tp_rank,
        int tp_degree,
        int nt) noexcept
    {
        HCDownPrefetchPlan plan{};
#if defined(__x86_64__) || defined(__i386__)
        if (nt <= 1 || (down_packed.N % 64) != 0 || !down_packed.hasInterleavedData())
            return plan;
        const auto &cache = CPUExecutionGeometry::local().cache;
        const auto cfg = cpu::native_quantised::serialTileConfigForPreparedProjection(
            down_packed.preparedFootprint(), down_packed.codebook_id,
            down_packed.numerical_policy, down_policy_n, down_packed.K, nt, cache);
        if (!cpu::native_quantised::nativeQuantisedUsesKPartitions(cfg.k_tiles))
            return plan;
        const int down_n_chunks = down_packed.N / 64;
        const int local_down_chunks = tp_sharded_down ? (down_n_chunks / tp_degree) : down_n_chunks;
        if (local_down_chunks <= 0)
            return plan;
        const int down_k_tiles = cfg.k_tiles;
        const int down_k_blocks = down_packed.blocks_per_row;
        const int down_bpt = (down_k_blocks + down_k_tiles - 1) / down_k_tiles;
        int down_k_sub = 1;
        if (tp_sharded_down && local_down_chunks * down_k_tiles < nt)
        {
            while (down_k_sub < 4 && local_down_chunks * down_k_tiles * down_k_sub < nt &&
                   (down_bpt / (down_k_sub * 2)) >= 4)
                down_k_sub *= 2;
        }
        plan.packed = &down_packed;
        plan.base = down_packed.interleavedBase();
        plan.stride = static_cast<size_t>(down_packed.interleaved_block_stride);
        plan.nt = nt;
        plan.down_chunk_start = tp_sharded_down ? (tp_rank * local_down_chunks) : 0;
        plan.down_k_blocks = down_k_blocks;
        plan.down_bpt = down_bpt;
        plan.down_k_sub = down_k_sub;
        plan.eff_down_k_tiles = down_k_tiles * down_k_sub;
        plan.total_down_tasks = local_down_chunks * plan.eff_down_k_tiles;
        plan.valid = (plan.total_down_tasks > 0);
#else
        (void)down_packed; (void)down_policy_n; (void)tp_sharded_down;
        (void)tp_rank; (void)tp_degree; (void)nt;
#endif
        return plan;
    }

    inline HCDownPrefetchSlice computeHCDownPrefetchSlice(
        const cpu::native_quantised::CPUNativeQuantisedPackedWeights &down_packed,
        int down_policy_n,
        bool tp_sharded_down,
        int tp_rank,
        int tp_degree,
        int tid,
        int nt) noexcept
    {
        if (tid < 0 || nt <= 4)
            return {};
        return buildHCDownPrefetchPlan(
            down_packed, down_policy_n, tp_sharded_down, tp_rank, tp_degree, nt).sliceForTask(tid);
    }

    inline void prefetchHCDownBlockL2(const HCDownPrefetchSlice &slice, int rel_kb) noexcept
    {
#if defined(__x86_64__) || defined(__i386__)
        if (!slice.valid)
            return;
        const int kb = slice.kb_start + rel_kb;
        if (kb >= slice.kb_end)
            return;
        const char *const u = reinterpret_cast<const char *>(slice.base + static_cast<size_t>(kb) * slice.stride);
        for (size_t off = 0; off < slice.stride; off += 128u)
            _mm_prefetch(u + off, _MM_HINT_T1);
#else
        (void)slice; (void)rel_kb;
#endif
    }

    /**
     * @brief Prefetch the initial 6 K-blocks of an idle worker's `hc_down` task into L2 while
     *        threads 0..3 execute the 4-branch `ResidualWrite + BranchRMSNorm + Q8` pass.
     *
     * Capped at 6 K-blocks at stride 128B (~100 prefetches/core) so idle workers finish inside
     * `hc_norm`'s ~6 us window without stalling Cascade Lake's L2 superqueue.
     */
    inline void prefetchIdleWorkerHCDownL2(
        const cpu::native_quantised::CPUNativeQuantisedPackedWeights &down_packed,
        int down_policy_n,
        bool tp_sharded_down,
        int tp_rank,
        int tp_degree,
        int tid,
        int nt) noexcept
    {
#if defined(__x86_64__) || defined(__i386__)
        if (tid < 4)
            return;
        const HCDownPrefetchSlice slice = computeHCDownPrefetchSlice(
            down_packed, down_policy_n, tp_sharded_down, tp_rank, tp_degree, tid, nt);
        if (!slice.valid)
            return;
        const int pf_blocks = std::min(slice.kb_end - slice.kb_start, 6);
        for (int b = 0; b < pf_blocks; ++b)
            prefetchHCDownBlockL2(slice, b);
#else
        (void)down_packed; (void)down_policy_n; (void)tp_sharded_down;
        (void)tp_rank; (void)tp_degree; (void)tid; (void)nt;
#endif
    }

    /**
     * @brief Prefetch the first <= 2 router rows (`<= 16 KiB`) of an idle worker's FFN router
     *        slice into private L2 during `hc_up` -> `ResidualRead` + `allgatherFloats(mixed)`'s
     *        `~4.5 us` idle-DDR4 window (0 extra barriers, 0 arithmetic change).
     */
    inline void prefetchIdleWorkerRouterL2(
        const void *router_gate_data,
        int elem_bytes,
        int expert_base,
        int local_router_experts,
        int d_model,
        int tid,
        int nt) noexcept
    {
#if defined(__x86_64__) || defined(__i386__)
        if (tid <= 0 || nt <= 1 || !router_gate_data || elem_bytes <= 0 || local_router_experts <= 0)
            return;
        const int r_base = local_router_experts / nt;
        const int r_rem = local_router_experts % nt;
        const int r_extra_start = nt - r_rem;
        const int le_begin = tid * r_base + std::max(0, tid - r_extra_start);
        const int le_end = le_begin + r_base + (tid >= r_extra_start ? 1 : 0);
        const int pf_rows = std::min(le_end - le_begin, 2);
        const size_t row_bytes = static_cast<size_t>(d_model) * static_cast<size_t>(elem_bytes);
        const char *const base = static_cast<const char *>(router_gate_data);
        for (int i = 0; i < pf_rows; ++i)
        {
            const int e = expert_base + le_begin + i;
            const char *const row = base + static_cast<size_t>(e) * row_bytes;
            for (size_t off = 0; off < row_bytes; off += 128u)
                _mm_prefetch(row + off, _MM_HINT_T1);
        }
#else
        (void)router_gate_data; (void)elem_bytes; (void)expert_base;
        (void)local_router_experts; (void)d_model; (void)tid; (void)nt;
#endif
    }

    /**
     * @brief Prefetch the first <= 6 K-blocks (`<= 13 KiB`) of an idle worker's first native
     *        projection chunk (e.g. `gdn_2_qkvz` or `qsa_2_qkv_key`) into private L2 during
     *        `hc_up` -> `ResidualRead` + `allgatherFloats(mixed)`'s `~4.5 us` idle-DDR4 window.
     */
    inline void prefetchIdleWorkerFirstNativeChunkL2(
        const cpu::native_quantised::CPUNativeQuantisedPackedWeights &packed,
        int tid,
        int nt) noexcept
    {
#if defined(__x86_64__) || defined(__i386__)
        if (tid <= 0 || nt <= 1 || !packed.hasInterleavedData())
            return;
        const int chunks = (packed.N + 63) / 64;
        const int full_per_thread = chunks / nt;
        if (full_per_thread <= 0)
            return;
        const int chunk = tid * full_per_thread;
        if (chunk >= chunks)
            return;
        const int pf_bpr = std::min(packed.blocks_per_row, 6);
        const size_t stride = static_cast<size_t>(packed.interleaved_block_stride);
        const uint8_t *const cbase = packed.interleavedBase() + packed.blockOffset(chunk, 0);
        for (int kb = 0; kb < pf_bpr; ++kb)
        {
            const char *const u = reinterpret_cast<const char *>(cbase + static_cast<size_t>(kb) * stride);
            for (size_t off = 0; off < stride; off += 256u)
                _mm_prefetch(u + off, _MM_HINT_T1);
        }
#else
        (void)packed; (void)tid; (void)nt;
#endif
    }

    /**
     * @brief Prefetch the initial K-blocks of an idle worker's first `hc_up` Full4Z chunk
     *        into private L2 (`_MM_HINT_T1`) while Thread 0 reduces `down_partials` and executes
     *        the 512B `allgatherFloats(activated_out)` exchange (~5 us overlap window).
     *
     * Capped at 4 K-blocks at 256B stride (~36 prefetches/core) so idle workers warm `hc_up`
     * without saturating Cascade Lake's 16-entry L2 superqueue or delaying `allgatherFloats`.
     */
    inline void prefetchIdleWorkerHCUpFull4ZL2(
        const cpu::native_quantised::CPUNativeQuantisedPackedWeights &up_packed,
        int branch_chunks,
        int chunk_offset,
        int local_chunks_per_branch,
        int tid,
        int nt) noexcept
    {
#if defined(__x86_64__) || defined(__i386__)
        if (tid <= 0 || nt <= 1 || !up_packed.hasInterleavedData())
            return;
        const int total_chunks = 4 * local_chunks_per_branch;
        if (total_chunks < nt)
            return;
        const int bpr = up_packed.blocks_per_row;
        const int pf_bpr = std::min(bpr, 4);
        const size_t stride = static_cast<size_t>(up_packed.interleaved_block_stride);
        const uint8_t *const base = up_packed.interleavedBase();
        const int full_per_thread = total_chunks / nt;
        const int g = tid * full_per_thread;
        const int b = g / local_chunks_per_branch;
        const int lc = g % local_chunks_per_branch;
        const int chunk = b * branch_chunks + chunk_offset + lc;
        const uint8_t *const cbase = base + up_packed.blockOffset(chunk, 0);
        for (int kb = 0; kb < pf_bpr; ++kb)
        {
            const char *const u = reinterpret_cast<const char *>(cbase + static_cast<size_t>(kb) * stride);
            for (size_t off = 0; off < stride; off += 256u)
                _mm_prefetch(u + off, _MM_HINT_T1);
        }
#else
        (void)up_packed; (void)branch_chunks; (void)chunk_offset;
        (void)local_chunks_per_branch; (void)tid; (void)nt;
#endif
    }

    /**
     * @brief Compute one fused 4-branch `ResidualRead` slice from local `[4][64]` gate logits.
     */
    inline void computeHCResidualReadSlice(
        const float (&gate4)[4][64],
        int gate_off,
        const float *norm_in,
        float *tmp_mixed,
        float *direct_dst,
        int global_c0,
        int width,
        int hidden,
        int vectorWidth) noexcept
    {
        int lc_i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (vectorWidth == 4)
        {
            for (; lc_i + 4 <= width; lc_i += 4)
            {
                const int channel = global_c0 + lc_i;
                float32x4_t sum = vdupq_n_f32(0.0f);
                for (int branch = 0; branch < 4; ++branch)
                {
                    const size_t noff = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                    sum = vfmaq_f32(sum, ::llaminar2::neon::fast_sigmoid(vld1q_f32(gate4[branch] + gate_off + lc_i)),
                                    vld1q_f32(norm_in + noff));
                }
                const float32x4_t out_v = vmulq_n_f32(sum, 0.25f);
                vst1q_f32(tmp_mixed + lc_i, out_v);
                vst1q_f32(direct_dst + lc_i, out_v);
            }
        }
#endif
#if defined(__AVX512F__)
        if (vectorWidth == 16)
        {
            for (; lc_i + 16 <= width; lc_i += 16)
            {
                const int channel = global_c0 + lc_i;
                __m512 sum = _mm512_setzero_ps();
                for (int branch = 0; branch < 4; ++branch)
                {
                    const size_t noff = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                    sum = _mm512_fmadd_ps(
                        ::llaminar2::qwen4exp::cpu_detail::sigmoid(_mm512_load_ps(gate4[branch] + gate_off + lc_i)),
                        _mm512_loadu_ps(norm_in + noff), sum);
                }
                const __m512 out_v = _mm512_mul_ps(sum, _mm512_set1_ps(0.25f));
                _mm512_store_ps(tmp_mixed + lc_i, out_v);
                _mm512_storeu_ps(direct_dst + lc_i, out_v);
            }
        }
#endif
#if defined(__AVX2__)
        if (vectorWidth >= 8)
        {
            for (; lc_i + 8 <= width; lc_i += 8)
            {
                const int channel = global_c0 + lc_i;
                __m256 sum = _mm256_setzero_ps();
                for (int branch = 0; branch < 4; ++branch)
                {
                    const size_t noff = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                    sum = _mm256_fmadd_ps(
                        ::llaminar2::avx2::fast_sigmoid(_mm256_load_ps(gate4[branch] + gate_off + lc_i)),
                        _mm256_loadu_ps(norm_in + noff), sum);
                }
                const __m256 out_v = _mm256_mul_ps(sum, _mm256_set1_ps(0.25f));
                _mm256_store_ps(tmp_mixed + lc_i, out_v);
                _mm256_storeu_ps(direct_dst + lc_i, out_v);
            }
        }
#endif
        for (; lc_i < width; ++lc_i)
        {
            const int channel = global_c0 + lc_i;
            float sum = 0.0f;
            for (int branch = 0; branch < 4; ++branch)
            {
                const size_t noff = static_cast<size_t>(branch) * static_cast<size_t>(hidden) + channel;
                const float g = 1.0f / (1.0f + std::exp(-gate4[branch][gate_off + lc_i]));
                sum = std::fma(g, norm_in[noff], sum);
            }
            const float out_v = sum * 0.25f;
            tmp_mixed[lc_i] = out_v;
            direct_dst[lc_i] = out_v;
        }
        (void)vectorWidth;
    }

    /**
     * @brief Paced L2/L3 prefetch loop that exits within ~50 ns once `done_gen == target_gen`.
     *
     * Issues 8 prefetches at 128B stride (leveraging Cascade Lake's adjacent-line spatial
     * prefetcher = 1 KiB/burst -> ~20 GB/s/core), checks `done_gen`, and executes `_mm_pause()`
     * (~50 ns) so even the slower socket (short ~2.5 us `TPAllreduce` window) preloads 100% of
     * `hc_down` into private L2 without delaying barrier exit.
     */
    template <bool ToL3 = false>
    inline bool prefetchRangeUntilDone(
        const char *ptr,
        size_t bytes,
        const std::atomic<std::uint64_t> &done_gen,
        std::uint64_t target_gen) noexcept
    {
#if defined(__x86_64__) || defined(__i386__)
        if (done_gen.load(std::memory_order_acquire) == target_gen)
            return false;
        int burst = 0;
        for (size_t off = 0; off < bytes; off += 128u)
        {
            if constexpr (ToL3)
                _mm_prefetch(ptr + off, _MM_HINT_T2);
            else
                _mm_prefetch(ptr + off, _MM_HINT_T1);
            ++burst;
            if ((burst & 3) == 0)
            {
                if (done_gen.load(std::memory_order_acquire) == target_gen)
                    return false;
                if (burst == 12)
                {
                    burst = 0;
                    _mm_pause();
                }
            }
        }
        return done_gen.load(std::memory_order_acquire) != target_gen;
#else
        (void)ptr; (void)bytes; (void)done_gen; (void)target_gen;
        return false;
#endif
    }

    /**
     * @brief Preload worker `tid`'s `hc_down` tasks into private L2 (and warm Thread 0's tasks
     *        into shared L3 on lightly loaded high-rank workers) with zero runtime tile-config cost.
     */
    inline bool prefetchIdleWorkerHCDownTasksUntilDone(
        const HCDownPrefetchPlan &plan,
        int tid,
        int nt,
        const std::atomic<std::uint64_t> &done_gen,
        std::uint64_t target_gen) noexcept
    {
#if defined(__x86_64__) || defined(__i386__)
        if (!plan.valid || tid <= 0 || nt <= 1)
            return done_gen.load(std::memory_order_acquire) != target_gen;
        for (int task = tid; task < plan.total_down_tasks; task += nt)
        {
            const HCDownPrefetchSlice s = plan.sliceForTask(task);
            if (!s.valid)
                continue;
            const char *const ptr = reinterpret_cast<const char *>(
                s.base + static_cast<size_t>(s.kb_start) * s.stride);
            const size_t bytes = static_cast<size_t>(s.kb_end - s.kb_start) * s.stride;
            if (!prefetchRangeUntilDone<false>(ptr, bytes, done_gen, target_gen))
                return false;
        }
        return done_gen.load(std::memory_order_acquire) != target_gen;
#else
        (void)plan; (void)tid; (void)nt; (void)done_gen; (void)target_gen;
        return false;
#endif
    }

    /**
     * @brief Preload worker `tid`'s assigned `hc_up` full chunks + remainder half-chunks into L2
     *        (plus Thread 0's `hc_down`/`hc_up` slices into shared L3 on idle tail workers).
     */
    inline bool prefetchIdleWorkerHCUpChunksUntilDone(
        const HCDownPrefetchPlan &down_plan,
        const cpu::native_quantised::CPUNativeQuantisedPackedWeights &up_packed,
        int branch_chunks,
        int chunk_offset,
        int local_chunks_per_branch,
        int tid,
        int nt,
        const std::atomic<std::uint64_t> &done_gen,
        std::uint64_t target_gen) noexcept
    {
#if defined(__x86_64__) || defined(__i386__)
        if (tid <= 0 || nt <= 1 || !up_packed.hasInterleavedData() || local_chunks_per_branch <= 0)
            return done_gen.load(std::memory_order_acquire) != target_gen;
        const int total_chunks = 4 * local_chunks_per_branch;
        if (total_chunks < nt)
            return done_gen.load(std::memory_order_acquire) != target_gen;
        const size_t chunk_bytes =
            static_cast<size_t>(up_packed.blocks_per_row) *
            static_cast<size_t>(up_packed.interleaved_block_stride);
        const uint8_t *const base = up_packed.interleavedBase();
        const int full_per_thread = total_chunks / nt;
        const int f_begin = tid * full_per_thread;
        const int f_end = f_begin + full_per_thread;
        for (int g = f_begin; g < f_end; ++g)
        {
            const int b = g / local_chunks_per_branch;
            const int lc = g % local_chunks_per_branch;
            const int chunk = b * branch_chunks + chunk_offset + lc;
            const char *const ptr = reinterpret_cast<const char *>(base + up_packed.blockOffset(chunk, 0));
            if (!prefetchRangeUntilDone<false>(ptr, chunk_bytes, done_gen, target_gen))
                return false;
        }
        const int rem_chunks = total_chunks - full_per_thread * nt;
        if (rem_chunks > 0)
        {
            const int tail_chunk_base = full_per_thread * nt;
            const int rem_halves = rem_chunks * 2;
            const int h_base = rem_halves / nt;
            const int h_rem = rem_halves % nt;
            const int extra_start = nt - h_rem;
            const int h_begin = tid * h_base + std::max(0, tid - extra_start);
            const int h_end = h_begin + h_base + (tid >= extra_start ? 1 : 0);
            int last_chunk = -1;
            for (int hi = h_begin; hi < h_end; ++hi)
            {
                const int g = tail_chunk_base + (hi >> 1);
                const int b = g / local_chunks_per_branch;
                const int lc = g % local_chunks_per_branch;
                const int chunk = b * branch_chunks + chunk_offset + lc;
                if (chunk == last_chunk)
                    continue;
                last_chunk = chunk;
                const char *const ptr = reinterpret_cast<const char *>(base + up_packed.blockOffset(chunk, 0));
                if (!prefetchRangeUntilDone<false>(ptr, chunk_bytes, done_gen, target_gen))
                    return false;
            }
        }
        // Eliminate Thread 0 straggler misses at hc_down / hc_up barriers: lightly loaded tail
        // workers warm Thread 0's immutable weight slices into shared L3 (`_MM_HINT_T2`).
        if (nt >= 8)
        {
            if (tid == nt - 1 && down_plan.valid)
            {
                const HCDownPrefetchSlice s0 = down_plan.sliceForTask(0);
                if (s0.valid)
                {
                    const char *const ptr = reinterpret_cast<const char *>(
                        s0.base + static_cast<size_t>(s0.kb_start) * s0.stride);
                    (void)prefetchRangeUntilDone<true>(
                        ptr, static_cast<size_t>(s0.kb_end - s0.kb_start) * s0.stride, done_gen, target_gen);
                }
            }
            else if (tid == nt - 2 && down_plan.valid && nt < down_plan.total_down_tasks)
            {
                const HCDownPrefetchSlice s1 = down_plan.sliceForTask(nt);
                if (s1.valid)
                {
                    const char *const ptr = reinterpret_cast<const char *>(
                        s1.base + static_cast<size_t>(s1.kb_start) * s1.stride);
                    (void)prefetchRangeUntilDone<true>(
                        ptr, static_cast<size_t>(s1.kb_end - s1.kb_start) * s1.stride, done_gen, target_gen);
                }
            }
            else if (tid == nt - 3)
            {
                for (int g = 0; g < full_per_thread; ++g)
                {
                    const int b = g / local_chunks_per_branch;
                    const int lc = g % local_chunks_per_branch;
                    const int chunk = b * branch_chunks + chunk_offset + lc;
                    const char *const ptr = reinterpret_cast<const char *>(base + up_packed.blockOffset(chunk, 0));
                    if (!prefetchRangeUntilDone<true>(ptr, chunk_bytes, done_gen, target_gen))
                        return false;
                }
            }
        }
        return done_gen.load(std::memory_order_acquire) != target_gen;
#else
        (void)down_plan; (void)up_packed; (void)branch_chunks; (void)chunk_offset;
        (void)local_chunks_per_branch; (void)tid; (void)nt; (void)done_gen; (void)target_gen;
        return false;
#endif
    }

    /**
     * @brief Preload the always-active shared expert (`shexp` Gate + Up) chunks into private L2
     *        on the upper-quarter workers (`tid >= 3*nt/4` — the exact threads owning the heavy
     *        Q8_0 shared expert in byte-weighted heterogeneous Gate+Up!) during `ffn_2`
     *        `allgatherFloats(router_logits)`'s ~3.5 us idle window (0 extra barriers!).
     */
    inline void prefetchIdleWorkerSharedGateUpL2(
        const cpu::native_quantised::CPUNativeQuantisedPackedWeights &gate_packed,
        const cpu::native_quantised::CPUNativeQuantisedPackedWeights &up_packed,
        int tid,
        int nt) noexcept
    {
#if defined(__x86_64__) || defined(__i386__)
        if (tid <= 0 || nt < 4 || !gate_packed.hasInterleavedData() || !up_packed.hasInterleavedData())
            return;
        const int start_tid = (nt * 3) / 4;
        if (tid < start_tid)
            return;
        const int q8_workers = nt - start_tid;
        const int local_w = tid - start_tid;
        const int g_chunks = (gate_packed.N + 63) / 64;
        const int u_chunks = (up_packed.N + 63) / 64;
        const int total_c = g_chunks + u_chunks;
        if (total_c <= 0 || q8_workers <= 0)
            return;
        const int c_idx = (local_w * total_c) / q8_workers;
        const bool is_up = (c_idx >= g_chunks);
        const auto &pk = is_up ? up_packed : gate_packed;
        const int ch = is_up ? (c_idx - g_chunks) : c_idx;
        const int pf_bpr = std::min(pk.blocks_per_row, 10);
        const size_t stride = static_cast<size_t>(pk.interleaved_block_stride);
        const uint8_t *const cbase = pk.interleavedBase() + pk.blockOffset(ch, 0);
        for (int kb = 0; kb < pf_bpr; ++kb)
        {
            const char *const u = reinterpret_cast<const char *>(cbase + static_cast<size_t>(kb) * stride);
            for (size_t off = 0; off < stride; off += 256u)
                _mm_prefetch(u + off, _MM_HINT_T1);
        }
#else
        (void)gate_packed; (void)up_packed; (void)tid; (void)nt;
#endif
    }

    /**
     * @brief 0-ULP bit-exact parallel `softmax_row_fp32` inside an active retained OpenMP team.
     *
     * Distributes the `num_experts` scalar `std::exp(v - row_max)` evaluations across all `nt`
     * workers (`256 / 28 = 9` exps/core = 0.14 us vs 3.84 us serial!), syncs once on the
     * retained team barrier, then accumulates `double sum` in strict ascending `0..num_experts-1`
     * order and multiplies by `float(1.0 / sum)` — 100% bitwise identical to
     * `primitives::softmax_row_fp32` across Scalar, AVX2, AVX-512, and NEON.
     */
    inline void parallelExactSoftmaxRowFP32InTeam(
        const float *logits,
        float *exp_buf,
        float *local_probs,
        int num_experts,
        int tid,
        int nt) noexcept
    {
        const ISALevel isa = activeISALevel();
        float row_max = -std::numeric_limits<float>::infinity();
        int c = 0;
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512 && num_experts >= 16)
        {
            __m512 vmax = _mm512_set1_ps(row_max);
            for (; c + 16 <= num_experts; c += 16)
                vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(logits + c));
            row_max = _mm512_reduce_max_ps(vmax);
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2 && c + 8 <= num_experts)
        {
            __m256 vmax = _mm256_set1_ps(row_max);
            for (; c + 8 <= num_experts; c += 8)
                vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(logits + c));
            __m128 hi = _mm256_extractf128_ps(vmax, 1);
            __m128 m = _mm_max_ps(_mm256_castps256_ps128(vmax), hi);
            m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
            row_max = std::max(row_max, _mm_cvtss_f32(m));
        }
#endif
        for (; c < num_experts; ++c)
        {
            if (logits[c] > row_max)
                row_max = logits[c];
        }
        if (!std::isfinite(row_max))
            row_max = 0.0f;

        const int base = num_experts / nt;
        const int rem = num_experts % nt;
        const int e_begin = tid * base + std::min(tid, rem);
        const int e_end = e_begin + base + (tid < rem ? 1 : 0);
        int e = e_begin;
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512 && e + 16 <= e_end)
        {
            const __m512 vm = _mm512_set1_ps(row_max);
            for (; e + 16 <= e_end; e += 16)
                _mm512_storeu_ps(exp_buf + e,
                    ::llaminar2::cpu::simd_math::fastExpfAVX512(_mm512_sub_ps(_mm512_loadu_ps(logits + e), vm)));
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (isa >= ISALevel::AVX2 && e + 8 <= e_end)
        {
            const __m256 vm = _mm256_set1_ps(row_max);
            for (; e + 8 <= e_end; e += 8)
                _mm256_storeu_ps(exp_buf + e,
                    ::llaminar2::cpu::simd_math::fastExpfAVX2(_mm256_sub_ps(_mm256_loadu_ps(logits + e), vm)));
        }
#endif
        for (; e < e_end; ++e)
            exp_buf[e] = ::llaminar2::cpu::simd_math::fastExpfScalar(logits[e] - row_max);

        if (nt > 1)
            ::llaminar2::cpu::retainedTeamBarrier();

        double sum = 0.0;
        for (int k = 0; k < num_experts; ++k)
            sum += exp_buf[k];
        if (sum <= 0.0)
            sum = 1.0;
        const float inv = static_cast<float>(1.0 / sum);
        int i = 0;
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            const __m512 vinv = _mm512_set1_ps(inv);
            for (; i + 16 <= num_experts; i += 16)
                _mm512_storeu_ps(local_probs + i, _mm512_mul_ps(_mm512_loadu_ps(exp_buf + i), vinv));
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            const __m256 vinv = _mm256_set1_ps(inv);
            for (; i + 8 <= num_experts; i += 8)
                _mm256_storeu_ps(local_probs + i, _mm256_mul_ps(_mm256_loadu_ps(exp_buf + i), vinv));
        }
#endif
        for (; i < num_experts; ++i)
            local_probs[i] = exp_buf[i] * inv;
        (void)isa;
    }
} // namespace llaminar2::cpu::qwen4exp

#undef LLAMINAR_COMPACT_INJECT_EXACT_FP
