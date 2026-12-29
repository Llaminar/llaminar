/**
 * @file CPUNemoChonkMegakernels.cpp
 * @brief Cache-adaptive 3-ISA (AMX, AVX-512, AVX2, plus NEON/scalar) CPU/OpenMP
 *        implementation of all four NemoChonk megakernel families, with zero
 *        hot-path heap allocations and hit-first SSD MoE expert streaming.
 */
#include "CPUNemoChonkMegakernels.h"
#include "../../../execution/moe/CpuRoutedExpertStorageCache.h"
#include "../../../tensors/BlockStructures.h"
#include "../../../tensors/MXFP4Format.h"
#include "../../../utils/OpenMPUtils.h"
#include "../../common/DeviceFP32NumericalContract.h"
#include "../gemm/CPUNativeQuantisedGemmKernel.h"
#include "../gemm/CPUProjectionQ8Publication.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace llaminar2::cpu::nemochonk
{
    namespace
    {
        using namespace llaminar2::nemochonk;
        using llaminar2::Q8_1Block;
        using llaminar2::cpu::native_quantised::CPUNativeQuantisedGemmKernel;
        using llaminar2::cpu::native_quantised::CPUNativeQuantisedPackedWeights;

        // =====================================================================
        // Zero-malloc 64-byte aligned scratch bump allocator over inv.scratch
        // =====================================================================
        struct BumpScratch
        {
            std::uint8_t *base = nullptr;
            std::size_t cap = 0;
            std::size_t off = 0;

            // Reusable fallback chunks (only used when inv.scratch is null or
            // undersized, e.g. synthetic replay unit tests passing scratch=nullptr).
            struct FallbackPool
            {
                std::vector<std::vector<std::uint8_t>> chunks;
                std::size_t next_chunk = 0;

                void reset() noexcept { next_chunk = 0; }

                void *alloc(std::size_t bytes)
                {
                    const std::size_t need = bytes + 64u;
                    if (next_chunk >= chunks.size())
                        chunks.emplace_back();
                    auto &buf = chunks[next_chunk++];
                    if (buf.size() < need)
                        buf.resize(need);
                    const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(buf.data());
                    const std::uintptr_t aligned = (raw + 63u) & ~std::uintptr_t{63u};
                    return reinterpret_cast<void *>(aligned);
                }
            };

            FallbackPool *fallback = nullptr;

            BumpScratch(void *scratch, std::size_t scratch_bytes) noexcept
            {
                thread_local FallbackPool tl_pool;
                tl_pool.reset();
                fallback = &tl_pool;
                if (scratch && scratch_bytes >= 64u)
                {
                    const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(scratch);
                    const std::uintptr_t aligned = (raw + 63u) & ~std::uintptr_t{63u};
                    const std::size_t pad = static_cast<std::size_t>(aligned - raw);
                    if (pad < scratch_bytes)
                    {
                        base = reinterpret_cast<std::uint8_t *>(aligned);
                        cap = scratch_bytes - pad;
                    }
                }
            }

            [[nodiscard]] std::size_t mark() const noexcept { return off; }
            void rewind(std::size_t saved) noexcept { off = saved; }

            template <typename T>
            T *alloc(std::size_t count)
            {
                if (count == 0u)
                    return nullptr;
                const std::size_t bytes = count * sizeof(T);
                const std::size_t aligned_bytes = (bytes + 63u) & ~std::size_t{63u};
                if (base && off <= cap && aligned_bytes <= cap - off)
                {
                    void *ptr = base + off;
                    off += aligned_bytes;
                    return static_cast<T *>(ptr);
                }
                return static_cast<T *>(fallback->alloc(aligned_bytes));
            }

            [[nodiscard]] std::span<float> remainingFloats() const noexcept
            {
                if (!base || off >= cap)
                    return {};
                return std::span<float>(
                    reinterpret_cast<float *>(base + off),
                    (cap - off) / sizeof(float));
            }
        };

        // =====================================================================
        // Scalar/bit-exact helpers & identical-tree SIMD reductions (AVX-512 / AVX2 / scalar)
        // =====================================================================

        inline float fp16ToFloat(std::uint16_t bits) noexcept
        {
            const std::uint32_t sign = (static_cast<std::uint32_t>(bits) & 0x8000u) << 16;
            const std::uint32_t exp = (bits >> 10) & 0x1Fu;
            const std::uint32_t mant = bits & 0x3FFu;
            std::uint32_t f32 = 0;
            if (exp == 0)
            {
                if (mant == 0)
                    f32 = sign;
                else
                {
                    float val = static_cast<float>(mant) * (1.0f / 16777216.0f);
                    return sign ? -val : val;
                }
            }
            else if (exp == 31)
            {
                f32 = sign | 0x7F800000u | (mant << 13);
            }
            else
            {
                f32 = sign | ((exp + 112u) << 23) | (mant << 13);
            }
            float out = 0.0f;
            std::memcpy(&out, &f32, sizeof(float));
            return out;
        }

        inline float bf16ToFloat(std::uint16_t bits) noexcept
        {
            const std::uint32_t f32 = static_cast<std::uint32_t>(bits) << 16;
            float out = 0.0f;
            std::memcpy(&out, &f32, sizeof(float));
            return out;
        }

        inline float clampedReluSqr(float x, float limit) noexcept
        {
            if (!(x > 0.0f))
                return 0.0f;
            if (limit > 0.0f)
                x = std::tanh(x / limit) * limit;
            return x * x;
        }

        inline float silu(float x) noexcept
        {
            return x / (1.0f + std::exp(-x));
        }

        inline float softplus(float x) noexcept
        {
            if (x > 20.0f)
                return x;
            return std::log1p(std::exp(x));
        }

        // Fixed 16-lane FP32 dot product: identical lane tree across AVX-512 (__m512),
        // AVX2 (2x __m256), and scalar (float[16]) for 0-ULP cross-ISA bit-exact parity.
        inline float dot16LaneFP32(const float *a, const float *b, int n) noexcept
        {
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            int i = 0;
            for (; i + 16 <= n; i += 16)
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
            const __m256 lo8 = _mm512_castps512_ps256(acc);
            const __m256 hi8 = _mm512_extractf32x8_ps(acc, 1);
            const __m256 s8 = _mm256_add_ps(lo8, hi8);
            const __m128 lo4 = _mm256_castps256_ps128(s8);
            const __m128 hi4 = _mm256_extractf128_ps(s8, 1);
            const __m128 s4 = _mm_add_ps(lo4, hi4);
            const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            float sum = _mm_cvtss_f32(s1);
            for (; i < n; ++i)
                sum += a[i] * b[i];
            return sum;
#elif defined(__AVX2__) && defined(__FMA__)
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            int i = 0;
            for (; i + 16 <= n; i += 16)
            {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
            }
            const __m256 s8 = _mm256_add_ps(acc0, acc1);
            const __m128 lo4 = _mm256_castps256_ps128(s8);
            const __m128 hi4 = _mm256_extractf128_ps(s8, 1);
            const __m128 s4 = _mm_add_ps(lo4, hi4);
            const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            float sum = _mm_cvtss_f32(s1);
            for (; i < n; ++i)
                sum += a[i] * b[i];
            return sum;
#else
            float acc[16] = {};
            int i = 0;
            for (; i + 16 <= n; i += 16)
                for (int l = 0; l < 16; ++l)
                    acc[l] = std::fma(a[i + l], b[i + l], acc[l]);
            float s8[8], s4[4], s2[2];
            for (int l = 0; l < 8; ++l) s8[l] = acc[l] + acc[l + 8];
            for (int l = 0; l < 4; ++l) s4[l] = s8[l] + s8[l + 4];
            for (int l = 0; l < 2; ++l) s2[l] = s4[l] + s4[l + 2];
            float sum = s2[0] + s2[1];
            for (; i < n; ++i)
                sum += a[i] * b[i];
            return sum;
#endif
        }

        // 4-row blocked 16-lane FP32 dot product: reads input vector `x` ONCE per 4 weight rows
        // while preserving the exact 16-lane reduction tree of dot16LaneFP32 (0-ULP identical!),
        // with dual-level L2 (T1) + L1d (T0) prefetching for wide FP32 router streams (176 MB/tok).
        inline void dot16LaneFP32_x4(
            const float *x,
            const float *w0, const float *w1, const float *w2, const float *w3,
            int n,
            float &o0, float &o1, float &o2, float &o3) noexcept
        {
#if defined(__AVX512F__)
            auto reduce16 = [](__m512 acc) noexcept -> float {
                const __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps(acc, 1));
                const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
                const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
            };
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            int i = 0;
            for (; i + 16 <= n; i += 16)
            {
                if (i + 512 < n)
                {
                    _mm_prefetch(reinterpret_cast<const char *>(w0 + i + 512), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(w1 + i + 512), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(w2 + i + 512), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(w3 + i + 512), _MM_HINT_T1);
                }
                if (i + 64 < n)
                {
                    _mm_prefetch(reinterpret_cast<const char *>(w0 + i + 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(w1 + i + 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(w2 + i + 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(w3 + i + 64), _MM_HINT_T0);
                }
                const __m512 vx = _mm512_loadu_ps(x + i);
                a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w0 + i), a0);
                a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w1 + i), a1);
                a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w2 + i), a2);
                a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w3 + i), a3);
            }
            float s0 = reduce16(a0), s1 = reduce16(a1), s2 = reduce16(a2), s3 = reduce16(a3);
            for (; i < n; ++i)
            {
                const float xi = x[i];
                s0 += xi * w0[i]; s1 += xi * w1[i]; s2 += xi * w2[i]; s3 += xi * w3[i];
            }
            o0 = s0; o1 = s1; o2 = s2; o3 = s3;
#elif defined(__AVX2__) && defined(__FMA__)
            auto reduce8x2 = [](__m256 lo, __m256 hi) noexcept -> float {
                const __m256 s8 = _mm256_add_ps(lo, hi);
                const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
                const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
            };
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
            int i = 0;
            for (; i + 16 <= n; i += 16)
            {
                if (i + 512 < n)
                {
                    _mm_prefetch(reinterpret_cast<const char *>(w0 + i + 512), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(w1 + i + 512), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(w2 + i + 512), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(w3 + i + 512), _MM_HINT_T1);
                }
                if (i + 64 < n)
                {
                    _mm_prefetch(reinterpret_cast<const char *>(w0 + i + 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(w1 + i + 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(w2 + i + 64), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(w3 + i + 64), _MM_HINT_T0);
                }
                const __m256 vx0 = _mm256_loadu_ps(x + i);
                const __m256 vx1 = _mm256_loadu_ps(x + i + 8);
                a00 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + i), a00);
                a01 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w0 + i + 8), a01);
                a10 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w1 + i), a10);
                a11 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + i + 8), a11);
                a20 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w2 + i), a20);
                a21 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w2 + i + 8), a21);
                a30 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w3 + i), a30);
                a31 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w3 + i + 8), a31);
            }
            float s0 = reduce8x2(a00, a01), s1 = reduce8x2(a10, a11);
            float s2 = reduce8x2(a20, a21), s3 = reduce8x2(a30, a31);
            for (; i < n; ++i)
            {
                const float xi = x[i];
                s0 += xi * w0[i]; s1 += xi * w1[i]; s2 += xi * w2[i]; s3 += xi * w3[i];
            }
            o0 = s0; o1 = s1; o2 = s2; o3 = s3;
#else
            o0 = dot16LaneFP32(x, w0, n);
            o1 = dot16LaneFP32(x, w1, n);
            o2 = dot16LaneFP32(x, w2, n);
            o3 = dot16LaneFP32(x, w3, n);
#endif
        }

        // Fixed 16-lane FP32 dot product for FP16/BF16 weights (0-ULP identical across AVX-512, AVX2+F16C, and scalar).
        template <bool IsBF16>
        inline float dot16LaneHalf(const float *x, const std::uint16_t *w, int n) noexcept
        {
#if defined(__AVX512F__)
            auto load16 = [](const std::uint16_t *p) noexcept -> __m512 {
                const __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
                if constexpr (IsBF16)
                    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16));
                else
                    return _mm512_cvtph_ps(u16);
            };
            __m512 acc = _mm512_setzero_ps();
            int i = 0;
            for (; i + 16 <= n; i += 16)
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), load16(w + i), acc);
            const __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps(acc, 1));
            const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
            const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            float sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
            for (; i < n; ++i)
                sum += x[i] * (IsBF16 ? bf16ToFloat(w[i]) : fp16ToFloat(w[i]));
            return sum;
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
            auto load8 = [](const std::uint16_t *p) noexcept -> __m256 {
                const __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
                if constexpr (IsBF16)
                    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16));
                else
                    return _mm256_cvtph_ps(u16);
            };
            __m256 lo = _mm256_setzero_ps(), hi = _mm256_setzero_ps();
            int i = 0;
            for (; i + 16 <= n; i += 16)
            {
                lo = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), load8(w + i), lo);
                hi = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), load8(w + i + 8), hi);
            }
            const __m256 s8 = _mm256_add_ps(lo, hi);
            const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
            const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            float sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
            for (; i < n; ++i)
                sum += x[i] * (IsBF16 ? bf16ToFloat(w[i]) : fp16ToFloat(w[i]));
            return sum;
#else
            float acc[16] = {};
            int i = 0;
            for (; i + 16 <= n; i += 16)
                for (int l = 0; l < 16; ++l)
                    acc[l] = std::fma(x[i + l], IsBF16 ? bf16ToFloat(w[i + l]) : fp16ToFloat(w[i + l]), acc[l]);
            float s8[8], s4[4], s2[2];
            for (int l = 0; l < 8; ++l) s8[l] = acc[l] + acc[l + 8];
            for (int l = 0; l < 4; ++l) s4[l] = s8[l] + s8[l + 4];
            for (int l = 0; l < 2; ++l) s2[l] = s4[l] + s4[l + 2];
            float sum = s2[0] + s2[1];
            for (; i < n; ++i)
                sum += x[i] * (IsBF16 ? bf16ToFloat(w[i]) : fp16ToFloat(w[i]));
            return sum;
#endif
        }

        template <bool IsBF16>
        inline void dot16LaneHalf_x4(
            const float *x,
            const std::uint16_t *w0, const std::uint16_t *w1,
            const std::uint16_t *w2, const std::uint16_t *w3,
            int n,
            float &o0, float &o1, float &o2, float &o3) noexcept
        {
#if defined(__AVX512F__)
            auto load16 = [](const std::uint16_t *p) noexcept -> __m512 {
                const __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
                if constexpr (IsBF16)
                    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16));
                else
                    return _mm512_cvtph_ps(u16);
            };
            auto reduce16 = [](__m512 acc) noexcept -> float {
                const __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps(acc, 1));
                const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
                const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
            };
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            int i = 0;
            for (; i + 16 <= n; i += 16)
            {
                if (i + 512 < n)
                {
                    _mm_prefetch(reinterpret_cast<const char *>(w0 + i + 512), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(w1 + i + 512), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(w2 + i + 512), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(w3 + i + 512), _MM_HINT_T1);
                }
                if (i + 128 < n)
                {
                    _mm_prefetch(reinterpret_cast<const char *>(w0 + i + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(w1 + i + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(w2 + i + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(w3 + i + 128), _MM_HINT_T0);
                }
                const __m512 vx = _mm512_loadu_ps(x + i);
                a0 = _mm512_fmadd_ps(vx, load16(w0 + i), a0);
                a1 = _mm512_fmadd_ps(vx, load16(w1 + i), a1);
                a2 = _mm512_fmadd_ps(vx, load16(w2 + i), a2);
                a3 = _mm512_fmadd_ps(vx, load16(w3 + i), a3);
            }
            float s0 = reduce16(a0), s1 = reduce16(a1), s2 = reduce16(a2), s3 = reduce16(a3);
            for (; i < n; ++i)
            {
                const float xi = x[i];
                s0 += xi * (IsBF16 ? bf16ToFloat(w0[i]) : fp16ToFloat(w0[i]));
                s1 += xi * (IsBF16 ? bf16ToFloat(w1[i]) : fp16ToFloat(w1[i]));
                s2 += xi * (IsBF16 ? bf16ToFloat(w2[i]) : fp16ToFloat(w2[i]));
                s3 += xi * (IsBF16 ? bf16ToFloat(w3[i]) : fp16ToFloat(w3[i]));
            }
            o0 = s0; o1 = s1; o2 = s2; o3 = s3;
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
            auto load8 = [](const std::uint16_t *p) noexcept -> __m256 {
                const __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
                if constexpr (IsBF16)
                    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16));
                else
                    return _mm256_cvtph_ps(u16);
            };
            auto reduce8x2 = [](__m256 lo, __m256 hi) noexcept -> float {
                const __m256 s8 = _mm256_add_ps(lo, hi);
                const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
                const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
            };
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
            int i = 0;
            for (; i + 16 <= n; i += 16)
            {
                if (i + 512 < n)
                {
                    _mm_prefetch(reinterpret_cast<const char *>(w0 + i + 512), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(w1 + i + 512), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(w2 + i + 512), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(w3 + i + 512), _MM_HINT_T1);
                }
                if (i + 128 < n)
                {
                    _mm_prefetch(reinterpret_cast<const char *>(w0 + i + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(w1 + i + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(w2 + i + 128), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(w3 + i + 128), _MM_HINT_T0);
                }
                const __m256 vx0 = _mm256_loadu_ps(x + i);
                const __m256 vx1 = _mm256_loadu_ps(x + i + 8);
                a00 = _mm256_fmadd_ps(vx0, load8(w0 + i), a00);
                a01 = _mm256_fmadd_ps(vx1, load8(w0 + i + 8), a01);
                a10 = _mm256_fmadd_ps(vx0, load8(w1 + i), a10);
                a11 = _mm256_fmadd_ps(vx1, load8(w1 + i + 8), a11);
                a20 = _mm256_fmadd_ps(vx0, load8(w2 + i), a20);
                a21 = _mm256_fmadd_ps(vx1, load8(w2 + i + 8), a21);
                a30 = _mm256_fmadd_ps(vx0, load8(w3 + i), a30);
                a31 = _mm256_fmadd_ps(vx1, load8(w3 + i + 8), a31);
            }
            float s0 = reduce8x2(a00, a01), s1 = reduce8x2(a10, a11);
            float s2 = reduce8x2(a20, a21), s3 = reduce8x2(a30, a31);
            for (; i < n; ++i)
            {
                const float xi = x[i];
                s0 += xi * (IsBF16 ? bf16ToFloat(w0[i]) : fp16ToFloat(w0[i]));
                s1 += xi * (IsBF16 ? bf16ToFloat(w1[i]) : fp16ToFloat(w1[i]));
                s2 += xi * (IsBF16 ? bf16ToFloat(w2[i]) : fp16ToFloat(w2[i]));
                s3 += xi * (IsBF16 ? bf16ToFloat(w3[i]) : fp16ToFloat(w3[i]));
            }
            o0 = s0; o1 = s1; o2 = s2; o3 = s3;
#else
            o0 = dot16LaneHalf<IsBF16>(x, w0, n);
            o1 = dot16LaneHalf<IsBF16>(x, w1, n);
            o2 = dot16LaneHalf<IsBF16>(x, w2, n);
            o3 = dot16LaneHalf<IsBF16>(x, w3, n);
#endif
        }

        // Fixed 8-lane FP64 sum-of-squares: identical lane tree across AVX-512 (__m512d),
        // AVX2 (2x __m256d), and scalar (double[8]) for 0-ULP cross-ISA bit-exact parity.
        inline double sumSq8LaneFP64(const float *x, int n) noexcept
        {
#if defined(__AVX512F__)
            __m512d acc = _mm512_setzero_pd();
            int i = 0;
            for (; i + 8 <= n; i += 8)
            {
                const __m512d v = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
                acc = _mm512_fmadd_pd(v, v, acc);
            }
            const __m256d lo4 = _mm512_castpd512_pd256(acc);
            const __m256d hi4 = _mm512_extractf64x4_pd(acc, 1);
            const __m256d s4 = _mm256_add_pd(lo4, hi4);
            const __m128d lo2 = _mm256_castpd256_pd128(s4);
            const __m128d hi2 = _mm256_extractf128_pd(s4, 1);
            const __m128d s2 = _mm_add_pd(lo2, hi2);
            double sum = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
            for (; i < n; ++i)
            {
                const double d = static_cast<double>(x[i]);
                sum += d * d;
            }
            return sum;
#elif defined(__AVX2__) && defined(__FMA__)
            __m256d acc0 = _mm256_setzero_pd();
            __m256d acc1 = _mm256_setzero_pd();
            int i = 0;
            for (; i + 8 <= n; i += 8)
            {
                const __m256d v0 = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
                const __m256d v1 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4));
                acc0 = _mm256_fmadd_pd(v0, v0, acc0);
                acc1 = _mm256_fmadd_pd(v1, v1, acc1);
            }
            const __m256d s4 = _mm256_add_pd(acc0, acc1);
            const __m128d lo2 = _mm256_castpd256_pd128(s4);
            const __m128d hi2 = _mm256_extractf128_pd(s4, 1);
            const __m128d s2 = _mm_add_pd(lo2, hi2);
            double sum = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
            for (; i < n; ++i)
            {
                const double d = static_cast<double>(x[i]);
                sum += d * d;
            }
            return sum;
#else
            double acc[8] = {};
            int i = 0;
            for (; i + 8 <= n; i += 8)
                for (int l = 0; l < 8; ++l)
                {
                    const double v = static_cast<double>(x[i + l]);
                    acc[l] = std::fma(v, v, acc[l]);
                }
            const double s0 = (acc[0] + acc[4]) + (acc[2] + acc[6]);
            const double s1 = (acc[1] + acc[5]) + (acc[3] + acc[7]);
            double sum = s0 + s1;
            for (; i < n; ++i)
            {
                const double d = static_cast<double>(x[i]);
                sum += d * d;
            }
            return sum;
#endif
        }

        void rmsNormRow(const float *in, const float *gamma, float *out, int dim, float eps) noexcept
        {
            const double ss = sumSq8LaneFP64(in, dim);
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
            int i = 0;
#if defined(__AVX512F__)
            const __m512 vinv = _mm512_set1_ps(inv);
            for (; i + 16 <= dim; i += 16)
            {
                const __m512 vx = _mm512_loadu_ps(in + i);
                const __m512 vg = _mm512_loadu_ps(gamma + i);
                _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vg));
            }
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256 vinv = _mm256_set1_ps(inv);
            for (; i + 8 <= dim; i += 8)
            {
                const __m256 vx = _mm256_loadu_ps(in + i);
                const __m256 vg = _mm256_loadu_ps(gamma + i);
                _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vg));
            }
#endif
            for (; i < dim; ++i)
                out[i] = in[i] * inv * gamma[i];
        }

        void layerNormRow(const float *in, const float *gamma, const float *beta, float *out, int dim, float eps) noexcept
        {
            double mean = 0.0;
            for (int i = 0; i < dim; ++i)
                mean += static_cast<double>(in[i]);
            mean /= static_cast<double>(dim);
            double var = 0.0;
            for (int i = 0; i < dim; ++i)
            {
                const double d = static_cast<double>(in[i]) - mean;
                var += d * d;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(var / dim) + eps);
            const float mf = static_cast<float>(mean);
            int i = 0;
#if defined(__AVX512F__)
            const __m512 vmf = _mm512_set1_ps(mf);
            const __m512 vinv = _mm512_set1_ps(inv);
            for (; i + 16 <= dim; i += 16)
            {
                const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(in + i), vmf);
                const __m512 s = _mm512_mul_ps(_mm512_mul_ps(d, vinv), _mm512_loadu_ps(gamma + i));
                _mm512_storeu_ps(out + i, _mm512_add_ps(s, _mm512_loadu_ps(beta + i)));
            }
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256 vmf = _mm256_set1_ps(mf);
            const __m256 vinv = _mm256_set1_ps(inv);
            for (; i + 8 <= dim; i += 8)
            {
                const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(in + i), vmf);
                const __m256 s = _mm256_mul_ps(_mm256_mul_ps(d, vinv), _mm256_loadu_ps(gamma + i));
                _mm256_storeu_ps(out + i, _mm256_add_ps(s, _mm256_loadu_ps(beta + i)));
            }
#endif
            for (; i < dim; ++i)
                out[i] = (in[i] - mf) * inv * gamma[i] + beta[i];
        }

        void l2NormRow(float *vec, int dim, float eps) noexcept
        {
            const double ss = sumSq8LaneFP64(vec, dim);
            const float scale = 1.0f / std::fmax(std::sqrt(static_cast<float>(ss)), eps);
            int i = 0;
#if defined(__AVX512F__)
            const __m512 vs = _mm512_set1_ps(scale);
            for (; i + 16 <= dim; i += 16)
                _mm512_storeu_ps(vec + i, _mm512_mul_ps(_mm512_loadu_ps(vec + i), vs));
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256 vs = _mm256_set1_ps(scale);
            for (; i + 8 <= dim; i += 8)
                _mm256_storeu_ps(vec + i, _mm256_mul_ps(_mm256_loadu_ps(vec + i), vs));
#endif
            for (; i < dim; ++i)
                vec[i] *= scale;
        }

        // =====================================================================
        // Linear projection dispatch (CPUNativeQuantised AMX/AVX-512/AVX2/NEON + SIMD FP32/FP16/BF16)
        // =====================================================================

        void matmulRows(
            const float *x,
            const MatrixDesc &w,
            float *y,
            int M,
            bool verifier_serial_mode,
            BumpScratch &scratch,
            bool accumulate = false,
            float alpha = 1.0f)
        {
            const int N = w.rows;
            const int K = w.cols;
            if (N <= 0 || K <= 0 || M <= 0)
                return;

            if (w.encoding == MatrixEncoding::CPUNativeQuantised)
            {
                const auto *packed = static_cast<const CPUNativeQuantisedPackedWeights *>(w.floating_data);
                if (!packed || !packed->hasInterleavedData())
                    throw std::invalid_argument("CPUNemoChonkMegakernels: null CPUNativeQuantisedPackedWeights");
                const std::size_t mark = scratch.mark();
                const int k_blocks = (K + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
                auto *q8_buf = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * static_cast<std::size_t>(k_blocks));
                float *dst = (accumulate || alpha != 1.0f)
                    ? scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(N))
                    : y;
                const CPUNativeQuantisedPackedWeights *ptrs[1] = {packed};
                float *outs[1] = {dst};
                if (!CPUNativeQuantisedGemmKernel::projectRawMulti(
                        x, M, K, ptrs, outs, 1, verifier_serial_mode, q8_buf, scratch.remainingFloats()))
                {
                    throw std::runtime_error("CPUNemoChonkMegakernels: CPUNativeQuantised projection failed");
                }
                if (dst != y)
                {
                    const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
                    for (std::size_t i = 0; i < total; ++i)
                    {
                        const float v = dst[i] * alpha;
                        y[i] = accumulate ? (y[i] + v) : v;
                    }
                }
                scratch.rewind(mark);
                return;
            }

            if (w.encoding == MatrixEncoding::FP32)
            {
                const auto *wf = static_cast<const float *>(w.floating_data);
                const int n_blocks = (N + 3) / 4;
                const std::size_t total_blocks = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_blocks);
                auto eval_block = [&](int m, int nb) noexcept {
                    const int n0 = nb * 4;
                    const float *xm = x + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
                    float *ym = y + static_cast<std::size_t>(m) * static_cast<std::size_t>(N) + n0;
                    if (n0 + 4 <= N)
                    {
                        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                        dot16LaneFP32_x4(
                            xm,
                            wf + static_cast<std::size_t>(n0 + 0) * static_cast<std::size_t>(K),
                            wf + static_cast<std::size_t>(n0 + 1) * static_cast<std::size_t>(K),
                            wf + static_cast<std::size_t>(n0 + 2) * static_cast<std::size_t>(K),
                            wf + static_cast<std::size_t>(n0 + 3) * static_cast<std::size_t>(K),
                            K, v0, v1, v2, v3);
                        v0 *= alpha; v1 *= alpha; v2 *= alpha; v3 *= alpha;
                        if (accumulate)
                        {
                            ym[0] += v0; ym[1] += v1; ym[2] += v2; ym[3] += v3;
                        }
                        else
                        {
                            ym[0] = v0; ym[1] = v1; ym[2] = v2; ym[3] = v3;
                        }
                    }
                    else
                    {
                        for (int n = n0; n < N; ++n)
                        {
                            const float *wn = wf + static_cast<std::size_t>(n) * static_cast<std::size_t>(K);
                            const float val = dot16LaneFP32(xm, wn, K) * alpha;
                            ym[n - n0] = accumulate ? (ym[n - n0] + val) : val;
                        }
                    }
                };
                if (::llaminar::v2::inLexicalWorkshare() ||
                    static_cast<std::size_t>(M) * static_cast<std::size_t>(N) >= 64u)
                {
                    auto do_fp32 = [&]() {
                        #pragma omp for schedule(static)
                        for (std::size_t idx = 0; idx < total_blocks; ++idx)
                        {
                            const int m = static_cast<int>(idx / static_cast<std::size_t>(n_blocks));
                            const int nb = static_cast<int>(idx % static_cast<std::size_t>(n_blocks));
                            eval_block(m, nb);
                        }
                    };
                    OMP_WORKSHARE_REGION(do_fp32);
                }
                else
                {
                    for (int m = 0; m < M; ++m)
                        for (int nb = 0; nb < n_blocks; ++nb)
                            eval_block(m, nb);
                }
                return;
            }

            if (w.encoding == MatrixEncoding::FP16 || w.encoding == MatrixEncoding::BF16)
            {
                const auto *wh = static_cast<const std::uint16_t *>(w.floating_data);
                const bool is_bf16 = (w.encoding == MatrixEncoding::BF16);
                const int n_blocks = (N + 3) / 4;
                const std::size_t total_blocks = static_cast<std::size_t>(M) * static_cast<std::size_t>(n_blocks);
                auto run_half = [&]<bool IsBF16>() {
                    auto eval_block = [&](int m, int nb) noexcept {
                        const int n0 = nb * 4;
                        const float *xm = x + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
                        float *ym = y + static_cast<std::size_t>(m) * static_cast<std::size_t>(N) + n0;
                        if (n0 + 4 <= N)
                        {
                            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                            dot16LaneHalf_x4<IsBF16>(
                                xm,
                                wh + static_cast<std::size_t>(n0 + 0) * static_cast<std::size_t>(K),
                                wh + static_cast<std::size_t>(n0 + 1) * static_cast<std::size_t>(K),
                                wh + static_cast<std::size_t>(n0 + 2) * static_cast<std::size_t>(K),
                                wh + static_cast<std::size_t>(n0 + 3) * static_cast<std::size_t>(K),
                                K, v0, v1, v2, v3);
                            v0 *= alpha; v1 *= alpha; v2 *= alpha; v3 *= alpha;
                            if (accumulate)
                            {
                                ym[0] += v0; ym[1] += v1; ym[2] += v2; ym[3] += v3;
                            }
                            else
                            {
                                ym[0] = v0; ym[1] = v1; ym[2] = v2; ym[3] = v3;
                            }
                        }
                        else
                        {
                            for (int n = n0; n < N; ++n)
                            {
                                const std::uint16_t *wn = wh + static_cast<std::size_t>(n) * static_cast<std::size_t>(K);
                                const float val = dot16LaneHalf<IsBF16>(xm, wn, K) * alpha;
                                ym[n - n0] = accumulate ? (ym[n - n0] + val) : val;
                            }
                        }
                    };
                    if (::llaminar::v2::inLexicalWorkshare() ||
                        static_cast<std::size_t>(M) * static_cast<std::size_t>(N) >= 64u)
                    {
                        auto do_half = [&]() {
                            #pragma omp for schedule(static)
                            for (std::size_t idx = 0; idx < total_blocks; ++idx)
                            {
                                const int m = static_cast<int>(idx / static_cast<std::size_t>(n_blocks));
                                const int nb = static_cast<int>(idx % static_cast<std::size_t>(n_blocks));
                                eval_block(m, nb);
                            }
                        };
                        OMP_WORKSHARE_REGION(do_half);
                    }
                    else
                    {
                        for (int m = 0; m < M; ++m)
                            for (int nb = 0; nb < n_blocks; ++nb)
                                eval_block(m, nb);
                    }
                };
                if (is_bf16)
                    run_half.template operator()<true>();
                else
                    run_half.template operator()<false>();
                return;
            }

            // NativeQuantised GPU-layout CPU replay oracle (Q8_0=19, MXFP4=25, Q4_0=0)
            const auto &d = w.nq;
            const std::uint32_t nb = d.blocks_per_row;
            const auto *scales_u16 = static_cast<const std::uint16_t *>(d.scales);
            const auto *scales_u8 = static_cast<const std::uint8_t *>(d.scales);
            const std::size_t total_tasks = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
            auto do_nq = [&]() {
                #pragma omp for schedule(static)
                for (std::size_t idx = 0; idx < total_tasks; ++idx)
                {
                    const int m = static_cast<int>(idx / static_cast<std::size_t>(N));
                    const int n = static_cast<int>(idx % static_cast<std::size_t>(N));
                    const float *xm = x + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
                    float sum = 0.0f;
                    for (std::uint32_t b = 0; b < nb; ++b)
                    {
                        const std::size_t linear = static_cast<std::size_t>(b) * static_cast<std::size_t>(N) + static_cast<std::size_t>(n);
                        const float *xb = xm + static_cast<std::size_t>(b) * 32u;
                        if (d.codebook_id == 19u)
                        {
                            const float sc = fp16ToFloat(scales_u16[linear]);
                            const auto *q = reinterpret_cast<const std::int8_t *>(d.payload + linear * 32u);
                            float bdot = 0.0f;
                            for (int i = 0; i < 32; ++i)
                                bdot += xb[i] * static_cast<float>(q[i]);
                            sum += bdot * sc;
                        }
                        else if (d.codebook_id == 25u)
                        {
                            const std::uint8_t e = scales_u8[linear];
                            const std::uint32_t bits = (e >= 2u) ? (static_cast<std::uint32_t>(e - 1u) << 23) : 0u;
                            float sc = 0.0f;
                            std::memcpy(&sc, &bits, sizeof(float));
                            const std::uint8_t *qs = d.payload + linear * 16u;
                            float bdot = 0.0f;
                            for (int i = 0; i < 16; ++i)
                            {
                                bdot += xb[i] * static_cast<float>(mxfp4::kValues[qs[i] & 0x0Fu]);
                                bdot += xb[i + 16] * static_cast<float>(mxfp4::kValues[qs[i] >> 4]);
                            }
                            sum += bdot * sc;
                        }
                        else if (d.codebook_id == 0u)
                        {
                            const float sc = fp16ToFloat(scales_u16[linear]);
                            const std::uint8_t *qs = d.payload + linear * 16u;
                            float bdot = 0.0f;
                            for (int i = 0; i < 16; ++i)
                            {
                                bdot += xb[i] * static_cast<float>(static_cast<int>(qs[i] & 0x0Fu) - 8);
                                bdot += xb[i + 16] * static_cast<float>(static_cast<int>(qs[i] >> 4) - 8);
                            }
                            sum += bdot * sc;
                        }
                        else
                        {
                            throw std::invalid_argument("CPUNemoChonkMegakernels: unsupported NativeQuantised codebook " +
                                                        std::to_string(d.codebook_id));
                        }
                    }
                    const float val = sum * alpha;
                    float &dst = y[static_cast<std::size_t>(m) * static_cast<std::size_t>(N) + static_cast<std::size_t>(n)];
                    dst = accumulate ? (dst + val) : val;
                }
            };
            OMP_WORKSHARE_REGION(do_nq);
        }

        // Fuse multiple projections sharing the same input X[M, K] into ONE Q8_1 quantization
        // and ONE OpenMP / AMX / AVX-512 / AVX2 multi-projection launch!
        void matmulRowsBundle(
            const float *x,
            int M,
            int K,
            const MatrixDesc *ws,
            float *const *ys,
            int count,
            bool verifier_serial_mode,
            BumpScratch &scratch)
        {
            if (M <= 0 || K <= 0 || count <= 0)
                return;
            std::array<const CPUNativeQuantisedPackedWeights *, 32> q_ptrs{};
            std::array<float *, 32> q_outs{};
            int q_cnt = 0;
            for (int i = 0; i < count; ++i)
            {
                if (ws[i].rows <= 0 || ws[i].cols <= 0)
                    continue;
                if (ws[i].encoding == MatrixEncoding::CPUNativeQuantised && ws[i].cols == K && q_cnt < 32)
                {
                    q_ptrs[static_cast<std::size_t>(q_cnt)] =
                        static_cast<const CPUNativeQuantisedPackedWeights *>(ws[i].floating_data);
                    q_outs[static_cast<std::size_t>(q_cnt)] = ys[i];
                    ++q_cnt;
                }
                else
                {
                    matmulRows(x, ws[i], ys[i], M, verifier_serial_mode, scratch);
                }
            }
            if (q_cnt > 0)
            {
                const std::size_t mark = scratch.mark();
                const int k_blocks = (K + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
                auto *q8_buf = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * static_cast<std::size_t>(k_blocks));
                if (!CPUNativeQuantisedGemmKernel::projectRawMulti(
                        x, M, K, q_ptrs.data(), q_outs.data(), q_cnt, verifier_serial_mode,
                        q8_buf, scratch.remainingFloats()))
                {
                    throw std::runtime_error("CPUNemoChonkMegakernels: bundled CPUNativeQuantised projection failed");
                }
                scratch.rewind(mark);
            }
        }

        // =====================================================================
        // SIMD Wide-Residual Write / Read+RMSNorm / Prev Epilogue
        // =====================================================================

        inline void applyWideResWriteRow(float *streams, const float *mix, const float *write_w,
                                         const float *update, int m, int H) noexcept
        {
            const float m00 = mix[0], m01 = mix[1], m02 = mix[2], w0 = write_w[0];
            const float m10 = mix[3], m11 = mix[4], m12 = mix[5], w1 = write_w[1];
            const float m20 = mix[6], m21 = mix[7], m22 = mix[8], w2 = write_w[2];
            float *s0p = streams + static_cast<std::size_t>(m) * 3u * static_cast<std::size_t>(H);
            float *s1p = s0p + H;
            float *s2p = s1p + H;
            const float *up = update + static_cast<std::size_t>(m) * static_cast<std::size_t>(H);
            int c = 0;
#if defined(__AVX512F__)
            const __m512 vm00 = _mm512_set1_ps(m00), vm01 = _mm512_set1_ps(m01), vm02 = _mm512_set1_ps(m02), vw0 = _mm512_set1_ps(w0);
            const __m512 vm10 = _mm512_set1_ps(m10), vm11 = _mm512_set1_ps(m11), vm12 = _mm512_set1_ps(m12), vw1 = _mm512_set1_ps(w1);
            const __m512 vm20 = _mm512_set1_ps(m20), vm21 = _mm512_set1_ps(m21), vm22 = _mm512_set1_ps(m22), vw2 = _mm512_set1_ps(w2);
            for (; c + 16 <= H; c += 16)
            {
                const __m512 s0 = _mm512_loadu_ps(s0p + c);
                const __m512 s1 = _mm512_loadu_ps(s1p + c);
                const __m512 s2 = _mm512_loadu_ps(s2p + c);
                const __m512 u = _mm512_loadu_ps(up + c);
                const __m512 o0 = _mm512_fmadd_ps(vw0, u, _mm512_fmadd_ps(vm02, s2, _mm512_fmadd_ps(vm01, s1, _mm512_mul_ps(vm00, s0))));
                const __m512 o1 = _mm512_fmadd_ps(vw1, u, _mm512_fmadd_ps(vm12, s2, _mm512_fmadd_ps(vm11, s1, _mm512_mul_ps(vm10, s0))));
                const __m512 o2 = _mm512_fmadd_ps(vw2, u, _mm512_fmadd_ps(vm22, s2, _mm512_fmadd_ps(vm21, s1, _mm512_mul_ps(vm20, s0))));
                _mm512_storeu_ps(s0p + c, o0);
                _mm512_storeu_ps(s1p + c, o1);
                _mm512_storeu_ps(s2p + c, o2);
            }
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256 vm00 = _mm256_set1_ps(m00), vm01 = _mm256_set1_ps(m01), vm02 = _mm256_set1_ps(m02), vw0 = _mm256_set1_ps(w0);
            const __m256 vm10 = _mm256_set1_ps(m10), vm11 = _mm256_set1_ps(m11), vm12 = _mm256_set1_ps(m12), vw1 = _mm256_set1_ps(w1);
            const __m256 vm20 = _mm256_set1_ps(m20), vm21 = _mm256_set1_ps(m21), vm22 = _mm256_set1_ps(m22), vw2 = _mm256_set1_ps(w2);
            for (; c + 8 <= H; c += 8)
            {
                const __m256 s0 = _mm256_loadu_ps(s0p + c);
                const __m256 s1 = _mm256_loadu_ps(s1p + c);
                const __m256 s2 = _mm256_loadu_ps(s2p + c);
                const __m256 u = _mm256_loadu_ps(up + c);
                const __m256 o0 = _mm256_fmadd_ps(vw0, u, _mm256_fmadd_ps(vm02, s2, _mm256_fmadd_ps(vm01, s1, _mm256_mul_ps(vm00, s0))));
                const __m256 o1 = _mm256_fmadd_ps(vw1, u, _mm256_fmadd_ps(vm12, s2, _mm256_fmadd_ps(vm11, s1, _mm256_mul_ps(vm10, s0))));
                const __m256 o2 = _mm256_fmadd_ps(vw2, u, _mm256_fmadd_ps(vm22, s2, _mm256_fmadd_ps(vm21, s1, _mm256_mul_ps(vm20, s0))));
                _mm256_storeu_ps(s0p + c, o0);
                _mm256_storeu_ps(s1p + c, o1);
                _mm256_storeu_ps(s2p + c, o2);
            }
#endif
            for (; c < H; ++c)
            {
                const float s0 = s0p[c], s1 = s1p[c], s2 = s2p[c], u = up[c];
                s0p[c] = std::fma(w0, u, std::fma(m02, s2, std::fma(m01, s1, m00 * s0)));
                s1p[c] = std::fma(w1, u, std::fma(m12, s2, std::fma(m11, s1, m10 * s0)));
                s2p[c] = std::fma(w2, u, std::fma(m22, s2, std::fma(m21, s1, m20 * s0)));
            }
        }

        void applyWideResWriteSerial(float *streams, const float *mix, const float *write_w,
                                     const float *update, int M, int H) noexcept
        {
            for (int m = 0; m < M; ++m)
                applyWideResWriteRow(streams, mix, write_w, update, m, H);
        }

        void applyWideResWrite(float *streams, const float *mix, const float *write_w,
                               const float *update, int M, int H) noexcept
        {
            if (::llaminar::v2::inLexicalWorkshare() || M >= 8)
            {
                auto do_write = [&]() {
                    #pragma omp for schedule(static)
                    for (int m = 0; m < M; ++m)
                        applyWideResWriteRow(streams, mix, write_w, update, m, H);
                };
                OMP_WORKSHARE_REGION(do_write);
            }
            else
            {
                applyWideResWriteSerial(streams, mix, write_w, update, M, H);
            }
        }

        inline void applyWideResReadNormRow(const float *streams, const float *read_w, const float *norm_w,
                                            float *out, int m, int H, float eps) noexcept
        {
            const float w0 = read_w[0], w1 = read_w[1], w2 = read_w[2];
            const float *s0p = streams + static_cast<std::size_t>(m) * 3u * static_cast<std::size_t>(H);
            const float *s1p = s0p + H;
            const float *s2p = s1p + H;
            float *om = out + static_cast<std::size_t>(m) * static_cast<std::size_t>(H);
            int c = 0;
#if defined(__AVX512F__)
            const __m512 vw0 = _mm512_set1_ps(w0), vw1 = _mm512_set1_ps(w1), vw2 = _mm512_set1_ps(w2);
            for (; c + 16 <= H; c += 16)
            {
                const __m512 v = _mm512_fmadd_ps(vw2, _mm512_loadu_ps(s2p + c),
                                                 _mm512_fmadd_ps(vw1, _mm512_loadu_ps(s1p + c),
                                                                 _mm512_mul_ps(vw0, _mm512_loadu_ps(s0p + c))));
                _mm512_storeu_ps(om + c, v);
            }
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256 vw0 = _mm256_set1_ps(w0), vw1 = _mm256_set1_ps(w1), vw2 = _mm256_set1_ps(w2);
            for (; c + 8 <= H; c += 8)
            {
                const __m256 v = _mm256_fmadd_ps(vw2, _mm256_loadu_ps(s2p + c),
                                                 _mm256_fmadd_ps(vw1, _mm256_loadu_ps(s1p + c),
                                                                 _mm256_mul_ps(vw0, _mm256_loadu_ps(s0p + c))));
                _mm256_storeu_ps(om + c, v);
            }
#endif
            for (; c < H; ++c)
                om[c] = std::fma(w2, s2p[c], std::fma(w1, s1p[c], w0 * s0p[c]));
            rmsNormRow(om, norm_w, om, H, eps);
        }

        void applyWideResReadNormSerial(const float *streams, const float *read_w, const float *norm_w,
                                        float *out, int M, int H, float eps) noexcept
        {
            for (int m = 0; m < M; ++m)
                applyWideResReadNormRow(streams, read_w, norm_w, out, m, H, eps);
        }

        void applyWideResReadNorm(const float *streams, const float *read_w, const float *norm_w,
                                  float *out, int M, int H, float eps) noexcept
        {
            if (::llaminar::v2::inLexicalWorkshare() || M >= 8)
            {
                auto do_read = [&]() {
                    #pragma omp for schedule(static)
                    for (int m = 0; m < M; ++m)
                        applyWideResReadNormRow(streams, read_w, norm_w, out, m, H, eps);
                };
                OMP_WORKSHARE_REGION(do_read);
            }
            else
            {
                applyWideResReadNormSerial(streams, read_w, norm_w, out, M, H, eps);
            }
        }

        inline void addVectorInPlace(float *dst, const float *src, int n) noexcept
        {
            int c = 0;
#if defined(__AVX512F__)
            for (; c + 16 <= n; c += 16)
                _mm512_storeu_ps(dst + c, _mm512_add_ps(_mm512_loadu_ps(dst + c), _mm512_loadu_ps(src + c)));
#elif defined(__AVX2__) && defined(__FMA__)
            for (; c + 8 <= n; c += 8)
                _mm256_storeu_ps(dst + c, _mm256_add_ps(_mm256_loadu_ps(dst + c), _mm256_loadu_ps(src + c)));
#endif
            for (; c < n; ++c)
                dst[c] += src[c];
        }

        inline void finishMoELatentUpEpilogueSerial(
            const PrevEpilogueDesc &ep,
            float *streams,
            float *ffn_out,
            int M,
            int H,
            int D_latent) noexcept
        {
            const int stride = H + D_latent;
            for (int m = 0; m < M; ++m)
            {
                const float *shared = ep.prev_ar_buf + static_cast<std::size_t>(m) * static_cast<std::size_t>(stride);
                float *dst = ffn_out + static_cast<std::size_t>(m) * static_cast<std::size_t>(H);
                addVectorInPlace(dst, shared, H);
            }
            if (ep.kind == PrevEpilogueKind::MoELatentUpWideResWrite)
            {
                applyWideResWriteSerial(streams, ep.hc_mix, ep.hc_write, ffn_out, M, H);
            }
            else
            {
                for (int m = 0; m < M; ++m)
                {
                    addVectorInPlace(
                        streams + static_cast<std::size_t>(m) * static_cast<std::size_t>(H),
                        ffn_out + static_cast<std::size_t>(m) * static_cast<std::size_t>(H),
                        H);
                }
            }
        }

        void applyPrevEpilogue(
            const PrevEpilogueDesc &ep,
            float *streams,
            int M,
            int H,
            int D_latent,
            bool verifier_serial_mode,
            BumpScratch &scratch)
        {
            if (ep.kind == PrevEpilogueKind::None)
                return;
            if (ep.kind == PrevEpilogueKind::InitWideResFromEmbed)
            {
                for (int m = 0; m < M; ++m)
                {
                    const float *src = ep.prev_ar_buf + static_cast<std::size_t>(m) * static_cast<std::size_t>(H);
                    float *dst = streams + static_cast<std::size_t>(m) * 3u * static_cast<std::size_t>(H);
                    std::memcpy(dst + 0 * H, src, static_cast<std::size_t>(H) * sizeof(float));
                    std::memcpy(dst + 1 * H, src, static_cast<std::size_t>(H) * sizeof(float));
                    std::memcpy(dst + 2 * H, src, static_cast<std::size_t>(H) * sizeof(float));
                }
                return;
            }
            if (ep.kind == PrevEpilogueKind::PlainWideResWrite)
            {
                applyWideResWrite(streams, ep.hc_mix, ep.hc_write, ep.prev_ar_buf, M, H);
                return;
            }
            if (ep.kind == PrevEpilogueKind::MoELatentUpWideResWrite ||
                ep.kind == PrevEpilogueKind::MTPPlainResidualMoELatentUp)
            {
                const std::size_t mark = scratch.mark();
                const int stride = H + D_latent;
                float *normed_latent = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(D_latent));
                for (int m = 0; m < M; ++m)
                {
                    const float *routed_in = ep.prev_ar_buf + static_cast<std::size_t>(m) * static_cast<std::size_t>(stride) + H;
                    rmsNormRow(routed_in, ep.routed_norm_w,
                               normed_latent + static_cast<std::size_t>(m) * static_cast<std::size_t>(D_latent),
                               D_latent, ep.rms_eps);
                }
                float *ffn_out = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(H));
                matmulRows(normed_latent, ep.latent_up, ffn_out, M, verifier_serial_mode, scratch);
                finishMoELatentUpEpilogueSerial(ep, streams, ffn_out, M, H, D_latent);
                scratch.rewind(mark);
            }
        }

        // =====================================================================
        // Exact Router Top-K + Pre-Mixer Exact Shortcut SSD Prefetch
        // =====================================================================

        inline void scoreRouterLogitsRow(
            const float *lm,
            const float *router_bias,
            int E,
            int K,
            float expert_scale,
            bool expert_norm,
            bool router_bias_on_logits,
            int *ids_m,
            float *wts_m)
        {
            // Stack buffers for E <= 1024 (NemoChonk E=512); zero heap allocs!
            std::array<std::pair<float, int>, 1024> scored_stack;
            std::array<float, 1024> probs_stack;
            std::vector<std::pair<float, int>> scored_dyn;
            std::vector<float> probs_dyn;
            std::pair<float, int> *scored = scored_stack.data();
            float *probs = probs_stack.data();
            if (E > 1024)
            {
                scored_dyn.resize(static_cast<std::size_t>(E));
                probs_dyn.resize(static_cast<std::size_t>(E));
                scored = scored_dyn.data();
                probs = probs_dyn.data();
            }
            for (int e = 0; e < E; ++e)
            {
                const float p = 1.0f / (1.0f + std::exp(-lm[e]));
                probs[e] = p;
                const float base = router_bias_on_logits ? lm[e] : p;
                scored[e] = {base + (router_bias ? router_bias[e] : 0.0f), e};
            }
            std::partial_sort(scored, scored + K, scored + E,
                              [](const auto &a, const auto &b) {
                                  return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
                              });
            float w_sum = 0.0f;
            for (int k = 0; k < K; ++k)
                w_sum += probs[scored[k].second];
            const float inv_w_sum = expert_norm ? (1.0f / std::fmax(w_sum, 1e-20f)) : 1.0f;
            for (int k = 0; k < K; ++k)
            {
                const int eid = scored[k].second;
                ids_m[k] = eid;
                wts_m[k] = probs[eid] * inv_w_sum * expert_scale;
            }
        }

        void computeRouterTopK(
            const float *sc_in,
            const MatrixDesc &router_w,
            const float *router_bias,
            int M,
            int E,
            int K,
            float expert_scale,
            bool expert_norm,
            bool router_bias_on_logits,
            bool verifier_serial_mode,
            BumpScratch &scratch,
            int *out_expert_ids,
            float *out_expert_weights)
        {
            const std::size_t mark = scratch.mark();
            float *logits = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(E));
            matmulRows(sc_in, router_w, logits, M, verifier_serial_mode, scratch);

            if (::llaminar::v2::inLexicalWorkshare() || M >= 4)
            {
                auto score_rows = [&]() {
                    #pragma omp for schedule(static)
                    for (int m = 0; m < M; ++m)
                    {
                        scoreRouterLogitsRow(
                            logits + static_cast<std::size_t>(m) * static_cast<std::size_t>(E),
                            router_bias, E, K, expert_scale, expert_norm, router_bias_on_logits,
                            out_expert_ids + static_cast<std::size_t>(m) * static_cast<std::size_t>(K),
                            out_expert_weights + static_cast<std::size_t>(m) * static_cast<std::size_t>(K));
                    }
                };
                OMP_WORKSHARE_REGION(score_rows);
            }
            else
            {
                for (int m = 0; m < M; ++m)
                {
                    scoreRouterLogitsRow(
                        logits + static_cast<std::size_t>(m) * static_cast<std::size_t>(E),
                        router_bias, E, K, expert_scale, expert_norm, router_bias_on_logits,
                        out_expert_ids + static_cast<std::size_t>(m) * static_cast<std::size_t>(K),
                        out_expert_weights + static_cast<std::size_t>(m) * static_cast<std::size_t>(K));
                }
            }
            scratch.rewind(mark);
        }

        void collectUniqueExperts(
            const int *expert_ids,
            std::size_t count,
            int num_experts,
            std::vector<int> &out_unique)
        {
            out_unique.clear();
            std::array<std::uint8_t, 1024> seen_stack{};
            std::vector<std::uint8_t> seen_dyn;
            std::uint8_t *seen = seen_stack.data();
            if (num_experts > 1024)
            {
                seen_dyn.assign(static_cast<std::size_t>(num_experts), 0u);
                seen = seen_dyn.data();
            }
            for (std::size_t i = 0; i < count; ++i)
            {
                const int e = expert_ids[i];
                if (e >= 0 && e < num_experts && !seen[e])
                {
                    seen[e] = 1u;
                    out_unique.push_back(e);
                }
            }
        }

        void publishShortcutPrefetchFromLogitsSerial(
            const float *logits,
            int M,
            const CPUShortcutPrefetchContext *sp)
        {
            auto &h = *sp->handoff;
            const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(sp->top_k);
            for (int m = 0; m < M; ++m)
            {
                scoreRouterLogitsRow(
                    logits + static_cast<std::size_t>(m) * static_cast<std::size_t>(sp->num_experts),
                    sp->router_bias, sp->num_experts, sp->top_k,
                    sp->expert_scale, sp->expert_norm, sp->router_bias_on_logits,
                    h.expert_ids.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(sp->top_k),
                    h.expert_weights.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(sp->top_k));
            }
            h.layer_idx = sp->layer_idx;
            h.rows = M;
            h.top_k = sp->top_k;
            h.valid = true;

            sp->storage_cache->observeLayerRouting(
                sp->layer_idx, h.expert_ids.data(), M, sp->top_k, sp->access_phase);
            if (sp->storage_cache->geometry().policy().exactPrefetchEnabled())
            {
                thread_local std::vector<int> unique_eids;
                collectUniqueExperts(h.expert_ids.data(), total, sp->num_experts, unique_eids);
                const std::size_t cap = std::max<std::size_t>(1u, sp->storage_cache->maxBatchPinSlots(sp->layer_idx));
                const std::size_t pref_n = std::min(unique_eids.size(), cap);
                if (pref_n > 0u)
                    sp->storage_cache->prefetchExact(sp->layer_idx, std::span<const int>(unique_eids.data(), pref_n));
            }
        }

        void runShortcutPrefetchIfConfigured(
            const float *shortcut_out,
            int M,
            bool verifier_serial_mode,
            BumpScratch &scratch,
            const CPUShortcutPrefetchContext *sp)
        {
            if (!sp || !sp->storage_cache || !sp->handoff || !shortcut_out ||
                sp->num_experts <= 0 || sp->top_k <= 0 || sp->router_w.rows <= 0)
            {
                return;
            }
            auto &h = *sp->handoff;
            const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(sp->top_k);
            h.expert_ids.resize(total);
            h.expert_weights.resize(total);
            computeRouterTopK(
                shortcut_out, sp->router_w, sp->router_bias,
                M, sp->num_experts, sp->top_k,
                sp->expert_scale, sp->expert_norm, sp->router_bias_on_logits,
                verifier_serial_mode, scratch,
                h.expert_ids.data(), h.expert_weights.data());
            h.layer_idx = sp->layer_idx;
            h.rows = M;
            h.top_k = sp->top_k;
            h.valid = true;

            sp->storage_cache->observeLayerRouting(
                sp->layer_idx, h.expert_ids.data(), M, sp->top_k, sp->access_phase);
            if (sp->storage_cache->geometry().policy().exactPrefetchEnabled())
            {
                thread_local std::vector<int> unique_eids;
                collectUniqueExperts(h.expert_ids.data(), total, sp->num_experts, unique_eids);
                const std::size_t cap = std::max<std::size_t>(1u, sp->storage_cache->maxBatchPinSlots(sp->layer_idx));
                const std::size_t pref_n = std::min(unique_eids.size(), cap);
                if (pref_n > 0u)
                    sp->storage_cache->prefetchExact(sp->layer_idx, std::span<const int>(unique_eids.data(), pref_n));
            }
        }

        inline std::span<float> ensureSharedPartialSpan(BumpScratch &scratch, int M)
        {
            const std::size_t threads = static_cast<std::size_t>(std::max(1, omp_get_max_threads()));
            const std::size_t need = std::max<std::size_t>(
                threads * 65536u,
                static_cast<std::size_t>(std::max(1, M)) * 4u * 24576u);
            auto rem = scratch.remainingFloats();
            if (rem.size() >= need)
                return rem;
            float *buf = scratch.alloc<float>(need);
            return std::span<float>(buf, need);
        }

        void applyClampedReluSqrParallel(float *data, std::size_t count, float limit) noexcept
        {
            auto do_act = [&]() {
                #pragma omp for schedule(static)
                for (std::size_t i = 0; i < count; ++i)
                    data[i] = clampedReluSqr(data[i], limit);
            };
            if (::llaminar::v2::inLexicalWorkshare() || count >= 4096u)
            {
                OMP_WORKSHARE_REGION(do_act);
            }
            else
            {
                for (std::size_t i = 0; i < count; ++i)
                    data[i] = clampedReluSqr(data[i], limit);
            }
        }

        // L1d-fused clampedReluSqr -> Q8_1 quantization: reads `src` once into 64-float stack tile,
        // never writes activated FP32 back to DRAM/L2, and emits 0-ULP identical Q8_1 blocks in ONE
        // OpenMP workshare (halving OpenMP forks across dense, shared, and routed FFN layers).
        void applyClampedReluSqrToQ8_1(
            const float *src,
            Q8_1Block *dst,
            int rows,
            int F,
            float limit)
        {
            if (rows <= 0 || F <= 0)
                return;
            const int f_blocks = (F + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            if ((F % 64) == 0)
            {
                const int pairs = f_blocks / 2;
                const int total_tasks = rows * pairs;
                auto do_fused = [&]() {
                    #pragma omp for schedule(static)
                    for (int task = 0; task < total_tasks; ++task)
                    {
                        const int r = task / pairs;
                        const int p = task % pairs;
                        const float *in = src + static_cast<std::size_t>(r) * static_cast<std::size_t>(F) +
                                          static_cast<std::size_t>(p) * 64u;
                        alignas(64) float tmp[64];
                        for (int j = 0; j < 64; ++j)
                            tmp[j] = clampedReluSqr(in[j], limit);
                        Q8_1Block *out = dst + static_cast<std::size_t>(r) * static_cast<std::size_t>(f_blocks) +
                                         static_cast<std::size_t>(p) * 2u;
                        llaminar2::cpu::native_quantised::quantizeTwoActivationBlocks(
                            tmp, out[0], out[1], CPUProjectionNumericalPolicy::BackendNative);
                    }
                };
                if (::llaminar::v2::inLexicalWorkshare() ||
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(F) >= 4096u)
                {
                    OMP_WORKSHARE_REGION(do_fused);
                }
                else
                {
                    for (int task = 0; task < total_tasks; ++task)
                    {
                        const int r = task / pairs;
                        const int p = task % pairs;
                        const float *in = src + static_cast<std::size_t>(r) * static_cast<std::size_t>(F) +
                                          static_cast<std::size_t>(p) * 64u;
                        alignas(64) float tmp[64];
                        for (int j = 0; j < 64; ++j)
                            tmp[j] = clampedReluSqr(in[j], limit);
                        Q8_1Block *out = dst + static_cast<std::size_t>(r) * static_cast<std::size_t>(f_blocks) +
                                         static_cast<std::size_t>(p) * 2u;
                        llaminar2::cpu::native_quantised::quantizeTwoActivationBlocks(
                            tmp, out[0], out[1], CPUProjectionNumericalPolicy::BackendNative);
                    }
                }
                return;
            }
            // Exact fallback for non-64-aligned F (e.g. tiny synthetic unit tests)
            const int total_blocks = rows * f_blocks;
            auto do_fallback = [&]() {
                #pragma omp for schedule(static)
                for (int task = 0; task < total_blocks; ++task)
                {
                    const int r = task / f_blocks;
                    const int b = task % f_blocks;
                    const int off = b * Q8_1Block::BLOCK_SIZE;
                    const int valid = std::min(static_cast<int>(Q8_1Block::BLOCK_SIZE), F - off);
                    const float *in = src + static_cast<std::size_t>(r) * static_cast<std::size_t>(F) + off;
                    alignas(64) float tmp[32] = {};
                    for (int j = 0; j < valid; ++j)
                        tmp[j] = clampedReluSqr(in[j], limit);
                    llaminar2::cpu::native_quantised::quantizeActivationBlock(
                        tmp,
                        dst[static_cast<std::size_t>(r) * static_cast<std::size_t>(f_blocks) + b],
                        valid,
                        CPUProjectionNumericalPolicy::BackendNative);
                }
            };
            if (::llaminar::v2::inLexicalWorkshare() ||
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(F) >= 4096u)
            {
                OMP_WORKSHARE_REGION(do_fallback);
            }
            else
            {
                for (int task = 0; task < total_blocks; ++task)
                {
                    const int r = task / f_blocks;
                    const int b = task % f_blocks;
                    const int off = b * Q8_1Block::BLOCK_SIZE;
                    const int valid = std::min(static_cast<int>(Q8_1Block::BLOCK_SIZE), F - off);
                    const float *in = src + static_cast<std::size_t>(r) * static_cast<std::size_t>(F) + off;
                    alignas(64) float tmp[32] = {};
                    for (int j = 0; j < valid; ++j)
                        tmp[j] = clampedReluSqr(in[j], limit);
                    llaminar2::cpu::native_quantised::quantizeActivationBlock(
                        tmp,
                        dst[static_cast<std::size_t>(r) * static_cast<std::size_t>(f_blocks) + b],
                        valid,
                        CPUProjectionNumericalPolicy::BackendNative);
                }
            }
        }

        void runActivatedDownProjection(
            float *up_fp32,
            const MatrixDesc &down,
            float *out,
            int M,
            int F,
            float limit,
            bool verifier_serial_mode,
            BumpScratch &scratch)
        {
            // For decode (M <= 2) and MTP verifier (verifier_serial_mode), fuse clampedReluSqr -> Q8_1
            // in L1d and call projectPrequantizedMulti directly. For prefill (M >= 3, !verifier_serial_mode),
            // preserve matmulRows -> projectRawMulti so AVX-512/AMX/AVX2 L1 prefill panels engage.
            if (down.encoding == MatrixEncoding::CPUNativeQuantised && (verifier_serial_mode || M <= 2))
            {
                const auto *packed = static_cast<const CPUNativeQuantisedPackedWeights *>(down.floating_data);
                if (packed && packed->hasInterleavedData())
                {
                    const std::size_t mark = scratch.mark();
                    const int f_blocks = (F + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
                    Q8_1Block *act_q8 = scratch.alloc<Q8_1Block>(
                        static_cast<std::size_t>(M) * static_cast<std::size_t>(f_blocks));
                    applyClampedReluSqrToQ8_1(up_fp32, act_q8, M, F, limit);
                    const CPUNativeQuantisedPackedWeights *ptrs[1] = {packed};
                    float *outs[1] = {out};
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                            act_q8, M, F, ptrs, outs, 1, verifier_serial_mode, scratch.remainingFloats()))
                    {
                        throw std::runtime_error("CPUNemoChonkMegakernels: fused activated down projection failed");
                    }
                    scratch.rewind(mark);
                    return;
                }
            }
            applyClampedReluSqrParallel(up_fp32, static_cast<std::size_t>(M) * static_cast<std::size_t>(F), limit);
            matmulRows(up_fp32, down, out, M, verifier_serial_mode, scratch);
        }

        // =====================================================================
        // Register-resident SIMD P=3 Householder GDP Recurrence (d_k=128, d_v=64)
        // =====================================================================
        void runGDPHeadRecurrence64(
            float *S,
            const float *q_raw,
            const float *k_raw0,
            const float *k_raw1,
            const float *k_raw2,
            const float *v_raw0,
            const float *v_raw1,
            const float *v_raw2,
            const float *gate,
            const float *alpha,
            const float *beta0,
            const float *beta1,
            const float *beta2,
            const float *ssm_norm_w,
            float *gdp_out,
            float *ssm_snapshot,
            int head,
            int hl,
            int dk,
            int M,
            int q_dim,
            int v_dim,
            float ssm_a_h,
            float dt_bias_h,
            float decay_min,
            float q_scale,
            float rms_eps,
            bool save_snapshot) noexcept
        {
            constexpr int dv = 64;
            const std::size_t ssm_layer_floats = static_cast<std::size_t>(hl) * static_cast<std::size_t>(dk) * dv;
            const float *k_ptrs[3] = {k_raw0, k_raw1, k_raw2};
            const float *v_ptrs[3] = {v_raw0, v_raw1, v_raw2};
            const float *b_ptrs[3] = {beta0, beta1, beta2};

            alignas(64) float qt_buf[256];
            alignas(64) float kt_buf[256];

            for (int t = 0; t < M; ++t)
            {
                const float *qt_src = q_raw + static_cast<std::size_t>(t) * static_cast<std::size_t>(q_dim) + head * dk;
                std::memcpy(qt_buf, qt_src, static_cast<std::size_t>(dk) * sizeof(float));
                l2NormRow(qt_buf, dk, 1e-6f);

                float g = softplus(alpha[static_cast<std::size_t>(t) * static_cast<std::size_t>(hl) + head] + dt_bias_h) * ssm_a_h;
                if (decay_min < 0.0f)
                    g = std::fmax(decay_min, std::fmin(0.0f, g));
                const float decay = std::exp(g);

                float *ot = gdp_out + static_cast<std::size_t>(t) * static_cast<std::size_t>(v_dim) + head * dv;

#if defined(__AVX512F__)
                alignas(64) float kt_all[3][256];
                const float *vt_all[3];
                float bt_all[3];
                for (int step = 0; step < 3; ++step)
                {
                    const float *kt_src = k_ptrs[step] + static_cast<std::size_t>(t) * static_cast<std::size_t>(q_dim) + head * dk;
                    std::memcpy(kt_all[step], kt_src, static_cast<std::size_t>(dk) * sizeof(float));
                    l2NormRow(kt_all[step], dk, 1e-6f);
                    vt_all[step] = v_ptrs[step] + static_cast<std::size_t>(t) * static_cast<std::size_t>(v_dim) + head * dv;
                    bt_all[step] = 1.0f / (1.0f + std::exp(-b_ptrs[step][static_cast<std::size_t>(t) * static_cast<std::size_t>(hl) + head]));
                }
                const __m512 vdecay = _mm512_set1_ps(decay);
                // Pass 1: fuse S *= decay with step-0 proj0 = S^T k0 (0-ULP identical)
                __m512 p0 = _mm512_setzero_ps(), p1 = _mm512_setzero_ps();
                __m512 p2 = _mm512_setzero_ps(), p3 = _mm512_setzero_ps();
                for (int d = 0; d < dk; ++d)
                {
                    const __m512 vkd = _mm512_set1_ps(kt_all[0][d]);
                    float *Sd = S + static_cast<std::size_t>(d) * dv;
                    const __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(Sd + 0), vdecay);
                    const __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(Sd + 16), vdecay);
                    const __m512 s2 = _mm512_mul_ps(_mm512_loadu_ps(Sd + 32), vdecay);
                    const __m512 s3 = _mm512_mul_ps(_mm512_loadu_ps(Sd + 48), vdecay);
                    _mm512_storeu_ps(Sd + 0, s0); _mm512_storeu_ps(Sd + 16, s1);
                    _mm512_storeu_ps(Sd + 32, s2); _mm512_storeu_ps(Sd + 48, s3);
                    p0 = _mm512_fmadd_ps(s0, vkd, p0); p1 = _mm512_fmadd_ps(s1, vkd, p1);
                    p2 = _mm512_fmadd_ps(s2, vkd, p2); p3 = _mm512_fmadd_ps(s3, vkd, p3);
                }
                for (int step = 0; step < 3; ++step)
                {
                    const __m512 vbt = _mm512_set1_ps(bt_all[step]);
                    const float *vt = vt_all[step];
                    p0 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vt + 0), p0), vbt);
                    p1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vt + 16), p1), vbt);
                    p2 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vt + 32), p2), vbt);
                    p3 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vt + 48), p3), vbt);
                    if (step < 2)
                    {
                        // Passes 2 & 3: fuse rank-1 S += k_step p^T with next step's proj = S^T k_{step+1} (saves 2 full 32 KiB passes!)
                        __m512 n0 = _mm512_setzero_ps(), n1 = _mm512_setzero_ps();
                        __m512 n2 = _mm512_setzero_ps(), n3 = _mm512_setzero_ps();
                        const float *k_cur = kt_all[step];
                        const float *k_nxt = kt_all[step + 1];
                        for (int d = 0; d < dk; ++d)
                        {
                            const __m512 vkd = _mm512_set1_ps(k_cur[d]);
                            const __m512 vkn = _mm512_set1_ps(k_nxt[d]);
                            float *Sd = S + static_cast<std::size_t>(d) * dv;
                            const __m512 s0 = _mm512_fmadd_ps(vkd, p0, _mm512_loadu_ps(Sd + 0));
                            const __m512 s1 = _mm512_fmadd_ps(vkd, p1, _mm512_loadu_ps(Sd + 16));
                            const __m512 s2 = _mm512_fmadd_ps(vkd, p2, _mm512_loadu_ps(Sd + 32));
                            const __m512 s3 = _mm512_fmadd_ps(vkd, p3, _mm512_loadu_ps(Sd + 48));
                            _mm512_storeu_ps(Sd + 0, s0); _mm512_storeu_ps(Sd + 16, s1);
                            _mm512_storeu_ps(Sd + 32, s2); _mm512_storeu_ps(Sd + 48, s3);
                            n0 = _mm512_fmadd_ps(s0, vkn, n0); n1 = _mm512_fmadd_ps(s1, vkn, n1);
                            n2 = _mm512_fmadd_ps(s2, vkn, n2); n3 = _mm512_fmadd_ps(s3, vkn, n3);
                        }
                        p0 = n0; p1 = n1; p2 = n2; p3 = n3;
                    }
                    else
                    {
                        // Pass 4: fuse step-2 rank-1 S update with final readout ot = S^T (qt * q_scale)
                        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
                        __m512 o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
                        const float *k_cur = kt_all[2];
                        for (int d = 0; d < dk; ++d)
                        {
                            const __m512 vkd = _mm512_set1_ps(k_cur[d]);
                            const __m512 vqd = _mm512_set1_ps(qt_buf[d] * q_scale);
                            float *Sd = S + static_cast<std::size_t>(d) * dv;
                            const __m512 s0 = _mm512_fmadd_ps(vkd, p0, _mm512_loadu_ps(Sd + 0));
                            const __m512 s1 = _mm512_fmadd_ps(vkd, p1, _mm512_loadu_ps(Sd + 16));
                            const __m512 s2 = _mm512_fmadd_ps(vkd, p2, _mm512_loadu_ps(Sd + 32));
                            const __m512 s3 = _mm512_fmadd_ps(vkd, p3, _mm512_loadu_ps(Sd + 48));
                            _mm512_storeu_ps(Sd + 0, s0); _mm512_storeu_ps(Sd + 16, s1);
                            _mm512_storeu_ps(Sd + 32, s2); _mm512_storeu_ps(Sd + 48, s3);
                            o0 = _mm512_fmadd_ps(s0, vqd, o0); o1 = _mm512_fmadd_ps(s1, vqd, o1);
                            o2 = _mm512_fmadd_ps(s2, vqd, o2); o3 = _mm512_fmadd_ps(s3, vqd, o3);
                        }
                        _mm512_storeu_ps(ot + 0, o0); _mm512_storeu_ps(ot + 16, o1);
                        _mm512_storeu_ps(ot + 32, o2); _mm512_storeu_ps(ot + 48, o3);
                    }
                }
#elif defined(__AVX2__) && defined(__FMA__)
                alignas(64) float kt_all[3][256];
                const float *vt_all[3];
                float bt_all[3];
                for (int step = 0; step < 3; ++step)
                {
                    const float *kt_src = k_ptrs[step] + static_cast<std::size_t>(t) * static_cast<std::size_t>(q_dim) + head * dk;
                    std::memcpy(kt_all[step], kt_src, static_cast<std::size_t>(dk) * sizeof(float));
                    l2NormRow(kt_all[step], dk, 1e-6f);
                    vt_all[step] = v_ptrs[step] + static_cast<std::size_t>(t) * static_cast<std::size_t>(v_dim) + head * dv;
                    bt_all[step] = 1.0f / (1.0f + std::exp(-b_ptrs[step][static_cast<std::size_t>(t) * static_cast<std::size_t>(hl) + head]));
                }
                const __m256 vdecay = _mm256_set1_ps(decay);
                __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
                __m256 p2 = _mm256_setzero_ps(), p3 = _mm256_setzero_ps();
                __m256 p4 = _mm256_setzero_ps(), p5 = _mm256_setzero_ps();
                __m256 p6 = _mm256_setzero_ps(), p7 = _mm256_setzero_ps();
                for (int d = 0; d < dk; ++d)
                {
                    const __m256 vkd = _mm256_set1_ps(kt_all[0][d]);
                    float *Sd = S + static_cast<std::size_t>(d) * dv;
                    const __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(Sd + 0), vdecay);
                    const __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(Sd + 8), vdecay);
                    const __m256 s2 = _mm256_mul_ps(_mm256_loadu_ps(Sd + 16), vdecay);
                    const __m256 s3 = _mm256_mul_ps(_mm256_loadu_ps(Sd + 24), vdecay);
                    const __m256 s4 = _mm256_mul_ps(_mm256_loadu_ps(Sd + 32), vdecay);
                    const __m256 s5 = _mm256_mul_ps(_mm256_loadu_ps(Sd + 40), vdecay);
                    const __m256 s6 = _mm256_mul_ps(_mm256_loadu_ps(Sd + 48), vdecay);
                    const __m256 s7 = _mm256_mul_ps(_mm256_loadu_ps(Sd + 56), vdecay);
                    _mm256_storeu_ps(Sd + 0, s0); _mm256_storeu_ps(Sd + 8, s1);
                    _mm256_storeu_ps(Sd + 16, s2); _mm256_storeu_ps(Sd + 24, s3);
                    _mm256_storeu_ps(Sd + 32, s4); _mm256_storeu_ps(Sd + 40, s5);
                    _mm256_storeu_ps(Sd + 48, s6); _mm256_storeu_ps(Sd + 56, s7);
                    p0 = _mm256_fmadd_ps(s0, vkd, p0); p1 = _mm256_fmadd_ps(s1, vkd, p1);
                    p2 = _mm256_fmadd_ps(s2, vkd, p2); p3 = _mm256_fmadd_ps(s3, vkd, p3);
                    p4 = _mm256_fmadd_ps(s4, vkd, p4); p5 = _mm256_fmadd_ps(s5, vkd, p5);
                    p6 = _mm256_fmadd_ps(s6, vkd, p6); p7 = _mm256_fmadd_ps(s7, vkd, p7);
                }
                alignas(64) float p_mem[dv];
                for (int step = 0; step < 3; ++step)
                {
                    const __m256 vbt = _mm256_set1_ps(bt_all[step]);
                    const float *vt = vt_all[step];
                    _mm256_store_ps(p_mem + 0, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vt + 0), p0), vbt));
                    _mm256_store_ps(p_mem + 8, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vt + 8), p1), vbt));
                    _mm256_store_ps(p_mem + 16, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vt + 16), p2), vbt));
                    _mm256_store_ps(p_mem + 24, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vt + 24), p3), vbt));
                    _mm256_store_ps(p_mem + 32, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vt + 32), p4), vbt));
                    _mm256_store_ps(p_mem + 40, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vt + 40), p5), vbt));
                    _mm256_store_ps(p_mem + 48, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vt + 48), p6), vbt));
                    _mm256_store_ps(p_mem + 56, _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vt + 56), p7), vbt));

                    __m256 n0 = _mm256_setzero_ps(), n1 = _mm256_setzero_ps();
                    __m256 n2 = _mm256_setzero_ps(), n3 = _mm256_setzero_ps();
                    __m256 n4 = _mm256_setzero_ps(), n5 = _mm256_setzero_ps();
                    __m256 n6 = _mm256_setzero_ps(), n7 = _mm256_setzero_ps();
                    const float *k_cur = kt_all[step];
                    const float *k_nxt = (step < 2) ? kt_all[step + 1] : qt_buf;
                    const float nxt_scale = (step < 2) ? 1.0f : q_scale;
                    for (int d = 0; d < dk; ++d)
                    {
                        const __m256 vkd = _mm256_set1_ps(k_cur[d]);
                        const __m256 vkn = _mm256_set1_ps(step < 2 ? k_nxt[d] : (k_nxt[d] * nxt_scale));
                        float *Sd = S + static_cast<std::size_t>(d) * dv;
                        const __m256 s0 = _mm256_fmadd_ps(vkd, _mm256_load_ps(p_mem + 0), _mm256_loadu_ps(Sd + 0));
                        const __m256 s1 = _mm256_fmadd_ps(vkd, _mm256_load_ps(p_mem + 8), _mm256_loadu_ps(Sd + 8));
                        const __m256 s2 = _mm256_fmadd_ps(vkd, _mm256_load_ps(p_mem + 16), _mm256_loadu_ps(Sd + 16));
                        const __m256 s3 = _mm256_fmadd_ps(vkd, _mm256_load_ps(p_mem + 24), _mm256_loadu_ps(Sd + 24));
                        const __m256 s4 = _mm256_fmadd_ps(vkd, _mm256_load_ps(p_mem + 32), _mm256_loadu_ps(Sd + 32));
                        const __m256 s5 = _mm256_fmadd_ps(vkd, _mm256_load_ps(p_mem + 40), _mm256_loadu_ps(Sd + 40));
                        const __m256 s6 = _mm256_fmadd_ps(vkd, _mm256_load_ps(p_mem + 48), _mm256_loadu_ps(Sd + 48));
                        const __m256 s7 = _mm256_fmadd_ps(vkd, _mm256_load_ps(p_mem + 56), _mm256_loadu_ps(Sd + 56));
                        _mm256_storeu_ps(Sd + 0, s0); _mm256_storeu_ps(Sd + 8, s1);
                        _mm256_storeu_ps(Sd + 16, s2); _mm256_storeu_ps(Sd + 24, s3);
                        _mm256_storeu_ps(Sd + 32, s4); _mm256_storeu_ps(Sd + 40, s5);
                        _mm256_storeu_ps(Sd + 48, s6); _mm256_storeu_ps(Sd + 56, s7);
                        n0 = _mm256_fmadd_ps(s0, vkn, n0); n1 = _mm256_fmadd_ps(s1, vkn, n1);
                        n2 = _mm256_fmadd_ps(s2, vkn, n2); n3 = _mm256_fmadd_ps(s3, vkn, n3);
                        n4 = _mm256_fmadd_ps(s4, vkn, n4); n5 = _mm256_fmadd_ps(s5, vkn, n5);
                        n6 = _mm256_fmadd_ps(s6, vkn, n6); n7 = _mm256_fmadd_ps(s7, vkn, n7);
                    }
                    if (step < 2)
                    {
                        p0 = n0; p1 = n1; p2 = n2; p3 = n3;
                        p4 = n4; p5 = n5; p6 = n6; p7 = n7;
                    }
                    else
                    {
                        _mm256_storeu_ps(ot + 0, n0); _mm256_storeu_ps(ot + 8, n1);
                        _mm256_storeu_ps(ot + 16, n2); _mm256_storeu_ps(ot + 24, n3);
                        _mm256_storeu_ps(ot + 32, n4); _mm256_storeu_ps(ot + 40, n5);
                        _mm256_storeu_ps(ot + 48, n6); _mm256_storeu_ps(ot + 56, n7);
                    }
                }
#else
                float proj[dv];
                for (int step = 0; step < 3; ++step)
                {
                    const float *kt_src = k_ptrs[step] + static_cast<std::size_t>(t) * static_cast<std::size_t>(q_dim) + head * dk;
                    std::memcpy(kt_buf, kt_src, static_cast<std::size_t>(dk) * sizeof(float));
                    l2NormRow(kt_buf, dk, 1e-6f);
                    const float *vt = v_ptrs[step] + static_cast<std::size_t>(t) * static_cast<std::size_t>(v_dim) + head * dv;
                    const float bt = 1.0f / (1.0f + std::exp(-b_ptrs[step][static_cast<std::size_t>(t) * static_cast<std::size_t>(hl) + head]));
                    std::memset(proj, 0, sizeof(proj));
                    if (step == 0)
                    {
                        for (int d = 0; d < dk; ++d)
                        {
                            const float kd = kt_buf[d];
                            float *Sd = S + static_cast<std::size_t>(d) * dv;
                            for (int v = 0; v < dv; ++v)
                            {
                                const float sv = Sd[v] * decay;
                                Sd[v] = sv;
                                proj[v] = std::fma(sv, kd, proj[v]);
                            }
                        }
                    }
                    else
                    {
                        for (int d = 0; d < dk; ++d)
                        {
                            const float kd = kt_buf[d];
                            const float *Sd = S + static_cast<std::size_t>(d) * dv;
                            for (int v = 0; v < dv; ++v)
                                proj[v] = std::fma(Sd[v], kd, proj[v]);
                        }
                    }
                    for (int v = 0; v < dv; ++v)
                        proj[v] = (vt[v] - proj[v]) * bt;
                    if (step < 2)
                    {
                        for (int d = 0; d < dk; ++d)
                        {
                            const float kd = kt_buf[d];
                            float *Sd = S + static_cast<std::size_t>(d) * dv;
                            for (int v = 0; v < dv; ++v)
                                Sd[v] = std::fma(kd, proj[v], Sd[v]);
                        }
                    }
                    else
                    {
                        std::memset(ot, 0, dv * sizeof(float));
                        for (int d = 0; d < dk; ++d)
                        {
                            const float kd = kt_buf[d];
                            const float qd = qt_buf[d] * q_scale;
                            float *Sd = S + static_cast<std::size_t>(d) * dv;
                            for (int v = 0; v < dv; ++v)
                            {
                                const float sv = std::fma(kd, proj[v], Sd[v]);
                                Sd[v] = sv;
                                ot[v] = std::fma(sv, qd, ot[v]);
                            }
                        }
                    }
                }
#endif
                // Gate BEFORE per-head RMSNorm (NemoChonk exact order!)
                const float *gt = gate + static_cast<std::size_t>(t) * static_cast<std::size_t>(v_dim) + head * dv;
                for (int v = 0; v < dv; ++v)
                    ot[v] *= silu(gt[v]);
                rmsNormRow(ot, ssm_norm_w + head * dv, ot, dv, rms_eps);
                if (save_snapshot && ssm_snapshot)
                {
                    float *snap_s = ssm_snapshot + static_cast<std::size_t>(t) * ssm_layer_floats +
                                    static_cast<std::size_t>(head) * static_cast<std::size_t>(dk) * dv;
                    std::memcpy(snap_s, S, static_cast<std::size_t>(dk) * dv * sizeof(float));
                }
            }
        }
        inline bool isValidCPUNativeQuantised(const MatrixDesc &m, int expected_cols) noexcept
        {
            if (m.encoding != MatrixEncoding::CPUNativeQuantised || m.rows <= 0 || m.cols != expected_cols)
                return false;
            const auto *p = static_cast<const CPUNativeQuantisedPackedWeights *>(m.floating_data);
            const int k_blocks = (expected_cols + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            return p && p->hasInterleavedData() && p->K == expected_cols && p->blocks_per_row == k_blocks;
        }
    } // namespace

    // =========================================================================
    // 1. GDP (Gated DeltaProduct, P=3) Megakernel
    // =========================================================================
    void executeGDP(
        const GDPMegakernelInvocation &inv,
        const CPUShortcutPrefetchContext *shortcut_prefetch)
    {
        const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
        if (M <= 0)
            return;
        const int H = inv.d_model;
        const int hl = inv.h_local;
        const int dk = inv.d_k;
        const int dv = inv.d_v;
        const int q_dim = hl * dk;
        const int v_dim = hl * dv;
        const int local_ch = q_dim + 3 * (q_dim + v_dim);

        BumpScratch scratch(inv.scratch, inv.scratch_bytes);

        // Pre-allocate all stage outputs and intermediates on the master thread so
        // the decode / MTP-verifier fast path can run inside ONE OMP_LAYER_PARALLEL team!
        float *cur = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(H));
        float *q_raw = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(q_dim));
        float *k_raw[3];
        float *v_raw[3];
        for (int p = 0; p < 3; ++p)
        {
            k_raw[p] = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(q_dim));
            v_raw[p] = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(v_dim));
        }
        float *gate = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(v_dim));
        float *alpha = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(hl));
        float *beta[3];
        for (int p = 0; p < 3; ++p)
            beta[p] = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(hl));
        float *gdp_out = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(v_dim));

        const MatrixDesc gdp_mats[12] = {
            inv.wq,
            inv.wk[0], inv.wk[1], inv.wk[2],
            inv.wv[0], inv.wv[1], inv.wv[2],
            inv.wg,
            inv.ssm_alpha,
            inv.ssm_beta[0], inv.ssm_beta[1], inv.ssm_beta[2],
        };
        float *gdp_outs[12] = {
            q_raw,
            k_raw[0], k_raw[1], k_raw[2],
            v_raw[0], v_raw[1], v_raw[2],
            gate,
            alpha,
            beta[0], beta[1], beta[2],
        };

        struct ConvSlice
        {
            int ch_offset;
            int width;
            const float *conv_w;
            float *data;
        };
        const ConvSlice slices[7] = {
            {0, q_dim, inv.conv_q_w, q_raw},
            {1 * q_dim, q_dim, inv.conv_k_w[0], k_raw[0]},
            {2 * q_dim, q_dim, inv.conv_k_w[1], k_raw[1]},
            {3 * q_dim, q_dim, inv.conv_k_w[2], k_raw[2]},
            {4 * q_dim + 0 * v_dim, v_dim, inv.conv_v_w[0], v_raw[0]},
            {4 * q_dim + 1 * v_dim, v_dim, inv.conv_v_w[1], v_raw[1]},
            {4 * q_dim + 2 * v_dim, v_dim, inv.conv_v_w[2], v_raw[2]},
        };
        const int q_end1 = q_dim;
        const int q_end2 = 2 * q_dim;
        const int q_end3 = 3 * q_dim;
        const int q_end4 = 4 * q_dim;
        const int v_end1 = q_end4 + v_dim;
        const int v_end2 = v_end1 + v_dim;
        const std::size_t conv_stride = static_cast<std::size_t>(3) * static_cast<std::size_t>(local_ch);
        auto do_conv = [&]() {
            #pragma omp for schedule(static)
            for (int gc = 0; gc < local_ch; ++gc)
            {
                int s = 0;
                if (gc < q_end4)
                    s = (gc < q_end2) ? (gc < q_end1 ? 0 : 1) : (gc < q_end3 ? 2 : 3);
                else
                    s = (gc < v_end1) ? 4 : (gc < v_end2 ? 5 : 6);
                const auto &sl = slices[s];
                const int c = gc - sl.ch_offset;
                float h0 = inv.conv_state[0 * local_ch + gc];
                float h1 = inv.conv_state[1 * local_ch + gc];
                float h2 = inv.conv_state[2 * local_ch + gc];
                const float w0 = sl.conv_w[c * 4 + 0];
                const float w1 = sl.conv_w[c * 4 + 1];
                const float w2 = sl.conv_w[c * 4 + 2];
                const float w3 = sl.conv_w[c * 4 + 3];
                for (int t = 0; t < M; ++t)
                {
                    float &slot = sl.data[static_cast<std::size_t>(t) * static_cast<std::size_t>(sl.width) + c];
                    const float xt = slot;
                    const float y = std::fma(xt, w3, std::fma(h2, w2, std::fma(h1, w1, h0 * w0)));
                    slot = silu(y);
                    h0 = h1;
                    h1 = h2;
                    h2 = xt;
                    if (inv.save_mtp_snapshot && inv.conv_snapshot)
                    {
                        float *snap_t = inv.conv_snapshot + static_cast<std::size_t>(t) * conv_stride;
                        snap_t[0 * local_ch + gc] = h0;
                        snap_t[1 * local_ch + gc] = h1;
                        snap_t[2 * local_ch + gc] = h2;
                    }
                }
                inv.conv_state[0 * local_ch + gc] = h0;
                inv.conv_state[1 * local_ch + gc] = h1;
                inv.conv_state[2 * local_ch + gc] = h2;
            }
        };

        const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));
        auto do_gdp = [&]() {
            #pragma omp for schedule(static)
            for (int head = 0; head < hl; ++head)
            {
                float *S = inv.ssm_state + static_cast<std::size_t>(head) * static_cast<std::size_t>(dk) * static_cast<std::size_t>(dv);
                if (dv == 64 && dk <= 256)
                {
                    runGDPHeadRecurrence64(
                        S, q_raw, k_raw[0], k_raw[1], k_raw[2],
                        v_raw[0], v_raw[1], v_raw[2], gate, alpha,
                        beta[0], beta[1], beta[2], inv.ssm_norm_w, gdp_out,
                        inv.ssm_snapshot, head, hl, dk, M, q_dim, v_dim,
                        inv.ssm_a[head], inv.ssm_dt_bias[head], inv.decay_min,
                        q_scale, inv.rms_eps, inv.save_mtp_snapshot && inv.ssm_snapshot != nullptr);
                }
                else
                {
                    std::vector<float> proj(static_cast<std::size_t>(dv));
                    for (int t = 0; t < M; ++t)
                    {
                        float *qt = q_raw + static_cast<std::size_t>(t) * q_dim + head * dk;
                        l2NormRow(qt, dk, 1e-6f);
                        float g = softplus(alpha[static_cast<std::size_t>(t) * hl + head] + inv.ssm_dt_bias[head]) * inv.ssm_a[head];
                        if (inv.decay_min < 0.0f)
                            g = std::fmax(inv.decay_min, std::fmin(0.0f, g));
                        const float decay = std::exp(g);
                        for (int i = 0; i < dk * dv; ++i)
                            S[i] *= decay;
                        for (int step = 0; step < 3; ++step)
                        {
                            float *kt = k_raw[step] + static_cast<std::size_t>(t) * q_dim + head * dk;
                            l2NormRow(kt, dk, 1e-6f);
                            const float *vt = v_raw[step] + static_cast<std::size_t>(t) * v_dim + head * dv;
                            const float bt = 1.0f / (1.0f + std::exp(-beta[step][static_cast<std::size_t>(t) * hl + head]));
                            std::fill(proj.begin(), proj.end(), 0.0f);
                            for (int d = 0; d < dk; ++d)
                            {
                                const float kd = kt[d];
                                const float *Sd = S + d * dv;
                                for (int v = 0; v < dv; ++v)
                                    proj[v] += Sd[v] * kd;
                            }
                            for (int v = 0; v < dv; ++v)
                                proj[v] = (vt[v] - proj[v]) * bt;
                            for (int d = 0; d < dk; ++d)
                            {
                                const float kd = kt[d];
                                float *Sd = S + d * dv;
                                for (int v = 0; v < dv; ++v)
                                    Sd[v] += kd * proj[v];
                            }
                        }
                        float *ot = gdp_out + static_cast<std::size_t>(t) * v_dim + head * dv;
                        std::fill(ot, ot + dv, 0.0f);
                        for (int d = 0; d < dk; ++d)
                        {
                            const float qd = qt[d] * q_scale;
                            const float *Sd = S + d * dv;
                            for (int v = 0; v < dv; ++v)
                                ot[v] += Sd[v] * qd;
                        }
                        const float *gt = gate + static_cast<std::size_t>(t) * v_dim + head * dv;
                        for (int v = 0; v < dv; ++v)
                            ot[v] *= silu(gt[v]);
                        rmsNormRow(ot, inv.ssm_norm_w + head * dv, ot, dv, inv.rms_eps);
                        if (inv.save_mtp_snapshot && inv.ssm_snapshot)
                        {
                            const std::size_t ssm_layer_floats = static_cast<std::size_t>(hl) * dk * dv;
                            float *snap_s = inv.ssm_snapshot + static_cast<std::size_t>(t) * ssm_layer_floats +
                                            static_cast<std::size_t>(head) * dk * dv;
                            std::memcpy(snap_s, S, static_cast<std::size_t>(dk) * dv * sizeof(float));
                        }
                    }
                }
            }
        };

        // Retained-team single-fork decode / MTP-verifier fast path (1 OpenMP fork instead of 9!)
        // Handles mixed CPUNativeQuantised (Q/K/V/G) + FP32 (ssm_alpha/ssm_beta) projections!
        const bool ep_needs_latent_up =
            (inv.prev_epilogue.kind == PrevEpilogueKind::MoELatentUpWideResWrite ||
             inv.prev_epilogue.kind == PrevEpilogueKind::MTPPlainResidualMoELatentUp);
        const bool sp_active =
            (inv.has_moe_shortcut && shortcut_prefetch && shortcut_prefetch->storage_cache &&
             shortcut_prefetch->handoff && inv.shortcut_out &&
             shortcut_prefetch->num_experts > 0 && shortcut_prefetch->top_k > 0 &&
             shortcut_prefetch->router_w.rows > 0);
        const CPUNativeQuantisedPackedWeights *gdp_q_ptrs[12];
        float *gdp_q_outs[12];
        int gdp_q_cnt = 0;
        int gdp_fp32_idx[12];
        int gdp_fp32_cnt = 0;
        bool all_gdp_supported = isValidCPUNativeQuantised(inv.wo, v_dim);
        for (int i = 0; all_gdp_supported && i < 12; ++i)
        {
            if (isValidCPUNativeQuantised(gdp_mats[i], H))
            {
                gdp_q_ptrs[gdp_q_cnt] = static_cast<const CPUNativeQuantisedPackedWeights *>(gdp_mats[i].floating_data);
                gdp_q_outs[gdp_q_cnt] = gdp_outs[i];
                ++gdp_q_cnt;
            }
            else if (gdp_mats[i].encoding == MatrixEncoding::FP32 &&
                     gdp_mats[i].floating_data != nullptr &&
                     gdp_mats[i].rows > 0 && gdp_mats[i].cols == H)
            {
                gdp_fp32_idx[gdp_fp32_cnt++] = i;
            }
            else
            {
                all_gdp_supported = false;
            }
        }
        const bool sp_router_floating =
            sp_active &&
            (shortcut_prefetch->router_w.encoding == MatrixEncoding::FP32 ||
             shortcut_prefetch->router_w.encoding == MatrixEncoding::FP16 ||
             shortcut_prefetch->router_w.encoding == MatrixEncoding::BF16) &&
            shortcut_prefetch->router_w.cols == H;
        const bool can_fuse_team =
            (M == 1 || inv.verifier_serial_mode) &&
            all_gdp_supported &&
            (!ep_needs_latent_up || isValidCPUNativeQuantised(inv.prev_epilogue.latent_up, 768)) &&
            (!sp_active || sp_router_floating);

        if (can_fuse_team)
        {
            constexpr int D_latent = 768;
            const int d_lat_blocks = (D_latent + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            const int h_blocks = (H + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            const int v_blocks = (v_dim + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;

            float *ep_normed = nullptr;
            Q8_1Block *ep_q8 = nullptr;
            float *ep_ffn_out = nullptr;
            const CPUNativeQuantisedPackedWeights *ep_packed = nullptr;
            if (ep_needs_latent_up)
            {
                ep_normed = scratch.alloc<float>(static_cast<std::size_t>(M) * D_latent);
                ep_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * d_lat_blocks);
                ep_ffn_out = scratch.alloc<float>(static_cast<std::size_t>(M) * H);
                ep_packed = static_cast<const CPUNativeQuantisedPackedWeights *>(inv.prev_epilogue.latent_up.floating_data);
            }

            float *router_logits = nullptr;
            if (sp_active)
            {
                router_logits = scratch.alloc<float>(
                    static_cast<std::size_t>(M) * static_cast<std::size_t>(shortcut_prefetch->num_experts));
                const std::size_t total_routes =
                    static_cast<std::size_t>(M) * static_cast<std::size_t>(shortcut_prefetch->top_k);
                shortcut_prefetch->handoff->expert_ids.resize(total_routes);
                shortcut_prefetch->handoff->expert_weights.resize(total_routes);
            }

            Q8_1Block *cur_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * h_blocks);
            Q8_1Block *gdp_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * v_blocks);
            const std::span<float> shared_partials = ensureSharedPartialSpan(scratch, M);

            // Precompute fused FP32 4-row block table across ssm_alpha + ssm_beta[0..2] (1 workshare, 0 forks!)
            int fp32_block_ends[12];
            int total_fp32_blocks = 0;
            for (int f = 0; f < gdp_fp32_cnt; ++f)
            {
                const int nb = (gdp_mats[gdp_fp32_idx[f]].rows + 3) / 4;
                total_fp32_blocks += M * nb;
                fp32_block_ends[f] = total_fp32_blocks;
            }

            const CPUNativeQuantisedPackedWeights *wo_ptr =
                static_cast<const CPUNativeQuantisedPackedWeights *>(inv.wo.floating_data);
            float *wo_out = inv.mixer_out;
            std::atomic<bool> team_failed{false};

            auto run_gdp_team = [&]() {
                if (ep_needs_latent_up)
                {
                    OMP_SINGLE([&]() {
                        const int stride = H + D_latent;
                        for (int m = 0; m < M; ++m)
                        {
                            const float *routed_in = inv.prev_epilogue.prev_ar_buf +
                                                     static_cast<std::size_t>(m) * static_cast<std::size_t>(stride) + H;
                            rmsNormRow(routed_in, inv.prev_epilogue.routed_norm_w,
                                       ep_normed + static_cast<std::size_t>(m) * D_latent,
                                       D_latent, inv.prev_epilogue.rms_eps);
                        }
                    });
                    CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(ep_normed, ep_q8, M, D_latent);
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                            ep_q8, M, D_latent, &ep_packed, &ep_ffn_out, 1,
                            inv.verifier_serial_mode, shared_partials))
                    {
                        team_failed.store(true, std::memory_order_relaxed);
                    }
                    OMP_SINGLE([&]() {
                        finishMoELatentUpEpilogueSerial(inv.prev_epilogue, inv.streams, ep_ffn_out, M, H, D_latent);
                        applyWideResReadNormSerial(inv.streams, inv.hc_attn_read, inv.attn_norm_w, cur, M, H, inv.rms_eps);
                        if (inv.has_moe_shortcut)
                        {
                            applyWideResReadNormSerial(inv.streams, inv.hc_moe_read, inv.ffn_pre_exp_norm_w,
                                                       inv.shortcut_out, M, H, inv.rms_eps);
                        }
                    });
                }
                else
                {
                    OMP_SINGLE([&]() {
                        if (inv.prev_epilogue.kind == PrevEpilogueKind::InitWideResFromEmbed)
                        {
                            for (int m = 0; m < M; ++m)
                            {
                                const float *src = inv.prev_epilogue.prev_ar_buf + static_cast<std::size_t>(m) * H;
                                float *dst = inv.streams + static_cast<std::size_t>(m) * 3u * H;
                                std::memcpy(dst + 0 * H, src, static_cast<std::size_t>(H) * sizeof(float));
                                std::memcpy(dst + 1 * H, src, static_cast<std::size_t>(H) * sizeof(float));
                                std::memcpy(dst + 2 * H, src, static_cast<std::size_t>(H) * sizeof(float));
                            }
                        }
                        else if (inv.prev_epilogue.kind == PrevEpilogueKind::PlainWideResWrite)
                        {
                            applyWideResWriteSerial(inv.streams, inv.prev_epilogue.hc_mix, inv.prev_epilogue.hc_write,
                                                    inv.prev_epilogue.prev_ar_buf, M, H);
                        }
                        applyWideResReadNormSerial(inv.streams, inv.hc_attn_read, inv.attn_norm_w, cur, M, H, inv.rms_eps);
                        if (inv.has_moe_shortcut)
                        {
                            applyWideResReadNormSerial(inv.streams, inv.hc_moe_read, inv.ffn_pre_exp_norm_w,
                                                       inv.shortcut_out, M, H, inv.rms_eps);
                        }
                    });
                }

                if (sp_active)
                {
                    matmulRows(inv.shortcut_out, shortcut_prefetch->router_w, router_logits, M,
                               inv.verifier_serial_mode, scratch);
                    OMP_SINGLE([&]() {
                        publishShortcutPrefetchFromLogitsSerial(router_logits, M, shortcut_prefetch);
                    });
                }

                if (gdp_q_cnt > 0)
                {
                    CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(cur, cur_q8, M, H);
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                            cur_q8, M, H, gdp_q_ptrs, gdp_q_outs, gdp_q_cnt,
                            inv.verifier_serial_mode, shared_partials))
                    {
                        team_failed.store(true, std::memory_order_relaxed);
                    }
                }

                if (total_fp32_blocks > 0)
                {
                    #pragma omp for schedule(static)
                    for (int g = 0; g < total_fp32_blocks; ++g)
                    {
                        int f = 0;
                        while (f + 1 < gdp_fp32_cnt && g >= fp32_block_ends[f])
                            ++f;
                        const int prev = (f > 0) ? fp32_block_ends[f - 1] : 0;
                        const int local = g - prev;
                        const int mi = gdp_fp32_idx[f];
                        const int N = gdp_mats[mi].rows;
                        const int nb = (N + 3) / 4;
                        const int m = local / nb;
                        const int n0 = (local % nb) * 4;
                        const auto *wf = static_cast<const float *>(gdp_mats[mi].floating_data);
                        const float *xm = cur + static_cast<std::size_t>(m) * static_cast<std::size_t>(H);
                        float *ym = gdp_outs[mi] + static_cast<std::size_t>(m) * static_cast<std::size_t>(N) + n0;
                        if (n0 + 4 <= N)
                        {
                            dot16LaneFP32_x4(
                                xm,
                                wf + static_cast<std::size_t>(n0 + 0) * static_cast<std::size_t>(H),
                                wf + static_cast<std::size_t>(n0 + 1) * static_cast<std::size_t>(H),
                                wf + static_cast<std::size_t>(n0 + 2) * static_cast<std::size_t>(H),
                                wf + static_cast<std::size_t>(n0 + 3) * static_cast<std::size_t>(H),
                                H, ym[0], ym[1], ym[2], ym[3]);
                        }
                        else
                        {
                            for (int n = n0; n < N; ++n)
                                ym[n - n0] = dot16LaneFP32(xm, wf + static_cast<std::size_t>(n) * static_cast<std::size_t>(H), H);
                        }
                    }
                }

                do_conv();
                do_gdp();

                CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(gdp_out, gdp_q8, M, v_dim);
                if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                        gdp_q8, M, v_dim, &wo_ptr, &wo_out, 1,
                        inv.verifier_serial_mode, shared_partials))
                {
                    team_failed.store(true, std::memory_order_relaxed);
                }
            };
            OMP_WORKSHARE_REGION(run_gdp_team);

            if (team_failed.load(std::memory_order_relaxed))
                throw std::runtime_error("CPUNemoChonkMegakernels: fused GDP projection failed");
            return;
        }

        // Prefill / non-CPUNativeQuantised fallback path
        applyPrevEpilogue(inv.prev_epilogue, inv.streams, M, H, 768, inv.verifier_serial_mode, scratch);
        applyWideResReadNorm(inv.streams, inv.hc_attn_read, inv.attn_norm_w, cur, M, H, inv.rms_eps);
        if (inv.has_moe_shortcut)
        {
            applyWideResReadNorm(inv.streams, inv.hc_moe_read, inv.ffn_pre_exp_norm_w, inv.shortcut_out, M, H, inv.rms_eps);
            runShortcutPrefetchIfConfigured(inv.shortcut_out, M, inv.verifier_serial_mode, scratch, shortcut_prefetch);
        }
        matmulRowsBundle(cur, M, H, gdp_mats, gdp_outs, 12, inv.verifier_serial_mode, scratch);
        OMP_WORKSHARE_REGION(do_conv);
        OMP_WORKSHARE_REGION(do_gdp);
        matmulRows(gdp_out, inv.wo, inv.mixer_out, M, inv.verifier_serial_mode, scratch);
    }

    void restoreGDPSnapshotRow(
        float *conv_state,
        const float *conv_snapshot,
        std::size_t conv_floats,
        float *ssm_state,
        const float *ssm_snapshot,
        std::size_t ssm_floats,
        int row)
    {
        if (row < 0 || !conv_state || !conv_snapshot || !ssm_state || !ssm_snapshot)
            return;
        std::memcpy(conv_state, conv_snapshot + static_cast<std::size_t>(row) * conv_floats,
                    conv_floats * sizeof(float));
        std::memcpy(ssm_state, ssm_snapshot + static_cast<std::size_t>(row) * ssm_floats,
                    ssm_floats * sizeof(float));
    }

    // =========================================================================
    // 2. NoPE Sparse MQA + DSA Lightning Indexer Megakernel
    // =========================================================================
    void executeMQADSA(
        const MQADSAMegakernelInvocation &inv,
        const CPUShortcutPrefetchContext *shortcut_prefetch)
    {
        const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
        if (M <= 0)
            return;
        const int H = inv.d_model;
        const int qh = inv.local_q_heads;
        const int hd = inv.head_dim;
        const int past = inv.device_past_len ? *inv.device_past_len : inv.past_len;
        const int total_kv = past + M;
        const int q_dim = qh * hd;

        BumpScratch scratch(inv.scratch, inv.scratch_bytes);
        float *cur = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(H));
        float *Q = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(q_dim));
        float *K = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(hd));
        float *V = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(hd));
        float *idx_k_raw = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(inv.idx_dim));

        const bool use_sparse = (!inv.kv_cache_only) && (total_kv > inv.idx_top_k);
        const bool ep_needs_latent_up =
            (inv.prev_epilogue.kind == PrevEpilogueKind::MoELatentUpWideResWrite ||
             inv.prev_epilogue.kind == PrevEpilogueKind::MTPPlainResidualMoELatentUp);
        const bool sp_active =
            (!inv.is_mtp_plain_residual && inv.has_moe_shortcut && shortcut_prefetch &&
             shortcut_prefetch->storage_cache && shortcut_prefetch->handoff && inv.shortcut_out &&
             shortcut_prefetch->num_experts > 0 && shortcut_prefetch->top_k > 0 &&
             shortcut_prefetch->router_w.rows > 0);

        const bool qkv_cpunq =
            isValidCPUNativeQuantised(inv.wk, H) &&
            isValidCPUNativeQuantised(inv.wv, H) &&
            isValidCPUNativeQuantised(inv.idx_k, H) &&
            (inv.kv_cache_only || (isValidCPUNativeQuantised(inv.wq, H) && isValidCPUNativeQuantised(inv.wo, q_dim)));
        const bool idx_proj_floating =
            (inv.idx_proj.encoding == MatrixEncoding::FP32 ||
             inv.idx_proj.encoding == MatrixEncoding::FP16 ||
             inv.idx_proj.encoding == MatrixEncoding::BF16) &&
            inv.idx_proj.cols == H;
        const bool sparse_cpunq =
            !use_sparse ||
            (isValidCPUNativeQuantised(inv.idx_q_b, H) && idx_proj_floating);
        const bool sp_router_floating =
            sp_active &&
            (shortcut_prefetch->router_w.encoding == MatrixEncoding::FP32 ||
             shortcut_prefetch->router_w.encoding == MatrixEncoding::FP16 ||
             shortcut_prefetch->router_w.encoding == MatrixEncoding::BF16) &&
            shortcut_prefetch->router_w.cols == H;
        const bool can_fuse_team =
            (M == 1 || inv.verifier_serial_mode) &&
            qkv_cpunq && sparse_cpunq &&
            (!ep_needs_latent_up || isValidCPUNativeQuantised(inv.prev_epilogue.latent_up, 768)) &&
            (!sp_active || sp_router_floating);

        if (can_fuse_team)
        {
            constexpr int D_latent = 768;
            const int d_lat_blocks = (D_latent + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            const int h_blocks = (H + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            const int q_blocks = (q_dim + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;

            float *ep_normed = nullptr;
            Q8_1Block *ep_q8 = nullptr;
            float *ep_ffn_out = nullptr;
            const CPUNativeQuantisedPackedWeights *ep_packed = nullptr;
            if (ep_needs_latent_up)
            {
                ep_normed = scratch.alloc<float>(static_cast<std::size_t>(M) * D_latent);
                ep_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * d_lat_blocks);
                ep_ffn_out = scratch.alloc<float>(static_cast<std::size_t>(M) * H);
                ep_packed = static_cast<const CPUNativeQuantisedPackedWeights *>(inv.prev_epilogue.latent_up.floating_data);
            }

            float *router_logits = nullptr;
            if (sp_active)
            {
                router_logits = scratch.alloc<float>(
                    static_cast<std::size_t>(M) * static_cast<std::size_t>(shortcut_prefetch->num_experts));
                const std::size_t total_routes =
                    static_cast<std::size_t>(M) * static_cast<std::size_t>(shortcut_prefetch->top_k);
                shortcut_prefetch->handoff->expert_ids.resize(total_routes);
                shortcut_prefetch->handoff->expert_weights.resize(total_routes);
            }

            Q8_1Block *cur_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * h_blocks);
            float *q_ln = nullptr;
            Q8_1Block *q_ln_q8 = nullptr;
            float *idx_q = nullptr;
            float *idx_w = nullptr;
            int *selected_all = nullptr;
            if (use_sparse)
            {
                q_ln = scratch.alloc<float>(static_cast<std::size_t>(M) * H);
                q_ln_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * h_blocks);
                idx_q = scratch.alloc<float>(static_cast<std::size_t>(M) * inv.idx_heads * inv.idx_dim);
                idx_w = scratch.alloc<float>(static_cast<std::size_t>(M) * inv.idx_heads);
                selected_all = scratch.alloc<int>(static_cast<std::size_t>(M) * static_cast<std::size_t>(inv.idx_top_k));
            }

            float *attn_out = inv.kv_cache_only ? nullptr : scratch.alloc<float>(static_cast<std::size_t>(M) * q_dim);
            Q8_1Block *attn_q8 = inv.kv_cache_only ? nullptr : scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * q_blocks);
            const std::span<float> shared_partials = ensureSharedPartialSpan(scratch, M);

            const CPUNativeQuantisedPackedWeights *qkv_ptrs[4];
            float *qkv_outs[4];
            int qkv_cnt = 0;
            if (inv.kv_cache_only)
            {
                qkv_ptrs[0] = static_cast<const CPUNativeQuantisedPackedWeights *>(inv.wk.floating_data);
                qkv_ptrs[1] = static_cast<const CPUNativeQuantisedPackedWeights *>(inv.wv.floating_data);
                qkv_ptrs[2] = static_cast<const CPUNativeQuantisedPackedWeights *>(inv.idx_k.floating_data);
                qkv_outs[0] = K; qkv_outs[1] = V; qkv_outs[2] = idx_k_raw;
                qkv_cnt = 3;
            }
            else
            {
                qkv_ptrs[0] = static_cast<const CPUNativeQuantisedPackedWeights *>(inv.wq.floating_data);
                qkv_ptrs[1] = static_cast<const CPUNativeQuantisedPackedWeights *>(inv.wk.floating_data);
                qkv_ptrs[2] = static_cast<const CPUNativeQuantisedPackedWeights *>(inv.wv.floating_data);
                qkv_ptrs[3] = static_cast<const CPUNativeQuantisedPackedWeights *>(inv.idx_k.floating_data);
                qkv_outs[0] = Q; qkv_outs[1] = K; qkv_outs[2] = V; qkv_outs[3] = idx_k_raw;
                qkv_cnt = 4;
            }
            const CPUNativeQuantisedPackedWeights *wo_ptr =
                inv.kv_cache_only ? nullptr : static_cast<const CPUNativeQuantisedPackedWeights *>(inv.wo.floating_data);
            float *wo_out = inv.mixer_out;
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
            const int total_th = M * qh;
            std::atomic<bool> team_failed{false};

            auto run_mqa_team = [&]() {
                if (ep_needs_latent_up)
                {
                    OMP_SINGLE([&]() {
                        const int stride = H + D_latent;
                        for (int m = 0; m < M; ++m)
                        {
                            const float *routed_in = inv.prev_epilogue.prev_ar_buf +
                                                     static_cast<std::size_t>(m) * static_cast<std::size_t>(stride) + H;
                            rmsNormRow(routed_in, inv.prev_epilogue.routed_norm_w,
                                       ep_normed + static_cast<std::size_t>(m) * D_latent,
                                       D_latent, inv.prev_epilogue.rms_eps);
                        }
                    });
                    CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(ep_normed, ep_q8, M, D_latent);
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                            ep_q8, M, D_latent, &ep_packed, &ep_ffn_out, 1,
                            inv.verifier_serial_mode, shared_partials))
                    {
                        team_failed.store(true, std::memory_order_relaxed);
                    }
                    OMP_SINGLE([&]() {
                        finishMoELatentUpEpilogueSerial(inv.prev_epilogue, inv.streams, ep_ffn_out, M, H, D_latent);
                    });
                }
                else if (inv.prev_epilogue.kind != PrevEpilogueKind::None)
                {
                    OMP_SINGLE([&]() {
                        if (inv.prev_epilogue.kind == PrevEpilogueKind::InitWideResFromEmbed)
                        {
                            for (int m = 0; m < M; ++m)
                            {
                                const float *src = inv.prev_epilogue.prev_ar_buf + static_cast<std::size_t>(m) * H;
                                float *dst = inv.streams + static_cast<std::size_t>(m) * 3u * H;
                                std::memcpy(dst + 0 * H, src, static_cast<std::size_t>(H) * sizeof(float));
                                std::memcpy(dst + 1 * H, src, static_cast<std::size_t>(H) * sizeof(float));
                                std::memcpy(dst + 2 * H, src, static_cast<std::size_t>(H) * sizeof(float));
                            }
                        }
                        else if (inv.prev_epilogue.kind == PrevEpilogueKind::PlainWideResWrite)
                        {
                            applyWideResWriteSerial(inv.streams, inv.prev_epilogue.hc_mix, inv.prev_epilogue.hc_write,
                                                    inv.prev_epilogue.prev_ar_buf, M, H);
                        }
                    });
                }

                OMP_SINGLE([&]() {
                    if (inv.is_mtp_plain_residual)
                    {
                        for (int m = 0; m < M; ++m)
                            rmsNormRow(inv.streams + static_cast<std::size_t>(m) * H, inv.attn_norm_w,
                                       cur + static_cast<std::size_t>(m) * H, H, inv.rms_eps);
                        if (inv.has_moe_shortcut)
                        {
                            for (int m = 0; m < M; ++m)
                                rmsNormRow(inv.streams + static_cast<std::size_t>(m) * H, inv.ffn_pre_exp_norm_w,
                                           inv.shortcut_out + static_cast<std::size_t>(m) * H, H, inv.rms_eps);
                        }
                    }
                    else
                    {
                        applyWideResReadNormSerial(inv.streams, inv.hc_attn_read, inv.attn_norm_w, cur, M, H, inv.rms_eps);
                        if (inv.has_moe_shortcut)
                        {
                            applyWideResReadNormSerial(inv.streams, inv.hc_moe_read, inv.ffn_pre_exp_norm_w,
                                                       inv.shortcut_out, M, H, inv.rms_eps);
                        }
                    }
                });

                if (sp_active)
                {
                    matmulRows(inv.shortcut_out, shortcut_prefetch->router_w, router_logits, M,
                               inv.verifier_serial_mode, scratch);
                    OMP_SINGLE([&]() {
                        publishShortcutPrefetchFromLogitsSerial(router_logits, M, shortcut_prefetch);
                    });
                }

                CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(cur, cur_q8, M, H);
                if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                        cur_q8, M, H, qkv_ptrs, qkv_outs, qkv_cnt,
                        inv.verifier_serial_mode, shared_partials))
                {
                    team_failed.store(true, std::memory_order_relaxed);
                }

                OMP_SINGLE([&]() {
                    for (int t = 0; t < M; ++t)
                    {
                        const int pos = past + t;
                        std::memcpy(inv.kv_k_cache + static_cast<std::size_t>(pos) * hd,
                                    K + static_cast<std::size_t>(t) * hd, static_cast<std::size_t>(hd) * sizeof(float));
                        std::memcpy(inv.kv_v_cache + static_cast<std::size_t>(pos) * hd,
                                    V + static_cast<std::size_t>(t) * hd, static_cast<std::size_t>(hd) * sizeof(float));
                        layerNormRow(idx_k_raw + static_cast<std::size_t>(t) * inv.idx_dim,
                                     inv.idx_k_norm_w, inv.idx_k_norm_b,
                                     inv.idx_k_cache + static_cast<std::size_t>(pos) * inv.idx_dim,
                                     inv.idx_dim, inv.ln_eps);
                    }
                    if (use_sparse)
                    {
                        for (int t = 0; t < M; ++t)
                            layerNormRow(cur + static_cast<std::size_t>(t) * H, inv.idx_q_norm_w, inv.idx_q_norm_b,
                                         q_ln + static_cast<std::size_t>(t) * H, H, inv.ln_eps);
                    }
                });

                if (!inv.kv_cache_only)
                {
                    if (use_sparse)
                    {
                        const CPUNativeQuantisedPackedWeights *iq_ptr =
                            static_cast<const CPUNativeQuantisedPackedWeights *>(inv.idx_q_b.floating_data);
                        CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(q_ln, q_ln_q8, M, H);
                        if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                                q_ln_q8, M, H, &iq_ptr, &idx_q, 1,
                                inv.verifier_serial_mode, shared_partials))
                        {
                            team_failed.store(true, std::memory_order_relaxed);
                        }
                        matmulRows(cur, inv.idx_proj, idx_w, M, inv.verifier_serial_mode, scratch, false,
                                   1.0f / std::sqrt(static_cast<float>(inv.idx_heads * inv.idx_dim)));
                        #pragma omp for schedule(dynamic, 1)
                        for (int t = 0; t < M; ++t)
                        {
                            const int causal_len = past + t + 1;
                            if (causal_len <= inv.idx_top_k)
                                continue;
                            std::vector<std::pair<float, int>> scored(static_cast<std::size_t>(causal_len));
                            const float *iq_t = idx_q + static_cast<std::size_t>(t) * inv.idx_heads * inv.idx_dim;
                            const float *iw_t = idx_w + static_cast<std::size_t>(t) * inv.idx_heads;
                            for (int ik = 0; ik < causal_len; ++ik)
                            {
                                const float *ik_vec = inv.idx_k_cache + static_cast<std::size_t>(ik) * inv.idx_dim;
                                float sc = 0.0f;
                                for (int h = 0; h < inv.idx_heads; ++h)
                                {
                                    const float dot = dot16LaneFP32(iq_t + h * inv.idx_dim, ik_vec, inv.idx_dim);
                                    sc += (dot > 0.0f ? dot : 0.0f) * iw_t[h];
                                }
                                scored[static_cast<std::size_t>(ik)] = {sc, ik};
                            }
                            std::partial_sort(scored.begin(), scored.begin() + inv.idx_top_k, scored.end(),
                                              [](const auto &a, const auto &b) {
                                                  return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
                                              });
                            int *sel_t = selected_all + static_cast<std::size_t>(t) * static_cast<std::size_t>(inv.idx_top_k);
                            for (int i = 0; i < inv.idx_top_k; ++i)
                                sel_t[i] = scored[static_cast<std::size_t>(i)].second;
                            std::sort(sel_t, sel_t + inv.idx_top_k);
                        }
                    }

                    thread_local std::vector<float> tl_logits;
                    #pragma omp for schedule(dynamic, 1)
                    for (int th = 0; th < total_th; ++th)
                    {
                        const int t = th / qh;
                        const int h = th % qh;
                        const int causal_len = past + t + 1;
                        const bool row_sparse = use_sparse && (causal_len > inv.idx_top_k);
                        const int n_attend = row_sparse ? inv.idx_top_k : causal_len;
                        const int *sel_t = row_sparse ? (selected_all + static_cast<std::size_t>(t) * inv.idx_top_k) : nullptr;
                        if (tl_logits.size() < static_cast<std::size_t>(n_attend))
                            tl_logits.resize(static_cast<std::size_t>(n_attend));

                        const float *qh_vec = Q + (static_cast<std::size_t>(t) * qh + h) * hd;
                        float *oh_vec = attn_out + (static_cast<std::size_t>(t) * qh + h) * hd;
                        float max_v = -std::numeric_limits<float>::infinity();
                        for (int i = 0; i < n_attend; ++i)
                        {
                            const int ik = row_sparse ? sel_t[i] : i;
                            const float *kv_k = inv.kv_k_cache + static_cast<std::size_t>(ik) * hd;
                            const float s = dot16LaneFP32(qh_vec, kv_k, hd) * attn_scale;
                            tl_logits[static_cast<std::size_t>(i)] = s;
                            if (s > max_v)
                                max_v = s;
                        }
                        double sum_e = 0.0;
                        for (int i = 0; i < n_attend; ++i)
                        {
                            const float e = std::exp(tl_logits[static_cast<std::size_t>(i)] - max_v);
                            tl_logits[static_cast<std::size_t>(i)] = e;
                            sum_e += e;
                        }
                        const float inv_sum = 1.0f / static_cast<float>(sum_e);
                        std::memset(oh_vec, 0, static_cast<std::size_t>(hd) * sizeof(float));
                        for (int i = 0; i < n_attend; ++i)
                        {
                            const float w = tl_logits[static_cast<std::size_t>(i)] * inv_sum;
                            const int ik = row_sparse ? sel_t[i] : i;
                            const float *kv_v = inv.kv_v_cache + static_cast<std::size_t>(ik) * hd;
                            int d = 0;
#if defined(__AVX512F__)
                            const __m512 vw = _mm512_set1_ps(w);
                            for (; d + 16 <= hd; d += 16)
                                _mm512_storeu_ps(oh_vec + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(kv_v + d), _mm512_loadu_ps(oh_vec + d)));
#elif defined(__AVX2__) && defined(__FMA__)
                            const __m256 vw = _mm256_set1_ps(w);
                            for (; d + 8 <= hd; d += 8)
                                _mm256_storeu_ps(oh_vec + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(kv_v + d), _mm256_loadu_ps(oh_vec + d)));
#endif
                            for (; d < hd; ++d)
                                oh_vec[d] = std::fma(w, kv_v[d], oh_vec[d]);
                        }
                    }

                    CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(attn_out, attn_q8, M, q_dim);
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                            attn_q8, M, q_dim, &wo_ptr, &wo_out, 1,
                            inv.verifier_serial_mode, shared_partials))
                    {
                        team_failed.store(true, std::memory_order_relaxed);
                    }
                }
            };
            OMP_WORKSHARE_REGION(run_mqa_team);

            if (team_failed.load(std::memory_order_relaxed))
                throw std::runtime_error("CPUNemoChonkMegakernels: fused MQADSA projection failed");

            if (inv.device_cached_tokens_mut)
            {
                const int next = *inv.device_cached_tokens_mut + M;
                *inv.device_cached_tokens_mut = (inv.max_ctx > 0 && next > inv.max_ctx) ? inv.max_ctx : next;
                if (inv.device_ring_head_mut && inv.max_ctx > 0)
                    *inv.device_ring_head_mut = (*inv.device_ring_head_mut + M) % inv.max_ctx;
            }
            return;
        }

        // Prefill / non-CPUNativeQuantised fallback path
        applyPrevEpilogue(inv.prev_epilogue, inv.streams, M, H, 768, inv.verifier_serial_mode, scratch);
        if (inv.is_mtp_plain_residual)
        {
            for (int m = 0; m < M; ++m)
                rmsNormRow(inv.streams + static_cast<std::size_t>(m) * H, inv.attn_norm_w,
                           cur + static_cast<std::size_t>(m) * H, H, inv.rms_eps);
            if (inv.has_moe_shortcut)
            {
                for (int m = 0; m < M; ++m)
                    rmsNormRow(inv.streams + static_cast<std::size_t>(m) * H, inv.ffn_pre_exp_norm_w,
                               inv.shortcut_out + static_cast<std::size_t>(m) * H, H, inv.rms_eps);
            }
        }
        else
        {
            applyWideResReadNorm(inv.streams, inv.hc_attn_read, inv.attn_norm_w, cur, M, H, inv.rms_eps);
            if (inv.has_moe_shortcut)
            {
                applyWideResReadNorm(inv.streams, inv.hc_moe_read, inv.ffn_pre_exp_norm_w, inv.shortcut_out, M, H, inv.rms_eps);
                runShortcutPrefetchIfConfigured(inv.shortcut_out, M, inv.verifier_serial_mode, scratch, shortcut_prefetch);
            }
        }

        if (inv.kv_cache_only)
        {
            const MatrixDesc kv_mats[3] = {inv.wk, inv.wv, inv.idx_k};
            float *kv_outs[3] = {K, V, idx_k_raw};
            matmulRowsBundle(cur, M, H, kv_mats, kv_outs, 3, inv.verifier_serial_mode, scratch);
        }
        else
        {
            const MatrixDesc qkv_mats[4] = {inv.wq, inv.wk, inv.wv, inv.idx_k};
            float *qkv_outs[4] = {Q, K, V, idx_k_raw};
            matmulRowsBundle(cur, M, H, qkv_mats, qkv_outs, 4, inv.verifier_serial_mode, scratch);
        }

        // Append K, V, and LayerNormed idx_k to caches
        for (int t = 0; t < M; ++t)
        {
            const int pos = past + t;
            std::memcpy(inv.kv_k_cache + static_cast<std::size_t>(pos) * hd,
                        K + static_cast<std::size_t>(t) * hd, static_cast<std::size_t>(hd) * sizeof(float));
            std::memcpy(inv.kv_v_cache + static_cast<std::size_t>(pos) * hd,
                        V + static_cast<std::size_t>(t) * hd, static_cast<std::size_t>(hd) * sizeof(float));
            layerNormRow(idx_k_raw + static_cast<std::size_t>(t) * inv.idx_dim,
                         inv.idx_k_norm_w, inv.idx_k_norm_b,
                         inv.idx_k_cache + static_cast<std::size_t>(pos) * inv.idx_dim,
                         inv.idx_dim, inv.ln_eps);
        }
        if (inv.kv_cache_only)
        {
            if (inv.device_cached_tokens_mut)
            {
                const int next = *inv.device_cached_tokens_mut + M;
                *inv.device_cached_tokens_mut = (inv.max_ctx > 0 && next > inv.max_ctx) ? inv.max_ctx : next;
                if (inv.device_ring_head_mut && inv.max_ctx > 0)
                    *inv.device_ring_head_mut = (*inv.device_ring_head_mut + M) % inv.max_ctx;
            }
            return;
        }

        float *idx_q = nullptr;
        float *idx_w = nullptr;
        int *selected_all = nullptr;
        if (use_sparse)
        {
            float *q_ln = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(H));
            for (int t = 0; t < M; ++t)
                layerNormRow(cur + static_cast<std::size_t>(t) * H, inv.idx_q_norm_w, inv.idx_q_norm_b,
                             q_ln + static_cast<std::size_t>(t) * H, H, inv.ln_eps);
            idx_q = scratch.alloc<float>(static_cast<std::size_t>(M) * inv.idx_heads * inv.idx_dim);
            idx_w = scratch.alloc<float>(static_cast<std::size_t>(M) * inv.idx_heads);
            matmulRows(q_ln, inv.idx_q_b, idx_q, M, inv.verifier_serial_mode, scratch);
            matmulRows(cur, inv.idx_proj, idx_w, M, inv.verifier_serial_mode, scratch, false,
                       1.0f / std::sqrt(static_cast<float>(inv.idx_heads * inv.idx_dim)));

            selected_all = scratch.alloc<int>(static_cast<std::size_t>(M) * static_cast<std::size_t>(inv.idx_top_k));
            auto do_idx = [&]() {
                #pragma omp for schedule(dynamic, 1)
                for (int t = 0; t < M; ++t)
                {
                    const int causal_len = past + t + 1;
                    if (causal_len <= inv.idx_top_k)
                        continue;
                    std::vector<std::pair<float, int>> scored(static_cast<std::size_t>(causal_len));
                    const float *iq_t = idx_q + static_cast<std::size_t>(t) * inv.idx_heads * inv.idx_dim;
                    const float *iw_t = idx_w + static_cast<std::size_t>(t) * inv.idx_heads;
                    for (int ik = 0; ik < causal_len; ++ik)
                    {
                        const float *ik_vec = inv.idx_k_cache + static_cast<std::size_t>(ik) * inv.idx_dim;
                        float sc = 0.0f;
                        for (int h = 0; h < inv.idx_heads; ++h)
                        {
                            const float dot = dot16LaneFP32(iq_t + h * inv.idx_dim, ik_vec, inv.idx_dim);
                            sc += (dot > 0.0f ? dot : 0.0f) * iw_t[h];
                        }
                        scored[static_cast<std::size_t>(ik)] = {sc, ik};
                    }
                    std::partial_sort(scored.begin(), scored.begin() + inv.idx_top_k, scored.end(),
                                      [](const auto &a, const auto &b) {
                                          return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
                                      });
                    int *sel_t = selected_all + static_cast<std::size_t>(t) * static_cast<std::size_t>(inv.idx_top_k);
                    for (int i = 0; i < inv.idx_top_k; ++i)
                        sel_t[i] = scored[static_cast<std::size_t>(i)].second;
                    std::sort(sel_t, sel_t + inv.idx_top_k);
                }
            };
            OMP_WORKSHARE_REGION(do_idx);
        }

        float *attn_out = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(q_dim));
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const int total_th = M * qh;

        // Single OpenMP region over all (t, h) pairs with SIMD Q·K and SIMD V accumulation!
        auto do_attn = [&]() {
            thread_local std::vector<float> tl_logits;
            #pragma omp for schedule(dynamic, 1)
            for (int th = 0; th < total_th; ++th)
            {
                const int t = th / qh;
                const int h = th % qh;
                const int causal_len = past + t + 1;
                const bool row_sparse = use_sparse && (causal_len > inv.idx_top_k);
                const int n_attend = row_sparse ? inv.idx_top_k : causal_len;
                const int *sel_t = row_sparse ? (selected_all + static_cast<std::size_t>(t) * inv.idx_top_k) : nullptr;
                if (tl_logits.size() < static_cast<std::size_t>(n_attend))
                    tl_logits.resize(static_cast<std::size_t>(n_attend));

                const float *qh_vec = Q + (static_cast<std::size_t>(t) * qh + h) * hd;
                float *oh_vec = attn_out + (static_cast<std::size_t>(t) * qh + h) * hd;
                float max_v = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < n_attend; ++i)
                {
                    const int ik = row_sparse ? sel_t[i] : i;
                    const float *kv_k = inv.kv_k_cache + static_cast<std::size_t>(ik) * hd;
                    const float s = dot16LaneFP32(qh_vec, kv_k, hd) * attn_scale;
                    tl_logits[static_cast<std::size_t>(i)] = s;
                    if (s > max_v)
                        max_v = s;
                }
                double sum_e = 0.0;
                for (int i = 0; i < n_attend; ++i)
                {
                    const float e = std::exp(tl_logits[static_cast<std::size_t>(i)] - max_v);
                    tl_logits[static_cast<std::size_t>(i)] = e;
                    sum_e += e;
                }
                const float inv_sum = 1.0f / static_cast<float>(sum_e);
                std::memset(oh_vec, 0, static_cast<std::size_t>(hd) * sizeof(float));
                for (int i = 0; i < n_attend; ++i)
                {
                    const float w = tl_logits[static_cast<std::size_t>(i)] * inv_sum;
                    const int ik = row_sparse ? sel_t[i] : i;
                    const float *kv_v = inv.kv_v_cache + static_cast<std::size_t>(ik) * hd;
                    int d = 0;
#if defined(__AVX512F__)
                    const __m512 vw = _mm512_set1_ps(w);
                    for (; d + 16 <= hd; d += 16)
                        _mm512_storeu_ps(oh_vec + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(kv_v + d), _mm512_loadu_ps(oh_vec + d)));
#elif defined(__AVX2__) && defined(__FMA__)
                    const __m256 vw = _mm256_set1_ps(w);
                    for (; d + 8 <= hd; d += 8)
                        _mm256_storeu_ps(oh_vec + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(kv_v + d), _mm256_loadu_ps(oh_vec + d)));
#endif
                    for (; d < hd; ++d)
                        oh_vec[d] = std::fma(w, kv_v[d], oh_vec[d]);
                }
            }
        };
        OMP_WORKSHARE_REGION(do_attn);

        matmulRows(attn_out, inv.wo, inv.mixer_out, M, inv.verifier_serial_mode, scratch);
        if (inv.device_cached_tokens_mut)
        {
            const int next = *inv.device_cached_tokens_mut + M;
            *inv.device_cached_tokens_mut = (inv.max_ctx > 0 && next > inv.max_ctx) ? inv.max_ctx : next;
            if (inv.device_ring_head_mut && inv.max_ctx > 0)
                *inv.device_ring_head_mut = (*inv.device_ring_head_mut + M) % inv.max_ctx;
        }
    }

    // =========================================================================
    // 3. Dense FFN & Latent Shortcut MoE Megakernel (with Hit-First SSD Streaming)
    // =========================================================================
    namespace
    {
        struct ActiveExpertPair
        {
            int expert_id = -1;
            MatrixDesc up{};
            MatrixDesc down{};
        };

        void runRoutedExpertBatch(
            std::span<const ActiveExpertPair> batch,
            const float *latent,
            const Q8_1Block *latent_q8,
            const int *route_expert_ids,
            float *route_outputs,
            int M,
            int E,
            int K,
            int D,
            int F_exp,
            float relu_clamp,
            bool verifier_serial_mode,
            BumpScratch &scratch)
        {
            if (batch.empty())
                return;

            const int d_blocks = (D + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;

            // Fast Path A: M == 1 decode with all CPUNativeQuantised experts ->
            // ONE fused `up` team sharing L1d-resident latent_q8 + L1d-fused clampedReluSqr->Q8_1 +
            // ONE fused multi-input `down` team (3 OpenMP forks total per layer!).
            if (M == 1 && batch.size() <= 32u)
            {
                bool all_cpu_nq = (latent_q8 != nullptr);
                int f_common = 0;
                for (const auto &ep : batch)
                {
                    if (ep.up.rows <= 0 || ep.down.rows <= 0 ||
                        ep.up.encoding != MatrixEncoding::CPUNativeQuantised ||
                        ep.down.encoding != MatrixEncoding::CPUNativeQuantised ||
                        ep.up.cols != D || ep.down.rows != D || ep.down.cols != ep.up.rows)
                    {
                        all_cpu_nq = false;
                        break;
                    }
                    if (f_common == 0)
                        f_common = ep.up.rows;
                    else if (ep.up.rows != f_common)
                    {
                        all_cpu_nq = false;
                        break;
                    }
                }
                if (all_cpu_nq && f_common > 0)
                {
                    const int cnt = static_cast<int>(batch.size());
                    const std::size_t mark = scratch.mark();
                    std::array<const CPUNativeQuantisedPackedWeights *, 32> up_ptrs{};
                    std::array<const CPUNativeQuantisedPackedWeights *, 32> dn_ptrs{};
                    std::array<float *, 32> up_outs{};
                    std::array<float *, 32> dn_outs{};
                    std::array<const Q8_1Block *, 32> dn_q8_ptrs{};
                    std::array<int, 32> slot_k{};

                    const int f_blocks = (f_common + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
                    float *up_buf = scratch.alloc<float>(static_cast<std::size_t>(cnt) * static_cast<std::size_t>(f_common));
                    Q8_1Block *act_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(cnt) * static_cast<std::size_t>(f_blocks));

                    int n_valid = 0;
                    for (int b = 0; b < cnt; ++b)
                    {
                        int first_k = -1;
                        for (int k = 0; k < K; ++k)
                        {
                            if (route_expert_ids[k] == batch[static_cast<std::size_t>(b)].expert_id)
                            {
                                first_k = k;
                                break;
                            }
                        }
                        if (first_k < 0)
                            continue;
                        up_ptrs[static_cast<std::size_t>(n_valid)] =
                            static_cast<const CPUNativeQuantisedPackedWeights *>(batch[static_cast<std::size_t>(b)].up.floating_data);
                        dn_ptrs[static_cast<std::size_t>(n_valid)] =
                            static_cast<const CPUNativeQuantisedPackedWeights *>(batch[static_cast<std::size_t>(b)].down.floating_data);
                        up_outs[static_cast<std::size_t>(n_valid)] = up_buf + static_cast<std::size_t>(n_valid) * f_common;
                        dn_outs[static_cast<std::size_t>(n_valid)] = route_outputs + static_cast<std::size_t>(first_k) * D;
                        dn_q8_ptrs[static_cast<std::size_t>(n_valid)] = act_q8 + static_cast<std::size_t>(n_valid) * f_blocks;
                        slot_k[static_cast<std::size_t>(n_valid)] = first_k;
                        ++n_valid;
                    }
                    if (n_valid > 0)
                    {
                        if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                                latent_q8, 1, D, up_ptrs.data(), up_outs.data(), n_valid, false,
                                scratch.remainingFloats()))
                        {
                            throw std::runtime_error("CPUNemoChonkMegakernels: M=1 fused MoE up projection failed");
                        }
                        applyClampedReluSqrToQ8_1(up_buf, act_q8, n_valid, f_common, relu_clamp);
                        if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMultiInputM1(
                                dn_q8_ptrs.data(), f_common, dn_ptrs.data(), dn_outs.data(), n_valid,
                                scratch.remainingFloats()))
                        {
                            throw std::runtime_error("CPUNemoChonkMegakernels: M=1 fused MoE down projection failed");
                        }
                        // Copy to any duplicate route slot (cannot occur for distinct top-K, defensive)
                        for (int i = 0; i < n_valid; ++i)
                        {
                            const int eid = route_expert_ids[slot_k[static_cast<std::size_t>(i)]];
                            for (int k = slot_k[static_cast<std::size_t>(i)] + 1; k < K; ++k)
                            {
                                if (route_expert_ids[k] == eid)
                                {
                                    std::memcpy(route_outputs + static_cast<std::size_t>(k) * D,
                                                dn_outs[static_cast<std::size_t>(i)],
                                                static_cast<std::size_t>(D) * sizeof(float));
                                }
                            }
                        }
                    }
                    scratch.rewind(mark);
                    return;
                }
            }

            // Fast Path B: Zero-heap-alloc CSR bucketing + batched fused M1 GEMV for MTP verifier
            // (all verifier_serial_mode slots: 0-ULP identical to serial M=1, ~3 OpenMP forks/layer!)
            // and low-multiplicity prefill experts (n_tok <= 2), with LPT AMX/AVX-512/AVX2 L1 panels
            // for multi-token prefill experts (n_tok >= 3).
            const std::size_t mark = scratch.mark();
            const int nb = static_cast<int>(batch.size());
            const int total_routes = M * K;

            int *eid_to_batch = scratch.alloc<int>(static_cast<std::size_t>(E));
            std::fill(eid_to_batch, eid_to_batch + E, -1);
            int f_common = F_exp;
            for (int b = 0; b < nb; ++b)
            {
                const int eid = batch[static_cast<std::size_t>(b)].expert_id;
                if (eid >= 0 && eid < E &&
                    batch[static_cast<std::size_t>(b)].up.rows > 0 &&
                    batch[static_cast<std::size_t>(b)].down.rows > 0)
                {
                    eid_to_batch[eid] = b;
                    if (f_common <= 0)
                        f_common = batch[static_cast<std::size_t>(b)].up.rows;
                }
            }

            int *counts = scratch.alloc<int>(static_cast<std::size_t>(nb));
            std::memset(counts, 0, static_cast<std::size_t>(nb) * sizeof(int));
            int matched_routes = 0;
            for (int r = 0; r < total_routes; ++r)
            {
                const int eid = route_expert_ids[r];
                if (eid >= 0 && eid < E)
                {
                    const int b = eid_to_batch[eid];
                    if (b >= 0)
                    {
                        ++counts[b];
                        ++matched_routes;
                    }
                }
            }
            if (matched_routes == 0)
            {
                scratch.rewind(mark);
                return;
            }

            int *offsets = scratch.alloc<int>(static_cast<std::size_t>(nb) + 1u);
            int *cursors = scratch.alloc<int>(static_cast<std::size_t>(nb));
            offsets[0] = 0;
            for (int b = 0; b < nb; ++b)
            {
                cursors[b] = offsets[b];
                offsets[b + 1] = offsets[b] + counts[b];
            }
            int *slot_list = scratch.alloc<int>(static_cast<std::size_t>(matched_routes));
            for (int r = 0; r < total_routes; ++r)
            {
                const int eid = route_expert_ids[r];
                if (eid >= 0 && eid < E)
                {
                    const int b = eid_to_batch[eid];
                    if (b >= 0)
                        slot_list[cursors[b]++] = r;
                }
            }

            // Partition active batch experts into fused M1 GEMV slots vs heavy multi-token L1 panels
            struct FusedSlotItem
            {
                int batch_idx;
                int route_slot;
            };
            FusedSlotItem *fused_items = scratch.alloc<FusedSlotItem>(static_cast<std::size_t>(matched_routes));
            int *heavy_batches = scratch.alloc<int>(static_cast<std::size_t>(nb));
            int n_fused = 0;
            int n_heavy = 0;

            for (int b = 0; b < nb; ++b)
            {
                const int n_tok = counts[b];
                if (n_tok == 0)
                    continue;
                const auto &ep = batch[static_cast<std::size_t>(b)];
                const bool can_fuse_m1 =
                    latent_q8 != nullptr && f_common > 0 &&
                    ep.up.encoding == MatrixEncoding::CPUNativeQuantised &&
                    ep.down.encoding == MatrixEncoding::CPUNativeQuantised &&
                    ep.up.rows == f_common && ep.up.cols == D &&
                    ep.down.rows == D && ep.down.cols == f_common &&
                    (verifier_serial_mode || n_tok <= 2);
                if (can_fuse_m1)
                {
                    const int beg = offsets[b];
                    const int end = offsets[b + 1];
                    for (int idx = beg; idx < end; ++idx)
                        fused_items[n_fused++] = FusedSlotItem{b, slot_list[idx]};
                }
                else
                {
                    heavy_batches[n_heavy++] = b;
                }
            }

            // 1. Batched Fused M1 GEMV slices (max 32 descriptors/launch = matches projectPrequantizedMultiInputM1):
            //    Slots are ordered by expert so shared verifier experts stay L2-resident across adjacent descriptors!
            if (n_fused > 0)
            {
                constexpr int kSliceMax = 32;
                const std::size_t fused_mark = scratch.mark();
                const int f_blocks = (f_common + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
                const int slice_cap = std::min(kSliceMax, n_fused);
                float *up_buf = scratch.alloc<float>(static_cast<std::size_t>(slice_cap) * static_cast<std::size_t>(f_common));
                Q8_1Block *act_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(slice_cap) * static_cast<std::size_t>(f_blocks));

                std::array<const Q8_1Block *, kSliceMax> up_q8_ptrs{};
                std::array<const CPUNativeQuantisedPackedWeights *, kSliceMax> up_ptrs{};
                std::array<float *, kSliceMax> up_outs{};
                std::array<const Q8_1Block *, kSliceMax> dn_q8_ptrs{};
                std::array<const CPUNativeQuantisedPackedWeights *, kSliceMax> dn_ptrs{};
                std::array<float *, kSliceMax> dn_outs{};

                for (int base = 0; base < n_fused; base += kSliceMax)
                {
                    const int cnt = std::min(kSliceMax, n_fused - base);
                    for (int i = 0; i < cnt; ++i)
                    {
                        const auto &item = fused_items[base + i];
                        const auto &ep = batch[static_cast<std::size_t>(item.batch_idx)];
                        const int m = item.route_slot / K;
                        up_q8_ptrs[static_cast<std::size_t>(i)] =
                            latent_q8 + static_cast<std::size_t>(m) * static_cast<std::size_t>(d_blocks);
                        up_ptrs[static_cast<std::size_t>(i)] =
                            static_cast<const CPUNativeQuantisedPackedWeights *>(ep.up.floating_data);
                        up_outs[static_cast<std::size_t>(i)] =
                            up_buf + static_cast<std::size_t>(i) * static_cast<std::size_t>(f_common);
                        dn_q8_ptrs[static_cast<std::size_t>(i)] =
                            act_q8 + static_cast<std::size_t>(i) * static_cast<std::size_t>(f_blocks);
                        dn_ptrs[static_cast<std::size_t>(i)] =
                            static_cast<const CPUNativeQuantisedPackedWeights *>(ep.down.floating_data);
                        dn_outs[static_cast<std::size_t>(i)] =
                            route_outputs + static_cast<std::size_t>(item.route_slot) * static_cast<std::size_t>(D);
                    }
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMultiInputM1(
                            up_q8_ptrs.data(), D, up_ptrs.data(), up_outs.data(), cnt,
                            scratch.remainingFloats()))
                    {
                        throw std::runtime_error("CPUNemoChonkMegakernels: batched fused MoE up projection failed");
                    }
                    applyClampedReluSqrToQ8_1(up_buf, act_q8, cnt, f_common, relu_clamp);
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMultiInputM1(
                            dn_q8_ptrs.data(), f_common, dn_ptrs.data(), dn_outs.data(), cnt,
                            scratch.remainingFloats()))
                    {
                        throw std::runtime_error("CPUNemoChonkMegakernels: batched fused MoE down projection failed");
                    }
                }
                scratch.rewind(fused_mark);
            }

            // 2. Heavy multi-token experts (n_tok >= 3 prefill AMX/AVX-512/AVX2 L1 panels, or non-NQ fallback)
            if (n_heavy > 0)
            {
                std::sort(heavy_batches, heavy_batches + n_heavy, [&](int a, int b) {
                    return counts[a] > counts[b];
                });
                for (int hi = 0; hi < n_heavy; ++hi)
                {
                    const int b = heavy_batches[hi];
                    const int n_tok = counts[b];
                    const int *slots_b = slot_list + offsets[b];
                    const auto &ep = batch[static_cast<std::size_t>(b)];
                    const int f_e = ep.up.rows > 0 ? ep.up.rows : F_exp;
                    const std::size_t iter_mark = scratch.mark();
                    float *exp_in = scratch.alloc<float>(static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(D));
                    float *exp_h = scratch.alloc<float>(static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(f_e));
                    float *exp_out = scratch.alloc<float>(static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(D));
                    for (int r = 0; r < n_tok; ++r)
                    {
                        const int m = slots_b[r] / K;
                        std::memcpy(exp_in + static_cast<std::size_t>(r) * D,
                                    latent + static_cast<std::size_t>(m) * D,
                                    static_cast<std::size_t>(D) * sizeof(float));
                    }
                    matmulRows(exp_in, ep.up, exp_h, n_tok, verifier_serial_mode, scratch);
                    runActivatedDownProjection(exp_h, ep.down, exp_out, n_tok, f_e, relu_clamp, verifier_serial_mode, scratch);
                    for (int r = 0; r < n_tok; ++r)
                    {
                        const int slot = slots_b[r];
                        std::memcpy(route_outputs + static_cast<std::size_t>(slot) * D,
                                    exp_out + static_cast<std::size_t>(r) * D,
                                    static_cast<std::size_t>(D) * sizeof(float));
                    }
                    scratch.rewind(iter_mark);
                }
            }
            scratch.rewind(mark);
        }

        ActiveExpertPair pairFromPinnedTriple(const PinnedRoutedExpertTriple &tr, int D, int F_exp)
        {
            ActiveExpertPair out;
            out.expert_id = tr.expert_id;
            auto bindEngine = [](ITensorGemm *eng, int fallback_n, int fallback_k) -> MatrixDesc {
                MatrixDesc d{};
                if (!eng)
                    return d;
                if (const auto *packed = eng->exportCPUNativeQuantisedPackedWeights();
                    packed && packed->hasInterleavedData())
                {
                    d.encoding = MatrixEncoding::CPUNativeQuantised;
                    d.floating_data = packed;
                    d.rows = packed->N;
                    d.cols = packed->K;
                    return d;
                }
                ContiguousFloatingPointWeightDescriptor fdesc{};
                if (eng->exportContiguousFloatingPointWeights(fdesc) && fdesc.valid())
                {
                    if (fdesc.type == TensorType::FP32) d.encoding = MatrixEncoding::FP32;
                    else if (fdesc.type == TensorType::FP16) d.encoding = MatrixEncoding::FP16;
                    else if (fdesc.type == TensorType::BF16) d.encoding = MatrixEncoding::BF16;
                    d.floating_data = fdesc.data;
                    d.rows = fdesc.n > 0 ? fdesc.n : fallback_n;
                    d.cols = fdesc.k > 0 ? fdesc.k : fallback_k;
                }
                return d;
            };
            out.up = bindEngine(tr.up, F_exp, D);
            out.down = bindEngine(tr.down, D, F_exp);
            return out;
        }
        struct PreparedFusedMoEBatch
        {
            static constexpr int kSliceMax = 32;
            bool valid = false;
            int n_fused = 0;
            int f_common = 0;
            int f_blocks = 0;
            int d_blocks = 0;
            bool all_same_m0 = false;
            const Q8_1Block **up_q8_ptrs = nullptr;
            const CPUNativeQuantisedPackedWeights **up_ptrs = nullptr;
            float **up_outs = nullptr;
            const Q8_1Block **dn_q8_ptrs = nullptr;
            const CPUNativeQuantisedPackedWeights **dn_ptrs = nullptr;
            float **dn_outs = nullptr;
            float *up_buf = nullptr;
            Q8_1Block *act_q8 = nullptr;
        };

        PreparedFusedMoEBatch prepareFusedMoEBatch(
            std::span<const ActiveExpertPair> batch,
            const Q8_1Block *latent_q8,
            const int *route_expert_ids,
            float *route_outputs,
            int M,
            int E,
            int K,
            int D,
            int F_exp,
            BumpScratch &scratch)
        {
            PreparedFusedMoEBatch plan{};
            if (batch.empty() || !latent_q8 || M <= 0 || E <= 0 || K <= 0 || D <= 0)
                return plan;

            const int nb = static_cast<int>(batch.size());
            const int total_routes = M * K;
            int f_common = F_exp;
            for (int b = 0; b < nb; ++b)
            {
                const auto &ep = batch[static_cast<std::size_t>(b)];
                if (ep.up.rows <= 0 || ep.down.rows <= 0)
                    continue;
                if (f_common <= 0)
                    f_common = ep.up.rows;
                if (!isValidCPUNativeQuantised(ep.up, D) ||
                    !isValidCPUNativeQuantised(ep.down, f_common) ||
                    ep.up.rows != f_common || ep.down.rows != D)
                {
                    return plan; // Caller falls back to generic runRoutedExpertBatch
                }
            }
            if (f_common <= 0)
                return plan;

            const std::size_t tmp_mark = scratch.mark();
            int *eid_to_batch = scratch.alloc<int>(static_cast<std::size_t>(E));
            std::fill(eid_to_batch, eid_to_batch + E, -1);
            for (int b = 0; b < nb; ++b)
            {
                const int eid = batch[static_cast<std::size_t>(b)].expert_id;
                if (eid >= 0 && eid < E &&
                    batch[static_cast<std::size_t>(b)].up.rows == f_common &&
                    batch[static_cast<std::size_t>(b)].down.rows == D)
                {
                    eid_to_batch[eid] = b;
                }
            }

            int *counts = scratch.alloc<int>(static_cast<std::size_t>(nb));
            std::memset(counts, 0, static_cast<std::size_t>(nb) * sizeof(int));
            int matched_routes = 0;
            for (int r = 0; r < total_routes; ++r)
            {
                const int eid = route_expert_ids[r];
                if (eid >= 0 && eid < E && eid_to_batch[eid] >= 0)
                {
                    ++counts[eid_to_batch[eid]];
                    ++matched_routes;
                }
            }
            if (matched_routes == 0)
            {
                scratch.rewind(tmp_mark);
                plan.valid = true;
                return plan;
            }

            int *offsets = scratch.alloc<int>(static_cast<std::size_t>(nb) + 1u);
            int *cursors = scratch.alloc<int>(static_cast<std::size_t>(nb));
            offsets[0] = 0;
            for (int b = 0; b < nb; ++b)
            {
                cursors[b] = offsets[b];
                offsets[b + 1] = offsets[b] + counts[b];
            }
            int *slot_list = scratch.alloc<int>(static_cast<std::size_t>(matched_routes));
            for (int r = 0; r < total_routes; ++r)
            {
                const int eid = route_expert_ids[r];
                if (eid >= 0 && eid < E)
                {
                    const int b = eid_to_batch[eid];
                    if (b >= 0)
                        slot_list[cursors[b]++] = r;
                }
            }

            // Copy expert-ordered descriptor metadata into persistent scratch allocations
            const int f_blocks = (f_common + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            const int d_blocks = (D + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            const int slice_cap = std::min(PreparedFusedMoEBatch::kSliceMax, matched_routes);

            plan.up_q8_ptrs = scratch.alloc<const Q8_1Block *>(static_cast<std::size_t>(matched_routes));
            plan.up_ptrs = scratch.alloc<const CPUNativeQuantisedPackedWeights *>(static_cast<std::size_t>(matched_routes));
            plan.up_outs = scratch.alloc<float *>(static_cast<std::size_t>(matched_routes));
            plan.dn_q8_ptrs = scratch.alloc<const Q8_1Block *>(static_cast<std::size_t>(matched_routes));
            plan.dn_ptrs = scratch.alloc<const CPUNativeQuantisedPackedWeights *>(static_cast<std::size_t>(matched_routes));
            plan.dn_outs = scratch.alloc<float *>(static_cast<std::size_t>(matched_routes));
            plan.up_buf = scratch.alloc<float>(static_cast<std::size_t>(slice_cap) * static_cast<std::size_t>(f_common));
            plan.act_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(slice_cap) * static_cast<std::size_t>(f_blocks));

            int out_idx = 0;
            for (int b = 0; b < nb; ++b)
            {
                const auto &ep = batch[static_cast<std::size_t>(b)];
                const auto *up_p = static_cast<const CPUNativeQuantisedPackedWeights *>(ep.up.floating_data);
                const auto *dn_p = static_cast<const CPUNativeQuantisedPackedWeights *>(ep.down.floating_data);
                for (int idx = offsets[b]; idx < offsets[b + 1]; ++idx)
                {
                    const int slot = slot_list[idx];
                    const int m = slot / K;
                    const int local = out_idx % PreparedFusedMoEBatch::kSliceMax;
                    plan.up_q8_ptrs[out_idx] = latent_q8 + static_cast<std::size_t>(m) * static_cast<std::size_t>(d_blocks);
                    plan.up_ptrs[out_idx] = up_p;
                    plan.up_outs[out_idx] = plan.up_buf + static_cast<std::size_t>(local) * static_cast<std::size_t>(f_common);
                    plan.dn_q8_ptrs[out_idx] = plan.act_q8 + static_cast<std::size_t>(local) * static_cast<std::size_t>(f_blocks);
                    plan.dn_ptrs[out_idx] = dn_p;
                    plan.dn_outs[out_idx] = route_outputs + static_cast<std::size_t>(slot) * static_cast<std::size_t>(D);
                    ++out_idx;
                }
            }
            plan.n_fused = out_idx;
            plan.f_common = f_common;
            plan.f_blocks = f_blocks;
            plan.d_blocks = d_blocks;
            plan.all_same_m0 = (M == 1);
            plan.valid = true;
            return plan;
        }

        void executePreparedFusedMoEBatchInTeam(
            const PreparedFusedMoEBatch &plan,
            const Q8_1Block *latent_q8,
            int D,
            float relu_clamp,
            std::span<float> shared_partials,
            std::atomic<bool> &team_failed)
        {
            if (!plan.valid || plan.n_fused <= 0)
                return;
            for (int base = 0; base < plan.n_fused; base += PreparedFusedMoEBatch::kSliceMax)
            {
                const int cnt = std::min(PreparedFusedMoEBatch::kSliceMax, plan.n_fused - base);
                bool ok_up = false;
                if (plan.all_same_m0)
                {
                    ok_up = CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                        latent_q8, 1, D, plan.up_ptrs + base, plan.up_outs + base, cnt, false, shared_partials);
                }
                else
                {
                    ok_up = CPUNativeQuantisedGemmKernel::projectPrequantizedMultiInputM1(
                        plan.up_q8_ptrs + base, D, plan.up_ptrs + base, plan.up_outs + base, cnt, shared_partials);
                }
                if (!ok_up)
                    team_failed.store(true, std::memory_order_relaxed);
                applyClampedReluSqrToQ8_1(plan.up_buf, plan.act_q8, cnt, plan.f_common, relu_clamp);
                if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMultiInputM1(
                        plan.dn_q8_ptrs + base, plan.f_common, plan.dn_ptrs + base, plan.dn_outs + base, cnt, shared_partials))
                {
                    team_failed.store(true, std::memory_order_relaxed);
                }
            }
        }
    } // namespace

    void executeFFNMoE(
        const FFNMoEMegakernelInvocation &inv,
        const CPUFFNMoEStorageContext *storage_ctx)
    {
        const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
        if (M <= 0)
            return;
        const int H = inv.d_model;

        BumpScratch scratch(inv.scratch, inv.scratch_bytes);
        float *cur = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(H));
        if (inv.is_mtp_plain_residual)
        {
            for (int m = 0; m < M; ++m)
            {
                float *res = inv.streams + static_cast<std::size_t>(m) * H;
                const float *ao = inv.attn_out + static_cast<std::size_t>(m) * H;
                addVectorInPlace(res, ao, H);
                rmsNormRow(res, inv.ffn_norm_w, cur + static_cast<std::size_t>(m) * H, H, inv.rms_eps);
            }
        }
        else
        {
            applyWideResWrite(inv.streams, inv.hc_attn_mix, inv.hc_attn_write, inv.attn_out, M, H);
            applyWideResReadNorm(inv.streams, inv.hc_ffn_read, inv.ffn_norm_w, cur, M, H, inv.rms_eps);
        }

        if (!inv.is_moe)
        {
            const int f = inv.dense_up.rows;
            float *hidden = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(f));
            if ((M == 1 || inv.verifier_serial_mode) &&
                isValidCPUNativeQuantised(inv.dense_up, H) &&
                isValidCPUNativeQuantised(inv.dense_down, f))
            {
                const int h_blocks = (H + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
                const int f_blocks = (f + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
                Q8_1Block *cur_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * h_blocks);
                Q8_1Block *act_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * f_blocks);
                const std::span<float> shared_partials = ensureSharedPartialSpan(scratch, M);
                const CPUNativeQuantisedPackedWeights *up_ptr =
                    static_cast<const CPUNativeQuantisedPackedWeights *>(inv.dense_up.floating_data);
                const CPUNativeQuantisedPackedWeights *dn_ptr =
                    static_cast<const CPUNativeQuantisedPackedWeights *>(inv.dense_down.floating_data);
                float *dn_out = inv.output_buf;
                std::atomic<bool> team_failed{false};

                auto run_dense_team = [&]() {
                    CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(cur, cur_q8, M, H);
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                            cur_q8, M, H, &up_ptr, &hidden, 1, inv.verifier_serial_mode, shared_partials))
                    {
                        team_failed.store(true, std::memory_order_relaxed);
                    }
                    applyClampedReluSqrToQ8_1(hidden, act_q8, M, f, inv.relu_clamp);
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                            act_q8, M, f, &dn_ptr, &dn_out, 1, inv.verifier_serial_mode, shared_partials))
                    {
                        team_failed.store(true, std::memory_order_relaxed);
                    }
                };
                OMP_WORKSHARE_REGION(run_dense_team);
                if (team_failed.load(std::memory_order_relaxed))
                    throw std::runtime_error("CPUNemoChonkMegakernels: fused dense FFN projection failed");
                return;
            }
            matmulRows(cur, inv.dense_up, hidden, M, inv.verifier_serial_mode, scratch);
            runActivatedDownProjection(hidden, inv.dense_down, inv.output_buf, M, f, inv.relu_clamp,
                                       inv.verifier_serial_mode, scratch);
            return;
        }

        // Latent Shortcut MoE:
        // Output layout per row: [shared_partial (H) | routed_partial (D_latent)] for ONE fused AllReduce!
        const int D = inv.d_latent;
        const int stride = H + D;
        const int E = inv.num_experts;
        const int K = inv.top_k;
        const float *sc_in = inv.shortcut_in ? inv.shortcut_in : cur;
        const std::size_t total_routes = static_cast<std::size_t>(M) * static_cast<std::size_t>(K);

        // 1. Obtain exact routing (reuse pre-mixer shortcut handoff if valid, else compute now)
        int *route_ids = scratch.alloc<int>(total_routes);
        float *route_wts = scratch.alloc<float>(total_routes);
        bool reused_handoff = false;
        if (storage_ctx && storage_ctx->handoff && storage_ctx->handoff->valid &&
            storage_ctx->handoff->layer_idx == storage_ctx->layer_idx &&
            storage_ctx->handoff->rows == M && storage_ctx->handoff->top_k == K)
        {
            std::memcpy(route_ids, storage_ctx->handoff->expert_ids.data(), total_routes * sizeof(int));
            std::memcpy(route_wts, storage_ctx->handoff->expert_weights.data(), total_routes * sizeof(float));
            storage_ctx->handoff->valid = false;
            reused_handoff = true;
        }
        else
        {
            computeRouterTopK(
                sc_in, inv.router_w, inv.router_bias,
                M, E, K, inv.expert_scale, inv.expert_norm, inv.router_bias_on_logits,
                inv.verifier_serial_mode, scratch, route_ids, route_wts);
            if (storage_ctx && storage_ctx->storage_cache)
            {
                storage_ctx->storage_cache->observeLayerRouting(
                    storage_ctx->layer_idx, route_ids, M, K, storage_ctx->access_phase);
            }
        }

        // 2. If SSD-backed, initiate split acquisition / wave-0 prefetch BEFORE Shared Expert + latent_down
        //    so NVMe DMA + repack overlaps ~29.3 MB of shared expert + latent_down compute!
        const bool ssd_backed = (storage_ctx && storage_ctx->storage_cache &&
                                 storage_ctx->storage_cache->managesLayer(storage_ctx->layer_idx));
        thread_local std::vector<int> unique_eids;
        collectUniqueExperts(route_ids, total_routes, E, unique_eids);

        std::size_t max_pin = unique_eids.size();
        bool single_wave_split = false;
        CpuRoutedExpertStorageCache::SplitExpertAcquisition split_acq;
        if (ssd_backed)
        {
            max_pin = std::max<std::size_t>(1u, storage_ctx->storage_cache->maxBatchPinSlots(storage_ctx->layer_idx));
            if (unique_eids.size() <= max_pin)
            {
                split_acq = storage_ctx->storage_cache->acquireLayerExpertsSplit(
                    storage_ctx->layer_idx, unique_eids, storage_ctx->access_phase);
                single_wave_split = true;
            }
            else if (!reused_handoff && storage_ctx->storage_cache->geometry().policy().exactPrefetchEnabled())
            {
                storage_ctx->storage_cache->prefetchExact(
                    storage_ctx->layer_idx, std::span<const int>(unique_eids.data(), max_pin));
            }
        }

        const int f_sh = inv.shared_up.rows;
        float *sh_h = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(f_sh));
        float *sh_out = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(H));
        float *latent = scratch.alloc<float>(static_cast<std::size_t>(M) * static_cast<std::size_t>(D));
        float *route_outputs = scratch.alloc<float>(total_routes * static_cast<std::size_t>(D));
        std::memset(route_outputs, 0, total_routes * static_cast<std::size_t>(D) * sizeof(float));

        const int d_blocks = (D + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
        Q8_1Block *latent_q8 = scratch.alloc<Q8_1Block>(
            static_cast<std::size_t>(M) * static_cast<std::size_t>(d_blocks));

        thread_local std::vector<ActiveExpertPair> batch_pairs;

        // Retained-team single-fork Wave-A (shared + latent_down + ready_hits/resident) and
        // Wave-B (missed_batch after pending_misses.wait() with ZERO spinning during NVMe I/O!).
        const bool can_fuse_moe =
            (M == 1 || inv.verifier_serial_mode) &&
            (!ssd_backed || single_wave_split) &&
            isValidCPUNativeQuantised(inv.shared_up, H) &&
            isValidCPUNativeQuantised(inv.shared_down, f_sh) &&
            isValidCPUNativeQuantised(inv.latent_down, H);

        if (can_fuse_moe)
        {
            const int h_blocks = (H + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            const int f_sh_blocks = (f_sh + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
            Q8_1Block *cur_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * h_blocks);
            Q8_1Block *sc_q8 = (sc_in == cur)
                ? cur_q8
                : scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * h_blocks);
            Q8_1Block *sh_act_q8 = scratch.alloc<Q8_1Block>(static_cast<std::size_t>(M) * f_sh_blocks);

            batch_pairs.clear();
            if (ssd_backed)
            {
                if (!split_acq.ready_hits.empty())
                {
                    for (const auto &tr : split_acq.ready_hits.experts())
                        batch_pairs.push_back(pairFromPinnedTriple(tr, D, inv.expert_intermediate));
                }
            }
            else
            {
                batch_pairs.reserve(unique_eids.size());
                for (const int eid : unique_eids)
                {
                    const auto &up_e = inv.routed_up_exps[eid];
                    const auto &dn_e = inv.routed_down_exps[eid];
                    if (up_e.rows <= 0 || dn_e.rows <= 0)
                        continue;
                    batch_pairs.push_back(ActiveExpertPair{.expert_id = eid, .up = up_e, .down = dn_e});
                }
            }

            const std::size_t wave_a_mark = scratch.mark();
            PreparedFusedMoEBatch wave_a_plan{};
            bool wave_a_fallback = false;
            if (!batch_pairs.empty())
            {
                wave_a_plan = prepareFusedMoEBatch(
                    batch_pairs, latent_q8, route_ids, route_outputs,
                    M, E, K, D, inv.expert_intermediate, scratch);
                wave_a_fallback = !wave_a_plan.valid;
            }
            const std::span<float> shared_partials = ensureSharedPartialSpan(scratch, M);

            const CPUNativeQuantisedPackedWeights *sh_up_ptr =
                static_cast<const CPUNativeQuantisedPackedWeights *>(inv.shared_up.floating_data);
            const CPUNativeQuantisedPackedWeights *sh_dn_ptr =
                static_cast<const CPUNativeQuantisedPackedWeights *>(inv.shared_down.floating_data);
            const CPUNativeQuantisedPackedWeights *lat_dn_ptr =
                static_cast<const CPUNativeQuantisedPackedWeights *>(inv.latent_down.floating_data);
            std::atomic<bool> team_failed{false};

            // Wave-A retained team: 1 fork covers shared_up + latent_down + shared_down + latent_q8 + ready_hits!
            auto run_wave_a_team = [&]() {
                CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(cur, cur_q8, M, H);
                if (sc_q8 != cur_q8)
                    CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(sc_in, sc_q8, M, H);

                if (M == 1)
                {
                    const Q8_1Block *in_ptrs[2] = {cur_q8, sc_q8};
                    const CPUNativeQuantisedPackedWeights *w_ptrs[2] = {sh_up_ptr, lat_dn_ptr};
                    float *o_ptrs[2] = {sh_h, latent};
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMultiInputM1(
                            in_ptrs, H, w_ptrs, o_ptrs, 2, shared_partials))
                    {
                        team_failed.store(true, std::memory_order_relaxed);
                    }
                }
                else
                {
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                            cur_q8, M, H, &sh_up_ptr, &sh_h, 1, inv.verifier_serial_mode, shared_partials))
                    {
                        team_failed.store(true, std::memory_order_relaxed);
                    }
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                            sc_q8, M, H, &lat_dn_ptr, &latent, 1, inv.verifier_serial_mode, shared_partials))
                    {
                        team_failed.store(true, std::memory_order_relaxed);
                    }
                }

                applyClampedReluSqrToQ8_1(sh_h, sh_act_q8, M, f_sh, inv.relu_clamp);
                if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                        sh_act_q8, M, f_sh, &sh_dn_ptr, &sh_out, 1, inv.verifier_serial_mode, shared_partials))
                {
                    team_failed.store(true, std::memory_order_relaxed);
                }

                CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(latent, latent_q8, M, D);

                if (wave_a_plan.valid && wave_a_plan.n_fused > 0)
                {
                    executePreparedFusedMoEBatchInTeam(
                        wave_a_plan, latent_q8, D, inv.relu_clamp, shared_partials, team_failed);
                }
            };
            OMP_WORKSHARE_REGION(run_wave_a_team);

            if (team_failed.load(std::memory_order_relaxed))
                throw std::runtime_error("CPUNemoChonkMegakernels: fused MoE Wave-A projection failed");

            if (wave_a_fallback)
            {
                runRoutedExpertBatch(batch_pairs, latent, latent_q8, route_ids, route_outputs,
                                     M, E, K, D, inv.expert_intermediate, inv.relu_clamp,
                                     inv.verifier_serial_mode, scratch);
            }
            if (ssd_backed && !split_acq.ready_hits.empty())
                split_acq.ready_hits.release();
            scratch.rewind(wave_a_mark);

            for (int m = 0; m < M; ++m)
            {
                std::memcpy(inv.output_buf + static_cast<std::size_t>(m) * stride,
                            sh_out + static_cast<std::size_t>(m) * H,
                            static_cast<std::size_t>(H) * sizeof(float));
            }

            // Wave-B: wait for pending NVMe misses with ZERO OpenMP threads spinning, then run 1 fused team!
            if (ssd_backed && !split_acq.pending_misses.empty())
            {
                auto missed_batch = split_acq.pending_misses.wait();
                batch_pairs.clear();
                for (const auto &tr : missed_batch.experts())
                    batch_pairs.push_back(pairFromPinnedTriple(tr, D, inv.expert_intermediate));

                const std::size_t wave_b_mark = scratch.mark();
                const auto wave_b_plan = prepareFusedMoEBatch(
                    batch_pairs, latent_q8, route_ids, route_outputs,
                    M, E, K, D, inv.expert_intermediate, scratch);
                if (wave_b_plan.valid)
                {
                    if (wave_b_plan.n_fused > 0)
                    {
                        const std::span<float> b_partials = ensureSharedPartialSpan(scratch, M);
                        std::atomic<bool> b_failed{false};
                        auto run_wave_b_team = [&]() {
                            executePreparedFusedMoEBatchInTeam(
                                wave_b_plan, latent_q8, D, inv.relu_clamp, b_partials, b_failed);
                        };
                        OMP_WORKSHARE_REGION(run_wave_b_team);
                        if (b_failed.load(std::memory_order_relaxed))
                            throw std::runtime_error("CPUNemoChonkMegakernels: fused MoE Wave-B projection failed");
                    }
                }
                else
                {
                    runRoutedExpertBatch(batch_pairs, latent, latent_q8, route_ids, route_outputs,
                                         M, E, K, D, inv.expert_intermediate, inv.relu_clamp,
                                         inv.verifier_serial_mode, scratch);
                }
                scratch.rewind(wave_b_mark);
            }
        }
        else
        {
            // 3. Shared expert (26.8 MB Q8_0) + latent_down (2.5 MB Q8_0) — overlaps SSD DMA!
            matmulRows(cur, inv.shared_up, sh_h, M, inv.verifier_serial_mode, scratch);
            runActivatedDownProjection(sh_h, inv.shared_down, sh_out, M, f_sh, inv.relu_clamp,
                                       inv.verifier_serial_mode, scratch);
            matmulRows(sc_in, inv.latent_down, latent, M, inv.verifier_serial_mode, scratch);

            for (int m = 0; m < M; ++m)
            {
                std::memcpy(inv.output_buf + static_cast<std::size_t>(m) * stride,
                            sh_out + static_cast<std::size_t>(m) * H,
                            static_cast<std::size_t>(H) * sizeof(float));
            }

            // 4. Routed experts (with exact per-route output buffer so hit-first ordering is 0-ULP invariant!)
            CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(latent, latent_q8, M, D);

            if (ssd_backed)
            {
                if (single_wave_split)
                {
                    // Compute resident hits first while NVMe DMA completes pending misses!
                    if (!split_acq.ready_hits.empty())
                    {
                        batch_pairs.clear();
                        for (const auto &tr : split_acq.ready_hits.experts())
                            batch_pairs.push_back(pairFromPinnedTriple(tr, D, inv.expert_intermediate));
                        runRoutedExpertBatch(batch_pairs, latent, latent_q8, route_ids, route_outputs,
                                             M, E, K, D, inv.expert_intermediate, inv.relu_clamp,
                                             inv.verifier_serial_mode, scratch);
                        split_acq.ready_hits.release();
                    }
                    if (!split_acq.pending_misses.empty())
                    {
                        auto missed_batch = split_acq.pending_misses.wait();
                        batch_pairs.clear();
                        for (const auto &tr : missed_batch.experts())
                            batch_pairs.push_back(pairFromPinnedTriple(tr, D, inv.expert_intermediate));
                        runRoutedExpertBatch(batch_pairs, latent, latent_q8, route_ids, route_outputs,
                                             M, E, K, D, inv.expert_intermediate, inv.relu_clamp,
                                             inv.verifier_serial_mode, scratch);
                    }
                }
                else
                {
                    // Multi-wave prefill with wave-ahead exact prefetching
                    const bool exact_pf = storage_ctx->storage_cache->geometry().policy().exactPrefetchEnabled();
                    for (std::size_t wave_begin = 0; wave_begin < unique_eids.size(); wave_begin += max_pin)
                    {
                        if (wave_begin > 0)
                            storage_ctx->storage_cache->recordWaveSplit();
                        const std::size_t wave_end = std::min(unique_eids.size(), wave_begin + max_pin);
                        auto wave_pin = storage_ctx->storage_cache->acquireLayerExperts(
                            storage_ctx->layer_idx,
                            std::span<const int>(unique_eids.data() + wave_begin, wave_end - wave_begin),
                            storage_ctx->access_phase);
                        if (exact_pf && wave_end < unique_eids.size())
                        {
                            const std::size_t next_end = std::min(unique_eids.size(), wave_end + max_pin);
                            storage_ctx->storage_cache->prefetchExact(
                                storage_ctx->layer_idx,
                                std::span<const int>(unique_eids.data() + wave_end, next_end - wave_end));
                        }
                        batch_pairs.clear();
                        for (const auto &tr : wave_pin.experts())
                            batch_pairs.push_back(pairFromPinnedTriple(tr, D, inv.expert_intermediate));
                        runRoutedExpertBatch(batch_pairs, latent, latent_q8, route_ids, route_outputs,
                                             M, E, K, D, inv.expert_intermediate, inv.relu_clamp,
                                             inv.verifier_serial_mode, scratch);
                    }
                }
            }
            else
            {
                // Resident experts (MTP blk.40 or non-SSD execution)
                batch_pairs.clear();
                batch_pairs.reserve(unique_eids.size());
                for (const int eid : unique_eids)
                {
                    const auto &up_e = inv.routed_up_exps[eid];
                    const auto &dn_e = inv.routed_down_exps[eid];
                    if (up_e.rows <= 0 || dn_e.rows <= 0)
                        continue;
                    batch_pairs.push_back(ActiveExpertPair{.expert_id = eid, .up = up_e, .down = dn_e});
                }
                runRoutedExpertBatch(batch_pairs, latent, latent_q8, route_ids, route_outputs,
                                     M, E, K, D, inv.expert_intermediate, inv.relu_clamp,
                                     inv.verifier_serial_mode, scratch);
            }
        }

        // 5. Weighted reduction in exact k = 0..K-1 order (0-ULP deterministic independent of hit/miss split!)
        for (int m = 0; m < M; ++m)
        {
            float *routed_dst = inv.output_buf + static_cast<std::size_t>(m) * stride + H;
            std::memset(routed_dst, 0, static_cast<std::size_t>(D) * sizeof(float));
            for (int k = 0; k < K; ++k)
            {
                const float wk = route_wts[static_cast<std::size_t>(m) * K + k];
                const float *src = route_outputs + (static_cast<std::size_t>(m) * K + k) * D;
                int d = 0;
#if defined(__AVX512F__)
                const __m512 vw = _mm512_set1_ps(wk);
                for (; d + 16 <= D; d += 16)
                    _mm512_storeu_ps(routed_dst + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + d), _mm512_loadu_ps(routed_dst + d)));
#elif defined(__AVX2__) && defined(__FMA__)
                const __m256 vw = _mm256_set1_ps(wk);
                for (; d + 8 <= D; d += 8)
                    _mm256_storeu_ps(routed_dst + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + d), _mm256_loadu_ps(routed_dst + d)));
#endif
                for (; d < D; ++d)
                    routed_dst[d] = std::fma(wk, src[d], routed_dst[d]);
            }
        }

        // 6. Tier-3 / H-OPT cross-layer speculative lookahead to next MoE layer
        if (ssd_backed && storage_ctx->next_moe_layer_idx >= 0)
        {
            storage_ctx->storage_cache->prefetchSpeculativeFromHidden(
                storage_ctx->next_moe_layer_idx, cur, M, H);
        }
    }

    // =========================================================================
    // 4. Head / MTP Readout & Input Mix Megakernel
    // =========================================================================
    void executeHeadMTP(const HeadMTPMegakernelInvocation &inv)
    {
        const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
        if (M <= 0)
            return;
        const int H = inv.d_model;
        BumpScratch scratch(inv.scratch, inv.scratch_bytes);

        if (inv.mode == HeadMTPMegakernelInvocation::Mode::TrunkFinalReadout)
        {
            applyPrevEpilogue(inv.prev_epilogue, inv.streams, M, H, inv.d_latent, /*verifier_serial_mode=*/false, scratch);
            if (inv.pre_norm_hidden_out)
            {
                const float w0 = inv.hc_head_read[0], w1 = inv.hc_head_read[1], w2 = inv.hc_head_read[2];
                for (int m = 0; m < M; ++m)
                {
                    const float *sm = inv.streams + static_cast<std::size_t>(m) * 3u * H;
                    float *pm = inv.pre_norm_hidden_out + static_cast<std::size_t>(m) * H;
                    for (int c = 0; c < H; ++c)
                        pm[c] = std::fma(w2, sm[2 * H + c], std::fma(w1, sm[1 * H + c], w0 * sm[0 * H + c]));
                    rmsNormRow(pm, inv.norm_w, inv.output + static_cast<std::size_t>(m) * H, H, inv.rms_eps);
                    std::memcpy(pm, inv.output + static_cast<std::size_t>(m) * H, static_cast<std::size_t>(H) * sizeof(float));
                }
            }
            else
            {
                applyWideResReadNorm(inv.streams, inv.hc_head_read, inv.norm_w, inv.output, M, H, inv.rms_eps);
            }
            return;
        }
        if (inv.mode == HeadMTPMegakernelInvocation::Mode::MTPInputMix)
        {
            float *eh = scratch.alloc<float>(static_cast<std::size_t>(M) * 2u * static_cast<std::size_t>(H));
            for (int m = 0; m < M; ++m)
            {
                rmsNormRow(inv.embd_in + static_cast<std::size_t>(m) * H, inv.norm_w,
                           eh + static_cast<std::size_t>(m) * 2u * H, H, inv.rms_eps);
                rmsNormRow(inv.hidden_in + static_cast<std::size_t>(m) * H, inv.hnorm_w,
                           eh + static_cast<std::size_t>(m) * 2u * H + H, H, inv.rms_eps);
            }
            if (M == 1 && isValidCPUNativeQuantised(inv.eh_proj, 2 * H))
            {
                const int k2 = 2 * H;
                const int k2_blocks = (k2 + Q8_1Block::BLOCK_SIZE - 1) / Q8_1Block::BLOCK_SIZE;
                Q8_1Block *eh_q8 = scratch.alloc<Q8_1Block>(k2_blocks);
                const std::span<float> shared_partials = ensureSharedPartialSpan(scratch, 1);
                const CPUNativeQuantisedPackedWeights *eh_ptr =
                    static_cast<const CPUNativeQuantisedPackedWeights *>(inv.eh_proj.floating_data);
                float *out_ptr = inv.output;
                std::atomic<bool> team_failed{false};
                auto run_mtp_mix_team = [&]() {
                    CPUNativeQuantisedGemmKernel::quantizeRowsQ8_1(eh, eh_q8, 1, k2);
                    if (!CPUNativeQuantisedGemmKernel::projectPrequantizedMulti(
                            eh_q8, 1, k2, &eh_ptr, &out_ptr, 1, false, shared_partials))
                    {
                        team_failed.store(true, std::memory_order_relaxed);
                    }
                };
                OMP_WORKSHARE_REGION(run_mtp_mix_team);
                if (team_failed.load(std::memory_order_relaxed))
                    throw std::runtime_error("CPUNemoChonkMegakernels: fused MTPInputMix projection failed");
                return;
            }
            matmulRows(eh, inv.eh_proj, inv.output, M, /*verifier_serial_mode=*/false, scratch);
            return;
        }
        if (inv.mode == HeadMTPMegakernelInvocation::Mode::MTPFinalReadout)
        {
            applyPrevEpilogue(inv.prev_epilogue, inv.streams, M, H, inv.d_latent, /*verifier_serial_mode=*/false, scratch);
            for (int m = 0; m < M; ++m)
                rmsNormRow(inv.streams + static_cast<std::size_t>(m) * H, inv.norm_w,
                           inv.output + static_cast<std::size_t>(m) * H, H, inv.rms_eps);
        }
    }

} // namespace llaminar2::cpu::nemochonk
