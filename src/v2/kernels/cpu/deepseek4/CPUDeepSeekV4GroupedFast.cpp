/**
 * @file CPUDeepSeekV4GroupedFast.cpp
 * @brief Fast 0-ULP M-invariant CPU grouped projection (`Q8_0` AMX-INT8 / AVX-512 VNNI / AVX2 / Scalar + FP32).
 *
 * Arithmetic contract (identical to the last bit across M=1, M=2..8 verifier, M>=64 prefill,
 * Scalar, AVX2, AVX-512 VNNI, and AMX-INT8):
 *   1. Each 32-element activation block is quantized to signed `int8_t` in `[-127, +127]`
 *      with an exact FP32 scale `a_scale = max_abs / 127.0f` (zero if `max_abs < 1e-10f`).
 *   2. For every block `b = 0 .. K/32 - 1`:
 *      - `dot_b = sum_{i=0..31} int32_t(w_qs[b][i]) * int32_t(a_qs[b][i])` (exact integer).
 *      - `scale_b = fp16_to_fp32(w_d[b]) * a_scale[b]` (single FP32 multiply, uncontracted).
 *      - `acc = fma(scale_b, float(dot_b), acc)` in ascending block order `b = 0 .. B-1`.
 *
 * Because `|a_qs[i]| <= 127` and `|w_qs[i]| <= 128`, every pair product in AVX2
 * `vpmaddubsw(abs(w), sign(a, w))` satisfies `|p0 + p1| <= 2 * 128 * 127 = 32512 <= 32767`
 * (mathematically zero 16-bit saturation and zero `-128` negation wrap). Every backend
 * therefore computes the exact same `int32_t dot_b` and identical FP32 FMA chain.
 */
#include "CPUDeepSeekV4GroupedFast.h"

#include "kernels/cpu/gemm/CPUNativeQuantisedCodebookPanelsAMX.h"
#include "kernels/cpu/gemm/FloatingPointGemmKernel.h"
#include "tensors/FP16Utils.h"
#include "utils/CPUFeatures.h"
#include "utils/OpenMPUtils.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__) || defined(__AVX512F__) || LLAMINAR_COMPILED_WITH_AMX
#include <immintrin.h>
#endif

namespace llaminar2::deepseek4::cpu_grouped_fast
{
namespace
{
#if defined(__GNUC__) && !defined(__clang__)
#define LLAMINAR_DSV4_GROUPED_EXACT __attribute__((optimize("fp-contract=off", "no-associative-math")))
#else
#define LLAMINAR_DSV4_GROUPED_EXACT
#endif

constexpr int kQ8BlockValues = 32;
constexpr int kQ8BlockBytes = 34;
constexpr float kMinQuantScale = 1e-10f;

/** @brief Padded K-block row stride avoiding 4 KiB L1d set aliasing on AMX tile loads. */
[[nodiscard]] constexpr int paddedBlockStride(int k_blocks) noexcept
{
    // Add 2 blocks (64 bytes) whenever k_blocks*32 is a multiple of 512 bytes so adjacent
    // rows never land in the same 4 KiB L1d set (especially critical for K=4096 -> 4096 B).
    return ((k_blocks & 15) == 0) ? (k_blocks + 2) : ((k_blocks + 1) & ~1);
}

/** @brief Quantize one 32-element FP32 block to exact [-127, 127] int8, `128*sum(q8)`, and FP32 scale. */
LLAMINAR_DSV4_GROUPED_EXACT
inline void quantizeBlock32(
    const float *src,
    std::int8_t *dst_q8,
    std::int32_t &dst_bias128,
    float &dst_scale,
    ISALevel isa) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (isa >= ISALevel::AVX512)
    {
        const __m512 v0 = _mm512_loadu_ps(src);
        const __m512 v1 = _mm512_loadu_ps(src + 16);
        const __m512 max_v = _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1));
        const float max_abs = _mm512_reduce_max_ps(max_v);
        if (!(max_abs >= kMinQuantScale))
        {
            dst_scale = 0.0f;
            dst_bias128 = 0;
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_q8), _mm256_setzero_si256());
            return;
        }
        const float d = max_abs / 127.0f;
        const float id = 127.0f / max_abs;
        dst_scale = d;
        const __m512 vinv = _mm512_set1_ps(id);
        const __m512i lo_clamp = _mm512_set1_epi32(-127);
        const __m512i hi_clamp = _mm512_set1_epi32(127);
        const __m512i i0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv)), lo_clamp), hi_clamp);
        const __m512i i1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, vinv)), lo_clamp), hi_clamp);
        const __m128i b0 = _mm512_cvtsepi32_epi8(i0);
        const __m128i b1 = _mm512_cvtsepi32_epi8(i1);
        const __m256i all = _mm256_set_m128i(b1, b0);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_q8), all);
        const __m256i u = _mm256_xor_si256(all, _mm256_set1_epi8(static_cast<char>(0x80u)));
        const __m256i sad = _mm256_sad_epu8(u, _mm256_setzero_si256());
        const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(sad), _mm256_extracti128_si256(sad, 1));
        const std::int32_t sum_u = _mm_cvtsi128_si32(_mm_add_epi32(s128, _mm_srli_si128(s128, 8)));
        dst_bias128 = (sum_u - 4096) << 7;
        return;
    }
#endif
#if defined(__AVX2__)
    if (isa >= ISALevel::AVX2)
    {
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        const __m256 v0 = _mm256_loadu_ps(src);
        const __m256 v1 = _mm256_loadu_ps(src + 8);
        const __m256 v2 = _mm256_loadu_ps(src + 16);
        const __m256 v3 = _mm256_loadu_ps(src + 24);
        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        __m256 m = _mm256_max_ps(m01, m23);
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        const float max_abs = _mm_cvtss_f32(m128);
        if (!(max_abs >= kMinQuantScale))
        {
            dst_scale = 0.0f;
            dst_bias128 = 0;
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_q8), _mm256_setzero_si256());
            return;
        }
        const float d = max_abs / 127.0f;
        const float id = 127.0f / max_abs;
        dst_scale = d;
        const __m256 vinv = _mm256_set1_ps(id);
        const __m256i lo_clamp = _mm256_set1_epi32(-127);
        const __m256i hi_clamp = _mm256_set1_epi32(127);
        auto cvt = [&](__m256 v) noexcept {
            return _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v, vinv)), lo_clamp), hi_clamp);
        };
        const __m256i i0 = cvt(v0);
        const __m256i i1 = cvt(v1);
        const __m256i i2 = cvt(v2);
        const __m256i i3 = cvt(v3);
        const __m256i p01 = _mm256_packs_epi32(i0, i1);
        const __m256i p23 = _mm256_packs_epi32(i2, i3);
        // packs_epi32 operates per 128-bit lane: [0..3, 8..11 | 4..7, 12..15]
        const __m256i p01_fix = _mm256_permute4x64_epi64(p01, 0xD8);
        const __m256i p23_fix = _mm256_permute4x64_epi64(p23, 0xD8);
        const __m256i b_lane = _mm256_packs_epi16(p01_fix, p23_fix);
        const __m256i all = _mm256_permute4x64_epi64(b_lane, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_q8), all);
        const __m256i u = _mm256_xor_si256(all, _mm256_set1_epi8(static_cast<char>(0x80u)));
        const __m256i sad = _mm256_sad_epu8(u, _mm256_setzero_si256());
        const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(sad), _mm256_extracti128_si256(sad, 1));
        const std::int32_t sum_u = _mm_cvtsi128_si32(_mm_add_epi32(s128, _mm_srli_si128(s128, 8)));
        dst_bias128 = (sum_u - 4096) << 7;
        return;
    }
#endif
    (void)isa;
    float max_abs = 0.0f;
    for (int i = 0; i < 32; ++i)
        max_abs = std::max(max_abs, std::fabs(src[i]));
    if (!(max_abs >= kMinQuantScale))
    {
        dst_scale = 0.0f;
        dst_bias128 = 0;
        std::memset(dst_q8, 0, 32);
        return;
    }
    const float d = max_abs / 127.0f;
    const float id = 127.0f / max_abs;
    dst_scale = d;
    std::int32_t sum_q = 0;
    for (int i = 0; i < 32; ++i)
    {
        const int q = std::clamp(static_cast<int>(std::nearbyint(src[i] * id)), -127, 127);
        dst_q8[i] = static_cast<std::int8_t>(q);
        sum_q += q;
    }
    dst_bias128 = sum_q << 7;
}

/** @brief Exact scalar reference dot product of one Q8_1 activation row against one raw Q8_0 weight row. */
LLAMINAR_DSV4_GROUPED_EXACT
inline float dotQ8Scalar(
    const std::int8_t *a_q8,
    const float *a_scale,
    const std::uint8_t *w_row,
    int k_blocks) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    float acc = 0.0f;
    for (int b = 0; b < k_blocks; ++b)
    {
        const std::uint8_t *wb = w_row + static_cast<std::size_t>(b) * kQ8BlockBytes;
        std::uint16_t d_half = 0;
        std::memcpy(&d_half, wb, sizeof(d_half));
        const float sc = fp16_to_fp32(d_half) * a_scale[b];
        const std::int8_t *aq = a_q8 + static_cast<std::size_t>(b) * 32u;
        const std::int8_t *wq = reinterpret_cast<const std::int8_t *>(wb + 2);
        std::int32_t dot = 0;
        for (int i = 0; i < 32; ++i)
            dot += static_cast<std::int32_t>(wq[i]) * static_cast<std::int32_t>(aq[i]);
        acc = std::fma(sc, static_cast<float>(dot), acc);
    }
    return acc;
}

/** @brief Load 4 FP16 scales from 4 weight rows at `off` into a 64-bit word (2-deep shift-or tree). */
[[gnu::always_inline]] inline std::uint64_t load4HalfScalesU64(
    const std::uint8_t *w0, const std::uint8_t *w1, const std::uint8_t *w2, const std::uint8_t *w3,
    std::size_t off) noexcept
{
    std::uint16_t s0, s1, s2, s3;
    std::memcpy(&s0, w0 + off, 2);
    std::memcpy(&s1, w1 + off, 2);
    std::memcpy(&s2, w2 + off, 2);
    std::memcpy(&s3, w3 + off, 2);
    const std::uint64_t lo = static_cast<std::uint64_t>(s0) | (static_cast<std::uint64_t>(s1) << 16);
    const std::uint64_t hi = static_cast<std::uint64_t>(s2) | (static_cast<std::uint64_t>(s3) << 16);
    return lo | (hi << 32);
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
/** @brief Reduce 4 rows of 8x int32 (low/high 256-bit halves) via fast Port-0/1 unpack+add (zero vphaddd). */
[[gnu::always_inline]] inline void hsum4RowsPairAVX512(
    __m512i d0, __m512i d1, __m512i d2, __m512i d3,
    __m128i &out_b0, __m128i &out_b1) noexcept
{
    // Transpose 4x4 within each 128-bit lane across all 512 bits simultaneously, then add across lanes!
    const __m512i t0 = _mm512_unpacklo_epi32(d0, d1);
    const __m512i t1 = _mm512_unpackhi_epi32(d0, d1);
    const __m512i t2 = _mm512_unpacklo_epi32(d2, d3);
    const __m512i t3 = _mm512_unpackhi_epi32(d2, d3);
    const __m512i s01 = _mm512_add_epi32(t0, t1);
    const __m512i s23 = _mm512_add_epi32(t2, t3);
    const __m512i u0 = _mm512_unpacklo_epi64(s01, s23);
    const __m512i u1 = _mm512_unpackhi_epi64(s01, s23);
    const __m512i sum4 = _mm512_add_epi32(u0, u1);
    // sum4 holds four 128-bit lanes: [b0_lo | b0_hi | b1_lo | b1_hi], each 4 int32s for rows 0..3.
    const __m256i lo256 = _mm512_castsi512_si256(sum4);
    const __m256i hi256 = _mm512_extracti64x4_epi64(sum4, 1);
    out_b0 = _mm_add_epi32(_mm256_castsi256_si128(lo256), _mm256_extracti128_si256(lo256, 1));
    out_b1 = _mm_add_epi32(_mm256_castsi256_si128(hi256), _mm256_extracti128_si256(hi256, 1));
}

#if defined(__AVX512VL__)
/** @brief Reduce 4 rows of 8x int32 (256-bit YMM) to 4x int32 via fast unpack+add (zero vinserti64x4). */
[[gnu::always_inline]] inline __m128i hsum4RowsYmmAVX512(
    __m256i d0, __m256i d1, __m256i d2, __m256i d3) noexcept
{
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(d0, d1), _mm256_unpackhi_epi32(d0, d1));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(d2, d3), _mm256_unpackhi_epi32(d2, d3));
    const __m256i sum = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
    return _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
}
#endif

/**
 * @brief M=1 AVX-512 VNNI 4-output GEMV streaming raw Q8_0 rows 2 blocks (68 B) per step.
 *
 * On AVX-512VL targets, operates directly on 256-bit Q8_0 blocks via `_mm256_dpbusd_epi32`
 * (eliminating Port-5 `vinserti64x4` merges), register-packed FP16 scale loads, and 16-block
 * cross-quad prefetching across 4 KiB page boundaries (0-ULP identical to `dotQ8Scalar`).
 */
LLAMINAR_DSV4_GROUPED_EXACT
inline void gemv1x4Q8AVX512VNNI(
    const std::int8_t *__restrict__ a_q8,
    const std::int32_t *__restrict__ a_bias128,
    const float *__restrict__ a_scale,
    const std::uint8_t *const w_row[4],
    const std::uint8_t *const *next_w_row,
    int k_blocks,
    float out4[4],
    const std::uint8_t *weight_end = nullptr) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    const std::uint8_t *__restrict__ wr0 = w_row[0];
    const std::uint8_t *__restrict__ wr1 = w_row[1];
    const std::uint8_t *__restrict__ wr2 = w_row[2];
    const std::uint8_t *__restrict__ wr3 = w_row[3];
    __m128 acc = _mm_setzero_ps();
    // Staggered dual-distance prefetch: for long rows (k_blocks >= 32), prefetch +48 blocks (T1)
    // and +12 blocks (T0) along each of the 4 rows with cross-quad fallback. For short rows
    // (e.g. DeepSeek-V4 wo_a k_blocks=16 where 4 rows = 2,176 B contiguous), stream T1 (+16 KiB)
    // and T0 (+4 KiB) continuously across the contiguous weight buffer up to weight_end so T1
    // prefetches cover 100% of upcoming quads across 4 KiB page boundaries.
    constexpr int kPfT1Blocks = 48;
    constexpr int kPfT0Blocks = 12;
    const bool short_contig_pf = (k_blocks < 32 && weight_end != nullptr);
    int b = 0;
#if defined(__AVX512VL__)
    const __m256i zero256 = _mm256_setzero_si256();
    const __m256i sign256 = _mm256_set1_epi8(static_cast<char>(0x80u));
    for (; b + 1 < k_blocks; b += 2)
    {
        const std::size_t off0 = static_cast<std::size_t>(b) * kQ8BlockBytes;
        const std::size_t off1 = off0 + kQ8BlockBytes;
        if (short_contig_pf)
        {
            const std::size_t step_bytes = static_cast<std::size_t>(b) * (2u * kQ8BlockBytes * 2u);
            const std::uint8_t *const p1 = wr0 + 16384u + step_bytes;
            if (p1 + 256u <= weight_end)
            {
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 0u), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 64u), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 128u), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 192u), _MM_HINT_T1);
            }
            const std::uint8_t *const p0 = wr0 + 4096u + step_bytes;
            if (p0 + 256u <= weight_end)
            {
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 0u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 128u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 192u), _MM_HINT_T0);
            }
        }
        else
        {
            if (b + kPfT1Blocks < k_blocks)
            {
                const std::size_t pf = off0 + static_cast<std::size_t>(kPfT1Blocks) * kQ8BlockBytes;
                _mm_prefetch(reinterpret_cast<const char *>(wr0 + pf), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(wr1 + pf), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(wr2 + pf), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(wr3 + pf), _MM_HINT_T1);
            }
            else if (next_w_row != nullptr)
            {
                const int nb = b + kPfT1Blocks - k_blocks;
                if (nb < k_blocks)
                {
                    const std::size_t pf = static_cast<std::size_t>(nb) * kQ8BlockBytes;
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[0] + pf), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[1] + pf), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[2] + pf), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[3] + pf), _MM_HINT_T1);
                }
            }
            if (b + 1 + kPfT0Blocks < k_blocks)
            {
                const std::size_t pf0 = off1 + static_cast<std::size_t>(kPfT0Blocks) * kQ8BlockBytes;
                _mm_prefetch(reinterpret_cast<const char *>(wr0 + pf0), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(wr1 + pf0), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(wr2 + pf0), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(wr3 + pf0), _MM_HINT_T0);
            }
            else if (next_w_row != nullptr)
            {
                const int nb = b + 1 + kPfT0Blocks - k_blocks;
                if (nb < k_blocks)
                {
                    const std::size_t pf0 = static_cast<std::size_t>(nb) * kQ8BlockBytes;
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[0] + pf0), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[1] + pf0), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[2] + pf0), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[3] + pf0), _MM_HINT_T0);
                }
            }
        }

        const __m256i aq0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a_q8 + static_cast<std::size_t>(b) * 32u));
        const __m256i aq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a_q8 + static_cast<std::size_t>(b + 1) * 32u));
        auto dotRow = [&](const std::uint8_t *row, std::size_t off, __m256i aq) __attribute__((always_inline)) -> __m256i {
            const __m256i wu = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + off + 2)), sign256);
            return _mm256_dpbusd_epi32(zero256, wu, aq);
        };
        const __m256i d00 = dotRow(wr0, off0, aq0);
        const __m256i d10 = dotRow(wr1, off0, aq0);
        const __m256i d20 = dotRow(wr2, off0, aq0);
        const __m256i d30 = dotRow(wr3, off0, aq0);
        const __m256i d01 = dotRow(wr0, off1, aq1);
        const __m256i d11 = dotRow(wr1, off1, aq1);
        const __m256i d21 = dotRow(wr2, off1, aq1);
        const __m256i d31 = dotRow(wr3, off1, aq1);

        const __m128i dot_b0 = _mm_sub_epi32(hsum4RowsYmmAVX512(d00, d10, d20, d30), _mm_set1_epi32(a_bias128[b]));
        const __m128i dot_b1 = _mm_sub_epi32(hsum4RowsYmmAVX512(d01, d11, d21, d31), _mm_set1_epi32(a_bias128[b + 1]));

        const __m128i h8 = _mm_set_epi64x(
            static_cast<long long>(load4HalfScalesU64(wr0, wr1, wr2, wr3, off1)),
            static_cast<long long>(load4HalfScalesU64(wr0, wr1, wr2, wr3, off0)));
        const __m256 wsc = _mm256_cvtph_ps(h8);
        const __m128 sc0 = _mm_mul_ps(_mm256_castps256_ps128(wsc), _mm_set1_ps(a_scale[b]));
        const __m128 sc1 = _mm_mul_ps(_mm256_extractf128_ps(wsc, 1), _mm_set1_ps(a_scale[b + 1]));
        acc = _mm_fmadd_ps(sc0, _mm_cvtepi32_ps(dot_b0), acc);
        acc = _mm_fmadd_ps(sc1, _mm_cvtepi32_ps(dot_b1), acc);
    }
#else
    const __m512i zero = _mm512_setzero_si512();
    const __m512i sign_bit = _mm512_set1_epi8(static_cast<char>(0x80u));
    for (; b + 1 < k_blocks; b += 2)
    {
        const std::size_t off0 = static_cast<std::size_t>(b) * kQ8BlockBytes;
        const std::size_t off1 = off0 + kQ8BlockBytes;
        if (b + kPfT1Blocks < k_blocks)
        {
            const std::size_t pf = off0 + static_cast<std::size_t>(kPfT1Blocks) * kQ8BlockBytes;
            _mm_prefetch(reinterpret_cast<const char *>(wr0 + pf), _MM_HINT_T1);
            _mm_prefetch(reinterpret_cast<const char *>(wr1 + pf), _MM_HINT_T1);
            _mm_prefetch(reinterpret_cast<const char *>(wr2 + pf), _MM_HINT_T1);
            _mm_prefetch(reinterpret_cast<const char *>(wr3 + pf), _MM_HINT_T1);
        }
        else if (next_w_row != nullptr)
        {
            const int nb = b + kPfT1Blocks - k_blocks;
            if (nb < k_blocks)
            {
                const std::size_t pf = static_cast<std::size_t>(nb) * kQ8BlockBytes;
                _mm_prefetch(reinterpret_cast<const char *>(next_w_row[0] + pf), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(next_w_row[1] + pf), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(next_w_row[2] + pf), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(next_w_row[3] + pf), _MM_HINT_T1);
            }
        }
        if (b + 1 + kPfT0Blocks < k_blocks)
        {
            const std::size_t pf0 = off1 + static_cast<std::size_t>(kPfT0Blocks) * kQ8BlockBytes;
            _mm_prefetch(reinterpret_cast<const char *>(wr0 + pf0), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(wr1 + pf0), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(wr2 + pf0), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(wr3 + pf0), _MM_HINT_T0);
        }
        else if (next_w_row != nullptr)
        {
            const int nb = b + 1 + kPfT0Blocks - k_blocks;
            if (nb < k_blocks)
            {
                const std::size_t pf0 = static_cast<std::size_t>(nb) * kQ8BlockBytes;
                _mm_prefetch(reinterpret_cast<const char *>(next_w_row[0] + pf0), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(next_w_row[1] + pf0), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(next_w_row[2] + pf0), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(next_w_row[3] + pf0), _MM_HINT_T0);
            }
        }

        const __m512i aq = _mm512_loadu_si512(a_q8 + static_cast<std::size_t>(b) * 32u);
        auto loadPairU8 = [&](const std::uint8_t *row) __attribute__((always_inline)) -> __m512i {
            const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + off0 + 2));
            const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + off1 + 2));
            return _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1), sign_bit);
        };
        const __m512i d0 = _mm512_dpbusd_epi32(zero, loadPairU8(wr0), aq);
        const __m512i d1 = _mm512_dpbusd_epi32(zero, loadPairU8(wr1), aq);
        const __m512i d2 = _mm512_dpbusd_epi32(zero, loadPairU8(wr2), aq);
        const __m512i d3 = _mm512_dpbusd_epi32(zero, loadPairU8(wr3), aq);

        __m128i sum_b0, sum_b1;
        hsum4RowsPairAVX512(d0, d1, d2, d3, sum_b0, sum_b1);
        const __m128i dot_b0 = _mm_sub_epi32(sum_b0, _mm_set1_epi32(a_bias128[b]));
        const __m128i dot_b1 = _mm_sub_epi32(sum_b1, _mm_set1_epi32(a_bias128[b + 1]));

        const __m128i h8 = _mm_set_epi64x(
            static_cast<long long>(load4HalfScalesU64(wr0, wr1, wr2, wr3, off1)),
            static_cast<long long>(load4HalfScalesU64(wr0, wr1, wr2, wr3, off0)));
        const __m256 wsc = _mm256_cvtph_ps(h8);
        const __m128 wsc0 = _mm256_castps256_ps128(wsc);
        const __m128 wsc1 = _mm256_extractf128_ps(wsc, 1);
        const __m128 sc0 = _mm_mul_ps(wsc0, _mm_set1_ps(a_scale[b]));
        const __m128 sc1 = _mm_mul_ps(wsc1, _mm_set1_ps(a_scale[b + 1]));
        acc = _mm_fmadd_ps(sc0, _mm_cvtepi32_ps(dot_b0), acc);
        acc = _mm_fmadd_ps(sc1, _mm_cvtepi32_ps(dot_b1), acc);
    }
#endif
    _mm_storeu_ps(out4, acc);
    for (; b < k_blocks; ++b)
    {
        const std::size_t off = static_cast<std::size_t>(b) * kQ8BlockBytes;
        const __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a_q8 + static_cast<std::size_t>(b) * 32u));
        const __m256i z256 = _mm256_setzero_si256();
        const __m256i sb256 = _mm256_set1_epi8(static_cast<char>(0x80u));
        const std::int32_t ab = a_bias128[b];
        for (int c = 0; c < 4; ++c)
        {
            std::uint16_t dh = 0;
            std::memcpy(&dh, w_row[c] + off, 2);
            const __m256i wu = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[c] + off + 2)), sb256);
            const __m256i d = _mm256_dpbusd_epi32(z256, wu, aq);
            const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
            const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
            const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(0, 0, 0, 1)));
            out4[c] = std::fma(fp16_to_fp32(dh) * a_scale[b], static_cast<float>(_mm_cvtsi128_si32(s32) - ab), out4[c]);
        }
    }
}

/**
 * @brief Multi-row (R in 1..6) x 4-output AVX-512 VNNI GEMM tile with zero weight pre-pass.
 *
 * Streams raw Q8_0 weights strictly ONCE per R rows (so DSpark M=5 and verify M=6 hit 1.0x
 * DRAM traffic with zero prepareQuadMeta pass and zero register spills across 32 ZMMs).
 */
template <int R>
LLAMINAR_DSV4_GROUPED_EXACT
inline void gemmRx4Q8AVX512VNNI(
    const std::int8_t *__restrict__ a_q8_base,
    const std::int32_t *__restrict__ a_bias_base,
    const float *__restrict__ a_scale_base,
    std::size_t a_q8_stride,
    std::size_t a_sc_stride,
    const std::uint8_t *const w_row[4],
    int k_blocks,
    float out[R][4],
    const std::uint8_t *const *next_w_row = nullptr,
    const std::uint8_t *weight_end = nullptr) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    const std::uint8_t *__restrict__ wr0 = w_row[0];
    const std::uint8_t *__restrict__ wr1 = w_row[1];
    const std::uint8_t *__restrict__ wr2 = w_row[2];
    const std::uint8_t *__restrict__ wr3 = w_row[3];
    const __m512i zero = _mm512_setzero_si512();
    const __m512i sign_bit = _mm512_set1_epi8(static_cast<char>(0x80u));
    __m128 acc[R];
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
        acc[r] = _mm_setzero_ps();

    constexpr int kPfL2 = 48;
    constexpr int kPfL1 = 12;
    const bool short_contig_pf = (k_blocks < 32 && weight_end != nullptr);
    int b = 0;
    for (; b + 1 < k_blocks; b += 2)
    {
        const std::size_t off0 = static_cast<std::size_t>(b) * kQ8BlockBytes;
        const std::size_t off1 = off0 + kQ8BlockBytes;
        if (short_contig_pf)
        {
            const std::size_t step_bytes = static_cast<std::size_t>(b) * (2u * kQ8BlockBytes * 2u);
            const std::uint8_t *const p1 = wr0 + 16384u + step_bytes;
            if (p1 + 256u <= weight_end)
            {
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 0u), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 64u), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 128u), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 192u), _MM_HINT_T1);
            }
            const std::uint8_t *const p0 = wr0 + 4096u + step_bytes;
            if (p0 + 256u <= weight_end)
            {
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 0u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 128u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 192u), _MM_HINT_T0);
            }
        }
        else
        {
            if (b + kPfL2 < k_blocks)
            {
                const std::size_t pf2 = off0 + static_cast<std::size_t>(kPfL2) * kQ8BlockBytes;
                _mm_prefetch(reinterpret_cast<const char *>(wr0 + pf2), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(wr1 + pf2), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(wr2 + pf2), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(wr3 + pf2), _MM_HINT_T1);
            }
            else if (next_w_row != nullptr)
            {
                const int nb = b + kPfL2 - k_blocks;
                if (nb < k_blocks)
                {
                    const std::size_t pf2 = static_cast<std::size_t>(nb) * kQ8BlockBytes;
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[0] + pf2), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[1] + pf2), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[2] + pf2), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[3] + pf2), _MM_HINT_T1);
                }
            }
            if (b + kPfL1 + 1 < k_blocks)
            {
                const std::size_t pf1 = off1 + static_cast<std::size_t>(kPfL1) * kQ8BlockBytes;
                _mm_prefetch(reinterpret_cast<const char *>(wr0 + pf1), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(wr1 + pf1), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(wr2 + pf1), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(wr3 + pf1), _MM_HINT_T0);
            }
            else if (next_w_row != nullptr)
            {
                const int nb = b + kPfL1 + 1 - k_blocks;
                if (nb < k_blocks)
                {
                    const std::size_t pf1 = static_cast<std::size_t>(nb) * kQ8BlockBytes;
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[0] + pf1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[1] + pf1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[2] + pf1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[3] + pf1), _MM_HINT_T0);
                }
            }
        }

        auto loadPairU8 = [&](const std::uint8_t *row) __attribute__((always_inline)) -> __m512i {
            const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + off0 + 2));
            const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row + off1 + 2));
            return _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1), sign_bit);
        };
        const __m512i w0 = loadPairU8(wr0);
        const __m512i w1 = loadPairU8(wr1);
        const __m512i w2 = loadPairU8(wr2);
        const __m512i w3 = loadPairU8(wr3);

        const __m128i h8 = _mm_set_epi64x(
            static_cast<long long>(load4HalfScalesU64(wr0, wr1, wr2, wr3, off1)),
            static_cast<long long>(load4HalfScalesU64(wr0, wr1, wr2, wr3, off0)));
        const __m256 wsc = _mm256_cvtph_ps(h8);
        const __m128 wsc0 = _mm256_castps256_ps128(wsc);
        const __m128 wsc1 = _mm256_extractf128_ps(wsc, 1);

#pragma GCC unroll 6
        for (int r = 0; r < R; ++r)
        {
            const __m512i aq = _mm512_loadu_si512(a_q8_base + static_cast<std::size_t>(r) * a_q8_stride +
                                                 static_cast<std::size_t>(b) * 32u);
            const __m512i d0 = _mm512_dpbusd_epi32(zero, w0, aq);
            const __m512i d1 = _mm512_dpbusd_epi32(zero, w1, aq);
            const __m512i d2 = _mm512_dpbusd_epi32(zero, w2, aq);
            const __m512i d3 = _mm512_dpbusd_epi32(zero, w3, aq);
            __m128i sum_b0, sum_b1;
            hsum4RowsPairAVX512(d0, d1, d2, d3, sum_b0, sum_b1);
            const std::size_t r_off = static_cast<std::size_t>(r) * a_sc_stride + static_cast<std::size_t>(b);
            const __m128i dot_b0 = _mm_sub_epi32(sum_b0, _mm_set1_epi32(a_bias_base[r_off]));
            const __m128i dot_b1 = _mm_sub_epi32(sum_b1, _mm_set1_epi32(a_bias_base[r_off + 1u]));
            acc[r] = _mm_fmadd_ps(_mm_mul_ps(wsc0, _mm_set1_ps(a_scale_base[r_off])), _mm_cvtepi32_ps(dot_b0), acc[r]);
            acc[r] = _mm_fmadd_ps(_mm_mul_ps(wsc1, _mm_set1_ps(a_scale_base[r_off + 1u])), _mm_cvtepi32_ps(dot_b1), acc[r]);
        }
    }
#pragma GCC unroll 6
    for (int r = 0; r < R; ++r)
        _mm_storeu_ps(out[r], acc[r]);
    for (; b < k_blocks; ++b)
    {
        const std::size_t off = static_cast<std::size_t>(b) * kQ8BlockBytes;
        const __m256i z256 = _mm256_setzero_si256();
        const __m256i sb256 = _mm256_set1_epi8(static_cast<char>(0x80u));
        for (int c = 0; c < 4; ++c)
        {
            std::uint16_t dh = 0;
            std::memcpy(&dh, w_row[c] + off, 2);
            const float w_d = fp16_to_fp32(dh);
            const __m256i wu = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[c] + off + 2)), sb256);
            for (int r = 0; r < R; ++r)
            {
                const __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(
                    a_q8_base + static_cast<std::size_t>(r) * a_q8_stride + static_cast<std::size_t>(b) * 32u));
                const __m256i d = _mm256_dpbusd_epi32(z256, wu, aq);
                const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
                const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
                const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(0, 0, 0, 1)));
                const std::size_t r_off = static_cast<std::size_t>(r) * a_sc_stride + static_cast<std::size_t>(b);
                const std::int32_t dot = _mm_cvtsi128_si32(s32) - a_bias_base[r_off];
                out[r][c] = std::fma(w_d * a_scale_base[r_off], static_cast<float>(dot), out[r][c]);
            }
        }
    }
}

constexpr int kAVX512SliceBlocks = 32;

/** @brief Transpose 16 raw Q8_0 rows' 32 int8s at `q_offset` into VNNI-4 `[8][64]` layout (optionally XOR 0x80 for unsigned AVX-512 vpdpbusd). */
template <bool BiasUnsigned>
[[gnu::always_inline]] inline void packQ8Block16ToVNNI4AVX512(
    const std::uint8_t *const w_row[16],
    std::size_t q_offset,
    std::uint8_t dst[8][64]) noexcept
{
    [[maybe_unused]] const __m512i sign_bit = _mm512_set1_epi8(static_cast<char>(0x80u));
    auto loadPair = [&](int j) noexcept -> __m512i {
        const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[j] + q_offset));
        const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[j + 4] + q_offset));
        return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    };
    auto fourRows = [](__m512i r0, __m512i r1, __m512i r2, __m512i r3, __m512i *u) noexcept {
        const __m512i a = _mm512_unpacklo_epi32(r0, r1);
        const __m512i b = _mm512_unpackhi_epi32(r0, r1);
        const __m512i c = _mm512_unpacklo_epi32(r2, r3);
        const __m512i d = _mm512_unpackhi_epi32(r2, r3);
        u[0] = _mm512_unpacklo_epi64(a, c);
        u[1] = _mm512_unpackhi_epi64(a, c);
        u[2] = _mm512_unpacklo_epi64(b, d);
        u[3] = _mm512_unpackhi_epi64(b, d);
    };
    __m512i u[8];
    fourRows(loadPair(0), loadPair(1), loadPair(2), loadPair(3), u);
    fourRows(loadPair(8), loadPair(9), loadPair(10), loadPair(11), u + 4);
    for (int c = 0; c < 4; ++c)
    {
        __m512i v0 = _mm512_shuffle_i32x4(u[c], u[4 + c], 0x88);
        __m512i v1 = _mm512_shuffle_i32x4(u[c], u[4 + c], 0xDD);
        if constexpr (BiasUnsigned)
        {
            v0 = _mm512_xor_si512(v0, sign_bit);
            v1 = _mm512_xor_si512(v1, sign_bit);
        }
        _mm512_store_si512(dst[c], v0);
        _mm512_store_si512(dst[4 + c], v1);
    }
}

/**
 * @brief Zero-spill pure AVX-512 VNNI 6x32 consumer over one L1d-resident `slice_len`-block Q8_0 panel.
 *
 * Writes into a contiguous 64-byte-aligned `[FixedM][32]` tile buffer (zero 16 KiB L2 set-conflict
 * thrashing) with identical ascending-K `fma(wsc * asc, float(dot), acc)` order to `consumeQ8SliceAMX`
 * and `gemmRx4Q8AVX512VNNI` (0-ULP exact).
 */
template <int FixedM>
[[gnu::noinline]] LLAMINAR_DSV4_GROUPED_EXACT void consumeQ8SliceAVX512(
    const std::uint8_t (*__restrict__ w_vnni)[2][8][64],
    const float (*__restrict__ w_scale)[2][16],
    const std::int32_t (*__restrict__ a_tile)[6][8],
    const std::int32_t (*__restrict__ neg_b_tile)[6],
    const float (*__restrict__ sa_tile)[6],
    int slice_len,
    float (*__restrict__ out_tile)[32],
    bool accumulate) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    static_assert(FixedM >= 1 && FixedM <= 6);
    __m512 fp0[FixedM], fp1[FixedM];
#pragma GCC unroll 6
    for (int r = 0; r < FixedM; ++r)
    {
        fp0[r] = accumulate ? _mm512_load_ps(out_tile[r] + 0) : _mm512_setzero_ps();
        fp1[r] = accumulate ? _mm512_load_ps(out_tile[r] + 16) : _mm512_setzero_ps();
    }

    for (int k = 0; k < slice_len; ++k)
    {
        __m512i d0[FixedM], d1[FixedM];
#pragma GCC unroll 6
        for (int r = 0; r < FixedM; ++r)
        {
            const __m512i neg_bias = _mm512_set1_epi32(neg_b_tile[k][r]);
            d0[r] = neg_bias;
            d1[r] = neg_bias;
        }
#pragma GCC unroll 8
        for (int g = 0; g < 8; ++g)
        {
            const __m512i w0 = _mm512_load_si512(w_vnni[k][0][g]);
            const __m512i w1 = _mm512_load_si512(w_vnni[k][1][g]);
#pragma GCC unroll 6
            for (int r = 0; r < FixedM; ++r)
            {
                const __m512i x = _mm512_set1_epi32(a_tile[k][r][g]);
                d0[r] = _mm512_dpbusd_epi32(d0[r], w0, x);
                d1[r] = _mm512_dpbusd_epi32(d1[r], w1, x);
            }
        }
        const __m512 wsc0 = _mm512_load_ps(w_scale[k][0]);
        const __m512 wsc1 = _mm512_load_ps(w_scale[k][1]);
#pragma GCC unroll 6
        for (int r = 0; r < FixedM; ++r)
        {
            const __m512 asc = _mm512_set1_ps(sa_tile[k][r]);
            fp0[r] = _mm512_fmadd_ps(_mm512_mul_ps(wsc0, asc), _mm512_cvtepi32_ps(d0[r]), fp0[r]);
            fp1[r] = _mm512_fmadd_ps(_mm512_mul_ps(wsc1, asc), _mm512_cvtepi32_ps(d1[r]), fp1[r]);
        }
    }

#pragma GCC unroll 6
    for (int r = 0; r < FixedM; ++r)
    {
        _mm512_store_ps(out_tile[r] + 0, fp0[r]);
        _mm512_store_ps(out_tile[r] + 16, fp1[r]);
    }
}
#endif // __AVX512F__ && __AVX512BW__ && __AVX512VNNI__

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
/** @brief Multi-row (R in 1..3) x 4-output AVX2 GEMM/GEMV tile with exact zero-saturation vpmaddubsw. */
template <int R>
LLAMINAR_DSV4_GROUPED_EXACT
inline void gemmRx4Q8AVX2(
    const std::int8_t *__restrict__ a_q8_base,
    const float *__restrict__ a_scale_base,
    std::size_t a_q8_stride,
    std::size_t a_sc_stride,
    const std::uint8_t *const w_row[4],
    int k_blocks,
    float out[R][4],
    const std::uint8_t *const *next_w_row = nullptr,
    const std::uint8_t *weight_end = nullptr) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    const std::uint8_t *__restrict__ wr0 = w_row[0];
    const std::uint8_t *__restrict__ wr1 = w_row[1];
    const std::uint8_t *__restrict__ wr2 = w_row[2];
    const std::uint8_t *__restrict__ wr3 = w_row[3];
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc[R];
#pragma GCC unroll 3
    for (int r = 0; r < R; ++r)
        acc[r] = _mm_setzero_ps();

    auto stepBlock = [&](int b) __attribute__((always_inline)) {
        const std::size_t off = static_cast<std::size_t>(b) * kQ8BlockBytes;
        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr0 + off + 2));
        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr1 + off + 2));
        const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr2 + off + 2));
        const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr3 + off + 2));
        const __m256i aw0 = _mm256_abs_epi8(w0);
        const __m256i aw1 = _mm256_abs_epi8(w1);
        const __m256i aw2 = _mm256_abs_epi8(w2);
        const __m256i aw3 = _mm256_abs_epi8(w3);

        const __m128i h4 = _mm_cvtsi64_si128(
            static_cast<long long>(load4HalfScalesU64(wr0, wr1, wr2, wr3, off)));
        const __m128 wsc = _mm_cvtph_ps(h4);

#pragma GCC unroll 3
        for (int r = 0; r < R; ++r)
        {
            const __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(
                a_q8_base + static_cast<std::size_t>(r) * a_q8_stride + static_cast<std::size_t>(b) * 32u));
            const __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(aq, w0)), ones16);
            const __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(aq, w1)), ones16);
            const __m256i d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw2, _mm256_sign_epi8(aq, w2)), ones16);
            const __m256i d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw3, _mm256_sign_epi8(aq, w3)), ones16);
            const __m256i t0 = _mm256_unpacklo_epi32(d0, d1);
            const __m256i t1 = _mm256_unpackhi_epi32(d0, d1);
            const __m256i t2 = _mm256_unpacklo_epi32(d2, d3);
            const __m256i t3 = _mm256_unpackhi_epi32(d2, d3);
            const __m256i s01 = _mm256_add_epi32(t0, t1);
            const __m256i s23 = _mm256_add_epi32(t2, t3);
            const __m256i sum4 = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
            const __m128i dot4 = _mm_add_epi32(_mm256_castsi256_si128(sum4), _mm256_extracti128_si256(sum4, 1));
            const float asc = a_scale_base[static_cast<std::size_t>(r) * a_sc_stride + b];
            acc[r] = _mm_fmadd_ps(_mm_mul_ps(wsc, _mm_set1_ps(asc)), _mm_cvtepi32_ps(dot4), acc[r]);
        }
    };

    constexpr int kPfL2 = 48;
    constexpr int kPfL1 = 12;
    const bool short_contig_pf = (k_blocks < 32 && weight_end != nullptr);
    int b = 0;
    for (; b + 1 < k_blocks; b += 2)
    {
        if (short_contig_pf)
        {
            const std::size_t step_bytes = static_cast<std::size_t>(b) * (2u * kQ8BlockBytes * 2u);
            const std::uint8_t *const p1 = wr0 + 16384u + step_bytes;
            if (p1 + 256u <= weight_end)
            {
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 0u), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 64u), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 128u), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 192u), _MM_HINT_T1);
            }
            const std::uint8_t *const p0 = wr0 + 4096u + step_bytes;
            if (p0 + 256u <= weight_end)
            {
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 0u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 128u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 192u), _MM_HINT_T0);
            }
        }
        else
        {
            if (b + kPfL2 < k_blocks)
            {
                const std::size_t pf2 = static_cast<std::size_t>(b + kPfL2) * kQ8BlockBytes;
                _mm_prefetch(reinterpret_cast<const char *>(wr0 + pf2), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(wr1 + pf2), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(wr2 + pf2), _MM_HINT_T1);
                _mm_prefetch(reinterpret_cast<const char *>(wr3 + pf2), _MM_HINT_T1);
            }
            else if (next_w_row != nullptr)
            {
                const int nb = b + kPfL2 - k_blocks;
                if (nb < k_blocks)
                {
                    const std::size_t pf2 = static_cast<std::size_t>(nb) * kQ8BlockBytes;
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[0] + pf2), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[1] + pf2), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[2] + pf2), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[3] + pf2), _MM_HINT_T1);
                }
            }
            if (b + kPfL1 + 1 < k_blocks)
            {
                const std::size_t pf1 = static_cast<std::size_t>(b + 1 + kPfL1) * kQ8BlockBytes;
                _mm_prefetch(reinterpret_cast<const char *>(wr0 + pf1), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(wr1 + pf1), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(wr2 + pf1), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(wr3 + pf1), _MM_HINT_T0);
            }
            else if (next_w_row != nullptr)
            {
                const int nb = b + kPfL1 + 1 - k_blocks;
                if (nb < k_blocks)
                {
                    const std::size_t pf1 = static_cast<std::size_t>(nb) * kQ8BlockBytes;
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[0] + pf1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[1] + pf1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[2] + pf1), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(next_w_row[3] + pf1), _MM_HINT_T0);
                }
            }
        }
        stepBlock(b);
        stepBlock(b + 1);
    }
    for (; b < k_blocks; ++b)
        stepBlock(b);
#pragma GCC unroll 3
    for (int r = 0; r < R; ++r)
        _mm_storeu_ps(out[r], acc[r]);
}

constexpr int kAVX2SliceBlocks = 16;

/**
 * @brief Transpose 8 raw Q8_0 rows' 32 int8s at `q_offset` into 16 K-pairs of 16 int16s
 *        (`[pair 0..15][sub][16 int16]`) for exact zero-bias AVX2 `vpmaddwd`.
 */
[[gnu::always_inline]] inline void packQ8Half8ToI16PairsAVX2(
    const std::uint8_t *const w_row[8],
    std::size_t q_offset,
    int sub,
    std::int16_t dst[16][2][16]) noexcept
{
    const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[0] + q_offset));
    const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[1] + q_offset));
    const __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[2] + q_offset));
    const __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[3] + q_offset));
    const __m256i r4 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[4] + q_offset));
    const __m256i r5 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[5] + q_offset));
    const __m256i r6 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[6] + q_offset));
    const __m256i r7 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[7] + q_offset));

    const __m256i t0 = _mm256_unpacklo_epi16(r0, r1);
    const __m256i t1 = _mm256_unpackhi_epi16(r0, r1);
    const __m256i t2 = _mm256_unpacklo_epi16(r2, r3);
    const __m256i t3 = _mm256_unpackhi_epi16(r2, r3);
    const __m256i t4 = _mm256_unpacklo_epi16(r4, r5);
    const __m256i t5 = _mm256_unpackhi_epi16(r4, r5);
    const __m256i t6 = _mm256_unpacklo_epi16(r6, r7);
    const __m256i t7 = _mm256_unpackhi_epi16(r6, r7);

    const __m256i u0 = _mm256_unpacklo_epi32(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi32(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi32(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi32(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi32(t4, t6);
    const __m256i u5 = _mm256_unpackhi_epi32(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi32(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi32(t5, t7);

    auto emitPair = [&](int j, __m256i lo_u, __m256i hi_u) __attribute__((always_inline)) {
        const __m256i v0 = _mm256_unpacklo_epi64(lo_u, hi_u);
        const __m256i v1 = _mm256_unpackhi_epi64(lo_u, hi_u);
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst[2 * j + 0][sub]),
                           _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v0)));
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst[2 * j + 8][sub]),
                           _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v0, 1)));
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst[2 * j + 1][sub]),
                           _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v1)));
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst[2 * j + 9][sub]),
                           _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v1, 1)));
    };
    emitPair(0, u0, u4);
    emitPair(1, u1, u5);
    emitPair(2, u2, u6);
    emitPair(3, u3, u7);
}

/**
 * @brief Zero-spill pure AVX2 4x16 INT16 `vpmaddwd` consumer over one L1d-resident `slice_len`-block
 *        Q8_0 panel (49.55 ops/cyc/core silicon ceiling, zero bias subtraction, unconditionally -128 safe,
 *        0-ULP bit-identical to `dotQ8Scalar` / `consumeQ8SliceAVX512` / `consumeQ8SliceAMX`).
 */
template <int FixedM>
[[gnu::noinline]] LLAMINAR_DSV4_GROUPED_EXACT void consumeQ8SliceAVX2(
    const std::int16_t (*__restrict__ w_i16)[16][2][16],
    const float (*__restrict__ w_scale)[2][8],
    const std::int32_t (*__restrict__ a_i16)[4][16],
    const float (*__restrict__ sa_tile)[4],
    int slice_len,
    float (*__restrict__ out_tile)[16],
    bool accumulate) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    static_assert(FixedM >= 1 && FixedM <= 4);
    alignas(32) float fp_buf[FixedM][2][8];
#pragma GCC unroll 4
    for (int r = 0; r < FixedM; ++r)
    {
        _mm256_store_ps(fp_buf[r][0], accumulate ? _mm256_load_ps(out_tile[r] + 0) : _mm256_setzero_ps());
        _mm256_store_ps(fp_buf[r][1], accumulate ? _mm256_load_ps(out_tile[r] + 8) : _mm256_setzero_ps());
    }

    auto pinAcc = [](__m256i (&d0)[FixedM], __m256i (&d1)[FixedM]) __attribute__((always_inline)) {
#if defined(__GNUC__) || defined(__clang__)
        if constexpr (FixedM == 4)
            asm volatile("" : "+x"(d0[0]), "+x"(d1[0]), "+x"(d0[1]), "+x"(d1[1]),
                              "+x"(d0[2]), "+x"(d1[2]), "+x"(d0[3]), "+x"(d1[3]));
        else if constexpr (FixedM == 3)
            asm volatile("" : "+x"(d0[0]), "+x"(d1[0]), "+x"(d0[1]), "+x"(d1[1]), "+x"(d0[2]), "+x"(d1[2]));
        else if constexpr (FixedM == 2)
            asm volatile("" : "+x"(d0[0]), "+x"(d1[0]), "+x"(d0[1]), "+x"(d1[1]));
        else
            asm volatile("" : "+x"(d0[0]), "+x"(d1[0]));
#else
        (void)d0;
        (void)d1;
#endif
    };

    for (int k = 0; k < slice_len; ++k)
    {
        __m256i d0[FixedM], d1[FixedM];
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
        if constexpr (FixedM == 4)
        {
            const void *wp = w_i16[k];
            const void *ap = a_i16[k];
            std::intptr_t cnt = 7;
            __m256i w0, w1, va, t0, t1;
            asm volatile(
                "vmovdqa 0(%[w]), %[w0]\n\t"
                "vmovdqa 32(%[w]), %[w1]\n\t"
                "vpbroadcastd 0(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[d00]\n\t"
                "vpmaddwd %[va], %[w1], %[d10]\n\t"
                "vpbroadcastd 64(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[d01]\n\t"
                "vpmaddwd %[va], %[w1], %[d11]\n\t"
                "vpbroadcastd 128(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[d02]\n\t"
                "vpmaddwd %[va], %[w1], %[d12]\n\t"
                "vpbroadcastd 192(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[d03]\n\t"
                "vpmaddwd %[va], %[w1], %[d13]\n\t"
                "vmovdqa 64(%[w]), %[w0]\n\t"
                "vmovdqa 96(%[w]), %[w1]\n\t"
                "vpbroadcastd 4(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[t0]\n\t"
                "vpmaddwd %[va], %[w1], %[t1]\n\t"
                "vpaddd %[t0], %[d00], %[d00]\n\t"
                "vpaddd %[t1], %[d10], %[d10]\n\t"
                "vpbroadcastd 68(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[t0]\n\t"
                "vpmaddwd %[va], %[w1], %[t1]\n\t"
                "vpaddd %[t0], %[d01], %[d01]\n\t"
                "vpaddd %[t1], %[d11], %[d11]\n\t"
                "vpbroadcastd 132(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[t0]\n\t"
                "vpmaddwd %[va], %[w1], %[t1]\n\t"
                "vpaddd %[t0], %[d02], %[d02]\n\t"
                "vpaddd %[t1], %[d12], %[d12]\n\t"
                "vpbroadcastd 196(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[t0]\n\t"
                "vpmaddwd %[va], %[w1], %[t1]\n\t"
                "vpaddd %[t0], %[d03], %[d03]\n\t"
                "vpaddd %[t1], %[d13], %[d13]\n\t"
                "add $128, %[w]\n\t"
                "add $8, %[a]\n\t"
                "1:\n\t"
                "vmovdqa 0(%[w]), %[w0]\n\t"
                "vmovdqa 32(%[w]), %[w1]\n\t"
                "vpbroadcastd 0(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[t0]\n\t"
                "vpmaddwd %[va], %[w1], %[t1]\n\t"
                "vpaddd %[t0], %[d00], %[d00]\n\t"
                "vpaddd %[t1], %[d10], %[d10]\n\t"
                "vpbroadcastd 64(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[t0]\n\t"
                "vpmaddwd %[va], %[w1], %[t1]\n\t"
                "vpaddd %[t0], %[d01], %[d01]\n\t"
                "vpaddd %[t1], %[d11], %[d11]\n\t"
                "vpbroadcastd 128(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[t0]\n\t"
                "vpmaddwd %[va], %[w1], %[t1]\n\t"
                "vpaddd %[t0], %[d02], %[d02]\n\t"
                "vpaddd %[t1], %[d12], %[d12]\n\t"
                "vpbroadcastd 192(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[t0]\n\t"
                "vpmaddwd %[va], %[w1], %[t1]\n\t"
                "vpaddd %[t0], %[d03], %[d03]\n\t"
                "vpaddd %[t1], %[d13], %[d13]\n\t"
                "vmovdqa 64(%[w]), %[w0]\n\t"
                "vmovdqa 96(%[w]), %[w1]\n\t"
                "vpbroadcastd 4(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[t0]\n\t"
                "vpmaddwd %[va], %[w1], %[t1]\n\t"
                "vpaddd %[t0], %[d00], %[d00]\n\t"
                "vpaddd %[t1], %[d10], %[d10]\n\t"
                "vpbroadcastd 68(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[t0]\n\t"
                "vpmaddwd %[va], %[w1], %[t1]\n\t"
                "vpaddd %[t0], %[d01], %[d01]\n\t"
                "vpaddd %[t1], %[d11], %[d11]\n\t"
                "vpbroadcastd 132(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[t0]\n\t"
                "vpmaddwd %[va], %[w1], %[t1]\n\t"
                "vpaddd %[t0], %[d02], %[d02]\n\t"
                "vpaddd %[t1], %[d12], %[d12]\n\t"
                "vpbroadcastd 196(%[a]), %[va]\n\t"
                "vpmaddwd %[va], %[w0], %[t0]\n\t"
                "vpmaddwd %[va], %[w1], %[t1]\n\t"
                "vpaddd %[t0], %[d03], %[d03]\n\t"
                "vpaddd %[t1], %[d13], %[d13]\n\t"
                "add $128, %[w]\n\t"
                "add $8, %[a]\n\t"
                "sub $1, %[cnt]\n\t"
                "jnz 1b\n\t"
                : [d00] "=&x"(d0[0]), [d10] "=&x"(d1[0]),
                  [d01] "=&x"(d0[1]), [d11] "=&x"(d1[1]),
                  [d02] "=&x"(d0[2]), [d12] "=&x"(d1[2]),
                  [d03] "=&x"(d0[3]), [d13] "=&x"(d1[3]),
                  [w0] "=&x"(w0), [w1] "=&x"(w1), [va] "=&x"(va),
                  [t0] "=&x"(t0), [t1] "=&x"(t1),
                  [w] "+r"(wp), [a] "+r"(ap), [cnt] "+r"(cnt)
                :
                : "cc", "memory");
        }
        else
#endif
        {
            {
                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_i16[k][0][0]));
                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_i16[k][0][1]));
#pragma GCC unroll 4
                for (int r = 0; r < FixedM; ++r)
                {
                    const __m256i x = _mm256_set1_epi32(a_i16[k][r][0]);
                    d0[r] = _mm256_madd_epi16(w0, x);
                    d1[r] = _mm256_madd_epi16(w1, x);
                }
                pinAcc(d0, d1);
            }
#pragma GCC unroll 1
            for (int p = 1; p < 16; ++p)
            {
                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_i16[k][p][0]));
                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_i16[k][p][1]));
#pragma GCC unroll 4
                for (int r = 0; r < FixedM; ++r)
                {
                    const __m256i x = _mm256_set1_epi32(a_i16[k][r][p]);
                    d0[r] = _mm256_add_epi32(d0[r], _mm256_madd_epi16(w0, x));
                    d1[r] = _mm256_add_epi32(d1[r], _mm256_madd_epi16(w1, x));
                }
                pinAcc(d0, d1);
            }
        }
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" ::: "memory");
#endif
        const __m256 wsc0 = _mm256_load_ps(w_scale[k][0]);
        const __m256 wsc1 = _mm256_load_ps(w_scale[k][1]);
#pragma GCC unroll 4
        for (int r = 0; r < FixedM; ++r)
        {
            const __m256 asc = _mm256_set1_ps(sa_tile[k][r]);
            _mm256_store_ps(fp_buf[r][0],
                            _mm256_fmadd_ps(_mm256_mul_ps(wsc0, asc), _mm256_cvtepi32_ps(d0[r]), _mm256_load_ps(fp_buf[r][0])));
            _mm256_store_ps(fp_buf[r][1],
                            _mm256_fmadd_ps(_mm256_mul_ps(wsc1, asc), _mm256_cvtepi32_ps(d1[r]), _mm256_load_ps(fp_buf[r][1])));
        }
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" ::: "memory");
#endif
    }

#pragma GCC unroll 4
    for (int r = 0; r < FixedM; ++r)
    {
        _mm256_store_ps(out_tile[r] + 0, _mm256_load_ps(fp_buf[r][0]));
        _mm256_store_ps(out_tile[r] + 8, _mm256_load_ps(fp_buf[r][1]));
    }
}
#endif // __AVX2__ && __FMA__ && __F16C__

#if LLAMINAR_COMPILED_WITH_AMX
struct alignas(64) GroupedAMXTileCfg
{
    std::uint8_t palette_id = 0;
    std::uint8_t start_row = 0;
    std::uint8_t reserved_0[14] = {};
    std::uint16_t colsb[16] = {};
    std::uint8_t rows[16] = {};
};
static_assert(sizeof(GroupedAMXTileCfg) == 64);

struct GroupedAMXScope
{
    int configured_rows = 0;

    inline void ensureRows(int mr) noexcept
    {
        mr = std::clamp(mr, 1, 16);
        if (configured_rows == mr)
            return;
        GroupedAMXTileCfg cfg{};
        cfg.palette_id = 1u;
        // tmm0, tmm1, tmm2: C accumulators [mr x 16 int32 = mr x 64B]
        cfg.rows[0] = static_cast<std::uint8_t>(mr);
        cfg.colsb[0] = 64u;
        cfg.rows[1] = static_cast<std::uint8_t>(mr);
        cfg.colsb[1] = 64u;
        cfg.rows[2] = static_cast<std::uint8_t>(mr);
        cfg.colsb[2] = 64u;
        // tmm4, tmm6: A blocks [mr x 32 int8]
        cfg.rows[4] = static_cast<std::uint8_t>(mr);
        cfg.colsb[4] = 32u;
        cfg.rows[6] = static_cast<std::uint8_t>(mr);
        cfg.colsb[6] = 32u;
        // tmm5, tmm7: B VNNI-4 blocks [8 x 64 int8 = 16 cols x 32 int8]
        cfg.rows[5] = 8u;
        cfg.colsb[5] = 64u;
        cfg.rows[7] = 8u;
        cfg.colsb[7] = 64u;
        _tile_loadconfig(&cfg);
        configured_rows = mr;
    }

    ~GroupedAMXScope() noexcept
    {
        if (configured_rows > 0)
        {
            _tile_release();
            configured_rows = 0;
        }
    }
};

/** @brief Transpose 16 raw Q8_0 rows' 32 int8s at `offset` directly into AMX VNNI-4 `[8][64]` layout. */
[[gnu::always_inline]] inline void packQ8Block16ToAMXVNNI4(
    const std::uint8_t *const w_row[16],
    std::size_t q_offset,
    std::int8_t dst[8][64]) noexcept
{
    auto loadPair = [&](int j) noexcept -> __m512i {
        const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[j] + q_offset));
        const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w_row[j + 4] + q_offset));
        return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    };
    auto fourRows = [](__m512i r0, __m512i r1, __m512i r2, __m512i r3, __m512i *u) noexcept {
        const __m512i a = _mm512_unpacklo_epi32(r0, r1);
        const __m512i b = _mm512_unpackhi_epi32(r0, r1);
        const __m512i c = _mm512_unpacklo_epi32(r2, r3);
        const __m512i d = _mm512_unpackhi_epi32(r2, r3);
        u[0] = _mm512_unpacklo_epi64(a, c);
        u[1] = _mm512_unpackhi_epi64(a, c);
        u[2] = _mm512_unpacklo_epi64(b, d);
        u[3] = _mm512_unpackhi_epi64(b, d);
    };
    __m512i u[8];
    fourRows(loadPair(0), loadPair(1), loadPair(2), loadPair(3), u);
    fourRows(loadPair(8), loadPair(9), loadPair(10), loadPair(11), u + 4);
    for (int c = 0; c < 4; ++c)
    {
        _mm512_store_si512(dst[c], _mm512_shuffle_i32x4(u[c], u[4 + c], 0x88));
        _mm512_store_si512(dst[4 + c], _mm512_shuffle_i32x4(u[c], u[4 + c], 0xDD));
    }
}

/**
 * @brief Ping-pong AMX-INT8 `_tile_dpbssd` consumer for `mr` rows (1..16) x 16 outputs over `slice_len` blocks.
 *
 * Consumes pre-transposed `[slice_len][16]` activation scales prepared once per group in Step 1,
 * eliminating 32x redundant scalar transposes across output tiles (`nt`).
 */
constexpr int kAMXSliceBlocks = 16;

template <int FixedM>
[[gnu::noinline]] LLAMINAR_DSV4_GROUPED_EXACT void consumeQ8SliceAMX(
    const std::int8_t (*w_vnni)[8][64],
    const float (*w_scale)[16],
    const std::int8_t *a_q8_tile,
    const float *a_sc_t_b0,
    int slice_len,
    int mr_runtime,
    int live_cols,
    float *out_r0,
    std::size_t out_row_stride,
    bool accumulate) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    alignas(64) std::int32_t c_buf[3][16][16];
    const __mmask16 col_mask = (live_cols >= 16) ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << live_cols) - 1u);
    __m512 fp[FixedM];
#pragma GCC unroll 16
    for (int r = 0; r < FixedM; ++r)
    {
        fp[r] = (accumulate && r < mr_runtime)
                    ? _mm512_maskz_loadu_ps(col_mask, out_r0 + static_cast<std::size_t>(r) * out_row_stride)
                    : _mm512_setzero_ps();
    }

    auto launch_a = [&](auto tmm_c, int k) __attribute__((always_inline)) {
        constexpr int tc = decltype(tmm_c)::value;
        if constexpr (tc == 0) _tile_zero(0);
        else if constexpr (tc == 1) _tile_zero(1);
        else { static_assert(tc == 2); _tile_zero(2); }
        _tile_loadd(4, a_q8_tile + static_cast<std::size_t>(k) * 512u, 32);
        _tile_loadd(5, w_vnni[k][0], 64);
        if constexpr (tc == 0) _tile_dpbssd(0, 4, 5);
        else if constexpr (tc == 1) _tile_dpbssd(1, 4, 5);
        else { static_assert(tc == 2); _tile_dpbssd(2, 4, 5); }
    };
    auto launch_b = [&](auto tmm_c, int k) __attribute__((always_inline)) {
        constexpr int tc = decltype(tmm_c)::value;
        if constexpr (tc == 0) _tile_zero(0);
        else if constexpr (tc == 1) _tile_zero(1);
        else { static_assert(tc == 2); _tile_zero(2); }
        _tile_loadd(6, a_q8_tile + static_cast<std::size_t>(k) * 512u, 32);
        _tile_loadd(7, w_vnni[k][0], 64);
        if constexpr (tc == 0) _tile_dpbssd(0, 6, 7);
        else if constexpr (tc == 1) _tile_dpbssd(1, 6, 7);
        else { static_assert(tc == 2); _tile_dpbssd(2, 6, 7); }
    };
    auto drain = [&](int slot, int k) __attribute__((always_inline)) {
        const __m512 wsc = _mm512_load_ps(w_scale[k]);
        const float *__restrict__ asc = a_sc_t_b0 + static_cast<std::size_t>(k) * 16u;
#pragma GCC unroll 16
        for (int r = 0; r < FixedM; ++r)
        {
            const __m512 sc = _mm512_mul_ps(wsc, _mm512_set1_ps(asc[r]));
            const __m512 dot = _mm512_cvtepi32_ps(_mm512_load_si512(c_buf[slot][r]));
            fp[r] = _mm512_fmadd_ps(sc, dot, fp[r]);
        }
    };

    using T0 = std::integral_constant<int, 0>;
    using T1 = std::integral_constant<int, 1>;
    using T2 = std::integral_constant<int, 2>;
    if (slice_len == 1)
    {
        launch_a(T0{}, 0);
        _tile_stored(0, c_buf[0][0], 64);
        drain(0, 0);
    }
    else if (slice_len == 2)
    {
        launch_a(T0{}, 0);
        launch_b(T1{}, 1);
        _tile_stored(0, c_buf[0][0], 64);
        drain(0, 0);
        _tile_stored(1, c_buf[1][0], 64);
        drain(1, 1);
    }
    else if (slice_len >= 3)
    {
        launch_a(T0{}, 0);
        launch_b(T1{}, 1);
        _tile_stored(0, c_buf[0][0], 64);
        launch_a(T2{}, 2);
        _tile_stored(1, c_buf[1][0], 64);
        int k = 3;
        for (; k + 2 < slice_len; k += 3)
        {
            launch_b(T0{}, k + 0);
            drain(0, k - 3);
            _tile_stored(2, c_buf[2][0], 64);

            launch_a(T1{}, k + 1);
            drain(1, k - 2);
            _tile_stored(0, c_buf[0][0], 64);

            launch_b(T2{}, k + 2);
            drain(2, k - 1);
            _tile_stored(1, c_buf[1][0], 64);
        }
        const int rem = slice_len - k;
        if (rem == 0)
        {
            drain(0, k - 3);
            _tile_stored(2, c_buf[2][0], 64);
            drain(1, k - 2);
            drain(2, k - 1);
        }
        else if (rem == 1)
        {
            launch_b(T0{}, k);
            drain(0, k - 3);
            _tile_stored(2, c_buf[2][0], 64);
            drain(1, k - 2);
            _tile_stored(0, c_buf[0][0], 64);
            drain(2, k - 1);
            drain(0, k);
        }
        else
        {
            launch_b(T0{}, k);
            drain(0, k - 3);
            _tile_stored(2, c_buf[2][0], 64);
            launch_a(T1{}, k + 1);
            drain(1, k - 2);
            _tile_stored(0, c_buf[0][0], 64);
            drain(2, k - 1);
            _tile_stored(1, c_buf[1][0], 64);
            drain(0, k);
            drain(1, k + 1);
        }
    }

#pragma GCC unroll 16
    for (int r = 0; r < FixedM; ++r)
    {
        if (r < mr_runtime)
            _mm512_mask_storeu_ps(out_r0 + static_cast<std::size_t>(r) * out_row_stride, col_mask, fp[r]);
    }
}
#endif // LLAMINAR_COMPILED_WITH_AMX

/** @brief 0-ULP M-invariant grouped projection for floating weights (`BF16`, `FP32`) across any `groups >= 1`. */
template <TensorType WT>
bool executeFloatingGrouped(const GroupedProjectionArgs &args, int rows, Scratch &scratch)
{
    const std::size_t elem_bytes = (WT == TensorType::FP32) ? sizeof(float) : sizeof(std::uint16_t);
    const std::size_t gw = static_cast<std::size_t>(args.groupWidth);
    const std::size_t rk = static_cast<std::size_t>(args.rank);
    const std::size_t group_w_elems = rk * gw;
    const auto *w_bytes = static_cast<const std::uint8_t *>(args.weight);

    if (args.groups == 1)
    {
        if constexpr (WT == TensorType::FP32)
        {
            if (gemm::usesFixedTreeSkinnyFP32(args.rank, args.groupWidth, /*transpose_B=*/true))
            {
                return gemm::run_fp32_skinny_matmul(
                    args.input, static_cast<const float *>(args.weight), args.output,
                    rows, args.rank, args.groupWidth, /*transpose_B=*/true);
            }
        }
        return gemm::run_gpu_aligned_expert_fp32_matmul<WT>(
            args.input, args.weight, args.output, rows, args.rank, args.groupWidth);
    }

    // M == 1 with groups > 1: every group slice is already contiguous; run one workshare across all groups.
    if (rows == 1)
    {
        const ISALevel isa = activeISALevel();
        constexpr int kLanes = floating_expert_numerical_contract::kReductionLanes;
        const bool quad_eligible = (args.groupWidth % kLanes) == 0 && args.rank >= 4;
        const int quads_per_group = args.rank / 4;
        const int rem_cols = args.rank - quads_per_group * 4;
        auto m1_fp_work = [&]()
        {
            if (quad_eligible)
            {
                const int total_quads = args.groups * quads_per_group;
#pragma omp for schedule(static)
                for (int task = 0; task < total_quads; ++task)
                {
                    const int g = task / quads_per_group;
                    const int o0 = (task % quads_per_group) * 4;
                    const float *a_g = args.input + static_cast<std::size_t>(g) * gw;
                    const std::size_t w_row0 = (static_cast<std::size_t>(g) * rk + static_cast<std::size_t>(o0)) * gw;
                    float *dst = args.output + static_cast<std::size_t>(g) * rk + o0;
                    float out4[4];
#if defined(__AVX512F__) && defined(__AVX512BW__)
                    if (isa >= ISALevel::AVX512)
                    {
                        gemm::dot_gpu_aligned_expert_1x4_avx512<WT, false, false>(a_g, args.weight, w_row0, args.groupWidth, out4);
                        for (int c = 0; c < 4; ++c) dst[c] = out4[c];
                        continue;
                    }
#endif
#if defined(__AVX2__)
                    if (isa >= ISALevel::AVX2)
                    {
                        gemm::dot_gpu_aligned_expert_1x4_avx2<WT, false, false>(a_g, args.weight, w_row0, args.groupWidth, out4);
                        for (int c = 0; c < 4; ++c) dst[c] = out4[c];
                        continue;
                    }
#endif
                    (void)out4;
                    for (int c = 0; c < 4; ++c)
                        dst[c] = gemm::dot_gpu_aligned_expert_one_row<WT>(a_g, args.weight, w_row0 + static_cast<std::size_t>(c) * gw, args.groupWidth, isa);
                }
                if (rem_cols > 0)
                {
                    const int total_rem = args.groups * rem_cols;
#pragma omp for schedule(static)
                    for (int task = 0; task < total_rem; ++task)
                    {
                        const int g = task / rem_cols;
                        const int c = quads_per_group * 4 + (task % rem_cols);
                        const float *a_g = args.input + static_cast<std::size_t>(g) * gw;
                        const std::size_t w_row = (static_cast<std::size_t>(g) * rk + static_cast<std::size_t>(c)) * gw;
                        args.output[static_cast<std::size_t>(g) * rk + static_cast<std::size_t>(c)] =
                            gemm::dot_gpu_aligned_expert_one_row<WT>(a_g, args.weight, w_row, args.groupWidth, isa);
                    }
                }
            }
            else
            {
                const int total_out = args.groups * args.rank;
#pragma omp for schedule(static)
                for (int task = 0; task < total_out; ++task)
                {
                    const int g = task / args.rank;
                    const int c = task % args.rank;
                    const float *a_g = args.input + static_cast<std::size_t>(g) * gw;
                    const std::size_t w_row = (static_cast<std::size_t>(g) * rk + static_cast<std::size_t>(c)) * gw;
                    args.output[static_cast<std::size_t>(g) * rk + static_cast<std::size_t>(c)] =
                        gemm::dot_gpu_aligned_expert_one_row<WT>(a_g, args.weight, w_row, args.groupWidth, isa);
                }
            }
        };
        OMP_WORKSHARE_REGION(m1_fp_work);
        return true;
    }

    // M > 1 with groups > 1: gather per-group contiguous A into preallocated scratch, run exact
    // blocked FP GEMM inside one OpenMP team, and scatter per-group output back.
    const std::size_t need_in = static_cast<std::size_t>(rows) * gw;
    const std::size_t need_out = static_cast<std::size_t>(rows) * rk;
    if (!::llaminar::v2::inLexicalWorkshare())
    {
        if (scratch.fp_in.size() < need_in) scratch.fp_in.resize(need_in);
        if (scratch.fp_out.size() < need_out) scratch.fp_out.resize(need_out);
    }
    else if (scratch.fp_in.size() < need_in || scratch.fp_out.size() < need_out)
    {
        return false;
    }

    const std::size_t in_row_stride = static_cast<std::size_t>(args.groups) * gw;
    const std::size_t out_row_stride = static_cast<std::size_t>(args.groups) * rk;
    float *const fp_in = scratch.fp_in.data();
    float *const fp_out = scratch.fp_out.data();
    bool ok = true;
    auto multi_fp_work = [&]()
    {
        for (int g = 0; g < args.groups; ++g)
        {
            const std::size_t g_in_off = static_cast<std::size_t>(g) * gw;
            const std::size_t g_out_off = static_cast<std::size_t>(g) * rk;
#pragma omp for schedule(static)
            for (int r = 0; r < rows; ++r)
            {
                std::memcpy(fp_in + static_cast<std::size_t>(r) * gw,
                            args.input + static_cast<std::size_t>(r) * in_row_stride + g_in_off,
                            gw * sizeof(float));
            }
            const void *w_g = w_bytes + static_cast<std::size_t>(g) * group_w_elems * elem_bytes;
            if (!gemm::run_gpu_aligned_expert_fp32_matmul<WT>(
                    fp_in, w_g, fp_out, rows, args.rank, args.groupWidth))
            {
                ok = false;
                return;
            }
#pragma omp for schedule(static)
            for (int r = 0; r < rows; ++r)
            {
                std::memcpy(args.output + static_cast<std::size_t>(r) * out_row_stride + g_out_off,
                            fp_out + static_cast<std::size_t>(r) * rk,
                            rk * sizeof(float));
            }
        }
    };
    OMP_WORKSHARE_REGION(multi_fp_work);
    return ok;
}

} // namespace

void prepareScratch(Scratch &scratch, int max_rows, int groups, int group_width, WeightFormat format, int rank)
{
    if (max_rows <= 0 || groups <= 0 || group_width <= 0)
        return;
    if (format == WeightFormat::BF16 || format == WeightFormat::FP32)
    {
        if (groups > 1 && max_rows > 1)
        {
            const std::size_t need_in = static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(group_width);
            if (scratch.fp_in.size() < need_in)
                scratch.fp_in.resize(need_in);
            if (rank > 0)
            {
                const std::size_t need_out = static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(rank);
                if (scratch.fp_out.size() < need_out)
                    scratch.fp_out.resize(need_out);
            }
        }
        return;
    }
    if (format != WeightFormat::Q8_0 || (group_width % kQ8BlockValues) != 0)
        return;
    const int k_blocks = group_width / kQ8BlockValues;
    const int stride = paddedBlockStride(k_blocks);
    const std::size_t avx2_padded_k = static_cast<std::size_t>((k_blocks + 15) / 16) * 16u;
    // M==1 quantizes all groups together into [groups, stride]; M>=2 quantizes one group at a time into [max_rows, stride].
    const int need_rows = std::max(groups, max_rows);
    const std::size_t row_tiles = static_cast<std::size_t>((need_rows + 15) / 16);
    const std::size_t row_tiles6 = static_cast<std::size_t>((need_rows + 5) / 6);
    const std::size_t row_tiles4 = static_cast<std::size_t>((need_rows + 3) / 4);
    const std::size_t need_a_q8 = row_tiles * 16u * static_cast<std::size_t>(stride) * 32u;
    const std::size_t need_p6_q = std::max(
        row_tiles6 * static_cast<std::size_t>(stride) * 48u,
        row_tiles4 * avx2_padded_k * 64u);
    const std::size_t need_p6_s = std::max(
        row_tiles6 * static_cast<std::size_t>(stride) * 6u,
        row_tiles4 * avx2_padded_k * 4u);
    if (scratch.stride_blocks == stride && scratch.row_capacity >= need_rows &&
        scratch.a_q8.size() >= need_a_q8 &&
        scratch.a_scale_t.size() >= row_tiles * static_cast<std::size_t>(stride) * 16u &&
        scratch.a_q8_p6.size() >= need_p6_q &&
        scratch.a_nbias_p6.size() >= need_p6_s &&
        scratch.a_scale_p6.size() >= need_p6_s)
        return;
    scratch.stride_blocks = stride;
    scratch.row_capacity = need_rows;
    scratch.a_q8.resize(need_a_q8, 0);
    scratch.a_bias128.resize(static_cast<std::size_t>(need_rows) * static_cast<std::size_t>(stride));
    scratch.a_scale.resize(static_cast<std::size_t>(need_rows) * static_cast<std::size_t>(stride));
    scratch.a_scale_t.resize(row_tiles * static_cast<std::size_t>(stride) * 16u, 0.0f);
    scratch.a_q8_p6.resize(need_p6_q, 0);
    scratch.a_nbias_p6.resize(need_p6_s, 0);
    scratch.a_scale_p6.resize(need_p6_s, 0.0f);
}

bool execute(const GroupedProjectionArgs &args, Scratch &scratch)
{
    const int rows = args.extent.liveRows ? *args.extent.liveRows : args.extent.rows;
    if (rows <= 0 || args.groups <= 0 || args.rank <= 0 || args.groupWidth <= 0)
        return false;

    if (args.format == WeightFormat::FP32)
        return executeFloatingGrouped<TensorType::FP32>(args, rows, scratch);
    if (args.format == WeightFormat::BF16)
        return executeFloatingGrouped<TensorType::BF16>(args, rows, scratch);

    if (args.format != WeightFormat::Q8_0 || (args.groupWidth % kQ8BlockValues) != 0)
        return false;

    const int k_blocks = args.groupWidth / kQ8BlockValues;
    const int stride = paddedBlockStride(k_blocks);
    const std::size_t avx2_padded_k = static_cast<std::size_t>((k_blocks + 15) / 16) * 16u;
    const int need_rows = (rows == 1) ? args.groups : rows;
    const std::size_t row_tiles = static_cast<std::size_t>((need_rows + 15) / 16);
    const std::size_t row_tiles6 = static_cast<std::size_t>((need_rows + 5) / 6);
    const std::size_t row_tiles4 = static_cast<std::size_t>((need_rows + 3) / 4);
    const std::size_t need_a_q8 = row_tiles * 16u * static_cast<std::size_t>(stride) * 32u;
    const std::size_t need_sc_t = row_tiles * static_cast<std::size_t>(stride) * 16u;
    const std::size_t need_p6_q = std::max(
        row_tiles6 * static_cast<std::size_t>(stride) * 48u,
        row_tiles4 * avx2_padded_k * 64u);
    const std::size_t need_p6_s = std::max(
        row_tiles6 * static_cast<std::size_t>(stride) * 6u,
        row_tiles4 * avx2_padded_k * 4u);
    const bool scratch_ready =
        (scratch.stride_blocks == stride && scratch.row_capacity >= need_rows &&
         scratch.a_q8.size() >= need_a_q8 &&
         scratch.a_scale_t.size() >= need_sc_t &&
         scratch.a_q8_p6.size() >= need_p6_q &&
         scratch.a_nbias_p6.size() >= need_p6_s &&
         scratch.a_scale_p6.size() >= need_p6_s);
    if (!::llaminar::v2::inLexicalWorkshare())
    {
        if (!scratch_ready)
            prepareScratch(scratch, rows, args.groups, args.groupWidth, args.format, args.rank);
    }
    else if (!scratch_ready)
    {
        return false;
    }

    const ISALevel isa = activeISALevel();
    const auto *weight_bytes = static_cast<const std::uint8_t *>(args.weight);
    const std::size_t w_row_stride = static_cast<std::size_t>(k_blocks) * kQ8BlockBytes;
    const std::size_t in_row_stride = static_cast<std::size_t>(args.groups) * static_cast<std::size_t>(args.groupWidth);
    const std::size_t out_row_stride = static_cast<std::size_t>(args.groups) * static_cast<std::size_t>(args.rank);
    const std::size_t a_q8_stride = static_cast<std::size_t>(stride) * 32u;
    const std::size_t a_sc_stride = static_cast<std::size_t>(stride);

    std::int8_t *const a_q8 = scratch.a_q8.data();
    std::int32_t *const a_bias128 = scratch.a_bias128.data();
    float *const a_scale = scratch.a_scale.data();
    float *const a_scale_t = scratch.a_scale_t.data();
    [[maybe_unused]] std::int32_t *const a_q8_p6 = scratch.a_q8_p6.data();
    [[maybe_unused]] std::int32_t *const a_nbias_p6 = scratch.a_nbias_p6.data();
    [[maybe_unused]] float *const a_scale_p6 = scratch.a_scale_p6.data();

    // =========================================================================
    // Decode path (M == 1): single parallel region over all groups & output quads
    // =========================================================================
    if (rows == 1)
    {
        const int total_q_tasks = args.groups * k_blocks;
        const int col_quads_per_group = (args.rank + 3) / 4;
        const int total_out_tasks = args.groups * col_quads_per_group;
        const std::uint8_t *const weight_end =
            weight_bytes + static_cast<std::size_t>(args.groups) * static_cast<std::size_t>(args.rank) * w_row_stride;

        auto m1_work = [&]()
        {
#pragma omp for schedule(static)
            for (int task = 0; task < total_q_tasks; ++task)
            {
                const int g = task / k_blocks;
                const int b = task % k_blocks;
                const float *src = args.input + static_cast<std::size_t>(g) * args.groupWidth +
                                   static_cast<std::size_t>(b) * 32u;
                quantizeBlock32(
                    src,
                    a_q8 + static_cast<std::size_t>(g) * a_q8_stride + static_cast<std::size_t>(b) * 32u,
                    a_bias128[static_cast<std::size_t>(g) * a_sc_stride + b],
                    a_scale[static_cast<std::size_t>(g) * a_sc_stride + b],
                    isa);
            }

#pragma omp for schedule(static)
            for (int task = 0; task < total_out_tasks; ++task)
            {
                const int g = task / col_quads_per_group;
                const int o0 = (task % col_quads_per_group) * 4;
                const int live = std::min(4, args.rank - o0);
                const std::size_t out_base = static_cast<std::size_t>(g) * args.rank + o0;
                const std::uint8_t *w_ptr[4];
                for (int c = 0; c < 4; ++c)
                {
                    const std::size_t row_idx = static_cast<std::size_t>(g) * args.rank +
                                                static_cast<std::size_t>(o0 + std::min(c, live - 1));
                    w_ptr[c] = weight_bytes + row_idx * w_row_stride;
                }
                const std::uint8_t *next_w_ptr[4];
                const std::uint8_t *const *next_w = nullptr;
                if (k_blocks >= 32 && task + 1 < total_out_tasks)
                {
                    const int ng = (task + 1) / col_quads_per_group;
                    const int no0 = ((task + 1) % col_quads_per_group) * 4;
                    const int nlive = std::min(4, args.rank - no0);
                    for (int c = 0; c < 4; ++c)
                    {
                        const std::size_t nrow_idx = static_cast<std::size_t>(ng) * args.rank +
                                                     static_cast<std::size_t>(no0 + std::min(c, nlive - 1));
                        next_w_ptr[c] = weight_bytes + nrow_idx * w_row_stride;
                    }
                    next_w = next_w_ptr;
                }
                const std::int8_t *gq8 = a_q8 + static_cast<std::size_t>(g) * a_q8_stride;
                const std::int32_t *gbias = a_bias128 + static_cast<std::size_t>(g) * a_sc_stride;
                const float *gsc = a_scale + static_cast<std::size_t>(g) * a_sc_stride;
                float out4[4];
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
                if (isa >= ISALevel::AVX512)
                {
                    gemv1x4Q8AVX512VNNI(gq8, gbias, gsc, w_ptr, next_w, k_blocks, out4, weight_end);
                    for (int c = 0; c < live; ++c)
                        args.output[out_base + c] = out4[c];
                    continue;
                }
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
                if (isa >= ISALevel::AVX2)
                {
                    float out_r[1][4];
                    gemmRx4Q8AVX2<1>(gq8, gsc, a_q8_stride, a_sc_stride, w_ptr, k_blocks, out_r, next_w, weight_end);
                    for (int c = 0; c < live; ++c)
                        args.output[out_base + c] = out_r[0][c];
                    continue;
                }
#endif
                (void)gbias;
                (void)out4;
                (void)next_w;
                for (int c = 0; c < live; ++c)
                    args.output[out_base + c] = dotQ8Scalar(gq8, gsc, w_ptr[c], k_blocks);
            }
        };
        OMP_WORKSHARE_REGION(m1_work);
        return true;
    }

    // =========================================================================
    // Multi-row path (Verifier M=2..8 & Prefill M=64..512): one group at a time
    // =========================================================================
#if LLAMINAR_COMPILED_WITH_AMX
    const bool use_amx =
        (rows >= 12) &&
        cpu::native_quantised::codebook_panels_amx::canUseAMXInt8(isa);
#else
    const bool use_amx = false;
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    const bool use_avx512_packed = !use_amx && (isa >= ISALevel::AVX512) && (rows >= 8);
#else
    const bool use_avx512_packed = false;
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    const bool use_avx2_packed = !use_amx && !use_avx512_packed && (isa >= ISALevel::AVX2) && (rows >= 6);
#else
    const bool use_avx2_packed = false;
#endif

    auto multi_work = [&]()
    {
#if LLAMINAR_COMPILED_WITH_AMX
        GroupedAMXScope amx_scope;
#endif
        const std::size_t a_sc_t_tile_stride = a_sc_stride * 16u;
        const std::size_t a_amx_tile_stride = static_cast<std::size_t>(stride) * 512u;
        const int row_tiles16 = (rows + 15) / 16;
        const int row_tiles6 = (rows + 5) / 6;
        const int row_tiles4 = (rows + 3) / 4;
        const std::size_t p6_q_stride = static_cast<std::size_t>(k_blocks) * 48u;
        const std::size_t p6_s_stride = static_cast<std::size_t>(k_blocks) * 6u;
        const std::size_t avx2_slice_q_stride = static_cast<std::size_t>(row_tiles4) * 16u * 64u;
        const std::size_t avx2_slice_s_stride = static_cast<std::size_t>(row_tiles4) * 16u * 4u;
        (void)a_amx_tile_stride;
        (void)row_tiles16;
        (void)row_tiles6;
        (void)row_tiles4;
        (void)p6_q_stride;
        (void)p6_s_stride;
        (void)avx2_slice_q_stride;
        (void)avx2_slice_s_stride;
        for (int g = 0; g < args.groups; ++g)
        {
            const std::size_t g_in_off = static_cast<std::size_t>(g) * args.groupWidth;
            const std::size_t g_out_off = static_cast<std::size_t>(g) * args.rank;

            // Step 1: Quantize all M rows of group g into L2/L3-hot scratch (contiguous [rt][b][16][32]
            // stride-32 tiles for AMX, 6-row tiles for AVX-512, slice-major [b0/16][rt][bi][4][16]
            // INT16 tiles for AVX2, or padded rows for small M).
            if (use_amx)
            {
#pragma omp for schedule(static)
                for (int rt = 0; rt < row_tiles16; ++rt)
                {
                    const int r0 = rt * 16;
                    const int mr = std::min(16, rows - r0);
                    std::int8_t *const q_tile = a_q8 + static_cast<std::size_t>(rt) * a_amx_tile_stride;
                    float *const sc_tile = a_scale_t + static_cast<std::size_t>(rt) * a_sc_t_tile_stride;
                    for (int r = 0; r < mr; ++r)
                    {
                        const float *src = args.input + static_cast<std::size_t>(r0 + r) * in_row_stride + g_in_off;
                        for (int b = 0; b < k_blocks; ++b)
                        {
                            std::int32_t bias_unused = 0;
                            float sc = 0.0f;
                            quantizeBlock32(src + static_cast<std::size_t>(b) * 32u,
                                            q_tile + static_cast<std::size_t>(b) * 512u + static_cast<std::size_t>(r) * 32u,
                                            bias_unused,
                                            sc,
                                            isa);
                            sc_tile[static_cast<std::size_t>(b) * 16u + static_cast<std::size_t>(r)] = sc;
                        }
                    }
                    if (mr < 16)
                    {
                        for (int b = 0; b < k_blocks; ++b)
                        {
                            std::memset(q_tile + static_cast<std::size_t>(b) * 512u + static_cast<std::size_t>(mr) * 32u,
                                        0, static_cast<std::size_t>(16 - mr) * 32u);
                            float *row16 = sc_tile + static_cast<std::size_t>(b) * 16u;
                            for (int pad = mr; pad < 16; ++pad)
                                row16[pad] = 0.0f;
                        }
                    }
                }
            }
            else if (use_avx512_packed)
            {
#pragma omp for schedule(static)
                for (int rt = 0; rt < row_tiles6; ++rt)
                {
                    const int r0 = rt * 6;
                    const int mr = std::min(6, rows - r0);
                    auto *q_tile = reinterpret_cast<std::int32_t (*)[6][8]>(
                        a_q8_p6 + static_cast<std::size_t>(rt) * p6_q_stride);
                    auto *nb_tile = reinterpret_cast<std::int32_t (*)[6]>(
                        a_nbias_p6 + static_cast<std::size_t>(rt) * p6_s_stride);
                    auto *sc_tile = reinterpret_cast<float (*)[6]>(
                        a_scale_p6 + static_cast<std::size_t>(rt) * p6_s_stride);
                    for (int r = 0; r < mr; ++r)
                    {
                        const float *src = args.input + static_cast<std::size_t>(r0 + r) * in_row_stride + g_in_off;
                        for (int b = 0; b < k_blocks; ++b)
                        {
                            alignas(32) std::int8_t qbuf[32];
                            std::int32_t bias128 = 0;
                            float sc = 0.0f;
                            quantizeBlock32(src + static_cast<std::size_t>(b) * 32u, qbuf, bias128, sc, isa);
                            std::memcpy(q_tile[b][r], qbuf, 32u);
                            nb_tile[b][r] = -bias128;
                            sc_tile[b][r] = sc;
                        }
                    }
                }
            }
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
            else if (use_avx2_packed)
            {
                // Slice-major [b0 / kAVX2SliceBlocks][rt][bi][4][16] keeps each 16-block slice
                // strictly contiguous across all M/4 row tiles (zero 32 KiB L2 set aliasing).
#pragma omp for schedule(static)
                for (int rt = 0; rt < row_tiles4; ++rt)
                {
                    const int r0 = rt * 4;
                    const int mr = std::min(4, rows - r0);
                    const std::size_t rt_q_off = static_cast<std::size_t>(rt) * static_cast<std::size_t>(kAVX2SliceBlocks) * 64u;
                    const std::size_t rt_s_off = static_cast<std::size_t>(rt) * static_cast<std::size_t>(kAVX2SliceBlocks) * 4u;
                    for (int r = 0; r < mr; ++r)
                    {
                        const float *src = args.input + static_cast<std::size_t>(r0 + r) * in_row_stride + g_in_off;
                        for (int b0 = 0, s = 0; b0 < k_blocks; b0 += kAVX2SliceBlocks, ++s)
                        {
                            const int slice_len = std::min(kAVX2SliceBlocks, k_blocks - b0);
                            auto *q_tile = reinterpret_cast<std::int32_t (*)[4][16]>(
                                a_q8_p6 + static_cast<std::size_t>(s) * avx2_slice_q_stride + rt_q_off);
                            auto *sc_tile = reinterpret_cast<float (*)[4]>(
                                a_scale_p6 + static_cast<std::size_t>(s) * avx2_slice_s_stride + rt_s_off);
                            for (int bi = 0; bi < slice_len; ++bi)
                            {
                                alignas(32) std::int8_t qbuf[32];
                                std::int32_t bias_unused = 0;
                                float sc = 0.0f;
                                quantizeBlock32(src + static_cast<std::size_t>(b0 + bi) * 32u, qbuf, bias_unused, sc, isa);
                                _mm256_storeu_si256(reinterpret_cast<__m256i *>(q_tile[bi][r] + 0),
                                                    _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i *>(qbuf + 0))));
                                _mm256_storeu_si256(reinterpret_cast<__m256i *>(q_tile[bi][r] + 8),
                                                    _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i *>(qbuf + 16))));
                                sc_tile[bi][r] = sc;
                            }
                        }
                    }
                }
            }
#endif
            else
            {
#pragma omp for schedule(static)
                for (int r = 0; r < rows; ++r)
                {
                    const float *src = args.input + static_cast<std::size_t>(r) * in_row_stride + g_in_off;
                    std::int8_t *dq8 = a_q8 + static_cast<std::size_t>(r) * a_q8_stride;
                    std::int32_t *dbias = a_bias128 + static_cast<std::size_t>(r) * a_sc_stride;
                    float *dsc = a_scale + static_cast<std::size_t>(r) * a_sc_stride;
                    for (int b = 0; b < k_blocks; ++b)
                    {
                        quantizeBlock32(src + static_cast<std::size_t>(b) * 32u,
                                        dq8 + static_cast<std::size_t>(b) * 32u,
                                        dbias[b],
                                        dsc[b],
                                        isa);
                    }
                }
            }

            // Step 2: Compute group g across output tiles (each weight row read ONCE across all M rows!).
#if LLAMINAR_COMPILED_WITH_AMX
            if (use_amx)
            {
                const int n_tiles = (args.rank + 15) / 16;
                alignas(64) std::int8_t w_vnni[kAMXSliceBlocks][8][64];
                alignas(64) float w_scale[kAMXSliceBlocks][16];
                struct alignas(64) AlignedOut16 { float v[16]; };
                thread_local std::vector<AlignedOut16> amx_out_tile;
                const int rows_pad16 = ((rows + 15) / 16) * 16;
                if (amx_out_tile.size() < static_cast<std::size_t>(rows_pad16))
                    amx_out_tile.resize(static_cast<std::size_t>(rows_pad16));

#pragma omp for schedule(static)
                for (int nt = 0; nt < n_tiles; ++nt)
                {
                    const int o0 = nt * 16;
                    const int live_cols = std::min(16, args.rank - o0);
                    const std::uint8_t *w_ptr[16];
                    for (int c = 0; c < 16; ++c)
                    {
                        const std::size_t row_idx = g_out_off + static_cast<std::size_t>(o0 + std::min(c, live_cols - 1));
                        w_ptr[c] = weight_bytes + row_idx * w_row_stride;
                    }

                    for (int b0 = 0; b0 < k_blocks; b0 += kAMXSliceBlocks)
                    {
                        const int slice_len = std::min(kAMXSliceBlocks, k_blocks - b0);
                        // Pack 16 outputs x slice_len blocks ONCE into L1d (8 KiB) for all M rows!
                        for (int k = 0; k < slice_len; ++k)
                        {
                            const std::size_t off = static_cast<std::size_t>(b0 + k) * kQ8BlockBytes;
                            alignas(32) std::uint16_t h16[16];
                            for (int c = 0; c < 16; ++c)
                                std::memcpy(&h16[c], w_ptr[c] + off, 2);
                            _mm512_store_ps(w_scale[k], _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(h16))));
                            packQ8Block16ToAMXVNNI4(w_ptr, off + 2, w_vnni[k]);
                        }

                        const bool accumulate = (b0 > 0);
                        for (int r0 = 0; r0 < rows; r0 += 16)
                        {
                            const int mr = std::min(16, rows - r0);
                            const int rt = r0 >> 4;
                            amx_scope.ensureRows(mr);
                            const std::int8_t *a_tile_b0 = a_q8 +
                                                           static_cast<std::size_t>(rt) * a_amx_tile_stride +
                                                           static_cast<std::size_t>(b0) * 512u;
                            const float *asc_t_b0 = a_scale_t +
                                                    static_cast<std::size_t>(rt) * a_sc_t_tile_stride +
                                                    static_cast<std::size_t>(b0) * 16u;
                            float *out_r0 = amx_out_tile[static_cast<std::size_t>(r0)].v;
                            if (mr == 16)
                                consumeQ8SliceAMX<16>(w_vnni, w_scale, a_tile_b0, asc_t_b0,
                                                      slice_len, 16, 16, out_r0, 16u, accumulate);
                            else if (mr > 8)
                                consumeQ8SliceAMX<16>(w_vnni, w_scale, a_tile_b0, asc_t_b0,
                                                      slice_len, mr, 16, out_r0, 16u, accumulate);
                            else if (mr > 4)
                                consumeQ8SliceAMX<8>(w_vnni, w_scale, a_tile_b0, asc_t_b0,
                                                     slice_len, mr, 16, out_r0, 16u, accumulate);
                            else
                                consumeQ8SliceAMX<4>(w_vnni, w_scale, a_tile_b0, asc_t_b0,
                                                     slice_len, mr, 16, out_r0, 16u, accumulate);
                        }
                    }

                    const __mmask16 col_mask = (live_cols >= 16) ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << live_cols) - 1u);
                    for (int r = 0; r < rows; ++r)
                    {
                        float *dst = args.output + static_cast<std::size_t>(r) * out_row_stride + g_out_off + o0;
                        const __m512 v = _mm512_load_ps(amx_out_tile[static_cast<std::size_t>(r)].v);
                        if (live_cols == 16)
                            _mm512_storeu_ps(dst, v);
                        else
                            _mm512_mask_storeu_ps(dst, col_mask, v);
                    }
                }
                continue;
            }
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
            if (use_avx512_packed)
            {
                const int n_tiles = (args.rank + 31) / 32;
                alignas(64) std::uint8_t w_vnni[kAVX512SliceBlocks][2][8][64];
                alignas(64) float w_scale[kAVX512SliceBlocks][2][16];
                struct alignas(64) AlignedOut32 { float v[32]; };
                thread_local std::vector<AlignedOut32> avx512_out_tile;
                const int rows_pad6 = row_tiles6 * 6;
                if (avx512_out_tile.size() < static_cast<std::size_t>(rows_pad6))
                    avx512_out_tile.resize(static_cast<std::size_t>(rows_pad6));
                auto *const tile_base = reinterpret_cast<float (*)[32]>(avx512_out_tile.data());

#pragma omp for schedule(static)
                for (int nt = 0; nt < n_tiles; ++nt)
                {
                    const int o0 = nt * 32;
                    const int live_cols = std::min(32, args.rank - o0);
                    const std::uint8_t *w_ptr[32];
                    for (int c = 0; c < 32; ++c)
                    {
                        const std::size_t row_idx = g_out_off + static_cast<std::size_t>(o0 + std::min(c, live_cols - 1));
                        w_ptr[c] = weight_bytes + row_idx * w_row_stride;
                    }

                    for (int b0 = 0; b0 < k_blocks; b0 += kAVX512SliceBlocks)
                    {
                        const int slice_len = std::min(kAVX512SliceBlocks, k_blocks - b0);
                        // Pack 32 outputs x slice_len blocks ONCE into L1d (32 KiB) for all M rows!
                        for (int k = 0; k < slice_len; ++k)
                        {
                            const std::size_t off = static_cast<std::size_t>(b0 + k) * kQ8BlockBytes;
                            for (int h = 0; h < 2; ++h)
                            {
                                alignas(32) std::uint16_t h16[16];
                                for (int c = 0; c < 16; ++c)
                                    std::memcpy(&h16[c], w_ptr[h * 16 + c] + off, 2);
                                _mm512_store_ps(w_scale[k][h], _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(h16))));
                                packQ8Block16ToVNNI4AVX512<true>(w_ptr + h * 16, off + 2, w_vnni[k][h]);
                            }
                        }

                        const bool accumulate = (b0 > 0);
                        for (int rt = 0; rt < row_tiles6; ++rt)
                        {
                            const int r0 = rt * 6;
                            const int mr = std::min(6, rows - r0);
                            const auto *a_t = reinterpret_cast<const std::int32_t (*)[6][8]>(
                                a_q8_p6 + static_cast<std::size_t>(rt) * p6_q_stride + static_cast<std::size_t>(b0) * 48u);
                            const auto *nb_t = reinterpret_cast<const std::int32_t (*)[6]>(
                                a_nbias_p6 + static_cast<std::size_t>(rt) * p6_s_stride + static_cast<std::size_t>(b0) * 6u);
                            const auto *sc_t = reinterpret_cast<const float (*)[6]>(
                                a_scale_p6 + static_cast<std::size_t>(rt) * p6_s_stride + static_cast<std::size_t>(b0) * 6u);
                            float (*out_r0)[32] = tile_base + r0;
                            switch (mr)
                            {
                            case 6: consumeQ8SliceAVX512<6>(w_vnni, w_scale, a_t, nb_t, sc_t, slice_len, out_r0, accumulate); break;
                            case 5: consumeQ8SliceAVX512<5>(w_vnni, w_scale, a_t, nb_t, sc_t, slice_len, out_r0, accumulate); break;
                            case 4: consumeQ8SliceAVX512<4>(w_vnni, w_scale, a_t, nb_t, sc_t, slice_len, out_r0, accumulate); break;
                            case 3: consumeQ8SliceAVX512<3>(w_vnni, w_scale, a_t, nb_t, sc_t, slice_len, out_r0, accumulate); break;
                            case 2: consumeQ8SliceAVX512<2>(w_vnni, w_scale, a_t, nb_t, sc_t, slice_len, out_r0, accumulate); break;
                            default: consumeQ8SliceAVX512<1>(w_vnni, w_scale, a_t, nb_t, sc_t, slice_len, out_r0, accumulate); break;
                            }
                        }
                    }

                    if (live_cols == 32)
                    {
                        for (int r = 0; r < rows; ++r)
                        {
                            float *dst = args.output + static_cast<std::size_t>(r) * out_row_stride + g_out_off + o0;
                            _mm512_storeu_ps(dst + 0, _mm512_load_ps(tile_base[r] + 0));
                            _mm512_storeu_ps(dst + 16, _mm512_load_ps(tile_base[r] + 16));
                        }
                    }
                    else
                    {
                        const int live0 = std::min(16, live_cols);
                        const int live1 = std::max(0, live_cols - 16);
                        const __mmask16 mask0 = (live0 >= 16) ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << live0) - 1u);
                        const __mmask16 mask1 = (live1 >= 16) ? __mmask16{0xFFFFu}
                                              : (live1 > 0)   ? static_cast<__mmask16>((1u << live1) - 1u)
                                                              : __mmask16{0u};
                        for (int r = 0; r < rows; ++r)
                        {
                            float *dst = args.output + static_cast<std::size_t>(r) * out_row_stride + g_out_off + o0;
                            _mm512_mask_storeu_ps(dst + 0, mask0, _mm512_load_ps(tile_base[r] + 0));
                            if (live1 > 0)
                                _mm512_mask_storeu_ps(dst + 16, mask1, _mm512_load_ps(tile_base[r] + 16));
                        }
                    }
                }
                continue;
            }
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
            if (use_avx2_packed)
            {
                const int n_tiles = (args.rank + 15) / 16;
                alignas(32) std::int16_t w_i16[kAVX2SliceBlocks][16][2][16];
                alignas(32) float w_scale[kAVX2SliceBlocks][2][8];
                struct alignas(32) AlignedOut16 { float v[16]; };
                thread_local std::vector<AlignedOut16> avx2_out_tile;
                const int rows_pad4 = row_tiles4 * 4;
                if (avx2_out_tile.size() < static_cast<std::size_t>(rows_pad4))
                    avx2_out_tile.resize(static_cast<std::size_t>(rows_pad4));
                auto *const tile_base = reinterpret_cast<float (*)[16]>(avx2_out_tile.data());

#pragma omp for schedule(static)
                for (int nt = 0; nt < n_tiles; ++nt)
                {
                    const int o0 = nt * 16;
                    const int live_cols = std::min(16, args.rank - o0);
                    const std::uint8_t *w_ptr[16];
                    for (int c = 0; c < 16; ++c)
                    {
                        const std::size_t row_idx = g_out_off + static_cast<std::size_t>(o0 + std::min(c, live_cols - 1));
                        w_ptr[c] = weight_bytes + row_idx * w_row_stride;
                    }

                    for (int b0 = 0, s = 0; b0 < k_blocks; b0 += kAVX2SliceBlocks, ++s)
                    {
                        const int slice_len = std::min(kAVX2SliceBlocks, k_blocks - b0);
                        // Pack 16 outputs x slice_len blocks ONCE into L1d (16 KiB) for all M rows!
                        for (int k = 0; k < slice_len; ++k)
                        {
                            const std::size_t off = static_cast<std::size_t>(b0 + k) * kQ8BlockBytes;
                            for (int sub = 0; sub < 2; ++sub)
                            {
                                alignas(16) std::uint16_t h8[8];
                                for (int c = 0; c < 8; ++c)
                                    std::memcpy(&h8[c], w_ptr[sub * 8 + c] + off, 2);
                                _mm256_store_ps(w_scale[k][sub], _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(h8))));
                                packQ8Half8ToI16PairsAVX2(w_ptr + sub * 8, off + 2, sub, w_i16[k]);
                            }
                        }

                        const bool accumulate = (b0 > 0);
                        const std::int32_t *const a_slice = a_q8_p6 + static_cast<std::size_t>(s) * avx2_slice_q_stride;
                        const float *const sc_slice = a_scale_p6 + static_cast<std::size_t>(s) * avx2_slice_s_stride;
                        for (int rt = 0; rt < row_tiles4; ++rt)
                        {
                            const int r0 = rt * 4;
                            const int mr = std::min(4, rows - r0);
                            const auto *a_t = reinterpret_cast<const std::int32_t (*)[4][16]>(
                                a_slice + static_cast<std::size_t>(rt) * static_cast<std::size_t>(kAVX2SliceBlocks) * 64u);
                            const auto *sc_t = reinterpret_cast<const float (*)[4]>(
                                sc_slice + static_cast<std::size_t>(rt) * static_cast<std::size_t>(kAVX2SliceBlocks) * 4u);
                            float (*out_r0)[16] = tile_base + r0;
                            switch (mr)
                            {
                            case 4: consumeQ8SliceAVX2<4>(w_i16, w_scale, a_t, sc_t, slice_len, out_r0, accumulate); break;
                            case 3: consumeQ8SliceAVX2<3>(w_i16, w_scale, a_t, sc_t, slice_len, out_r0, accumulate); break;
                            case 2: consumeQ8SliceAVX2<2>(w_i16, w_scale, a_t, sc_t, slice_len, out_r0, accumulate); break;
                            default: consumeQ8SliceAVX2<1>(w_i16, w_scale, a_t, sc_t, slice_len, out_r0, accumulate); break;
                            }
                        }
                    }

                    if (live_cols == 16)
                    {
                        for (int r = 0; r < rows; ++r)
                        {
                            float *dst = args.output + static_cast<std::size_t>(r) * out_row_stride + g_out_off + o0;
                            _mm256_storeu_ps(dst + 0, _mm256_load_ps(tile_base[r] + 0));
                            _mm256_storeu_ps(dst + 8, _mm256_load_ps(tile_base[r] + 8));
                        }
                    }
                    else
                    {
                        for (int r = 0; r < rows; ++r)
                        {
                            float *dst = args.output + static_cast<std::size_t>(r) * out_row_stride + g_out_off + o0;
                            for (int c = 0; c < live_cols; ++c)
                                dst[c] = tile_base[r][c];
                        }
                    }
                }
                continue;
            }
#endif
            (void)use_avx2_packed;
            const int col_quads = (args.rank + 3) / 4;
            const std::uint8_t *const total_weight_end =
                weight_bytes + static_cast<std::size_t>(args.groups) * static_cast<std::size_t>(args.rank) * w_row_stride;
#pragma omp for schedule(static)
            for (int q = 0; q < col_quads; ++q)
            {
                const int o0 = q * 4;
                const int live = std::min(4, args.rank - o0);
                const std::uint8_t *w_ptr[4];
                for (int c = 0; c < 4; ++c)
                {
                    const std::size_t row_idx = g_out_off + static_cast<std::size_t>(o0 + std::min(c, live - 1));
                    w_ptr[c] = weight_bytes + row_idx * w_row_stride;
                }
                const std::uint8_t *next_w_ptr[4];
                const std::uint8_t *const *next_w = nullptr;
                if (k_blocks >= 32 && q + 1 < col_quads)
                {
                    const int next_o0 = (q + 1) * 4;
                    const int next_live = std::min(4, args.rank - next_o0);
                    for (int c = 0; c < 4; ++c)
                    {
                        const std::size_t row_idx = g_out_off + static_cast<std::size_t>(next_o0 + std::min(c, next_live - 1));
                        next_w_ptr[c] = weight_bytes + row_idx * w_row_stride;
                    }
                    next_w = next_w_ptr;
                }
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
                if (isa >= ISALevel::AVX512)
                {
                    for (int r0 = 0; r0 < rows; r0 += 6)
                    {
                        const int mr = std::min(6, rows - r0);
                        const std::int8_t *aq_r0 = a_q8 + static_cast<std::size_t>(r0) * a_q8_stride;
                        const std::int32_t *ab_r0 = a_bias128 + static_cast<std::size_t>(r0) * a_sc_stride;
                        const float *asc_r0 = a_scale + static_cast<std::size_t>(r0) * a_sc_stride;
                        const std::uint8_t *const *pf_next = (r0 + 6 >= rows) ? next_w : nullptr;
                        const std::uint8_t *const pf_end = (r0 + 6 >= rows) ? total_weight_end : nullptr;
                        auto store = [&]<int R>() noexcept {
                            float out[R][4];
                            gemmRx4Q8AVX512VNNI<R>(aq_r0, ab_r0, asc_r0, a_q8_stride, a_sc_stride, w_ptr, k_blocks, out, pf_next, pf_end);
                            for (int r = 0; r < R; ++r)
                            {
                                float *dst = args.output + static_cast<std::size_t>(r0 + r) * out_row_stride + g_out_off + o0;
                                for (int c = 0; c < live; ++c)
                                    dst[c] = out[r][c];
                            }
                        };
                        switch (mr)
                        {
                        case 6: store.template operator()<6>(); break;
                        case 5: store.template operator()<5>(); break;
                        case 4: store.template operator()<4>(); break;
                        case 3: store.template operator()<3>(); break;
                        case 2: store.template operator()<2>(); break;
                        default: store.template operator()<1>(); break;
                        }
                    }
                    continue;
                }
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
                if (isa >= ISALevel::AVX2)
                {
                    for (int r0 = 0; r0 < rows; r0 += 3)
                    {
                        const int mr = std::min(3, rows - r0);
                        const std::int8_t *aq_r0 = a_q8 + static_cast<std::size_t>(r0) * a_q8_stride;
                        const float *asc_r0 = a_scale + static_cast<std::size_t>(r0) * a_sc_stride;
                        const std::uint8_t *const *pf_next = (r0 + 3 >= rows) ? next_w : nullptr;
                        const std::uint8_t *const pf_end = (r0 + 3 >= rows) ? total_weight_end : nullptr;
                        auto store = [&]<int R>() noexcept {
                            float out[R][4];
                            gemmRx4Q8AVX2<R>(aq_r0, asc_r0, a_q8_stride, a_sc_stride, w_ptr, k_blocks, out, pf_next, pf_end);
                            for (int r = 0; r < R; ++r)
                            {
                                float *dst = args.output + static_cast<std::size_t>(r0 + r) * out_row_stride + g_out_off + o0;
                                for (int c = 0; c < live; ++c)
                                    dst[c] = out[r][c];
                            }
                        };
                        switch (mr)
                        {
                        case 3: store.template operator()<3>(); break;
                        case 2: store.template operator()<2>(); break;
                        default: store.template operator()<1>(); break;
                        }
                    }
                    continue;
                }
#endif
                for (int r = 0; r < rows; ++r)
                {
                    const std::int8_t *aq = a_q8 + static_cast<std::size_t>(r) * a_q8_stride;
                    const float *asc = a_scale + static_cast<std::size_t>(r) * a_sc_stride;
                    float *dst = args.output + static_cast<std::size_t>(r) * out_row_stride + g_out_off + o0;
                    for (int c = 0; c < live; ++c)
                        dst[c] = dotQ8Scalar(aq, asc, w_ptr[c], k_blocks);
                }
            }
        }
    };
    OMP_WORKSHARE_REGION(multi_work);
    return true;
}

#undef LLAMINAR_DSV4_GROUPED_EXACT
} // namespace llaminar2::deepseek4::cpu_grouped_fast
