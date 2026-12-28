/**
 * @file CPUSerialColumnDot.h
 * @brief Several serial dot products at once, each with the bits of the one-output loop.
 *
 * Decode fixes the arithmetic of one output: a chain of steps over ascending k, each with a fixed rounding (Step). One
 * such chain cannot be spread over vector lanes without changing its result, so a scalar loop waits for one addition
 * per weight. Outputs do not depend on each other, though. Here every vector lane owns one output and runs exactly
 * that chain, and one weight read serves all rows of an activation tile.
 *
 * Weights keep their row-major GGUF storage. Sixteen (AVX-512) or eight (AVX2) weight rows are transposed in registers,
 * one 32-bit group at a time, so no packed copy of a matrix is needed.
 */
#pragma once

#include "tensors/FP16Utils.h"
#include "tensors/SIMDHelpers.h"
#include "utils/CPUFeatures.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace llaminar2::cpu_serial_columns
{
/** @brief Storage of one weight row. */
enum class Weight
{
    FP32,
    BF16,
    FP16,
    Q8_0, ///< GGUF blocks: binary16 scale, then 32 int8 values. Each block folds its own partial from zero.
};

/** @brief Rounding of one step. The two chains differ in their last bits, so a caller cannot change its choice. */
enum class Step
{
    Fused,    ///< `sum = fma(w, a, sum)`, rounded once.
    Separate, ///< `sum = sum + round(w * a)`, for loops that were written as `sum += w * a` and never fused.
};

/** @brief Most activation rows that share one weight read (AVX-512 runs 1..8 in one pass; AVX2 chunks at 4). */
inline constexpr int kMaxRows = 8;
/** @brief Most outputs of one call, on any instruction set. */
inline constexpr int kMaxLanes = 16;
/** @brief Values of one Q8_0 block, and its bytes. */
inline constexpr int kQ8BlockValues = 32, kQ8BlockBytes = 34;

/** @return Outputs that @p isa computes together. */
[[nodiscard]] constexpr int lanes(ISALevel isa) noexcept
{
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (isa >= ISALevel::AVX512) return 16;
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (isa >= ISALevel::AVX2) return 8;
#endif
    (void)isa;
    return 1;
}

/** @return Bytes of one weight row with @p k values. */
template <Weight W>
[[nodiscard]] constexpr std::size_t rowBytes(int k) noexcept
{
    if constexpr (W == Weight::FP32) return static_cast<std::size_t>(k) * 4;
    else if constexpr (W == Weight::Q8_0) return static_cast<std::size_t>(k / kQ8BlockValues) * kQ8BlockBytes;
    else return static_cast<std::size_t>(k) * 2;
}

namespace detail
{
/** @brief One rounded product. The empty statement keeps the compiler from fusing it with a later sum. */
inline float product(float x, float y) noexcept
{
    float result = x * y;
#if defined(__x86_64__)
    __asm__("" : "+x"(result));
#elif defined(__aarch64__)
    __asm__("" : "+w"(result));
#endif
    return result;
}

/** @brief One scalar step. */
template <Step S>
inline float advance(float x, float y, float sum) noexcept
{
    if constexpr (S == Step::Fused) return std::fma(x, y, sum);
    return sum + product(x, y);
}

/** @brief The defining loop: one output, one activation row. */
template <Weight W, Step S>
inline float scalarDot(const float *a, const std::uint8_t *w, int k) noexcept
{
    float acc = 0.0f;
    if constexpr (W == Weight::Q8_0)
        for (int block = 0; block < k / kQ8BlockValues; ++block, w += kQ8BlockBytes, a += kQ8BlockValues)
        {
            std::uint16_t scale;
            std::memcpy(&scale, w, sizeof(scale));
            float partial = 0.0f;
            for (int i = 0; i < kQ8BlockValues; ++i)
                partial = advance<S>(static_cast<float>(static_cast<std::int8_t>(w[2 + i])), a[i], partial);
            acc = advance<S>(fp16_to_fp32(scale), partial, acc);
        }
    else
        for (int i = 0; i < k; ++i)
        {
            float value;
            if constexpr (W == Weight::FP32) std::memcpy(&value, w + static_cast<std::size_t>(i) * 4, 4);
            else
            {
                std::uint16_t bits;
                std::memcpy(&bits, w + static_cast<std::size_t>(i) * 2, 2);
                value = W == Weight::BF16 ? simd::bf16_to_fp32(bits) : fp16_to_fp32(bits);
            }
            acc = advance<S>(a[i], value, acc);
        }
    return acc;
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
/** @brief Sixteen outputs. */
struct AVX512
{
    using F = __m512;
    using I = __m512i;
    static constexpr int lanes = 16;
    static constexpr int groupBytes = 64; ///< Weight bytes per row and transposed step.

    static F zero() noexcept { return _mm512_setzero_ps(); }
    static F product(F x, F y) noexcept
    {
        F result = _mm512_mul_ps(x, y);
        __asm__("" : "+v"(result));
        return result;
    }
    template <Step S>
    static F advance(F x, F y, F sum) noexcept
    {
        if constexpr (S == Step::Fused) return _mm512_fmadd_ps(x, y, sum);
        return _mm512_add_ps(sum, product(x, y));
    }
    static F load(const float *x) noexcept { return _mm512_loadu_ps(x); }
    static F broadcast(const float *x) noexcept { return _mm512_set1_ps(*x); }
    static void store(float *out, F x) noexcept { _mm512_storeu_ps(out, x); }
    static F asFloat(I x) noexcept { return _mm512_castsi512_ps(x); }

    /** @brief Two 16-bit values per 32-bit lane: the earlier one is in the low half. */
    static F bf16Low(I x) noexcept { return asFloat(_mm512_slli_epi32(x, 16)); }
    static F bf16High(I x) noexcept { return asFloat(_mm512_and_si512(x, _mm512_set1_epi32(static_cast<int>(0xffff0000u)))); }
    static F fp16Low(I x) noexcept { return _mm512_cvtph_ps(_mm512_cvtepi32_epi16(x)); }
    static F fp16High(I x) noexcept { return _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(x, 16))); }
    /** @brief Byte @p B of every 32-bit lane, as a signed integer value. */
    template <int B>
    static F signedByte(I x) noexcept
    {
        if constexpr (B < 3) x = _mm512_slli_epi32(x, 24 - 8 * B);
        return _mm512_cvtepi32_ps(_mm512_srai_epi32(x, 24));
    }
    static F halves(const std::uint16_t *x) noexcept
    { return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(x))); }

    /** @brief Transpose sixteen 32-bit values of sixteen rows; t[i] holds value i of every row. */
    static void transpose(const std::uint8_t *const *row, std::size_t offset, I (&t)[16]) noexcept
    {
        I u[16];
        for (int g = 0; g < 4; ++g)
        {
            const I r0 = _mm512_loadu_si512(row[4 * g] + offset), r1 = _mm512_loadu_si512(row[4 * g + 1] + offset);
            const I r2 = _mm512_loadu_si512(row[4 * g + 2] + offset), r3 = _mm512_loadu_si512(row[4 * g + 3] + offset);
            fourRows(r0, r1, r2, r3, u + 4 * g);
        }
        for (int c = 0; c < 4; ++c)
        {
            const I a = _mm512_shuffle_i32x4(u[c], u[4 + c], 0x88), b = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0x88);
            const I d = _mm512_shuffle_i32x4(u[c], u[4 + c], 0xdd), e = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0xdd);
            t[c] = _mm512_shuffle_i32x4(a, b, 0x88);
            t[8 + c] = _mm512_shuffle_i32x4(a, b, 0xdd);
            t[4 + c] = _mm512_shuffle_i32x4(d, e, 0x88);
            t[12 + c] = _mm512_shuffle_i32x4(d, e, 0xdd);
        }
    }

    /** @brief Transpose the eight 32-bit groups of one Q8_0 block of sixteen rows. */
    static void transposeBlock(const std::uint8_t *const *row, std::size_t offset, I (&t)[8]) noexcept
    {
        const auto pair = [&](int j) {
            const auto half = [&](int r) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row[r] + offset)); };
            return _mm512_inserti64x4(_mm512_castsi256_si512(half(j)), half(j + 4), 1);
        };
        I u[8];
        fourRows(pair(0), pair(1), pair(2), pair(3), u);
        fourRows(pair(8), pair(9), pair(10), pair(11), u + 4);
        for (int c = 0; c < 4; ++c)
        {
            t[c] = _mm512_shuffle_i32x4(u[c], u[4 + c], 0x88);
            t[4 + c] = _mm512_shuffle_i32x4(u[c], u[4 + c], 0xdd);
        }
    }

private:
    /** @brief Within each 128-bit lane, turn four rows of four values into four columns. */
    static void fourRows(I r0, I r1, I r2, I r3, I *u) noexcept
    {
        const I a = _mm512_unpacklo_epi32(r0, r1), b = _mm512_unpackhi_epi32(r0, r1);
        const I c = _mm512_unpacklo_epi32(r2, r3), d = _mm512_unpackhi_epi32(r2, r3);
        u[0] = _mm512_unpacklo_epi64(a, c);
        u[1] = _mm512_unpackhi_epi64(a, c);
        u[2] = _mm512_unpacklo_epi64(b, d);
        u[3] = _mm512_unpackhi_epi64(b, d);
    }
};
#endif

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
/** @brief Eight outputs. */
struct AVX2
{
    using F = __m256;
    using I = __m256i;
    static constexpr int lanes = 8;
    static constexpr int groupBytes = 32;

    static F zero() noexcept { return _mm256_setzero_ps(); }
    static F product(F x, F y) noexcept
    {
        F result = _mm256_mul_ps(x, y);
        __asm__("" : "+x"(result));
        return result;
    }
    template <Step S>
    static F advance(F x, F y, F sum) noexcept
    {
        if constexpr (S == Step::Fused) return _mm256_fmadd_ps(x, y, sum);
        return _mm256_add_ps(sum, product(x, y));
    }
    static F load(const float *x) noexcept { return _mm256_loadu_ps(x); }
    static F broadcast(const float *x) noexcept { return _mm256_broadcast_ss(x); }
    static void store(float *out, F x) noexcept { _mm256_storeu_ps(out, x); }
    static F asFloat(I x) noexcept { return _mm256_castsi256_ps(x); }

    static F bf16Low(I x) noexcept { return asFloat(_mm256_slli_epi32(x, 16)); }
    static F bf16High(I x) noexcept { return asFloat(_mm256_and_si256(x, _mm256_set1_epi32(static_cast<int>(0xffff0000u)))); }
    static F fp16Low(I x) noexcept { return narrow(_mm256_and_si256(x, _mm256_set1_epi32(0xffff))); }
    static F fp16High(I x) noexcept { return narrow(_mm256_srli_epi32(x, 16)); }
    template <int B>
    static F signedByte(I x) noexcept
    {
        if constexpr (B < 3) x = _mm256_slli_epi32(x, 24 - 8 * B);
        return _mm256_cvtepi32_ps(_mm256_srai_epi32(x, 24));
    }
    static F halves(const std::uint16_t *x) noexcept
    { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(x))); }

    /** @brief Transpose eight 32-bit values of eight rows. */
    static void transpose(const std::uint8_t *const *row, std::size_t offset, I (&t)[8]) noexcept
    {
        I u[8];
        for (int g = 0; g < 2; ++g)
        {
            const auto load = [&](int r) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(row[4 * g + r] + offset)); };
            const I r0 = load(0), r1 = load(1), r2 = load(2), r3 = load(3);
            const I a = _mm256_unpacklo_epi32(r0, r1), b = _mm256_unpackhi_epi32(r0, r1);
            const I c = _mm256_unpacklo_epi32(r2, r3), d = _mm256_unpackhi_epi32(r2, r3);
            u[4 * g] = _mm256_unpacklo_epi64(a, c);
            u[4 * g + 1] = _mm256_unpackhi_epi64(a, c);
            u[4 * g + 2] = _mm256_unpacklo_epi64(b, d);
            u[4 * g + 3] = _mm256_unpackhi_epi64(b, d);
        }
        for (int c = 0; c < 4; ++c)
        {
            t[c] = _mm256_permute2x128_si256(u[c], u[4 + c], 0x20);
            t[4 + c] = _mm256_permute2x128_si256(u[c], u[4 + c], 0x31);
        }
    }
    static void transposeBlock(const std::uint8_t *const *row, std::size_t offset, I (&t)[8]) noexcept { transpose(row, offset, t); }

private:
    static F narrow(I x) noexcept
    {
        const I packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(x, x), 0xd8);
        return _mm256_cvtph_ps(_mm256_castsi256_si128(packed));
    }
};
#endif

/** @brief One element at a time, with the interface of the vector lanes. */
struct Scalar
{
    using F = float;
    static constexpr int lanes = 1;
    static F zero() noexcept { return 0.0f; }
    static F load(const float *x) noexcept { return *x; }
    static F broadcast(const float *x) noexcept { return *x; }
    static void store(float *out, F x) noexcept { *out = x; }
    static F product(F x, F y) noexcept { return detail::product(x, y); }
    template <Step S>
    static F advance(F x, F y, F sum) noexcept { return detail::advance<S>(x, y, sum); }
};

/** @brief Run @p body with the widest admitted lanes and finish the remaining elements one by one. */
template <class Body>
inline void forLanes(ISALevel isa, Body body) noexcept
{
    int d = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (isa >= ISALevel::AVX512) d = body(AVX512{}, d);
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (isa >= ISALevel::AVX2) d = body(AVX2{}, d);
#endif
    (void)isa;
    (void)body(Scalar{}, d);
}

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
/** @brief One chain per lane and activation row, over the same transposed weights. */
template <class V, Weight W, Step S, int Rows>
inline void vectorDot(const float *a, std::size_t aStride, const std::uint8_t *w, std::size_t wStride, int columns,
    int k, float *out, std::size_t outStride) noexcept
{
    // Lanes without an output read the last live row; their results are never stored.
    const std::uint8_t *row[V::lanes];
    for (int j = 0; j < V::lanes; ++j) row[j] = w + static_cast<std::size_t>(std::min(j, columns - 1)) * wStride;
    typename V::F acc[Rows];
    for (auto &x : acc) x = V::zero();
    if constexpr (W == Weight::Q8_0)
    {
        for (int block = 0; block < k / kQ8BlockValues; ++block)
        {
            const auto offset = static_cast<std::size_t>(block) * kQ8BlockBytes;
            const float *x = a + static_cast<std::size_t>(block) * kQ8BlockValues;
            std::uint16_t scales[V::lanes];
            for (int j = 0; j < V::lanes; ++j)
            {
                std::memcpy(scales + j, row[j] + offset, 2);
                _mm_prefetch(reinterpret_cast<const char *>(row[j] + offset + 512), _MM_HINT_T0);
            }
            typename V::I t[8];
            V::transposeBlock(row, offset + 2, t);
            typename V::F partial[Rows];
            for (auto &p : partial) p = V::zero();
            const auto step = [&](typename V::F value, int i) {
                for (int r = 0; r < Rows; ++r) partial[r] = V::template advance<S>(value, V::broadcast(x + r * aStride + i), partial[r]);
            };
            for (int g = 0; g < 8; ++g)
            {
                step(V::template signedByte<0>(t[g]), 4 * g);
                step(V::template signedByte<1>(t[g]), 4 * g + 1);
                step(V::template signedByte<2>(t[g]), 4 * g + 2);
                step(V::template signedByte<3>(t[g]), 4 * g + 3);
            }
            const auto scale = V::halves(scales);
            for (int r = 0; r < Rows; ++r) acc[r] = V::template advance<S>(scale, partial[r], acc[r]);
        }
    }
    else
    {
        constexpr int bytes = W == Weight::FP32 ? 4 : 2;
        constexpr int values = V::groupBytes / bytes;
        const auto steps = [&](const std::uint8_t *const *from, std::size_t offset, const float *x, int live) {
            typename V::I t[V::lanes];
            V::transpose(from, offset, t);
            const auto step = [&](typename V::F value, int i) {
                for (int r = 0; r < Rows; ++r) acc[r] = V::template advance<S>(V::broadcast(x + r * aStride + i), value, acc[r]);
            };
            if constexpr (W == Weight::FP32)
                for (int i = 0; i < live; ++i) step(V::asFloat(t[i]), i);
            else
                for (int i = 0; i < live; i += 2)
                {
                    step(W == Weight::BF16 ? V::bf16Low(t[i / 2]) : V::fp16Low(t[i / 2]), i);
                    if (i + 1 < live) step(W == Weight::BF16 ? V::bf16High(t[i / 2]) : V::fp16High(t[i / 2]), i + 1);
                }
        };
        const int whole = k - k % values;
        for (int i = 0; i < whole; i += values)
        {
            const auto offset = static_cast<std::size_t>(i) * bytes;
            for (int j = 0; j < V::lanes; ++j)
                _mm_prefetch(reinterpret_cast<const char *>(row[j] + offset + 512), _MM_HINT_T0);
            steps(row, offset, a + i, values);
        }
        if (const int rest = k - whole)
        {
            // The last partial group may end at the end of the tensor. Read it from a zero-filled copy.
            alignas(64) std::uint8_t tail[V::lanes][V::groupBytes] = {};
            const std::uint8_t *from[V::lanes];
            for (int j = 0; j < V::lanes; ++j)
            {
                std::memcpy(tail[j], row[j] + static_cast<std::size_t>(whole) * bytes, static_cast<std::size_t>(rest) * bytes);
                from[j] = tail[j];
            }
            steps(from, 0, a + whole, rest);
        }
    }
    for (int r = 0; r < Rows; ++r)
    {
        float lane[V::lanes];
        V::store(lane, acc[r]);
        std::memcpy(out + r * outStride, lane, static_cast<std::size_t>(columns) * sizeof(float));
    }
}

/** @brief Run @p rows > V_Band by unpacking each weight group once into L1d and reusing across all rows (0-ULP). */
template <class V, Weight W, Step S>
inline void vectorDotBatched(const float *a, std::size_t aStride, int rows, const std::uint8_t *w, std::size_t wStride,
    int columns, int k, float *out, std::size_t outStride) noexcept
{
    constexpr int kSuperTileRows = 64;
    constexpr int kRegBand = (V::lanes >= 16) ? 8 : 4;

    const std::uint8_t *row[V::lanes];
    for (int j = 0; j < V::lanes; ++j) row[j] = w + static_cast<std::size_t>(std::min(j, columns - 1)) * wStride;

    for (int rBase = 0; rBase < rows; rBase += kSuperTileRows)
    {
        const int tileRows = std::min(kSuperTileRows, rows - rBase);
        const float *aBase = a + static_cast<std::size_t>(rBase) * aStride;
        float *outBase = out + static_cast<std::size_t>(rBase) * outStride;

        alignas(64) float accBuf[kSuperTileRows][V::lanes];
        for (int r = 0; r < tileRows; ++r) V::store(accBuf[r], V::zero());

        if constexpr (W == Weight::Q8_0)
        {
            alignas(64) float wf[kQ8BlockValues][V::lanes];
            for (int block = 0; block < k / kQ8BlockValues; ++block)
            {
                const auto offset = static_cast<std::size_t>(block) * kQ8BlockBytes;
                std::uint16_t scales[V::lanes];
                for (int j = 0; j < V::lanes; ++j)
                {
                    std::memcpy(scales + j, row[j] + offset, 2);
                    _mm_prefetch(reinterpret_cast<const char *>(row[j] + offset + 512), _MM_HINT_T0);
                }
                typename V::I t[8];
                V::transposeBlock(row, offset + 2, t);
                for (int g = 0; g < 8; ++g)
                {
                    V::store(wf[4 * g + 0], V::template signedByte<0>(t[g]));
                    V::store(wf[4 * g + 1], V::template signedByte<1>(t[g]));
                    V::store(wf[4 * g + 2], V::template signedByte<2>(t[g]));
                    V::store(wf[4 * g + 3], V::template signedByte<3>(t[g]));
                }
                const auto scale = V::halves(scales);
                const float *xBlock = aBase + static_cast<std::size_t>(block) * kQ8BlockValues;

                const auto runBand = [&]<int Band>(int rOff) {
                    typename V::F partial[Band];
                    for (int r = 0; r < Band; ++r) partial[r] = V::zero();
                    const float *x = xBlock + static_cast<std::size_t>(rOff) * aStride;
                    for (int i = 0; i < kQ8BlockValues; ++i)
                    {
                        const auto wv = V::load(wf[i]);
                        for (int r = 0; r < Band; ++r)
                            partial[r] = V::template advance<S>(wv, V::broadcast(x + static_cast<std::size_t>(r) * aStride + i), partial[r]);
                    }
                    for (int r = 0; r < Band; ++r)
                    {
                        const auto acc = V::template advance<S>(scale, partial[r], V::load(accBuf[rOff + r]));
                        V::store(accBuf[rOff + r], acc);
                    }
                };

                int r = 0;
                for (; r + kRegBand <= tileRows; r += kRegBand) runBand.template operator()<kRegBand>(r);
                const int rem = tileRows - r;
                if constexpr (kRegBand == 8)
                {
                    if (rem >= 4) { runBand.template operator()<4>(r); r += 4; }
                }
                switch (tileRows - r)
                {
                case 3: runBand.template operator()<3>(r); break;
                case 2: runBand.template operator()<2>(r); break;
                case 1: runBand.template operator()<1>(r); break;
                default: break;
                }
            }
        }
        else
        {
            constexpr int bytes = W == Weight::FP32 ? 4 : 2;
            constexpr int values = V::groupBytes / bytes;
            alignas(64) float wf[values][V::lanes];

            const auto processGroup = [&](const std::uint8_t *const *from, std::size_t offset, int kOff, int live) {
                typename V::I t[V::lanes];
                V::transpose(from, offset, t);
                if constexpr (W == Weight::FP32)
                {
                    for (int i = 0; i < live; ++i) V::store(wf[i], V::asFloat(t[i]));
                }
                else
                {
                    for (int i = 0; i < live; i += 2)
                    {
                        V::store(wf[i], W == Weight::BF16 ? V::bf16Low(t[i / 2]) : V::fp16Low(t[i / 2]));
                        if (i + 1 < live)
                            V::store(wf[i + 1], W == Weight::BF16 ? V::bf16High(t[i / 2]) : V::fp16High(t[i / 2]));
                    }
                }

                const float *xGroup = aBase + kOff;
                const auto runBand = [&]<int Band>(int rOff) {
                    typename V::F acc[Band];
                    for (int r = 0; r < Band; ++r) acc[r] = V::load(accBuf[rOff + r]);
                    const float *x = xGroup + static_cast<std::size_t>(rOff) * aStride;
                    for (int i = 0; i < live; ++i)
                    {
                        const auto wv = V::load(wf[i]);
                        for (int r = 0; r < Band; ++r)
                            acc[r] = V::template advance<S>(V::broadcast(x + static_cast<std::size_t>(r) * aStride + i), wv, acc[r]);
                    }
                    for (int r = 0; r < Band; ++r) V::store(accBuf[rOff + r], acc[r]);
                };

                int r = 0;
                for (; r + kRegBand <= tileRows; r += kRegBand) runBand.template operator()<kRegBand>(r);
                const int rem = tileRows - r;
                if constexpr (kRegBand == 8)
                {
                    if (rem >= 4) { runBand.template operator()<4>(r); r += 4; }
                }
                switch (tileRows - r)
                {
                case 3: runBand.template operator()<3>(r); break;
                case 2: runBand.template operator()<2>(r); break;
                case 1: runBand.template operator()<1>(r); break;
                default: break;
                }
            };

            const int whole = k - k % values;
            for (int i = 0; i < whole; i += values)
            {
                const auto offset = static_cast<std::size_t>(i) * bytes;
                for (int j = 0; j < V::lanes; ++j)
                    _mm_prefetch(reinterpret_cast<const char *>(row[j] + offset + 512), _MM_HINT_T0);
                processGroup(row, offset, i, values);
            }
            if (const int rest = k - whole)
            {
                alignas(64) std::uint8_t tail[V::lanes][V::groupBytes] = {};
                const std::uint8_t *from[V::lanes];
                for (int j = 0; j < V::lanes; ++j)
                {
                    std::memcpy(tail[j], row[j] + static_cast<std::size_t>(whole) * bytes, static_cast<std::size_t>(rest) * bytes);
                    from[j] = tail[j];
                }
                processGroup(from, 0, whole, rest);
            }
        }

        for (int r = 0; r < tileRows; ++r)
            std::memcpy(outBase + static_cast<std::size_t>(r) * outStride, accBuf[r], static_cast<std::size_t>(columns) * sizeof(float));
    }
}

template <class V, Weight W, Step S>
inline void rowTile(const float *a, std::size_t aStride, int rows, const std::uint8_t *w, std::size_t wStride,
    int columns, int k, float *out, std::size_t outStride) noexcept
{
    if constexpr (V::lanes < 16)
    {
        if (rows > 4)
            return vectorDotBatched<V, W, S>(a, aStride, rows, w, wStride, columns, k, out, outStride);
        switch (rows)
        {
        case 1: return vectorDot<V, W, S, 1>(a, aStride, w, wStride, columns, k, out, outStride);
        case 2: return vectorDot<V, W, S, 2>(a, aStride, w, wStride, columns, k, out, outStride);
        case 3: return vectorDot<V, W, S, 3>(a, aStride, w, wStride, columns, k, out, outStride);
        default: return vectorDot<V, W, S, 4>(a, aStride, w, wStride, columns, k, out, outStride);
        }
    }
    if (rows > 8)
        return vectorDotBatched<V, W, S>(a, aStride, rows, w, wStride, columns, k, out, outStride);
    switch (rows)
    {
    case 1: return vectorDot<V, W, S, 1>(a, aStride, w, wStride, columns, k, out, outStride);
    case 2: return vectorDot<V, W, S, 2>(a, aStride, w, wStride, columns, k, out, outStride);
    case 3: return vectorDot<V, W, S, 3>(a, aStride, w, wStride, columns, k, out, outStride);
    case 4: return vectorDot<V, W, S, 4>(a, aStride, w, wStride, columns, k, out, outStride);
    case 5: return vectorDot<V, W, S, 5>(a, aStride, w, wStride, columns, k, out, outStride);
    case 6: return vectorDot<V, W, S, 6>(a, aStride, w, wStride, columns, k, out, outStride);
    case 7: return vectorDot<V, W, S, 7>(a, aStride, w, wStride, columns, k, out, outStride);
    default: return vectorDot<V, W, S, 8>(a, aStride, w, wStride, columns, k, out, outStride);
    }
}
#endif
} // namespace detail

/**
 * @brief Compute `out[r][j] = a[r] . w[j]` for one activation tile and up to lanes(isa) consecutive outputs.
 * @tparam S Rounding of every step, for Q8_0 of the block sums as well.
 * @param isa Instruction set of the caller. It chooses the speed, never the result.
 * @param a First activation row; rows are @p aStride floats apart.
 * @param rows Activation rows (>= 1); rows > 8 (AVX-512) or > 4 (AVX2) reuse each unpacked weight group in L1d.
 * @param w First weight row; rows are @p wStride bytes apart.
 * @param columns Outputs, 1 to lanes(isa).
 * @param k Length of every dot product, a multiple of 32 for Q8_0.
 * @param out Result of row r and output j at `out[r * outStride + j]`.
 */
template <Weight W, Step S>
inline void dot(ISALevel isa, const float *a, std::size_t aStride, int rows, const std::uint8_t *w, std::size_t wStride,
    int columns, int k, float *out, std::size_t outStride) noexcept
{
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (lanes(isa) == detail::AVX512::lanes)
        return detail::rowTile<detail::AVX512, W, S>(a, aStride, rows, w, wStride, columns, k, out, outStride);
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (lanes(isa) == detail::AVX2::lanes)
        return detail::rowTile<detail::AVX2, W, S>(a, aStride, rows, w, wStride, columns, k, out, outStride);
#endif
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < columns; ++j)
            out[r * outStride + j] = detail::scalarDot<W, S>(a + r * aStride, w + static_cast<std::size_t>(j) * wStride, k);
}
} // namespace llaminar2::cpu_serial_columns
