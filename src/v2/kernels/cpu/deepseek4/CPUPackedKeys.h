/**
 * @file CPUPackedKeys.h
 * @brief Attention and index scores over tiles of packed keys, each with the bits of the one-key loop.
 *
 * Decode fixes every rounding: a dot product is a serial chain over ascending channels, and softmax folds the keys of a
 * head one after the other. A loop over one key therefore waits for one addition per channel. Chains of different keys
 * do not depend on each other, though. Here every vector lane owns one key and runs exactly its chain, and one decoded
 * tile serves all heads of a task. Softmax keeps its order; only its value sums, which are independent per channel, use
 * vectors. No result depends on the instruction set, the tile size or the number of workers.
 */
#pragma once

#include "kernels/cpu/gemm/CPUSerialColumnDot.h"
#include "kernels/deepseek4/DeepSeekV4KVFormat.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace llaminar2::deepseek4::cpu_keys
{
/** @brief Keys of one tile: the lanes of the widest vector. */
inline constexpr int kTileKeys = cpu_serial_columns::kMaxLanes;
/** @brief Most heads that share the decoded keys of one task. */
inline constexpr int kTaskHeads = 16;

/** @brief Values of one tile in channel order: one vector holds the same channel of every key. */
struct alignas(64) KeyTile
{
    float channel[kMaxHeadDim][kTileKeys];
};

/** @brief Unscaled index keys of one tile in channel order, and the scale of each block of channels. */
struct alignas(64) IndexTile
{
    float channel[kMaxHeadDim][kTileKeys];
    float scale[kMaxHeadDim / kFP4BlockSize][kTileKeys];
};

namespace detail
{
namespace columns = cpu_serial_columns;
using columns::Step;
using columns::detail::Scalar;

/** @brief qat::reluBits of every lane: the sign bit alone decides. */
inline float relu(float x) noexcept { return qat::reluBits(x); }
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
inline __m256 relu(__m256 x) noexcept
{ return _mm256_andnot_ps(_mm256_castsi256_ps(_mm256_srai_epi32(_mm256_castps_si256(x), 31)), x); }
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
inline __m512 relu(__m512 x) noexcept
{ return _mm512_castsi512_ps(_mm512_andnot_si512(_mm512_srai_epi32(_mm512_castps_si512(x), 31), _mm512_castps_si512(x))); }
#endif

/** @brief Call @p body with the lanes that @p isa admits. */
template <class Body>
inline void withLanes(ISALevel isa, Body body) noexcept
{
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (isa >= ISALevel::AVX512) return body(columns::detail::AVX512{});
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (isa >= ISALevel::AVX2) return body(columns::detail::AVX2{});
#endif
    (void)isa;
    body(Scalar{});
}

/** @brief One chain per head and key: `sum = sum + round(query * key)` over ascending channels. */
template <class L, int Heads>
inline void dots(const float *query, int dim, const KeyTile &tile, int count, float (*out)[kTileKeys]) noexcept
{
    for (int first = 0; first < count; first += L::lanes)
    {
        typename L::F sum[Heads];
        for (auto &s : sum) s = L::zero();
        for (int c = 0; c < dim; ++c)
        {
            const auto key = L::load(tile.channel[c] + first);
            for (int h = 0; h < Heads; ++h)
                sum[h] = L::template advance<Step::Separate>(L::broadcast(query + static_cast<std::size_t>(h) * dim + c), key, sum[h]);
        }
        for (int h = 0; h < Heads; ++h) L::store(out[h] + first, sum[h]);
    }
}

/** @brief qat::indexerDot of @p Heads heads for one vector of keys. @p Blocks chains per head run side by side. */
template <class L, int Heads, int Blocks>
inline void indexDots(const float *query, int dim, const IndexTile &tile, int first, typename L::F (&dot)[Heads]) noexcept
{
    for (auto &d : dot) d = L::zero();
    for (int base = 0; base < dim / kFP4BlockSize; base += Blocks)
    {
        typename L::F partial[Heads][Blocks];
        for (auto &head : partial)
            for (auto &p : head) p = L::zero();
        for (int i = 0; i < kFP4BlockSize; ++i)
            for (int b = 0; b < Blocks; ++b)
            {
                const int c = (base + b) * kFP4BlockSize + i;
                const auto key = L::load(tile.channel[c] + first);
                for (int h = 0; h < Heads; ++h)
                    partial[h][b] = L::template advance<Step::Fused>(L::broadcast(query + static_cast<std::size_t>(h) * dim + c), key, partial[h][b]);
            }
        for (int b = 0; b < Blocks; ++b)
        {
            const auto scale = L::load(tile.scale[base + b] + first);
            for (int h = 0; h < Heads; ++h) dot[h] = L::template advance<Step::Fused>(partial[h][b], scale, dot[h]);
        }
    }
}

/** @brief Fold the heads of one vector of keys in ascending order: qat::indexerAccumulate. */
template <class L, int Blocks>
inline void indexScores(const float *query, const float *weights, int heads, float weightScale, int dim, const IndexTile &tile,
    int first, float *out) noexcept
{
    auto score = L::zero();
    const auto fold = [&]<int Heads>(int h, std::integral_constant<int, Heads>) {
        typename L::F dot[Heads];
        indexDots<L, Heads, Blocks>(query + static_cast<std::size_t>(h) * dim, dim, tile, first, dot);
        for (int i = 0; i < Heads; ++i)
        {
            const float weight = columns::detail::product(weights[h + i], weightScale);
            score = L::template advance<Step::Fused>(relu(dot[i]), L::broadcast(&weight), score);
        }
    };
    int h = 0;
    for (; h + 2 <= heads; h += 2) fold(h, std::integral_constant<int, 2>{});
    if (h < heads) fold(h, std::integral_constant<int, 1>{});
    L::store(out, score);
}
} // namespace detail

/** @return FP32 values of the 256 E4M3 codes. */
inline const float *e4m3Values()
{
    static const auto table = [] {
        std::array<float, 256> values{};
        for (int code = 0; code < 256; ++code) values[code] = qat::decodeE4M3(static_cast<std::uint8_t>(code));
        return values;
    }();
    return table.data();
}

/**
 * @brief Decode one KV record: qat::decodeKVChannel of every channel.
 * @param isa Widest instruction set to use.
 * @param format Record layout.
 * @param entry [format.entryBytes()] packed record.
 * @param out [format.headDim] FP32 values.
 */
inline void decode(ISALevel isa, const PackedKVEntryFormat &format, const std::uint8_t *entry, float *out) noexcept
{
    const auto scaleOf = [&](int block) { return qat::exp2i(static_cast<int>(entry[format.scaleOffset() + block]) - 127); };
    const std::uint8_t *rope = entry + format.ropeOffset();
    float *tail = out + format.nopeDim();
    int c = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (isa >= ISALevel::AVX512)
    {
        // A normal code is its seven low bits at FP32's exponent position, rebased. Codes below 8 are multiples of 2^-9.
        const __m512i bias = _mm512_set1_epi32(120 << 23);
        const __m512 grid = _mm512_set1_ps(0.001953125f);
        for (int b = 0; b < format.scaleCount(); ++b)
        {
            const __m512 scale = _mm512_set1_ps(scaleOf(b));
            for (int i = b * kFP8BlockSize; i < (b + 1) * kFP8BlockSize; i += 16)
            {
                const __m512i code = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(entry + i)));
                const __m512i low = _mm512_and_si512(code, _mm512_set1_epi32(0x7f));
                const __m512 normal = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(low, 20), bias));
                const __m512 magnitude = _mm512_mask_mul_ps(normal, _mm512_cmplt_epi32_mask(low, _mm512_set1_epi32(8)), _mm512_cvtepi32_ps(low), grid);
                const __m512i sign = _mm512_slli_epi32(_mm512_and_si512(code, _mm512_set1_epi32(0x80)), 24);
                const __m512 value = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(magnitude), sign));
                _mm512_storeu_ps(out + i, _mm512_mul_ps(value, scale));
            }
        }
        for (; c + 16 <= format.ropeDim; c += 16)
        {
            const auto half = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(rope + 2 * c));
            _mm512_storeu_si512(tail + c, _mm512_slli_epi32(_mm512_cvtepu16_epi32(half), 16));
        }
    }
    else
#endif
#if defined(__AVX2__)
    if (isa >= ISALevel::AVX2)
    {
        const __m256i bias = _mm256_set1_epi32(120 << 23);
        const __m256 grid = _mm256_set1_ps(0.001953125f);
        const __m256i mask7f = _mm256_set1_epi32(0x7f);
        const __m256i mask80 = _mm256_set1_epi32(0x80);
        const __m256i eight = _mm256_set1_epi32(8);
        for (int b = 0; b < format.scaleCount(); ++b)
        {
            const __m256 scale = _mm256_set1_ps(scaleOf(b));
            for (int i = b * kFP8BlockSize; i < (b + 1) * kFP8BlockSize; i += 8)
            {
                const __m256i code = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(entry + i)));
                const __m256i low = _mm256_and_si256(code, mask7f);
                const __m256 normal = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(low, 20), bias));
                const __m256 subnorm = _mm256_mul_ps(_mm256_cvtepi32_ps(low), grid);
                const __m256 is_sub = _mm256_castsi256_ps(_mm256_cmpgt_epi32(eight, low));
                const __m256 magnitude = _mm256_blendv_ps(normal, subnorm, is_sub);
                const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(code, mask80), 24);
                const __m256 value = _mm256_castsi256_ps(_mm256_or_si256(_mm256_castps_si256(magnitude), sign));
                _mm256_storeu_ps(out + i, _mm256_mul_ps(value, scale));
            }
        }
        for (; c + 8 <= format.ropeDim; c += 8)
        {
            const __m128i half = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rope + 2 * c));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(tail + c), _mm256_slli_epi32(_mm256_cvtepu16_epi32(half), 16));
        }
    }
    else
#endif
    {
        const float *table = e4m3Values();
        for (int b = 0; b < format.scaleCount(); ++b)
        {
            const float scale = scaleOf(b);
            for (int i = b * kFP8BlockSize; i < (b + 1) * kFP8BlockSize; ++i) out[i] = table[entry[i]] * scale;
        }
    }
    (void)isa;
    for (; c < format.ropeDim; ++c) tail[c] = qat::decodeBF16(static_cast<std::uint16_t>(rope[2 * c] | (rope[2 * c + 1] << 8)));
}

/**
 * @brief Turn @p count keys into channel order. Lanes without a key repeat the last one; nobody reads their results.
 * @param keys [count] pointers to @p dim values.
 */
inline void gather(ISALevel isa, const float *const *keys, int count, int dim, KeyTile &tile) noexcept
{
    const std::uint8_t *row[kTileKeys];
    for (int k = 0; k < kTileKeys; ++k) row[k] = reinterpret_cast<const std::uint8_t *>(keys[std::min(k, count - 1)]);
    int c = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (isa >= ISALevel::AVX512)
        for (; c + 16 <= dim; c += 16)
        {
            __m512i t[16];
            detail::columns::detail::AVX512::transpose(row, static_cast<std::size_t>(c) * sizeof(float), t);
            for (int i = 0; i < 16; ++i) _mm512_store_si512(tile.channel[c + i], t[i]);
        }
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (isa >= ISALevel::AVX2)
        for (; c + 8 <= dim; c += 8)
            for (int half = 0; half < kTileKeys; half += 8)
            {
                __m256i t[8];
                detail::columns::detail::AVX2::transpose(row + half, static_cast<std::size_t>(c) * sizeof(float), t);
                for (int i = 0; i < 8; ++i) _mm256_store_si256(reinterpret_cast<__m256i *>(tile.channel[c + i] + half), t[i]);
            }
#endif
    (void)isa;
    for (; c < dim; ++c)
        for (int k = 0; k < kTileKeys; ++k) tile.channel[c][k] = keys[std::min(k, count - 1)][c];
}

/**
 * @brief Decode @p count MXFP4 index keys into channel order. Lanes without a key repeat the last one.
 * @param entries [count] pointers to packed records.
 */
inline void gather(ISALevel isa, const PackedIndexerKeyFormat &format, const std::uint8_t *const *entries, int count, IndexTile &tile) noexcept
{
    const std::uint8_t *row[kTileKeys];
    for (int k = 0; k < kTileKeys; ++k) row[k] = entries[std::min(k, count - 1)];
    int c = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (isa >= ISALevel::AVX512)
    {
        alignas(64) float codes[16];
        for (int code = 0; code < 16; ++code) codes[code] = qat::decodeE2M1(static_cast<std::uint8_t>(code));
        const __m512 table = _mm512_load_ps(codes);
        for (; c + 128 <= format.headDim; c += 128)
        {
            __m512i t[16];
            detail::columns::detail::AVX512::transpose(row, static_cast<std::size_t>(c) / 2, t);
            // Eight nibbles per 32-bit lane, the first channel in the lowest. The permutation reads four bits of its index.
            for (int g = 0; g < 16; ++g)
                for (int i = 0; i < 8; ++i)
                    _mm512_store_ps(tile.channel[c + 8 * g + i],
                        _mm512_permutexvar_ps(_mm512_srl_epi32(t[g], _mm_cvtsi32_si128(4 * i)), table));
        }
    }
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (isa >= ISALevel::AVX2)
    {
        alignas(32) float mag_codes[8];
        for (int code = 0; code < 8; ++code) mag_codes[code] = qat::decodeE2M1(static_cast<std::uint8_t>(code));
        const __m256 mag_table = _mm256_load_ps(mag_codes);
        const __m256i mask7 = _mm256_set1_epi32(7);
        const __m256i mask8 = _mm256_set1_epi32(8);
        for (; c + 64 <= format.headDim; c += 64)
        {
            for (int half = 0; half < kTileKeys; half += 8)
            {
                __m256i t[8];
                detail::columns::detail::AVX2::transpose(row + half, static_cast<std::size_t>(c) / 2, t);
                for (int g = 0; g < 8; ++g)
                {
                    __m256i w = t[g];
                    for (int i = 0; i < 8; ++i)
                    {
                        const __m256 mag = _mm256_permutevar8x32_ps(mag_table, _mm256_and_si256(w, mask7));
                        const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(w, mask8), 28);
                        _mm256_store_ps(tile.channel[c + 8 * g + i] + half,
                            _mm256_castsi256_ps(_mm256_or_si256(_mm256_castps_si256(mag), sign)));
                        w = _mm256_srli_epi32(w, 4);
                    }
                }
            }
        }
    }
#endif
    (void)isa;
    for (; c < format.headDim; ++c)
        for (int k = 0; k < kTileKeys; ++k)
            tile.channel[c][k] = qat::decodeE2M1(static_cast<std::uint8_t>((row[k][c / 2] >> (4 * (c % 2))) & 0xFu));
    for (int b = 0; b < format.scaleCount(); ++b)
        for (int k = 0; k < kTileKeys; ++k)
            tile.scale[b][k] = qat::exp2i(static_cast<int>(row[k][format.scaleOffset() + b]) - 127);
}

/**
 * @brief Dot products of several heads with one tile.
 * @param query [heads, dim] query values.
 * @param out [heads, kTileKeys] results; only the first @p count of a head are defined.
 */
inline void dots(ISALevel isa, const float *query, int heads, int dim, const KeyTile &tile, int count, float (*out)[kTileKeys]) noexcept
{
    detail::withLanes(isa, [&]<class L>(L) {
        int h = 0;
        for (; h + 4 <= heads; h += 4) detail::dots<L, 4>(query + static_cast<std::size_t>(h) * dim, dim, tile, count, out + h);
        for (; h + 2 <= heads; h += 2) detail::dots<L, 2>(query + static_cast<std::size_t>(h) * dim, dim, tile, count, out + h);
        if (h < heads) detail::dots<L, 1>(query + static_cast<std::size_t>(h) * dim, dim, tile, count, out + h);
    });
}

/**
 * @brief Index scores of one tile for one query row.
 * @param query [heads, dim] rotated FP4-QAT queries.
 * @param weights [heads] head weights.
 * @param dim Channels of a key, a multiple of the FP4 block.
 * @param out [count] `sum over heads of relu(dot) * round(weight * weightScale)`, fused in ascending head order.
 */
inline void scores(ISALevel isa, const float *query, const float *weights, int heads, float weightScale, int dim,
    const IndexTile &tile, int count, float *out) noexcept
{
    alignas(64) float result[kTileKeys];
    detail::withLanes(isa, [&]<class L>(L) {
        for (int first = 0; first < count; first += L::lanes)
        {
            // Four blocks of the release key are four independent chains.
            if (dim % (4 * kFP4BlockSize) == 0) detail::indexScores<L, 4>(query, weights, heads, weightScale, dim, tile, first, result + first);
            else detail::indexScores<L, 1>(query, weights, heads, weightScale, dim, tile, first, result + first);
        }
    });
    std::copy_n(result, count, out);
}

/** @brief One head's online softmax in the caller's key order, seeded with a zero-valued sink. */
class SinkFold
{
public:
    SinkFold() = default;
    /** @brief Zero the output. The sink is the first maximum, with weight one. */
    SinkFold(float *output, int dim, float scale, float sink) : out_(output), dim_(dim), scale_(scale), maximum_(sink)
    {
        std::fill_n(out_, dim_, 0.0f);
    }

    /** @brief Add the next key, given its dot product with the query. */
    void add(ISALevel isa, const float *key, float dot) noexcept
    {
        const float logit = detail::columns::detail::product(dot, scale_);
        const float top = std::max(maximum_, logit);
        const float keep = expf(maximum_ - top), weight = expf(logit - top);
        denominator_ = std::fma(denominator_, keep, weight);
        detail::columns::detail::forLanes(isa, [&]<class L>(L, int c) {
            const auto k = L::broadcast(&keep), w = L::broadcast(&weight);
            for (; c + L::lanes <= dim_; c += L::lanes)
                L::store(out_ + c, L::template advance<detail::Step::Fused>(k, L::load(out_ + c), L::product(w, L::load(key + c))));
            return c;
        });
        maximum_ = top;
    }

    /** @brief Divide by the denominator, which includes the sink. */
    void finish() noexcept
    {
        for (int c = 0; c < dim_; ++c) out_[c] /= denominator_;
    }

private:
    float *out_ = nullptr;
    int dim_ = 0;
    float scale_ = 0.0f, maximum_ = 0.0f, denominator_ = 1.0f;
};

/**
 * @brief Attend with several heads of one row to the same keys.
 * @param query [heads, dim] query values.
 * @param sinks [heads] sink logits.
 * @param heads At most kTaskHeads.
 * @param scale Factor of a dot product before softmax.
 * @param count Keys of the row.
 * @param key `key(i, buffer)` returns the values of key @c i, and may decode them into @c buffer.
 * @param output [heads, dim] normalized value sums, not yet rotated back.
 */
template <class Key>
inline void attend(ISALevel isa, const float *query, const float *sinks, int heads, int dim, float scale, int count, Key key, float *output)
{
    std::array<SinkFold, kTaskHeads> folds;
    for (int h = 0; h < heads; ++h) folds[h] = SinkFold(output + static_cast<std::size_t>(h) * dim, dim, scale, sinks[h]);
    KeyTile tile;
    alignas(64) float buffer[kTileKeys][kMaxHeadDim], dot[kTaskHeads][kTileKeys];
    for (int first = 0; first < count; first += kTileKeys)
    {
        const int keys = std::min(kTileKeys, count - first);
        const float *values[kTileKeys];
        for (int k = 0; k < keys; ++k) values[k] = key(first + k, buffer[k]);
        gather(isa, values, keys, dim, tile);
        dots(isa, query, heads, dim, tile, keys, dot);
        for (int h = 0; h < heads; ++h)
            for (int k = 0; k < keys; ++k) folds[h].add(isa, values[k], dot[h][k]);
    }
    for (int h = 0; h < heads; ++h) folds[h].finish();
}

/**
 * @brief Split @p count units per row into equal parts so that the busiest worker finishes first.
 * @param rows Rows, which are always separate tasks.
 * @param count Units of one row.
 * @param limit Most units of one part.
 * @param overhead Cost of a part beside its units, in units.
 * @return Units per part.
 */
[[nodiscard]] inline int unitsPerTask(int rows, int count, int limit, int overhead, int workers) noexcept
{
    int best = 1;
    auto least = std::numeric_limits<std::int64_t>::max();
    for (int size = 1; size <= std::min(count, limit); ++size)
    {
        const auto tasks = static_cast<std::int64_t>(rows) * ((count + size - 1) / size);
        const auto cost = (tasks + workers - 1) / workers * (size + overhead);
        if (cost < least) { least = cost; best = size; }
    }
    return best;
}

/**
 * @brief Write the best blocks of one row in ascending order: the higher score wins, the earlier block on a tie.
 * @param scores [visible] scores. They are not read if every block fits.
 * @param selected [topK] result; slots without a block are -1.
 */
inline void selectBest(const float *scores, int visible, int topK, std::int32_t *selected)
{
    const int keep = std::min(topK, visible);
    std::iota(selected, selected + keep, 0);
    std::fill(selected + keep, selected + topK, -1);
    if (visible <= keep) return;
    // The root of the heap is the worst selected block. Later blocks lose a tie, so only a higher score replaces it.
    const auto better = [scores](std::int32_t a, std::int32_t b) { return scores[a] > scores[b] || (scores[a] == scores[b] && a < b); };
    std::make_heap(selected, selected + keep, better);
    for (int block = keep; block < visible; ++block)
        if (scores[block] > scores[selected[0]])
        {
            std::pop_heap(selected, selected + keep, better);
            selected[keep - 1] = block;
            std::push_heap(selected, selected + keep, better);
        }
    std::sort(selected, selected + keep);
}
} // namespace llaminar2::deepseek4::cpu_keys
