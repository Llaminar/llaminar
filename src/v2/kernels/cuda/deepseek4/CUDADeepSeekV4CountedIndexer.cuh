/**
 * @file CUDADeepSeekV4CountedIndexer.cuh
 * @brief Rows-major IMMA scores for the resident counted prefill shortlist.
 *
 * A lane holds the complete ordered head fold for rows g and g+8, keys
 * 2t and 2t+1. Products use the same integer K32 primitive, per-block
 * scaling and increasing head order as the scalar authority. The caller
 * owns a contiguous interval of aligned key tiles; no CTA transposes or
 * exchanges partial scores. The production 64×128 geometry on Hopper
 * admits 16 rows, 128 keys and 512 threads with 188,992 B dynamic scratch.
 * Smaller physical shared-memory quotes choose shorter native tiles in
 * this same kernel. The mandatory grid fence before radix retires stores.
 */
#pragma once

#include "CountedIndexerScoreLayout.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace llaminar2::deepseek4::cuda::counted_indexer
{
namespace original = cuda_detail;

inline constexpr unsigned kMaxThreads = 512;
// The only admitted 512-thread, 188,992-B shape is the Hopper image.
// Other SMs compile the same ordered algorithm for their bounded tiles.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 900
inline constexpr unsigned kCompileThreads = 256;
#else
inline constexpr unsigned kCompileThreads = kMaxThreads;
#endif
inline constexpr unsigned kRows = 16; ///< M dimension of the IMMA.
inline constexpr unsigned kKeysPerWarp = 8; ///< N dimension of the IMMA.

/** @brief CTA-local radix storage; its lease starts after the grid score publication. */
struct alignas(16) RadixBank
{
    unsigned histogram[256], prefix, prefixMask, remaining;
    int aboveBefore[kMaxThreads], tiesBefore[kMaxThreads];
};

/** @brief Rebind the aligned staging storage after all score producers have joined. */
__device__ __forceinline__ RadixBank &radixBank(std::uint8_t *scoreShared)
{
    return *reinterpret_cast<RadixBank *>(scoreShared);
}

/** @brief Pitches recoverable from the original index shape without extending capture arguments. */
struct ScratchPitches
{
    unsigned queryStride, basisRowWords, keyWords, weightRowWords;

    __host__ __device__ static constexpr ScratchPitches from(unsigned heads, PackedIndexerKeyFormat format)
    {
        const auto stride = static_cast<unsigned>(format.headDim) + original::kIndexerQueryPad;
        return {stride, heads * static_cast<unsigned>(format.scaleCount()) + 4u, stride / 4u, heads + 1u};
    }
};

/** @brief Keep the legacy captured tile envelope, also embedded in the fixed-decode ABI. */
struct TileLayout
{
    unsigned rows{}, warps{}, queryRowWords{};

    __host__ __device__ constexpr unsigned threads() const { return warps * 32u; }
    __host__ __device__ constexpr unsigned keys() const { return warps * kKeysPerWarp; }
    __host__ __device__ constexpr std::size_t bytes(unsigned heads, PackedIndexerKeyFormat format) const
    {
        const auto pitch = ScratchPitches::from(heads, format);
        return sizeof(std::uint32_t) * (std::size_t(rows) * (queryRowWords + pitch.basisRowWords + pitch.weightRowWords) +
            std::size_t(keys()) * (pitch.keyWords + format.scaleCount()));
    }
    /** @brief Score staging and radix selection are serial users of this CTA bank. */
    [[nodiscard]] constexpr std::size_t sharedBytes(unsigned heads, PackedIndexerKeyFormat format) const
    {
        const auto scoring = bytes(heads, format);
        return scoring > sizeof(RadixBank) ? scoring : sizeof(RadixBank);
    }
};
static_assert(sizeof(TileLayout) == 3 * sizeof(unsigned));
inline constexpr TileLayout kReleaseTile{kFixedScoreGeometry.tileRows, kFixedScoreGeometry.tileWarps,
    kFixedScoreGeometry.queryRowWords};
static_assert(kReleaseTile.sharedBytes(64, PackedIndexerKeyFormat{128}) == 188992);
static_assert(TileLayout{1, 1, 32}.sharedBytes(1, PackedIndexerKeyFormat{32}) == sizeof(RadixBank));

/** @brief One shape-independent scorer, with the largest exact resident tile. */
inline TileLayout quote(const IndexerTopKArgs &args, std::size_t limit, unsigned threads)
{
    if (args.heads <= 0 || !args.format.valid())
        throw std::invalid_argument("DeepSeek-V4 rows-major scorer has invalid original index geometry");
    const auto heads = static_cast<std::size_t>(args.heads);
    const auto dim = static_cast<std::size_t>(args.format.headDim);
    if (heads > limit || dim > limit / heads)
        throw std::invalid_argument("DeepSeek-V4 rows-major scorer cannot admit a query row in its CTA budget");
    const auto pad = original::kIndexerQueryPad;
    for (unsigned rows = kRows; rows; rows /= 2u)
        for (unsigned warps = threads / 32u; warps; warps /= 2u)
        {
            const TileLayout tile{rows, warps, static_cast<unsigned>((heads * (dim + pad) + 16u) / 4u)};
            if (tile.sharedBytes(static_cast<unsigned>(heads), args.format) <= limit) return tile;
        }
    throw std::invalid_argument("DeepSeek-V4 rows-major scorer cannot admit one row and one key warp");
}

/** @brief Original query/position row and compact score row remain distinct. */
struct ScoreRows
{
    unsigned queryBase, scoreBase, count;
    struct Address { unsigned query, score; };
    __device__ __forceinline__ Address at(unsigned local) const { return {queryBase + local, scoreBase + local}; }
};

__device__ __forceinline__ ScoreRows scoreRowsForGroup(unsigned passBase, unsigned firstWithinPass,
    unsigned count)
{
    return {passBase + firstWithinPass, firstWithinPass, count};
}

__device__ __forceinline__ int visibleKeys(const IndexerTopKArgs &a, unsigned position)
{
    return min(static_cast<int>((position + 1u) / static_cast<unsigned>(a.ratio)), a.poolRows);
}

/** @brief Original ascending shortlist and smallest-ID ties at the admitted CTA width.
 * FixedWidth folds the scan stride and tile division only; the reduction order is unchanged.
 */
template<unsigned FixedWidth = 0>
__device__ __forceinline__ void publishShortlistRow(const IndexerTopKArgs &a, int r, int passRow,
    int visible, bool skipAllFitScores, unsigned scorePitch, RadixBank &bank)
{
    static_assert(FixedWidth == 0 || FixedWidth == kMaxThreads);
    const unsigned width = FixedWidth ? FixedWidth : blockDim.x;
    const auto threads = static_cast<int>(width);
    const int keep = min(a.topK, visible);
    std::int32_t *out = a.selected + static_cast<std::size_t>(r) * a.topK;
    if (skipAllFitScores && visible <= a.topK)
    {
        for (auto k = static_cast<int>(threadIdx.x); k < a.topK; k += threads) out[k] = k < keep ? k : -1;
        return;
    }
    const float *scores = a.scores + static_cast<std::size_t>(passRow) * scorePitch;
    auto &histogram = bank.histogram;
    auto &prefix = bank.prefix;
    auto &prefixMask = bank.prefixMask;
    auto &remaining = bank.remaining;
    if (threadIdx.x == 0) { prefix = 0; prefixMask = 0; remaining = static_cast<unsigned>(keep); }
    __syncthreads();
    for (int shift = 24; shift >= 0 && keep > 0; shift -= 8)
    {
        for (auto digit = threadIdx.x; digit < 256u; digit += width) histogram[digit] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < visible; b += threads)
        {
            const unsigned key = original::orderedKey(scores[b]);
            if ((key & prefixMask) == prefix) atomicAdd(&histogram[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            unsigned need = remaining;
            int digit = 255;
            for (; digit > 0; --digit)
            {
                if (histogram[digit] >= need) break;
                need -= histogram[digit];
            }
            prefix |= static_cast<unsigned>(digit) << shift;
            prefixMask |= 0xFFu << shift;
            remaining = need;
        }
        __syncthreads();
    }
    auto &aboveBefore = bank.aboveBefore;
    auto &tiesBefore = bank.tiesBefore;
    if (keep > 0)
    {
        const auto span = 1u + (static_cast<unsigned>(visible) - 1u) / width;
        const int begin = static_cast<int>(min(static_cast<unsigned>(visible), threadIdx.x * span));
        const int end = begin + min(visible - begin, static_cast<int>(span));
        int above = 0, ties = 0;
        for (int b = begin; b < end; ++b)
        {
            const unsigned key = original::orderedKey(scores[b]);
            above += key > prefix;
            ties += key == prefix;
        }
        aboveBefore[threadIdx.x] = above;
        tiesBefore[threadIdx.x] = ties;
        __syncthreads();
        if (threadIdx.x == 0)
        {
            int aboveSum = 0, tieSum = 0;
            for (unsigned t = 0; t < width; ++t)
            {
                const int nextAbove = aboveSum + aboveBefore[t], nextTies = tieSum + tiesBefore[t];
                aboveBefore[t] = aboveSum;
                tiesBefore[t] = tieSum;
                aboveSum = nextAbove;
                tieSum = nextTies;
            }
        }
        __syncthreads();
        int tie = tiesBefore[threadIdx.x];
        int at = aboveBefore[threadIdx.x] + min(tie, static_cast<int>(remaining));
        for (int b = begin; b < end; ++b)
        {
            const unsigned key = original::orderedKey(scores[b]);
            if (key > prefix)
                out[at++] = b;
            else if (key == prefix && tie++ < static_cast<int>(remaining))
                out[at++] = b;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < a.topK; i += threads)
        if (i >= keep) out[i] = -1;
}

/** @brief Stage only live query rows, keeping exact int8 values and FP32 K32 scales. */
__device__ __forceinline__ void stageRows(const IndexerTopKArgs &a, TileLayout tile, ScratchPitches pitch,
    ScoreRows owners, std::uint8_t *queryBank, unsigned *basis)
{
    const unsigned heads = a.heads, dim = a.format.headDim, blocks = a.format.scaleCount();
    const unsigned warp = threadIdx.x / 32u, lane = threadIdx.x % 32u;
    for (unsigned r = 0; r < owners.count; ++r)
    {
        const auto *query = a.query + std::size_t(owners.at(r).query) * heads * dim;
        auto *rowBytes = queryBank + std::size_t(r) * tile.queryRowWords * 4u;
        auto *rowBasis = basis + std::size_t(r) * pitch.basisRowWords;
        for (unsigned hb = warp; hb < heads * blocks; hb += tile.warps)
        {
            const unsigned h = hb / blocks, blk = hb % blocks;
            const float v = h < heads ? query[std::size_t(h) * dim + blk * 32u + lane] : 0.0f;
            const int maxClass = static_cast<int>(__reduce_max_sync(0xffffffffu,
                static_cast<unsigned>(qat::indexerExponentClass(v))));
            const int b = qat::indexerQueryBasis(maxClass);
            int integer = 0;
            if (!qat::indexerQueryInteger(v, b, integer)) original::invalidDeviceState();
            rowBytes[std::size_t(h) * pitch.queryStride + blk * 32u + lane] = static_cast<std::int8_t>(integer);
            if (lane == 0)
            {
                const int exponent = b - 151;
                rowBasis[h * blocks + blk] = exponent >= -126
                    ? static_cast<unsigned>((exponent + 127) << 23) : 1u << (exponent + 149);
            }
        }
    }
}

/** @brief Decode the live key tile into padded int8 rows and exact K32 scales. */
__device__ __forceinline__ void stageKeyTile(const IndexerTopKArgs &a, unsigned keyWords, int first, int live,
    std::uint32_t *codes, float *scales)
{
    const unsigned words = a.format.headDim / sizeof(std::uint32_t);
    const unsigned blocks = a.format.scaleCount();
    const unsigned entryBytes = a.format.entryBytes();
    for (unsigned i = threadIdx.x; i < unsigned(live) * words; i += blockDim.x)
    {
        const auto *packed = a.pool + std::size_t(first + i / words) * entryBytes;
        codes[(i / words) * keyWords + (i % words)] =
            original::e2m1TwiceX4(*reinterpret_cast<const std::uint16_t *>(packed + 2u * (i % words)));
    }
    for (unsigned i = threadIdx.x; i < unsigned(live) * blocks; i += blockDim.x)
    {
        const auto *packed = a.pool + std::size_t(first + i / blocks) * entryBytes;
        scales[(i / blocks) * blocks + (i % blocks)] = qat::exp2i(static_cast<int>(packed[a.format.scaleOffset() + i % blocks]) - 127);
    }
}

/** @brief Ordered K32 scorer for the complete admitted geometry domain. */
__device__ __forceinline__ void scoreRowsGeneral(const IndexerTopKArgs &a, TileLayout tile, unsigned chunkStart,
    ScoreRows owners, unsigned scorePitch, unsigned keyTileBegin, unsigned keyTileEnd, std::uint8_t *shared)
{
    const unsigned heads = static_cast<unsigned>(a.heads);
    const unsigned blocks = static_cast<unsigned>(a.format.scaleCount());
    const auto pitch = ScratchPitches::from(heads, a.format);
    const unsigned warp = threadIdx.x / 32u, lane = threadIdx.x % 32u;
    const unsigned g = lane / 4u, t = lane % 4u;
    const bool liveLo = g < owners.count, liveHi = g + 8u < owners.count;
    const auto rowLo = owners.at(g), rowHi = owners.at(g + 8u);
    const auto keysPerTile = tile.keys();
    auto *queryBank = shared;
    auto *basis = reinterpret_cast<unsigned *>(queryBank + tile.rows * tile.queryRowWords * 4u);
    auto *keys = reinterpret_cast<std::uint32_t *>(basis + tile.rows * pitch.basisRowWords);
    auto *keyScales = reinterpret_cast<float *>(keys + keysPerTile * pitch.keyWords);
    auto *weights = keyScales + keysPerTile * blocks;

    stageRows(a, tile, pitch, owners, queryBank, basis);
    for (unsigned i = threadIdx.x; i < owners.count * heads; i += tile.threads())
    {
        const auto localRow = i / heads, head = i % heads;
        weights[localRow * pitch.weightRowWords + head] = qat::mulRn(
            a.weights[std::size_t(owners.at(localRow).query) * heads + head], a.weightScale);
    }
    __syncthreads();

    const auto lastVisible = min(static_cast<unsigned>(visibleKeys(a, chunkStart + owners.at(owners.count - 1u).query)),
        keyTileEnd * keysPerTile);
    const unsigned warpFirst = warp * kKeysPerWarp;
    const unsigned maxLo = liveLo ? static_cast<unsigned>(visibleKeys(a, chunkStart + rowLo.query)) : 0u;
    const unsigned maxHi = liveHi ? static_cast<unsigned>(visibleKeys(a, chunkStart + rowHi.query)) : 0u;
    // Pointers to inactive halves always remain inside the allocated tile;
    // the loads are masked separately even for a physically short tile.
    const auto *rowQlo = reinterpret_cast<const std::uint32_t *>(queryBank) + (liveLo ? g * tile.queryRowWords : 0u);
    const auto *rowQhi = reinterpret_cast<const std::uint32_t *>(queryBank) + (liveHi ? (g + 8u) * tile.queryRowWords : 0u);
    const auto *rowBlo = basis + (liveLo ? g * pitch.basisRowWords : 0u);
    const auto *rowBhi = basis + (liveHi ? (g + 8u) * pitch.basisRowWords : 0u);
    for (unsigned first = keyTileBegin * keysPerTile; first < lastVisible; first += keysPerTile)
    {
        const auto live = min(keysPerTile, lastVisible - first);
        stageKeyTile(a, pitch.keyWords, static_cast<int>(first), static_cast<int>(live), keys, keyScales);
        __syncthreads();
        const unsigned c0 = warpFirst + g, k0 = warpFirst + 2u * t, k1 = k0 + 1u;
        struct KeyFragment { std::uint32_t low, high; float scale0, scale1; };
        const auto loadKey = [&](unsigned blk) -> KeyFragment {
            const auto word = c0 * pitch.keyWords + blk * 8u + t;
            return {c0 < live ? keys[word] : 0u, c0 < live ? keys[word + 4u] : 0u,
                k0 < live ? keyScales[k0 * blocks + blk] : 0.f,
                k1 < live ? keyScales[k1 * blocks + blk] : 0.f};
        };
        const auto key0 = first + k0, key1 = first + k1;
        const bool pub0 = key0 < maxLo, pub1 = key1 < maxLo;
        const bool pub2 = key0 < maxHi, pub3 = key1 < maxHi;
        float score0 = 0.f, score1 = 0.f, score2 = 0.f, score3 = 0.f;
        for (unsigned h = 0; h < heads; ++h)
        {
            const auto headWords = h * (pitch.queryStride / 4u);
            const auto *qLo = rowQlo + headWords, *qHi = rowQhi + headWords;
            float dot0 = 0.f, dot1 = 0.f, dot2 = 0.f, dot3 = 0.f;
            const auto block = [&](unsigned blk, KeyFragment key) {
                const unsigned off = blk * 8u + t;
                const std::uint32_t af[4]{liveLo ? qLo[off] : 0u, liveHi ? qHi[off] : 0u,
                    liveLo ? qLo[off + 4u] : 0u, liveHi ? qHi[off + 4u] : 0u};
                int c[4]{};
                original::mmaS8(c, af, key.low, key.high);
                const auto basisAt = h * blocks + blk;
                const float lo = liveLo ? __uint_as_float(rowBlo[basisAt]) : 0.f;
                const float hi = liveHi ? __uint_as_float(rowBhi[basisAt]) : 0.f;
                dot0 = qat::fmaRn(qat::mulRn(static_cast<float>(c[0]), lo), key.scale0, dot0);
                dot1 = qat::fmaRn(qat::mulRn(static_cast<float>(c[1]), lo), key.scale1, dot1);
                dot2 = qat::fmaRn(qat::mulRn(static_cast<float>(c[2]), hi), key.scale0, dot2);
                dot3 = qat::fmaRn(qat::mulRn(static_cast<float>(c[3]), hi), key.scale1, dot3);
            };
            for (unsigned blk = 0; blk < blocks; ++blk) block(blk, loadKey(blk));
            // Keep the original increasing head order. No inter-CTA fold.
            const float wLo = liveLo ? weights[g * pitch.weightRowWords + h] : 0.f;
            const float wHi = liveHi ? weights[(g + 8u) * pitch.weightRowWords + h] : 0.f;
            if (pub0) score0 = qat::indexerAccumulate(score0, dot0, wLo, 1.f);
            if (pub1) score1 = qat::indexerAccumulate(score1, dot1, wLo, 1.f);
            if (pub2) score2 = qat::indexerAccumulate(score2, dot2, wHi, 1.f);
            if (pub3) score3 = qat::indexerAccumulate(score3, dot3, wHi, 1.f);
        }
        if (pub0) a.scores[std::size_t(rowLo.score) * scorePitch + key0] = score0;
        if (pub1) a.scores[std::size_t(rowLo.score) * scorePitch + key1] = score1;
        if (pub2) a.scores[std::size_t(rowHi.score) * scorePitch + key0] = score2;
        if (pub3) a.scores[std::size_t(rowHi.score) * scorePitch + key1] = score3;
        __syncthreads(); // Last readers release the overlaid key tile.
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#include "CUDADeepSeekV4CountedIndexerSM90.inc"
#endif

/** @brief The score and radix phases share the same admitted fixed-geometry predicate. */
__device__ __forceinline__ bool usesFixedScoreLayout(const IndexerTopKArgs &a, TileLayout tile)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const ScoreGeometry geometry{static_cast<unsigned>(a.heads), static_cast<unsigned>(a.format.headDim),
        tile.rows, tile.warps, tile.queryRowWords};
    return resolveScoreLayout(__CUDA_ARCH__ / 100u, (__CUDA_ARCH__ / 10u) % 10u, geometry) == ScoreLayout::Sm90Fixed;
#else
    return false;
#endif
}

/** @brief Dispatch the admitted geometry to the exact ordered K32 implementation. */
__device__ __forceinline__ void scoreRows(const IndexerTopKArgs &a, TileLayout tile, unsigned chunkStart,
    ScoreRows owners, unsigned scorePitch, unsigned keyTileBegin, unsigned keyTileEnd, std::uint8_t *shared)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    if (usesFixedScoreLayout(a, tile))
    {
        sm90_fixed::scoreRows(a, chunkStart, owners, scorePitch, keyTileBegin, keyTileEnd, shared);
        return;
    }
#endif
    scoreRowsGeneral(a, tile, chunkStart, owners, scorePitch, keyTileBegin, keyTileEnd, shared);
}
}
