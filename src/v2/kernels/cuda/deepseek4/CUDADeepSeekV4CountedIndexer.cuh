/**
 * @file CUDADeepSeekV4CountedIndexer.cuh
 * @brief Adjacent-row INT8 MMA scorer inside the cooperative CSA prefill node.
 *
 * Included after the original DeepSeek device helpers. A CTA keeps its
 * complete quantized queries across the key sweep. It decodes a key tile
 * once, to share across every head and every row of its CTA tile.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace llaminar2::deepseek4::cuda::counted_indexer
{
namespace original = cuda_detail;

// Four independent 8-lane row cohorts consume one common eight-column MMA
// tile per warp. An extra eight floats stagger row cohorts across banks at
// the shared transpose. The exact score fold starts at +0 per (row,key).
inline constexpr unsigned kMaximumRows = 8;
inline constexpr unsigned kKeysPerWarp = 8;
inline constexpr unsigned kRowsPerCohort = 32 / kKeysPerWarp;
inline constexpr unsigned kCohorts = (kMaximumRows + kRowsPerCohort - 1) / kRowsPerCohort;
inline constexpr unsigned kDotRowPitch = original::kIndexerHeadTile * kKeysPerWarp + 8;

/** @brief Cold sizing image for the very same scorer at every admitted shape. */
struct TileLayout
{
    unsigned rows = 0, warps = 0, queryBytes = 0;

    __host__ __device__ unsigned keys() const { return warps * kKeysPerWarp; }
    __host__ __device__ unsigned transposeRows() const { return rows < kRowsPerCohort ? rows : kRowsPerCohort; }
    __host__ __device__ std::size_t decodedBytes(PackedIndexerKeyFormat format) const
    {
        return std::size_t(keys()) * (format.headDim + format.scaleCount() * sizeof(float));
    }
    __host__ __device__ std::size_t bytes(PackedIndexerKeyFormat format) const
    {
        return std::size_t(rows) * queryBytes + decodedBytes(format) +
            std::size_t(warps) * transposeRows() * kDotRowPitch * sizeof(float);
    }
};

/** @brief Prefer wider query residency, then more key warps, under the exact
 * physical CTA shared-memory budget. The narrow bank is still the same
 * integer MMA and shared fold, not another arithmetic implementation. */
inline TileLayout quote(const IndexerTopKArgs &args, std::size_t limit)
{
    const auto queryBytes = original::indexerScoreSharedBytes(args.heads, args.format.headDim);
    for (unsigned rows = kMaximumRows; rows; rows /= 2u)
        for (unsigned warps = original::kWarps; warps; warps /= 2u)
        {
            const TileLayout layout{rows, warps, static_cast<unsigned>(queryBytes)};
            if (layout.bytes(args.format) <= limit) return layout;
        }
    throw std::invalid_argument("DeepSeek-V4 counted indexer cannot admit even one row and one key warp");
}

__device__ __forceinline__ int visibleKeys(const IndexerTopKArgs &a, unsigned position)
{
    return min(static_cast<int>((position + 1u) / static_cast<unsigned>(a.ratio)), a.poolRows);
}

/** @brief Decode exactly the union of visible key fragments once per CTA tile. */
__device__ __forceinline__ void stageKeys(const IndexerTopKArgs &a, int first, int live,
    std::uint32_t *codes, float *scales)
{
    const unsigned words = a.format.headDim / sizeof(std::uint32_t);
    const unsigned blocks = a.format.scaleCount();
    const unsigned entryBytes = a.format.entryBytes();
    for (unsigned i = threadIdx.x; i < unsigned(live) * words; i += original::kThreads)
    {
        const auto *packed = a.pool + std::size_t(first + i / words) * entryBytes;
        codes[i] = original::e2m1TwiceX4(*reinterpret_cast<const std::uint16_t *>(packed + 2u * (i % words)));
    }
    for (unsigned i = threadIdx.x; i < unsigned(live) * blocks; i += original::kThreads)
    {
        const auto *packed = a.pool + std::size_t(first + i / blocks) * entryBytes;
        scales[i] = qat::exp2i(static_cast<int>(packed[a.format.scaleOffset() + i % blocks]) - 127);
    }
}

/** @brief Own one contiguous group and publish only its live (row, key) scores.
 * The row-group wave is within one original score window. Q rows remain in
 * shared through all of their visible keys; only the key and dot banks rotate.
 * Warp cohorts transpose products before the original ordered FP32 head fold. */
__device__ __forceinline__ void scoreRows(const IndexerTopKArgs &a, TileLayout layout,
    unsigned chunkStart, unsigned passBase, unsigned passRow, unsigned count,
    unsigned scorePitch, unsigned keyTileBegin, unsigned keyTileEnd, std::uint8_t *shared)
{
    const unsigned heads = a.heads, dim = a.format.headDim, blocks = a.format.scaleCount();
    const unsigned qStride = dim + original::kIndexerQueryPad;
    const unsigned paddedHeads = (heads + original::kIndexerHeadTile - 1) / original::kIndexerHeadTile * original::kIndexerHeadTile;
    const auto qInt = [&](unsigned r) { return shared + std::size_t(r) * layout.queryBytes; };
    const auto qScales = [&](unsigned r) { return reinterpret_cast<int *>(qInt(r) + paddedHeads * qStride); };
    const unsigned warp = threadIdx.x / 32u, lane = threadIdx.x % 32u;
    const unsigned g = lane / 4u, t = lane % 4u;
    const unsigned firstRow = passBase + passRow;
    for (unsigned r = 0; r < count; ++r)
        original::stageIndexerIntegerQuery<original::IndexerBlockPublication::Binary32Scale>(
            a.query + std::size_t(firstRow + r) * heads * dim,
            heads, dim, blocks, paddedHeads, qStride, reinterpret_cast<std::int8_t *>(qInt(r)), qScales(r));

    const unsigned words = dim / sizeof(std::uint32_t);
    auto *keys = reinterpret_cast<std::uint32_t *>(shared + std::size_t(layout.rows) * layout.queryBytes);
    auto *scales = reinterpret_cast<float *>(keys + layout.keys() * words);
    const unsigned rowSlot = lane / kKeysPerWarp, keySlot = lane % kKeysPerWarp;
    const int lastVisible = min(visibleKeys(a, chunkStart + firstRow + count - 1u),
        static_cast<int>(keyTileEnd * layout.keys()));
    for (int first = static_cast<int>(keyTileBegin * layout.keys()); first < lastVisible;)
    {
        const int live = min(int(layout.keys()), lastVisible - first);
        stageKeys(a, first, live, keys, scales);
        __syncthreads(); // Key writers release this tile; this also acquires staged queries on the first tile.
        const int warpFirst = int(warp * kKeysPerWarp);
        if (warpFirst < live)
        {
            // Some earlier rows can end before this warp's first key; their
            // slots get no MMA. A partial eight-key operand is masked in place.
            auto *dotBank = scales + layout.keys() * blocks + warp * layout.transposeRows() * kDotRowPitch;
            const int absoluteFirst = first + warpFirst;
            const int scoreKey = absoluteFirst + static_cast<int>(keySlot);
            const auto groupStart = chunkStart + firstRow;
            // V(p) > key iff p >= (key+1)*ratio-1 for an admitted key.
            // Hoist the warp-uniform first-row clipping outside the MMA loop.
            const auto firstPosition = unsigned(absoluteFirst + 1) * unsigned(a.ratio) - 1u;
            const unsigned firstRowWithWork = firstPosition > groupStart ? firstPosition - groupStart : 0u;
            bool publish[kCohorts]{};
            float score[kCohorts]{};
#pragma unroll
            for (unsigned c = 0; c < kCohorts; ++c)
            {
                const unsigned r = c*kRowsPerCohort + rowSlot;
                publish[c] = r < count && scoreKey < visibleKeys(a, groupStart + r);
            }
            for (unsigned h = 0; h < heads; h += original::kIndexerHeadTile)
            {
                float dots[kMaximumRows][4]{};
                for (unsigned blk = 0; blk < blocks; ++blk)
                {
                    const unsigned offset = blk * (kFP4BlockSize / sizeof(std::uint32_t)) + t;
                    const unsigned column = warpFirst + g;
                    const auto *key = keys + column * words + offset;
                    const auto b0 = column < unsigned(live) ? key[0] : 0u;
                    const auto b1 = column < unsigned(live) ? key[4] : 0u;
                    const auto scale0 = warpFirst + 2u*t < unsigned(live) ? scales[(warpFirst + 2u*t)*blocks+blk] : 0.f;
                    const auto scale1 = warpFirst + 2u*t + 1u < unsigned(live) ? scales[(warpFirst + 2u*t+1u)*blocks+blk] : 0.f;
#pragma unroll
                    for (unsigned r = 0; r < kMaximumRows; ++r)
                    {
                        if (r < firstRowWithWork || r >= count) continue;
                        const auto *qLo = reinterpret_cast<const std::uint32_t *>(qInt(r) + (h + g) * qStride) + offset;
                        const auto *qHi = reinterpret_cast<const std::uint32_t *>(qInt(r) + (h + g + 8u) * qStride) + offset;
                        const std::uint32_t af[4]{qLo[0], qHi[0], qLo[4], qHi[4]};
                        int c[4]{};
                        original::mmaS8(c, af, b0, b1);
                        const auto *rowScales = qScales(r);
                        const float lo = __int_as_float(rowScales[(h + g) * blocks + blk]);
                        const float hi = __int_as_float(rowScales[(h + g + 8u) * blocks + blk]);
                        dots[r][0] = qat::fmaRn(qat::mulRn(static_cast<float>(c[0]), lo), scale0, dots[r][0]);
                        dots[r][1] = qat::fmaRn(qat::mulRn(static_cast<float>(c[1]), lo), scale1, dots[r][1]);
                        dots[r][2] = qat::fmaRn(qat::mulRn(static_cast<float>(c[2]), hi), scale0, dots[r][2]);
                        dots[r][3] = qat::fmaRn(qat::mulRn(static_cast<float>(c[3]), hi), scale1, dots[r][3]);
                    }
                }
#pragma unroll
                for (unsigned c = 0; c < kCohorts; ++c)
                {
                    const unsigned offset = c*kRowsPerCohort;
                    if (offset >= count) continue;
#pragma unroll
                    for (unsigned slot = 0; slot < kRowsPerCohort; ++slot)
                    {
                        const unsigned r = offset + slot;
                        if (r < kMaximumRows && r < count)
                        {
                            auto *d = dotBank + slot*kDotRowPitch + g*kKeysPerWarp + 2u*t;
                            *reinterpret_cast<float2 *>(d) = make_float2(dots[r][0], dots[r][1]);
                            *reinterpret_cast<float2 *>(d + 8u*kKeysPerWarp) = make_float2(dots[r][2], dots[r][3]);
                        }
                    }
                    __syncwarp();
                    if (publish[c])
                    {
                        const auto *weights = a.weights + std::size_t(firstRow + offset + rowSlot)*heads + h;
                        const auto *d = dotBank + rowSlot*kDotRowPitch + keySlot;
                        const unsigned liveHeads = min(unsigned(original::kIndexerHeadTile), heads - h);
                        // One lane retains the ordered FP32 fold for each of
                        // its cohorts; only the shared transpose is recycled.
                        for (unsigned j = 0; j < liveHeads; ++j)
                            score[c] = qat::indexerAccumulate(score[c], d[j*kKeysPerWarp], weights[j], a.weightScale);
                    }
                    __syncwarp();
                }
            }
#pragma unroll
            for (unsigned c = 0; c < kCohorts; ++c)
                if (publish[c])
                    a.scores[std::size_t(passRow + c*kRowsPerCohort + rowSlot)*scorePitch + scoreKey] = score[c];
        }
        __syncthreads(); // All readers are done before any warp can recycle the key tile.
        first += live;
    }
}
}
