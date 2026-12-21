/** @file CUDADeepSeekV4JoinedIndexer.cuh
 * @brief Exact MXFP4 shortlist for the counted FP32-trunk pre-sum region.
 *
 * The original 16-query IMMA scratch would exceed the two-CTA shared limit.
 * Put eight queries on N and sixteen keys per warp on M, retaining all 128
 * keys and using every result of the signed integer product. Only that product
 * commutes: the query scale, key-scale FMA, K32 order and increasing head fold
 * are the same as the separate query-major scorer. No partial score leaves a lane.
 */
#pragma once

#include "CUDADeepSeekV4CountedIndexer.cuh"
#include "kernels/common/CountedIndexerOwnership.h"
#include "kernels/common/CountedIndexerPass.h"
#include "kernels/common/OrderedVisibleTileWork.h"
#include "kernels/deepseek4/DeepSeekV4ShortlistStripe.cuh"

namespace llaminar2::deepseek4::cuda::pre_attention::exact_index
{
    // Only the query staging uses TileLayout. Key ownership is transposed.
    inline constexpr counted_indexer::TileLayout queries{8, 8, counted_indexer::kReleaseTile.queryRowWords};
    inline constexpr auto shape = counted_indexer::ScratchPitches::from(64, PackedIndexerKeyFormat{128});
    inline constexpr unsigned keysPerTile = 16u * queries.warps;
    struct Bank
    {
        unsigned query[queries.rows][queries.queryRowWords];
        unsigned basis[queries.rows * shape.basisRowWords];
        float weight[queries.rows][shape.weightRowWords];
        unsigned keys[keysPerTile * shape.keyWords];
        float scales[keysPerTile * 4];
    };
    static_assert(queries.threads() == 256 && sizeof(Bank) == 104736 && sizeof(Bank) <= kDynamicBytes);

    /** @brief Score a disjoint interval of complete key tiles and its live tail.
     * Each lane (g,t) writes keys g and g+8 of its warp at queries 2t and
     * 2t+1. Inactive fragments enter IMMA as zeros, never as dirty slab data.
     */
    __device__ __forceinline__ void score(const IndexerTopKArgs &a, unsigned start,
        counted_indexer::ScoreRows rows, unsigned pitch, unsigned firstTile, unsigned pastTile, unsigned char *storage)
    {
        auto &b = *reinterpret_cast<Bank *>(storage);
        counted_indexer::stageRows(a, queries, shape, rows, storage, b.basis);
        for (auto i = thread(); i < rows.count * 64u; i += queries.threads())
            b.weight[i / 64][i % 64] = qat::mulRn(a.weights[std::size_t(rows.queryBase) * 64u + i], a.weightScale);
        __syncthreads();
        const auto limit = min(pastTile * keysPerTile,
            unsigned(counted_indexer::visibleKeys(a, start + rows.queryBase + rows.count - 1u)));
        for (unsigned first = firstTile * keysPerTile; first < limit; first += keysPerTile)
        {
            const unsigned live = min(keysPerTile, limit - first);
            counted_indexer::stageKeyTile(a, shape.keyWords, first, live, b.keys, b.scales);
            __syncthreads();
            const unsigned g = (thread() / 4u) % 8u, t = thread() % 4u;
            const unsigned k = thread() / 32u * 16u + g, q = 2u * t;
            float s00 = 0.f, s01 = 0.f, s10 = 0.f, s11 = 0.f;
#pragma unroll 1
            for (unsigned h = 0; h < 64; ++h)
            {
                float d00 = 0.f, d01 = 0.f, d10 = 0.f, d11 = 0.f;
#pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                {
                    const unsigned off = j * 8u + t;
                    const auto *lo = b.keys + k * shape.keyWords, *hi = lo + 8u * shape.keyWords;
                    const unsigned m[4]{k < live ? lo[off] : 0u, k + 8 < live ? hi[off] : 0u,
                        k < live ? lo[off + 4] : 0u, k + 8 < live ? hi[off + 4] : 0u};
                    const auto *n = b.query[g] + h * (shape.queryStride / 4u);
                    int c[4]{};
                    cuda_detail::mmaS8(c, m, g < rows.count ? n[off] : 0u, g < rows.count ? n[off + 4] : 0u);
                    const auto basis = q * shape.basisRowWords + 4 * h + j;
                    const float u = q < rows.count ? __uint_as_float(b.basis[basis]) : 0.f;
                    const float v = q + 1 < rows.count ? __uint_as_float(b.basis[basis + shape.basisRowWords]) : 0.f;
                    const float x = k < live ? b.scales[k * 4 + j] : 0.f;
                    const float y = k + 8 < live ? b.scales[(k + 8) * 4 + j] : 0.f;
                    d00 = qat::fmaRn(qat::mulRn(float(c[0]), u), x, d00);
                    d01 = qat::fmaRn(qat::mulRn(float(c[1]), v), x, d01);
                    d10 = qat::fmaRn(qat::mulRn(float(c[2]), u), y, d10);
                    d11 = qat::fmaRn(qat::mulRn(float(c[3]), v), y, d11);
                }
                const float w = q < rows.count ? b.weight[q][h] : 0.f;
                const float z = q + 1 < rows.count ? b.weight[q + 1][h] : 0.f;
                s00 = qat::indexerAccumulate(s00, d00, w, 1.f);
                s01 = qat::indexerAccumulate(s01, d01, z, 1.f);
                s10 = qat::indexerAccumulate(s10, d10, w, 1.f);
                s11 = qat::indexerAccumulate(s11, d11, z, 1.f);
            }
            const auto put = [&](unsigned r, float s0, float s1) {
                if (r >= rows.count) return;
                const unsigned visible = counted_indexer::visibleKeys(a, start + rows.queryBase + r);
                auto *out = a.scores + std::size_t(rows.scoreBase + r) * pitch;
                if (first + k < visible) out[first + k] = s0;
                if (first + k + 8u < visible) out[first + k + 8u] = s1;
            };
            put(q, s00, s10);
            put(q + 1, s01, s11);
            __syncthreads(); // All warps release both key planes before the next tile.
        }
    }

    /** @brief Score only competitive rows. Even all-fit rows publish the original identity/padding image. */
    template<bool Variable = false>
    __device__ __forceinline__ void publish(const IndexerTopKArgs &args, unsigned char *storage,
        counted_indexer::TileLayout tile = queries, unsigned threshold = ShortlistStripe::threshold)
    {
        const auto rows = static_cast<unsigned>(cuda_detail::liveRows(args.extent));
        if (!rows || args.positions[0] < 0 || args.ratio != 4 || args.format.fp8() || args.stripeDegree ||
            (Variable ? !tile.rows || tile.threads() != 256u :
                args.topK != 512 || args.heads != 64 || args.format.headDim != 128)) cuda_detail::invalidDeviceState();
        const unsigned groupRows = Variable ? tile.rows : queries.rows;
        const unsigned groupKeys = Variable ? tile.keys() : keysPerTile;
        const unsigned start = args.positions[0];
        const auto pass = CountedIndexerPass::forChunk(start, rows, 4, args.topK, args.poolRows, args.scoreRows);
        if (!pass.rows) cuda_detail::invalidDeviceState();
        const auto grid = cooperative_groups::this_grid();
        for (unsigned base = 0; base < rows;)
        {
            const unsigned count = min(pass.rows, rows - base);
            const auto span = OrderedVisibleTileSpan::atOrAfter(start + base, count, threshold);
            if (span.rows && pass.pitch)
            {
                const CountedIndexerOwnership work{{span.first, span.rows, groupRows, 4u, groupKeys,
                    unsigned(args.poolRows)}, stride()};
                auto owner = work.begin(block());
                while (owner.more())
                {
                    const auto range = work.take(owner);
                    const auto row = range.group * groupRows;
                    const auto owners = counted_indexer::scoreRowsForGroup(base, span.skipped + row,
                        min(groupRows, span.rows - row));
                    if constexpr (Variable)
                        counted_indexer::scoreRowsGeneral(args, tile, start, owners, pass.pitch,
                            range.firstTile, range.pastTile, storage);
                    else score(args, start, owners, pass.pitch, range.firstTile, range.pastTile, storage);
                }
                grid.sync(); // The radix CTA can differ from every writer of its row.
            }
            for (unsigned r = block(); r < count; r += stride())
            {
                const auto visible = counted_indexer::visibleKeys(args, start + base + r);
                counted_indexer::publishShortlistRow<256>(args, base + r, r, visible, true, pass.pitch,
                    counted_indexer::radixBank(storage), counted_indexer::radixStageWords());
                __syncthreads();
            }
            base += count;
            grid.sync(); // Retire all readers before the next score pass or sparse attention.
        }
    }
}
