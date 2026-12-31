/**
 * @file CUDADeepSeekV41StreamPrologue.cuh
 * @brief First wave of every pre grid: spread the embedding, or weight, fold and write the previous FFN.
 */
#pragma once

#include "CUDADeepSeekV41Tiles.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
/** @brief The whole grid takes part. Routes are weighted once and added in route order, as in every expert fold of the engine. */
template <class G> __device__ __forceinline__ void streamPrologueWave(const RowRange &rows, const StreamPrologue &p, float *trunk, float *pre)
{
    if (p.embedding)
    {
        forRowTiles(rows, kElementTiles<G::hidden>, [&](int row, int tile) {
            const int c = tile * static_cast<int>(kThreads) + static_cast<int>(freshThread());
            if (c >= G::hidden) return;
            const float value = atRow(p.embedding, row, G::hidden)[c];
            float *const streams = atRow(trunk, row, kStreams * G::hidden);
#pragma unroll
            for (int j = 0; j < kStreams; ++j) streams[j * G::hidden + c] = value;
            if (c < kStreams) atRow(pre, row, kStreams)[c] = c == 0 ? 1.0f : 0.0f;
        });
        return;
    }
    writeStreamsWave<G::hidden>(rows, trunk, p.post, p.comb, [&](int row, int c) {
        const float *const weights = atRow(p.routeWeights, row, G::routes), *const slots = atRow(p.slots, row, G::routes * G::hidden);
        float routed = 0;
#pragma unroll
        for (int r = 0; r < G::routes; ++r) routed = moe_accumulate_rn(routed, moe_weight_route_rn(weights[r], slots[r * G::hidden + c]));
        return __fadd_rn(routed, atRow(p.shared, row, G::hidden)[c]);
    });
}
} // namespace llaminar2::deepseek41::cuda_grid
