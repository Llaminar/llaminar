/**
 * @file CUDADeepSeekV41StreamPrologue.cuh
 * @brief First wave of every pre grid: spread the embedding, or fold and write the previous FFN.
 */
#pragma once

#include "CUDADeepSeekV41PeerSum.cuh"
#include "CUDADeepSeekV41Tiles.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
/**
 * @brief The whole grid takes part. Weighted routes are added in route order, as in every expert fold of the engine.
 * @details With a second card the shared expert arrives in two parts, and the slots of its routes are already in place.
 */
template <class G> __device__ __forceinline__ void streamPrologueWave(const RowRange &rows, const StreamPrologue &p, const PeerSum &peer, float *trunk, float *pre)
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
        const float *const slots = atRow(p.slots, row, G::routes * G::hidden);
        float routed = 0;
#pragma unroll
        for (int r = 0; r < G::routes; ++r) routed = moe_accumulate_rn(routed, slots[r * G::hidden + c]);
        return __fadd_rn(routed, sumOfCards<G::hidden>(p.shared, peer, row, c));
    });
}
} // namespace llaminar2::deepseek41::cuda_grid
