/**
 * @file CUDADeepSeekV41StreamPrologue.cuh
 * @brief First wave of every pre grid: spread the embedding, or weight, fold and write the previous FFN.
 */
#pragma once

#include "CUDADeepSeekV41Tiles.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
/** @brief The whole grid takes part. Routes are weighted once and added in route order, as in every expert fold of the engine. */
template <class G> __device__ __forceinline__ void streamPrologueWave(const StreamPrologue &p, float *trunk, float *pre)
{
    if (p.embedding)
    {
        for (unsigned c = blockIdx.x * kThreads + threadIdx.x; c < G::hidden; c += gridDim.x * kThreads)
        {
            const float value = p.embedding[c];
#pragma unroll
            for (int j = 0; j < kStreams; ++j) trunk[j * G::hidden + c] = value;
        }
        if (blockIdx.x == 0 && threadIdx.x < kStreams) pre[threadIdx.x] = threadIdx.x == 0 ? 1.0f : 0.0f;
        return;
    }
    float weights[G::routes];
#pragma unroll
    for (int r = 0; r < G::routes; ++r) weights[r] = p.routeWeights[r];
    writeStreamsWave<G::hidden>(trunk, p.post, p.comb, [&](int c) {
        float routed = 0;
#pragma unroll
        for (int r = 0; r < G::routes; ++r) routed = moe_accumulate_rn(routed, moe_weight_route_rn(weights[r], p.slots[r * G::hidden + c]));
        return __fadd_rn(routed, p.shared[c]);
    });
}
} // namespace llaminar2::deepseek41::cuda_grid
