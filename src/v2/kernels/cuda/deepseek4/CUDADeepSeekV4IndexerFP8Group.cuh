#pragma once

#include "CUDADeepSeekV4IndexerFP8Tile.cuh"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

namespace llaminar2::deepseek4::cuda::indexer_fp8
{
inline constexpr unsigned kQueryGroup = 4;
inline constexpr unsigned kThreads = 128 * kQueryGroup;
inline constexpr unsigned kKeys = 64;
inline constexpr unsigned kQueryBytes = 64 * 128;

/** @brief Participant-local scratch; reused by the selector after the grid join. */
struct alignas(1024) ResidentBank {
    std::uint8_t keys[kKeys * 128];
    std::uint8_t query[kQueryGroup][kQueryBytes];
    float scales[kKeys];
    float weights[kQueryGroup][64];
};

/** @brief Convert a query into CTA scratch before replacing its F32 image.
 * Only key-major tiling owns this destructive transition.
 */
__device__ __forceinline__ void prepareKeyMajorQuery(const IndexerTopKArgs &args,
    unsigned row, ResidentBank &bank)
{
    const unsigned tid = threadIdx.x;
    auto *query = const_cast<float *>(args.query) + std::size_t(row) * kQueryBytes;
    auto *weights = const_cast<float *>(args.weights) + std::size_t(row) * 64;
    for (unsigned h = tid / 32; h < 64; h += kThreads / 32)
        stageQueryHead(query + h * 128, weights[h] * args.weightScale, h, tid % 32,
                       bank.query[0], bank.weights[0]);
    __syncthreads();
    auto *dst = reinterpret_cast<uint4 *>(query);
    const auto *src = reinterpret_cast<const uint4 *>(bank.query[0]);
    for (unsigned i = tid; i < kQueryBytes / sizeof(uint4); i += kThreads)
        dst[i] = src[i];
    if (tid < 64) weights[tid] = bank.weights[0][tid];
    __syncthreads();
}

/** @brief Stage each live query once, then share each causal key tile across
 * the four warpgroups. Every query follows the unchanged score publication
 * layout; only the arithmetic used to populate that score slab differs.
 */
__device__ __forceinline__ void scoreGroup(const IndexerTopKArgs &args,
    unsigned start, unsigned queryBase, unsigned scoreBase, unsigned count,
    unsigned pitch, ResidentBank &bank)
{
    const unsigned tid = threadIdx.x, lane = tid % 32, wg = tid / 128;
    const auto row = queryBase + wg;
    if (wg < count) {
        for (unsigned h = (tid % 128) / 32; h < 64; h += 4) {
            stageQueryHead(args.query + std::size_t(row) * kQueryBytes + h * 128,
                args.weights[std::size_t(row) * 64 + h] * args.weightScale,
                h, lane, bank.query[wg], bank.weights[wg]);
        }
    }
    const unsigned extent = min((start + queryBase + count) / 4,
                                static_cast<unsigned>(args.poolRows));
    const unsigned visible = min((start + row + 1) / 4,
                                 static_cast<unsigned>(args.poolRows));
    for (unsigned key = 0; key < extent; key += kKeys) {
        for (unsigned i = tid; i < kKeys * 16; i += kThreads) {
            const unsigned k = i / 16;
            stageSelectorKey(key + k < extent ? args.pool + std::size_t(key + k) * kHopperIndexerFormat.entryBytes() : nullptr,
                             k, i % 16, bank.keys, bank.scales);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (wg < count && key < visible) {
            scoreTile(bank.keys, bank.query[wg], bank.scales, bank.weights[wg],
                tid % 128, min(kKeys, visible - key),
                args.scores + std::size_t(scoreBase + wg) * pitch + key);
        }
        __syncthreads();
    }
}
}
