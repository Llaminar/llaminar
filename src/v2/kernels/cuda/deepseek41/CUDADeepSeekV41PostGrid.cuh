/**
 * @file CUDADeepSeekV41PostGrid.cuh
 * @brief Program of the post-attention grid: attention write, FFN read and mixer, router, shared and resident routed experts.
 *
 * It follows the wave scheme of the pre grid. Expert outputs leave the grid by route, unweighted; the next pre grid weights and folds
 * them, so that routes computed elsewhere can join there. Which matrices a route uses comes from the layer's placement table alone.
 */
#pragma once

#include "CUDADeepSeekV41Tiles.cuh"
#include "kernels/cuda/moe/CUDAResidentDecodePlanBody.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
namespace plan = ::llaminar2::cuda::moe::plan_body;

enum class PostWave : int
{
    WriteAttention,
    Read,       ///< FFN input; mixer products beside it.
    Route,      ///< Router scores and shared Gate/Up; the mixer publishes; expert input codes.
    Dispatch,   ///< Selection, weights, placement; shared SwiGLU.
    GateUp,     ///< Routed Gate/Up; shared Down.
    Down,
    Count
};
inline constexpr int kPostWaves = static_cast<int>(PostWave::Count), kPostDensePerWave = 3;

struct PostGridImage
{
    PostGridArguments a;
    DenseTask dense[kPostWaves][kPostDensePerWave];
};

template <class G> struct PostScratch
{
    union
    {
        DenseScratch<(G::hidden > G::expertWidth ? G::hidden : G::expertWidth)> dense;
        double sums[kWarps];
        struct
        {
            float partial[kThreads];
            double sums[kWarps];
        } mix;
        struct
        {
            float score[G::experts], key[G::experts];
            int chosen[G::routes];
            plan::AcquiredBank held;
            plan::DescriptorTile descriptors;
        } route;
        float partial[2][kWarps][32];
    };
};

/**
 * @brief Select the routes of one row, publish their weights and look up who holds them; one block.
 * @details Score s = sqrt(softplus(logit)); the bias only takes part in the choice. Higher s + bias first, then the lower expert.
 */
template <class G> __device__ __forceinline__ void dispatchTile(const PostGridArguments &a, PostScratch<G> &scratch)
{
    auto &s = scratch.route;
    for (int e = static_cast<int>(threadIdx.x); e < G::experts; e += static_cast<int>(kThreads))
    {
        const double logit = a.routerLogits[e];
        s.score[e] = static_cast<float>(sqrt(logit > 20.0 ? logit : log1p(exp(logit))));
        s.key[e] = __fadd_rn(s.score[e], a.routerBias[e]);
    }
    __syncthreads();
    // One warp per scan keeps the selection free of block joins.
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (threadIdx.x < 32)
    {
        const auto better = [](float value, int id, float best, int bestId) { return value > best || (value == best && id < bestId); };
#pragma unroll 1
        for (int r = 0; r < G::routes; ++r)
        {
            float best = -INFINITY;
            int id = G::experts;
            for (int e = lane; e < G::experts; e += 32)
                if (better(s.key[e], e, best, id)) { best = s.key[e]; id = e; }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
            {
                const float value = __shfl_xor_sync(kFullWarp, best, mask);
                const int other = __shfl_xor_sync(kFullWarp, id, mask);
                if (better(value, other, best, id)) { best = value; id = other; }
            }
            if (id >= G::experts) __trap(); // Only NaN scores leave no candidate.
            if (id % 32 == lane) s.key[id] = -INFINITY;
            if (lane == 0) s.chosen[r] = id;
            __syncwarp();
        }
        if (lane == 0)
        {
            float sum = 0;
#pragma unroll
            for (int r = 0; r < G::routes; ++r) sum = __fadd_rn(sum, s.score[s.chosen[r]]);
#pragma unroll
            for (int r = 0; r < G::routes; ++r)
            {
                a.routeIds[r] = static_cast<float>(s.chosen[r]);
                a.routeWeights[r] = __fmul_rn(divide(s.score[s.chosen[r]], sum), a.routeScale);
            }
        }
    }
    const llaminar2::cuda::moe::ResidentDecodeRoutes routes{
        .runtime = a.runtime, .ids = a.routeIds, .weights = a.routeWeights, .experts = G::experts, .topK = G::routes,
        .ownership = RoutedExpertRowExecutionPolicy::FullyReplicatedLocal, .peer = llaminar2::cuda::moe::ResidentDecodePeer::DeviceOnly,
        .publishHistogram = a.publishHistogram, .expectedFormat = DeviceMoEWeightFormat::NativeQuantised};
    __syncthreads();
    if (threadIdx.x == 0) s.held = plan::acquire(routes);
    __syncthreads();
    plan::publishWarps(routes, s.held, s.descriptors, [&](int route, const DeviceMoEExpertDescriptorView *expert, const auto &) { a.experts[route] = expert; });
}

/** @brief The admitted MXFP4 matrices of a route. */
__device__ __forceinline__ const DeviceMoEExpertDescriptorView &routeExpert(const PostGridArguments &a, int route)
{
    return *static_cast<const DeviceMoEExpertDescriptorView *>(a.experts[route]);
}
__device__ __forceinline__ void requireExpertMatrix(const DeviceNativeQuantisedMatrixDesc &m, int outputs, int inputs)
{
    if (m.codebook_id != kNativeQuantisedMXFP4Codebook || m.metadata_layout || m.n != outputs || m.k != inputs ||
        ((reinterpret_cast<std::uintptr_t>(m.payload) | reinterpret_cast<std::uintptr_t>(m.scales)) & 15u))
        __trap();
}
/** @brief Blocks of 32 inputs of one ordered partition: MoEProjectionNumericalContract. */
struct PartitionRange
{
    int first, last;
    __device__ __forceinline__ PartitionRange(int inputs, int part)
    {
        constexpr int kParts = MoEProjectionNumericalContract::ordered_k_partitions;
        const int blocks = inputs / 32, width = (blocks + kParts - 1) / kParts;
        first = min(blocks, part * width);
        last = min(blocks, first + width);
    }
};
/** @brief Gate, Up, SwiGLU and Q8 activation of 32 adjacent intermediate values of one route; one block. */
template <class G> __device__ __forceinline__ void gateUpTile(const PostGridArguments &a, unsigned tile, float (&partial)[2][kWarps][32])
{
    constexpr int kParts = MoEProjectionNumericalContract::ordered_k_partitions, kColumns = G::expertWidth / 32;
    const int route = static_cast<int>(tile) / kColumns, first = static_cast<int>(tile) % kColumns * 32, warp = static_cast<int>(threadIdx.x >> 5),
              lane = static_cast<int>(threadIdx.x & 31u);
    const auto &expert = routeExpert(a, route);
    const DeviceNativeQuantisedMatrixDesc gate = expert.gate, up = expert.up;
    requireExpertMatrix(gate, G::expertWidth, G::hidden);
    requireExpertMatrix(up, G::expertWidth, G::hidden);
    float g = 0, u = 0;
#pragma unroll 1
    for (int base = 0; base < kParts; base += static_cast<int>(kWarps))
    {
        const PartitionRange range(G::hidden, base + warp);
        float pg = 0, pu = 0;
        native_quantised_dot_admitted_pair_range<kNativeQuantisedMXFP4Codebook, kNativeQuantisedMXFP4Codebook>(
            gate, up, first + lane, a.inputCodes, a.inputScales, G::expertWidth, range.first, range.last, pg, pu);
        partial[0][warp][lane] = pg;
        partial[1][warp][lane] = pu;
        __syncthreads();
        if (warp == 0)
#pragma unroll
            for (unsigned w = 0; w < kWarps; ++w)
            {
                g = moe_accumulate_rn(g, partial[0][w][lane]);
                u = moe_accumulate_rn(u, partial[1][w][lane]);
            }
        __syncthreads();
    }
    if (warp == 0)
        llaminar2::cuda::moe::publishExpertDecodeSwiGLUK32(g, u, a.activationCodes + route * G::expertWidth + first,
                                                          a.activationScales + route * kColumns + first / 32, lane, a.routedLimit);
}
/** @brief 32 adjacent outputs of one route, not weighted; one block. */
template <class G> __device__ __forceinline__ void downTile(const PostGridArguments &a, unsigned tile, float (&partial)[2][kWarps][32])
{
    constexpr int kParts = MoEProjectionNumericalContract::ordered_k_partitions, kColumns = G::hidden / 32;
    const int route = static_cast<int>(tile) / kColumns, column = static_cast<int>(tile) % kColumns * 32 + static_cast<int>(threadIdx.x & 31u),
              warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31u);
    const DeviceNativeQuantisedMatrixDesc down = routeExpert(a, route).down;
    requireExpertMatrix(down, G::hidden, G::expertWidth);
    float value = 0;
#pragma unroll
    for (int half = 0; half < kParts / static_cast<int>(kWarps); ++half)
    {
        const PartitionRange range(G::expertWidth, half * static_cast<int>(kWarps) + warp);
        partial[half][warp][lane] = native_quantised_dot_admitted_range<kNativeQuantisedMXFP4Codebook, NativeMoEDotOrder::PartitionPartial>(
            down, column, a.activationCodes + route * G::expertWidth, a.activationScales + route * (G::expertWidth / 32), G::hidden, range.first, range.last);
    }
    __syncthreads();
    if (warp == 0)
    {
#pragma unroll
        for (int part = 0; part < kParts; ++part) value = moe_accumulate_rn(value, partial[part / static_cast<int>(kWarps)][part % static_cast<int>(kWarps)][lane]);
        a.slots[route * G::hidden + column] = value;
    }
    __syncthreads();
}

template <class G> __global__ __launch_bounds__(kThreads, 2) void deepSeekV41PostGrid(const __grid_constant__ PostGridImage image)
{
    const PostGridArguments &a = image.a;
    __shared__ PostScratch<G> scratch;
    auto grid = cooperative_groups::this_grid();
    (void)decodePosition(a.extents);
#pragma unroll 1
    for (int index = 0; index < kPostWaves; ++index)
    {
        denseWave(image.dense[index], scratch.dense);
        switch (static_cast<PostWave>(index))
        {
        case PostWave::WriteAttention:
            writeStreamsWave<G::hidden>(a.trunk, a.attentionPost, a.attentionComb, [&](int c) { return a.attention[c]; });
            break;
        case PostWave::Read:
            forBlockTiles(1 + kMixTiles, [&](unsigned tile) {
                if (tile == 0) readStreamsTile<G::hidden>(a.trunk, a.mixer.pre, a.normGain, a.normEps, a.normalized, scratch.sums);
                else mixProductTile<G::hidden>(a.mixer, a.trunk, a.normEps, tile - 1, scratch.mix.partial, scratch.mix.sums);
            });
            break;
        case PostWave::Route:
            if (blockIdx.x == 0 && threadIdx.x < 32) mixPublishWarp(a.mixer, a.hcEps, a.sinkhornIters);
            for (int b = static_cast<int>(blockIdx.x * kWarps + (threadIdx.x >> 5)); b < G::hidden / 32; b += static_cast<int>(gridDim.x * kWarps))
                llaminar2::cuda::moe::publishExpertK32(a.normalized[32 * b + (threadIdx.x & 31u)], a.inputCodes + 32 * b, a.inputScales + b, static_cast<int>(threadIdx.x & 31u));
            break;
        case PostWave::Dispatch:
            if (blockIdx.x == 0) dispatchTile<G>(a, scratch);
            for (int c = static_cast<int>(blockIdx.x * kThreads + threadIdx.x); c < G::expertWidth; c += static_cast<int>(gridDim.x * kThreads))
                a.sharedGateRow[c] = llaminar2::device_swiglu_contract::swigluValue(a.sharedGateRow[c], a.sharedUpRow[c], a.sharedLimit);
            break;
        case PostWave::GateUp:
            __syncthreads(); // The dense tiles of this block have left the shared memory.
            forBlockTiles(G::routes * G::expertWidth / 32, [&](unsigned tile) { gateUpTile<G>(a, tile, scratch.partial); });
            break;
        case PostWave::Down: forBlockTiles(G::routes * G::hidden / 32, [&](unsigned tile) { downTile<G>(a, tile, scratch.partial); }); break;
        default: break;
        }
        grid.sync();
    }
}
} // namespace llaminar2::deepseek41::cuda_grid
