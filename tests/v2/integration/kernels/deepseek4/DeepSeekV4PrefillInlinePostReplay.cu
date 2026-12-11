/**
 * @file DeepSeekV4PrefillInlinePostReplay.cu
 * @brief Exercise production router arithmetic in a three-CTA retained graph.
 *
 * Raw logits are copied only for this test: the production scoring consumer
 * masks that bank in place. No producer-side observation is added to the engine.
 */
#include "DeepSeekV4PrefillInlinePostReplay.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillRouterTile.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PostAttentionRouting.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillInlineDense.cuh"

namespace llaminar2::test
{
namespace
{
    namespace post = deepseek4::cuda::post_attention;
    namespace dense = post::inline_dense;
    namespace original = deepseek4::cuda::prefill_router;
    // The replay exercises 81 experts, including an incomplete router tile.
    // Size its scorer to that fixture rather than the production 1024-expert cap.
    constexpr int Top = 6, MaxExperts = 128;
    constexpr unsigned Resident = 3;
#if CUDART_VERSION >= 13000
    template<bool SingleTerm>
    __device__ unsigned blocks(const InlinePostReplay &b, unsigned rows)
    {
        return min(Resident, SingleTerm ? dense::tasks(rows, b.experts) :
            dense::ceilTiles(rows, 8u) * dense::ceilTiles(b.experts, 8u));
    }

    template<bool SingleTerm>
    __global__ void selectReplay(cudaGraphDeviceNode_t handle, InlinePostReplay b)
    {
        const auto rows = *b.live;
        if (rows > b.capacity) __trap();
        const auto count = blocks<SingleTerm>(b, rows);
        if ((count && cudaGraphKernelNodeSetGridDim(handle, dim3(count)) != cudaSuccess) ||
            cudaGraphKernelNodeSetEnabled(handle, count != 0u) != cudaSuccess) __trap();
    }

    // The retained test has a fixed grid of at most three CTAs, so it does
    // not need a launch-bound register constraint beyond its explicit block size.
    template<bool SingleTerm>
    __global__ void replay(const __grid_constant__ InlinePostReplay b)
    {
        const auto rows = *b.live;
        if (!rows || rows > b.capacity || gridDim.x != blocks<SingleTerm>(b, rows)) __trap();
        if (threadIdx.x == 0u && blockIdx.x == 0u) *b.issued = gridDim.x;
        const auto grid = cooperative_groups::this_grid();
        __shared__ union {
            dense::Scratch tile;
            original::FoldBank<8, 8> original;
            post::ScoredPostAttentionScratch<MaxExperts, 16, dense::Threads> routing;
        } scratch;
        if constexpr (SingleTerm)
        {
            dense::publishRounded(b.hidden, b.roundedPlane, b.hiddenWidth, rows, grid);
            const dense::Projection p{b.router, b.rawLogits, b.experts, b.hiddenWidth};
            for (auto work = blockIdx.x; work < dense::tasks(rows, b.experts); work += gridDim.x)
                dense::project(p, scratch.tile, work, rows, b.roundedPlane);
        }
        else
        {
            const auto across = dense::ceilTiles(b.experts, 8u);
            for (auto work = blockIdx.x; work < dense::ceilTiles(rows, 8u) * across; work += gridDim.x)
            {
                const auto row = work / across * 8u, expert = work % across * 8u;
                original::publish(b.hidden + std::size_t(row) * b.hiddenWidth,
                    reinterpret_cast<const __nv_bfloat16 *>(b.router) + std::size_t(expert) * b.hiddenWidth,
                    b.rawLogits + std::size_t(row) * b.experts + expert, b.hiddenWidth, b.experts,
                    min(rows - row, 8u), min(b.experts - expert, 8u), scratch.original);
            }
        }
        grid.sync();
        for (auto i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * b.experts; i += gridDim.x * blockDim.x)
            b.scores[i] = b.rawLogits[i];
        grid.sync();
        post::publishScoredPostAttentionRoutes({{int(b.experts), Top, b.bias, nullptr, 0, nullptr, nullptr, 0, 0},
            1.5f, b.scores, b.ids, b.weights}, rows, scratch.routing, grid);
    }

    template<bool SingleTerm>
    cudaError_t record(cudaStream_t stream, InlinePostReplay b)
    {
        cudaGraphDeviceNode_t unbound{};
        void *controllerArgs[]{&unbound, &b}, *workArgs[]{&b};
        cudaKernelNodeParams control{.func = reinterpret_cast<void *>(selectReplay<SingleTerm>),
            .gridDim = dim3(1), .blockDim = dim3(1), .kernelParams = controllerArgs};
        cudaKernelNodeParams work{.func = reinterpret_cast<void *>(replay<SingleTerm>),
            .gridDim = dim3(1), .blockDim = dim3(dense::Threads), .kernelParams = workArgs};
        return appendCUDADeferredKernelLaunch(stream, control, 2u, work, CUDACapturedKernelGrid::Cooperative);
    }
#endif
}

cudaError_t recordInlinePostReplay(cudaStream_t stream, InlinePostReplay b, InlinePostReplayMember member)
{
#if CUDART_VERSION >= 13000
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread || !b.hidden || !b.bias || !b.router ||
        !b.rawLogits || !b.scores || !b.ids || !b.weights || !b.live || !b.issued || !b.capacity || !b.hiddenWidth ||
        b.experts < Top || b.experts > MaxExperts) return cudaErrorInvalidValue;
    switch (member)
    {
    case InlinePostReplayMember::RoundedRouter:
        if (!b.roundedPlane || reinterpret_cast<std::uintptr_t>(b.roundedPlane) % 16u) return cudaErrorInvalidValue;
        return record<true>(stream, b);
    case InlinePostReplayMember::OriginalRouter: return record<false>(stream, b);
    }
    return cudaErrorInvalidValue;
#else
    (void)stream; (void)b; (void)member;
    return cudaErrorNotSupported;
#endif
}
} // namespace llaminar2::test
