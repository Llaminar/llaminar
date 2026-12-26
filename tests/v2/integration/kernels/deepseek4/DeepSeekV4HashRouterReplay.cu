/** @file DeepSeekV4HashRouterReplay.cu
 * @brief Test-only launch of the 256-expert prefill router next to the general router phase it replaced for hash layers.
 */
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
#include "kernels/cuda/deepseek4/CUDADeepSeekV4GroupedBF16CudaDetail.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillPostAttentionProgram.cuh"
#include "kernels/cuda/CUDABlockPhaseScope.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4GroupedBF16Tile.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4GroupedBF16Phases.cuh"
#include "DeepSeekV4HashRouterReplay.h"

namespace llaminar2::test
{
namespace
{
    namespace post = deepseek4::cuda::post_attention;
    namespace phases = post::grouped_bf16_phases;
    using Logical = phases::Logical;
    using Routes = post::ScoredPostAttentionRoutes;
    constexpr unsigned kThreads = deepseek4::kGroupedBF16PostThreads, kExperts = 256, kTopK = 6, kHidden = 4096;

    /** @brief The router phase for any expert count: FP32 score tiles, block-wide ranking or hash lookup, block-wide softmax. */
    __global__ __launch_bounds__(kThreads, 1) void generalRouter(const __grid_constant__ Routes r, const std::uint16_t *rounded,
        const std::uint16_t *gate, unsigned rows)
    {
        static __shared__ phases::Scratch scratch;
        const auto grid = cooperative_groups::this_grid();
        if (Logical::participates())
        {
            const post::inline_dense::Projection p{gate, r.logits, kExperts, kHidden};
            for (auto task = blockIdx.x; task < post::inline_dense::tasks(rows, kExperts); task += gridDim.x)
                phases::masked_dense::project<Logical>(p, scratch.router, task, rows, rounded);
        }
        grid.sync();
        if (!Logical::participates()) return;
        for (auto row = blockIdx.x; row < rows; row += gridDim.x)
        {
            auto *logits = r.logits + std::size_t(row) * kExperts;
            const auto first = std::size_t(row) * kTopK;
            phases::masked_router::transformScoredRouterRow<1024, 16, 256, Logical>(logits, row, r.selection, scratch.selection.scored);
            Logical::join();
            phases::masked_router::publishOriginalRouterTopKRow<1024, 16, 256, true, Logical>(logits, kExperts, kTopK, true,
                scratch.selection.selected, [&](int k, int expert, float probability) {
                    r.ids[first + k] = static_cast<float>(expert);
                    r.weights[first + k] = r.routeScale == 1.0f ? probability : __fmul_rn(probability, r.routeScale);
                });
        }
    }

    __global__ __launch_bounds__(kThreads, 1) void scoredRouter(const __grid_constant__ Routes r, const std::uint16_t *rounded,
        const std::uint16_t *gate, unsigned rows)
    {
        extern __shared__ __align__(1024) unsigned char storage[];
        auto *ring = reinterpret_cast<post::scored256::Stage *>(storage);
        if (Logical::participates())
            for (unsigned task = blockIdx.x; task < 4u * ((rows + 127u) / 128u); task += gridDim.x)
            {
                const unsigned row = task / 4u * 128u, column = task % 4u * 64u;
                post::scored256::project<Logical>(ring, rounded + row * kHidden, gate + column * kHidden,
                    r.logits + row * kExperts + column, rows - row);
            }
        cooperative_groups::this_grid().sync();
        post::scored256::select(r, rows);
    }
}

cudaError_t runDeepSeekV4HashRouter(bool general, const HashRouterCase &c, unsigned rows, cudaStream_t stream)
{
    if (!stream) return cudaErrorInvalidResourceHandle;
    Routes r{};
    r.selection.experts = kExperts;
    r.selection.topK = kTopK;
    r.selection.bias = c.bias;
    r.selection.hashTable = c.hashTable;
    r.selection.hashVocabulary = c.hashVocabulary;
    r.selection.tokens = c.tokens;
    r.selection.imageBias = c.imageBias;
    r.selection.imageBase = c.imageBase;
    r.selection.imageCount = c.imageCount;
    r.routeScale = c.routeScale;
    r.logits = c.logits;
    r.ids = c.ids;
    r.weights = c.weights;
    const std::uint16_t *rounded = c.rounded, *gate = c.gate;
    void *args[] = {&r, &rounded, &gate, &rows};
    if (general)
        return cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(generalRouter), dim3(3), dim3(kThreads), args, 0, stream);
    constexpr auto bytes = 4 * sizeof(post::scored256::Stage);
    if (const auto status = cudaFuncSetAttribute(scoredRouter, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes))) return status;
    return cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(scoredRouter), dim3(3), dim3(kThreads), args, bytes, stream);
}
} // namespace llaminar2::test
#endif
