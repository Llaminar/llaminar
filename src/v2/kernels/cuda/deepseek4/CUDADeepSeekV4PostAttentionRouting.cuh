/**
 * @file CUDADeepSeekV4PostAttentionRouting.cuh
 * @brief Participant-local scored route publication after the original logits.
 *
 * Keep the original model policy (bias/hash/image disambiguation), softmax
 * tree, and rounded top-k normalization. The only post-routing inputs CPU
 * and GPU experts consume are the original selected ID and weight planes.
 */
#pragma once

#include "kernels/cuda/moe/CUDAScoredRouterRow.cuh"
#include "kernels/cuda/moe/CUDAOriginalRouterTopK.cuh"
#include <cooperative_groups.h>

namespace llaminar2::deepseek4::cuda::post_attention
{
    namespace routing = ::llaminar2::cuda::moe;

    /** @brief Original router FP32 observations and shared placement-independent scores. */
    struct ScoredPostAttentionRoutes
    {
        routing::ScoredRouterRowSelection selection;
        float routeScale;
        float *logits;
        float *ids;
        float *weights;
    };

    /** @brief Score/select and probability phases take turns owning one exclusive CTA bank. */
    template<int Experts, int TopK, int Threads> union ScoredPostAttentionScratch
    {
        routing::ScoredRouterRowScratch<Experts, TopK, Threads> scored;
        routing::OriginalRouterTopKScratch<Experts, TopK, Threads> selected;
    };

    /**
     * @brief Materialize each original active row's scaled selected routes in its original row coordinate.
     * @param a Original logit and immutable router-policy operands; all CUDA-owned or explicitly mapped.
     * @param rows Exact active prefix, never retained bucket capacity.
     * @param scratch This CTA's exclusive score/selection backing.
     * @param grid The parent's publication frontier shared by subsequent GPU and CPU operands.
     * @pre Original router-logit producers joined, and a complete single continuation owns its rows.
     */
    template<routing::ScoredRouterRanking Ranking = routing::ScoredRouterRanking::BlockTournament,
        int Experts, int TopK, int Threads>
    __device__ __forceinline__ void publishScoredPostAttentionRoutes(const ScoredPostAttentionRoutes &a,
        unsigned rows, ScoredPostAttentionScratch<Experts, TopK, Threads> &scratch, cooperative_groups::grid_group grid)
    {
        for (auto row = blockIdx.x; row < rows; row += gridDim.x)
        {
            auto *const logits = a.logits + static_cast<std::size_t>(row) * a.selection.experts;
            const auto first = static_cast<std::size_t>(row) * a.selection.topK;
            routing::transformScoredRouterRow<Ranking>(logits, static_cast<int>(row), a.selection, scratch.scored);
            __syncthreads(); // Complete the original FP32 log-score bank before softmax reloads it.
            routing::publishOriginalRouterTopKRow(logits, a.selection.experts, a.selection.topK, true,
                scratch.selected, [&](int k, int expert, float probability) {
                    a.ids[first + k] = static_cast<float>(expert);
                    // A distinct FP32 multiply, after the normalized divide has rounded.
                    a.weights[first + k] = a.routeScale == 1.0f ? probability : __fmul_rn(probability, a.routeScale);
                });
        }
        grid.sync();
    }
} // namespace llaminar2::deepseek4::cuda::post_attention
