/**
 * @file CUDAScoredRouterRow.cuh
 * @brief Participant-local CUDA scored routing arithmetic for one already-owned live row.
 *
 * This body preserves the original two rounding boundaries: score selection
 * materializes log(sqrt(softplus(logit))) in FP32, then the native top-k
 * consumer separately normalizes and scales routing weights. Hash routing
 * indexes the original token coordinate, not the compact participant row.
 */
#pragma once

#include "CUDAOriginalRouterTopK.cuh"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::moe
{
    enum class ScoredRouterRanking { BlockTournament, WarpTournament };

    /** @brief One CTA's workspace; concurrent rows may not share the bank. */
    template<int Experts, int TopK, int Threads> struct ScoredRouterRowScratch
    {
        static_assert(Threads > 0 && (Threads & (Threads - 1)) == 0);
        float scores[Experts]; ///< Positive routing scores in original expert order.
        float keys[Experts]; ///< Bias-adjusted selection keys; selection invalidates one key per iteration.
        int chosen[TopK]; ///< Original expert IDs of selected routes.
        float bestValue[Threads]; ///< Reduction tree values for one iteration.
        int bestIndex[Threads]; ///< Original expert ID breaks equal-value ties.
    };

    /** @brief Read-only selection operands and logical routing dimensions. */
    struct ScoredRouterRowSelection
    {
        int experts, topK;
        const float *bias;
        const std::int32_t *hashTable;
        int hashVocabulary;
        const std::int32_t *tokens;
        const float *imageBias;
        std::int32_t imageBase, imageCount;
    };

    /**
     * @brief Materialize the exact masked log score vector for one live row.
     * @param logits Exact mutable row owned by this CTA, in original expert order.
     * @param tokenRow Original sequence coordinate (not the compact route row).
     * @param selection Score/hash/image policy and its immutable inputs.
     * @param scratch Private CTA bank. Caller joins between successive uses.
     * @details All lanes participate with the original power-of-two CTA width.
     * The owner has already authenticated positive dimensions and live rows.
     */
    template<ScoredRouterRanking Ranking = ScoredRouterRanking::BlockTournament, int Experts, int TopK, int Threads>
    __device__ __forceinline__ void transformScoredRouterRow(float *logits, int tokenRow,
        const ScoredRouterRowSelection &selection, ScoredRouterRowScratch<Experts, TopK, Threads> &scratch)
    {
        const int numExperts = selection.experts;
        const int topK = selection.topK;
        auto &scores = scratch.scores;
        auto &keys = scratch.keys;
        auto &chosen = scratch.chosen;
        auto &bestValue = scratch.bestValue;
        auto &bestIndex = scratch.bestIndex;
        bool imageRow = false;
        if (selection.imageBias && selection.tokens)
        {
            const std::int32_t token = selection.tokens[tokenRow];
            imageRow = token >= selection.imageBase && token < selection.imageBase + selection.imageCount;
        }
        const bool hashed = selection.hashTable && !imageRow;
        const float *selectBias = imageRow ? selection.imageBias : selection.bias;
        for (int expert = threadIdx.x; expert < numExperts; expert += blockDim.x)
        {
            const float x = logits[expert];
            const float s = sqrtf(x > 20.0f ? x : log1pf(expf(x)));
            scores[expert] = s;
            keys[expert] = hashed ? 0.0f : s + selectBias[expert];
        }
        __syncthreads();
        if (hashed)
        {
            if (threadIdx.x == 0)
            {
                const int token = selection.tokens[tokenRow];
                if (token < 0 || token >= selection.hashVocabulary) __trap();
                for (int k = 0; k < topK; ++k)
                    chosen[k] = selection.hashTable[static_cast<std::size_t>(token) * topK + k];
            }
        }
        else if constexpr (Ranking == ScoredRouterRanking::WarpTournament)
        {
            // Same stable (score, ID) comparison; publish chosen slots once per row.
            selectOriginalRouterTopK<Experts>(keys, numExperts, topK, chosen, bestValue);
        }
        else
        {
            for (int k = 0; k < topK; ++k)
            {
                float value = -INFINITY;
                int index = numExperts;
                for (int expert = threadIdx.x; expert < numExperts; expert += blockDim.x)
                    if (keys[expert] > value || (keys[expert] == value && expert < index))
                    {
                        value = keys[expert];
                        index = expert;
                    }
                bestValue[threadIdx.x] = value;
                bestIndex[threadIdx.x] = index;
                __syncthreads();
                for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
                {
                    if (threadIdx.x < stride)
                    {
                        const float other = bestValue[threadIdx.x + stride];
                        const int otherIndex = bestIndex[threadIdx.x + stride];
                        if (other > bestValue[threadIdx.x] ||
                            (other == bestValue[threadIdx.x] && otherIndex < bestIndex[threadIdx.x]))
                        {
                            bestValue[threadIdx.x] = other;
                            bestIndex[threadIdx.x] = otherIndex;
                        }
                    }
                    __syncthreads();
                }
                if (threadIdx.x == 0)
                {
                    chosen[k] = bestIndex[0];
                    keys[bestIndex[0]] = -INFINITY;
                }
                __syncthreads();
            }
        }
        __syncthreads();
        for (int expert = threadIdx.x; expert < numExperts; expert += blockDim.x)
        {
            bool selected = false;
            for (int k = 0; k < topK; ++k) selected |= chosen[k] == expert;
            logits[expert] = selected ? logf(scores[expert]) : -1.0e30f;
        }
    }
}
