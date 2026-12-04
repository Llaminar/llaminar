/**
 * @file CUDAOriginalRouterTopK.cuh
 * @brief Stable single-row top-k and softmax arithmetic for native CUDA router owners.
 *
 * Selection, logits-to-probabilities conversion and optional top-k
 * normalization are separate rounded operations. The canonical route
 * writer applies DeepSeek's optional authored scale only after those steps.
 */
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace llaminar2::cuda::moe
{
    /** @return True when the candidate wins the original stable (value, ID) comparison. */
    __device__ __forceinline__ bool betterOriginalRouterCandidate(
        float candidate_value,
        int candidate_id,
        float best_value,
        int best_id)
    {
        return candidate_value > best_value ||
               (candidate_value == best_value && candidate_id < best_id);
    }

    /** @brief Stable warp tournament in original expert-ID order. */
    template<int ExpertCapacity>
    __device__ __forceinline__ void selectOriginalRouterTopK(
        float *__restrict__ values,
        int num_experts,
        int top_k,
        int *__restrict__ selected,
        float *__restrict__ selected_weights)
    {
        constexpr unsigned kFullWarpMask = 0xffffffffu;
        constexpr int kWarpWidth = 32;
        const int lane = threadIdx.x & (kWarpWidth - 1);
        const int warp_id = threadIdx.x / kWarpWidth;

        /*
         * Router rows are independent and the grid supplies thousands of
         * blocks during prefill, so block-level parallelism is already ample.
         * Within a row, one warp can scan all supported experts with a stable
         * strided tournament.  This removes the two CTA barriers that the
         * former eight-warp merge paid for every selected slot.  The remaining
         * block barrier publishes the complete selected table once.
         *
         * This is not a reduced-capability path: lanes stride over the whole
         * `num_experts` range, including the supported 257..1024 geometries.
         */
        if (warp_id == 0)
        {
            for (int k = 0; k < top_k; ++k)
            {
                float best_value = -INFINITY;
                int best = ExpertCapacity;
                for (int expert = lane;
                     expert < num_experts;
                     expert += kWarpWidth)
                {
                    const float value = values[expert];
                    if (betterOriginalRouterCandidate(
                            value,
                            expert,
                            best_value,
                            best))
                    {
                        best_value = value;
                        best = expert;
                    }
                }

                for (int offset = kWarpWidth / 2;
                     offset > 0;
                     offset >>= 1)
                {
                    const float other_value =
                        __shfl_down_sync(
                            kFullWarpMask,
                            best_value,
                            offset);
                    const int other_id =
                        __shfl_down_sync(
                            kFullWarpMask,
                            best,
                            offset);
                    if (betterOriginalRouterCandidate(
                            other_value,
                            other_id,
                            best_value,
                            best))
                    {
                        best_value = other_value;
                        best = other_id;
                    }
                }

                const int winner =
                    __shfl_sync(kFullWarpMask, best, 0);
                if (lane == 0)
                {
                    selected[k] = best;
                    selected_weights[k] = best_value;
                }
                for (int expert = lane;
                     expert < num_experts;
                     expert += kWarpWidth)
                {
                    if (expert == winner)
                        values[expert] = -INFINITY;
                }
                __syncwarp(kFullWarpMask);
            }
        }
        __syncthreads();
    }

    /** @brief Private CTA bank sized to the complete admitted original expert and top-k axis. */
    template<int Experts, int TopK, int Threads> struct OriginalRouterTopKScratch
    {
        float values[Experts];
        float reductions[Threads];
        int selected[TopK];
        float weights[TopK];
    };

    /**
     * @brief Replace one row of logits with original probabilities and publish each selected route.
     * @tparam JoinAfter Join this CTA before its scratch is reused by an enclosing program.
     * @param logits Exact mutable FP32 row in original expert order.
     * @param experts Original positive expert count, including unselected experts.
     * @param topK Exact number of selected routes; ties use the smaller expert ID.
     * @param normalize Apply the established ordered selected-sum normalization.
     * @param scratch This CTA's exclusive reduction and selection state.
     * @param publish Lane-zero callback, called once per original route slot in order.
     * @pre Whole CTA, original 256-thread arithmetic tree, and authenticated geometry.
     */
    template<int Experts, int TopK, int Threads, bool JoinAfter = true, class Publish>
    __device__ __forceinline__ void publishOriginalRouterTopKRow(float *logits, int experts,
        int topK, bool normalize, OriginalRouterTopKScratch<Experts, TopK, Threads> &scratch, Publish publish)
    {
        auto &values = scratch.values;
        auto &reductions = scratch.reductions;
        auto &selected = scratch.selected;
        auto &weights = scratch.weights;
        for (int expert = threadIdx.x; expert < experts; expert += blockDim.x)
            values[expert] = logits[expert];
        __syncthreads();
        // Rank raw logits, not rounded probabilities; probabilities can tie
        // after their reduction even when the original logits did not.
        selectOriginalRouterTopK<Experts>(values, experts, topK, selected, weights);
        const float maximum = weights[0];
        float sum = 0.0f;
        for (int expert = threadIdx.x; expert < experts; expert += blockDim.x)
        {
            const float exponential = expf(logits[expert] - maximum);
            values[expert] = exponential;
            sum += exponential;
        }
        reductions[threadIdx.x] = sum;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
        {
            if (threadIdx.x < stride) reductions[threadIdx.x] += reductions[threadIdx.x + stride];
            __syncthreads();
        }
        const float denominator = reductions[0];
        for (int expert = threadIdx.x; expert < experts; expert += blockDim.x)
        {
            const float probability = denominator > 0.0f ? values[expert] / denominator : 0.0f;
            values[expert] = probability;
            logits[expert] = probability;
        }
        __syncthreads();
        if (threadIdx.x == 0u)
        {
            float selectedSum = 0.0f;
            for (int k = 0; k < topK; ++k)
            {
                weights[k] = values[selected[k]];
                selectedSum += weights[k];
            }
            for (int k = 0; k < topK; ++k)
            {
                const float probability = normalize && selectedSum > 0.0f ? weights[k] / selectedSum : weights[k];
                publish(k, selected[k], probability);
            }
        }
        // Standalone kernels retire immediately; resident callers reuse this bank.
        if constexpr (JoinAfter) __syncthreads();
    }
} // namespace llaminar2::cuda::moe
