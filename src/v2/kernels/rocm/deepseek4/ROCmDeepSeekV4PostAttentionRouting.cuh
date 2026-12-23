/**
 * @file ROCmDeepSeekV4PostAttentionRouting.cuh
 * @brief Participant-local HIP scored routing arithmetic for one already-owned live row.
 *
 * This body preserves the original two rounding boundaries: score selection
 * materializes log(sqrt(softplus(logit))) in FP32, then the native top-k
 * consumer separately normalizes and scales routing weights. Hash routing
 * indexes the original token coordinate, not the compact participant row.
 * All subgroup operations pin the 32-lane arithmetic width so wave32 and
 * wave64 devices produce identical selection and reduction order.
 */
#pragma once

#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/deepseek4/DeepSeekV4KVFormat.h"
#include "kernels/rocm/ROCmResidentTeam.cuh"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace llaminar2::rocm::moe
{
    inline constexpr std::uint64_t kRouterWarpMask = 0xffffffffffffffffull;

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
     */
    template<int Experts, int TopK, int Threads>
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
                if (token < 0 || token >= selection.hashVocabulary) __builtin_trap();
                for (int k = 0; k < topK; ++k)
                    chosen[k] = selection.hashTable[static_cast<std::size_t>(token) * topK + k];
            }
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

    /** @return True when the candidate wins the original stable (value, ID) comparison. */
    __device__ __forceinline__ bool betterOriginalRouterCandidate(
        float candidate_value, int candidate_id, float best_value, int best_id)
    {
        return candidate_value > best_value ||
               (candidate_value == best_value && candidate_id < best_id);
    }

    /** @brief Stable warp tournament in original expert-ID order, pinned to 32 lanes. */
    template<int ExpertCapacity>
    __device__ __forceinline__ void selectOriginalRouterTopK(
        float *__restrict__ values, int num_experts, int top_k,
        int *__restrict__ selected, float *__restrict__ selected_weights)
    {
        constexpr int kWarpWidth = 32;
        const int lane = threadIdx.x & (kWarpWidth - 1);
        const int warp_id = threadIdx.x / kWarpWidth;
        if (warp_id == 0)
        {
            for (int k = 0; k < top_k; ++k)
            {
                float best_value = -INFINITY;
                int best = ExpertCapacity;
                for (int expert = lane; expert < num_experts; expert += kWarpWidth)
                {
                    const float value = values[expert];
                    if (betterOriginalRouterCandidate(value, expert, best_value, best))
                    {
                        best_value = value;
                        best = expert;
                    }
                }
                for (int offset = kWarpWidth / 2; offset > 0; offset >>= 1)
                {
                    const float other_value = __shfl_down_sync(kRouterWarpMask, best_value, offset, kWarpWidth);
                    const int other_id = __shfl_down_sync(kRouterWarpMask, best, offset, kWarpWidth);
                    if (betterOriginalRouterCandidate(other_value, other_id, best_value, best))
                    {
                        best_value = other_value;
                        best = other_id;
                    }
                }
                const int winner = __shfl_sync(kRouterWarpMask, best, 0, kWarpWidth);
                if (lane == 0)
                {
                    selected[k] = best;
                    selected_weights[k] = best_value;
                }
                for (int expert = lane; expert < num_experts; expert += kWarpWidth)
                    if (expert == winner) values[expert] = -INFINITY;
                __syncwarp();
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
        if constexpr (JoinAfter) __syncthreads();
    }

    /**
     * @brief Publish one original FP32 score from prepared BF16 weights.
     * @param hidden Exact original FP32 row.
     * @param gate Prepared immutable BF16 expert row.
     * @param destination The original FP32 logit for these logical coordinates.
     * @param width Original positive hidden width.
     * @param warpSums CTA-owned storage; reusable only after lane zero finishes the reduction.
     */
    __device__ __forceinline__ void publishOriginalBF16RouterLogit(const float *hidden,
        const std::uint16_t *gate, float *destination, int width, float (&warpSums)[32])
    {
        namespace qat = ::llaminar2::deepseek4::qat;
        float sum = 0.0f;
        for (int j = threadIdx.x; j < width; j += blockDim.x)
            sum += hidden[j] * qat::decodeBF16(gate[j]);
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(kRouterWarpMask, sum, offset, 32);
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int warps = blockDim.x >> 5;
        if (lane == 0) warpSums[warp] = sum;
        __syncthreads();
        if (warp == 0)
        {
            float result = lane < warps ? warpSums[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1)
                result += __shfl_down_sync(kRouterWarpMask, result, offset, 32);
            if (lane == 0) *destination = result;
        }
    }

    inline constexpr unsigned kBF16RouterRowTile = 4u;

    /**
     * @brief Publish a live token tile against one original BF16 expert row.
     * Each CTA loads an expert coefficient once for up to four independent
     * FP32 rows. Per-row increasing-K FMA chains, warp shuffle edges and
     * the final inter-warp fold are unchanged from the one-row primitive.
     * @param hidden First live FP32 activation row, with row pitch width.
     * @param gate One prepared immutable BF16 expert row.
     * @param destination First live FP32 result for this expert.
     * @param width Original hidden-state extent, also the activation pitch.
     * @param scorePitch Original distance between successive token logits for this expert.
     * @param live Number of live token rows in this tile, from one to four.
     * @param warpSums CTA-private scratch, reusable after the caller joins all lanes.
     * @pre All lanes run with the original router block width and the same live extent.
     */
    __device__ __forceinline__ void publishOriginalBF16RouterLogitTile(const float *hidden,
        const std::uint16_t *gate, float *destination, int width, unsigned scorePitch,
        unsigned live, float (&warpSums)[kBF16RouterRowTile][32])
    {
        namespace qat = ::llaminar2::deepseek4::qat;
        float sums[kBF16RouterRowTile]{};
        for (int j = threadIdx.x; j < width; j += blockDim.x)
        {
            const float coefficient = qat::decodeBF16(gate[j]);
#pragma unroll
            for (unsigned row = 0; row < kBF16RouterRowTile; ++row)
                if (row < live)
                    sums[row] += hidden[static_cast<std::size_t>(row) * width + j] * coefficient;
        }

        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int warps = blockDim.x >> 5;
#pragma unroll
        for (unsigned row = 0; row < kBF16RouterRowTile; ++row)
        {
            if (row < live)
            {
                float sum = sums[row];
                for (int offset = 16; offset > 0; offset >>= 1)
                    sum += __shfl_down_sync(kRouterWarpMask, sum, offset, 32);
                if (lane == 0) warpSums[row][warp] = sum;
            }
        }
        __syncthreads();
        if (warp == 0)
        {
#pragma unroll
            for (unsigned row = 0; row < kBF16RouterRowTile; ++row)
            {
                if (row < live)
                {
                    float sum = lane < warps ? warpSums[row][lane] : 0.0f;
                    for (int offset = 16; offset > 0; offset >>= 1)
                        sum += __shfl_down_sync(kRouterWarpMask, sum, offset, 32);
                    if (lane == 0) destination[static_cast<std::size_t>(row) * scorePitch] = sum;
                }
            }
        }
    }
} // namespace llaminar2::rocm::moe

namespace llaminar2::deepseek4::rocm::post_attention
{
    namespace routing = ::llaminar2::rocm::moe;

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
     * @param a Original logit and immutable router-policy operands; all HIP-owned or explicitly mapped.
     * @param rows Exact active prefix, never retained bucket capacity.
     * @param scratch This CTA's exclusive score/selection backing.
     * @param grid The parent's publication frontier shared by subsequent GPU and CPU operands.
     */
    template<int Experts, int TopK, int Threads>
    __device__ __forceinline__ void publishScoredPostAttentionRoutes(const ScoredPostAttentionRoutes &a,
        unsigned rows, ScoredPostAttentionScratch<Experts, TopK, Threads> &scratch, ::llaminar2::rocm::ResidentTeam grid)
    {
        for (auto row = grid.rank; row < rows; row += grid.size)
        {
            auto *const logits = a.logits + static_cast<std::size_t>(row) * a.selection.experts;
            const auto first = static_cast<std::size_t>(row) * a.selection.topK;
            routing::transformScoredRouterRow(logits, static_cast<int>(row), a.selection, scratch.scored);
            __syncthreads();
            routing::publishOriginalRouterTopKRow(logits, a.selection.experts, a.selection.topK, true,
                scratch.selected, [&](int k, int expert, float probability) {
                    a.ids[first + k] = static_cast<float>(expert);
                    a.weights[first + k] = a.routeScale == 1.0f ? probability : __fmul_rn(probability, a.routeScale);
                });
        }
        grid.sync();
    }
} // namespace llaminar2::deepseek4::rocm::post_attention
