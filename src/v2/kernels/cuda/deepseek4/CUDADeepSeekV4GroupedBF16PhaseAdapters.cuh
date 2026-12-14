/** @file CUDADeepSeekV4GroupedBF16PhaseAdapters.cuh
 * @brief Width-specific adapters compiled only by the 384-lane grouped post.
 *
 * The common 256-lane stage headers retain their original code generation.
 * Here the first eight warps preserve the original arithmetic trees while
 * joining at a named 256-lane barrier; rounded-plane publication uses all 384.
 */
#pragma once

namespace llaminar2::deepseek4::cuda::post_attention::grouped_bf16_phases
{
namespace masked_router
{
    using ::llaminar2::cuda::FullBlockPhase;
    using ::llaminar2::cuda::moe::betterOriginalRouterCandidate;
    using ::llaminar2::cuda::moe::OriginalRouterTopKScratch;
    using ::llaminar2::cuda::moe::ScoredRouterRowSelection;
    using ::llaminar2::cuda::moe::ScoredRouterRowScratch;

    template<int ExpertCapacity, class Phase = FullBlockPhase>
    __device__ __forceinline__ void selectMaskedRouterTopK(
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
        Phase::join();
    }

    template<int Experts, int TopK, int Threads, bool JoinAfter = true, class Phase = FullBlockPhase, class Publish>
    __device__ __forceinline__ void publishOriginalRouterTopKRow(float *logits, int experts,
        int topK, bool normalize, OriginalRouterTopKScratch<Experts, TopK, Threads> &scratch, Publish publish)
    {
        auto &values = scratch.values;
        auto &reductions = scratch.reductions;
        auto &selected = scratch.selected;
        auto &weights = scratch.weights;
        const auto width = Phase::width();
        for (int expert = threadIdx.x; expert < experts; expert += width)
            values[expert] = logits[expert];
        Phase::join();
        // Rank raw logits, not rounded probabilities; probabilities can tie
        // after their reduction even when the original logits did not.
        selectMaskedRouterTopK<Experts, Phase>(values, experts, topK, selected, weights);
        const float maximum = weights[0];
        float sum = 0.0f;
        for (int expert = threadIdx.x; expert < experts; expert += width)
        {
            const float exponential = expf(logits[expert] - maximum);
            values[expert] = exponential;
            sum += exponential;
        }
        reductions[threadIdx.x] = sum;
        Phase::join();
        for (int stride = width / 2; stride > 0; stride >>= 1)
        {
            if (threadIdx.x < stride) reductions[threadIdx.x] += reductions[threadIdx.x + stride];
            Phase::join();
        }
        const float denominator = reductions[0];
        for (int expert = threadIdx.x; expert < experts; expert += width)
        {
            const float probability = denominator > 0.0f ? values[expert] / denominator : 0.0f;
            values[expert] = probability;
            logits[expert] = probability;
        }
        Phase::join();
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
        if constexpr (JoinAfter) Phase::join();
    }

    template<int Experts, int TopK, int Threads, class Phase = FullBlockPhase>
    __device__ __forceinline__ void transformScoredRouterRow(float *logits, int tokenRow,
        const ScoredRouterRowSelection &selection, ScoredRouterRowScratch<Experts, TopK, Threads> &scratch)
    {
        const auto width = Phase::width();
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
        for (int expert = threadIdx.x; expert < numExperts; expert += width)
        {
            const float x = logits[expert];
            const float s = sqrtf(x > 20.0f ? x : log1pf(expf(x)));
            scores[expert] = s;
            keys[expert] = hashed ? 0.0f : s + selectBias[expert];
        }
        Phase::join();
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
        else
        {
            for (int k = 0; k < topK; ++k)
            {
                float value = -INFINITY;
                int index = numExperts;
                for (int expert = threadIdx.x; expert < numExperts; expert += width)
                    if (keys[expert] > value || (keys[expert] == value && expert < index))
                    {
                        value = keys[expert];
                        index = expert;
                    }
                bestValue[threadIdx.x] = value;
                bestIndex[threadIdx.x] = index;
                Phase::join();
                for (int stride = width / 2; stride > 0; stride >>= 1)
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
                    Phase::join();
                }
                if (threadIdx.x == 0)
                {
                    chosen[k] = bestIndex[0];
                    keys[bestIndex[0]] = -INFINITY;
                }
                Phase::join();
            }
        }
        Phase::join();
        for (int expert = threadIdx.x; expert < numExperts; expert += width)
        {
            bool selected = false;
            for (int k = 0; k < topK; ++k) selected |= chosen[k] == expert;
            logits[expert] = selected ? logf(scores[expert]) : -1.0e30f;
        }
    }
}

namespace masked_projection
{
    using namespace ::llaminar2::cuda::resident_projection;

    template<fp::NativeWeight Format, class Phase, class Input, unsigned Rows>
    __device__ __forceinline__ void publishResidentFloatingTile(const ResidentProjection &p, Input input,
        unsigned reduction, unsigned firstRow, unsigned liveRows, unsigned firstColumn,
        float (&tile)[Rows][kResidentProjectionThreads])
    {
        const unsigned thread = threadIdx.x, lane = thread & 31u;
        const unsigned column = firstColumn + thread / 32u;
        const bool owns = column < p.columns;
        const auto weight = static_cast<std::size_t>(column) * reduction;
        float chains[Rows][kResidentFloatingLaneParts] = {};
        // Register prefetch of the next K step's activations and weights; the
        // staged values, their consumers and every chain's order are unchanged.
        float act[Rows], w[kResidentFloatingLaneParts];
        const auto fetch = [&](unsigned start) {
            const unsigned k = start + thread;
#pragma unroll
            for (unsigned r = 0u; r < Rows; ++r)
                act[r] = r < liveRows && k < reduction ? input(firstRow + r, k) : 0.0f;
#pragma unroll
            for (unsigned part = 0u; part < kResidentFloatingLaneParts; ++part)
            {
                const unsigned staged = lane + part * 32u;
                w[part] = owns && start + staged < reduction ? fp::readWeight<Format>(p.floating, weight + start + staged) : 0.0f;
            }
        };
        fetch(0u);
        for (unsigned start = 0u; start < reduction; start += kResidentProjectionThreads)
        {
#pragma unroll
            for (unsigned r = 0u; r < Rows; ++r)
                tile[r][thread] = act[r];
            float current[kResidentFloatingLaneParts];
#pragma unroll
            for (unsigned part = 0u; part < kResidentFloatingLaneParts; ++part) current[part] = w[part];
            Phase::join();
            if (start + kResidentProjectionThreads < reduction) fetch(start + kResidentProjectionThreads);
            if (owns)
            {
#pragma unroll
                for (unsigned part = 0u; part < kResidentFloatingLaneParts; ++part)
                {
                    const unsigned staged = lane + part * 32u;
                    if (start + staged < reduction)
                    {
#pragma unroll
                        for (unsigned r = 0u; r < Rows; ++r)
                            chains[r][part] += tile[r][staged] * current[part];
                    }
                }
            }
            Phase::join();
        }
        if (!owns) return;
#pragma unroll
        for (unsigned r = 0u; r < Rows; ++r)
        {
            if (r >= liveRows) break;
            // Original pairings: (L, L+128), (L+64, L+192), (L+32, L+160), (L+96, L+224).
            const float low = (chains[r][0] + chains[r][4]) + (chains[r][2] + chains[r][6]);
            const float high = (chains[r][1] + chains[r][5]) + (chains[r][3] + chains[r][7]);
            float result = low + high;
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
                result += __shfl_down_sync(0xffffffffu, result, stride);
            if (!lane) p.output[static_cast<std::size_t>(firstRow + r) * p.columns + column] = result;
        }
    }
}

namespace masked_dense
{
    using namespace ::llaminar2::deepseek4::cuda::post_attention::inline_dense;

    __device__ __forceinline__ void publishRounded(const float *input, std::uint16_t *plane,
        unsigned width, unsigned rows, cooperative_groups::grid_group grid)
    {
        const unsigned pairs = (width + 1u) / 2u;
        const auto stride = prefillPostRoundedStride(width);
        const auto first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        for (auto v = first; v < static_cast<std::size_t>(rows) * pairs; v += gridDim.x * blockDim.x)
        {
            const auto row = v / pairs;
            const auto k = 2u * (v % pairs);
            const auto *const from = input + row * width + k;
            auto *const to = plane + row * stride + k;
            *reinterpret_cast<std::uint32_t *>(to) = pairRN(from[0], k + 1u < width ? from[1] : 0.f);
        }
        grid.sync();
    }

    template<class Phase = ::llaminar2::cuda::FullBlockPhase>
    __device__ __forceinline__ void project(const Projection &p, Scratch &s, unsigned id, unsigned liveRows,
        const std::uint16_t *plane)
    {
        const auto stride = ceilTiles(p.columns, Columns);
        const auto row = id / stride * Rows, column = id % stride * Columns;
        const auto lane = threadIdx.x & 31u, warpColumn = (threadIdx.x >> 5u) * 8u;
        float c[2][4]{};
        for (unsigned k0 = 0; k0 < p.reduction; k0 += K)
        {
            issueRoundedA(p, s, plane, row, k0, liveRows);
            stageB(p, s, column, k0);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            Phase::join();
#pragma unroll 1
            for (unsigned k = 0; k < K; k += 16u)
            {
                unsigned b0, b1;
                const auto src = address(s.b + word(warpColumn + (lane & 7u), k + ((lane >> 3u) & 1u) * 8u));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                    : "=r"(b0), "=r"(b1) : "r"(src) : "memory");
#pragma unroll
                for (unsigned m = 0; m < 2u; ++m) step(s.a, m * 16u, k, lane, b0, b1, c[m]);
            }
            Phase::join(); // Both operands are dead before this bank can be overwritten.
        }
#pragma unroll
        for (unsigned m = 0; m < 2u; ++m)
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
            {
                const auto r = row + m * 16u + (lane >> 2u) + (j >> 1u) * 8u;
                const auto n = column + warpColumn + (lane & 3u) * 2u + (j & 1u);
                if (r < liveRows && n < p.columns)
                    p.output[static_cast<std::size_t>(r) * p.columns + n] = c[m][j];
            }
    }
}
} // namespace llaminar2::deepseek4::cuda::post_attention::grouped_bf16_phases
