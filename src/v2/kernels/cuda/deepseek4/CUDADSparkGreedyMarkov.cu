/**
 * @file CUDADSparkGreedyMarkov.cu
 * @brief One physical CUDA grid for the exact DSpark singleton-q recurrence.
 *
 * The row update is inherently ordered, but the vocabulary and source
 * reductions remain distributed across live CTAs/warps. All boundary values
 * retain the existing W1, W2, confidence, argmax and proposal rounding laws.
 */
#include <cuda_fp16.h>
#include "CUDADSparkGreedyMarkov.h"
#include "CUDADeepSeekV4DraftHead.cuh"
#include "CUDADeepSeekV4DSparkMarkovMath.cuh"
#include "CUDADeepSeekV4SplitVocabulary.cuh"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/NativeEmbeddingDecode.h"
#include "kernels/common/ServingStepRules.h"
#include "kernels/cuda/gemm/CUDADenseK32Activation.cuh"
#include "kernels/cuda/gemm/CUDAOriginalDecodeProjection.cuh"
#include "kernels/cuda/ops/CUDASamplingCommon.cuh"

#include <cooperative_groups.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace llaminar2::deepseek4
{
namespace
{
    namespace projection = ::llaminar2::cuda::retained_projection;
    namespace fp = ::llaminar2::cuda::floating_projection;
    using Boundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    constexpr unsigned threads = fp::kOriginalBlockThreads;
    constexpr unsigned warps = threads / 32u;

    /** @brief Device image: persistent original operands, no host or graph scheduling state. */
    struct NativeArgs
    {
        DSparkMarkovOperands base;
        projection::DecodeProjection w2;
        const void *w1;
        TensorType w1Type;
        std::size_t w1Stride;
        int rows;
        int requests;
        int blockStride;
        const std::int32_t *anchor;
        std::int8_t *codes;
        float *scales;
        std::int32_t *partialIds;
        float *partialValues;
        int supportStride;
        std::int32_t *support;
        float *probability;
        std::int32_t *proposal;
        int firstColumn, endColumn; ///< Columns of this card.
        PeerPushBinding peer;       ///< Without endpoints this card has the whole vocabulary.
        CUDADraftHeadPlane bias;    ///< Eight-bit W2 of these columns, for the kernel that holds it.
    };

    constexpr int kHeldConfidence = 4608; ///< Widest confidence operand that a block holds. The release model has 4096 + 256.
    constexpr unsigned kResidents = CUDADSparkGreedyMarkovProgram::kResidentBlocks;

    /** @brief One CTA owns its current Q8 tile and final vocabulary winner. */
    struct MarkovScratch
    {
        float kpart[projection::kPartitionChunk][32];
        float warpValues[warps];
        int warpIds[warps];
        float confidenceInput[kHeldConfidence], confidenceWeight[kHeldConfidence]; ///< Operands of the confidence, for publishHeldConfidence().
    };

    /** @brief Decode the existing native W1 source row, without another target-side table. */
    __device__ __forceinline__ float inputColumn(const NativeArgs &a, int token, int column)
    {
        const auto *const row = static_cast<const unsigned char *>(a.w1) + std::size_t(token) * a.w1Stride;
        switch (a.w1Type)
        {
        case TensorType::FP32: return reinterpret_cast<const float *>(row)[column];
        case TensorType::BF16: return math::bf16ToFloat(reinterpret_cast<const std::uint16_t *>(row)[column]);
        case TensorType::Q8_0: return native_embedding::decode<TensorType::Q8_0>(row, column, {});
        default: __trap(); return 0.f;
        }
    }

    /**
     * @brief cuda_markov::publishConfidence() by a whole block, with the bits of its chains.
     *
     * One warp reads 136 steps there, and each step waits for the one before: about 0.1 ms per row for which the whole grid waits. Here all threads fetch the
     * operands at once and the first warp runs the same chains from shared memory.
     */
    template <class Scratch, class Embedding>
    __device__ __forceinline__ void publishHeldConfidence(const DSparkMarkovOperands &a, Scratch &s, const Embedding &embedding, bool observe = true)
    {
        const int width = a.hidden + a.rank, t = static_cast<int>(threadIdx.x);
#pragma unroll 8
        for (int c = t; c < width; c += static_cast<int>(threads))
        {
            const float input = c < a.hidden ? a.preNorm[c] : embedding(c - a.hidden);
            float first, second = input; // The chain adds first * second.
            if (a.confidenceFormat == WeightFormat::Q8_0)
            {
                const auto *b = static_cast<const std::uint8_t *>(a.confidenceWeight) + static_cast<std::size_t>(c / 32) * math::kQ8BlockBytes;
                first = math::halfToFloat(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
                second = static_cast<float>(static_cast<std::int8_t>(b[2 + (c & 31)])) * input;
            }
            else
                first = a.confidenceFormat == WeightFormat::BF16 ? math::bf16ToFloat(static_cast<const std::uint16_t *>(a.confidenceWeight)[c])
                                                                : static_cast<const float *>(a.confidenceWeight)[c];
            s.confidenceWeight[c] = first;
            s.confidenceInput[c] = second;
        }
        __syncthreads();
        if (t < 32)
        {
            float sum = 0.0f;
            for (int c = t; c < width; c += 32) sum = fmaf(s.confidenceWeight[c], s.confidenceInput[c], sum);
#pragma unroll
            for (int stride = 16; stride > 0; stride /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, stride);
            if (!t) *a.confidence = sum;
        }
        if (observe) // The complete operand of the row stays readable.
            for (int c = t; c < width; c += static_cast<int>(threads)) a.confidenceInput[c] = c < a.hidden ? a.preNorm[c] : embedding(c - a.hidden);
        __syncthreads();
    }

    /** @brief Block zero: the best token of all blocks and cards becomes the proposal of this row. It has no operands of a confidence at this time. */
    template <class Scratch>
    __device__ __forceinline__ void publishWinner(const NativeArgs &a, int row, Scratch &scratch)
    {
        CudaArgmaxPair final{-FLT_MAX, INT_MAX};
        for (auto b = threadIdx.x; b < gridDim.x; b += blockDim.x)
            if (argmax_better(a.partialValues[b], a.partialIds[b], final.value, final.index)) final = {a.partialValues[b], a.partialIds[b]};
        final = cuda_argmax_block_reduce(final, scratch.warpValues, scratch.warpIds);
        if (a.peer.endpoints) final = bestOfParticipants(a.peer, final, scratch.confidenceWeight);
        if (threadIdx.x) return;
        if (final.index < 0 || final.index >= a.base.vocab) __trap();
        const auto slot = static_cast<std::size_t>(row) * a.supportStride;
        a.support[slot] = final.index;
        a.probability[slot] = 1.f;
        a.proposal[row] = final.index;
    }

    /** @brief Exact standalone FP32 column tree with eight physically independent columns per CTA. */
    template<fp::NativeWeight Format>
    __device__ __forceinline__ float biasColumn(const NativeArgs &a, unsigned column)
    {
        const auto first = std::size_t(column) * a.base.rank;
        return fp::originalWarpDot(a.base.rank, [&](int k) { return a.base.embedding[k]; },
            [&](int k) { return fp::readWeight<Format>(a.w2.floatingWeights, first + k); });
    }

    /** Rank of the release model. Each lane of the column dot then owns one operand in each of the eight sections of a block. */
    constexpr int kHeldRank = 256;
    constexpr unsigned kHeldSections = kHeldRank / 32;
    static_assert(kHeldRank == int(fp::kOriginalBlockThreads));

    /** @return floating_projection::originalWarpDot() of one 256-wide column, whose operands this lane already holds. */
    __device__ __forceinline__ float heldColumnDot(const float (&embedding)[kHeldSections], const float (&weight)[kHeldSections])
    {
        float v[kHeldSections];
#pragma unroll
        for (unsigned s = 0; s < kHeldSections; ++s)
        {
            float value = 0.0f;
            value += embedding[s] * weight[s];
            v[s] = value;
        }
        const float low = (v[0] + v[4]) + (v[2] + v[6]);
        const float high = (v[1] + v[5]) + (v[3] + v[7]);
        float result = low + high;
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) result += __shfl_down_sync(0xffffffffu, result, stride);
        return result;
    }

    /** @brief Publish the biased original logit and update its lane's fixed-order argmax witness. */
    __device__ __forceinline__ void applyBias(const NativeArgs &a, float *logits, unsigned column, float prior, float bias,
        CudaArgmaxPair &best)
    {
        a.w2.output[column] = bias;
        const float value = __fadd_rn(prior, bias);
        logits[column] = value;
        if (argmax_better(value, static_cast<int>(column), best.value, best.index))
            best = {value, static_cast<int>(column)};
    }

    /** @brief Execute precisely the live float columns or K32 tiles, with no row replay kernel. */
    template<projection::DecodeKind Kind>
    __device__ __forceinline__ CudaArgmaxPair projectAndOffer(const NativeArgs &a, float *logits, MarkovScratch &scratch,
        cooperative_groups::grid_group grid)
    {
        CudaArgmaxPair best{-FLT_MAX, INT_MAX};
        const unsigned lane = threadIdx.x & 31u;
        const unsigned warp = threadIdx.x / 32u;
        if constexpr (Kind == projection::DecodeKind::Q8)
        {
            for (auto k = blockIdx.x * warps + warp; k < unsigned(a.base.rank) / 32u; k += gridDim.x * warps)
                projection::quantizeDenseK32Warp(a.base.embedding[k * 32u + lane], a.codes + k * 32u, a.scales + k, lane);
            grid.sync();
            for (auto tile = blockIdx.x; tile < a.w2.tiles; tile += gridDim.x)
            {
                const unsigned column = tile * 32u + lane;
                const auto bias = projection::foldTile32<false>(a.w2.native, a.w2.partitions, a.w2.blocksPerPartition,
                    tile * 32u, a.codes, a.scales, scratch.kpart);
                if (warp == 0u && column < unsigned(a.base.vocab)) applyBias(a, logits, column, logits[column], bias, best);
            }
        }
        else
        {
            constexpr auto fmt = Kind == projection::DecodeKind::F32 ? fp::NativeWeight::FP32 : fp::NativeWeight::BF16;
            if (a.base.rank == kHeldRank)
            {
                // A warp has about 130 columns per row. Reading them one after the other cost a memory trip per section and column,
                // 0.6 ms per row. Here the operands of several columns are requested together.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
                constexpr unsigned kColumns = 2; // Four of them spill registers on these targets.
#else
                constexpr unsigned kColumns = 4;
#endif
                const unsigned end = static_cast<unsigned>(a.endColumn), stride = gridDim.x * warps;
                float embedding[kHeldSections];
#pragma unroll
                for (unsigned s = 0; s < kHeldSections; ++s) embedding[s] = a.base.embedding[s * 32u + lane];
                for (auto first = unsigned(a.firstColumn) + blockIdx.x * warps + warp; first < end; first += kColumns * stride)
                {
                    float weight[kColumns][kHeldSections], prior[kColumns];
#pragma unroll
                    for (unsigned i = 0; i < kColumns; ++i)
                    {
                        const unsigned column = first + i * stride;
                        prior[i] = !lane && column < end ? logits[column] : 0.f;
#pragma unroll
                        for (unsigned s = 0; s < kHeldSections; ++s)
                            weight[i][s] = column < end
                                ? fp::readWeight<fmt>(a.w2.floatingWeights, std::size_t(column) * kHeldRank + s * 32u + lane) : 0.f;
                    }
#pragma unroll
                    for (unsigned i = 0; i < kColumns; ++i)
                    {
                        const unsigned column = first + i * stride;
                        const float bias = heldColumnDot(embedding, weight[i]);
                        if (!lane && column < end) applyBias(a, logits, column, prior[i], bias, best);
                    }
                }
                return best;
            }
            for (auto column = unsigned(a.firstColumn) + blockIdx.x * warps + warp; column < unsigned(a.endColumn); column += gridDim.x * warps)
            {
                const float bias = biasColumn<fmt>(a, column);
                if (!lane) applyBias(a, logits, column, logits[column], bias, best);
            }
        }
        return best;
    }

    /** @brief One group of 16 bias columns in the byte order of the plane: tensor-core operands and scales of eight blocks of 32 values. */
    struct HeldGroup
    {
        uint4 codes[8][32], scales[2][8];
    };
    /** @brief Shared memory of a block that keeps its bias columns for all rows. Afterwards the operands of a confidence take their place. */
    struct HeldBiasScratch
    {
        union
        {
            HeldGroup groups[CUDADSparkGreedyMarkovProgram::kHeldBiasGroups];
            struct
            {
                float confidenceInput[kHeldConfidence], confidenceWeight[kHeldConfidence];
            };
        };
        uint2 embedding[8][4]; ///< The rounded predecessor row, as the first of eight rows of the second operand.
        float embeddingScale[8];
        float prior[CUDADSparkGreedyMarkovProgram::kHeldBiasGroups * 16];
        float warpValues[warps];
        int warpIds[warps];
    };
    static_assert(sizeof(HeldBiasScratch) <= 48u * 1024u && kHeldRank == CUDADSparkGreedyMarkovProgram::kHeldBiasRank);

    /** @brief Bias, biased logits and best token of one held group. The arithmetic is that of draft_head::project() for one row. */
    __device__ __forceinline__ void offerHeldGroup(const NativeArgs &a, float *logits, const HeldBiasScratch &s, unsigned slot, unsigned column, CudaArgmaxPair &best)
    {
        const unsigned lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
        const auto &held = s.groups[slot];
        float sum[2] = {};
#pragma unroll 2
        for (int b = 0; b < 8; ++b)
        {
            const uint4 w = held.codes[b][lane];
            const uint2 x = g ? make_uint2(0u, 0u) : s.embedding[b][t];
            int dot[4];
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                         : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3]) : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(x.x), "r"(x.y), "r"(0));
            const unsigned pair = reinterpret_cast<const unsigned *>(&held.scales[b >> 2][g])[b & 3];
            sum[0] = fmaf(static_cast<float>(dot[0]), s.embeddingScale[b] * draft_head::halfOf(pair & 0xffffu), sum[0]);
            sum[1] = fmaf(static_cast<float>(dot[2]), s.embeddingScale[b] * draft_head::halfOf(pair >> 16), sum[1]);
        }
        if (t) return; // Lane 4 g has the logits of columns g and g + 8 for row zero.
#pragma unroll
        for (unsigned i = 0; i < 2u; ++i)
            if (const unsigned c = column + g + 8u * i; c < unsigned(a.endColumn)) applyBias(a, logits, c, s.prior[slot * 16u + g + 8u * i], sum[i], best);
    }

    /**
     * @brief The recurrence with eight-bit bias columns in shared memory.
     *
     * The other kernel reads its bias columns again for every row, in several memory trips one after the other: 27 us per row. Here they arrive once. A row then
     * needs its predecessor's embedding and the head logits of the block, which leave together.
     */
    __global__ __launch_bounds__(threads, kResidents) void residentDSparkHeldBiasMarkovKernel(const __grid_constant__ NativeArgs a)
    {
        __shared__ HeldBiasScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31u, workers = gridDim.x - 1u, columns = a.endColumn - a.firstColumn, groups = (columns + 15u) / 16u;
        const unsigned worker = blockIdx.x - 1u; // Huge for block zero.
        constexpr unsigned kGroups = CUDADSparkGreedyMarkovProgram::kHeldBiasGroups;
        const auto groupOf = [&](unsigned slot) { return blockIdx.x ? worker + slot * workers : groups; };
        {
            // The columns leave in two portions: all at once need more registers than three blocks per processor have.
            constexpr unsigned kPortion = (kGroups + 1u) / 2u;
#pragma unroll 1
            for (unsigned first = 0; first < kGroups; first += kPortion)
            {
                uint4 codes[kPortion];
#pragma unroll
                for (unsigned i = 0; i < kPortion; ++i) codes[i] = draft_head::issue(a.bias.codes + std::size_t(groupOf(first + i) < groups ? groupOf(first + i) : 0u) * sizeof(HeldGroup::codes) + 16u * t);
#pragma unroll
                for (unsigned i = 0; i < kPortion; ++i)
                    if (blockIdx.x && first + i < kGroups) scratch.groups[first + i].codes[warp][lane] = codes[i];
            }
            // A group has 16 words of scales, so one thread fetches one of them.
            const unsigned slot = t / 16u, group = groupOf(slot);
            const uint4 scales = draft_head::issue(reinterpret_cast<const std::uint8_t *>(a.bias.scales) + std::size_t(group < groups ? group : 0u) * sizeof(HeldGroup::scales) + 16u * (t % 16u));
            if (blockIdx.x && slot < kGroups) scratch.groups[slot].scales[t % 16u / 8u][t % 8u] = scales;
        }
        for (int row = 0; row < a.rows; ++row)
        {
            const int token = row == 0 ? *a.anchor : a.proposal[row - 1];
            if (token < 0 || token >= a.base.vocab) __trap();
            auto operands = a.base;
            operands.logits += std::ptrdiff_t(row) * columns - a.firstColumn; // Indexed by token.
            CudaArgmaxPair best{-FLT_MAX, INT_MAX};
            const unsigned slot = t / 16u, priorColumn = slot < kGroups ? a.firstColumn + groupOf(slot) * 16u + t % 16u : ~0u;
            const bool hasPrior = slot < kGroups && priorColumn < unsigned(a.endColumn);
            const float prior = hasPrior ? operands.logits[priorColumn] : 0.f;
            const float value = inputColumn(a, token, static_cast<int>(t));
            if (!blockIdx.x) a.base.embedding[t] = value; // For observation.
            else
            {
                float scale;
                const int code = draft_head::roundBlock(value, scale);
                reinterpret_cast<std::int8_t *>(&scratch.embedding[warp][(lane & 15u) / 4u])[(lane & 3u) + (lane >> 4) * 4u] = static_cast<std::int8_t>(code);
                if (!lane) scratch.embeddingScale[warp] = scale * draft_head::kPerScaleUnit;
                if (slot < kGroups) scratch.prior[t] = prior;
                __syncthreads();
#pragma unroll 1
                for (unsigned i = warp; i < kGroups; i += warps)
                    if (groupOf(i) < groups) offerHeldGroup(a, operands.logits, scratch, i, a.firstColumn + groupOf(i) * 16u, best);
            }
            best = cuda_argmax_block_reduce(best, scratch.warpValues, scratch.warpIds);
            if (!t)
            {
                a.partialIds[blockIdx.x] = best.index;
                a.partialValues[blockIdx.x] = best.value;
            }
            grid.sync();
            if (!blockIdx.x) publishWinner(a, row, scratch);
            grid.sync(); // The next row starts from this winner.
        }
        // No row waits for a confidence, so all of them come at the end, one block each. The bias columns are not needed any more.
        if (const int row = static_cast<int>(blockIdx.x); row < a.rows)
        {
            const int token = row ? a.proposal[row - 1] : *a.anchor;
            auto operands = a.base;
            operands.preNorm += std::size_t(row) * a.base.hidden;
            operands.confidence += row;
            publishHeldConfidence(operands, scratch, [&](int k) { return inputColumn(a, token, k); }, row == a.rows - 1);
        }
    }

    /** @brief Dynamic shared memory for batched R <= 8 held-bias Markov recurrence (~51 KB -> 3 CTAs/SM on H100). */
    struct HeldBiasBatchScratch
    {
        union
        {
            HeldGroup groups[CUDADSparkGreedyMarkovProgram::kHeldBiasGroups];
            struct
            {
                float confidenceInput[kHeldConfidence], confidenceWeight[kHeldConfidence];
            };
        };
        uint2 embedding[8][32];       ///< Up to 8 requests in exact m16n8k32 B-operand layout.
        float embeddingScale[8][8];   ///< [block][req].
        float warpValues[8][warps];
        int warpIds[8][warps];
        CudaArgmaxPair blockBest[8];
        float peerAll[64];
    };

    /** @brief Compute held-bias dots for up to 8 requests simultaneously in ONE m16n8k32 instruction per K-block. */
    __device__ __forceinline__ void offerHeldGroupBatch(const NativeArgs &a, int reqBase, int batch, int row, unsigned columns,
        const HeldBiasBatchScratch &s, unsigned slot, unsigned column, CudaArgmaxPair (&best)[2])
    {
        const unsigned lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
        const unsigned r0 = 2u * t, r1 = r0 + 1u;
        const auto &held = s.groups[slot];
        float sum[4] = {};
#pragma unroll 2
        for (int b = 0; b < 8; ++b)
        {
            const uint4 w = held.codes[b][lane];
            const uint2 x = s.embedding[b][lane];
            int dot[4];
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                         : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3]) : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(x.x), "r"(x.y), "r"(0));
            const unsigned pair = reinterpret_cast<const unsigned *>(&held.scales[b >> 2][g])[b & 3];
            const float w0 = draft_head::halfOf(pair & 0xffffu), w1 = draft_head::halfOf(pair >> 16);
            const float s0 = s.embeddingScale[b][r0], s1 = s.embeddingScale[b][r1];
            sum[0] = fmaf(static_cast<float>(dot[0]), s0 * w0, sum[0]);
            sum[1] = fmaf(static_cast<float>(dot[1]), s1 * w0, sum[1]);
            sum[2] = fmaf(static_cast<float>(dot[2]), s0 * w1, sum[2]);
            sum[3] = fmaf(static_cast<float>(dot[3]), s1 * w1, sum[3]);
        }
        const unsigned c0 = column + g, c1 = column + g + 8u;
        const int logitRowStride = a.peer.endpoints ? a.rows : a.blockStride;
        if (r0 < unsigned(batch))
        {
            float *const logits0 = a.base.logits + std::size_t((reqBase + int(r0)) * logitRowStride + row) * columns - a.firstColumn;
            if (c0 < unsigned(a.endColumn))
            {
                const float v = __fadd_rn(logits0[c0], sum[0]);
                logits0[c0] = v;
                if (argmax_better(v, int(c0), best[0].value, best[0].index)) best[0] = {v, int(c0)};
            }
            if (c1 < unsigned(a.endColumn))
            {
                const float v = __fadd_rn(logits0[c1], sum[2]);
                logits0[c1] = v;
                if (argmax_better(v, int(c1), best[0].value, best[0].index)) best[0] = {v, int(c1)};
            }
        }
        if (r1 < unsigned(batch))
        {
            float *const logits1 = a.base.logits + std::size_t((reqBase + int(r1)) * logitRowStride + row) * columns - a.firstColumn;
            if (c0 < unsigned(a.endColumn))
            {
                const float v = __fadd_rn(logits1[c0], sum[1]);
                logits1[c0] = v;
                if (argmax_better(v, int(c0), best[1].value, best[1].index)) best[1] = {v, int(c0)};
            }
            if (c1 < unsigned(a.endColumn))
            {
                const float v = __fadd_rn(logits1[c1], sum[3]);
                logits1[c1] = v;
                if (argmax_better(v, int(c1), best[1].value, best[1].index)) best[1] = {v, int(c1)};
            }
        }
    }

    /** @brief Batched held-bias Markov recurrence for 2..12 concurrent serving requests (tiled in <=8-req waves) in ONE cooperative launch. */
    __global__ __launch_bounds__(threads, kResidents) void residentDSparkHeldBiasMarkovBatchKernel(const __grid_constant__ NativeArgs a)
    {
        extern __shared__ unsigned char dynSmem[];
        auto &scratch = *reinterpret_cast<HeldBiasBatchScratch *>(dynSmem);
        const auto grid = cooperative_groups::this_grid();
        const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31u, workers = gridDim.x - 1u, columns = a.endColumn - a.firstColumn, groups = (columns + 15u) / 16u;
        const unsigned worker = blockIdx.x - 1u;
        constexpr unsigned kGroups = CUDADSparkGreedyMarkovProgram::kHeldBiasGroups;
        const auto groupOf = [&](unsigned slot) { return blockIdx.x ? worker + slot * workers : groups; };
        {
            constexpr unsigned kPortion = (kGroups + 1u) / 2u;
#pragma unroll 1
            for (unsigned first = 0; first < kGroups; first += kPortion)
            {
                uint4 codes[kPortion];
#pragma unroll
                for (unsigned i = 0; i < kPortion; ++i)
                    codes[i] = draft_head::issue(a.bias.codes + std::size_t(groupOf(first + i) < groups ? groupOf(first + i) : 0u) * sizeof(HeldGroup::codes) + 16u * t);
#pragma unroll
                for (unsigned i = 0; i < kPortion; ++i)
                    if (blockIdx.x && first + i < kGroups) scratch.groups[first + i].codes[warp][lane] = codes[i];
            }
            const unsigned slot = t / 16u, group = groupOf(slot);
            const uint4 scales = draft_head::issue(reinterpret_cast<const std::uint8_t *>(a.bias.scales) + std::size_t(group < groups ? group : 0u) * sizeof(HeldGroup::scales) + 16u * (t % 16u));
            if (blockIdx.x && slot < kGroups) scratch.groups[slot].scales[t % 16u / 8u][t % 8u] = scales;
        }
        for (int reqBase = 0; reqBase < a.requests; reqBase += 8)
        {
            const int batch = (a.requests - reqBase) < 8 ? (a.requests - reqBase) : 8;
            for (int row = 0; row < a.rows; ++row)
            {
                if (blockIdx.x)
                {
                    // Zero inactive request slots once per row so unused B lanes are neutral.
                    if (t < 256u) scratch.embedding[warp][lane] = make_uint2(0u, 0u);
                    if (t < 64u) scratch.embeddingScale[t >> 3][t & 7u] = 0.f;
                    __syncthreads();
#pragma unroll 1
                    for (int r = 0; r < batch; ++r)
                    {
                        const int req = reqBase + r;
                        const int token = row == 0 ? a.anchor[req] : a.proposal[req * a.rows + row - 1];
                        if (token < 0 || token >= a.base.vocab) __trap();
                        const float value = inputColumn(a, token, static_cast<int>(t));
                        float scale;
                        const int code = draft_head::roundBlock(value, scale);
                        reinterpret_cast<std::int8_t *>(&scratch.embedding[warp][4u * unsigned(r) + ((lane & 15u) >> 2)])[(lane & 3u) + ((lane >> 4) << 2)] = static_cast<std::int8_t>(code);
                        if (!lane) scratch.embeddingScale[warp][r] = scale * draft_head::kPerScaleUnit;
                    }
                    __syncthreads();
                    CudaArgmaxPair best[2] = {{-FLT_MAX, INT_MAX}, {-FLT_MAX, INT_MAX}};
#pragma unroll 1
                    for (unsigned i = warp; i < kGroups; i += warps)
                        if (groupOf(i) < groups) offerHeldGroupBatch(a, reqBase, batch, row, columns, scratch, i, a.firstColumn + groupOf(i) * 16u, best);
                    // Reduce g=0..7 across lanes with the same t (strides 16, 8, 4).
#pragma unroll
                    for (unsigned k = 0; k < 2u; ++k)
                    {
#pragma unroll
                        for (int stride = 16; stride >= 4; stride >>= 1)
                        {
                            const float ov = __shfl_xor_sync(0xffffffffu, best[k].value, stride);
                            const int oi = __shfl_xor_sync(0xffffffffu, best[k].index, stride);
                            if (argmax_better(ov, oi, best[k].value, best[k].index)) best[k] = {ov, oi};
                        }
                    }
                    if (lane < 4u)
                    {
                        scratch.warpValues[2u * lane][warp] = best[0].value;
                        scratch.warpIds[2u * lane][warp] = best[0].index;
                        scratch.warpValues[2u * lane + 1u][warp] = best[1].value;
                        scratch.warpIds[2u * lane + 1u][warp] = best[1].index;
                    }
                    __syncthreads();
                    if (t < static_cast<unsigned>(batch))
                    {
                        CudaArgmaxPair reqBest{-FLT_MAX, INT_MAX};
#pragma unroll
                        for (unsigned w = 0; w < warps; ++w)
                            if (argmax_better(scratch.warpValues[t][w], scratch.warpIds[t][w], reqBest.value, reqBest.index))
                                reqBest = {scratch.warpValues[t][w], scratch.warpIds[t][w]};
                        a.partialIds[std::size_t(reqBase + int(t)) * gridDim.x + blockIdx.x] = reqBest.index;
                        a.partialValues[std::size_t(reqBase + int(t)) * gridDim.x + blockIdx.x] = reqBest.value;
                    }
                }
                else if (t < static_cast<unsigned>(batch))
                {
                    a.partialIds[std::size_t(reqBase + int(t)) * gridDim.x] = INT_MAX;
                    a.partialValues[std::size_t(reqBase + int(t)) * gridDim.x] = -FLT_MAX;
                }
                grid.sync();
                if (!blockIdx.x)
                {
#pragma unroll 1
                    for (int r = 0; r < batch; ++r)
                    {
                        CudaArgmaxPair final{-FLT_MAX, INT_MAX};
                        const std::size_t off = std::size_t(reqBase + r) * gridDim.x;
                        for (auto b = t; b < gridDim.x; b += blockDim.x)
                            if (argmax_better(a.partialValues[off + b], a.partialIds[off + b], final.value, final.index))
                                final = {a.partialValues[off + b], a.partialIds[off + b]};
                        final = cuda_argmax_block_reduce(final, scratch.warpValues[0], scratch.warpIds[0]);
                        if (!t) scratch.blockBest[r] = final;
                        __syncthreads();
                    }
                    if (a.peer.endpoints) bestOfParticipantsBatch(a.peer, batch, scratch.blockBest, scratch.blockBest, scratch.peerAll);
                    if (t < static_cast<unsigned>(batch))
                    {
                        const int win = scratch.blockBest[t].index;
                        if (win < 0 || win >= a.base.vocab) __trap();
                        const std::size_t idx = std::size_t(reqBase + int(t)) * a.rows + row;
                        const std::size_t slot = idx * a.supportStride;
                        a.support[slot] = win;
                        a.probability[slot] = 1.f;
                        a.proposal[idx] = win;
                    }
                }
                grid.sync();
            }
        }
        const int totalConf = a.requests * a.rows;
        for (int idx = static_cast<int>(blockIdx.x); idx < totalConf; idx += static_cast<int>(gridDim.x))
        {
            const int req = idx / a.rows, row = idx % a.rows;
            const int token = row ? a.proposal[req * a.rows + row - 1] : a.anchor[req];
            auto operands = a.base;
            operands.preNorm += std::size_t(req * a.blockStride + row) * a.base.hidden;
            operands.confidence += idx;
            publishHeldConfidence(operands, scratch, [&](int k) { return inputColumn(a, token, k); }, false);
        }
    }

    /** @brief Slim static scratch for L2-resident 8-bit W2 Markov recurrence (1..8 requests, 3 CTAs/SM on H100). */
    struct L2BiasMarkovScratch
    {
        union
        {
            struct
            {
                uint2 embedding[8][32];     ///< Up to 8 requests in exact m16n8k32 B-operand layout.
                float embeddingScale[8][8]; ///< [block][req].
                float warpValues[8][warps];
                int warpIds[8][warps];
                CudaArgmaxPair blockBest[8];
                float peerAll[64];
            } work;
            struct
            {
                float confidenceInput[kHeldConfidence];
                float confidenceWeight[kHeldConfidence];
            } conf;
        };
    };
    static_assert(sizeof(L2BiasMarkovScratch) <= 40u * 1024u);

    struct L2BiasHalfChunk
    {
        uint4 codes[4];
        uint4 scales;
    };

    __device__ __forceinline__ void requestL2BiasHalf(const CUDADraftHeadPlane &plane, unsigned group, int block0, L2BiasHalfChunk &to)
    {
        const unsigned lane = threadIdx.x & 31u;
        const std::size_t blocks = static_cast<std::size_t>(group) * (plane.width / CUDADraftHeadPlane::kBlock) + static_cast<unsigned>(block0);
        const auto *const codes = plane.codes + blocks * 512u + 16u * lane;
        const auto *const scales = reinterpret_cast<const std::uint8_t *>(plane.scales) + blocks * 32u + 16u * (lane >> 2);
#pragma unroll
        for (int b = 0; b < 4; ++b) to.codes[b] = draft_head::issue(codes + 512 * b);
        to.scales = draft_head::issue(scales);
    }

    /**
     * @brief Unified L2-resident 8-bit W2 Markov recurrence for 1..8 concurrent requests (35.16 MB < 50 MB H100 L2).
     * @details Software-pipelines 4-block HalfChunks (20 regs each -> ~64 total regs, 3 CTAs/SM = 396 CTAs, 0 spills)
     *          and computes up to 8 concurrent requests in ONE mma.sync.m16n8k32.s8 instruction per K32 block.
     */
    __global__ __launch_bounds__(threads, kResidents) void residentDSparkL2BiasMarkovKernel(const __grid_constant__ NativeArgs a)
    {
        __shared__ L2BiasMarkovScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31u;
        const unsigned g = lane >> 2, t4 = lane & 3u;
        const unsigned r0 = 2u * t4, r1 = r0 + 1u;
        const unsigned columns = static_cast<unsigned>(a.endColumn - a.firstColumn);
        const unsigned groups = (columns + 15u) / 16u;
        const unsigned warpStride = gridDim.x * warps;
        const int logitRowStride = a.peer.endpoints ? a.rows : a.blockStride;

        for (int reqBase = 0; reqBase < a.requests; reqBase += 8)
        {
            const int batch = (a.requests - reqBase) < 8 ? (a.requests - reqBase) : 8;
            for (int row = 0; row < a.rows; ++row)
            {
                scratch.work.embedding[warp][lane] = make_uint2(0u, 0u);
                if (t < 64u) scratch.work.embeddingScale[t >> 3][t & 7u] = 0.f;
                __syncthreads();
#pragma unroll 1
                for (int r = 0; r < batch; ++r)
                {
                    const int req = reqBase + r;
                    const int token = row == 0 ? a.anchor[req] : a.proposal[req * a.rows + row - 1];
                    if (token < 0 || token >= a.base.vocab) __trap();
                    const float value = inputColumn(a, token, static_cast<int>(t));
                    if (!blockIdx.x && a.requests == 1) a.base.embedding[t] = value;
                    float scale;
                    const int code = draft_head::roundBlock(value, scale);
                    reinterpret_cast<std::int8_t *>(&scratch.work.embedding[warp][4u * unsigned(r) + ((lane & 15u) >> 2)])[(lane & 3u) + ((lane >> 4) << 2)] =
                        static_cast<std::int8_t>(code);
                    if (!lane) scratch.work.embeddingScale[warp][r] = scale * draft_head::kPerScaleUnit;
                }
                __syncthreads();

                CudaArgmaxPair best[2] = {{-FLT_MAX, INT_MAX}, {-FLT_MAX, INT_MAX}};
                unsigned group = blockIdx.x * warps + warp;
                L2BiasHalfChunk nextHalf{};
                if (group < groups) requestL2BiasHalf(a.bias, group, 0, nextHalf);

                auto accumHalf = [&](const L2BiasHalfChunk &cur, int block0, float (&sum)[4]) __attribute__((always_inline)) {
#pragma unroll
                    for (int b = 0; b < 4; ++b)
                    {
                        const uint4 w = cur.codes[b];
                        const uint2 x = scratch.work.embedding[block0 + b][lane];
                        int dot[4];
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                                     : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                                     : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(x.x), "r"(x.y), "r"(0));
                        const unsigned pair = b == 0 ? cur.scales.x : b == 1 ? cur.scales.y : b == 2 ? cur.scales.z : cur.scales.w;
                        const float w0 = draft_head::halfOf(pair & 0xffffu), w1 = draft_head::halfOf(pair >> 16);
                        const float s0 = scratch.work.embeddingScale[block0 + b][r0];
                        const float s1 = scratch.work.embeddingScale[block0 + b][r1];
                        sum[0] = fmaf(static_cast<float>(dot[0]), s0 * w0, sum[0]);
                        sum[1] = fmaf(static_cast<float>(dot[1]), s1 * w0, sum[1]);
                        sum[2] = fmaf(static_cast<float>(dot[2]), s0 * w1, sum[2]);
                        sum[3] = fmaf(static_cast<float>(dot[3]), s1 * w1, sum[3]);
                    }
                };

#pragma unroll 1
                for (; group < groups; group += warpStride)
                {
                    float sum[4] = {};
                    const L2BiasHalfChunk h0 = nextHalf;
                    requestL2BiasHalf(a.bias, group, 4, nextHalf);
                    accumHalf(h0, 0, sum);

                    const L2BiasHalfChunk h1 = nextHalf;
                    const unsigned nextGroup = group + warpStride;
                    if (nextGroup < groups) requestL2BiasHalf(a.bias, nextGroup, 0, nextHalf);
                    accumHalf(h1, 4, sum);

                    const unsigned c0 = static_cast<unsigned>(a.firstColumn) + group * 16u + g;
                    const unsigned c1 = c0 + 8u;
                    if (r0 < static_cast<unsigned>(batch))
                    {
                        float *const logits0 = a.base.logits + std::size_t((reqBase + int(r0)) * logitRowStride + row) * columns - a.firstColumn;
                        if (c0 < static_cast<unsigned>(a.endColumn))
                        {
                            if (a.requests == 1) a.w2.output[c0] = sum[0];
                            const float v = __fadd_rn(logits0[c0], sum[0]);
                            logits0[c0] = v;
                            if (argmax_better(v, static_cast<int>(c0), best[0].value, best[0].index)) best[0] = {v, static_cast<int>(c0)};
                        }
                        if (c1 < static_cast<unsigned>(a.endColumn))
                        {
                            if (a.requests == 1) a.w2.output[c1] = sum[2];
                            const float v = __fadd_rn(logits0[c1], sum[2]);
                            logits0[c1] = v;
                            if (argmax_better(v, static_cast<int>(c1), best[0].value, best[0].index)) best[0] = {v, static_cast<int>(c1)};
                        }
                    }
                    if (r1 < static_cast<unsigned>(batch))
                    {
                        float *const logits1 = a.base.logits + std::size_t((reqBase + int(r1)) * logitRowStride + row) * columns - a.firstColumn;
                        if (c0 < static_cast<unsigned>(a.endColumn))
                        {
                            const float v = __fadd_rn(logits1[c0], sum[1]);
                            logits1[c0] = v;
                            if (argmax_better(v, static_cast<int>(c0), best[1].value, best[1].index)) best[1] = {v, static_cast<int>(c0)};
                        }
                        if (c1 < static_cast<unsigned>(a.endColumn))
                        {
                            const float v = __fadd_rn(logits1[c1], sum[3]);
                            logits1[c1] = v;
                            if (argmax_better(v, static_cast<int>(c1), best[1].value, best[1].index)) best[1] = {v, static_cast<int>(c1)};
                        }
                    }
                }

#pragma unroll
                for (unsigned k = 0; k < 2u; ++k)
                {
#pragma unroll
                    for (int stride = 16; stride >= 4; stride >>= 1)
                    {
                        const float ov = __shfl_xor_sync(0xffffffffu, best[k].value, stride);
                        const int oi = __shfl_xor_sync(0xffffffffu, best[k].index, stride);
                        if (argmax_better(ov, oi, best[k].value, best[k].index)) best[k] = {ov, oi};
                    }
                }
                if (lane < 4u)
                {
                    scratch.work.warpValues[2u * lane][warp] = best[0].value;
                    scratch.work.warpIds[2u * lane][warp] = best[0].index;
                    scratch.work.warpValues[2u * lane + 1u][warp] = best[1].value;
                    scratch.work.warpIds[2u * lane + 1u][warp] = best[1].index;
                }
                __syncthreads();
                if (t < static_cast<unsigned>(batch))
                {
                    CudaArgmaxPair reqBest{-FLT_MAX, INT_MAX};
#pragma unroll
                    for (unsigned w = 0; w < warps; ++w)
                        if (argmax_better(scratch.work.warpValues[t][w], scratch.work.warpIds[t][w], reqBest.value, reqBest.index))
                            reqBest = {scratch.work.warpValues[t][w], scratch.work.warpIds[t][w]};
                    a.partialIds[std::size_t(reqBase + int(t)) * gridDim.x + blockIdx.x] = reqBest.index;
                    a.partialValues[std::size_t(reqBase + int(t)) * gridDim.x + blockIdx.x] = reqBest.value;
                }
                grid.sync();
                if (!blockIdx.x)
                {
#pragma unroll 1
                    for (int r = 0; r < batch; ++r)
                    {
                        CudaArgmaxPair final{-FLT_MAX, INT_MAX};
                        const std::size_t off = std::size_t(reqBase + r) * gridDim.x;
                        for (auto b = t; b < gridDim.x; b += blockDim.x)
                            if (argmax_better(a.partialValues[off + b], a.partialIds[off + b], final.value, final.index))
                                final = {a.partialValues[off + b], a.partialIds[off + b]};
                        final = cuda_argmax_block_reduce(final, scratch.work.warpValues[0], scratch.work.warpIds[0]);
                        if (!t) scratch.work.blockBest[r] = final;
                        __syncthreads();
                    }
                    if (a.peer.endpoints) bestOfParticipantsBatch(a.peer, batch, scratch.work.blockBest, scratch.work.blockBest, scratch.work.peerAll);
                    if (t < static_cast<unsigned>(batch))
                    {
                        const int win = scratch.work.blockBest[t].index;
                        if (win < 0 || win >= a.base.vocab) __trap();
                        const std::size_t idx = std::size_t(reqBase + int(t)) * a.rows + row;
                        const std::size_t slot = idx * a.supportStride;
                        a.support[slot] = win;
                        a.probability[slot] = 1.f;
                        a.proposal[idx] = win;
                    }
                }
                grid.sync();
            }
        }

        const int totalConf = a.requests * a.rows;
        for (int idx = static_cast<int>(blockIdx.x); idx < totalConf; idx += static_cast<int>(gridDim.x))
        {
            const int req = idx / a.rows, row = idx % a.rows;
            const int token = row ? a.proposal[req * a.rows + row - 1] : a.anchor[req];
            auto operands = a.base;
            operands.preNorm += std::size_t(req * a.blockStride + row) * a.base.hidden;
            operands.confidence += idx;
            publishHeldConfidence(operands, scratch.conf, [&](int k) { return inputColumn(a, token, k); },
                a.requests == 1 && row == a.rows - 1);
        }
    }

    /** @brief Retain the inherently sequential predecessor edge, not any serial target or repeated GPU launch. */
    template<projection::DecodeKind Kind>
    __global__ __launch_bounds__(threads, kResidents) void residentDSparkGreedyMarkovKernel(const __grid_constant__ NativeArgs a)
    {
        __shared__ MarkovScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        for (int row = 0; row < a.rows; ++row)
        {
            const int token = row == 0 ? *a.anchor : a.proposal[row - 1];
            if (token < 0 || token >= a.base.vocab) __trap();
            // Every block joins W1 before W2; the same completed embedding is
            // also the original confidence operand, never a persistent second owner.
            for (auto column = blockIdx.x * blockDim.x + threadIdx.x; column < unsigned(a.base.rank);
                column += gridDim.x * blockDim.x)
                a.base.embedding[column] = inputColumn(a, token, static_cast<int>(column));
            grid.sync();
            auto operands = a.base;
            operands.preNorm += std::size_t(row) * a.base.hidden;
            operands.logits += std::ptrdiff_t(row) * (a.endColumn - a.firstColumn) - a.firstColumn; // Indexed by token.
            operands.confidence += row;
            if (blockIdx.x == 0u)
            {
                if (operands.hidden + operands.rank <= kHeldConfidence) publishHeldConfidence(operands, scratch, [&](int k) { return operands.embedding[k]; });
                else if (threadIdx.x < 32u) cuda_markov::publishConfidence(operands);
            }
            const auto candidate = projectAndOffer<Kind>(a, operands.logits, scratch, grid);
            const auto best = cuda_argmax_block_reduce(candidate, scratch.warpValues, scratch.warpIds);
            if (threadIdx.x == 0u)
            {
                a.partialIds[blockIdx.x] = best.index;
                a.partialValues[blockIdx.x] = best.value;
            }
            grid.sync();
            if (blockIdx.x == 0u)
            {
                publishWinner(a, row, scratch);
            }
            grid.sync(); // The next W1 reads exactly the winning row, ordered before scratch reuse.
        }
    }

    /** @brief Shared memory for unheld batched Markov recurrence (1..8 requests, streaming W2 once per row). */
    struct BatchMarkovScratch
    {
        union
        {
            struct
            {
                float kpart[projection::kPartitionChunk][32];
                float embedding[8][kHeldRank]; ///< Predecessor W1 rows for up to 8 requests.
                float warpBestVal[warps][8];
                int warpBestIdx[warps][8];
                float warpValues[warps];
                int warpIds[warps];
                CudaArgmaxPair blockBest[8];
            } work;
            struct
            {
                float confidenceInput[kHeldConfidence], confidenceWeight[kHeldConfidence];
            } conf;
        };
    };

    /**
     * @brief Batched greedy Markov recurrence for 2..8 concurrent serving requests without held bias (full single-card vocabulary).
     * @details Reads markov_w2 ONCE per proposal row across all concurrent requests (8x HBM3 savings at R=8),
     *          then computes all R * blockRows calibrated confidence logits in parallel across blocks.
     */
    template<projection::DecodeKind Kind>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    __global__ __launch_bounds__(threads, kResidents) void residentDSparkGreedyMarkovBatchKernel(const __grid_constant__ NativeArgs a)
#else
    __global__ __launch_bounds__(threads, 2) void residentDSparkGreedyMarkovBatchKernel(const __grid_constant__ NativeArgs a)
#endif
    {
        __shared__ BatchMarkovScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31u;
        const unsigned columns = static_cast<unsigned>(a.endColumn - a.firstColumn);
        for (int reqBase = 0; reqBase < a.requests; reqBase += 8)
        {
            const int batch = (a.requests - reqBase) < 8 ? (a.requests - reqBase) : 8;
            for (int row = 0; row < a.rows; ++row)
            {
                if constexpr (Kind != projection::DecodeKind::Q8)
                {
                    if (a.base.rank == kHeldRank)
                    {
                        constexpr auto fmt = Kind == projection::DecodeKind::F32 ? fp::NativeWeight::FP32 : fp::NativeWeight::BF16;
#pragma unroll 1
                        for (int r = 0; r < batch; ++r)
                        {
                            const int req = reqBase + r;
                            const int token = row == 0 ? a.anchor[req] : a.proposal[req * a.rows + row - 1];
                            if (token < 0 || token >= a.base.vocab) __trap();
                            scratch.work.embedding[r][t] = inputColumn(a, token, static_cast<int>(t));
                        }
                        if (lane < static_cast<unsigned>(batch))
                        {
                            scratch.work.warpBestVal[warp][lane] = -FLT_MAX;
                            scratch.work.warpBestIdx[warp][lane] = INT_MAX;
                        }
                        __syncthreads();
                        const unsigned end = static_cast<unsigned>(a.endColumn), stride = gridDim.x * warps;
                        for (unsigned col = static_cast<unsigned>(a.firstColumn) + blockIdx.x * warps + warp; col < end; col += stride)
                        {
                            float weight[kHeldSections];
#pragma unroll
                            for (unsigned s = 0; s < kHeldSections; ++s)
                                weight[s] = fp::readWeight<fmt>(a.w2.floatingWeights, std::size_t(col) * kHeldRank + s * 32u + lane);
#pragma unroll 1
                            for (int r = 0; r < batch; ++r)
                            {
                                const int req = reqBase + r;
                                float emb[kHeldSections];
#pragma unroll
                                for (unsigned s = 0; s < kHeldSections; ++s)
                                    emb[s] = scratch.work.embedding[r][s * 32u + lane];
                                const float bias = heldColumnDot(emb, weight);
                                if (!lane)
                                {
                                    float *const reqLogits = a.base.logits + std::size_t(req * a.blockStride + row) * columns - a.firstColumn;
                                    const float val = __fadd_rn(reqLogits[col], bias);
                                    reqLogits[col] = val;
                                    if (argmax_better(val, static_cast<int>(col), scratch.work.warpBestVal[warp][r], scratch.work.warpBestIdx[warp][r]))
                                    {
                                        scratch.work.warpBestVal[warp][r] = val;
                                        scratch.work.warpBestIdx[warp][r] = static_cast<int>(col);
                                    }
                                }
                            }
                        }
                        __syncthreads();
                        if (t < static_cast<unsigned>(batch))
                        {
                            CudaArgmaxPair reqBest{-FLT_MAX, INT_MAX};
#pragma unroll
                            for (unsigned w = 0; w < warps; ++w)
                                if (argmax_better(scratch.work.warpBestVal[w][t], scratch.work.warpBestIdx[w][t], reqBest.value, reqBest.index))
                                    reqBest = {scratch.work.warpBestVal[w][t], scratch.work.warpBestIdx[w][t]};
                            a.partialIds[std::size_t(reqBase + int(t)) * gridDim.x + blockIdx.x] = reqBest.index;
                            a.partialValues[std::size_t(reqBase + int(t)) * gridDim.x + blockIdx.x] = reqBest.value;
                        }
                        grid.sync();
                    }
                    else
                    {
                        constexpr auto fmt = Kind == projection::DecodeKind::F32 ? fp::NativeWeight::FP32 : fp::NativeWeight::BF16;
                        for (int r = 0; r < batch; ++r)
                        {
                            const int req = reqBase + r;
                            const int token = row == 0 ? a.anchor[req] : a.proposal[req * a.rows + row - 1];
                            if (token < 0 || token >= a.base.vocab) __trap();
                            for (auto c = blockIdx.x * blockDim.x + t; c < unsigned(a.base.rank); c += gridDim.x * blockDim.x)
                                a.base.embedding[c] = inputColumn(a, token, static_cast<int>(c));
                            grid.sync();
                            CudaArgmaxPair best{-FLT_MAX, INT_MAX};
                            float *const reqLogits = a.base.logits + std::size_t(req * a.blockStride + row) * columns - a.firstColumn;
                            for (auto col = unsigned(a.firstColumn) + blockIdx.x * warps + warp; col < unsigned(a.endColumn); col += gridDim.x * warps)
                            {
                                const float bias = biasColumn<fmt>(a, col);
                                if (!lane) applyBias(a, reqLogits, col, reqLogits[col], bias, best);
                            }
                            best = cuda_argmax_block_reduce(best, scratch.work.warpValues, scratch.work.warpIds);
                            if (!t)
                            {
                                a.partialIds[std::size_t(req) * gridDim.x + blockIdx.x] = best.index;
                                a.partialValues[std::size_t(req) * gridDim.x + blockIdx.x] = best.value;
                            }
                            grid.sync();
                        }
                    }
                }
                else
                {
                    for (int r = 0; r < batch; ++r)
                    {
                        const int req = reqBase + r;
                        const int token = row == 0 ? a.anchor[req] : a.proposal[req * a.rows + row - 1];
                        if (token < 0 || token >= a.base.vocab) __trap();
                        for (auto c = blockIdx.x * blockDim.x + t; c < unsigned(a.base.rank); c += gridDim.x * blockDim.x)
                            a.base.embedding[c] = inputColumn(a, token, static_cast<int>(c));
                        grid.sync();
                        for (auto k = blockIdx.x * warps + warp; k < unsigned(a.base.rank) / 32u; k += gridDim.x * warps)
                            projection::quantizeDenseK32Warp(a.base.embedding[k * 32u + lane], a.codes + k * 32u, a.scales + k, lane);
                        grid.sync();
                        CudaArgmaxPair best{-FLT_MAX, INT_MAX};
                        float *const reqLogits = a.base.logits + std::size_t(req * a.blockStride + row) * columns - a.firstColumn;
                        for (auto tile = blockIdx.x; tile < a.w2.tiles; tile += gridDim.x)
                        {
                            const unsigned column = tile * 32u + lane;
                            const auto bias = projection::foldTile32<false>(a.w2.native, a.w2.partitions, a.w2.blocksPerPartition,
                                tile * 32u, a.codes, a.scales, scratch.work.kpart);
                            if (warp == 0u && column < unsigned(a.base.vocab)) applyBias(a, reqLogits, column, reqLogits[column], bias, best);
                        }
                        best = cuda_argmax_block_reduce(best, scratch.work.warpValues, scratch.work.warpIds);
                        if (!t)
                        {
                            a.partialIds[std::size_t(req) * gridDim.x + blockIdx.x] = best.index;
                            a.partialValues[std::size_t(req) * gridDim.x + blockIdx.x] = best.value;
                        }
                        grid.sync();
                    }
                }
                if (!blockIdx.x)
                {
#pragma unroll 1
                    for (int r = 0; r < batch; ++r)
                    {
                        CudaArgmaxPair final{-FLT_MAX, INT_MAX};
                        const std::size_t off = std::size_t(reqBase + r) * gridDim.x;
                        for (auto b = t; b < gridDim.x; b += blockDim.x)
                            if (argmax_better(a.partialValues[off + b], a.partialIds[off + b], final.value, final.index))
                                final = {a.partialValues[off + b], a.partialIds[off + b]};
                        final = cuda_argmax_block_reduce(final, scratch.work.warpValues, scratch.work.warpIds);
                        if (!t) scratch.work.blockBest[r] = final;
                        __syncthreads();
                    }
                    if (t < static_cast<unsigned>(batch))
                    {
                        const int win = scratch.work.blockBest[t].index;
                        if (win < 0 || win >= a.base.vocab) __trap();
                        const std::size_t idx = std::size_t(reqBase + int(t)) * a.rows + row;
                        const std::size_t slot = idx * a.supportStride;
                        a.support[slot] = win;
                        a.probability[slot] = 1.f;
                        a.proposal[idx] = win;
                    }
                }
                grid.sync();
            }
        }
        const int totalConf = a.requests * a.rows;
        if (a.base.hidden + a.base.rank <= kHeldConfidence)
        {
            for (int idx = static_cast<int>(blockIdx.x); idx < totalConf; idx += static_cast<int>(gridDim.x))
            {
                const int req = idx / a.rows, row = idx % a.rows;
                const int token = row ? a.proposal[req * a.rows + row - 1] : a.anchor[req];
                auto operands = a.base;
                operands.preNorm += std::size_t(req * a.blockStride + row) * a.base.hidden;
                operands.confidence += idx;
                publishHeldConfidence(operands, scratch.conf, [&](int k) { return inputColumn(a, token, k); }, false);
            }
        }
        else if (blockIdx.x == 0u && t < 32u)
        {
            // Serialize across requests/rows on CTA 0 warp 0 so shared a.base.embedding/confidenceInput never race across CTAs.
#pragma unroll 1
            for (int idx = 0; idx < totalConf; ++idx)
            {
                const int req = idx / a.rows, row = idx % a.rows;
                const int token = row ? a.proposal[req * a.rows + row - 1] : a.anchor[req];
                auto operands = a.base;
                operands.preNorm += std::size_t(req * a.blockStride + row) * a.base.hidden;
                operands.confidence += idx;
                for (int c = static_cast<int>(t); c < operands.rank; c += 32) operands.embedding[c] = inputColumn(a, token, c);
                __syncwarp();
                cuda_markov::publishConfidence(operands);
                __syncwarp();
            }
        }
    }
}

/** @brief Immutable sealed kernel and exact live launch extent. */
struct CUDADSparkGreedyMarkovProgram::Impl
{
    NativeArgs args;
    NativeCooperativeKernelAdmission native;
    unsigned blocks;
};

CUDADSparkGreedyMarkovProgram::CUDADSparkGreedyMarkovProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}

CUDADSparkGreedyMarkovProgram CUDADSparkGreedyMarkovProgram::prepare(DeviceId device,
    const CUDADSparkGreedyMarkovBinding &b, std::uint64_t workspaceGeneration)
{
    const auto &a = b.rows;
    constexpr int max = std::numeric_limits<int>::max();
    if (!device.is_cuda() || b.blockRows <= 0 || b.vocab <= 0 || b.vocab != a.vocab || a.hidden <= 0 || a.rank <= 0 ||
        a.hidden > max - a.rank - 31 || !a.preNorm || !a.embedding || !a.bias || !a.logits || !a.confidenceInput ||
        !a.confidenceWeight || !a.confidence || a.logits == a.bias || a.confidenceInput == a.preNorm ||
        a.confidenceInput == a.embedding || a.confidenceInput == a.logits || a.confidence == a.confidenceInput ||
        a.confidence == a.logits || !b.inputWeights || !b.anchor || !b.support || !b.probability || !b.proposal ||
        b.supportStride <= 0 || b.supportStride > b.vocab || b.support == b.proposal || (a.confidenceFormat != WeightFormat::FP32 && a.confidenceFormat != WeightFormat::BF16 &&
            (a.confidenceFormat != WeightFormat::Q8_0 || (a.hidden + a.rank) % 32 != 0)))
        throw std::invalid_argument("DeepSeek-V4 resident Markov lost its original vocabulary, operand or publication role");
    const bool shared = b.columns != 0;
    const int own = shared ? b.columns : b.vocab;
    if (b.firstColumn < 0 || own <= 0 || b.firstColumn > b.vocab - own || (!shared && b.firstColumn) || shared != (b.peer.endpoints != nullptr) ||
        (shared && (!b.peer.abort || b.peer.rank < 0 || b.peer.rank >= b.peer.layout.participants || 2 * b.peer.layout.participants > int(threads) || !b.codes.empty())))
        throw std::invalid_argument("DeepSeek-V4 resident Markov has an incomplete shared vocabulary");
    std::size_t stride = 0;
    if (b.inputFormat == TensorType::Q8_0)
    {
        const auto layout = NativeEmbeddingLayout::forSource(b.inputFormat, static_cast<std::size_t>(b.vocab), a.rank);
        if (layout != b.packedInput) throw std::invalid_argument("DeepSeek-V4 resident Markov lost its prepared W1 row geometry");
        stride = layout.row_stride_bytes;
    }
    else if (b.inputFormat == TensorType::BF16 || b.inputFormat == TensorType::FP32)
        stride = std::size_t(a.rank) * (b.inputFormat == TensorType::BF16 ? sizeof(std::uint16_t) : sizeof(float));
    else throw std::invalid_argument("DeepSeek-V4 resident Markov W1 is outside the manifest format contract");
    const auto w2 = projection::prepareDecodeProjection(device, b.biasWeights, b.vocab, a.rank, const_cast<float *>(a.bias));
    const void *function = nullptr;
    switch (w2.kind)
    {
    case projection::DecodeKind::F32: function = reinterpret_cast<const void *>(residentDSparkGreedyMarkovKernel<projection::DecodeKind::F32>); break;
    case projection::DecodeKind::BF16: function = reinterpret_cast<const void *>(residentDSparkGreedyMarkovKernel<projection::DecodeKind::BF16>); break;
    case projection::DecodeKind::Q8:
        if (b.codes.size() < static_cast<unsigned>(a.rank) || b.scales.size() < static_cast<unsigned>(a.rank) / 32u)
            throw std::invalid_argument("DeepSeek-V4 resident Markov Q8 W2 lost its admitted K32 backing");
        function = reinterpret_cast<const void *>(residentDSparkGreedyMarkovKernel<projection::DecodeKind::Q8>);
        break;
    default: throw std::invalid_argument("DeepSeek-V4 resident Markov W2 is outside the manifest format contract");
    }
    const bool hasBias = b.bias.codes != nullptr;
    const int requests = b.requests > 0 ? b.requests : 1;
    const int blockStride = b.blockStride > 0 ? b.blockStride : b.blockRows;
    const int maxRequests = std::max(1, static_cast<int>(serving_step::kMaxBodyRows / static_cast<std::uint32_t>(blockStride)));
    if (requests > maxRequests || blockStride < b.blockRows || (requests > 1 && shared && !hasBias))
        throw std::invalid_argument("DeepSeek-V4 resident Markov batched requests exceed row capacity or lack bias plane");
    if (shared && (requests > 1 || hasBias))
    {
        const std::size_t peerWords = static_cast<std::size_t>(2) * static_cast<std::size_t>(b.peer.layout.participants) *
            static_cast<std::size_t>(std::min(requests, 8));
        if (peerWords > 64u || peerWords > b.peer.layout.bank_elements)
            throw std::invalid_argument("DeepSeek-V4 resident Markov batched peer exchange exceeds scratch or inbox capacity");
    }
    if (hasBias && (!b.bias.scales || b.bias.first != b.firstColumn || b.bias.columns != own || b.bias.width != a.rank ||
        a.rank != CUDADSparkGreedyMarkovProgram::kHeldBiasRank || a.hidden + a.rank > kHeldConfidence))
        throw std::invalid_argument("DeepSeek-V4 resident Markov has a bias copy of other columns");
    const auto smEstBlocks = static_cast<unsigned>(std::min<std::size_t>({
        dsparkMarkovPartials(own),
        static_cast<std::size_t>(cudaHardwareMetadata().at(device.ordinal).sm_count) * kResidents,
        b.partialIds.size() / static_cast<std::size_t>(requests),
        b.partialValues.size() / static_cast<std::size_t>(requests)}));
    bool useHeld = hasBias && admitsHeldBias(own, a.rank, smEstBlocks);
    std::size_t dynamicShared = 0u;
    if (useHeld && requests > 1)
    {
        function = reinterpret_cast<const void *>(residentDSparkHeldBiasMarkovBatchKernel);
        dynamicShared = sizeof(HeldBiasBatchScratch);
    }
    else if (useHeld) function = reinterpret_cast<const void *>(residentDSparkHeldBiasMarkovKernel);
    else if (hasBias) function = reinterpret_cast<const void *>(residentDSparkL2BiasMarkovKernel);
    else if (requests > 1)
    {
        switch (w2.kind)
        {
        case projection::DecodeKind::F32: function = reinterpret_cast<const void *>(residentDSparkGreedyMarkovBatchKernel<projection::DecodeKind::F32>); break;
        case projection::DecodeKind::BF16: function = reinterpret_cast<const void *>(residentDSparkGreedyMarkovBatchKernel<projection::DecodeKind::BF16>); break;
        case projection::DecodeKind::Q8: function = reinterpret_cast<const void *>(residentDSparkGreedyMarkovBatchKernel<projection::DecodeKind::Q8>); break;
        default: throw std::invalid_argument("DeepSeek-V4 resident Markov W2 is outside the manifest format contract");
        }
    }
    const NativeArgs args{a, w2, b.inputWeights, b.inputFormat, stride, b.blockRows, requests, blockStride, b.anchor,
        b.codes.data(), b.scales.data(), b.partialIds.data(), b.partialValues.data(), b.supportStride, b.support, b.probability, b.proposal,
        b.firstColumn, b.firstColumn + own, b.peer, b.bias};
    auto native = Boundary::prepare(device, function, threads, dynamicShared, workspaceGeneration);
    // Every block has columns of its own. The winner does not depend on their number: ties go to the lowest identifier.
    const auto perReqPartials = b.partialIds.size() / static_cast<std::size_t>(requests);
    auto computeBlocks = [&](const NativeCooperativeKernelAdmission &adm) {
        return static_cast<unsigned>(std::min({dsparkMarkovPartials(own), static_cast<std::size_t>(adm.maximumGrid()),
            perReqPartials, b.partialValues.size() / static_cast<std::size_t>(requests)}));
    };
    auto blocks = computeBlocks(native);
    if (useHeld && (!admitsHeldBias(own, a.rank, blocks) || (requests == 1 && static_cast<unsigned>(b.blockRows) > blocks)))
    {
        // Targets with 100 KB SMEM (sm_86/sm_89/sm_121) can only run 1 CTA/SM of 51 KB HeldBiasBatchScratch;
        // fall back cleanly to L2-resident 8-bit W2 Markov (<= 40 KB static SMEM) on the same bias plane.
        useHeld = false;
        function = reinterpret_cast<const void *>(residentDSparkL2BiasMarkovKernel);
        native = Boundary::prepare(device, function, threads, 0u, workspaceGeneration);
        blocks = computeBlocks(native);
    }
    if (!blocks)
        throw std::invalid_argument("DeepSeek-V4 resident Markov lost its original vocabulary partials");
    return CUDADSparkGreedyMarkovProgram(std::make_shared<const Impl>(Impl{args, native, blocks}));
}

void CUDADSparkGreedyMarkovProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    if (!impl_) throw std::logic_error("DSpark Markov requires a sealed native program");
    auto args = impl_->args;
    void *parameters[]{&args};
    Boundary::launch(impl_->native, parameters, impl_->blocks, stream, workspaceGeneration);
}
} // namespace llaminar2::deepseek4
