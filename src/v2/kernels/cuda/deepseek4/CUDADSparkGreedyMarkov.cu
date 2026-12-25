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
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/NativeEmbeddingDecode.h"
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
    const bool held = b.bias.codes != nullptr;
    if (held && (!b.bias.scales || b.bias.first != b.firstColumn || b.bias.columns != own || b.bias.width != a.rank ||
        a.rank != CUDADSparkGreedyMarkovProgram::kHeldBiasRank || a.hidden + a.rank > kHeldConfidence))
        throw std::invalid_argument("DeepSeek-V4 resident Markov has a bias copy of other columns");
    if (held) function = reinterpret_cast<const void *>(residentDSparkHeldBiasMarkovKernel);
    const NativeArgs args{a, w2, b.inputWeights, b.inputFormat, stride, b.blockRows, b.anchor,
        b.codes.data(), b.scales.data(), b.partialIds.data(), b.partialValues.data(), b.supportStride, b.support, b.probability, b.proposal,
        b.firstColumn, b.firstColumn + own, b.peer, b.bias};
    const auto native = Boundary::prepare(device, function, threads, 0u, workspaceGeneration);
    // Every block has columns of its own. The winner does not depend on their number: ties go to the lowest identifier.
    const auto blocks = static_cast<unsigned>(std::min({dsparkMarkovPartials(own), static_cast<std::size_t>(native.maximumGrid()),
        b.partialIds.size(), b.partialValues.size()}));
    if (!blocks)
        throw std::invalid_argument("DeepSeek-V4 resident Markov lost its original vocabulary partials");
    if (held && (!admitsHeldBias(own, a.rank, blocks) || static_cast<unsigned>(b.blockRows) > blocks))
        throw std::invalid_argument("DeepSeek-V4 resident Markov cannot hold its bias columns on this device");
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
