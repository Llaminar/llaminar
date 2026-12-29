/**
 * @file CUDADSparkGreedyMarkov.h
 * @brief Participant-local fixed-block DSpark proposal recurrence.
 *
 * This entry implements only the authenticated greedy singleton proposal law.
 * The row-to-row predecessor stays inside the same exact resident grid;
 * verifier arithmetic, target sampling and request decisions remain separate.
 */
#pragma once

#include "CUDADeepSeekV4DraftHead.h"
#include "backends/DeviceId.h"
#include "collective/PeerPushReduction.h"
#include "kernels/common/NativeEmbeddingLayout.h"
#include "kernels/cuda/gemm/CUDAOriginalDecodeProjection.h"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace llaminar2::deepseek4
{
    /** @brief Original native W1/W2 row views and ordered confidence operands. */
    struct DSparkMarkovOperands
    {
        int vocab = 0;
        int hidden = 0;
        int rank = 0;
        const float *preNorm = nullptr;    ///< [hidden] original HC head read for this row.
        float *embedding = nullptr;  ///< [rank] prepared W1 lookup for the realized predecessor.
        const float *bias = nullptr;       ///< [vocab] W2 projection of that exact embedding.
        float *logits = nullptr;           ///< [vocab] base logits, updated in place.
        float *confidenceInput = nullptr;  ///< [hidden + rank] exact concatenation kept for observation.
        const void *confidenceWeight = nullptr; ///< Original prepared one-output grouped projection.
        WeightFormat confidenceFormat = WeightFormat::FP32; ///< Exact source encoding of that projection.
        float *confidence = nullptr;      ///< Original raw confidence logit for this exact row.
    };

    /** @return Vocabulary winners that the resident grid publishes per row: one per block, and a block has at least one batch of 32 columns. */
    constexpr std::size_t dsparkMarkovPartials(int vocab) noexcept
    {
        constexpr std::size_t most = 1024; // More blocks than any admitted device keeps resident.
        const auto batches = (static_cast<std::size_t>(vocab) + 31u) / 32u;
        return batches < most ? batches : most;
    }
    /** @brief Stable physical operands of the original W1→W2→singleton proposal law. */
    struct CUDADSparkGreedyMarkovBinding
    {
        DSparkMarkovOperands rows; ///< Whole preNorm, logits and raw confidence; one rolling embedding/bias bank.
        int blockRows = 0;
        int requests = 1;    ///< Concurrent serving requests (1..8).
        int blockStride = 0; ///< Stride in preNorm between requests (0 => blockRows).
        int vocab = 0;
        const std::int32_t *anchor = nullptr;
        const void *inputWeights = nullptr; ///< Original floating rows or prepared unchanged Q8_0 blocks.
        TensorType inputFormat = TensorType::FP32;
        NativeEmbeddingLayout packedInput;
        cuda::DecodeProjectionWeights biasWeights;
        std::span<std::int8_t> codes; ///< Original K32 activation scratch, empty for floating W2.
        std::span<float> scales;
        std::span<std::int32_t> partialIds; ///< Existing argmax workspace for the complete original vocabulary.
        std::span<float> partialValues;
        int supportStride = 0; ///< Physical slots per row; greedy publishes only slot zero.
        std::int32_t *support = nullptr;
        float *probability = nullptr;
        std::int32_t *proposal = nullptr;
        /**
         * Columns of this participant when the cards share the vocabulary, else none: then this card has all of them. The logits then hold these columns only,
         * densely, and the bias is written for them only. Winners, confidence and proposals are those of the whole vocabulary on every card.
         */
        int firstColumn = 0, columns = 0;
        PeerPushBinding peer; ///< Communicator of the shared vocabulary.
        /**
         * Optional eight-bit copy of the own columns of W2. Every block then holds its columns in shared memory for all rows, see admitsHeldBias(). The bias is
         * that of the copy: a draft may be approximate, the target verifies it.
         */
        CUDADraftHeadPlane bias;
    };

    /** @brief Sealed native execution of the single-owner greedy Markov recurrence. */
    class CUDADSparkGreedyMarkovProgram
    {
    public:
        /** @brief Admit original read/write identities, K partition tree and loaded cooperative grid. */
        [[nodiscard]] static CUDADSparkGreedyMarkovProgram prepare(DeviceId device,
            const CUDADSparkGreedyMarkovBinding &binding, std::uint64_t workspaceGeneration);
        /** @return Whether a grid of @p blocks can hold @p columns bias columns of width @p rank. */
        [[nodiscard]] static constexpr bool admitsHeldBias(int columns, int rank, unsigned blocks) noexcept
        {
            return rank == kHeldBiasRank && columns > 0 && blocks > 1u && static_cast<unsigned>(CUDADraftHeadPlane::groups(columns)) <= (blocks - 1u) * kHeldBiasGroups;
        }
        static constexpr int kHeldBiasRank = 256;
        static constexpr unsigned kResidentBlocks = 3; ///< Blocks per processor of the resident grid.
        static constexpr unsigned kHeldBiasGroups = 11; ///< Groups of 16 columns per block. Block zero has none: it finds the winner of each row.
        /** @brief Record one exact nonempty native grid on the original timeline. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;

    private:
        struct Impl;
        explicit CUDADSparkGreedyMarkovProgram(std::shared_ptr<const Impl> impl);
        std::shared_ptr<const Impl> impl_;
    };
}
