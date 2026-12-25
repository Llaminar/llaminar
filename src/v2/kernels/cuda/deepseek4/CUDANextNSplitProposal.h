/**
 * @file CUDANextNSplitProposal.h
 * @brief Vocabulary head and proposal of one NextN step, shared by the participants of a split drafter.
 *
 * With whole heads every card reads the complete vocabulary matrix for one row, 1 GB per proposal. Here a card projects only its own
 * token ranges. The cards exchange their best tokens and then the partial softmax masses, over the communicator that also joins the
 * halves of the draft layer. Logits, winner, probability and confidence keep the bits of the whole head.
 */
#pragma once
#include "collective/PeerPushReduction.h"
#include "backends/DeviceId.h"
#include "kernels/cuda/ops/CUDANextNInput.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace llaminar2::deepseek4
{
/** @brief Operands of one step. All storage is owned by the caller and outlives every replay. */
struct CUDANextNSplitProposalBinding
{
    CUDANextNProposal proposal;            ///< The original outputs. Of `logits` only the own token ranges are written.
    const float *hidden = nullptr;         ///< [width] normalized head input.
    const std::uint16_t *weights = nullptr; ///< [vocab, width] BF16 vocabulary matrix.
    int width = 0;
    float *logits = nullptr;               ///< [vocab].
    std::int32_t *winner = nullptr;        ///< The storage of proposal.winner.
    float *winnerLogit = nullptr;          ///< The storage of proposal.winnerLogit.
    float *blockValues = nullptr;          ///< [kMaxBlocks] best logit of each block.
    std::int32_t *blockIds = nullptr;      ///< [kMaxBlocks].
    PeerPushBinding peer;
};

class CUDANextNSplitProposalProgram final
{
public:
    static constexpr std::size_t kMaxBlocks = 1024;
    static constexpr int kMaxWidth = 4096;
    /** @return Whether the head has the shape of this program. Other heads keep the whole projection on every card. */
    [[nodiscard]] static constexpr bool admits(int vocab, int width, int participants) noexcept
    {
        return width > 0 && width <= kMaxWidth && width % 512 == 0 && vocab > participants * CUDANextNProposal::kColumnsPerPartial &&
               CUDANextNProposal{.vocab = vocab}.partialCount() <= 256;
    }
    /** @return First partial range of participant @p rank. Ranges are whole, so every partial mass is summed on one card. */
    [[nodiscard]] static constexpr int firstRange(int ranges, int rank, int participants) noexcept { return ranges * rank / participants; }

    /** @throws std::invalid_argument For an incomplete binding or a device that cannot hold the grid. */
    [[nodiscard]] static CUDANextNSplitProposalProgram prepare(DeviceId device, const CUDANextNSplitProposalBinding &binding, std::uint64_t generation);
    /** @brief Record one cooperative kernel. Every participant must record it at the same place of its graph. */
    void record(void *stream, std::uint64_t generation) const;

private:
    struct Impl;
    explicit CUDANextNSplitProposalProgram(std::shared_ptr<const Impl> impl);
    std::shared_ptr<const Impl> impl_;
};
} // namespace llaminar2::deepseek4
