/**
 * @file CUDADeepSeekV4VerifierPreSum.h
 * @brief One persistent grid for the first half of a speculative target layer, up to the attention output or its sum.
 *
 * Ordinary decode runs one cooperative grid before the attention sum of a layer. This is its counterpart for the K + 1
 * rows of a verifier forward: it completes the previous layer's FFN write, projects, fills the pending banks, selects,
 * attends and projects the output. Committed state is only read. The accepted prefix is published later by its owner.
 */
#pragma once

#include "CUDADeepSeekV4DecodeOutput.h"
#include "CUDADeepSeekV4PrefillIngress.h"
#include "kernels/deepseek4/DeepSeekV4PagedEntries.h"
#include "kernels/deepseek4/DeepSeekV4VerifierCompressor.h"
#include "kernels/deepseek4/DeepSeekV4VerifierDecodeRows.h"
#include "kernels/deepseek4/DeepSeekV4VerifierIndexer.h"
#include "kernels/deepseek4/DeepSeekV4VerifierSparseAttention.h"

#include <cstdint>
#include <memory>
#include <optional>

namespace llaminar2::deepseek4::cuda
{
    /** @brief Pending-bank operations of one layer. A window layer has no compressor, only a ratio-4 layer selects. */
    struct VerifierBankBinding
    {
        DeepSeekV4CUDAVerifierPackRaw raw;
        std::optional<DeepSeekV4CUDAVerifierCompressor> attention, indexer;
        std::optional<DeepSeekV4CUDAVerifierIndexer> select;
        DeepSeekV4CUDAVerifierSparseAttention sparse;
    };

    /** @brief Paged per-seat serving operations for exact single-device verification across 1..32 rows. */
    struct VerifierServingBinding
    {
        DeepSeekV4CUDAVerifierDecodeRows layer;
        PreAttentionSeats seats;
        unsigned seatWidth = 1u;
        const std::uint8_t *reqFirst = nullptr; ///< Optional per-row first row of its request (null = uniform seatWidth).
        const std::uint8_t *reqWidth = nullptr; ///< Optional per-row width of its request (null = uniform seatWidth).
        std::uint8_t *pendingRaw = nullptr;     ///< Staged packed raw records (rows * entryBytes) to preserve pre-attention ring slots at pos >= window.
        bool joinsOutput = false;               ///< Run the output projection in the grid of the attention: one launch less, at the occupancy of the attention.
    };

    /** @brief Cold-prepared program of one layer and one verifier width. */
    class VerifierPreSumProgram final
    {
    public:
        /**
         * @brief Check that all operations belong to one layer and one row count, and admit the grid.
         * @param device Participant that owns every operand.
         * @param ingress Projections of the exact rows, with the previous FFN where that layer ended in a sum.
         * @param priorTape Optional DSpark observation of the trunk that this FFN completes.
         * @param banks Pending-bank operations over the outputs of these projections.
         * @param output Output projection of the attention result.
         * @param generation Identity of the workspace that holds the packed activations.
         * @param reserve Processors left to services that run beside the captured graph.
         * @throws std::invalid_argument If an operation reads another operand than its producer writes.
         */
        [[nodiscard]] static VerifierPreSumProgram prepare(DeviceId device, const DecodeIngressBinding &ingress,
            const std::optional<DSparkHCTape> &priorTape, const VerifierBankBinding &banks,
            const AttentionOutputPartialBinding &output, std::uint64_t generation, NativeCoResidencyReservation reserve);

        /**
         * @brief Prepare one cooperative grid for paged per-seat continuous-batched serving decode/verification.
         * @details Writes directly into per-seat raw rings, compressor carries, and paged compressed pools; rejected
         *          draft slots are restored by VerifierUndoProgram. Supports both uniform and heterogeneous request widths.
         */
        [[nodiscard]] static VerifierPreSumProgram prepareServing(DeviceId device, const DecodeIngressBinding &ingress,
            const std::optional<DSparkHCTape> &priorTape, const VerifierServingBinding &serving,
            const AttentionOutputPartialBinding &output, std::uint64_t generation, NativeCoResidencyReservation reserve);

        /** @brief Record the one cooperative launch. The grid is sized by the projection work of the live rows. */
        void record(void *stream, std::uint64_t generation) const;
        /** @return Blocks of the launch. */
        [[nodiscard]] unsigned blocks() const noexcept;
        /** @return Whether all projections are aligned BF16 matrices and run on the tiles without a block barrier per K step. */
        [[nodiscard]] bool usesRowTiles() const noexcept;

    private:
        struct Impl;
        explicit VerifierPreSumProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
} // namespace llaminar2::deepseek4::cuda
