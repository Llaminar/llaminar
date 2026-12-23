/** @file CUDADeepSeekV4VerifierUndo.h
 * @brief One launch that writes back, in every layer, the committed attention state that rejected verifier rows replaced.
 */
#pragma once
#include "backends/DeviceId.h"
#include "kernels/deepseek4/DeepSeekV4VerifierUndo.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace llaminar2::deepseek4::cuda
{
    /**
     * @brief Restore of the rejected rows of one verifier forward, for all layers of a participant.
     *
     * The verifier grids save what their rows replace (NativeAttentionRowsProgram). This program reads how many input rows the forward had
     * and how many the transaction commits, and restores the others. One block per layer; no host value takes part.
     */
    class VerifierUndoProgram final
    {
    public:
        /** @return Bytes of device memory for the descriptors of @p layers layers. */
        [[nodiscard]] static std::size_t tableBytes(std::size_t layers) noexcept { return layers * sizeof(VerifierUndoLayer); }
        /**
         * @param layers The descriptors that the verifier grids saved with, in any order.
         * @param maximumRows Most input rows of a forward. The banks hold that many rows.
         * @param executedRows Device word with the input rows of the forward that ran, 1 .. maximumRows. Read when the launch runs.
         * @param committedRows Device word with the input rows that stay, 0 .. *executedRows. Read when the launch runs.
         * @param table Persistent device memory of tableBytes(layers.size()), aligned to 8 bytes. Written on @p stream here.
         * @throws std::invalid_argument For a descriptor that valid() refuses, no layer, no word or foreign memory.
         */
        [[nodiscard]] static VerifierUndoProgram prepare(DeviceId device, std::span<const VerifierUndoLayer> layers, unsigned maximumRows,
            const std::int32_t *executedRows, const std::int32_t *committedRows, std::span<std::byte> table, void *stream);
        /** @brief Record the launch on the stream of the forward. Its grid is the number of layers. */
        void record(void *stream) const;
    private:
        struct Impl;
        explicit VerifierUndoProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };

    /**
     * @brief Record the DSpark observation of complete residual streams: per row and column the mean of the streams, added in stream order.
     *
     * The grids of ordinary decode rows complete the streams of a tapped layer without observing them. This launch reads the finished
     * streams and writes the same words that the HC write of the grouped programs publishes (CUDADeepSeekV4DSparkHCTape.cuh).
     * @param streams [rows, hc, hidden] finished residual streams.
     * @param bank Whole [rows, layers, hidden] feature bank. Only the slice @p ordinal is written.
     * @throws std::invalid_argument For a bank of another size, a foreign stream or overlapping memory.
     */
    void recordVerifierRowsTape(const float *streams, int rows, int hc, int hidden, std::span<float> bank, int layers, int ordinal, void *stream);
}
