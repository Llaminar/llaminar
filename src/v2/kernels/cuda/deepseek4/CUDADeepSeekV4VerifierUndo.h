/** @file CUDADeepSeekV4VerifierUndo.h
 * @brief Two launches per verifier forward, each for all layers: the first keeps the committed attention state that the rows replace, the last writes back what
 *        rejected rows replaced.
 */
#pragma once
#include "backends/DeviceId.h"
#include "kernels/deepseek4/DeepSeekV4VerifierUndo.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace llaminar2::serving_step
{
    struct Window;
}

namespace llaminar2::deepseek4::cuda
{
    /** @brief Enqueue the copy of the descriptor of one layer to its place in the table that the save and the restore read. Cold. */
    void storeVerifierUndoLayer(const VerifierUndoLayer &layer, VerifierUndoLayer *to, void *stream);

    /**
     * @brief Keep what the rows of one verifier forward will replace, in all layers of a participant.
     *
     * It runs before the first grid of the forward. Nothing before a layer's own first grid writes the committed state of that layer, so one launch can do it for
     * all of them. One block per layer and row; a launch in front of every layer cost more than its copies.
     */
    class VerifierSaveProgram final
    {
    public:
        /**
         * @param table Device array of @p layers descriptors. storeVerifierUndoLayer() fills it before the first launch.
         * @param positions Device words with the positions of the rows, one after the other. Read when the launch runs.
         * @param rows Exact rows of this forward.
         * @param seats Optional device array of one seat per request (or per row when @p reqFirst is set); null for one request (seat zero).
         * @param seatCount Number of seats in the banks when @p seats is set; must be 1 when @p seats is null.
         * @param perSeatRows Consecutive rows owned by each request (defaults to @p rows when zero).
         * @param reqFirst Optional per-row first index of its request (mixed-width mode: skips anchor rows and uses per-row seats). */
        [[nodiscard]] static VerifierSaveProgram prepare(DeviceId device, const VerifierUndoLayer *table, std::size_t layers, const std::int32_t *positions, unsigned rows,
            const std::uint32_t *seats = nullptr, unsigned seatCount = 1u, unsigned perSeatRows = 0u, const std::uint8_t *reqFirst = nullptr,
            const std::uint32_t *liveRows = nullptr);
        /** @brief Record the launch on the stream of the forward. Its grid is layers times rows. */
        void record(void *stream) const;
    private:
        struct Impl;
        explicit VerifierSaveProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };

    /**
     * @brief Restore of the rejected rows of one verifier forward, for all layers of a participant.
     *
     * VerifierSaveProgram kept what the rows replaced. This program reads how many input rows the forward had
     * and how many the transaction commits, and restores the others. One block per layer; no host value takes part.
     */
    class VerifierUndoProgram final
    {
    public:
        /** @return Bytes of device memory for the descriptors of @p layers layers. */
        [[nodiscard]] static std::size_t tableBytes(std::size_t layers) noexcept { return layers * sizeof(VerifierUndoLayer); }
        /**
         * @param layers The descriptors of the verifier grids in the order of the table.
         * @param maximumRows Most input rows of a forward. The banks hold that many rows.
         * @param executedRows Device word with the input rows of the forward that ran, 1 .. maximumRows. Read when the launch runs.
         * @param committedRows Device word with the input rows that stay, 0 .. *executedRows. Read when the launch runs.
         * @param table Persistent device memory of tableBytes(layers.size()), aligned to 8 bytes, filled by storeVerifierUndoLayer().
         * @throws std::invalid_argument For a descriptor that valid() refuses, no layer, no word or foreign memory.
         */
        [[nodiscard]] static VerifierUndoProgram prepare(DeviceId device, std::span<const VerifierUndoLayer> layers, unsigned maximumRows,
            const std::int32_t *executedRows, const std::int32_t *committedRows, std::span<const std::byte> table);
        /**
         * @brief Restore the rejected rows of every request in a serving body with drafts.
         *
         * Reads @c window->settled, @c window->settle_width and @c window->settle_row[] on the device and writes back what
         * the rows behind each request's accepted prefix replaced in its seat.
         */
        [[nodiscard]] static VerifierUndoProgram prepareServing(DeviceId device, std::span<const VerifierUndoLayer> layers, unsigned maximumRows,
            const serving_step::Window *window, std::span<const std::byte> table, unsigned perSeatRows = 0u);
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
    void recordVerifierRowsTape(const float *streams, int rows, int hc, int hidden, std::span<float> bank, int layers, int ordinal, void *stream,
        const std::uint32_t *liveRows = nullptr);
}
