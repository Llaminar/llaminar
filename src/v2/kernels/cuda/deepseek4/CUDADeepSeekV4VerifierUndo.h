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
     * The verifier grids save what rows 1 .. rows - 1 replace (NativeAttentionRowsProgram). This program reads how many input rows the
     * transaction keeps and restores the others. One block per layer; no host value takes part.
     */
    class VerifierUndoProgram final
    {
    public:
        /** @return Bytes of device memory for the descriptors of @p layers layers. */
        [[nodiscard]] static std::size_t tableBytes(std::size_t layers) noexcept { return layers * sizeof(VerifierUndoLayer); }
        /**
         * @param layers The descriptors that the verifier grids of this forward saved with, in any order.
         * @param rows Input rows of the forward, including the anchor.
         * @param keptRows Device word with the number of input rows that stay, 1 .. rows. Read when the launch runs.
         * @param table Persistent device memory of tableBytes(layers.size()), aligned to 8 bytes. Written on @p stream here.
         * @throws std::invalid_argument For a descriptor that valid() refuses, no layer, no word or foreign memory.
         */
        [[nodiscard]] static VerifierUndoProgram prepare(DeviceId device, std::span<const VerifierUndoLayer> layers, unsigned rows,
            const std::int32_t *keptRows, std::span<std::byte> table, void *stream);
        /** @brief Record the launch on the stream of the forward. Its grid is the number of layers. */
        void record(void *stream) const;
    private:
        struct Impl;
        explicit VerifierUndoProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
}
