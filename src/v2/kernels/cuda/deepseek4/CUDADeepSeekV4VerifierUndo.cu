/** @file CUDADeepSeekV4VerifierUndo.cu
 * @brief Restore launch of DeepSeekV4VerifierUndo.h. A translation unit of its own: it shares no device code with the layer grids.
 */
#include "CUDADeepSeekV4VerifierUndo.h"
#include "CUDADeepSeekV4RowArguments.cuh"
#include "CUDADeepSeekV4VerifierUndo.cuh"

#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4::cuda
{
namespace
{
    /** @brief Block b restores layer b. A kept count outside 1 .. rows stops the device: the transaction would publish a wrong state. */
    __global__ void restoreVerifierRows(const VerifierUndoLayer *layers, unsigned rows, const std::int32_t *keptRows)
    {
        const VerifierUndoLayer u = layers[blockIdx.x];
        const int kept = *keptRows;
        if (kept < 1 || kept > int(rows)) __trap();
#pragma unroll 1
        for (unsigned row = unsigned(kept); row < rows; ++row) verifier_undo::restore(u, row);
    }
}

struct VerifierUndoProgram::Impl
{
    const VerifierUndoLayer *table;
    unsigned layers, rows;
    const std::int32_t *keptRows;
    int ordinal;
};

VerifierUndoProgram VerifierUndoProgram::prepare(DeviceId device, std::span<const VerifierUndoLayer> layers, unsigned rows,
    const std::int32_t *keptRows, std::span<std::byte> table, void *stream)
{
    if (!device.is_cuda() || layers.empty() || rows < 2u || !keptRows || !stream || table.size() < tableBytes(layers.size()) ||
        reinterpret_cast<std::uintptr_t>(table.data()) % 8u)
        throw std::invalid_argument("DeepSeek-V4 verifier undo: no layer, fewer than two rows, no kept-row word, no stream or no room for the descriptors");
    auto *const images = reinterpret_cast<VerifierUndoLayer *>(table.data());
    for (std::size_t i = 0; i < layers.size(); ++i)
    {
        if (!layers[i].valid(rows) || !layers[i].saved || reinterpret_cast<std::uintptr_t>(layers[i].saved) % 16u)
            throw std::invalid_argument("DeepSeek-V4 verifier undo: layer " + std::to_string(i) + " has no usable state or bank");
        row_arguments::store(layers[i], images + i, stream);
    }
    return VerifierUndoProgram(std::make_shared<const Impl>(Impl{images, static_cast<unsigned>(layers.size()), rows, keptRows, device.ordinal}));
}

void VerifierUndoProgram::record(void *stream) const
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        throw std::invalid_argument("DeepSeek-V4 verifier undo requires the stream of its forward");
    restoreVerifierRows<<<impl_->layers, 256, 0, native>>>(impl_->table, impl_->rows, impl_->keptRows);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 verifier undo could not be recorded");
}
} // namespace llaminar2::deepseek4::cuda
