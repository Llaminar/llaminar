/** @file CUDADeepSeekV4VerifierUndo.cu
 * @brief Save and restore launches of DeepSeekV4VerifierUndo.h, and the program that records the pre-attention grids of verifier rows.
 * A translation unit of its own: it shares no device code with the layer grids.
 */
#include "CUDADeepSeekV4VerifierUndo.h"
#include "CUDADeepSeekV4NativeAttention.h"
#include "CUDADeepSeekV4RowArguments.cuh"
#include "CUDADeepSeekV4VerifierUndo.cuh"

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::deepseek4::cuda
{
namespace
{
    /** @brief Where the rows of one forward stand, for the save. */
    struct SaveArguments
    {
        VerifierUndoLayer layer;
        const std::int32_t *positions[decode_flow::PreAttentionRowsSchedule::kMaxRows];
        unsigned rows;
    };
    /** @brief One block keeps what the rows will replace. It runs before the first row of the forward. */
    __global__ void saveVerifierRows(SaveArguments a)
    {
#pragma unroll 1
        for (unsigned row = 0; row < a.rows; ++row) verifier_undo::save(a.layer, row, unsigned(*a.positions[row]));
    }

    /** @brief Block b restores layer b. Counts outside their ranges stop the device: the transaction would publish a wrong state. */
    __global__ void restoreVerifierRows(const VerifierUndoLayer *layers, unsigned maximumRows, const std::int32_t *executedRows, const std::int32_t *committedRows)
    {
        const VerifierUndoLayer u = layers[blockIdx.x];
        const int rows = *executedRows, kept = *committedRows;
        if (rows < 1 || rows > int(maximumRows) || kept < 0 || kept > rows) __trap();
#pragma unroll 1
        for (int row = kept; row < rows; ++row) verifier_undo::restore(u, unsigned(row));
    }
}

struct VerifierUndoProgram::Impl
{
    const VerifierUndoLayer *table;
    unsigned layers, maximumRows;
    const std::int32_t *executedRows, *committedRows;
};

VerifierUndoProgram VerifierUndoProgram::prepare(DeviceId device, std::span<const VerifierUndoLayer> layers, unsigned maximumRows,
    const std::int32_t *executedRows, const std::int32_t *committedRows, std::span<std::byte> table, void *stream)
{
    const unsigned rows = maximumRows;
    if (!device.is_cuda() || layers.empty() || !rows || !executedRows || !committedRows || !stream || table.size() < tableBytes(layers.size()) ||
        reinterpret_cast<std::uintptr_t>(table.data()) % 8u)
        throw std::invalid_argument("DeepSeek-V4 verifier undo: no layer, no rows, no count word, no stream or no room for the descriptors");
    auto *const images = reinterpret_cast<VerifierUndoLayer *>(table.data());
    for (std::size_t i = 0; i < layers.size(); ++i)
    {
        if (!layers[i].valid(rows) || !layers[i].saved || reinterpret_cast<std::uintptr_t>(layers[i].saved) % 16u)
            throw std::invalid_argument("DeepSeek-V4 verifier undo: layer " + std::to_string(i) + " has no usable state or bank");
        row_arguments::store(layers[i], images + i, stream);
    }
    return VerifierUndoProgram(std::make_shared<const Impl>(Impl{images, static_cast<unsigned>(layers.size()), rows, executedRows, committedRows}));
}

void VerifierUndoProgram::record(void *stream) const
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        throw std::invalid_argument("DeepSeek-V4 verifier undo requires the stream of its forward");
    restoreVerifierRows<<<impl_->layers, 256, 0, native>>>(impl_->table, impl_->maximumRows, impl_->executedRows, impl_->committedRows);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 verifier undo could not be recorded");
}

struct NativeAttentionRowsProgram::Impl
{
    std::vector<NativeAttentionProgram> sealed; ///< The rows, in the order of their positions.
    SaveArguments save;                         ///< Its bank is null when the caller keeps nothing.
    std::uint64_t generation;
};

NativeAttentionRowsProgram NativeAttentionRowsProgram::prepare(DeviceId device, std::span<const NativeAttentionProgram> rows,
    std::span<std::byte> saved, std::uint64_t workspaceGeneration)
{
    const auto count = static_cast<unsigned>(rows.size());
    if (!device.is_cuda() || !count || rows.size() > decode_flow::PreAttentionRowsSchedule::kMaxRows)
        throw std::invalid_argument("DeepSeek-V4 pre-attention rows: no rows or more rows than the schedule has");
    SaveArguments save{.layer = rows[0].committedAttentionState(), .positions = {}, .rows = count};
    for (unsigned r = 0; r < count; ++r)
    {
        const auto state = rows[r].committedAttentionState();
        if (rows[r].decodeMode() != NativeAttentionDecodeMode::Flow || state.ring != save.layer.ring || state.attentionKV != save.layer.attentionKV ||
            state.indexerKV != save.layer.indexerKV || !rows[r].decodePosition())
            throw std::invalid_argument("DeepSeek-V4 pre-attention rows: every row must be a sealed one-row dataflow on the committed state of one layer");
        save.positions[r] = rows[r].decodePosition();
        for (unsigned earlier = 0; earlier < r; ++earlier)
            if (save.positions[earlier] == save.positions[r])
                throw std::invalid_argument("DeepSeek-V4 pre-attention rows: two rows name the same position word");
    }
    if (!saved.empty())
    {
        if (!save.layer.valid(count) || saved.size() < save.layer.bytes(count) || reinterpret_cast<std::uintptr_t>(saved.data()) % 16u)
            throw std::invalid_argument("DeepSeek-V4 pre-attention rows: the bank for replaced state is too small, unaligned or the state cannot be copied");
        save.layer.saved = reinterpret_cast<std::uint8_t *>(saved.data());
    }
    return NativeAttentionRowsProgram(std::make_shared<const Impl>(Impl{{rows.begin(), rows.end()}, save, workspaceGeneration}));
}

void NativeAttentionRowsProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (workspaceGeneration != impl_->generation || !native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        throw std::invalid_argument("DeepSeek-V4 pre-attention rows require their original stream and storage generation");
    if (impl_->save.layer.saved)
    {
        saveVerifierRows<<<1, 256, 0, native>>>(impl_->save);
        if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 pre-attention rows: the save could not be recorded");
    }
    for (const auto &row : impl_->sealed) row.record(stream, workspaceGeneration);
}

unsigned NativeAttentionRowsProgram::rows() const noexcept { return static_cast<unsigned>(impl_->sealed.size()); }
const VerifierUndoLayer &NativeAttentionRowsProgram::undo() const noexcept { return impl_->save.layer; }
} // namespace llaminar2::deepseek4::cuda
