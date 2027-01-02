/** @file CUDADeepSeekV4VerifierUndo.cu
 * @brief Save and restore launches of DeepSeekV4VerifierUndo.h, and the program that records the pre-attention grids of verifier rows.
 * A translation unit of its own: it shares no device code with the layer grids.
 */
#include "CUDADeepSeekV4VerifierUndo.h"
#include "CUDADeepSeekV4NativeAttention.h"
#include "CUDADeepSeekV4RowArguments.cuh"
#include "CUDADeepSeekV4VerifierUndo.cuh"
#include "kernels/common/ServingStepRules.h"

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::deepseek4::cuda
{
static_assert(decode_flow::kMaxWideBodyRows == serving_step::kMaxBodyRows, "serving row cap drift");
namespace
{
    /** @brief One block per layer and row keeps what that row will replace. A descriptor that nobody stored stops the device. */
    __global__ void saveVerifierRows(const VerifierUndoLayer *layers, const std::int32_t *positions, const std::uint32_t *seats,
        const std::uint8_t *reqFirst, unsigned seatCount, unsigned rows, unsigned perSeatRows)
    {
        const unsigned row = blockIdx.x % rows;
        if (reqFirst && row == static_cast<unsigned>(reqFirst[row])) return; // Anchor rows are always committed, never restored.
        const VerifierUndoLayer u = layers[blockIdx.x / rows];
        const int position = positions[row];
        const unsigned seat = seats ? (reqFirst ? seats[row] : seats[row / perSeatRows]) : 0u;
        const unsigned checkWidth = reqFirst ? (serving_step::kMaxDrafts + 1u) : perSeatRows;
        if (!u.saved || !u.valid(checkWidth) || position < 0 || seat >= seatCount) __trap();
        verifier_undo::save(u, row, static_cast<unsigned>(position), seat);
    }

    /** @brief Striped-row save of only the device-counted live non-anchor rows (1..*liveRows). */
    __global__ void saveVerifierRowsCounted(const VerifierUndoLayer *layers, const std::int32_t *positions, const std::uint32_t *seats,
        const std::uint8_t *reqFirst, unsigned seatCount, unsigned maxRows, unsigned perSeatRows, const std::uint32_t *liveRows)
    {
        const unsigned live = *liveRows;
        if (!live || live > maxRows) __trap();
        const VerifierUndoLayer u = layers[blockIdx.x];
        const unsigned checkWidth = reqFirst ? (serving_step::kMaxDrafts + 1u) : perSeatRows;
        if (!u.saved || !u.valid(checkWidth)) __trap();
#pragma unroll 1
        for (unsigned row = blockIdx.y; row < live; row += gridDim.y)
        {
            if (reqFirst && row == static_cast<unsigned>(reqFirst[row])) continue;
            const int position = positions[row];
            const unsigned seat = seats ? (reqFirst ? seats[row] : seats[row / perSeatRows]) : 0u;
            if (position < 0 || seat >= seatCount) __trap();
            verifier_undo::save(u, row, static_cast<unsigned>(position), seat);
        }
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

    /** @brief Block b restores the rejected rows of every request in layer b, using the seat and position that saveVerifierRows() kept. */
    __global__ void restoreServingVerifierRows(const VerifierUndoLayer *layers, unsigned maximumRows, const serving_step::Window *window)
    {
        if (window->settle_max_width <= 1u && window->settle_width <= 1u) return; // Fast-exit when no request had draft rows.
        const VerifierUndoLayer u = layers[blockIdx.x];
        const std::uint32_t requests = window->settled, width = window->settle_width;
        if (!requests || requests > serving_step::kMaxSeats) __trap();
        const bool mixed = window->settle_end[0] != 0u;
        if (!mixed && (!width || requests > maximumRows / width)) __trap();
        const std::uint32_t maxWidth = window->settle_max_width ? window->settle_max_width : width;
        if (!u.saved || !u.valid(maxWidth)) __trap();
        const std::uint32_t uniformRows = requests * width;
#pragma unroll 1
        for (std::uint32_t request = 0u; request < requests; ++request)
        {
            const std::uint32_t last = window->settle_row[request];
            const std::uint32_t first = mixed ? window->settle_first[request] : (last - last % width);
            const std::uint32_t end = mixed ? window->settle_end[request] : (first + width);
            if (last < first || last >= end || (end - first) > maxWidth || end > maximumRows || (!mixed && end > uniformRows)) __trap();
#pragma unroll 1
            for (std::uint32_t row = last + 1u; row < end; ++row) verifier_undo::restore(u, row);
        }
    }
}

namespace
{
    struct TapeArguments
    {
        const float *streams;
        float *slice; ///< bank + ordinal * hidden; rows are layers * hidden apart.
        unsigned rows, hc, hidden, pitch;
        const std::uint32_t *liveRows;
    };
    /** @brief One thread per row and column. The streams are added in their order, as the HC write does. */
    __global__ void observeVerifierRows(TapeArguments a)
    {
        const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= std::size_t(a.rows) * a.hidden) return; // Last block only.
        const std::size_t row = i / a.hidden, column = i % a.hidden;
        const float *const x = a.streams + row * a.hc * a.hidden + column;
        float sum = x[0];
#pragma unroll 1
        for (unsigned lane = 1; lane < a.hc; ++lane) sum = __fadd_rn(sum, x[std::size_t(lane) * a.hidden]);
        a.slice[row * a.pitch + column] = __fdiv_rn(sum, float(a.hc));
    }
    /** @brief Persistent striped column-wide observer for device-counted live rows. */
    __global__ void observeVerifierRowsCounted(TapeArguments a)
    {
        const unsigned live = *a.liveRows;
        if (!live || live > a.rows) __trap();
        const std::size_t column = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (column >= a.hidden) return;
#pragma unroll 1
        for (unsigned row = blockIdx.y; row < live; row += gridDim.y)
        {
            const float *const x = a.streams + std::size_t(row) * a.hc * a.hidden + column;
            float sum = x[0];
#pragma unroll 1
            for (unsigned lane = 1; lane < a.hc; ++lane) sum = __fadd_rn(sum, x[std::size_t(lane) * a.hidden]);
            a.slice[std::size_t(row) * a.pitch + column] = __fdiv_rn(sum, float(a.hc));
        }
    }
}

void recordVerifierRowsTape(const float *streams, int rows, int hc, int hidden, std::span<float> bank, int layers, int ordinal, void *stream,
    const std::uint32_t *liveRows)
{
    const auto native = static_cast<cudaStream_t>(stream);
    const auto cells = static_cast<std::size_t>(rows > 0 ? rows : 0) * static_cast<std::size_t>(hidden > 0 ? hidden : 0);
    const auto first = reinterpret_cast<std::uintptr_t>(streams), last = first + cells * static_cast<std::size_t>(hc > 0 ? hc : 0) * sizeof(float);
    const auto begin = reinterpret_cast<std::uintptr_t>(bank.data()), end = begin + bank.size_bytes();
    if (!streams || !cells || hc <= 0 || hc > 4 || layers <= 0 || ordinal < 0 || ordinal >= layers || bank.size() != cells * static_cast<std::size_t>(layers) ||
        !native || native == cudaStreamLegacy || native == cudaStreamPerThread || !(last <= begin || end <= first))
        throw std::invalid_argument("DeepSeek-V4 verifier rows tape: wrong bank size, ordinal, stream or overlapping memory");
    const TapeArguments a{streams, bank.data() + static_cast<std::size_t>(ordinal) * hidden, static_cast<unsigned>(rows), static_cast<unsigned>(hc),
        static_cast<unsigned>(hidden), static_cast<unsigned>(layers) * static_cast<unsigned>(hidden), liveRows};
    if (liveRows)
    {
        const unsigned colBlocks = static_cast<unsigned>((static_cast<std::size_t>(hidden) + 255u) / 256u);
        const unsigned rowStripes = rows >= 9 ? 8u : 1u;
        observeVerifierRowsCounted<<<dim3(colBlocks, rowStripes), 256, 0, native>>>(a);
    }
    else
        observeVerifierRows<<<static_cast<unsigned>((cells + 255u) / 256u), 256, 0, native>>>(a);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 verifier rows tape could not be recorded");
}

void storeVerifierUndoLayer(const VerifierUndoLayer &layer, VerifierUndoLayer *to, void *stream)
{
    if (!layer.saved || !to || reinterpret_cast<std::uintptr_t>(to) % 8u || !stream)
        throw std::invalid_argument("DeepSeek-V4 verifier undo: a descriptor without a bank, a place or a stream");
    row_arguments::store(layer, to, stream);
}

struct VerifierSaveProgram::Impl
{
    const VerifierUndoLayer *table;
    const std::int32_t *positions;
    const std::uint32_t *seats;
    const std::uint8_t *reqFirst;
    unsigned layers, rows, seatCount, perSeatRows;
    const std::uint32_t *liveRows;
};

VerifierSaveProgram VerifierSaveProgram::prepare(DeviceId device, const VerifierUndoLayer *table, std::size_t layers, const std::int32_t *positions, unsigned rows,
    const std::uint32_t *seats, unsigned seatCount, unsigned perSeatRows, const std::uint8_t *reqFirst, const std::uint32_t *liveRows)
{
    const unsigned width = perSeatRows ? perSeatRows : rows;
    if (!device.is_cuda() || !table || reinterpret_cast<std::uintptr_t>(table) % 8u || !layers || !positions || !rows ||
        rows > serving_step::kMaxBodyRows || !seatCount || (!seats && (seatCount != 1u || width != rows || reqFirst != nullptr)) ||
        width == 0u || width > rows || rows % width != 0u)
        throw std::invalid_argument("DeepSeek-V4 verifier save: no descriptors, no position words, wrong seats or a wrong number of rows");
    return VerifierSaveProgram(std::make_shared<const Impl>(Impl{table, positions, seats, reqFirst, static_cast<unsigned>(layers), rows, seatCount, width, liveRows}));
}

void VerifierSaveProgram::record(void *stream) const
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        throw std::invalid_argument("DeepSeek-V4 verifier save requires the stream of its forward");
    if (impl_->liveRows)
    {
        const unsigned rowStripes = impl_->rows >= 9u ? 8u : 1u;
        saveVerifierRowsCounted<<<dim3(impl_->layers, rowStripes), 256, 0, native>>>(impl_->table, impl_->positions, impl_->seats, impl_->reqFirst, impl_->seatCount, impl_->rows, impl_->perSeatRows, impl_->liveRows);
    }
    else
        saveVerifierRows<<<impl_->layers * impl_->rows, 256, 0, native>>>(impl_->table, impl_->positions, impl_->seats, impl_->reqFirst, impl_->seatCount, impl_->rows, impl_->perSeatRows);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 verifier save could not be recorded");
}

struct VerifierUndoProgram::Impl
{
    const VerifierUndoLayer *table;
    unsigned layers, maximumRows;
    const std::int32_t *executedRows, *committedRows;
    const serving_step::Window *window;
};

VerifierUndoProgram VerifierUndoProgram::prepare(DeviceId device, std::span<const VerifierUndoLayer> layers, unsigned maximumRows,
    const std::int32_t *executedRows, const std::int32_t *committedRows, std::span<const std::byte> table)
{
    const unsigned rows = maximumRows;
    if (!device.is_cuda() || layers.empty() || !rows || !executedRows || !committedRows || table.size() < tableBytes(layers.size()) ||
        reinterpret_cast<std::uintptr_t>(table.data()) % 8u)
        throw std::invalid_argument("DeepSeek-V4 verifier undo: no layer, no rows, no count word or no descriptors");
    const auto *const images = reinterpret_cast<const VerifierUndoLayer *>(table.data());
    for (std::size_t i = 0; i < layers.size(); ++i)
        if (!layers[i].valid(rows) || !layers[i].saved || reinterpret_cast<std::uintptr_t>(layers[i].saved) % 16u)
            throw std::invalid_argument("DeepSeek-V4 verifier undo: layer " + std::to_string(i) + " has no usable state or bank");
    return VerifierUndoProgram(std::make_shared<const Impl>(Impl{images, static_cast<unsigned>(layers.size()), rows, executedRows, committedRows, nullptr}));
}

VerifierUndoProgram VerifierUndoProgram::prepareServing(DeviceId device, std::span<const VerifierUndoLayer> layers, unsigned maximumRows,
    const serving_step::Window *window, std::span<const std::byte> table, unsigned perSeatRows)
{
    const unsigned rows = maximumRows;
    const unsigned width = perSeatRows ? perSeatRows : rows;
    if (!device.is_cuda() || layers.empty() || !rows || !width || width > rows || !window || table.size() < tableBytes(layers.size()) ||
        reinterpret_cast<std::uintptr_t>(table.data()) % 8u)
        throw std::invalid_argument("DeepSeek-V4 verifier undo: no layer, no rows, no serving window or no descriptors");
    const auto *const images = reinterpret_cast<const VerifierUndoLayer *>(table.data());
    for (std::size_t i = 0; i < layers.size(); ++i)
        if (!layers[i].valid(width) || !layers[i].saved || reinterpret_cast<std::uintptr_t>(layers[i].saved) % 16u)
            throw std::invalid_argument("DeepSeek-V4 verifier undo: layer " + std::to_string(i) + " has no usable state or bank");
    return VerifierUndoProgram(std::make_shared<const Impl>(Impl{images, static_cast<unsigned>(layers.size()), rows, nullptr, nullptr, window}));
}

void VerifierUndoProgram::record(void *stream) const
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        throw std::invalid_argument("DeepSeek-V4 verifier undo requires the stream of its forward");
    if (impl_->window)
        restoreServingVerifierRows<<<impl_->layers, 256, 0, native>>>(impl_->table, impl_->maximumRows, impl_->window);
    else
        restoreVerifierRows<<<impl_->layers, 256, 0, native>>>(impl_->table, impl_->maximumRows, impl_->executedRows, impl_->committedRows);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 verifier undo could not be recorded");
}

struct NativeAttentionRowsProgram::Impl
{
    NativeAttentionRowsGrid grid;               ///< All rows in one launch.
    unsigned rows;
    VerifierUndoLayer undo;                     ///< Its bank is null when the caller keeps nothing.
    std::uint64_t generation;
};

NativeAttentionRowsProgram NativeAttentionRowsProgram::prepare(DeviceId device, std::span<const NativeAttentionProgram> rows,
    decode_flow::PreAttentionRowMemory memory, std::span<std::byte> saved, std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    const auto count = static_cast<unsigned>(rows.size());
    if (!device.is_cuda() || !count || rows.size() > decode_flow::PreAttentionRowsSchedule::kMaxRows)
        throw std::invalid_argument("DeepSeek-V4 pre-attention rows: no rows or more rows than the schedule has");
    auto undo = rows[0].committedAttentionState();
    std::array<const std::int32_t *, decode_flow::PreAttentionRowsSchedule::kMaxRows> positions{};
    for (unsigned r = 0; r < count; ++r)
    {
        const auto state = rows[r].committedAttentionState();
        if (rows[r].decodeMode() != NativeAttentionDecodeMode::Flow || state.ring != undo.ring || state.attentionKV != undo.attentionKV ||
            state.indexerKV != undo.indexerKV || !rows[r].decodePosition())
            throw std::invalid_argument("DeepSeek-V4 pre-attention rows: every row must be a sealed one-row dataflow on the committed state of one layer");
        positions[r] = rows[r].decodePosition();
        for (unsigned earlier = 0; earlier < r; ++earlier)
            if (positions[earlier] == positions[r])
                throw std::invalid_argument("DeepSeek-V4 pre-attention rows: two rows name the same position word");
    }
    if (!saved.empty())
    {
        if (!undo.valid(count) || saved.size() < undo.bytes(count) || reinterpret_cast<std::uintptr_t>(saved.data()) % 16u)
            throw std::invalid_argument("DeepSeek-V4 pre-attention rows: the bank for replaced state is too small, unaligned or the state cannot be copied");
        undo.saved = reinterpret_cast<std::uint8_t *>(saved.data());
    }
    return NativeAttentionRowsProgram(std::make_shared<const Impl>(Impl{NativeAttentionRowsGrid::prepare(device, rows, memory, workspaceGeneration, reserve), count, undo, workspaceGeneration}));
}

void NativeAttentionRowsProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (workspaceGeneration != impl_->generation || !native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        throw std::invalid_argument("DeepSeek-V4 pre-attention rows require their original stream and storage generation");
    impl_->grid.record(stream, workspaceGeneration);
}

unsigned NativeAttentionRowsProgram::rows() const noexcept { return impl_->rows; }
const VerifierUndoLayer &NativeAttentionRowsProgram::undo() const noexcept { return impl_->undo; }
} // namespace llaminar2::deepseek4::cuda
