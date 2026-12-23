/** @file CUDADeepSeekV4PreAttentionRows.inc
 * @brief The pre-attention dataflow for the rows of one grouped target forward.
 *
 * A verifier row is an ordinary decode row at the next position: it reads the state that the rows before it left and writes its own. This
 * kernel therefore runs the one-row dataflow (CUDADeepSeekV4PreAttentionFlow.cuh) for one row after the other inside one cooperative launch.
 * Every row has its own argument image, position and bank, so the device code of ordinary decode is used unchanged and every row gets its bits.
 *
 * Order between rows needs no barrier of its own. A block starts row r + 1 after it has finished row r. It finishes row r only after every
 * block has arrived at the event LowRank of that row, and every write of committed state (raw ring, compressor state, pool entries) precedes
 * the arrival of its block. So the state of row r is complete before any block reads anything for row r + 1.
 *
 * The rows write the committed state directly. Before the first row, block 0 keeps what the later rows will replace
 * (DeepSeekV4VerifierUndo.h): it also takes part in the first event of every row, so no later row can write before the copy is complete.
 * VerifierUndoProgram writes the copies back for rejected rows. Included after CUDADeepSeekV4NativeAttention.inc.
 */
#include "CUDADeepSeekV4RowArguments.cuh"
#include "CUDADeepSeekV4VerifierUndo.cuh"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"
#include <vector>

namespace llaminar2::deepseek4::cuda
{
    /** @brief Launch parameters of the one-row kernel, as one image per row. */
    struct PreAttentionRowArguments
    {
        DecodeIngressArgs before;
        ResidentSparseDecode a;
        DecodeOutputArgs after;
    };
    static_assert(sizeof(PreAttentionRowArguments) % sizeof(std::uint64_t) == 0 && std::is_trivially_copyable_v<PreAttentionRowArguments>);

    template <bool Selected>
    __device__ __forceinline__ void executePreAttentionRowsFlow(const PreAttentionRowArguments *table, const decode_flow::PreAttentionWeights &exact,
                                                                decode_flow::PreAttentionBank *banks, unsigned rows, const VerifierUndoLayer &undo,
                                                                std::uint8_t *storage)
    {
        if (!rows || rows > decode_flow::PreAttentionRowsSchedule::kMaxRows) backend::invalidDeviceState();
        if (undo.saved && !decode_flow::logicalBlock(blockIdx.x, gridDim.x))
        {
#pragma unroll 1
            for (unsigned row = 1; row < rows; ++row) verifier_undo::save(undo, row, unsigned(*table[row].a.attention.positions));
            __syncthreads();
        }
#pragma unroll 1
        for (unsigned row = 0; row < rows; ++row)
        {
            executePreAttentionFlow<Selected>(table[row].before, table[row].a, table[row].after, exact, banks[row], storage);
            __syncthreads(); // The next row plans its shared memory anew.
        }
    }

    extern "C" __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void deepSeekV4PreAttentionRowsFlowCSA(
        const PreAttentionRowArguments *table, const __grid_constant__ decode_flow::PreAttentionWeights exact, decode_flow::PreAttentionBank *banks, unsigned rows,
        const __grid_constant__ VerifierUndoLayer undo)
    {
        extern __shared__ __align__(16) std::uint8_t storage[];
        executePreAttentionRowsFlow<true>(table, exact, banks, rows, undo, storage);
    }
    extern "C" __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void deepSeekV4PreAttentionRowsFlowWindowOrHCA(
        const PreAttentionRowArguments *table, const __grid_constant__ decode_flow::PreAttentionWeights exact, decode_flow::PreAttentionBank *banks, unsigned rows,
        const __grid_constant__ VerifierUndoLayer undo)
    {
        extern __shared__ __align__(16) std::uint8_t storage[];
        executePreAttentionRowsFlow<false>(table, exact, banks, rows, undo, storage);
    }

    struct NativeAttentionRowsProgram::Impl
    {
        NativeCooperativeKernelAdmission admitted;
        const PreAttentionRowArguments *table;      ///< One image per row, in device memory.
        decode_flow::PreAttentionWeights exact;     ///< The weights of the layer, the same for every row.
        decode_flow::PreAttentionBank *banks;       ///< One bank per row.
        unsigned rows, blocks;
        VerifierUndoLayer undo;                     ///< Fifth argument. Its bank is null when the caller keeps nothing.
        std::uint64_t generation;
        std::vector<NativeAttentionProgram> sealed; ///< Keep what the rows borrowed alive.
    };

    std::size_t NativeAttentionRowsProgram::tableBytes(unsigned rows) noexcept { return std::size_t(rows) * sizeof(PreAttentionRowArguments); }

    VerifierUndoLayer NativeAttentionRowsProgram::committedState(const NativeAttentionProgram &row)
    {
        const auto &p = *row.impl_;
        if (!std::holds_alternative<PreSumArguments>(p.preSum)) throw std::invalid_argument("DeepSeek-V4 pre-attention rows: the row is no fixed one-row program");
        const auto &ingress = std::get<PreSumArguments>(p.preSum).ingress;
        VerifierUndoLayer u{.ring = const_cast<std::uint8_t *>(reinterpret_cast<const std::uint8_t *>(p.attention.rawRing)),
            .entryBytes = static_cast<std::uint32_t>(p.attention.format.entryBytes()), .window = static_cast<std::uint32_t>(p.attention.window)};
        if (const auto &s = ingress.compressedAttention; s.pool.pool)
        {
            u.attentionKV = s.stateKV;
            u.attentionScore = s.stateScore;
            u.attentionRows = static_cast<std::uint32_t>(s.pool.geometry.stateRows());
            u.attentionWidth = static_cast<std::uint32_t>(s.pool.geometry.projectionWidth());
        }
        if (const auto &s = ingress.compressedIndexer; s.pool.pool)
        {
            u.indexerKV = s.stateKV;
            u.indexerScore = s.stateScore;
            u.indexerRows = static_cast<std::uint32_t>(s.pool.geometry.stateRows());
            u.indexerWidth = static_cast<std::uint32_t>(s.pool.geometry.projectionWidth());
        }
        return u;
    }

    NativeAttentionRowsProgram NativeAttentionRowsProgram::prepare(DeviceId device, std::span<const NativeAttentionProgram> rows, std::span<std::byte> table,
        std::span<std::byte> saved, void *stream, std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
    {
        const auto count = static_cast<unsigned>(rows.size());
        if (!count || rows.size() > decode_flow::PreAttentionRowsSchedule::kMaxRows || !stream || table.size() < tableBytes(count) ||
            reinterpret_cast<std::uintptr_t>(table.data()) % 16u)
            throw std::invalid_argument("DeepSeek-V4 pre-attention rows: no rows, too many rows, no stream or no room for the argument images");
        const auto &first = *rows[0].impl_;
        const auto equalWeights = [](const decode_flow::PreAttentionWeights &x, const decode_flow::PreAttentionWeights &y) {
            return std::memcmp(&x, &y, sizeof(x)) == 0;
        };
        for (unsigned r = 0; r < count; ++r)
        {
            const auto &p = *rows[r].impl_;
            if (!p.decode || !p.flow || !std::holds_alternative<PreSumArguments>(p.preSum) || p.generation != workspaceGeneration)
                throw std::invalid_argument("DeepSeek-V4 pre-attention rows: every row must be a sealed one-row dataflow of this workspace");
            if (p.flow != first.flow + r || p.indexed.has_value() != first.indexed.has_value() || !equalWeights(p.exact, first.exact) ||
                p.liveOutputBlocks != first.liveOutputBlocks || p.attention.rawRing != first.attention.rawRing || p.attention.pool != first.attention.pool)
                throw std::invalid_argument("DeepSeek-V4 pre-attention rows: the rows need consecutive banks and the weights and state of one layer");
        }
        const auto function = first.indexed ? reinterpret_cast<const void *>(&deepSeekV4PreAttentionRowsFlowCSA)
                                            : reinterpret_cast<const void *>(&deepSeekV4PreAttentionRowsFlowWindowOrHCA);
        const auto admitted = Native::prepare(device, function, backend::kThreads, decode_flow::kSharedBytes, workspaceGeneration,
            NativeResidentLaunchPolicy::Cooperative, reserve);
        if (admitted.maximumGrid() < first.liveOutputBlocks)
            throw std::invalid_argument("DeepSeek-V4 pre-attention rows: the device does not keep the grid of the one-row dataflow resident");
        auto undo = committedState(rows[0]);
        if (!saved.empty())
        {
            if (!undo.valid(count) || saved.size() < undo.bytes(count) || reinterpret_cast<std::uintptr_t>(saved.data()) % 16u)
                throw std::invalid_argument("DeepSeek-V4 pre-attention rows: the bank for replaced state is too small, unaligned or the state cannot be copied");
            undo.saved = reinterpret_cast<std::uint8_t *>(saved.data());
        }
        auto *const images = reinterpret_cast<PreAttentionRowArguments *>(table.data());
        for (unsigned r = 0; r < count; ++r)
        {
            const auto &p = *rows[r].impl_;
            const auto &bound = std::get<PreSumArguments>(p.preSum);
            const PreAttentionRowArguments image{bound.ingress,
                ResidentSparseDecode{p.attention, p.raw, p.indexed.value_or(CompetitiveShortlist{}), p.rows.groups, p.admittedContext, r ? GridVisit{} : p.visit},
                bound.output};
            row_arguments::store(image, images + r, stream);
        }
        return NativeAttentionRowsProgram(std::make_shared<const Impl>(Impl{admitted, images, first.exact, first.flow, count, first.liveOutputBlocks, undo,
            workspaceGeneration, {rows.begin(), rows.end()}}));
    }

    void NativeAttentionRowsProgram::record(void *stream, std::uint64_t workspaceGeneration) const
    {
        const auto native = static_cast<cudaStream_t>(stream);
        if (!impl_ || workspaceGeneration != impl_->generation || !native || native == cudaStreamLegacy || native == cudaStreamPerThread)
            throw std::invalid_argument("DeepSeek-V4 pre-attention rows require their original stream and storage generation");
        auto *table = impl_->table;
        auto exact = impl_->exact;
        auto *banks = impl_->banks;
        auto rows = impl_->rows;
        auto undo = impl_->undo;
        void *params[]{&table, &exact, &banks, &rows, &undo};
        Native::launch(impl_->admitted, params, impl_->blocks, stream, workspaceGeneration);
    }

    unsigned NativeAttentionRowsProgram::rows() const noexcept { return impl_->rows; }
    const VerifierUndoLayer &NativeAttentionRowsProgram::undo() const noexcept { return impl_->undo; }
}
