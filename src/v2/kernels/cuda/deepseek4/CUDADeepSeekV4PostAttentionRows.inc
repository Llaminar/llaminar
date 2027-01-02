/**
 * @file CUDADeepSeekV4PostAttentionRows.inc
 * @brief Entry and cold preparation of the post-attention dataflow for several rows.
 *
 * Included after CUDADeepSeekV4PackedDecodePostAttention.inc by both translation units: the Hopper unit defines the kernel, the other
 * one prepares and records it.
 */
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"

namespace llaminar2::deepseek4::cuda
{
/**
 * @brief Arguments of every row, passed by value. Rows behind the live ones are not read.
 * @details From global memory every block would first wait for the pointers that say what it has to load: 1.7 us per layer, 2.7 us with a cold L2 (H100 NVL).
 */
struct PackedDecodePostRowTable
{
    PackedDecodePostArguments row[decode_flow::PostAttentionRowsSchedule::kMaxRows];
};
static_assert(sizeof(PackedDecodePostRowTable) + sizeof(void *) + sizeof(std::uint64_t) <= 32764u, "a kernel takes at most 32,764 bytes of arguments");
} // namespace llaminar2::deepseek4::cuda

#if defined(LLAMINAR_DSV4_SHARED_FP8_DECODE_TU)
#include "CUDADeepSeekV4PostAttentionRowsFlow.cuh"
#if defined(LLAMINAR_DSV4_GROUPED_POST_TU)
#include "CUDADeepSeekV4PostAttentionGroupedFlow.cuh"
namespace llaminar2::deepseek4::cuda
{
static_assert(sizeof(WideGroupScratch) <= PackedDecodePostAttentionRowsProgram::kGroupedScratchBytes);
extern "C" const void *llaminarPostAttentionGroupedRowsFlowEntry() noexcept
{
    return reinterpret_cast<const void *>(&postAttentionGroupedRowsFlowKernel);
}
extern "C" const void *llaminarPostAttentionGroupedDraftRowsFlowEntry() noexcept
{
    return reinterpret_cast<const void *>(&postAttentionGroupedDraftRowsFlowKernel);
}
} // namespace llaminar2::deepseek4::cuda
#else
namespace llaminar2::deepseek4::cuda
{
extern "C" const void *llaminarPostAttentionRowsFlowEntry() noexcept
{
    return reinterpret_cast<const void *>(&postAttentionRowsFlowKernel);
}
extern "C" const void *llaminarPostAttentionWideRowsFlowEntry() noexcept
{
    return reinterpret_cast<const void *>(&postAttentionWideRowsFlowKernel);
}
extern "C" const void *llaminarPostAttentionDraftRowsFlowEntry() noexcept
{
    return reinterpret_cast<const void *>(&postAttentionDraftRowsFlowKernel);
}
extern "C" const void *llaminarPostAttentionHostedRowsFlowEntry() noexcept
{
    return reinterpret_cast<const void *>(&postAttentionHostedRowsFlowKernel);
}
} // namespace llaminar2::deepseek4::cuda
#endif
#else
#include <algorithm>
#include <vector>
namespace llaminar2::deepseek4::cuda
{
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
extern "C" const void *llaminarPostAttentionRowsFlowEntry() noexcept;
extern "C" const void *llaminarPostAttentionWideRowsFlowEntry() noexcept;
extern "C" const void *llaminarPostAttentionGroupedRowsFlowEntry() noexcept;
extern "C" const void *llaminarPostAttentionGroupedDraftRowsFlowEntry() noexcept;
extern "C" const void *llaminarPostAttentionDraftRowsFlowEntry() noexcept;
extern "C" const void *llaminarPostAttentionHostedRowsFlowEntry() noexcept;
#endif
static_assert(std::is_trivially_copyable_v<PackedDecodePostRowTable>);

struct PackedDecodePostAttentionRowsProgram::Impl
{
    NativeCooperativeKernelAdmission admitted;
    PackedDecodePostRowTable table;                ///< First argument of <=8-row entry: one image per row.
    decode_flow::PostAttentionBank *banks;         ///< Second argument: one bank per row.
    unsigned rows;                                 ///< Third argument.
    std::vector<PackedDecodePostAttentionProgram> sealed; ///< Keep the prepared weights of every row alive.
    void *wideTableDevice = nullptr;               ///< First argument of wide/grouped entry (global memory).
    void *groupedScratchDevice = nullptr;          ///< Shared WideGroupScratch for grouped entry.
    unsigned grid = decode_flow::PostAttentionRowsSchedule::kGrid; ///< Resident grid width (up to 528 on H100).
    const std::uint32_t *liveRows = nullptr;       ///< Optional device live-row count word (grouped entry only).
};

PackedDecodePostAttentionRowsProgram PackedDecodePostAttentionRowsProgram::prepare(DeviceId device,
    std::span<const PackedDecodePostAttentionBinding> rows, std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve,
    void *wideTableDevice, std::size_t wideTableBytes, void *stream, void *groupedScratchDevice, std::size_t groupedScratchBytes,
    const std::uint32_t *liveRows)
{
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    using S = decode_flow::PostAttentionRowsSchedule;
    using Boundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    const auto count = static_cast<unsigned>(rows.size());
    const unsigned maxRows = decode_flow::kMaxWideBodyRows;
    if (!count || count > maxRows) throw std::invalid_argument("DeepSeek-V4 post-attention rows: no rows or too many rows");
    std::vector<PackedDecodePostAttentionProgram> sealed;
    sealed.reserve(count);
    for (unsigned r = 0; r < count; ++r)
    {
        if (!rows[r].flow || rows[r].flow != rows[0].flow + r)
            throw std::invalid_argument("DeepSeek-V4 post-attention rows: every row needs the next bank of one array");
        if (rows[r].staticExperts.has_value() != rows[0].staticExperts.has_value() ||
            (rows[r].staticExperts && rows[r].staticExperts->table != rows[0].staticExperts->table) ||
            rows[r].runtime != rows[0].runtime || rows[r].router.gate.data() != rows[0].router.gate.data() || rows[r].ffnRead.gain != rows[0].ffnRead.gain)
            throw std::invalid_argument("DeepSeek-V4 post-attention rows: the rows belong to different layers");
        sealed.push_back(PackedDecodePostAttentionProgram::prepare(device, rows[r], workspaceGeneration));
    }
    const bool wide = count > S::kMaxRows;
    const bool isHosted = sealed[0].impl_->args.ticket.outbound.valid();
    const bool grouped = !isHosted && (count >= kGroupedMinRows || liveRows != nullptr) && wideTableDevice &&
        wideTableBytes >= static_cast<std::size_t>(count) * sizeof(PackedDecodePostArguments) && stream &&
        groupedScratchDevice && groupedScratchBytes >= PackedDecodePostAttentionRowsProgram::groupedScratchBytes(count);
    if (liveRows && !grouped)
        throw std::invalid_argument("DeepSeek-V4 device-counted post-attention rows require the grouped megakernel scratch and device table");
    if (wide && !grouped && (rows[0].staticExperts || isHosted || !wideTableDevice ||
        wideTableBytes < static_cast<std::size_t>(count) * sizeof(PackedDecodePostArguments) || !stream))
        throw std::invalid_argument("DeepSeek-V4 wide post-attention rows: needs non-hosted placed experts, device table and stream");
    const void *const entry = grouped
        ? (rows[0].staticExperts ? llaminarPostAttentionGroupedDraftRowsFlowEntry() : llaminarPostAttentionGroupedRowsFlowEntry())
        : wide ? llaminarPostAttentionWideRowsFlowEntry()
        : rows[0].staticExperts ? llaminarPostAttentionDraftRowsFlowEntry()
        : isHosted ? llaminarPostAttentionHostedRowsFlowEntry()
                   : llaminarPostAttentionRowsFlowEntry();
    const unsigned sharedBytes = grouped ? decode_flow::kGroupedPostSharedBytes : 0u;
    const auto admitted = Boundary::prepare(device, entry, kThreads, sharedBytes, workspaceGeneration, NativeResidentLaunchPolicy::Cooperative, reserve);
    if (!S::admits(admitted.maximumGrid(), wide ? S::kMaxRows : count))
        throw std::invalid_argument("DeepSeek-V4 post-attention rows: the device does not keep the whole grid resident");
    const unsigned grid = grouped ? std::min(admitted.maximumGrid(), 528u) : S::kGrid;
    PackedDecodePostRowTable table{};
    if (!wide && !grouped)
    {
        for (unsigned r = 0; r < count; ++r) table.row[r] = sealed[r].impl_->args;
    }
    else
    {
        std::vector<PackedDecodePostArguments> hostTable(count);
        for (unsigned r = 0; r < count; ++r) hostTable[r] = sealed[r].impl_->args;
        const auto bytes = static_cast<std::size_t>(count) * sizeof(PackedDecodePostArguments);
        if (cudaMemcpyAsync(wideTableDevice, hostTable.data(), bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)) != cudaSuccess)
            throw std::runtime_error("DeepSeek-V4 wide post-attention rows: failed to upload argument table");
    }
    return PackedDecodePostAttentionRowsProgram(std::make_shared<Impl>(Impl{admitted, table, rows[0].flow, count, std::move(sealed),
        (wide || grouped) ? wideTableDevice : nullptr, grouped ? groupedScratchDevice : nullptr, grid, liveRows}));
#else
    (void)device, (void)rows, (void)workspaceGeneration, (void)reserve, (void)wideTableDevice, (void)wideTableBytes, (void)stream,
        (void)groupedScratchDevice, (void)groupedScratchBytes, (void)liveRows;
    throw std::invalid_argument("DeepSeek-V4 post-attention rows: the Hopper entry was not built");
#endif
}

void PackedDecodePostAttentionRowsProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    auto *banks = impl_->banks;
    auto rows = impl_->rows;
    if (impl_->groupedScratchDevice)
    {
        const auto *tablePtr = static_cast<const PackedDecodePostArguments *>(impl_->wideTableDevice);
        auto *planPtr = impl_->groupedScratchDevice;
        auto *liveRows = impl_->liveRows;
        for (unsigned r = 0; r < rows; ++r)
            if (!admitsPostAttentionArguments(impl_->sealed[r].impl_->args, decode_flow::PostAttentionRowsSchedule::kGrid))
                throw std::logic_error("DeepSeek-V4 grouped post-attention rows would be launched with arguments that the dataflow does not compute");
        void *params[] = {&tablePtr, &banks, &planPtr, &rows, &liveRows};
        NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(impl_->admitted, params, impl_->grid, stream, workspaceGeneration);
        return;
    }
    if (impl_->wideTableDevice)
    {
        const auto *tablePtr = static_cast<const PackedDecodePostArguments *>(impl_->wideTableDevice);
        for (unsigned r = 0; r < rows; ++r)
            if (!admitsPostAttentionArguments(impl_->sealed[r].impl_->args, decode_flow::PostAttentionRowsSchedule::kGrid))
                throw std::logic_error("DeepSeek-V4 wide post-attention rows would be launched with arguments that the dataflow does not compute");
        void *params[] = {&tablePtr, &banks, &rows};
        NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(impl_->admitted, params, decode_flow::PostAttentionRowsSchedule::kGrid, stream, workspaceGeneration);
        return;
    }
    auto table = impl_->table;
    for (unsigned r = 0; r < rows; ++r)
        if (!admitsPostAttentionArguments(table.row[r], decode_flow::PostAttentionRowsSchedule::kGrid))
            throw std::logic_error("DeepSeek-V4 post-attention rows would be launched with arguments that the dataflow does not compute");
    void *params[] = {&table, &banks, &rows};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(impl_->admitted, params, decode_flow::PostAttentionRowsSchedule::kGrid, stream, workspaceGeneration);
}

unsigned PackedDecodePostAttentionRowsProgram::rows() const noexcept { return impl_->rows; }
} // namespace llaminar2::deepseek4::cuda
#endif
