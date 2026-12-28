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
namespace llaminar2::deepseek4::cuda
{
extern "C" const void *llaminarPostAttentionRowsFlowEntry() noexcept
{
    return reinterpret_cast<const void *>(&postAttentionRowsFlowKernel);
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
#else
#include <vector>
namespace llaminar2::deepseek4::cuda
{
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
extern "C" const void *llaminarPostAttentionRowsFlowEntry() noexcept;
extern "C" const void *llaminarPostAttentionDraftRowsFlowEntry() noexcept;
extern "C" const void *llaminarPostAttentionHostedRowsFlowEntry() noexcept;
#endif
static_assert(std::is_trivially_copyable_v<PackedDecodePostRowTable>);

struct PackedDecodePostAttentionRowsProgram::Impl
{
    NativeCooperativeKernelAdmission admitted;
    PackedDecodePostRowTable table;                ///< First argument of the entry: one image per row.
    decode_flow::PostAttentionBank *banks;         ///< Second argument: one bank per row.
    unsigned rows;                                 ///< Third argument.
    std::vector<PackedDecodePostAttentionProgram> sealed; ///< Keep the prepared weights of every row alive.
};

PackedDecodePostAttentionRowsProgram PackedDecodePostAttentionRowsProgram::prepare(DeviceId device,
    std::span<const PackedDecodePostAttentionBinding> rows, std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    using S = decode_flow::PostAttentionRowsSchedule;
    using Boundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    const auto count = static_cast<unsigned>(rows.size());
    if (!count || rows.size() > S::kMaxRows) throw std::invalid_argument("DeepSeek-V4 post-attention rows: no rows or too many rows");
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
    const bool isHosted = sealed[0].impl_->args.ticket.outbound.valid();
    const void *const entry = rows[0].staticExperts ? llaminarPostAttentionDraftRowsFlowEntry()
        : isHosted ? llaminarPostAttentionHostedRowsFlowEntry()
                   : llaminarPostAttentionRowsFlowEntry();
    const auto admitted = Boundary::prepare(device, entry, kThreads, 0u, workspaceGeneration, NativeResidentLaunchPolicy::Cooperative, reserve);
    if (!S::admits(admitted.maximumGrid(), count))
        throw std::invalid_argument("DeepSeek-V4 post-attention rows: the device does not keep the whole grid resident");
    PackedDecodePostRowTable table{};
    for (unsigned r = 0; r < count; ++r) table.row[r] = sealed[r].impl_->args;
    return PackedDecodePostAttentionRowsProgram(std::make_shared<Impl>(Impl{admitted, table, rows[0].flow, count, std::move(sealed)}));
#else
    (void)device, (void)rows, (void)workspaceGeneration, (void)reserve;
    throw std::invalid_argument("DeepSeek-V4 post-attention rows: the Hopper entry was not built");
#endif
}

void PackedDecodePostAttentionRowsProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    auto table = impl_->table;
    auto *banks = impl_->banks;
    auto rows = impl_->rows;
    for (unsigned r = 0; r < rows; ++r)
        if (!admitsPostAttentionArguments(table.row[r], decode_flow::PostAttentionRowsSchedule::kGrid))
            throw std::logic_error("DeepSeek-V4 post-attention rows would be launched with arguments that the dataflow does not compute");
    void *params[] = {&table, &banks, &rows};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(impl_->admitted, params, decode_flow::PostAttentionRowsSchedule::kGrid, stream, workspaceGeneration);
}

unsigned PackedDecodePostAttentionRowsProgram::rows() const noexcept { return impl_->rows; }
} // namespace llaminar2::deepseek4::cuda
#endif
