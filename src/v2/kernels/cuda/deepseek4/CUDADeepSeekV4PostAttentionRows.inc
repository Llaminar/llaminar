/**
 * @file CUDADeepSeekV4PostAttentionRows.inc
 * @brief Entry and cold preparation of the post-attention dataflow for several rows.
 *
 * Included after CUDADeepSeekV4PackedDecodePostAttention.inc by both translation units: the Hopper unit defines the kernel, the other
 * one prepares and records it.
 */
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"

#if defined(LLAMINAR_DSV4_SHARED_FP8_DECODE_TU)
#include "CUDADeepSeekV4PostAttentionRowsFlow.cuh"
namespace llaminar2::deepseek4::cuda
{
extern "C" const void *llaminarPostAttentionRowsFlowEntry() noexcept
{
    return reinterpret_cast<const void *>(&postAttentionRowsFlowKernel);
}
} // namespace llaminar2::deepseek4::cuda
#else
#include <cstring>
#include <vector>
namespace llaminar2::deepseek4::cuda
{
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
extern "C" const void *llaminarPostAttentionRowsFlowEntry() noexcept;
#endif
namespace
{
    /** @brief A piece of an argument image, small enough for the parameters of a launch. */
    struct PostRowArgumentWords
    {
        std::uint64_t word[64];
    };
    /** @brief Store one piece of a row's argument image. Runs once per piece when the program is prepared, never in a captured graph. */
    __global__ void storePostRowArguments(PostRowArgumentWords words, std::uint64_t *to, unsigned count)
    {
        for (unsigned i = threadIdx.x; i < count; i += blockDim.x) to[i] = words.word[i];
    }
    static_assert(sizeof(PackedDecodePostArguments) % sizeof(std::uint64_t) == 0 && std::is_trivially_copyable_v<PackedDecodePostArguments>);
} // namespace

struct PackedDecodePostAttentionRowsProgram::Impl
{
    NativeCooperativeKernelAdmission admitted;
    const PackedDecodePostArguments *table;        ///< First argument of the entry: one image per row, in device memory.
    decode_flow::PostAttentionBank *banks;         ///< Second argument: one bank per row.
    unsigned rows;                                 ///< Third argument.
    std::vector<PackedDecodePostAttentionProgram> sealed; ///< Keep the prepared weights of every row alive.
};

std::size_t PackedDecodePostAttentionRowsProgram::tableBytes(unsigned rows) noexcept { return std::size_t(rows) * sizeof(PackedDecodePostArguments); }

PackedDecodePostAttentionRowsProgram PackedDecodePostAttentionRowsProgram::prepare(DeviceId device,
    std::span<const PackedDecodePostAttentionBinding> rows, std::span<std::byte> table, void *stream, std::uint64_t workspaceGeneration,
    NativeCoResidencyReservation reserve)
{
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    using S = decode_flow::PostAttentionRowsSchedule;
    using Boundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    const auto count = static_cast<unsigned>(rows.size());
    if (!count || rows.size() > S::kMaxRows || !stream || table.size() < tableBytes(count) || reinterpret_cast<std::uintptr_t>(table.data()) % 16u)
        throw std::invalid_argument("DeepSeek-V4 post-attention rows: no rows, too many rows, no stream or no room for the argument images");
    std::vector<PackedDecodePostAttentionProgram> sealed;
    sealed.reserve(count);
    for (unsigned r = 0; r < count; ++r)
    {
        if (!rows[r].flow || rows[r].flow != rows[0].flow + r)
            throw std::invalid_argument("DeepSeek-V4 post-attention rows: every row needs the next bank of one array");
        if (rows[r].runtime != rows[0].runtime || rows[r].router.gate.data() != rows[0].router.gate.data() || rows[r].ffnRead.gain != rows[0].ffnRead.gain)
            throw std::invalid_argument("DeepSeek-V4 post-attention rows: the rows belong to different layers");
        sealed.push_back(PackedDecodePostAttentionProgram::prepare(device, rows[r], workspaceGeneration));
    }
    const auto admitted = Boundary::prepare(device, llaminarPostAttentionRowsFlowEntry(), kThreads, 0u, workspaceGeneration, NativeResidentLaunchPolicy::Cooperative, reserve);
    if (!S::admits(admitted.maximumGrid(), count))
        throw std::invalid_argument("DeepSeek-V4 post-attention rows: the device does not keep the whole grid resident");
    auto *const images = reinterpret_cast<PackedDecodePostArguments *>(table.data());
    for (unsigned r = 0; r < count; ++r)
    {
        const auto &args = sealed[r].impl_->args;
        for (std::size_t offset = 0; offset < sizeof(args); offset += sizeof(PostRowArgumentWords))
        {
            PostRowArgumentWords words{};
            const auto bytes = std::min(sizeof(PostRowArgumentWords), sizeof(args) - offset);
            std::memcpy(&words, reinterpret_cast<const char *>(&args) + offset, bytes);
            storePostRowArguments<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(words,
                reinterpret_cast<std::uint64_t *>(images + r) + offset / sizeof(std::uint64_t), static_cast<unsigned>(bytes / sizeof(std::uint64_t)));
            if (cudaGetLastError() != cudaSuccess)
                throw std::runtime_error("DeepSeek-V4 post-attention rows: an argument image could not be stored");
        }
    }
    return PackedDecodePostAttentionRowsProgram(std::make_shared<Impl>(Impl{admitted, images, rows[0].flow, count, std::move(sealed)}));
#else
    (void)device, (void)rows, (void)table, (void)stream, (void)workspaceGeneration, (void)reserve;
    throw std::invalid_argument("DeepSeek-V4 post-attention rows: the Hopper entry was not built");
#endif
}

void PackedDecodePostAttentionRowsProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    auto *table = impl_->table;
    auto *banks = impl_->banks;
    auto rows = impl_->rows;
    void *params[] = {&table, &banks, &rows};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(impl_->admitted, params, decode_flow::PostAttentionRowsSchedule::kGrid, stream, workspaceGeneration);
}

unsigned PackedDecodePostAttentionRowsProgram::rows() const noexcept { return impl_->rows; }
} // namespace llaminar2::deepseek4::cuda
#endif
