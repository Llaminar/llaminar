/**
 * @file CUDADeepSeekV4DecodeOutput.inc
 * @brief Standalone DecodeOutputProgram kernels and host entry points.
 */
#include "CUDADeepSeekV4DecodeOutputCommon.cuh"

namespace llaminar2::deepseek4::cuda
{
#if !defined(LLAMINAR_DSV4_SHARED_FP8_DECODE_TU)
// Only this unit owns the standalone program. An includer that reuses the phases must not compile these kernels again.
namespace
{
    /** @brief Native projection producer with its HC epilogue for an unpartitioned operand. */
    template <Program Kind>
    __global__ __launch_bounds__(kThreads, Kind == Program::Native ? 2 : 4)
    void decodeAttentionOutputKernel(const __grid_constant__ DecodeOutputArgs args)
    {
        __shared__ DecodeOutputScratch scratch;
        publishDecodeAttentionOutput<Kind>(args, scratch, cooperative_groups::this_grid());
    }

    /** @return The compiled entry for the original arithmetic. */
    const void *decodeOutputEntry(Program kind)
    {
        switch (kind)
        {
            case Program::Q8: return reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::Q8>);
            case Program::Native: return reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::Native>);
            case Program::F32: return reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::F32>);
            case Program::F16: return reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::F16>);
            case Program::BF16: return reinterpret_cast<const void *>(&decodeAttentionOutputKernel<Program::BF16>);
        }
        throw std::invalid_argument("DeepSeek-V4 decode output requires a known native encoding");
    }
}

DecodeOutputProgram DecodeOutputProgram::prepare(DeviceId device, DecodeOutputBinding binding,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    const auto output = prepareDecodeOutput(device, binding);
    const auto native = Boundary::prepare(device, decodeOutputEntry(output.arithmetic), kThreads, 0u, workspaceGeneration,
        NativeResidentLaunchPolicy::Cooperative, reserve);
    return {binding, native, std::min(output.usefulTiles, native.maximumGrid()),
        output.arguments.partitions, output.arguments.blocksPerPartition};
}

void DecodeOutputProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    auto args = decodeOutputArguments(projectionRole(binding_), partitions_, blocks_per_partition_, binding_.trunk);
    void *params[] = {&args};
    Boundary::launch(native_, params, blocks_, stream, workspaceGeneration);
}
std::uint64_t DecodeOutputProgram::captureIdentity() const noexcept
{
    auto h = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(native_.function()));
    for (const auto word : {native_.generation(), static_cast<std::uint64_t>(blocks_),
                            static_cast<std::uint64_t>(partitions_), static_cast<std::uint64_t>(blocks_per_partition_)})
        h = (h ^ word) * 1099511628211ull;
    return h;
}
#endif // !LLAMINAR_DSV4_SHARED_FP8_DECODE_TU
} // namespace llaminar2::deepseek4::cuda
