/**
 * @file CUDADeepSeekV4CountedHC.inc
 * @brief Bind original HC kernel entrypoints to the counted recording contract.
 *
 * Included after the CUDA DeepSeek-V4 primitives to borrow their exact
 * arithmetic and resource shape. No independent execution mode is created.
 */
#include "CUDADeepSeekV4CountedHC.h"
#include "CUDADeepSeekV4CountedHC.cuh"
#include "CUDADeepSeekV4DSparkHCTape.cuh"

namespace llaminar2::deepseek4::cuda
{
    namespace
    {
    /** @brief Kernel image borrows all original in-place writer operands, adding only one bank slice. */
    struct DSparkHCWork : HCWriteArgs
    {
        DSparkHCTapeView tape;
    };

    /** @brief Write all original trunk columns and only the retained DSpark rows. */
    template<bool Counted>
    __global__ __launch_bounds__(cuda_detail::kThreads) void publishDSparkHCWrite(DSparkHCWork a)
    {
        const int live = Counted ? *a.extent.liveRows : a.extent.rows;
        if (live <= 0 || live > a.extent.rows) __trap();
        const auto width = static_cast<std::size_t>(a.hidden);
        const auto cells = static_cast<std::size_t>(live) * width;
        if (gridDim.x != (cells + cuda_detail::kThreads - 1) / cuda_detail::kThreads) __trap();
        const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= cells) return; // Final partial CTA only.
        const auto row = i / width;
        const int column = static_cast<int>(i % width);
        publishDSparkHCTapeColumn(a, row, column, a.block[i], static_cast<unsigned>(live), a.tape);
    }
    }

    void recordCountedHCRead(const HCReadArgs &args, void *stream)
    {
        cuda_detail::require(args.trunk && args.mixes && args.scale && args.base && args.output &&
            args.hc > 0 && args.hc <= 4 && (args.head || (args.post && args.comb)), "counted HC read operands");
        recordCountedHC(static_cast<cudaStream_t>(stream), reinterpret_cast<const void *>(&cuda_detail::hcReadKernel<true>),
            args, cuda_detail::kThreads, CountedHCWork::RowCTA);
    }

    void recordCountedHCWrite(const HCWriteArgs &args, void *stream)
    {
        cuda_detail::require(args.block && args.post && args.comb && args.trunk && args.output &&
            args.hc > 0 && args.hc <= 4, "counted HC write operands");
        recordCountedHC(static_cast<cudaStream_t>(stream), reinterpret_cast<const void *>(&cuda_detail::hcWriteKernel<true>),
            args, cuda_detail::kThreads, CountedHCWork::HiddenColumns);
    }

    void recordDSparkHCWrite(const HCWriteArgs &args, DSparkHCTape tape, void *stream)
    {
        const auto native = cuda_detail::explicitStream(stream);
        const DSparkHCWork work{args, sealDSparkHCTape(args, tape)};
        const auto cells = static_cast<std::size_t>(args.extent.rows) * args.hidden;
        const auto blocks = 1u + (cells - 1u) / cuda_detail::kThreads;
        if (args.extent.liveRows)
            return recordCountedHC(native, reinterpret_cast<const void *>(&publishDSparkHCWrite<true>), work,
                cuda_detail::kThreads, CountedHCWork::HiddenColumns);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(native, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusActive)
            throw std::invalid_argument("DeepSeek-V4 exact DSpark HC tape requires the original active CUDA recording");
        publishDSparkHCWrite<false><<<static_cast<unsigned>(blocks), cuda_detail::kThreads, 0, native>>>(work);
        cuda_detail::checkLaunch("DSpark exact HC tape");
    }

    void recordCountedHCExpand(const HCExpandArgs &args, void *stream)
    {
        cuda_detail::require(args.input && args.output && args.input != args.output && args.image.valid() &&
            args.hc > 0 && args.hc <= 4, "counted HC expand operands");
        const auto function = args.image.enabled() ? &cuda_detail::hcExpandKernel<true, true> :
            &cuda_detail::hcExpandKernel<true, false>;
        recordCountedHC(static_cast<cudaStream_t>(stream), reinterpret_cast<const void *>(function),
            args, cuda_detail::kThreads, CountedHCWork::HiddenColumns);
    }
}
