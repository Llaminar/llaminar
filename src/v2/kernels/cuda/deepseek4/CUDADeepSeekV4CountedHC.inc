/**
 * @file CUDADeepSeekV4CountedHC.inc
 * @brief Bind original HC kernel entrypoints to the counted recording contract.
 *
 * Included after the CUDA DeepSeek-V4 primitives to borrow their exact
 * arithmetic and resource shape. No independent execution mode is created.
 */
#include "CUDADeepSeekV4CountedHC.h"
#include "CUDADeepSeekV4CountedHC.cuh"

namespace llaminar2::deepseek4::cuda
{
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

    void recordCountedHCExpand(const HCExpandArgs &args, void *stream)
    {
        cuda_detail::require(args.input && args.output && args.input != args.output &&
            args.hc > 0 && args.hc <= 4, "counted HC expand operands");
        recordCountedHC(static_cast<cudaStream_t>(stream), reinterpret_cast<const void *>(&cuda_detail::hcExpandKernel<true>),
            args, cuda_detail::kThreads, CountedHCWork::HiddenColumns);
    }
}
