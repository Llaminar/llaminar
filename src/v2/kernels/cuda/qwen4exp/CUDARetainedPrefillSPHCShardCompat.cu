/**
 * @file CUDARetainedPrefillSPHCShardCompat.cu
 * @brief Universal all-23-codebook CUDA SP-HC megakernel shard (0-ULP, 0B spills).
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillSPHC.cuh"

namespace llaminar2::cuda::retained_prefill_sp_hc::detail
{
    const void *getCUDASPHCCompatKernelFn() noexcept
    {
        return reinterpret_cast<const void *>(cudaRetainedPrefillSPHCKernel<true>);
    }
} // namespace llaminar2::cuda::retained_prefill_sp_hc::detail
