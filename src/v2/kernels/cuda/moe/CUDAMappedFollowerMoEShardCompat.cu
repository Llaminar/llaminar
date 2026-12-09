/**
 * @file CUDAMappedFollowerMoEShardCompat.cu
 * @brief Complete 19-codebook dynamic compatibility shard for `CUDAMappedFollowerMoE`.
 *
 * Uses `__launch_bounds__(256, 1)` so all 19 physical NativeQuantised codebooks
 * (0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 24, 25, 26)
 * execute in arbitrary mixed Gate/Up/Down combinations with strict 0B spills.
 */
#include "kernels/cuda/moe/CUDAMappedFollowerMoEBody.cuh"

namespace llaminar2::cuda::mapped_follower_moe
{
    const void *cudaMappedFollowerMoECompatFunction() noexcept
    {
        return reinterpret_cast<const void *>(
            &detail::cudaMappedFollowerMoEKernel<kDynamicCodebook, kDynamicCodebook, kDynamicCodebook, 1>);
    }

} // namespace llaminar2::cuda::mapped_follower_moe
