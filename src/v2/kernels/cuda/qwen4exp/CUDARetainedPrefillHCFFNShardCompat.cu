/**
 * @file CUDARetainedPrefillHCFFNShardCompat.cu
 * @brief Guarded all-19-codebook compatibility shard for CUDA Prefill HC+FFN.
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.cuh"

namespace llaminar2::cuda::retained_prefill_hc_ffn::detail
{
    const void *lookupPrefillHCFFNShardCompatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::GeneralCompat>);
    }
} // namespace llaminar2::cuda::retained_prefill_hc_ffn::detail
