/**
 * @file CUDARetainedPrefillHCFFNShard5.cu
 * @brief Specialized sm_86 Tensor-Core Prefill HC+FFN shard 5 (ShardQ3X for UD-Q3_K_XL/UD-IQ4_XS, ShardIQ3S for UD-IQ3_S).
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.cuh"

namespace llaminar2::cuda::retained_prefill_hc_ffn::detail
{
    const void *lookupPrefillHCFFNShard5Entry(PrefillHCFFNCodebookShard shard, int iq3s_sub_mode) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardQ3X:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardQ3X>);
        case PrefillHCFFNCodebookShard::ShardIQ3S:
            return iq3s_sub_mode == 1
                ? reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ3S, 1>)
                : reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ3S, 0>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::retained_prefill_hc_ffn::detail
