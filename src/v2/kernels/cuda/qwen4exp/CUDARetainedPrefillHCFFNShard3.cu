/**
 * @file CUDARetainedPrefillHCFFNShard3.cu
 * @brief Specialized sm_86 Tensor-Core Prefill HC+FFN shard 3 (ShardIQ2, ShardHomA1, ShardHomA2).
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.cuh"

namespace llaminar2::cuda::retained_prefill_hc_ffn::detail
{
    const void *lookupPrefillHCFFNShard3Entry(PrefillHCFFNCodebookShard shard, int iq2_sub_mode) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardIQ2:
            if (iq2_sub_mode == 0)
                return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ2, 0>);
            if (iq2_sub_mode == 1)
                return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ2, 1>);
            if (iq2_sub_mode == 2)
                return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ2, 2>);
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ2, 3>);
        case PrefillHCFFNCodebookShard::ShardHomA1:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardHomA1>);
        case PrefillHCFFNCodebookShard::ShardHomA2:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardHomA2>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::retained_prefill_hc_ffn::detail
