/**
 * @file CUDARetainedPrefillHCFFNShard4.cu
 * @brief Specialized sm_86 Tensor-Core Prefill HC+FFN shard 4 (ShardHomB1, ShardHomB2, ShardIQ1).
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.cuh"

namespace llaminar2::cuda::retained_prefill_hc_ffn::detail
{
    const void *lookupPrefillHCFFNShard4Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardHomB1:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardHomB1>);
        case PrefillHCFFNCodebookShard::ShardHomB2:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardHomB2>);
        case PrefillHCFFNCodebookShard::ShardIQ1:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ1>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::retained_prefill_hc_ffn::detail
