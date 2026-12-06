/**
 * @file CUDARetainedPrefillHCFFNShard1.cu
 * @brief Specialized sm_86 Tensor-Core Prefill HC+FFN shard 1 (ShardQ45a, ShardQ45b, ShardQ6).
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.cuh"

namespace llaminar2::cuda::retained_prefill_hc_ffn::detail
{
    const void *lookupPrefillHCFFNShard1Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardQ45a:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardQ45a>);
        case PrefillHCFFNCodebookShard::ShardQ45b:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardQ45b>);
        case PrefillHCFFNCodebookShard::ShardQ6:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardQ6>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::retained_prefill_hc_ffn::detail
