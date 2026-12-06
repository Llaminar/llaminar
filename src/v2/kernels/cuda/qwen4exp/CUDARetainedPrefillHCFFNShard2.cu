/**
 * @file CUDARetainedPrefillHCFFNShard2.cu
 * @brief Specialized sm_86 Tensor-Core Prefill HC+FFN shard 2 (ShardIQa, ShardIQb, ShardIQc, ShardIQd).
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.cuh"

namespace llaminar2::cuda::retained_prefill_hc_ffn::detail
{
    const void *lookupPrefillHCFFNShard2Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardIQa:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQa>);
        case PrefillHCFFNCodebookShard::ShardIQb:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQb>);
        case PrefillHCFFNCodebookShard::ShardIQc:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQc>);
        case PrefillHCFFNCodebookShard::ShardIQd:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQd>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::retained_prefill_hc_ffn::detail
