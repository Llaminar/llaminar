/**
 * @file CUDAMappedGroupedVerifierHCFFNShard4.cu
 * @brief Specialized sm_86 Mapped Grouped Verifier HC+FFN shard 4 (ShardIQ2, ShardIQ1).
 */
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.cuh"

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
{
    const void *lookupMappedVerifierHCFFNShard4Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardIQ2:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ2>);
        case PrefillHCFFNCodebookShard::ShardIQ1:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ1>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
