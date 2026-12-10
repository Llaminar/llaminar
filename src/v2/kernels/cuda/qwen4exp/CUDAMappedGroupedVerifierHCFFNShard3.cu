/**
 * @file CUDAMappedGroupedVerifierHCFFNShard3.cu
 * @brief Specialized sm_86 Mapped Grouped Verifier HC+FFN shard 3 (ShardIQc, ShardIQd).
 */
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.cuh"
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFNM1.cuh"

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
{
    const void *lookupMappedVerifierHCFFNShard3Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardIQc:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQc>);
        case PrefillHCFFNCodebookShard::ShardIQd:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQd>);
        default:
            return nullptr;
        }
    }

    const void *lookupMappedVerifierHCFFNM1Shard3Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardIQc:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardIQc>);
        case PrefillHCFFNCodebookShard::ShardIQd:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardIQd>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
