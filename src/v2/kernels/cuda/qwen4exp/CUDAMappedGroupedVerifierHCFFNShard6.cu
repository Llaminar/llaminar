/**
 * @file CUDAMappedGroupedVerifierHCFFNShard6.cu
 * @brief Specialized sm_86 Mapped Grouped Verifier HC+FFN shard 6 (ShardHomB1, ShardHomB2).
 */
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.cuh"
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFNM1.cuh"

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
{
    const void *lookupMappedVerifierHCFFNShard6Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardHomB1:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardHomB1>);
        case PrefillHCFFNCodebookShard::ShardHomB2:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardHomB2>);
        default:
            return nullptr;
        }
    }

    const void *lookupMappedVerifierHCFFNM1Shard6Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardHomB1:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardHomB1>);
        case PrefillHCFFNCodebookShard::ShardHomB2:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardHomB2>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
