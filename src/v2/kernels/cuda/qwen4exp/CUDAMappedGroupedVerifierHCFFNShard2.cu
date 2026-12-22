/**
 * @file CUDAMappedGroupedVerifierHCFFNShard2.cu
 * @brief Specialized sm_86 Mapped Grouped Verifier HC+FFN shard 2 (ShardIQa, ShardIQb).
 */
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.cuh"
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFNM1.cuh"

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
{
    const void *lookupMappedVerifierHCFFNShard2Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardIQa:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQa>);
        case PrefillHCFFNCodebookShard::ShardIQb:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQb>);
        default:
            return nullptr;
        }
    }

    const void *lookupMappedVerifierHCFFNM1Shard2Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardIQa:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardIQa>);
        case PrefillHCFFNCodebookShard::ShardIQb:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardIQb>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
