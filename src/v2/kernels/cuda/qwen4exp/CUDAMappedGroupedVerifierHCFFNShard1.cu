/**
 * @file CUDAMappedGroupedVerifierHCFFNShard1.cu
 * @brief Specialized sm_86 Mapped Grouped Verifier HC+FFN shard 1 (ShardQ45a, ShardQ45b, ShardQ6).
 */
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.cuh"
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFNM1.cuh"

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
{
    const void *lookupMappedVerifierHCFFNShard1Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardQ45a:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardQ45a>);
        case PrefillHCFFNCodebookShard::ShardQ45b:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardQ45b>);
        case PrefillHCFFNCodebookShard::ShardQ6:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardQ6>);
        default:
            return nullptr;
        }
    }

    const void *lookupMappedVerifierHCFFNM1Shard1Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardQ45a:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardQ45a>);
        case PrefillHCFFNCodebookShard::ShardQ45b:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardQ45b>);
        case PrefillHCFFNCodebookShard::ShardQ6:
            return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardQ6>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
