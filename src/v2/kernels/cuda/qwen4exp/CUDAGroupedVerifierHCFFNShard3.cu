/**
 * @file CUDAGroupedVerifierHCFFNShard3.cu
 * @brief Specialized sm_86 Grouped Verifier HC+FFN shard 3 (ShardIQ2, ShardHomA1, ShardHomA2).
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNM1.cuh"

namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail
{
    const void *lookupVerifierHCFFNShard3Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardIQ2:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ2>);
        case PrefillHCFFNCodebookShard::ShardHomA1:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardHomA1>);
        case PrefillHCFFNCodebookShard::ShardHomA2:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardHomA2>);
        default:
            return nullptr;
        }
    }

    const void *lookupVerifierHCFFNM1Shard3Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardIQ2:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardIQ2>);
        case PrefillHCFFNCodebookShard::ShardHomA1:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardHomA1>);
        case PrefillHCFFNCodebookShard::ShardHomA2:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardHomA2>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail
