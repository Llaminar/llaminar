/**
 * @file CUDAGroupedVerifierHCFFNShard2.cu
 * @brief Specialized sm_86 Grouped Verifier HC+FFN shard 2 (ShardIQa, ShardIQb, ShardIQc, ShardIQd).
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNM1.cuh"

namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail
{
    const void *lookupVerifierHCFFNShard2Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardIQa:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQa>);
        case PrefillHCFFNCodebookShard::ShardIQb:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQb>);
        case PrefillHCFFNCodebookShard::ShardIQc:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQc>);
        case PrefillHCFFNCodebookShard::ShardIQd:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQd>);
        default:
            return nullptr;
        }
    }

    const void *lookupVerifierHCFFNM1Shard2Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardIQa:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardIQa>);
        case PrefillHCFFNCodebookShard::ShardIQb:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardIQb>);
        case PrefillHCFFNCodebookShard::ShardIQc:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardIQc>);
        case PrefillHCFFNCodebookShard::ShardIQd:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardIQd>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail
