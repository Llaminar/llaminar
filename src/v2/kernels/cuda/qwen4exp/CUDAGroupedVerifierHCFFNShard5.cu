/**
 * @file CUDAGroupedVerifierHCFFNShard5.cu
 * @brief Specialized sm_86 Grouped Verifier HC+FFN shard 5 (ShardQ3X for UD-Q3_K_XL/UD-IQ4_XS, ShardIQ3S for UD-IQ3_S).
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNM1.cuh"

namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail
{
    const void *lookupVerifierHCFFNShard5Entry(PrefillHCFFNCodebookShard shard, int iq3s_sub_mode) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardQ3X:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardQ3X>);
        case PrefillHCFFNCodebookShard::ShardIQ3S:
            return iq3s_sub_mode == 1
                ? reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ3S, 1>)
                : reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ3S, 0>);
        default:
            return nullptr;
        }
    }

    const void *lookupVerifierHCFFNM1Shard5Entry(PrefillHCFFNCodebookShard shard, int iq3s_sub_mode) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardQ3X:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardQ3X>);
        case PrefillHCFFNCodebookShard::ShardIQ3S:
            return iq3s_sub_mode == 1
                ? reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardIQ3S, 1>)
                : reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardIQ3S, 0>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail
