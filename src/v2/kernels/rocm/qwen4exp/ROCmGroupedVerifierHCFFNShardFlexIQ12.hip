/**
 * @file ROCmGroupedVerifierHCFFNShardFlexIQ12.hip
 * @brief M=1..16 Flex HCFFN verifier shard for low-bit routed pairs:
 *        (IQ1_S,IQ2_XXS), (IQ1_M,IQ2_XXS), (IQ2_XXS,IQ2_XS), (IQ2_XXS,IQ2_S), (IQ2_XS,IQ2_S).
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN1024FlexCommon.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierKernelShardFlexIQ12(int r_gu, int r_dn) noexcept
    {
        if (r_gu == 16 && r_dn == 15) return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<16, 15>);
        if (r_gu == 17 && r_dn == 15) return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<17, 15>);
        if (r_gu == 15 && r_dn == 14) return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<15, 14>);
        if (r_gu == 15 && r_dn == 13) return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<15, 13>);
        if (r_gu == 14 && r_dn == 13) return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<14, 13>);
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
