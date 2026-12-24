/**
 * @file ROCmGroupedVerifierHCFFNShardFlexIQ23.hip
 * @brief M=1..16 Flex HCFFN verifier shard for mid-bit IQ routed pairs:
 *        (IQ2_S,IQ3_XXS), (IQ2_S,IQ3_S), (IQ3_XXS,IQ3_S), (IQ3_XXS,IQ4_XS), (IQ3_S,IQ4_XS), (IQ3_S,Q4_K).
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN1024FlexCommon.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierKernelShardFlexIQ23(int r_gu, int r_dn) noexcept
    {
        if (r_gu == 13 && r_dn == 12) return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<13, 12>);
        if (r_gu == 13 && r_dn == 11) return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<13, 11>);
        if (r_gu == 12 && r_dn == 11) return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<12, 11>);
        if (r_gu == 12 && r_dn == 24) return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<12, 24>);
        if (r_gu == 11 && r_dn == 24) return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<11, 24>);
        if (r_gu == 11 && r_dn == 5)  return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<11, 5>);
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
