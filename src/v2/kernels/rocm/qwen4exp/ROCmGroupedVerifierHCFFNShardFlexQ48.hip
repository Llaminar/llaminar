/**
 * @file ROCmGroupedVerifierHCFFNShardFlexQ48.hip
 * @brief M=1..16 Flex HCFFN verifier shard for Q4..Q8 routed pairs:
 *        (IQ4_XS,Q4_K), (IQ4_XS,Q5_K), (Q4_K,Q4_K/Q5_K/Q6_K), (Q5_K,Q5_K/Q6_K), (Q6_K,Q6_K), (Q8_0,Q8_0).
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN1024FlexCommon.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierKernelShardFlexQ48(int r_gu, int r_dn) noexcept
    {
        if (r_gu == 24 && r_dn == 5)  return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<24, 5>);
        if (r_gu == 24 && r_dn == 7)  return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<24, 7>);
        if (r_gu == 5  && r_dn == 5)  return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<5, 5>);
        if (r_gu == 5  && r_dn == 7)  return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<5, 7>);
        if (r_gu == 5  && r_dn == 8)  return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<5, 8>);
        if (r_gu == 7  && r_dn == 7)  return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<7, 7>);
        if (r_gu == 7  && r_dn == 8)  return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<7, 8>);
        if (r_gu == 8  && r_dn == 8)  return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<8, 8>);
        if (r_gu == 19 && r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFN1024FlexKernel<19, 19>);
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
