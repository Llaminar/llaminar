/** @file ROCmGroupedVerifierHCFFNShardIQc.hip — IQ2_S routed gate/up + Q2_0/IQ4_NL/Q5_0 down fast shard. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNCompact8.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierKernelShardIQc(int sh_gu, int sh_dn, int r_gu, int r_dn, bool compact8) noexcept
    {
        if (sh_dn == 19 && r_gu == 13)
        {
            if (compact8)
            {
                if (sh_gu == 19 && r_dn == 26) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 13, 26>);
                if (sh_gu == 19 && r_dn == 4)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 13, 4>);
                if (sh_gu == 19 && r_dn == 6)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 13, 6>);
                if (sh_gu == 8  && r_dn == 26) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 8, 19, 13, 26>);
                if (sh_gu == 8  && r_dn == 4)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 8, 19, 13, 4>);
            }
            if (sh_gu == 19 && r_dn == 26) return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 13, 26>);
            if (sh_gu == 19 && r_dn == 4)  return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 13, 4>);
            if (sh_gu == 19 && r_dn == 6)  return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 13, 6>);
            if (sh_gu == 8  && r_dn == 26) return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 8, 19, 13, 26>);
            if (sh_gu == 8  && r_dn == 4)  return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 8, 19, 13, 4>);
        }
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
