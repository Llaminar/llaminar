/** @file ROCmGroupedVerifierHCFFNShardQ45b.hip — Q5_1/Q8_0 gate/up + Q5_1/Q8_0/Q6_K down fast shard. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Q8.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierM1Q8KernelFast() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Kernel<19>);
    }

    const void *getHCFFNVerifierKernelShardQ45b(int sh_gu, int sh_dn, int r_gu, int r_dn, bool compact8) noexcept
    {
        if (sh_gu == 19 && sh_dn == 19)
        {
            if (compact8)
            {
                if (r_gu == 7 && r_dn == 7)   return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 7, 7>);
                if (r_gu == 7 && r_dn == 19)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 7, 19>);
                if (r_gu == 7 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 7, 8>);
                if (r_gu == 19 && r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 19, 19>);
            }
            if (r_gu == 7 && r_dn == 7)   return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 7, 7>);
            if (r_gu == 7 && r_dn == 19)  return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 7, 19>);
            if (r_gu == 7 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 7, 8>);
            if (r_gu == 19 && r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 19, 19>);
        }
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
