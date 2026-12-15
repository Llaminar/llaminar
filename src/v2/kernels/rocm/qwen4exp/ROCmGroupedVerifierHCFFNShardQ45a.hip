/** @file ROCmGroupedVerifierHCFFNShardQ45a.hip — Q4_K gate/up + Q5_1/Q8_0/Q6_K down fast shard. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNCompact8.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierKernelShardQ45a(int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept
    {
        if (sh_gu == 19 && sh_dn == 19 && r_gu == 5)
        {
            if (compact_tier == 1)
            {
                if (r_dn == 7)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 5, 7>);
                if (r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 5, 19>);
                if (r_dn == 8)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 5, 8>);
            }
            if (compact_tier == 2)
            {
                if (r_dn == 7)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, 5, 7>);
                if (r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, 5, 19>);
                if (r_dn == 8)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, 5, 8>);
            }
            if (r_dn == 7)  return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 5, 7>);
            if (r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 5, 19>);
            if (r_dn == 8)  return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 5, 8>);
        }
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
