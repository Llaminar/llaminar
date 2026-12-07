/** @file ROCmGroupedVerifierHCFFNShardQ6.hip — Q6_K routed mixes fast shard. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNCompact8.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierKernelShardQ6(int sh_gu, int sh_dn, int r_gu, int r_dn, bool compact8) noexcept
    {
        if (compact8)
        {
            if (sh_gu == 19 && sh_dn == 19 && r_gu == 19 && r_dn == 19)
                return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 19, 19>);
            if (sh_gu == 19 && sh_dn == 19 && r_gu == 8 && r_dn == 19)
                return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 8, 19>);
            if (sh_gu == 19 && sh_dn == 19 && r_gu == 8 && r_dn == 8)
                return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 8, 8>);
            if (sh_gu == 8 && sh_dn == 19 && r_gu == 8 && r_dn == 19)
                return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 8, 19, 8, 19>);
            if (sh_gu == 8 && sh_dn == 8 && r_gu == 8 && r_dn == 8)
                return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 8, 8, 8, 8>);
        }
        if (sh_gu == 19 && sh_dn == 19 && r_gu == 19 && r_dn == 19)
            return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 19, 19>);
        if (sh_gu == 19 && sh_dn == 19 && r_gu == 8 && r_dn == 19)
            return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 8, 19>);
        if (sh_gu == 19 && sh_dn == 19 && r_gu == 8 && r_dn == 8)
            return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 8, 8>);
        if (sh_gu == 8 && sh_dn == 19 && r_gu == 8 && r_dn == 19)
            return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 8, 19, 8, 19>);
        if (sh_gu == 8 && sh_dn == 8 && r_gu == 8 && r_dn == 8)
            return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 8, 8, 8, 8>);
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
