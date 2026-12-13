/** @file ROCmGroupedVerifierHCFFNShardIQb.hip — IQ4_XS and IQ4_NL (incl. HcCB=4) routed fast shard. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNCompact8.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierKernelShardIQb(int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept
    {
        if (sh_dn == 19 && r_gu == 24)
        {
            if (compact_tier == 1)
            {
                if (sh_gu == 19 && r_dn == 6) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 24, 6>);
                if (sh_gu == 19 && r_dn == 4) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 24, 4>);
                if (sh_gu == 8  && r_dn == 6) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 8, 19, 24, 6>);
                if (sh_gu == 8  && r_dn == 4) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 8, 19, 24, 4>);
            }
            if (compact_tier == 2)
            {
                if (sh_gu == 19 && r_dn == 6) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, 24, 6>);
                if (sh_gu == 19 && r_dn == 4) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, 24, 4>);
                if (sh_gu == 8  && r_dn == 6) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 8, 19, 24, 6>);
                if (sh_gu == 8  && r_dn == 4) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 8, 19, 24, 4>);
            }
            if (sh_gu == 19 && r_dn == 6) return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 24, 6>);
            if (sh_gu == 19 && r_dn == 4) return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 24, 4>);
            if (sh_gu == 8  && r_dn == 6) return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 8, 19, 24, 6>);
            if (sh_gu == 8  && r_dn == 4) return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 8, 19, 24, 4>);
        }
        return nullptr;
    }

    const void *getHCFFNVerifierKernelShardIQ4NL(
        int hc_cb, int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept
    {
        if (sh_gu == 19 && sh_dn == 19 && r_gu == 4 && r_dn == 4)
        {
            if (hc_cb == 4)
            {
                if (compact_tier == 1) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<4, 19, 19, 4, 4>);
                if (compact_tier == 2) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<4, 19, 19, 4, 4>);
                return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<4, 19, 19, 4, 4>);
            }
            if (hc_cb == 19)
            {
                if (compact_tier == 1) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 4, 4>);
                if (compact_tier == 2) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, 4, 4>);
                return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 4, 4>);
            }
        }
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
