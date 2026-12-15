/** @file ROCmGroupedVerifierHCFFNShardIQc.hip — IQ2_S/IQ2_XS/IQ2_XXS (and mixed {IQ2_S,IQ2_XXS}) routed fast shard. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNCompact8.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierKernelShardIQc(int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept
    {
        if (sh_dn == 19 && r_gu == 13)
        {
            if (compact_tier == 1)
            {
                if (sh_gu == 19 && r_dn == 26) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 13, 26>);
                if (sh_gu == 19 && r_dn == 4)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 13, 4>);
                if (sh_gu == 19 && r_dn == 6)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 13, 6>);
                if (sh_gu == 8  && r_dn == 26) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 8, 19, 13, 26>);
                if (sh_gu == 8  && r_dn == 4)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 8, 19, 13, 4>);
                if (sh_gu == 8  && r_dn == 6)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 8, 19, 13, 6>);
            }
            if (compact_tier == 2)
            {
                if (sh_gu == 19 && r_dn == 26) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, 13, 26>);
                if (sh_gu == 19 && r_dn == 4)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, 13, 4>);
                if (sh_gu == 19 && r_dn == 6)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, 13, 6>);
                if (sh_gu == 8  && r_dn == 26) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 8, 19, 13, 26>);
                if (sh_gu == 8  && r_dn == 4)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 8, 19, 13, 4>);
                if (sh_gu == 8  && r_dn == 6)  return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 8, 19, 13, 6>);
            }
            if (sh_gu == 19 && r_dn == 26) return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 13, 26>);
            if (sh_gu == 19 && r_dn == 4)  return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 13, 4>);
            if (sh_gu == 19 && r_dn == 6)  return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 13, 6>);
            if (sh_gu == 8  && r_dn == 26) return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 8, 19, 13, 26>);
            if (sh_gu == 8  && r_dn == 4)  return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 8, 19, 13, 4>);
            if (sh_gu == 8  && r_dn == 6)  return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 8, 19, 13, 6>);
        }
        if (sh_dn == 19 && r_gu == 15)
        {
            if (sh_gu == 19)
            {
                if (r_dn == 26)
                {
                    if (compact_tier == 1) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 15, 26>);
                    if (compact_tier == 2) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, 15, 26>);
                    return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 15, 26>);
                }
                if (r_dn == 4)
                {
                    if (compact_tier == 1) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 15, 4>);
                    if (compact_tier == 2) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, 15, 4>);
                    return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 15, 4>);
                }
            }
            if (sh_gu == 8)
            {
                if (r_dn == 26)
                {
                    if (compact_tier == 1) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 8, 19, 15, 26>);
                    if (compact_tier == 2) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 8, 19, 15, 26>);
                    return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 8, 19, 15, 26>);
                }
                if (r_dn == 4)
                {
                    if (compact_tier == 1) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 8, 19, 15, 4>);
                    if (compact_tier == 2) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 8, 19, 15, 4>);
                    return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 8, 19, 15, 4>);
                }
            }
        }
        if (sh_gu == 19 && sh_dn == 19)
        {
            if (r_gu == 14 && r_dn == 26)
            {
                if (compact_tier == 1) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 14, 26>);
                if (compact_tier == 2) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, 14, 26>);
                return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 14, 26>);
            }
            if (r_gu == kMixedIQ2S_IQ2XXS && r_dn == 26)
            {
                if (compact_tier == 1) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, kMixedIQ2S_IQ2XXS, 26>);
                if (compact_tier == 2) return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact16Kernel<19, 19, 19, kMixedIQ2S_IQ2XXS, 26>);
                return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, kMixedIQ2S_IQ2XXS, 26>);
            }
        }
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
