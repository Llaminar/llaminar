/**
 * @file ROCmGroupedVerifierHCFFNShardQ40.hip
 * @brief Compiled Q4_0 routed-expert verifier HCFFN fast shards (M=1 dedicated GFX906 + Compact8 + general 1024).
 *
 * Eliminates the guarded ShardGen path (`W = 1`, `+1.5 ms/tx`) for Track 77 Diet MTP
 * `repack_predictor_q4_0` (`hc=Q8_0, sh=Q8_0, routed_gu=Q4_0, routed_dn=Q4_0`) across
 * both `gfx906` (MI50 `M=1` 60-CU persistent fast path + `Compact8`) and `gfx1100`
 * (general 1024-thread compiled specialization), strictly preserving 0-ULP arithmetic
 * and 0B spills.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Q8.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierM1Q4KernelFast() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Kernel<0>);
    }

    const void *getHCFFNVerifierKernelShardQ40(int hc_cb, int sh_gu, int sh_dn, int r_gu, int r_dn, int compact_tier) noexcept
    {
        if (hc_cb == 19 && sh_gu == 19 && sh_dn == 19 && r_gu == 0 && r_dn == 0)
        {
            if (compact_tier == 1)
                return reinterpret_cast<const void *>(groupedVerifierHCFFNCompact8Kernel<19, 19, 19, 0, 0>);
            return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<19, 19, 19, 0, 0>);
        }
        if (hc_cb == 7 && sh_gu == 7 && sh_dn == 7 && r_gu == 7 && r_dn == 7)
            return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<7, 7, 7, 7, 7>);
        if (hc_cb == 5 && sh_gu == 5 && sh_dn == 5 && r_gu == 5 && r_dn == 5)
            return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<5, 5, 5, 5, 5>);
        if (hc_cb == 8 && sh_gu == 8 && sh_dn == 8 && r_gu == 8 && r_dn == 8)
            return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<8, 8, 8, 8, 8>);
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
