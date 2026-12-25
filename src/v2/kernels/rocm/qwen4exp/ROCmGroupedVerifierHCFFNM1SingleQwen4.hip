/**
 * @file ROCmGroupedVerifierHCFFNM1SingleQwen4.hip
 * @brief Instantiations of the M=1 single-GPU (`1xMI50`, `Fr=Fs=512`) Qwen4-35B-A3B persistent HC+FFN+MoE megakernel.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Qwen4Common.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierM1SingleQwen4KernelFast(bool router_fp16, int r_gu, int r_dn) noexcept
    {
        if (router_fp16)
        {
            if (r_gu == 5 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 5, 8, 512>);
            if (r_gu == 7 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 7, 8, 512>);
            if (r_gu == 8 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 8, 8, 512>);
            if (r_gu == 19 && r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 19, 19, 512>);
            if (r_gu == 5 && r_dn == 7)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 5, 7, 512>);
            if (r_gu == 7 && r_dn == 7)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 7, 7, 512>);
        }
        else
        {
            if (r_gu == 19 && r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<false, 19, 19, 512>);
        }
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
