/**
 * @file ROCmGroupedVerifierHCFFNM1Qwen4.hip
 * @brief Instantiations of the M=1 TP=4 (`Fr=Fs=128`) Qwen4-35B-A3B persistent HC+FFN+MoE megakernel.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Qwen4Common.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierM1TP4Qwen4KernelFast(bool router_fp16, int r_gu, int r_dn) noexcept
    {
        if (router_fp16)
        {
            if (r_gu == 5 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 5, 8, 128>);
            if (r_gu == 7 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 7, 8, 128>);
            if (r_gu == 8 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 8, 8, 128>);
            if (r_gu == 19 && r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 19, 19, 128>);
            if (r_gu == 5 && r_dn == 7)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 5, 7, 128>);
            if (r_gu == 7 && r_dn == 7)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 7, 7, 128>);
        }
        else
        {
            if (r_gu == 19 && r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<false, 19, 19, 128>);
        }
        return nullptr;
    }

    bool isHCFFNVerifierM1TP4Qwen4KernelFast(const void *fn) noexcept
    {
        return fn != nullptr &&
               (fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 5, 8, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 7, 8, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 8, 8, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 19, 19, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 5, 7, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<true, 7, 7, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4Kernel<false, 19, 19, 128>));
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
