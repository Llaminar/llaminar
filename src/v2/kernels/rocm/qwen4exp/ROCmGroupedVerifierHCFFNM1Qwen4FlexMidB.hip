/**
 * @file ROCmGroupedVerifierHCFFNM1Qwen4FlexMidB.hip
 * @brief M=1 Qwen4-35B roofline persistent megakernel instantiations (`Fr=128` TP=4 w/ inline PeerPush AR
 *        & `Fr=512` 1xMI50) for Q4_K/Q5_K/Q6_K/Q8_0 pairs with non-Q8_0 HC_Up or Shared.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Qwen4FlexCommon.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierM1Qwen4FlexMidBKernel(int fr, int r_gu, int r_dn) noexcept
    {
        if (fr == 128)
        {
            if (r_gu == 5 && r_dn == 5)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<5, 5, 128>);
            if (r_gu == 5 && r_dn == 7)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<5, 7, 128>);
            if (r_gu == 5 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<5, 8, 128>);
            if (r_gu == 7 && r_dn == 7)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<7, 7, 128>);
            if (r_gu == 7 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<7, 8, 128>);
            if (r_gu == 8 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<8, 8, 128>);
            if (r_gu == 19 && r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<19, 19, 128>);
        }
        else if (fr == 512)
        {
            if (r_gu == 5 && r_dn == 5)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<5, 5, 512>);
            if (r_gu == 5 && r_dn == 7)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<5, 7, 512>);
            if (r_gu == 5 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<5, 8, 512>);
            if (r_gu == 7 && r_dn == 7)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<7, 7, 512>);
            if (r_gu == 7 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<7, 8, 512>);
            if (r_gu == 8 && r_dn == 8)   return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<8, 8, 512>);
            if (r_gu == 19 && r_dn == 19) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<19, 19, 512>);
        }
        return nullptr;
    }

    bool isHCFFNVerifierM1TP4Qwen4FlexMidBKernel(const void *fn) noexcept
    {
        return fn != nullptr &&
               (fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<5, 5, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<5, 7, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<5, 8, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<7, 7, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<7, 8, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<8, 8, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<19, 19, 128>));
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
