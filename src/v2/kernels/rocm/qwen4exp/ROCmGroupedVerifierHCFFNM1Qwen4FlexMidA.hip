/**
 * @file ROCmGroupedVerifierHCFFNM1Qwen4FlexMidA.hip
 * @brief M=1 Qwen4-35B roofline persistent megakernel instantiations (`Fr=128` TP=4 w/ inline PeerPush AR
 *        & `Fr=512` 1xMI50) for IQ3/IQ4 asymmetric pairs with arbitrary HC_Up & Shared.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Qwen4FlexCommon.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierM1Qwen4FlexMidAKernel(int fr, int r_gu, int r_dn) noexcept
    {
        if (fr == 128)
        {
            if (r_gu == 12 && r_dn == 11) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<12, 11, 128>);
            if (r_gu == 12 && r_dn == 24) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<12, 24, 128>);
            if (r_gu == 11 && r_dn == 24) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<11, 24, 128>);
            if (r_gu == 11 && r_dn == 5)  return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<11, 5, 128>);
            if (r_gu == 24 && r_dn == 5)  return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<24, 5, 128>);
            if (r_gu == 24 && r_dn == 7)  return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<24, 7, 128>);
        }
        else if (fr == 512)
        {
            if (r_gu == 12 && r_dn == 11) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<12, 11, 512>);
            if (r_gu == 12 && r_dn == 24) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<12, 24, 512>);
            if (r_gu == 11 && r_dn == 24) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<11, 24, 512>);
            if (r_gu == 11 && r_dn == 5)  return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<11, 5, 512>);
            if (r_gu == 24 && r_dn == 5)  return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<24, 5, 512>);
            if (r_gu == 24 && r_dn == 7)  return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<24, 7, 512>);
        }
        return nullptr;
    }

    bool isHCFFNVerifierM1TP4Qwen4FlexMidAKernel(const void *fn) noexcept
    {
        return fn != nullptr &&
               (fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<12, 11, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<12, 24, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<11, 24, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<11, 5, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<24, 5, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<24, 7, 128>));
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
