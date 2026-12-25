/**
 * @file ROCmGroupedVerifierHCFFNM1Qwen4FlexLow.hip
 * @brief M=1 Qwen4-35B roofline persistent megakernel instantiations (`Fr=128` TP=4 w/ inline PeerPush AR
 *        & `Fr=512` 1xMI50) for ultra-low-bit asymmetric pairs (IQ1_S..IQ2_S) with arbitrary HC_Up & Shared.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNM1Qwen4FlexCommon.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierM1Qwen4FlexLowKernel(int fr, int r_gu, int r_dn) noexcept
    {
        if (fr == 128)
        {
            if (r_gu == 16 && r_dn == 15) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<16, 15, 128>);
            if (r_gu == 17 && r_dn == 15) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<17, 15, 128>);
            if (r_gu == 15 && r_dn == 14) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<15, 14, 128>);
            if (r_gu == 15 && r_dn == 13) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<15, 13, 128>);
            if (r_gu == 14 && r_dn == 13) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<14, 13, 128>);
            if (r_gu == 13 && r_dn == 12) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<13, 12, 128>);
            if (r_gu == 13 && r_dn == 11) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<13, 11, 128>);
        }
        else if (fr == 512)
        {
            if (r_gu == 16 && r_dn == 15) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<16, 15, 512>);
            if (r_gu == 17 && r_dn == 15) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<17, 15, 512>);
            if (r_gu == 15 && r_dn == 14) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<15, 14, 512>);
            if (r_gu == 15 && r_dn == 13) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<15, 13, 512>);
            if (r_gu == 14 && r_dn == 13) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<14, 13, 512>);
            if (r_gu == 13 && r_dn == 12) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<13, 12, 512>);
            if (r_gu == 13 && r_dn == 11) return reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<13, 11, 512>);
        }
        return nullptr;
    }

    bool isHCFFNVerifierM1TP4Qwen4FlexLowKernel(const void *fn) noexcept
    {
        return fn != nullptr &&
               (fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<16, 15, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<17, 15, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<15, 14, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<15, 13, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<14, 13, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<13, 12, 128>) ||
                fn == reinterpret_cast<const void *>(groupedVerifierHCFFNM1Qwen4FlexKernel<13, 11, 128>));
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
