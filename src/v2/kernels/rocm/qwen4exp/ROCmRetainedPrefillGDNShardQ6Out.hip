/**
 * @file ROCmRetainedPrefillGDNShardQ6Out.hip
 * @brief Fast 3-CTA/CU Q6_K/Q8_0 + Q6_K/Q8_0 mixed shard for ROCm persistent prefill GDN megakernel
 *        (covers UD-IQ3_XXS 35L Q6_K/Q6_K + 1L Q8_0/Q6_K, and UD-IQ2_XS/UD-Q2_K_XL 36L Q8_0+Q6_K/Q8_0).
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_GDN_ENABLE_Q45K 0
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_gdn::detail
{
const void *getGDNKernelFnQ6Out(PrefillGDNCodebookMode mode, bool short_chunk, bool skip_hc) noexcept
{
    if (mode == PrefillGDNCodebookMode::Q6_Q6)
        return skip_hc
            ? (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6_Q6, true, true>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6_Q6, false, true>))
            : (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6_Q6, true, false>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6_Q6, false, false>));
    if (mode == PrefillGDNCodebookMode::Q8_Q6)
        return skip_hc
            ? (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q8_Q6, true, true>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q8_Q6, false, true>))
            : (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q8_Q6, true, false>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q8_Q6, false, false>));
    if (mode == PrefillGDNCodebookMode::Q8Q6_Q8)
        return skip_hc
            ? (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q8Q6_Q8, true, true>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q8Q6_Q8, false, true>))
            : (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q8Q6_Q8, true, false>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q8Q6_Q8, false, false>));
    return nullptr;
}
} // namespace llaminar2::rocm::retained_prefill_gdn::detail
