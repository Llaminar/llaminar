/**
 * @file ROCmRetainedPrefillGDNShardQ65.hip
 * @brief Fast 3-CTA/CU mixed Q5_K/Q6_K shard for ROCm persistent prefill GDN megakernel
 *        (covers Q6_K/Q5_K, UD-IQ1_M Q5_K+Q6_K/Q8_0, and UD-IQ1_S Q5_K+Q6_K/Q5_K).
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_GDN_ENABLE_Q45K 1
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_gdn::detail
{
const void *getGDNKernelFnQ65(PrefillGDNCodebookMode mode, bool short_chunk, bool skip_hc) noexcept
{
    if (mode == PrefillGDNCodebookMode::Q5Q6_Q8)
        return skip_hc
            ? (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5Q6_Q8, true, true>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5Q6_Q8, false, true>))
            : (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5Q6_Q8, true, false>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5Q6_Q8, false, false>));
    if (mode == PrefillGDNCodebookMode::Q5Q6_Q5)
        return skip_hc
            ? (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5Q6_Q5, true, true>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5Q6_Q5, false, true>))
            : (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5Q6_Q5, true, false>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5Q6_Q5, false, false>));
    return skip_hc
        ? (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6_Q5, true, true>)
                       : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6_Q5, false, true>))
        : (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6_Q5, true, false>)
                       : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6_Q5, false, false>));
}
} // namespace llaminar2::rocm::retained_prefill_gdn::detail
