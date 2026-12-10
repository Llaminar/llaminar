/**
 * @file ROCmRetainedPrefillGDNShardQ5.hip
 * @brief Fast 3-CTA/CU Q5_K + Q8_0/Q5_K ssm_out shard for ROCm persistent prefill GDN megakernel
 *        (covers UD-Q2_0 30L, UD-IQ1_M 30L, and UD-IQ1_S 30L).
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_GDN_ENABLE_Q45K 1
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_gdn::detail
{
const void *getGDNKernelFnQ5(PrefillGDNCodebookMode mode, bool short_chunk, bool skip_hc) noexcept
{
    if (mode == PrefillGDNCodebookMode::Q5_Q8)
        return skip_hc
            ? (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5_Q8, true, true>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5_Q8, false, true>))
            : (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5_Q8, true, false>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5_Q8, false, false>));
    if (mode == PrefillGDNCodebookMode::Q5_Q5)
        return skip_hc
            ? (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5_Q5, true, true>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5_Q5, false, true>))
            : (short_chunk ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5_Q5, true, false>)
                           : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q5_Q5, false, false>));
    return nullptr;
}
} // namespace llaminar2::rocm::retained_prefill_gdn::detail
