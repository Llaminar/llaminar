/**
 * @file ROCmRetainedPrefillGDNShardQ4.hip
 * @brief Fast 3-CTA/CU Q4_K + Q8_0/Q4_K ssm_out shard for ROCm persistent prefill GDN megakernel.
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_GDN_ENABLE_Q45K 1
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_gdn::detail
{
const void *getGDNKernelFnQ4(PrefillGDNCodebookMode mode, bool short_chunk) noexcept
{
    if (mode == PrefillGDNCodebookMode::Q4_Q8)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q4_Q8, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q4_Q8, false>);
    if (mode == PrefillGDNCodebookMode::Q4_Q4)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q4_Q4, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q4_Q4, false>);
    return nullptr;
}
} // namespace llaminar2::rocm::retained_prefill_gdn::detail
