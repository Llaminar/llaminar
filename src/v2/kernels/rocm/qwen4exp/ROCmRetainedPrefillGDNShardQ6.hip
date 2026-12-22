/**
 * @file ROCmRetainedPrefillGDNShardQ6.hip
 * @brief Fast 3-CTA/CU Q6_K+Q8_0 shard for ROCm persistent prefill GDN megakernel.
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_gdn::detail
{
const void *getGDNKernelFnQ6(bool short_chunk, bool skip_hc) noexcept
{
    if (skip_hc)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6Fast, true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6Fast, false, true>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6Fast, true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6Fast, false, false>);
}
} // namespace llaminar2::rocm::retained_prefill_gdn::detail
