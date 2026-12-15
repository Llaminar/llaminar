/**
 * @file ROCmRetainedPrefillGDNShardQ8.hip
 * @brief Fast 3-CTA/CU Q8_0-only shard for ROCm persistent prefill GDN megakernel.
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_gdn::detail
{
const void *getGDNKernelFnQ8(bool short_chunk, bool skip_hc) noexcept
{
    if (skip_hc)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q8Only, true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q8Only, false, true>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q8Only, true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q8Only, false, false>);
}
} // namespace llaminar2::rocm::retained_prefill_gdn::detail
