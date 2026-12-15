/**
 * @file ROCmRetainedPrefillGDNShardGen.hip
 * @brief Complete all-19-codebook universal shard for ROCm persistent prefill GDN megakernel.
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 1
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_gdn::detail
{
const void *getGDNKernelFnGen(bool short_chunk, bool skip_hc) noexcept
{
    if (skip_hc)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::General, true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::General, false, true>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::General, true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::General, false, false>);
}
} // namespace llaminar2::rocm::retained_prefill_gdn::detail
