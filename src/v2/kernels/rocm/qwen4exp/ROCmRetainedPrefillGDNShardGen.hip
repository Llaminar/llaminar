/**
 * @file ROCmRetainedPrefillGDNShardGen.hip
 * @brief Complete all-19-codebook universal shard for ROCm persistent prefill GDN megakernel.
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 1
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_gdn::detail
{
const void *getGDNKernelFnGen(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::General, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::General, false>);
}
} // namespace llaminar2::rocm::retained_prefill_gdn::detail
