/**
 * @file ROCmRetainedPrefillGDNShardQ65.hip
 * @brief Fast 3-CTA/CU Q6_K + Q5_K ssm_out shard for ROCm persistent prefill GDN megakernel
 *        (covers UD-IQ1_S 6L Q6_K/Q5_K).
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_GDN_ENABLE_Q45K 1
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_gdn::detail
{
const void *getGDNKernelFnQ65(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6_Q5, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNKernel<GDNKernelMode::Q6_Q5, false>);
}
} // namespace llaminar2::rocm::retained_prefill_gdn::detail
