/**
 * @file ROCmRetainedPrefillQSAShardQ6.hip
 * @brief Fast 3-CTA/CU Q6_K+Q8_0 shard for ROCm persistent prefill QSA Pre & Post megakernels.
 */
#define LLAMINAR_PREFILL_QSA_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_qsa::detail
{
const void *getQSAPreKernelFnQ6(bool short_chunk, bool skip_hc) noexcept
{
    if (skip_hc)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q6Fast, true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q6Fast, false, true>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q6Fast, true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q6Fast, false, false>);
}
const void *getQSAPostKernelFnQ6(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPostKernel<QSAKernelMode::Q6Fast, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPostKernel<QSAKernelMode::Q6Fast, false>);
}
} // namespace llaminar2::rocm::retained_prefill_qsa::detail
