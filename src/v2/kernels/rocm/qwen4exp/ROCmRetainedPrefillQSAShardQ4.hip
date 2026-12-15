/**
 * @file ROCmRetainedPrefillQSAShardQ4.hip
 * @brief Fast 3-CTA/CU Q4_K+Q8_0 shard for ROCm persistent prefill QSA Pre & Post megakernels.
 */
#define LLAMINAR_PREFILL_QSA_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_QSA_ENABLE_Q45K 1
#define LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillPLE.hip.inc"

namespace llaminar2::rocm::retained_prefill_qsa::detail
{
const void *getQSAPreKernelFnQ4(bool short_chunk, bool skip_hc) noexcept
{
    if (skip_hc)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q4Fast, true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q4Fast, false, true>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q4Fast, true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q4Fast, false, false>);
}
const void *getQSAPostKernelFnQ4(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPostKernel<QSAKernelMode::Q4Fast, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPostKernel<QSAKernelMode::Q4Fast, false>);
}
const void *getPLEKernelFnIQ4(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillPLEKernel<QSAKernelMode::IQ4Fast, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillPLEKernel<QSAKernelMode::IQ4Fast, false>);
}
} // namespace llaminar2::rocm::retained_prefill_qsa::detail
