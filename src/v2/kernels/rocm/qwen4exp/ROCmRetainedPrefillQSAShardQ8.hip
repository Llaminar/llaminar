/**
 * @file ROCmRetainedPrefillQSAShardQ8.hip
 * @brief Fast 3/4-CTA/CU Q8_0-only shard for ROCm persistent prefill QSA Pre & Post megakernels.
 */
#define LLAMINAR_PREFILL_QSA_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillPLE.hip.inc"

namespace llaminar2::rocm::retained_prefill_qsa::detail
{
const void *getQSAPreKernelFnQ8(bool short_chunk, bool skip_hc) noexcept
{
    if (skip_hc)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q8Only, true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q8Only, false, true>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q8Only, true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q8Only, false, false>);
}
const void *getQSAPostKernelFnQ8(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPostKernel<QSAKernelMode::Q8Only, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPostKernel<QSAKernelMode::Q8Only, false>);
}
const void *getPLEKernelFnQ8(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillPLEKernel<QSAKernelMode::Q8Only, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillPLEKernel<QSAKernelMode::Q8Only, false>);
}
const void *getPLEKernelFnFloat(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillPLEKernel<QSAKernelMode::FloatFast, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillPLEKernel<QSAKernelMode::FloatFast, false>);
}
} // namespace llaminar2::rocm::retained_prefill_qsa::detail
