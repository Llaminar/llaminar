/**
 * @file ROCmRetainedPrefillQSAShardQ5.hip
 * @brief Fast 3-CTA/CU Q5_K+Q8_0 shard for ROCm persistent prefill QSA Pre & Post megakernels
 *        (covers UD-IQ1_S 12L Q5_K Wo plus Q5_K QSA Pre).
 */
#define LLAMINAR_PREFILL_QSA_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_QSA_ENABLE_Q45K 1
#define LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_qsa::detail
{
const void *getQSAPreKernelFnQ5(bool short_chunk, bool skip_hc) noexcept
{
    if (skip_hc)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q5Fast, true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q5Fast, false, true>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q5Fast, true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::Q5Fast, false, false>);
}
const void *getQSAPostKernelFnQ5(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPostKernel<QSAKernelMode::Q5Fast, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPostKernel<QSAKernelMode::Q5Fast, false>);
}
} // namespace llaminar2::rocm::retained_prefill_qsa::detail
