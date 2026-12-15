/**
 * @file ROCmRetainedPrefillQSAShardGen.hip
 * @brief Complete all-19-codebook universal shard for ROCm persistent prefill QSA Pre & Post megakernels.
 */
#define LLAMINAR_PREFILL_QSA_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL 1
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillPLE.hip.inc"

namespace llaminar2::rocm::retained_prefill_qsa::detail
{
const void *getQSAPreKernelFnGen(bool short_chunk, bool skip_hc) noexcept
{
    if (skip_hc)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::General, true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::General, false, true>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::General, true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreKernel<QSAKernelMode::General, false, false>);
}
const void *getQSAPostKernelFnGen(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPostKernel<QSAKernelMode::General, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPostKernel<QSAKernelMode::General, false>);
}
const void *getPLEKernelFnGen(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillPLEKernel<QSAKernelMode::General, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillPLEKernel<QSAKernelMode::General, false>);
}
} // namespace llaminar2::rocm::retained_prefill_qsa::detail
