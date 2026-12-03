/**
 * @file ROCmRetainedPrefillHCFFNShardGen.hip
 * @brief Universal all-codebook shard of ROCm persistent prefill HC+FFN megakernel.
 */
#define LLAMINAR_PREFILL_HCFFN_ENABLE_UNIVERSAL 1
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEGen.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

const void *prefillHCFFNShardGenFunction(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<true, true, 0, 0>)
        : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<true, false, 0, 0>);
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
