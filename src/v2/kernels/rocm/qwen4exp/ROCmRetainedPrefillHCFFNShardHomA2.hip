/**
 * @file ROCmRetainedPrefillHCFFNShardHomA2.hip
 * @brief Shard HomA2 of ROCm persistent prefill HC+FFN megakernel:
 *        Homogeneous (IQ4_XS, IQ4_XS), (MXFP4, MXFP4), (Q2_0, Q2_0) with Shared in {Q8_0, Q6_K}.
 */
#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K 1
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

const void *prefillHCFFNShardHomA2Function(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    if (gu_mask == (1ull << 24) && dn_mask == (1ull << 24))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 24, 24>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 24, 24>);
    if (gu_mask == (1ull << 25) && dn_mask == (1ull << 25))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 25, 25>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 25, 25>);
    if (gu_mask == (1ull << 26) && dn_mask == (1ull << 26))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 26, 26>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 26, 26>);
    return nullptr;
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
