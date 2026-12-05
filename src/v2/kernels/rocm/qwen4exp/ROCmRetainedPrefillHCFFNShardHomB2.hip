/**
 * @file ROCmRetainedPrefillHCFFNShardHomB2.hip
 * @brief Shard HomB2 of ROCm persistent prefill HC+FFN megakernel:
 *        Homogeneous (IQ2_S, IQ2_S), (IQ2_XS, IQ2_XS), (IQ2_XXS, IQ2_XXS) with Shared in {Q8_0, Q6_K}.
 */
#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K 1
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

const void *prefillHCFFNShardHomB2Function(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    if (gu_mask == (1ull << 13) && dn_mask == (1ull << 13))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 13, 13>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 13, 13>);
    if (gu_mask == (1ull << 14) && dn_mask == (1ull << 14))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 14, 14>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 14, 14>);
    if (gu_mask == (1ull << 15) && dn_mask == (1ull << 15))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 15, 15>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 15, 15>);
    return nullptr;
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
