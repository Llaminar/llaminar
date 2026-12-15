/**
 * @file ROCmRetainedPrefillHCFFNShardHomB1.hip
 * @brief Shard HomB1 of ROCm persistent prefill HC+FFN megakernel:
 *        Homogeneous (Q3_K, Q3_K), (IQ3_S, IQ3_S), (IQ3_XXS, IQ3_XXS) with Shared in {Q8_0, Q6_K}.
 */
#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K 1
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

const void *prefillHCFFNShardHomB1Function(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    if (gu_mask == (1ull << 9) && dn_mask == (1ull << 9))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 9, 9>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 9, 9>);
    if (gu_mask == (1ull << 11) && dn_mask == (1ull << 11))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 11, 11>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 11, 11>);
    if (gu_mask == (1ull << 12) && dn_mask == (1ull << 12))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 12, 12>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 12, 12>);
    return nullptr;
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
