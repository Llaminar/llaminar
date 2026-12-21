/**
 * @file ROCmRetainedPrefillHCFFNShardIQd.hip
 * @brief Shard IQd of ROCm persistent prefill HC+FFN megakernel:
 *        (IQ2_S, Q5_0), (IQ3_XXS, Q2_0), and (IQ4_NL, IQ4_NL) [supports HC in {Q8_0, IQ4_NL}].
 */
#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC 1
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

const void *prefillHCFFNShardIQdFunction(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask,
    bool skip_hc) noexcept
{
    if (gu_mask == (1ull << 13) && dn_mask == (1ull << 6))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 13, 6>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 13, 6>);
    if (gu_mask == (1ull << 12) && dn_mask == (1ull << 26))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 12, 26>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 12, 26>);
    if (gu_mask == (1ull << 4) && dn_mask == (1ull << 4))
    {
        if (short_chunk)
            return skip_hc
                ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 4, 4, 2>)
                : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 4, 4, 1>);
        return skip_hc
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 4, 4, 2>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 4, 4, 1>);
    }
    return nullptr;
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
