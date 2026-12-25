/**
 * @file ROCmRetainedPrefillHCFFNShardFlexIQ23.hip
 * @brief 3-CTA/CU zero-spill prefill HC+FFN+MoE shard covering IQ2/IQ3 asymmetric pairs
 *        (IQ2_S/IQ3_XXS, IQ2_S/IQ3_S, IQ3_XXS/IQ3_S, IQ3_XXS/IQ4_XS, IQ3_S/IQ4_XS, IQ3_S/Q4_K)
 *        with ANY HC & Shared codebooks in `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}`.
 */
#include "ROCmRetainedPrefillHCFFNFlexCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_hc_ffn
{
const void *prefillHCFFNShardFlexIQ23Function(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    constexpr auto bit = [](int cb) noexcept -> std::uint64_t { return std::uint64_t{1} << cb; };
    if (gu_mask == bit(13) && dn_mask == bit(12))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 13, 12>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 13, 12>);
    if (gu_mask == bit(13) && dn_mask == bit(11))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 13, 11>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 13, 11>);
    if (gu_mask == bit(12) && dn_mask == bit(11))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 12, 11>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 12, 11>);
    if (gu_mask == bit(12) && dn_mask == bit(24))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 12, 24>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 12, 24>);
    if (gu_mask == bit(11) && dn_mask == bit(24))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 11, 24>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 11, 24>);
    if (gu_mask == bit(11) && dn_mask == bit(5))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 11, 5>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 11, 5>);
    return nullptr;
}
} // namespace llaminar2::rocm::retained_prefill_hc_ffn
