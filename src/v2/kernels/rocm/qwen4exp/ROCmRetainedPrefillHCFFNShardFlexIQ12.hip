/**
 * @file ROCmRetainedPrefillHCFFNShardFlexIQ12.hip
 * @brief 3-CTA/CU zero-spill prefill HC+FFN+MoE shard covering ultra-low-bit asymmetric pairs
 *        (IQ1_S/IQ2_XXS, IQ1_M/IQ2_XXS, IQ2_XXS/IQ2_XS, IQ2_XXS/IQ2_S, IQ2_XS/IQ2_S)
 *        with ANY HC & Shared codebooks in `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}`.
 */
#define LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE 1
#include "ROCmRetainedPrefillHCFFNFlexCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_hc_ffn
{
const void *prefillHCFFNShardFlexIQ12Function(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    constexpr auto bit = [](int cb) noexcept -> std::uint64_t { return std::uint64_t{1} << cb; };
    if (gu_mask == bit(16) && dn_mask == bit(15))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 16, 15>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 16, 15>);
    if (gu_mask == bit(17) && dn_mask == bit(15))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 17, 15>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 17, 15>);
    if (gu_mask == bit(15) && dn_mask == bit(14))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 15, 14>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 15, 14>);
    if (gu_mask == bit(15) && dn_mask == bit(13))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 15, 13>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 15, 13>);
    if (gu_mask == bit(14) && dn_mask == bit(13))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 14, 13>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 14, 13>);
    return nullptr;
}
} // namespace llaminar2::rocm::retained_prefill_hc_ffn
