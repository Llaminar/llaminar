/**
 * @file ROCmRetainedPrefillHCFFNShardFlexQ4.hip
 * @brief 3-CTA/CU zero-spill prefill HC+FFN+MoE shard covering IQ4_XS/Q4_K routed pairs
 *        (IQ4_XS/Q4_K, IQ4_XS/Q5_K, Q4_K/Q4_K, Q4_K/Q5_K, Q4_K/Q6_K)
 *        with ANY HC & Shared codebooks in `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}`.
 */
#include "ROCmRetainedPrefillHCFFNFlexCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_hc_ffn
{
const void *prefillHCFFNShardFlexQ4Function(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    constexpr auto bit = [](int cb) noexcept -> std::uint64_t { return std::uint64_t{1} << cb; };
    if (gu_mask == bit(24) && dn_mask == bit(5))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 24, 5>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 24, 5>);
    if (gu_mask == bit(24) && dn_mask == bit(7))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 24, 7>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 24, 7>);
    if (gu_mask == bit(5) && dn_mask == bit(5))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 5, 5>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 5, 5>);
    if (gu_mask == bit(5) && dn_mask == bit(7))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 5, 7>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 5, 7>);
    if (gu_mask == bit(5) && dn_mask == bit(8))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 5, 8>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 5, 8>);
    return nullptr;
}
} // namespace llaminar2::rocm::retained_prefill_hc_ffn
