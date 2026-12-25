/**
 * @file ROCmRetainedPrefillHCFFNShardFlexQ58.hip
 * @brief 3-CTA/CU zero-spill prefill HC+FFN+MoE shard covering Q5_K/Q6_K/Q8_0 routed pairs
 *        (Q5_K/Q5_K, Q5_K/Q6_K, Q6_K/Q6_K, Q8_0/Q8_0)
 *        with ANY HC & Shared codebooks in `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}`.
 */
#include "ROCmRetainedPrefillHCFFNFlexCommon.hip.inc"

namespace llaminar2::rocm::retained_prefill_hc_ffn
{
const void *prefillHCFFNShardFlexQ58Function(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    constexpr auto bit = [](int cb) noexcept -> std::uint64_t { return std::uint64_t{1} << cb; };
    if (gu_mask == bit(7) && dn_mask == bit(7))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 7, 7>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 7, 7>);
    if (gu_mask == bit(7) && dn_mask == bit(8))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 7, 8>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 7, 8>);
    if (gu_mask == bit(8) && dn_mask == bit(8))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 8, 8>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 8, 8>);
    if (gu_mask == bit(19) && dn_mask == bit(19))
        return short_chunk ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<true, 19, 19>)
                           : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNFlexKernel<false, 19, 19>);
    return nullptr;
}
} // namespace llaminar2::rocm::retained_prefill_hc_ffn
