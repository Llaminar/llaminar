/**
 * @file ROCmRetainedPrefillHCFFNShardHomA1.hip
 * @brief Shard HomA1 of ROCm persistent prefill HC+FFN megakernel:
 *        Homogeneous (Q4_0, Q4_0), (Q4_K, Q4_K), (Q5_0, Q5_0) with Shared in {Q8_0, Q6_K, Q5_K, Q4_K}.
 */
#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q45K 1
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

const void *prefillHCFFNShardHomA1Function(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    if (gu_mask == (1ull << 0) && dn_mask == (1ull << 0))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 0, 0>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 0, 0>);
    if (gu_mask == (1ull << 5) && dn_mask == (1ull << 5))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 5, 5>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 5, 5>);
    if (gu_mask == (1ull << 6) && dn_mask == (1ull << 6))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 6, 6>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 6, 6>);
    return nullptr;
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
