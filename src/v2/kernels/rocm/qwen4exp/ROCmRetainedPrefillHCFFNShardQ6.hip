/**
 * @file ROCmRetainedPrefillHCFFNShardQ6.hip
 * @brief Shard Q6 of ROCm persistent prefill HC+FFN megakernel:
 *        (Q6_K, Q8_0/Q6_K) and (Q4_K/Q5_K, Q6_K) with Shared in {Q8_0, Q6_K}.
 */
#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K 1
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

const void *prefillHCFFNShardQ6Function(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask,
    bool skip_hc) noexcept
{
    if (gu_mask == (1ull << 8) && dn_mask == (1ull << 19))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 8, 19>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 8, 19>);
    if (gu_mask == (1ull << 8) && dn_mask == (1ull << 8))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 8, 8>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 8, 8>);
    if (gu_mask == (1ull << 5) && dn_mask == (1ull << 8))
    {
        if (short_chunk)
            return reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 5, 8>);
        return skip_hc
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 5, 8, 2>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 5, 8, 1>);
    }
    if (gu_mask == (1ull << 7) && dn_mask == (1ull << 8))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 7, 8>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 7, 8>);
    return nullptr;
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
