/**
 * @file ROCmRetainedPrefillHCFFNShardQ45b.hip
 * @brief Shard Q45b of ROCm persistent prefill HC+FFN megakernel: GateUp=Q5_K/Q8_0 with Down=Q5_K/Q8_0.
 */
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

const void *prefillHCFFNShardQ45bFunction(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    if (gu_mask == (1ull << 7) && dn_mask == (1ull << 7))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 7, 7>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 7, 7>);
    if (gu_mask == (1ull << 7) && dn_mask == (1ull << 19))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 7, 19>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 7, 19>);
    if (gu_mask == (1ull << 19) && dn_mask == (1ull << 19))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 19, 19>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 19, 19>);
    return nullptr;
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
