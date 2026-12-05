/**
 * @file ROCmRetainedPrefillHCFFNShardIQ1.hip
 * @brief Shard IQ1 of ROCm persistent prefill HC+FFN megakernel:
 *        Homogeneous (Q2_K, Q2_K), (IQ1_S, IQ1_S), (IQ1_M, IQ1_M) with Shared in {Q8_0, Q6_K}.
 */
#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE 1
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFastExtra.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

const void *prefillHCFFNShardIQ1Function(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    if (gu_mask == (1ull << 10) && dn_mask == (1ull << 10))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 10, 10>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 10, 10>);
    if (gu_mask == (1ull << 16) && dn_mask == (1ull << 16))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 16, 16>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 16, 16>);
    if (gu_mask == (1ull << 17) && dn_mask == (1ull << 17))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 17, 17>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 17, 17>);
    return nullptr;
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
