/**
 * @file ROCmRetainedPrefillHCFFNShardIQb.hip
 * @brief Shard IQb of ROCm persistent prefill HC+FFN megakernel:
 *        GateUp=IQ4_XS(24) with Down=Q5_0(6)/IQ4_NL(4) and SharedGate/Up in {Q8_0, Q6_K}.
 */
#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K 1
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

const void *prefillHCFFNShardIQbFunction(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    if (gu_mask == (1ull << 24) && dn_mask == (1ull << 6))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 24, 6>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 24, 6>);
    if (gu_mask == (1ull << 24) && dn_mask == (1ull << 4))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 24, 4>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 24, 4>);
    return nullptr;
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
