/**
 * @file ROCmRetainedPrefillHCFFNShardIQc.hip
 * @brief Shard IQc of ROCm persistent prefill HC+FFN megakernel:
 *        GateUp=IQ2_S(13) with Down=Q2_0(26)/IQ4_NL(4) and SharedGate/Up in {Q8_0, Q6_K}.
 */
#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K 1
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

const void *prefillHCFFNShardIQcFunction(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    if (gu_mask == (1ull << 13) && dn_mask == (1ull << 26))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 13, 26>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 13, 26>);
    if (gu_mask == (1ull << 13) && dn_mask == (1ull << 4))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 13, 4>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 13, 4>);
    return nullptr;
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
