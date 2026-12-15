/**
 * @file ROCmRetainedPrefillHCFFNShardIQ2.hip
 * @brief Shard IQ2 of ROCm persistent prefill HC+FFN megakernel:
 *        (IQ2_XXS, Q2_0/IQ4_NL), (IQ2_XS, Q2_0), and mixed ({IQ2_S, IQ2_XXS}, Q2_0).
 */
#define LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K 1
#define LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE 1
#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
#include "ROCmRetainedPrefillHCFFNCommon.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFast.hip.inc"
#include "ROCmRetainedPrefillHCFFNMoEFastExtra.hip.inc"
#include "ROCmRetainedPrefillHCFFNKernel.hip.inc"

const void *prefillHCFFNShardIQ2Function(
    bool short_chunk,
    std::uint64_t gu_mask,
    std::uint64_t dn_mask) noexcept
{
    if (gu_mask == (1ull << 15) && dn_mask == (1ull << 26))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 15, 26>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 15, 26>);
    if (gu_mask == (1ull << 15) && dn_mask == (1ull << 4))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 15, 4>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 15, 4>);
    if (gu_mask == (1ull << 14) && dn_mask == (1ull << 26))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 14, 26>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 14, 26>);
    if (gu_mask == ((1ull << 13) | (1ull << 15)) && dn_mask == (1ull << 26))
        return short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, -1, 26>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, -1, 26>);
    return nullptr;
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
