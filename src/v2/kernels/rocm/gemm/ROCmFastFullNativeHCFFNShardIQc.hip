/**
 * @file ROCmFastFullNativeHCFFNShardIQc.hip
 * @brief Shard IQc of fast full native HC/FFN megakernel: Unsloth IQ2_XXS/IQ2_XS/IQ3_XXS->Q2_0,
 *        UD-IQ1_S mixed (Gate=IQ2_S, Up=IQ2_XXS, Down=Q2_0), and homogeneous IQ4_XS/MXFP4/Q2_0.
 */
#include "ROCmFastFullNativeHCFFNBody.hip.inc"

namespace llaminar2::rocm {

const void* fastFullNativeHCFFNShardIQcFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    FastHCFFNCodebookKey k{};
    if (!decodeFastKeyFull(execution, k))
        return nullptr;

    if (k.gate_cb == 13u && k.up_cb == 15u && k.down_cb == 26u &&
        k.shared_gate_cb == 19u && k.shared_down_cb == 19u)
        return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<13u, 26u, 19u, false, false, 19u, 15u>);

    if (k.gate_cb != k.up_cb)
        return nullptr;

    if (k.shared_gate_cb == 8u && k.shared_down_cb == 19u)
    {
        if (k.gate_cb == 12u && k.down_cb == 26u)
            return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<12u, 26u, 8u, false, false, 19u>);
        if (k.gate_cb == 15u && k.down_cb == 26u)
            return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<15u, 26u, 8u, false, false, 19u>);
        if (k.gate_cb == 15u && k.down_cb == 4u)
            return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<15u, 4u, 8u, false, false, 19u>);
    }

    if (k.shared_gate_cb != k.shared_down_cb)
        return nullptr;

#define LLAMINAR_FAST_IQC(G, D, S) \
    if (k.gate_cb == (G) && k.down_cb == (D) && k.shared_gate_cb == (S)) \
        return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<(G), (D), (S), false, false, (S)>);

    LLAMINAR_FAST_IQC(12u, 26u, 19u)
    LLAMINAR_FAST_IQC(15u, 26u, 19u)
    LLAMINAR_FAST_IQC(15u, 4u, 19u)
    LLAMINAR_FAST_IQC(14u, 26u, 19u)
    LLAMINAR_FAST_IQC(24u, 24u, 19u)   LLAMINAR_FAST_IQC(24u, 24u, 24u)
    LLAMINAR_FAST_IQC(25u, 25u, 19u)   LLAMINAR_FAST_IQC(25u, 25u, 25u)
    LLAMINAR_FAST_IQC(26u, 26u, 19u)   LLAMINAR_FAST_IQC(26u, 26u, 26u)

#undef LLAMINAR_FAST_IQC
    return nullptr;
}

const void* fastFullNativeHCFFNShardIQcCompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    FastHCFFNCodebookKey k{};
    if (!decodeFastKeyFull(execution, k))
        return nullptr;

    if (k.gate_cb == 13u && k.up_cb == 15u && k.down_cb == 26u &&
        k.shared_gate_cb == 19u && k.shared_down_cb == 19u)
        return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<13u, 26u, 19u, false, true, 19u, 15u>);

    if (k.gate_cb != k.up_cb)
        return nullptr;

    if (k.shared_gate_cb == 8u && k.shared_down_cb == 19u)
    {
        if (k.gate_cb == 12u && k.down_cb == 26u)
            return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<12u, 26u, 8u, false, true, 19u>);
        if (k.gate_cb == 15u && k.down_cb == 26u)
            return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<15u, 26u, 8u, false, true, 19u>);
        if (k.gate_cb == 15u && k.down_cb == 4u)
            return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<15u, 4u, 8u, false, true, 19u>);
    }

    if (k.shared_gate_cb != k.shared_down_cb)
        return nullptr;

#define LLAMINAR_FAST_IQC_COMPACT(G, D, S) \
    if (k.gate_cb == (G) && k.down_cb == (D) && k.shared_gate_cb == (S)) \
        return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<(G), (D), (S), false, true, (S)>);

    LLAMINAR_FAST_IQC_COMPACT(12u, 26u, 19u)
    LLAMINAR_FAST_IQC_COMPACT(15u, 26u, 19u)
    LLAMINAR_FAST_IQC_COMPACT(15u, 4u, 19u)
    LLAMINAR_FAST_IQC_COMPACT(14u, 26u, 19u)
    LLAMINAR_FAST_IQC_COMPACT(24u, 24u, 19u)   LLAMINAR_FAST_IQC_COMPACT(24u, 24u, 24u)
    LLAMINAR_FAST_IQC_COMPACT(25u, 25u, 19u)   LLAMINAR_FAST_IQC_COMPACT(25u, 25u, 25u)
    LLAMINAR_FAST_IQC_COMPACT(26u, 26u, 19u)   LLAMINAR_FAST_IQC_COMPACT(26u, 26u, 26u)

#undef LLAMINAR_FAST_IQC_COMPACT
    return nullptr;
}

const void* fastMappedFFNSuffixShardIQcFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    FastHCFFNCodebookKey k{};
    if (!decodeFastKeyFull(execution, k))
        return nullptr;

    if (k.gate_cb == 13u && k.up_cb == 15u && k.down_cb == 26u &&
        k.shared_gate_cb == 19u && k.shared_down_cb == 19u)
        return reinterpret_cast<const void*>(&fastMappedFFNSuffixKernel<13u, 26u, 19u, false, 19u, 15u>);

    if (k.gate_cb != k.up_cb)
        return nullptr;

    if (k.shared_gate_cb == 8u && k.shared_down_cb == 19u)
    {
        if (k.gate_cb == 12u && k.down_cb == 26u)
            return reinterpret_cast<const void*>(&fastMappedFFNSuffixKernel<12u, 26u, 8u, false, 19u>);
        if (k.gate_cb == 15u && k.down_cb == 26u)
            return reinterpret_cast<const void*>(&fastMappedFFNSuffixKernel<15u, 26u, 8u, false, 19u>);
        if (k.gate_cb == 15u && k.down_cb == 4u)
            return reinterpret_cast<const void*>(&fastMappedFFNSuffixKernel<15u, 4u, 8u, false, 19u>);
    }

    if (k.shared_gate_cb != k.shared_down_cb)
        return nullptr;

#define LLAMINAR_FAST_MAPPED_IQC(G, D, S) \
    if (k.gate_cb == (G) && k.down_cb == (D) && k.shared_gate_cb == (S)) \
        return reinterpret_cast<const void*>(&fastMappedFFNSuffixKernel<(G), (D), (S), false, (S)>);

    LLAMINAR_FAST_MAPPED_IQC(12u, 26u, 19u)
    LLAMINAR_FAST_MAPPED_IQC(15u, 26u, 19u)
    LLAMINAR_FAST_MAPPED_IQC(15u, 4u, 19u)
    LLAMINAR_FAST_MAPPED_IQC(14u, 26u, 19u)
    LLAMINAR_FAST_MAPPED_IQC(24u, 24u, 19u)   LLAMINAR_FAST_MAPPED_IQC(24u, 24u, 24u)
    LLAMINAR_FAST_MAPPED_IQC(25u, 25u, 19u)   LLAMINAR_FAST_MAPPED_IQC(25u, 25u, 25u)
    LLAMINAR_FAST_MAPPED_IQC(26u, 26u, 19u)   LLAMINAR_FAST_MAPPED_IQC(26u, 26u, 26u)

#undef LLAMINAR_FAST_MAPPED_IQC
    return nullptr;
}

} // namespace llaminar2::rocm
