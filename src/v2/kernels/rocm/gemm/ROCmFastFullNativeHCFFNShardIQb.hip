/**
 * @file ROCmFastFullNativeHCFFNShardIQb.hip
 * @brief Shard IQb of fast full native HC/FFN megakernel: Unsloth IQ2_S & IQ3_S mixed routed
 *        tuples paired with Q6_K/Q8_0 and Q8_0/Q8_0 shared experts.
 */
#include "ROCmFastFullNativeHCFFNBody.hip.inc"

namespace llaminar2::rocm {

const void* fastFullNativeHCFFNShardIQbFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    FastHCFFNCodebookKey k{};
    if (!decodeFastKeyFull(execution, k) || k.gate_cb != k.up_cb || k.shared_down_cb != 19u)
        return nullptr;

#define LLAMINAR_FAST_IQB(G, D, SG) \
    if (k.gate_cb == (G) && k.down_cb == (D) && k.shared_gate_cb == (SG)) \
        return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<(G), (D), (SG), false, false, 19u>);

    LLAMINAR_FAST_IQB(13u, 26u, 8u)   LLAMINAR_FAST_IQB(13u, 26u, 19u)
    LLAMINAR_FAST_IQB(13u, 4u, 8u)    LLAMINAR_FAST_IQB(13u, 4u, 19u)
    LLAMINAR_FAST_IQB(13u, 6u, 8u)    LLAMINAR_FAST_IQB(13u, 6u, 19u)
    LLAMINAR_FAST_IQB(11u, 5u, 19u)   LLAMINAR_FAST_IQB(11u, 8u, 19u)
    LLAMINAR_FAST_IQB(13u, 5u, 19u)   LLAMINAR_FAST_IQB(13u, 8u, 19u)

#undef LLAMINAR_FAST_IQB
    return nullptr;
}

const void* fastFullNativeHCFFNShardIQbCompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    FastHCFFNCodebookKey k{};
    if (!decodeFastKeyFull(execution, k) || k.gate_cb != k.up_cb || k.shared_down_cb != 19u)
        return nullptr;

#define LLAMINAR_FAST_IQB_COMPACT(G, D, SG) \
    if (k.gate_cb == (G) && k.down_cb == (D) && k.shared_gate_cb == (SG)) \
        return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<(G), (D), (SG), false, true, 19u>);

    LLAMINAR_FAST_IQB_COMPACT(13u, 26u, 8u)   LLAMINAR_FAST_IQB_COMPACT(13u, 26u, 19u)
    LLAMINAR_FAST_IQB_COMPACT(13u, 4u, 8u)    LLAMINAR_FAST_IQB_COMPACT(13u, 4u, 19u)
    LLAMINAR_FAST_IQB_COMPACT(13u, 6u, 8u)    LLAMINAR_FAST_IQB_COMPACT(13u, 6u, 19u)
    LLAMINAR_FAST_IQB_COMPACT(11u, 5u, 19u)   LLAMINAR_FAST_IQB_COMPACT(11u, 8u, 19u)
    LLAMINAR_FAST_IQB_COMPACT(13u, 5u, 19u)   LLAMINAR_FAST_IQB_COMPACT(13u, 8u, 19u)

#undef LLAMINAR_FAST_IQB_COMPACT
    return nullptr;
}

const void* fastMappedFFNSuffixShardIQbFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    FastHCFFNCodebookKey k{};
    if (!decodeFastKeyFull(execution, k) || k.gate_cb != k.up_cb || k.shared_down_cb != 19u)
        return nullptr;

#define LLAMINAR_FAST_MAPPED_IQB(G, D, SG) \
    if (k.gate_cb == (G) && k.down_cb == (D) && k.shared_gate_cb == (SG)) \
        return reinterpret_cast<const void*>(&fastMappedFFNSuffixKernel<(G), (D), (SG), false, 19u>);

    LLAMINAR_FAST_MAPPED_IQB(13u, 26u, 8u)   LLAMINAR_FAST_MAPPED_IQB(13u, 26u, 19u)
    LLAMINAR_FAST_MAPPED_IQB(13u, 4u, 8u)    LLAMINAR_FAST_MAPPED_IQB(13u, 4u, 19u)
    LLAMINAR_FAST_MAPPED_IQB(13u, 6u, 8u)    LLAMINAR_FAST_MAPPED_IQB(13u, 6u, 19u)
    LLAMINAR_FAST_MAPPED_IQB(11u, 5u, 19u)   LLAMINAR_FAST_MAPPED_IQB(11u, 8u, 19u)
    LLAMINAR_FAST_MAPPED_IQB(13u, 5u, 19u)   LLAMINAR_FAST_MAPPED_IQB(13u, 8u, 19u)

#undef LLAMINAR_FAST_MAPPED_IQB
    return nullptr;
}

} // namespace llaminar2::rocm
