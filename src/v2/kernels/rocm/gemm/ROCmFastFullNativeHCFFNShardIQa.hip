/**
 * @file ROCmFastFullNativeHCFFNShardIQa.hip
 * @brief Shard IQa of fast full native HC/FFN megakernel: Unsloth IQ3_XXS & IQ4_XS mixed
 *        routed tuples paired with both Q6_K/Q8_0 and Q8_0/Q8_0 shared experts.
 */
#include "ROCmFastFullNativeHCFFNBody.hip.inc"

namespace llaminar2::rocm {

const void* fastFullNativeHCFFNShardIQaFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    FastHCFFNCodebookKey k{};
    if (!decodeFastKeyFull(execution, k) || k.gate_cb != k.up_cb || k.shared_down_cb != 19u)
        return nullptr;

#define LLAMINAR_FAST_IQA(G, D, SG) \
    if (k.gate_cb == (G) && k.down_cb == (D) && k.shared_gate_cb == (SG)) \
        return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<(G), (D), (SG), false, false, 19u>);

    LLAMINAR_FAST_IQA(12u, 6u, 8u)   LLAMINAR_FAST_IQA(12u, 6u, 19u)
    LLAMINAR_FAST_IQA(24u, 6u, 8u)   LLAMINAR_FAST_IQA(24u, 6u, 19u)
    LLAMINAR_FAST_IQA(12u, 4u, 8u)   LLAMINAR_FAST_IQA(12u, 4u, 19u)
    LLAMINAR_FAST_IQA(24u, 4u, 8u)   LLAMINAR_FAST_IQA(24u, 4u, 19u)

#undef LLAMINAR_FAST_IQA
    return nullptr;
}

const void* fastFullNativeHCFFNShardIQaCompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    FastHCFFNCodebookKey k{};
    if (!decodeFastKeyFull(execution, k) || k.gate_cb != k.up_cb || k.shared_down_cb != 19u)
        return nullptr;

#define LLAMINAR_FAST_IQA_COMPACT(G, D, SG) \
    if (k.gate_cb == (G) && k.down_cb == (D) && k.shared_gate_cb == (SG)) \
        return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<(G), (D), (SG), false, true, 19u>);

    LLAMINAR_FAST_IQA_COMPACT(12u, 6u, 8u)   LLAMINAR_FAST_IQA_COMPACT(12u, 6u, 19u)
    LLAMINAR_FAST_IQA_COMPACT(24u, 6u, 8u)   LLAMINAR_FAST_IQA_COMPACT(24u, 6u, 19u)
    LLAMINAR_FAST_IQA_COMPACT(12u, 4u, 8u)   LLAMINAR_FAST_IQA_COMPACT(12u, 4u, 19u)
    LLAMINAR_FAST_IQA_COMPACT(24u, 4u, 8u)   LLAMINAR_FAST_IQA_COMPACT(24u, 4u, 19u)

#undef LLAMINAR_FAST_IQA_COMPACT
    return nullptr;
}

const void* fastMappedFFNSuffixShardIQaFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    FastHCFFNCodebookKey k{};
    if (!decodeFastKeyFull(execution, k) || k.gate_cb != k.up_cb || k.shared_down_cb != 19u)
        return nullptr;

#define LLAMINAR_FAST_MAPPED_IQA(G, D, SG) \
    if (k.gate_cb == (G) && k.down_cb == (D) && k.shared_gate_cb == (SG)) \
        return reinterpret_cast<const void*>(&fastMappedFFNSuffixKernel<(G), (D), (SG), false, 19u>);

    LLAMINAR_FAST_MAPPED_IQA(12u, 6u, 8u)   LLAMINAR_FAST_MAPPED_IQA(12u, 6u, 19u)
    LLAMINAR_FAST_MAPPED_IQA(24u, 6u, 8u)   LLAMINAR_FAST_MAPPED_IQA(24u, 6u, 19u)
    LLAMINAR_FAST_MAPPED_IQA(12u, 4u, 8u)   LLAMINAR_FAST_MAPPED_IQA(12u, 4u, 19u)
    LLAMINAR_FAST_MAPPED_IQA(24u, 4u, 8u)   LLAMINAR_FAST_MAPPED_IQA(24u, 4u, 19u)

#undef LLAMINAR_FAST_MAPPED_IQA
    return nullptr;
}

} // namespace llaminar2::rocm
