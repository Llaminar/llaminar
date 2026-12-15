/**
 * @file ROCmFastFullNativeHCFFNShard2.hip
 * @brief Shard 2 of fast full native HC/FFN megakernel: homogeneous IQ-grid codebooks
 *        (IQ1/IQ2/IQ3) plus the explicitly guarded slow compatibility-layer dynamic entry.
 */
#include "ROCmFastFullNativeHCFFNBody.hip.inc"

namespace llaminar2::rocm {

const void* fastFullNativeHCFFNShard2Function(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    std::uint8_t g = 0u, d = 0u, s = 0u;
    bool exp = false;
    if (!decodeFastKey(execution, g, d, s, exp) || exp)
        return nullptr;

#define LLAMINAR_FAST_IQ(G, D, S) \
    if (g == (G) && d == (D) && s == (S)) \
        return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<(G), (D), (S), false, false>);

    // Homogeneous across all 7 IQ-grid codebooks (both Shared=Q8_0 and Shared=CB).
    LLAMINAR_FAST_IQ(11u, 11u, 19u) LLAMINAR_FAST_IQ(11u, 11u, 11u)
    LLAMINAR_FAST_IQ(12u, 12u, 19u) LLAMINAR_FAST_IQ(12u, 12u, 12u)
    LLAMINAR_FAST_IQ(13u, 13u, 19u) LLAMINAR_FAST_IQ(13u, 13u, 13u)
    LLAMINAR_FAST_IQ(14u, 14u, 19u) LLAMINAR_FAST_IQ(14u, 14u, 14u)
    LLAMINAR_FAST_IQ(15u, 15u, 19u) LLAMINAR_FAST_IQ(15u, 15u, 15u)
    LLAMINAR_FAST_IQ(16u, 16u, 19u) LLAMINAR_FAST_IQ(16u, 16u, 16u)
    LLAMINAR_FAST_IQ(17u, 17u, 19u) LLAMINAR_FAST_IQ(17u, 17u, 17u)

#undef LLAMINAR_FAST_IQ
    return nullptr;
}

const void* fastFullNativeHCFFNShard2CompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    std::uint8_t g = 0u, d = 0u, s = 0u;
    bool exp = false;
    if (!decodeFastKey(execution, g, d, s, exp) || exp)
        return nullptr;

#define LLAMINAR_FAST_IQ_COMPACT(G, D, S) \
    if (g == (G) && d == (D) && s == (S)) \
        return reinterpret_cast<const void*>(&fastFullNativeHCFFNKernel<(G), (D), (S), false, true>);

    LLAMINAR_FAST_IQ_COMPACT(11u, 11u, 19u) LLAMINAR_FAST_IQ_COMPACT(11u, 11u, 11u)
    LLAMINAR_FAST_IQ_COMPACT(12u, 12u, 19u) LLAMINAR_FAST_IQ_COMPACT(12u, 12u, 12u)
    LLAMINAR_FAST_IQ_COMPACT(13u, 13u, 19u) LLAMINAR_FAST_IQ_COMPACT(13u, 13u, 13u)
    LLAMINAR_FAST_IQ_COMPACT(14u, 14u, 19u) LLAMINAR_FAST_IQ_COMPACT(14u, 14u, 14u)
    LLAMINAR_FAST_IQ_COMPACT(15u, 15u, 19u) LLAMINAR_FAST_IQ_COMPACT(15u, 15u, 15u)
    LLAMINAR_FAST_IQ_COMPACT(16u, 16u, 19u) LLAMINAR_FAST_IQ_COMPACT(16u, 16u, 16u)
    LLAMINAR_FAST_IQ_COMPACT(17u, 17u, 19u) LLAMINAR_FAST_IQ_COMPACT(17u, 17u, 17u)

#undef LLAMINAR_FAST_IQ_COMPACT
    return nullptr;
}

const void* fastMappedFFNSuffixShard2Function(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    std::uint8_t g = 0u, d = 0u, s = 0u;
    bool exp = false;
    if (!decodeFastKey(execution, g, d, s, exp) || exp)
        return nullptr;

#define LLAMINAR_FAST_MAPPED_IQ(G, D, S) \
    if (g == (G) && d == (D) && s == (S)) \
        return reinterpret_cast<const void*>(&fastMappedFFNSuffixKernel<(G), (D), (S), false>);

    LLAMINAR_FAST_MAPPED_IQ(11u, 11u, 19u) LLAMINAR_FAST_MAPPED_IQ(11u, 11u, 11u)
    LLAMINAR_FAST_MAPPED_IQ(12u, 12u, 19u) LLAMINAR_FAST_MAPPED_IQ(12u, 12u, 12u)
    LLAMINAR_FAST_MAPPED_IQ(13u, 13u, 19u) LLAMINAR_FAST_MAPPED_IQ(13u, 13u, 13u)
    LLAMINAR_FAST_MAPPED_IQ(14u, 14u, 19u) LLAMINAR_FAST_MAPPED_IQ(14u, 14u, 14u)
    LLAMINAR_FAST_MAPPED_IQ(15u, 15u, 19u) LLAMINAR_FAST_MAPPED_IQ(15u, 15u, 15u)
    LLAMINAR_FAST_MAPPED_IQ(16u, 16u, 19u) LLAMINAR_FAST_MAPPED_IQ(16u, 16u, 16u)
    LLAMINAR_FAST_MAPPED_IQ(17u, 17u, 19u) LLAMINAR_FAST_MAPPED_IQ(17u, 17u, 17u)

#undef LLAMINAR_FAST_MAPPED_IQ
    return nullptr;
}

const void* fastFullNativeHCFFNCompatFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    if (execution.routed_gate != 0u && execution.routed_down != 0u &&
        execution.shared_gate != 0u && execution.shared_down != 0u) {
        return reinterpret_cast<const void*>(
            &fastFullNativeHCFFNKernel<kFastDynamicCodebook, kFastDynamicCodebook, kFastDynamicCodebook, true, false>);
    }
    return nullptr;
}

const void* fastFullNativeHCFFNCompatCompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    if (execution.routed_gate != 0u && execution.routed_down != 0u &&
        execution.shared_gate != 0u && execution.shared_down != 0u) {
        return reinterpret_cast<const void*>(
            &fastFullNativeHCFFNKernel<kFastDynamicCodebook, kFastDynamicCodebook, kFastDynamicCodebook, true, true>);
    }
    return nullptr;
}

const void* fastMappedFFNSuffixCompatFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    using namespace fast_full_hc_ffn;
    if (execution.routed_gate != 0u && execution.routed_down != 0u &&
        execution.shared_gate != 0u && execution.shared_down != 0u) {
        return reinterpret_cast<const void*>(
            &fastMappedFFNSuffixKernel<kFastDynamicCodebook, kFastDynamicCodebook, kFastDynamicCodebook, true>);
    }
    return nullptr;
}

bool isFastFullNativeHCFFNCompatFunction(const void* fn) noexcept
{
    using namespace fast_full_hc_ffn;
    return fn != nullptr && (
        fn == reinterpret_cast<const void*>(
            &fastFullNativeHCFFNKernel<kFastDynamicCodebook, kFastDynamicCodebook, kFastDynamicCodebook, true, false>) ||
        fn == reinterpret_cast<const void*>(
            &fastFullNativeHCFFNKernel<kFastDynamicCodebook, kFastDynamicCodebook, kFastDynamicCodebook, true, true>));
}

bool isFastMappedFFNSuffixCompatFunction(const void* fn) noexcept
{
    using namespace fast_full_hc_ffn;
    return fn != nullptr &&
        fn == reinterpret_cast<const void*>(
            &fastMappedFFNSuffixKernel<kFastDynamicCodebook, kFastDynamicCodebook, kFastDynamicCodebook, true>);
}

} // namespace llaminar2::rocm
