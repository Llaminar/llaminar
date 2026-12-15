/**
 * @file ROCmMappedGroupedVerifierHCFFNShard1.hip
 * @brief Shard 1 specializations (legacy & Q2_K/Q3_K/IQ4_NL/IQ4_XS mixed tuples)
 *        for ROCm mapped Grouped Verifier (M=1..16) HC+FFN megakernel.
 */
#include "ROCmMappedGroupedVerifierHCFFNBody.hip.inc"

namespace llaminar2::rocm
{
    const void *fastMappedGroupedVerifierHCFFNShard1Function(
        const ResidentMoEFFNExecutionMasks &execution) noexcept
    {
        using namespace fast_full_hc_ffn;
        std::uint8_t g = 0u, d = 0u, s = 0u;
        bool exp = false;
        if (!decodeFastKey(execution, g, d, s, exp) || exp)
            return nullptr;

#define LLAMINAR_FAST_MAPPED_GV_S1(G, D, S) \
    if (g == (G) && d == (D) && s == (S)) \
        return reinterpret_cast<const void *>(&fastMappedGroupedVerifierHCFFNKernel<(G), (D), (S), false>);

        LLAMINAR_FAST_MAPPED_GV_S1(0u, 0u, 19u)    LLAMINAR_FAST_MAPPED_GV_S1(0u, 0u, 0u)
        LLAMINAR_FAST_MAPPED_GV_S1(4u, 4u, 19u)    LLAMINAR_FAST_MAPPED_GV_S1(4u, 4u, 4u)
        LLAMINAR_FAST_MAPPED_GV_S1(6u, 6u, 19u)    LLAMINAR_FAST_MAPPED_GV_S1(6u, 6u, 6u)
        LLAMINAR_FAST_MAPPED_GV_S1(9u, 9u, 19u)    LLAMINAR_FAST_MAPPED_GV_S1(9u, 9u, 9u)
        LLAMINAR_FAST_MAPPED_GV_S1(10u, 10u, 19u)  LLAMINAR_FAST_MAPPED_GV_S1(10u, 10u, 10u)
        LLAMINAR_FAST_MAPPED_GV_S1(9u, 5u, 19u)
        LLAMINAR_FAST_MAPPED_GV_S1(9u, 7u, 19u)
        LLAMINAR_FAST_MAPPED_GV_S1(9u, 8u, 19u)
        LLAMINAR_FAST_MAPPED_GV_S1(10u, 5u, 19u)
        LLAMINAR_FAST_MAPPED_GV_S1(10u, 8u, 19u)
        LLAMINAR_FAST_MAPPED_GV_S1(4u, 7u, 19u)
        LLAMINAR_FAST_MAPPED_GV_S1(4u, 8u, 19u)
        LLAMINAR_FAST_MAPPED_GV_S1(4u, 19u, 19u)
        LLAMINAR_FAST_MAPPED_GV_S1(24u, 7u, 19u)
        LLAMINAR_FAST_MAPPED_GV_S1(24u, 8u, 19u)
        LLAMINAR_FAST_MAPPED_GV_S1(24u, 19u, 19u)

#undef LLAMINAR_FAST_MAPPED_GV_S1
        return nullptr;
    }
} // namespace llaminar2::rocm
