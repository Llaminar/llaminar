/**
 * @file ROCmMappedGroupedVerifierHCFFNShard2b.hip
 * @brief Shard 2b specializations (homogeneous IQ1/IQ2/IQ3/IQ4_XS/MXFP4/Q2_0)
 *        for ROCm mapped Grouped Verifier (M=1..16) HC+FFN megakernel.
 */
#include "ROCmMappedGroupedVerifierHCFFNBody.hip.inc"

namespace llaminar2::rocm
{
    const void *fastMappedGroupedVerifierHCFFNShard2bFunction(
        const ResidentMoEFFNExecutionMasks &execution) noexcept
    {
        using namespace fast_full_hc_ffn;
        std::uint8_t g = 0u, d = 0u, s = 0u;
        bool exp = false;
        if (!decodeFastKey(execution, g, d, s, exp) || exp)
            return nullptr;

#define LLAMINAR_FAST_MAPPED_GV_IQH(G, D, S) \
    if (g == (G) && d == (D) && s == (S)) \
        return reinterpret_cast<const void *>(&fastMappedGroupedVerifierHCFFNKernel<(G), (D), (S), false>);

        LLAMINAR_FAST_MAPPED_GV_IQH(11u, 11u, 19u) LLAMINAR_FAST_MAPPED_GV_IQH(11u, 11u, 11u)
        LLAMINAR_FAST_MAPPED_GV_IQH(12u, 12u, 19u) LLAMINAR_FAST_MAPPED_GV_IQH(12u, 12u, 12u)
        LLAMINAR_FAST_MAPPED_GV_IQH(13u, 13u, 19u) LLAMINAR_FAST_MAPPED_GV_IQH(13u, 13u, 13u)
        LLAMINAR_FAST_MAPPED_GV_IQH(14u, 14u, 19u) LLAMINAR_FAST_MAPPED_GV_IQH(14u, 14u, 14u)
        LLAMINAR_FAST_MAPPED_GV_IQH(15u, 15u, 19u) LLAMINAR_FAST_MAPPED_GV_IQH(15u, 15u, 15u)
        LLAMINAR_FAST_MAPPED_GV_IQH(16u, 16u, 19u) LLAMINAR_FAST_MAPPED_GV_IQH(16u, 16u, 16u)
        LLAMINAR_FAST_MAPPED_GV_IQH(17u, 17u, 19u) LLAMINAR_FAST_MAPPED_GV_IQH(17u, 17u, 17u)
        LLAMINAR_FAST_MAPPED_GV_IQH(24u, 24u, 19u) LLAMINAR_FAST_MAPPED_GV_IQH(24u, 24u, 24u)
        LLAMINAR_FAST_MAPPED_GV_IQH(25u, 25u, 19u) LLAMINAR_FAST_MAPPED_GV_IQH(25u, 25u, 25u)
        LLAMINAR_FAST_MAPPED_GV_IQH(26u, 26u, 19u) LLAMINAR_FAST_MAPPED_GV_IQH(26u, 26u, 26u)

#undef LLAMINAR_FAST_MAPPED_GV_IQH
        return nullptr;
    }
} // namespace llaminar2::rocm
