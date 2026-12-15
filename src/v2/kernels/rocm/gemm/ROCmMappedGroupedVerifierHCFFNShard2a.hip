/**
 * @file ROCmMappedGroupedVerifierHCFFNShard2a.hip
 * @brief Shard 2a specializations (Unsloth IQ1/IQ2/IQ3/IQ4 mixed tuples + split 13/15x26)
 *        for ROCm mapped Grouped Verifier (M=1..16) HC+FFN megakernel.
 */
#include "ROCmMappedGroupedVerifierHCFFNBody.hip.inc"

namespace llaminar2::rocm
{
    const void *fastMappedGroupedVerifierHCFFNShard2aFunction(
        const ResidentMoEFFNExecutionMasks &execution) noexcept
    {
        using namespace fast_full_hc_ffn;
        FastHCFFNCodebookKey k{};
        if (!decodeFastKeyFull(execution, k))
            return nullptr;

        if (k.gate_cb == 13u && k.up_cb == 15u && k.down_cb == 26u &&
            k.shared_gate_cb == 19u && k.shared_down_cb == 19u)
        {
            return reinterpret_cast<const void *>(
                &fastMappedGroupedVerifierHCFFNKernel<13u, 26u, 19u, false, 19u, 15u>);
        }

        if (k.gate_cb != k.up_cb || k.shared_down_cb != 19u)
            return nullptr;

#define LLAMINAR_FAST_MAPPED_GV_IQM(G, D, SG) \
    if (k.gate_cb == (G) && k.down_cb == (D) && k.shared_gate_cb == (SG)) \
        return reinterpret_cast<const void *>(&fastMappedGroupedVerifierHCFFNKernel<(G), (D), (SG), false, 19u>);

        LLAMINAR_FAST_MAPPED_GV_IQM(12u, 6u, 8u)    LLAMINAR_FAST_MAPPED_GV_IQM(12u, 6u, 19u)
        LLAMINAR_FAST_MAPPED_GV_IQM(24u, 6u, 8u)    LLAMINAR_FAST_MAPPED_GV_IQM(24u, 6u, 19u)
        LLAMINAR_FAST_MAPPED_GV_IQM(12u, 4u, 8u)    LLAMINAR_FAST_MAPPED_GV_IQM(12u, 4u, 19u)
        LLAMINAR_FAST_MAPPED_GV_IQM(24u, 4u, 8u)    LLAMINAR_FAST_MAPPED_GV_IQM(24u, 4u, 19u)
        LLAMINAR_FAST_MAPPED_GV_IQM(13u, 26u, 8u)   LLAMINAR_FAST_MAPPED_GV_IQM(13u, 26u, 19u)
        LLAMINAR_FAST_MAPPED_GV_IQM(13u, 4u, 8u)    LLAMINAR_FAST_MAPPED_GV_IQM(13u, 4u, 19u)
        LLAMINAR_FAST_MAPPED_GV_IQM(13u, 6u, 8u)    LLAMINAR_FAST_MAPPED_GV_IQM(13u, 6u, 19u)
        LLAMINAR_FAST_MAPPED_GV_IQM(11u, 5u, 19u)   LLAMINAR_FAST_MAPPED_GV_IQM(11u, 8u, 19u)
        LLAMINAR_FAST_MAPPED_GV_IQM(13u, 5u, 19u)   LLAMINAR_FAST_MAPPED_GV_IQM(13u, 8u, 19u)
        LLAMINAR_FAST_MAPPED_GV_IQM(12u, 26u, 8u)   LLAMINAR_FAST_MAPPED_GV_IQM(12u, 26u, 19u)
        LLAMINAR_FAST_MAPPED_GV_IQM(15u, 26u, 8u)   LLAMINAR_FAST_MAPPED_GV_IQM(15u, 26u, 19u)
        LLAMINAR_FAST_MAPPED_GV_IQM(15u, 4u, 8u)    LLAMINAR_FAST_MAPPED_GV_IQM(15u, 4u, 19u)
        LLAMINAR_FAST_MAPPED_GV_IQM(14u, 26u, 19u)

#undef LLAMINAR_FAST_MAPPED_GV_IQM
        return nullptr;
    }
} // namespace llaminar2::rocm
