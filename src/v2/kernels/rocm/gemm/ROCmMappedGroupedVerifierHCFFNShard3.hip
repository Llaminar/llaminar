/**
 * @file ROCmMappedGroupedVerifierHCFFNShard3.hip
 * @brief Isolated dynamic all-codebook compatibility fallback for ROCm mapped Grouped Verifier HC+FFN.
 */
#include "ROCmMappedGroupedVerifierHCFFNBody.hip.inc"

namespace llaminar2::rocm
{
    const void *fastMappedGroupedVerifierHCFFNCompatFunction(
        const ResidentMoEFFNExecutionMasks &execution) noexcept
    {
        using namespace fast_full_hc_ffn;
        if (execution.routed_gate != 0u && execution.routed_down != 0u &&
            execution.shared_gate != 0u && execution.shared_down != 0u)
        {
            return reinterpret_cast<const void *>(
                &fastMappedGroupedVerifierHCFFNKernel<
                    kFastDynamicCodebook, kFastDynamicCodebook, kFastDynamicCodebook, true>);
        }
        return nullptr;
    }

    bool isFastMappedGroupedVerifierHCFFNCompatFunction(const void *fn) noexcept
    {
        using namespace fast_full_hc_ffn;
        return fn != nullptr &&
               fn == reinterpret_cast<const void *>(
                         &fastMappedGroupedVerifierHCFFNKernel<
                             kFastDynamicCodebook, kFastDynamicCodebook, kFastDynamicCodebook, true>);
    }
} // namespace llaminar2::rocm
