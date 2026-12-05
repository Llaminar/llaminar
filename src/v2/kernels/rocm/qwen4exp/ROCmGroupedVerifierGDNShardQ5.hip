/** @file ROCmGroupedVerifierGDNShardQ5.hip — Q5_K fast specializations for grouped verifier GDN. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDNCommon.hip.inc"

namespace llaminar2::rocm::grouped_verifier_gdn::detail
{
    const void *getGDNVerifierKernelShardQ5(int qkv, int out) noexcept
    {
        if (qkv == 7 && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDNKernel<19, 7, 19>);
        if (qkv == 7 && out == 7)  return reinterpret_cast<const void *>(groupedVerifierGDNKernel<19, 7, 7>);
        if (qkv == 8 && out == 7)  return reinterpret_cast<const void *>(groupedVerifierGDNKernel<19, 8, 7>);
        if (qkv == 7 && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDNKernel<19, 7, 8>);
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_gdn::detail
