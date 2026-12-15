/** @file ROCmGroupedVerifierGDNShardQ4.hip — Q4_K fast 1024-thread specializations for grouped verifier GDN. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN1024Common.hip.inc"

namespace llaminar2::rocm::grouped_verifier_gdn::detail
{
    const void *getGDNVerifierKernelShardQ4(int qkv, int out) noexcept
    {
        if (qkv == 5 && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 5, 19>);
        if (qkv == 5 && out == 5)  return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 5, 5>);
        if (qkv == 5 && out == 7)  return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 5, 7>);
        if (qkv == 5 && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 5, 8>);
        return nullptr;
    }

    const void *getGDNVerifierCompact8KernelShardQ4(int qkv, int out) noexcept
    {
        if (qkv == 5 && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 5, 19>);
        if (qkv == 5 && out == 5)  return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 5, 5>);
        if (qkv == 5 && out == 7)  return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 5, 7>);
        if (qkv == 5 && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 5, 8>);
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_gdn::detail
