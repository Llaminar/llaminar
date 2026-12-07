/** @file ROCmGroupedVerifierQSAShardFast.hip — Fast 1024-thread codebook specializations for grouped verifier QSA. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA1024Common.hip.inc"

namespace llaminar2::rocm::grouped_verifier_qsa::detail
{
    const void *getQSAPreVerifierKernelFast(int qkv) noexcept
    {
        if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 19>);
        if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 8>);
        if (qkv == 7)  return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 7>);
        if (qkv == 5)  return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 5>);
        return nullptr;
    }

    const void *getQSAPostVerifierKernelFast(int wo) noexcept
    {
        if (wo == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPost1024Kernel<19>);
        if (wo == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPost1024Kernel<8>);
        if (wo == 7)  return reinterpret_cast<const void *>(groupedVerifierQSAPost1024Kernel<7>);
        if (wo == 5)  return reinterpret_cast<const void *>(groupedVerifierQSAPost1024Kernel<5>);
        return nullptr;
    }

    const void *getQSAPreVerifierCompact8KernelFast(int qkv) noexcept
    {
        if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact8Kernel<19, 19>);
        if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact8Kernel<19, 8>);
        if (qkv == 7)  return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact8Kernel<19, 7>);
        if (qkv == 5)  return reinterpret_cast<const void *>(groupedVerifierQSAPreCompact8Kernel<19, 5>);
        return nullptr;
    }

    const void *getQSAPostVerifierCompact8KernelFast(int wo) noexcept
    {
        if (wo == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact8Kernel<19>);
        if (wo == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact8Kernel<8>);
        if (wo == 7)  return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact8Kernel<7>);
        if (wo == 5)  return reinterpret_cast<const void *>(groupedVerifierQSAPostCompact8Kernel<5>);
        return nullptr;
    }

    const void *getDenseFAM1PreVerifierKernelFast() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierDenseFAM1Kernel);
    }

    const void *getDenseFAM1PostVerifierKernelFast() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierDenseFAPostM1Kernel);
    }
} // namespace llaminar2::rocm::grouped_verifier_qsa::detail
