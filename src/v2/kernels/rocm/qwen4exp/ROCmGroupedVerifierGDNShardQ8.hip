/** @file ROCmGroupedVerifierGDNShardQ8.hip — Q8_0/Q6_K fast 1024-thread specializations for grouped verifier GDN. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN1024Common.hip.inc"

namespace llaminar2::rocm::grouped_verifier_gdn::detail
{
    const void *getGDNVerifierKernelShardQ8(int qkv, int out) noexcept
    {
        if (qkv == 19 && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 19, 19>);
        if (qkv == 8  && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 8, 19>);
        if (qkv == 8  && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 8, 8>);
        if (qkv == 19 && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 19, 8>);
        return nullptr;
    }

    const void *getGDNVerifierCompact8KernelShardQ8(int qkv, int out) noexcept
    {
        if (qkv == 19 && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 19, 19>);
        if (qkv == 8  && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 8, 19>);
        if (qkv == 8  && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 8, 8>);
        if (qkv == 19 && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 19, 8>);
        return nullptr;
    }

    const void *getGDNVerifierCompact8Q8FastKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<19, true>)
            : reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<19, false>);
    }

    const void *getGDNVerifierCompact8Q8FastQ8ABKernel() noexcept
    {
        return reinterpret_cast<const void *>(
            groupedVerifierGDNCompact8FastKernel<19, false, 19, 19, GDNFastABMode::Q8_0>);
    }

    const void *getGDNVerifierCompact8Q6KFastKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<8, true>)
            : reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<8, false>);
    }

    const void *getGDNVerifierCompact16Q8FastKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<19, true>)
            : reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<19, false>);
    }

    const void *getGDNVerifierCompact16Q8FastQ8ABKernel() noexcept
    {
        return reinterpret_cast<const void *>(
            groupedVerifierGDNCompact16FastKernel<19, false, 19, 19, GDNFastABMode::Q8_0>);
    }

    const void *getGDNVerifierCompact16Q6KFastKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<8, true>)
            : reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<8, false>);
    }
} // namespace llaminar2::rocm::grouped_verifier_gdn::detail
