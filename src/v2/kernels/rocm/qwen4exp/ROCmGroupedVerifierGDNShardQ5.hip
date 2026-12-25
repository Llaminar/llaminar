/** @file ROCmGroupedVerifierGDNShardQ5.hip — Q5_K (homogeneous and mixed Q5_K/Q6_K) fast 1024-thread specializations for grouped verifier GDN. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN1024Common.hip.inc"

namespace llaminar2::rocm::grouped_verifier_gdn::detail
{
    const void *getGDNVerifierKernelShardQ5(int qkv, int z, int out) noexcept
    {
        if (qkv == 7 && z == 7 && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 7, 19>);
        if (qkv == 7 && z == 7 && out == 7)  return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 7, 7>);
        if (qkv == 8 && z == 8 && out == 7)  return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 8, 7>);
        if (qkv == 7 && z == 7 && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 7, 8>);
        if (qkv == 7 && z == 8 && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 7, 19, 8>);
        if (qkv == 7 && z == 8 && out == 7)  return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 7, 7, 8>);
        return nullptr;
    }

    const void *getGDNVerifierCompact8KernelShardQ5(int qkv, int z, int out) noexcept
    {
        if (qkv == 7 && z == 7 && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 7, 19>);
        if (qkv == 7 && z == 7 && out == 7)  return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 7, 7>);
        if (qkv == 8 && z == 8 && out == 7)  return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 8, 7>);
        if (qkv == 7 && z == 7 && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 7, 8>);
        if (qkv == 7 && z == 8 && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 7, 19, 8>);
        if (qkv == 7 && z == 8 && out == 7)  return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 7, 7, 8>);
        return nullptr;
    }

    const void *getGDNVerifierCompact8Q5Q6FastKernel(int out, bool ab_is_fp16) noexcept
    {
        if (out == 19)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<7, true, 8, 19>)
                : reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<7, false, 8, 19>);
        }
        if (out == 7)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<7, true, 8, 7>)
                : reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<7, false, 8, 7>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact16Q5Q6FastKernel(int out, bool ab_is_fp16) noexcept
    {
        if (out == 19)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<7, true, 8, 19>)
                : reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<7, false, 8, 19>);
        }
        if (out == 7)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<7, true, 8, 7>)
                : reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<7, false, 8, 7>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact1Q5Q6FastKernel(int out, bool ab_is_fp16) noexcept
    {
        if (out == 19)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<7, true, 8, 19>)
                : reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<7, false, 8, 19>);
        }
        if (out == 7)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<7, true, 8, 7>)
                : reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<7, false, 8, 7>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact1Q6KFast2048Kernel(int out, bool ab_is_fp16) noexcept
    {
        if (out == 19)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(
                      groupedVerifierGDNCompact1FastKernel<8, true, 8, 19, GDNFastABMode::FP16, 2048, 256, 8, 4>)
                : reinterpret_cast<const void *>(
                      groupedVerifierGDNCompact1FastKernel<8, false, 8, 19, GDNFastABMode::FP32, 2048, 256, 8, 4>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact1Q6KFastQ8AB2048Kernel(int out) noexcept
    {
        if (out == 19)
        {
            return reinterpret_cast<const void *>(
                groupedVerifierGDNCompact1FastKernel<8, false, 8, 19, GDNFastABMode::Q8_0, 2048, 256, 8, 4>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact1Q6KFast2048SingleKernel(int out, bool ab_is_fp16) noexcept
    {
        if (out == 19)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(
                      groupedVerifierGDNCompact1FastKernel<8, true, 8, 19, GDNFastABMode::FP16, 2048, 256, 32, 16>)
                : reinterpret_cast<const void *>(
                      groupedVerifierGDNCompact1FastKernel<8, false, 8, 19, GDNFastABMode::FP32, 2048, 256, 32, 16>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact1Q6KFastQ8AB2048SingleKernel(int out) noexcept
    {
        if (out == 19)
        {
            return reinterpret_cast<const void *>(
                groupedVerifierGDNCompact1FastKernel<8, false, 8, 19, GDNFastABMode::Q8_0, 2048, 256, 32, 16>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact8Q6KFast2048Kernel(int out, bool ab_is_fp16) noexcept
    {
        if (out == 19)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(
                      groupedVerifierGDNCompact8Fast2048Kernel<8, true, 8, 19, GDNFastABMode::FP16>)
                : reinterpret_cast<const void *>(
                      groupedVerifierGDNCompact8Fast2048Kernel<8, false, 8, 19, GDNFastABMode::FP32>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact8Q6KFastQ8AB2048Kernel(int out) noexcept
    {
        if (out == 19)
        {
            return reinterpret_cast<const void *>(
                groupedVerifierGDNCompact8Fast2048Kernel<8, false, 8, 19, GDNFastABMode::Q8_0>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact8Q6KFast2048SingleKernel(int out, bool ab_is_fp16) noexcept
    {
        if (out == 19)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(
                      groupedVerifierGDNCompact8Fast2048Kernel<8, true, 8, 19, GDNFastABMode::FP16, 32, 16>)
                : reinterpret_cast<const void *>(
                      groupedVerifierGDNCompact8Fast2048Kernel<8, false, 8, 19, GDNFastABMode::FP32, 32, 16>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact8Q6KFastQ8AB2048SingleKernel(int out) noexcept
    {
        if (out == 19)
        {
            return reinterpret_cast<const void *>(
                groupedVerifierGDNCompact8Fast2048Kernel<8, false, 8, 19, GDNFastABMode::Q8_0, 32, 16>);
        }
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_gdn::detail
