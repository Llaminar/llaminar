/** @file ROCmGroupedVerifierGDNShardQ8.hip — Q8_0/Q6_K (homogeneous and mixed Q8_0/Q6_K) fast 1024-thread specializations for grouped verifier GDN. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN1024Common.hip.inc"

namespace llaminar2::rocm::grouped_verifier_gdn::detail
{
    const void *getGDNVerifierKernelShardQ8(int qkv, int z, int out) noexcept
    {
        if (qkv == 19 && z == 19 && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 19, 19>);
        if (qkv == 8  && z == 8  && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 8, 19>);
        if (qkv == 8  && z == 8  && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 8, 8>);
        if (qkv == 19 && z == 19 && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 19, 8>);
        if (qkv == 19 && z == 8  && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDN1024Kernel<19, 19, 19, 8>);
        return nullptr;
    }

    const void *getGDNVerifierCompact8KernelShardQ8(int qkv, int z, int out) noexcept
    {
        if (qkv == 19 && z == 19 && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 19, 19>);
        if (qkv == 8  && z == 8  && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 8, 19>);
        if (qkv == 8  && z == 8  && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 8, 8>);
        if (qkv == 19 && z == 19 && out == 8)  return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 19, 8>);
        if (qkv == 19 && z == 8  && out == 19) return reinterpret_cast<const void *>(groupedVerifierGDNCompact8Kernel<19, 19, 19, 8>);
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

    const void *getGDNVerifierCompact8Q6KFastKernel(int out, bool ab_is_fp16) noexcept
    {
        if (out == 19)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<8, true, 8, 19>)
                : reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<8, false, 8, 19>);
        }
        if (out == 8)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<8, true, 8, 8>)
                : reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<8, false, 8, 8>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact8Q8Q6FastKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<19, true, 8, 19>)
            : reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<19, false, 8, 19>);
    }

    const void *getGDNVerifierCompact8Q8OutQ6FastKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<19, true, 19, 8>)
            : reinterpret_cast<const void *>(groupedVerifierGDNCompact8FastKernel<19, false, 19, 8>);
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

    const void *getGDNVerifierCompact16Q6KFastKernel(int out, bool ab_is_fp16) noexcept
    {
        if (out == 19)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<8, true, 8, 19>)
                : reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<8, false, 8, 19>);
        }
        if (out == 8)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<8, true, 8, 8>)
                : reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<8, false, 8, 8>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact16Q8Q6FastKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<19, true, 8, 19>)
            : reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<19, false, 8, 19>);
    }

    const void *getGDNVerifierCompact16Q8OutQ6FastKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<19, true, 19, 8>)
            : reinterpret_cast<const void *>(groupedVerifierGDNCompact16FastKernel<19, false, 19, 8>);
    }

    const void *getGDNVerifierCompact1Q8FastKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<19, true>)
            : reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<19, false>);
    }

    const void *getGDNVerifierCompact1Q8FastQ8ABKernel() noexcept
    {
        return reinterpret_cast<const void *>(
            groupedVerifierGDNCompact1FastKernel<19, false, 19, 19, GDNFastABMode::Q8_0>);
    }

    const void *getGDNVerifierCompact1Q6KFastKernel(int out, bool ab_is_fp16) noexcept
    {
        if (out == 19)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<8, true, 8, 19>)
                : reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<8, false, 8, 19>);
        }
        if (out == 8)
        {
            return ab_is_fp16
                ? reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<8, true, 8, 8>)
                : reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<8, false, 8, 8>);
        }
        return nullptr;
    }

    const void *getGDNVerifierCompact1Q8Q6FastKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<19, true, 8, 19>)
            : reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<19, false, 8, 19>);
    }

    const void *getGDNVerifierCompact1Q8OutQ6FastKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<19, true, 19, 8>)
            : reinterpret_cast<const void *>(groupedVerifierGDNCompact1FastKernel<19, false, 19, 8>);
    }

    const void *getGDNVerifierCompact1Q8Fast2048Kernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(
                  groupedVerifierGDNCompact1FastKernel<19, true, 19, 19, GDNFastABMode::FP16, 2048, 256, 8>)
            : reinterpret_cast<const void *>(
                  groupedVerifierGDNCompact1FastKernel<19, false, 19, 19, GDNFastABMode::FP32, 2048, 256, 8>);
    }

    const void *getGDNVerifierCompact1Q8FastQ8AB2048Kernel() noexcept
    {
        return reinterpret_cast<const void *>(
            groupedVerifierGDNCompact1FastKernel<19, false, 19, 19, GDNFastABMode::Q8_0, 2048, 256, 8, 4>);
    }

    const void *getGDNVerifierCompact1Q8FastQ8AB2048SingleKernel() noexcept
    {
        return reinterpret_cast<const void *>(
            groupedVerifierGDNCompact1FastKernel<19, false, 19, 19, GDNFastABMode::Q8_0, 2048, 256, 32, 16>);
    }

    const void *getGDNVerifierCompact1Q8Fast2048SingleKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(
                  groupedVerifierGDNCompact1FastKernel<19, true, 19, 19, GDNFastABMode::FP16, 2048, 256, 32, 16>)
            : reinterpret_cast<const void *>(
                  groupedVerifierGDNCompact1FastKernel<19, false, 19, 19, GDNFastABMode::FP32, 2048, 256, 32, 16>);
    }

    const void *getGDNVerifierCompact8Q8Fast2048Kernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(
                  groupedVerifierGDNCompact8Fast2048Kernel<19, true, 19, 19, GDNFastABMode::FP16>)
            : reinterpret_cast<const void *>(
                  groupedVerifierGDNCompact8Fast2048Kernel<19, false, 19, 19, GDNFastABMode::FP32>);
    }

    const void *getGDNVerifierCompact8Q8FastQ8AB2048Kernel() noexcept
    {
        return reinterpret_cast<const void *>(
            groupedVerifierGDNCompact8Fast2048Kernel<19, false, 19, 19, GDNFastABMode::Q8_0>);
    }

    const void *getGDNVerifierCompact8Q8Fast2048SingleKernel(bool ab_is_fp16) noexcept
    {
        return ab_is_fp16
            ? reinterpret_cast<const void *>(
                  groupedVerifierGDNCompact8Fast2048Kernel<19, true, 19, 19, GDNFastABMode::FP16, 32, 16>)
            : reinterpret_cast<const void *>(
                  groupedVerifierGDNCompact8Fast2048Kernel<19, false, 19, 19, GDNFastABMode::FP32, 32, 16>);
    }

    const void *getGDNVerifierCompact8Q8FastQ8AB2048SingleKernel() noexcept
    {
        return reinterpret_cast<const void *>(
            groupedVerifierGDNCompact8Fast2048Kernel<19, false, 19, 19, GDNFastABMode::Q8_0, 32, 16>);
    }
} // namespace llaminar2::rocm::grouped_verifier_gdn::detail
