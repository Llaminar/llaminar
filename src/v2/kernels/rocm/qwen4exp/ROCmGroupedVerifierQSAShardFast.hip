/** @file ROCmGroupedVerifierQSAShardFast.hip — Fast codebook specializations for grouped verifier QSA. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSACommon.hip.inc"

namespace llaminar2::rocm::grouped_verifier_qsa::detail
{
    const void *getQSAPreVerifierKernelFast(int qkv) noexcept
    {
        if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPreKernel<19, 19>);
        if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPreKernel<19, 8>);
        if (qkv == 7)  return reinterpret_cast<const void *>(groupedVerifierQSAPreKernel<19, 7>);
        if (qkv == 5)  return reinterpret_cast<const void *>(groupedVerifierQSAPreKernel<19, 5>);
        return nullptr;
    }

    const void *getQSAPostVerifierKernelFast(int wo) noexcept
    {
        if (wo == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPostKernel<19>);
        if (wo == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPostKernel<8>);
        if (wo == 7)  return reinterpret_cast<const void *>(groupedVerifierQSAPostKernel<7>);
        if (wo == 5)  return reinterpret_cast<const void *>(groupedVerifierQSAPostKernel<5>);
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_qsa::detail
