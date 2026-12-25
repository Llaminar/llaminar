/**
 * @file ROCmGroupedVerifierQSAShardMix.hip
 * @brief Mixed `{Q4_K, Q5_K, Q6_K, Q8_0}` 1024-thread specializations for ROCm Grouped MTP Verifier
 *        QSA Pre-Attention megakernel (eliminates GeneralCompat across all 21 Qwen4-35B GGUFs).
 */
#define LLAMINAR_QSA_SKIP_DENSEFA_M1_KERNELS 1
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA1024Common.hip.inc"

namespace llaminar2::rocm::grouped_verifier_qsa::detail
{
    const void *getQSAPreVerifierKernelShardMix(int hcd, int hcu, int qkv) noexcept
    {
        if (hcd == 19 && hcu == 5)
        {
            if (qkv == 7)  return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 7, 5>);
            if (qkv == 8)  return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 8, 5>);
            if (qkv == 5)  return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 5, 5>);
            if (qkv == 19) return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 19, 5>);
        }
        if (hcd == 19 && hcu == 8 && qkv == 7)
            return reinterpret_cast<const void *>(groupedVerifierQSAPre1024Kernel<19, 7, 8>);
        return nullptr;
    }
} // namespace llaminar2::rocm::grouped_verifier_qsa::detail
