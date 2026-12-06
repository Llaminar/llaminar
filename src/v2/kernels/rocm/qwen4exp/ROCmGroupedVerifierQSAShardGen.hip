/** @file ROCmGroupedVerifierQSAShardGen.hip — Universal all-19-codebook grouped verifier QSA shard. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSACommon.hip.inc"

namespace llaminar2::rocm::grouped_verifier_qsa::detail
{
    const void *getQSAPreVerifierKernelGen() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierQSAPreKernel<-1, -1>);
    }

    const void *getQSAPostVerifierKernelGen() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierQSAPostKernel<-1>);
    }
} // namespace llaminar2::rocm::grouped_verifier_qsa::detail
