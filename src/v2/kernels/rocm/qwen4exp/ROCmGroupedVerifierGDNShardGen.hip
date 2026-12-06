/** @file ROCmGroupedVerifierGDNShardGen.hip — Universal all-19-codebook grouped verifier GDN shard. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDNCommon.hip.inc"

namespace llaminar2::rocm::grouped_verifier_gdn::detail
{
    const void *getGDNVerifierKernelShardGen() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierGDNKernel<-1, -1, -1>);
    }
} // namespace llaminar2::rocm::grouped_verifier_gdn::detail
