/** @file ROCmGroupedVerifierHCFFNShardGen.hip — Universal all-19-codebook grouped verifier HCFFN shard. */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFNCommon.hip.inc"

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    const void *getHCFFNVerifierKernelShardGen() noexcept
    {
        return reinterpret_cast<const void *>(groupedVerifierHCFFNKernel<-1, -1, -1, -1, -1>);
    }
} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
