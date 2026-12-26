/** @file DeepSeekV4StandaloneIngressGeneralReplay.cu
 * @brief Test-only launch of the general Hopper ingress. Its object links the resident projection leaves, like the production member.
 */
#include "kernels/cuda/ops/CUDAInlineBankSum.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressHopperProgram.cuh"
#include "DeepSeekV4StandaloneIngressKernel.cuh"

namespace llaminar2::deepseek4::cuda::ingress
{
const void *standaloneGeneralEntry()
{
    return reinterpret_cast<const void *>(standaloneIngress<IngressMember::HopperGeneral, HopperGeneralIngressOperands, false>);
}
}
