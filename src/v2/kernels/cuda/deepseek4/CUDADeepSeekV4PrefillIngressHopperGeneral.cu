/**
 * @file CUDADeepSeekV4PrefillIngressHopperGeneral.cu
 * @brief Link boundary for the cold Hopper projection member.
 *
 * Keeping this object separate lets the general program call resident
 * device leaves without putting the hot all-BF16 body through device link.
 */
#include "CUDADeepSeekV4PrefillIngressHopperProgram.cuh"

namespace llaminar2::deepseek4::cuda::ingress
{
const void *hopperIngressGeneralEntry()
{
    return reinterpret_cast<const void *>(
        countedAttentionIngressHopperKernel<IngressMember::HopperGeneral, HopperGeneralIngressOperands>);
}
} // namespace llaminar2::deepseek4::cuda::ingress
