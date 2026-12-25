/** @file DeepSeekV4StandaloneIngressKernel.cuh
 * @brief Kernel entry around the production ingress phase. Include it after the program header of the phase.
 */
#pragma once
namespace llaminar2::deepseek4::cuda::ingress
{
/** @return The entry of the general member, whose resident leaves need a device link of their own. */
const void *standaloneGeneralEntry();
namespace
{
template<IngressMember Member, class Operands, bool PackedQuery>
__global__ __launch_bounds__(Threads, Member == IngressMember::HopperBF16 ? 2 : 1) void standaloneIngress(
    const __grid_constant__ PrefillIngressArgs a, unsigned resident, const __grid_constant__ Operands operands)
{
    extern __shared__ __align__(1024) unsigned char storage[];
    countedIngressPhase<Member, Operands, PackedQuery>(a, resident, operands, storage);
}
}
}
