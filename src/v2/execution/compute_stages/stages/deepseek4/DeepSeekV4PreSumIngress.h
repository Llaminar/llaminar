/** @file DeepSeekV4PreSumIngress.h
 * @brief Cold original fixed-row ingress operands and their leases. Never records a separate node. */
#pragma once
#include "DeepSeekV4DecodeIngressLowering.h"
#include "execution/compute_stages/IComputeStage.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeIngress.h"
namespace llaminar2::deepseek4
{
    class PreSumIngressOwner : public IComputeStage, public IWorkspaceConsumer
    {
      public:
        using IComputeStage::IComputeStage;
        virtual const cuda::DecodeIngressBinding &operands(void *) const = 0;
        virtual void requireInputs(const StageGPUExecution &) const = 0;
        virtual void publishOutputs(const StageGPUExecution &) const = 0;
    };
    std::unique_ptr<PreSumIngressOwner> makePreSumIngress(ComputeGraph &, const ExactDecodeRow &, const GraphNodeRef &);
}
