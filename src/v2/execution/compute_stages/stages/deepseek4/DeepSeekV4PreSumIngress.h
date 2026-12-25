/** @file DeepSeekV4PreSumIngress.h
 * @brief Cold original fixed-row or counted ingress operands and their leases. Never records a separate node. */
#pragma once
#include "DeepSeekV4DecodeIngressLowering.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/local_execution/graph/ICapturedCoResidentStage.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeIngress.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngress.h"
#include "kernels/deepseek4/DeepSeekV4ProjectionFP8Planes.h"
#include <array>
#include <memory>
#include <optional>
namespace llaminar2::deepseek4
{
    class PreSumIngressOwner : public IComputeStage, public IWorkspaceConsumer, public ICapturedCoResidentStage
    {
      public:
        using IComputeStage::IComputeStage;
        virtual const cuda::DecodeIngressBinding &operands(void *) const = 0;
        /** @return DSpark observation of the trunk that the absorbed FFN completes, if this layer follows a tap. */
        virtual std::optional<cuda::DSparkHCTape> priorTape(void *) const = 0;
        /** @return FP8 planes of query A, the raw row, query B and the index query. The last one is absent in layers without a shortlist. */
        virtual std::array<std::shared_ptr<const ProjectionFP8PreparedOwner>, 4> exactPlanes() const = 0;
        virtual void requireInputs(const StageGPUExecution &) const = 0;
        virtual void publishOutputs(const StageGPUExecution &) const = 0;
    };
    /** @brief Absorb the declared counted ingress after the previous FFN publication is attached. */
    std::unique_ptr<PreSumIngressOwner> makePreSumIngress(ComputeGraph &, const ExactPrefillIngressRows &, const GraphNodeRef &);
    std::unique_ptr<PreSumIngressOwner> makePreSumIngress(ComputeGraph &, const ExactDecodeRow &, const GraphNodeRef &);
    /** @brief Absorb the projections of one verifier width, after the previous FFN has been attached. */
    std::unique_ptr<PreSumIngressOwner> makePreSumIngress(ComputeGraph &, DeviceId device, int width, const GraphNodeRef &);
}
