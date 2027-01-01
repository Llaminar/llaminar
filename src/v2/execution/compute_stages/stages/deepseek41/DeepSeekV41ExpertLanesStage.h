/**
 * @file DeepSeekV41ExpertLanesStage.h
 * @brief The launches around the grids of a graph whose routed experts partly lie on the CPUs of other ranks.
 *
 * The post grids carry the packets of all layers. In front of the first one a small launch waits until the scheduler has admitted this
 * forward to the lanes; behind the last one another retires lanes that the device schedules itself.
 */
#pragma once

#include "../MoEOverlayActivationPacketStages.h"

namespace llaminar2
{
class DeepSeekV41ExpertLanesStage final : public IComputeStage
{
public:
    enum class Step : std::uint8_t { Begin, End };
    struct Params
    {
        DeviceId device;
        std::shared_ptr<MoEOverlayActivationGridLanes> lanes;
        std::uint64_t identity = 0;   ///< Capture identity of the lanes.
        std::uint32_t lastStage = 0;  ///< Stage of the last layer, for End.
        Step step = Step::Begin;
    };
    /** @throws std::invalid_argument without a GPU or lanes. */
    explicit DeepSeekV41ExpertLanesStage(Params params) : IComputeStage(params.device), params_(std::move(params))
    {
        if (!params_.device.is_gpu() || !params_.lanes) throw std::invalid_argument("DeepSeek-V4.1 expert lanes need a GPU and their admitted owner");
    }

    bool prepareGraphLaunch(IDeviceContext *, void *stream) override { return prepared_ = prepared_ || params_.lanes->prepare(stream); }
    bool execute(IDeviceContext *) override
    {
        return params_.step == Step::Begin ? params_.lanes->begin(requireGPUStream()) : params_.lanes->end(requireGPUStream(), params_.lastStage);
    }
    ComputeStageType type() const override { return ComputeStageType::MOE_OVERLAY_ACTIVATION_DISPATCH_PACK; }
    CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override { return CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer; }
    std::string name() const override { return params_.step == Step::Begin ? "deepseek41_expert_lanes_begin" : "deepseek41_expert_lanes_end"; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }
    bool isGraphCapturable() const override { return prepared_; }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
    std::uint64_t graphCaptureVariantSignature() const override { return (params_.identity ^ static_cast<std::uint64_t>(params_.step)) * 1099511628211ull + params_.lastStage; }
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
    std::size_t estimatedFlops() const override { return 0; }
    bool allowsZeroOutput() const override { return true; }

private:
    Params params_;
    bool prepared_ = false;
};
} // namespace llaminar2
