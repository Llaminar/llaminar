/**
 * @file DeepSeekV41SequenceFrontierStage.h
 * @brief Advance the device-held length of a GPU request by the rows of one forward.
 *
 * Attention state lives in the model's banks, so no cache append moves the frontier. One control launch per forward does, behind
 * the last grid that stores state. The next forward takes its positions from there.
 */
#pragma once

#include "../../IComputeStage.h"

namespace llaminar2
{
class IKVCache;

class DeepSeekV41SequenceFrontierStage final : public IComputeStage
{
public:
    struct Params
    {
        DeviceId device;
        IKVCache *cache = nullptr;
        int layer = 0;                      ///< Last layer; the cache moves its frontier once, there.
        const std::int32_t *rows = nullptr; ///< Device count of the live rows, or null for all @c capacity rows.
        int capacity = 0;
    };
    /** @throws std::invalid_argument without a GPU, a cache or rows. */
    explicit DeepSeekV41SequenceFrontierStage(Params params);

    bool execute(IDeviceContext *context) override;
    ComputeStageType type() const override { return ComputeStageType::DEEPSEEK_V41_SEQUENCE_FRONTIER; }
    std::string name() const override { return "deepseek41_sequence_frontier"; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend != ComputeBackendType::CPU; }
    std::uint64_t graphCaptureVariantSignature() const override;
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
    std::size_t estimatedFlops() const override { return 0; }
    bool allowsZeroOutput() const override { return true; }

private:
    Params params_;
};
} // namespace llaminar2
