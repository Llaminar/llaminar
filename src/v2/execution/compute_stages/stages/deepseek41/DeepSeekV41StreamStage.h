/**
 * @file DeepSeekV41StreamStage.h
 * @brief Residual stream stages outside the attention half: expansion, the turn to the FFN, the FFN write and the head read.
 *
 * A single-pass mixer yields the write weights of its own sublayer and the read weights of the next one. The FFN half
 * therefore starts with the attention write and a read with the weights that the attention half already published.
 */
#pragma once

#include "DeepSeekV41StageOperands.h"
#include "../../../../models/deepseek41/DeepSeekV41Config.h"
#include "../../../../models/deepseek41/DeepSeekV41Weights.h"

#include <variant>

namespace llaminar2
{
/** @brief One stream operation of the CPU participant. */
class DeepSeekV41StreamStage final : public DeepSeekV41Stage
{
public:
    /** @brief Copy the embedding rows in NORMALIZED into all four streams; the first read takes the first stream. */
    struct Expand {};
    /** @brief Write the attention output, read the FFN input into NORMALIZED and mix for the FFN write and the next layer. */
    struct EnterFFN
    {
        const TensorBase *norm = nullptr;
        DeepSeekV41MixerWeights<DeepSeekV41PreparedMatrix> mixer;
        std::size_t mixes = 0; ///< Element offset of the mixer's products in the shared scratch root.
    };
    /** @brief Write the FFN output. */
    struct WriteFFN {};
    /** @brief Read the vocabulary head's input; row r of the chunk goes to row r of NORMALIZED. */
    struct ReadHead
    {
        const TensorBase *norm = nullptr;
    };
    using Operation = std::variant<Expand, EnterFFN, WriteFFN, ReadHead>;
    struct Params
    {
        DeviceId device;
        BufferArena *arena = nullptr;
        PreparedWeightStore *store = nullptr;
        std::shared_ptr<const DeepSeekV41Config> model;
        int chunkRows = 0, rows = 0; ///< The operation covers the trailing @c rows of the chunk.
        Operation operation;
    };
    /** @throws std::invalid_argument for missing operands or rows outside the chunk. */
    explicit DeepSeekV41StreamStage(Params params);

    bool execute(IDeviceContext *context) override;
    ComputeStageType type() const override;
    std::size_t estimatedFlops() const override;
    /**
     * @brief The expansion also declares what the vocabulary head keeps between graphs.
     * @details The first graph fixes the workspace of all later ones. For a long prompt that is a chunk without a head.
     */
    WorkspaceRequirements getWorkspaceRequirements(int m, int n, int k) const override;

private:
    Params params_;
    std::unique_ptr<deepseek4::IDeepSeekV4Kernels> shared_;
    float *trunk_ = nullptr, *pre_ = nullptr, *normalized_ = nullptr;
    float *block_ = nullptr, *post_ = nullptr, *comb_ = nullptr, *mixes_ = nullptr;
    const float *norm_ = nullptr, *mix_ = nullptr, *scale_ = nullptr, *base_ = nullptr;
};
} // namespace llaminar2
