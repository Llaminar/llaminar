/**
 * @file DeepSeekV41PreAttentionStage.h
 * @brief The attention half of one DeepSeek-V4.1 layer as one stage.
 *
 * Engram write, stream read, projections, compressor, records, shortlist, sparse attention, output projections, window
 * store and the attention mixer run as one launch over one invocation. What crosses layers is visible in the buffer
 * contract: a KV source writes the pools and its shortlist, the layers behind it only read them.
 */
#pragma once

#include "DeepSeekV41StageOperands.h"
#include "../../../../models/deepseek41/DeepSeekV41BufferLayout.h"
#include "../../../../models/deepseek41/DeepSeekV41Config.h"
#include "../../../../models/deepseek41/DeepSeekV41Weights.h"

#include <span>

namespace llaminar2
{
class DeepSeekV41EngramLookup;

/** @brief Attention half of one layer; the kind follows from DeepSeekV41LayerPolicy. */
class DeepSeekV41PreAttentionStage final : public DeepSeekV41Stage
{
public:
    /** @brief Host lookup of an Engram layer. */
    struct Engram
    {
        std::shared_ptr<const DeepSeekV41EngramLookup> lookup;
        const std::int32_t *tokens = nullptr; ///< [chunk] vocabulary ids; the address is stable for the life of the graph.
        bool storesHistory = false;           ///< Set for the last Engram layer: afterwards no layer of the chunk hashes.
    };
    struct Params
    {
        DeviceId device;
        BufferArena *arena = nullptr;
        PreparedWeightStore *store = nullptr;
        std::shared_ptr<const DeepSeekV41Config> model;
        int layer = 0;
        deepseek41::LayerRows rows;
        int contextTokens = 0;
        const TensorBase *norm = nullptr; ///< Gain of the stream read.
        DeepSeekV41LayerWeights<DeepSeekV41PreparedMatrix> weights;
        const std::int32_t *positions = nullptr; ///< [chunk] consecutive positions at a stable address.
        Engram engram;
    };
    /** @throws std::invalid_argument for a missing role, a wrong extent or an unsupported encoding. */
    explicit DeepSeekV41PreAttentionStage(Params params);
    ~DeepSeekV41PreAttentionStage() override;

    bool execute(IDeviceContext *context) override;
    ComputeStageType type() const override { return ComputeStageType::DEEPSEEK_V41_PRE_ATTENTION; }
    std::string name() const override { return "deepseek41_pre_attention_L" + std::to_string(params_.layer); }
    std::size_t estimatedFlops() const override;
    /** @brief State banks may stay zero before their first completed group. */
    bool allowsZeroOutput() const override { return true; }
    const deepseek41::PreAttentionInvocation &invocation() const noexcept { return call_; }

private:
    void bindStreams(const DeepSeekV41PreAttentionScratch &scratch);
    void bindEngram(const DeepSeekV41PreAttentionScratch &scratch);
    void bindCompressedKV(const DeepSeekV41PreAttentionScratch &scratch, const DeepSeekV41StateLayout &layout);
    void bindShortlist(const DeepSeekV41PreAttentionScratch &scratch);
    void bindQueryAndOutput(const DeepSeekV41PreAttentionScratch &scratch);

    Params params_;
    const DeepSeekV41LayerPolicy &policy_;
    deepseek41::PreAttentionInvocation call_;
    std::unique_ptr<deepseek4::IDeepSeekV4Kernels> shared_;
    // Scratch and request state of the host lookup.
    std::span<std::int64_t> engram_ids_;
    std::span<std::byte> engram_native_;
    std::span<float> engram_rows_;
    std::span<std::int32_t> token_history_;
};
} // namespace llaminar2
