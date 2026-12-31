/**
 * @file DeepSeekV41EngramExchangeStage.h
 * @brief The exchange launches of a GPU forward as graph stages; see DeepSeekV41EngramExchange.h.
 */
#pragma once

#include "DeepSeekV41GridStage.h"
#include "../../../../kernels/deepseek41/DeepSeekV41EngramExchange.h"

namespace llaminar2
{
namespace qwen4exp { class ImmutableLookupExecutionBoundary; }

/** @brief Ask for the table rows of the forward, receive them, or ask for those of the chunk behind it. */
class DeepSeekV41EngramExchangeStage final : public DeepSeekV41DeviceStage
{
public:
    using Step = deepseek41::EngramStep;
    struct Params
    {
        DeviceId device;
        BufferArena *arena = nullptr;
        std::shared_ptr<const DeepSeekV41Config> model;
        std::shared_ptr<qwen4exp::ImmutableLookupExecutionBoundary> boundary; ///< Retained lookup lane of this card.
        const std::int32_t *tokens = nullptr, *positions = nullptr;           ///< Device addresses of the ids and positions of the rows.
        std::shared_ptr<DeepSeekV41ChunkGraph> chunk;                         ///< The chunk graph of this stage; null in decode.
        Step step = Step::Request;
    };
    explicit DeepSeekV41EngramExchangeStage(Params params);

    ComputeStageType type() const override
    {
        return params_.step == Step::Receive ? ComputeStageType::DEEPSEEK_V41_ENGRAM_RECEIVE : ComputeStageType::DEEPSEEK_V41_ENGRAM_REQUEST;
    }
    std::string name() const override
    {
        return params_.step == Step::Request ? "deepseek41_engram_request" : params_.step == Step::Receive ? "deepseek41_engram_receive" : "deepseek41_engram_ask_ahead";
    }
    std::size_t estimatedFlops() const override { return 0; }

protected:
    void prepareLaunch() override;
    void record(void *stream) override;
    void dropLaunch() override { exchange_.reset(); }

private:
    Params params_;
    int role_ = 0; ///< Place among the sized launches of the chunk.
    std::int32_t *chunk_words_ = nullptr;
    const std::int32_t *token_map_ = nullptr;
    deepseek41::EngramExchangeArguments arguments_;
    std::unique_ptr<const deepseek41::IEngramExchange> exchange_;
};
} // namespace llaminar2
