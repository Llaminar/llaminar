/**
 * @file DeepSeekV41EngramExchangeStage.h
 * @brief The two exchange launches of a GPU decode step as graph stages; see DeepSeekV41EngramExchange.h.
 */
#pragma once

#include "DeepSeekV41GridStage.h"
#include "../../../../kernels/deepseek41/DeepSeekV41EngramExchange.h"

namespace llaminar2
{
namespace qwen4exp { class ImmutableLookupExecutionBoundary; }

/** @brief Ask for the table rows of the current token, or receive them. */
class DeepSeekV41EngramExchangeStage final : public DeepSeekV41DeviceStage
{
public:
    enum class Step : std::uint8_t { Request, Receive };
    struct Params
    {
        DeviceId device;
        BufferArena *arena = nullptr;
        std::shared_ptr<const DeepSeekV41Config> model;
        std::shared_ptr<qwen4exp::ImmutableLookupExecutionBoundary> boundary; ///< Retained lookup lane of this card.
        const std::int32_t *tokens = nullptr, *positions = nullptr;           ///< Device addresses of the row's id and position.
        Step step = Step::Request;
    };
    explicit DeepSeekV41EngramExchangeStage(Params params);

    ComputeStageType type() const override
    {
        return params_.step == Step::Request ? ComputeStageType::DEEPSEEK_V41_ENGRAM_REQUEST : ComputeStageType::DEEPSEEK_V41_ENGRAM_RECEIVE;
    }
    std::string name() const override { return params_.step == Step::Request ? "deepseek41_engram_request" : "deepseek41_engram_receive"; }
    std::size_t estimatedFlops() const override { return 0; }

protected:
    void prepareLaunch() override;
    void record(void *stream) override;
    void dropLaunch() override { exchange_.reset(); }

private:
    Params params_;
    const std::int32_t *token_map_ = nullptr;
    deepseek41::EngramExchangeArguments arguments_;
    std::unique_ptr<const deepseek41::IEngramExchange> exchange_;
};
} // namespace llaminar2
