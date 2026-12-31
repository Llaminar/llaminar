/**
 * @file DeepSeekV41EngramExchangeStage.cpp
 * @brief Bind the exchange to the arena and to the retained lookup lane.
 */
#include "DeepSeekV41EngramExchangeStage.h"

#include "../../../qwen4exp/ImmutableLookupExecutionBoundary.h"

#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
BufferArena &arenaOf(const DeepSeekV41EngramExchangeStage::Params &p)
{
    if (!p.arena || !p.model || !p.boundary || p.boundary->device() != p.device)
        throw std::invalid_argument("DeepSeek-V4.1 n-gram exchange needs its model, arena and the lookup lane of its card");
    return *p.arena;
}
} // namespace

DeepSeekV41EngramExchangeStage::DeepSeekV41EngramExchangeStage(Params params)
    : DeepSeekV41DeviceStage(params.device, arenaOf(params), nullptr), params_(std::move(params))
{
    const auto &g = params_.model->engram;
    const auto words = g.layers.size() * static_cast<std::size_t>(g.rowsPerLayer()) * g.rowBytes / 4;
    const bool requests = params_.step == Step::Request;
    borrow(params_.tokens, "tokens");
    borrow(params_.positions, "positions");
    identify(static_cast<std::uint64_t>(params_.step));
    identify(params_.boundary->captureIdentity());
    bind(token_map_, BufferId::DSV41_TOKEN_MAP, TensorType::INT32, 1, g.tokenMap.size(), Access::Read, "token_map");
    bind(arguments_.history, BufferId::DSV41_TOKEN_HISTORY, TensorType::INT32, 1, static_cast<std::size_t>(g.maximumOrder) - 1, requests ? Access::ReadWrite : Access::Read,
         "token_history");
    bind(arguments_.nativeRows, BufferId::DSV41_ENGRAM_NATIVE, TensorType::INT32, 1, words, requests ? Access::Private : Access::Write, "engram_native");
    bind(arguments_.state, BufferId::DSV41_ENGRAM_LOOKUP_STATE, TensorType::INT32, 1, sizeof(qwen4exp::ImmutableLookupDeviceState) / 4, Access::ReadWrite, "lookup_state");
}

void DeepSeekV41EngramExchangeStage::prepareLaunch()
{
    const auto &boundary = *params_.boundary;
    if (boundary.state() != arguments_.state) throw std::logic_error("DeepSeek-V4.1 n-gram exchange: the lookup lane keeps its state elsewhere");
    const auto control = boundary.generationControl();
    arguments_.hash = deepseek41::EngramHash::from(params_.model->engram, token_map_);
    arguments_.token = params_.tokens;
    arguments_.position = params_.positions;
    arguments_.channel = boundary.channel();
    arguments_.generation = boundary.generation();
    arguments_.healthy = control.healthy;
    arguments_.error = control.error;
    exchange_ = deepseek41::prepareEngramExchange(device(), arguments_);
}

void DeepSeekV41EngramExchangeStage::record(void *stream)
{
    if (params_.step == Step::Request) exchange_->request(stream);
    else exchange_->receive(stream);
}
} // namespace llaminar2
