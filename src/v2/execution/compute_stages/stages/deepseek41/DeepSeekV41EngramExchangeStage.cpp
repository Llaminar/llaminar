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
    const auto rows = static_cast<std::size_t>(params_.chunk ? params_.chunk->binding().capacity : 1);
    const auto words = rows * g.layers.size() * static_cast<std::size_t>(g.rowsPerLayer()) * g.rowBytes / 4;
    const bool receives = params_.step == Step::Receive;
    borrow(params_.tokens, "tokens");
    borrow(params_.positions, "positions");
    identify(static_cast<std::uint64_t>(params_.step));
    identify(params_.boundary->captureIdentity());
    if (params_.chunk)
    {
        role_ = join(*params_.chunk);
        bind(chunk_words_, BufferId::DSV41_CHUNK_WORDS, TensorType::INT32, 1, DeepSeekV41ChunkWords::kWords, Access::ReadWrite, "chunk_words");
    }
    bind(token_map_, BufferId::DSV41_TOKEN_MAP, TensorType::INT32, 1, g.tokenMap.size(), Access::Read, "token_map");
    bind(arguments_.history, BufferId::DSV41_TOKEN_HISTORY, TensorType::INT32, 1, static_cast<std::size_t>(g.maximumOrder) - 1, receives == static_cast<bool>(params_.chunk) ? Access::ReadWrite : Access::Read,
         "token_history");
    bind(arguments_.nativeRows, BufferId::DSV41_ENGRAM_NATIVE, TensorType::INT32, 1, words, receives ? Access::Write : Access::Private, "engram_native");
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
    if (params_.chunk)
    {
        const auto &b = params_.chunk->binding();
        arguments_.window = {.capacity = b.capacity, .rows = b.rows, .requestTokens = b.requestTokens, .requestPosition = b.requestPosition, .requestRows = b.requestRows,
                             .nextCapacity = b.nextCapacity, .asked = chunk_words_ + DeepSeekV41ChunkWords::kAskedPosition, .blocks = chunk_words_ + DeepSeekV41ChunkWords::kBlocks + role_};
    }
    exchange_ = deepseek41::prepareEngramExchange(device(), arguments_);
    if (params_.chunk)
        params_.chunk->sizing(device(), chunk_words_)
            .seal(role_, params_.step == Step::Request ? deepseek41::SizedRows::FirstWindow : params_.step == Step::Receive ? deepseek41::SizedRows::Layer : deepseek41::SizedRows::NextWindow, 0,
                  exchange_->work(params_.step));
}

void DeepSeekV41EngramExchangeStage::record(void *stream)
{
    if (params_.chunk) exchange_->record(params_.step, stream, params_.chunk->sizing(device(), chunk_words_), role_);
    else exchange_->record(params_.step, stream);
}
} // namespace llaminar2
