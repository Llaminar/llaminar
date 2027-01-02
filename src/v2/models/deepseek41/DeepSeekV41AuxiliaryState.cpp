/**
 * @file DeepSeekV41AuxiliaryState.cpp
 * @brief Initialization and reset of the DeepSeek-V4.1 banks, and the copies between them and the saved conversations.
 */
#include "DeepSeekV41AuxiliaryState.h"

#include "../../backends/BackendManager.h"
#include "../../kernels/IKVCache.h"
#include "../../kernels/KernelFactory.h"
#include "../../kernels/deepseek4/DeepSeekV4Kernels.h"
#include "../../tensors/Tensors.h"
#include "../../transfer/TransferEngine.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace llaminar2
{
namespace
{
void require(bool condition, const std::string &message)
{
    if (!condition) throw std::invalid_argument("DeepSeek-V4.1 state: " + message);
}
[[noreturn]] void refuseArchive()
{
    throw std::logic_error("DeepSeek-V4.1 state has no block archive and no rollback checkpoint; admission must refuse both");
}
} // namespace

DeepSeekV41AuxiliaryState::DeepSeekV41AuxiliaryState(const IKVCache &cache, DeviceId device, std::vector<Bank> banks, std::optional<Slots> slots)
    : cache_(cache), device_(device), banks_(std::move(banks)), slots_(std::move(slots))
{
    require(device_.is_valid() && (device_.is_cpu() || device_.is_gpu()), "a participant device is required");
    require(cache_.request_capacity() == 1, "one request at a time");
    require(!banks_.empty(), "no admitted bank");
    for (const auto &bank : banks_)
        require(bank.tensor && bank.bytes && bank.tensor->size_bytes() == bank.bytes,
                std::string("bank ") + bufferIdName(bank.id) + " differs from its admitted extent");
    if (!slots_) return;
    require(slots_->count > 0, "no slot for a conversation");
    const auto words = [&](BufferId id) { return bank(id).size_bytes() / 4; };
    const auto &state = slots_->state;
    require(words(BufferId::DSV41_PREFIX_SLOTS) == static_cast<std::size_t>(slots_->count) * DeepSeekV41PrefixSlotLayout(state).words &&
                words(BufferId::DSV41_RING) == state.ringBankWords() && words(BufferId::DSV41_KV_POOL) == state.kvPoolBankWords() &&
                words(BufferId::DSV41_INDEX_POOL) == state.indexPoolBankWords() && words(BufferId::DSV41_CARRY_KV) == state.carryBankElements() &&
                words(BufferId::DSV41_CARRY_SCORE) == state.carryBankElements() && words(BufferId::DSV41_TOKEN_HISTORY) == state.tokenHistoryWords(),
            "the saved conversations need every bank of the state at the extent of its layout");
}

TensorBase &DeepSeekV41AuxiliaryState::bank(BufferId id) const
{
    const auto found = std::ranges::find(banks_, id, &Bank::id);
    require(found != banks_.end(), std::string("there is no bank ") + bufferIdName(id));
    return *found->tensor;
}

std::byte *DeepSeekV41AuxiliaryState::address(TensorBase &tensor) const
{
    return static_cast<std::byte *>(device_.is_gpu() ? tensor.gpu_data_ptr() : tensor.raw_mutable_data());
}

std::vector<DeepSeekV41AuxiliaryState::Section> DeepSeekV41AuxiliaryState::sections(int tokens) const
{
    const auto &state = slots_->state;
    const auto &g = state.geometry();
    require(tokens > 0 && tokens <= state.contextTokens(), "a conversation must fit the context");
    const DeepSeekV41PrefixSlotLayout slot(state);
    std::vector<Section> all{{BufferId::DSV41_RING, 0, slot.ring, state.ringBankWords()},
                             {BufferId::DSV41_CARRY_KV, 0, slot.carryKV, state.carryBankElements()},
                             {BufferId::DSV41_CARRY_SCORE, 0, slot.carryScore, state.carryBankElements()},
                             {BufferId::DSV41_TOKEN_HISTORY, 0, slot.tokenHistory, state.tokenHistoryWords()}};
    // An entry is stored when its group of tokens is complete; the open group lies in the carries.
    for (std::size_t source = 0; source < state.sources(); ++source)
        if (const auto rows = static_cast<std::size_t>(tokens / state.ratio(source)))
        {
            const auto kv = state.kvPoolOffset(source), index = state.indexPoolOffset(source);
            all.push_back({BufferId::DSV41_KV_POOL, kv, slot.kvPool + kv, rows * static_cast<std::size_t>(g.compressedFormat().bytes()) / 4});
            all.push_back({BufferId::DSV41_INDEX_POOL, index, slot.indexPool + index, rows * static_cast<std::size_t>(g.indexFormat().bytes()) / 4});
        }
    return all;
}

void DeepSeekV41AuxiliaryState::copy(int slot, int tokens, bool saving, std::span<const std::byte> logits, void *stream)
{
    requireReady(stream);
    require(slot >= 0 && slot < slots_->count, "there is no such slot");
    auto &saved = bank(BufferId::DSV41_PREFIX_SLOTS);
    auto *const copies = address(saved) + static_cast<std::size_t>(slot) * DeepSeekV41PrefixSlotLayout(slots_->state).words * 4;
    const auto all = sections(tokens);
    const auto room = terminalLogits(slot);
    require(logits.size() <= room.capacity, "the logits do not fit a slot");
    auto *const backend = device_.is_gpu() ? getBackendFor(device_) : nullptr;
    if (device_.is_gpu())
    {
        require(backend, "its card has no backend");
        // The slots of other conversations stay valid, so the bank is an input in both directions.
        TransferEngine::requireDeviceInput(&saved, device_, stream);
        for (const auto &section : all) TransferEngine::requireDeviceInput(&bank(section.bank), device_, stream);
    }
    for (const auto &section : all)
    {
        auto *const live = address(bank(section.bank)) + section.live * 4, *const copied = copies + section.saved * 4;
        auto *const to = saving ? copied : live;
        const auto *const from = saving ? live : copied;
        if (!backend) std::memcpy(to, from, section.words * 4);
        else if (!backend->deviceCopyAsync(to, from, section.words * 4, device_.gpu_ordinal(), stream))
            throw std::runtime_error(std::string("DeepSeek-V4.1 state: the card refused a copy of ") + bufferIdName(section.bank));
    }
    if (!logits.empty())
    {
        if (!backend) std::memcpy(room.data, logits.data(), logits.size());
        else if (!backend->deviceCopyAsync(room.data, logits.data(), logits.size(), device_.gpu_ordinal(), stream))
            throw std::runtime_error("DeepSeek-V4.1 state: the card refused to copy the logits of a finished prompt");
    }
    if (!backend) return;
    if (saving) TransferEngine::publishDeviceWrite(&saved, device_, stream);
    else
        for (const auto &one : banks_)
            if (one.id != BufferId::DSV41_PREFIX_SLOTS) TransferEngine::publishDeviceWrite(one.tensor, device_, stream);
}

std::size_t DeepSeekV41AuxiliaryState::liveBytes(int tokens) const
{
    std::size_t words = 0;
    for (const auto &section : sections(tokens)) words += section.words;
    return words * 4;
}

void DeepSeekV41AuxiliaryState::save(int slot, int tokens, std::span<const std::byte> logits, void *stream) { copy(slot, tokens, true, logits, stream); }
void DeepSeekV41AuxiliaryState::restore(int slot, int tokens, void *stream) { copy(slot, tokens, false, {}, stream); }

CacheAuxiliaryMemory DeepSeekV41AuxiliaryState::terminalLogits(int slot) const
{
    require(slot >= 0 && slot < slots_->count, "there is no such slot");
    const DeepSeekV41PrefixSlotLayout layout(slots_->state);
    return {address(bank(BufferId::DSV41_PREFIX_SLOTS)) + (static_cast<std::size_t>(slot) * layout.words + layout.logits) * 4, std::size_t{slots_->state.geometry().vocab} * 4,
            device_.is_gpu() ? CacheAuxiliaryMemoryDomain::Device : CacheAuxiliaryMemoryDomain::Host};
}

void DeepSeekV41AuxiliaryState::initialize(void *stream)
{
    require((stream != nullptr) == device_.is_gpu(), "a GPU participant needs its stream, a CPU participant has none");
    require(!initialized_, "cannot initialize twice");
    const auto kernels = device_.is_gpu() ? llaminar::v2::kernels::KernelFactory::createDeepSeekV4(device_) : nullptr;
    for (const auto &bank : banks_)
    {
        if (device_.is_gpu()) TransferEngine::allocateDeviceStorage(bank.tensor, device_);
        require(device_.is_gpu() ? bank.tensor->gpu_data_ptr() != nullptr : bank.tensor->raw_mutable_data() != nullptr,
                std::string("bank ") + bufferIdName(bank.id) + " has no storage");
        if (!kernels) continue;
        // Positions hide old rows, so later requests clear nothing. The first write only gives the bank its device owner.
        kernels->zeroBank(bank.tensor->gpu_data_ptr(), bank.bytes, stream);
        TransferEngine::publishDeviceWrite(bank.tensor, device_, stream);
    }
    initialized_ = true;
}

void DeepSeekV41AuxiliaryState::requireReady(void *stream) const
{
    require(initialized_ && (stream != nullptr) == device_.is_gpu(), "must be initialized on its participant before use");
}

void DeepSeekV41AuxiliaryState::reset(CacheAuxiliaryResetRange range, void *stream)
{
    require((stream != nullptr) == device_.is_gpu() && range.firstSequence == 0 && range.sequenceCount == 1, "a reset must name the one request on its participant");
}

std::size_t DeepSeekV41AuxiliaryState::checkpointCapacity(int sequence) const
{
    require(sequence == 0, "one request at a time");
    return 0;
}

std::size_t DeepSeekV41AuxiliaryState::blockArchiveBytes(CacheAuxiliaryBlockRange) const { refuseArchive(); }
std::size_t DeepSeekV41AuxiliaryState::endpointArchiveBytes(int, int) const { refuseArchive(); }
void DeepSeekV41AuxiliaryState::captureCheckpoint(int, CacheAuxiliaryMemory, void *) const { refuseArchive(); }
void DeepSeekV41AuxiliaryState::restoreCheckpoint(int, CacheAuxiliaryMemory, void *) { refuseArchive(); }
void DeepSeekV41AuxiliaryState::exportEndpoint(int, int, CacheAuxiliaryMemory, void *) const { refuseArchive(); }
void DeepSeekV41AuxiliaryState::importEndpoint(int, int, CacheAuxiliaryMemory, void *) { refuseArchive(); }
void DeepSeekV41AuxiliaryState::exportBlock(CacheAuxiliaryBlockRange, CacheAuxiliaryMemory, void *) const { refuseArchive(); }
void DeepSeekV41AuxiliaryState::importBlock(CacheAuxiliaryBlockRange, CacheAuxiliaryMemory, void *) { refuseArchive(); }
} // namespace llaminar2
