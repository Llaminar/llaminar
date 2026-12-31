/**
 * @file DeepSeekV41AuxiliaryState.cpp
 * @brief Initialization, reset and explicit archive refusal of the DeepSeek-V4.1 banks.
 */
#include "DeepSeekV41AuxiliaryState.h"

#include "../../kernels/IKVCache.h"
#include "../../tensors/Tensors.h"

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
    throw std::logic_error("DeepSeek-V4.1 state has no prefix archive or rollback checkpoint; admission must refuse both");
}
} // namespace

DeepSeekV41AuxiliaryState::DeepSeekV41AuxiliaryState(const IKVCache &cache, DeviceId device, std::vector<Bank> banks)
    : cache_(cache), device_(device), banks_(std::move(banks))
{
    require(device_.is_valid() && device_.is_cpu(), "only a CPU participant is implemented");
    require(cache_.request_capacity() == 1, "one request at a time");
    require(!banks_.empty(), "no admitted bank");
    for (const auto &bank : banks_)
        require(bank.tensor && bank.bytes && bank.tensor->size_bytes() == bank.bytes,
                std::string("bank ") + bufferIdName(bank.id) + " differs from its admitted extent");
}

void DeepSeekV41AuxiliaryState::initialize(void *stream)
{
    require(!stream, "a CPU participant has no GPU stream");
    require(!initialized_, "cannot initialize twice");
    for (const auto &bank : banks_) require(bank.tensor->raw_mutable_data(), std::string("bank ") + bufferIdName(bank.id) + " has no storage");
    initialized_ = true;
}

void DeepSeekV41AuxiliaryState::requireReady(void *stream) const
{
    require(initialized_ && !stream, "must be initialized on its CPU participant before use");
}

void DeepSeekV41AuxiliaryState::reset(CacheAuxiliaryResetRange range, void *stream)
{
    require(!stream && range.firstSequence == 0 && range.sequenceCount == 1, "a reset must name the one CPU request");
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
