/**
 * @file DeepSeekV41AuxiliaryState.cpp
 * @brief Initialization, reset and explicit archive refusal of the DeepSeek-V4.1 banks.
 */
#include "DeepSeekV41AuxiliaryState.h"

#include "../../kernels/IKVCache.h"
#include "../../kernels/KernelFactory.h"
#include "../../kernels/deepseek4/DeepSeekV4Kernels.h"
#include "../../tensors/Tensors.h"
#include "../../transfer/TransferEngine.h"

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
    require(device_.is_valid() && (device_.is_cpu() || device_.is_gpu()), "a participant device is required");
    require(cache_.request_capacity() == 1, "one request at a time");
    require(!banks_.empty(), "no admitted bank");
    for (const auto &bank : banks_)
        require(bank.tensor && bank.bytes && bank.tensor->size_bytes() == bank.bytes,
                std::string("bank ") + bufferIdName(bank.id) + " differs from its admitted extent");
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
