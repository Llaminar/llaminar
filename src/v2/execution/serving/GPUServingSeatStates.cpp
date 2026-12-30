/**
 * @file GPUServingSeatStates.cpp
 * @brief Ordered operations on one seat, and the bank of a model that declares its regions.
 */
#include "execution/serving/GPUServingSeatStates.h"

#include "backends/BackendManager.h"
#include "backends/IBackend.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "planning/PhysicalMemoryAuthority.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace llaminar2
{
GPUServingSeatStates::GPUServingSeatStates(DeviceId device, int seats) : device_(device), backend_(nullptr), seats_(seats)
{
    if (!device.is_gpu()) throw std::invalid_argument("This state bank belongs to a GPU");
    if (seats <= 0) throw std::invalid_argument("Serving state needs a positive seat count");
    backend_ = getBackendFor(device);
    if (!backend_) throw std::invalid_argument("Serving state has no backend for " + device.toString());
}
void GPUServingSeatStates::addSpan(Span span)
{
    seat_bytes_ += span.bytes;
    spans_.push_back(span);
}
template <class Run> bool GPUServingSeatStates::eachSpan(int seat, void *stream, Run &&run) const
{
    if (seat < 0 || seat >= seats_ || !stream) return false;
    std::size_t offset = 0;
    for (const auto &span : spans_)
    {
        if (!run(reinterpret_cast<std::uint8_t *>(span.bank) + static_cast<std::size_t>(seat) * span.bytes, offset, span)) return false;
        offset += span.bytes;
    }
    return true;
}
bool GPUServingSeatStates::resetSeat(int seat, void *stream)
{
    const int ordinal = device_.toKernelDeviceIndex();
    return eachSpan(seat, stream, [&](void *state, std::size_t, const Span &span) {
        return span.reset_source
            ? backend_->deviceCopyAsync(state, span.reset_source, span.bytes, ordinal, stream)
            : backend_->memset(state, 0, span.bytes, ordinal, stream);
    });
}
bool GPUServingSeatStates::copySeat(int seat, void *image, std::size_t bytes, void *stream) const
{
    if (!image || bytes != seat_bytes_) return false;
    const int ordinal = device_.toKernelDeviceIndex();
    return eachSpan(seat, stream, [&](const void *state, std::size_t offset, const Span &span) {
        return backend_->deviceCopyAsync(static_cast<std::uint8_t *>(image) + offset, state, span.bytes, ordinal, stream);
    });
}
bool GPUServingSeatStates::loadSeat(int seat, const void *image, std::size_t bytes, void *stream)
{
    if (!image || bytes != seat_bytes_) return false;
    const int ordinal = device_.toKernelDeviceIndex();
    return eachSpan(seat, stream, [&](void *state, std::size_t offset, const Span &span) {
        return backend_->deviceCopyAsync(state, static_cast<const std::uint8_t *>(image) + offset, span.bytes, ordinal, stream);
    });
}

namespace
{
constexpr std::size_t kAlignment = 256;
WorkspaceRequirements memoryOf(std::span<const std::size_t> regions, int seats)
{
    if (regions.empty() || seats <= 0) throw std::invalid_argument("The state of a model needs regions and seats");
    WorkspaceRequirements all;
    for (std::size_t i = 0; i < regions.size(); ++i)
    {
        // Kernels read up to 16 bytes at once, in every seat.
        if (!regions[i] || regions[i] % 4u) throw std::invalid_argument("Region " + std::to_string(i) + " of a model does not have whole vectors of four values");
        all.buffers.push_back({"region" + std::to_string(i), regions[i] * static_cast<std::size_t>(seats) * sizeof(float), kAlignment, true});
    }
    return all;
}
} // namespace

std::size_t GPUServingRegionBank::physicalBytes(std::span<const std::size_t> regions, int seats)
{
    std::size_t bytes = 0;
    for (const auto &b : memoryOf(regions, seats).buffers) bytes += (b.size_bytes + kAlignment - 1u) / kAlignment * kAlignment;
    return bytes;
}
GPUServingRegionBank::GPUServingRegionBank(std::span<const std::size_t> regions, int seats, DeviceId device, void *initialization_stream,
    std::shared_ptr<PhysicalMemoryAuthority> authority)
    : GPUServingSeatStates(device, seats)
{
    const auto memory = memoryOf(regions, seats);
    memory_ = std::make_unique<DeviceWorkspaceManager>(device, physicalBytes(regions, seats), std::move(authority), PhysicalMemoryOwner::RecurrentLiveState);
    if (!memory_->allocate(memory) || !memory_->zeroAll(initialization_stream)) throw std::runtime_error("the GPU has no room for the state of the serving seats");
    for (std::size_t i = 0; i < regions.size(); ++i)
        addSpan({static_cast<float *>(memory_->getBuffer(memory.buffers[i].name)), regions[i] * sizeof(float)});
}
GPUServingRegionBank::~GPUServingRegionBank() = default;
} // namespace llaminar2
