/**
 * @file GPUServingRecurrentStateBank.cpp
 * @brief Construction of the seat bank and the ordered operations on one seat.
 */
#include "execution/serving/GPUServingRecurrentStateBank.h"

#include "backends/BackendManager.h"
#include "backends/IBackend.h"
#include "kernels/KernelFactory.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "tensors/TensorKernels.h"

#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
void requireConfig(const HybridKVCacheConfig &config, int seats)
{
    if (seats <= 0) throw std::invalid_argument("Serving recurrent state needs a positive seat count");
    if (!config.isHybrid() || config.countGDNLayers() <= 0)
        throw std::invalid_argument("Serving recurrent state needs a hybrid layer map with GDN layers");
    const auto g = config.gdnStateGeometry();
    if (g.local_conv_state_floats != g.full_conv_state_floats || g.local_recurrence_state_floats != g.full_recurrence_state_floats)
        throw std::invalid_argument("Serving recurrent state on one GPU has one geometry; this layer is split between devices");
}
} // namespace

std::size_t GPUServingRecurrentStateBank::spanCount(const HybridKVCacheConfig &config)
{
    return static_cast<std::size_t>(config.countGDNLayers()) * (config.gdnStateGeometry().local_conv_state_floats > 0 ? 2u : 1u);
}
std::size_t GPUServingRecurrentStateBank::physicalBytes(const HybridKVCacheConfig &config, int seats)
{
    requireConfig(config, seats);
    return config.gdnStateGeometry().deviceArenaBytes(config.countGDNLayers(), seats);
}

GPUServingRecurrentStateBank::GPUServingRecurrentStateBank(const HybridKVCacheConfig &config, int seats, DeviceId device,
    void *initialization_stream, std::shared_ptr<PhysicalMemoryAuthority> authority)
    : device_(device), first_layer_(config.first_layer_index), seats_(seats)
{
    using llaminar::v2::kernels::KernelFactory;
    if (!device.is_gpu()) throw std::invalid_argument("This recurrent state bank belongs to a GPU");
    requireConfig(config, seats);
    backend_ = getBackendFor(device);
    if (!backend_) throw std::invalid_argument("Serving recurrent state has no backend for " + device.toString());

    const auto geometry = config.gdnStateGeometry();
    layer_map_.build(config.layer_types);
    layers_.resize(static_cast<std::size_t>(layer_map_.gdnLayerCount()));
    for (auto &layer : layers_)
    {
        layer.n_v_heads = geometry.local_value_heads;
        layer.n_k_heads = geometry.local_key_heads;
        layer.recurrence_layout = geometry.recurrence_layout;
        layer.d_k = geometry.d_k;
        layer.d_v = geometry.d_v;
        layer.conv_kernel_size = config.gdn_conv_kernel_size;
        layer.full_recurrence_state_size = geometry.full_recurrence_state_floats;
        layer.full_conv_state_size = geometry.full_conv_state_floats;
        layer.initializeShape(geometry.local_qkv_dim);
    }
    arena_.initialize(device, seats, geometry, layers_, initialization_stream, std::move(authority));

    const auto type = KernelFactory::getDeviceType(device);
    for (auto &layer : layers_)
    {
        layer.conv_kernel = KernelFactory::createShortConvolution(type, device.toKernelDeviceIndex());
        layer.rec_kernel = KernelFactory::createGatedDeltaNet(type, device.toKernelDeviceIndex());
        // A convolution of width one has no history and so no bank.
        if (!layer.conv_kernel || !layer.rec_kernel || !layer.rec_kernel->bindDeviceState(layer.recurrence_device_state) ||
            (layer.local_conv_state_size > 0 && !layer.conv_kernel->bindDeviceState(layer.conv_device_state)))
            throw std::runtime_error("Serving recurrent state could not bind the kernels of a layer");
        spans_.push_back({layer.recurrence_device_state.request_state_bank, layer.local_recurrence_state_size * sizeof(float)});
        if (layer.local_conv_state_size > 0)
            spans_.push_back({layer.conv_device_state.request_state_bank, layer.local_conv_state_size * sizeof(float)});
    }
    for (const auto &span : spans_) seat_bytes_ += span.bytes;
}

HybridGDNLayerState *GPUServingRecurrentStateBank::getGDNState(int layer)
{
    const int index = layer_map_.toGDNIndex(layer - first_layer_);
    return index < 0 ? nullptr : &layers_[static_cast<std::size_t>(index)];
}
const HybridGDNLayerState *GPUServingRecurrentStateBank::getGDNState(int layer) const
{
    const int index = layer_map_.toGDNIndex(layer - first_layer_);
    return index < 0 ? nullptr : &layers_[static_cast<std::size_t>(index)];
}
HybridGDNLayerState *GPUServingRecurrentStateBank::getGDNSequenceState(int layer, int seat)
{
    return seat < 0 || seat >= seats_ ? nullptr : getGDNState(layer);
}

template <class Run> bool GPUServingRecurrentStateBank::eachSpan(int seat, void *stream, Run &&run) const
{
    if (seat < 0 || seat >= seats_ || !stream) return false;
    std::size_t offset = 0;
    for (const auto &span : spans_)
    {
        if (!run(reinterpret_cast<std::uint8_t *>(span.bank) + static_cast<std::size_t>(seat) * span.bytes, offset, span.bytes)) return false;
        offset += span.bytes;
    }
    return true;
}
bool GPUServingRecurrentStateBank::resetSeat(int seat, void *stream)
{
    const int ordinal = device_.toKernelDeviceIndex();
    return eachSpan(seat, stream, [&](void *state, std::size_t, std::size_t bytes) { return backend_->memset(state, 0, bytes, ordinal, stream); });
}
bool GPUServingRecurrentStateBank::copySeat(int seat, void *image, std::size_t bytes, void *stream) const
{
    if (!image || bytes != seat_bytes_) return false;
    const int ordinal = device_.toKernelDeviceIndex();
    return eachSpan(seat, stream, [&](const void *state, std::size_t offset, std::size_t size) {
        return backend_->deviceCopyAsync(static_cast<std::uint8_t *>(image) + offset, state, size, ordinal, stream);
    });
}
bool GPUServingRecurrentStateBank::loadSeat(int seat, const void *image, std::size_t bytes, void *stream)
{
    if (!image || bytes != seat_bytes_) return false;
    const int ordinal = device_.toKernelDeviceIndex();
    return eachSpan(seat, stream, [&](void *state, std::size_t offset, std::size_t size) {
        return backend_->deviceCopyAsync(state, static_cast<const std::uint8_t *>(image) + offset, size, ordinal, stream);
    });
}
std::vector<std::uint64_t> GPUServingRecurrentStateBank::layoutIdentity() const
{
    std::vector<std::uint64_t> ids{static_cast<std::uint64_t>(layers_.front().recurrence_layout)};
    for (int local = 0; local < layer_map_.totalLayers(); ++local)
        if (layer_map_.toGDNIndex(local) >= 0) ids.push_back(static_cast<std::uint64_t>(first_layer_ + local));
    return ids;
}
} // namespace llaminar2
