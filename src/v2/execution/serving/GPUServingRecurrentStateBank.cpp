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
/** @brief Memory for drafts: the hidden row of each seat, then the traces of each layer. */
WorkspaceRequirements draftMemory(const HybridGDNStateGeometry &g, std::size_t layers, int conv_kernel, int seats, GPUServingRecurrentStateBank::Drafts drafts)
{
    WorkspaceRequirements all;
    if (!drafts.hidden_width) return all;
    if (drafts.hidden_width < 0 || drafts.rows <= 0) throw std::invalid_argument("Serving drafts need hidden rows and a largest body");
    const std::size_t rows = drafts.rows, inputs = conv_kernel > 1 ? g.local_conv_state_floats / (conv_kernel - 1) : 0;
    all.buffers.push_back({"hidden", static_cast<std::size_t>(seats) * drafts.hidden_width * sizeof(float), 256, true});
    all.buffers.push_back({"recurrences", layers * rows * g.local_value_heads * serving_drafts::recurrenceTraceFloats(g.d_k, g.d_v) * sizeof(float), 256, true});
    if (inputs) all.buffers.push_back({"convolutions", layers * rows * inputs * sizeof(float), 256, true});
    return all;
}
std::size_t bytesOf(const WorkspaceRequirements &all)
{
    std::size_t bytes = 0;
    for (const auto &b : all.buffers) bytes += (b.size_bytes + 255u) / 256u * 256u;
    return bytes;
}
} // namespace

std::size_t GPUServingRecurrentStateBank::spanCount(const HybridKVCacheConfig &config, Drafts drafts)
{
    return static_cast<std::size_t>(config.countGDNLayers()) * (config.gdnStateGeometry().local_conv_state_floats > 0 ? 2u : 1u) + (drafts.hidden_width ? 1u : 0u);
}
std::size_t GPUServingRecurrentStateBank::physicalBytes(const HybridKVCacheConfig &config, int seats, Drafts drafts)
{
    requireConfig(config, seats);
    return config.gdnStateGeometry().deviceArenaBytes(config.countGDNLayers(), seats) +
        draftBytes(config.gdnStateGeometry(), config.countGDNLayers(), config.gdn_conv_kernel_size, seats, drafts);
}
std::size_t GPUServingRecurrentStateBank::draftBytes(const HybridGDNStateGeometry &geometry, int recurrent_layers, int conv_kernel, int seats, Drafts drafts)
{
    return bytesOf(draftMemory(geometry, static_cast<std::size_t>(recurrent_layers), conv_kernel, seats, drafts));
}

GPUServingRecurrentStateBank::GPUServingRecurrentStateBank(const HybridKVCacheConfig &config, int seats, DeviceId device,
    void *initialization_stream, std::shared_ptr<PhysicalMemoryAuthority> authority, Drafts drafts)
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
    arena_.initialize(device, seats, geometry, layers_, initialization_stream, authority);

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
    if (drafts.hidden_width)
    {
        const auto memory = draftMemory(geometry, layers_.size(), config.gdn_conv_kernel_size, seats, drafts);
        draft_memory_ = std::make_unique<DeviceWorkspaceManager>(device, bytesOf(memory), std::move(authority), PhysicalMemoryOwner::RecurrentLiveState);
        if (!draft_memory_->allocate(memory) || !draft_memory_->zeroAll(initialization_stream)) throw std::runtime_error("the GPU has no room for the traces of drafts");
        hidden_ = static_cast<float *>(draft_memory_->getBuffer("hidden"));
        auto *recurrences = static_cast<float *>(draft_memory_->getBuffer("recurrences"));
        auto *convolutions = static_cast<float *>(draft_memory_->getBuffer("convolutions"));
        std::uint32_t block = 0;
        const auto add = [&](serving_drafts::TracedState state) {
            state.first_block = block;
            block += serving_drafts::blocksOf(state);
            traced_.push_back(state);
        };
        for (auto &layer : layers_)
        {
            const std::size_t rows = drafts.rows;
            if (!layer.rec_kernel->bindDraftTrace(recurrences)) throw std::runtime_error("this GPU has no recurrence for drafts");
            add({.bank = layer.recurrence_device_state.request_state_bank, .trace = recurrences, .floats = static_cast<std::uint64_t>(layer.local_recurrence_state_size), .first_block = 0,
                .heads = layer.n_v_heads, .key_width = layer.d_k, .value_width = layer.d_v, .channels = 0, .history = 0,
                .key_major = layer.recurrence_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous});
            recurrences += rows * layer.n_v_heads * serving_drafts::recurrenceTraceFloats(layer.d_k, layer.d_v);
            if (!layer.local_conv_state_size) continue;
            const int history = layer.conv_kernel_size - 1, channels = layer.local_conv_state_size / history;
            if (!layer.conv_kernel->bindDraftTrace(convolutions)) throw std::runtime_error("this GPU has no convolution for drafts");
            add({.bank = layer.conv_device_state.request_state_bank, .trace = convolutions, .floats = static_cast<std::uint64_t>(layer.local_conv_state_size), .first_block = 0,
                .heads = 0, .key_width = 0, .value_width = 0, .channels = channels, .history = history, .key_major = 0});
            convolutions += rows * channels;
        }
        spans_.push_back({hidden_, drafts.hidden_width * sizeof(float)});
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
    if (hidden_) ids.push_back(spans_.back().bytes); // An image with a hidden row is another one.
    for (int local = 0; local < layer_map_.totalLayers(); ++local)
        if (layer_map_.toGDNIndex(local) >= 0) ids.push_back(static_cast<std::uint64_t>(first_layer_ + local));
    return ids;
}
} // namespace llaminar2
