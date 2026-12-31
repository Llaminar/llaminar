/**
 * @file GPUServingRecurrentStateBank.cpp
 * @brief Construction of the bank of a hybrid model.
 */
#include "execution/serving/GPUServingRecurrentStateBank.h"

#include "backends/IBackend.h"
#include "kernels/KernelFactory.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "tensors/TensorKernels.h"

#include <stdexcept>
#include <string>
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
void requireSparse(const GPUServingSparseSeatState &s)
{
    if (!s.enabled()) return;
    if (s.sparse_layers < 0 || s.pool_size <= 0 || s.pool_size > 4 || s.index_dim <= 0 ||
        s.ple_token_history < 0 || s.ple_token_history > 2 || s.ple_conv_history < 0 || s.ple_conv_history > 9 ||
        (s.ple_conv_history > 0 && s.residual_width <= 0))
        throw std::invalid_argument("Serving sparse/PLE state has invalid geometry");
}
WorkspaceRequirements sparseMemory(int seats, const GPUServingSparseSeatState &sparse)
{
    WorkspaceRequirements all;
    if (!sparse.enabled()) return all;
    requireSparse(sparse);
    const std::size_t s = static_cast<std::size_t>(seats);
    for (int i = 0; i < sparse.sparse_layers; ++i)
        all.buffers.push_back({"qsa_partial_" + std::to_string(i), s * sparse.partialKeyFloatsPerLayer() * sizeof(float), 256, true});
    if (sparse.ple_token_history > 0)
    {
        const std::size_t tok_bytes = static_cast<std::size_t>(sparse.ple_token_history) * sizeof(std::int32_t);
        all.buffers.push_back({"ple_tokens", s * tok_bytes, 256, true});
        all.buffers.push_back({"ple_tokens_reset", tok_bytes, 256, true});
    }
    if (sparse.ple_conv_history > 0)
        all.buffers.push_back({"ple_conv", s * static_cast<std::size_t>(sparse.ple_conv_history) * static_cast<std::size_t>(sparse.residual_width) * sizeof(float), 256, true});
    return all;
}
/** @brief Memory for drafts: the hidden row of each seat, then the traces of each layer. */
WorkspaceRequirements draftMemory(const HybridGDNStateGeometry &g, std::size_t layers, int conv_kernel, int seats,
    GPUServingRecurrentStateBank::Drafts drafts, const GPUServingSparseSeatState &sparse)
{
    WorkspaceRequirements all;
    if (!drafts.hidden_width) return all;
    if (drafts.hidden_width < 0 || drafts.rows <= 0) throw std::invalid_argument("Serving drafts need hidden rows and a largest body");
    requireSparse(sparse);
    const std::size_t rows = drafts.rows, inputs = conv_kernel > 1 ? g.local_conv_state_floats / (conv_kernel - 1) : 0;
    all.buffers.push_back({"hidden", static_cast<std::size_t>(seats) * drafts.hidden_width * sizeof(float), 256, true});
    all.buffers.push_back({"recurrences", layers * rows * g.local_value_heads * serving_drafts::recurrenceTraceFloats(g.d_k, g.d_v) * sizeof(float), 256, true});
    if (inputs) all.buffers.push_back({"convolutions", layers * rows * inputs * sizeof(float), 256, true});
    if (sparse.sparse_layers > 0)
        all.buffers.push_back({"qsa_traces", static_cast<std::size_t>(sparse.sparse_layers) * rows * static_cast<std::size_t>(sparse.index_dim) * sizeof(float), 256, true});
    if (sparse.ple_token_history > 0)
        all.buffers.push_back({"ple_token_trace", rows * sizeof(std::int32_t), 256, true});
    if (sparse.ple_conv_history > 0)
        all.buffers.push_back({"ple_conv_trace", rows * static_cast<std::size_t>(sparse.residual_width) * sizeof(float), 256, true});
    return all;
}
std::size_t bytesOf(const WorkspaceRequirements &all)
{
    std::size_t bytes = 0;
    for (const auto &b : all.buffers) bytes += (b.size_bytes + 255u) / 256u * 256u;
    return bytes;
}
} // namespace

std::size_t GPUServingRecurrentStateBank::spanCount(const HybridKVCacheConfig &config, Drafts drafts, Sparse sparse)
{
    return static_cast<std::size_t>(config.countGDNLayers()) * (config.gdnStateGeometry().local_conv_state_floats > 0 ? 2u : 1u)
        + sparse.spanCount() + (drafts.hidden_width ? 1u : 0u);
}
std::size_t GPUServingRecurrentStateBank::sparseBytes(int seats, Sparse sparse)
{
    if (!sparse.enabled()) return 0u;
    if (seats <= 0) throw std::invalid_argument("Serving sparse state needs a positive seat count");
    return bytesOf(sparseMemory(seats, sparse));
}
std::size_t GPUServingRecurrentStateBank::physicalBytes(const HybridKVCacheConfig &config, int seats, Drafts drafts, Sparse sparse)
{
    requireConfig(config, seats);
    return config.gdnStateGeometry().deviceArenaBytes(config.countGDNLayers(), seats) +
        sparseBytes(seats, sparse) +
        draftBytes(config.gdnStateGeometry(), config.countGDNLayers(), config.gdn_conv_kernel_size, seats, drafts, sparse);
}
std::size_t GPUServingRecurrentStateBank::draftBytes(const HybridGDNStateGeometry &geometry, int recurrent_layers, int conv_kernel, int seats, Drafts drafts, Sparse sparse)
{
    return bytesOf(draftMemory(geometry, static_cast<std::size_t>(recurrent_layers), conv_kernel, seats, drafts, sparse));
}

GPUServingRecurrentStateBank::GPUServingRecurrentStateBank(const HybridKVCacheConfig &config, int seats, DeviceId device,
    void *initialization_stream, std::shared_ptr<PhysicalMemoryAuthority> authority, Drafts drafts, Sparse sparse)
    : GPUServingSeatStates(device, seats), first_layer_(config.first_layer_index), sparse_(sparse)
{
    using llaminar::v2::kernels::KernelFactory;
    requireConfig(config, seats);
    requireSparse(sparse_);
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
        addSpan({layer.recurrence_device_state.request_state_bank, layer.local_recurrence_state_size * sizeof(float)});
        if (layer.local_conv_state_size > 0)
            addSpan({layer.conv_device_state.request_state_bank, layer.local_conv_state_size * sizeof(float)});
    }
    if (sparse_.enabled())
    {
        const auto mem = sparseMemory(seats, sparse_);
        sparse_memory_ = std::make_unique<DeviceWorkspaceManager>(device, bytesOf(mem), authority, PhysicalMemoryOwner::RecurrentLiveState);
        if (!sparse_memory_->allocate(mem) || !sparse_memory_->zeroAll(initialization_stream))
            throw std::runtime_error("the GPU has no room for the sparse/PLE serving seat state");
        qsa_partial_banks_.resize(static_cast<std::size_t>(sparse_.sparse_layers), nullptr);
        const std::size_t partial_bytes = sparse_.partialKeyFloatsPerLayer() * sizeof(float);
        for (int i = 0; i < sparse_.sparse_layers; ++i)
        {
            qsa_partial_banks_[static_cast<std::size_t>(i)] = static_cast<float *>(sparse_memory_->getBuffer("qsa_partial_" + std::to_string(i)));
            addSpan({qsa_partial_banks_[static_cast<std::size_t>(i)], partial_bytes});
        }
        if (sparse_.ple_token_history > 0)
        {
            ple_tokens_bank_ = static_cast<std::int32_t *>(sparse_memory_->getBuffer("ple_tokens"));
            ple_tokens_reset_ = static_cast<std::int32_t *>(sparse_memory_->getBuffer("ple_tokens_reset"));
            ple_eos_template_.fill(sparse_.ple_eos);
            const std::size_t tok_bytes = static_cast<std::size_t>(sparse_.ple_token_history) * sizeof(std::int32_t);
            const int ordinal = device.toKernelDeviceIndex();
            if (!backend_->hostToDeviceOnStream(ple_tokens_reset_, ple_eos_template_.data(), tok_bytes, ordinal, initialization_stream))
                throw std::runtime_error("the GPU could not initialize the PLE token-history reset template");
            for (int seat = 0; seat < seats; ++seat)
                if (!backend_->deviceCopyAsync(ple_tokens_bank_ + static_cast<std::size_t>(seat) * static_cast<std::size_t>(sparse_.ple_token_history),
                        ple_tokens_reset_, tok_bytes, ordinal, initialization_stream))
                    throw std::runtime_error("the GPU could not initialize the PLE token-history seat bank");
            addSpan({reinterpret_cast<float *>(ple_tokens_bank_), tok_bytes, ple_tokens_reset_});
        }
        if (sparse_.ple_conv_history > 0)
        {
            ple_conv_bank_ = static_cast<float *>(sparse_memory_->getBuffer("ple_conv"));
            addSpan({ple_conv_bank_, static_cast<std::size_t>(sparse_.ple_conv_history) * static_cast<std::size_t>(sparse_.residual_width) * sizeof(float)});
        }
    }
    if (drafts.hidden_width)
    {
        const auto memory = draftMemory(geometry, layers_.size(), config.gdn_conv_kernel_size, seats, drafts, sparse_);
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
        const std::size_t rows = static_cast<std::size_t>(drafts.rows);
        for (auto &layer : layers_)
        {
            if (!layer.rec_kernel->bindDraftTrace(recurrences)) throw std::runtime_error("this GPU has no recurrence for drafts");
            add({.bank = layer.recurrence_device_state.request_state_bank, .trace = recurrences, .floats = static_cast<std::uint64_t>(layer.local_recurrence_state_size), .first_block = 0,
                .heads = layer.n_v_heads, .key_width = layer.d_k, .value_width = layer.d_v, .channels = 0, .history = 0,
                .key_major = layer.recurrence_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous,
                .kind = serving_drafts::TracedStateKind::Recurrence});
            recurrences += rows * layer.n_v_heads * serving_drafts::recurrenceTraceFloats(layer.d_k, layer.d_v);
            if (!layer.local_conv_state_size) continue;
            const int history = layer.conv_kernel_size - 1, channels = layer.local_conv_state_size / history;
            if (!layer.conv_kernel->bindDraftTrace(convolutions)) throw std::runtime_error("this GPU has no convolution for drafts");
            add({.bank = layer.conv_device_state.request_state_bank, .trace = convolutions, .floats = static_cast<std::uint64_t>(layer.local_conv_state_size), .first_block = 0,
                .heads = 0, .key_width = 0, .value_width = 0, .channels = channels, .history = history, .key_major = 0,
                .kind = serving_drafts::TracedStateKind::ChannelConvolution});
            convolutions += rows * channels;
        }
        if (sparse_.sparse_layers > 0)
        {
            auto *qsa_traces = static_cast<float *>(draft_memory_->getBuffer("qsa_traces"));
            qsa_partial_traces_.resize(static_cast<std::size_t>(sparse_.sparse_layers), nullptr);
            for (int i = 0; i < sparse_.sparse_layers; ++i)
            {
                qsa_partial_traces_[static_cast<std::size_t>(i)] = qsa_traces;
                add({.bank = qsa_partial_banks_[static_cast<std::size_t>(i)], .trace = qsa_traces,
                    .floats = static_cast<std::uint64_t>(sparse_.partialKeyFloatsPerLayer()), .first_block = 0,
                    .heads = 0, .key_width = 0, .value_width = 0, .channels = sparse_.index_dim, .history = sparse_.pool_size,
                    .key_major = 0, .kind = serving_drafts::TracedStateKind::GroupedRowHistory});
                qsa_traces += rows * static_cast<std::size_t>(sparse_.index_dim);
            }
        }
        if (sparse_.ple_token_history > 0)
        {
            ple_tokens_trace_ = static_cast<std::int32_t *>(draft_memory_->getBuffer("ple_token_trace"));
            add({.bank = reinterpret_cast<float *>(ple_tokens_bank_), .trace = reinterpret_cast<const float *>(ple_tokens_trace_),
                .floats = static_cast<std::uint64_t>(sparse_.ple_token_history), .first_block = 0,
                .heads = 0, .key_width = 0, .value_width = 0, .channels = 1, .history = sparse_.ple_token_history,
                .key_major = 0, .kind = serving_drafts::TracedStateKind::RowHistory});
        }
        if (sparse_.ple_conv_history > 0)
        {
            ple_conv_trace_ = static_cast<float *>(draft_memory_->getBuffer("ple_conv_trace"));
            add({.bank = ple_conv_bank_, .trace = ple_conv_trace_,
                .floats = static_cast<std::uint64_t>(sparse_.ple_conv_history) * static_cast<std::size_t>(sparse_.residual_width),
                .first_block = 0, .heads = 0, .key_width = 0, .value_width = 0,
                .channels = sparse_.residual_width, .history = sparse_.ple_conv_history,
                .key_major = 0, .kind = serving_drafts::TracedStateKind::RowHistory});
        }
        addSpan({hidden_, drafts.hidden_width * sizeof(float)});
    }
}

float *GPUServingRecurrentStateBank::qsaPartialKeysBank(int sparse_index) const noexcept
{
    if (sparse_index < 0 || static_cast<std::size_t>(sparse_index) >= qsa_partial_banks_.size()) return nullptr;
    return qsa_partial_banks_[static_cast<std::size_t>(sparse_index)];
}

float *GPUServingRecurrentStateBank::qsaPartialKeysTrace(int sparse_index) const noexcept
{
    if (sparse_index < 0 || static_cast<std::size_t>(sparse_index) >= qsa_partial_traces_.size()) return nullptr;
    return qsa_partial_traces_[static_cast<std::size_t>(sparse_index)];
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
    return seat < 0 || seat >= seats() ? nullptr : getGDNState(layer);
}

std::vector<std::uint64_t> GPUServingRecurrentStateBank::layoutIdentity() const
{
    std::vector<std::uint64_t> ids{static_cast<std::uint64_t>(layers_.front().recurrence_layout)};
    if (hidden_) ids.push_back(spans().back().bytes); // An image with a hidden row is another one.
    if (sparse_.enabled())
    {
        ids.push_back(0x51464e5350415253ULL); // "QFNSPARS" tag
        ids.push_back(static_cast<std::uint64_t>(sparse_.sparse_layers));
        ids.push_back(static_cast<std::uint64_t>(sparse_.residual_width));
        ids.push_back(static_cast<std::uint64_t>(sparse_.ple_conv_history));
        ids.push_back(static_cast<std::uint64_t>(sparse_.ple_token_history));
    }
    for (int local = 0; local < layer_map_.totalLayers(); ++local)
        if (layer_map_.toGDNIndex(local) >= 0) ids.push_back(static_cast<std::uint64_t>(first_layer_ + local));
    return ids;
}
} // namespace llaminar2
