/**
 * @file CPUServingRecurrentStateBank.cpp
 * @brief Construction, addressing and reset of the pooled-serving recurrent state bank.
 *
 * See the header for ownership. The per-layer shape setup mirrors the CPU
 * hybrid ring cache field by field, so a request's recurrent bytes do not
 * depend on which owner holds them; the kernels receive the same state layout.
 */
#include "execution/serving/CPUServingRecurrentStateBank.h"

#include "kernels/KernelFactory.h"
#include "kernels/cpu/attention/PagedKVSection.h"
#include "tensors/TensorKernels.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace llaminar2
{
    namespace
    {
        /** @brief Validate the bank's inputs before any claim or allocation. */
        void requireBankConfig(const HybridKVCacheConfig &config, int seats)
        {
            if (seats <= 0)
                throw std::invalid_argument("Serving recurrent state needs a positive seat count");
            if (!config.isHybrid() || config.countGDNLayers() <= 0)
                throw std::invalid_argument("Serving recurrent state needs a hybrid layer map with GDN layers");
            if (config.recurrence_layout != GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                throw std::invalid_argument(
                    "CPU serving recurrent state requires the key-major recurrence layout");
        }
    } // namespace

    std::size_t CPUServingRecurrentStateBank::physicalBytes(const HybridKVCacheConfig &config, int seats)
    {
        requireBankConfig(config, seats);
        // Same arithmetic as PersistentStateMemoryEstimator's CPU line and the
        // CPU hybrid ring claim: one local payload per admitted seat.
        const std::size_t per_seat = config.gdnStateGeometry().localPayloadBytes(config.countGDNLayers());
        if (per_seat != 0 && static_cast<std::size_t>(seats) > SIZE_MAX / per_seat)
            throw std::overflow_error("Serving recurrent state size overflows");
        return per_seat * static_cast<std::size_t>(seats);
    }

    CPUServingRecurrentStateBank::CPUServingRecurrentStateBank(
        const HybridKVCacheConfig &config, int seats, DeviceId device, PhysicalMemoryAuthority &authority)
    {
        if (!device.is_cpu())
            throw std::invalid_argument("Serving recurrent state bank is CPU-owned; GPU state belongs to its device arena");
        const std::size_t bytes = physicalBytes(config, seats);
        // Claim before allocating: an allocation failure unwinds the lease,
        // and the ledger never shows storage that does not exist.
        lease_ = authority.claimNewAllocation(device, PhysicalMemoryOwner::RecurrentLiveState, bytes);

        first_layer_ = config.first_layer_index;
        seats_ = seats;
        layer_map_.build(config.layer_types);
        const HybridGDNStateGeometry geometry = config.gdnStateGeometry();
        const int gdn_layers = layer_map_.gdnLayerCount();

        seat_states_.assign(static_cast<std::size_t>(seats), {});
        for (auto &seat : seat_states_)
        {
            seat.resize(static_cast<std::size_t>(gdn_layers));
            for (auto &state : seat)
            {
                state.n_v_heads = geometry.local_value_heads;
                state.n_k_heads = geometry.local_key_heads;
                state.recurrence_layout = geometry.recurrence_layout;
                state.d_k = geometry.d_k;
                state.d_v = geometry.d_v;
                state.conv_kernel_size = config.gdn_conv_kernel_size;
                state.full_recurrence_state_size = geometry.cpuFullRecurrenceStateFloats();
                state.full_conv_state_size = geometry.full_conv_state_floats;
                state.initializeCPUState(geometry.local_qkv_dim);
            }
        }

        // Kernels are instance state shared by all seats; seat 0 carries them
        // so getGDNState() returns a complete layer template.
        const auto device_type = llaminar::v2::kernels::KernelFactory::getDeviceType(device);
        for (auto &state : seat_states_.front())
        {
            state.conv_kernel = llaminar::v2::kernels::KernelFactory::createShortConvolution(device_type, -1);
            state.rec_kernel = llaminar::v2::kernels::KernelFactory::createGatedDeltaNet(device_type, -1);
            if (!state.conv_kernel || !state.rec_kernel)
                throw std::runtime_error("Serving recurrent state could not create its CPU GDN kernels");
        }
    }

    int CPUServingRecurrentStateBank::gdnIndex(int layer) const noexcept
    {
        return layer_map_.toGDNIndex(layer - first_layer_);
    }

    HybridGDNLayerState *CPUServingRecurrentStateBank::getGDNState(int layer)
    {
        return getGDNSequenceState(layer, 0);
    }

    const HybridGDNLayerState *CPUServingRecurrentStateBank::getGDNState(int layer) const
    {
        const int index = gdnIndex(layer);
        return index < 0 ? nullptr : &seat_states_.front()[static_cast<std::size_t>(index)];
    }

    HybridGDNLayerState *CPUServingRecurrentStateBank::getGDNSequenceState(int layer, int seq_idx)
    {
        const int index = gdnIndex(layer);
        if (index < 0 || seq_idx < 0 || seq_idx >= seats_)
            return nullptr;
        return &seat_states_[static_cast<std::size_t>(seq_idx)][static_cast<std::size_t>(index)];
    }

    PagedKVSection CPUServingRecurrentStateBank::pack(int index, const float *recurrence, const float *conv,
                                                      RecurrentPrefixBoundary boundary) const
    {
        if (!boundary.tokens || !boundary.trust_domain)
            throw std::invalid_argument("Invalid pooled recurrent checkpoint boundary");
        const auto &state = seat_states_.front().at(static_cast<std::size_t>(index));
        const CPUGDNStateLayout layout(state.n_v_heads, state.d_k, state.d_v);
        const CPUGDNPrefixLayerHeader layer{recurrentLayerIds()[static_cast<std::size_t>(index)],
            static_cast<std::uint32_t>(state.n_v_heads), static_cast<std::uint32_t>(state.d_k),
            static_cast<std::uint32_t>(state.d_v), layout.packedPrefixBytes(recurrence),
            state.conv_state.size() * sizeof(float)};
        std::vector<std::byte> body(sizeof(layer) + layer.recurrence_bytes + layer.conv_bytes);
        std::memcpy(body.data(), &layer, sizeof(layer));
        auto *cursor = body.data() + sizeof(layer);
        for (int h = 0; h < layout.heads(); ++h)
        {
            const auto *head = recurrence + h * layout.headFloats();
            const auto bytes = layout.packedHeadBytes(
                CPUGDNStateLayout::prefixPhase(std::bit_cast<std::uint32_t>(*head)));
            std::memcpy(cursor, head, bytes);
            cursor += bytes;
        }
        if (layer.conv_bytes) std::memcpy(cursor, conv, layer.conv_bytes);
        const PagedKVSectionHeader header{
            .kind = PagedKVSectionKind::RecurrentState,
            .role = PagedKVPageRole::Main,
            .layer = layer.global_layer,
            .encoding = static_cast<std::uint32_t>(HybridPrefixHostEncoding::CPUFixedEpochPackedV2),
            .arithmetic_id = pagedKVArithmeticId(CPUGDNStateLayout::kArithmetic),
            .boundary = boundary.tokens,
            .trust_domain = boundary.trust_domain,
            .ancestry_id = boundary.ancestry_id,
            .body_bytes = body.size()};
        return PagedKVSection::fromParts(header, std::move(body));
    }

    std::vector<PagedKVSection> CPUServingRecurrentStateBank::exportPrefix(
        int seat, RecurrentPrefixBoundary boundary) const
    {
        if (seat < 0 || seat >= seats_)
            throw std::invalid_argument("Invalid pooled recurrent checkpoint seat");
        std::vector<PagedKVSection> result;
        result.reserve(gdnLayers());
        for (int index = 0; index < gdnLayers(); ++index)
        {
            const auto &state = seat_states_[seat][index];
            if (state.recurrence_state.size() != static_cast<std::size_t>(state.local_recurrence_state_size) ||
                state.conv_state.size() != static_cast<std::size_t>(state.local_conv_state_size))
                throw std::logic_error("Recurrent state extent changed after admission");
            result.push_back(pack(index, state.recurrence_state.data(), state.conv_state.data(), boundary));
        }
        return result;
    }

    std::size_t CPUServingRecurrentStateBank::seatFloats() const noexcept
    {
        std::size_t floats = 0;
        for (const auto &state : seat_states_.front())
            floats += state.recurrence_state.size() + state.conv_state.size();
        return floats;
    }

    bool CPUServingRecurrentStateBank::copySeat(int seat, std::span<float> image) const noexcept
    {
        if (seat < 0 || seat >= seats_ || image.size() != seatFloats()) return false;
        auto *out = image.data();
        for (const auto &state : seat_states_[static_cast<std::size_t>(seat)])
        {
            out = std::copy(state.recurrence_state.begin(), state.recurrence_state.end(), out);
            out = std::copy(state.conv_state.begin(), state.conv_state.end(), out);
        }
        return true;
    }

    bool CPUServingRecurrentStateBank::loadSeat(int seat, std::span<const float> image) noexcept
    {
        if (seat < 0 || seat >= seats_ || image.size() != seatFloats()) return false;
        const auto *in = image.data();
        for (auto &state : seat_states_[static_cast<std::size_t>(seat)])
        {
            std::copy_n(in, state.recurrence_state.size(), state.recurrence_state.begin());
            in += state.recurrence_state.size();
            std::copy_n(in, state.conv_state.size(), state.conv_state.begin());
            in += state.conv_state.size();
        }
        return true;
    }

    std::size_t CPUServingRecurrentStateBank::imageOffset(std::span<const float> image, int index) const
    {
        if (index < 0 || index >= gdnLayers() || image.size() != seatFloats())
            throw std::invalid_argument("Recurrent image or layer is outside this participant");
        std::size_t offset = 0;
        for (int i = 0; i < index; ++i)
            offset += seat_states_.front()[i].recurrence_state.size() + seat_states_.front()[i].conv_state.size();
        return offset;
    }

    PagedKVSection CPUServingRecurrentStateBank::packLayer(std::span<const float> image, int index,
                                                           RecurrentPrefixBoundary boundary) const
    {
        const auto *recurrence = image.data() + imageOffset(image, index);
        return pack(index, recurrence, recurrence + seat_states_.front()[index].recurrence_state.size(), boundary);
    }

    std::size_t CPUServingRecurrentStateBank::packedLayerBytes(std::span<const float> image, int index) const
    {
        const auto *recurrence = image.data() + imageOffset(image, index);
        const auto &state = seat_states_.front()[index];
        return sizeof(CPUGDNPrefixLayerHeader) + state.conv_state.size() * sizeof(float) +
            CPUGDNStateLayout(state.n_v_heads, state.d_k, state.d_v).packedPrefixBytes(recurrence);
    }

    std::vector<int> CPUServingRecurrentStateBank::recurrentLayerIds() const
    {
        std::vector<int> ids;
        for (int local = 0; local < layer_map_.totalLayers(); ++local)
            if (layer_map_.toGDNIndex(local) >= 0) ids.push_back(first_layer_ + local);
        return ids;
    }

    std::vector<int> CPUServingRecurrentStateBank::attentionLayerIds() const
    {
        std::vector<int> ids;
        for (int local = 0; local < layer_map_.totalLayers(); ++local)
            if (layer_map_.toGDNIndex(local) < 0) ids.push_back(first_layer_ + local);
        return ids;
    }

    bool CPUServingRecurrentStateBank::importPrefix(int seat, RecurrentPrefixBoundary boundary,
                                                   std::span<const PagedKVSection> sections)
    {
        if (seat < 0 || seat >= seats_ || sections.size() != static_cast<std::size_t>(gdnLayers()))
            return false;
        // The immutable section codec checked every phase and the exact
        // head/conv extents. Validate the entire set against THIS participant
        // before committing the first head. No allocation or decode can fail
        // after this pass.
        auto &states = seat_states_[seat];
        for (int local = 0; local < layer_map_.totalLayers(); ++local)
        {
            const int index = layer_map_.toGDNIndex(local);
            if (index < 0) continue;
            const auto &section = sections[index];
            const auto &header = section.header();
            if (header.kind != PagedKVSectionKind::RecurrentState || header.layer != first_layer_ + local ||
                header.boundary != boundary.tokens || header.trust_domain != boundary.trust_domain ||
                header.ancestry_id != boundary.ancestry_id || section.body().size() != header.body_bytes)
                return false;
            CPUGDNPrefixLayerHeader layer{};
            std::memcpy(&layer, section.body().data(), sizeof(layer));
            const auto &state = states[index];
            if (layer.heads != static_cast<std::uint32_t>(state.n_v_heads) ||
                layer.key_width != static_cast<std::uint32_t>(state.d_k) ||
                layer.value_width != static_cast<std::uint32_t>(state.d_v) ||
                layer.conv_bytes != state.conv_state.size() * sizeof(float) ||
                state.recurrence_state.size() != static_cast<std::size_t>(state.local_recurrence_state_size))
                return false;
        }
        for (std::size_t i = 0; i < sections.size(); ++i)
        {
            auto &state = states[i];
            const CPUGDNStateLayout layout(state.n_v_heads, state.d_k, state.d_v);
            const auto *cursor = sections[i].body().data() + sizeof(CPUGDNPrefixLayerHeader);
            for (int h = 0; h < layout.heads(); ++h)
            {
                std::uint32_t phase;
                std::memcpy(&phase, cursor, sizeof(phase));
                const auto bytes = layout.packedHeadBytes(CPUGDNStateLayout::prefixPhase(phase));
                auto *head = reinterpret_cast<std::byte *>(state.recurrence_state.data() + h * layout.headFloats());
                std::memcpy(head, cursor, bytes);
                std::memset(head + bytes, 0, layout.headFloats() * sizeof(float) - bytes);
                cursor += bytes;
            }
            if (!state.conv_state.empty())
                std::memcpy(state.conv_state.data(), cursor, state.conv_state.size() * sizeof(float));
        }
        return true;
    }

    bool CPUServingRecurrentStateBank::resetSeat(int seat) noexcept
    {
        if (seat < 0 || seat >= seats_)
            return false;
        for (auto &state : seat_states_[static_cast<std::size_t>(seat)])
        {
            std::fill(state.recurrence_state.begin(), state.recurrence_state.end(), 0.0f);
            std::fill(state.conv_state.begin(), state.conv_state.end(), 0.0f);
        }
        return true;
    }

    void CPUServingRecurrentStateBank::resetAll() noexcept
    {
        for (int seat = 0; seat < seats_; ++seat)
            (void)resetSeat(seat);
    }
} // namespace llaminar2
