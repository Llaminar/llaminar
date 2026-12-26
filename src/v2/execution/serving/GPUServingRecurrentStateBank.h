/**
 * @file GPUServingRecurrentStateBank.h
 * @brief Recurrent (GDN) state of every serving seat of a hybrid model on one GPU.
 *
 * Recurrent state does not grow with the context, so it is not paged. Each layer has one packed bank with
 * a place for every seat. A captured body finds the place of each of its requests with a seat list on the device
 * (SeatStateScope); the host never reads or holds a state.
 *
 * All operations on a seat are work on the exact stream of the caller. The session clears, saves or loads a seat
 * between two windows, while no request in it computes, so the stream alone gives the order.
 */
#pragma once

#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "kernels/HybridGDNDeviceStateArena.h"
#include "kernels/HybridKVCacheConfig.h"
#include "kernels/IGDNLiveStateSource.h"
#include "kernels/common/ServingDraftTypes.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace llaminar2
{
class IBackend;
class PhysicalMemoryAuthority;

/**
 * @brief What the state bank of a model with a predictor has as well.
 *
 * The hidden row behind the tokens of a seat is a part of its state. A body with drafts leaves the states as they are and
 * writes a trace of each row (ServingDraftTypes.h).
 */
struct GPUServingDraftRows
{
    int hidden_width = 0; ///< Zero without a predictor.
    int rows = 0;         ///< Of the largest body with drafts.
};
class GPUServingRecurrentStateBank final : public IGDNLiveStateSource
{
public:
    using Drafts = GPUServingDraftRows;
    /**
     * @brief Claim, allocate and clear the state of every seat, and create the kernels of each layer.
     * @param config Hybrid layer map and geometry of this participant.
     * @param initialization_stream Exact stream that clears the bank.
     * @throws std::invalid_argument for a device that is no GPU, a model without recurrent layers, no seats, or a
     *         layer with two state geometries: a single GPU has one, and seats are addressed by its size.
     */
    GPUServingRecurrentStateBank(const HybridKVCacheConfig &config, int seats, DeviceId device, void *initialization_stream,
                                 std::shared_ptr<PhysicalMemoryAuthority> authority, Drafts drafts = {});
    GPUServingRecurrentStateBank(const GPUServingRecurrentStateBank &) = delete;
    GPUServingRecurrentStateBank &operator=(const GPUServingRecurrentStateBank &) = delete;

    /** @return Bytes the bank claims as PhysicalMemoryOwner::RecurrentLiveState. */
    static std::size_t physicalBytes(const HybridKVCacheConfig &config, int seats, Drafts drafts = {});
    /** @return The part of them that a predictor adds. */
    static std::size_t draftBytes(const HybridGDNStateGeometry &geometry, int recurrent_layers, int conv_kernel, int seats, Drafts drafts);
    /** @return The hidden row of each seat, or null. */
    float *hidden() const noexcept { return hidden_; }
    /** @return Each recurrent state with its trace, in the order of the blocks of the kernel that applies them. Empty without a predictor. */
    const std::vector<serving_drafts::TracedState> &traced() const noexcept { return traced_; }

    /** @return Shape, kernels and device bank of a layer, or null for an attention layer. */
    HybridGDNLayerState *getGDNState(int layer) override;
    const HybridGDNLayerState *getGDNState(int layer) const override;
    /** @return The same object for every admitted seat: which seat a row uses is device data. */
    HybridGDNLayerState *getGDNSequenceState(int layer, int seat) override;

    /** @return Admitted seats. */
    int seats() const noexcept { return seats_; }
    /** @return Bytes of the state of one seat, all layers without gaps. */
    std::size_t seatBytes() const noexcept { return seat_bytes_; }
    /** @brief One state of a layer, with a place for every seat. */
    struct Span { float *bank; std::size_t bytes; };
    /** @return All states in the order of an image. */
    const std::vector<Span> &spans() const noexcept { return spans_; }
    /** @return Spans that a bank for this configuration has. */
    static std::size_t spanCount(const HybridKVCacheConfig &config, Drafts drafts = {});
    /** @brief Give a seat the state of a request without tokens. @return False for a wrong seat or stream. */
    [[nodiscard]] bool resetSeat(int seat, void *stream);
    /** @brief Copy a seat to @p image on the device. @param bytes Must be seatBytes(). */
    [[nodiscard]] bool copySeat(int seat, void *image, std::size_t bytes, void *stream) const;
    /** @brief Replace a seat with an image of copySeat(). */
    [[nodiscard]] bool loadSeat(int seat, const void *image, std::size_t bytes, void *stream);
    /** @return Layout of the recurrence and the global indices of the layers of an image; part of its identity. */
    std::vector<std::uint64_t> layoutIdentity() const;

private:
    /** @brief Call @p run with the address in the seat, the offset in an image and the bytes of each span. */
    template <class Run> bool eachSpan(int seat, void *stream, Run &&run) const;

    DeviceId device_;
    IBackend *backend_;
    int first_layer_ = 0, seats_ = 0;
    std::size_t seat_bytes_ = 0;
    HybridLayerMap layer_map_;
    // The kernels in the layers hold addresses in the arena, so the arena goes last.
    HybridGDNDeviceStateArena arena_;
    std::vector<HybridGDNLayerState> layers_;
    std::vector<Span> spans_;
    std::unique_ptr<DeviceWorkspaceManager> draft_memory_; ///< Hidden rows and traces.
    float *hidden_ = nullptr;
    std::vector<serving_drafts::TracedState> traced_;
};
} // namespace llaminar2
