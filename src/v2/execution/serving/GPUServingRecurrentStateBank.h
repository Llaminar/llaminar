/**
 * @file GPUServingRecurrentStateBank.h
 * @brief Recurrent (GDN) state of every serving seat of a hybrid model on one GPU.
 *
 * What holds for the state of all models is in GPUServingSeatStates.h. A captured body finds the place of each of its
 * requests with SeatStateScope.
 */
#pragma once

#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/serving/GPUServingSeatStates.h"
#include "kernels/HybridGDNDeviceStateArena.h"
#include "kernels/HybridKVCacheConfig.h"
#include "kernels/IGDNLiveStateSource.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace llaminar2
{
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
class GPUServingRecurrentStateBank final : public GPUServingSeatStates, public IGDNLiveStateSource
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

    /** @return Bytes the bank claims as PhysicalMemoryOwner::RecurrentLiveState. */
    static std::size_t physicalBytes(const HybridKVCacheConfig &config, int seats, Drafts drafts = {});
    /** @return The part of them that a predictor adds. */
    static std::size_t draftBytes(const HybridGDNStateGeometry &geometry, int recurrent_layers, int conv_kernel, int seats, Drafts drafts);

    /** @return Shape, kernels and device bank of a layer, or null for an attention layer. */
    HybridGDNLayerState *getGDNState(int layer) override;
    const HybridGDNLayerState *getGDNState(int layer) const override;
    /** @return The same object for every admitted seat: which seat a row uses is device data. */
    HybridGDNLayerState *getGDNSequenceState(int layer, int seat) override;

    /** @return Spans that a bank for this configuration has. */
    static std::size_t spanCount(const HybridKVCacheConfig &config, Drafts drafts = {});
    /** @return Layout of the recurrence and the global indices of the layers of an image; part of its identity. */
    std::vector<std::uint64_t> layoutIdentity() const;

private:
    int first_layer_ = 0;
    HybridLayerMap layer_map_;
    // The kernels in the layers hold addresses in the arena, so the arena goes last.
    HybridGDNDeviceStateArena arena_;
    std::vector<HybridGDNLayerState> layers_;
    std::unique_ptr<DeviceWorkspaceManager> draft_memory_; ///< Hidden rows and traces.
};
} // namespace llaminar2
