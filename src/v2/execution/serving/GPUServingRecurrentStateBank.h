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

#include <array>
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

/**
 * @brief Optional per-seat sparse attention and PLE lexical state (Qwen4Exp) owned alongside GDN state.
 *
 * Stored in the same seat-state span list so checkpoints, RAM/disk tiers, suspension, and MTP draft
 * settlement handle QSA incomplete-pool keys and PLE histories atomically with GDN state.
 */
struct GPUServingSparseSeatState
{
    int sparse_layers = 0;      ///< Main QSA layers (0 when absent).
    int pool_size = 4;          ///< Compression ratio (incomplete-pool tail rows, 4 for Qwen4Exp).
    int index_dim = 128;        ///< Floats per raw index key (128 for Qwen4Exp).
    int residual_width = 0;     ///< PLE convolution channels (4 * d_model for Qwen4Exp).
    int ple_conv_history = 0;   ///< PLE convolution history rows (9 for Qwen4Exp).
    int ple_token_history = 0;  ///< PLE hash history tokens (2 for Qwen4Exp).
    std::int32_t ple_eos = 0;   ///< Reset token filling PLE token history on new seats.

    [[nodiscard]] bool enabled() const noexcept { return sparse_layers > 0 || ple_token_history > 0 || ple_conv_history > 0; }
    [[nodiscard]] std::size_t partialKeyFloatsPerLayer() const noexcept
    {
        return static_cast<std::size_t>(pool_size) * static_cast<std::size_t>(index_dim);
    }
    [[nodiscard]] std::size_t seatBytes() const noexcept
    {
        if (!enabled()) return 0u;
        const std::size_t qsa = static_cast<std::size_t>(sparse_layers) * partialKeyFloatsPerLayer() * sizeof(float);
        const std::size_t ple_tok = static_cast<std::size_t>(ple_token_history) * sizeof(std::int32_t);
        const std::size_t ple_conv = static_cast<std::size_t>(ple_conv_history) * static_cast<std::size_t>(residual_width) * sizeof(float);
        return qsa + ple_tok + ple_conv;
    }
    [[nodiscard]] std::size_t spanCount() const noexcept
    {
        if (!enabled()) return 0u;
        return static_cast<std::size_t>(sparse_layers) + (ple_token_history > 0 ? 1u : 0u) + (ple_conv_history > 0 ? 1u : 0u);
    }
};

class GPUServingRecurrentStateBank final : public GPUServingSeatStates, public IGDNLiveStateSource
{
public:
    using Drafts = GPUServingDraftRows;
    using Sparse = GPUServingSparseSeatState;
    /**
     * @brief Claim, allocate and clear the state of every seat, and create the kernels of each layer.
     * @param config Hybrid layer map and geometry of this participant.
     * @param initialization_stream Exact stream that clears the bank.
     * @throws std::invalid_argument for a device that is no GPU, a model without recurrent layers, no seats, or a
     *         layer with two state geometries: a single GPU has one, and seats are addressed by its size.
     */
    GPUServingRecurrentStateBank(const HybridKVCacheConfig &config, int seats, DeviceId device, void *initialization_stream,
                                 std::shared_ptr<PhysicalMemoryAuthority> authority, Drafts drafts = {}, Sparse sparse = {});

    /** @return Bytes the bank claims as PhysicalMemoryOwner::RecurrentLiveState. */
    static std::size_t physicalBytes(const HybridKVCacheConfig &config, int seats, Drafts drafts = {}, Sparse sparse = {});
    /** @return The part of them that a predictor adds. */
    static std::size_t draftBytes(const HybridGDNStateGeometry &geometry, int recurrent_layers, int conv_kernel, int seats, Drafts drafts, Sparse sparse = {});
    /** @return The part of them that per-seat sparse QSA + PLE state adds (excluding draft traces). */
    static std::size_t sparseBytes(int seats, Sparse sparse);

    /** @return Shape, kernels and device bank of a layer, or null for an attention layer. */
    HybridGDNLayerState *getGDNState(int layer) override;
    const HybridGDNLayerState *getGDNState(int layer) const override;
    /** @return The same object for every admitted seat: which seat a row uses is device data. */
    HybridGDNLayerState *getGDNSequenceState(int layer, int seat) override;

    /** @return Per-seat incomplete-pool raw index keys [seats, pool_size, index_dim] for sparse layer @p sparse_index, or null. */
    float *qsaPartialKeysBank(int sparse_index) const noexcept;
    /** @return Per-row verifier raw-key trace [most_rows, index_dim] for sparse layer @p sparse_index, or null without drafts. */
    float *qsaPartialKeysTrace(int sparse_index) const noexcept;
    /** @return Per-seat PLE token history [seats, ple_token_history], or null. */
    std::int32_t *pleTokenHistoryBank() const noexcept { return ple_tokens_bank_; }
    /** @return Per-row verifier PLE token trace [most_rows], or null without drafts. */
    std::int32_t *pleTokenHistoryTrace() const noexcept { return ple_tokens_trace_; }
    /** @return Per-seat PLE convolution history [seats, ple_conv_history, residual_width], or null. */
    float *pleConvHistoryBank() const noexcept { return ple_conv_bank_; }
    /** @return Per-row verifier PLE normalized-row trace [most_rows, residual_width], or null without drafts. */
    float *pleConvHistoryTrace() const noexcept { return ple_conv_trace_; }
    /** @return Sparse seat state configuration (disabled if non-sparse model). */
    const Sparse &sparseConfig() const noexcept { return sparse_; }

    /** @return Spans that a bank for this configuration has. */
    static std::size_t spanCount(const HybridKVCacheConfig &config, Drafts drafts = {}, Sparse sparse = {});
    /** @return Layout of the recurrence and the global indices of the layers of an image; part of its identity. */
    std::vector<std::uint64_t> layoutIdentity() const;

private:
    int first_layer_ = 0;
    HybridLayerMap layer_map_;
    Sparse sparse_{};
    std::array<std::int32_t, 2> ple_eos_template_{0, 0}; ///< Host template copied once to ple_tokens_reset_ at setup.
    // The kernels in the layers hold addresses in the arena, so the arena goes last.
    HybridGDNDeviceStateArena arena_;
    std::vector<HybridGDNLayerState> layers_;
    std::unique_ptr<DeviceWorkspaceManager> sparse_memory_; ///< QSA partial keys + PLE token/conv histories + reset template.
    std::unique_ptr<DeviceWorkspaceManager> draft_memory_;  ///< Hidden rows and traces.
    std::vector<float *> qsa_partial_banks_;
    std::vector<float *> qsa_partial_traces_;
    std::int32_t *ple_tokens_bank_ = nullptr;
    std::int32_t *ple_tokens_reset_ = nullptr;
    std::int32_t *ple_tokens_trace_ = nullptr;
    float *ple_conv_bank_ = nullptr;
    float *ple_conv_trace_ = nullptr;
};
} // namespace llaminar2
