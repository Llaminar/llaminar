/**
 * @file CPUServingRecurrentStateBank.h
 * @brief Request-owned recurrent (GDN) state of a hybrid model served on the paged KV pool.
 *
 * Ownership. On the pooled serving route the KV page pool holds only the
 * attention layers. Recurrent state does not grow with the context, so it is
 * not paged (design: "state that does not grow with the context is not paged;
 * recurrent state is a snapshot owned by the request"). This bank owns one
 * fixed recurrent/conv state per serving seat and per GDN layer, and nothing
 * else: no KV, no ring, no prefix copies.
 *
 * Lifecycle.
 *  - Construction claims the exact bytes as `PhysicalMemoryOwner::RecurrentLiveState`
 *    from `PhysicalMemoryAuthority` *before* allocating any vector. The same
 *    owner line was priced into the startup BOM, so the claim cannot exceed
 *    admitted capacity. The lease member is declared first, so it is released
 *    only after every vector has been destroyed.
 *  - `resetSeat()` zeroes one seat. The session calls it when a seat is retired
 *    and before a new request runs in it, so no request inherits recurrent history.
 *  - The GDN kernel instances are instance state: one short-convolution and one
 *    recurrence kernel per GDN layer, shared by every seat (the per-seat state
 *    is passed to the kernel by pointer at each forward).
 *
 * Addressing. Layers are global model layer indices (the graph's own index).
 * Seat 0 is `getGDNState()`, which also carries the layer's kernels and shape.
 * This matches `IHybridKVCache`, so the graph reads both owners through
 * `IGDNLiveStateSource` with one code path.
 *
 * Arithmetic. The bank stores the CPU host layout (`CPUGDNStateLayout`,
 * key-major recurrence) that the CPU ring cache uses, so a request computes
 * the same bytes whichever owner holds its state.
 */
#pragma once

#include "kernels/HybridKVCacheConfig.h"
#include "kernels/IGDNLiveStateSource.h"
#include "planning/PhysicalMemoryAuthority.h"

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace llaminar2
{
    class PagedKVSection;

    /** @brief Provenance expected by the participant, not inferred from disk bytes. */
    struct RecurrentPrefixBoundary
    {
        std::uint64_t tokens;
        std::uint64_t trust_domain;
        std::uint64_t ancestry_id;
    };

    class CPUServingRecurrentStateBank final : public IGDNLiveStateSource
    {
    public:
        /**
         * @brief Claim, allocate and zero the recurrent state of every seat.
         * @param config Hybrid layer map and GDN geometry of this participant
         *        (CPU key-major recurrence layout; first_layer_index is the
         *        participant's first global layer).
         * @param seats Concurrent serving seats; must be positive.
         * @param device CPU participant that executes the graph.
         * @param authority Rank-local physical memory authority; must be non-null.
         * @throws std::invalid_argument for a non-CPU device, a non-hybrid
         *         config, a non-key-major layout or a non-positive seat count.
         * @throws whatever PhysicalMemoryAuthority throws when the claim does
         *         not fit the admitted RecurrentLiveState line.
         */
        CPUServingRecurrentStateBank(const HybridKVCacheConfig &config, int seats, DeviceId device,
                                     PhysicalMemoryAuthority &authority);

        CPUServingRecurrentStateBank(const CPUServingRecurrentStateBank &) = delete;
        CPUServingRecurrentStateBank &operator=(const CPUServingRecurrentStateBank &) = delete;

        /**
         * @brief Exact physical bytes the bank claims for a configuration.
         *
         * Equal to the CPU recurrent line `PersistentStateMemoryEstimator`
         * prices: one local GDN payload per seat.
         */
        static std::size_t physicalBytes(const HybridKVCacheConfig &config, int seats);

        /** @copydoc IGDNLiveStateSource::getGDNState */
        HybridGDNLayerState *getGDNState(int layer) override;
        /** @copydoc IGDNLiveStateSource::getGDNState */
        const HybridGDNLayerState *getGDNState(int layer) const override;
        /** @copydoc IGDNLiveStateSource::getGDNSequenceState */
        HybridGDNLayerState *getGDNSequenceState(int layer, int seq_idx) override;

        /**
         * @brief Zero the recurrent and conv state of one seat in every GDN layer.
         * @return False for a seat outside the admitted range.
         */
        bool resetSeat(int seat) noexcept;

        /**
         * @brief Pack a committed seat for the prefix owner in global layer order.
         * Copies only phase, checkpoint, live raw history and convolution. Kernel
         * pointers, inactive capacity and another request's state never leave the bank.
         */
        std::vector<PagedKVSection> exportPrefix(int seat, RecurrentPrefixBoundary boundary) const;

        /**
         * @brief Restore one whole participant's GDN state into an exclusive seat.
         * Refuses mismatched shape, ancestry, boundary or layer order before
         * changing any byte. The owning session must exclude concurrent forwards.
         */
        bool importPrefix(int seat, RecurrentPrefixBoundary boundary,
                          std::span<const PagedKVSection> sections);

        /** @return FP32 extent of one complete seat image, every GDN layer in global order. */
        std::size_t seatFloats() const noexcept;
        /** @brief Copy a committed seat's complete physical state. @return False on a wrong seat or extent. */
        bool copySeat(int seat, std::span<float> image) const noexcept;
        /** @brief Replace an exclusive seat with a copySeat() image. @return False, seat unchanged, on a wrong extent. */
        bool loadSeat(int seat, std::span<const float> image) noexcept;
        /** @return One layer (bank order) of a copySeat() image in the durable packed format. */
        PagedKVSection packLayer(std::span<const float> image, int index, RecurrentPrefixBoundary boundary) const;
        /** @return Body bytes of packLayer(), without building it. */
        std::size_t packedLayerBytes(std::span<const float> image, int index) const;
        /** @return Global GDN layer indices in bank order. */
        std::vector<int> recurrentLayerIds() const;
        /** @return Global full-attention layer indices in pool order. */
        std::vector<int> attentionLayerIds() const;

        /** @brief Zero every seat (session open). */
        void resetAll() noexcept;

        /** @return Admitted seat count. */
        int seats() const noexcept { return seats_; }
        /** @return GDN layers owned by this participant. */
        int gdnLayers() const noexcept { return layer_map_.gdnLayerCount(); }
        /** @return Full-attention layers of this participant (the pool's layer count). */
        int attentionLayers() const noexcept { return layer_map_.kvLayerCount(); }

    private:
        /** @return Bank index of a global layer, or -1 for a full-attention or foreign layer. */
        int gdnIndex(int layer) const noexcept;
        /** @brief Serialize one layer from its recurrence and convolution storage. */
        PagedKVSection pack(int index, const float *recurrence, const float *conv,
                            RecurrentPrefixBoundary boundary) const;
        /** @return The layer's float offset inside a seat image. */
        std::size_t imageOffset(std::span<const float> image, int index) const;

        // Declared first: destroyed last, after every vector below is freed.
        PhysicalMemoryAllocationLease lease_;
        int first_layer_ = 0;
        int seats_ = 0;
        HybridLayerMap layer_map_;
        /// seat_states_[seat][gdn_index]; seat 0 also owns the layer kernels.
        std::vector<std::vector<HybridGDNLayerState>> seat_states_;
    };
} // namespace llaminar2
