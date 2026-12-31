/**
 * @file IGDNLiveStateSource.h
 * @brief Narrow read/write access to the live recurrent (GDN) state of one participant.
 *
 * A hybrid model graph needs, per GDN layer, the layer's state template
 * (shape, recurrence layout and the conv/recurrence kernel instances) and the
 * live recurrent/conv state of each request it executes. Two owners provide
 * that today:
 *
 *  - the hybrid ring KV caches (`IHybridKVCache`), which also own ring KV;
 *  - the serving recurrent state bank (`CPUServingRecurrentStateBank`), which
 *    owns request recurrent state beside the paged KV pool and no KV at all.
 *
 * The graph reads recurrent state only through this interface, so it never
 * depends on which owner holds the bytes. The owner remains the lifecycle and
 * physical-memory authority; this interface lends pointers for one graph
 * construction and never transfers ownership.
 */
#pragma once

namespace llaminar2
{
    struct HybridGDNLayerState;

    /** @brief Live recurrent state of one participant, addressed by model layer and request seat. */
    class IGDNLiveStateSource
    {
    public:
        virtual ~IGDNLiveStateSource() = default;

        /**
         * @brief Layer template and request zero's live state for one GDN layer.
         * @param layer Global model layer index.
         * @return The layer's state (shape, layout, kernels and seat-0 vectors),
         *         or null for a full-attention layer.
         */
        virtual HybridGDNLayerState *getGDNState(int layer) = 0;
        /** @copydoc getGDNState(int) */
        virtual const HybridGDNLayerState *getGDNState(int layer) const = 0;

        /**
         * @brief Live recurrent/conv state of one request seat for one GDN layer.
         *
         * Seat 0 is getGDNState(). An owner admitted for several concurrent
         * requests keeps one independent recurrent/conv state per seat, so
         * continuous-batching rows never share recurrent history.
         * @param layer Global model layer index.
         * @param seq_idx Request seat.
         * @return Null for a full-attention layer or a seat without its own state.
         */
        virtual HybridGDNLayerState *getGDNSequenceState(int layer, int seq_idx)
        {
            return seq_idx == 0 ? getGDNState(layer) : nullptr;
        }
    };
} // namespace llaminar2
