/**
 * @file PackedCPUServingSelection.h
 * @brief Typed selection of the packed CPU serving KV route.
 *
 * The packed route replaces the per-request ring KV with one PMA-admitted
 * paged pool whose seats are the serving slots. It is a serving-only owner:
 * ordinary single-request execution keeps the ring cache.
 *
 * The route follows from typed topology and codec facts alone: HTTP serving
 * on one original CPU participant running a dense attention-only model
 * without MTP, with a supported pooled KV codec. No configuration value picks
 * between the ring and the packed pool. The paged-KV pool controls only bound
 * the packed pool, so authoring one where the facts select the ring is a
 * precise refusal rather than an inert setting.
 *
 * Pooled and tier paths support only the needed codecs: FP32 is the oracle
 * and FP16 is the general production codec once its pooled view, append and
 * archive exist. Q16_1 is a CPU-only exception (the CPU Auto default).
 * Design §7.1 gives every pooled codec, including Q16_1, native archive
 * sections; until the Q16_1 archive lands, a Q16_1 instance requires the
 * disk tier off. Other ring codecs (TQ, Q8_1) are not extended to the
 * pooled route.
 *
 * The codec is not chosen here. The planner seals the resolved KV precision
 * into the packed table geometry; this file only decides whether the packed
 * owner exists.
 */
#pragma once

#include "execution/config/RuntimeConfig.h"

#include <string>

namespace llaminar2
{
    /** @brief The KV owner a CPU serving runner materializes. */
    enum class PackedCPUServingRoute
    {
        Ring,   ///< Per-request ring KV cache (non-serving or other topologies).
        Packed, ///< One PMA-admitted paged pool with serving-slot seats.
    };

    /** @brief Startup facts the selection reads; no defaults are implied. */
    struct PackedCPUServingFacts
    {
        /** Whether the process serves HTTP requests (continuous batching). */
        bool serving = false;
        /** Exactly one original, non-retained CPU participant on one rank. */
        bool single_cpu_participant = false;
        /** Dense attention-only model with MTP disabled. */
        bool dense_attention_without_mtp = false;
        /** Resolved KV storage precision (never AUTO here). */
        ActivationPrecision kv_storage = ActivationPrecision::FP32;
        /** An explicit pool cap was authored (bounds the packed pool only). */
        bool pool_cap_authored = false;
        bool disk_enabled = false;
    };

    /** @brief One selection result: a route or a precise refusal. */
    struct PackedCPUServingSelection
    {
        PackedCPUServingRoute route = PackedCPUServingRoute::Ring;
        /** Why the facts select the ring (diagnostic; empty for packed). */
        std::string ring_reason;
        std::string refusal;

        bool ok() const noexcept { return refusal.empty(); }
        bool packed() const noexcept { return ok() && route == PackedCPUServingRoute::Packed; }
    };

    /**
     * @brief Whether a resolved KV storage precision has a pooled route.
     *
     * The single admission set for pooled and tier paths. FP16 joins only
     * when its pooled view, append and archive are implemented.
     */
    constexpr bool isPooledServingKVCodec(ActivationPrecision precision) noexcept
    {
        return precision == ActivationPrecision::FP32 ||
               precision == ActivationPrecision::Q16_1; // CPU-only exception.
    }

    /**
     * @brief Resolve the CPU serving KV route from typed startup facts.
     * @param facts Resolved startup facts.
     * @return The selected route, or a refusal for a pool cap authored where
     *         the facts select the ring, or a disk tier the codec cannot
     *         consume.
     */
    inline PackedCPUServingSelection resolvePackedCPUServingRoute(const PackedCPUServingFacts &facts)
    {
        const char *ring_reason = nullptr;
        if (!facts.serving)
            ring_reason = "the packed pool serves HTTP continuous batching only";
        else if (!facts.single_cpu_participant)
            ring_reason = "the packed pool requires one original, non-retained CPU continuation participant";
        else if (!facts.dense_attention_without_mtp)
            ring_reason = "the packed pool currently requires a dense attention-only model without MTP";
        else if (!isPooledServingKVCodec(facts.kv_storage))
            ring_reason = "the packed pool supports the fp32 and q16_1 KV codecs only "
                          "(fp16 until its pooled path lands, q8_1 and tq are ring-only)";
        if (ring_reason != nullptr)
        {
            PackedCPUServingSelection ring{PackedCPUServingRoute::Ring, ring_reason, {}};
            if (facts.pool_cap_authored)
                ring.refusal = std::string("--paged-kv-pool-mode cap bounds the packed KV pool, "
                                           "which this run does not use: ") + ring_reason;
            return ring;
        }
        if (facts.disk_enabled && facts.kv_storage != ActivationPrecision::FP32)
            return PackedCPUServingSelection{PackedCPUServingRoute::Ring, {},
                "Packed CPU q16_1 KV disk archive is not implemented yet; disable the paged KV disk tier or select fp32 KV storage"};
        return PackedCPUServingSelection{PackedCPUServingRoute::Packed, {}, {}};
    }
} // namespace llaminar2
