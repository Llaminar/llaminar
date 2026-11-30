/**
 * @file PackedCPUServingSelection.h
 * @brief Typed selection of the packed CPU serving KV route.
 *
 * The packed route replaces the per-request ring KV with one PMA-admitted
 * paged pool whose seats are the serving slots. It is a serving-only owner:
 * ordinary single-request execution keeps the ring cache.
 *
 * Selection is one pure decision over typed startup facts so the runner,
 * tests and diagnostics share one rule:
 * - Auto selects the packed route for HTTP serving on one original CPU
 *   participant running a dense attention-only model without MTP, when the
 *   resolved KV storage is a supported pooled codec. Other topologies and
 *   codecs keep their existing ring implementation.
 * - Cap is an explicit opt-in: any ineligible fact is a precise refusal.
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
        PagedKVPoolBudgetMode pool_budget_mode = PagedKVPoolBudgetMode::Auto;
        /** Whether the process serves HTTP requests (continuous batching). */
        bool serving = false;
        /** Exactly one original, non-retained CPU participant on one rank. */
        bool single_cpu_participant = false;
        /** Dense attention-only model with MTP disabled. */
        bool dense_attention_without_mtp = false;
        /** Resolved KV storage precision (never AUTO here). */
        ActivationPrecision kv_storage = ActivationPrecision::FP32;
        bool disk_enabled = false;
    };

    /** @brief One selection result: a route or a precise refusal. */
    struct PackedCPUServingSelection
    {
        PackedCPUServingRoute route = PackedCPUServingRoute::Ring;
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
     * @return The selected route, or a refusal for an explicit Cap that
     *         cannot be honoured or a disk tier the codec cannot consume.
     */
    inline PackedCPUServingSelection resolvePackedCPUServingRoute(const PackedCPUServingFacts &facts)
    {
        const bool cap = facts.pool_budget_mode == PagedKVPoolBudgetMode::Cap;
        const auto refuse = [](std::string reason) {
            return PackedCPUServingSelection{PackedCPUServingRoute::Ring, std::move(reason)};
        };
        const auto ring = PackedCPUServingSelection{PackedCPUServingRoute::Ring, {}};
        // Auto only replaces the ring where the packed owner is consumed: the
        // continuous-batching serving rows. Cap keeps its explicit meaning.
        if (!cap && !facts.serving)
            return ring;
        if (!facts.single_cpu_participant)
            return cap ? refuse("Packed CPU serving requires one original, non-retained CPU continuation participant")
                       : ring;
        if (!facts.dense_attention_without_mtp)
            return cap ? refuse("Packed CPU serving currently requires a dense attention-only model without MTP")
                       : ring;
        if (!isPooledServingKVCodec(facts.kv_storage))
            return cap ? refuse("Packed CPU serving supports the pooled fp32 and q16_1 KV codecs only; "
                                "ring-only codecs (fp16 until its pooled path lands, q8_1, tq) are not pooled")
                       : ring;
        if (facts.disk_enabled && facts.kv_storage != ActivationPrecision::FP32)
            return refuse("Packed CPU q16_1 KV disk archive is not implemented yet; disable the paged KV disk tier or select fp32 KV storage");
        return PackedCPUServingSelection{PackedCPUServingRoute::Packed, {}};
    }
} // namespace llaminar2
