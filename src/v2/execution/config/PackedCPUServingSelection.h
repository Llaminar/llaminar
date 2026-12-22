/**
 * @file PackedCPUServingSelection.h
 * @brief Typed selection of the packed CPU serving KV route.
 *
 * The packed route replaces the per-request ring KV with one PMA-admitted
 * paged pool whose seats are the serving slots. It is a serving-only owner:
 * ordinary single-request execution keeps the ring cache.
 *
 * The route requires HTTP serving on one original CPU participant, a graph
 * that binds serving pages for both append and attention, and a supported
 * pooled KV codec. Routed experts (MoE)
 * take the pool on that participant: every expert is resident there and its
 * placement is instance state that no seat, page or prefix carries; an
 * ExpertOverlay placement plan is not a single participant. A
 * hybrid model (recurrent layers beside attention) takes the pool when prefix
 * reuse is off: the pool holds its attention layers and a request-owned bank
 * holds its recurrent state. Hybrid prefix reuse needs recurrent checkpoints
 * at prefix boundaries, which the pool does not keep yet. MTP takes the pool
 * on an attention-only model with prefix reuse off: the predictor's shifted
 * history is a second page class beside the main history. MTP with prefix
 * reuse needs the shifted history retained with each prefix entry, and MTP on
 * a hybrid model needs the recurrent state rewound per rejected verifier row;
 * neither exists yet, so both keep the old path. No configuration value picks
 * between the ring and the packed pool. The prefix-cache configuration sizes
 * either route: on the packed pool the RAM budget bounds all KV in the pool,
 * the storage mode decides whether a disk tier exists, and disabling the
 * prefix cache turns prefix reuse off.
 *
 * Pooled and tier paths support only the needed codecs: FP32 is the oracle
 * and FP16 is the general production codec once its pooled view, append and
 * archive exist. Q16_1 is CPU-only (the CPU Auto default). Every codec a
 * user can select keeps a route: codecs whose pooled path has not landed yet
 * keep the ring. Until the Q16_1 archive lands, a Q16_1 instance requires the
 * disk tier off.
 *
 * The codec is not chosen here. The planner seals the resolved KV precision
 * into the packed table geometry; this file only decides whether the packed
 * owner exists.
 */
#pragma once

#include "execution/config/RuntimeConfig.h"
#include "models/ModelCapabilities.h"

#include <cctype>
#include <string>
#include <string_view>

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
        /** GGUF architecture whose graph owns KV append and attention. */
        std::string_view architecture;
        /** The model has routed experts (MoE). */
        bool routed_experts = false;
        /** MTP speculative decoding is enabled (the model has an admitted predictor). */
        bool mtp = false;
        /** The model has recurrent (GDN) layers beside its attention layers. */
        bool recurrent_layers = false;
        /** Prefix reuse is enabled (the prefix cache is on). */
        bool prefix_reuse = false;
        /** Resolved KV storage precision (never AUTO here). */
        ActivationPrecision kv_storage = ActivationPrecision::FP32;
        /** The prefix-cache configuration requests a disk tier. */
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
     * @return The selected route, or a refusal for a disk tier the packed
     *         codec cannot consume.
     */
    inline PackedCPUServingSelection resolvePackedCPUServingRoute(const PackedCPUServingFacts &facts)
    {
        const char *ring_reason = nullptr;
        if (!facts.serving)
            ring_reason = "the packed pool serves HTTP continuous batching only";
        else if (!facts.single_cpu_participant)
            ring_reason = "the packed pool requires one original, non-retained CPU continuation participant";
        else if (!modelCapabilitiesOf(facts.architecture).packed_cpu_kv)
            return {PackedCPUServingRoute::Ring,
                    "the " + std::string(facts.architecture) + " graph does not bind packed CPU KV pages", {}};
        else if (facts.mtp && facts.routed_experts)
            ring_reason = "the packed pool does not yet serve MTP rounds of a routed-expert model, "
                          "so MTP on a MoE model keeps the ring";
        else if (facts.recurrent_layers && facts.prefix_reuse)
            ring_reason = "the packed pool does not yet keep recurrent checkpoints at prefix boundaries, "
                          "so a hybrid model with prefix reuse keeps the ring";
        else if (facts.mtp && facts.recurrent_layers)
            ring_reason = "the packed pool does not yet rewind recurrent state for rejected MTP verifier rows, "
                          "so MTP on a hybrid model keeps the ring";
        else if (facts.mtp && facts.prefix_reuse)
            ring_reason = "the packed pool does not yet retain the shifted MTP history with prefix entries, "
                          "so MTP with prefix reuse keeps the ring";
        else if (!isPooledServingKVCodec(facts.kv_storage))
            ring_reason = "the packed pool implements the fp32 and q16_1 KV codecs so far "
                          "(the other codecs keep the ring until their pooled path lands)";
        if (ring_reason != nullptr)
            return PackedCPUServingSelection{PackedCPUServingRoute::Ring, ring_reason, {}};
        if (facts.disk_enabled && facts.kv_storage != ActivationPrecision::FP32)
            return PackedCPUServingSelection{PackedCPUServingRoute::Ring, {},
                "Packed CPU q16_1 KV has no disk archive yet, and prefix-cache storage "
                "'tiered' (the default) or 'disk' requests a disk tier; use --prefix-cache-storage ram"};
        return PackedCPUServingSelection{PackedCPUServingRoute::Packed, {}, {}};
    }

    /**
     * @brief Whether a runner keeps the ring MTP rollback checkpoint pool.
     *
     * Only a ring route does: on the packed pool rejected verifier rows are
     * never published (the accepted prefix is committed), and the pool's MTP
     * rollback state is the request-owned serving MTP state bank.
     * @param retains_mtp The runner retains MTP graph capacity.
     * @param packed The runner serves through the packed pool.
     */
    constexpr bool packedCPUServingKeepsRingMTPCheckpoints(bool retains_mtp, bool packed) noexcept
    {
        return retains_mtp && !packed;
    }

    /**
     * @brief MTP request envelope of a runner: how many requests one verifier may carry.
     *
     * A serving runner's seats are its concurrent requests, so its retained
     * MTP graphs (verifier rows, logits rows, workspaces) must cover every
     * seat; the configured request batch only describes a fixed cohort.
     * @param configured Configured MTP request batch (positive).
     * @param seats Serving seats of the runner.
     * @param serving Whether the runner serves HTTP requests.
     */
    constexpr int servingMTPRequestEnvelope(int configured, int seats, bool serving) noexcept
    {
        return serving && seats > configured ? seats : configured;
    }

    /** @return Whether the CPU packed pool keeps a disk tier for this storage mode. */
    constexpr bool packedCPUServingUsesDisk(const PrefixCacheRuntimeConfig &prefix) noexcept
    {
        // CPU storage table: device and ram keep prefixes in RAM (the pool);
        // disk and tiered add the disk tier.
        return prefix.enabled && prefix.disk_budget_bytes > 0 &&
               (prefix.storage_mode == PrefixCacheStorageMode::Disk ||
                prefix.storage_mode == PrefixCacheStorageMode::Tiered);
    }

    /**
     * @brief Per-instance disk subdirectory under the prefix-cache directory.
     *
     * Extent names carry no model identity, so two servers sharing the
     * default directory must never share an extent namespace: one instance
     * owns exactly the directory named by its model artifact identity, codec
     * and KV geometry, and teardown retires only its own typed extents.
     */
    inline std::string packedCPUServingDiskSubdirectory(std::string_view model_identity,
        ActivationPrecision codec, int layers, int kv_heads, int head_dim, int page_tokens)
    {
        std::string codec_name = activationPrecisionToString(codec);
        for (auto &c : codec_name)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return "pooled-kv." + std::string(model_identity) + "." +
               codec_name + ".l" + std::to_string(layers) +
               ".h" + std::to_string(kv_heads) + ".d" + std::to_string(head_dim) +
               ".p" + std::to_string(page_tokens);
    }

    /**
     * @brief Resolve the packed CPU pool limits from the prefix-cache config.
     *
     * On CPU, RAM is the pool: the RAM budget bounds all KV in it, running
     * requests and idle prefixes alike. An authored budget is exact; the
     * default adapts to hold one full-context request within what the
     * allocator admits. The disk budget and directory bound
     * the disk tier when the storage mode includes disk.
     */
    inline PagedKVTierLimits resolvePackedCPUServingLimits(const PrefixCacheRuntimeConfig &prefix)
    {
        PagedKVTierLimits limits;
        limits.pool_cap_bytes = prefix.ram_budget_bytes;
        limits.pool_cap_exact = prefix.ram_budget_authored;
        if (packedCPUServingUsesDisk(prefix))
        {
            limits.disk_cap_bytes = prefix.disk_budget_bytes;
            limits.disk_dir = prefix.disk_dir;
        }
        return limits;
    }

    /**
     * @brief Refusal for a RAM budget the packed pool cannot honour, or empty.
     *
     * Applies only after the packed route is selected: the pool reads zero as
     * "no cap", so zero is refused rather than admitting all remaining memory.
     * Ring routes keep their own handling of small budgets and are not
     * affected.
     */
    inline std::string packedCPUServingRamBudgetRefusal(const PrefixCacheRuntimeConfig &prefix)
    {
        if (prefix.ram_budget_bytes == 0)
            return "--prefix-cache-ram-budget-mb must be positive: the RAM budget is a finite upper limit "
                   "on the packed CPU KV pool";
        return {};
    }
} // namespace llaminar2
