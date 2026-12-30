/**
 * @file PackedCPUServingSelection.h
 * @brief Typed selection of the packed CPU serving KV route.
 *
 * The packed route replaces the per-request ring KV with one PMA-admitted
 * paged pool whose seats are the serving slots. It is a serving-only owner:
 * ordinary single-request execution keeps the ring cache.
 *
 * The route requires serving on one original CPU participant per rank and a
 * graph that binds serving pages for both append and attention. With tensor
 * parallelism over MPI ranks every rank has a pool for its own shard of the KV,
 * and all of them make the same decisions (ServingRanks.h). Routed experts (MoE)
 * take the pool on that participant: every expert is resident there and its
 * placement is instance state that no seat, page or prefix carries; an
 * ExpertOverlay placement plan is not a single participant. A
 * hybrid model (recurrent layers beside attention) takes the pool too: the
 * pool holds its attention layers and a request-owned bank holds its recurrent
 * state. Its prefixes are reusable only at boundaries where a recurrent
 * checkpoint was saved. With MTP the predictor's shifted history is a second
 * page class whose pages are kept, shared and moved with those of the main
 * history. No configuration value picks
 * between the ring and the packed pool. The prefix-cache configuration sizes
 * either route: on the packed pool the RAM budget bounds all KV in the pool,
 * the storage mode decides whether a disk tier exists, and disabling the
 * prefix cache turns prefix reuse off.
 *
 * Every KV codec a user can select has a page layout, and pages keep its
 * native bytes in RAM and on disk.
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
#include <utility>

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
        /** One original, non-retained CPU participant on every rank that runs the model. */
        bool single_cpu_participant = false;
        /** The model drafts with a DeepSeek-V4 drafter, which serves one request at a time. */
        bool drafter = false;
        /** Ranks among which tensor parallelism splits that participant's model. */
        int ranks = 1;
        /** With more than one rank: what the ranks cannot do together yet, or empty. */
        std::string_view unsharded_feature = {};
        /** GGUF architecture whose graph owns KV append and attention. */
        std::string_view architecture;
    };

    /** @brief KV owner selection; tier limits are admitted by the selected owner. */
    struct PackedCPUServingSelection
    {
        PackedCPUServingRoute route = PackedCPUServingRoute::Ring;
        /** Why the facts select the ring (diagnostic; empty for packed). */
        std::string ring_reason;

        bool packed() const noexcept { return route == PackedCPUServingRoute::Packed; }
    };

    /**
     * @brief Resolve the CPU serving KV route from typed startup facts.
     * @param facts Resolved startup facts.
     * @return The graph-compatible route, independent of its tier limits.
     */
    inline PackedCPUServingSelection resolvePackedCPUServingRoute(const PackedCPUServingFacts &facts)
    {
        std::string ring_reason;
        if (!facts.serving)
            ring_reason = "the packed pool belongs to serving sessions; this command drives the runner directly";
        else if (!facts.single_cpu_participant)
            ring_reason = "the packed pool requires one original, non-retained CPU continuation participant";
        else if (facts.drafter)
            ring_reason = "a DeepSeek-V4 drafter serves one request at a time; --parallel 2 or more, or --no-mtp, serves without it";
        else if (facts.ranks > 1 && !facts.unsharded_feature.empty())
            ring_reason = "continuous batching over " + std::to_string(facts.ranks) + " ranks does not support " +
                          std::string(facts.unsharded_feature) + " yet";
        else if (!modelCapabilitiesOf(facts.architecture).packed_cpu_kv)
            return {PackedCPUServingRoute::Ring,
                    "the " + std::string(facts.architecture) + " graph does not bind packed CPU KV pages"};
        if (!ring_reason.empty())
            return {PackedCPUServingRoute::Ring, std::move(ring_reason)};
        return {PackedCPUServingRoute::Packed, {}};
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
     * With MTP a page also holds the predictor's history. Every rank
     * of several has a directory for its heads and its layers.
     */
    inline std::string packedCPUServingDiskSubdirectory(std::string_view model_identity,
        ActivationPrecision codec, int layers, int kv_heads, int head_dim, int page_tokens, bool mtp = false,
        int rank = 0, int ranks = 1, int first_layer = 0)
    {
        std::string codec_name = activationPrecisionToString(codec);
        for (auto &c : codec_name)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return "pooled-kv." + std::string(model_identity) + "." +
               codec_name + ".l" + std::to_string(layers) +
               ".h" + std::to_string(kv_heads) + ".d" + std::to_string(head_dim) +
               ".p" + std::to_string(page_tokens) + (mtp ? ".mtp" : "") +
               (ranks > 1 ? ".r" + std::to_string(rank) + "of" + std::to_string(ranks) : "") +
               (first_layer ? ".s" + std::to_string(first_layer) : "");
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
        // Bounds the prefix index, not the tiers: their byte budgets decide
        // what stays. Each entry costs one page-table root and its tokens.
        limits.idle_prefixes = prefix.enabled ? 256 : 0;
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
