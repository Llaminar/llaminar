/**
 * @file ROCmFastFullNativeHCFFN.h
 * @brief Sharded single-codebook-pair fast full HC/FFN kernel dispatch for ROCm.
 *
 * Each sharded specialization compiles only its exact (Gate, Down, Shared)
 * physical decoder pair (plus optional dynamic EXPANDED_INT8_MIN promotion),
 * keeping instruction footprint inside the L1 I-cache, eliminating SGPR spills
 * and generic flat LDS accesses, and covering every quantization codebook and
 * arbitrary ROCm topology without falling back to narrow model-specific layouts.
 */
#pragma once

#include "ROCmFullNativeHCFFN.h"
#include <algorithm>
#include <cstddef>

namespace llaminar2::rocm {

/** @brief Lookup primary and mixed production codebook pairs in Shard 0. */
const void* fastFullNativeHCFFNShard0Function(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup L1I-compact primary Q4_K/Q5_K/Q6_K/Q8_0 pairs in Shard 0. */
const void* fastFullNativeHCFFNShard0CompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup homogeneous standard K-quant and legacy codebook pairs in Shard 1a. */
const void* fastFullNativeHCFFNShard1aFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup L1I-compact homogeneous standard K-quant and legacy pairs in Shard 1a. */
const void* fastFullNativeHCFFNShard1aCompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup Q2_K/Q8_0 and mixed GGUF codebook pairs in Shard 1b. */
const void* fastFullNativeHCFFNShard1bFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup L1I-compact Q2_K/Q8_0 and mixed GGUF codebook pairs in Shard 1b. */
const void* fastFullNativeHCFFNShard1bCompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup Unsloth IQ3_XXS/IQ4_XS mixed tuples (Q6_K/Q8_0 & Q8_0/Q8_0 shared) in Shard IQa. */
const void* fastFullNativeHCFFNShardIQaFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup L1I-compact Unsloth IQ3_XXS/IQ4_XS mixed tuples in Shard IQa. */
const void* fastFullNativeHCFFNShardIQaCompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup Unsloth IQ2_S/IQ3_S mixed tuples in Shard IQb. */
const void* fastFullNativeHCFFNShardIQbFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup L1I-compact Unsloth IQ2_S/IQ3_S mixed tuples in Shard IQb. */
const void* fastFullNativeHCFFNShardIQbCompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup Unsloth IQ2_XXS/IQ2_XS/Q2_0 mixed tuples, UD-IQ1_S mixed Gate/Up, and homogeneous IQ4_XS/MXFP4/Q2_0 in Shard IQc. */
const void* fastFullNativeHCFFNShardIQcFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup L1I-compact Unsloth IQ2_XXS/IQ2_XS/Q2_0 & homogeneous IQ4_XS/MXFP4/Q2_0 in Shard IQc. */
const void* fastFullNativeHCFFNShardIQcCompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup homogeneous IQ-grid codebook pairs in Shard 2. */
const void* fastFullNativeHCFFNShard2Function(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Lookup L1I-compact homogeneous IQ-grid codebook pairs in Shard 2. */
const void* fastFullNativeHCFFNShard2CompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Slow compatibility-layer dynamic all-codebook entry for unseen custom GGUF mixes. */
const void* fastFullNativeHCFFNCompatFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Slow compatibility-layer L1I-compact dynamic all-codebook entry for unseen custom GGUF mixes. */
const void* fastFullNativeHCFFNCompatCompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept;

/** @brief Return true iff @p fn is one of the slow compatibility-layer dynamic kernels. */
bool isFastFullNativeHCFFNCompatFunction(const void* fn) noexcept;

/**
 * @brief Resolve a compile-time specialized fast full HC/FFN kernel for sealed execution masks.
 * @param execution Immutable per-role physical codebook execution masks.
 * @return Compiled specialized kernel entry, or nullptr if unspecialized.
 */
inline const void* fastFullNativeHCFFNSpecializedFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    if (const void* fn = fastFullNativeHCFFNShard0Function(execution)) return fn;
    if (const void* fn = fastFullNativeHCFFNShard1aFunction(execution)) return fn;
    if (const void* fn = fastFullNativeHCFFNShard1bFunction(execution)) return fn;
    if (const void* fn = fastFullNativeHCFFNShardIQaFunction(execution)) return fn;
    if (const void* fn = fastFullNativeHCFFNShardIQbFunction(execution)) return fn;
    if (const void* fn = fastFullNativeHCFFNShardIQcFunction(execution)) return fn;
    return fastFullNativeHCFFNShard2Function(execution);
}

/**
 * @brief Resolve a compile-time specialized L1I-compact fast full HC/FFN kernel for sealed execution masks.
 * @param execution Immutable per-role physical codebook execution masks.
 * @return Compiled specialized compact kernel entry, or nullptr if unspecialized.
 */
inline const void* fastFullNativeHCFFNSpecializedCompactFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    if (const void* fn = fastFullNativeHCFFNShard0CompactFunction(execution)) return fn;
    if (const void* fn = fastFullNativeHCFFNShard1aCompactFunction(execution)) return fn;
    if (const void* fn = fastFullNativeHCFFNShard1bCompactFunction(execution)) return fn;
    if (const void* fn = fastFullNativeHCFFNShardIQaCompactFunction(execution)) return fn;
    if (const void* fn = fastFullNativeHCFFNShardIQbCompactFunction(execution)) return fn;
    if (const void* fn = fastFullNativeHCFFNShardIQcCompactFunction(execution)) return fn;
    return fastFullNativeHCFFNShard2CompactFunction(execution);
}

/**
 * @brief Resolve the exact sharded fast full HC/FFN kernel (specialized first, compat layer last).
 * @param execution Immutable per-role physical codebook execution masks.
 * @return Compiled specialized kernel entry, or compatibility-layer dynamic entry for unseen mixes.
 */
inline const void* fastFullNativeHCFFNKernelFunction(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    if (const void* fn = fastFullNativeHCFFNSpecializedFunction(execution)) return fn;
    return fastFullNativeHCFFNCompatFunction(execution);
}

/**
 * @brief Check whether cold prefix/suffix geometry satisfies fast resident HC/FFN contracts.
 * @param args Cold-resolved complete full HC/FFN arguments.
 * @param prefix_bytes Cold-derived prefix dynamic LDS extent in bytes.
 * @return True when aligned resident prefix/suffix execution applies for this geometry.
 */
inline bool fastFullNativeHCFFNGeometryEligible(const FullNativeHCFFNArgs& args, std::size_t prefix_bytes) noexcept
{
    const auto& hc = args.prefix.hc;
    const auto& ffn = args.suffix.ffn;
    // Production decode seals zero diagnostic observation demand and direct bank acquisition;
    // observation snapshots and ExternalTables descriptors route to fullNativeHCFFNKernel.
    if (args.prefix.output_demand.bits() != 0u ||
        args.prefix.selected_descriptor_demand != MoESelectedDescriptorDemand::AcquiredBankOnly)
        return false;
    if (prefix_bytes == 0 || prefix_bytes > 32768u || (prefix_bytes & 15u) != 0)
        return false;
    const unsigned H = static_cast<unsigned>(hc.norm.hidden);
    const unsigned R = static_cast<unsigned>(hc.down_weights.n);
    const unsigned K = static_cast<unsigned>(hc.down_weights.k);
    const unsigned parts = static_cast<unsigned>(hc.partitions);
    const unsigned up_groups = static_cast<unsigned>(hc.up.weights.blocks_per_row);
    if (H == 0u || H > 16384u || R == 0u || R > 320u || K == 0u || K > 32768u ||
        (H & 31u) != 0u || (R & 31u) != 0u || (K & 31u) != 0u ||
        parts == 0u || up_groups == 0u || up_groups > 10u)
        return false;
    if (ffn.hidden_columns <= 0 || ffn.routed_columns <= 0 || ffn.shared_columns <= 0 ||
        (ffn.hidden_columns & 31) != 0 || (ffn.routed_columns & 31) != 0 || (ffn.shared_columns & 31) != 0)
        return false;
    if (ffn.top_k <= 0 || ffn.top_k > 16)
        return false;
    if (ffn.routed_gate_policy.maximum == 0u || ffn.routed_gate_policy.maximum > 16u ||
        ffn.shared_gate_policy.maximum == 0u || ffn.shared_gate_policy.maximum > 16u ||
        ffn.routed_down_policy.maximum == 0u || ffn.routed_down_policy.maximum > 16u ||
        ffn.shared_down_policy.maximum == 0u || ffn.shared_down_policy.maximum > 16u)
        return false;
    const std::size_t routes = static_cast<std::size_t>(ffn.top_k);
    const std::size_t hidden_bytes = (std::size_t(H) / 32u) * 48u;
    const std::size_t slab_blocks = ((std::size_t(H) / 32u) + 15u) & ~std::size_t(15u);
    const std::size_t panel_bytes = 2u * slab_blocks * 64u * sizeof(std::uint32_t);
    const std::size_t norm_bytes = (256u + 2u * std::size_t(H)) * sizeof(float);
    if (hidden_bytes + panel_bytes > 60000u || norm_bytes > 60000u)
        return false;
    const std::size_t down_values = routes * static_cast<std::size_t>(ffn.routed_columns) +
                                    static_cast<std::size_t>(ffn.shared_columns);
    const std::size_t down_bytes = (down_values / 32u) * 48u + (routes + 1u) * 64u * sizeof(float);
    if (down_bytes > 60000u)
        return false;
    return true;
}

/**
 * @brief Size dynamic LDS for the fast full HC/FFN megakernel, including its bank-conflict-free
 *        48-byte Q8 block bank, full branch-norm cache, and coalesced Gate/Up metadata panel.
 * @param args Cold-resolved complete full HC/FFN arguments.
 * @param baseline_dynamic_bytes Minimum dynamic LDS required by canonical prefix/suffix.
 * @param max_dynamic_bytes Device LDS capacity minus static shared storage.
 * @return 16-byte-aligned dynamic LDS extent in bytes.
 */
inline std::size_t fastFullNativeHCFFNDynamicBytes(
    const FullNativeHCFFNArgs& args,
    std::size_t baseline_dynamic_bytes,
    std::size_t max_dynamic_bytes) noexcept
{
    const std::size_t H = static_cast<std::size_t>(args.suffix.ffn.hidden_columns);
    const std::size_t routes = static_cast<std::size_t>(args.suffix.ffn.top_k);
    const std::size_t F = static_cast<std::size_t>(args.suffix.ffn.routed_columns);
    const std::size_t S = static_cast<std::size_t>(args.suffix.ffn.shared_columns);
    const std::size_t hidden_bytes = (H / 32u) * 48u;
    const std::size_t slab_blocks = ((H / 32u) + 15u) & ~std::size_t(15u);
    const std::size_t panel_bytes = 2u * slab_blocks * 64u * sizeof(std::uint32_t);
    const std::size_t norm_bytes = ((256u + 2u * H) * sizeof(float) + 15u) & ~std::size_t(15u);
    const std::size_t h2_bytes = ((H * 2u) + 15u) & ~std::size_t(15u);
    const std::size_t pair_count = H >> 1;
    const std::size_t part_pairs = (pair_count + 7u) >> 3;
    const std::size_t part_q4 = part_pairs >> 2;
    // Size single-batch router LDS for up to 10 experts/CTA (`ceil(512/56) = 10` -> 61,568 B)
    // so MI50's Vega20 (gfx906) CWSR 59/60 deadlock cap (`kROCmMI50Safe1WGPerCUPersistentGrid = 56`)
    // keeps CompactFastPath active without falling back to multi-batch or compat.
    const std::size_t router_1b_bytes =
        (part_q4 > 0u && ((part_pairs & 3u) == 0u) && (part_pairs * 8u == pair_count))
            ? (hidden_bytes + (1u + 10u) * 8u * (part_q4 + 1u) * 16u)
            : 0u;
    const std::size_t down_bytes = (((routes * F + S) / 32u) * 48u + (routes + 1u) * 64u * sizeof(float) + 15u) & ~std::size_t(15u);
    const std::size_t desired = std::max({baseline_dynamic_bytes, hidden_bytes + panel_bytes, hidden_bytes + h2_bytes, router_1b_bytes, norm_bytes, down_bytes});
    const std::size_t capped = max_dynamic_bytes & ~std::size_t(15u);
    return std::min(desired, capped);
}

/**
 * @brief True iff the specialized fast HC/FFN shard for @p execution compiles IQ4_NL HC-prefix decode.
 *
 * Non-IQ4_NL specialized shards omit IQ4_NL HC-prefix ISA to keep Q8_0 prefix footprint inside L1I;
 * any hypothetical mix pairing IQ4_NL HC weights with non-IQ4_NL experts routes through the dynamic
 * compat entry (which always compiles IQ4_NL HC-prefix support).
 */
inline bool fastFullNativeHCFFNSpecializedAllowsIQ4NLHC(const ResidentMoEFFNExecutionMasks& execution) noexcept
{
    return ((execution.routed_gate | execution.routed_down | execution.shared_gate) & (std::uint32_t{1} << 4u)) != 0u;
}

/**
 * @brief Select the exact full-entry function admitted for these bindings.
 * @param args Cold-resolved complete full HC/FFN arguments.
 * @param program Authenticated physical decoder union for fallback coverage.
 * @param prefix_bytes Cold-derived prefix dynamic LDS extent in bytes.
 * @return Specialized sharded fast entry when eligible, otherwise the canonical family entry.
 */
inline const void* selectFullNativeHCFFNKernelFunction(
    const FullNativeHCFFNArgs& args,
    ResidentMoEFFNDecoderProgram program,
    std::size_t prefix_bytes)
{
    if (fastFullNativeHCFFNGeometryEligible(args, prefix_bytes))
    {
        const bool hc_uses_iq4nl = (args.prefix.hc.down_weights.codebook_id == 4u ||
                                    args.prefix.hc.up.weights.codebook_id == 4u);
        if (hc_uses_iq4nl && !fastFullNativeHCFFNSpecializedAllowsIQ4NLHC(args.suffix.ffn.execution))
        {
            if (const void* compat = fastFullNativeHCFFNCompatFunction(args.suffix.ffn.execution))
                return compat;
        }
        else if (const void* fast = fastFullNativeHCFFNKernelFunction(args.suffix.ffn.execution))
        {
            return fast;
        }
    }
    return fullNativeHCFFNKernelFunction(program);
}

/**
 * @brief Verify that admitted grid and dynamic LDS satisfy every L1I-compact megakernel invariant.
 * @param args Cold-resolved complete full HC/FFN arguments.
 * @param grid Admitted resident cooperative CTA count.
 * @param dynamic_bytes Admitted dynamic LDS extent in bytes.
 * @return True iff every compact-path invariant is statically guaranteed across all CTAs.
 */
inline bool fastFullNativeHCFFNCompactEligible(
    const FullNativeHCFFNArgs& args,
    unsigned grid,
    std::size_t dynamic_bytes) noexcept
{
    const auto& hc = args.prefix.hc;
    const auto& ffn = args.suffix.ffn;
    if (args.prefix.output_demand.bits() != 0u ||
        args.prefix.selected_descriptor_demand != MoESelectedDescriptorDemand::AcquiredBankOnly)
        return false;
    if (grid <= 4u || dynamic_bytes == 0u || dynamic_bytes > 65536u || (dynamic_bytes & 15u) != 0u)
        return false;

    const unsigned H = static_cast<unsigned>(hc.norm.hidden);
    const unsigned R = static_cast<unsigned>(hc.down_weights.n);
    const unsigned K = static_cast<unsigned>(hc.down_weights.k);
    const unsigned F = static_cast<unsigned>(ffn.routed_columns);
    const unsigned S = static_cast<unsigned>(ffn.shared_columns);
    const unsigned routes = static_cast<unsigned>(ffn.top_k);
    const unsigned experts = static_cast<unsigned>(ffn.experts);
    const unsigned total_parts = static_cast<unsigned>(hc.partitions);
    const unsigned down_blocks = K >> 5;
    const unsigned up_groups = static_cast<unsigned>(hc.up.weights.blocks_per_row);
    const unsigned words = static_cast<unsigned>(dynamic_bytes >> 2);

    if (H == 0u || H != static_cast<unsigned>(ffn.hidden_columns) || (H & 31u) != 0u || (H >> 2) > 640u)
        return false;
    if (experts != 512u || routes < 2u || routes >= 16u || F == 0u || F > 256u || S == 0u || (S & 31u) != 0u)
        return false;
    const bool hc_down_ok = (hc.down_weights.codebook_id == 19u || hc.down_weights.codebook_id == 4u) &&
        !hc.down_weights.mins && !hc.down_weights.emins;
    const bool hc_up_ok = (hc.up.weights.codebook_id == 19u || hc.up.weights.codebook_id == 4u) &&
        !hc.up.weights.mins && !hc.up.weights.emins;
    if (!hc_down_ok || !hc_up_ok)
        return false;
    if (R == 0u || total_parts == 0u || down_blocks == 0u || (down_blocks % total_parts) != 0u || up_groups == 0u)
        return false;

    // CompactFastPath unified M=1 row-authority contract: norm, publication, and up share one live-row extent.
    const auto pub_id = hc.publication.rows.captureIdentity();
    const auto up_id = hc.up.rows.captureIdentity();
    if (hc.norm.extent.rows != 1 ||
        pub_id.count != hc.norm.extent.liveRows ||
        pub_id.count_capacity != 1 || pub_id.first_physical_row != 0 ||
        pub_id.physical_rows != 1 || pub_id.repeats_per_row != 1 ||
        !(up_id == pub_id))
        return false;

    // Prefix Phase 2 (Split-P HC-Down) single-panel <=2048-task guarantee across all bid >= 4 CTAs.
    if (total_parts != 16u || !hc.down_partials)
        return false;
    const unsigned down_per = down_blocks >> 4;
    const unsigned dn_gdim = grid - 4u;
    const unsigned max_pc_count = (16u * R + dn_gdim - 1u) / dn_gdim;
    const unsigned max_part_span = (max_pc_count / R) + 2u;
    const unsigned max_blk_cnt = (max_part_span > 16u ? 16u : max_part_span) * down_per;
    if (down_per * max_pc_count > 2048u || max_blk_cnt * 9u + down_per * max_pc_count > words)
        return false;

    // Prefix Phase 3 (Injection on bid 0..3 overlapped with 56-CTA PairUp + CoalNV) <=2048-task guarantee.
    const unsigned max_up_n = (H + dn_gdim - 1u) / dn_gdim;
    const unsigned min_up_n = H / dn_gdim;
    if (min_up_n == 0u || max_up_n > 256u || up_groups >= 256u ||
        words < 8u * up_groups * max_up_n + 4u * max_up_n ||
        4u * max_up_n * up_groups > 2048u)
        return false;

    // Suffix Phase 1 (1-Batch 4-SIMD Router + deferred Phase-2 Shared).
    const unsigned hidden_bytes = (H >> 5) * 48u;
    if (dynamic_bytes <= hidden_bytes)
        return false;
    const unsigned avail_after_hidden = static_cast<unsigned>(dynamic_bytes - hidden_bytes);
    const unsigned pair_count = H >> 1;
    const unsigned part_pairs = (pair_count + 7u) >> 3;
    const unsigned part_q4 = part_pairs >> 2;
    const unsigned part_stride = part_q4 + 1u;
    const unsigned row_q4 = pair_count >> 2;
    const unsigned min_nl = experts / grid;
    const unsigned max_nl = (experts + grid - 1u) / grid;
    const unsigned h2_bytes_pad = 8u * part_stride * 16u;
    // `max_nl * row_q4 <= 4096u` accommodates 10 experts/CTA (`10 * 320 = 3200`) at MI50's
    // 56-CTA CWSR-safe grid (`kROCmMI50Safe1WGPerCUPersistentGrid`).
    if (min_nl == 0u || max_nl > 12u || part_q4 != 40u || (part_pairs & 3u) != 0u ||
        part_pairs * 8u != pair_count || max_nl * row_q4 > 4096u ||
        (reinterpret_cast<std::uintptr_t>(args.suffix.router_weights) & 15u) != 0u ||
        avail_after_hidden < h2_bytes_pad + max_nl * 8u * part_stride * 16u)
        return false;

    const unsigned shared_tiles32 = S >> 5;
    if (shared_tiles32 == 0u || ffn.shared_gate_policy.maximum > 16u ||
        grid < 1u + shared_tiles32 + routes * 5u ||
        2u * 16u * 32u * sizeof(float) > avail_after_hidden)
        return false;

    // Suffix Phase 2 (Routed GateUp <=64 cols/CTA in <=2 32-col tiles).
    const unsigned rt_ctas = grid - shared_tiles32 - 1u;
    const unsigned min_owners = rt_ctas / routes;
    if (min_owners == 0u)
        return false;
    const unsigned max_bal_cols = (F + min_owners - 1u) / min_owners;
    if (max_bal_cols > 64u)
        return false;

    // Suffix Phase 3 (Activated Q8 <=960 quads + preloaded 16-wave parallel-fold Down).
    const unsigned values = routes * F + S;
    if (((values >> 2) & 7u) != 0u || (values >> 2) > 960u)
        return false;
    const unsigned down_q8_bytes = (values >> 5) * 48u;
    if (dynamic_bytes <= down_q8_bytes)
        return false;
    const unsigned avail_after_down_q8 = static_cast<unsigned>(dynamic_bytes - down_q8_bytes);
    const unsigned min_count_all = H / grid;
    const unsigned max_count_all = (H + grid - 1u) / grid;
    const unsigned f_blocks = F >> 5;
    const unsigned s_blocks = S >> 5;
    const unsigned total_items = routes * f_blocks + s_blocks;
    constexpr unsigned kFastPhaseProjectionBytes = 48u;
    const unsigned descs_bytes = ((routes + 1u) * kFastPhaseProjectionBytes + 15u) & ~15u;
    if (min_count_all == 0u || max_count_all > 64u || f_blocks == 0u || s_blocks == 0u ||
        descs_bytes + (total_items + routes + 1u) * max_count_all * sizeof(float) > avail_after_down_q8)
        return false;

    return true;
}

/**
 * @brief Select the L1I-compact fast full HC/FFN kernel when geometry and codebooks qualify.
 *
 * Specialized kernels only upgrade to specialized compact kernels; the slow compatibility-layer
 * compact entry is only returned when @p allow_compat is true (meaning no specialized kernel
 * matched during primary selection).
 *
 * @return Compact kernel pointer, or nullptr to stay on the selected non-compact kernel.
 */
inline const void* selectFullNativeHCFFNCompactKernelFunction(
    const FullNativeHCFFNArgs& args,
    unsigned grid,
    std::size_t dynamic_bytes,
    bool allow_compat = false) noexcept
{
    if (!fastFullNativeHCFFNCompactEligible(args, grid, dynamic_bytes))
        return nullptr;
    const auto& exec = args.suffix.ffn.execution;
    const bool hc_uses_iq4nl = (args.prefix.hc.down_weights.codebook_id == 4u ||
                                args.prefix.hc.up.weights.codebook_id == 4u);
    if (hc_uses_iq4nl && !fastFullNativeHCFFNSpecializedAllowsIQ4NLHC(exec))
        return allow_compat ? fastFullNativeHCFFNCompatCompactFunction(exec) : nullptr;
    if (const void* fn = fastFullNativeHCFFNShard0CompactFunction(exec))
    {
        const bool is_q4_gate = (exec.routed_gate == (std::uint32_t{1} << 5u));
        if (!is_q4_gate || (args.suffix.ffn.hidden_columns == 2560 &&
                            args.suffix.ffn.routed_gate_policy.maximum == 16u &&
                            args.suffix.ffn.routed_columns <= 160))
            return fn;
        return nullptr;
    }
    if (const void* fn = fastFullNativeHCFFNShard1aCompactFunction(exec))
    {
        const bool is_q4_gate = (exec.routed_gate == (std::uint32_t{1} << 5u));
        if (!is_q4_gate || (args.suffix.ffn.hidden_columns == 2560 &&
                            args.suffix.ffn.routed_gate_policy.maximum == 16u &&
                            args.suffix.ffn.routed_columns <= 160))
            return fn;
        return nullptr;
    }
    if (const void* fn = fastFullNativeHCFFNShard1bCompactFunction(exec))
        return fn;
    if (const void* fn = fastFullNativeHCFFNShardIQaCompactFunction(exec))
        return fn;
    if (const void* fn = fastFullNativeHCFFNShardIQbCompactFunction(exec))
        return fn;
    if (const void* fn = fastFullNativeHCFFNShardIQcCompactFunction(exec))
        return fn;
    if (const void* fn = fastFullNativeHCFFNShard2CompactFunction(exec))
        return fn;
    return allow_compat ? fastFullNativeHCFFNCompatCompactFunction(exec) : nullptr;
}

} // namespace llaminar2::rocm
