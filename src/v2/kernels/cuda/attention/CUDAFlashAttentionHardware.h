/**
 * @file CUDAFlashAttentionHardware.h
 * @brief Checked physical bindings for CUDA attention preparation and launch.
 *
 * This projection borrows admitted immutable hardware facts. It owns no device
 * cache, context, allocation or loaded-function state. Physical scheduling keeps
 * the existing canonical arithmetic partitions; graph replay never re-enters
 * these host helpers. The same bindings serve native callers and device-free
 * replays, including visible ordinals beyond the former eight-device caches.
 */
#pragma once

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/attention/AttentionWorkspaceContract.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace llaminar2::cuda::fa2_policy
{
    /** @brief Immutable projection consumed by the existing compiled FA2 launchers. */
    struct CUDAFA2HardwareBinding
    {
        int sm_major = 0; ///< Native compute-capability major, not a program qualification.
        int sm_minor = 0; ///< Native compute-capability minor.
        int sm_count = 0; ///< Exact visible participant's multiprocessor count.
        int max_smem_optin = 0; ///< Checked native opt-in per-block shared-memory limit.
    };

    /**
     * @brief Bind the installed warp-32 attention family to one admitted record.
     * @param hardware Exact record selected by the caller's authenticated ordinal.
     * @return Physical inputs only; loaded function resources retain their own lifetime.
     * @throws std::invalid_argument On missing limits or an incompatible warp contract.
     */
    [[nodiscard]] inline CUDAFA2HardwareBinding bindCUDAFA2Hardware(
        const CUDADeviceHardware &hardware)
    {
        if (hardware.sm_major <= 0 || hardware.sm_minor < 0 || hardware.sm_count <= 0 ||
            hardware.native_warp_width != 32 || hardware.maximum_threads_per_block < 256 ||
            hardware.shared_memory_optin_per_block == 0 ||
            hardware.shared_memory_optin_per_block >
                static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("CUDA attention requires admitted warp-32 physical limits");
        return {.sm_major = hardware.sm_major, .sm_minor = hardware.sm_minor,
                .sm_count = hardware.sm_count,
                .max_smem_optin = static_cast<int>(hardware.shared_memory_optin_per_block)};
    }

    /**
     * @brief Preserve the fixed-capacity decode split rule with exact physical ownership.
     * @param hardware Immutable facts for this graph's actual device.
     * @param kv_capacity Positive admitted KV row capacity, never the changing live count.
     * @param query_heads Positive participant-local query-head count.
     * @return Existing bounded split envelope used by scalar and grouped decode.
     * @throws std::invalid_argument On invalid geometry or hardware facts.
     *
     * Four blocks per SM, the 16-key minimum and the 32-split workspace bound
     * retain the existing launch policy. Wide integer arithmetic prevents an
     * invalid overflow from manufacturing a different envelope at larger counts.
     */
    [[nodiscard]] inline int selectCUDAFlashDecodeSplitEnvelope(
        const CUDADeviceHardware &hardware, int kv_capacity, int query_heads)
    {
        const auto physical = bindCUDAFA2Hardware(hardware);
        if (kv_capacity <= 0 || query_heads <= 0)
            throw std::invalid_argument("CUDA decode split planning requires positive capacity and heads");
        if (kv_capacity == 1)
            return 1;
        constexpr std::int64_t resident_blocks_per_sm = 4;
        constexpr int minimum_keys_per_split = 16;
        const auto desired = resident_blocks_per_sm * physical.sm_count / query_heads;
        const auto capacity_bound = std::max(kv_capacity / minimum_keys_per_split, 1);
        return static_cast<int>(std::clamp<std::int64_t>(
            desired, 1, std::min(capacity_bound, attention_workspace::kMaximumDecodeSplits)));
    }

    /**
     * @brief Select the largest exact GQA head-subgroup divisor sharing one KV head.
     * @param n_heads Participant-local query heads.
     * @param n_kv_heads Participant-local KV heads.
     * @param head_start Global query-head offset when replicated KV heads are active.
     * @param gqa_n_rep Global query-to-KV head ratio when replicated KV heads are active (>0).
     * @param max_subgroup Optional upper bound on subgroup width (default 12).
     * @return Subgroup width in {1, 2, 3, 4, 6, 8, 12} where every head in a subgroup
     *         maps to the identical physical kv_head_idx.
     */
    [[nodiscard]] inline constexpr int selectGQADecodeSubgroup(
        int n_heads,
        int n_kv_heads,
        int head_start = 0,
        int gqa_n_rep = 0,
        int max_subgroup = 12) noexcept
    {
        if (n_heads <= 0 || n_kv_heads <= 0)
            return 1;
        const int effective_gqa = (gqa_n_rep > 0)
                                      ? gqa_n_rep
                                      : ((n_heads == n_kv_heads) ? 1 : (n_heads / n_kv_heads));
        if (effective_gqa <= 0)
            return 1;
        const int local_offset = (gqa_n_rep > 0) ? head_start : 0;
        constexpr int kCandidates[] = {12, 8, 6, 4, 3, 2, 1};
        for (int sub : kCandidates)
        {
            if (sub <= max_subgroup &&
                (effective_gqa % sub == 0) &&
                (local_offset % sub == 0) &&
                (n_heads % sub == 0))
            {
                return sub;
            }
        }
        return 1;
    }

    /**
     * @brief Select launch subgroup width balancing DRAM reuse and SM occupancy for `num_splits`.
     *
     * Under the long-context SM-wave split envelope (`num_splits > 32`), full-GQA grouping
     * (up to 12 heads/CTA) reads each KV byte from DRAM once while filling all SMs in one wave.
     * Under the short-context / L2-resident split envelope (`num_splits <= 32`), capping `8:1`
     * and `12:1` subgroups at `4` launches `2..3 * num_splits` CTAs to saturate all SMs at
     * lower latency while remaining strictly 0-ULP identical to 1-head Flash-Decode.
     */
    [[nodiscard]] inline constexpr int selectGQADecodeSubgroupForSplits(
        int n_heads,
        int n_kv_heads,
        int num_splits,
        int head_start = 0,
        int gqa_n_rep = 0) noexcept
    {
        const int full_sub = selectGQADecodeSubgroup(n_heads, n_kv_heads, head_start, gqa_n_rep, 12);
        if (num_splits <= attention_workspace::kMaximumDecodeSplits && full_sub >= 8)
        {
            return selectGQADecodeSubgroup(n_heads, n_kv_heads, head_start, gqa_n_rep, 4);
        }
        return full_sub;
    }

    /**
     * @brief GQA-aware decode split envelope for CUDA native-KV Flash-Decode.
     *
     * Preserves the canonical 3-arg split rule whenever GQA grouping is inactive,
     * short-context (`kv_capacity <= kCUDAGQALongContextMinRows`), or unsupported
     * (`head_dim` outside {64, 128, 256}), and scales splits up to
     * `attention_workspace::cudaGQADecodeSplitCapacity(query_heads, kv_heads, kv_capacity)`
     * on long-context high-GQA shapes so GQA-grouped CTAs fill one full SM wave while
     * reading the KV cache once. Independent of `total_rows`, preserving byte-exact
     * M=1 vs M=2..16 verifier parity.
     */
    [[nodiscard]] inline int selectCUDAFlashDecodeSplitEnvelopeForGQA(
        const CUDADeviceHardware &hardware,
        int kv_capacity,
        int query_heads,
        int kv_heads,
        int head_dim,
        int head_start = 0,
        int gqa_n_rep = 0)
    {
        const auto physical = bindCUDAFA2Hardware(hardware);
        if (kv_capacity <= 0 || query_heads <= 0 || kv_heads <= 0)
            throw std::invalid_argument("CUDA GQA decode split planning requires positive capacity and heads");
        if (kv_capacity == 1)
            return 1;
        const bool gqa_hd = (head_dim == 64 || head_dim == 128 || head_dim == 256);
        const int gqa_sub = gqa_hd
                                ? selectGQADecodeSubgroup(query_heads, kv_heads, head_start, gqa_n_rep)
                                : 1;
        const int split_cap =
            attention_workspace::cudaGQADecodeSplitCapacity(query_heads, kv_heads, kv_capacity);
        if (gqa_sub < 4 || split_cap <= attention_workspace::kMaximumDecodeSplits)
        {
            return selectCUDAFlashDecodeSplitEnvelope(hardware, kv_capacity, query_heads);
        }
        constexpr int minimum_keys_per_split = 16;
        const int n_subgroups = std::max(1, query_heads / gqa_sub);
        const std::int64_t target_ctas_per_sm = (gqa_sub >= 6 && head_dim == 256) ? 1 : 2;
        const auto desired =
            std::max<std::int64_t>(1, (target_ctas_per_sm * physical.sm_count) / n_subgroups);
        const auto capacity_bound = std::max(kv_capacity / minimum_keys_per_split, 1);
        return static_cast<int>(std::clamp<std::int64_t>(
            desired, 1, std::min(capacity_bound, split_cap)));
    }
}
