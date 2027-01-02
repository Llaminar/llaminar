/**
 * @file CPUNativeQuantisedCodebookPanelsAMX.h
 * @brief Portable runtime cache-adaptive AMX-INT8 (TMUL) panel planner & entrypoints
 *        for all 23 NativeQuantised codebooks across Prefill and Dynamic MTP.
 *
 * This header intentionally contains ZERO AMX intrinsics and ZERO x86-only SIMD types
 * so it compiles cleanly on AVX2, AVX-512, AMX, AArch64 NEON, CUDA, and ROCm passes.
 * All AMX TMUL instructions live exclusively in `CPUNativeQuantisedCodebookPanelsAMX.cpp`
 * guarded by `#if LLAMINAR_COMPILED_WITH_AMX`.
 *
 * All tiling dimensions (`k_burst`, `k_slice_depth`, `outer_band_rows`,
 * `l2_task_band_rows`, `prefetch_blocks`, `nt_store_threshold_bytes`) are computed at
 * runtime from the host CPU's detected L1d / L2 / L3 cache hierarchy and SMT topology
 * (via `cpu_cache_observation()` / `cpu_l*_cache_size()`), never hardcoded to any
 * single microarchitecture.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "CPUNativeQuantisedPackedWeights.h"
#include "tensors/BlockStructures.h"
#include "utils/CPUFeatures.h"
#include "utils/DebugEnv.h"

namespace llaminar2::cpu::native_quantised::codebook_panels_amx
{
    inline constexpr int kPanelChunkColsAMX = 64;
    inline constexpr int kMaxPanelDepthAMX = 16;
    inline constexpr int kMaxQuarterPanelDepthAMX = 48;
    inline constexpr int kMaxOuterBandAMX = 128;

    /** @brief Exact compile-time AMX codebook panel specialization kinds (all 23 codebooks). */
    enum class PanelCodebookKindAMX : uint8_t
    {
        None = 0,
        // Zero-copy direct signed INT8 (Q8_0, Q8_1, Q8_K with FP16 scale, !is_asymmetric)
        Q8_Direct,
        // Single-Scale decoded signed INT8 panels (Center == 0 via signed _tile_dpbssd)
        Q4_K,
        Q5_K,
        IQ4_XS,
        IQ4_NL,
        Q4_0,
        Q4_1,
        Q2_0,
        Q5_0,
        Q5_1,
        MXFP4,
        IQ3_S,
        IQ3_XXS,
        IQ2_XXS,
        IQ1_S,
        // Dual-Scale decoded signed INT8 panels (Center == 0 via signed _tile_dpbssd)
        Q6_K,
        Q3_K,
        Q2_K,
        IQ2_S,
        IQ2_XS,
        IQ1_M,
    };

    /** @brief Classify any prepared NativeQuantised matrix into its exact AMX panel kind. */
    [[nodiscard]] inline PanelCodebookKindAMX classifyCodebookPanelAMX(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        if (p.usesQ6KNativeDualScale())
            return PanelCodebookKindAMX::Q6_K;
        switch (p.encoding)
        {
        case CPUNativeQuantisedEncoding::SignedInt8SingleScale:
            if (!p.is_asymmetric && p.scaleEncoding() == CPUNativeQuantisedScaleEncoding::FP16)
                return PanelCodebookKindAMX::Q8_Direct;
            return PanelCodebookKindAMX::None;
        case CPUNativeQuantisedEncoding::Q4KSuperblockCoded:
            return PanelCodebookKindAMX::Q4_K;
        case CPUNativeQuantisedEncoding::NibbleLUTSourceScale:
            if (p.codebook_id == 4)
                return PanelCodebookKindAMX::IQ4_XS;
            return PanelCodebookKindAMX::None;
        case CPUNativeQuantisedEncoding::NibbleLUT:
            if (p.codebook_id == kNativeQuantisedMXFP4Codebook &&
                p.scaleEncoding() == CPUNativeQuantisedScaleEncoding::E8M0 &&
                !p.is_asymmetric)
                return PanelCodebookKindAMX::MXFP4;
            if (p.scaleEncoding() != CPUNativeQuantisedScaleEncoding::FP16)
                return PanelCodebookKindAMX::None;
            if (p.codebook_id == kNativeQuantisedQ2_0Codebook && !p.is_asymmetric)
                return PanelCodebookKindAMX::Q2_0;
            if (p.codebook_id == 4 && !p.is_asymmetric)
                return PanelCodebookKindAMX::IQ4_NL;
            if (p.codebook_id == 0 && !p.is_asymmetric)
                return PanelCodebookKindAMX::Q4_0;
            if (p.codebook_id == 5 && p.is_asymmetric)
                return PanelCodebookKindAMX::Q4_1;
            return PanelCodebookKindAMX::None;
        case CPUNativeQuantisedEncoding::Q5NativeSingleScale:
            return p.is_asymmetric ? PanelCodebookKindAMX::Q5_1 : PanelCodebookKindAMX::Q5_0;
        case CPUNativeQuantisedEncoding::CompactMultiScale:
            switch (p.codebook_id)
            {
            case 7:  return PanelCodebookKindAMX::Q5_K;
            case 9:  return PanelCodebookKindAMX::Q3_K;
            case 10: return PanelCodebookKindAMX::Q2_K;
            case 11: return PanelCodebookKindAMX::IQ3_S;
            case 12: return PanelCodebookKindAMX::IQ3_XXS;
            case 13: return PanelCodebookKindAMX::IQ2_S;
            case 14: return PanelCodebookKindAMX::IQ2_XS;
            case 15: return PanelCodebookKindAMX::IQ2_XXS;
            case 16: return PanelCodebookKindAMX::IQ1_S;
            case 17: return PanelCodebookKindAMX::IQ1_M;
            default: return PanelCodebookKindAMX::None;
            }
        default:
            return PanelCodebookKindAMX::None;
        }
    }

    /** @brief True when @p p is supported by the AMX-INT8 codebook panel engine. */
    [[nodiscard]] inline bool supportsCodebookPanelAMX(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        return classifyCodebookPanelAMX(p) != PanelCodebookKindAMX::None;
    }

    /** @brief True when @p kind belongs to the Dual-Scale half-block family. */
    [[nodiscard]] inline constexpr bool isDualScaleCodebookAMX(PanelCodebookKindAMX kind) noexcept
    {
        switch (kind)
        {
        case PanelCodebookKindAMX::Q6_K:
        case PanelCodebookKindAMX::Q3_K:
        case PanelCodebookKindAMX::Q2_K:
        case PanelCodebookKindAMX::IQ2_S:
        case PanelCodebookKindAMX::IQ2_XS:
        case PanelCodebookKindAMX::IQ1_M:
            return true;
        default:
            return false;
        }
    }

    /**
     * @brief True when the AMX kernel requires precomputed per-block low-half activation sums.
     *
     * Because AMX `_tile_dpbssd` multiplies signed weights natively (`Center == 0`),
     * Q6_K, Q3_K, IQ2_S, and IQ2_XS no longer need low-half activation sums at all;
     * ONLY Q2_K (`emin_low * sum0 + emin_high * sum1`) requires them.
     */
    [[nodiscard]] inline bool codebookPanelNeedsLowHalfSumAMX(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        return classifyCodebookPanelAMX(p) == PanelCodebookKindAMX::Q2_K;
    }

    /** @brief True when the AMX kernel requires precomputed per-block `sum_f` and `sum_sa` terms. */
    [[nodiscard]] inline bool codebookPanelNeedsSumAMX(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        switch (classifyCodebookPanelAMX(p))
        {
        case PanelCodebookKindAMX::Q4_K:
        case PanelCodebookKindAMX::Q5_K:
        case PanelCodebookKindAMX::Q4_1:
        case PanelCodebookKindAMX::Q5_1:
        case PanelCodebookKindAMX::IQ1_S:
            return true;
        default:
            return false;
        }
    }

    /** @brief True when the AMX kernel requires precomputed per-block IQ1_M quarter sums (`0.125f * qsum`). */
    [[nodiscard]] inline bool codebookPanelNeedsQuarterSumAMX(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        return classifyCodebookPanelAMX(p) == PanelCodebookKindAMX::IQ1_M;
    }

    /** @brief True when LLAMINAR_CPU_AMX has not explicitly disabled AMX execution. */
    [[nodiscard]] inline bool cpuAMXEnabled() noexcept
    {
        return debugEnv().cpu_vnni.amx_enabled;
    }

    /** @brief True when AMX-INT8 is compiled in, enabled by env, OS-permitted, and supports @p p. */
    [[nodiscard]] inline bool canUseCodebookPanelAMX(
        const CPUNativeQuantisedPackedWeights &p,
        ISALevel isa) noexcept
    {
#if LLAMINAR_COMPILED_WITH_AMX
        return isa >= ISALevel::AVX512 &&
               cpuAMXEnabled() &&
               cpu_amx_int8_ready() &&
               supportsCodebookPanelAMX(p);
#else
        (void)p;
        (void)isa;
        return false;
#endif
    }

    /** @brief True when AMX-INT8 hardware + OS tile state are active for general AMX kernels (e.g. Q4 shadow). */
    [[nodiscard]] inline bool canUseAMXInt8(ISALevel isa) noexcept
    {
#if LLAMINAR_COMPILED_WITH_AMX
        return isa >= ISALevel::AVX512 &&
               cpuAMXEnabled() &&
               cpu_amx_int8_ready();
#else
        (void)isa;
        return false;
#endif
    }

    /** @brief True when AMX-BF16 hardware + OS tile state are active for tiled BF16 attention kernels. */
    [[nodiscard]] inline bool canUseAMXBF16(ISALevel isa) noexcept
    {
#if LLAMINAR_COMPILED_WITH_AMX
        return isa >= ISALevel::AVX512 &&
               cpuAMXEnabled() &&
               cpu_amx_bf16_ready();
#else
        (void)isa;
        return false;
#endif
    }

    /**
     * @brief Minimum row count where AMX-INT8 outperforms direct AVX-512 VNNI.
     *
     * Tuned per codebook family and numerical policy from measured Emerald Rapids
     * crossover sweeps (both warm-L3 dense `BackendNative` and cold-DRAM MoE
     * `GPUAlignedExpert`). Header-inline so core-free unit tests and non-AMX TUs
     * resolve thresholds without linking `CPUNativeQuantisedCodebookPanelsAMX.cpp`.
     */
    [[nodiscard]] inline int codebookPanelMinRowsAMX(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        const bool gpu_aligned = (p.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        switch (classifyCodebookPanelAMX(p))
        {
        case PanelCodebookKindAMX::Q8_Direct:
            return 12;
        case PanelCodebookKindAMX::MXFP4:
        case PanelCodebookKindAMX::Q4_0:
        case PanelCodebookKindAMX::IQ4_NL:
        case PanelCodebookKindAMX::IQ4_XS:
        case PanelCodebookKindAMX::Q4_1:
        case PanelCodebookKindAMX::Q5_0:
        case PanelCodebookKindAMX::Q5_1:
            return 12;
        case PanelCodebookKindAMX::Q4_K:
        case PanelCodebookKindAMX::Q5_K:
        case PanelCodebookKindAMX::Q2_0:
            return 12;
        // DualScale AMX uses half-width K=16 tiles (2x tdpbssd + 2x tilestored per block):
        // beats Wave 11 AVX-512 6x32 on wide BackendNative dense prefill (M >= 16, e.g. Q6_K),
        // while GPUAlignedExpert routed experts (e.g. IQ2_XS with avg ~11 tokens/expert) run
        // faster on Wave 11 AVX-512 6x32 SafeAdd half-panels until M >= 32.
        case PanelCodebookKindAMX::Q6_K:
        case PanelCodebookKindAMX::Q3_K:
        case PanelCodebookKindAMX::IQ2_S:
        case PanelCodebookKindAMX::IQ2_XS:
            return gpu_aligned ? 32 : 16;
        case PanelCodebookKindAMX::IQ3_S:
        case PanelCodebookKindAMX::IQ2_XXS:
        case PanelCodebookKindAMX::IQ3_XXS:
        case PanelCodebookKindAMX::IQ1_S:
            return gpu_aligned ? 16 : 12;
        case PanelCodebookKindAMX::IQ1_M:
        case PanelCodebookKindAMX::Q2_K:
        default:
            return 0x7fffffff;
        }
    }

    // =========================================================================
    // Runtime L1d / L2 / L3 Cache Detection & Portable AMX Tiling Planner
    // =========================================================================

    inline constexpr int kMaxOuterBandAMX_L2 = 256;

    /** @brief Runtime-observed per-core L1d/L2, shared L3, and SMT sharing factor. */
    struct DetectedCacheSizesAMX
    {
        size_t l1d_bytes = 0;
        size_t l2_bytes = 0;
        size_t l3_bytes = 0;
        uint32_t smt_threads = 1;
    };

    /** @brief Portable AMX cache tiling parameters derived purely from detected cache sizes. */
    struct AMXCacheTilingPlan
    {
        int k_burst = 2;                     ///< Concurrent TMUL blocks per burst (2 across SingleScale/Q8/DualScale)
        int k_slice_depth = 8;               ///< Blocks unpacked per all-z / DualScale L1d K-slice (multiple of 4, in [4, 16])
        int k_quarter_depth = 32;            ///< Blocks unpacked per 1-quarter L1d K-slice for M > 24 (multiple of 8, in [8, 48])
        int outer_band_rows = 96;            ///< Rows sharing one 1-z weight unpack (L1d+L2-bounded, multiple of 16, in [16, 256])
        int l2_task_band_rows = 128;         ///< OpenMP task row band keeping A_q8 + aux inside L2 (multiple of 16, in [16, 512])
        int prefetch_blocks = 2;             ///< Software prefetch lookahead in 32-element K blocks
        size_t nt_store_threshold_bytes = 0; ///< Output byte threshold above which `_mm512_stream_ps` is enabled
    };

    /**
     * @brief Observe the executing host's L1d, L2, L3 capacities and SMT sharing at runtime.
     *
     * Queries CPUID deterministic cache geometry (`cpu_cache_observation()`) first, falling
     * back to `cpu_l1/l2/l3_cache_size()` when virtualized leaves omit SMT topology. Never
     * hardcodes Sapphire/Emerald/Granite Rapids defaults; conservative floors (32 KiB /
     * 512 KiB / 16 MiB) are used only if all OS/CPUID queries return zero.
     */
    [[nodiscard]] inline const DetectedCacheSizesAMX &detectedCacheSizesAMX() noexcept
    {
        static const DetectedCacheSizesAMX sizes = []() noexcept -> DetectedCacheSizesAMX {
            const auto &obs = cpu_cache_observation();
            const size_t l1 = obs.private_l1d_bytes ? static_cast<size_t>(obs.private_l1d_bytes)
                                                    : static_cast<size_t>(cpu_l1_cache_size());
            const size_t l2 = obs.private_l2_bytes ? static_cast<size_t>(obs.private_l2_bytes)
                                                   : static_cast<size_t>(cpu_l2_cache_size());
            const size_t l3 = obs.shared_l3_bytes ? static_cast<size_t>(obs.shared_l3_bytes)
                                                  : static_cast<size_t>(cpu_l3_cache_size());
            uint32_t smt = 1u;
#if defined(__x86_64__) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
            const uint32_t max_leaf = llaminar2::detail::max_basic_cpuid_leaf();
            for (const uint32_t leaf : {0x1Fu, 0x0Bu})
            {
                if (max_leaf < leaf)
                    continue;
                for (uint32_t sub = 0; sub < 32; ++sub)
                {
                    uint32_t regs[4]{};
                    llaminar2::cpuid(leaf, sub, regs);
                    const uint32_t kind = (regs[2] >> 8) & 0xFFu;
                    const uint32_t logical_at_level = regs[1] & 0xFFFFu;
                    if (kind == 0u || logical_at_level == 0u)
                        break;
                    if (kind == 1u)
                    {
                        smt = logical_at_level;
                        break;
                    }
                }
                if (smt > 1u)
                    break;
            }
#endif
            return {
                l1 > 0 ? l1 : size_t{32u * 1024u},
                l2 > 0 ? l2 : size_t{512u * 1024u},
                l3 > 0 ? l3 : size_t{16u * 1024u * 1024u},
                smt,
            };
        }();
        return sizes;
    }

    /**
     * @brief Compute an optimal, L1d/L2/L3-bounded AMX tiling plan from runtime cache geometry.
     *
     * Pure deterministic function (zero global/hardware side effects) so unit tests can verify
     * exact adaptation across diverse cache hierarchies (32K/512K/16M, 48K/2M/60M SPR,
     * 48K/2M/260M EMR, 64K/2M/504M GNR, and SMT-1 vs SMT-2 sharing).
     *
     * Keeps `band_tiles * k_slice_depth * 576B (A_slice) + 1z_panel + c_buf` strictly inside
     * effective private L1d so ALL 4 `z` subchunks hit L1d on `A` without thrashing, while
     * `k_quarter_depth` pins a compact 1-quarter panel (20 KiB at Depth=32 on 48 KiB L1d) across
     * row strips for `M > 24` to cut `out_buf` reloads 4x, and `l2_task_band_rows` bounds OpenMP
     * task A working sets inside effective private L2.
     */
    [[nodiscard]] inline constexpr AMXCacheTilingPlan computeAMXCacheTilingPlan(
        const DetectedCacheSizesAMX &cache,
        int k_blocks,
        bool is_dual_scale,
        bool is_q8_direct,
        bool smt_contended = false) noexcept
    {
        const size_t raw_l1 = cache.l1d_bytes > 0 ? cache.l1d_bytes : size_t{32u * 1024u};
        const size_t raw_l2 = cache.l2_bytes > 0 ? cache.l2_bytes : size_t{512u * 1024u};
        const size_t raw_l3 = cache.l3_bytes > 0 ? cache.l3_bytes : size_t{16u * 1024u * 1024u};
        const uint32_t active_smt = (smt_contended && cache.smt_threads > 1u) ? cache.smt_threads : 1u;
        const size_t eff_l1 = std::max<size_t>(size_t{16u * 1024u}, raw_l1 / active_smt);
        const size_t eff_l2 = std::max<size_t>(size_t{128u * 1024u}, raw_l2 / active_smt);

        // 1a. All-z / DualScale K-slice depth: size compact all-z / DualScale panel so panel + A_slice
        //     fit strictly inside private L1d (depth=8 on 48 KiB L1d, 12 on 64 KiB, 4 on 32 KiB / SMT-2).
        const size_t bytes_per_block_1z = is_q8_direct
            ? size_t{1152u}   // 1z contiguous Q8_0 panel (576 B) + A margin -> depth=8 on 48K, 12 on 64K, 4 on 32K
            : (is_dual_scale
                ? size_t{1344u} // 1z DualScale panel (768 B) + A margin (576 B) -> depth=8 on 48K, 12 on 64K, 4 on 32K
                : size_t{1280u}); // 1z SingleScale panel (640 B) + A margin (640 B) -> depth=8 on 48K, 12 on 64K, 4 on 32K
        const size_t l1_slice_budget = (eff_l1 * 25u) / 100u;
        const int raw_depth = static_cast<int>(l1_slice_budget / bytes_per_block_1z);
        const int aligned_depth = (raw_depth / 4) * 4;
        const int k_slice_depth = std::clamp(aligned_depth, 4, kMaxPanelDepthAMX);

        // 1b. Quarter-major single-z K-slice depth for large M > 24 and large-K Q8_Direct:
        //     45% of effective private L1d -> depth=32 (20 KiB) on 48 KiB SPR/EMR, 40/48 on 64 KiB GNR,
        //     16 on 32 KiB / SMT-2, 8 on 16 KiB floor — always aligned to 8-block superblocks.
        const size_t q_bytes_per_block = is_q8_direct ? size_t{576u} : size_t{640u};
        const size_t l1_quarter_budget = (eff_l1 * 45u) / 100u;
        const int raw_q_depth = static_cast<int>(l1_quarter_budget / q_bytes_per_block);
        const int aligned_q_depth = (raw_q_depth / 8) * 8;
        const int k_quarter_depth = std::clamp(aligned_q_depth, 8, kMaxQuarterPanelDepthAMX);

        // 2. TMUL accumulator burst width: burst=2 across all codebook families.
        //    SingleScale/Q8 use tmm0/1 (2 KiB c_buf); DualScale uses tmm0..3 for 2 blocks of lo+hi (4 KiB c_buf).
        const int k_burst = 2;

        // 3. Outer row band (aligned to 16): keep the 1-z unpacked weight panel pinned in L1d
        //    while sizing the active A_q8 slice + row outputs to effective L2 so wide strips
        //    (e.g. M=97..224 hot MoE bands and dense prefill) decode weights 1.0x.
        const size_t safe_kb = static_cast<size_t>(k_blocks > 0 ? k_blocks : 1);
        const size_t bytes_per_row_l2 = safe_kb * 44u + kPanelChunkColsAMX * sizeof(float);
        const size_t l2_band_budget = (eff_l2 * 35u) / 100u;
        const int l2_rows = static_cast<int>(l2_band_budget / bytes_per_row_l2);

        const size_t a_bytes_per_tile_slice = static_cast<size_t>(k_slice_depth) * 576u;
        const size_t l2_slice_a_budget = std::max<size_t>(eff_l1, (eff_l2 * 25u) / 100u);
        const int l2_slice_rows = std::max(1, static_cast<int>(l2_slice_a_budget / a_bytes_per_tile_slice)) * 16;

        const int outer_band_rows = std::clamp(
            std::min((l2_rows / 16) * 16, l2_slice_rows), 16, kMaxOuterBandAMX_L2);

        // 4. OpenMP task band (aligned to 16): keep each task's A_q8 working set in L2.
        const int l2_task_band_rows = std::clamp((l2_rows / 16) * 16, 16, 512);

        // 5. Prefetch distance scaled by private L2 capacity.
        const int prefetch_blocks =
            (eff_l2 >= size_t{2u * 1024u * 1024u}) ? 4 :
            (eff_l2 >= size_t{512u * 1024u})       ? 2 : 1;

        // 6. Non-temporal streaming store threshold: half of detected shared L3 (floor 2 MiB).
        const size_t nt_store_threshold_bytes = std::max<size_t>(size_t{2u * 1024u * 1024u}, raw_l3 / 2u);

        return AMXCacheTilingPlan{
            .k_burst = k_burst,
            .k_slice_depth = k_slice_depth,
            .k_quarter_depth = k_quarter_depth,
            .outer_band_rows = outer_band_rows,
            .l2_task_band_rows = l2_task_band_rows,
            .prefetch_blocks = prefetch_blocks,
            .nt_store_threshold_bytes = nt_store_threshold_bytes,
        };
    }

    /** @brief Gate `_mm512_stream_ps` NT-stores on detected shared L3 capacity and 64B alignment. */
    [[nodiscard]] inline bool shouldUseNTStoreAMX(
        int total_rows,
        size_t ldc_elems,
        const void *aligned_ptr) noexcept
    {
        if (total_rows < 32 || ldc_elems < 4096u || (ldc_elems % 16u) != 0u ||
            (reinterpret_cast<uintptr_t>(aligned_ptr) & 63u) != 0u)
        {
            return false;
        }
        const auto &c = detectedCacheSizesAMX();
        const size_t threshold_bytes = std::max<size_t>(size_t{2u * 1024u * 1024u}, c.l3_bytes / 2u);
        const size_t out_bytes = static_cast<size_t>(total_rows) * ldc_elems * sizeof(float);
        return out_bytes >= threshold_bytes;
    }

    /** @brief Convenience helper deriving the L2-resident OpenMP task row band for dense AMX prefill. */
    [[nodiscard]] inline int chooseCodebookL2TaskBandAMX(int k_blocks, bool smt_contended = false) noexcept
    {
        return computeAMXCacheTilingPlan(
            detectedCacheSizesAMX(), k_blocks, /*is_dual_scale=*/false, /*is_q8_direct=*/false, smt_contended)
            .l2_task_band_rows;
    }

    // =========================================================================
    // Persistent Worker Tile-Config Guard & Pre-Packed A_amx Input View
    // =========================================================================

    enum class AMXCfgKind : uint8_t
    {
        None = 0,
        SingleScale = 1,
        DualScale = 2,
        AttnFull16x64 = 3,
        AttnInt8Block32 = 4,
        External = 5,
    };

    struct ThreadAMXTileState
    {
        int region_depth = 0;
        AMXCfgKind active_kind = AMXCfgKind::None;
        uint8_t active_rows = 0;
    };

    [[nodiscard]] inline ThreadAMXTileState &threadAMXState() noexcept
    {
        thread_local ThreadAMXTileState st{};
        return st;
    }

    void enterAMXWorkerRegion() noexcept;
    void leaveAMXWorkerRegion() noexcept;

    [[nodiscard]] inline bool inAMXWorkerRegion() noexcept
    {
        return threadAMXState().region_depth > 0;
    }

    inline void notifyExternalAMXTileUse() noexcept
    {
        auto &st = threadAMXState();
        st.active_kind = AMXCfgKind::External;
        st.active_rows = 0;
    }

    /**
     * @brief RAII scope hoisting `ldtilecfg` caching and `_tile_release()` out of per-chunk calls.
     *
     * Place once per OpenMP worker inside parallel MoE/GEMM regions so thousands of 64-column
     * chunks share a single `ldtilecfg` and execute `_tile_release()` exactly once when leaving
     * the OpenMP region (zero per-chunk AMX INIT/ACTIVE pipeline flushes).
     */
    struct AMXWorkerRegionGuard
    {
        AMXWorkerRegionGuard() noexcept
        {
#if LLAMINAR_COMPILED_WITH_AMX
            enterAMXWorkerRegion();
#endif
        }
        ~AMXWorkerRegionGuard() noexcept
        {
#if LLAMINAR_COMPILED_WITH_AMX
            leaveAMXWorkerRegion();
#endif
        }
        AMXWorkerRegionGuard(const AMXWorkerRegionGuard &) = delete;
        AMXWorkerRegionGuard &operator=(const AMXWorkerRegionGuard &) = delete;
    };

    /**
     * @brief Pre-packed tiled activation view shared across all N-chunks of a projection.
     *
     * Layout per 16-row tile `t` and K-block `kb`:
     *   - `a_q8`:   `[(t * k_blocks + kb) * 512]` (`16 rows x 32 int8`, zero-padded for tail tile)
     *   - `sa`:     `[(t * k_blocks + kb) * 16]` (`float` activation scale)
     *   - `sum_f`:  `[(t * k_blocks + kb) * 16]` (`float(sum_qs)`)
     *   - `sum_sa`: `[(t * k_blocks + kb) * 16]` (`float(sum_qs) * sa`)
     *   - `sum0`/`sum1`: optional `[(t * k_blocks + kb) * 16]` (`int32_t`, populated only for Q2_K)
     *   - `qsums`:  optional `[(t * k_blocks + kb) * 16]` (`std::array<float, 4>` = `0.125f * qsum`, IQ1_M only)
     */
    struct PrepackedAMXInputView
    {
        const int8_t *a_q8 = nullptr;
        const float *sa = nullptr;
        const float *sum_f = nullptr;
        const float *sum_sa = nullptr;
        const int32_t *sum0 = nullptr;
        const int32_t *sum1 = nullptr;
        int total_rows = 0;
        int k_blocks = 0;
        int row_tile_offset = 0; ///< Starting 16-row tile index within the backing arrays
        const std::array<float, 4> *qsums = nullptr;
    };

    /**
     * @brief Pack one 16-row contiguous tile `[tile_row_begin, tile_row_begin + tile_rows)` into
     *        AMX-native `[k_blocks][16][32]` layout (thread-safe per tile, zero shared state).
     */
    void packAMXContiguousTile(
        const Q8_1Block *A_q8_tile,
        const int16_t *low_tile,
        const float *scale_tile,
        int tile_rows,
        int k_blocks,
        size_t row_kb_stride,
        int8_t *dst_a_q8,
        float *dst_sa,
        float *dst_sum_f,
        float *dst_sum_sa,
        int32_t *dst_sum0 = nullptr,
        int32_t *dst_sum1 = nullptr,
        std::array<float, 4> *dst_qsums = nullptr) noexcept;

    /**
     * @brief Single-pass 0-ULP FP32 -> AMX tile quantizer & packer for one 16-row tile.
     *
     * Quantizes 8-block L1d-hot strips directly into AMX `[k_blocks][16][32]` layout,
     * eliminating intermediate Q8_1 tile scratch traffic and unused sum_qs reductions.
     */
    void quantizeAndPackAMXTile(
        const float *A_fp32_tile,
        int tile_rows,
        int k,
        int k_blocks,
        CPUProjectionNumericalPolicy policy,
        int8_t *dst_a_q8,
        float *dst_sa,
        float *dst_sum_f,
        float *dst_sum_sa,
        int32_t *dst_sum0 = nullptr,
        int32_t *dst_sum1 = nullptr,
        std::array<float, 4> *dst_qsums = nullptr,
        Q8_1Block *dst_q8_blocks = nullptr) noexcept;

    /**
     * @brief Single-pass 0-ULP SwiGLU(gate, up) -> AMX tile quantizer & packer for one 16-row tile.
     */
    void quantizeSwiGLUAndPackAMXTile(
        const float *gate_fp32_tile,
        const float *up_fp32_tile,
        int tile_rows,
        int k,
        int k_blocks,
        CPUProjectionNumericalPolicy policy,
        int8_t *dst_a_q8,
        float *dst_sa,
        float *dst_sum_f,
        float *dst_sum_sa,
        int32_t *dst_sum0 = nullptr,
        int32_t *dst_sum1 = nullptr,
        std::array<float, 4> *dst_qsums = nullptr,
        Q8_1Block *dst_q8_blocks = nullptr) noexcept;

    /**
     * @brief Pack up to 8 `(primary[r], residual[r])` row pairs (`<= 16` interleaved rows)
     *        into one AMX-native `[k_blocks][16][32]` tile (thread-safe per tile).
     */
    void packAMXTwoTermTile(
        const Q8_1Block *primary_tile,
        const Q8_1Block *residual_tile,
        const int16_t *low_pair_tile,
        const float *scale_pair_tile,
        int pair_rows,
        int k_blocks,
        int8_t *dst_a_q8,
        float *dst_sa,
        float *dst_sum_f,
        float *dst_sum_sa,
        int32_t *dst_sum0 = nullptr,
        int32_t *dst_sum1 = nullptr,
        std::array<float, 4> *dst_qsums = nullptr) noexcept;

    /**
     * @brief Pack `strip_rows` indexed rows (`row_ptrs[0..strip_rows-1]`) once into
     *        `[num_tiles][k_blocks][16][32]` for reuse across all N-chunks of a MoE expert.
     */
    void packAMXIndexedRows(
        const Q8_1Block *const *row_ptrs,
        const int16_t *const *low_ptrs,
        const float *const *scale_ptrs,
        int strip_rows,
        int k_blocks,
        int8_t *dst_a_q8,
        float *dst_sa,
        float *dst_sum_f,
        float *dst_sum_sa,
        int32_t *dst_sum0 = nullptr,
        int32_t *dst_sum1 = nullptr,
        std::array<float, 4> *dst_qsums = nullptr) noexcept;

    /**
     * @brief Reusable grow-only backing storage for pre-packed AMX activation tiles.
     *
     * Shared by GroupedMoE, TwoTermQ8 ResidualCorrection, and SP-HC prefill so each
     * worker or parallel team packs activations once per projection/band rather than
     * per 64-column chunk. Contains zero SIMD types for clean cross-ISA compilation.
     */
    struct AMXPrepackBuffer
    {
        std::vector<int8_t> a_q8;
        std::vector<float> sa;
        std::vector<float> sf;
        std::vector<float> ssa;
        std::vector<int32_t> s0;
        std::vector<int32_t> s1;
        std::vector<std::array<float, 4>> qsums;

        void ensure(size_t total_blks, bool need_sum, bool need_low, bool need_qsums = false)
        {
            if (a_q8.size() < total_blks * 512u) a_q8.resize(total_blks * 512u);
            if (sa.size() < total_blks * 16u) sa.resize(total_blks * 16u);
            if (need_sum)
            {
                if (sf.size() < total_blks * 16u) sf.resize(total_blks * 16u);
                if (ssa.size() < total_blks * 16u) ssa.resize(total_blks * 16u);
            }
            if (need_low)
            {
                if (s0.size() < total_blks * 16u) s0.resize(total_blks * 16u);
                if (s1.size() < total_blks * 16u) s1.resize(total_blks * 16u);
            }
            if (need_qsums)
            {
                if (qsums.size() < total_blks * 16u) qsums.resize(total_blks * 16u);
            }
        }

        [[nodiscard]] PrepackedAMXInputView sliceView(
            size_t blk_off, int rows, int k_blocks, bool need_sum, bool need_low, bool need_qsums = false) const noexcept
        {
            return PrepackedAMXInputView{
                a_q8.data() + blk_off * 512u,
                sa.data() + blk_off * 16u,
                need_sum ? (sf.data() + blk_off * 16u) : nullptr,
                need_sum ? (ssa.data() + blk_off * 16u) : nullptr,
                need_low ? (s0.data() + blk_off * 16u) : nullptr,
                need_low ? (s1.data() + blk_off * 16u) : nullptr,
                rows,
                k_blocks,
                0,
                need_qsums ? (qsums.data() + blk_off * 16u) : nullptr};
        }

        [[nodiscard]] PrepackedAMXInputView packIndexed(
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_ptrs,
            const float *const *scale_ptrs,
            int rows,
            int k_blocks,
            bool need_low,
            bool need_sum = true,
            bool need_qsums = false) noexcept
        {
            const int nt = (rows + 15) >> 4;
            const size_t nblk = static_cast<size_t>(nt) * static_cast<size_t>(k_blocks);
            ensure(nblk, need_sum, need_low, need_qsums);
            packAMXIndexedRows(
                row_ptrs, low_ptrs, scale_ptrs, rows, k_blocks,
                a_q8.data(), sa.data(),
                need_sum ? sf.data() : nullptr, need_sum ? ssa.data() : nullptr,
                need_low ? s0.data() : nullptr, need_low ? s1.data() : nullptr,
                need_qsums ? qsums.data() : nullptr);
            return sliceView(0u, rows, k_blocks, need_sum, need_low, need_qsums);
        }

        [[nodiscard]] PrepackedAMXInputView packTwoTerm(
            const Q8_1Block *primary_base,
            const Q8_1Block *residual_base,
            const int16_t *low_pair_base,
            const float *scale_pair_base,
            int live_rows,
            int k_blocks,
            bool need_low,
            bool need_sum,
            bool need_qsums = false) noexcept
        {
            const int num_ptiles = (live_rows + 7) >> 3;
            const size_t nblk = static_cast<size_t>(num_ptiles) * static_cast<size_t>(k_blocks);
            ensure(nblk, need_sum, need_low, need_qsums);
            for (int pt = 0; pt < num_ptiles; ++pt)
            {
                const int r0_pair = pt * 8;
                const int pr = std::min(8, live_rows - r0_pair);
                const size_t dst_blk = static_cast<size_t>(pt) * static_cast<size_t>(k_blocks);
                packAMXTwoTermTile(
                    primary_base + static_cast<size_t>(r0_pair) * static_cast<size_t>(k_blocks),
                    residual_base + static_cast<size_t>(r0_pair) * static_cast<size_t>(k_blocks),
                    low_pair_base ? (low_pair_base + static_cast<size_t>(2 * r0_pair) * static_cast<size_t>(k_blocks)) : nullptr,
                    scale_pair_base ? (scale_pair_base + static_cast<size_t>(2 * r0_pair) * static_cast<size_t>(k_blocks)) : nullptr,
                    pr,
                    k_blocks,
                    a_q8.data() + dst_blk * 512u,
                    sa.data() + dst_blk * 16u,
                    need_sum ? (sf.data() + dst_blk * 16u) : nullptr,
                    need_sum ? (ssa.data() + dst_blk * 16u) : nullptr,
                    need_low ? (s0.data() + dst_blk * 16u) : nullptr,
                    need_low ? (s1.data() + dst_blk * 16u) : nullptr,
                    need_qsums ? (qsums.data() + dst_blk * 16u) : nullptr);
            }
            return sliceView(0u, live_rows * 2, k_blocks, need_sum, need_low, need_qsums);
        }

        [[nodiscard]] const PrepackedAMXInputView *tryPackSingle(
            const CPUNativeQuantisedPackedWeights *w,
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_ptrs,
            const float *const *scale_ptrs,
            int rows,
            int k_blocks,
            int chunk_count,
            ISALevel isa,
            PrepackedAMXInputView &out_view) noexcept
        {
            if (chunk_count < 2 || !w || !canUseCodebookPanelAMX(*w, isa) ||
                rows < codebookPanelMinRowsAMX(*w))
            {
                return nullptr;
            }
            out_view = packIndexed(
                row_ptrs, low_ptrs, scale_ptrs, rows, k_blocks,
                codebookPanelNeedsLowHalfSumAMX(*w), codebookPanelNeedsSumAMX(*w),
                codebookPanelNeedsQuarterSumAMX(*w));
            return &out_view;
        }

        [[nodiscard]] const PrepackedAMXInputView *tryPackPair(
            const CPUNativeQuantisedPackedWeights *w0,
            const CPUNativeQuantisedPackedWeights *w1,
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_ptrs,
            const float *const *scale_ptrs,
            int rows,
            int k_blocks,
            ISALevel isa,
            PrepackedAMXInputView &out_view) noexcept
        {
            const bool a0 = w0 && canUseCodebookPanelAMX(*w0, isa) && rows >= codebookPanelMinRowsAMX(*w0);
            const bool a1 = w1 && canUseCodebookPanelAMX(*w1, isa) && rows >= codebookPanelMinRowsAMX(*w1);
            if (!a0 && !a1)
                return nullptr;
            const bool need_low =
                (a0 && codebookPanelNeedsLowHalfSumAMX(*w0)) || (a1 && codebookPanelNeedsLowHalfSumAMX(*w1));
            const bool need_sum =
                (a0 && codebookPanelNeedsSumAMX(*w0)) || (a1 && codebookPanelNeedsSumAMX(*w1));
            const bool need_qsums =
                (a0 && codebookPanelNeedsQuarterSumAMX(*w0)) || (a1 && codebookPanelNeedsQuarterSumAMX(*w1));
            out_view = packIndexed(row_ptrs, low_ptrs, scale_ptrs, rows, k_blocks, need_low, need_sum, need_qsums);
            return &out_view;
        }
    };

    // =========================================================================
    // Five Unified 0-ULP AMX-INT8 Entrypoints (implemented in .cpp)
    // =========================================================================

    /**
     * @brief Entrypoint 1: Indexed-row 64-col chunk projection across all 23 codebooks.
     */
    bool runCodebookStripChunkPanelAMX(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[kPanelChunkColsAMX],
        int chunk,
        int k_blocks,
        int k_tiles,
        int bpt,
        const int16_t *const *low_sum_ptrs = nullptr,
        const float *const *scale_ptrs = nullptr,
        int cols = kPanelChunkColsAMX,
        const PrepackedAMXInputView *prepacked_a = nullptr) noexcept;

    /**
     * @brief Entrypoint 2: Indexed-row arbitrary K-range `[kb_start, kb_end)` projection.
     */
    bool runCodebookStripChunkKRangePanelAMX(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[kPanelChunkColsAMX],
        int chunk,
        int kb_start,
        int kb_end,
        int cols = kPanelChunkColsAMX) noexcept;

    /**
     * @brief Entrypoint 3: Contiguous dense-band 64-col chunk projection with optional bias & NT-store.
     */
    bool runCodebookContiguousBandPanelAMX(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_band,
        const int16_t *low_band,
        const float *scale_band,
        int band_rows,
        int k_blocks,
        float *dst_band,
        size_t dst_ldc,
        const float *bias_chunk,
        int chunk,
        int k_tiles,
        int bpt,
        int cols_in_chunk,
        bool use_nt_store = false,
        const PrepackedAMXInputView *prepacked_a = nullptr) noexcept;

    /**
     * @brief Entrypoint 4: Fused TwoTermQ8 (`primary + residual`) 64-col chunk projection.
     */
    bool runCodebookTwoTermChunkPanelAMX(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *primary_base,
        const Q8_1Block *residual_base,
        float *output,
        size_t output_ldc,
        int live_rows,
        int chunk,
        int cols_in_chunk,
        const int16_t *low_pair_base = nullptr,
        const float *scale_pair_base = nullptr,
        bool use_nt_store = false,
        const PrepackedAMXInputView *prepacked_a = nullptr,
        bool output_is_chunk_local = false) noexcept;

    /**
     * @brief Entrypoint 5: Single-pass 16-row AMX-INT8 Q4_0 shadow scan over one 16-col tile.
     */
    void dotQ4ShadowTile16BatchAMX(
        const uint8_t *tiles_base,
        size_t tile_stride_bytes,
        int tile_begin,
        int tile_count,
        const uint8_t *stream_end,
        const int8_t *a_amx,
        const float *da_amx,
        const float *neg8_amx,
        int bpr,
        int rows,
        float (*out_tiles)[16][16]) noexcept;

    /**
     * @brief Entrypoint 6: Single-pass kb-outer 4-z L1d-fused shared-B AMX-INT8 E8M0 (MXFP4) projection.
     *
     * Decodes each 1088 B MXFP4 block once into a 4 KiB ping-pong L1d buffer overlapped with
     * 4-quarter TMUL execution (1-tile for 7<=m<=16, 2-tile shared-B for 17<=m<=32, multi-pair
     * shared-B for m>32), with 0-ULP K-tile boundary folding and cross-chunk T1/T0 prefetch.
     */
    bool runDirectE8M0KbOuter4zAMX(
        const CPUNativeQuantisedPackedWeights &packed,
        const PrepackedAMXInputView &prepacked_a,
        int m,
        float *output,
        int k_tiles,
        int bpt) noexcept;

} // namespace llaminar2::cpu::native_quantised::codebook_panels_amx
