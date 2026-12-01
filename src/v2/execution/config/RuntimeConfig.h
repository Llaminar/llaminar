/**
 * @file RuntimeConfig.h
 * @brief Runtime configuration for inference
 * @author David Sanftenberg
 * @date 2025-10-25
 *
 * Encapsulates runtime parameters that affect inference behavior but are not
 * part of the model architecture (which comes from GGUF metadata).
 *
 * Typed MoE maintenance policy is a complete value identity: defaulted equality
 * includes every scheduling, capacity, ownership and explicit optional setting.
 * Admission observers compare the original request with resolved configuration
 * and execution-plan publication through that identity; normalization must not
 * silently substitute a different maintenance mode or erase an explicit value.
 * CPU serial storage declarations survive admission and runtime projection.
 */

#pragma once

#include "collective/RankOrderedNativeResources.h"

#include "../../backends/ComputeBackend.h"
#include "../../utils/CPUFeatures.h"
#include "../../utils/DebugEnv.h"
#include "../../utils/Logger.h"
#include "../../loaders/ImmutableRowTablePolicy.h"
#include "../local_execution/graph/ReadAheadScheduling.h"
#include "../prefix_cache/RetentionTypes.h"
#include "RoutedExpertPolicy.h"
#include "OrdinaryTerminalProjectionCapacity.h"
#include "MTPDepthDefaults.h"
#include "MTPDepthPolicyTypes.h"
#include "MTPDepthPolicyScope.h"
#include "../mtp/MTPConditionForwardPurpose.h"
#include "../mtp/MTPVerifierGraphFamily.h"
#include "../moe/DeviceMoERebalancePolicyShared.h"
#include <algorithm>
#include <bit>
#include <cctype>
#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
    class RetainedHostServiceDeclarations;

    class NativeContextPreparation;
    struct CPUSerialExpertStorageAdmission;
    class ResolvedImmutableRowTablePlacement;


    /**
     * @brief Fused attention execution backend
     *
     * Selects which implementation to use for fused attention + Wo projection.
     */
    enum class FusedAttentionBackend
    {
        JIT,        ///< AVX-512 VNNI JIT (fastest, default)
        REFERENCE,  ///< Pure C++ reference (for testing/debugging)
        TILED,      ///< Cache-blocked tiled (balanced)
        Q16_INTEGER ///< Pure integer Q16_1 reference (experimental)
    };

    /**
     * @brief Parse FusedAttentionBackend from string
     * @param s Backend name ("jit", "reference", "tiled")
     * @return Corresponding backend enum, or JIT if unrecognized
     */
    inline FusedAttentionBackend parseFusedAttentionBackend(const std::string &s)
    {
        if (s == "reference" || s == "ref")
            return FusedAttentionBackend::REFERENCE;
        if (s == "tiled")
            return FusedAttentionBackend::TILED;
        if (s == "q16_integer" || s == "q16" || s == "q16_int")
            return FusedAttentionBackend::Q16_INTEGER;
        return FusedAttentionBackend::JIT; // Default
    }

    /**
     * @brief Convert FusedAttentionBackend to string
     */
    inline const char *fusedAttentionBackendToString(FusedAttentionBackend b)
    {
        switch (b)
        {
        case FusedAttentionBackend::JIT:
            return "JIT";
        case FusedAttentionBackend::REFERENCE:
            return "REFERENCE";
        case FusedAttentionBackend::TILED:
            return "TILED";
        case FusedAttentionBackend::Q16_INTEGER:
            return "Q16_INTEGER";
        default:
            return "UNKNOWN";
        }
    }

    /**
     * @brief Weight loading strategy
     *
     * Determines how weights are loaded from GGUF and stored in memory.
     * This is independent of the compute precision used during inference.
     *
     * NATIVE (default): Keep weights in original GGUF format
     *   - Memory efficient (weights stay compressed)
     *   - Dequantization happens on-the-fly in GEMM kernels (per-operation)
     *   - Original formats: IQ4_NL, Q4_0, Q6_K, Q8_0, F16, F32, etc.
     *   - Best for memory-constrained environments
     *
     * CONVERT_TO_FP32: Dequantize all weights to FP32 at load time
     *   - Higher memory usage (4 bytes per weight element)
     *   - No runtime dequantization overhead
     *   - Useful for parity testing against reference implementations
     *
     * CONVERT_TO_BF16: Dequantize all weights to BF16 at load time
     *   - Moderate memory usage (2 bytes per weight element)
     *   - Best for Intel Sapphire Rapids+ (AMX BF16 instructions)
     *
     * CONVERT_TO_FP16: Dequantize all weights to FP16 at load time
     *   - Moderate memory usage (2 bytes per weight element)
     *   - Best for ARM/mobile/GPU hardware with native FP16 support
     *
     * CONVERT_TO_INT8: Dequantize all weights to INT8 at load time
     *   - Low memory usage (1 byte per weight element)
     *   - Enables AVX512-VNNI (CPU) and CUDA INT8 Tensor Cores
     *   - Requires scale factors to be stored separately
     */
    enum class WeightPrecision
    {
        NATIVE,          ///< Keep weights in original GGUF format (default, on-the-fly dequant)
        CONVERT_TO_FP32, ///< Dequantize all weights to FP32 at load (high memory, no runtime dequant)
        CONVERT_TO_BF16, ///< Dequantize all weights to BF16 at load (Intel AMX optimization)
        CONVERT_TO_FP16, ///< Dequantize all weights to FP16 at load (ARM/GPU optimization)
        CONVERT_TO_INT8  ///< Dequantize all weights to INT8 at load (AVX512-VNNI, CUDA INT8)
    };

    /**
     * @brief Compute precision for intermediate activations and accumulation
     *
     * Determines the precision used for:
     * - Activation tensors (hidden states between layers)
     * - Accumulation buffers (GEMM output, attention scores, etc.)
     * - Intermediate computations (softmax, RMSNorm, SwiGLU, etc.)
     *
     * This is INDEPENDENT of weight precision - you can have:
     * - Native quantized weights (IQ4_NL) with FP32 activations (most common)
     * - FP32 weights with BF16 activations (memory bandwidth optimization)
     * - Quantized weights with INT32 activations (accumulation buffer for GEMM)
     * - Any combination that makes sense for your use case
     *
     * FP32 (default): All activations and accumulation in 32-bit float
     *   - Highest numerical accuracy
     *   - Standard baseline for correctness validation
     *   - 4 bytes per activation element
     *
     * BF16: All activations and accumulation in bfloat16
     *   - Reduced memory bandwidth (2× faster on Ice Lake+)
     *   - Slightly reduced accuracy (acceptable for most models)
     *   - 2 bytes per activation element
     *   - Requires BF16-aware kernels for RMSNorm, Softmax, etc.
     *
     * FP16: All activations and accumulation in half precision
     *   - Reduced memory bandwidth (faster on ARM/GPU)
     *   - Requires careful handling of numerical stability
     *   - 2 bytes per activation element
     *
     * Q8_1: Block-quantized 8-bit integer with scale and sum
     *   - Extreme memory bandwidth reduction (1.125 bytes per element)
     *   - 36 bytes per 32 elements (Q8_1Block structure)
     *   - Ideal for residual storage (3.5x compression vs FP32)
     *   - Pre-computed sum enables efficient VNNI dot products
     */
    enum class ActivationPrecision
    {
        FP32,      ///< 32-bit float activations (default, highest accuracy)
        BF16,      ///< bfloat16 activations (Intel AMX, reduced bandwidth)
        FP16,      ///< 16-bit float activations (ARM/GPU optimization)
        Q8_1,      ///< Block-quantized int8 (36 bytes per 32 elements, 3.5x compression)
        Q16_1,     ///< Block-quantized int16 (72 bytes per 32 elements, 266× better than Q8_1)
        Hybrid,    ///< Mixed precision: FP32 residual, BF16 KV cache, Q8_1 QKV activations
        HybridQ16, ///< Mixed precision: Q16_1 residual, Q8_1 activations (62% memory savings)
        TQ4,       ///< TurboQuant 4-bit KV cache (7.5× compression vs FP32)
        TQ8,       ///< TurboQuant 8-bit value storage
        AQ8        ///< Cubic-companded int8 attention-key storage
    };

    /**
     * @brief Convert ActivationPrecision enum to string for logging
     */
    inline const char *activationPrecisionToString(ActivationPrecision prec)
    {
        switch (prec)
        {
        case ActivationPrecision::FP32:
            return "FP32";
        case ActivationPrecision::BF16:
            return "BF16";
        case ActivationPrecision::FP16:
            return "FP16";
        case ActivationPrecision::Q8_1:
            return "Q8_1";
        case ActivationPrecision::Q16_1:
            return "Q16_1";
        case ActivationPrecision::Hybrid:
            return "Hybrid";
        case ActivationPrecision::HybridQ16:
            return "HybridQ16";
        case ActivationPrecision::TQ4:
            return "TQ4";
        case ActivationPrecision::TQ8:
            return "TQ8";
        case ActivationPrecision::AQ8:
            return "AQ8";
        default:
            return "Unknown";
        }
    }

    /**
     * @brief Explicit KV cache storage precision mode
     *
     * AUTO defaults to FP16 — half the VRAM of FP32 with <2% decode throughput impact
     * (GPU-side conversion via hip_convert_tensor_to_fp32).
     */
    enum class KVCachePrecision
    {
        AUTO,
        FP32,
        FP16,
        Q8_1,
        Q16_1,
        TQ4,
        TQ ///< TurboQuant asymmetric: TQ8 for K, TQ4 for V
    };

    inline const char *kvCachePrecisionToString(KVCachePrecision precision)
    {
        switch (precision)
        {
        case KVCachePrecision::AUTO:
            return "AUTO (Q16_1 on CPU, FP16 on GPU)";
        case KVCachePrecision::FP32:
            return "FP32";
        case KVCachePrecision::FP16:
            return "FP16";
        case KVCachePrecision::Q8_1:
            return "Q8_1";
        case KVCachePrecision::Q16_1:
            return "Q16_1";
        case KVCachePrecision::TQ4:
            return "TQ4";
        case KVCachePrecision::TQ:
            return "TQ (TQ8 K + TQ4 V)";
        default:
            return "UNKNOWN";
        }
    }

    inline KVCachePrecision parseKVCachePrecision(const std::string &value)
    {
        std::string lower = value;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c)
                       { return static_cast<char>(std::tolower(c)); });

        if (lower == "fp32" || lower == "f32")
            return KVCachePrecision::FP32;
        if (lower == "fp16" || lower == "f16")
            return KVCachePrecision::FP16;
        if (lower == "q8_1" || lower == "q8" || lower == "q81")
            return KVCachePrecision::Q8_1;
        if (lower == "q16_1" || lower == "q16" || lower == "q161" || lower == "i16" || lower == "int16")
            return KVCachePrecision::Q16_1;
        if (lower == "tq4")
            return KVCachePrecision::TQ4;
        if (lower == "tq")
            return KVCachePrecision::TQ;
        return KVCachePrecision::AUTO;
    }

    inline ActivationPrecision resolveKVCacheStoragePrecision(
        KVCachePrecision mode, bool is_cpu = false)
    {
        switch (mode)
        {
        case KVCachePrecision::FP32:
            return ActivationPrecision::FP32;
        case KVCachePrecision::FP16:
            return ActivationPrecision::FP16;
        case KVCachePrecision::Q8_1:
            return ActivationPrecision::Q8_1;
        case KVCachePrecision::Q16_1:
            return ActivationPrecision::Q16_1;
        case KVCachePrecision::TQ4:
            return ActivationPrecision::TQ4;
        case KVCachePrecision::TQ:
            return ActivationPrecision::TQ8; // K precision; V uses TQ4 via asymmetric cache
        case KVCachePrecision::AUTO:
        default:
            // CPU: Q16_1 uses VNNI int16 attention — ~1.4x decode speedup, 50% KV memory
            // GPU: FP16 — half the VRAM with <2% decode throughput cost
            return is_cpu ? ActivationPrecision::Q16_1 : ActivationPrecision::FP16;
        }
    }

    inline std::string normalizeRuntimeConfigToken(std::string value)
    {
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c)
                       { return static_cast<char>(std::tolower(c)); });
        std::replace(value.begin(), value.end(), '-', '_');
        return value;
    }

    /**
     * @brief Where reusable prefix state is kept (on/off is `--prefix-cache`).
     *
     * | Mode   | Discrete GPU     | UMA          | CPU        |
     * |--------|------------------|--------------|------------|
     * | device | GPU              | GPU          | RAM        |
     * | ram    | GPU + RAM        | GPU          | RAM        |
     * | disk   | GPU + disk       | GPU + disk   | RAM + disk |
     * | tiered | GPU + RAM + disk | GPU + disk   | RAM + disk |
     */
    enum class PrefixCacheStorageMode
    {
        Device,
        Ram,
        Disk,
        Tiered,
    };

    inline const char *prefixCacheStorageModeToString(PrefixCacheStorageMode mode)
    {
        switch (mode)
        {
        case PrefixCacheStorageMode::Device:
            return "device";
        case PrefixCacheStorageMode::Ram:
            return "ram";
        case PrefixCacheStorageMode::Disk:
            return "disk";
        case PrefixCacheStorageMode::Tiered:
            return "tiered";
        default:
            return "unknown";
        }
    }

    /**
     * @brief Parse one storage mode.
     * @return The mode, or empty for an unknown token.
     * @throws std::invalid_argument For `disabled`/`off`: disabling prefix
     *         caching is `--no-prefix-cache`, never a storage mode.
     */
    inline std::optional<PrefixCacheStorageMode> parsePrefixCacheStorageMode(const std::string &value)
    {
        const std::string normalized = normalizeRuntimeConfigToken(value);
        if (normalized == "disabled" || normalized == "off")
            throw std::invalid_argument(
                "prefix cache storage '" + value + "' is not a storage mode; "
                "use --no-prefix-cache (prefix_cache.enabled: false) to disable prefix caching");
        if (normalized == "device")
            return PrefixCacheStorageMode::Device;
        if (normalized == "ram")
            return PrefixCacheStorageMode::Ram;
        if (normalized == "disk")
            return PrefixCacheStorageMode::Disk;
        if (normalized == "tiered")
            return PrefixCacheStorageMode::Tiered;
        return std::nullopt;
    }

    enum class PrefixCacheTerminalStateMode
    {
        Off,
        Auto,
        Always,
    };

    inline const char *prefixCacheTerminalStateModeToString(PrefixCacheTerminalStateMode mode)
    {
        switch (mode)
        {
        case PrefixCacheTerminalStateMode::Off:
            return "off";
        case PrefixCacheTerminalStateMode::Auto:
            return "auto";
        case PrefixCacheTerminalStateMode::Always:
            return "always";
        default:
            return "unknown";
        }
    }

    inline std::optional<PrefixCacheTerminalStateMode> parsePrefixCacheTerminalStateMode(const std::string &value)
    {
        const std::string normalized = normalizeRuntimeConfigToken(value);
        if (normalized == "off" || normalized == "disabled")
            return PrefixCacheTerminalStateMode::Off;
        if (normalized == "auto")
            return PrefixCacheTerminalStateMode::Auto;
        if (normalized == "always")
            return PrefixCacheTerminalStateMode::Always;
        return std::nullopt;
    }

    enum class PrefixCacheMoEPolicy
    {
        Disabled,
        PlacementFingerprint,
        InvalidateOnRebalance,
    };

    inline const char *prefixCacheMoEPolicyToString(PrefixCacheMoEPolicy policy)
    {
        switch (policy)
        {
        case PrefixCacheMoEPolicy::Disabled:
            return "disabled";
        case PrefixCacheMoEPolicy::PlacementFingerprint:
            return "placement-fingerprint";
        case PrefixCacheMoEPolicy::InvalidateOnRebalance:
            return "invalidate-on-rebalance";
        default:
            return "unknown";
        }
    }

    inline std::optional<PrefixCacheMoEPolicy> parsePrefixCacheMoEPolicy(const std::string &value)
    {
        const std::string normalized = normalizeRuntimeConfigToken(value);
        if (normalized == "disabled" || normalized == "off")
            return PrefixCacheMoEPolicy::Disabled;
        if (normalized == "placement_fingerprint" || normalized == "fingerprint")
            return PrefixCacheMoEPolicy::PlacementFingerprint;
        if (normalized == "invalidate_on_rebalance" || normalized == "invalidate")
            return PrefixCacheMoEPolicy::InvalidateOnRebalance;
        return std::nullopt;
    }

    /**
     * @brief Resolve the default durable prefix-cache directory.
     *
     * The path is expanded here instead of storing a literal `~`, because C++
     * filesystem APIs do not perform shell expansion. An empty result is a
     * deliberate hard signal that the process has no usable HOME directory;
     * callers enabling a disk budget can then report a configuration error.
     */
    inline std::string defaultPrefixCacheDiskDirectory()
    {
        const char *home = DebugEnv::envValue("HOME");
        if (!home || home[0] == '\0')
            return {};
        return (std::filesystem::path(home) / ".llaminar" / "kvcache").string();
    }

    /** Default bounded host-memory capacity for reusable prefix state. */
    inline constexpr size_t kDefaultPrefixCacheRamBudgetBytes =
        4ull * 1024ull * 1024ull * 1024ull;

    /** Default bounded accelerator-memory capacity for the hottest prefixes. */
    inline constexpr size_t kDefaultPrefixCacheDeviceBudgetBytes =
        256ull * 1024ull * 1024ull;

    /**
     * @brief Resolve physical bytes reserved by a whole-block device tier.
     *
     * Prefix device-hot storage allocates a fixed number of immutable slots;
     * a trailing budget remainder cannot hold a block and is never passed to
     * the GPU allocator.  Memory admission and runtime construction both use
     * this function so configured policy and physical ownership cannot drift.
     *
     * @param budget_bytes Configured maximum device-tier capacity.
     * @param block_bytes Exact serialized bytes owned by one slot.
     * @return Largest whole-block allocation not exceeding the budget, or zero
     *         when either input cannot represent one slot.
     */
    [[nodiscard]] inline constexpr size_t
    prefixCacheWholeBlockReservationBytes(
        size_t budget_bytes,
        size_t block_bytes) noexcept
    {
        if (budget_bytes == 0u || block_bytes == 0u ||
            block_bytes > budget_bytes)
        {
            return 0u;
        }
        return (budget_bytes / block_bytes) * block_bytes;
    }

    /**
     * Default bounded durable capacity for prefixes evicted from RAM.
     *
     * Disk storage is sparse and demand-allocated; this value is a retention
     * ceiling, not startup allocation. Thirty-two GiB retains useful service
     * history without allowing an unconfigured server to consume a volume.
     */
    inline constexpr size_t kDefaultPrefixCacheDiskBudgetBytes =
        32ull * 1024ull * 1024ull * 1024ull;

    /** @brief Review-sealed configurable, aligned serving geometry pair: the
 * physical KV page size and the per-request prefill compute chunk are SEPARATE
 * configurable token counts, resolved once through the canonical config +
 * admission path. Nominal full chunks are aligned to whole pages (chunk = a
 * positive integer multiple of the page); a partial prefix hit, final prompt
 * tail or short request executes ONLY its actual live tokens (no padding);
 * incompatible authored geometry is REJECTED explicitly (never rounding up
 * useful work). Page-map metadata and SSD extent sizes have their own units. */
struct ServingGeometryConfig
{
    int page_tokens = 8;   ///< Physical pooled KV page size (current default).
    int chunk_tokens = 64; ///< Per-request prefill compute chunk (8 pages).
    /** @return Whether the pair is valid (positive, chunk aligned to page). */
    bool aligned(std::string *error = nullptr) const noexcept
    {
        if (page_tokens <= 0 || chunk_tokens <= 0)
        {
            if (error) *error = "serving geometry page and chunk must be positive";
            return false;
        }
        if (chunk_tokens % page_tokens != 0)
        {
            if (error) *error = "serving geometry chunk must be a whole-page multiple";
            return false;
        }
        return true;
    }
};

    /**
     * @brief Authored paged-KV serving policy (design §4.3/§8.4).
     *
     * Pool and tier capacities are authored through the prefix-cache
     * budgets, storage and directory; this record holds only serving policy
     * with no prefix-cache equivalent.
     */
    struct PagedKVTierConfig
    {
        /** @brief Operator ceiling on accepted retention classes (§8.4/P0 §4).
         * When set, a request retention class whose rank exceeds the ceiling
         * is REFUSED with a precise invalid_request_error (never demoted to a
         * lower class silently). Nullopt = no ceiling. */
        std::optional<RetentionClass> retention_classes_ceiling;

        /** @return Whether the typed intent is complete and representable. */
        bool valid(std::string * = nullptr) const noexcept { return true; }
    };

    /**
     * @brief Resolved capacities for one packed KV instance.
     *
     * Derived once from the prefix-cache configuration (never authored
     * separately): the resident pool cap bounds all KV in the tier, running
     * requests and idle prefixes alike; a positive disk quota enables the disk
     * retention tier, whose extent journal membership the planner derives from
     * the admitted pool geometry.
     */
    struct PagedKVTierLimits
    {
        /** Complete instance cap; 0 means the remaining admitted bytes. */
        size_t pool_cap_bytes = 0;
        size_t disk_cap_bytes = 0;        ///< Finite disk quota; > 0 enables the disk tier.
        std::string disk_dir;             ///< Configured directory, required with a quota.

        /** @return Whether a disk retention tier is configured. */
        bool diskEnabled() const noexcept { return disk_cap_bytes > 0; }

        /** @return Whether the resolved limits are complete and representable. */
        bool valid(std::string *error = nullptr) const noexcept
        {
            if (disk_cap_bytes > 0 && disk_dir.empty())
            {
                if (error) *error = "paged KV disk tier requires a configured directory with its quota";
                return false;
            }
            if (disk_cap_bytes == 0 && !disk_dir.empty())
            {
                if (error) *error = "paged KV disk directory requires a positive disk quota (a directory alone would be unconsumed)";
                return false;
            }
            return true;
        }
    };

    struct PrefixCacheRuntimeConfig
    {
        bool enabled = true;
        PrefixCacheStorageMode storage_mode = PrefixCacheStorageMode::Tiered;
        int block_size = 64;
        size_t ram_budget_bytes = kDefaultPrefixCacheRamBudgetBytes;
        size_t device_budget_bytes = kDefaultPrefixCacheDeviceBudgetBytes;
        size_t disk_budget_bytes = kDefaultPrefixCacheDiskBudgetBytes;
        std::string disk_dir = defaultPrefixCacheDiskDirectory();
        PrefixCacheTerminalStateMode terminal_state = PrefixCacheTerminalStateMode::Auto;
        PrefixCacheMoEPolicy moe_policy = PrefixCacheMoEPolicy::PlacementFingerprint;
    };

    /**
     * @brief Refusal for a storage mode the ring prefix cache cannot serve.
     *
     * The ring cache keeps RAM as its base tier, so `disk` (a disk tier
     * without RAM) is not representable there; a run that keeps the ring
     * refuses it at startup rather than substituting another combination.
     * `device` keeps its existing ring behaviour.
     * @return Empty when the ring serves the configuration.
     */
    inline const char *ringPrefixCacheStorageRefusal(const PrefixCacheRuntimeConfig &prefix) noexcept
    {
        if (prefix.enabled && prefix.storage_mode == PrefixCacheStorageMode::Disk)
            return "--prefix-cache-storage disk is not available on this execution path yet "
                   "(use ram or tiered, or --no-prefix-cache)";
        return "";
    }

    inline const char *mtpVerifyModeToString(MTPVerifyMode mode)
    {
        switch (mode)
        {
        case MTPVerifyMode::Greedy:
            return "greedy";
        case MTPVerifyMode::SpeculativeSampling:
            return "speculative-sampling";
        default:
            return "unknown";
        }
    }

    inline std::optional<MTPVerifyMode> parseMTPVerifyMode(const std::string &value)
    {
        const std::string normalized = normalizeRuntimeConfigToken(value);
        if (normalized == "greedy")
            return MTPVerifyMode::Greedy;
        if (normalized == "speculative_sampling" || normalized == "sampling")
            return MTPVerifyMode::SpeculativeSampling;
        return std::nullopt;
    }

    enum class MTPDepthPolicyMode
    {
        Fixed,
        Observe,
        Dynamic,
    };

    inline const char *mtpDepthPolicyModeToString(MTPDepthPolicyMode mode)
    {
        switch (mode)
        {
        case MTPDepthPolicyMode::Fixed:
            return "fixed";
        case MTPDepthPolicyMode::Observe:
            return "observe";
        case MTPDepthPolicyMode::Dynamic:
            return "dynamic";
        default:
            return "unknown";
        }
    }

    inline std::optional<MTPDepthPolicyMode> parseMTPDepthPolicyMode(const std::string &value)
    {
        const std::string normalized = normalizeRuntimeConfigToken(value);
        if (normalized == "fixed" || normalized == "off")
            return MTPDepthPolicyMode::Fixed;
        if (normalized == "observe" || normalized == "profile")
            return MTPDepthPolicyMode::Observe;
        if (normalized == "dynamic" || normalized == "adaptive")
            return MTPDepthPolicyMode::Dynamic;
        return std::nullopt;
    }

    /** @brief Request-selected depth policy, retaining automatic threshold intent. */
    struct MTPDepthPolicyConfig
    {
        MTPDepthPolicyMode mode = MTPDepthPolicyMode::Fixed;
        MTPDepthPolicyBackend backend = MTPDepthPolicyBackend::Any;
        MTPDepthPolicyModelClass model_class = MTPDepthPolicyModelClass::Any;
        MTPDepthPolicyScope scope; ///< Frozen runtime projection; never request-authored.
        int min_depth = 1;
        int max_depth = 0;     ///< 0 selects the complete supported adaptive range.
        int initial_depth = 0; ///< 0 derives from a policy-specific default.
        int window_size = 16;
        int min_samples = 4;
        int cooldown_steps = 8;
        int promote_consecutive_windows = 3;
        /**
         * @brief Use the offline-trained depth policy table for dynamic mode.
         *
         * The generated table is deterministic C++ produced by the benchmark
         * training pipeline. It can make earlier promote/demote decisions from
         * the same rolling-window counters as the handwritten fallback policy.
         * Fixed mode ignores this flag.
         */
        bool use_generated_policy = true;
        double promote_full_accept_rate = 1.0;
        /**
         * @brief Explicit demotion threshold, or automatic hardware default.
         *
         * An absent value is distinct from explicitly requesting 0.30. Keep
         * this intent through CLI/YAML round trips and request coordination;
         * topology-bound admission, not the parser, resolves the number.
         */
        std::optional<double> demote_zero_accept_rate;
        /**
         * @brief Draft-token acceptance rate below which dynamic depth demotes.
         *
         * This threshold shrinks deeper speculative drafts toward depth 1.
         * Depth 0 is an explicit bypass mode and is entered only through the
         * zero-acceptance threshold. Keep the default conservative:
         * stochastic requests can have noisy short windows, and over-eager
         * demotion causes depth churn before the verifier path has enough
         * samples to prove that a lower depth is actually faster.
         */
        double demote_acceptance_rate = 0.55;
    };

    /**
     * @brief Parse automatic intent or one finite explicit demotion probability.
     * @param value CLI/YAML scalar, either "auto" or a number in [0, 1].
     * @return Empty for automatic hardware defaults; otherwise the exact value.
     * @throws std::invalid_argument for malformed or out-of-range input.
     */
    [[nodiscard]] inline std::optional<double> parseMTPZeroAcceptDemotionRate(
        const std::string &value)
    {
        const auto normalized = normalizeRuntimeConfigToken(value);
        if (normalized == "auto")
            return std::nullopt;
        std::size_t consumed = 0;
        const double rate = std::stod(normalized, &consumed);
        if (consumed != normalized.size() || !std::isfinite(rate) || rate < 0.0 || rate > 1.0)
            throw std::invalid_argument("MTP zero-accept demotion threshold must be auto or in [0, 1]");
        return rate;
    }

    /**
     * @brief Resolve the effective initial MTP draft depth.
     *
     * CPU controllers and GPU request admission share this single resolver.
     * Explicit initial depth and fixed mode retain their authored values;
     * adaptive mode uses its trained backend/model winner when available.
     * Otherwise greedy starts at depth 2 and stochastic at the minimum. An
     * explicit depth-zero range starts at zero. Resolution is admission-time
     * only: live GPU adaptation remains entirely device-owned.
     * @param config Request policy, including backend/model class and bounds.
     * @param configured_draft_tokens Fixed execution depth.
     * @param verify_mode Effective sampling specialization for this request.
     * @return Starting depth without changing retained capacity or user intent.
     */
    [[nodiscard]] int resolveMTPDepthPolicyInitialDepth(
        const MTPDepthPolicyConfig &config,
        int configured_draft_tokens,
        MTPVerifyMode verify_mode = MTPVerifyMode::Greedy);

    /**
     * @enum MTPSidecarDensePolicy
     * @brief Physical placement of the learned predictor's dense/shared block.
     *
     * The predictor block is a distinct model component from both the primary
     * transformer and the terminal vocabulary head. Keeping its placement in
     * a dedicated type prevents dense-TP policy, terminal-head mirroring, and
     * routed-expert residency from being inferred from one another.
     */
    enum class MTPSidecarDensePolicy
    {
        /** Inherit the primary transformer's tensor-parallel dense layout. */
        TensorParallel,

        /**
         * Bind one complete dense/shared predictor block per participant.
         *
         * Routed experts are deliberately excluded: ExpertOverlay remains
         * their sole placement and execution authority. This policy removes
         * the tiny row-parallel collectives between recursive predictor depths
         * and preserves the single-participant Q8 accumulation contract.
         */
        ReplicatedPerParticipant,
    };

    /**
     * @enum MTPShiftedKVHeadLayout
     * @brief Physical KV-head ownership of the learned predictor cache.
     *
     * The shifted MTP cache is a separate allocation from the committed main
     * cache. A tensor-parallel predictor inherits the main attention shard,
     * while a replicated predictor projects and stores every model KV head on
     * each participant. Naming that distinction prevents memory admission,
     * prefix archival, and runtime cache construction from independently
     * inferring incompatible byte geometries.
     */
    enum class MTPShiftedKVHeadLayout
    {
        /** Store the same participant-local KV-head shard as main attention. */
        PrimaryTensorParallelShard,

        /** Store every model KV head independently on each TP participant. */
        FullModelPerParticipant,
    };

    /** @return Stable CLI/YAML spelling for an MTP sidecar dense policy. */
    inline const char *mtpSidecarDensePolicyToString(
        MTPSidecarDensePolicy policy) noexcept
    {
        switch (policy)
        {
        case MTPSidecarDensePolicy::TensorParallel:
            return "tensor-parallel";
        case MTPSidecarDensePolicy::ReplicatedPerParticipant:
            return "replicated-per-participant";
        }
        return "unknown";
    }

    /**
     * @brief Parse one canonical MTP sidecar dense placement spelling.
     * @param value CLI or YAML token.
     * @return Typed policy, or `std::nullopt` for an unknown spelling.
     */
    inline std::optional<MTPSidecarDensePolicy> parseMTPSidecarDensePolicy(
        const std::string &value)
    {
        const std::string normalized = normalizeRoutedExpertPolicyToken(value);
        if (normalized == "tensor-parallel")
            return MTPSidecarDensePolicy::TensorParallel;
        if (normalized == "replicated-per-participant")
            return MTPSidecarDensePolicy::ReplicatedPerParticipant;
        return std::nullopt;
    }

    /**
     * @enum MTPTerminalHeadPolicy
     * @brief Physical placement of final normalization and vocabulary projection weights.
     *
     * This policy names only the small terminal surface used to turn verifier
     * hidden rows into logits. It does not replicate attention blocks, dense
     * FFNs, shared MoE experts, or routed experts. Keeping that distinction in
     * the type prevents a request for a mirrored MTP head from accidentally
     * selecting the much larger replicated-dense or replicated-expert modes.
     */
    enum class MTPTerminalHeadPolicy
    {
        /**
         * Keep the model's vocabulary-sharded final norm and LM-head layout.
         *
         * CPU continuation domains select this policy automatically. Explicit
         * mirrored ownership is never replaced by a topology-derived default.
         */
        VocabularySharded,

        /**
         * Mirror the complete final norm and full-vocabulary LM head on every
         * TP participant so verifier sampling needs no tiny logits collective.
         * A participant may be an intra-rank device, a node-local MPI rank, or
         * a global MPI rank; scope does not alter the ownership policy.
         */
        MirroredFullVocabulary,

        /**
         * Frontend intent only: resolve from the complete terminal/continuation
         * domain before memory admission. Never legal in an executable graph.
         */
        Automatic,
    };

    /**
     * @brief Return the canonical CLI/YAML spelling for an MTP head policy.
     * @param policy Typed terminal-head placement policy.
     * @return Stable lowercase configuration token.
     */
    inline const char *mtpTerminalHeadPolicyToString(
        MTPTerminalHeadPolicy policy)
    {
        switch (policy)
        {
        case MTPTerminalHeadPolicy::VocabularySharded:
            return "vocabulary-sharded";
        case MTPTerminalHeadPolicy::MirroredFullVocabulary:
            return "mirrored-full-vocabulary";
        case MTPTerminalHeadPolicy::Automatic:
            return "auto";
        }
        return "unknown";
    }

    /**
     * @brief Parse one canonical MTP terminal-head placement policy.
     * @param value CLI or YAML token.
     * @return Typed policy, or `std::nullopt` for an unknown spelling.
     */
    inline std::optional<MTPTerminalHeadPolicy> parseMTPTerminalHeadPolicy(
        const std::string &value)
    {
        const std::string normalized = normalizeRoutedExpertPolicyToken(value);
        if (normalized == "auto")
            return MTPTerminalHeadPolicy::Automatic;
        if (normalized == "vocabulary-sharded")
            return MTPTerminalHeadPolicy::VocabularySharded;
        if (normalized == "mirrored-full-vocabulary")
            return MTPTerminalHeadPolicy::MirroredFullVocabulary;
        return std::nullopt;
    }

    /**
     * @brief Return whether a policy binds a complete terminal head locally.
     * @param policy Typed terminal-head placement policy.
     * @return True only for the full-vocabulary mirrored policy.
     * @throws std::logic_error if unresolved frontend intent reaches a consumer.
     */
    inline bool mtpTerminalHeadIsMirrored(
        MTPTerminalHeadPolicy policy)
    {
        switch (policy)
        {
        case MTPTerminalHeadPolicy::VocabularySharded: return false;
        case MTPTerminalHeadPolicy::MirroredFullVocabulary: return true;
        case MTPTerminalHeadPolicy::Automatic:
            throw std::logic_error("MTP terminal-head auto policy must be resolved by topology compilation before admission or graph construction");
        }
        throw std::logic_error("Invalid MTP terminal-head policy");
    }

    /**
     * @enum MTPTerminalLogitsLayout
     * @brief Resolved vocabulary ownership of one participant's MTP logits.
     *
     * The configured terminal-head policy and the model's primary LM-head
     * sharding bit jointly determine the tensor written by an MTP projection.
     * Keeping that resolution in one typed value prevents graph builders,
     * orchestrators, and samplers from independently guessing whether
     * `MTP_LOGITS` contains a complete distribution or only one vocabulary
     * shard.
     */
    enum class MTPTerminalLogitsLayout
    {
        /** Every participant writes the complete vocabulary locally. */
        FullVocabularyPerParticipant,

        /** Every participant writes only its assigned vocabulary columns. */
        VocabularyShardPerParticipant,
    };

    /**
     * @brief Resolve the physical MTP logits layout from declarative policy.
     * @param primary_lm_head_column_parallel Whether the model's primary
     *        terminal projection is vocabulary-column sharded.
     * @param policy Explicit MTP terminal-head ownership policy.
     * @return The exact tensor ownership produced by every participant.
     * @throws std::logic_error if the policy has not been topology-resolved.
     *
     * A model without a column-parallel primary head already owns a complete
     * vocabulary projection, irrespective of the requested MTP policy. When
     * the primary head is column parallel, only the explicit mirrored policy
     * authorizes use of the replicated full-vocabulary weight binding.
     */
    inline MTPTerminalLogitsLayout resolveMTPTerminalLogitsLayout(
        bool primary_lm_head_column_parallel,
        MTPTerminalHeadPolicy policy)
    {
        const bool mirrored = mtpTerminalHeadIsMirrored(policy);
        return primary_lm_head_column_parallel &&
                       !mirrored
                   ? MTPTerminalLogitsLayout::VocabularyShardPerParticipant
                   : MTPTerminalLogitsLayout::FullVocabularyPerParticipant;
    }

    /**
     * @enum MTPTerminalLogitsCollective
     * @brief Collective, if any, owned by an MTP terminal projection.
     */
    enum class MTPTerminalLogitsCollective
    {
        /** Participant output is already complete or the graph emits no logits. */
        None,

        /** A multi-rank GlobalTP domain must assemble vocabulary shards. */
        GlobalVocabularyAllGather,

        /** A homogeneous rank-local GPU graph assembles every participant's live rows. */
        NativeLocalVocabularyAllGather,
    };

    /**
     * @struct MTPTerminalLogitsCollectiveRequest
     * @brief Complete declarative input to MTP terminal collective planning.
     */
    struct MTPTerminalLogitsCollectiveRequest
    {
        MTPTerminalLogitsLayout layout =
            MTPTerminalLogitsLayout::FullVocabularyPerParticipant;
        bool sidecar_produces_logits = false;
        bool spans_multiple_global_ranks = false;
        bool native_local_gpu_tp = false; ///< Explicit local native domain, independent of MPI PP ranks.
    };

    /**
     * @brief Resolve the terminal logits collective from complete typed policy.
     * @param request Output ownership and execution-topology facts.
     * @return The explicit native-local or global gather for a sharded projection.
     *
     * KV-only shifted-prefill graphs set `sidecar_produces_logits=false` and
     * therefore never acquire a dummy terminal collective. Mirrored heads set
     * a full-vocabulary participant layout and likewise resolve to `None` for
     * local, node-local, and global TP.
     */
    inline MTPTerminalLogitsCollective resolveMTPTerminalLogitsCollective(
        const MTPTerminalLogitsCollectiveRequest &request) noexcept
    {
        if (!request.sidecar_produces_logits || request.layout !=
                MTPTerminalLogitsLayout::VocabularyShardPerParticipant)
            return MTPTerminalLogitsCollective::None;
        if (request.native_local_gpu_tp)
            return MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather;
        return request.spans_multiple_global_ranks
            ? MTPTerminalLogitsCollective::GlobalVocabularyAllGather
            : MTPTerminalLogitsCollective::None;
    }

    /**
     * @struct MTPRuntimeConfig
     * @brief Runtime and graph-layout policy for speculative MTP execution.
     */
    struct MTPRuntimeConfig
    {
        bool enabled = false;
        int draft_tokens = 1;
        /**
         * @brief Immutable hardware default selected by continuation planning.
         *
         * Request policy does not carry this field: replacing a request cannot
         * replace its physical domain or import another device's defaults.
         */
        MTPDepthDefaultsProfile depth_defaults_profile =
            MTPDepthDefaultsProfile::Portable;
        /**
         * @brief Retained graph/arena draft capacity, or zero to derive it.
         *
         * This is deliberately independent of the selected execution depth.
         * A service may retain one maximum-capacity graph family while fixed
         * requests execute smaller depths, avoiding weight-placement changes
         * and graph recapture when only the requested speculative width
         * changes. A positive value may also reserve that family while
         * @ref enabled is false. That state means "MTP-capable but not executing
         * MTP", which lets a long-lived model authority switch request policy
         * without re-solving ExpertOverlay capacity or reloading weights. A
         * positive value must cover the fixed depth or adaptive policy ceiling
         * when execution is enabled; it never authorizes the depth controller
         * to select additional drafts.
         */
        int graph_capacity_draft_tokens = 0;
        /**
         * @brief Maximum number of requests to amortize in one speculative transaction.
         *
         * vLLM-style production MTP batches target verification rows across
         * requests so tiny per-request verifier/condition forwards do not
         * dominate MoE decode. Values greater than one are a real runner
         * capacity request: planning must size request-local state and graph
         * buffers for at least this many active verifier rows. Live decode may
         * still hard-fail unsupported batched transaction paths until Phase 8
         * wires the corresponding scheduler execution.
         */
        int max_request_batch = 1;
        /**
         * @brief Admit stochastic requests by default, including greedy specialization.
         *
         * Request admission specializes the execution/depth policy for an
         * argmax sampler without changing this retained capability or capacity.
         */
        MTPVerifyMode verify_mode = MTPVerifyMode::SpeculativeSampling;
        /**
         * @brief Placement of the predictor block's dense/shared weights.
         *
         * A learned sidecar is one compact layer whose output recursively feeds
         * the next draft. Replication is the production default because it
         * removes small per-depth dense collectives, keeps quantized accumulation
         * independent of TP degree, and costs only that one block per participant.
         * Routed experts continue to follow the ExpertOverlay owner map.
         */
        MTPSidecarDensePolicy sidecar_dense_policy =
            MTPSidecarDensePolicy::ReplicatedPerParticipant;
        /**
         * @brief Placement of the verifier's final norm and LM-head weights.
         *
         * Low-level runtime construction starts with a concrete mirrored policy.
         * The public OrchestrationConfig instead starts with Automatic intent;
         * ExecutionPlanBuilder resolves it once to vocabulary shards for CPU
         * continuation and measured dense-Qwen RTX 3090/MI50 local TP2, and
         * mirrors other accelerator domains before admission. This runtime
         * value then owns both graph layout and physical-weight accounting.
         */
        MTPTerminalHeadPolicy terminal_head_policy =
            MTPTerminalHeadPolicy::MirroredFullVocabulary;
        bool require_terminal_hidden_for_full_hit = true;
        MTPDepthPolicyConfig depth_policy;
    };

    /**
     * @brief Resolve the single effective zero-accept threshold at admission.
     * @param config Runtime policy with its topology-owned hardware profile.
     * @return Explicit request value when present, otherwise the profile value.
     */
    [[nodiscard]] inline double resolveMTPZeroAcceptDemotionRate(
        const MTPRuntimeConfig &config)
    {
        return config.depth_policy.demote_zero_accept_rate.value_or(
            defaultMTPZeroAcceptDemotionRate(config.depth_defaults_profile));
    }

    /**
     * @brief Resolve request defaults for the existing host/controller interface.
     * @param config Topology-bound runtime view of the admitted request.
     * @return Policy with concrete automatic thresholds and adaptive ceiling.
     */
    [[nodiscard]] inline MTPDepthPolicyConfig resolveMTPDepthPolicyConfig(
        const MTPRuntimeConfig &config)
    {
        auto policy = config.depth_policy;
        policy.demote_zero_accept_rate = resolveMTPZeroAcceptDemotionRate(config);
        if (policy.mode != MTPDepthPolicyMode::Fixed && policy.max_depth <= 0)
            policy.max_depth = defaultMTPAdaptiveMaximumDraftDepth();
        return policy;
    }

    /**
     * @brief Resolve the largest depth the execution policy may select.
     *
     * Fixed mode selects exactly @ref MTPRuntimeConfig::draft_tokens. Dynamic
     * and observe modes may select up to the adaptive policy ceiling. This is
     * an execution-policy bound and deliberately ignores retained graph
     * over-capacity.
     */
    inline int resolveMTPMaximumExecutionDraftDepth(
        const MTPRuntimeConfig &config)
    {
        if (config.depth_policy.mode == MTPDepthPolicyMode::Fixed)
            return std::max(1, config.draft_tokens);
        return std::max(
            1,
            config.depth_policy.max_depth > 0
                ? config.depth_policy.max_depth
                : defaultMTPAdaptiveMaximumDraftDepth());
    }

    /**
     * @brief Resolve the largest draft depth that runtime planning must own.
     *
     * By default the retained capacity equals the execution-policy ceiling.
     * An explicit @ref MTPRuntimeConfig::graph_capacity_draft_tokens may make
     * the graph, arena, transaction slots, and prepared-weight admission
     * envelope wider without changing the depth selected for execution. The
     * configuration validator rejects an explicit value narrower than the
     * execution-policy ceiling.
     */
    inline int resolveMTPMaximumDraftDepth(const MTPRuntimeConfig &config)
    {
        const int execution_maximum =
            resolveMTPMaximumExecutionDraftDepth(config);
        return config.graph_capacity_draft_tokens > 0
                   ? std::max(execution_maximum,
                              config.graph_capacity_draft_tokens)
                   : execution_maximum;
    }

    /**
     * @brief Return whether setup must retain an MTP-capable graph envelope.
     *
     * Runtime execution and setup capacity are intentionally separate. An
     * enabled policy always needs capacity; a disabled policy needs it only
     * when the caller explicitly reserves a positive graph width.
     */
    inline bool retainsMTPGraphCapacity(
        const MTPRuntimeConfig &config) noexcept
    {
        return config.enabled || config.graph_capacity_draft_tokens > 0;
    }

    /**
     * @brief Resolve the shifted-cache head layout from the sidecar policy.
     * @param config Frozen MTP execution and retained-capacity policy.
     * @param dense_tensor_parallel Whether the predictor runs in a dense TP
     *        domain rather than on one complete participant.
     * @param participant_count Number of participants in that dense domain.
     * @return The exact cache-head ownership used by runtime construction.
     *
     * A disabled request can still retain an MTP-capable graph family. Such a
     * family owns the same cache geometry as a later enabled request, so this
     * resolver follows retained capacity rather than only `config.enabled`.
     */
    [[nodiscard]] inline MTPShiftedKVHeadLayout
    resolveMTPShiftedKVHeadLayout(
        const MTPRuntimeConfig &config,
        bool dense_tensor_parallel,
        int participant_count) noexcept
    {
        return retainsMTPGraphCapacity(config) &&
                       dense_tensor_parallel &&
                       participant_count > 1 &&
                       config.sidecar_dense_policy ==
                           MTPSidecarDensePolicy::ReplicatedPerParticipant
                   ? MTPShiftedKVHeadLayout::FullModelPerParticipant
                   : MTPShiftedKVHeadLayout::PrimaryTensorParallelShard;
    }

    /**
     * @brief Convert typed shifted-cache ownership to an exact local head count.
     * @param layout Resolved physical cache layout.
     * @param model_kv_heads Complete model KV-head count.
     * @param primary_local_kv_heads KV heads owned by the main attention shard.
     * @return Number of KV heads physically stored by the shifted cache.
     * @throws std::invalid_argument when either input geometry is not positive.
     */
    [[nodiscard]] inline int resolveMTPShiftedKVLocalHeadCount(
        MTPShiftedKVHeadLayout layout,
        int model_kv_heads,
        int primary_local_kv_heads)
    {
        if (model_kv_heads <= 0 || primary_local_kv_heads <= 0)
        {
            throw std::invalid_argument(
                "MTP shifted-KV head geometry must be positive");
        }
        return layout == MTPShiftedKVHeadLayout::FullModelPerParticipant
                   ? model_kv_heads
                   : primary_local_kv_heads;
    }

    /**
     * @brief Resolve the retained draft width, or zero for an MTP-incapable setup.
     *
     * This is the canonical setup/admission identity. Execution code continues
     * to consult @ref MTPRuntimeConfig::enabled before launching an MTP
     * transaction.
     */
    inline int resolveMTPRetainedDraftCapacity(
        const MTPRuntimeConfig &config)
    {
        return retainsMTPGraphCapacity(config)
                   ? resolveMTPMaximumDraftDepth(config)
                   : 0;
    }

    /**
     * @struct MTPRequestPolicy
     * @brief Request-selectable MTP execution policy over a retained graph family.
     *
     * A long-lived production runner owns immutable physical capacity through
     * @ref MTPRuntimeConfig: graph width, request-batch capacity, predictor
     * placement, and terminal-head placement are fixed when weights and graphs
     * are admitted.  The fields below are the strictly smaller policy that may
     * change between reset request lifetimes without reallocating, rebinding,
     * or recapturing that physical family.
     *
     * Keeping this distinction typed prevents a server or parity campaign from
     * mutating the setup configuration merely to select no-MTP, fixed-depth,
     * or adaptive-depth execution for its next request.
     */
    struct MTPRequestPolicy
    {
        bool enabled = false; ///< Whether the next request executes MTP.
        int draft_tokens = 1; ///< Fixed execution depth; adaptive bounds are separate.
        MTPVerifyMode verify_mode = MTPVerifyMode::SpeculativeSampling;
        bool require_terminal_hidden_for_full_hit = true;
        MTPDepthPolicyConfig depth_policy;
    };

    /**
     * @brief Project the request-selectable fields from one startup config.
     * @param config Immutable runner setup and initial request configuration.
     * @return Initial request policy with no physical-capacity fields copied.
     */
    [[nodiscard]] inline MTPRequestPolicy makeMTPRequestPolicy(
        const MTPRuntimeConfig &config)
    {
        auto depth_policy = config.depth_policy;
        depth_policy.scope = {};
        return {
            .enabled = config.enabled,
            .draft_tokens = config.draft_tokens,
            .verify_mode = config.verify_mode,
            .require_terminal_hidden_for_full_hit =
                config.require_terminal_hidden_for_full_hit,
            .depth_policy = depth_policy,
        };
    }

    /**
     * @brief Validate a request policy against one immutable physical envelope.
     * @param policy Candidate policy for the next reset request lifetime.
     * @param retained_config Setup-time graph and weight capacity authority.
     * @return Empty on success, otherwise a precise admission diagnostic.
     */
    [[nodiscard]] inline std::optional<std::string>
    validateMTPRequestPolicy(
        const MTPRequestPolicy &policy,
        const MTPRuntimeConfig &retained_config)
    {
        if (policy.draft_tokens <= 0)
            return "MTP request draft depth must be positive";

        const bool known_verify_mode =
            policy.verify_mode == MTPVerifyMode::Greedy ||
            policy.verify_mode == MTPVerifyMode::SpeculativeSampling;
        if (!known_verify_mode)
            return "MTP request verification mode is invalid";

        const MTPDepthPolicyConfig &depth = policy.depth_policy;
        if (depth.scope != MTPDepthPolicyScope{})
            return "MTP request cannot author frozen learned-policy scope";
        const bool known_depth_mode =
            depth.mode == MTPDepthPolicyMode::Fixed ||
            depth.mode == MTPDepthPolicyMode::Observe ||
            depth.mode == MTPDepthPolicyMode::Dynamic;
        if (!known_depth_mode)
            return "MTP request depth-policy mode is invalid";
        const bool known_backend =
            depth.backend == MTPDepthPolicyBackend::Any ||
            depth.backend == MTPDepthPolicyBackend::CPU ||
            depth.backend == MTPDepthPolicyBackend::CUDA ||
            depth.backend == MTPDepthPolicyBackend::ROCm;
        if (!known_backend)
            return "MTP request depth-policy backend is invalid";
        const bool known_model_class =
            depth.model_class == MTPDepthPolicyModelClass::Any ||
            depth.model_class == MTPDepthPolicyModelClass::Dense ||
            depth.model_class == MTPDepthPolicyModelClass::MoE;
        if (!known_model_class)
            return "MTP request depth-policy model class is invalid";

        int requested_maximum = policy.draft_tokens;
        if (depth.mode != MTPDepthPolicyMode::Fixed)
        {
            if (depth.min_depth < 0)
                return "MTP request minimum adaptive depth must be non-negative";
            requested_maximum =
                depth.max_depth > 0
                    ? depth.max_depth
                    : defaultMTPAdaptiveMaximumDraftDepth();
            if (requested_maximum < depth.min_depth)
                return "MTP request maximum adaptive depth is below its minimum";
            if (depth.initial_depth < 0 ||
                (depth.initial_depth > 0 &&
                 (depth.initial_depth < depth.min_depth ||
                  depth.initial_depth > requested_maximum)))
            {
                return "MTP request initial adaptive depth is outside its admitted range";
            }
            if (depth.window_size <= 0 || depth.min_samples <= 0 ||
                depth.cooldown_steps < 0 ||
                depth.promote_consecutive_windows <= 0)
            {
                return "MTP request adaptive controller geometry is invalid";
            }
            const auto probability = [](double value)
            { return value >= 0.0 && value <= 1.0; };
            if (!probability(depth.promote_full_accept_rate) ||
                (depth.demote_zero_accept_rate &&
                 !probability(*depth.demote_zero_accept_rate)) ||
                !probability(depth.demote_acceptance_rate))
            {
                return "MTP request adaptive thresholds must be in [0, 1]";
            }
        }
        if (!policy.enabled)
            return std::nullopt;

        const int retained_depth =
            resolveMTPRetainedDraftCapacity(retained_config);
        if (retained_depth <= 0)
        {
            return "MTP request execution requires a retained graph-capacity envelope";
        }
        if (requested_maximum <= 0 || requested_maximum > retained_depth)
        {
            return "MTP request execution depth exceeds the retained graph-capacity envelope";
        }
        return std::nullopt;
    }

    /**
     * @brief Compose one active execution view without changing physical identity.
     * @param retained_config Immutable setup-time capacity and placement policy.
     * @param policy Validated request-selectable execution policy.
     * @return Runtime view consumed by request planning and diagnostics.
     *
     * The returned value is deliberately ephemeral.  It is not a second live
     * configuration authority: every physical field comes from
     * `retained_config`, and every mutable field comes from `policy`.
     */
    [[nodiscard]] inline MTPRuntimeConfig composeMTPRequestConfig(
        const MTPRuntimeConfig &retained_config,
        const MTPRequestPolicy &policy)
    {
        MTPRuntimeConfig active = retained_config;
        active.enabled = policy.enabled;
        active.draft_tokens = policy.draft_tokens;
        active.verify_mode = policy.verify_mode;
        active.require_terminal_hidden_for_full_hit =
            policy.require_terminal_hidden_for_full_hit;
        active.depth_policy = policy.depth_policy;
        return active;
    }

    /**
     * @brief Count scalar verifier widths in the admitted immutable family.
     * @param config Immutable admitted capacity, independent of active depth.
     * @param family Required execution-owned family; never inferred from depth.
     * @return Canonical grouped width count, excluding existing ordinary M1.
     * @throws std::invalid_argument for an unknown family.
     * @throws std::overflow_error when depth plus one is not representable.
     */
    [[nodiscard]] inline std::size_t resolveMTPRetainedVerifierWidthCount(
        const MTPRuntimeConfig &config, MTPVerifierGraphFamily family)
    {
        const int depth = resolveMTPRetainedDraftCapacity(config);
        if (depth == std::numeric_limits<int>::max())
            throw std::overflow_error("MTP retained verifier row capacity overflows int");
        const auto count = mtpVerifierGraphFamilyWidthCount(depth + 1, family);
        return retainsMTPGraphCapacity(config) ? count : 0u;
    }

    /**
     * @brief Count complete model forwards retained by the MTP serving family.
     * @param config Frozen runtime and graph-capacity policy.
     * @param family Required execution-owned family shared with materialization.
     * @return All condition purposes and both outcomes at every retained width.
     *
     * The MTP serving family owns speculative and committed condition forwards
     * plus greedy and stochastic/disabled grouped verifiers at every admitted
     * width. Fixed request depth may be smaller than retained capacity without
     * discovering a new graph after admission. These are complete transformer graphs, not small
     * controller fragments, and must therefore pay the per-layer graph-memory
     * charge. Keeping this count beside retained-depth resolution prevents the
     * materializer and memory admission from classifying the same graphs
     * differently.
     */
    [[nodiscard]] inline std::size_t
    resolveMTPRetainedServingForwardModelGraphIdentityCount(
        const MTPRuntimeConfig &config, MTPVerifierGraphFamily family)
    {
        const auto widths = resolveMTPRetainedVerifierWidthCount(config, family);
        return retainsMTPGraphCapacity(config)
                   ? kMTPConditionForwardPurposes.size() + std::size_t{2} * widths
                   : std::size_t{0};
    }

    /**
     * @brief Resolve semantic device-generation branch-description capacity.
     * @param maximum_draft_depth Largest graph-capacity draft depth.
     * @return Host descriptor slots required for every legal depth branch.
     * @throws std::overflow_error when the inventory exceeds size_t.
     *
     * A dynamic SWITCH parent duplicates the common verifier/publication tail
     * in every legal branch because a CUDA conditional graph cannot execute a
     * common tail after an invalid selector. The largest branch also reserves
     * the optional maintenance fragment and ExpertOverlay acquire/release pair,
     * giving `sum(2*d + 9) = D * (D + 10)`. HIP uses the same semantic family
     * as independently retained ticket-selected semantic branches. This count
     * sizes allocation-free host vectors used while composing or dispatching
     * those branches. It is deliberately not a native-executable inventory:
     * child graph cache owners are counted by MTPGraphOwnerPlan and opaque
     * driver-memory admission must never multiply bytes by this value.
     */
    inline std::size_t resolveMTPRetainedDeviceGenerationFragmentCapacity(
        int maximum_draft_depth)
    {
        if (maximum_draft_depth <= 0)
            return 0u;
        const std::size_t depth =
            static_cast<std::size_t>(maximum_draft_depth);
        if (depth >
            std::numeric_limits<std::size_t>::max() - std::size_t{10})
        {
            throw std::overflow_error(
                "MTP retained fragment depth overflows size_t");
        }
        const std::size_t branch_factor = depth + std::size_t{10};
        if (depth >
            std::numeric_limits<std::size_t>::max() / branch_factor)
        {
            throw std::overflow_error(
                "MTP retained fragment inventory overflows size_t");
        }
        return depth * branch_factor;
    }

    /**
     * @brief Resolve compact verifier rows retained by setup, or zero when absent.
     */
    inline int resolveMTPRetainedTargetQueryRows(
        const MTPRuntimeConfig &config)
    {
        if (!retainsMTPGraphCapacity(config))
            return 0;
        const int request_count = std::max(1, config.max_request_batch);
        return request_count *
               (resolveMTPRetainedDraftCapacity(config) + 1);
    }

    /**
     * @brief Resolve compact target-verifier row capacity for MTP graph buffers.
     *
     * A single request needs `maximum draft depth + 1` target rows: one row per
     * draft comparison plus the bonus row. Request-batched MTP flattens those
     * per-request rows into one compact LM-head input tensor, so capacity also
     * scales with `max_request_batch`. The default sixteen-row certification
     * is not a hard limit; larger configured policies produce larger graphs.
     */
    inline int resolveMTPMaxTargetQueryRows(const MTPRuntimeConfig &config)
    {
        const int request_count = std::max(1, config.max_request_batch);
        const int draft_count = resolveMTPMaximumDraftDepth(config);
        return request_count * (draft_count + 1);
    }

    /**
     * @brief Resolve one retained graph's complete activation-row capacity.
     *
     * Captured prefill and MTP verification reuse one resident graph family.
     * The prefill bucket therefore cannot be treated as the whole graph's row
     * capacity: verification may need `maximum draft depth + 1` rows even when
     * the selected prefill segment is smaller. This helper is the single
     * accounting rule shared by admission and preflight. It does not change
     * the selected prefill segment; it only sizes the graph that owns both
     * shapes.
     *
     * @param prefill_rows Positive row capacity selected for captured prefill.
     * @param config Runtime MTP policy and maximum request batch.
     * @return Rows the shared retained graph must materialize.
     */
    inline int resolveRetainedGraphRowCapacity(
        int prefill_rows,
        const MTPRuntimeConfig &config)
    {
        const int base_rows = std::max(1, prefill_rows);
        if (!retainsMTPGraphCapacity(config))
            return base_rows;
        return std::max(
            base_rows,
            resolveMTPRetainedTargetQueryRows(config));
    }

    /**
     * @brief Resolve the runner batch capacity required by MTP request batching.
     *
     * `batch_size` is the general runner capacity knob. `max_request_batch` is
     * the MTP-specific request batching knob. When MTP is enabled, both knobs
     * describe real capacity that must exist before speculative verification
     * can publish per-request KV/GDN/hidden state without racing or
     * over-indexing runner-owned buffers.
     */
    inline int resolveRuntimeBatchSizeForMTP(int configured_batch_size, const MTPRuntimeConfig &config)
    {
        const int base_batch_size = std::max(1, configured_batch_size);
        if (!config.enabled)
            return base_batch_size;
        return std::max(base_batch_size, std::max(1, config.max_request_batch));
    }

    /**
     * @brief Resolve the persistent terminal-hidden archive row capacity.
     *
     * Main prefill archives one terminal row for every admitted request, while
     * grouped verification and accepted-state publication may temporarily
     * archive every flattened target row. The one graph-stable GPU owner must
     * therefore cover both independently configurable dimensions.
     *
     * @param configured_batch_size General runner request capacity.
     * @param config MTP depth and request-batch policy.
     * @return Number of FP32 hidden rows required by the shared archive.
     */
    inline int resolveMTPTerminalHiddenRowCapacity(
        int configured_batch_size,
        const MTPRuntimeConfig &config)
    {
        return std::max(
            resolveRuntimeBatchSizeForMTP(configured_batch_size, config),
            resolveMTPMaxTargetQueryRows(config));
    }

    /**
     * @brief Get bytes per element for ActivationPrecision
     *
     * Returns the storage size per logical element:
     * - FP32: 4.0 bytes
     * - BF16: 2.0 bytes
     * - FP16: 2.0 bytes
     * - Q8_1: 1.125 bytes (36 bytes per 32 elements)
     * - Q16_1: 2.25 bytes (72 bytes per 32 elements)
     * - Hybrid/HybridQ16: 4.0 bytes (worst-case FP32 for buffer sizing)
     *
     * For buffer allocation, multiply element count by this value.
     * Note: Q8_1/Q16_1 return average bytes/element; actual allocation
     * should round up to block boundaries (32 elements).
     */
    inline float activationPrecisionBytesPerElement(ActivationPrecision prec)
    {
        switch (prec)
        {
        case ActivationPrecision::FP32:
            return 4.0f;
        case ActivationPrecision::BF16:
        case ActivationPrecision::FP16:
            return 2.0f;
        case ActivationPrecision::Q8_1:
            return 36.0f / 32.0f; // 1.125 bytes/element
        case ActivationPrecision::Q16_1:
            return 72.0f / 32.0f; // 2.25 bytes/element
        case ActivationPrecision::TQ4:
            return 68.0f / 128.0f; // ~0.53 bytes/element (head_dim=128)
        case ActivationPrecision::TQ8:
            return 136.0f / 128.0f; // ~1.0625 bytes/element (head_dim=128)
        case ActivationPrecision::Hybrid:
        case ActivationPrecision::HybridQ16:
        default:
            // Use FP32 as worst-case for buffer sizing
            return 4.0f;
        }
    }

    /**
     * @brief Calculate buffer bytes for element count with ActivationPrecision
     *
     * Properly handles block quantization alignment for Q8_1 and Q16_1.
     *
     * @param element_count Number of logical elements
     * @param prec Activation precision format
     * @return Bytes needed for storage (rounded up for block formats)
     */
    inline size_t activationPrecisionBufferBytes(size_t element_count, ActivationPrecision prec)
    {
        switch (prec)
        {
        case ActivationPrecision::FP32:
            return element_count * 4;
        case ActivationPrecision::BF16:
        case ActivationPrecision::FP16:
            return element_count * 2;
        case ActivationPrecision::Q8_1:
        {
            // Q8_1: 36 bytes per 32 elements, round up to block boundary
            size_t blocks = (element_count + 31) / 32;
            return blocks * 36;
        }
        case ActivationPrecision::Q16_1:
        {
            // Q16_1: 72 bytes per 32 elements, round up to block boundary
            size_t blocks = (element_count + 31) / 32;
            return blocks * 72;
        }
        case ActivationPrecision::Hybrid:
        case ActivationPrecision::HybridQ16:
        default:
            // Use FP32 as worst-case for buffer sizing
            return element_count * 4;
        }
    }

    /**
     * @brief Parse ActivationPrecision from string
     * @param value Precision name ("fp32", "bf16", "fp16", "q8_1", "q16_1", "hybrid", "hybridq16")
     * @return Corresponding enum value, or FP32 if unrecognized
     */
    inline ActivationPrecision parseActivationPrecision(const std::string &value)
    {
        std::string lower = value;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c)
                       { return static_cast<char>(std::tolower(c)); });

        if (lower == "bf16")
            return ActivationPrecision::BF16;
        if (lower == "fp16")
            return ActivationPrecision::FP16;
        if (lower == "q8_1")
            return ActivationPrecision::Q8_1;
        if (lower == "q16_1")
            return ActivationPrecision::Q16_1;
        if (lower == "hybrid")
            return ActivationPrecision::Hybrid;
        if (lower == "hybridq16")
            return ActivationPrecision::HybridQ16;
        return ActivationPrecision::FP32;
    }

    /**
     * @brief Physical distribution of dense and shared-always-on model work.
     *
     * Routed-expert distribution is deliberately absent from this enum.  It is
     * described independently by RoutedExpertComputePolicy, preventing a dense
     * policy from silently implying apportioned or tensor-sharded experts.
     */
    enum class DenseParallelPolicy
    {
        /// Dense/shared weights are fully present on each participant.
        Replicated,

        /// Dense/shared weights are tensor-parallel sharded, with collectives
        /// emitted where sharded partials must be combined.
        TensorParallel,

        /// Dense/shared weights remain tensor-parallel, except decode uses a
        /// mirrored full embedding table to avoid a tiny per-token allreduce.
        TensorParallelDecodeMirroredEmbedding,

        /// Prefill uses dense tensor parallelism. Decode uses replicated
        /// dense/shared weights to avoid small per-token dense collectives.
        PrefillTensorParallelDecodeReplicated
    };

    /**
     * @brief Explicit composite of the five independent MoE execution axes.
     *
     * This is a value object rather than a combinatorial enum.  Callers can
     * inspect each policy directly, so adding a dense policy cannot accidentally
     * invent another ambiguous composite abbreviation.
     */
    struct MoEExecutionPolicy
    {
        ///< Distribution of dense and shared-always-on model work.
        DenseParallelPolicy dense = DenseParallelPolicy::Replicated;

        ///< Physical distribution of routed-expert weights and GEMMs.
        RoutedExpertComputePolicy routed_compute =
            RoutedExpertComputePolicy::Apportioned;

        ///< Phase-specific scheduling over physically resident routed experts.
        RoutedExpertPhasePolicy routed_phase =
            RoutedExpertPhasePolicy::Uniform;

        ///< Decode/grouped-verifier scheduling among complete residents.
        RoutedExpertAssignmentPolicy routed_decode_assignment =
            RoutedExpertAssignmentPolicy::StaticOwner;

        ///< Ordinary prefill scheduling among complete residents.
        RoutedExpertAssignmentPolicy routed_prefill_assignment =
            RoutedExpertAssignmentPolicy::StaticOwner;

        /** @brief Compare all five independent policy axes. */
        bool operator==(const MoEExecutionPolicy &other) const
        {
            return dense == other.dense &&
                   routed_compute == other.routed_compute &&
                   routed_phase == other.routed_phase &&
                   routed_decode_assignment == other.routed_decode_assignment &&
                   routed_prefill_assignment == other.routed_prefill_assignment;
        }

        /** @brief Return true when any independent policy axis differs. */
        bool operator!=(const MoEExecutionPolicy &other) const
        {
            return !(*this == other);
        }
    };

    enum class ExpertReplicaPolicy
    {
        None,
        HotExpertReplicaCache
    };

    inline std::string normalizeParallelPolicyToken(const std::string &value)
    {
        std::string lower = value;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c)
                       { return static_cast<char>(std::tolower(c)); });
        std::replace(lower.begin(), lower.end(), '_', '-');
        return lower;
    }

    inline const char *denseParallelPolicyToString(DenseParallelPolicy policy)
    {
        switch (policy)
        {
        case DenseParallelPolicy::Replicated:
            return "replicated";
        case DenseParallelPolicy::TensorParallel:
            return "tensor-parallel";
        case DenseParallelPolicy::TensorParallelDecodeMirroredEmbedding:
            return "tensor-parallel-decode-mirrored-embedding";
        case DenseParallelPolicy::PrefillTensorParallelDecodeReplicated:
            return "prefill-tensor-parallel-decode-replicated";
        default:
            return "unknown";
        }
    }

    /**
     * @brief Parse one canonical dense/shared-model distribution policy.
     * @param value CLI or YAML token to parse.
     * @return Typed dense policy, or `std::nullopt` for an obsolete alias or
     *         otherwise unknown value.
     *
     * Only the spellings emitted by `denseParallelPolicyToString()` are
     * accepted. In particular, abbreviations such as `tp` and `full` are not
     * retained as compatibility paths because they conceal which model phase
     * or weight family is being distributed.
     */
    inline std::optional<DenseParallelPolicy> parseDenseParallelPolicy(
        const std::string &value)
    {
        const std::string lower = normalizeParallelPolicyToken(value);
        if (lower == "replicated")
            return DenseParallelPolicy::Replicated;
        if (lower == "tensor-parallel")
            return DenseParallelPolicy::TensorParallel;
        if (lower == "tensor-parallel-decode-mirrored-embedding")
            return DenseParallelPolicy::TensorParallelDecodeMirroredEmbedding;
        if (lower == "prefill-tensor-parallel-decode-replicated")
            return DenseParallelPolicy::PrefillTensorParallelDecodeReplicated;
        return std::nullopt;
    }

    inline DenseParallelPolicy denseParallelPolicyFromFlags(
        bool dense_tp_enabled,
        bool dense_decode_replicated,
        bool dense_decode_mirrored_embedding = false)
    {
        if (!dense_tp_enabled)
            return DenseParallelPolicy::Replicated;
        if (dense_decode_replicated)
            return DenseParallelPolicy::PrefillTensorParallelDecodeReplicated;
        if (dense_decode_mirrored_embedding)
            return DenseParallelPolicy::TensorParallelDecodeMirroredEmbedding;
        return DenseParallelPolicy::TensorParallel;
    }

    inline bool denseParallelPolicyEnablesTP(DenseParallelPolicy policy)
    {
        return policy == DenseParallelPolicy::TensorParallel ||
               policy == DenseParallelPolicy::TensorParallelDecodeMirroredEmbedding ||
               policy == DenseParallelPolicy::PrefillTensorParallelDecodeReplicated;
    }

    inline bool denseParallelPolicyReplicatesDecode(DenseParallelPolicy policy)
    {
        return policy == DenseParallelPolicy::PrefillTensorParallelDecodeReplicated;
    }

    inline bool denseParallelPolicyMirrorsDecodeEmbedding(DenseParallelPolicy policy)
    {
        return policy == DenseParallelPolicy::TensorParallelDecodeMirroredEmbedding ||
               policy == DenseParallelPolicy::PrefillTensorParallelDecodeReplicated;
    }

    /**
     * @brief Build an explicit MoE execution policy without deriving aliases.
     * @param dense_policy Dense/shared-model distribution policy.
     * @param routed_compute Routed-expert weight and GEMM distribution policy.
     * @param routed_decode_assignment Decode/grouped-verifier row scheduling.
     * @param routed_prefill_assignment Ordinary-prefill row scheduling.
     * @param routed_phase Phase-specific execution over resident weights.
     * @return Value object containing every argument unchanged.
     */
    inline MoEExecutionPolicy makeMoEExecutionPolicy(
        DenseParallelPolicy dense_policy,
        RoutedExpertComputePolicy routed_compute,
        RoutedExpertAssignmentPolicy routed_decode_assignment =
            RoutedExpertAssignmentPolicy::StaticOwner,
        RoutedExpertAssignmentPolicy routed_prefill_assignment =
            RoutedExpertAssignmentPolicy::StaticOwner,
        RoutedExpertPhasePolicy routed_phase =
            RoutedExpertPhasePolicy::Uniform)
    {
        return MoEExecutionPolicy{
            .dense = dense_policy,
            .routed_compute = routed_compute,
            .routed_phase = routed_phase,
            .routed_decode_assignment = routed_decode_assignment,
            .routed_prefill_assignment = routed_prefill_assignment,
        };
    }

    /**
     * @brief Render every MoE execution axis for logs and diagnostics.
     * @param policy Explicit policy value object to describe.
     * @return Comma-separated canonical key/value pairs for all five axes.
     */
    inline std::string describeMoEExecutionPolicy(const MoEExecutionPolicy &policy)
    {
        std::ostringstream out;
        out << "dense=" << denseParallelPolicyToString(policy.dense)
            << ",expert_compute="
            << routedExpertComputePolicyToString(policy.routed_compute)
            << ",expert_phase="
            << routedExpertPhasePolicyToString(policy.routed_phase)
            << ",expert_decode_assignment="
            << routedExpertAssignmentPolicyToString(
                   policy.routed_decode_assignment)
            << ",expert_prefill_assignment="
            << routedExpertAssignmentPolicyToString(
                   policy.routed_prefill_assignment);
        return out.str();
    }

    inline const char *expertReplicaPolicyToString(ExpertReplicaPolicy policy)
    {
        switch (policy)
        {
        case ExpertReplicaPolicy::None:
            return "none";
        case ExpertReplicaPolicy::HotExpertReplicaCache:
            return "hot-expert-replica-cache";
        default:
            return "unknown";
        }
    }

    inline std::optional<ExpertReplicaPolicy> parseExpertReplicaPolicy(const std::string &value)
    {
        const std::string lower = normalizeParallelPolicyToken(value);
        if (lower == "none" || lower == "off" || lower == "disabled")
            return ExpertReplicaPolicy::None;
        if (lower == "hot-expert-replica-cache" ||
            lower == "hot-expert-cache" ||
            lower == "hot-replica-cache" ||
            lower == "hotexpertreplicacache")
            return ExpertReplicaPolicy::HotExpertReplicaCache;
        return std::nullopt;
    }

    /**
     * @brief User-facing bounded hot expert cache configuration.
     */
    struct MoEHotExpertCacheConfig
    {
        enum class Kind
        {
            Percent,
            Count,
            Off
        };

        Kind kind = Kind::Off;
        int count = 0;
        float percent = 0.0f;

        bool enabled() const { return kind != Kind::Off; }

        int resolveCap(int num_experts, bool dynamic_rebalance_enabled) const
        {
            if (kind == Kind::Off || num_experts <= 0)
                return 0;
            if (kind == Kind::Count)
                return std::max(0, std::min(count, num_experts));

            const float clamped = std::max(0.0f, std::min(percent, 100.0f));
            int resolved = static_cast<int>(std::floor(static_cast<float>(num_experts) * clamped / 100.0f));
            if (dynamic_rebalance_enabled && clamped > 0.0f && resolved == 0)
                resolved = 1;
            return std::max(0, std::min(resolved, num_experts));
        }

        std::string toString() const
        {
            if (kind == Kind::Off)
                return "off";
            if (kind == Kind::Count)
                return std::to_string(count);
            std::ostringstream oss;
            oss << percent << "%";
            return oss.str();
        }
    };

    inline ExpertReplicaPolicy expertReplicaPolicyFromHotExpertCache(
        const MoEHotExpertCacheConfig &config)
    {
        return config.enabled()
                   ? ExpertReplicaPolicy::HotExpertReplicaCache
                   : ExpertReplicaPolicy::None;
    }

    /**
     * @brief Runtime policy for ordinary routed-expert prefill assignment.
     *
     * This policy is deliberately independent of durable expert-residency
     * maintenance. Paper-style LLEP assigns the current batch; Dynamic
     * maintenance alters future residency. Neither policy may implicitly
     * enable, disable, or configure the other.
     */
    struct RoutedExpertPrefillRuntimeConfig
    {
        /**
         * @brief Stable token window used by current-batch assignment.
         *
         * Zero keeps one ordinary prefill transaction unless prefix cache
         * supplies a block boundary. Positive values split prefill into fixed
         * graph-stable windows of this many real tokens.
         */
        int assignment_window_tokens = 0;

        /**
         * @brief Maximum live token rows in one ExpertOverlay prefill segment.
         *
         * Heterogeneous overlay endpoints retain captured compact-route tensor
         * families.  Bounding a segment prevents a short or moderately sized
         * prompt from selecting the full-context family merely because the KV
         * cache admits a long context.  The continuation authority publishes
         * the resolved value to every rank before graph construction; longer
         * prompts run as ordered captured segments.  This transport/capture
         * boundary is independent of current-batch LLEP assignment windows.
         * The default is derived from the canonical bucket inventory and
         * retained-topology budget so setup leaves capacity for live request
         * and prefix-runtime graph identities.
         */
        int overlay_segment_rows =
            kDefaultExpertOverlayPrefillSegmentRows;

        /**
         * @brief Minimum routed rows required for least-loaded prefill.
         *
         * Ordinary prefill contributes `M * top_k` routed rows. Below this
         * explicit economy boundary graph lowering selects canonical
         * StaticOwner expert parallelism; at or above it a requested
         * LeastLoadedResident policy is always full, graph-captured,
         * transfer-backed current-batch LLEP. Zero forces LLEP for every
         * ordinary prefill shape and is useful for focused integration tests.
         */
        uint64_t least_loaded_min_routed_rows = 8192;

        /**
         * @brief Numerator of the current-batch LLEP capacity multiplier.
         *
         * Together with `llep_alpha_denominator`, this bounds the routed rows
         * assigned to one participant relative to the balanced batch load.
         * Both terms must be positive so the planner has one defined capacity.
         */
        uint32_t llep_alpha_numerator = 1;
        /**
         * @brief Denominator of the current-batch LLEP capacity multiplier.
         *
         * The ratio is represented as integers to keep CUDA and ROCm planning
         * decisions exact and independent of floating-point contraction.
         */
        uint32_t llep_alpha_denominator = 1;
        /**
         * @brief Numerator of the balanced-static-owner skip threshold.
         *
         * This ratio defines when the busiest static-owner participant is
         * already close enough to the mean participant load that transport
         * cannot repay its cost for the current batch. It deliberately does
         * not compare individual expert popularity: LLEP changes participant
         * execution load, not the router's expert-frequency distribution.
         */
        uint32_t llep_lambda_numerator = 13;
        /**
         * @brief Denominator of the balanced-static-owner skip threshold.
         *
         * Both lambda terms must be positive. Integer comparison preserves the
         * same branch decision on CPU, CUDA, and ROCm.
         */
        uint32_t llep_lambda_denominator = 10;
        /**
         * @brief Permit standard static-owner EP when current-batch loads are balanced.
         *
         * Focused movement tests may disable this to require a non-owner span,
         * but production keeps the economical no-movement decision available.
         */
        bool llep_enable_balanced_skip = true;
    };

    /**
     * @brief Durable routed-expert residency maintenance mode.
     *
     * Current-batch least-loaded prefill (LLEP) is deliberately absent: it is
     * selected by `RoutedExpertAssignmentPolicy` on the routed domain and does
     * not imply persistent ownership mutation.
     */
    enum class MoERebalanceRuntimeMode
    {
        Off,
        Observe,
        Dynamic
    };

    inline const char *moeRebalanceRuntimeModeToString(MoERebalanceRuntimeMode mode)
    {
        switch (mode)
        {
        case MoERebalanceRuntimeMode::Off:
            return "off";
        case MoERebalanceRuntimeMode::Observe:
            return "observe";
        case MoERebalanceRuntimeMode::Dynamic:
            return "dynamic";
        default:
            return "unknown";
        }
    }

    inline std::optional<MoERebalanceRuntimeMode> parseMoERebalanceRuntimeMode(const std::string &value)
    {
        std::string lower = value;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c)
                       { return static_cast<char>(std::tolower(c)); });
        std::replace(lower.begin(), lower.end(), '_', '-');

        if (lower == "off" || lower == "disabled" || lower == "false")
            return MoERebalanceRuntimeMode::Off;
        if (lower == "observe" || lower == "observer")
            return MoERebalanceRuntimeMode::Observe;
        if (lower == "dynamic" || lower == "on" || lower == "true")
            return MoERebalanceRuntimeMode::Dynamic;
        return std::nullopt;
    }

    /**
     * @brief Durable ownership observation and migration configuration.
     *
     * These settings control cross-window expert residency maintenance. They
     * never choose decode/grouped row assignment or current-batch prefill LLEP;
     * those are independent typed domain policies.
     */
    struct MoERebalanceRuntimeConfig
    {
        MoERebalanceRuntimeMode mode = MoERebalanceRuntimeMode::Dynamic;
        int window_size = 256;
        int max_window_size = 4096;
        float window_growth_factor = 1.5f;
        /**
         * @brief Expected routed-token lifetime available to repay one move.
         *
         * This is deliberately independent of histogram cadence. A deployment
         * with stable traffic may amortize a measured transfer over many short
         * observation windows, while a rapidly changing workload can choose a
         * smaller lifetime without changing when maintenance is polled.
         */
        uint64_t migration_payoff_horizon_tokens =
            moe_rebalance_policy::kDefaultMigrationPayoffHorizonTokens;
        /**
         * @brief Preallocated independently tracked migration-cycle slots.
         *
         * Setup materializes exactly this many staging, event, and command
         * identities and prices their shadow memory through capacity
         * admission. GPU submission uses the separately bounded stream pool
         * below, so a layer-wide wave does not require one costly driver queue
         * per cycle. This is a model-lifetime capacity identity: changing only
         * the active scheduling cap below does not invalidate prepared weights
         * or force automatic tier capacity to be solved again.
         */
        uint32_t migration_transfer_slots =
            moe_rebalance_policy::kDefaultMigrationTransferSlots;
        /**
         * @brief Optional physical background stream count per GPU.
         *
         * Every admitted transfer slot remains independently event-tracked and
         * is enqueued without a host/device wait. Compatible slots share these
         * exact non-null streams round-robin, allowing the runtime to saturate
         * finite copy/compute engines without paying driver setup cost linear
         * in model layer count. The default is the smaller of the transfer-slot
         * count and @ref moe_rebalance_policy::kDefaultMigrationExecutionStreams.
         * An explicit value must be positive and no larger than the slot count.
         */
        std::optional<uint32_t> migration_execution_streams;
        /**
         * @brief Optional active closed-cycle limit for one publication wave.
         *
         * An unset value uses every retained @ref migration_transfer_slots
         * lane, preserving the ordinary one-knob production configuration.
         * Setting a smaller positive value lets a request or test retain a
         * wider preallocated fabric while deliberately admitting fewer
         * economical cycles per wave. It may never exceed physical capacity.
         */
        std::optional<uint32_t> migration_cycles_per_wave;

        /** @return Exact active cycle cap after applying the physical default. */
        [[nodiscard]] uint32_t resolvedMigrationCyclesPerWave() const noexcept
        {
            return migration_cycles_per_wave.value_or(
                migration_transfer_slots);
        }

        /** @return Exact setup-time GPU stream-pool width for migration. */
        [[nodiscard]] uint32_t
        resolvedMigrationExecutionStreams() const noexcept
        {
            return migration_execution_streams.value_or(
                std::min(
                    migration_transfer_slots,
                    moe_rebalance_policy::
                        kDefaultMigrationExecutionStreams));
        }
        uint32_t dynamic_imbalance_threshold_per_mille =
            moe_rebalance_policy::kDefaultDynamicImbalanceThresholdPerMille;
        uint32_t dynamic_min_improvement_per_mille =
            moe_rebalance_policy::kDefaultDynamicMinImprovementPerMille;
        uint32_t dynamic_max_swaps_per_layer =
            moe_rebalance_policy::kDefaultDynamicMaxSwapsPerLayer;
        uint32_t dynamic_max_plan_entries_per_wave =
            moe_rebalance_policy::kDefaultDynamicMaxPlanEntriesPerWave;
        uint64_t dynamic_min_window_activations =
            moe_rebalance_policy::kDefaultDynamicMinWindowActivations;
        uint32_t device_min_load_spread_improvement = 0;
        uint32_t device_min_load_spread_improvement_divisor =
            moe_rebalance_policy::kDefaultDeviceMinLoadSpreadImprovementDivisor;
        uint32_t device_min_wave_spread_improvement_per_payload_slot = 256;
        uint32_t device_min_foreign_rows_per_critical_path_payload_slot = 0;
        uint32_t device_min_router_spread_improvement_per_payload_slot = 128;
        uint32_t device_max_post_wave_load_spread_per_mille = 100;
        /**
         * @brief Tokens added to a full routing window before maintenance is due.
         *
         * `-1` delegates to the process-wide diagnostic default.  Any
         * non-negative CLI/YAML value is graph policy and therefore takes
         * precedence over environment diagnostics.
         */
        int device_maintenance_slack_tokens = -1;
        /**
         * @brief Lower bound for recurring device-owned maintenance cadence.
         *
         * Zero disables the additional floor, leaving `window_size + slack`
         * as the recurring period. `-1` delegates to the diagnostic default.
         */
        int device_min_maintenance_period_tokens = -1;
        /**
         * @brief Token period for the first device-owned maintenance decision.
         *
         * Zero selects the recurring period. `-1` delegates to the diagnostic
         * default. A benchmark that claims to exercise Dynamic residency
         * maintenance must set this explicitly so a short decode cannot
         * silently miss maintenance.
         */
        int device_initial_maintenance_period_tokens = -1;
        bool release_raw_expert_weights = false;

        /** @brief Exact policy identity, including explicit optional scheduling values. */
        bool operator==(const MoERebalanceRuntimeConfig &) const = default;
    };

    /**
     * @brief Immutable prefill schedule shared by an ExpertOverlay world.
     *
     * A heterogeneous routed-expert request crosses every participant in one
     * ordered sparse-collective protocol.  Captured prefill chunks therefore
     * need one globally agreed physical-bucket ladder and one maximum logical
     * row count.  The continuation root publishes the bucket ladder during
     * initialization and, when distributed, all ranks contribute their
     * planner-admitted local capacity; @ref graph_row_capacity is their
     * minimum.  This makes it
     * impossible for the root to launch a segment a remote expert endpoint
     * cannot hold in its immutable compact-route arena.
     *
     * An empty contract denotes non-overlay execution. It is immutable after
     * runner construction and is request control-plane state, never a hot-path
     * allocation policy.
     */
    struct OverlayPrefillScheduleContract
    {
        /** @brief Common live-row segment capacity across all participants. */
        int graph_row_capacity = 0;
        /** @brief Root-authoritative fixed capture buckets, sorted and unique. */
        std::vector<int> bucket_rows;

        /** @brief Return true only for a complete executable overlay contract. */
        bool enabled() const noexcept
        {
            return graph_row_capacity > 0 && !bucket_rows.empty();
        }
    };

    /**
     * @brief Canonical runtime configuration carried through the config chain
     *
     * RuntimeConfig holds pre-parsed runtime parameters that flow from
     * CLI/YAML (OrchestrationConfig) through the execution plan into
     * per-device runner configs. Fields are parsed once during plan
     * building and carried as typed values thereafter.
     *
     * The config chain: OrchestrationConfig (raw strings)
     *   → ExecutionPlanBuilder parses once → RankExecutionPlan.runtime
     *     → MDO::Config / InferenceRunnerConfig read from it
     *       → GraphConfig consumes the values
     */
    struct RuntimeConfig
    {
        /** Original selected-worker source owner; immutable mandatory BOM precedes all optional quotas. */
        std::shared_ptr<NativeContextPreparation> native_context_preparation;
        std::vector<RankOrderedNativeResources> rank_ordered_resources; ///< Original LocalTP's cold native connector quote.

        /// Optional startup intent resolved before participant BOMs; never a live DebugEnv
        /// reference.
        qwen4exp::QwenSparseAttentionSetupRequest attention_setup_request;
        /// Immutable projection copied directly from admitted attention device inputs.
        std::shared_ptr<const std::vector<qwen4exp::QwenSparseAttentionParticipantProgram>>
            attention_participants;
        /// Maximum sequence length (buffer allocation sizing)
        int max_seq_len = 4096;

        /**
         * @brief Maximum rows owned by one resident forward graph family.
         *
         * Zero means memory planning has not selected the value yet. The
         * selected positive value sizes activation buffers, serially shared
         * kernel workspace, and captured prefill buckets. It never reduces KV
         * context capacity; longer prompts execute as ordered graph chunks.
         */
        int resident_graph_rows = 0;

        /** Authored ordinary output-row demand, frozen before model admission. */
        OrdinaryTerminalProjectionCapacity ordinary_terminal_projection;

        /**
         * @brief ExpertOverlay prefill authority, when one is required.
         *
         * Local graph sizing remains in @ref resident_graph_rows.  This
         * contract constrains request segmentation to a shape every sparse
         * endpoint can execute, whether participants are process-local or
         * distributed.
         */
        OverlayPrefillScheduleContract overlay_prefill_schedule;
        /// Exact frozen CPU endpoint/worker root declarations retained with admission.
        std::vector<std::shared_ptr<const CPUSerialExpertStorageAdmission>> cpu_serial_expert_storage;

        /// Maximum active request batch size for runner-owned state.
        int batch_size = 1;

        /// Activation buffer precision
        ActivationPrecision activation_precision = ActivationPrecision::FP32;

        /// Fused attention backend selection
        FusedAttentionBackend fused_attention_backend = FusedAttentionBackend::JIT;

        /// Fixed scales for Q16_1 KV cache quantization (K and V separate)
        float kv_cache_scale_k = 256.0f;
        float kv_cache_scale_v = 32.0f;

        /// Explicit KV cache precision (AUTO defaults to FP16)
        KVCachePrecision kv_cache_precision = KVCachePrecision::AUTO;

        /// Optional native GPU TP sum precision; empty selects global FP16.
        std::string tp_allreduce_precision_override;

        /// Routed MoE expert execution mode.
        RoutedExpertComputePolicy routed_expert_compute_policy = RoutedExpertComputePolicy::Apportioned;

        /// Static whole-expert ownership ordering for apportioned execution.
        RoutedExpertOwnerOrder routed_expert_owner_order =
            RoutedExpertOwnerOrder::Ordinal;

        /// Bounded remote-expert cache for dynamic routed-row assignment.
        MoEHotExpertCacheConfig moe_hot_expert_cache;

        /// Ordinary prefill assignment economy and graph-window policy.
        RoutedExpertPrefillRuntimeConfig moe_routed_prefill;

        /// MoE rebalance runtime configuration.
        MoERebalanceRuntimeConfig moe_rebalance;

        /// Cross-request prefix-state cache configuration.
        PrefixCacheRuntimeConfig prefix_cache;

        /// Typed pooled paged-KV tier intents (design §4.3); resolved through PMA.
        PagedKVTierConfig paged_kv_tiers;
        /** @brief Review-sealed serving geometry pair (page/chunk). */
        ServingGeometryConfig serving_geometry;

        /// Explicit native PLE table storage; file capacity is not prepared-weight memory.
        ImmutableRowTablePolicy ngram_table_policy;
        /** Internal explicit phase policy, projected unchanged into planning and native graph construction. */
        ImmutableLookupSchedule ngram_lookup_schedule=ImmutableLookupSchedule::ConsumerScheduled;
        /** Canonical setup-selected concrete tier and exact physical consumers.
         * Absence is permitted before final PMA selection or for models without PLE.
         * Runtime graph/materialization must never infer concrete storage from Auto. */
        std::shared_ptr<const ResolvedImmutableRowTablePlacement> ngram_table_placement;
        /** Rank-local immutable pre-quota declarations only; never a live owner or wire pointer. */
        std::shared_ptr<const RetainedHostServiceDeclarations> retained_host_services;

        /// Multi-token prediction speculative decode configuration.
        MTPRuntimeConfig mtp;

        RuntimeConfig() = default;

        explicit RuntimeConfig(int max_seq_len_) : max_seq_len(max_seq_len_) {}

        /**
         * @brief Parse the runtime policy and freeze its setup-only attention schedule.
         * @param max_seq_len Admitted per-request logical context capacity.
         * @param batch_size Requested batch before the existing MTP normalization.
         * @param activation_precision_str Authored activation precision spelling.
         * @param kv_cache_precision_str Authored native KV precision spelling.
         * @param fused_backend Explicit ordinary fused-attention backend.
         * @param routed_expert_compute_policy Typed routed-expert ownership policy.
         * @param moe_hot_expert_cache Existing hot-expert cache configuration.
         * @param moe_routed_prefill Existing routed-prefill execution configuration.
         * @param moe_rebalance Existing expert rebalance configuration.
         * @param prefix_cache Existing retained-prefix policy and capacity.
         * @param mtp Existing captured speculative-generation policy.
         * @param tp_allreduce_precision_override Existing explicit collective precision.
         * @param ngram_table_policy Typed immutable-table admission policy.
         * @return Value-owned runtime policy passed unchanged to planning/graph adapters.
         * @throws std::exception For invalid authored precision, batch or table policy.
         * @details Setup is read here once; later reloads cannot mutate the copied
         * intent in a retained runtime. The actual participant resolves one concrete
         * arithmetic/schedule pair before its BOM; factories only consume that admission.
         */
        static RuntimeConfig fromOrchestrationConfig(
            int max_seq_len,
            int batch_size,
            const std::string &activation_precision_str,
            const std::string &kv_cache_precision_str,
            FusedAttentionBackend fused_backend = FusedAttentionBackend::JIT,
            RoutedExpertComputePolicy routed_expert_compute_policy = RoutedExpertComputePolicy::Apportioned,
            MoEHotExpertCacheConfig moe_hot_expert_cache = {},
            RoutedExpertPrefillRuntimeConfig moe_routed_prefill = {},
            MoERebalanceRuntimeConfig moe_rebalance = {},
            PrefixCacheRuntimeConfig prefix_cache = {},
            PagedKVTierConfig paged_kv_tiers = {},
            MTPRuntimeConfig mtp = {},
            std::string tp_allreduce_precision_override = {},
            ImmutableRowTablePolicy ngram_table_policy = {},
            ServingGeometryConfig serving_geometry = {})
        {
            RuntimeConfig rc;
            // Freeze once, before planning. Later DebugEnv::reload cannot change
            // the admitted value copied through participant and graph adapters.
            rc.attention_setup_request = {debugEnv().attention.qfn_sparse_attention,
                                          debugEnv().attention.qfn_sparse_attention_phase_schedule};
            rc.ngram_lookup_schedule=debugEnv().execution.qfn_ngram_lookup_schedule.value_or(
                ImmutableLookupSchedule::ConsumerScheduled);
            rc.max_seq_len = max_seq_len;
            std::string geometry_error;
            if (!serving_geometry.aligned(&geometry_error))
                throw std::invalid_argument(geometry_error);
            rc.serving_geometry = serving_geometry;
            rc.batch_size = resolveRuntimeBatchSizeForMTP(batch_size, mtp);
            rc.activation_precision = parseActivationPrecision(activation_precision_str);
            rc.kv_cache_precision = parseKVCachePrecision(kv_cache_precision_str);
            rc.tp_allreduce_precision_override = std::move(tp_allreduce_precision_override);
            rc.fused_attention_backend = fused_backend;
            rc.routed_expert_compute_policy = routed_expert_compute_policy;
            rc.moe_hot_expert_cache = moe_hot_expert_cache;
            rc.moe_routed_prefill = moe_routed_prefill;
            rc.moe_rebalance = moe_rebalance;
            rc.prefix_cache = prefix_cache;
            std::string tier_error;
            if (!paged_kv_tiers.valid(&tier_error))
                throw std::invalid_argument(tier_error);
            rc.paged_kv_tiers = paged_kv_tiers;
            ngram_table_policy.validate();
            rc.ngram_table_policy = ngram_table_policy;
            rc.mtp = mtp;
            return rc;
        }
    };

    /**
     * @brief Auto-select optimal activation precision for a device
     *
     * Selection priority (highest to lowest performance):
     * 1. BF16: If AMX-BF16 or AVX512-BF16 available (Intel Sapphire Rapids+)
     * 2. FP16: If AVX512-FP16 available (Intel Sapphire Rapids+, no BF16)
     * 3. FP32: Fallback (universal compatibility)
     *
     * Hardware requirements:
     * - BF16: Intel Ice Lake+ (AMX-BF16), Cooper Lake+ (AVX512-BF16)
     * - FP16: Intel Sapphire Rapids+ (AVX512-FP16), ARM NEON (future)
     * - FP32: All architectures
     *
     * Note: INT8 is not auto-selected (requires explicit opt-in)
     *
     * @param device Device to query for capabilities
     * @return Recommended activation precision mode
     */
    inline ActivationPrecision selectOptimalActivationPrecision(const ComputeDevice &device)
    {
        switch (device.type)
        {
        case ComputeBackendType::CPU:
        {
            // Priority 1: AMX-BF16 (Intel Sapphire Rapids+, 4th gen Xeon)
            if (cpu_supports_amx_bf16())
            {
                LOG_INFO("AUTO activation precision: Detected AMX-BF16 → selecting BF16");
                LOG_INFO("  Expected: 50% memory bandwidth, 1.5-2× throughput vs FP32");
                return ActivationPrecision::BF16;
            }

            // Priority 2: AVX512-BF16 (Intel Cooper Lake+, 3rd gen Xeon)
            if (cpu_supports_avx512_bf16())
            {
                LOG_INFO("AUTO activation precision: Detected AVX512-BF16 → selecting BF16");
                LOG_INFO("  Expected: 50% memory bandwidth, 1.3-1.8× throughput vs FP32");
                return ActivationPrecision::BF16;
            }

            // Priority 3: AVX512-FP16 (Intel Sapphire Rapids+, but no BF16?)
            if (cpu_supports_avx512_fp16())
            {
                LOG_INFO("AUTO activation precision: Detected AVX512-FP16 → selecting FP16");
                LOG_INFO("  Expected: 50% memory bandwidth, 1.2-1.6× throughput vs FP32");
                return ActivationPrecision::FP16;
            }

            // Fallback: FP32 (universal)
            LOG_INFO("AUTO activation precision: No FP16/BF16 acceleration detected → selecting FP32");
            LOG_INFO("  CPU: " << cpu_vendor());
            LOG_INFO("  AVX512: " << (cpu_supports_avx512() ? "yes" : "no"));
            LOG_INFO("  AVX2: " << (cpu_supports_avx2() ? "yes" : "no"));
            return ActivationPrecision::FP32;
        }

        case ComputeBackendType::GPU_CUDA:
        {
            // CUDA devices: Check hardware capabilities
            if (device.supports_bf16)
            {
                LOG_INFO("AUTO activation precision: CUDA device supports BF16 → selecting BF16");
                LOG_INFO("  Device: " << device.name);
                LOG_INFO("  Expected: 50% memory bandwidth, tensor core acceleration");
                return ActivationPrecision::BF16;
            }
            else if (device.supports_fp16)
            {
                LOG_INFO("AUTO activation precision: CUDA device supports FP16 → selecting FP16");
                LOG_INFO("  Device: " << device.name);
                LOG_INFO("  Expected: 50% memory bandwidth, tensor core acceleration");
                return ActivationPrecision::FP16;
            }
            else
            {
                LOG_INFO("AUTO activation precision: CUDA device, no FP16/BF16 → selecting FP32");
                LOG_INFO("  Device: " << device.name);
                return ActivationPrecision::FP32;
            }
        }

        case ComputeBackendType::GPU_ROCM:
        {
            // ROCm devices: Prefer FP16 (better support than BF16 on AMD)
            if (device.supports_fp16)
            {
                LOG_INFO("AUTO activation precision: ROCm device supports FP16 → selecting FP16");
                LOG_INFO("  Device: " << device.name);
                LOG_INFO("  Activation storage: FP16; kernel arithmetic is selected per operation");
                return ActivationPrecision::FP16;
            }
            else if (device.supports_bf16)
            {
                LOG_INFO("AUTO activation precision: ROCm device supports BF16 → selecting BF16");
                LOG_INFO("  Device: " << device.name);
                return ActivationPrecision::BF16;
            }
            else
            {
                LOG_INFO("AUTO activation precision: ROCm device, no FP16/BF16 → selecting FP32");
                LOG_INFO("  Device: " << device.name);
                return ActivationPrecision::FP32;
            }
        }

        case ComputeBackendType::GPU_VULKAN:
        {
            // Vulkan: Conservative FP32 for now (extension-dependent)
            LOG_INFO("AUTO activation precision: Vulkan device → selecting FP32 (conservative)");
            LOG_INFO("  Device: " << device.name);
            LOG_INFO("  Note: FP16/BF16 support depends on extensions (not yet detected)");
            return ActivationPrecision::FP32;
        }

        default:
            LOG_WARN("AUTO activation precision: Unknown device type → defaulting to FP32");
            return ActivationPrecision::FP32;
        }
    }

} // namespace llaminar2
