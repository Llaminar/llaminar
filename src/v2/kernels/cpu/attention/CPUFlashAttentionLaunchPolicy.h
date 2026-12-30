/**
 * @file CPUFlashAttentionLaunchPolicy.h
 * @brief Typed architecture-native physical launch policy for CPU FlashAttention2.
 *
 * CPU attention has two independent physical choices:
 *
 * 1. A query-sequence plan assigns one complete `(request, query, head)` row to
 *    one worker. This is the normal prefill plan once the output grid contains
 *    enough independent rows to occupy the physical cores.
 * 2. A key/value-context plan divides an underfilled output row into canonical
 *    contiguous K/V summaries and combines those summaries in ascending span
 *    order. This exposes useful work for M=1 and small-M long-context calls
 *    without changing the logical attention result or relying on nested replay.
 *
 * Tile selection models the bytes live in one *phase* of the fused kernel. The
 * QK phase streams one K row while retaining scores; the P@V phase streams one
 * V row while retaining those scores and the output accumulator. K and V are
 * not simultaneously resident, so the former `K + V + scores` L1-percentage
 * estimate systematically selected tiles that were too narrow. The x86 policy
 * uses measured Cascade Lake bands normalized by actual private-L2 capacity.
 * AArch64 instead uses a complete canonical arithmetic span as its first-class
 * physical policy: it neither imports x86 measurements nor invents private
 * cache capacity on shared/asymmetric ARM cache topologies. Exact compiled
 * tournament overrides preserve the same arithmetic on both architectures.
 *
 * Physical K/V tiling is independent of arithmetic partitioning. Every
 * invocation forms the same canonical 256-row online-softmax summaries and
 * merges them in ascending K/V order; the selected tile only bounds the K or V
 * rows streamed through private cache during each phase. Consequently cache
 * tuning cannot change output bytes. The current installed policy deliberately
 * remains geometry-only until a regime-specific policy is supported by measured
 * evidence, but byte equivalence no longer depends on that restriction.
 *
 * This file contains policy only. It performs no allocation, launches no
 * OpenMP region, and does not inspect model names. Tests and performance
 * tournaments can therefore authenticate every decision without executing a
 * production kernel.
 */

#pragma once

#include "../../attention/AttentionExecutionPolicy.h"
#include "../../../utils/CPUFeatures.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace llaminar2::cpu::fa2_policy
{
    /** Smallest compiled K/V tile used by the FP32 and quantized row kernels. */
    inline constexpr int kMinimumKVTile = 4;

    /**
     * @brief K/V rows in one deterministic context summary.
     *
     * The span is deliberately independent of worker count. A query-sequence
     * worker and a context-parallel worker therefore create the same summary
     * boundaries, and the ordered reducer can preserve one arithmetic contract
     * as physical core counts change.
     */
    inline constexpr int kCanonicalContextPartitionRows = attention::kCPUCanonicalAttentionSpanRows;

    /**
     * Largest K/V tile compatible with one canonical arithmetic summary.
     *
     * A wider tile would cross a 256-row summary boundary. That would make the
     * tile itself an alternative reduction tree instead of a cache-only launch
     * choice, so such a candidate is structurally excluded rather than merely
     * left out of automatic dispatch.
     */
    inline constexpr int kMaximumKVTile = kCanonicalContextPartitionRows;

    /**
     * Largest tile currently admitted by automatic production dispatch.
     *
     * This separate name makes the installed x86 candidate envelope explicit;
     * ARM's canonical-span policy is selected independently from these bands.
     */
    inline constexpr int kInstalledMaximumKVTile = 256;

    /** Minimum K/V span that can profitably pay for a second context summary. */
    inline constexpr int kMinimumContextParallelKVRows =
        2 * kCanonicalContextPartitionRows;

    /** Candidate tiles emitted by the compiled attention inner loops. */
    inline constexpr std::array<int, 7> kCompiledKVTiles{
        4, 8, 16, 32, 64, 128, 256};

    static_assert(
        std::all_of(
            kCompiledKVTiles.begin(),
            kCompiledKVTiles.end(),
            [](int tile) constexpr
            { return tile >= 4 && tile % 4 == 0; }),
        "CPU FA2 physical tiles must preserve canonical four-row vector groups");

    /**
     * Native K/V codec pair executed by one CPU attention invocation.
     *
     * A pair is more precise than byte width: FP16, BF16, and Q16 can occupy
     * similar storage while executing different conversion or VNNI loops, and
     * TurboQuant permits independent TQ4/TQ8 choices for K and V. `Invalid` is
     * an API poison value so callers cannot accidentally authenticate an
     * unclassified production path.
     */
    enum class CPUFA2KVStoragePair : std::uint8_t
    {
        Invalid,
        FP32,
        FP16,
        BF16,
        Q16_1,
        Q8_1,
        AQ8_Q8_1,
        AQ8_TQ4,
        AQ8_TQ8,
        TQ4_TQ4,
        TQ4_TQ8,
        TQ8_TQ4,
        TQ8_TQ8,
    };

    /** Vector implementation selected by the CPU runtime dispatcher. */
    enum class CPUFA2VectorISA : std::uint8_t
    {
        Invalid,
        Scalar,
        AVX2,
        AVX512,
        NEON,
        NEONDotProd,
    };

    /** Highest vector ISA enabled while compiling the attention translation unit. */
    enum class CPUFA2CodegenISA : std::uint8_t
    {
        Invalid,
        Scalar,
        AVX2,
        AVX512,
        NEON,
        NEONDotProd,
    };

    /** @brief Map the canonical runtime ISA without guessing another architecture.
     * @param isa Immutable runtime ISA selected by the public CPU dispatcher.
     * @return Corresponding attention identity, or Invalid for an unknown value.
     */
    [[nodiscard]] inline constexpr CPUFA2VectorISA cpuFA2VectorISAFor(ISALevel isa) noexcept
    {
        switch (isa)
        {
        case ISALevel::Scalar: return CPUFA2VectorISA::Scalar;
        case ISALevel::AVX2: return CPUFA2VectorISA::AVX2;
        case ISALevel::AVX512: return CPUFA2VectorISA::AVX512;
        case ISALevel::NEON: return CPUFA2VectorISA::NEON;
        case ISALevel::NEONDotProd: return CPUFA2VectorISA::NEONDotProd;
        }
        return CPUFA2VectorISA::Invalid;
    }

    /** @brief Identify the native ARM span policy before reading any cache observations.
     * @param isa Authenticated compiler envelope, not a host-name or performance hint.
     * @return Whether physical tiling is independent of private-cache measurements.
     */
    [[nodiscard]] inline constexpr bool cpuFA2UsesCanonicalSpanPolicy(CPUFA2CodegenISA isa) noexcept
    { return isa == CPUFA2CodegenISA::NEON || isa == CPUFA2CodegenISA::NEONDotProd; }

    /** @return True only for a concrete production K/V codec pair. */
    [[nodiscard]] inline constexpr bool isCPUFA2KVStoragePair(
        CPUFA2KVStoragePair pair) noexcept
    {
        return pair >= CPUFA2KVStoragePair::FP32 &&
               pair <= CPUFA2KVStoragePair::TQ8_TQ8;
    }

    /** @return True only for a concrete runtime vector implementation. */
    [[nodiscard]] inline constexpr bool isCPUFA2VectorISA(
        CPUFA2VectorISA isa) noexcept
    {
        return isa >= CPUFA2VectorISA::Scalar &&
               isa <= CPUFA2VectorISA::NEONDotProd;
    }

    /** @return True only for a concrete CPU attention code-generation profile. */
    [[nodiscard]] inline constexpr bool isCPUFA2CodegenISA(
        CPUFA2CodegenISA isa) noexcept
    {
        return isa >= CPUFA2CodegenISA::Scalar &&
               isa <= CPUFA2CodegenISA::NEONDotProd;
    }

    /** @return True when one compiled profile can execute the selected runtime path. */
    [[nodiscard]] inline constexpr bool cpuFA2CodegenSupportsRuntimeISA(
        CPUFA2CodegenISA codegen_isa,
        CPUFA2VectorISA runtime_isa) noexcept
    {
        if (!isCPUFA2CodegenISA(codegen_isa) ||
            !isCPUFA2VectorISA(runtime_isa))
        {
            return false;
        }
        switch (codegen_isa)
        {
        case CPUFA2CodegenISA::Scalar:
            return runtime_isa == CPUFA2VectorISA::Scalar;
        case CPUFA2CodegenISA::AVX2:
            return runtime_isa == CPUFA2VectorISA::Scalar ||
                   runtime_isa == CPUFA2VectorISA::AVX2;
        case CPUFA2CodegenISA::AVX512:
            return runtime_isa == CPUFA2VectorISA::Scalar ||
                   runtime_isa == CPUFA2VectorISA::AVX2 ||
                   runtime_isa == CPUFA2VectorISA::AVX512;
        case CPUFA2CodegenISA::NEON:
            return runtime_isa == CPUFA2VectorISA::NEON;
        case CPUFA2CodegenISA::NEONDotProd:
            return runtime_isa == CPUFA2VectorISA::NEON ||
                   runtime_isa == CPUFA2VectorISA::NEONDotProd;
        case CPUFA2CodegenISA::Invalid:
            return false;
        }
        return false;
    }

    /**
     * @brief Return the highest ISA enabled for this translation unit.
     *
     * Runtime ISA selection and compiler code generation are independent axes.
     * In particular, an AVX-512 build may deliberately select its AVX2
     * algorithm while surrounding inlined code still reflects AVX-512 code
     * generation. That regime has separately measured cache-tile winners and
     * must not masquerade as an AVX2-only build.
     */
    [[nodiscard]] inline constexpr CPUFA2CodegenISA
    compiledCPUFA2CodegenISA() noexcept
    {
        switch (compiledCPUISALevel())
        {
        case ISALevel::Scalar: return CPUFA2CodegenISA::Scalar;
        case ISALevel::AVX2: return CPUFA2CodegenISA::AVX2;
        case ISALevel::AVX512: return CPUFA2CodegenISA::AVX512;
        case ISALevel::NEON: return CPUFA2CodegenISA::NEON;
        case ISALevel::NEONDotProd: return CPUFA2CodegenISA::NEONDotProd;
        }
        return CPUFA2CodegenISA::Invalid;
    }

    /** @return Stable diagnostic name for one native K/V codec pair. */
    [[nodiscard]] inline constexpr const char *cpuFA2KVStoragePairName(
        CPUFA2KVStoragePair pair) noexcept
    {
        switch (pair)
        {
        case CPUFA2KVStoragePair::FP32:
            return "fp32";
        case CPUFA2KVStoragePair::FP16:
            return "fp16";
        case CPUFA2KVStoragePair::BF16:
            return "bf16";
        case CPUFA2KVStoragePair::Q16_1:
            return "q16_1";
        case CPUFA2KVStoragePair::Q8_1:
            return "q8_1";
        case CPUFA2KVStoragePair::AQ8_Q8_1: return "aq8_q8_1";
        case CPUFA2KVStoragePair::AQ8_TQ4: return "aq8_tq4";
        case CPUFA2KVStoragePair::AQ8_TQ8: return "aq8_tq8";
        case CPUFA2KVStoragePair::TQ4_TQ4:
            return "tq4_tq4";
        case CPUFA2KVStoragePair::TQ4_TQ8:
            return "tq4_tq8";
        case CPUFA2KVStoragePair::TQ8_TQ4:
            return "tq8_tq4";
        case CPUFA2KVStoragePair::TQ8_TQ8:
            return "tq8_tq8";
        case CPUFA2KVStoragePair::Invalid:
            break;
        }
        return "invalid";
    }

    /** @return Stable diagnostic name for one CPU vector implementation. */
    [[nodiscard]] inline constexpr const char *cpuFA2VectorISAName(
        CPUFA2VectorISA isa) noexcept
    {
        switch (isa)
        {
        case CPUFA2VectorISA::Scalar:
            return "scalar";
        case CPUFA2VectorISA::AVX2:
            return "avx2";
        case CPUFA2VectorISA::AVX512:
            return "avx512";
        case CPUFA2VectorISA::NEON:
            return "neon";
        case CPUFA2VectorISA::NEONDotProd:
            return "neon-dotprod";
        case CPUFA2VectorISA::Invalid:
            break;
        }
        return "invalid";
    }

    /** @return Stable diagnostic name for one compiler code-generation profile. */
    [[nodiscard]] inline constexpr const char *cpuFA2CodegenISAName(
        CPUFA2CodegenISA isa) noexcept
    {
        switch (isa)
        {
        case CPUFA2CodegenISA::Scalar:
            return "scalar";
        case CPUFA2CodegenISA::AVX2:
            return "avx2";
        case CPUFA2CodegenISA::AVX512:
            return "avx512";
        case CPUFA2CodegenISA::NEON:
            return "neon";
        case CPUFA2CodegenISA::NEONDotProd:
            return "neon-dotprod";
        case CPUFA2CodegenISA::Invalid:
            break;
        }
        return "invalid";
    }

    /** Physical CPU attention implementation selected for one invocation. */
    enum class CPUFA2PhysicalMode : std::uint8_t
    {
        QuerySequence,
        KeyValueContext,
    };

    /**
     * @brief Explicit cache observations for the x86 cache-derived policy.
     *
     * L1 and L2 describe one physical core, not a sum reported by `lscpu`.
     * Zero denotes unknown, including the cache line. ARM's canonical-span
     * policy needs no private-cache observation; callers must not manufacture
     * one from a shared/asymmetric cache merely to satisfy this structure.
     */
    struct CPUFA2CacheGeometry
    {
        std::size_t private_l1d_bytes = 0;
        std::size_t private_l2_bytes = 0;
        std::size_t shared_l3_bytes = 0;
        std::size_t cache_line_bytes = 0;

        /** @return True when every cache field needed by dispatch is usable. */
        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return private_l1d_bytes > 0 &&
                   private_l2_bytes >= private_l1d_bytes &&
                   cache_line_bytes > 0;
        }
    };

    /**
     * @brief Observe only cache data consumed by the compiled physical policy.
     * @return Genuine checked x86 cache/topology observations, or unknown zeros for
     * ARM's cache-independent canonical span. Shared/asymmetric ARM cache
     * capacities are never relabelled as private worker capacity.
     */
    [[nodiscard]] inline CPUFA2CacheGeometry observedCPUFA2PolicyCache()
    {
        if (cpuFA2UsesCanonicalSpanPolicy(compiledCPUFA2CodegenISA())) return {};
        const auto &cache = cpu_cache_observation();
        return {.private_l1d_bytes = static_cast<std::size_t>(cache.private_l1d_bytes),
            .private_l2_bytes = static_cast<std::size_t>(cache.private_l2_bytes),
            .shared_l3_bytes = static_cast<std::size_t>(cache.shared_l3_bytes),
            .cache_line_bytes = cache.cache_line_bytes};
    }

    /** Original storage/ISA geometry plus optional architecture-required cache observations. */
    struct CPUFA2KVTileGeometry
    {
        CPUFA2KVStoragePair storage_pair = CPUFA2KVStoragePair::Invalid;
        CPUFA2VectorISA vector_isa = CPUFA2VectorISA::Invalid;
        CPUFA2CodegenISA codegen_isa = CPUFA2CodegenISA::Invalid;
        int head_dim = 0;
        int kv_rows = 0; ///< Positive invocation span; currently not a policy feature.
        std::size_t key_head_row_bytes = 0;
        std::size_t value_head_row_bytes = 0;
        CPUFA2CacheGeometry cache{};

        /** @return True when identities/extents and the selected policy's observations are present. */
        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return isCPUFA2KVStoragePair(storage_pair) &&
                   cpuFA2CodegenSupportsRuntimeISA(codegen_isa, vector_isa) &&
                   head_dim > 0 && kv_rows > 0 &&
                   key_head_row_bytes > 0 && value_head_row_bytes > 0 &&
                   (cpuFA2UsesCanonicalSpanPolicy(codegen_isa) || cache.valid());
        }
    };

    /** Stable per-kernel controls resolved before CPU attention executes. */
    struct CPUFA2KernelLaunchPolicy
    {
        /** Zero selects the measured policy; positive values force one candidate. */
        int explicit_kv_tile = 0;

        /** @return True when the override is disabled or names a compiled tile. */
        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return explicit_kv_tile == 0 ||
                   std::find(
                       kCompiledKVTiles.begin(),
                       kCompiledKVTiles.end(),
                       explicit_kv_tile) != kCompiledKVTiles.end();
        }
    };

    /** Three measured Qwen head-dimension bands for one codec/ISA family. */
    struct CPUFA2EmpiricalTileBand
    {
        int through_64 = 0;
        int through_128 = 0;
        int above_128 = 0;

        /** @return Calibrated tile for every positive head dimension. */
        [[nodiscard]] constexpr int select(int head_dim) const noexcept
        {
            if (head_dim <= 0)
                return 0;
            if (head_dim <= 64)
                return through_64;
            if (head_dim <= 128)
                return through_128;
            return above_128;
        }
    };

    /**
     * @brief Return a measured native-codec tile before cache-capacity clamping.
     *
     * These bands come from repeated, balanced production-path tournaments on
     * a 28-core Cascade Lake socket with 1 MiB private L2 per core. Every entry
     * minimizes normalized regret across serial decode, grouped verification,
     * and prefill rather than selecting the winner from one thermally sensitive
     * run. Compiler code generation is an explicit axis because AVX2 algorithm
     * selection inside an AVX-512 translation unit produced materially
     * different winners from an AVX2-only build. The installed table contains
     * no M, K/V-length, model, TP-degree, or worker feature because the present
     * corpus has not certified those additional dimensions. Scalar execution
     * deliberately returns zero so the total cache-derived rule remains its
     * first-class policy.
     */
    [[nodiscard]] inline constexpr int cpuFA2EmpiricalTile(
        CPUFA2KVStoragePair pair,
        CPUFA2VectorISA isa,
        CPUFA2CodegenISA codegen_isa,
        int head_dim) noexcept
    {
        CPUFA2EmpiricalTileBand band{};
        switch (isa)
        {
        case CPUFA2VectorISA::AVX2:
            if (codegen_isa == CPUFA2CodegenISA::AVX512)
            {
                switch (pair)
                {
                case CPUFA2KVStoragePair::Q16_1:
                    return head_dim > 0 && head_dim <= 64 ? 32 : 0;
                case CPUFA2KVStoragePair::TQ4_TQ4:
                    band = {128, 64, 128};
                    break;
                case CPUFA2KVStoragePair::TQ4_TQ8:
                    band = {256, 256, 32};
                    break;
                case CPUFA2KVStoragePair::TQ8_TQ4:
                    band = {128, 16, 32};
                    break;
                case CPUFA2KVStoragePair::TQ8_TQ8:
                    band = {4, 256, 64};
                    break;
                default:
                    return 0;
                }
                break;
            }
            if (codegen_isa != CPUFA2CodegenISA::AVX2)
                return 0;
            switch (pair)
            {
            case CPUFA2KVStoragePair::TQ4_TQ4:
                band = {128, 64, 128};
                break;
            case CPUFA2KVStoragePair::TQ4_TQ8:
                band = {256, 256, 32};
                break;
            case CPUFA2KVStoragePair::TQ8_TQ4:
                band = {128, 128, 128};
                break;
            case CPUFA2KVStoragePair::TQ8_TQ8:
                band = {256, 256, 64};
                break;
            default:
                return 0;
            }
            break;
        case CPUFA2VectorISA::AVX512:
            if (codegen_isa != CPUFA2CodegenISA::AVX512)
                return 0;
            switch (pair)
            {
            case CPUFA2KVStoragePair::FP32:
                band = {256, 128, 256};
                break;
            case CPUFA2KVStoragePair::Q8_1:
                band = {256, 256, 256};
                break;
            case CPUFA2KVStoragePair::TQ4_TQ4:
                band = {256, 64, 128};
                break;
            case CPUFA2KVStoragePair::TQ4_TQ8:
                band = {256, 256, 64};
                break;
            case CPUFA2KVStoragePair::TQ8_TQ4:
                band = {256, 128, 64};
                break;
            case CPUFA2KVStoragePair::TQ8_TQ8:
                band = {128, 128, 128};
                break;
            default:
                return 0;
            }
            break;
        case CPUFA2VectorISA::NEON:
        case CPUFA2VectorISA::NEONDotProd:
        case CPUFA2VectorISA::Scalar:
        case CPUFA2VectorISA::Invalid:
            return 0;
        }
        return band.select(head_dim);
    }

    /** Immutable logical geometry used to choose query or context ownership. */
    struct CPUFA2ParallelGeometry
    {
        int batch_size = 0;
        int query_rows = 0;
        int local_query_heads = 0;
        int kv_rows = 0;
        int physical_workers = 0;
        attention::AttentionPrefillParallelAxis requested_axis =
            attention::AttentionPrefillParallelAxis::QuerySequence;

        /** @return True when all products can be represented and scheduled. */
        [[nodiscard]] constexpr bool valid() const noexcept
        {
            if (batch_size <= 0 || query_rows <= 0 ||
                local_query_heads <= 0 || kv_rows <= 0 ||
                physical_workers <= 0)
            {
                return false;
            }
            // Each positive intermediate is bounded before multiplication;
            // even three INT_MAX inputs cannot overflow this admission check.
            constexpr int limit = std::numeric_limits<int>::max();
            if (batch_size > limit / query_rows) return false;
            return batch_size * query_rows <= limit / local_query_heads;
        }
    };

    /** @brief Physical K/V reuse axis. Both use the same canonical span and reduction order. */
    enum class CPUFA2KVTraversal : std::uint8_t
    {
        HeadGroup,
        TokenRowSpan,
    };

    /** @brief Shape of one request's native KV traversal, independent of capacity and codec choice. */
    struct CPUFA2KVTraversalGeometry
    {
        int query_heads = 0;
        int kv_heads = 0;
        int head_start = 0;
        int query_heads_per_kv = 0;
        int kv_rows = 0;
        int workers = 0;
        std::size_t native_key_head_bytes = 0;
        std::size_t native_value_head_bytes = 0;
        std::size_t private_l2_bytes = 0;
    };

    /** @brief Half-open local query-head interval associated with a canonical KV head. */
    struct CPUFA2QueryHeadRange
    {
        int first = 0;
        int end = 0;
    };

    /**
     * @brief Preserve one query's original four-token arithmetic boundaries.
     *
     * Causal tails and sliding windows can give neighboring queries different
     * starts. A shared producer may reuse a tile only at the original start
     * of each row's four-token group. Treating a final incomplete group as
     * zero-padded would change both its exp program and denominator fold.
     */
    struct CPUFA2VisibleTokenGroups
    {
        int first = 0;
        int end = 0;

        /** @return First scalar-tail position after all complete groups. */
        [[nodiscard]] constexpr int tailBegin() const noexcept
        {
            return first + ((end - first) / 4) * 4;
        }

        /** @return Whether this exact native tile belongs to the original row arithmetic. */
        [[nodiscard]] constexpr bool usesTileAt(int token) const noexcept
        {
            return token >= first && token < tailBegin() && (token - first) % 4 == 0;
        }
    };

    /**
     * @brief Traverse a KV head's span once in logical token order, sharing each needed tile.
     * @param first Inclusive canonical token position.
     * @param end Exclusive live token position.
     * @param row_count Number of query rows associated with this KV head.
     * @param visibility Returns each row's original visible interval within this span.
     * @param loadTile Decode the next four source tokens once; returns borrowed or local operands.
     * @param complete Consume the shared tile for one row at its original group boundary.
     * @param tail Consume one scalar token in the row's original tail.
     */
    template <class Visibility, class LoadTile, class Complete, class Tail>
    constexpr void visitCPUFA2VisibleTokenGroups(int first, int end, int row_count,
        Visibility &&visibility, LoadTile &&loadTile, Complete &&complete, Tail &&tail)
    {
        (void)end;
        /*
         * Each callback has exactly one call site. Callers' arithmetic is
         * contracted by the compiler, and two inlined copies of the same
         * callback can contract differently, which made bytes depend on how
         * rows were chunked (measured during slice 3.1). One site means every
         * row executes the same compiled code whatever the row mix.
         *
         * The walk is event driven: each row keeps a cursor at its next
         * operation (the start of its next complete group, or its next
         * scalar tail token), and the visitor jumps to the smallest cursor.
         * Each row therefore sees exactly its original sequence (groups in
         * order, then tail tokens) at the cost of one cursor scan per event
         * rather than one visibility test per token and row. The tile is
         * loaded once per four-token group, at its first consumer, and stays
         * borrowed while the remaining rows due at that token consume it.
         * Rows are independent, so they are walked in bounded blocks.
         */
        constexpr int kBlockRows = 16;
        constexpr int kDone = std::numeric_limits<int>::max();
        using Tile = std::remove_cvref_t<decltype(loadTile(first))>;
        for (int block = 0; block < row_count; block += kBlockRows)
        {
            const int rows = std::min(kBlockRows, row_count - block);
            std::array<CPUFA2VisibleTokenGroups, kBlockRows> visible{};
            std::array<int, kBlockRows> cursor{};
            for (int row = 0; row < rows; ++row)
            {
                visible[row] = visibility(block + row);
                cursor[row] = visible[row].first < visible[row].end ? visible[row].first : kDone;
            }
            for (;;)
            {
                int token = kDone;
                for (int row = 0; row < rows; ++row) token = std::min(token, cursor[row]);
                if (token == kDone) break;
                Tile tile{};
                bool loaded = false;
                for (int row = 0; row < rows; ++row)
                {
                    if (cursor[row] != token) continue;
                    const auto &groups = visible[row];
                    if (token >= groups.tailBegin())
                    {
                        tail(block + row, token);
                        cursor[row] = token + 1 < groups.end ? token + 1 : kDone;
                        continue;
                    }
                    if (!loaded)
                    {
                        tile = loadTile(token);
                        loaded = true;
                    }
                    complete(block + row, token, tile);
                    cursor[row] = token + 4 < groups.end ? token + 4 : kDone;
                }
            }
        }
    }

    /** @brief One producer owns a disjoint KV-head range and one canonical position range. */
    struct CPUFA2KVTraversalItem
    {
        int first_head = 0;
        int end_head = 0;
        int first_token = 0;
        int end_token = 0;
        /// First of each KV head's local rows (`query_position * group + head`) owned by this item.
        int first_row = 0;
        /// Exclusive local-row bound; the default owns every row of each head.
        int end_row = std::numeric_limits<int>::max();
    };

    /**
     * @brief Split each KV head's rows only when spans and head groups cannot occupy the team.
     * @param span_count Canonical 256-row spans of the invocation.
     * @param head_groups Disjoint KV-head groups of the selected traversal.
     * @param rows_per_head Live rows reading one KV head (query rows x its query heads).
     * @param workers Physical workers in the team.
     * @return Row chunks per KV head in `[1, rows_per_head]`, or zero for invalid input.
     * @details A context wave item owns one span, one head group and one chunk of
     * each head's rows. Whole-head items keep the most K/V reuse, so rows are split
     * only when `span_count * head_groups` items cannot give every worker one, and
     * then only as finely as needed to reach the worker count. Each row still
     * produces one summary per span, merged in ascending span order, so the
     * chunking changes worker ownership only, never arithmetic.
     *
     * Rows are split rather than spans because the canonical 256-row span
     * boundaries define each summary and therefore the merge arithmetic;
     * a finer flash-decode split would change result bytes. Every chunk still
     * reads its span once for one or more rows, so traversal stays within
     * "once per KV head or token row", and the split is applied only under
     * low occupancy.
     */
    [[nodiscard]] inline constexpr int selectCPUFA2ContextRowChunks(
        int span_count, int head_groups, int rows_per_head, int workers) noexcept
    {
        if (span_count <= 0 || head_groups <= 0 || rows_per_head <= 0 || workers <= 0) return 0;
        const std::int64_t items = std::int64_t{span_count} * head_groups;
        if (items >= workers) return 1;
        return static_cast<int>(std::min<std::int64_t>(rows_per_head, (workers + items - 1) / items));
    }

    /// Maximum local query rows sharing one KV head's span in query-owned execution.
    inline constexpr int kCPUFA2MaximumQueryRowChunk = 16;

    /**
     * @brief Choose how many local rows of one KV head a query-owned worker item carries.
     * @param output_rows Live query positions times local query heads.
     * @param workers Physical workers in the team.
     * @return Rows per item in `[1, kCPUFA2MaximumQueryRowChunk]`, or zero for invalid input.
     * @details Rows of one KV head that share an item read each canonical span once
     * while it is cache-resident, rather than once per GQA query head. The chunk never
     * reduces the number of items below the worker count, so sharing is not bought
     * with idle workers. The bound keeps worker-local summaries small enough for the
     * stack. Neither choice changes a row's canonical arithmetic.
     */
    [[nodiscard]] inline constexpr int selectCPUFA2QueryRowChunk(int output_rows, int workers) noexcept
    {
        if (output_rows <= 0 || workers <= 0) return 0;
        return std::clamp(output_rows / workers, 1, kCPUFA2MaximumQueryRowChunk);
    }

    /** @brief Disjoint traversal items cover one KV head or all participating heads of a span. */
    struct CPUFA2KVTraversalPlan
    {
        CPUFA2KVTraversal mode = CPUFA2KVTraversal::HeadGroup;
        int span_count = 0;
        int kv_rows = 0;
        int first_kv_head = 0;
        int kv_head_end = 0;
        int head_group_width = 0;
        int head_group_count = 0;
        int local_query_heads = 0;
        int query_head_start = 0;
        int query_heads_per_kv = 0;

        /** @return Whether this geometry can issue nonempty work items. */
        [[nodiscard]] constexpr bool valid() const noexcept { return span_count > 0; }

        /** @return Producer items in span-major order, without rounding away a live tail. */
        [[nodiscard]] constexpr std::uint64_t itemCount() const noexcept
        {
            return static_cast<std::uint64_t>(span_count) * head_group_count;
        }

        /** @return Unique work owned by the producer, or an empty range for an invalid index. */
        [[nodiscard]] constexpr CPUFA2KVTraversalItem item(std::uint64_t index) const noexcept
        {
            if (index >= itemCount()) return {};
            const int span = static_cast<int>(index / head_group_count);
            const int group = static_cast<int>(index % head_group_count);
            const int first_head = first_kv_head + group * head_group_width;
            const int first_token = span * kCanonicalContextPartitionRows;
            return {first_head, first_head + head_group_width, first_token,
                    first_token + std::min(kv_rows - first_token, kCanonicalContextPartitionRows)};
        }

        /** @return The local query heads carried by this KV head, including clipped TP edge groups. */
        [[nodiscard]] constexpr CPUFA2QueryHeadRange queriesFor(int kv_head) const noexcept
        {
            if (kv_head < first_kv_head || kv_head >= kv_head_end) return {};
            const auto first = std::int64_t{kv_head} * query_heads_per_kv - query_head_start;
            const auto end = first + query_heads_per_kv;
            return {static_cast<int>(std::max<std::int64_t>(0, first)),
                    static_cast<int>(std::min<std::int64_t>(local_query_heads, end))};
        }
    };

    /**
     * @brief Choose traversal from native live bytes and independently schedulable spans.
     * @param geometry Original participant mapping, live extent, native bytes, and observed worker/cache shape.
     * @return Typed work shape, or empty for an unrepresentable or invalid head mapping.
     * @details A span-wide task improves locality when the live row stream no longer
     * fits in private L2 and the spans alone can occupy the team. Otherwise distinct
     * KV groups are independent. If private L2 is not observable, use sixteen
     * canonical spans as the initial long-context boundary. Neither selection
     * changes arithmetic partitioning or opens a user-selectable execution mode.
     */
    [[nodiscard]] inline constexpr CPUFA2KVTraversalPlan selectCPUFA2KVTraversal(
        const CPUFA2KVTraversalGeometry &geometry) noexcept
    {
        const auto &g = geometry;
        if (g.query_heads <= 0 || g.kv_heads <= 0 || g.head_start < 0 ||
            g.query_heads_per_kv <= 0 || g.kv_rows <= 0 || g.workers <= 0 ||
            g.native_key_head_bytes == 0 || g.native_value_head_bytes == 0 ||
            g.native_key_head_bytes > std::numeric_limits<std::size_t>::max() - g.native_value_head_bytes)
            return {};
        const auto last_query = std::int64_t{g.head_start} + g.query_heads - 1;
        const auto last_kv = last_query / g.query_heads_per_kv;
        if (last_kv >= g.kv_heads || last_query > std::numeric_limits<int>::max()) return {};
        const auto first_kv = g.head_start / g.query_heads_per_kv;
        const int heads = static_cast<int>(last_kv) - first_kv + 1;
        const int spans = 1 + (g.kv_rows - 1) / kCanonicalContextPartitionRows;
        const auto head_bytes = g.native_key_head_bytes + g.native_value_head_bytes;
        // Compare by division so even the largest admitted live row extent
        // cannot wrap an intermediate footprint estimate.
        const bool streaming = g.private_l2_bytes > 0
            ? static_cast<std::size_t>(g.kv_rows) > g.private_l2_bytes / head_bytes / heads
            : spans >= 16;
        const bool token_rows = heads > 1 && spans >= g.workers && streaming;
        return {
            .mode = token_rows ? CPUFA2KVTraversal::TokenRowSpan : CPUFA2KVTraversal::HeadGroup,
            .span_count = spans,
            .kv_rows = g.kv_rows,
            .first_kv_head = first_kv,
            .kv_head_end = static_cast<int>(last_kv) + 1,
            .head_group_width = token_rows ? heads : 1,
            .head_group_count = token_rows ? 1 : heads,
            .local_query_heads = g.query_heads,
            .query_head_start = g.head_start,
            .query_heads_per_kv = g.query_heads_per_kv,
        };
    }

    /** Fully resolved CPU attention plan consumed by the kernel scheduler. */
    struct CPUFA2ParallelPlan
    {
        CPUFA2PhysicalMode mode = CPUFA2PhysicalMode::QuerySequence;
        int output_rows = 0;
        int arithmetic_partitions = 1; ///< Canonical 256-row summaries.
        int context_partitions = 1; ///< Physical summary producers per wave.
        int context_partition_rows = kCanonicalContextPartitionRows;
        int partial_slots = 0; ///< Context workspace slots including merged rows.
        bool valid = false;

        /** @return True when phase one emits more than one K/V summary per row. */
        [[nodiscard]] constexpr bool usesContextParallelism() const noexcept
        {
            return valid && mode == CPUFA2PhysicalMode::KeyValueContext &&
                   context_partitions > 1;
        }
    };

    /** @return Stable diagnostic name for a resolved CPU physical mode. */
    [[nodiscard]] inline constexpr const char *cpuFA2PhysicalModeName(
        CPUFA2PhysicalMode mode) noexcept
    {
        switch (mode)
        {
        case CPUFA2PhysicalMode::QuerySequence:
            return "query_sequence";
        case CPUFA2PhysicalMode::KeyValueContext:
            return "key_value_context";
        }
        return "invalid";
    }

    /**
     * @brief Calculate the peak per-worker bytes live during one FA2 tile.
     *
     * The larger of the K and V storage rows represents phase streaming. The
     * FP32 score tile, Q row, output accumulator, and two cache lines of loop
     * metadata remain resident across that stream.
     */
    [[nodiscard]] inline constexpr std::size_t cpuFA2TileWorkingSetBytes(
        const CPUFA2KVTileGeometry &geometry,
        int tile_rows) noexcept
    {
        if (!geometry.valid() || tile_rows <= 0)
            return 0;

        const std::size_t streamed_row_bytes =
            std::max(geometry.key_head_row_bytes,
                     geometry.value_head_row_bytes);
        const std::size_t persistent_vector_bytes =
            static_cast<std::size_t>(geometry.head_dim) * sizeof(float) * 2;
        const std::size_t score_bytes =
            static_cast<std::size_t>(tile_rows) * sizeof(float);
        constexpr auto limit = std::numeric_limits<std::size_t>::max();
        if (persistent_vector_bytes > limit - score_bytes) return 0;
        const auto vectors_and_scores = persistent_vector_bytes + score_bytes;
        if (geometry.cache.cache_line_bytes > (limit - vectors_and_scores) / 2) return 0;
        const auto resident = vectors_and_scores + 2 * geometry.cache.cache_line_bytes;
        if (streamed_row_bytes > (limit - resident) / static_cast<std::size_t>(tile_rows)) return 0;
        return resident + static_cast<std::size_t>(tile_rows) * streamed_row_bytes;
    }

    /**
     * @brief Resolve the first-class native physical policy or an exact override.
     *
     * @param geometry Original storage, compiler/runtime and cache observations.
     * @param explicit_tile Zero for native policy, otherwise an exact compiled candidate.
     * @return Selected tile, or zero for invalid/unrepresentable geometry or override.
     * @details ARM uses one canonical span without consulting x86 measurements
     * or private-cache assumptions. X86 retains its measured/cache-derived
     * program. Physical chunking never changes canonical arithmetic summaries.
     */
    [[nodiscard]] inline constexpr int selectCPUFA2KVTile(
        const CPUFA2KVTileGeometry &geometry,
        int explicit_tile = 0) noexcept
    {
        if (!geometry.valid() || explicit_tile < 0 ||
            cpuFA2TileWorkingSetBytes(geometry, kMinimumKVTile) == 0)
            return 0;

        const auto compiled = [](int tile) constexpr
        {
            return std::find(kCompiledKVTiles.begin(),
                             kCompiledKVTiles.end(),
                             tile) != kCompiledKVTiles.end();
        };
        if (explicit_tile > 0)
            return compiled(explicit_tile) && cpuFA2TileWorkingSetBytes(geometry, explicit_tile) != 0
                ? explicit_tile : 0;

        if (cpuFA2UsesCanonicalSpanPolicy(geometry.codegen_isa))
            return cpuFA2TileWorkingSetBytes(geometry, kCanonicalContextPartitionRows) != 0
                ? kCanonicalContextPartitionRows : 0;

        /*
         * The measured capacity band is expressed as a cache ratio only so
         * dispatch scales with private-L2 size. `kv_rows` authenticates
         * invocation totality but does not participate in the current choice; a
         * short final tile is simply bounded by the kernel loop. The scheduler's
         * fixed canonical summaries make physical tile selection byte-invisible.
         */
        const std::size_t budget = geometry.cache.private_l2_bytes / 6;

        int winner = kMinimumKVTile;
        for (const int candidate : kCompiledKVTiles)
        {
            if (candidate > kInstalledMaximumKVTile)
                break;
            const std::size_t footprint =
                cpuFA2TileWorkingSetBytes(geometry, candidate);
            if (footprint == 0 || footprint > budget)
                break;
            winner = candidate;
        }
        const int empirical_tile = cpuFA2EmpiricalTile(
            geometry.storage_pair,
            geometry.vector_isa,
            geometry.codegen_isa,
            geometry.head_dim);
        if (empirical_tile <= 0)
            return winner;

        /*
         * An exact measured overlay supersedes the conservative one-sixth-L2
         * generic budget, but never the physical private-L2 capacity itself.
         * This distinction lets a proven wide tile win without pretending an
         * over-capacity working set is cache resident on a smaller CPU.
         */
        const std::size_t empirical_footprint =
            cpuFA2TileWorkingSetBytes(geometry, empirical_tile);
        return empirical_footprint > 0 &&
                       empirical_footprint <= geometry.cache.private_l2_bytes
                   ? empirical_tile
                   : winner;
    }

    /**
     * @brief Resolve physical row ownership for every positive CPU geometry.
     *
     * Geometry-selected execution enters context mode only when complete output
     * rows cannot occupy the worker team and at least two canonical K/V spans
     * exist. Explicit query/context requests are honored directly. The number
     * of K/V partitions depends on local heads and the physical worker team,
     * never on M or request batch. Serial M=1 and grouped M>1 rows therefore use
     * identical partition boundaries at a fixed thread count, which is required
     * for grouped-verifier batch invariance.
     */
    [[nodiscard]] inline constexpr CPUFA2ParallelPlan
    selectCPUFA2ParallelPlan(const CPUFA2ParallelGeometry &geometry) noexcept
    {
        CPUFA2ParallelPlan plan{};
        if (!geometry.valid())
            return plan;

        plan.output_rows = geometry.batch_size * geometry.query_rows *
                           geometry.local_query_heads;
        const int available_context_spans = static_cast<int>(
            (static_cast<std::int64_t>(geometry.kv_rows) + kCanonicalContextPartitionRows - 1) /
            kCanonicalContextPartitionRows);
        const int saturation_partitions = static_cast<int>(
            (static_cast<std::int64_t>(geometry.physical_workers) + geometry.local_query_heads - 1) /
            geometry.local_query_heads);
        plan.context_partitions = std::max(
            1,
            std::min(available_context_spans, saturation_partitions));
        plan.arithmetic_partitions = std::max(1, available_context_spans);

        switch (geometry.requested_axis)
        {
        case attention::AttentionPrefillParallelAxis::QuerySequence:
            plan.mode = CPUFA2PhysicalMode::QuerySequence;
            plan.context_partitions = 1;
            break;
        case attention::AttentionPrefillParallelAxis::KeyValueContext:
            plan.mode = CPUFA2PhysicalMode::KeyValueContext;
            break;
        case attention::AttentionPrefillParallelAxis::GeometrySelected:
            plan.mode =
                plan.output_rows < geometry.physical_workers &&
                        geometry.kv_rows >= kMinimumContextParallelKVRows &&
                        plan.context_partitions > 1
                    ? CPUFA2PhysicalMode::KeyValueContext
                    : CPUFA2PhysicalMode::QuerySequence;
            if (plan.mode == CPUFA2PhysicalMode::QuerySequence)
                plan.context_partitions = 1;
            break;
        default:
            return {};
        }

        const int slots_per_row =
            plan.mode == CPUFA2PhysicalMode::KeyValueContext
                ? plan.context_partitions + 1
                : 1;
        const std::int64_t partial_slots =
            static_cast<std::int64_t>(plan.output_rows) * slots_per_row;
        if (partial_slots <= 0 ||
            partial_slots > std::numeric_limits<int>::max())
        {
            return {};
        }
        plan.partial_slots = static_cast<int>(partial_slots);
        plan.valid = true;
        return plan;
    }

} // namespace llaminar2::cpu::fa2_policy
