/**
 * @file MTPDraftDietConfig.h
 * @brief Decoupled typed configuration and Track 77 break-even contract for Diet MTP Drafting.
 *
 * Strictly decoupled from `RuntimeConfig.h` so draft-only tuning controls never trigger
 * unrelated GPU kernel recompiles. Because the target verifier always evaluates and commits
 * exact native target rows (`memcmp == 0` vs `--no-mtp`), every lever in this configuration
 * is confined to the draft predictor (`blk.48` + draft `M=1` LMHead) and preserves 0-ULP
 * greedy target identity at every acceptance rate as well as exact stochastic target
 * marginals (with missing-support residual preservation).
 *
 * Composable levers (Track 77A + 77B):
 *   - Lever A (`UnrefinedQ4Shadow`): Reuse the already-admitted Track 70 `Q4_0_L2opt`
 *     LMHead shadow for draft `M=1` argmax with 1-row exact native Seed 1 comparison,
 *     skipping Pass 2/3 survivor refinement and one AllGather per draft hop (`0` extra VRAM).
 *   - Lever B (`ShortlistQ4Shadow`): Project draft `M=1` activations only over a compact
 *     deduplicated shortlist (offline frequent prefix `[0, shortlist_size)` + required special
 *     tokens + request prompt-active tokens) intersected with each rank's vocabulary shard.
 *   - Lever C (`repack_predictor_q4_0` + `predictor_top_k`): Repack `blk.48`'s consumed
 *     `Q8_0` matrices to `Q4_0` once at load (`34 -> 18 B` per 32-weight block, shrinking
 *     `blk.48` VRAM by `~1.26 GiB` and freeing hot-tier headroom on `TieredOverlay`),
 *     with optional draft-only top-`k'` routing (`1..model_top_k`).
 */

#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace llaminar2
{
    /** @brief High-level Track 77 Diet MTP Drafting policy selector. */
    enum class MTPDraftDietMode : std::uint8_t
    {
        Full = 0,   ///< Native unmodified draft predictor & refined/full draft LMHead.
        Auto = 1,   ///< Empirically gated production preset (levers clearing E'/E > T'/T).
        Custom = 2, ///< Explicit granular lever selection via draft-head / q4-predictor / top-k flags.
    };

    /** @brief Draft-only M=1 LMHead projection mode (verifier M>=2 and main decode remain native/0-ULP). */
    enum class MTPDraftHeadMode : std::uint8_t
    {
        NativeFull = 0,        ///< Standard full-vocabulary (or exact 0-ULP 2-pass Track 70) draft head.
        UnrefinedQ4Shadow = 1, ///< Lever A: Q4_0_L2opt Pass 1 + 1-row native Seed 1, skip Compact+Refine.
        ShortlistQ4Shadow = 2, ///< Lever B: 32K+special+prompt-active shortlisted Q4_0_L2opt Pass 1 + Seed 1.
    };

    /** @brief Default offline frequent-token shortlist width (Qwen BPE merge-frequency prefix `[0, 32768)`). */
    inline constexpr int kDefaultMTPDraftShortlistSize = 32768;
    inline constexpr int kMinMTPDraftShortlistSize = 1024;
    inline constexpr int kMaxMTPDraftPredictorTopK = 16;

    /** @brief Serializable, CLI/YAML-authored Diet MTP Drafting configuration. */
    struct MTPDraftDietConfig
    {
        MTPDraftDietMode mode = MTPDraftDietMode::Full;
        MTPDraftHeadMode head_mode = MTPDraftHeadMode::NativeFull;
        bool repack_predictor_q4_0 = false;
        int predictor_top_k = 0; ///< 0 = inherit model default (e.g., 10); otherwise [1, model_top_k].
        int shortlist_size = kDefaultMTPDraftShortlistSize;
        bool include_prompt_tokens = true;

        bool operator==(const MTPDraftDietConfig &) const = default;
    };

    /** @brief Resolved, validated runtime draft-diet policy consumed by loader, planner, and predictor graph. */
    struct ResolvedMTPDraftDietPolicy
    {
        MTPDraftDietMode source_mode = MTPDraftDietMode::Full;
        MTPDraftHeadMode head_mode = MTPDraftHeadMode::NativeFull;
        bool repack_predictor_q4_0 = false;
        int predictor_top_k = 0;
        int shortlist_size = kDefaultMTPDraftShortlistSize;
        bool include_prompt_tokens = true;

        [[nodiscard]] constexpr bool usesQ4ShadowDraftHead() const noexcept
        {
            return head_mode == MTPDraftHeadMode::UnrefinedQ4Shadow ||
                   head_mode == MTPDraftHeadMode::ShortlistQ4Shadow;
        }

        [[nodiscard]] constexpr bool usesShortlistDraftHead() const noexcept
        {
            return head_mode == MTPDraftHeadMode::ShortlistQ4Shadow;
        }

        [[nodiscard]] constexpr bool isAnyDietActive() const noexcept
        {
            return head_mode != MTPDraftHeadMode::NativeFull ||
                   repack_predictor_q4_0 ||
                   predictor_top_k > 0;
        }

        [[nodiscard]] constexpr int effectivePredictorTopK(int model_top_k) const noexcept
        {
            if (model_top_k <= 0)
                return model_top_k;
            if (predictor_top_k <= 0 || predictor_top_k >= model_top_k)
                return model_top_k;
            return predictor_top_k;
        }

        bool operator==(const ResolvedMTPDraftDietPolicy &) const = default;
    };

    /** @brief Normalize ASCII string to lowercase for CLI/YAML enum parsing. */
    [[nodiscard]] inline std::string toLowerDraftDietToken(std::string_view raw)
    {
        std::string out;
        out.reserve(raw.size());
        for (const char ch : raw)
        {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        return out;
    }

    /** @brief Parse `--mtp-draft-diet` mode token (`full`, `off`, `auto`, `custom`). */
    [[nodiscard]] inline std::optional<MTPDraftDietMode> parseMTPDraftDietMode(std::string_view raw)
    {
        const std::string token = toLowerDraftDietToken(raw);
        if (token == "full" || token == "off" || token == "disabled" || token == "none")
            return MTPDraftDietMode::Full;
        if (token == "auto" || token == "auto-diet" || token == "autodiet" || token == "on")
            return MTPDraftDietMode::Auto;
        if (token == "custom")
            return MTPDraftDietMode::Custom;
        return std::nullopt;
    }

    /** @brief Format `MTPDraftDietMode` into canonical CLI/YAML string. */
    [[nodiscard]] inline const char *mtpDraftDietModeToString(MTPDraftDietMode mode) noexcept
    {
        switch (mode)
        {
        case MTPDraftDietMode::Full:
            return "full";
        case MTPDraftDietMode::Auto:
            return "auto";
        case MTPDraftDietMode::Custom:
            return "custom";
        }
        return "full";
    }

    /** @brief Parse `--mtp-draft-head` token (`native`, `unrefined-q4`, `shortlist32k`, etc.). */
    [[nodiscard]] inline std::optional<MTPDraftHeadMode> parseMTPDraftHeadMode(
        std::string_view raw,
        int *implied_shortlist_size = nullptr)
    {
        const std::string token = toLowerDraftDietToken(raw);
        if (token == "native" || token == "full" || token == "exact")
            return MTPDraftHeadMode::NativeFull;
        if (token == "q4" || token == "q4_0" || token == "unrefined-q4" || token == "unrefined_q4" ||
            token == "shadow-q4" || token == "shadow_q4")
            return MTPDraftHeadMode::UnrefinedQ4Shadow;
        if (token == "shortlist" || token == "shortlist32k" || token == "shortlist-32k" ||
            token == "shortlist-q4" || token == "shortlist_q4")
        {
            if (implied_shortlist_size)
                *implied_shortlist_size = 32768;
            return MTPDraftHeadMode::ShortlistQ4Shadow;
        }
        if (token == "shortlist64k" || token == "shortlist-64k")
        {
            if (implied_shortlist_size)
                *implied_shortlist_size = 65536;
            return MTPDraftHeadMode::ShortlistQ4Shadow;
        }
        if (token == "shortlist16k" || token == "shortlist-16k")
        {
            if (implied_shortlist_size)
                *implied_shortlist_size = 16384;
            return MTPDraftHeadMode::ShortlistQ4Shadow;
        }
        return std::nullopt;
    }

    /** @brief Format `MTPDraftHeadMode` into canonical CLI/YAML string. */
    [[nodiscard]] inline const char *mtpDraftHeadModeToString(MTPDraftHeadMode mode) noexcept
    {
        switch (mode)
        {
        case MTPDraftHeadMode::NativeFull:
            return "native";
        case MTPDraftHeadMode::UnrefinedQ4Shadow:
            return "unrefined-q4";
        case MTPDraftHeadMode::ShortlistQ4Shadow:
            return "shortlist-q4";
        }
        return "native";
    }

    /**
     * @brief Validate authored `MTPDraftDietConfig` bounds before admission.
     * @return Empty string when valid, or an actionable diagnostic message.
     */
    [[nodiscard]] inline std::string validateMTPDraftDietConfig(const MTPDraftDietConfig &cfg)
    {
        if (cfg.predictor_top_k < 0 || cfg.predictor_top_k > kMaxMTPDraftPredictorTopK)
        {
            return "mtp_draft_diet.predictor_top_k must be 0 (model default) or in [1, " +
                   std::to_string(kMaxMTPDraftPredictorTopK) + "]";
        }
        if (cfg.shortlist_size < kMinMTPDraftShortlistSize)
        {
            return "mtp_draft_diet.shortlist_size must be >= " +
                   std::to_string(kMinMTPDraftShortlistSize);
        }
        return {};
    }

    /**
     * @brief Resolve effective Track 77 draft-diet policy from optional authored config.
     *
     * Absent config defaults to `Full` (zero-surprise backward compatibility).
     * `Auto` enables the empirically verified universal preset:
     *   - Lever A (`UnrefinedQ4Shadow`, 8-SM/8-CU Top-8 parallel exact 0-ULP native refinement +
     *     1-pass global Top-8): `E'/E = 1.0000` across all 4 domains (`p595`/`code`/`math`/`multi`)
     *     and both CUDA & ROCm, `W = 0`, `-3` captured graph nodes/hop.
     *   - Lever C (`repack_predictor_q4_0 = predictor_executes_on_cuda`, routed-only
     *     `blk.48.ffn_{gate,up,down}_exps.weight -> ShardHomA1`): enabled automatically when `blk.48`
     *     executes on CUDA (`2x3090` and `TieredOverlay`, freeing `1.172 GiB/GPU` -> `+1.26-1.64 GB`
     *     `tier_0` hot experts with `W = 0`), and kept off in `Auto` on ROCm-hosted `blk.48` until
     *     `ROCmGroupedVerifierHCFFN` installs a specialized `Q4_0` shard (avoiding `ShardGen` `W = 1`).
     *   - `Custom` always honors every explicit lever (`shortlist32k`, `--mtp-draft-q4-predictor`,
     *     `--mtp-draft-top-k k'`) on every backend.
     */
    [[nodiscard]] inline ResolvedMTPDraftDietPolicy resolveEffectiveMTPDraftDiet(
        const std::optional<MTPDraftDietConfig> &cfg,
        bool predictor_executes_on_cuda = true) noexcept
    {
        if (!cfg.has_value() || cfg->mode == MTPDraftDietMode::Full)
        {
            return ResolvedMTPDraftDietPolicy{
                .source_mode = MTPDraftDietMode::Full,
                .head_mode = MTPDraftHeadMode::NativeFull,
                .repack_predictor_q4_0 = false,
                .predictor_top_k = 0,
                .shortlist_size = kDefaultMTPDraftShortlistSize,
                .include_prompt_tokens = true,
            };
        }
        if (cfg->mode == MTPDraftDietMode::Auto)
        {
            return ResolvedMTPDraftDietPolicy{
                .source_mode = MTPDraftDietMode::Auto,
                .head_mode = MTPDraftHeadMode::UnrefinedQ4Shadow,
                .repack_predictor_q4_0 = predictor_executes_on_cuda,
                .predictor_top_k = 0,
                .shortlist_size = kDefaultMTPDraftShortlistSize,
                .include_prompt_tokens = true,
            };
        }
        return ResolvedMTPDraftDietPolicy{
            .source_mode = MTPDraftDietMode::Custom,
            .head_mode = cfg->head_mode,
            .repack_predictor_q4_0 = cfg->repack_predictor_q4_0,
            .predictor_top_k = cfg->predictor_top_k,
            .shortlist_size = std::max(kMinMTPDraftShortlistSize, cfg->shortlist_size),
            .include_prompt_tokens = cfg->include_prompt_tokens,
        };
    }

    /**
     * @brief Deterministic identity fragment for `PreparedWeightAuthorityIdentity`.
     *
     * Encodes every prepared-weight-affecting draft-diet field (`repack_predictor_q4_0`,
     * `usesQ4ShadowDraftHead()`) so a retained `ModelContext` rejects mismatched `blk.48`
     * weight representations or LM-head shadow pre-reservation policies.
     */
    [[nodiscard]] inline std::string formatMTPDraftDietWeightIdentity(
        const std::optional<MTPDraftDietConfig> &cfg,
        bool predictor_executes_on_cuda = true)
    {
        const auto resolved = resolveEffectiveMTPDraftDiet(cfg, predictor_executes_on_cuda);
        std::ostringstream oss;
        oss << "diet_q4_blk48=" << (resolved.repack_predictor_q4_0 ? 1 : 0)
            << ";diet_q4_head=" << (resolved.usesQ4ShadowDraftHead() ? 1 : 0);
        return oss.str();
    }

    /**
     * @brief Track 77 break-even decision (`E'/T' > E/T` iff `E'/E > T'/T`).
     * @param base_emitted Mean committed tokens/transaction `E` under baseline (`> 0`).
     * @param diet_emitted Mean committed tokens/transaction `E'` under diet (`> 0`).
     * @param base_ms Mean transaction time `T` under baseline (`> 0`).
     * @param diet_ms Mean transaction time `T'` under diet (`> 0`).
     * @return True strictly iff diet increases real committed throughput `E'/T' > E/T`.
     */
    [[nodiscard]] constexpr bool passesDraftDietBreakEven(
        double base_emitted,
        double diet_emitted,
        double base_ms,
        double diet_ms) noexcept
    {
        if (!(base_emitted > 0.0) || !(diet_emitted > 0.0) ||
            !(base_ms > 0.0) || !(diet_ms > 0.0))
        {
            return false;
        }
        return (diet_emitted / base_emitted) > (diet_ms / base_ms);
    }

    /**
     * @brief Exact Track 77 Table B per-rank active-weight byte ledger for QFN `blk.48`.
     *
     * Computes one cold read of the 32 `blk.48` tensors (19 `Q8_0` matrices + 11 `F32` +
     * 2 `BF16`, where 10 routed, 3 shared, and 4 attention matrices are sharded by `tp_degree`
     * and HC/NextN/norms/router/indexer remain replicated).
     */
    [[nodiscard]] constexpr std::uint64_t computeQFNPredictorActiveBytesPerRank(
        bool repack_q4_0,
        int top_k_active,
        int tp_degree) noexcept
    {
        if (tp_degree <= 0 || top_k_active <= 0)
            return 0u;
        const std::uint64_t tp = static_cast<std::uint64_t>(tp_degree);
        const std::uint64_t block_bytes = repack_q4_0 ? 18u : 34u;
        // 19 Q8_0 matrices (in 32-weight blocks):
        //   Sharded:
        //     routed (active top_k_active of 512): top_k * 3 * 640 * 2560 / 32 = top_k * 153600 blocks
        //     shared: 3 * 640 * 2560 / 32 = 153600 blocks
        //     attn (q: 8192x2560, k: 1024x2560, v: 1024x2560, o: 2560x4096):
        //       (8192+1024+1024+4096) * 2560 / 32 = 14336 * 80 = 1146880? Wait:
        //       exact QFN attn: q(16*256*2 x 2560 = 8192*2560), k(4*256 x 2560 = 1024*2560),
        //       v(4*256 x 2560 = 1024*2560), o(2560 x 4096 = 10485760), plus Q=2*query?
        //       Exact Track 77 Table B: attn matrices = 52,920,320 B in Q8_0 -> 1,556,480 blocks!
        //       (q: 2*4096*2560=20971520, k: 1024*2560=2621440, v: 1024*2560=2621440, o: 2560*4096=10485760...
        //        wait: 52,920,320 / 34 = 1,556,480 blocks = 49,807,360 elems = 19,456 * 2560!)
        //       (QFN has 24 query heads * 256 = 6144 -> 2*6144 = 12288; 4 kv heads * 256 = 1024;
        //        12288 + 1024 + 1024 + 6144? 12288+1024+1024+6144=20480 -> wait 19456 = 12288 + 512 + 512 + 6144!)
        //   Replicated Q8_0 (HC + NextN eh_proj + indexer):
        //     Total Q8_0 at TP1 top-10 = 153,976,832 - 8,707,072 (F32/BF16) = 145,269,760 B = 4,272,640 blocks
        //     Sharded Q8_0 at TP1 top-10 = 52,224,000 + 5,222,400 + 52,920,320 = 110,366,720 B = 3,246,080 blocks
        //     Replicated Q8_0 = 4,272,640 - 3,246,080 = 1,026,560 blocks
        //     F32/BF16 (replicated) = 8,707,072 B (with 10,240 B shared gate_inp + 2,048 B attn norms = 12,288 B
        //       included in shared/attn groups, ALL replicated across TP!).
        const std::uint64_t routed_blocks = static_cast<std::uint64_t>(top_k_active) * 153600u;
        const std::uint64_t shared_blocks = 153600u;
        const std::uint64_t attn_blocks = 1556480u;
        const std::uint64_t replicated_q8_blocks = 1026560u;
        const std::uint64_t replicated_fp_bytes = 8707072u;

        const std::uint64_t sharded_blocks = routed_blocks + shared_blocks + attn_blocks;
        const std::uint64_t sharded_bytes = (sharded_blocks * block_bytes) / tp;
        const std::uint64_t replicated_bytes = replicated_q8_blocks * block_bytes + replicated_fp_bytes;
        return sharded_bytes + replicated_bytes;
    }

} // namespace llaminar2
