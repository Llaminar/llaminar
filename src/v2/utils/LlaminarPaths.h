/**
 * @file LlaminarPaths.h
 * @brief Single authoritative convention for default local saved file paths under `~/.llaminar/`.
 *
 * Unless the caller specifies an explicit CLI option or environment override,
 * all local saved files written by Llaminar (caches, profiles, traces, dumps,
 * logs) live under a structured hierarchy inside `~/.llaminar/` (or
 * `$LLAMINAR_HOME` when explicitly overridden), and parent directories are
 * created automatically on demand when writing.
 *
 * Keep this header dependency-free beyond `<string>` and `<string_view>` so
 * widely included headers stay lightweight.
 */

#pragma once

#include <string>
#include <string_view>

namespace llaminar2::paths
{
    /**
     * @brief Canonical root directory for all local Llaminar saved files.
     *
     * Resolution order:
     *   1. `$LLAMINAR_HOME` if set and non-empty.
     *   2. `$HOME/.llaminar` if `$HOME` is set and non-empty.
     *   3. `<passwd pw_dir>/.llaminar` via `getpwuid_r(getuid())`.
     *   4. `<system temp dir>/.llaminar` only when no home directory exists.
     */
    [[nodiscard]] std::string homeDir();

    /**
     * @brief Join @p relative_subpath beneath `homeDir()`.
     * @param relative_subpath Relative path segment(s), e.g. `"cache/scattered"`.
     */
    [[nodiscard]] std::string underHome(std::string_view relative_subpath);

    /**
     * @brief Ensure @p dir exists, recursively creating `~/.llaminar/` and any
     *        intermediate directories if necessary.
     * @return True if @p dir exists as a directory after the call.
     */
    bool ensureDirectoryExists(std::string_view dir);

    /**
     * @brief Ensure the parent directory of @p file_path exists, recursively
     *        creating intermediate directories if necessary.
     * @return True if no parent component is present or the parent directory
     *         exists after the call.
     */
    bool ensureParentDirectoryExists(std::string_view file_path);

    // -------------------------------------------------------------------------
    // Standard subdirectories under ~/.llaminar/
    // -------------------------------------------------------------------------

    /** @brief Persistent disk prefix KV-cache root (`~/.llaminar/kvcache`). */
    [[nodiscard]] std::string kvCacheDir();

    /** @brief Local SSD cache for MPI-scattered model/PLE files (`~/.llaminar/cache/scattered`). */
    [[nodiscard]] std::string scatteredModelsDir();

    /** @brief Structured profiling exports (`~/.llaminar/profiles`). */
    [[nodiscard]] std::string profilesDir();

    /** @brief Runtime event/rebalance traces (`~/.llaminar/traces`). */
    [[nodiscard]] std::string tracesDir();

    /** @brief Diagnostic tensor/stage/verification dumps (`~/.llaminar/dumps`). */
    [[nodiscard]] std::string dumpsDir();

    /** @brief Diagnostic log files (`~/.llaminar/logs`). */
    [[nodiscard]] std::string logsDir();

    // -------------------------------------------------------------------------
    // Canonical default output paths under ~/.llaminar/
    // -------------------------------------------------------------------------

    /** @brief Default `LLAMINAR_PERF_STATS_JSON=1` export path (`~/.llaminar/profiles/perf_stats.json`). */
    [[nodiscard]] std::string defaultPerfStatsJsonPath();

    /** @brief Default `LLAMINAR_PERF_STATS_CSV=1` export path (`~/.llaminar/profiles/perf_stats.csv`). */
    [[nodiscard]] std::string defaultPerfStatsCsvPath();

    /** @brief Default `LLAMINAR_MOE_EP_PROFILE_CSV=1` export path (`~/.llaminar/profiles/moe_ep_profile.csv`). */
    [[nodiscard]] std::string defaultMoEEPProfileCsvPath();

    /** @brief Default `LLAMINAR_MOE_REBALANCE_TRACE_JSONL=1` output path (`~/.llaminar/traces/moe_rebalance_trace.jsonl`). */
    [[nodiscard]] std::string defaultMoERebalanceTracePath();

    /** @brief Default `LLAMINAR_SNAPSHOT_DUMP_DIR` directory (`~/.llaminar/dumps/tensors`). */
    [[nodiscard]] std::string defaultSnapshotDumpDir();

    /** @brief Default `LLAMINAR_STAGE_DUMP_DIR` directory (`~/.llaminar/dumps/stages`). */
    [[nodiscard]] std::string defaultStageDumpDir();

    /** @brief Default tensor verification dump root (`~/.llaminar/dumps/verification`). */
    [[nodiscard]] std::string defaultVerificationDumpDir();

    /** @brief Default `LLAMINAR_DUMP_EFFECTIVE_KV=1` dump root (`~/.llaminar/dumps/effective_kv`). */
    [[nodiscard]] std::string defaultEffectiveKVDumpDir();

    /** @brief Default GPU graph-capture phase-3 diagnostic log (`~/.llaminar/logs/graph_phase3.log`). */
    [[nodiscard]] std::string defaultGraphCaptureLogPath();

    /** @brief Default GPU replay timeline probe output (`~/.llaminar/logs/timeline_probe.txt`). */
    [[nodiscard]] std::string defaultTimelineProbePath();
} // namespace llaminar2::paths
