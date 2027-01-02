/**
 * @file Test__LlaminarPaths.cpp
 * @brief Unit tests enforcing the `~/.llaminar/` local saved-file convention.
 *
 * Verifies:
 *  1. Every canonical default path under `llaminar2::paths` resolves strictly
 *     beneath `$HOME/.llaminar/` (or `$LLAMINAR_HOME` when overridden) with a
 *     structured subdirectory hierarchy (`kvcache/`, `cache/scattered/`,
 *     `profiles/`, `traces/`, `dumps/...`, `logs/`) and never defaults to
 *     `/tmp/` or `~/.cache/`.
 *  2. Every subsystem default (`defaultPrefixCacheDiskDirectory`,
 *     `ModelFileScatter::defaultScatterCacheRoot`, `PerfStatsCollector`,
 *     `DebugEnv::SnapshotConfig`, `DebugEnv::StageDumpConfig`,
 *     `DebugEnv::moe_expert_overlay.profile_csv_path`, `StageDumper`, and
 *     `verification::createDumpDirectory`) consumes `llaminar2::paths`.
 *  3. Missing `~/.llaminar/` hierarchies are created recursively on demand when
 *     writing local files, while explicit path overrides always take precedence.
 */

#include "utils/LlaminarPaths.h"

#include "execution/config/RuntimeConfig.h"
#include "execution/debug/StageDumper.h"
#include "loaders/ModelFileScatter.h"
#include "tensors/TensorVerification.h"
#include "utils/DebugEnv.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace llaminar2
{
namespace
{
    class ScopedEnvVar
    {
    public:
        ScopedEnvVar(const char *name, const char *value) : name_(name)
        {
            if (const char *old = std::getenv(name_))
                previous_ = std::string(old);
            if (value)
                ::setenv(name_, value, 1);
            else
                ::unsetenv(name_);
        }
        ~ScopedEnvVar()
        {
            if (previous_)
                ::setenv(name_, previous_->c_str(), 1);
            else
                ::unsetenv(name_);
        }

    private:
        const char *name_;
        std::optional<std::string> previous_;
    };

    class ScopedTempDir
    {
    public:
        explicit ScopedTempDir(const std::string &prefix)
        {
            const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
            path_ = std::filesystem::temp_directory_path() /
                    (prefix + "_" + std::to_string(::getpid()) + "_" + std::to_string(nonce));
            std::filesystem::create_directories(path_);
        }
        ~ScopedTempDir()
        {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }
        const std::filesystem::path &path() const { return path_; }

    private:
        std::filesystem::path path_;
    };

    bool isStrictlyUnder(const std::filesystem::path &candidate,
                         const std::filesystem::path &root)
    {
        const auto norm_root = root.lexically_normal();
        const auto norm_cand = candidate.lexically_normal();
        auto r_it = norm_root.begin();
        auto c_it = norm_cand.begin();
        for (; r_it != norm_root.end(); ++r_it, ++c_it)
        {
            if (c_it == norm_cand.end() || *c_it != *r_it)
                return false;
        }
        return c_it != norm_cand.end();
    }
} // namespace

TEST(LlaminarPaths, AllDefaultPathsLiveUnderDotLlaminarHierarchy)
{
    ScopedTempDir fake_home("llaminar_paths_home");
    ScopedEnvVar clear_override("LLAMINAR_HOME", nullptr);
    ScopedEnvVar set_home("HOME", fake_home.path().c_str());

    const std::filesystem::path expected_root = fake_home.path() / ".llaminar";
    EXPECT_EQ(std::filesystem::path(paths::homeDir()), expected_root);

    // Subdirectories
    EXPECT_EQ(std::filesystem::path(paths::kvCacheDir()), expected_root / "kvcache");
    EXPECT_EQ(std::filesystem::path(paths::scatteredModelsDir()), expected_root / "cache" / "scattered");
    EXPECT_EQ(std::filesystem::path(paths::profilesDir()), expected_root / "profiles");
    EXPECT_EQ(std::filesystem::path(paths::tracesDir()), expected_root / "traces");
    EXPECT_EQ(std::filesystem::path(paths::dumpsDir()), expected_root / "dumps");
    EXPECT_EQ(std::filesystem::path(paths::logsDir()), expected_root / "logs");

    // Default files & dump roots
    const std::vector<std::pair<std::string, std::filesystem::path>> defaults = {
        {"kvcache", paths::kvCacheDir()},
        {"scattered", paths::scatteredModelsDir()},
        {"perf_stats_json", paths::defaultPerfStatsJsonPath()},
        {"perf_stats_csv", paths::defaultPerfStatsCsvPath()},
        {"moe_ep_profile_csv", paths::defaultMoEEPProfileCsvPath()},
        {"moe_rebalance_trace", paths::defaultMoERebalanceTracePath()},
        {"snapshot_dump", paths::defaultSnapshotDumpDir()},
        {"stage_dump", paths::defaultStageDumpDir()},
        {"verification_dump", paths::defaultVerificationDumpDir()},
        {"effective_kv_dump", paths::defaultEffectiveKVDumpDir()},
        {"graph_capture_log", paths::defaultGraphCaptureLogPath()},
        {"timeline_probe", paths::defaultTimelineProbePath()},
    };

    for (const auto &[label, p] : defaults)
    {
        SCOPED_TRACE(label);
        EXPECT_TRUE(isStrictlyUnder(p, expected_root))
            << "Default path '" << p.string() << "' must live under " << expected_root.string();
        EXPECT_EQ(p.string().find("/.cache/"), std::string::npos)
            << "Default path must not use ~/.cache: " << p.string();
    }

    // Subsystems match canonical helpers
    EXPECT_EQ(defaultPrefixCacheDiskDirectory(), paths::kvCacheDir());
    EXPECT_EQ(ModelFileScatter::defaultScatterCacheRoot(), paths::scatteredModelsDir());

    // Read-only queries must not prematurely create ~/.llaminar on disk.
    EXPECT_FALSE(std::filesystem::exists(expected_root));
}

TEST(LlaminarPaths, LlaminarHomeEnvOverridesDefaultRoot)
{
    ScopedTempDir fake_home("llaminar_paths_home_ignored");
    ScopedTempDir custom_root("llaminar_paths_custom_root");
    const std::filesystem::path custom_home = custom_root.path() / "custom_llaminar_state";

    ScopedEnvVar set_home("HOME", fake_home.path().c_str());
    ScopedEnvVar set_override("LLAMINAR_HOME", custom_home.c_str());

    EXPECT_EQ(std::filesystem::path(paths::homeDir()), custom_home);
    EXPECT_EQ(std::filesystem::path(defaultPrefixCacheDiskDirectory()), custom_home / "kvcache");
    EXPECT_EQ(std::filesystem::path(ModelFileScatter::defaultScatterCacheRoot()),
              custom_home / "cache" / "scattered");
    EXPECT_EQ(std::filesystem::path(paths::defaultPerfStatsJsonPath()),
              custom_home / "profiles" / "perf_stats.json");
}

TEST(LlaminarPaths, EnsureDirectoryAndParentCreateMissingHierarchyAutomatically)
{
    ScopedTempDir fake_home("llaminar_paths_mkdir");
    ScopedEnvVar clear_override("LLAMINAR_HOME", nullptr);
    ScopedEnvVar set_home("HOME", fake_home.path().c_str());

    const std::filesystem::path root = fake_home.path() / ".llaminar";
    ASSERT_FALSE(std::filesystem::exists(root));

    const std::string scattered = paths::scatteredModelsDir();
    EXPECT_TRUE(paths::ensureDirectoryExists(scattered));
    EXPECT_TRUE(std::filesystem::is_directory(scattered));
    // Idempotent when directory already exists
    EXPECT_TRUE(paths::ensureDirectoryExists(scattered));

    const std::string trace_file = paths::defaultMoERebalanceTracePath();
    EXPECT_TRUE(paths::ensureParentDirectoryExists(trace_file));
    EXPECT_TRUE(std::filesystem::is_directory(std::filesystem::path(trace_file).parent_path()));
    EXPECT_FALSE(std::filesystem::exists(trace_file));

    EXPECT_FALSE(paths::ensureDirectoryExists(""));
    EXPECT_FALSE(paths::ensureParentDirectoryExists(""));
    EXPECT_TRUE(paths::ensureParentDirectoryExists("local_file_in_cwd.log"));
}

TEST(LlaminarPaths, SubsystemsDefaultUnderDotLlaminarAndRespectExplicitOverrides)
{
    ScopedTempDir fake_home("llaminar_paths_subsystems");
    ScopedEnvVar clear_override("LLAMINAR_HOME", nullptr);
    ScopedEnvVar set_home("HOME", fake_home.path().c_str());
    const std::filesystem::path expected_root = fake_home.path() / ".llaminar";

    // SnapshotConfig & StageDumpConfig defaults vs explicit overrides
    {
        ScopedEnvVar clear_snap("LLAMINAR_SNAPSHOT_DUMP_DIR", nullptr);
        ScopedEnvVar clear_stage("LLAMINAR_STAGE_DUMP_DIR", nullptr);
        SnapshotConfig snap;
        StageDumpConfig stage;
        EXPECT_EQ(snap.dump_dir, paths::defaultSnapshotDumpDir());
        EXPECT_EQ(stage.dump_dir, paths::defaultStageDumpDir());
        EXPECT_TRUE(isStrictlyUnder(snap.dump_dir, expected_root));
        EXPECT_TRUE(isStrictlyUnder(stage.dump_dir, expected_root));

        const std::string custom_snap = (fake_home.path() / "explicit_snap").string();
        const std::string custom_stage = (fake_home.path() / "explicit_stage").string();
        ScopedEnvVar set_snap("LLAMINAR_SNAPSHOT_DUMP_DIR", custom_snap.c_str());
        ScopedEnvVar set_stage("LLAMINAR_STAGE_DUMP_DIR", custom_stage.c_str());
        snap.reload();
        stage.reload();
        EXPECT_EQ(snap.dump_dir, custom_snap);
        EXPECT_EQ(stage.dump_dir, custom_stage);
    }

    // MoE ExpertOverlay profile CSV default vs explicit override
    {
        ScopedEnvVar set_csv("LLAMINAR_MOE_EP_PROFILE_CSV", "1");
        DebugEnv &env = mutableDebugEnv();
        env.reloadMoEExpertOverlayEnv();
        EXPECT_TRUE(env.moe_expert_overlay.profile_csv_enabled);
        EXPECT_EQ(env.moe_expert_overlay.profile_csv_path, paths::defaultMoEEPProfileCsvPath());

        const std::string custom_csv = (fake_home.path() / "custom_ep.csv").string();
        ScopedEnvVar override_csv("LLAMINAR_MOE_EP_PROFILE_CSV", custom_csv.c_str());
        env.reloadMoEExpertOverlayEnv();
        EXPECT_TRUE(env.moe_expert_overlay.profile_csv_enabled);
        EXPECT_EQ(env.moe_expert_overlay.profile_csv_path, custom_csv);
    }
    mutableDebugEnv().reloadMoEExpertOverlayEnv();

    // PerfStatsCollector default JSON + CSV export auto-creates ~/.llaminar/profiles/
    {
        const int prev_rank = Logger::getInstance().getRank();
        Logger::getInstance().setRank(0);
        ScopedEnvVar set_json("LLAMINAR_PERF_STATS_JSON", "1");
        ScopedEnvVar set_csv("LLAMINAR_PERF_STATS_CSV", "1");
        EXPECT_EQ(PerfStatsCollector::jsonExportPath(), paths::defaultPerfStatsJsonPath());
        PerfStatsCollector::reset();
        PerfStatsCollector::reloadConfigurationFromEnvironment();
        PerfStatsCollector::addCounter("llaminar_paths_test", "unit", 1.0);
        EXPECT_TRUE(PerfStatsCollector::flushFromEnv());
        EXPECT_TRUE(std::filesystem::is_regular_file(paths::defaultPerfStatsJsonPath()));
        EXPECT_TRUE(std::filesystem::is_regular_file(paths::defaultPerfStatsCsvPath()));
        Logger::getInstance().setRank(prev_rank);
    }

    // StageDumper & TensorVerification dump roots live under ~/.llaminar/dumps/ and auto-create
    {
        ScopedEnvVar clear_stage("LLAMINAR_STAGE_DUMP_DIR", nullptr);
        StageDumpConfig stage_cfg;
        ASSERT_FALSE(std::filesystem::exists(stage_cfg.dump_dir));
        EXPECT_TRUE(paths::ensureDirectoryExists(stage_cfg.dump_dir));
        EXPECT_TRUE(std::filesystem::is_directory(stage_cfg.dump_dir));
        EXPECT_TRUE(isStrictlyUnder(stage_cfg.dump_dir, expected_root / "dumps"));

#if LLAMINAR_ASSERTIONS_ACTIVE
        const std::string created_verif =
            verification::createDumpDirectory("UnitTestStage", 0, "EXIT");
        ASSERT_FALSE(created_verif.empty());
        EXPECT_TRUE(isStrictlyUnder(created_verif, expected_root / "dumps" / "verification"));
        EXPECT_TRUE(std::filesystem::is_directory(created_verif + "/inputs"));
        EXPECT_TRUE(std::filesystem::is_directory(created_verif + "/outputs"));
        EXPECT_TRUE(std::filesystem::is_directory(created_verif + "/weights"));
#else
        const std::string verif_dir = paths::defaultVerificationDumpDir();
        EXPECT_TRUE(paths::ensureDirectoryExists(verif_dir));
        EXPECT_TRUE(std::filesystem::is_directory(verif_dir));
        EXPECT_TRUE(isStrictlyUnder(verif_dir, expected_root / "dumps"));
#endif
    }
}
} // namespace llaminar2
