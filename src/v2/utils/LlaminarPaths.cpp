/**
 * @file LlaminarPaths.cpp
 * @brief Out-of-line implementation of the `~/.llaminar/` local saved-file path convention.
 */

#include "utils/LlaminarPaths.h"
#include "utils/DebugEnv.h"

#include <filesystem>
#include <vector>

#if !defined(_WIN32)
#include <pwd.h>
#include <unistd.h>
#endif

namespace llaminar2::paths
{
    namespace
    {
        std::filesystem::path resolveHomeRoot()
        {
            if (const char *override_home = DebugEnv::envValue("LLAMINAR_HOME");
                override_home && override_home[0] != '\0')
            {
                return std::filesystem::path(override_home);
            }

            if (const char *home = DebugEnv::envValue("HOME"); home && home[0] != '\0')
            {
                return std::filesystem::path(home) / ".llaminar";
            }

#if !defined(_WIN32)
            struct passwd pwd{};
            struct passwd *result = nullptr;
            std::vector<char> buf(4096);
            if (::getpwuid_r(::getuid(), &pwd, buf.data(), buf.size(), &result) == 0 &&
                result != nullptr && result->pw_dir != nullptr && result->pw_dir[0] != '\0')
            {
                return std::filesystem::path(result->pw_dir) / ".llaminar";
            }
#else
            if (const char *userprofile = DebugEnv::envValue("USERPROFILE");
                userprofile && userprofile[0] != '\0')
            {
                return std::filesystem::path(userprofile) / ".llaminar";
            }
#endif

            std::error_code ec;
            auto fallback = std::filesystem::temp_directory_path(ec);
            if (!ec && !fallback.empty())
            {
                return fallback / ".llaminar";
            }
            return std::filesystem::path(".llaminar");
        }
    } // namespace

    std::string homeDir()
    {
        return resolveHomeRoot().string();
    }

    std::string underHome(std::string_view relative_subpath)
    {
        if (relative_subpath.empty())
            return homeDir();
        return (resolveHomeRoot() / std::filesystem::path(relative_subpath)).string();
    }

    bool ensureDirectoryExists(std::string_view dir)
    {
        if (dir.empty())
            return false;
        std::error_code ec;
        const std::filesystem::path path(dir);
        if (std::filesystem::is_directory(path, ec) && !ec)
            return true;
        ec.clear();
        std::filesystem::create_directories(path, ec);
        if (ec)
            return false;
        return std::filesystem::is_directory(path, ec) && !ec;
    }

    bool ensureParentDirectoryExists(std::string_view file_path)
    {
        if (file_path.empty())
            return false;
        const std::filesystem::path parent = std::filesystem::path(file_path).parent_path();
        if (parent.empty())
            return true;
        return ensureDirectoryExists(parent.string());
    }

    std::string kvCacheDir()
    {
        return underHome("kvcache");
    }

    std::string scatteredModelsDir()
    {
        return underHome("cache/scattered");
    }

    std::string profilesDir()
    {
        return underHome("profiles");
    }

    std::string tracesDir()
    {
        return underHome("traces");
    }

    std::string dumpsDir()
    {
        return underHome("dumps");
    }

    std::string logsDir()
    {
        return underHome("logs");
    }

    std::string defaultPerfStatsJsonPath()
    {
        return underHome("profiles/perf_stats.json");
    }

    std::string defaultPerfStatsCsvPath()
    {
        return underHome("profiles/perf_stats.csv");
    }

    std::string defaultMoEEPProfileCsvPath()
    {
        return underHome("profiles/moe_ep_profile.csv");
    }

    std::string defaultMoERebalanceTracePath()
    {
        return underHome("traces/moe_rebalance_trace.jsonl");
    }

    std::string defaultSnapshotDumpDir()
    {
        return underHome("dumps/tensors");
    }

    std::string defaultStageDumpDir()
    {
        return underHome("dumps/stages");
    }

    std::string defaultVerificationDumpDir()
    {
        return underHome("dumps/verification");
    }

    std::string defaultEffectiveKVDumpDir()
    {
        return underHome("dumps/effective_kv");
    }

    std::string defaultGraphCaptureLogPath()
    {
        return underHome("logs/graph_phase3.log");
    }

    std::string defaultTimelineProbePath()
    {
        return underHome("logs/timeline_probe.txt");
    }
} // namespace llaminar2::paths
