#pragma once

/**
 * @file Logger.h
 * @brief Thread-safe logging infrastructure for Llaminar V2
 * @author David Sanftenberg
 */

#include "LogLevel.h"
#include <sstream>
#include <string>
#include <vector>

namespace llaminar2
{

    /**
     * @brief Singleton logger with buffered output and file/line tracking
     *
     * Out-of-line implementation lives in `Logger.cpp` so callers do not
     * transitively parse `<chrono>`, `<filesystem>`, `<iostream>`, `<fstream>`,
     * or `DebugEnv.h` merely to log messages.
     */
    class Logger
    {
    public:
        static Logger &getInstance();

        void setLogLevel(LogLevel level)
        {
            current_level_ = level;
        }

        LogLevel getLogLevel() const
        {
            return current_level_;
        }

        /**
         * @brief Set the MPI rank for log messages
         * @param rank The MPI rank number (0-based)
         */
        void setRank(int rank)
        {
            rank_ = rank;
            has_rank_ = true;
        }

        /**
         * @brief Get the current MPI rank
         * @return The MPI rank, or -1 if not set
         */
        int getRank() const
        {
            return has_rank_ ? rank_ : -1;
        }

        /**
         * @brief Set a thread-local device prefix for log messages
         * @param prefix The device prefix (e.g., "rocm:0", "cuda:1")
         */
        static void setThreadDevicePrefix(const std::string &prefix);

        /**
         * @brief Clear the thread-local device prefix
         */
        static void clearThreadDevicePrefix();

        /**
         * @brief Get the current thread-local device prefix
         * @return The device prefix, or empty string if not set
         */
        static const std::string &getThreadDevicePrefix();

        /**
         * @brief Set a log file path to tee all log output to a file (with 10-slot rotation)
         * @param path Filesystem path for the log file
         * @return true if the file was opened successfully
         */
        bool setLogFile(const std::string &path);

        /**
         * @brief Close the log file if open
         */
        void closeLogFile();

        bool shouldLog(LogLevel level) const
        {
            return static_cast<int>(level) <= static_cast<int>(current_level_);
        }

        void log(LogLevel level, const std::string &message, const std::string &file = "", int line = 0);

        std::string logLevelToString(LogLevel level) const;

        LogLevel stringToLogLevel(const std::string &level_str) const;

        /**
         * @brief Get recent log lines for debugging
         * @return Vector of recent log messages
         */
        std::vector<std::string> recent_lines() const;

        std::string getCurrentTimestamp() const;

    private:
        struct Impl;

        Logger();

        LogLevel current_level_;
        int rank_;
        bool has_rank_;
        Impl *impl_;
    };

    /**
     * @brief RAII helper for scoped device logging
     */
    class ScopedDeviceLog
    {
    public:
        explicit ScopedDeviceLog(const std::string &device_str)
            : previous_prefix_(Logger::getThreadDevicePrefix())
        {
            Logger::setThreadDevicePrefix(device_str);
        }

        template <typename DeviceIdType>
        explicit ScopedDeviceLog(const DeviceIdType &device)
            : previous_prefix_(Logger::getThreadDevicePrefix())
        {
            Logger::setThreadDevicePrefix(device.to_string());
        }

        ~ScopedDeviceLog()
        {
            Logger::setThreadDevicePrefix(previous_prefix_);
        }

        ScopedDeviceLog(const ScopedDeviceLog &) = delete;
        ScopedDeviceLog &operator=(const ScopedDeviceLog &) = delete;
        ScopedDeviceLog(ScopedDeviceLog &&) = delete;
        ScopedDeviceLog &operator=(ScopedDeviceLog &&) = delete;

    private:
        std::string previous_prefix_;
    };

} // namespace llaminar2

// Convenience macros for logging with file/line tracking
#define LOG_ERROR(msg)                                                                                           \
    do                                                                                                           \
    {                                                                                                            \
        if (::llaminar2::Logger::getInstance().shouldLog(::llaminar2::LogLevel::ERROR))                          \
        {                                                                                                        \
            std::ostringstream oss;                                                                              \
            oss << msg;                                                                                          \
            ::llaminar2::Logger::getInstance().log(::llaminar2::LogLevel::ERROR, oss.str(), __FILE__, __LINE__); \
        }                                                                                                        \
    } while (0)

#define LOG_WARN(msg)                                                                                           \
    do                                                                                                          \
    {                                                                                                           \
        if (::llaminar2::Logger::getInstance().shouldLog(::llaminar2::LogLevel::WARN))                          \
        {                                                                                                       \
            std::ostringstream oss;                                                                             \
            oss << msg;                                                                                         \
            ::llaminar2::Logger::getInstance().log(::llaminar2::LogLevel::WARN, oss.str(), __FILE__, __LINE__); \
        }                                                                                                       \
    } while (0)

#define LOG_INFO(msg)                                                                                           \
    do                                                                                                          \
    {                                                                                                           \
        if (::llaminar2::Logger::getInstance().shouldLog(::llaminar2::LogLevel::INFO))                          \
        {                                                                                                       \
            std::ostringstream oss;                                                                             \
            oss << msg;                                                                                         \
            ::llaminar2::Logger::getInstance().log(::llaminar2::LogLevel::INFO, oss.str(), __FILE__, __LINE__); \
        }                                                                                                       \
    } while (0)

// LOG_DEBUG: Always runtime-gated in all build types. The shouldLog() check
// is branch-predicted away when log level < DEBUG, so the overhead is negligible.
// This allows LLAMINAR_LOG_LEVEL=DEBUG to work even in Release builds.
#define LOG_DEBUG(msg)                                                                                                     \
    do                                                                                                                     \
    {                                                                                                                      \
        if (::llaminar2::Logger::getInstance().shouldLog(::llaminar2::LogLevel::VERBOSITY_DEBUG))                          \
        {                                                                                                                  \
            std::ostringstream oss;                                                                                        \
            oss << msg;                                                                                                    \
            ::llaminar2::Logger::getInstance().log(::llaminar2::LogLevel::VERBOSITY_DEBUG, oss.str(), __FILE__, __LINE__); \
        }                                                                                                                  \
    } while (0)

// LOG_TRACE: Compiled out in Release/Integration (NDEBUG) builds.
#if defined(NDEBUG)

#define LOG_TRACE(msg) \
    do                 \
    {                  \
    } while (0)

#else

#define LOG_TRACE(msg)                                                                                           \
    do                                                                                                           \
    {                                                                                                            \
        if (::llaminar2::Logger::getInstance().shouldLog(::llaminar2::LogLevel::TRACE))                          \
        {                                                                                                        \
            std::ostringstream oss;                                                                              \
            oss << msg;                                                                                          \
            ::llaminar2::Logger::getInstance().log(::llaminar2::LogLevel::TRACE, oss.str(), __FILE__, __LINE__); \
        }                                                                                                        \
    } while (0)

#endif // NDEBUG

// Simple logging without location info
#define LOG(level, msg)                                               \
    do                                                                \
    {                                                                 \
        if (::llaminar2::Logger::getInstance().shouldLog(level))      \
        {                                                             \
            std::ostringstream oss;                                   \
            oss << msg;                                               \
            ::llaminar2::Logger::getInstance().log(level, oss.str()); \
        }                                                             \
    } while (0)

/**
 * @brief Initialize logging from environment variable (LLAMINAR_LOG_LEVEL)
 */
void initializeLogging();
