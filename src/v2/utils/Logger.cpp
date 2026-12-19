/**
 * @file Logger.cpp
 * @brief Out-of-line implementation of llaminar2::Logger.
 */

#include "utils/Logger.h"
#include "utils/DebugEnv.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <system_error>

namespace llaminar2
{

    struct Logger::Impl
    {
        std::deque<std::string> recent;
        size_t max_buffer = 2048;
        std::mutex buffer_mutex;
        std::ofstream log_file;
    };

    namespace
    {
        std::string &threadDevicePrefixStorage()
        {
            static thread_local std::string *prefix = new std::string();
            return *prefix;
        }
    } // namespace

    Logger &Logger::getInstance()
    {
        static Logger *instance = new Logger();
        return *instance;
    }

    Logger::Logger()
        : current_level_(LogLevel::INFO),
          rank_(0),
          has_rank_(false),
          impl_(new Impl())
    {
        const auto &env = debugEnv();

        if (!env.logger.log_level.empty())
        {
            current_level_ = stringToLogLevel(env.logger.log_level);
        }

        if (env.logger.buffer_lines > 0)
        {
            impl_->max_buffer = static_cast<size_t>(env.logger.buffer_lines);
        }
    }

    void Logger::setThreadDevicePrefix(const std::string &prefix)
    {
        threadDevicePrefixStorage() = prefix;
    }

    void Logger::clearThreadDevicePrefix()
    {
        threadDevicePrefixStorage().clear();
    }

    const std::string &Logger::getThreadDevicePrefix()
    {
        return threadDevicePrefixStorage();
    }

    bool Logger::setLogFile(const std::string &path)
    {
        std::lock_guard<std::mutex> lk(impl_->buffer_mutex);
        if (impl_->log_file.is_open())
            impl_->log_file.close();

        try
        {
            constexpr int kMaxRotations = 10;
            std::filesystem::path p(path);
            std::string stem = p.stem().string();
            std::string ext = p.extension().string();

            auto rotated_path = [&](int n) {
                std::filesystem::path rp = p;
                rp.replace_filename(stem + "." + std::to_string(n) + ext);
                return rp;
            };

            std::error_code ec;
            std::filesystem::remove(rotated_path(kMaxRotations), ec);
            for (int i = kMaxRotations - 1; i >= 1; --i)
            {
                auto src = rotated_path(i);
                auto dst = rotated_path(i + 1);
                if (std::filesystem::exists(src, ec))
                {
                    std::filesystem::rename(src, dst, ec);
                }
            }
            if (std::filesystem::exists(p, ec))
            {
                std::filesystem::rename(p, rotated_path(1), ec);
            }
        }
        catch (...)
        {
            // Never let log rotation break logging itself.
        }

        impl_->log_file.open(path, std::ios::out | std::ios::trunc);
        return impl_->log_file.is_open();
    }

    void Logger::closeLogFile()
    {
        std::lock_guard<std::mutex> lk(impl_->buffer_mutex);
        if (impl_->log_file.is_open())
        {
            impl_->log_file.flush();
            impl_->log_file.close();
        }
    }

    void Logger::log(LogLevel level, const std::string &message, const std::string &file, int line)
    {
        if (!shouldLog(level))
        {
            return;
        }

        std::string timestamp = getCurrentTimestamp();
        std::string level_str = logLevelToString(level);
        std::string location;

        if (!file.empty() && line > 0)
        {
            size_t pos = file.find_last_of("/\\");
            std::string filename = (pos != std::string::npos) ? file.substr(pos + 1) : file;
            location = " [" + filename + ":" + std::to_string(line) + "]";
        }

        std::string full_line = "[" + timestamp + "] [" + level_str + "]";

        if (has_rank_)
        {
            full_line += " [" + std::to_string(rank_) + "]";
        }

        const std::string &device_prefix = threadDevicePrefixStorage();
        if (!device_prefix.empty())
        {
            full_line += " [" + device_prefix + "]";
        }

        full_line += location + " " + message;

        std::lock_guard<std::mutex> lk(impl_->buffer_mutex);
        impl_->recent.push_back(full_line);
        if (impl_->recent.size() > impl_->max_buffer)
            impl_->recent.pop_front();

        std::cerr << full_line << std::endl;

        if (impl_->log_file.is_open())
        {
            impl_->log_file << full_line << '\n';
        }
    }

    std::string Logger::logLevelToString(LogLevel level) const
    {
        switch (level)
        {
        case LogLevel::ERROR:
            return "ERROR";
        case LogLevel::WARN:
            return "WARN ";
        case LogLevel::INFO:
            return "INFO ";
        case LogLevel::VERBOSITY_DEBUG:
            return "DEBUG";
        case LogLevel::TRACE:
            return "TRACE";
        default:
            return "INFO ";
        }
    }

    LogLevel Logger::stringToLogLevel(const std::string &level_str) const
    {
        if (level_str == "ERROR" || level_str == "error")
            return LogLevel::ERROR;
        if (level_str == "WARN" || level_str == "warn")
            return LogLevel::WARN;
        if (level_str == "INFO" || level_str == "info")
            return LogLevel::INFO;
        if (level_str == "DEBUG" || level_str == "debug")
            return LogLevel::VERBOSITY_DEBUG;
        if (level_str == "TRACE" || level_str == "trace")
            return LogLevel::TRACE;
        return LogLevel::INFO;
    }

    std::vector<std::string> Logger::recent_lines() const
    {
        std::lock_guard<std::mutex> lk(impl_->buffer_mutex);
        return std::vector<std::string>(impl_->recent.begin(), impl_->recent.end());
    }

    std::string Logger::getCurrentTimestamp() const
    {
        auto now = std::chrono::system_clock::now();
        auto time_t = std::chrono::system_clock::to_time_t(now);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      now.time_since_epoch()) %
                  1000;

        char buf[16]; // "HH:MM:SS.mmm" = 12 chars + null
        std::tm tm_buf;
        std::strftime(buf, sizeof(buf), "%H:%M:%S", localtime_r(&time_t, &tm_buf));
        std::snprintf(buf + 8, sizeof(buf) - 8, ".%03d", static_cast<int>(ms.count()));
        return std::string(buf, 12);
    }

} // namespace llaminar2

void initializeLogging()
{
    const auto &env = ::llaminar2::debugEnv();
    if (!env.logger.log_level.empty())
    {
        ::llaminar2::Logger::getInstance().setLogLevel(
            ::llaminar2::Logger::getInstance().stringToLogLevel(env.logger.log_level));
    }
}
