/**
 * @file DeepSeekV41DecodeOnlyAdmission.h
 * @brief Lets tests build the DeepSeek-V4.1 decode graph on a backend whose prefill does not exist yet.
 *
 * Users are refused by ModelCapabilities. No option, file or environment variable opens this admission; only the test access class
 * can. It goes away with the refusal, once the backend can prefill.
 */
#pragma once

#include <atomic>

namespace llaminar2
{
namespace test { class DeepSeekV41DecodeOnlyScope; }

class DeepSeekV41DecodeOnlyAdmission
{
public:
    static bool open() noexcept { return open_.load(std::memory_order_relaxed); }

private:
    friend class test::DeepSeekV41DecodeOnlyScope;
    static inline std::atomic<bool> open_{false};
};
} // namespace llaminar2
