#pragma once
/** @file DeepSeekV4SharedArithmetic.h
 * @brief Identity of shared-expert arithmetic independently of allocation.
 */
#include <cstdint>
#include <string_view>

namespace llaminar2::deepseek4 {

enum class SharedArithmetic : std::uint64_t {
    Original = 0,
    HopperFP8K128V2 = 0x4453563446503802ull,
};

inline constexpr std::string_view kHopperFP8K128V2PrefixValue = "fp8-prefill-n64-decode-n8-k128-v2";

} // namespace llaminar2::deepseek4
