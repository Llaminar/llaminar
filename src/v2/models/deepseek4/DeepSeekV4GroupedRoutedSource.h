/** @file DeepSeekV4GroupedRoutedSource.h
 * @brief Original GGUF encodings required by the grouped routed prefill member.
 */
#pragma once
#include <array>
#include <string_view>
#include <utility>

namespace llaminar2::deepseek4
{
    inline constexpr std::array<std::pair<std::string_view, std::string_view>, 7> groupedRoutedOriginalEncodings{{
        {"hc_ffn_fn.weight", "F32"},
        {"ffn_gate_exps.weight", "MXFP4"}, {"ffn_up_exps.weight", "MXFP4"}, {"ffn_down_exps.weight", "MXFP4"},
        {"ffn_gate_shexp.weight", "BF16"}, {"ffn_up_shexp.weight", "BF16"}, {"ffn_down_shexp.weight", "BF16"},
    }};
}
