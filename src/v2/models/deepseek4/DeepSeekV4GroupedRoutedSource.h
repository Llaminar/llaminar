/** @file DeepSeekV4GroupedRoutedSource.h
 * @brief Original GGUF encodings required by the grouped routed prefill member.
 */
#pragma once
#include "DeepSeekV4BufferLayout.h"
#include <array>
#include <string_view>
#include <utility>

namespace llaminar2::deepseek4
{
    /** @brief The counted post and direct indexer use one model contract. Never admit just
     * the router when the mixer, query producer or scorer cannot consume the source geometry. */
    [[nodiscard]] constexpr bool groupedRoutedModelGeometry(const DeepSeekV4MemoryGeometry &m) noexcept
    {
        return m.hidden == 4096 && m.hc == 4 && m.experts == 256 && m.experts_used == 6 &&
            (!m.csa_layers || (m.index_heads == 64 && m.index_head_dim == 128 && m.index_topk == 512));
    }

    inline constexpr std::array<std::pair<std::string_view, std::string_view>, 7> groupedRoutedOriginalEncodings{{
        {"hc_ffn_fn.weight", "F32"},
        {"ffn_gate_exps.weight", "MXFP4"}, {"ffn_up_exps.weight", "MXFP4"}, {"ffn_down_exps.weight", "MXFP4"},
        {"ffn_gate_shexp.weight", "BF16"}, {"ffn_up_shexp.weight", "BF16"}, {"ffn_down_shexp.weight", "BF16"},
    }};
}
