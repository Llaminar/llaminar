/**
 * @file HyperConnectionControl.h
 * @brief Exact immutable HC controls shared by schema admission and prepared-weight identity.
 *
 * Replication does not imply raw storage. The same attention and FFN namespaces
 * also contain learned mixer projections that need a prepared GEMM owner.
 */
#pragma once

#include <string_view>

namespace llaminar2
{
    /** @return The fully qualified operand after at most one canonical block prefix. */
    [[nodiscard]] constexpr std::string_view weightOperandStem(std::string_view name) noexcept
    {
        if (name.starts_with("blk."))
        {
            const auto dot = name.find('.', 4);
            if (dot != std::string_view::npos && dot > 4 && name.find_first_not_of("0123456789", 4) == dot)
                name.remove_prefix(dot + 1);
        }
        return name;
    }

    /** @brief Direct FP32 operands for the Sinkhorn mixer, distinct from its projection. */
    [[nodiscard]] constexpr bool isHyperConnectionGainStem(std::string_view stem) noexcept
    {
        return stem == "hc_attn_base.weight" || stem == "hc_attn_scale.weight" ||
               stem == "hc_ffn_base.weight" || stem == "hc_ffn_scale.weight" ||
               stem == "output_hc_base.weight" || stem == "output_hc_scale.weight";
    }

    /** @brief Wide-residual read, write and mix controls are consumed directly, not packed. */
    [[nodiscard]] constexpr bool isHyperConnectionControlStem(std::string_view stem) noexcept
    {
        return stem == "hc_head_read.weight" || stem == "hc_moe_read.weight" ||
               stem == "hc_attn_read.weight" || stem == "hc_attn_write.weight" || stem == "hc_attn_mix.weight" ||
               stem == "hc_ffn_read.weight" || stem == "hc_ffn_write.weight" || stem == "hc_ffn_mix.weight";
    }
}
