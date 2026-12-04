/**
 * @file DeepSeekV4PrefillWirePolicy.h
 * @brief Placement-invariant DeepSeek-V4 ExpertOverlay return ABI.
 *
 * Preserve each weighted FP32 product at its original router slot. The
 * continuation is the sole owner of the ordered fold. A fixed-point CPU
 * pre-fold changes both rounding and summation when a route migrates.
 */
#pragma once

#include "execution/moe/MoEOverlayActivationEpochABI.h"

namespace llaminar2::deepseek4
{
    /** @brief Wire contract shared by the CPU publisher and the continuation fold. */
    inline constexpr auto kPrefillReturnWire = MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
}
