/**
 * @file DeepSeekV4PrefillArithmetic.h
 * @brief Typed per-topology arithmetic policies of DeepSeek-V4 counted prefill waves.
 *
 * A policy names arithmetic that differs from the original FP32 chain and is
 * certified by the real frozen-history KLD panel only for the topologies that
 * select it. The graph owner chooses it from the admitted forward topology;
 * kernels never infer it from hardware or capacity alone.
 */
#pragma once

#include <cstdint>

namespace llaminar2::deepseek4
{
    /** @brief Arithmetic of the counted prefill ingress query (Q_B) projection wave. */
    enum class PrefillQueryArithmetic : std::uint8_t
    {
        OriginalFP32,             ///< Original resident FP32 chain (hosted lane, draft, verifier, decode).
        CountedHopperFixedKDouble ///< FP64 fixed-K wide tile; device-only counted sm_90 prefill only.
    };
}
