/**
 * @file DeepSeekV4HeadMixArithmetic.h
 * @brief Shared typed resolver for the DeepSeek-V4 terminal head-mix arithmetic.
 *
 * The family-level arithmetic contract is frozen once in DeepSeekV4Graph's
 * constructor (from the default device) and hashed into durable prefix
 * identity. The per-invocation stage arithmetic must consume that same frozen
 * value; it must never re-derive the family from unrelated predicates. M=1
 * (single-row/cold graphs) intentionally keeps the Ordinary stage selector —
 * the kernel's own M==1 branch already uses the same fixed-order body — while
 * the family hash stays at the frozen contract value.
 *
 * Ownership: when the frozen contract is M-invariant but the actual head-read
 * stage would execute on a non-CUDA device, or a CUDA stage is asked to run
 * under an Ordinary family contract, the mismatch is an ownership violation
 * and is rejected loudly instead of silently trusting two matching predicates.
 */
#pragma once

#include "execution/compute_stages/stages/PrefillProjectionArithmetic.h"
#include "backends/DeviceId.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"

#include <stdexcept>

namespace llaminar2::deepseek4
{
    /** @brief Freeze the family from the original directory before a graph owns any rows. */
    [[nodiscard]] inline PrefillProjectionArithmetic headMixSourceArithmetic(TensorType original)
    {
        switch (hopperIngressSourceEncoding(original))
        {
        case HopperIngressWeight::FP32: return PrefillProjectionArithmetic::MInvariantFixedOrder;
        case HopperIngressWeight::BF16: case HopperIngressWeight::FP16: case HopperIngressWeight::Packed:
            return PrefillProjectionArithmetic::MInvariantDecodeOperands;
        default: throw std::invalid_argument("DeepSeek-V4 terminal head-mix has no supported original weight encoding");
        }
    }

    /**
     * @brief Resolve the terminal head-mix stage arithmetic for one invocation.
     * @param family Frozen family-level contract from the graph config.
     * @param rows Physical activation rows of this head-read invocation.
     * @param device Actual execution device of this head-read stage.
     * @return MInvariantFixedOrder for M>1 under a CUDA family contract,
     * Ordinary otherwise (M=1 keeps the ordinary stage selector).
     * @throws std::invalid_argument On an ownership mismatch between the
     * frozen family contract and the actual stage device.
     */
    [[nodiscard]] inline PrefillProjectionArithmetic headMixStageArithmetic(
        PrefillProjectionArithmetic family,
        int rows,
        DeviceId device)
    {
        if (rows <= 0)
            throw std::invalid_argument("DeepSeek-V4 head-mix stage requires positive rows");
        if (rows > 1)
        {
            if (family != PrefillProjectionArithmetic::Ordinary && !device.is_cuda())
                throw std::invalid_argument(
                    "DeepSeek-V4 head-mix M-invariant family contract requires a CUDA head-read stage");
            if (family == PrefillProjectionArithmetic::Ordinary && device.is_cuda())
                throw std::invalid_argument(
                    "DeepSeek-V4 CUDA head-read stage requires the frozen M-invariant family contract");
        }
        return rows > 1 ? family : PrefillProjectionArithmetic::Ordinary;
    }
} // namespace llaminar2::deepseek4
