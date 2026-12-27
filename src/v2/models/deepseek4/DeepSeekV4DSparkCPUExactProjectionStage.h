/**
 * @file DeepSeekV4DSparkCPUExactProjectionStage.h
 * @brief Reuse the native CPU projection without widening a fixed DSpark leaf.
 *
 * Surrounding target-prefill envelopes may be larger than the packed suffix
 * or draft block. Neither execution nor scratch queries may widen this leaf.
 */
#pragma once

#include "DeepSeekV4PreparedDrafter.h"
#include "execution/compute_stages/stages/GEMMStage.h"

namespace llaminar2::deepseek4
{
/** @brief Prepared GEMM with an immutable positive operand extent. */
class DSparkCPUExactProjectionStage final : public GEMMStage
{
public:
    /**
     * @brief Retain the sidecar owning the prepared reference in this exact invocation.
     * @param params Native GEMM geometry and original prepared operands.
     * @param owner Prepared sidecar with the same participant as the operands.
     */
    DSparkCPUExactProjectionStage(Params params, std::shared_ptr<const DeepSeekV4PreparedDrafter> owner)
        : GEMMStage(rowInvariant(std::move(params))), owner_(std::move(owner)) {}

    /** @return Scratch for the exact packed rows, not the surrounding graph family's hints. */
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
    {
        const auto &p = getParams();
        return GEMMStage::getWorkspaceRequirements(p.m, p.n, p.k);
    }

private:
    /**
     * @brief Keep the arithmetic of one row at every row count.
     * @details The context of a drafter is built from prefill chunks, restored prefixes and accepted rows, and must not depend on that split.
     * Ordinary floating prefill adds in another order from 16 rows on; the grouped verifier rows use the reduction of a single row.
     */
    static Params rowInvariant(Params params)
    {
        const auto *weights = dynamic_cast<const TensorBase *>(params.B);
        const auto type = weights ? weights->native_type() : TensorType::Q8_0;
        if (params.m > 1 && (type == TensorType::BF16 || type == TensorType::FP16 || type == TensorType::FP32))
            params.force_decode_equivalent_verifier_prefill = true;
        return params;
    }

    std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_; ///< Pins the prepared projection storage.
};
} // namespace llaminar2::deepseek4
