/**
 * @file DeepSeekV4DSparkCPUExactProjectionStage.h
 * @brief Reuse the native CPU projection without widening a fixed DSpark leaf.
 *
 * Surrounding target-prefill envelopes may be larger than the packed suffix
 * or draft block. Neither execution nor scratch queries may widen this leaf.
 */
#pragma once

#include "DeepSeekV4DSparkPreparedSidecar.h"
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
    DSparkCPUExactProjectionStage(Params params, std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> owner)
        : GEMMStage(params), owner_(std::move(owner)) {}

    /** @return Scratch for the exact packed rows, not the surrounding graph family's hints. */
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
    {
        const auto &p = getParams();
        return GEMMStage::getWorkspaceRequirements(p.m, p.n, p.k);
    }

private:
    std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> owner_; ///< Pins the prepared projection storage.
};
} // namespace llaminar2::deepseek4
