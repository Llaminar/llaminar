/**
 * @file DeepSeekV4DSparkCPUWorkspace.h
 * @brief Cold metadata declaration for a paired CPU participant's native workspace.
 *
 * All requirements belong to the existing invocation-scoped CPU projection
 * ABI and typed grouped MoE roots. The original workspace family binds the
 * same addresses to serial participants; this declaration does not allocate,
 * hold a lease, estimate from free memory, or own a second workspace manager.
 */
#pragma once

#include "backends/CPUExecutionGeometry.h"
#include "backends/DeviceId.h"
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "kernels/common/MoEProjectionNumericalContract.h"
#include "tensors/TensorType.h"

#include <memory>
#include <vector>

namespace llaminar2
{
class ModelLoader;
class PlanningTensorIndex;
struct ModelMemoryProfile;

namespace deepseek4
{
/** @brief Immutable source identity of one ordinary/DSpark serial CPU workspace family. */
class DSparkCPUWorkspacePlan final
{
public:
    /**
     * @brief Resolve the exact draft GEMM and grouped storage inputs from the sealed active pair.
     * @param loader Original model loader owning the authenticated distinct draft directory.
     * @param target Source index already retained by the original target memory planner.
     * @param targetWidth Maximum retained exact target rows, including the anchor.
     * @param device Original single CPU NUMA participant.
     * @param context Admitted context of the original target arena/cache.
     * @return Immutable requirements source; this exact object participates in workspace quote identity.
     */
    [[nodiscard]] static std::shared_ptr<const DSparkCPUWorkspacePlan> declare(ModelLoader &loader,
        std::shared_ptr<const PlanningTensorIndex> target, int targetWidth, DeviceId device, int context);

    /** @brief Reject foreign original source, allocator or admitted horizon before pricing or reuse. */
    void requireOriginal(const ModelMemoryProfile &profile, DeviceId device, int context) const;

    /** @return Largest retained positive grouped target/accepted-context leaf, including its initial condition. */
    [[nodiscard]] int targetWidth() const noexcept { return target_width_; }

    /**
     * @brief Quote native context FC plus per-stage KV projections for one exact positive row extent.
     * @param rows The actual retained suffix/accepted rows of this alternative, never the source prompt capacity.
     * @param workers Admitted participant workshare size, not the planning host's thread count.
     * @param execution Published CPU cache/ISA contract of that participant.
     */
    [[nodiscard]] WorkspaceRequirements contextRequirements(int rows, int workers, CPUExecutionGeometry execution) const;

    /**
     * @brief Quote the fixed native block, including shared/routed transforms and original vocabulary head.
     * @param workers Admitted participant workshare size.
     * @param execution Published CPU cache/ISA contract of that participant.
     */
    [[nodiscard]] WorkspaceRequirements draftRequirements(int workers, CPUExecutionGeometry execution) const;

    /** @return Number of original capture rows retained from the largest admitted prefill invocation. */
    [[nodiscard]] int prefillSuffixRows(int prefill_rows) const;

private:
    /** @brief Ready CPU source-native prepared matrix, independent of file tensor strides or weights. */
    struct Projection
    {
        TensorType format;
        int n, k;
        CPUProjectionNumericalPolicy arithmetic;
        int rows_per_row = 1; ///< Matrix rows per logical row; NextN projects every residual stream.
    };
    /** @brief Actual draft invocation geometry before the canonical named requirements are merged. */
    struct Invocation
    {
        Projection projection;
        int rows;
        int swiglu_rows; ///< Nonzero only for a down stage's independently sized transform.
    };

    /** @brief Construct a sealed metadata recipe for the already checked single CPU owner. */
    DSparkCPUWorkspacePlan(std::shared_ptr<const PlanningTensorIndex> target, DeviceId device,
        int context, int width, int window, int block, int hidden, int intermediate, int experts, int top_k,
        std::vector<Projection> context_projections, std::vector<Invocation> draft_projections);

    /** @return Backend-owned scratch names and exact native extents for one prepared projection. */
    [[nodiscard]] static WorkspaceRequirements projectionRequirements(const Projection &projection,
        int rows, int workers, CPUExecutionGeometry execution);

    std::shared_ptr<const PlanningTensorIndex> target_;
    DeviceId device_;
    int context_, target_width_, window_, block_, hidden_, intermediate_, experts_, top_k_;
    std::vector<Projection> context_projections_;
    std::vector<Invocation> draft_projections_;
};
} // namespace deepseek4
} // namespace llaminar2
