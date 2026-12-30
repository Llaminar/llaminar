/**
 * @file ActivationQ8ProducerStage.h
 * @brief Base of stages that can write the INT8 form of their output for the projection after them.
 *
 * The rows go into the memory where the projection would quantize. Both ask the workspace for the
 * same names, so the planner gives them one buffer with room for the larger of the two.
 */
#pragma once

#include "execution/compute_stages/IWorkspaceConsumerStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/moe/MoEWorkspaceRequirements.h"
#include "kernels/common/PublishedActivationQ8.h"

#include <cstddef>
#include <stdexcept>

namespace llaminar2
{
/** @brief Who reads the published rows, and so whose memory they go to. */
enum class ActivationQ8Reader
{
    Projection, ///< The next quantized projection.
    Router,     ///< The router of a mixture-of-experts layer, and after it all its experts.
};

class ActivationQ8ProducerStage : public IWorkspaceConsumerStage
{
public:
    IWorkspaceConsumer *getKernelAsWorkspaceConsumer() override { return nullptr; }
    bool hasWorkspace() const override { return !publishes() || bound_workspace_; }

    WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override
    {
        WorkspaceRequirements needs;
        if (!publishes()) return needs;
        const std::size_t values = static_cast<std::size_t>(rows_) * columns_, blocks = values / 32;
        if (reader_ == ActivationQ8Reader::Router)
        {
            needs.buffers.push_back({MoEWorkspaceBuffers::DECODE_HIDDEN_INT8, values, 256, true});
            needs.buffers.push_back({MoEWorkspaceBuffers::DECODE_HIDDEN_SCALES, blocks * sizeof(float), 256, true});
            return needs;
        }
        needs.buffers.push_back({GemmWorkspaceBuffers::QUANT_A, values, 256, true});
        needs.buffers.push_back({GemmWorkspaceBuffers::SCALES_A_BLOCKWISE, blocks * sizeof(float), 256, true});
        needs.buffers.push_back({GemmWorkspaceBuffers::SUMS_A_BLOCKWISE, blocks * sizeof(std::int32_t), 256, true,
            WorkspaceExecutionRegime::PrefillOnly});
        return needs;
    }

protected:
    /** @brief Declare that rows x columns values are published; the geometry is fixed for the life of the stage. */
    void publishQ8(int rows, int columns, ActivationQ8Reader reader = ActivationQ8Reader::Projection)
    {
        if (rows <= 1 || columns <= 0 || columns % 32)
            throw std::invalid_argument("Only prefill rows of whole 32-value blocks are published as INT8");
        rows_ = rows;
        columns_ = columns;
        reader_ = reader;
    }
    bool publishes() const noexcept { return rows_ > 0; }
    /** @return Where the kernel writes; empty when this stage publishes nothing. */
    ActivationQ8Target q8Target() const
    {
        if (!publishes()) return {};
        if (!bound_workspace_) throw std::logic_error("A stage that publishes INT8 rows has no workspace");
        if (reader_ == ActivationQ8Reader::Router)
        {
            // Router and experts have no weights with a zero point, so nobody reads block sums.
            const ActivationQ8Target target{static_cast<std::int8_t *>(bound_workspace_->getBuffer(MoEWorkspaceBuffers::DECODE_HIDDEN_INT8)),
                static_cast<float *>(bound_workspace_->getBuffer(MoEWorkspaceBuffers::DECODE_HIDDEN_SCALES)), nullptr, rows_, columns_,
                ActivationQ8Format::Expert};
            if (!target.codes || !target.scales) throw std::logic_error("The workspace lacks the memory for the INT8 rows of a router");
            return target;
        }
        const ActivationQ8Target target{
            static_cast<std::int8_t *>(bound_workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A)),
            static_cast<float *>(bound_workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE)),
            static_cast<std::int32_t *>(bound_workspace_->getBuffer(GemmWorkspaceBuffers::SUMS_A_BLOCKWISE)), rows_, columns_};
        if (!target.codes || !target.scales || !target.sums)
            throw std::logic_error("The workspace lacks the memory for published INT8 rows");
        return target;
    }

private:
    int rows_ = 0, columns_ = 0;
    ActivationQ8Reader reader_ = ActivationQ8Reader::Projection;
};
} // namespace llaminar2
