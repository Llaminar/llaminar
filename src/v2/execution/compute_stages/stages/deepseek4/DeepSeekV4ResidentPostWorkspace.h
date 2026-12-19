/**
 * @file DeepSeekV4ResidentPostWorkspace.h
 * @brief Workspace declaration shared by the resident post-attention owner and its host contract tests.
 *
 * The resident grid borrows the canonical MoE scratch layout, not the scratch
 * declarations of GEMMs it replaced. Dense projections reuse one K32 packing
 * bank in stream/grid order. A mapped CPU ticket does not make these dense
 * outputs mapped GEMM destinations: the post program publishes the original
 * ticket itself, so no standalone CUDA floating redirect is admitted here.
 */
#pragma once

#include "execution/moe/MoEWorkspaceRequirements.h"

#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    /** @brief Physical capacities from the admitted participant graph, not launch or transport extents. */
    struct ResidentPostWorkspaceGeometry
    {
        int rows, width, intermediate, experts, topK;
        int densePackWidth; ///< Largest original packed dense operand, or zero when no projection uses K32 scratch.

        /** @return Canonical named buffers used by the post program's prepared pack and MoE owners. */
        [[nodiscard]] WorkspaceRequirements declare() const
        {
            if (rows <= 0 || width <= 0 || intermediate <= 0 || topK <= 0 || topK > experts ||
                rows > std::numeric_limits<int>::max() / topK || densePackWidth < 0 || densePackWidth % 32 ||
                (densePackWidth && rows > std::numeric_limits<int>::max() / densePackWidth))
                throw std::invalid_argument("DeepSeek-V4 resident post workspace geometry is invalid");
            // Reuse the canonical MoE workspace request needed to cold-bind
            // original grouped descriptor leases. No router Q8 weight cache:
            // this program reads the BF16 router directly.
            auto requirements = MoEWorkspaceBuffers::cudaMoE(rows, width, intermediate, experts, topK,
                MoEWorkspaceBuffers::CUDARouterGateCache::None);
            const auto dense = static_cast<std::size_t>(rows) * densePackWidth;
            MoEWorkspaceBuffers::add(requirements, GemmWorkspaceBuffers::QUANT_A, dense);
            MoEWorkspaceBuffers::add(requirements, GemmWorkspaceBuffers::SCALES_A_BLOCKWISE, dense / 32u * sizeof(float));
            return requirements;
        }
    };
}
