/**
 * @file Q8ResidualCorrectionWorkspace.cpp
 * @brief Host-only workspace requirements for the native two-term Q8 path.
 *
 * Keep workspace policy and descriptor layout out of the header shared with
 * device programs. Buffer names, alignment and allocation ownership are unchanged.
 */
#include "Q8ResidualCorrection.h"
#include "execution/local_execution/device/WorkspaceDescriptor.h"

namespace llaminar2
{
    WorkspaceRequirements gpuQ8ResidualCorrectionAdditionalWorkspaceRequirements(int m, int n, int k)
    {
        validateQ8ResidualCorrectionGeometry(m, n, k);
        const auto values = static_cast<std::size_t>(m) * k;
        WorkspaceRequirements result;
        result.buffers.push_back({kGPUProjectionResidualQ8, values, 256, true});
        result.buffers.push_back({kGPUProjectionResidualQ8Scales, values / 32 * sizeof(float), 256, true});
        return result;
    }

    WorkspaceRequirements gpuQ8ResidualCorrectionWorkspaceRequirements(int m, int n, int k)
    {
        const auto additional = gpuQ8ResidualCorrectionAdditionalWorkspaceRequirements(m, n, k);
        WorkspaceRequirements result;
        result.buffers.push_back({kGPUProjectionPrimaryQ8, additional.buffers[0].size_bytes, 256, true});
        result.buffers.push_back(additional.buffers[0]);
        result.buffers.push_back({kGPUProjectionPrimaryQ8Scales, additional.buffers[1].size_bytes, 256, true});
        result.buffers.push_back(additional.buffers[1]);
        return result;
    }
}
