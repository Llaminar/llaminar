/**
 * @file CUDAHostedDispatchTicketLaunch.inc
 * @brief Unique native launch owner for the standalone hosted-ticket transaction.
 *
 * Resident compute programs include only the leaf ABI. Keeping these global
 * entrypoints with the original launcher avoids duplicate native definitions
 * and leaves the graph accounting on the actual owner.
 */
#include "CUDAHostedDispatchTicket.cuh"
#include "backends/cuda/CUDADeferredKernelLaunch.h"

namespace llaminar2::moe_hosted_dispatch_cuda
{
    /** @brief Standalone one-CTA adapter for the original one-row transport. */
    __global__ __launch_bounds__(kHostedDispatchThreads) void publishSingleHostedDispatchTicket(
        MoEOverlayHostedDispatchPackLaunch launch)
    {
        __shared__ HostedDispatchSingleRowScratch scratch;
        publishSingleHostedDispatchRow(launch, scratch);
    }

#if CUDART_VERSION >= 13000
    /**
     * @brief Record the counted standalone ticket's original directory and choose the final payload grid.
     * @param node Retained successor whose only job is the selected hidden rows.
     * @param launch Complete original prefill ticket binding.
     */
    __global__ __launch_bounds__(kHostedDispatchThreads) void selectHostedDispatchTicketRows(
        cudaGraphDeviceNode_t node, MoEOverlayHostedDispatchPackLaunch launch)
    {
        __shared__ HostedDispatchSelectionScratch<kHostedDispatchThreads> scratch;
        buildHostedDispatchDirectory(launch, scratch);
        if (threadIdx.x == 0u)
        {
            const auto blocks = static_cast<unsigned>(launch.hidden.selected[0]);
            if (blocks && cudaGraphKernelNodeSetGridDim(node, dim3(blocks, 1u, 1u)) != cudaSuccess)
                __trap();
            if (cudaGraphKernelNodeSetEnabled(node, blocks != 0u) != cudaSuccess)
                __trap();
        }
    }

    /** @brief The submitting selector has arranged exactly one CTA for each selected hidden row. */
    __global__ __launch_bounds__(kHostedDispatchThreads) void copySelectedHostedDispatchRows(
        MoEOverlayHostedDispatchRows hidden)
    {
        const auto row = hidden.rowForCTA(blockIdx.x, gridDim.x);
        if (row < 0 || gridDim.y != 1u || gridDim.z != 1u) __trap();
        copyHostedHiddenRow(hidden, row);
    }

    /**
     * @brief Record exactly one final mutable handle for an original captured bulk dispatch.
     * @param stream Exact existing ticket producer stream.
     * @param launch Immutable graph operands; retained by the original owner.
     * @return Native declaration status; callers publish after whole-grid completion.
     */
    inline cudaError_t recordHostedDispatchTicketRows(cudaStream_t stream, MoEOverlayHostedDispatchPackLaunch launch)
    {
        cudaGraphDeviceNode_t handle{};
        void *selectArgs[]{&handle, &launch};
        void *copyArgs[]{&launch.hidden};
        cudaKernelNodeParams selector{}, copy{};
        selector.func = reinterpret_cast<void *>(selectHostedDispatchTicketRows);
        selector.blockDim = dim3(kHostedDispatchThreads);
        selector.gridDim = dim3(1u);
        selector.kernelParams = selectArgs;
        copy.func = reinterpret_cast<void *>(copySelectedHostedDispatchRows);
        copy.blockDim = dim3(kHostedDispatchThreads);
        copy.gridDim = dim3(1u); // Definition only; this node cannot submit unrevised.
        copy.kernelParams = copyArgs;
        return appendCUDADeferredKernelLaunch(stream, selector, 2u, copy);
    }
#endif
} // namespace llaminar2::moe_hosted_dispatch_cuda
