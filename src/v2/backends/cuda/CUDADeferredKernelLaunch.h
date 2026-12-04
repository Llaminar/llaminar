/**
 * @file CUDADeferredKernelLaunch.h
 * @brief Record device-selected CUDA work as an importable native definition.
 *
 * No source work node is updatable. The final executable binds its own fresh
 * handles. Roles with one preceding shape/position authority can use the
 * same selector without hiding their recorded definitions or underquoting
 * the native update handles.
 */
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <span>

namespace llaminar2
{
    /** @brief Execution mode preserved across native recording, import and final grid updates. */
    enum class CUDACapturedKernelGrid : std::uint8_t { Ordinary, Cooperative };

    /** @brief One original work definition in dependency and selector-argument order. */
    struct CUDACapturedKernelWork
    {
        cudaKernelNodeParams params;
        CUDACapturedKernelGrid grid = CUDACapturedKernelGrid::Ordinary;
    };

    /**
     * @brief Insert one selector and an exactly ordered serial chain of independently sized native definitions.
     * @param stream Exact stream in an owned native recording.
     * @param control Full-completion predecessor; the first `work.size()` arguments are distinct zero device handles.
     * @param control_argument_count Verified total argument count, including all handle positions.
     * @param work At least one real kernel definition, in both graph and controller ABI order.
     * @return Native recording status. No out-of-capture execution or replacement branch is permitted.
     */
    [[nodiscard]] cudaError_t appendCUDADeferredKernelChain(cudaStream_t stream,
        const cudaKernelNodeParams &control, std::size_t control_argument_count, std::span<const CUDACapturedKernelWork> work);

    /**
     * @brief Insert one unbound grid control/work pair at the exact capture frontier.
     * @param stream Exact stream participating in an owned native capture.
     * @param control Full-completion predecessor; argument zero must be a zero cudaGraphDeviceNode_t.
     * @param control_argument_count Exact count of the argument array, including the handle.
     * @param work Launch parameters with a nonzero definition grid; control replaces it before every launch.
     * @param grid Native grid semantics. A cooperative caller must already have admitted exact
     *             function residency and must bound every device-selected grid by that limit.
     * @return CUDA's construction status. No out-of-capture launch is permitted.
     */
    [[nodiscard]] cudaError_t appendCUDADeferredKernelLaunch(cudaStream_t stream,
        const cudaKernelNodeParams &control, std::size_t control_argument_count,
        const cudaKernelNodeParams &work, CUDACapturedKernelGrid grid = CUDACapturedKernelGrid::Ordinary);
}
