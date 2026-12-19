/**
 * @file DeepSeekV4PrefillRouteFoldReplay.cu
 * @brief Capture the actual terminal commit with supplied compact Down words.
 * Separate from the backend DSO so edge FP32 patterns are not transformed
 * by the Down projection before they reach the production fold.
 */
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include <cuda_runtime.h>
#include <limits>
#include <type_traits>

// The commit header also defines unused host-only DSpark tape admission.
// Declare its existing native validator rather than importing a second TU's kernels.
namespace llaminar2::deepseek4::cuda_detail { void require(bool condition, const char *message); }
#include "kernels/cuda/deepseek4/CUDADeepSeekV4GroupedBF16Fold.cuh"

namespace llaminar2::test
{
    namespace post = deepseek4::cuda::post_attention;
    namespace
    {
        constexpr unsigned kThreads = 256;

        template<bool Vector, bool Grouped = false, bool PackedOutput = false>
        __global__ __launch_bounds__(kThreads) void terminalFoldReplay(post::PreweightedFFNCommit a,
            const int *inverse, const std::conditional_t<Grouped, std::uint16_t, float> *compact, const unsigned *live)
        {
            const unsigned rows = *live;
            // No terminal HC role at this cut, as in the two-bank fixture.
            a.trunk.output = nullptr;
            if constexpr (Grouped)
                post::commitGrouped(a, inverse, compact, rows, cooperative_groups::this_grid(), PackedOutput);
            else if constexpr (Vector)
                post::commitCompactPrefillFFN(a, inverse, compact, rows, cooperative_groups::this_grid());
            else
                post::commitCompactLocalFFN(a, inverse, compact, rows, cooperative_groups::this_grid());
        }
    }

    cudaError_t recordDeepSeekV4TerminalFold(bool vector, const unsigned *live, unsigned width, unsigned topK,
        const int *inverse, const float *compact, const float *shared, float *routed, float *combined,
        cudaStream_t stream)
    {
        if (!stream || !live || !width || !topK || topK > 16 || !inverse || !compact || !routed || !combined)
            return cudaErrorInvalidValue;
        post::PreweightedFFNCommit a{.topK = static_cast<int>(topK), .routed = routed, .shared = shared,
            .combined = combined, .trunk = {.hidden = static_cast<int>(width)}};
        void *args[]{&a, &inverse, &compact, &live};
        const void *entry = vector ? reinterpret_cast<const void *>(terminalFoldReplay<true>)
                                   : reinterpret_cast<const void *>(terminalFoldReplay<false>);
        // One CTA provides the full cooperative join contract and forces a
        // strided tile traversal even for the small replay inputs.
        return cudaLaunchCooperativeKernel(entry, 1, kThreads, args, 0, stream);
    }

    cudaError_t recordDeepSeekV4GroupedTerminalFold(const unsigned *live, const int *inverse,
        const std::uint16_t *compact, const float *shared, float *routed, float *combined, bool packedOutput, cudaStream_t stream)
    {
        if (!stream || !live || !inverse || !compact || !routed || !combined ||
            (reinterpret_cast<std::uintptr_t>(compact) & 15u) != 0u)
            return cudaErrorInvalidValue;
        post::PreweightedFFNCommit a{.topK = 6, .routed = routed, .shared = shared,
            .combined = combined, .trunk = {.hidden = 4096}};
        void *args[]{&a, &inverse, &compact, &live};
        const auto entry = packedOutput ? reinterpret_cast<const void *>(terminalFoldReplay<false,true,true>)
                                        : reinterpret_cast<const void *>(terminalFoldReplay<false,true,false>);
        return cudaLaunchCooperativeKernel(entry, 1, kThreads, args, 0, stream);
    }
}
