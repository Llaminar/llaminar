/**
 * @file DeepSeekV4PrefillIndexQueryReplay.cu
 * @brief Test-only captured adapter for injecting original FP32 query words at the projection cut.
 *
 * The production ingress invokes the same register-owned head body. Keeping
 * this input cut outside the production DSO lets the replay supply exact edge
 * bits that a finite projection would otherwise alter (notably signed zero).
 */
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIndexQuery.cuh"
#include <cuda_runtime.h>
#include <stdexcept>

namespace llaminar2::test
{
    namespace index_query = deepseek4::cuda::counted_index_query;
    namespace
    {
        constexpr unsigned kThreads = index_query::kWarpsPerCTA * index_query::kWarp;

        __global__ __launch_bounds__(kThreads) void indexQueryProjectionCut(deepseek4::HeadNormRopeArgs a,
            unsigned heads, deepseek4::IndexerArithmetic mode)
        {
            index_query::publish(a, heads, mode);
        }
    }

    /** @brief Record one live captured projection-cut replay on the test's explicit stream. */
    cudaError_t recordDeepSeekV4IndexQueryProjectionCut(const deepseek4::HeadNormRopeArgs &a, cudaStream_t stream,
        deepseek4::IndexerArithmetic mode)
    {
        if (!stream || !index_query::admits(a) || (mode != deepseek4::IndexerArithmetic::Exact && a.headDim != 128))
            throw std::invalid_argument("invalid index-query replay binding");
        const auto heads = static_cast<unsigned>(a.extent.rows) * static_cast<unsigned>(a.heads);
        indexQueryProjectionCut<<<index_query::tiles(heads), kThreads, 0, stream>>>(a, heads, mode);
        return cudaGetLastError();
    }
}
