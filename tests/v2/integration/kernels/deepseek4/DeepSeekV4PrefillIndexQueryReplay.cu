/**
 * @file DeepSeekV4PrefillIndexQueryReplay.cu
 * @brief Test-only captured adapter for injecting original FP32 query words at the projection cut.
 *
 * The production ingress invokes the same register-owned head body. Keeping
 * this input cut outside the production DSO lets the replay supply exact edge
 * bits that a finite projection would otherwise alter (notably signed zero).
 */
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIndexQuery.cuh"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include <cuda_runtime.h>
#include <stdexcept>

namespace llaminar2::test
{
    namespace index_query = deepseek4::cuda::counted_index_query;
    namespace
    {
        constexpr unsigned kThreads = index_query::kWarpsPerCTA * index_query::kWarp;

        /** @brief Feed completed Hadamard words to the actual persistent key writer. */
        __global__ void indexKeyCut(const float *heads, std::uint8_t *keys)
        {
            using namespace deepseek4;
            __shared__ int unused[4];
            constexpr PackedIndexerKeyFormat format{128, IndexerStorage::HopperE4M3};
            cuda_detail::packIndexerShared(format, heads + 128 * blockIdx.x, unused,
                keys + format.entryBytes() * blockIdx.x);
        }

        __global__ __launch_bounds__(kThreads) void variableIndexQueryCut(deepseek4::HeadNormRopeArgs a, unsigned heads)
        {
            __shared__ index_query::VariableHeadBank bank;
            index_query::publishVariable(a, heads, bank);
        }

        __global__ __launch_bounds__(kThreads) void indexQueryProjectionCut(deepseek4::HeadNormRopeArgs a,
            unsigned heads, deepseek4::IndexerArithmetic mode)
        {
            index_query::publish(a, heads, mode);
        }
    }

    cudaError_t recordDeepSeekV4IndexKeyCut(const float *heads, unsigned count, std::uint8_t *keys, cudaStream_t stream)
    {
        if (!stream || !count || !heads || !keys) throw std::invalid_argument("invalid key cut");
        indexKeyCut<<<count, kThreads, 0, stream>>>(heads, keys);
        return cudaGetLastError();
    }

    /** @brief Force warp reuse across successive heads and a partial final CTA. */
    cudaError_t recordDeepSeekV4VariableIndexQueryCut(const deepseek4::HeadNormRopeArgs &a, cudaStream_t stream)
    {
        if (!stream || !index_query::admits(a) || a.quant != deepseek4::ActivationQuant::HadamardFP4)
            throw std::invalid_argument("invalid variable index-query replay binding");
        const auto heads = static_cast<unsigned>(a.extent.rows) * static_cast<unsigned>(a.heads);
        const auto tiles = index_query::tiles(heads);
        variableIndexQueryCut<<<tiles < 2u ? tiles : 2u, kThreads, 0, stream>>>(a, heads);
        return cudaGetLastError();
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
