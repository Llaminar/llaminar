/**
 * @file TransferEnginePrefixArchiveCUDA.cpp
 * @brief CUDA-only submission of TransferEngine's prefix archive copy batch.
 *
 * Includes the CUDA runtime and never the HIP runtime, so TransferEngine.cpp can
 * be compiled with both backends enabled. One cudaMemcpyBatchAsync call per
 * batch; no retry and no per-copy alternative path after a native failure.
 */

#include "TransferEnginePrefixArchiveCUDA.h"

#include <stdexcept>
#include <string>

#ifdef HAVE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace llaminar2::detail
{
    bool prefixArchiveCopyBatchCUDACompiled() noexcept
    {
#if defined(HAVE_CUDA) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        return true;
#else
        return false;
#endif
    }

    void submitPrefixArchiveCopyBatchCUDA(std::span<void *const> destinations,
        std::span<const void *const> sources, std::span<const std::size_t> bytes, void *stream)
    {
#if defined(HAVE_CUDA) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        // The leased destinations are disjoint; all source pools remain
        // immutable until this stream has consumed the entire batch.
        cudaMemcpyAttributes attributes{};
        attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        std::size_t attributeIndex = 0;
        const auto status = cudaMemcpyBatchAsync(destinations.data(), sources.data(), bytes.data(), bytes.size(),
                                                &attributes, &attributeIndex, 1, static_cast<cudaStream_t>(stream));
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("Prefix archive copy batch failed: ") + cudaGetErrorString(status));
#else
        (void)destinations; (void)sources; (void)bytes; (void)stream;
        throw std::logic_error("CUDA prefix archive copy batching is not compiled");
#endif
    }
}
