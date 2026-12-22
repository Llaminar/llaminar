/**
 * @file TransferEnginePrefixArchiveCUDA.h
 * @brief Private CUDA runtime boundary for TransferEngine's prefix archive copy batch.
 *
 * TransferEngine.cpp is compiled with CUDA and ROCm enabled together, and the
 * CUDA and HIP runtime headers cannot coexist in one translation unit (their
 * vector types collide). The batched CUDA submission therefore lives in its own
 * CUDA-only translation unit behind ordinary C++ declarations, like
 * execution/moe/GPUExpertTransferBackend.h. TransferEngine keeps the public API,
 * the argument and stream validation and the device selection.
 */

#pragma once

#include <cstddef>
#include <span>

namespace llaminar2::detail
{
    /**
     * @brief Whether this binary contains the CUDA batched-copy submission.
     * @return True only for a CUDA build whose runtime provides cudaMemcpyBatchAsync (CUDA >= 13).
     */
    [[nodiscard]] bool prefixArchiveCopyBatchCUDACompiled() noexcept;

    /**
     * @brief Enqueue one batched device copy on an exact, already validated CUDA stream.
     *
     * The caller has selected the device, rejected capture and checked that the
     * three spans have equal, nonzero length. Sources stay immutable until the
     * stream has consumed the whole batch (stream-ordered source access).
     * @throws std::runtime_error On a native submission failure.
     * @throws std::logic_error When the batch submission is not compiled.
     */
    void submitPrefixArchiveCopyBatchCUDA(std::span<void *const> destinations,
        std::span<const void *const> sources, std::span<const std::size_t> bytes, void *stream);
}
