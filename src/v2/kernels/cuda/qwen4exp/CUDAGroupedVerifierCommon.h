/**
 * @file CUDAGroupedVerifierCommon.h
 * @brief Pure-C++ host/device ABI shared by M = 1..16 CUDA Grouped Verifier megakernels.
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"

#include <cstdint>

namespace llaminar2::cuda::grouped_verifier
{
    /** @brief Maximum speculative grouped verifier rows (`max_depth = 15` -> `M <= 16`). */
    inline constexpr int kMaxVerifierRows = 16;

    /** @brief Canonical K-partition schedule inherited from serial M=1 decode. */
    struct VerifierProjection
    {
        DeviceNativeQuantisedMatrixDesc weights{};
        float *output = nullptr;      ///< [row_capacity, N] FP32 output.
        int k_partitions = 1;         ///< Exact serial M=1 K-partition count.
        int blocks_per_partition = 1; ///< ceil(blocks_per_row / k_partitions).
        bool ordered_kpar = false;    ///< True when canonical M=1 uses ascending KPAR fold.
    };
} // namespace llaminar2::cuda::grouped_verifier
