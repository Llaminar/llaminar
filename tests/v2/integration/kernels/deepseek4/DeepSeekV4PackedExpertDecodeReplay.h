/**
 * @file DeepSeekV4PackedExpertDecodeReplay.h
 * @brief Recorded M1 expert tile replay on the native CUDA backend's original device link.
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include <cuda_runtime_api.h>
#include <cstdint>

namespace llaminar2::test
{
    /** @brief One real prepared expert and its immutable fixture arena roots. */
    struct PackedExpertDecodeReplayBinding
    {
        DeviceNativeQuantisedMatrixDesc gate, up, down;
        const std::int8_t *hiddenCodes;
        const float *hiddenScales;
        std::int8_t *swigluCodes;
        float *swigluScales, *downResult;
        const float *routeWeight; ///< Device-published original weight; null denotes unweighted shared output.
        float operandLimit;
    };

    /** @brief Resolve fixture resources cold using the actual loaded entry's register and scratch residency. */
    [[nodiscard]] cudaError_t preparePackedExpertDecodeReplay(int device, const PackedExpertDecodeReplayBinding &binding, unsigned &blocks);
    /** @brief Record one cooperative fixture owner that submits neither a Gate/Up nor a Down child launch. */
    [[nodiscard]] cudaError_t recordPackedExpertDecodeReplay(cudaStream_t stream, PackedExpertDecodeReplayBinding binding, unsigned blocks);
}
