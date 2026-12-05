/**
 * @file DeepSeekV4PrefillTileReplay.h
 * @brief Native replay bridge for an explicitly addressed CUDA BK64 tile.
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include <cuda_runtime_api.h>
#include <cstdint>

namespace llaminar2::test
{
    /** @brief The original physical roots shared by standalone and resident fixture captures. */
    struct PrefillTileReplayBinding
    {
        DeviceNativeQuantisedMatrixDesc weights;
        const std::int8_t *codes;
        const float *scales;
        float *output;
        const unsigned *live;
        unsigned *issued;
        unsigned *completed;
        unsigned capacity;
    };
    /** @brief Record one device-sized reusable CTA program against its production CUDA capture owner. */
    [[nodiscard]] cudaError_t recordResidentPrefillTileReplay(cudaStream_t stream, PrefillTileReplayBinding binding);
    /** @brief Submit the original standalone tile grid for this fixture's exact live rows. */
    [[nodiscard]] cudaError_t submitOriginalPrefillTileReplay(cudaStream_t stream, PrefillTileReplayBinding binding, unsigned live);
}
