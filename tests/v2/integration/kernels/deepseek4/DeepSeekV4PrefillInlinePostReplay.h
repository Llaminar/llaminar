/** @file DeepSeekV4PrefillInlinePostReplay.h @brief Device-owned recorded shared/router replay operands. */
#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace llaminar2::test
{
    struct InlinePostReplay
    {
        const float *hidden, *bias;
        const std::uint16_t *router;
        float *rawLogits, *scores, *ids, *weights;
        const unsigned *live;
        unsigned *issued;
        unsigned capacity, hiddenWidth, experts;
        std::uint16_t *roundedPlane = nullptr;
    };

    struct PairedSharedReplay
    {
        const float *hidden;
        const std::uint16_t *gateWeight, *upWeight, *downWeight;
        float *middle, *up, *down;
        const unsigned *live;
        unsigned capacity;
    };

    /** @brief Import the production shared waves with selectable exact reference schedule. */
    cudaError_t recordPairedSharedReplay(cudaStream_t stream, PairedSharedReplay b, bool paired);

    /** @brief Exercise the production hot-shape predicate without a device. */
    bool checkPairedSharedDispatch();

    enum class InlinePostReplayMember { RoundedRouter, OriginalRouter };

    /** @brief Import selector plus one cooperative producer into a pre-bound graph. */
    cudaError_t recordInlinePostReplay(cudaStream_t stream, InlinePostReplay b, InlinePostReplayMember member);
}
