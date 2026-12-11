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

    enum class InlinePostReplayMember { RoundedRouter, OriginalRouter };

    /** @brief Import selector plus one cooperative producer into a pre-bound graph. */
    cudaError_t recordInlinePostReplay(cudaStream_t stream, InlinePostReplay b, InlinePostReplayMember member);
}
