/** @file DeepSeekV4HashRouterReplay.h
 * @brief Operands of one router phase over BF16 rows, shared by the test and its CUDA launcher.
 */
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace llaminar2::test
{
    struct HashRouterCase
    {
        const std::uint16_t *rounded, *gate; ///< [row, 4096] and [256, 4096], both BF16.
        const float *bias;                   ///< Null in a hash layer.
        const std::int32_t *hashTable;       ///< [vocabulary, 6] or null.
        int hashVocabulary;
        const std::int32_t *tokens;
        const float *imageBias; ///< Null without image rows.
        int imageBase, imageCount;
        float routeScale;
        float *logits, *ids, *weights;
    };
    /** @param general The phase for any expert count, which hash layers used before; otherwise the 256-expert router. */
    cudaError_t runDeepSeekV4HashRouter(bool general, const HashRouterCase &c, unsigned rows, cudaStream_t stream);
}
