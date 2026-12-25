/**
 * @file DeepSeekV4PrefillFloatingTileReplay.h
 * @brief Native replay bridge for the resident CUDA floating projection tile.
 */
#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace llaminar2::test
{
    /** @brief Native persistent weight encoding of one replayed projection (original CUDA bridge IDs). */
    enum class PrefillFloatingTileEncoding : std::int8_t { FP32 = -1, FP16 = 0, BF16 = 1 };

    /**
     * @brief Production delivery form of the tile. The position-major forms exist for FP32
     * weights only and name their (pass rows, lookahead) policy: (8, 2), (8, 1) and (4, 2).
     */
    enum class PrefillFloatingTileForm : std::uint8_t { WarpColumn, PositionMajor8x2, PositionMajor8x1, PositionMajor4x2 };

    /** @brief Original physical roots of one resident floating projection and its device live count. */
    struct PrefillFloatingTileReplayBinding
    {
        const float *input;    ///< FP32 activations [capacity, reduction]; rows beyond the live prefix are never read.
        const void *weights;   ///< Native weights [columns, reduction] in @ref encoding.
        float *output;         ///< FP32 destination [capacity, columns].
        const unsigned *live;  ///< Device-owned live row count in [0, capacity].
        unsigned *issued;      ///< Counts CTAs that entered the work kernel.
        unsigned *completed;   ///< Counts logical tiles retired by CTA lane zero.
        unsigned capacity;
        unsigned columns;
        unsigned reduction;
        PrefillFloatingTileEncoding encoding;
        PrefillFloatingTileForm form = PrefillFloatingTileForm::WarpColumn;
    };

    /** @brief CTAs of the replay's deliberately small resident grid; every CTA recycles its scratch. */
    inline constexpr unsigned kPrefillFloatingTileReplayCTAs = 3u;

    /** @brief Record one device-sized program whose CTAs recycle the production tile scratch. */
    [[nodiscard]] cudaError_t recordResidentPrefillFloatingTileReplay(cudaStream_t stream,
        PrefillFloatingTileReplayBinding binding);
}
