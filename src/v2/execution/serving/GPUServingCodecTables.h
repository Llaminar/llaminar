/**
 * @file GPUServingCodecTables.h
 * @brief Constant tables that attention over anchored pages reads: RoPE, and rotations and codes of TurboQuant.
 */
#pragma once

#include "kernels/common/PagedAttentionGeometry.h"

#include <cstddef>
#include <vector>

namespace llaminar2
{
class TurboQuantContext;

/** @brief What the model knows about its keys and values. */
struct GPUServingCodecParameters
{
    float rope_theta = 10000.0f;
    int rotary_width = 0;                          ///< Coordinates of a head that RoPE turns; the first ones.
    const TurboQuantContext *turboquant = nullptr; ///< The context of the ring; needed for tq4 and tq8.
};
/** @brief Extents in floats. The planner prices them before the model exists. */
struct GPUServingCodecExtents
{
    std::size_t rope_low = 0, rope_high = 0, rotation = 0, codes = 0;
    static GPUServingCodecExtents of(paged_attention::Codec codec, int context, int layers, int kv_heads, int width);
};
/** @brief The tables on the host, until they are uploaded. Unused ones are empty. */
struct GPUServingCodecTables
{
    std::vector<float> rope_low, rope_high; ///< (cos, sin) of positions below 256, and of multiples of 256.
    int rope_pairs = 0;
    std::vector<float> rotation;            ///< layers x KV heads x width x width.
    std::vector<float> codes;               ///< Centroids, then thresholds from float 256 on.
    /** @throws std::invalid_argument for a codec whose parameters are missing. */
    static GPUServingCodecTables of(paged_attention::Codec codec, int context, int layers, int kv_heads, int width, const GPUServingCodecParameters &model);
};
} // namespace llaminar2
