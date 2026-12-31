/**
 * @file GPUServingCodecTables.cpp
 * @brief Compute the constant tables of anchored codecs once per session.
 */
#include "execution/serving/GPUServingCodecTables.h"

#include "kernels/cpu/turboquant/TurboQuantCodebook.h"
#include "kernels/cpu/turboquant/TurboQuantContext.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace llaminar2
{
namespace
{
constexpr int kNear = 256;       ///< Positions of the first table; the second one has every 256th.
constexpr std::size_t kThresholds = 256, kCodes = 511;
} // namespace

GPUServingCodecExtents GPUServingCodecExtents::of(paged_attention::Codec codec, int context, int layers, int kv_heads, int width)
{
    GPUServingCodecExtents e;
    if (!paged_attention::isAnchored(codec)) return e;
    const std::size_t w = width;
    e.rope_low = kNear * w;
    e.rope_high = static_cast<std::size_t>((context + kNear - 1) / kNear) * w;
    if (paged_attention::isTurbo(codec))
    {
        e.rotation = static_cast<std::size_t>(layers) * kv_heads * w * w;
        e.codes = kCodes;
    }
    return e;
}

GPUServingCodecTables GPUServingCodecTables::of(paged_attention::Codec codec, int context, int layers, int kv_heads, int width, const GPUServingCodecParameters &model)
{
    GPUServingCodecTables t;
    if (!paged_attention::isAnchored(codec)) return t;
    if (model.rotary_width <= 0 || model.rotary_width > width || model.rotary_width % 2 || !(model.rope_theta > 0.0f))
        throw std::invalid_argument("anchored KV pages need the RoPE of the model");
    t.rope_pairs = model.rotary_width / 2;
    const auto fill = [&](std::vector<float> &table, int positions, int step) {
        table.resize(static_cast<std::size_t>(positions) * t.rope_pairs * 2);
        for (int p = 0; p < positions; ++p)
            for (int i = 0; i < t.rope_pairs; ++i)
            {
                const double angle = static_cast<double>(p) * step * std::pow(static_cast<double>(model.rope_theta), -2.0 * i / model.rotary_width);
                float *at = &table[(static_cast<std::size_t>(p) * t.rope_pairs + i) * 2];
                at[0] = static_cast<float>(std::cos(angle));
                at[1] = static_cast<float>(std::sin(angle));
            }
    };
    fill(t.rope_low, kNear, 1);
    fill(t.rope_high, (context + kNear - 1) / kNear, kNear);
    if (!paged_attention::isTurbo(codec)) return t;
    if (!model.turboquant || model.turboquant->head_dim() != width) throw std::invalid_argument("TurboQuant pages need the rotations of the model");
    for (int layer = 0; layer < layers; ++layer)
        for (int head = 0; head < kv_heads; ++head)
        {
            // The rotation of a head is derived twice, first for its layer: that is part of the format.
            const auto &matrix = model.turboquant->for_layer(layer).for_layer(head).rotation().matrix;
            t.rotation.insert(t.rotation.end(), matrix.begin(), matrix.end());
        }
    t.codes.resize(kCodes);
    if (codec == paged_attention::Codec::AnchoredTQ4)
    {
        std::ranges::copy(TQ4_CENTROIDS, t.codes.begin());
        std::ranges::copy(TQ4_THRESHOLDS, t.codes.begin() + kThresholds);
    }
    else
    {
        std::ranges::copy(TQ8_CENTROIDS, t.codes.begin());
        std::ranges::copy(TQ8_THRESHOLDS, t.codes.begin() + kThresholds);
    }
    return t;
}
} // namespace llaminar2
