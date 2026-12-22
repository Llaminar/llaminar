#pragma once
#include "CUDADeepSeekV4SharedFP8Maps.h"

namespace llaminar2::deepseek4::cuda::shared_fp8 {
struct Wave {
    TileMaps gateUp, down;
    const unsigned char *gateUpWeightScales, *downWeightScales;
    unsigned char *codes;
    float *scales;
    const float *input;
    float *gate, *up, *output;
    float limit;
    unsigned capacity; ///< Admitted tile-aligned descriptor height.
};

/** @brief Bind immutable descriptors and existing post operands before capture. */
inline Wave bindWave(WeightPlaneView gateUp, WeightPlaneView down, BoundActivationBank bank,
    unsigned capacity, const float *input, float *gate, float *up, float *output, float limit)
{
    using G = ::llaminar2::deepseek4::SharedFP8Geometry;
    if (!input || !gate || !up || !output)
        throw std::invalid_argument("DeepSeek-V4 shared FP8 missing post operand");
    requireWeightPlane(gateUp, G::pairedGateUpPlane());
    requireWeightPlane(down, G::weightPlane(G::hidden, G::intermediate));
    bank = bindRetiredActivationBank(bank.codes, bank.scales, capacity);
    return {bindTileMaps(bank.codes.data(), gateUp.codes.data(), capacity, 2 * G::intermediate, G::hidden),
        bindTileMaps(bank.codes.data(), down.codes.data(), capacity, G::hidden, G::intermediate),
        gateUp.scales.data(), down.scales.data(), bank.codes.data(), bank.scales.data(),
        input, gate, up, output, limit, capacity};
}

}
