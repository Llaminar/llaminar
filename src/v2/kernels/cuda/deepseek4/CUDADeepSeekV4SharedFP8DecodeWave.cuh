#pragma once
#include "CUDADeepSeekV4SharedFP8DecodeTile.cuh"
#include <cooperative_groups.h>
#include <cuda_fp8.h>

namespace llaminar2::deepseek4::cuda::shared_fp8 {

/** @brief Borrowed arena scratch and immutable packed planes for one live row. */
struct DecodeWave {
    const float *input;
    const unsigned char *gateUpCodes, *gateUpExponents, *downCodes, *downExponents;
    unsigned char *activationCodes;
    float *activationScales;
    float *gate, *up, *output;
    float limit;
};

__device__ __forceinline__ void quantizeDecodeRow(const float *input, unsigned width,
    unsigned char *codes, float *scales)
{
    const auto lane = threadIdx.x & 31u;
    const auto warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32u;
    const auto warps = gridDim.x * blockDim.x / 32u;
    for (auto group = warp; group < width / 128u; group += warps) {
        float x[4], peak = 1e-4f;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            x[i] = __bfloat162float(__float2bfloat16_rn(input[group * 128u + lane + i * 32u]));
            peak = fmaxf(peak, fabsf(x[i]));
        }
        if (__any_sync(0xffffffffu, !isfinite(x[0]) || !isfinite(x[1]) ||
            !isfinite(x[2]) || !isfinite(x[3]))) __trap();
        for (unsigned step = 16; step != 0; step /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
        const auto bits = __float_as_uint(__fdiv_rn(peak, 448.f));
        const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
        if (!lane) scales[group] = scale;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            codes[group * 128u + lane + i * 32u] = __nv_cvt_float_to_fp8(
                fminf(448.f, fmaxf(-448.f, __fdiv_rn(x[i], scale))), __NV_SATFINITE, __NV_E4M3);
    }
}

__device__ __forceinline__ void publishDecodeWave(const DecodeWave &w, cooperative_groups::grid_group grid)
{
    constexpr unsigned H = 4096, F = 1024;
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned threads = gridDim.x * blockDim.x;
    __shared__ ResidentB8 banks[2];
    // The second warpgroup publishes 16 ordered K128 partials for eight
    // columns without overlaying either live WGMMA operand bank.
    __shared__ float gateUpPartials[16 * 8];
    const unsigned group = 128;
    auto project = [&](const unsigned char *weights, const unsigned char *scales, unsigned k, float *out) {
        projectResident8(banks[threadIdx.x / 128], w.activationCodes, w.activationScales, weights, scales, k, out);
    };
    quantizeDecodeRow(w.input, H, w.activationCodes, w.activationScales);
    grid.sync();
    for (unsigned col = blockIdx.x * 8u; col < 2 * F; col += gridDim.x * 8u) {
        float *out = (col & 64u ? w.up : w.gate) + (col / 128u) * 64u + col % 64u;
        projectSplitGateUp(banks, gateUpPartials, w.activationCodes, w.activationScales,
            w.gateUpCodes + col * H, w.gateUpExponents + (col / 64u) * (H / 128u), out);
    }
    grid.sync();
    for (unsigned i = thread; i < F; i += threads) {
        const float gate = w.gate[i];
        const float g = w.limit > 0.f ? fminf(gate, w.limit) : gate;
        const float u = w.limit > 0.f ? fminf(w.limit, fmaxf(-w.limit, w.up[i])) : w.up[i];
        w.gate[i] = __bfloat162float(__float2bfloat16_rn((g / (1.f + expf(-g))) * u));
    }
    grid.sync();
    quantizeDecodeRow(w.gate, F, w.activationCodes, w.activationScales);
    grid.sync();
    for (unsigned col = (thread / group) * 8u; col < H; col += (threads / group) * 8u)
        project(w.downCodes + col * F,
            w.downExponents + (col / 128u) * (F / 128u), F, w.output + col);
    grid.sync();
}

} // namespace llaminar2::deepseek4::cuda::shared_fp8
