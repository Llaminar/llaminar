#pragma once
/** @file CUDADeepSeekV4SharedFP8Quantize.cuh
 * @brief Participant-local activation conversion for the shared FP8 diagnostic.
 */
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstddef>

namespace llaminar2::deepseek4::cuda::shared_fp8 {
/** @brief One warp owns each live K128 group. The caller joins the resident
 * grid before readers consume the codes and before reusing the backing. */
__device__ __forceinline__ void packActivations(const float *input, unsigned char *codes,
    float *scales, unsigned rows, unsigned width)
{
    const unsigned lane = threadIdx.x % 32u;
    const unsigned warps = blockDim.x / 32u;
    const auto count = std::size_t(rows) * (width / 128u);
    // TMA reads a full final M64 tile. Define only its padded codes; no
    // input or scale access is needed for those non-output rows.
    const auto paddedCount = ((std::size_t(rows) + 63u) / 64u * 64u) * (width / 128u);
    for (auto group = std::size_t(blockIdx.x) * warps + threadIdx.x / 32u;
         group < paddedCount; group += std::size_t(gridDim.x) * warps)
    {
        const auto offset = group * 128u;
        if (group >= count) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) codes[offset + lane + i * 32u] = 0;
            continue;
        }
        float x[4], peak = 1e-4f;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
        {
            x[i] = __bfloat162float(__float2bfloat16_rn(input[offset + lane + i * 32u]));
            peak = fmaxf(peak, fabsf(x[i]));
        }
        // Check collectively before the shuffle: fmaxf alone can hide a NaN.
        if (__any_sync(0xffffffffu, !isfinite(x[0]) || !isfinite(x[1]) ||
            !isfinite(x[2]) || !isfinite(x[3]))) __trap();
        for (unsigned step = 16; step; step /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
        // Keep quantisation boundaries independent of --prec-div.
        const unsigned bits = __float_as_uint(__fdiv_rn(peak, 448.f));
        const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
        if (!lane) scales[group] = scale;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            codes[offset + lane + i * 32u] = __nv_cvt_float_to_fp8(
                fminf(448.f, fmaxf(-448.f, __fdiv_rn(x[i], scale))), __NV_SATFINITE, __NV_E4M3);
    }
}
}
