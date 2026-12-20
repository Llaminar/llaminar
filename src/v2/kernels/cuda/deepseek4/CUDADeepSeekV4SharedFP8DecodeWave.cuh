/** @file CUDADeepSeekV4SharedFP8DecodeWave.cuh
 * @brief Live CTA assignment and ordered retirement for shared Gate/Up and Down.
 */
#pragma once
#include "CUDADeepSeekV4SharedFP8DecodeTile.cuh"
#include <cooperative_groups.h>
#include <cuda_fp8.h>
#include "kernels/cuda/moe/CUDAExpertQ8Activation.cuh"

namespace llaminar2::deepseek4::cuda::shared_fp8
{

    /** @brief Borrowed arena scratch and immutable packed planes for one live row. */
    struct DecodeWave
    {
        const float *input;
        const unsigned char *gateUpCodes, *gateUpExponents, *downCodes, *downExponents;
        unsigned char *activationCodes;
        float *activationScales;
        float *gate, *up, *output;
        float limit;
    };

    __device__ __forceinline__ void quantizeDecodeRow(const float *input, unsigned width, unsigned char *codes,
                                                      float *scales, const DecodeWave *swiglu = nullptr,
                                                      std::int8_t *hiddenCodes = nullptr, float *hiddenScales = nullptr)
    {
        const auto lane = threadIdx.x & 31u;
        const auto warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32u;
        const auto warps = gridDim.x * blockDim.x / 32u;
        for (auto group = warp; group < width / 128u; group += warps)
        {
            float x[4], peak = 1e-4f;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
            {
                const auto idx = group * 128u + lane + i * 32u;
                float value = input[idx];
                // K32 observes the original operand, not its shared BF16 rounding.
                if (hiddenCodes)
                    ::llaminar2::cuda::moe::publishExpertK32(value, hiddenCodes + idx - lane,
                                                             hiddenScales + group * 4u + i, lane);
                if (swiglu)
                {
                    const float g = swiglu->limit > 0.f ? fminf(value, swiglu->limit) : value;
                    const float up = swiglu->up[idx];
                    const float u = swiglu->limit > 0.f ? fminf(swiglu->limit, fmaxf(-swiglu->limit, up)) : up;
                    value = (g / (1.f + expf(-g))) * u;
                }
                x[i] = __bfloat162float(__float2bfloat16_rn(value));
                peak = fmaxf(peak, fabsf(x[i]));
            }
            if (__any_sync(0xffffffffu, !isfinite(x[0]) || !isfinite(x[1]) || !isfinite(x[2]) || !isfinite(x[3])))
                __trap();
            for (unsigned step = 16; step != 0; step /= 2)
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
            const auto bits = __float_as_uint(__fdiv_rn(peak, 448.f));
            const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
            // For shared SwiGLU only: all 8 groups run once on CTA0.
            // Retire every FP32 reader before any writer borrows Gate bytes.
            if (swiglu) __syncthreads();
            if (!lane) scales[group] = scale;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                codes[group * 128u + lane + i * 32u] = __nv_cvt_float_to_fp8(
                    fminf(448.f, fmaxf(-448.f, __fdiv_rn(x[i], scale))), __NV_SATFINITE, __NV_E4M3);
        }
    }

    // The FP32 plane may be +4 past a sector boundary. Both ends derive
    // exactly the same aligned span, with scales at a separate float offset.
    struct SharedDownInput
    {
        unsigned char *codes;
        float *scales;
        __device__ __forceinline__ explicit SharedDownInput(float *gate)
        {
            constexpr unsigned F = 1024, align = alignof(uint2), firstScale = F / 2;
            static_assert(align == 8 && F + align - 1 <= firstScale * sizeof(float) && firstScale + F / 128 <= F);
            const auto shift = (-reinterpret_cast<std::uintptr_t>(gate)) & (align - 1u);
            codes = reinterpret_cast<unsigned char *>(gate) + shift;
            scales = gate + firstScale;
        }
    };

    /** @brief Share the grid between route publication, HC completion and independent Gate/Up tiles. */
    template <class Route, class Bind, class Matrix>
    __device__ __forceinline__ void publishDecodeWave(Route route, Bind bind, Matrix matrix, bool four,
                                                      const DecodeWave &w, diagonal::Partials &panel,
                                                      cooperative_groups::grid_group grid)
    {
        constexpr unsigned H = 4096, F = 1024;
        // The local router needs normalized hidden but not the mixing matrix.
        // Its last consumer is the residual write after the routed Down wave.
        const unsigned reserved = min(gridDim.x - 1u, 1u + unsigned(four));
        if (!blockIdx.x) route();
        if (four && blockIdx.x == min(1u, gridDim.x - 1u)) matrix();
        if (blockIdx.x >= reserved)
            for (unsigned col = (blockIdx.x - reserved) * 8u; col < 2 * F; col += (gridDim.x - reserved) * 8u)
            {
                float *out = (col & 64u ? w.up : w.gate) + (col / 128u) * 64u + col % 64u;
                diagonal::project<H>(panel, w.activationCodes, w.activationScales, w.gateUpCodes + col * H,
                                     w.gateUpExponents + (col / 64u) * (H / 128u), out);
            }
        grid.sync();
        bind();
        const SharedDownInput live(w.gate);
        quantizeDecodeRow(w.gate, F, live.codes, live.scales, &w);
        // Bindings are local; no CTA reads the new activation before the
        // routed Gate/Up join. Release the scratch union within this CTA only.
        __syncthreads();
    }

    __device__ __forceinline__ void commitSharedDown(const DecodeWave &w, unsigned routedStripe,
                                                     diagonal::Partials &panel)
    {
        const SharedDownInput live(w.gate);
        constexpr unsigned H = 4096, F = 1024;
        // Exactly the eventual routed commit owns each shared output, even on
        // narrower grids where each CTA may own several 16-column stripes.
        for (unsigned base = blockIdx.x * routedStripe; base < H; base += gridDim.x * routedStripe)
            for (unsigned col = base; col < base + routedStripe; col += 16u)
                diagonal::project<F>(panel, live.codes, live.scales, w.downCodes + col * F,
                                     w.downExponents + (col / 128u) * (F / 128u), w.output + col);
        __syncthreads(); // Both warpgroups publish and release before any local fold.
    }
} // namespace llaminar2::deepseek4::cuda::shared_fp8
