/**
 * @file CUDADeepSeekV4PrefillIndexQuery.cuh
 * @brief Register-owned RoPE and Hadamard finish for the counted index query.
 *
 * Each warp owns one disjoint FP32 head from load through publication. The
 * ingress projection join precedes the loads. Neither compressor reads these
 * heads; the scorer observes the original completed ingress graph edge.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4Math.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include <cstddef>
#include <type_traits>

namespace llaminar2::deepseek4::cuda::counted_index_query
{
    constexpr unsigned kWarp = 32;
    constexpr unsigned kWarpsPerCTA = 8;
    constexpr unsigned kMask = 0xffffffffu;
    static_assert(kWarp == kFP4BlockSize && kMaxHeadDim == 512);

    /** @brief Match the original graph-owned index QAT binding on all packed index head widths. */
    [[nodiscard]] inline bool admits(const HeadNormRopeArgs &a) noexcept
    {
        return !a.normalize && !a.gain &&
            ((a.quant == ActivationQuant::HadamardE4M3 && a.headDim == 128) ||
             (a.quant == ActivationQuant::HadamardFP4 && a.headDim <= kMaxHeadDim && PackedIndexerKeyFormat{a.headDim}.valid()));
    }

    /** @brief CTA work count for the live head wave, independent of capacity. */
    __device__ __host__ constexpr unsigned tiles(unsigned heads)
    {
        return heads / kWarpsPerCTA + (heads % kWarpsPerCTA != 0u);
    }

    /** @brief Rounded, FTZ product at the FP32 RoPE (not Hadamard) cut. */
    __device__ __forceinline__ float ropeProduct(float a, float b)
    {
        float out;
        asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
        return out;
    }

    /** @brief Fuse the original low-channel operand with its sine/cosine. */
    __device__ __forceinline__ float ropeFma(float a, float b, float c)
    {
        float out;
        asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(out) : "f"(a), "f"(b), "f"(c));
        return out;
    }

    /** @brief One complete K32 plane. Keep the original max and FP4 rounding for
     * both the fixed-width register path and the rolled shared-memory path. */
    __device__ __forceinline__ float roundedPlane(float rotated)
    {
        const unsigned magnitude = qat::bitsOf(rotated) & 0x7fffffffu;
        // fmaxf(abs(x), max) ignores NaN. Positive IEEE magnitudes are ordered
        // integers, and the scale floor masks subnormal differences under FTZ.
        const float amax = qat::floatOf(__reduce_max_sync(kMask, magnitude <= 0x7f800000u ? magnitude : 0u));
        const int exponent = qat::fp4ScaleExponent(amax);
        const auto code = qat::encodeE2M1(qat::mulRn(rotated, qat::exp2i(-exponent)));
        return qat::mulRn(qat::decodeE2M1(code), qat::exp2i(exponent));
    }

    /** @brief Rotate adjacent lanes without changing the contracted FP32 operand.
     * Even lanes evaluate both expressions, rounding the x1 product first.
     * @param frequency Rotation frequency of this pair if the caller already has it. */
    __device__ __forceinline__ float rotatePair(const HeadNormRopeArgs &a, float x, unsigned lane,
        unsigned c0, unsigned start, int position, const float *frequency = nullptr)
    {
        const float x1 = __shfl_xor_sync(kMask, x, 1);
        float odd = 0.0f;
        if (!(lane & 1u) && c0 >= start)
        {
            const float angle = static_cast<float>(position) * (frequency ? *frequency :
                math::ropeFrequency(a.rope, static_cast<int>((c0 - start) / 2u)));
            const float c = cosf(angle), s = a.inverse ? -sinf(angle) : sinf(angle);
            odd = ropeFma(s, x, ropeProduct(c, x1));
            x = ropeFma(c, x, -ropeProduct(s, x1));
        }
        const float paired = __shfl_xor_sync(kMask, odd, 1);
        return (lane & 1u) && c0 >= start ? paired : x;
    }

    /** @brief One lane owns the same column in each plane of a warp's index head.
     *
     * The device-linked pre-sum must not inline five complete width specializations.
     * Park only the cross-plane butterflies in the retired projection slab. Each
     * thread reads only its own stores, so no join is needed between strides. The
     * final CTA join releases the slab to the compressor, including on idle warps.
     */
    struct VariableHeadBank
    {
        float plane[kMaxHeadDim / kWarp][kWarpsPerCTA * kWarp];
    };

    __device__ __forceinline__ void publishVariable(const HeadNormRopeArgs &a, unsigned heads, VariableHeadBank &bank)
    {
        const unsigned width = a.headDim, planes = width / kWarp, lane = threadIdx.x % kWarp;
        const unsigned start = width - static_cast<unsigned>(a.rope.ropeDim);
        const auto first = blockIdx.x * kWarpsPerCTA + threadIdx.x / kWarp;
        for (auto task = first; task < heads; task += gridDim.x * kWarpsPerCTA)
        {
            float *const vec = a.data + static_cast<std::size_t>(task) * width;
            const int position = a.rope.ropeDim ? a.positions[task / static_cast<unsigned>(a.heads)] : 0;
#pragma unroll 1
            for (unsigned p = 0; p < planes; ++p)
            {
                float x = vec[p * kWarp + lane];
                if ((p + 1u) * kWarp > start)
                    x = rotatePair(a, x, lane, p * kWarp + (lane & ~1u), start, position);
#pragma unroll
                for (unsigned stride = 1u; stride < kWarp; stride *= 2u)
                {
                    const float peer = __shfl_xor_sync(kMask, x, static_cast<int>(stride));
                    x = (lane & stride) ? qat::subRn(peer, x) : qat::addRn(x, peer);
                }
                bank.plane[p][threadIdx.x] = x;
            }
            for (unsigned stride = 1u; stride < planes; stride *= 2u)
                for (unsigned p = 0; p < planes; ++p)
                {
                    if (p & stride) continue;
                    const float x = bank.plane[p][threadIdx.x], y = bank.plane[p + stride][threadIdx.x];
                    bank.plane[p][threadIdx.x] = qat::addRn(x, y);
                    bank.plane[p + stride][threadIdx.x] = qat::subRn(x, y);
                }
            const float scale = qat::hadamardScale(width);
            for (unsigned p = 0; p < planes; ++p)
                vec[p * kWarp + lane] = roundedPlane(qat::mulRn(bank.plane[p][threadIdx.x], scale));
        }
        __syncthreads();
    }

    /**
     * @brief Finish one complete head; width specialization keeps every plane in registers.
     * @param frequency This lane's two rotation frequencies for a head whose last 64 channels rotate, computed once for many heads.
     */
    template<unsigned Width, class Direct = std::nullptr_t>
    __device__ __forceinline__ void publishHead(const HeadNormRopeArgs &a, unsigned task, IndexerArithmetic mode,
        const float *parked = nullptr, Direct direct = nullptr, const float *frequency = nullptr)
    {
        constexpr unsigned planes = Width / kWarp;
        const unsigned lane = threadIdx.x % kWarp;
        float *const vec = a.data + static_cast<std::size_t>(task) * Width;
        float value[planes];
#pragma unroll
        for (unsigned p = 0; p < planes; ++p) value[p] = (parked ? parked : vec)[p * kWarp + lane]; // parked tile

        if (a.rope.ropeDim > 0)
        {
            // Even-aligned suffix: XOR 1 never crosses a register plane.
            // Even lanes evaluate the original two expressions for the pair.
            const unsigned start = Width - static_cast<unsigned>(a.rope.ropeDim);
            const int position = a.positions[task / static_cast<unsigned>(a.heads)];
#pragma unroll
            for (unsigned p = 0; p < planes; ++p)
            {
                const unsigned c0 = p * kWarp + (lane & ~1u);
                if ((p + 1u) * kWarp > start)
                    value[p] = rotatePair(a, value[p], lane, c0, start, position,
                        frequency && p + 2u >= planes ? frequency + (p + 2u - planes) : nullptr);
            }
        }

        // The upper lane computes lower minus upper, never its negated
        // converse. This also preserves signed zero and explicit non-FTZ RN.
#pragma unroll
        for (unsigned p = 0; p < planes; ++p)
        {
#pragma unroll
            for (unsigned stride = 1u; stride < kWarp; stride *= 2u)
            {
                const float peer = __shfl_xor_sync(kMask, value[p], static_cast<int>(stride));
                value[p] = (lane & stride) ? qat::subRn(peer, value[p]) : qat::addRn(value[p], peer);
            }
        }
#pragma unroll
        for (unsigned stride = 1u; stride < planes; stride *= 2u)
        {
#pragma unroll
            for (unsigned p = 0; p < planes; ++p)
            {
                if (p & stride) continue;
                const float x = value[p], y = value[p + stride];
                value[p] = qat::addRn(x, y);
                value[p + stride] = qat::subRn(x, y);
            }
        }
        const float hScale = qat::hadamardScale(Width);
        if constexpr (!std::is_same_v<Direct, std::nullptr_t>)
        {
            // the caller converts the finished head (the direct-query values) to the scorer's operand image.
            float finished[planes];
#pragma unroll
            for (unsigned p = 0; p < planes; ++p) finished[p] = qat::mulRn(value[p], hScale);
            direct(finished);
        }
        else
#pragma unroll
        for (unsigned p = 0; p < planes; ++p)
        {
            const float rotated = qat::mulRn(value[p], hScale);
            // Direct Q rounds exactly once in the FP8 scorer, not first to E2M1.
            // No persistent record ever borrows this transient FP32 publication.
            if constexpr (Width == 128)
                if (mode == IndexerArithmetic::HopperDirectQuery)
                {
                    vec[p * kWarp + lane] = rotated;
                    continue;
                }
            vec[p * kWarp + lane] = roundedPlane(rotated);
        }
    }

    template<unsigned Width>
    __device__ __forceinline__ void publishHeads(const HeadNormRopeArgs &a, unsigned heads,
        IndexerArithmetic mode = IndexerArithmetic::Exact)
    {
        const auto first = blockIdx.x * kWarpsPerCTA + threadIdx.x / kWarp;
        for (auto task = first; task < heads; task += gridDim.x * kWarpsPerCTA)
            publishHead<Width>(a, task, mode);
    }

    /** @brief All admitted packed index widths; the shape is immutable across replay. */
    __device__ __forceinline__ void publish(const HeadNormRopeArgs &a, unsigned heads, IndexerArithmetic mode)
    {
        if (!heads) return;
        switch (a.headDim)
        {
            case 32: return publishHeads<32>(a, heads);
            case 64: return publishHeads<64>(a, heads);
            case 128: return publishHeads<128>(a, heads, mode);
            case 256: return publishHeads<256>(a, heads);
            case 512: return publishHeads<512>(a, heads);
        }
        __trap(); // Cold binding proves this switch is exhaustive.
    }
}
