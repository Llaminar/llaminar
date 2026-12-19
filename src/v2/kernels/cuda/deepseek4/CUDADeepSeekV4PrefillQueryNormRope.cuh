/**
 * @file CUDADeepSeekV4PrefillQueryNormRope.cuh
 * @brief Participant-local query head finish for the counted prefill ingress.
 * Remaps the original 256 logical reduction lanes to eight chains per warp
 * lane. No scratch, different reduction order, or separate launch is needed.
 */
#pragma once

namespace llaminar2::deepseek4::cuda::counted_query
{
    constexpr unsigned kWarpsPerCTA = cuda_detail::kThreads / 32u;
    static_assert(kWarpsPerCTA == 8u);

    /** @brief The counted query operand has no activation-quantization edge. */
    [[nodiscard]] inline bool admits(const HeadNormRopeArgs &a) noexcept
    {
        return a.normalize && a.quant == ActivationQuant::None && !a.gain;
    }

    /** @brief Single-read finish for a 512-coordinate head with a 64-coordinate rotary tail.
     * @details Preserve the eight logical chains and their tree, then pass the
     * original tail words to the same rotary pair owners using warp shuffles.
     */
    __device__ __forceinline__ void publishHead512Rotary64(const HeadNormRopeArgs &a, unsigned task)
    {
        const unsigned lane = threadIdx.x & 31u;
        auto *vec = a.data + static_cast<std::size_t>(task) * 512u;
        float sums[8]{}, raw[16];
#pragma unroll
        for (unsigned p = 0; p < 8; ++p)
        {
            raw[p] = vec[lane + 32 * p];
            raw[p + 8] = vec[lane + 32 * (p + 8)];
            sums[p] = fmaf(raw[p], raw[p], 0.f);
            sums[p] = fmaf(raw[p + 8], raw[p + 8], sums[p]);
        }
        const float even = __fadd_rn(__fadd_rn(sums[0], sums[4]), __fadd_rn(sums[2], sums[6]));
        const float odd = __fadd_rn(__fadd_rn(sums[1], sums[5]), __fadd_rn(sums[3], sums[7]));
        float total = __fadd_rn(even, odd);
#pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1)
            total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, shift));
        const float inv = cuda_detail::originalRMSInverse(
            __shfl_sync(0xffffffffu, total, 0), 512, a.eps);
#pragma unroll
        for (unsigned p = 0; p < 14; ++p) vec[lane + 32 * p] = __fmul_rn(raw[p], inv);
        const unsigned from = (2 * lane) & 31u;
        const float ea = __shfl_sync(0xffffffffu, raw[14], from);
        const float eb = __shfl_sync(0xffffffffu, raw[15], from);
        const float oa = __shfl_sync(0xffffffffu, raw[14], from + 1);
        const float ob = __shfl_sync(0xffffffffu, raw[15], from + 1);
        const float x0 = __fmul_rn(lane < 16 ? ea : eb, inv);
        const float x1 = __fmul_rn(lane < 16 ? oa : ob, inv);
        const float angle = static_cast<float>(a.positions[task / static_cast<unsigned>(a.heads)]) *
            math::ropeFrequency(a.rope, lane);
        const float c = cosf(angle), s = a.inverse ? -sinf(angle) : sinf(angle);
        vec[448 + 2 * lane] = x0 * c - x1 * s;
        // Match the published odd coordinate's measured contraction order.
        vec[449 + 2 * lane] = __fmaf_rn(x0, s, __fmul_rn(x1, c));
        __syncwarp();
    }

    /**
     * @brief Finish an original RMS+RoPE query head with one warp in the ingress grid.
     * @details Logical thread L+32*p consumes the original head coordinates in
     * stride-256 order with explicit fmaf. The first three tree levels are
     * register pairs, followed by the original RN levels 16..1 via shuffles.
     * Warp-order scaled stores are visible before their paired rotary reads.
     * All lanes execute both joins for every live head; different heads own
     * disjoint FP32 ranges of the original query tensor.
     */
    __device__ __forceinline__ void publishHead(const HeadNormRopeArgs &a, unsigned task)
    {
        const unsigned lane = threadIdx.x & 31u;
        float *const vec = a.data + static_cast<std::size_t>(task) * a.headDim;
        float sum[kWarpsPerCTA]{};
#pragma unroll
        for (unsigned p = 0; p < kWarpsPerCTA; ++p)
            for (int d = static_cast<int>(lane + 32u * p); d < a.headDim; d += cuda_detail::kThreads)
                sum[p] = fmaf(vec[d], vec[d], sum[p]);
        const float even = __fadd_rn(__fadd_rn(sum[0], sum[4]), __fadd_rn(sum[2], sum[6]));
        const float odd = __fadd_rn(__fadd_rn(sum[1], sum[5]), __fadd_rn(sum[3], sum[7]));
        float total = __fadd_rn(even, odd);
#pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1)
            total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, shift));
        const float inv = cuda_detail::originalRMSInverse(__shfl_sync(0xffffffffu, total, 0), a.headDim, a.eps);
        for (int d = static_cast<int>(lane); d < a.headDim; d += 32)
            vec[d] *= inv;
        __syncwarp();
        if (a.rope.ropeDim > 0)
        {
            float *const tail = vec + (a.headDim - a.rope.ropeDim);
            const int position = a.positions[task / static_cast<unsigned>(a.heads)];
            for (int pair = static_cast<int>(lane); pair < a.rope.ropeDim / 2; pair += 32)
            {
                const float angle = static_cast<float>(position) * math::ropeFrequency(a.rope, pair);
                const float c = cosf(angle), s = a.inverse ? -sinf(angle) : sinf(angle);
                const float x0 = tail[2 * pair], x1 = tail[2 * pair + 1];
                tail[2 * pair] = x0 * c - x1 * s;
                tail[2 * pair + 1] = x0 * s + x1 * c;
            }
        }
        __syncwarp();
    }
}
