/**
 * @file CUDADeepSeekV4PrefillHCReadWarp.cuh
 * @brief Warp-owned original HC read: eight rows per resident CTA instead of one.
 *
 * Byte-identical to cuda_detail::executeHCReadRow. Lane L carries the eight
 * logical threads L, L+32, ..., L+224 of the original 256-thread CTA, each
 * with its own strided fmaf chain. The original shared-memory pairwise tree
 * (strides 128 .. 1) is replayed exactly: strides 128, 64 and 32 are register
 * pairs inside the lane, strides 16 .. 1 are warp shuffles toward lane 0.
 * Lane 0 runs the original serial sigmoid/Sinkhorn code on warp-private
 * scratch. Rows are independent, so warps never share state.
 */
#pragma once

namespace llaminar2::deepseek4::cuda::hc_warp
{
    constexpr unsigned kParts = cuda_detail::kThreads / 32u;
    static_assert(kParts == 8u);

    /** @brief Warp-private scratch of one HC read row. */
    struct WarpScratch
    {
        float pre[4];
        float comb[16];
    };
    /** @brief One CTA's warp scratch bank. */
    struct Scratch
    {
        WarpScratch warp[kParts];
    };

    /** @return The original blockSum of the 256 logical partials held as eight per lane; valid in every lane. */
    __device__ __forceinline__ float originalBlockSum(const float (&s)[kParts])
    {
        const float a0 = __fadd_rn(s[0], s[4]), a1 = __fadd_rn(s[1], s[5]);
        const float a2 = __fadd_rn(s[2], s[6]), a3 = __fadd_rn(s[3], s[7]);
        float v = __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3));
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
            v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, stride));
        return __shfl_sync(0xffffffffu, v, 0);
    }

    /** @brief Execute the original HC read for row @p r with the calling warp. */
    __device__ __forceinline__ void executeRow(const HCReadArgs &a, int r, WarpScratch &scratch)
    {
        const unsigned lane = threadIdx.x & 31u;
        const int hc = a.hc;
        const int width = hc * a.hidden;
        const int mixWidth = a.head ? hc : (2 + hc) * hc;
        const float *x = a.trunk + static_cast<std::size_t>(r) * width;
        float partial[kParts] = {};
#pragma unroll
        for (unsigned p = 0; p < kParts; ++p)
            for (int i = static_cast<int>(lane + 32u * p); i < width; i += cuda_detail::kThreads)
                partial[p] = fmaf(x[i], x[i], partial[p]);
        const float ss = originalBlockSum(partial);
        float *const pre = scratch.pre;
        if (lane == 0u)
        {
            const float rs = cuda_detail::originalRMSInverse(ss, width, a.normEps);
            const float *m = a.mixes + static_cast<std::size_t>(r) * mixWidth;
            for (int j = 0; j < hc; ++j) pre[j] = math::sigmoid(m[j] * rs * a.scale[0] + a.base[j]) + a.hcEps;
            if (!a.head)
            {
                float *post = a.post + static_cast<std::size_t>(r) * hc;
                for (int j = 0; j < hc; ++j) post[j] = 2.0f * math::sigmoid(m[hc + j] * rs * a.scale[1] + a.base[hc + j]);
                for (int i = 0; i < hc * hc; ++i) scratch.comb[i] = m[2 * hc + i] * rs * a.scale[2] + a.base[2 * hc + i];
                math::sinkhorn(scratch.comb, hc, a.sinkhornIters, a.hcEps);
                float *dst = a.comb + static_cast<std::size_t>(r) * hc * hc;
                for (int i = 0; i < hc * hc; ++i) dst[i] = scratch.comb[i];
            }
        }
        __syncwarp();
        float *out = a.output + static_cast<std::size_t>(r) * a.hidden;
        float sq[kParts] = {};
#pragma unroll
        for (unsigned p = 0; p < kParts; ++p)
            for (int d = static_cast<int>(lane + 32u * p); d < a.hidden; d += cuda_detail::kThreads)
            {
                float y = 0.0f;
                for (int j = 0; j < hc; ++j) y = fmaf(pre[j], x[static_cast<std::size_t>(j) * a.hidden + d], y);
                out[d] = y;
                if (a.mixed) a.mixed[static_cast<std::size_t>(r) * a.hidden + d] = y;
                sq[p] = fmaf(y, y, sq[p]);
            }
        if (a.gain)
        {
            const float total = originalBlockSum(sq);
            const float inv = cuda_detail::originalRMSInverse(total, a.hidden, a.outputEps);
            for (int d = static_cast<int>(lane); d < a.hidden; d += 32) out[d] = out[d] * inv * a.gain[d];
        }
        __syncwarp(); // pre/comb reuse by this warp's next row
    }

    /** @brief Every warp of the grid owns whole rows; no CTA barrier. Caller grid-joins afterwards. */
    __device__ __forceinline__ void publishRows(const HCReadArgs &a, unsigned rows, Scratch &scratch)
    {
        const unsigned warp = threadIdx.x / 32u;
        for (auto row = blockIdx.x * kParts + warp; row < rows; row += gridDim.x * kParts)
            executeRow(a, static_cast<int>(row), scratch.warp[warp]);
    }
}
