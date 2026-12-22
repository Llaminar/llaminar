/**
 * @file CUDADeepSeekV4PrefillHCReadWarp.cuh
 * @brief Warp-owned original HC read: eight rows per resident CTA instead of one.
 *
 * Byte-identical to cuda_detail::executeHCReadRow. Lane L carries the eight
 * logical threads L, L+32, ..., L+224 of the original 256-thread CTA, each
 * with its own strided fmaf chain. The original shared-memory pairwise tree
 * (strides 128 .. 1) is replayed exactly: strides 128, 64 and 32 are register
 * pairs inside the lane, strides 16 .. 1 are warp shuffles toward lane 0.
 * Paired Hopper post uses one lane per Sinkhorn cell for HC4. Each lane
 * sums its peers in the original order; no tree reassociation is allowed.
 * Other readers keep the serial coefficient path.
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
    template<bool ParallelCoefficients = false>
    __device__ __forceinline__ void executeRow(const HCReadArgs &a, int r, WarpScratch &scratch)
    {
        const unsigned lane = threadIdx.x & 31u;
        const int hc = a.hc;
        const int width = hc * a.hidden;
        const int mixWidth = a.head ? hc : (2 + hc) * hc;
        const float *x = a.trunk + static_cast<std::size_t>(r) * width;
        float partial[kParts] = {};
        // Interleave independent square chains for complete stripes. Each
        // chain still advances in the original kThreads order.
        const int bulk = width - width % cuda_detail::kThreads;
        for (int offset = 0; offset < bulk; offset += cuda_detail::kThreads)
        {
#pragma unroll
            for (unsigned p = 0; p < kParts; ++p)
            {
                const float v = x[offset + lane + 32u * p];
                partial[p] = fmaf(v, v, partial[p]);
            }
        }
#pragma unroll
        for (unsigned p = 0; p < kParts; ++p)
        {
            const int i = bulk + static_cast<int>(lane + 32u * p);
            if (i < width) partial[p] = fmaf(x[i], x[i], partial[p]);
        }
        const float ss = originalBlockSum(partial);
        float *const pre = scratch.pre;
        if (ParallelCoefficients && hc == 4 && !a.head)
        {
            const float rs = cuda_detail::originalRMSInverse(ss, width, a.normEps);
            const float *m = a.mixes + static_cast<std::size_t>(r) * mixWidth;
            if (lane < 4u) pre[lane] = math::sigmoid(m[lane] * rs * a.scale[0] + a.base[lane]) + a.hcEps;
            if (lane >= 4u && lane < 8u)
                a.post[static_cast<std::size_t>(r)*4 + lane-4] =
                    2.0f * math::sigmoid(m[lane] * rs * a.scale[1] + a.base[lane]);
            if (lane < 16u)
            {
                constexpr unsigned cells = 0xffffu;
                const unsigned row = lane & 12u, col = lane & 3u;
                float v = m[8+lane] * rs * a.scale[2] + a.base[8+lane];
                float max = __shfl_sync(cells,v,row);
#pragma unroll
                for (unsigned k=1;k<4;++k) max = fmaxf(max,__shfl_sync(cells,v,row+k));
                v = expf(v-max);
                const auto sum = [&](float x, unsigned start, unsigned step) {
                    float acc = 0.f;
#pragma unroll
                    for (unsigned i=0;i<4;++i) acc = __fadd_rn(acc,__shfl_sync(cells,x,start+i*step));
                    return acc;
                };
                v = v / sum(v,row,1) + a.hcEps;
                v /= sum(v,col,4) + a.hcEps;
                for (int i=1;i<a.sinkhornIters;++i) {
                    v /= sum(v,row,1) + a.hcEps;
                    v /= sum(v,col,4) + a.hcEps;
                }
                a.comb[static_cast<std::size_t>(r)*16+lane] = v;
            }
        }
        else if (lane == 0u)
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
        for (int offset = 0; offset < a.hidden; offset += cuda_detail::kThreads)
        {
            // Pair independent elements; keep the stream order of each dot
            // and the update order of each hidden square accumulator.
#pragma unroll
            for (unsigned p = 0; p < kParts; p += 2)
            {
                const int d0 = offset + static_cast<int>(lane + 32u * p);
                const int d1 = d0 + 32;
                if (d0 >= a.hidden) continue;
                const bool valid1 = d1 < a.hidden;
                float y0 = 0.0f, y1 = 0.0f;
                for (int j = 0; j < hc; ++j)
                {
                    const float *stream = x + static_cast<std::size_t>(j) * a.hidden;
                    y0 = fmaf(pre[j], stream[d0], y0);
                    if (valid1) y1 = fmaf(pre[j], stream[d1], y1);
                }
                const auto store = [&](int d, float y, unsigned part) {
                    out[d] = y;
                    if (a.mixed) a.mixed[static_cast<std::size_t>(r) * a.hidden + d] = y;
                    sq[part] = fmaf(y, y, sq[part]);
                };
                store(d0, y0, p);
                if (valid1) store(d1, y1, p + 1);
            }
        }
        if (a.gain)
        {
            const float total = originalBlockSum(sq);
            const float inv = cuda_detail::originalRMSInverse(total, a.hidden, a.outputEps);
            if constexpr (ParallelCoefficients)
            {
                int d = static_cast<int>(lane);
                for (; d + 96 < a.hidden; d += 128)
                {
                    const float v0 = out[d], v1 = out[d+32], v2 = out[d+64], v3 = out[d+96];
                    const float g0 = a.gain[d], g1 = a.gain[d+32], g2 = a.gain[d+64], g3 = a.gain[d+96];
                    out[d] = (v0 * inv) * g0;
                    out[d+32] = (v1 * inv) * g1;
                    out[d+64] = (v2 * inv) * g2;
                    out[d+96] = (v3 * inv) * g3;
                }
                for (; d < a.hidden; d += 32) out[d] = (out[d] * inv) * a.gain[d];
            }
            else
                for (int d = static_cast<int>(lane); d < a.hidden; d += 32)
                    out[d] = out[d] * inv * a.gain[d];
        }
        __syncwarp(); // pre/comb reuse by this warp's next row
    }

    /** @brief Every warp of the grid owns whole rows; no CTA barrier. Caller grid-joins afterwards. */
    template<bool ParallelCoefficients = false>
    __device__ __forceinline__ void publishRows(const HCReadArgs &a, unsigned rows, Scratch &scratch)
    {
        const unsigned warp = threadIdx.x / 32u;
        for (auto row = blockIdx.x * kParts + warp; row < rows; row += gridDim.x * kParts)
            executeRow<ParallelCoefficients>(a, static_cast<int>(row), scratch.warp[warp]);
    }
}
