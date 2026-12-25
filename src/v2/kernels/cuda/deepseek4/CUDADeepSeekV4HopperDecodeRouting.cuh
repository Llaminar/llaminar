/** @file CUDADeepSeekV4HopperDecodeRouting.cuh
 * @brief Exact four-stream collapse and two-pass score ranking for the SM90a post entry.
 *
 * CTA zero retains the trunk across the mixer join. The HC matrix is not a
 * router input: finish it alongside expert selection and shared Gate/Up.
 */
#pragma once
namespace llaminar2::deepseek4::cuda_detail
{
    // DSV4 M1 HC. Warp zero owns the exact CTA reduction tree above stride 16.
    __device__ __forceinline__ float reduce256(float v, float *s)
    {
        static_assert(kThreads == 256);
        const unsigned i = threadIdx.x;
        s[i] = v;
        __syncthreads();
        if (i < 32)
        {
            float a[4];
#pragma unroll
            for (int p = 0; p < 4; ++p)
                a[p] = __fadd_rn(s[i + 32 * p], s[i + 32 * p + 128]);
            float x = __fadd_rn(__fadd_rn(a[0], a[2]), __fadd_rn(a[1], a[3]));
#pragma unroll
            for (int d = 16; d; d >>= 1)
                x = __fadd_rn(x, __shfl_down_sync(0xffffffffu, x, d));
            if (!i) s[0] = x;
        }
        __syncthreads();
        const float out = s[0];
        __syncthreads();
        return out;
    }
    // 16 columns of each HC copy per thread, kept until the normalized weighted sum consumes them.
    struct RetainedTrunk
    {
        float x[64];
        float ss;
    };
    __device__ __forceinline__ void scanFour(const HCReadArgs &a, HCReadScratch &scratch, RetainedTrunk &row)
    {
        const int t = threadIdx.x;
        auto &x = row.x;
#pragma unroll
        for (int k = 0; k < 64; ++k)
            x[k] = a.trunk[k * 256 + t];
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 64; ++k)
            sum = fmaf(x[k], x[k], sum);
        row.ss = reduce256(sum, scratch.sum);
    }
    __device__ __forceinline__ void collapseFour(const HCReadArgs &a, HCReadScratch &scratch, const RetainedTrunk &row)
    {
        const int t = threadIdx.x;
        const auto &x = row.x;
        const float ss = row.ss;
        if (t < 4)
        {
            const float rs = originalRMSInverse(ss, 16384, a.normEps);
            scratch.pre[t] = math::sigmoid(a.mixes[t] * rs * a.scale[0] + a.base[t]) + a.hcEps;
            a.post[t] = 2.f * math::sigmoid(a.mixes[t + 4] * rs * a.scale[1] + a.base[t + 4]);
            if (!t) a.comb[0] = rs;
        }
        __syncthreads();
        float y[16];
        float sq = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k)
        {
            float z = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                z = fmaf(scratch.pre[j], x[k + j * 16], z);
            if (a.mixed) a.mixed[t + 256 * k] = z;
            y[k] = z;
            sq = fmaf(z, z, sq);
        }
        if (a.gain)
        {
            // Load every gain before the first store: a possible output alias would
            // otherwise serialize sixteen round trips while the grid waits.
            float gain[16];
#pragma unroll
            for (int k = 0; k < 16; ++k) gain[k] = a.gain[t + k * 256];
            const float inv = originalRMSInverse(reduce256(sq, scratch.sum), 4096, a.outputEps);
#pragma unroll
            for (int k = 0; k < 16; ++k) a.output[t + k * 256] = y[k] * inv * gain[k];
        }
        else
        {
#pragma unroll
            for (int k = 0; k < 16; ++k)
                a.output[t + k * 256] = y[k];
        }
    }
    // Follow the read publication. The 4x4 comb matrix is consumed only at the subsequent HC write.
    __device__ __forceinline__ void finishFour(const HCReadArgs &a)
    {
        const int lane = threadIdx.x;
        if (lane >= 16) return;
        constexpr unsigned mask = 0xffffu;
        const float rs = a.comb[0];
        __syncwarp(mask);
        const int row = lane & 12, col = lane & 3;
        float v = a.mixes[8 + lane] * rs * a.scale[2] + a.base[8 + lane];
        float maximum = __shfl_sync(mask, v, row);
#pragma unroll
        for (int k = 1; k < 4; ++k)
            maximum = fmaxf(maximum, __shfl_sync(mask, v, row + k));
        v = expf(v - maximum);
        const auto sum = [&](float x, int base, int stride) {
            float value = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                value = __fadd_rn(value, __shfl_sync(mask, x, base + k * stride));
            return value;
        };
        v = v / sum(v, row, 1) + a.hcEps;
        v /= sum(v, col, 4) + a.hcEps;
        for (int it = 1; it < a.sinkhornIters; ++it)
        {
            v /= sum(v, row, 1) + a.hcEps;
            v /= sum(v, col, 4) + a.hcEps;
        }
        a.comb[lane] = v;
    }

}
namespace llaminar2::deepseek4::cuda::post_attention::decode256
{
    /** Numeric ordering for warp integer reductions. Both signs of zero tie. */
    __device__ __forceinline__ unsigned ordered(float x)
    {
        unsigned bits = __float_as_uint(x == 0.f ? 0.f : x);
        return bits ^ ((int(bits) >> 31) | 0x80000000u);
    }

    struct Team
    {
        unsigned ids[48], key[48], pick[6];
        float value[256], top, total;
    };
    // A discarded entry already has six strictly earlier neighbors in its
    // warp under the score-descending, ID-ascending total order. Only 48
    // candidates can therefore ever affect the second (CTA-wide) tournament.
    __device__ __forceinline__ void choose(Team &s, unsigned key)
    {
        constexpr unsigned full = 0xffffffffu;
        const unsigned t = threadIdx.x, lane = t & 31u, warp = t >> 5u;
#pragma unroll
        for (int i = 0; i < 6; ++i)
        {
            const unsigned best = __reduce_max_sync(full, key);
            const unsigned owner = unsigned(__ffs(__ballot_sync(full, key == best)) - 1);
            if (lane == owner)
            {
                s.key[warp * 6 + i] = best;
                s.ids[warp * 6 + i] = t;
                key = 0u;
            }
        }
        __syncthreads();
        if (!warp)
        {
            unsigned a = s.key[lane], b = lane < 16 ? s.key[lane + 32] : 0u;
            const unsigned ia = s.ids[lane], ib = lane < 16 ? s.ids[lane + 32] : 256u;
#pragma unroll
            for (int i = 0; i < 6; ++i)
            {
                const unsigned best = __reduce_max_sync(full, max(a, b));
                const unsigned winner = __reduce_min_sync(full, min(a == best ? ia : 256u, b == best ? ib : 256u));
                if (lane == unsigned(i)) s.pick[i] = winner;
                if (ia == winner) a = 0u;
                if (ib == winner) b = 0u;
            }
        }
        __syncthreads();
    }
    /** @brief Preserve both score rankings, ID tie breaks and the original 256-lane softmax tree. */
    __device__ __forceinline__ void selectTeam(const ScoredPostAttentionRoutes &a, Team &s)
    {
        const unsigned t = threadIdx.x;
        const auto &p = a.selection;
        const int token = p.imageBias ? p.tokens[0] : -1;
        const float *bias =
            p.imageBias && token >= p.imageBase && token < p.imageBase + p.imageCount ? p.imageBias : p.bias;
        const float x = a.logits[t];
        const float score = sqrtf(x > 20.f ? x : log1pf(expf(x)));
        choose(s, ordered(score + bias[t]));
        bool keep = false;
#pragma unroll
        for (int i = 0; i < 6; ++i)
            keep |= s.pick[i] == t;
        const float v = keep ? logf(score) : -1.e30f;
        // Re-run the exact second ranking even when a selected score has
        // underflowed below the finite mask and a masked expert can win.
        choose(s, ordered(v));
        if (s.pick[0] == t) s.top = v;
        __syncthreads();
        const float value = expf(v - s.top);
        s.value[t] = value;
        __syncthreads();
        if (t < 32)
        {
            const float lo = (s.value[t] + s.value[t + 128]) + (s.value[t + 64] + s.value[t + 192]);
            const float hi = (s.value[t + 32] + s.value[t + 160]) + (s.value[t + 96] + s.value[t + 224]);
            float sum = lo + hi;
#pragma unroll
            for (int d = 16; d; d >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum, d);
            if (!t) s.total = sum;
        }
        __syncthreads();
        a.logits[t] = s.value[t] = s.total > 0 ? value / s.total : 0.f;
        __syncthreads();
        if (t < 6)
        {
            float denom = 0.f;
#pragma unroll
            for (int k = 0; k < 6; ++k)
                denom += s.value[s.pick[k]];
            const unsigned id = s.pick[t];
            const float own = s.value[id];
            a.ids[t] = float(id);
            a.weights[t] = __fmul_rn(denom > 0 ? own / denom : own, a.routeScale);
        }
    }

}
