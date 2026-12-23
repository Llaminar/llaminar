/** @file CUDADeepSeekV4PreSumDevice.cuh
 * @brief Device leaves of the Hopper one-row attention cut, included after the original operand types.
 *
 * The phase owners alias a single CTA slab only after a cooperative join. The
 * original 256-leaf reduction tree is invariant under warp redistribution.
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
    // Mix and the original RMS numerator share the same visible trunk, not an arithmetic dependency.
    // A last CTA folds the numerator in parallel and lends one word to each independent read consumer.
    __device__ __forceinline__ void ingressRMS(const HCReadArgs &a, HCReadScratch &scratch)
    {
        float partial = 0.f;
#pragma unroll 8
        for (int k = 0; k < 64; ++k)
        {
            const float x = a.trunk[threadIdx.x + 256 * k];
            partial = fmaf(x, x, partial);
        }
        const float ss = reduce256(partial, scratch.sum);
        if (!threadIdx.x)
        {
            const float inv = originalRMSInverse(ss, 16384, a.normEps);
            a.post[0] = inv;
            a.comb[0] = inv;
        }
    }
    __device__ __forceinline__ void ingressRead(const HCReadArgs &a, HCReadScratch &scratch)
    {
        const int t = threadIdx.x;
        if (t < 4)
        {
            const float rs = __shfl_sync(15u, !t ? a.post[0] : 0.f, 0);
            scratch.pre[t] = math::sigmoid(a.mixes[t] * rs * a.scale[0] + a.base[t]) + a.hcEps;
            a.post[t] = 2.f * math::sigmoid(a.mixes[t + 4] * rs * a.scale[1] + a.base[t + 4]);
        }
        __syncthreads();
        float sq = 0.f, hidden[16];
#pragma unroll
        for (int k = 0; k < 16; ++k)
        {
            const int col = t + k * 256;
            const float *x = a.trunk + col;
            const float x0 = x[0], x1 = x[4096], x2 = x[8192], x3 = x[12288];
            float z = fmaf(scratch.pre[0], x0, 0.f);
            z = fmaf(scratch.pre[1], x1, z);
            z = fmaf(scratch.pre[2], x2, z);
            z = fmaf(scratch.pre[3], x3, z);
            hidden[k] = z;
            sq = fmaf(z, z, sq);
        }
        // The output may alias the gain as far as the compiler knows. Loading each
        // gain after the previous store costs sixteen dependent memory round trips
        // while the whole grid waits. Issue them together, behind the RMS fold.
        float gain[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) gain[k] = a.gain[t + k * 256];
        const float inv = originalRMSInverse(reduce256(sq, scratch.sum), 4096, a.outputEps);
#pragma unroll
        for (int k = 0; k < 16; ++k) a.output[t + k * 256] = hidden[k] * inv * gain[k];
    }

}
namespace llaminar2::deepseek4::cuda::bottleneck_lookahead
{
    // A logical 256-thread tree is projected onto 32 threads holding four pairs
    // of adjacent leaves. Each virtual leaf accumulates k,k+256,... as before.
    // Reduction 128/64 is private. The five 32..2 steps exchange both parities
    // separately before lane zero executes stride 1. No cross-warp scratch.
    template <unsigned K>
    __device__ __forceinline__ void twinColumn(const float *row, const unsigned short *weights, float *output,
                                               unsigned col)
    {
        static_assert(K == 1024 || K == 4096);
        const unsigned lane = threadIdx.x & 31u;
        const auto *w = weights + static_cast<std::size_t>(col) * K;
        float even[4] = {}, odd[4] = {};
        // FP32 and BF16 bindings promise only natural alignment. Both forms
        // use the identical leaf and tree, including views with front guards.
        const bool packed =
            !(reinterpret_cast<std::uintptr_t>(row) & 7u) && !(reinterpret_cast<std::uintptr_t>(w) & 3u);
        // A round trip to memory takes far longer than its arithmetic. Sixteen steps in flight keep the SM's
        // miss path busy; four left the wave waiting although HBM had bandwidth to spare.
        if (packed)
        {
#pragma unroll 1
            for (unsigned base = 2 * lane; base < K; base += 1024)
            {
                unsigned word[16];
                float a[16], b[16];
#pragma unroll
                for (unsigned j = 0; j < 16; ++j)
                {
                    const unsigned k = base + 64 * j;
                    asm volatile("ld.global.u32 %0,[%1];" : "=r"(word[j]) : "l"(w + k));
                    asm volatile("ld.global.v2.f32 {%0,%1},[%2];" : "=f"(a[j]), "=f"(b[j]) : "l"(row + k));
                }
#pragma unroll
                for (unsigned j = 0; j < 16; ++j)
                {
                    even[j & 3u] += a[j] * __uint_as_float(word[j] << 16);
                    odd[j & 3u] += b[j] * __uint_as_float(word[j] & 0xffff0000u);
                }
            }
        }
        else
        {
#pragma unroll 1
            for (unsigned base = 2 * lane; base < K; base += 256)
            {
#pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                {
                    const unsigned k = base + 64 * j;
                    even[j] += row[k] * __uint_as_float(unsigned(w[k]) << 16);
                    odd[j] += row[k + 1] * __uint_as_float(unsigned(w[k + 1]) << 16);
                }
            }
        }
        float lo = (even[0] + even[2]) + (even[1] + even[3]);
        float hi = (odd[0] + odd[2]) + (odd[1] + odd[3]);
#pragma unroll
        for (int d = 16; d; d >>= 1)
        {
            lo += __shfl_down_sync(0xffffffffu, lo, d);
            hi += __shfl_down_sync(0xffffffffu, hi, d);
        }
        if (!lane) output[col] = lo + hi;
    }

    template <class Wave>
    __device__ __forceinline__ void projectColumns(const Wave &wave, unsigned firstCTA, unsigned ctas)
    {
        constexpr unsigned C = 1024, warps = 8;
        if (wave.packedBlocks || !ctas) __trap();
        const unsigned first = (blockIdx.x - firstCTA) * warps + (threadIdx.x >> 5);
        const unsigned stride = ctas * warps;
        unsigned offset = 0;
        for (unsigned j = 0; j < wave.count; ++j)
        {
            const auto &p = wave.projections[j];
            if (p.kind != llaminar2::cuda::retained_projection::DecodeKind::BF16 || p.reduction != C) __trap();
            const auto *weights = static_cast<const unsigned short *>(p.floatingWeights);
            for (unsigned col = (first + stride - offset % stride) % stride; col < static_cast<unsigned>(p.columns);
                 col += stride)
            {
                twinColumn<C>(wave.input, weights, p.output, col);
            }
            offset += p.columns;
        }
    }
}

namespace llaminar2::deepseek4::cuda
{
    namespace
    {
        union PreSumOutputScratch {
            float pairs[16][128];
            cuda_detail::RawRingPackScratch raw;
        };
        // Pair adjacent Wo-A projections in one warp. Adjacent columns share a
        // group (1024 even) so the 128 FP32 reads and address calculations per
        // lane serve both original K32 recurrences. Preserve every FMA and fold.
        __device__ __forceinline__ void projectPairsA(const DecodeOutputArgs &args)
        {
            const auto &a = args.a;
            const auto *w = static_cast<const std::uint16_t *>(a.weight);
            if (!(reinterpret_cast<std::uintptr_t>(a.input) & 7u) && !(reinterpret_cast<std::uintptr_t>(w) & 3u))
            {
                // Half a warp per column, two adjacent chains per thread: the same 32 ordered chains and the same
                // fold with half the load instructions and sixteen steps in flight.
                // Reuse the lane value of the other phases: a second mask of the thread index stays live across the
                // whole kernel and costs the window entry its last register.
                const unsigned lane = threadIdx.x & 31u, slot = lane & 15u;
                for (unsigned tile = blockIdx.x; tile < unsigned(a.groups) * 64; tile += gridDim.x)
                {
                    const unsigned col = 16u * tile + (threadIdx.x >> 4);
                    const auto *x = reinterpret_cast<const float2 *>(a.input + (col >> 10) * 4096) + slot;
                    const auto *b = reinterpret_cast<const unsigned *>(w + col * 4096) + slot;
                    float low = 0.f, high = 0.f;
#pragma unroll 1
                    for (unsigned step = 0; step < 128; step += 16)
                    {
                        unsigned word[16];
                        float2 act[16];
#pragma unroll
                        for (unsigned k = 0; k < 16; ++k)
                        {
                            word[k] = b[(step + k) * 16];
                            act[k] = x[(step + k) * 16];
                        }
#pragma unroll
                        for (unsigned k = 0; k < 16; ++k)
                        {
                            low = fmaf(__uint_as_float(word[k] << 16), act[k].x, low);
                            high = fmaf(__uint_as_float(word[k] & 0xffff0000u), act[k].y, high);
                        }
                    }
#pragma unroll
                    for (int d = 8; d; d >>= 1)
                    {
                        low += __shfl_down_sync(0xffffffffu, low, d);
                        high += __shfl_down_sync(0xffffffffu, high, d);
                    }
                    if (!slot) a.output[col] = low + high;
                }
                return;
            }
            const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
            for (unsigned tile = blockIdx.x; tile < unsigned(a.groups) * 64; tile += gridDim.x)
            {
                const unsigned col = 16u * tile + 2u * warp;
                const float *x = a.input + (col >> 10) * 4096;
                const auto *b = w + col * 4096;
                float left = 0.f, right = 0.f;
#pragma unroll 8
                for (unsigned i = lane; i < 4096; i += 32)
                {
                    const float act = x[i];
                    left = fmaf(math::bf16ToFloat(b[i]), act, left);
                    right = fmaf(math::bf16ToFloat(b[i + 4096]), act, right);
                }
                left = cuda_detail::warpSum(left);
                right = cuda_detail::warpSum(right);
                if (!lane)
                {
                    a.output[col] = left;
                    a.output[col + 1] = right;
                }
            }
        }

        // 16 outputs per CTA: 256 tiles instead of 512, one round with a
        // three-resident H100 grid. Two original 256-leaf trees per warp, and
        // one join before consuming both halves. Never assume vector alignment.
        __device__ __forceinline__ void projectFan16(const DecodeOutputArgs &args, float (&pairs)[16][128])
        {
            const unsigned t = threadIdx.x, leaf = t & 127u, halfBase = (t >> 7) * 8;
            const auto *w = static_cast<const std::uint16_t *>(args.floatingWeights);
            const auto *x = args.a.output;
            const unsigned reduction = unsigned(args.a.groups) * 1024u;
            const bool wide = !(reinterpret_cast<std::uintptr_t>(x) & 7u) && !(reinterpret_cast<std::uintptr_t>(w) & 3u);
            for (unsigned tile = blockIdx.x; tile < 256; tile += gridDim.x)
            {
                const unsigned epoch = args.openSum(tile * 16);
                if (wide)
                {
                    // Four columns and two adjacent leaves per thread instead of eight columns and one leaf: the same
                    // 256-leaf trees from half the load instructions, two steps in flight.
                    const unsigned leaves = (t & 63u) * 2u, part = (t >> 6) * 4u;
                    float low[4][2] = {}, high[4][2] = {};
#pragma unroll 1
                    for (unsigned base = leaves; base < reduction; base += 512)
                    {
                        float2 a[2], b[2];
                        unsigned p[2][4], q[2][4];
#pragma unroll
                        for (unsigned u = 0; u < 2; ++u)
                        {
                            const unsigned at = base + 256 * u;
                            a[u] = *reinterpret_cast<const float2 *>(x + at);
                            b[u] = *reinterpret_cast<const float2 *>(x + at + 128u);
#pragma unroll
                            for (unsigned j = 0; j < 4; ++j)
                            {
                                const auto *column = w + (tile * 16 + part + j) * reduction + at;
                                p[u][j] = *reinterpret_cast<const unsigned *>(column);
                                q[u][j] = *reinterpret_cast<const unsigned *>(column + 128u);
                            }
                        }
#pragma unroll
                        for (unsigned u = 0; u < 2; ++u)
#pragma unroll
                            for (unsigned j = 0; j < 4; ++j)
                            {
                                low[j][0] = fmaf(a[u].x, __uint_as_float(p[u][j] << 16), low[j][0]);
                                low[j][1] = fmaf(a[u].y, __uint_as_float(p[u][j] & 0xffff0000u), low[j][1]);
                                high[j][0] = fmaf(b[u].x, __uint_as_float(q[u][j] << 16), high[j][0]);
                                high[j][1] = fmaf(b[u].y, __uint_as_float(q[u][j] & 0xffff0000u), high[j][1]);
                            }
                    }
#pragma unroll
                    for (unsigned j = 0; j < 4; ++j)
#pragma unroll
                        for (unsigned k = 0; k < 2; ++k)
                            pairs[part + j][leaves + k] = low[j][k] + high[j][k];
                }
                else
                {
                    float low[8] = {}, high[8] = {};
#pragma unroll 1
                    for (unsigned base = leaf; base < reduction; base += 256)
                    {
                        const float a = x[base], b = x[base + 128u];
#pragma unroll
                        for (unsigned j = 0; j < 8; ++j)
                        {
                            const unsigned i = (tile * 16 + halfBase + j) * reduction + base;
                            low[j] = fmaf(a, math::bf16ToFloat(w[i]), low[j]);
                            high[j] = fmaf(b, math::bf16ToFloat(w[i + 128u]), high[j]);
                        }
                    }
#pragma unroll
                    for (unsigned j = 0; j < 8; ++j)
                        pairs[halfBase + j][leaf] = low[j] + high[j];
                }
                __syncthreads();
                const unsigned lane = t & 31u;
#pragma unroll
                for (unsigned h = 0; h < 2; ++h)
                {
                    const unsigned col = (t >> 5) + 8 * h;
                    const float *row = pairs[col] + lane;
                    float sum = (row[0] + row[64]) + (row[32] + row[96]);
#pragma unroll
                    for (int stride = 16; stride; stride >>= 1)
                        sum += __shfl_down_sync(0xffffffffu, sum, stride);
                    if (!lane) args.publish(tile * 16 + col, sum, epoch);
                }
                if (tile + gridDim.x < 256 || (args.raw.ring && blockIdx.x == gridDim.x - 1u)) __syncthreads();
            }
        }

    }
}
namespace llaminar2::deepseek4::cuda_detail::pre_sum
{
#if defined(DSV4_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    __device__ __forceinline__ unsigned packedKVPair(unsigned short pair, float scale)
    {
        unsigned halves;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(pair));
        const auto lo = static_cast<unsigned short>(halves), hi = static_cast<unsigned short>(halves >> 16);
        float a, b;
        asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(lo));
        asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(hi));
        return (__float_as_uint(qat::mulRn(a, scale)) >> 16) | (__float_as_uint(qat::mulRn(b, scale)) & 0xffff0000u);
    }
    template <class Args>
    __device__ __forceinline__ void mergeHalfHead(const Args &a, ResidentSparseDecodeRow row, unsigned tile)
    {
        constexpr int stride = 16 * (512 + 2);
        const int h = tile / 2, si = h % 16, d = (tile & 1u) * 256 + threadIdx.x;
        const float *base = a.partial + static_cast<std::size_t>(h / 16) * kDeepSeekV4SparseAttentionChunks * stride;
        float m = -FLT_MAX;
#pragma unroll
        for (int c = 0; c < kDeepSeekV4SparseAttentionChunks; ++c)
            if (c < row.activeChunks) m = fmaxf(m, base[c * stride + si]);
        float denom = 0.f, value = 0.f;
#pragma unroll
        for (int c = 0; c < kDeepSeekV4SparseAttentionChunks; ++c)
        {
            if (c < row.activeChunks)
            {
                const float *p = base + c * stride;
                const float e = expf(p[si] - m);
                denom += p[16 + si] * e;
                value += p[32 + si * 512 + d] * e;
            }
        }
        value /= denom;
        if (d >= 448)
        {
            // Rotary starts at a warp boundary. Recover the exact even/odd
            // order of the adjacent pair before the original FP32 expression.
            const float mate = __shfl_xor_sync(0xffffffffu, value, 1);
            const float x0 = (d & 1) ? mate : value, x1 = (d & 1) ? value : mate;
            const float angle = static_cast<float>(row.position) * math::ropeFrequency(a.rope, (d - 448) / 2);
            const float c = cosf(angle), s = -sinf(angle);
            const float y0 = x0 * c - x1 * s, y1 = x0 * s + x1 * c;
            value = (d & 1) ? y1 : y0;
        }
        a.output[static_cast<std::size_t>(h) * 512 + d] = value;
    }
#endif
    // Head fragments grow by 12288 words per (possibly partial) 16-head
    // tile. The first 2304 words hold independent index codes and scales.
    // The four 8224-word PV stripes per group cover both, even at 8 heads.
    static constexpr unsigned kQueryCodes = 0, kQueryScales = 64 * 32, kFragments = kQueryScales + 64 * 4;
    static_assert(kFragments + 8 * 1536 <= 4 * 16 * 514);
    static_assert(kQueryScales + 64 <= 16 * 514);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    /** @brief Save one post-QAT query head as four exact integer blocks.
     * Each of the first four warps owns a K32 block. Its lane zero publishes
     * the basis as bits, not as a rounded scale. This is the same query
     * decomposition as stageIndexerIntegerQuery, amortized across all keys.
     */
    __device__ __forceinline__ void packIntegerHead(const float *query, float *partial, unsigned head)
    {
        static_assert(kQueryScales + 64 * 4 <= 16 * 514);
        if (threadIdx.x >= 128) return;
        const unsigned block = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const float v = query[threadIdx.x];
        const int basis = qat::indexerQueryBasis(
            static_cast<int>(__reduce_max_sync(0xffffffffu, static_cast<unsigned>(qat::indexerExponentClass(v)))));
        int integer = 0;
        if (!qat::indexerQueryInteger(v, basis, integer)) invalidDeviceState();
        const unsigned byte = static_cast<unsigned>(integer) & 255u;
        const unsigned pair = byte | (__shfl_down_sync(0xffffffffu, byte, 1) << 8);
        const unsigned word = pair | (__shfl_down_sync(0xffffffffu, pair, 2) << 16);
        if (!(lane & 3u)) partial[kQueryCodes + head * 32 + threadIdx.x / 4] = __uint_as_float(word);
        if (!lane) partial[kQueryScales + head * 4 + block] = __int_as_float(basis);
    }

    /** @brief Two warps per 16-head group, eight keys per warp. Each lane
     * retains just four dot accumulators instead of four panels of four.
     * The final 16 owners consume complete dots in original head order.
     */
    struct IntegerScores
    {
        float dots[64][16];
    };
    __device__ __forceinline__ void scoreInteger16(const IndexerTopKArgs &i, const float *partial, unsigned visible,
                                                   unsigned first, IntegerScores &s)
    {
        constexpr PackedIndexerKeyFormat format{128, IndexerStorage::MXFP4};
        static_assert(format.scaleCount() == 4 && format.entryBytes() == 68);
        const unsigned tid = threadIdx.x, warp = tid >> 5, g = (tid >> 2) & 7u, t = tid & 3u;
        const unsigned head = (warp >> 1) * 16 + g, panel = (warp & 1u) * 8;
        const unsigned key = first + panel + g, col = panel + 2 * t;
        float dot[4] = {};
#pragma unroll 1
        for (unsigned b = 0; b < 4; ++b)
        {
            const float *a = partial + kQueryCodes + 32 * head + b * 8 + t;
            const std::uint32_t af[4] = {__float_as_uint(a[0]), __float_as_uint(a[256]), __float_as_uint(a[4]),
                                         __float_as_uint(a[260])};
            std::uint32_t lo = 0, hi = 0;
            if (key < visible)
            {
                const auto *p = i.pool + std::size_t(key) * format.entryBytes() + b * 16 + 2 * t;
                lo = e2m1TwiceX4(*reinterpret_cast<const std::uint16_t *>(p));
                hi = e2m1TwiceX4(*reinterpret_cast<const std::uint16_t *>(p + 8));
            }
            int c[4] = {};
            mmaS8(c, af, lo, hi);
            const float *bases = partial + kQueryScales + head * 4 + b;
#pragma unroll
            for (unsigned j = 0; j < 2; ++j)
            {
                const unsigned k = first + col + j;
                const float scale =
                    k < visible
                        ? qat::exp2i(static_cast<int>(
                                         i.pool[std::size_t(k) * format.entryBytes() + format.scaleOffset() + b]) -
                                     127)
                        : 0.f;
                dot[j] = qat::fmaRn(qat::indexerBlockValue(c[j], __float_as_int(bases[0])), scale, dot[j]);
                dot[j + 2] = qat::fmaRn(qat::indexerBlockValue(c[j + 2], __float_as_int(bases[32])), scale, dot[j + 2]);
            }
        }
        s.dots[head][col] = dot[0];
        s.dots[head][col + 1] = dot[1];
        s.dots[head + 8][col] = dot[2];
        s.dots[head + 8][col + 1] = dot[3];
        __syncthreads();
        if (tid < 16 && first + tid < visible)
        {
            float score = 0.f;
#pragma unroll 4
            for (unsigned h = 0; h < 64; ++h)
                score = qat::indexerAccumulate(score, s.dots[h][tid], i.weights[h], i.weightScale);
            i.scores[first + tid] = score;
        }
    }
#endif
    struct Score32
    {
        float dots[64][32];
    };
    __device__ __forceinline__ void score32(const IndexerTopKArgs &i, const float *partial, unsigned visible,
                                            unsigned first, Score32 &s)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        // Four groups of sixteen heads, two warps per group. Original ordered
        // K32 E4M3 chain; final score still a single ascending FP32 recurrence.
        const unsigned tid = threadIdx.x, warp = tid >> 5, g = (tid >> 2) & 7u, t = tid & 3u;
        const unsigned head = (warp >> 1) * 16 + g;
        const float *q = partial + kQueryCodes + head * 32;
        const float *scales = partial + kQueryScales;
#pragma unroll
        for (unsigned tile = 0; tile < 2; ++tile)
        {
            const unsigned base = (warp & 1) * 16 + tile * 8;
            const unsigned id = first + base + g;
            float dot[4] = {};
#pragma unroll
            for (unsigned b = 0; b < 4; ++b)
            {
                const float *row = q + b * 8 + t;
                const unsigned af[4] = {__float_as_uint(row[0]), __float_as_uint(row[256]), __float_as_uint(row[4]),
                                        __float_as_uint(row[260])};
                unsigned b0 = 0, b1 = 0;
                if (id < visible)
                {
                    const auto *kb =
                        reinterpret_cast<const unsigned *>(i.pool + std::size_t(id) * 132 + 32 * b + 4 * t);
                    b0 = kb[0];
                    b1 = kb[4];
                }
                asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(dot[0]), "+f"(dot[1]), "+f"(dot[2]), "+f"(dot[3])
                    : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(b0), "r"(b1));
            }
#pragma unroll
            for (unsigned j = 0; j < 2; ++j)
            {
                const unsigned col = base + t * 2 + j, key = first + col;
                const float k =
                    key < visible ? *reinterpret_cast<const float *>(i.pool + std::size_t(key) * 132 + 128) : 0.f;
                s.dots[head][col] = dot[j] * (k * scales[head]);
                s.dots[head + 8][col] = dot[2 + j] * (k * scales[head + 8]);
            }
        }
        __syncthreads();
        if (tid < 32 && first + tid < visible)
        {
            float score = 0.f;
#pragma unroll 16
            for (unsigned h = 0; h < 64; ++h)
                score = qat::indexerAccumulate(score, s.dots[h][tid], i.weights[h], i.weightScale);
            i.scores[first + tid] = score;
        }
#else
        invalidDeviceState();
#endif
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    template <class Args, class Rows>
    __device__ __forceinline__ void readPreSumKeys(const Args &a, int slot, Rows &rows)
    {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int offset = 8 * (lane & 7), d = 64 * warp + offset;
#pragma unroll 1
        for (int k = 0; k < 4; ++k)
        {
            const int j = k * 4 + (lane >> 3);
            const int id = __shfl_sync(0xffffffffu, slot, j);
            uint4 v = {};
            if (id == INT_MAX)
            {
                unsigned a0[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    a0[i] = unsigned(exactKeyBF16(a.chunkKV[d + 2 * i], true)) |
                            (unsigned(exactKeyBF16(a.chunkKV[d + 2 * i + 1], true)) << 16);
                v = make_uint4(a0[0], a0[1], a0[2], a0[3]);
            }
            else if (id != INT_MIN)
            {
                {
                    const auto *e = id < 0 ? a.rawRing + static_cast<std::size_t>(~id) * 584
                                           : a.pool + static_cast<std::size_t>(id) * 584;
                    if (warp == 7)
                    {
                        const unsigned *w = reinterpret_cast<const unsigned *>(e + 448 + 2 * offset);
                        v = make_uint4(w[0], w[1], w[2], w[3]);
                    }
                    else
                    {
                        const auto *w = reinterpret_cast<const unsigned *>(e + d);
                        const float scale = __uint_as_float(unsigned(e[576 + warp]) << 23);
                        v = make_uint4(packedKVPair(w[0], scale), packedKVPair(w[0] >> 16, scale),
                                       packedKVPair(w[1], scale), packedKVPair(w[1] >> 16, scale));
                    }
                }
            }
            *reinterpret_cast<uint4 *>(rows[j] + offset) = v;
        }
    }
    __device__ __forceinline__ unsigned stripTid()
    {
        unsigned t;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
        return t;
    }
    struct StripPlan
    {
        int raw, live, tiles, per, groups;
        unsigned qk, pv;
        __device__ StripPlan(const SparseAttentionArgs &a, int pos, int chunks, int g) : groups(g)
        {
            raw = min(128, pos + 1);
            const int avail = a.access == CompressedAccess::None
                                  ? 0
                                  : (a.access == CompressedAccess::Selected ? (pos + 1) / 4 : (pos + 1) / 128);
            const bool selected = a.access == CompressedAccess::Selected;
            live = raw + (selected ? min(a.topK, avail) : avail);
            tiles = (live + 15) / 16;
            per = (raw + (selected ? a.topK : avail) + 63) / 64;
            qk = tiles * g;
            pv = 8 * chunks * g;
        }
        __device__ int slot(const SparseAttentionArgs &a, int pos, int idx) const
        {
            if (idx >= live) return INT_MIN;
            if (idx < raw) return idx == raw - 1 ? INT_MAX : ~((pos + 1 - raw + idx) & 127);
            if (a.access != CompressedAccess::Selected) return idx - raw;
            const int chosen = a.selected[idx - raw];
            if (chosen < 0 || chosen >= (a.access == CompressedAccess::Selected ? (pos + 1) / 4 : (pos + 1) / 128))
                invalidDeviceState();
            return chosen;
        }
    };
    /** @brief Tile-major QK scratch in unpublished attention and Wo-A.
     * Each key tile consumes exactly heads*16 words. 32 full tiles fit in
     * the attention view, 8 more in the low-rank view. The final head group
     * can have just eight rows: no public padding and no cross-bank accesses.
     */
    struct QKWave
    {
        float *attention;
        float *lowRank;
        unsigned heads;
        __device__ __forceinline__ float *tile(unsigned keyTile, unsigned group) const
        {
            const unsigned row = (keyTile < 32 ? keyTile : keyTile - 32) * heads + group * 16;
            return (keyTile < 32 ? attention : lowRank) + row * 16;
        }
        __device__ __forceinline__ bool live(unsigned group, unsigned tid) const
        {
            return group * 16 + tid / 16 < heads;
        }
    };
    __device__ __forceinline__ void qkStrip(const SparseAttentionArgs &a, int pos, StripPlan plan, unsigned task,
                                            SparsePartitionScratch &s, QKWave wave, unsigned job)
    {
        const int lane = stripTid() & 31, w = stripTid() / 32, g = lane / 4, t = lane % 4;
        const int tile = task / plan.groups, group = task % plan.groups, k0 = tile * 16;
        const int id = plan.slot(a, pos, k0 + (lane & 15));
        readPreSumKeys(a, id, s.keys[w]);
        __syncwarp();
        float score[2][4] = {};
#pragma unroll 1
        for (int k = 0; k < 4; ++k)
        {
            const auto *fragments = a.partial + kFragments + (group * 8 + w) * 1536 + k * 384 + lane;
#pragma unroll 1
            for (int z = 0; z < 3; ++z)
            {
                unsigned af[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    af[i] = __float_as_uint(fragments[z * 128 + i * 32]);
#pragma unroll
                for (int n = 0; n < 2; ++n)
                {
                    const auto *b = reinterpret_cast<unsigned *>(s.keys[w][n * 8 + g]);
                    mmaBF16(score[n], af, b[k * 8 + t], b[k * 8 + t + 4]);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
        {
            *reinterpret_cast<float2 *>(&s.partial[w][g][n * 8 + t * 2]) = make_float2(score[n][0], score[n][1]);
            *reinterpret_cast<float2 *>(&s.partial[w][g + 8][n * 8 + t * 2]) = make_float2(score[n][2], score[n][3]);
        }
        __syncthreads();
        float sum = 0.f;
#pragma unroll
        for (int z = 0; z < 8; ++z)
            sum += s.partial[z][stripTid() / 16][lane & 15];
        if (wave.live(group, stripTid())) wave.tile(job / plan.groups, group)[stripTid()] = sum * a.scale;
    }
#endif

#if defined(DSV4_CUDA)
    // Transpose the three packed BF16 pairs into the exact m16n8k16 A-fragment
    // layout once. All eight channel warps consume the same published fragments.
    struct alignas(16) StripPV
    {
        unsigned short key[10][16][64];
        unsigned pairs[10][3][32][4];
        float corr[10][16];
        float logits[10][256];
    };
    static_assert(sizeof(StripPV) == 46720 && sizeof(StripPV) <= 48 * 1024);
#endif
#if defined(DSV4_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    // One CTA owns 64 contiguous channels, 16 heads and one entire original partition.
    // Each thread reads its own logits. The first CTA join below publishes all shared keys.
    template <bool Single>
    __device__ __forceinline__ void pvStrip(const SparseAttentionArgs &a, ResidentSparseDecodeRow row, StripPlan plan,
                                            StripPV &s, QKWave wave, int base, float &m, float &l, float (&o)[4])
    {
        const int task = blockIdx.x;
        const int slice = task & 7, group = (task / 8) % plan.groups, chunk = task / (8 * plan.groups);
        const int first = chunk * plan.per + base, count = min(10, min(plan.per - base, plan.tiles - first));
        const int w = stripTid() / 32, lane = stripTid() & 31, i = stripTid() / 16, j = stripTid() & 15;
        const int d = slice * 64 + 4 * j;

        if (task < plan.pv)
        {
            const unsigned width = min(10, plan.per - base);
#pragma unroll 1
            for (int k = 0; k < count; ++k)
            {
                s.logits[k][stripTid()] =
                    wave.live(group, stripTid()) ? wave.tile(chunk * width + k, group)[stripTid()] : 0.f;
            }
#pragma unroll 1
            for (int k = 0; k < count; ++k)
            {
                if (k < count)
                {
                    const int idx = (first + k) * 16 + i;
                    const int id = plan.slot(a, row.position, idx);
                    unsigned lo = 0, hi = 0;
                    if (id == INT_MAX)
                    {
                        lo = unsigned(exactKeyBF16(a.chunkKV[d], true)) |
                             (unsigned(exactKeyBF16(a.chunkKV[d + 1], true)) << 16);
                        hi = unsigned(exactKeyBF16(a.chunkKV[d + 2], true)) |
                             (unsigned(exactKeyBF16(a.chunkKV[d + 3], true)) << 16);
                    }
                    else if (id != INT_MIN)
                    {
                        {
                            const auto *e = id < 0 ? a.rawRing + static_cast<std::size_t>(~id) * 584
                                                   : a.pool + static_cast<std::size_t>(id) * 584;
                            if (slice == 7)
                            {
                                const unsigned *p = reinterpret_cast<const unsigned *>(e + 448 + j * 8);
                                lo = p[0];
                                hi = p[1];
                            }
                            else
                            {
                                const unsigned code = *reinterpret_cast<const unsigned *>(e + d);
                                const float scale = __uint_as_float(unsigned(e[576 + slice]) << 23);
                                lo = packedKVPair(code, scale);
                                hi = packedKVPair(code >> 16, scale);
                            }
                        }
                    }
                    *reinterpret_cast<uint2 *>(s.key[k][i] + ((4 * j) ^ ((i & 7) * 8))) = make_uint2(lo, hi);
                }
            }
        }
        // Partials are disjoint from all QK readers. No grid-wide release
        // is needed here. A following QK wave or merge waits at the caller.
        if (task >= plan.pv) return;
        if (!base)
        {
            // Preserve the standalone split header, including the zero-logit
            // identity rows of the final half-filled MMA tile.
            m = wave.live(group, stripTid()) ? (chunk == 0 ? a.sinks[group * 16 + i] : -FLT_MAX) : 0.f;
            l = chunk == 0 ? 1.f : 0.f;
        }
#pragma unroll 1
        for (int k = 0; k < count; ++k)
        {
            if (k < count)
            {
                const bool valid = (first + k) * 16 + j < plan.live;
                const float logit = s.logits[k][stripTid()];
                float tileMax = valid ? logit : -FLT_MAX;
#pragma unroll
                for (int stride = 8; stride; stride /= 2)
                    tileMax = fmaxf(tileMax, __shfl_xor_sync(0xffffffffu, tileMax, stride));
                const float mNew = fmaxf(m, tileMax);
                const float p = valid ? expf(logit - mNew) : 0.f;
                float sum = p;
#pragma unroll
                for (int stride = 8; stride; stride /= 2)
                    sum += __shfl_xor_sync(0xffffffffu, sum, stride);
                const float correction = expf(m - mNew);
                l = l * correction + sum;
                m = mNew;
                const float mate = __shfl_xor_sync(0xffffffffu, p, 1);
                if (!(j & 1))
                {
                    const int target = (i & 7) * 4 + (j & 7) / 2, reg = (i >> 3) + 2 * (j >> 3);
                    unsigned parts[3];
                    splitBF16(p, mate, parts);
#pragma unroll
                    for (int z = 0; z < 3; ++z)
                        s.pairs[k][z][target][reg] = parts[z];
                }
                if (!j) s.corr[k][i] = correction;
            }
        }
        __syncthreads();
        const int g = lane / 4, t = lane % 4;
#pragma unroll 1
        for (int k = 0; k < count; ++k)
        {
            if (k < count)
            {
                const float c0 = s.corr[k][g], c1 = s.corr[k][g + 8];
                o[0] *= c0;
                o[1] *= c0;
                o[2] *= c1;
                o[3] *= c1;
                unsigned b0, b1;
                const auto addr =
                    static_cast<unsigned>(__cvta_generic_to_shared(&s.key[k][lane & 15][8 * (w ^ (lane & 7))]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1)
                             : "r"(addr)
                             : "memory");
#pragma unroll
                for (int z = 0; z < 3; ++z)
                    mmaBF16(o, s.pairs[k][z][lane], b0, b1);
            }
        }
        // Publish only the final wave. Earlier partial values stay live in registers.
        if constexpr (!Single)
            if (base + 10 < plan.per) return;
        float *out = a.partial + (group * 4 + chunk) * 16 * 514;
        if (!slice && !j)
        {
            out[i] = m;
            out[16 + i] = l;
        }
#pragma unroll
        for (int half = 0; half < 2; ++half)
        {
            // Nonexistent heads have no vector payload. The unused tail
            // may still hold retired query fragments, never a public value.
            if (group * 16 + g + 8 * half >= a.heads) continue;
            const int offset = 32 + (g + 8 * half) * 512 + slice * 64 + 8 * w + 2 * t;
            out[offset] = o[half * 2];
            out[offset + 1] = o[half * 2 + 1];
        }
    }
#endif

#if defined(DSV4_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    // Load in warp stripes once. Pad each 36-key run to 37 words so every
    // warp can read its ordered runs without a bank conflict. The suffix is
    // deliberately not live: orderedKey(+/-0) ties, and no sentinel can be
    // substituted for a real score when comparison keys span the uint range.
    struct CachedRadix
    {
        unsigned hist[8][256], sums[8], threshold, need;
        unsigned keys[256][37];
    };
    static_assert(sizeof(CachedRadix) == 46120 && sizeof(CachedRadix) <= sizeof(StripPV));
    __device__ __forceinline__ void cachedThreshold(const IndexerTopKArgs &a, int visible, CachedRadix &s)
    {
        const int tid = stripTid(), warp = tid >> 5, lane = tid & 31;
        const int start = 36 * tid;
        unsigned low = ~0u, high = 0u;
#pragma unroll 4
        for (int k = 0; k < 36; ++k)
        {
            const int b = warp * 1152 + k * 32 + lane;
            const unsigned v = b < visible ? orderedKey(a.scores[b]) : 0u;
            s.keys[b / 36][b % 36] = v;
            if (b < visible)
            {
                low &= v;
                high |= v;
            }
        }
        low = __reduce_and_sync(0xffffffffu, low);
        high = __reduce_or_sync(0xffffffffu, high);
        if (!lane)
        {
            s.hist[warp][0] = low;
            s.hist[warp][1] = high;
        }
        __syncthreads();
        low = ~0u;
        high = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w)
        {
            low &= s.hist[w][0];
            high |= s.hist[w][1];
        }
        const int span = 32 - __clz(low ^ high);
        unsigned mask = span == 32 ? 0u : (~0u << span), prefix = low & mask, need = a.topK;
        const unsigned live = min(36, max(0, visible - start));
        unsigned left = live >= 32 ? ~0u : ((1u << (live & 31)) - 1u);
        unsigned right = (1u << (live > 32 ? live - 32 : 0)) - 1u;
        __syncthreads(); // Every reader retired the two-word range summary.
                         // Only the bucket containing the exact rank needs further refinement.
                         // Each lane drops nonmatches permanently; no inter-lane matching loop.
#pragma unroll 1
        for (int bits = span; bits > 0; bits -= 8)
        {
            const int shift = max(0, bits - 8);
#pragma unroll
            for (int p = 0; p < 8; ++p)
                s.hist[warp][p * 32 + lane] = 0;
            __syncwarp();
#pragma unroll
            for (unsigned part = 0; part < 2; ++part)
            {
                unsigned candidates = part ? right : left;
                while (candidates)
                {
                    const unsigned k = __ffs(candidates) - 1u;
                    candidates &= candidates - 1;
                    const unsigned v = s.keys[tid][32 * part + k];
                    if ((v & mask) == prefix)
                        atomicAdd(&s.hist[warp][(v >> shift) & 255u], 1u);
                    else if (part)
                        right &= ~(1u << k);
                    else
                        left &= ~(1u << k);
                }
            }
            __syncthreads();
            unsigned count = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                count += s.hist[w][255 - tid];
            unsigned inclusive = count;
#pragma unroll
            for (int d = 1; d < 32; d *= 2)
            {
                unsigned x = __shfl_up_sync(0xffffffffu, inclusive, d);
                if (lane >= d) inclusive += x;
            }
            if (lane == 31) s.sums[warp] = inclusive;
            __syncthreads();
            unsigned prior = inclusive - count;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (w < warp) prior += s.sums[w];
            if (prior < need && need <= prior + count)
            {
                s.threshold = prefix | (unsigned(255 - tid) << shift);
                s.need = need - prior;
            }
            __syncthreads();
            prefix = s.threshold;
            need = s.need;
            mask |= 255u << shift;
        }
        // Each lane owns an ordered interval of source IDs. Scan counts once,
        // then scatter set bits only. At most 9216 per half, no carry between
        // fields. Dropped candidates may be strictly ABOVE the cutoff.
        // Integer arithmetic on purpose: ptxas 13.0 packs the predicates of an unrolled mask build and can lose comparisons.
        std::uint64_t above = 0, equal = 0;
#pragma unroll 1
        for (unsigned base = 0; base < 36; base += 4)
        {
            unsigned v[4];
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) v[k] = s.keys[tid][base + k];
#pragma unroll
            for (unsigned k = 0; k < 4; ++k)
            {
                above |= ((std::uint64_t(prefix) - v[k]) >> 63) << (base + k);          // borrow: v > prefix
                equal |= std::uint64_t(unsigned(__clz(v[k] ^ prefix)) >> 5) << (base + k); // 32 leading zeros: v == prefix
            }
        }
        const std::uint64_t alive = live ? ~std::uint64_t(0) >> (64u - live) : 0u;
        above &= alive;
        equal &= alive;
        unsigned counts = unsigned(__popcll(above)) + (unsigned(__popcll(equal)) << 16);
        unsigned inclusive = counts;
#pragma unroll
        for (int d = 1; d < 32; d *= 2)
        {
            unsigned x = __shfl_up_sync(0xffffffffu, inclusive, d);
            if (lane >= d) inclusive += x;
        }
        if (lane == 31) s.sums[warp] = inclusive;
        __syncthreads();
        unsigned preceding = inclusive - counts;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            if (w < warp) preceding += s.sums[w];
        const unsigned ties = preceding >> 16;
        unsigned dst = (preceding & 65535u) + min(ties, need), quota = need - min(ties, need);
        while (quota && equal)
        {
            above |= equal & (~equal + 1u);
            equal &= equal - 1u;
            --quota;
        }
        while (above)
        {
            a.selected[dst++] = start + __ffsll(above) - 1;
            above &= above - 1u;
        }
    }

#endif

}
