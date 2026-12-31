/**
 * @file CUDADeepSeekV4PrefillRowFinish.cuh
 * @brief One warp finishes one row: bottleneck norm, raw key record and four-token compressor interval of the counted prefill.
 * @details The block-wide forms serve one row per block, so a block waits for one row's reads at a time. Here eight rows per block
 * are in flight and a lane reads four neighbouring channels at once. The arithmetic is that of the block-wide forms: logical thread T
 * folds channels T, T + 256, ... in ascending order, and the 256 partial sums meet in the tree with strides 128, 64, ..., 1.
 * Lane L holds T = 128 j + 4 L + k: stride 128 pairs j, strides 64 to 4 pair lanes, strides 2 and 1 pair k.
 */
#pragma once

#include "CUDADeepSeekV4DecodeIngress.h"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"

namespace llaminar2::deepseek4::cuda::ingress::warp_rows
{
    constexpr unsigned kWarpsPerCTA = cuda_detail::kThreads / 32u;

    /** @brief The last eight levels of the fixed 256-leaf tree. Every lane receives the total. */
    __device__ __forceinline__ float treeSum(const float (&leaf)[2][4])
    {
        float c[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] = __fadd_rn(leaf[0][k], leaf[1][k]);
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
#pragma unroll
            for (int k = 0; k < 4; ++k) c[k] = __fadd_rn(c[k], __shfl_xor_sync(0xffffffffu, c[k], stride));
        return __fadd_rn(__fadd_rn(c[0], c[2]), __fadd_rn(c[1], c[3]));
    }

    /** @brief Lanes read four channels at once, so every operand must start on a 16-byte address. */
    [[nodiscard]] __device__ __host__ inline bool aligned16(const void *p) { return reinterpret_cast<std::uintptr_t>(p) % 16u == 0u; }

    __device__ __forceinline__ void load4(float *to, const float *from)
    {
        const float4 v = *reinterpret_cast<const float4 *>(from);
        to[0] = v.x; to[1] = v.y; to[2] = v.z; to[3] = v.w;
    }

    /** @brief FP8 exponent of the 64 neighbouring channels that this half warp holds. */
    __device__ __forceinline__ int blockExponent(const float *x)
    {
        float peak = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) peak = fmaxf(peak, fabsf(x[k]));
#pragma unroll
        for (int stride = 8; stride > 0; stride >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, stride));
        return qat::fp8ScaleExponent(peak);
    }

    /** @brief Rotate the channel pairs of a tail quad (upper half of the warp). */
    __device__ __forceinline__ void rotateTail(float *x, const RopePolicy &rope, float position, unsigned lane)
    {
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const float angle = position * math::ropeFrequency(rope, static_cast<int>(2u * (lane - 16u)) + i);
            const float c = cosf(angle), s = sinf(angle);
            const float x0 = x[2 * i], x1 = x[2 * i + 1];
            x[2 * i] = x0 * c - x1 * s;
            x[2 * i + 1] = x0 * s + x1 * c;
        }
    }

    [[nodiscard]] __device__ __host__ inline bool admitsBottleneck(const HeadNormRopeArgs &a)
    { return a.heads == 1 && a.headDim == 1024 && a.normalize && a.rope.ropeDim == 0 && a.quant == ActivationQuant::None && a.gain &&
        aligned16(a.gain) && aligned16(a.data); }

    [[nodiscard]] __device__ __host__ inline bool admitsRaw(const HeadNormRopeArgs &a)
    {
        return a.heads == 1 && a.headDim == 512 && a.normalize && a.rope.ropeDim == 64 && !a.inverse && a.gain &&
            a.quant == ActivationQuant::FP8NopeBF16Rope && aligned16(a.gain) && aligned16(a.data);
    }

    /** @brief RMS norm and gain of a @p Width channel row; the raw key also rotates its tail and rounds to its record precision. */
    template<unsigned Width, bool Raw>
    __device__ __forceinline__ void finishRow(const HeadNormRopeArgs &a, unsigned row)
    {
        constexpr unsigned Parts = Width / 128u;
        const unsigned lane = threadIdx.x & 31u;
        float *const data = a.data + static_cast<std::size_t>(row) * Width + 4u * lane;
        float x[Parts][4], leaf[2][4]{};
#pragma unroll
        for (unsigned p = 0; p < Parts; ++p) load4(x[p], data + 128u * p);
#pragma unroll
        for (unsigned p = 0; p < Parts; ++p)
#pragma unroll
            for (int k = 0; k < 4; ++k) leaf[p & 1u][k] = fmaf(x[p][k], x[p][k], leaf[p & 1u][k]);
        const float inv = cuda_detail::originalRMSInverse(treeSum(leaf), static_cast<int>(Width), a.eps);
#pragma unroll
        for (unsigned p = 0; p < Parts; ++p)
        {
            float g[4];
            load4(g, a.gain + 128u * p + 4u * lane);
#pragma unroll
            for (int k = 0; k < 4; ++k) x[p][k] = x[p][k] * inv * g[k];
            if constexpr (Raw)
            {
                const bool tail = p == Parts - 1u && lane >= 16u;
                if (tail) rotateTail(x[p], a.rope, static_cast<float>(a.positions[row]), lane);
                const int e = blockExponent(x[p]);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    x[p][k] = tail ? qat::decodeBF16(qat::encodeBF16(x[p][k]))
                        : qat::mulRn(qat::decodeE4M3(qat::encodeE4M3(qat::mulRn(x[p][k], qat::exp2i(-e)))), qat::exp2i(e));
            }
            *reinterpret_cast<float4 *>(data + 128u * p) = make_float4(x[p][0], x[p][1], x[p][2], x[p][3]);
        }
    }

    template<unsigned Width>
    [[nodiscard]] __device__ __host__ inline bool admitsInterval(const CompressorPoolArgs &a)
    {
        const auto &g = a.geometry;
        return g.ratio == 4 && reinterpret_cast<std::uintptr_t>(a.pool) % 8u == 0u && aligned16(a.kv) && aligned16(a.score) &&
            aligned16(a.ape) && aligned16(a.gain) && a.rope.ropeDim == 64 &&
            g.headDim == static_cast<int>(Width) && (Width == 512u ? g.stream == CompressedStream::Attention && g.ropeDim == 64
                : g.stream == CompressedStream::Indexer && g.indexerStorage == IndexerStorage::HopperE4M3);
    }

    __device__ __forceinline__ unsigned bytes4(const float *x, float scale)
    {
        unsigned word = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) word |= static_cast<unsigned>(qat::encodeE4M3(qat::mulRn(x[k], scale))) << (8 * k);
        return word;
    }

    /** @brief Biased scores and pooled channels of the interval each warp works on. */
    struct IntervalBank
    {
        float4 pooled[kWarpsPerCTA][4][32];
        float4 score[kWarpsPerCTA][8][32];
        float ape[4u * 2u * 512u]; ///< Position biases of the stream, one copy per block and launch.
    };

    /** @brief Every thread calls it once per stream; the caller joins the block before the first interval. */
    template<unsigned Width>
    __device__ __forceinline__ void stageBiases(const CompressorPoolArgs &a, IntervalBank &bank)
    {
        for (unsigned i = threadIdx.x * 4u; i < 8u * Width; i += cuda_detail::kThreads * 4u)
            *reinterpret_cast<float4 *>(bank.ape + i) = *reinterpret_cast<const float4 *>(a.ape + i);
    }

    /**
     * @brief Softmax-pool, normalize and pack one completed interval whose eight rows are all fresh projections of this chunk.
     * @param start Absolute position of the first fresh row; block * 4 - 4 >= start.
     */
    template<unsigned Width>
    __device__ __forceinline__ void publishFreshR4Interval(const CompressorPoolArgs &a, int start, int block, IntervalBank &bank)
    {
        constexpr unsigned Parts = Width / 128u;
        constexpr bool Attention = Width == 512u;
        const unsigned lane = threadIdx.x & 31u;
        if (block >= a.geometry.poolRows) cuda_detail::invalidDeviceState();
        const auto first = static_cast<std::size_t>(block * 4 - 4 - start) * 2u * Width;
        auto &pooled = bank.pooled[threadIdx.x / 32u];
#pragma unroll 1
        for (unsigned p = 0; p < Parts; ++p)
        {
            // Entries 0-3 read the overlap half of the previous interval's rows, entries 4-7 the own half of this interval's rows.
            const unsigned c = 128u * p + 4u * lane;
            // Scores and biases meet before the values are requested, and wait in the bank: the joined kernels have 128 registers.
            // One base address per operand; the entries differ by constants that fit into the load instructions.
            const float *const scores = a.score + first + c, *const values = a.kv + first + c, *const biases = bank.ape + c;
            constexpr auto at = [](int e) { return e * 2 * static_cast<int>(Width) + (e < 4 ? 0 : static_cast<int>(Width)); };
            float score[8][4], value[4];
#pragma unroll
            for (int e = 0; e < 8; ++e) load4(score[e], scores + at(e));
#pragma unroll
            for (int e = 0; e < 8; ++e)
            {
                float ape[4];
                load4(ape, biases + (e & 3) * 2 * static_cast<int>(Width) + (e < 4 ? 0 : static_cast<int>(Width)));
#pragma unroll
                for (int k = 0; k < 4; ++k) score[e][k] = score[e][k] + ape[k];
            }
            float peak[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                peak[k] = -FLT_MAX;
#pragma unroll
                for (int e = 0; e < 8; ++e) peak[k] = fmaxf(peak[k], score[e][k]);
            }
            auto &parked = bank.score[threadIdx.x / 32u];
#pragma unroll
            for (int e = 0; e < 8; ++e) parked[e][lane] = make_float4(score[e][0], score[e][1], score[e][2], score[e][3]);
            float kv[8][4];
#pragma unroll
            for (int e = 0; e < 8; ++e) load4(kv[e], values + at(e));
            float sum[4]{}, acc[4]{};
#pragma unroll
            for (int e = 0; e < 8; ++e)
            {
                load4(score[0], &parked[e][lane].x);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    const float w = expf(score[0][k] - peak[k]);
                    sum[k] += w;
                    acc[k] = fmaf(w, kv[e][k], acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) value[k] = acc[k] / sum[k];
            pooled[p][lane] = make_float4(value[0], value[1], value[2], value[3]);
        }
        float x[Parts][4], leaf[2][4]{};
#pragma unroll
        for (unsigned p = 0; p < Parts; ++p)
        {
            load4(x[p], &pooled[p][lane].x);
#pragma unroll
            for (int k = 0; k < 4; ++k) leaf[p & 1u][k] = fmaf(x[p][k], x[p][k], leaf[p & 1u][k]);
        }
        const float inv = 1.0f / sqrtf(treeSum(leaf) / static_cast<float>(static_cast<int>(Width)) + a.eps);
#pragma unroll
        for (unsigned p = 0; p < Parts; ++p)
        {
            float g[4];
            load4(g, a.gain + 128u * p + 4u * lane);
#pragma unroll
            for (int k = 0; k < 4; ++k) x[p][k] = x[p][k] * inv * g[k];
        }
        std::uint8_t *const entry = a.paged.entry(a.pool, static_cast<std::uint32_t>(block), a.geometry.entryBytes());
        if constexpr (Attention)
        {
            // 448 E4M3 bytes, 64 BF16 channels, seven exponent bytes and a zero byte.
            unsigned exponents = 0u;
#pragma unroll
            for (unsigned p = 0; p < Parts; ++p)
            {
                const bool tail = p == Parts - 1u && lane >= 16u;
                if (tail) rotateTail(x[p], a.rope, static_cast<float>(block * 4), lane);
                const int e = blockExponent(x[p]);
                if (tail)
                    *reinterpret_cast<uint2 *>(entry + 448u + 8u * (lane - 16u)) = make_uint2(
                        qat::encodeBF16(x[p][0]) | static_cast<unsigned>(qat::encodeBF16(x[p][1])) << 16,
                        qat::encodeBF16(x[p][2]) | static_cast<unsigned>(qat::encodeBF16(x[p][3])) << 16);
                else *reinterpret_cast<unsigned *>(entry + 128u * p + 4u * lane) = bytes4(x[p], qat::exp2i(-e));
                exponents |= (tail ? 0u : static_cast<unsigned>(e + 127) & 0xffu) << (8u * p);
            }
            // Lanes 0 and 16 hold the exponents of the even and the odd blocks.
            if (!(lane & 15u))
#pragma unroll
                for (unsigned p = 0; p < Parts; ++p) entry[576u + 2u * p + (lane >> 4)] = static_cast<std::uint8_t>(exponents >> (8u * p));
        }
        else
        {
            // Sylvester butterflies: distances 1 and 2 inside the quad, 4 to 64 between lanes.
            float *const v = x[0];
            if (lane >= 16u) rotateTail(v, a.rope, static_cast<float>(block * 4), lane);
#pragma unroll
            for (int h = 1; h < 4; h <<= 1)
#pragma unroll
                for (int t = 0; t < 2; ++t)
                {
                    const int i = h == 1 ? 2 * t : t;
                    const float lo = v[i], hi = v[i + h];
                    v[i] = qat::addRn(lo, hi);
                    v[i + h] = qat::subRn(lo, hi);
                }
#pragma unroll
            for (unsigned h = 1; h < 32u; h <<= 1)
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    const float other = __shfl_xor_sync(0xffffffffu, v[k], h);
                    v[k] = lane & h ? qat::subRn(other, v[k]) : qat::addRn(v[k], other);
                }
            const float normal = qat::hadamardScale(128);
            float peak = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                v[k] = qat::decodeBF16(qat::encodeBF16(qat::mulRn(v[k], normal)));
                peak = fmaxf(peak, fabsf(v[k]));
            }
#pragma unroll
            for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
            const float scale = qat::exp2i(qat::fp8ScaleExponent(peak));
            if (!lane) *reinterpret_cast<float *>(entry + kHopperIndexerFormat.scaleOffset()) = scale;
            unsigned word = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) word |= static_cast<unsigned>(qat::encodeE4M3(v[k] / scale)) << (8 * k);
            *reinterpret_cast<unsigned *>(entry + 4u * lane) = word;
        }
    }

    /**
     * @brief cuda_detail::publishCompletedCompressorInterval of a four-token stream with rolled entry loops.
     * @details Serves the one interval of a chunk that may read carried rows. Rolled, it keeps two addresses instead of sixteen.
     */
    __device__ __forceinline__ void publishCarriedR4Interval(const CompressorPoolArgs &a, int start, int block,
        cuda_detail::CompressorIntervalScratch &bank)
    {
        const auto &g = a.geometry;
        if (block >= g.poolRows || g.ratio != 4) cuda_detail::invalidDeviceState();
        const int d = g.headDim, width = 2 * d, states = g.stateRows();
        const auto home = a.paged.skip(static_cast<std::size_t>(states) * width);
        const auto rowOf = [&](int p) { return p >= start ? static_cast<std::size_t>(p - start) * width : home + static_cast<std::size_t>(p % states) * width; };
        const auto scoreAt = [&](int p, int ch) {
            return p < start ? a.stateScore[rowOf(p) + ch] : a.score[rowOf(p) + ch] + a.ape[static_cast<std::size_t>(p % 4) * width + ch];
        };
        float sq = 0.0f;
        for (int c = threadIdx.x; c < d; c += cuda_detail::kThreads)
        {
            float m = -FLT_MAX, sum = 0.0f, acc = 0.0f;
#pragma unroll 1
            for (int e = 0; e < 8; ++e)
            {
                const int p = block * 4 - 4 + e;
                if (p >= 0) m = fmaxf(m, scoreAt(p, e < 4 ? c : d + c));
            }
#pragma unroll 1
            for (int e = 0; e < 8; ++e)
            {
                const int p = block * 4 - 4 + e, ch = e < 4 ? c : d + c;
                if (p < 0) continue;
                const float w = expf(scoreAt(p, ch) - m);
                sum += w;
                acc = fmaf(w, (p >= start ? a.kv : a.stateKV)[rowOf(p) + ch], acc);
            }
            const float value = acc / sum;
            bank.vec[c] = value;
            sq = fmaf(value, value, sq);
        }
        cuda_detail::finishCompletedCompressorInterval<true>(a, block, sq, bank);
    }

    /** @brief Every warp of the grid serves the next of @p count tasks. */
    template<class Body>
    __device__ __forceinline__ void eachWarp(unsigned count, Body body)
    {
        for (unsigned task = blockIdx.x * kWarpsPerCTA + threadIdx.x / 32u; task < count; task += gridDim.x * kWarpsPerCTA) body(task);
    }
}
