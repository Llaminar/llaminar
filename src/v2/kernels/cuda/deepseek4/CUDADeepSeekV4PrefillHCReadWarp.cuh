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

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "kernels/cuda/ops/CUDAInlineBankSum.cuh"
namespace llaminar2::deepseek4::cuda::hc_row
{
    inline constexpr unsigned kLogical = 256u, kHidden = 4096u, kWidth = 4u * kHidden;
    /** @brief stored form of the trunk this read consumes, and whether it leaves the BF16 form behind. */
    enum class TrunkIO : std::uint8_t { FP32, BF16, FP32ToBF16 };
    /** @brief One row image plus the cross-warp exchange of the two ordered trees. */
    struct Image
    {
        float row[kWidth];
        float partial[kLogical];
        float pre[4];
        float inverse;
    };
    /** @return Whether the bound read is the released HC4 x 4096 block read with an output gain. */
    __device__ __forceinline__ bool admits(const HCReadArgs &a)
    {
        return a.hc == 4 && a.hidden == static_cast<int>(kHidden) && !a.head && a.gain && a.sinkhornIters >= 1;
    }
    __device__ __forceinline__ void join() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
    /** @return The original 256-leaf tree over the logical partials; valid in every lane of the calling warp. */
    __device__ __forceinline__ float tree(const float *partial, unsigned lane)
    {
        float s[hc_warp::kParts];
#pragma unroll
        for (unsigned p = 0; p < hc_warp::kParts; ++p) s[p] = partial[lane + 32u * p];
        return hc_warp::originalBlockSum(s);
    }
    /**
     * @brief Publish every live row with the first 256 threads of each CTA; other threads return at once.
     * @param image CTA-exclusive shared scratch, dead at the caller's following grid join.
     * @param publish Receives (row, column, value) of each final FP32 output for the BF16 image.
     */
    template<bool StoreOutput = true, unsigned Teams = 1, class Publish>
    __device__ __forceinline__ void publishRows(const HCReadArgs &a, unsigned rows, Image *images, Publish &&publish,
        TrunkIO io = TrunkIO::FP32, unsigned char *codes = nullptr, float *scales = nullptr)
    {
        if (codes && io == TrunkIO::FP32ToBF16) cuda_detail::invalidDeviceState(); // both reuse image.row after the mix
        // A team of kLogical / Residues threads owns one row; each thread carries Residues of the 256 original leaves.
        constexpr unsigned Residues = Teams == 1 ? 1u : 2u, Team = kLogical / Residues;
        const unsigned team = threadIdx.x / Team, local = threadIdx.x % Team, lane = local & 31u;
        if (team >= Teams) return;
        Image &image = images[team];
        const auto join = [&] { asm volatile("bar.sync %0, %1;" :: "r"(1u + team), "r"(Team) : "memory"); };
#pragma unroll 1
        for (unsigned r = blockIdx.x * Teams + team; r < rows; r += gridDim.x * Teams)
        {
            const float *x = a.trunk + static_cast<std::size_t>(r) * kWidth;
#pragma unroll
            for (unsigned q = 0; q < Residues; ++q)
            {
                const unsigned t = local + Team * q;
                float partial = 0.0f;
#pragma unroll 8
                for (unsigned i = t; i < kWidth; i += kLogical)
                {
                    const float v = io == TrunkIO::BF16
                        ? __uint_as_float(static_cast<unsigned>(reinterpret_cast<const std::uint16_t *>(x)[i]) << 16) : x[i];
                    image.row[i] = v;
                    partial = fmaf(v, v, partial);
                }
                image.partial[t] = partial;
            }
            join();
            if (local < 32u)
            {
                const float ss = tree(image.partial, lane);
                const float rs = cuda_detail::originalRMSInverse(ss, static_cast<int>(kWidth), a.normEps);
                const float *m = a.mixes + static_cast<std::size_t>(r) * 24u;
                if (lane < 4u) image.pre[lane] = math::sigmoid(m[lane] * rs * a.scale[0] + a.base[lane]) + a.hcEps;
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
            join();
            const float p0 = image.pre[0], p1 = image.pre[1], p2 = image.pre[2], p3 = image.pre[3];
            float y[Residues][kHidden / kLogical];
#pragma unroll
            for (unsigned q = 0; q < Residues; ++q)
            {
                const unsigned t = local + Team * q;
                float sq = 0.0f;
#pragma unroll
                for (unsigned j = 0; j < kHidden / kLogical; ++j)
                {
                    const unsigned d = t + kLogical * j;
                    float v = fmaf(p0, image.row[d], 0.0f);
                    v = fmaf(p1, image.row[kHidden + d], v);
                    v = fmaf(p2, image.row[2u * kHidden + d], v);
                    v = fmaf(p3, image.row[3u * kHidden + d], v);
                    y[q][j] = v;
                    if (a.mixed) a.mixed[static_cast<std::size_t>(r) * kHidden + d] = v;
                    sq = fmaf(v, v, sq);
                }
                image.partial[t] = sq; // the first tree's readers retired at the previous join
            }
            // Issue the gains together behind the fold; loading each one after a possibly
            // aliasing output store would serialize a memory round trip per column.
            float gain[Residues][kHidden / kLogical];
#pragma unroll
            for (unsigned q = 0; q < Residues; ++q)
#pragma unroll
                for (unsigned j = 0; j < kHidden / kLogical; ++j) gain[q][j] = a.gain[local + Team * q + kLogical * j];
            join();
            if (local < 32u)
            {
                const float total = tree(image.partial, lane);
                if (!lane) image.inverse = cuda_detail::originalRMSInverse(total, static_cast<int>(kHidden), a.outputEps);
            }
            join();
            const float inv = image.inverse;
            float *out = a.output + static_cast<std::size_t>(r) * kHidden;
#pragma unroll
            for (unsigned q = 0; q < Residues; ++q)
#pragma unroll
                for (unsigned j = 0; j < kHidden / kLogical; ++j)
                {
                    const unsigned d = local + Team * q + kLogical * j;
                    const float v = (y[q][j] * inv) * gain[q][j];
                    if constexpr (StoreOutput) out[d] = v;
                    publish(r, d, v);
                    // The mix pass retired image.row two joins ago: it now carries the once-rounded output row.
                    if (codes) image.row[d] = __bfloat162float(__float2bfloat16_rn(v));
                }
            if (io == TrunkIO::FP32ToBF16)
            {
                // Every logical leaf read its FP32 words before the first join; leave the BF16 row behind.
                auto *const packed = reinterpret_cast<std::uint16_t *>(const_cast<float *>(x));
#pragma unroll
                for (unsigned q = 0; q < Residues; ++q)
#pragma unroll 8
                    for (unsigned i = local + Team * q; i < kWidth; i += kLogical)
                    {
                        const float v = image.row[i];
                        unsigned word;
                        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(word) : "f"(v), "f"(v));
                        packed[i] = static_cast<std::uint16_t>(word);
                    }
            }
            if (codes)
            {
                join();
                // One warp per K128 group, exactly the retired pack pass: floor, power-of-two scale, saturating RN E4M3.
#pragma unroll 1
                for (unsigned g = local / 32u; g < kHidden / 128u; g += Team / 32u)
                {
                    float value[4], peak = 1e-4f;
#pragma unroll
                    for (unsigned i = 0; i < 4u; ++i)
                    {
                        value[i] = image.row[g * 128u + lane + 32u * i];
                        peak = fmaxf(peak, fabsf(value[i]));
                    }
                    if (__any_sync(0xffffffffu, !isfinite(value[0]) || !isfinite(value[1]) ||
                        !isfinite(value[2]) || !isfinite(value[3]))) __trap();
                    for (unsigned step = 16; step; step /= 2)
                        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
                    const unsigned bits = __float_as_uint(__fdiv_rn(peak, 448.f));
                    const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
                    if (!lane) scales[static_cast<std::size_t>(r) * (kHidden / 128u) + g] = scale;
#pragma unroll
                    for (unsigned i = 0; i < 4u; ++i)
                        codes[static_cast<std::size_t>(r) * kHidden + g * 128u + lane + 32u * i] = __nv_cvt_float_to_fp8(
                            fminf(448.f, fmaxf(-448.f, __fdiv_rn(value[i], scale))), __NV_SATFINITE, __NV_E4M3);
                }
                join(); // before any thread lands the next row in image.row
            }
            // The next row's first stores to image.row follow this thread's last read of it; image.pre and
            // image.inverse are rewritten only after the next joins.
        }
    }
}

namespace llaminar2::deepseek4::cuda::hc_row
{
    __device__ __forceinline__ float widen(std::uint16_t v) { return __uint_as_float(static_cast<unsigned>(v) << 16); }
    __device__ __forceinline__ unsigned roundPair(float lo, float hi)
    {
        unsigned word;
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(word) : "f"(hi), "f"(lo));
        return word;
    }
    /** @return The BF16 row of a trunk whose row pitch is still kWidth floats. */
    __device__ __forceinline__ std::uint16_t *row16(const float *trunk, std::size_t r)
    {
        return reinterpret_cast<std::uint16_t *>(const_cast<float *>(trunk)) + r * 2u * kWidth;
    }
    /**
     * @brief In-place BF16 HC write: four adjacent columns of one row per thread, every old stream read first.
     * Arithmetic is publishHCColumn's FP32 chain on the widened streams; each result is rounded once.
     * @param received Partial result of the peer that is still to be added to a BF16 block, rounded once as the collective would, or null.
     */
    __device__ __forceinline__ void writeBF16(const HCWriteArgs &h, unsigned rows, bool block16 = false, const std::uint16_t *received = nullptr)
    {
        if (h.hc != 4 || h.hidden != static_cast<int>(kHidden) || h.trunk != h.output ||
            (reinterpret_cast<std::uintptr_t>(h.block) & 15u) || (reinterpret_cast<std::uintptr_t>(h.trunk) & 15u))
            cuda_detail::invalidDeviceState();
        constexpr unsigned quads = kHidden / 4u;
        for (auto q = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; q < std::size_t(rows) * quads;
             q += std::size_t(gridDim.x) * blockDim.x)
        {
            const std::size_t r = q / quads;
            const unsigned d = static_cast<unsigned>(q % quads) * 4u;
            float4 block;
            if (block16)
            {
                uint2 w = *reinterpret_cast<const uint2 *>(reinterpret_cast<const std::uint16_t *>(h.block) + r * kHidden + d);
                if (received)
                {
                    const uint2 y = *reinterpret_cast<const uint2 *>(received + r * kHidden + d);
                    w = make_uint2(::llaminar2::cuda::inline_bank_sum::addPair(w.x, y.x), ::llaminar2::cuda::inline_bank_sum::addPair(w.y, y.y));
                }
                block = make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                    __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u));
            }
            else block = *reinterpret_cast<const float4 *>(h.block + r * kHidden + d);
            auto *const base = row16(h.trunk, r) + d;
            float4 x[4];
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
            {
                const uint2 w = *reinterpret_cast<const uint2 *>(base + j * kHidden);
                x[j] = make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                    __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u));
            }
            const float *post = h.post + r * 4u;
            const float *comb = h.comb + r * 16u;
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k)
            {
                const float p = post[k];
                float4 y = make_float4(p * block.x, p * block.y, p * block.z, p * block.w);
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j)
                {
                    const float c = comb[j * 4u + k];
                    y = make_float4(fmaf(c, x[j].x, y.x), fmaf(c, x[j].y, y.y), fmaf(c, x[j].z, y.z), fmaf(c, x[j].w, y.w));
                }
                *reinterpret_cast<uint2 *>(base + k * kHidden) = make_uint2(roundPair(y.x, y.y), roundPair(y.z, y.w));
            }
        }
    }
    /**
     * @brief DSpark observation of a BF16 trunk that writeBF16() has just completed: for every retained row and column the mean
     * of the four streams as the next layer reads them. Each stream is widened to FP32; they are added in stream order,
     * starting with stream zero, and the sum is divided by four.
     *
     * The columns are dealt to the threads exactly as in writeBF16(), so a thread reads only what it stored itself and no
     * barrier stands between the two passes. Only tap layers bind a tape; every other layer keeps writeBF16() alone.
     * @param rows Active rows. The last min(rows, tape.retainedRows) of them are kept, the first of these in tape row zero.
     * @tparam Tape DSparkHCTapeView: bank, retainedRows, layers, ordinal.
     */
    template <class Tape>
    __device__ __forceinline__ void tapeBF16(const HCWriteArgs &h, unsigned rows, const Tape &tape)
    {
        if (h.hc != 4 || h.hidden != static_cast<int>(kHidden) || tape.retainedRows <= 0) cuda_detail::invalidDeviceState();
        constexpr unsigned quads = kHidden / 4u;
        const unsigned kept = static_cast<unsigned>(tape.retainedRows), skip = rows > kept ? rows - kept : 0u;
        for (auto q = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; q < std::size_t(rows) * quads;
             q += std::size_t(gridDim.x) * blockDim.x)
        {
            const std::size_t r = q / quads;
            if (r < skip) continue;
            const unsigned d = static_cast<unsigned>(q % quads) * 4u;
            const auto *const base = row16(h.trunk, r) + d;
            float4 sum;
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
            {
                const uint2 w = *reinterpret_cast<const uint2 *>(base + j * kHidden);
                const float4 x = make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                    __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u));
                // Stream zero is taken as it is: adding it to zero would turn a negative zero into a positive one.
                sum = j ? make_float4(__fadd_rn(sum.x, x.x), __fadd_rn(sum.y, x.y), __fadd_rn(sum.z, x.z), __fadd_rn(sum.w, x.w)) : x;
            }
            float *const out = tape.bank + ((r - skip) * static_cast<std::size_t>(tape.layers) + tape.ordinal) * kHidden + d;
            out[0] = __fdiv_rn(sum.x, 4.0f);
            out[1] = __fdiv_rn(sum.y, 4.0f);
            out[2] = __fdiv_rn(sum.z, 4.0f);
            out[3] = __fdiv_rn(sum.w, 4.0f);
        }
    }
    /**
     * @brief Terminal HC write: BF16 streams in, the original FP32 trunk out, in place.
     * The 256 logical threads land the row in shared memory before any of them publishes over it.
     */
    __device__ __forceinline__ void writeWiden(const HCWriteArgs &h, unsigned rows, Image &image, bool block16 = false)
    {
        const unsigned t = threadIdx.x;
        if (t >= kLogical) return;
        if (h.hc != 4 || h.hidden != static_cast<int>(kHidden) || h.trunk != h.output) cuda_detail::invalidDeviceState();
#pragma unroll 1
        for (unsigned r = blockIdx.x; r < rows; r += gridDim.x)
        {
            const std::uint16_t *x = row16(h.trunk, r);
#pragma unroll 4
            for (unsigned i = t; i < kWidth; i += kLogical) image.row[i] = widen(x[i]);
            join();
            const float *post = h.post + static_cast<std::size_t>(r) * 4u;
            const float *comb = h.comb + static_cast<std::size_t>(r) * 16u;
            float *out = h.output + static_cast<std::size_t>(r) * kWidth;
#pragma unroll 1
            for (unsigned d = t; d < kHidden; d += kLogical)
            {
                const float block = block16
                    ? widen(reinterpret_cast<const std::uint16_t *>(h.block)[static_cast<std::size_t>(r) * kHidden + d])
                    : h.block[static_cast<std::size_t>(r) * kHidden + d];
                const float x0 = image.row[d], x1 = image.row[kHidden + d], x2 = image.row[2u * kHidden + d],
                    x3 = image.row[3u * kHidden + d];
#pragma unroll
                for (unsigned k = 0; k < 4u; ++k)
                {
                    float y = post[k] * block;
                    y = fmaf(comb[k], x0, y);
                    y = fmaf(comb[4u + k], x1, y);
                    y = fmaf(comb[8u + k], x2, y);
                    y = fmaf(comb[12u + k], x3, y);
                    out[k * kHidden + d] = y;
                }
            }
            // Each thread's next-row stores to image.row touch only the indices it alone reads.
        }
    }
}

namespace llaminar2::deepseek4::cuda::hc_row
{
    /** @brief one bulk-delivered BF16 trunk row per owner warp, and each owner's transaction barrier. */
    template<unsigned Owners>
    struct RowBank
    {
        std::uint16_t row[Owners][kWidth];
        std::uint64_t arrived[Owners];
    };
    __device__ __forceinline__ unsigned bankAddress(const void *p)
    {
        return static_cast<unsigned>(__cvta_generic_to_shared(p));
    }
    /** @brief The eight BF16 values of one 16-byte word, widened exactly. */
    __device__ __forceinline__ void widen8(const uint4 w, float (&v)[8])
    {
        v[0] = __uint_as_float(w.x << 16); v[1] = __uint_as_float(w.x & 0xffff0000u);
        v[2] = __uint_as_float(w.y << 16); v[3] = __uint_as_float(w.y & 0xffff0000u);
        v[4] = __uint_as_float(w.z << 16); v[5] = __uint_as_float(w.z & 0xffff0000u);
        v[6] = __uint_as_float(w.w << 16); v[7] = __uint_as_float(w.w & 0xffff0000u);
    }
    /**
     * @brief The original 256-leaf tree when lane c holds the partials of leaves 8c .. 8c+7.
     * Lane L first collects leaves L+32p (held by lane L/8+4p at index L%8), then replays hc_warp's tree.
     */
    __device__ __forceinline__ float leafTree(const float (&part)[8], unsigned lane)
    {
        float t[hc_warp::kParts];
#pragma unroll
        for (unsigned p = 0; p < hc_warp::kParts; ++p)
        {
            float got = 0.0f;
#pragma unroll
            for (unsigned i = 0; i < 8u; ++i)
            {
                const float c = __shfl_sync(0xffffffffu, part[i], (lane >> 3) + 4u * p);
                got = (lane & 7u) == i ? c : got;
            }
            t[p] = got;
        }
        return hc_warp::originalBlockSum(t);
    }
    /** @brief The original mix chain of the four streams for this lane's eight adjacent columns. */
    __device__ __forceinline__ void mix8(const uint4 (&w)[4], float p0, float p1, float p2, float p3, float (&y)[8])
    {
        float e[4][8];
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) widen8(w[s], e[s]);
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i)
        {
            float v = fmaf(p0, e[0][i], 0.0f);
            v = fmaf(p1, e[1][i], v);
            v = fmaf(p2, e[2][i], v);
            y[i] = fmaf(p3, e[3][i], v);
        }
    }
    /**
     * @brief Publish every live row of a BF16 trunk; warp w < Owners of each CTA owns rows blockIdx*Owners + w (mod).
     * Same values as publishRows<false, .>(…, TrunkIO::BF16, codes, scales) with a BF16 RN publish into @p plane:
     * identical leaf chains, trees, coefficients and pack rule. Lane c carries leaves 8c..8c+7 (one 16-byte shared
     * load per 256-value stripe); loads are issued ahead of their arithmetic so no chain waits on memory.
     * The FP32 output row is not stored (both fused callers consume @p plane and @p codes only).
     */
    template<unsigned Owners>
    __device__ __forceinline__ void publishRowsBF16(const HCReadArgs &a, unsigned rows, RowBank<Owners> &bank,
        std::uint16_t *plane, unsigned char *codes = nullptr, float *scales = nullptr)
    {
        // Private reads of the launch coordinates: this phase shares no long-lived value with the megakernel around
        // it (ptxas spilled the megakernel's own thread/block/grid values across the routed tiles otherwise).
        unsigned thread, block, blocks;
        asm volatile("mov.u32 %0, %tid.x;" : "=r"(thread));
        asm volatile("mov.u32 %0, %ctaid.x;" : "=r"(block));
        asm volatile("mov.u32 %0, %nctaid.x;" : "=r"(blocks));
        const unsigned owner = thread / 32u, lane = thread & 31u;
        if (owner >= Owners) return;
        if ((reinterpret_cast<std::uintptr_t>(plane) & 15u) || (reinterpret_cast<std::uintptr_t>(codes) & 7u)) cuda_detail::invalidDeviceState();
        const uint4 *const x = reinterpret_cast<const uint4 *>(bank.row[owner]) + lane; // this lane's word of stripe 0
        constexpr unsigned stripe = kLogical / 8u, stream = kHidden / 8u;               // in 16-byte words
        const unsigned barrier = bankAddress(&bank.arrived[owner]);
        if (!lane)
        {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barrier) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncwarp();
        unsigned parity = 0u;
#pragma unroll 1
        for (unsigned r = block * Owners + owner; r < rows; r += blocks * Owners, parity ^= 1u)
        {
            // Lane zero issues one row transaction and owns the barrier expectation.
            if (!lane)
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(barrier), "r"(2u * kWidth) : "memory");
            if (!lane)
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %3, [%2];"
                    :: "r"(bankAddress(bank.row[owner])),
                       "l"(reinterpret_cast<const unsigned char *>(row16(a.trunk, r))),
                       "r"(barrier), "r"(2u * kWidth) : "memory");
            asm volatile("{\n\t.reg .pred done;\n\twait:\n\tmbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n\t@!done bra wait;\n\t}"
                :: "r"(barrier), "r"(parity) : "memory");
            float s[8] = {};
#pragma unroll 1
            for (unsigned k = 0; k < kWidth / kLogical; k += 4u)
            {
                uint4 w[4];
#pragma unroll
                for (unsigned q = 0; q < 4u; ++q) w[q] = x[stripe * (k + q)];
#pragma unroll
                for (unsigned q = 0; q < 4u; ++q)
                {
                    float v[8];
                    widen8(w[q], v);
#pragma unroll
                    for (unsigned i = 0; i < 8u; ++i) s[i] = fmaf(v[i], v[i], s[i]);
                }
            }
            float pre = 0.0f;
            {
                const float ss = leafTree(s, lane);
                const float rs = cuda_detail::originalRMSInverse(ss, static_cast<int>(kWidth), a.normEps);
                const float *m = a.mixes + static_cast<std::size_t>(r) * 24u;
                if (lane < 4u) pre = math::sigmoid(m[lane] * rs * a.scale[0] + a.base[lane]) + a.hcEps;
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
            __syncwarp();
            const float p0 = __shfl_sync(0xffffffffu, pre, 0), p1 = __shfl_sync(0xffffffffu, pre, 1);
            const float p2 = __shfl_sync(0xffffffffu, pre, 2), p3 = __shfl_sync(0xffffffffu, pre, 3);
#pragma unroll
            for (unsigned i = 0; i < 8u; ++i) s[i] = 0.0f;
#pragma unroll 1
            for (unsigned j = 0; j < kHidden / kLogical; j += 2u)
            {
                uint4 w[2][4];
#pragma unroll
                for (unsigned q = 0; q < 2u; ++q)
#pragma unroll
                    for (unsigned t = 0; t < 4u; ++t) w[q][t] = x[stream * t + stripe * (j + q)];
#pragma unroll
                for (unsigned q = 0; q < 2u; ++q)
                {
                    float y[8];
                    mix8(w[q], p0, p1, p2, p3, y);
                    if (a.mixed)
#pragma unroll
                        for (unsigned i = 0; i < 8u; ++i)
                            a.mixed[static_cast<std::size_t>(r) * kHidden + kLogical * (j + q) + 8u * lane + i] = y[i];
#pragma unroll
                    for (unsigned i = 0; i < 8u; ++i) s[i] = fmaf(y[i], y[i], s[i]);
                }
            }
            const float inv = cuda_detail::originalRMSInverse(leafTree(s, lane), static_cast<int>(kHidden), a.outputEps);
            // Output pass: the mix is recomputed from the image (same chain). The 16 lanes of a half warp hold one
            // K128 group of the retired pack pass: floor, power-of-two scale, saturating RN E4M3.
#pragma unroll 1
            for (unsigned j = 0; j < kHidden / kLogical; ++j)
            {
                const unsigned d = kLogical * j + 8u * lane;
                uint4 w[4];
#pragma unroll
                for (unsigned t = 0; t < 4u; ++t) w[t] = x[stream * t + stripe * j];
                float gain[8], y[8];
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i) gain[i] = a.gain[d + i];
                mix8(w, p0, p1, p2, p3, y);
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i) y[i] = (y[i] * inv) * gain[i];
                const uint4 words = make_uint4(roundPair(y[0], y[1]), roundPair(y[2], y[3]), roundPair(y[4], y[5]), roundPair(y[6], y[7]));
                *reinterpret_cast<uint4 *>(plane + static_cast<std::size_t>(r) * kHidden + d) = words;
                if (!codes) continue;
                float value[8], peak = 1e-4f;
                widen8(words, value);
                bool finite = true;
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i)
                {
                    peak = fmaxf(peak, fabsf(value[i]));
                    finite = finite && isfinite(value[i]);
                }
                if (__any_sync(0xffffffffu, !finite)) __trap();
#pragma unroll
                for (unsigned step = 8; step; step /= 2)
                    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
                const unsigned bits = (__float_as_uint(__fdiv_rn(peak, 448.f)) + 0x7fffffu) & 0x7f800000u;
                if (!(lane & 15u)) scales[static_cast<std::size_t>(r) * (kHidden / 128u) + 2u * j + (lane >> 4)] = __uint_as_float(bits);
                // The scale is a power of two: its reciprocal is exact, so the product equals the retired quotient,
                // and the saturating RN conversion of a value inside +-448 equals the clamped software conversion.
                const float inverse = __uint_as_float(0x7f000000u - bits);
                std::uint16_t pair[4];
#pragma unroll
                for (unsigned i = 0; i < 4u; ++i)
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(pair[i])
                        : "f"(__fmul_rn(value[2u * i], inverse)), "f"(__fmul_rn(value[2u * i + 1u], inverse)));
                *reinterpret_cast<uint2 *>(codes + static_cast<std::size_t>(r) * kHidden + d) = make_uint2(
                    static_cast<unsigned>(pair[0]) | (static_cast<unsigned>(pair[1]) << 16),
                    static_cast<unsigned>(pair[2]) | (static_cast<unsigned>(pair[3]) << 16));
            }
            __syncwarp(); // every lane has read the image before lane 0 requests the next row over it
        }
        if (!lane) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(barrier) : "memory");
    }
}
