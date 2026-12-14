/** @file CUDADeepSeekV4GroupedFP8Tile.cuh
 * @brief Diagnostic Hopper FP8 routed tile with independently scaled K128 groups.
 */
#pragma once
#include "tensors/MXFP4Format.h"
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

namespace llaminar2::grouped_fp8
{
using namespace cute;
using Op = SM90::GMMA::MMA_64x64x32_F32E4M3E4M3_RS_TN<>;
struct alignas(1024) Scratch
{
    unsigned char codes[8][64 * 32];
    float scales[128];
};

struct Matrix { const std::uint8_t *packed, *exponent; };
struct Panel
{
    Matrix first, second;
    int groupRow, liveRows, column, n, k;
    std::uint16_t *middle;
    const float *weights;
    float *output;
    float operandLimit;
};
__device__ __forceinline__ unsigned sharedAddress(const void *p)
{
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void copySector(void *dst,const void *src,bool live=true)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
        "r"(sharedAddress(dst)),"l"(src),"r"(live?16:0) : "memory");
}
/** @brief Expand native E2M1 nibbles to E4M3 with a factor of 32 folded out of the activation scale. */
__device__ __forceinline__ uint2 expandNative(unsigned x, unsigned exponent)
{
    const unsigned evenSign = (x << 4) & 0x80808080u;
    const unsigned oddSign = x & 0x80808080u;
    if (!exponent) return make_uint2(evenSign, oddSign);
    if (exponent > 255 || !mxfp4::exponentFitsRoutedE4M3(static_cast<std::uint8_t>(exponent))) __trap();
    const unsigned lo = 0x14100800u + (exponent - 117) * 0x08080800u;
    const unsigned hi = 0x24201c18u + (exponent - 117) * 0x08080808u;
    const unsigned selector = x & 0x77777777u;
    unsigned low, high;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(low) : "r"(lo), "r"(hi), "r"(selector));
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(high) : "r"(lo), "r"(hi), "r"(selector >> 16));
    // Permute expanded magnitudes; signs already occupy the native parity lanes.
    return make_uint2(__byte_perm(low, high, 0x6420) | evenSign,
                      __byte_perm(low, high, 0x7531) | oddSign);
}

template<std::size_t... I>
__device__ __forceinline__ void step(uint4 w, uint64_t desc, float *acc, std::index_sequence<I...>)
{
    Op::fma(w.x, w.y, w.z, w.w, desc, acc[I]...);
}

__device__ __forceinline__ float roundBF16(float x)
{
    return __bfloat162float(__float2bfloat16_rn(x));
}

/** @brief Quantize one row-major K128 group per warp, once per live plane. */
__device__ __forceinline__ void pack(const std::uint16_t *src, unsigned char *codes,
    float *scales, unsigned rows, unsigned width, const float *hidden = nullptr)
{
    const unsigned lane = threadIdx.x % 32, warps = blockDim.x / 32;
    for (unsigned group = blockIdx.x * warps + threadIdx.x / 32;
         group < rows * (width / 128); group += gridDim.x * warps)
    {
        const unsigned base = group * 128 + lane * 4;
        float values[4], peak = 0;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
        {
            values[j] = hidden ? roundBF16(hidden[base + j]) :
                __uint_as_float(unsigned(src[base + j]) << 16);
            peak = fmaxf(peak, fabsf(values[j]));
        }
        for (int d = 16; d; d >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
        // Approximate division can move a value across an E4M3 rounding tie.
        const float scale = fmaxf(__fdiv_rn(peak, 448.f), 1.e-30f);
        // Down packs in place: a warp owns the whole 256-byte BF16 group.
        // Finish every source load before reusing its first 132 bytes.
        auto *dst = hidden ? codes + group * 128 : codes + group * 256;
        if (!hidden) __syncwarp();
        if (!lane)
        {
            auto *groupScale = hidden ? scales + group : reinterpret_cast<float *>(dst + 128);
            *groupScale = scale * .03125f;
        }
        unsigned word = 0;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            word |= unsigned(__nv_cvt_float_to_fp8(__fdiv_rn(values[j], scale), __NV_SATFINITE, __NV_E4M3)) << (8 * j);
        *reinterpret_cast<unsigned *>(dst + lane * 4) = word;
    }
}

/** @brief Two warpgroups consume one activation panel and different N stripes.
 * Only the first warpgroup stages data. Both must enter every CTA barrier,
 * including on tails. Each lane promotes four K32 products per K128 scale.
 */
template<bool GateUp, class SwiGLU>
__device__ __forceinline__ void project(Scratch &scratch, const Panel &p,
    const unsigned char *codes, const float *scales, const int *originalSlots,
    unsigned originalSlotCount, SwiGLU swiglu)
{
    using F = float_e4m3_t;
    using L = decltype(tile_to_shape(SM90::GMMA::Layout_K_SW32_Atom<F>{}, Shape<_64, _32>{}));
    const unsigned tid = threadIdx.x % 128;
    const bool producer = threadIdx.x < 128;
    const auto sync = [] { __syncthreads(); };
    const auto thr = make_tiled_mma(Op{}).get_slice(tid);
    const auto ac = thr.partition_A(make_identity_tensor(Shape<_64, _32>{}));
    const auto cc = thr.partition_C(make_identity_tensor(Shape<_64, _64>{}));
    for (int panel = 0; panel < p.liveRows; panel += 64)
    {
        const int rows = min(p.liveRows - panel, 64);
        float accum[32]{};
        const auto fetch = [&](int b) {
            {
                const unsigned r = tid / 2, col = 16 * (tid % 2);
                const bool live = r < unsigned(rows);
                unsigned group = 0;
                if (live)
                {
                    const unsigned groupedRow = p.groupRow + panel + r;
                    unsigned sourceRow = groupedRow;
                    if constexpr (GateUp)
                    {
                        const unsigned slot = static_cast<unsigned>(originalSlots[groupedRow]);
                        if (slot >= originalSlotCount) __trap();
                        sourceRow = slot / 6u;
                    }
                    group = sourceRow * (p.k / 128) + b;
                }
                const auto *groupCodes = codes + group * (GateUp ? 128 : 256);
                if (!col) scratch.scales[64 * (b & 1) + r] = !live ? 0.f :
                    (GateUp ? scales[group] : *reinterpret_cast<const float *>(groupCodes + 128));
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    auto tile = make_tensor(make_smem_ptr(reinterpret_cast<F *>(scratch.codes[4 * (b & 1) + j])), L{});
                    copySector(&tile(r, col), groupCodes + j * 32 + col, live);
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        {
        struct RawWeight { uint2 first, second; };
        const auto loadRawWeight = [&](int b, int j) {
            const auto word = [&](int idx) {
                auto [u, c] = ac(idx * 4);
                const auto matrix = GateUp && (int(u) & 8) ? p.second : p.first;
                const int col = p.column + (GateUp ? int(u) / 16 * 8 + int(u) % 8 : int(u));
                const int block = (4 * b + j) * p.n + col;
                const unsigned x = *reinterpret_cast<const unsigned *>(matrix.packed + 16 * block + (int(c) & 15));
                return make_uint2(x, matrix.exponent[block]);
            };
            return RawWeight{word(0), word(1)};
        };
        const auto decodeWeight = [&](RawWeight raw) {
            const auto p0 = expandNative(raw.first.x, raw.first.y);
            const auto p1 = expandNative(raw.second.x, raw.second.y);
            return make_uint4(p0.x, p1.x, p0.y, p1.y);
        };
        RawWeight next[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) next[j] = loadRawWeight(0, j);
        if (producer) fetch(0);
        #pragma unroll 1
        for (int b = 0; b < p.k / 128; ++b)
        {
            const int activationBank = b & 1;
            if (producer)
            {
            if (b + 1 < p.k / 128)
            {
                fetch(b + 1);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            }
            else
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            // Match the fixture's shared-memory publication edge before WGMMA.
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            }
            sync();
            {
                float part[32]{};
                #pragma unroll
                for (auto &v : part) warpgroup_fence_operand(v);
                uint4 decoded[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) decoded[j] = decodeWeight(next[j]);
                if (b + 1 < p.k / 128)
                {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) next[j] = loadRawWeight(b + 1, j);
                }
                // Publish all register operands before entering the WGMMA batch.
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    warpgroup_fence_operand(decoded[j].x);
                    warpgroup_fence_operand(decoded[j].y);
                    warpgroup_fence_operand(decoded[j].z);
                    warpgroup_fence_operand(decoded[j].w);
                }
                warpgroup_arrive();
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    auto tile = make_tensor(make_smem_ptr(reinterpret_cast<F *>(scratch.codes[4 * activationBank + j])), L{});
                    auto fb = thr.make_fragment_B(thr.partition_B(tile));
                    const uint4 w = decoded[j];
                    step(w, fb(0), part, std::make_index_sequence<32>{});
                }
                warpgroup_commit_batch();
                warpgroup_wait<0>();
                #pragma unroll
                for (auto &v : part) warpgroup_fence_operand(v);
                #pragma unroll
                for (int i = 0; i < 32; ++i)
                {
                    auto [u, v] = cc(i);
                    accum[i] += part[i] * scratch.scales[64 * activationBank + int(v)];
                }
            }
            sync();
        }
        }
        {
            #pragma unroll
            for (int i = 0; i < 32; ++i)
            {
                auto [u, v] = cc(i);
                if (int(v) >= rows || (GateUp && (int(u) & 8))) continue;
                const int row = p.groupRow + panel + int(v);
                const int col = p.column + (GateUp ? int(u) / 16 * 8 + int(u) % 8 : int(u));
                if constexpr (GateUp)
                    p.middle[row * p.n + col] = __bfloat16_as_ushort(__float2bfloat16_rn(
                        swiglu(roundBF16(accum[i]), roundBF16(accum[i ^ 2]), p.operandLimit)));
                else
                    p.output[row * p.n + col] = roundBF16(accum[i]) * p.weights[row];
            }
        }
        sync();
    }
}
} // namespace llaminar2::grouped_fp8
