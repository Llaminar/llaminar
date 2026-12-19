#pragma once
/** @file CUDADeepSeekV4PrefillHCMixerCompensated.cuh
 * @brief Three-product HC mixer for the counted Hopper grouped post owner.
 *
 * Both operands start in FP32. Keep the leading BF16 value and a BF16
 * approximation to its rounding error in registers. For each ascending K16
 * issue high/high, high/low, low/high into the same FP32 accumulator. The
 * low/low term is omitted: this is neither ordered FP32 nor single-term BF16.
 */
#include <cuda_bf16.h>

namespace llaminar2::deepseek4::cuda::post_attention::mixer_compensated
{
    /** @brief Two adjacent lanes of an operand, packed low-index-first for MMA. */
    struct Pair
    {
        unsigned high, residual;
    };

    __device__ __forceinline__ Pair split(const float *p)
    {
        const float2 v = *reinterpret_cast<const float2 *>(p);
        const auto h = __floats2bfloat162_rn(v.x, v.y);
        const auto f = __bfloat1622float2(h);
        const auto l = __floats2bfloat162_rn(__fsub_rn(v.x, f.x), __fsub_rn(v.y, f.y));
        const auto pack = [](__nv_bfloat162 x) {
            return __bfloat16_as_ushort(x.x) | (unsigned(__bfloat16_as_ushort(x.y)) << 16);
        };
        return {pack(h), pack(l)};
    }

    /** @brief One warp owns 32 rows x 24 real columns of one K2048 partition.
     * @param parts The not-yet-published rounded router bank. Each partition
     * writes only its live rows, with no gaps or duplicate destinations.
     * @param grid The enclosing post grid; the caller joins again after the
     * final ordered fold, before HC read and the first router publication.
     */
    __device__ __forceinline__ void project(const wave::ResidentProjectionWave<1> &arg,
        unsigned rows, float *parts, cooperative_groups::grid_group grid, bool bf16Rows = false)
    {
        constexpr unsigned k = 16384, n = 24, partitions = 8, kPart = k / partitions;
        const auto &p = arg.projections[0];
        if (arg.count != 1 || arg.packs || arg.reduction != k || p.columns != n ||
            p.kind != wave::ResidentProjectionEncoding::F32) cuda_detail::invalidDeviceState();
        const auto *weights = static_cast<const float *>(p.floating);
        const unsigned warp = threadIdx.x / 32u, lane = threadIdx.x % 32u, warps = blockDim.x / 32u;
        // Four consecutive lanes cover a row of eight columns. The two halves
        // of a K16 slice are eight FP32 elements apart for both operands.
        const unsigned g = lane / 4u, t = 2u * (lane % 4u);
        for (auto work = blockIdx.x * warps + warp; work < partitions * ((rows + 31u) / 32u);
             work += gridDim.x * warps)
        {
            const unsigned first = work / partitions * 32u, part = work % partitions;
            float acc[2][3][4]{};
            // one K16 step of operands in flight. request() only loads (the splits happen at use).
            struct Step { float2 x[4][2]; unsigned x16[4][2]; float2 w[3][2]; };
            const auto request = [&](unsigned base) {
                Step s;
#pragma unroll
                for (unsigned r = 0; r < 4; ++r)
                {
                    const unsigned row = min(first + 8u * r + g, rows - 1u);
#pragma unroll
                    for (unsigned h = 0; h < 2; ++h)
                        if (bf16Rows)
                            s.x16[r][h] = *reinterpret_cast<const unsigned *>(reinterpret_cast<const std::uint16_t *>(arg.input) +
                                std::size_t(row) * 2u * k + base + t + 8u * h);
                        else s.x[r][h] = *reinterpret_cast<const float2 *>(arg.input + std::size_t(row) * k + base + t + 8u * h);
                }
#pragma unroll
                for (unsigned col = 0; col < 3; ++col)
#pragma unroll
                    for (unsigned h = 0; h < 2; ++h)
                        s.w[col][h] = *reinterpret_cast<const float2 *>(weights + std::size_t(8u * col + g) * k + base + t + 8u * h);
                return s;
            };
            const auto splitValue = [](float2 v) {
                const auto h = __floats2bfloat162_rn(v.x, v.y);
                const auto f = __bfloat1622float2(h);
                const auto l = __floats2bfloat162_rn(__fsub_rn(v.x, f.x), __fsub_rn(v.y, f.y));
                const auto pack = [](__nv_bfloat162 x) {
                    return __bfloat16_as_ushort(x.x) | (unsigned(__bfloat16_as_ushort(x.y)) << 16);
                };
                return Pair{pack(h), pack(l)};
            };
            Step next = request(part * kPart);
#pragma unroll 1
            for (unsigned base = part * kPart; base < (part + 1u) * kPart; base += 16u)
            {
                const Step now = next;
                if (base + 16u < (part + 1u) * kPart) next = request(base + 16u);
                Pair a[2][4];
#pragma unroll
                for (unsigned r = 0; r < 4; ++r)
                {
                    const unsigned row = first + 8u * r + g;
                    // a stored BF16 row is already the leading value; its residual is zero.
                    const auto load = [&](unsigned h) {
                        return bf16Rows ? Pair{now.x16[r][h], 0u} : splitValue(now.x[r][h]);
                    };
                    a[r / 2][r % 2] = row < rows ? load(0u) : Pair{};
                    a[r / 2][2 + r % 2] = row < rows ? load(1u) : Pair{};
                }
#pragma unroll
                for (unsigned col = 0; col < 3; ++col)
                {
                    const auto b0 = splitValue(now.w[col][0]), b1 = splitValue(now.w[col][1]);
#pragma unroll
                    for (unsigned r = 0; r < 2; ++r)
                    {
                        auto &c = acc[r][col];
                        const auto mma = [&](unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned w0, unsigned w1) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(w0), "r"(w1));
                        };
                        const auto &x = a[r];
                        mma(x[0].high, x[1].high, x[2].high, x[3].high, b0.high, b1.high);
                        mma(x[0].high, x[1].high, x[2].high, x[3].high, b0.residual, b1.residual);
                        if (!bf16Rows)
                        mma(x[0].residual, x[1].residual, x[2].residual, x[3].residual, b0.high, b1.high);
                    }
                }
            }
#pragma unroll
            for (unsigned r = 0; r < 4; ++r)
#pragma unroll
                for (unsigned col = 0; col < 3; ++col)
                {
                    const unsigned row = first + 8u * r + g;
                    if (row >= rows) continue;
                    const auto &c = acc[r / 2][col];
                    const auto offset = (std::size_t(part) * rows + row) * n + 8u * col + t;
                    *reinterpret_cast<float2 *>(parts + offset) = make_float2(c[2 * (r % 2)], c[2 * (r % 2) + 1]);
                }
        }
        grid.sync();
        for (auto cell = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; cell < std::size_t(rows) * n;
             cell += std::size_t(gridDim.x) * blockDim.x)
        {
            float result = parts[cell];
#pragma unroll
            for (unsigned part = 1; part < partitions; ++part)
                result = __fadd_rn(result, parts[std::size_t(part) * rows * n + cell]);
            p.output[cell] = result;
        }
    }
}
