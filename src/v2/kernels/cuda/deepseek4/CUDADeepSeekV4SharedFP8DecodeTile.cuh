/** @file CUDADeepSeekV4SharedFP8DecodeTile.cuh
 * @brief Diagonal FP8 WGMMA fragments and their shared partial bank.
 */
#pragma once
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace llaminar2::deepseek4::cuda::shared_fp8::diagonal
{
    // Each 64x8 matrix covers eight projections times eight K128 scale panels.
    // A is the immutable weight rows. B is eight successive activation panels.
    // Only the matching panel diagonal feeds the original ascending FP32 fold.
    struct alignas(128) Activation
    {
        unsigned char bytes[8 * 128];
    };
    struct Partials
    {
        Activation bank[4];
        float raw[32][8];
        float factor[32];
    };
    template <unsigned K>
    __device__ __noinline__ void project(Partials &s, const unsigned char *codes, const float *scales,
                                         const unsigned char *weights, const unsigned char *exponents, float *out)
    {
        using namespace cute;
        using E = float_e4m3_t;
        using Op = SM90::GMMA::MMA_64x8x32_F32E4M3E4M3_RS_TN<>;
        using B = decltype(tile_to_shape(SM90::GMMA::Layout_K_SW128_Atom<E>{}, Shape<_8, _128>{}));
        static_assert(K == 4096 || K == 1024);
        constexpr unsigned panels = K / 128;
        const unsigned lane = threadIdx.x % 128, group = threadIdx.x / 128;
        auto thr = make_tiled_mma(Op{}).get_slice(lane);
        auto ac = thr.partition_A(make_identity_tensor(Shape<_64, _32>{}));
        auto cc = thr.partition_C(make_identity_tensor(Shape<_64, _8>{}));
        constexpr unsigned passes = K == 4096 ? 2 : 1;
        const unsigned rowBase = K == 1024 ? group * 8 : 0;
        if constexpr (K == 1024)
        {
            weights += group * 8 * K;
            out += group * 8;
        }
        // The full tile fits the original CTA union. Each warpgroup owns
        // independent activation banks for both halves of GU. Issue both
        // weight sweeps before the single async-proxy publication below.
        unsigned payload[passes][4][4];
#pragma unroll
        for (unsigned pass = 0; pass < passes; ++pass)
        {
            const unsigned slot = group + pass * 2;
            const unsigned p = K == 4096 ? slot * 8 : 0;
            auto b = make_tensor(make_smem_ptr(reinterpret_cast<E *>(s.bank[slot].bytes)), B{});
            const unsigned col = lane / 16u, off = (lane % 16u) * 8u;
            *reinterpret_cast<uint2 *>(&b(col, off)) = *reinterpret_cast<const uint2 *>(codes + p * 128 + lane * 8);
            // One scale per K128 panel, not one late global load pair per
            // output and panel. The original FP32 multiplication is unchanged.
            if (lane < 8)
                s.factor[rowBase + p + lane] = scales[p + lane] * __uint_as_float(unsigned(exponents[p + lane]) << 23u);
            auto &a = payload[pass];
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    auto [row, inner] = ac(i * 4);
                    a[j][i] = *reinterpret_cast<const unsigned *>(weights + (int(row) % 8) * K +
                                                                  (p + int(row) / 8) * 128 + j * 32 + int(inner));
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0,128;" ::"r"(group + 1) : "memory");
        // Up to two disjoint accumulator chains, issued as a single warpgroup
        // batch. Nothing reads either result until the sole matching wait.
        float result[passes][4]{};
#pragma unroll
        for (auto &acc : result)
            for (auto &v : acc)
                warpgroup_fence_operand(v);
        warpgroup_arrive();
#pragma unroll
        for (unsigned pass = 0; pass < passes; ++pass)
        {
            const unsigned slot = group + pass * 2;
            auto b = make_tensor(make_smem_ptr(reinterpret_cast<E *>(s.bank[slot].bytes)), B{});
            auto fb = thr.make_fragment_B(thr.partition_B(b));
            auto &a = payload[pass];
            auto &part = result[pass];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                Op::fma(a[j][0], a[j][1], a[j][2], a[j][3], fb(0, 0, j), part[0], part[1], part[2], part[3]);
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
#pragma unroll
        for (auto &acc : result)
            for (auto &v : acc)
                warpgroup_fence_operand(v);
#pragma unroll
        for (unsigned pass = 0; pass < passes; ++pass)
        {
            const unsigned slot = group + pass * 2;
            const unsigned p = K == 4096 ? slot * 8 : 0;
            auto &part = result[pass];
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                auto [row, c] = cc(i);
                if (int(row) / 8 == int(c)) s.raw[rowBase + p + int(c)][int(row) % 8] = part[i];
            }
        }
        // For GU the 32-panel fold reads both groups. Down has two independent
        // eight-panel folds, each consuming only its group's own raw/factors.
        if constexpr (K == 1024)
            asm volatile("bar.sync %0,128;" ::"r"(group + 1) : "memory");
        else
            __syncthreads();
        if ((K == 1024 ? lane : threadIdx.x) < 8)
        {
            const unsigned col = lane;
            float sum = 0;
#pragma unroll
            for (unsigned p = 0; p < panels; ++p)
            {
                const float scale = s.factor[rowBase + p];
                sum = __fmaf_rn(s.raw[rowBase + p][col], scale, sum);
            }
            out[col] = __bfloat162float(__float2bfloat16_rn(sum));
        }
        if constexpr (K == 1024)
            asm volatile("bar.sync %0,128;" ::"r"(group + 1) : "memory");
        else
            __syncthreads();
    }
}
