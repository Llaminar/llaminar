#pragma once
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cuda_bf16.h>
#include <cstdint>

namespace llaminar2::deepseek4::cuda::shared_fp8 {
// One converged warpgroup owns eight columns; only row zero is live.
// A is loaded into registers, B occupies one private K128 bank per group.
struct alignas(128) ResidentB8 { unsigned char bytes[8 * 128]; };

__device__ __forceinline__ void projectResident8(ResidentB8 &bank,
    const unsigned char *codes, const float *scales, const unsigned char *weights,
    const unsigned char *exponents, unsigned reduction, float *output)
{
    using namespace cute;
    using E = float_e4m3_t;
    using Op = SM90::GMMA::MMA_64x8x32_F32E4M3E4M3_RS_TN<>;
    using B = decltype(tile_to_shape(SM90::GMMA::Layout_K_SW128_Atom<E>{}, Shape<_8,_128>{}));
    const unsigned lane = threadIdx.x % 128u;
    auto thr = make_tiled_mma(Op{}).get_slice(lane);
    auto ac = thr.partition_A(make_identity_tensor(Shape<_64,_32>{}));
    auto cc = thr.partition_C(make_identity_tensor(Shape<_64,_8>{}));
    auto b = make_tensor(make_smem_ptr(reinterpret_cast<E *>(bank.bytes)), B{});
    auto fb = thr.make_fragment_B(thr.partition_B(b));
    float acc[4]{};
    // Both groups can advance independently, including on an odd tile tail.
    const unsigned barrier = 1u + threadIdx.x / 128u;
    for (unsigned k = 0; k < reduction; k += 128u) {
        const unsigned col = lane / 16u, off = (lane % 16u) * 8u;
        *reinterpret_cast<uint2 *>(&b(col, off)) =
            *reinterpret_cast<const uint2 *>(weights + col * reduction + k + off);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(barrier) : "memory");
        float part[4]{};
        for (auto &v : part) warpgroup_fence_operand(v);
        warpgroup_arrive();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            std::uint32_t a[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                auto [row, inner] = ac(i * 4);
                a[i] = int(row) == 0 ? *reinterpret_cast<const std::uint32_t *>(codes + k + j * 32 + int(inner)) : 0u;
            }
            Op::fma(a[0], a[1], a[2], a[3], fb(0,0,j), part[0], part[1], part[2], part[3]);
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        for (auto &v : part) warpgroup_fence_operand(v);
        const float scale = scales[k / 128u] * __uint_as_float(unsigned(exponents[k / 128u]) << 23u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            auto [row, column] = cc(i);
            if (int(row) == 0) acc[i] = __fmaf_rn(part[i], scale, acc[i]);
        }
        asm volatile("bar.sync %0, 128;" :: "r"(barrier) : "memory");
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto [row, col] = cc(i);
        if (int(row) == 0) output[int(col)] = __bfloat162float(__float2bfloat16_rn(acc[i]));
    }
}
/** @brief Split K128 panels across the CTA and fold raw partials in ascending order. */
__device__ __forceinline__ void projectSplitGateUp(ResidentB8 (&banks)[2], float *deferred,
    const unsigned char *codes, const float *scales, const unsigned char *weights,
    const unsigned char *exponents, float *output)
{
    using namespace cute;
    using E = float_e4m3_t;
    using Op = SM90::GMMA::MMA_64x8x32_F32E4M3E4M3_RS_TN<>;
    using B = decltype(tile_to_shape(SM90::GMMA::Layout_K_SW128_Atom<E>{}, Shape<_8,_128>{}));
    constexpr unsigned reduction = 4096, half = reduction / 2;
    const unsigned group = threadIdx.x / 128u;
    auto &bank = banks[group];
    const unsigned lane = threadIdx.x % 128u;
    auto thr = make_tiled_mma(Op{}).get_slice(lane);
    auto ac = thr.partition_A(make_identity_tensor(Shape<_64,_32>{}));
    auto cc = thr.partition_C(make_identity_tensor(Shape<_64,_8>{}));
    auto b = make_tensor(make_smem_ptr(reinterpret_cast<E *>(bank.bytes)), B{});
    auto fb = thr.make_fragment_B(thr.partition_B(b));
    float acc[4]{};
    // Both groups can advance independently, including on an odd tile tail.
    const unsigned barrier = 1u + threadIdx.x / 128u;
    const unsigned col = lane / 16u, off = (lane % 16u) * 8u;
    const auto *panelBase = weights + col * reduction + group * half + off;
    uint2 next = *reinterpret_cast<const uint2 *>(panelBase);
    for (unsigned panel = 0; panel < 16; ++panel) {
        const unsigned k = group * half + panel * 128u;
        *reinterpret_cast<uint2 *>(&b(col, off)) = next;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(barrier) : "memory");
        if (panel + 1 < 16)
            asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                : "=r"(next.x), "=r"(next.y) : "l"(panelBase + (panel + 1) * 128u) : "memory");
        float part[4]{};
        for (auto &v : part) warpgroup_fence_operand(v);
        warpgroup_arrive();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            std::uint32_t a[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                auto [row, inner] = ac(i * 4);
                a[i] = int(row) == 0 ? *reinterpret_cast<const std::uint32_t *>(codes + k + j * 32 + int(inner)) : 0u;
            }
            Op::fma(a[0], a[1], a[2], a[3], fb(0,0,j), part[0], part[1], part[2], part[3]);
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        for (auto &v : part) warpgroup_fence_operand(v);
        const float scale = scales[k / 128u] * __uint_as_float(unsigned(exponents[k / 128u]) << 23u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            auto [row, column] = cc(i);
            if (int(row) == 0) {
                if (group == 0) acc[i] = __fmaf_rn(part[i], scale, acc[i]);
                else deferred[panel * 8 + int(column)] = part[i];
            }
        }
        asm volatile("bar.sync %0, 128;" :: "r"(barrier) : "memory");
    }
    __syncthreads();
    if (group == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            auto [row, col] = cc(i);
            if (int(row) == 0) {
                const auto *raw = deferred;
#pragma unroll
                for (unsigned p = 0; p < 16; ++p) {
                    const float scale = scales[p + 16] * __uint_as_float(unsigned(exponents[p + 16]) << 23u);
                    acc[i] = __fmaf_rn(raw[p * 8 + int(col)], scale, acc[i]);
                }
                output[int(col)] = __bfloat162float(__float2bfloat16_rn(acc[i]));
            }
        }
    }
    // The following tile may reuse the retired bank only after the fold.
    __syncthreads();
}
} // namespace llaminar2::deepseek4::cuda::shared_fp8
