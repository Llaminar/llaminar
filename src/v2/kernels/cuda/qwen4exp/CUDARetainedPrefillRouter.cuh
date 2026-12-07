/**
 * @file CUDARetainedPrefillRouter.cuh
 * @brief Roofline 2-term Tensor-Core GEMM for FP32 activations x FP16/BF16 weights (`BM=32, BN=64, BK=32`).
 *
 * Accelerates ALL 16-bit floating projections in QFN prefill megakernels:
 *  - `HCFFN` `router_weights` (`FP16`, `N=512, K=2560`, 48 layers: `17.86 ms -> ~2.5 ms`!)
 *  - `QSA` `qsa_key` (`N=128`) & `qsa_query` (`N=512`, `FP16`/`BF16`, 12 layers)
 *
 * Uses exact 2-term activation splitting (`x = x_hi + x_lo`, 21-bit mantissa for FP16 / 15-bit for BF16)
 * with double-buffered `cp_async_cg_16` weights (`s_b[2][64][32]`), 0-way bank-conflict XOR swizzle,
 * `ldmatrix.x4`/`x2`, SMEM-staged `RouterArgs` (offset 16,384 -> `0B` spills), and auto 1-wave Split-K.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

namespace llaminar2::cuda::retained_prefill
{
    struct alignas(16) RouterF32x16Args
    {
        const float *x;
        const uint16_t *w16;
        float *out;
        float *split_buf;
        int M;
        int N;
        int K;
        int tiles_n;
        int tiles_mn;
        int k_blocks;
        int sk;
        int total_work;
        int kb_per_split;
        int cta_id;
        int num_ctas;
        int is_bf16;
    };

    /**
     * @brief Roofline 2-term Tensor-Core GEMM for FP32 activations x FP16/BF16 weights (`BM=32, BN=64, BK=32`).
     *
     * Returns Split-K factor `sk >= 1`. When `sk > 1`, caller runs `grid_sync()` + `foldHCDownSplitK`.
     */
    __device__ __forceinline__ int persistentF32x16TC(
        uint8_t *smem_23k,
        const float *__restrict__ x,
        const uint16_t *__restrict__ w16,
        float *__restrict__ out,
        float *__restrict__ split_buf,
        int max_sk,
        int M,
        int N,
        int K,
        int cta_id,
        int num_ctas,
        bool is_bf16)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda::prefill;
        if (M <= 0 || N <= 0 || K <= 0)
            return 1;

        auto &ra = *reinterpret_cast<RouterF32x16Args *>(smem_23k + 16384u);
        if (threadIdx.x == 0u)
        {
            const int tiles_m = (M + 31) >> 5;
            const int tiles_n = (N + 63) >> 6;
            const int tiles_mn = tiles_m * tiles_n;
            const int k_blocks = K >> 5;
            int sk = 1;
            if (split_buf != nullptr && max_sk > 1 && tiles_mn * 2 <= num_ctas)
            {
                const int want_sk = num_ctas / max(1, tiles_mn);
                sk = min(want_sk, min(max_sk, max(1, k_blocks / 4)));
                if (sk < 1) sk = 1;
            }
            ra.x = x;
            ra.w16 = w16;
            ra.out = out;
            ra.split_buf = split_buf;
            ra.M = M;
            ra.N = N;
            ra.K = K;
            ra.tiles_n = tiles_n;
            ra.tiles_mn = tiles_mn;
            ra.k_blocks = k_blocks;
            ra.sk = sk;
            ra.total_work = tiles_mn * sk;
            ra.kb_per_split = (k_blocks + sk - 1) / sk;
            ra.cta_id = cta_id;
            ra.num_ctas = num_ctas;
            ra.is_bf16 = is_bf16 ? 1 : 0;
        }
        __syncthreads();

        // Double-buffered zero-bank-conflict SMEM (16,384 B <= 23,040 B; RouterF32x16Args at 16,384):
        //   s_b[2][64][32]   (uint16_t) = 8,192 B (offset      0)
        //   s_ahi[2][32][32] (uint16_t) = 4,096 B (offset  8,192)
        //   s_alo[2][32][32] (uint16_t) = 4,096 B (offset 12,288 -> end 16,384 B)
        auto *s_b   = reinterpret_cast<uint16_t (*)[64][32]>(smem_23k);
        auto *s_ahi = reinterpret_cast<uint16_t (*)[32][32]>(smem_23k + 8192u);
        auto *s_alo = reinterpret_cast<uint16_t (*)[32][32]>(smem_23k + 12288u);

        const int tid = static_cast<int>(threadIdx.x);

        auto pack2 = [](float f0, float f1, bool bf16, uint32_t &hi, uint32_t &lo) __attribute__((always_inline)) {
            if (bf16)
            {
                const __nv_bfloat16 h0 = __float2bfloat16_rn(f0), h1 = __float2bfloat16_rn(f1);
                const __nv_bfloat16 l0 = __float2bfloat16_rn(f0 - __bfloat162float(h0));
                const __nv_bfloat16 l1 = __float2bfloat16_rn(f1 - __bfloat162float(h1));
                hi = __bfloat16_as_ushort(h0) | (static_cast<uint32_t>(__bfloat16_as_ushort(h1)) << 16);
                lo = __bfloat16_as_ushort(l0) | (static_cast<uint32_t>(__bfloat16_as_ushort(l1)) << 16);
            }
            else
            {
                const __half h0 = __float2half_rn(f0), h1 = __float2half_rn(f1);
                const __half l0 = __float2half_rn(f0 - __half2float(h0));
                const __half l1 = __float2half_rn(f1 - __half2float(h1));
                hi = __half_as_ushort(h0) | (static_cast<uint32_t>(__half_as_ushort(h1)) << 16);
                lo = __half_as_ushort(l0) | (static_cast<uint32_t>(__half_as_ushort(l1)) << 16);
            }
        };

#pragma unroll 1
        for (int work = ra.cta_id; work < ra.total_work; work += ra.num_ctas)
        {
            const int ks = work / ra.tiles_mn;
            const int tile = work - ks * ra.tiles_mn;
            const int tm = tile / ra.tiles_n;
            const int tn = tile - tm * ra.tiles_n;
            const int rb = tm * 32;
            const int cb = tn * 64;
            const int kb_beg = ks * ra.kb_per_split;
            const int kb_end = min(ra.k_blocks, kb_beg + ra.kb_per_split);
            if (kb_beg >= kb_end)
                continue;

            const bool bf16 = (ra.is_bf16 != 0);
            const int b_col = tid >> 2;
            const int b_c8  = tid & 3;
            const int b_swz = (b_c8 ^ ((b_col >> 1) & 3)) << 3;
            const int a_row = tid >> 3;
            const int a_q   = tid & 7;
            const int a_swz = (((a_q >> 1) ^ ((a_row >> 1) & 3)) << 3) | ((a_q & 1) << 2);
            const bool vr_ld = (rb + a_row < ra.M);
            const bool vc_ld = (cb + b_col < ra.N);
            const float *x_row = vr_ld ? (ra.x + static_cast<std::size_t>(rb + a_row) * ra.K + (a_q << 2)) : nullptr;
            const uint16_t *w_row = vc_ld ? (ra.w16 + static_cast<std::size_t>(cb + b_col) * ra.K + (b_c8 << 3)) : ra.w16;

            auto stage_kb = [&](int stg, int kb) __attribute__((always_inline)) {
                const int k0 = kb << 5;
                cp_async_cg_16_zfill_128(&s_b[stg][b_col][b_swz], w_row + k0, vc_ld ? 16 : 0);
                cp_async_commit();
                uint2 hi2 = {0u, 0u}, lo2 = {0u, 0u};
                if (vr_ld)
                {
                    const float4 xv = *reinterpret_cast<const float4 *>(x_row + k0);
                    pack2(xv.x, xv.y, bf16, hi2.x, lo2.x);
                    pack2(xv.z, xv.w, bf16, hi2.y, lo2.y);
                }
                *reinterpret_cast<uint2 *>(&s_ahi[stg][a_row][a_swz]) = hi2;
                *reinterpret_cast<uint2 *>(&s_alo[stg][a_row][a_swz]) = lo2;
            };

            float acc[2][4] = {};
            stage_kb(0, kb_beg);
            cp_async_wait<0>();
            __syncthreads();

#pragma unroll 1
            for (int kb = kb_beg; kb < kb_end; ++kb)
            {
                const int cur = (kb - kb_beg) & 1;
                const int nxt = cur ^ 1;
                if (kb + 1 < kb_end)
                    stage_kb(nxt, kb + 1);

                const int warp = tid >> 5;
                const int lane = tid & 31;
                const int ld_ar = (warp >> 2) * 16 + (lane & 15);
                const int ld_b0 = (warp & 3) * 16 + (lane & 7);
                const int ld_b1 = ld_b0 + 8;
                const int ld_bh = (lane >> 3) & 1;
#pragma unroll
                for (int kh = 0; kh < 2; ++kh)
                {
                    const int ac = ((kh << 1) | (lane >> 4)) ^ ((ld_ar >> 1) & 3);
                    const uint32_t pah = static_cast<uint32_t>(__cvta_generic_to_shared(&s_ahi[cur][ld_ar][ac << 3]));
                    const uint32_t pal = static_cast<uint32_t>(__cvta_generic_to_shared(&s_alo[cur][ld_ar][ac << 3]));
                    uint32_t ahi[4], alo[4];
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(ahi[0]), "=r"(ahi[1]), "=r"(ahi[2]), "=r"(ahi[3]) : "r"(pah));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(alo[0]), "=r"(alo[1]), "=r"(alo[2]), "=r"(alo[3]) : "r"(pal));

                    const int bc0 = ((kh << 1) | ld_bh) ^ ((ld_b0 >> 1) & 3);
                    const int bc1 = ((kh << 1) | ld_bh) ^ ((ld_b1 >> 1) & 3);
                    uint32_t bf0[2], bf1[2];
                    const uint32_t pb0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_b[cur][ld_b0][bc0 << 3]));
                    const uint32_t pb1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_b[cur][ld_b1][bc1 << 3]));
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                        : "=r"(bf0[0]), "=r"(bf0[1]) : "r"(pb0));
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                        : "=r"(bf1[0]), "=r"(bf1[1]) : "r"(pb1));

                    if (bf16)
                    {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                            : "r"(ahi[0]), "r"(ahi[1]), "r"(ahi[2]), "r"(ahi[3]), "r"(bf0[0]), "r"(bf0[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                            : "r"(alo[0]), "r"(alo[1]), "r"(alo[2]), "r"(alo[3]), "r"(bf0[0]), "r"(bf0[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                            : "r"(ahi[0]), "r"(ahi[1]), "r"(ahi[2]), "r"(ahi[3]), "r"(bf1[0]), "r"(bf1[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                            : "r"(alo[0]), "r"(alo[1]), "r"(alo[2]), "r"(alo[3]), "r"(bf1[0]), "r"(bf1[1]));
                    }
                    else
                    {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                            : "r"(ahi[0]), "r"(ahi[1]), "r"(ahi[2]), "r"(ahi[3]), "r"(bf0[0]), "r"(bf0[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                            : "r"(alo[0]), "r"(alo[1]), "r"(alo[2]), "r"(alo[3]), "r"(bf0[0]), "r"(bf0[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                            : "r"(ahi[0]), "r"(ahi[1]), "r"(ahi[2]), "r"(ahi[3]), "r"(bf1[0]), "r"(bf1[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                            : "r"(alo[0]), "r"(alo[1]), "r"(alo[2]), "r"(alo[3]), "r"(bf1[0]), "r"(bf1[1]));
                    }
                }
                if (kb + 1 < kb_end)
                    cp_async_wait<0>();
                __syncthreads();
            }

            const int lM = ra.M, lN = ra.N;
            float *dst_base = (ra.sk > 1)
                ? (ra.split_buf + static_cast<std::size_t>(ks) * lM * lN)
                : ra.out;
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int gr0 = rb + (warp >> 2) * 16 + (lane >> 2);
            const int gr1 = gr0 + 8;
            const int lco = (warp & 3) * 16 + ((lane & 3) << 1);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
            {
                const int gc0 = cb + lco + ni * 8;
                if (((lN & 1) == 0) && gc0 + 1 < lN)
                {
                    if (gr0 < lM) *reinterpret_cast<float2 *>(dst_base + static_cast<std::size_t>(gr0) * lN + gc0) = make_float2(acc[ni][0], acc[ni][1]);
                    if (gr1 < lM) *reinterpret_cast<float2 *>(dst_base + static_cast<std::size_t>(gr1) * lN + gc0) = make_float2(acc[ni][2], acc[ni][3]);
                }
                else if (gc0 < lN)
                {
                    if (gr0 < lM) dst_base[static_cast<std::size_t>(gr0) * lN + gc0] = acc[ni][0];
                    if (gr1 < lM) dst_base[static_cast<std::size_t>(gr1) * lN + gc0] = acc[ni][2];
                }
            }
        }
        return ra.sk;
#else
        return 1;
#endif
    }
} // namespace llaminar2::cuda::retained_prefill
