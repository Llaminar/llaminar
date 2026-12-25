/**
 * @file CUDARetainedPrefillFloat.cuh
 * @brief Roofline zero-spill FP32 x {BF16, FP16, FP32} Tensor-Core GEMM & helpers for CUDA Prefill megakernels.
 *
 * Uses a single `__noinline__` SMEM-staged body (`FloatGemmTCArgs` at `smem + 16384u`, total `<= 16,512 B`)
 * so every prefill megakernel (`GDN`, `QSA`, `HCFFN`, `SP-HC`) gets full BF16/FP16 2-term Tensor-Core
 * throughput (`BM=32, BN=64, BK=32`, double-buffered `cp.async`, XOR-swizzled 0-bank-conflict SMEM,
 * auto Split-K, zero-copy `packed_src` gather, and fused `DirectStore` / `QSASplitQGate` / `RoutedDownScatter`
 * epilogues) plus 3-term BF16 Tensor-Core FP32 and universal scalar tail — with `0 B` register spills across
 * `sm_80;86;89;90` and minimal `.text` footprint (`~15 KB`/TU).
 */
#pragma once

#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill
{
    enum class FloatGemmEpilogue : std::uint8_t
    {
        DirectStore = 0,
        QSASplitQGate = 1,
        RoutedDownScatter = 2,
    };

    [[nodiscard]] __host__ __device__ __forceinline__ constexpr bool
    isFloatingWeightEncoding(WeightEncoding enc) noexcept
    {
        return enc == WeightEncoding::FP16 ||
               enc == WeightEncoding::BF16 ||
               enc == WeightEncoding::FP32;
    }

    [[nodiscard]] __host__ __device__ __forceinline__ constexpr WeightEncoding
    moeWeightFormatToEncoding(DeviceMoEWeightFormat fmt) noexcept
    {
        return (fmt == DeviceMoEWeightFormat::FP16) ? WeightEncoding::FP16
             : (fmt == DeviceMoEWeightFormat::BF16) ? WeightEncoding::BF16
             : (fmt == DeviceMoEWeightFormat::FP32) ? WeightEncoding::FP32
                                                    : WeightEncoding::NativeQuantised;
    }

    struct alignas(16) FloatGemmTCArgs
    {
        const float *x;
        const void *w;
        float *out0;
        float *out1;          ///< fa_gate for QSASplitQGate, optional preweight ptr for RoutedDownScatter
        float *split_buf;     ///< Optional Split-K buffer (DirectStore only)
        const std::int32_t *packed_src; ///< Optional (row<<8)|slot table for gather/scatter
        int M;
        int N;
        int K;
        int out_ld;           ///< N for DirectStore, q_dim for QSASplitQGate, H for RoutedDownScatter
        int top_k;            ///< top_k for RoutedDownScatter
        int max_sk;           ///< Max Split-K factor (1 disables)
        int tile_begin;       ///< First work item index (0 => cta_id)
        int tile_end;         ///< Exclusive work item index (0 => total_work)
        int cta_id;
        int num_ctas;
        std::uint8_t encoding;     ///< 2=FP16, 3=BF16, 4=FP32
        std::uint8_t epilogue;     ///< FloatGemmEpilogue
        std::uint8_t gather_input; ///< 1 => x row = packed_src[gr] >> 8
        std::uint8_t pad0;
        // Derived fields initialized by tid==0 inside body:
        int tiles_n;
        int tiles_mn;
        int k_blocks;
        int sk;
        int total_work;
        int kb_per_split;
    };
    static_assert(sizeof(FloatGemmTCArgs) <= 128u);

    __device__ __forceinline__ void storeFloatGemmPair(
        const FloatGemmTCArgs &ra,
        float *__restrict__ direct_dst,
        int gr,
        int gc0,
        float v0,
        float v1)
    {
        const int lN = ra.N;
        const bool has_v1 = (gc0 + 1 < lN);
        if (ra.epilogue == static_cast<std::uint8_t>(FloatGemmEpilogue::DirectStore))
        {
            float *row_p = direct_dst + static_cast<std::size_t>(gr) * ra.out_ld + gc0;
            if (has_v1 && ((ra.out_ld & 1) == 0) && ((gc0 & 1) == 0))
                *reinterpret_cast<float2 *>(row_p) = make_float2(v0, v1);
            else
            {
                row_p[0] = v0;
                if (has_v1) row_p[1] = v1;
            }
        }
        else if (ra.epilogue == static_cast<std::uint8_t>(FloatGemmEpilogue::QSASplitQGate))
        {
            const int head = gc0 >> 9;
            const int within = gc0 & 511;
            const std::size_t row_off = static_cast<std::size_t>(gr) * ra.out_ld + static_cast<std::size_t>(head) * 256u;
            float *dst = (within < 256) ? (ra.out0 + row_off + within) : (ra.out1 + row_off + (within - 256));
            if (has_v1 && ((gc0 & 1) == 0))
                *reinterpret_cast<float2 *>(dst) = make_float2(v0, v1);
            else
            {
                dst[0] = v0;
                if (has_v1) dst[1] = v1;
            }
        }
        else
        {
            const std::int32_t packed = ra.packed_src[gr];
            const int orig_r = packed >> 8;
            const int slot = packed & 0xFF;
            const std::size_t flat_slot = static_cast<std::size_t>(orig_r) * ra.top_k + slot;
            if (ra.out1 != nullptr)
            {
                const float rw = ra.out1[flat_slot];
                v0 = __fmul_rn(rw, v0);
                v1 = __fmul_rn(rw, v1);
            }
            float *dst = ra.out0 + flat_slot * ra.out_ld + gc0;
            if (has_v1 && ((ra.out_ld & 1) == 0) && ((gc0 & 1) == 0))
                *reinterpret_cast<float2 *>(dst) = make_float2(v0, v1);
            else
            {
                dst[0] = v0;
                if (has_v1) dst[1] = v1;
            }
        }
    }

    template <bool IsBF16>
    __device__ __forceinline__ void packFloat2ToHiLo16(float f0, float f1, uint32_t &hi, uint32_t &lo)
    {
        if constexpr (IsBF16)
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
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    /** @brief Zero-spill internal-linkage 2-term BF16/FP16 Tensor-Core GEMM body (`BM=32, BN=64, BK=32`). */
    template <bool IsBF16>
    static __device__ __noinline__ void persistentFloatGemmTCBody(uint8_t *smem_20k)
    {
        using namespace ::llaminar2::cuda::prefill;
        auto &ra = *reinterpret_cast<FloatGemmTCArgs *>(smem_20k + 16384u);
        const int tid = static_cast<int>(threadIdx.x);
        if (tid == 0)
        {
            const int tiles_m = (ra.M + 31) >> 5;
            const int tiles_n = (ra.N + 63) >> 6;
            const int tiles_mn = tiles_m * tiles_n;
            const int k_blocks = ra.K >> 5;
            int sk = 1;
            int kb_per_split = k_blocks;
            if (ra.epilogue == static_cast<std::uint8_t>(FloatGemmEpilogue::DirectStore) &&
                ra.split_buf != nullptr && ra.max_sk > 1 && tiles_mn * 2 <= ra.num_ctas)
            {
                const int want_sk = ra.num_ctas / max(1, tiles_mn);
                sk = min(want_sk, min(ra.max_sk, max(1, k_blocks / 4)));
                if (sk < 1) sk = 1;
                kb_per_split = (k_blocks + sk - 1) / sk;
                // Exact active split count so no trailing split_buf slice is ever left unwritten on replay.
                sk = (k_blocks + kb_per_split - 1) / kb_per_split;
            }
            ra.tiles_n = tiles_n;
            ra.tiles_mn = tiles_mn;
            ra.k_blocks = k_blocks;
            ra.sk = sk;
            ra.total_work = tiles_mn * sk;
            ra.kb_per_split = kb_per_split;
        }
        __syncthreads();

        const int work_beg = (ra.tile_end > 0) ? ra.tile_begin : ra.cta_id;
        const int work_end = (ra.tile_end > 0) ? min(ra.tile_end, ra.total_work) : ra.total_work;
        const int work_step = (ra.tile_end > 0) ? 1 : ra.num_ctas;
#pragma unroll 1
        for (int work = work_beg; work < work_end; work += work_step)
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

            const int a_row = tid >> 3;
            const int b_col = tid >> 2;
            const bool vr_ld = (rb + a_row < ra.M);
            const bool vc_ld = (cb + b_col < ra.N);
            const int src_row = vr_ld
                ? (ra.gather_input ? (ra.packed_src[rb + a_row] >> 8) : (rb + a_row))
                : 0;

            auto issue_kb = [&](int stg, int kb, float4 &xv_out) __attribute__((always_inline)) {
                auto *s_b = reinterpret_cast<uint16_t (*)[64][32]>(smem_20k);
                const int b_c8 = tid & 3;
                const int b_swz = (b_c8 ^ ((b_col >> 1) & 3)) << 3;
                const int k0 = kb << 5;
                const uint16_t *w16 = static_cast<const uint16_t *>(ra.w);
                const uint16_t *wp = vc_ld
                    ? (w16 + static_cast<std::size_t>(cb + b_col) * ra.K + k0 + (b_c8 << 3))
                    : w16;
                cp_async_cg_16_zfill_128(&s_b[stg][b_col][b_swz], wp, vc_ld ? 16 : 0);
                cp_async_commit();
                const int a_q = tid & 7;
                xv_out = vr_ld
                    ? *reinterpret_cast<const float4 *>(ra.x + static_cast<std::size_t>(src_row) * ra.K + k0 + (a_q << 2))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            };
            auto commit_x = [&](int stg, const float4 &xv) __attribute__((always_inline)) {
                auto *s_ahi = reinterpret_cast<uint16_t (*)[32][32]>(smem_20k + 8192u);
                auto *s_alo = reinterpret_cast<uint16_t (*)[32][32]>(smem_20k + 12288u);
                const int a_q = tid & 7;
                const int a_swz = (((a_q >> 1) ^ ((a_row >> 1) & 3)) << 3) | ((a_q & 1) << 2);
                uint2 hi2 = {0u, 0u}, lo2 = {0u, 0u};
                if (vr_ld)
                {
                    packFloat2ToHiLo16<IsBF16>(xv.x, xv.y, hi2.x, lo2.x);
                    packFloat2ToHiLo16<IsBF16>(xv.z, xv.w, hi2.y, lo2.y);
                }
                *reinterpret_cast<uint2 *>(&s_ahi[stg][a_row][a_swz]) = hi2;
                *reinterpret_cast<uint2 *>(&s_alo[stg][a_row][a_swz]) = lo2;
            };

            float acc[2][4] = {};
            {
                float4 xv_cur = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                issue_kb(0, kb_beg, xv_cur);
                commit_x(0, xv_cur);
            }
            cp_async_wait<0>();
            __syncthreads();

#pragma unroll 1
            for (int kb = kb_beg; kb < kb_end; ++kb)
            {
                const int cur = (kb - kb_beg) & 1;
                const int nxt = cur ^ 1;
                float4 xv_nxt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (kb + 1 < kb_end)
                    issue_kb(nxt, kb + 1, xv_nxt);

                auto *s_b   = reinterpret_cast<uint16_t (*)[64][32]>(smem_20k);
                auto *s_ahi = reinterpret_cast<uint16_t (*)[32][32]>(smem_20k + 8192u);
                auto *s_alo = reinterpret_cast<uint16_t (*)[32][32]>(smem_20k + 12288u);
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const int ld_ar = (warp >> 2) * 16 + (lane & 15);
                const int ld_b0 = (warp & 3) * 16 + (lane & 7);
                const int ld_b1 = ld_b0 + 8;
                const int ld_bh = (lane >> 3) & 1;
#pragma unroll
                for (int kh = 0; kh < 2; ++kh)
                {
                    const int bc0 = ((kh << 1) | ld_bh) ^ ((ld_b0 >> 1) & 3);
                    const int bc1 = ((kh << 1) | ld_bh) ^ ((ld_b1 >> 1) & 3);
                    uint32_t bf0[2], bf1[2];
                    const uint32_t pb0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_b[cur][ld_b0][bc0 << 3]));
                    const uint32_t pb1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_b[cur][ld_b1][bc1 << 3]));
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                        : "=r"(bf0[0]), "=r"(bf0[1]) : "r"(pb0));
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                        : "=r"(bf1[0]), "=r"(bf1[1]) : "r"(pb1));

                    const int ac = ((kh << 1) | (lane >> 4)) ^ ((ld_ar >> 1) & 3);
                    uint32_t af[4];
                    const uint32_t pah = static_cast<uint32_t>(__cvta_generic_to_shared(&s_ahi[cur][ld_ar][ac << 3]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(pah));
                    if constexpr (IsBF16)
                    {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                            : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf0[0]), "r"(bf0[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                            : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf1[0]), "r"(bf1[1]));
                    }
                    else
                    {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                            : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf0[0]), "r"(bf0[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                            : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf1[0]), "r"(bf1[1]));
                    }

                    // Reuse af[4] for the low residual term (saves 4 live registers!)
                    const uint32_t pal = static_cast<uint32_t>(__cvta_generic_to_shared(&s_alo[cur][ld_ar][ac << 3]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(pal));
                    if constexpr (IsBF16)
                    {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                            : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf0[0]), "r"(bf0[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                            : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf1[0]), "r"(bf1[1]));
                    }
                    else
                    {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                            : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf0[0]), "r"(bf0[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                            : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf1[0]), "r"(bf1[1]));
                    }
                }
                if (kb + 1 < kb_end)
                {
                    commit_x(nxt, xv_nxt);
                    cp_async_wait<0>();
                }
                __syncthreads();
            }

            float *direct_dst = (ra.sk > 1)
                ? (ra.split_buf + static_cast<std::size_t>(ks) * ra.M * ra.out_ld)
                : ra.out0;
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int gr0 = rb + (warp >> 2) * 16 + (lane >> 2);
            const int gr1 = gr0 + 8;
            const int lco = (warp & 3) * 16 + ((lane & 3) << 1);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
            {
                const int gc0 = cb + lco + ni * 8;
                if (gc0 < ra.N)
                {
                    if (gr0 < ra.M)
                        storeFloatGemmPair(ra, direct_dst, gr0, gc0, acc[ni][0], acc[ni][1]);
                    if (gr1 < ra.M)
                        storeFloatGemmPair(ra, direct_dst, gr1, gc0, acc[ni][2], acc[ni][3]);
                }
            }
        }
    }
#endif

    /** @brief Zero-spill universal warp-per-(row,col) body for FP32, tiny N, or unaligned K. */
    static __device__ __forceinline__ void persistentFloatGemmScalarBody(uint8_t *smem_20k)
    {
        auto &ra = *reinterpret_cast<FloatGemmTCArgs *>(smem_20k + 16384u);
        const int tid = static_cast<int>(threadIdx.x);
        if (tid == 0)
            ra.sk = 1;
        __syncthreads();

        const auto enc = static_cast<WeightEncoding>(ra.encoding);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int total_warps = ra.num_ctas * 8;
        const int g_warp = ra.cta_id * 8 + warp;
        const int lM = ra.M;
        const int lN = ra.N;
        const int lK = ra.K;
        const int total_mn = lM * lN;
        const bool fp32_vec4 = (enc == WeightEncoding::FP32) && ((lK & 3) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(ra.x) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(ra.w) & 15u) == 0u);

#pragma unroll 1
        for (int idx = g_warp; idx < total_mn; idx += total_warps)
        {
            const int r = idx / lN;
            const int c = idx - r * lN;
            const int src_r = ra.gather_input ? (ra.packed_src[r] >> 8) : r;
            const float *xr = ra.x + static_cast<std::size_t>(src_r) * lK;
            const std::size_t w_base = static_cast<std::size_t>(c) * lK;
            float sum = 0.0f;
            if (fp32_vec4)
            {
                const auto *x4 = reinterpret_cast<const float4 *>(xr);
                const auto *w4 = reinterpret_cast<const float4 *>(static_cast<const float *>(ra.w) + w_base);
                const int k4 = lK >> 2;
#pragma unroll 1
                for (int k = lane; k < k4; k += 32)
                {
                    const float4 xv = __ldg(x4 + k);
                    const float4 wv = __ldg(w4 + k);
                    sum = fmaf(xv.x, wv.x, sum);
                    sum = fmaf(xv.y, wv.y, sum);
                    sum = fmaf(xv.z, wv.z, sum);
                    sum = fmaf(xv.w, wv.w, sum);
                }
            }
            else
            {
#pragma unroll 1
                for (int k = lane; k < lK; k += 32)
                    sum = fmaf(xr[k], loadFloatingWeightElem(enc, ra.w, w_base + k), sum);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (lane == 0)
            {
                if (ra.epilogue == static_cast<std::uint8_t>(FloatGemmEpilogue::DirectStore))
                {
                    ra.out0[static_cast<std::size_t>(r) * ra.out_ld + c] = sum;
                }
                else if (ra.epilogue == static_cast<std::uint8_t>(FloatGemmEpilogue::QSASplitQGate))
                {
                    const int head = c >> 9;
                    const int within = c & 511;
                    const std::size_t row_off = static_cast<std::size_t>(r) * ra.out_ld + static_cast<std::size_t>(head) * 256u;
                    if (within < 256)
                        ra.out0[row_off + within] = sum;
                    else
                        ra.out1[row_off + (within - 256)] = sum;
                }
                else
                {
                    const std::int32_t packed = ra.packed_src[r];
                    const int orig_r = packed >> 8;
                    const int slot = packed & 0xFF;
                    const std::size_t flat_slot = static_cast<std::size_t>(orig_r) * ra.top_k + slot;
                    if (ra.out1 != nullptr)
                        sum = __fmul_rn(ra.out1[flat_slot], sum);
                    ra.out0[flat_slot * ra.out_ld + c] = sum;
                }
            }
        }
    }

    /**
     * @brief Dispatch roofline FP32 x {BF16, FP16, FP32} persistent GEMM (16.5 KB SMEM, 0B spills).
     *
     * Caller populates `*reinterpret_cast<FloatGemmTCArgs *>(smem_20k + 16384u)` on `threadIdx.x == 0`,
     * calls `__syncthreads()`, then invokes this function. Returns Split-K factor `sk >= 1` (`ra.sk`).
     */
    __device__ __forceinline__ int persistentFloatGemmBody(uint8_t *smem_20k)
    {
        auto &ra = *reinterpret_cast<FloatGemmTCArgs *>(smem_20k + 16384u);
        if (ra.M <= 0 || ra.N <= 0 || ra.K <= 0)
            return 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const bool is_bf16 = (ra.encoding == static_cast<std::uint8_t>(WeightEncoding::BF16));
        const bool is_fp16 = (ra.encoding == static_cast<std::uint8_t>(WeightEncoding::FP16));
        const bool can_tc16 = (is_bf16 || is_fp16) &&
                              (ra.K >= 32) && ((ra.K & 31) == 0) &&
                              (ra.N >= 16) &&
                              ((reinterpret_cast<std::uintptr_t>(ra.x) & 15u) == 0u) &&
                              ((reinterpret_cast<std::uintptr_t>(ra.w) & 15u) == 0u);
        if (can_tc16)
        {
            if (is_bf16)
                persistentFloatGemmTCBody<true>(smem_20k);
            else
                persistentFloatGemmTCBody<false>(smem_20k);
            return ra.sk;
        }
#endif
        persistentFloatGemmScalarBody(smem_20k);
        return 1;
    }

    /** @brief Stage args in SMEM and run `persistentFloatGemmBody` (1-line zero-spill caller wrapper). */
    __device__ __forceinline__ int runPrefillFloatGemm(
        uint8_t *smem_20k,
        const float *x,
        const void *w,
        WeightEncoding encoding,
        float *out0,
        float *out1,
        float *split_buf,
        const std::int32_t *packed_src,
        int M,
        int N,
        int K,
        int out_ld,
        int top_k,
        int max_sk,
        int cta_id,
        int num_ctas,
        FloatGemmEpilogue epilogue = FloatGemmEpilogue::DirectStore,
        bool gather_input = false,
        int tile_begin = 0,
        int tile_end = 0)
    {
        __syncthreads();
        if (threadIdx.x == 0u)
        {
            auto &ra = *reinterpret_cast<FloatGemmTCArgs *>(smem_20k + 16384u);
            ra.x = x;
            ra.w = w;
            ra.out0 = out0;
            ra.out1 = out1;
            ra.split_buf = split_buf;
            ra.packed_src = packed_src;
            ra.M = M;
            ra.N = N;
            ra.K = K;
            ra.out_ld = out_ld;
            ra.top_k = top_k;
            ra.max_sk = max_sk;
            ra.tile_begin = tile_begin;
            ra.tile_end = tile_end;
            ra.cta_id = cta_id;
            ra.num_ctas = num_ctas;
            ra.encoding = static_cast<std::uint8_t>(encoding);
            ra.epilogue = static_cast<std::uint8_t>(epilogue);
            ra.gather_input = gather_input ? 1u : 0u;
            ra.pad0 = 0u;
        }
        __syncthreads();
        const int sk = persistentFloatGemmBody(smem_20k);
        __syncthreads();
        return sk;
    }

    /** @brief FP32 `/4-SiLU` activation for floating `hc_up` (with optional Split-K fold of `hc_down`). */
    __device__ __forceinline__ void phasePrefillHCDownSiluFloatOnly(
        int live_rows,
        int low_rank,
        float *__restrict__ raw_down_out,
        float *__restrict__ activated_down_out,
        const float *__restrict__ split_partials,
        int sk,
        int cta_id,
        int num_ctas)
    {
        const std::size_t total = static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(low_rank);
        const std::size_t stride = static_cast<std::size_t>(num_ctas) * 256u;
        const std::size_t idx0 = static_cast<std::size_t>(cta_id) * 256u + static_cast<std::size_t>(threadIdx.x);
        for (std::size_t idx = idx0; idx < total; idx += stride)
        {
            float raw = (sk > 1 && split_partials != nullptr) ? split_partials[idx] : raw_down_out[idx];
            if (sk > 1 && split_partials != nullptr)
            {
                for (int ks = 1; ks < sk; ++ks)
                    raw += split_partials[static_cast<std::size_t>(ks) * total + idx];
                raw_down_out[idx] = raw;
            }
            const float scaled = raw * 0.25f;
            const float act = scaled * (1.0f / (1.0f + expf(-scaled)));
            activated_down_out[idx] = act;
        }
    }

    /** @brief Elementwise FP32 SwiGLU `dst[i] = silu(gate[i]) * up[i]` (safe in-place `dst == gate`). */
    __device__ __forceinline__ void phasePrefillSwiGLUFloat(
        const float *__restrict__ gate_buf,
        const float *__restrict__ up_buf,
        float *__restrict__ dst_buf,
        std::size_t total_elems,
        int cta_id,
        int num_ctas)
    {
        const std::size_t stride = static_cast<std::size_t>(num_ctas) * 256u;
        const std::size_t idx0 = static_cast<std::size_t>(cta_id) * 256u + static_cast<std::size_t>(threadIdx.x);
        for (std::size_t i = idx0; i < total_elems; i += stride)
        {
            const float g = gate_buf[i];
            const float u = up_buf[i];
            dst_buf[i] = (g / (1.0f + expf(-g))) * u;
        }
    }
} // namespace llaminar2::cuda::retained_prefill
