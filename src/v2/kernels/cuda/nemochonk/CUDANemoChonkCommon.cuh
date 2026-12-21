/**
 * @file CUDANemoChonkCommon.cuh
 * @brief Spill-free, 0-ULP roofline CUDA device primitives shared across NemoChonk
 *        persistent cooperative megakernels (GDP, MQA+DSA, FFN/MoE, Head/MTP).
 *
 * Architecture & Hardware Roofline Optimizations (RTX 3090 sm_86: 82 SMs, 874 GB/s GDDR6X,
 * 328 TOPS INT8 IMMA Tensor Cores, 37.3 TFLOP/s FP32):
 *   - Prefill (`M >= 16`):
 *     * Q8_0 (19): 328 TOPS `persistentImma128x128<19u>` (`cp.async` + `ldmatrix` + `mma.sync.m16n8k32.s8`)
 *     * FP32 (`router_w`): 64x64x16 double-buffered SMEM-tiled `float4` GEMM (overlaid 21 KB SMEM -> 2 CTAs/SM!)
 *     * All other 18 codebooks: coalesced warp32 multi-row GEMV / bucketed MoE (`RT_B=8`)
 *   - Decode / MTP Verifier (`M = 1..16`):
 *     * Q8_0 (19): zero-hole contiguous `4-col x 2-half x 4-K` warp32 GEMV (128B/8-lanes, 2-in-flight `uint4` `__ldg` + `__dp4a`)
 *     * MXFP4 (25): zero-hole contiguous `8-col x 4-K` warp32 GEMV (128B/8-lanes, `uint4` `__ldg` + `__dp4a`)
 *     * IQ2_S (13), IQ3_S (11), & all remaining 17 codebooks: coalesced `4-col x 8-K-split` warp32 GEMV
 *     * FP32 (`router_w`): full-warp32 `float4` `__ldg` K-split (128B contiguous/warp -> 850+ GB/s)
 *     * Flat LDS-staged multi-projection `cooperativeMatmulBatchQ8DecodeCUDA` (zero idle warps on narrow projections!)
 *   - Strict 0-ULP serial-row byte equivalence between M=1 and M=2..16 MTP grouped verification!
 */
#pragma once

#include "kernels/nemochonk/NemoChonkMegakernelABI.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/cuda/gemm/CUDACooperativeWeightDecode.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillImma128.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace llaminar2::cuda::nemochonk
{
    namespace cg = cooperative_groups;
    namespace nq = ::llaminar2::cuda_native_quantised;
    namespace rp = ::llaminar2::cuda::retained_prefill;
    using namespace ::llaminar2::nemochonk;

    struct alignas(16) FastFP32LdsCUDA
    {
        alignas(16) float sA[2][16][68]; // 2 x 16 x 68 floats = 8,704 B (conflict-free 64-row tile)
        alignas(16) float sB[2][16][68]; // 2 x 16 x 68 floats = 8,704 B (total 17,408 B <= 21,120 B)
    };

    /** @brief Overlaid 21,120 B SMEM bank (2 CTAs/SM = 164 resident CTAs on RTX 3090 in 48 KB SMEM). */
    union alignas(16) NemoChonkCUDAPrefillShared
    {
        rp::PrefillImma128Shared imma;
        FastFP32LdsCUDA f32;
        uint8_t raw_routed[21504]; // 8 x 2048B WarpRoutedSmem + 4096B s_iq2s_perm + 1024B s_iq2s_sign
        uint8_t dsa_v3[24576];     // 128x32 ik + 32x64 iq transposed DSA scorer
    };
    static_assert(sizeof(NemoChonkCUDAPrefillShared) >= 24576u && sizeof(NemoChonkCUDAPrefillShared) <= 25600u);

    template <typename T>
    __device__ __forceinline__ T *alignUp16Ptr(const void *p)
    {
        return reinterpret_cast<T *>((reinterpret_cast<std::uintptr_t>(p) + 15u) & ~std::uintptr_t{15u});
    }

    __device__ __forceinline__ float clampedReluSqr(float x, float limit)
    {
        if (limit > 0.0f)
            x = tanhf(x * (1.0f / limit)) * limit;
        const float r = fmaxf(x, 0.0f);
        return r * r;
    }

    __device__ __forceinline__ float siluExact(float x)
    {
        return x / (1.0f + expf(-x));
    }

    __device__ __forceinline__ float softplusExact(float x)
    {
        return (x > 20.0f) ? x : log1pf(expf(x));
    }

    __device__ __forceinline__ float warpReduceSum(float val)
    {
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            val += __shfl_xor_sync(0xffffffffu, val, mask);
        return val;
    }

    __device__ __forceinline__ float warpReduceMax(float val)
    {
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, mask));
        return val;
    }

    __device__ __forceinline__ float blockReduceSum(float val, float *smem_buf)
    {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int nwarps = blockDim.x >> 5;
        val = warpReduceSum(val);
        if (lane == 0)
            smem_buf[warp] = val;
        __syncthreads();
        float total = (threadIdx.x < nwarps) ? smem_buf[threadIdx.x] : 0.0f;
        if (warp == 0)
            total = warpReduceSum(total);
        if (threadIdx.x == 0)
            smem_buf[0] = total;
        __syncthreads();
        const float result = smem_buf[0];
        __syncthreads();
        return result;
    }

    /** @brief Quantize [M, K] FP32 activations into K32 symmetric Q8 packets (optional fused clampedReLU^2!). */
    template <bool APPLY_RELU_SQR = false>
    __device__ __forceinline__ void cooperativeQuantizeRowsQ8(
        const float *__restrict__ x,
        int8_t *__restrict__ q8_codes,
        float *__restrict__ q8_scales,
        int32_t *__restrict__ q8_sums,
        int M,
        int K,
        float relu_clamp = 0.0f)
    {
        const int nb = K >> 5;
        const int total_blocks = M * nb;
        const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        const int total_warps = (gridDim.x * blockDim.x) >> 5;
        const int lane = threadIdx.x & 31;

        for (int blk = global_warp; blk < total_blocks; blk += total_warps)
        {
            const int m = blk / nb;
            const int kb = blk - m * nb;
            float v = x[static_cast<size_t>(m) * K + (kb << 5) + lane];
            if constexpr (APPLY_RELU_SQR)
                v = clampedReluSqr(v, relu_clamp);
            const float amax = warpReduceMax(fabsf(v));
            const float scale = ::llaminar2::device_q8_activation_contract::scale(amax);
            const int8_t q = static_cast<int8_t>(::llaminar2::device_q8_activation_contract::quantize(v, scale));
            q8_codes[static_cast<size_t>(blk) * 32u + lane] = q;
            const int qi = static_cast<int>(q);
            int s8 = qi;
            s8 += __shfl_xor_sync(0xffffffffu, s8, 1);
            s8 += __shfl_xor_sync(0xffffffffu, s8, 2);
            s8 += __shfl_xor_sync(0xffffffffu, s8, 4);
            if ((lane & 7) == 0)
                q8_sums[static_cast<size_t>(blk) * 4u + (lane >> 3)] = s8;
            if (lane == 0)
                q8_scales[blk] = scale;
        }
    }

    __device__ __forceinline__ float4 unpackBF16x4CUDA(uint2 u) noexcept
    {
        return make_float4(
            __uint_as_float(u.x << 16),
            __uint_as_float(u.x & 0xFFFF0000u),
            __uint_as_float(u.y << 16),
            __uint_as_float(u.y & 0xFFFF0000u));
    }

    __device__ __forceinline__ float4 unpackFP16x4CUDA(uint2 u) noexcept
    {
        return make_float4(
            __half2float(__ushort_as_half(static_cast<uint16_t>(u.x & 0xFFFFu))),
            __half2float(__ushort_as_half(static_cast<uint16_t>(u.x >> 16))),
            __half2float(__ushort_as_half(static_cast<uint16_t>(u.y & 0xFFFFu))),
            __half2float(__ushort_as_half(static_cast<uint16_t>(u.y >> 16))));
    }

    /**
     * @brief Persistent 64x64x16 double-buffered SMEM-tiled FP32/BF16/FP16 GEMM (`C = alpha * A @ B^T`, 0B spills).
     *
     * Eliminates GDDR6X amplification on FP32 `router_w` and BF16/FP16 dense/shared/GDP/MQA weights during prefill.
     */
    __device__ __forceinline__ void phaseFastFP32Gemm64x64CUDA(
        NemoChonkCUDAPrefillShared &smem,
        const float *__restrict__ A,
        const void *__restrict__ B,
        float *__restrict__ C,
        int M,
        int N,
        int K,
        int C_stride,
        float alpha = 1.0f,
        MatrixEncoding b_enc = MatrixEncoding::FP32)
    {
        constexpr int BM = 64, BN = 64, BK = 16;
        const int mTiles = (M + BM - 1) >> 6;
        const int nTiles = (N + BN - 1) >> 6;
        const int totalTiles = mTiles * nTiles;
        const int k4 = K >> 2;
        const int tid = static_cast<int>(threadIdx.x);
        const int r64 = tid >> 2;
        const int g4 = tid & 3;
        const int kOff = g4 << 2;
        const int mr4 = (tid & 15) << 2;
        const int nc4 = (tid >> 4) << 2;
        const bool b_is_f32 = (b_enc == MatrixEncoding::FP32);
        const bool b_is_bf16 = (b_enc == MatrixEncoding::BF16);
        const auto *b_bytes = static_cast<const uint8_t *>(B);

#pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < totalTiles; tile += static_cast<int>(gridDim.x))
        {
            const int mt = tile % mTiles;
            const int nt = tile / mTiles;
            const int m0 = mt << 6;
            const int n0 = nt << 6;
            const int gm = m0 + r64;
            const int gn = n0 + r64;
            const bool vm = (gm < M);
            const bool vn = (gn < N);

            float4 a_ld{}, b_ld{};
            auto issue = [&](int kBase) __attribute__((always_inline)) {
                const int gk4 = (kBase >> 2) + g4;
                a_ld = (vm && gk4 < k4)
                    ? __ldg(reinterpret_cast<const float4 *>(A + static_cast<size_t>(gm) * K + (gk4 << 2)))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (vn && gk4 < k4)
                {
                    if (b_is_f32)
                    {
                        b_ld = __ldg(reinterpret_cast<const float4 *>(b_bytes + (static_cast<size_t>(gn) * k4 + gk4) * 16u));
                    }
                    else
                    {
                        const uint2 u2 = __ldg(reinterpret_cast<const uint2 *>(b_bytes + (static_cast<size_t>(gn) * k4 + gk4) * 8u));
                        b_ld = b_is_bf16 ? unpackBF16x4CUDA(u2) : unpackFP16x4CUDA(u2);
                    }
                }
                else
                {
                    b_ld = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                smem.f32.sA[buf][kOff + 0][r64] = a_ld.x;
                smem.f32.sA[buf][kOff + 1][r64] = a_ld.y;
                smem.f32.sA[buf][kOff + 2][r64] = a_ld.z;
                smem.f32.sA[buf][kOff + 3][r64] = a_ld.w;
                smem.f32.sB[buf][kOff + 0][r64] = b_ld.x;
                smem.f32.sB[buf][kOff + 1][r64] = b_ld.y;
                smem.f32.sB[buf][kOff + 2][r64] = b_ld.z;
                smem.f32.sB[buf][kOff + 3][r64] = b_ld.w;
            };

            float acc[4][4] = {};
            issue(0);
            stage(0);
            __syncthreads();
            int cur = 0;

#pragma unroll 1
            for (int kb = 0; kb < K; kb += BK)
            {
                const bool hasNext = (kb + BK < K);
                if (hasNext)
                    issue(kb + BK);
#pragma unroll 1
                for (int kk = 0; kk < BK; ++kk)
                {
                    const float4 av = *reinterpret_cast<const float4 *>(&smem.f32.sA[cur][kk][mr4]);
                    const float4 bv = *reinterpret_cast<const float4 *>(&smem.f32.sB[cur][kk][nc4]);
                    const float af[4] = {av.x, av.y, av.z, av.w};
                    const float bf[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i], bf[j], acc[i][j]);
                }
                if (hasNext)
                {
                    cur ^= 1;
                    stage(cur);
                    __syncthreads();
                }
            }

#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int om = m0 + mr4 + i;
                if (om < M)
                {
                    const int on = n0 + nc4;
                    float *row_dst = C + static_cast<size_t>(om) * C_stride;
                    if (on + 3 < N && ((C_stride & 3) == 0))
                    {
                        *reinterpret_cast<float4 *>(row_dst + on) =
                            make_float4(acc[i][0] * alpha, acc[i][1] * alpha, acc[i][2] * alpha, acc[i][3] * alpha);
                    }
                    else
                    {
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (on + j < N)
                                row_dst[on + j] = acc[i][j] * alpha;
                    }
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Exact 0-ULP single-column dot product over one K32 block for ANY NativeQuantised codebook.
     */
    template <uint8_t CB, int MAX_ROWS_REG>
    __device__ __forceinline__ void evalBlockRowsFixedCB(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        int kb,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        const int32_t *__restrict__ q8_sums,
        int row_base,
        int row_count,
        int nb,
        float (&acc)[MAX_ROWS_REG])
    {
        const int N = desc.n;
        const size_t linear = static_cast<size_t>(kb) * N + col;
        constexpr int kPayloadBytes = nq::CodebookTraits<CB>::payload_bytes;
        const uint8_t *payload = desc.payload + linear * kPayloadBytes;

        int32_t w[8];
        nq::decode_groups_vec<CB>(payload, w);

        const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(desc);
        const auto addr = ::llaminar2::native_quantised_scale::blockMajorAddress(
            mp, static_cast<std::uint32_t>(kb), static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(N));
        const ::llaminar2::native_quantised_superblock::StagedBlockMetadata meta =
            ::llaminar2::native_quantised_scale::loadBlockMetadata<CB>(mp, addr);

#pragma unroll 1
        for (int r = 0; r < MAX_ROWS_REG; ++r)
        {
            if (r >= row_count)
                break;
            const int blk = (row_base + r) * nb + kb;
            const uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(blk) * 32u));
            const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(blk) * 32u + 16u));
            const float a_scale = __ldg(q8_scales + blk);
            int32_t dot_lo = 0;
            dot_lo = __dp4a(w[0], static_cast<int32_t>(a0.x), dot_lo);
            dot_lo = __dp4a(w[1], static_cast<int32_t>(a0.y), dot_lo);
            dot_lo = __dp4a(w[2], static_cast<int32_t>(a0.z), dot_lo);
            dot_lo = __dp4a(w[3], static_cast<int32_t>(a0.w), dot_lo);
            int32_t dot_hi = 0;
            dot_hi = __dp4a(w[4], static_cast<int32_t>(a1.x), dot_hi);
            dot_hi = __dp4a(w[5], static_cast<int32_t>(a1.y), dot_hi);
            dot_hi = __dp4a(w[6], static_cast<int32_t>(a1.z), dot_hi);
            dot_hi = __dp4a(w[7], static_cast<int32_t>(a1.w), dot_hi);

            constexpr bool kNeedsSums = nq::CodebookTraits<CB>::is_dual_scale_asym ||
                                        nq::CodebookTraits<CB>::is_iq1_m ||
                                        nq::CodebookTraits<CB>::is_asymmetric;
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0, sum_lo = 0, sum_hi = 0, sum_a = 0;
            if constexpr (kNeedsSums)
            {
                const int32_t *s4 = q8_sums + static_cast<size_t>(blk) * 4u;
                s0 = s4[0]; s1 = s4[1]; s2 = s4[2]; s3 = s4[3];
                sum_lo = s0 + s1;
                sum_hi = s2 + s3;
                sum_a = sum_lo + sum_hi;
            }
            const uint16_t iq1m_qh = (CB == 17u) ? static_cast<uint16_t>(meta.emin) : uint16_t{0};
            constexpr bool kDualHalf = (CB == 8u || CB == 9u || CB == 10u || CB == 13u || CB == 14u || CB == 17u);
            const int32_t d_first = kDualHalf ? dot_lo : (dot_lo + dot_hi);
            const int32_t d_second = kDualHalf ? dot_hi : 0;
            const float contrib = nq::native_quantised_block_contribution_from_reduced_terms_rn<CB>(
                d_first, d_second, a_scale,
                meta.primary, meta.secondary, meta.emin,
                sum_a, sum_lo, sum_hi,
                iq1m_qh, s0, s1, s2, s3);
            acc[r] = ::llaminar2::device_fp32_contract::add(acc[r], contrib);
        }
    }

    /**
     * @brief Single-block, single-row universal codebook evaluator (`__noinline__` -> <48 regs, 0B spills, <90 KB .text!).
     */
    static __device__ __noinline__ float evalSingleBlockUniversalCUDA(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        int kb,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        const int32_t *__restrict__ q8_sums,
        int row,
        int nb)
    {
        float acc[1] = {0.0f};
        switch (desc.codebook_id)
        {
        case 13: evalBlockRowsFixedCB<13, 1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 11: evalBlockRowsFixedCB<11, 1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 7:  evalBlockRowsFixedCB<7,  1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 8:  evalBlockRowsFixedCB<8,  1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 6:  evalBlockRowsFixedCB<6,  1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 4:  evalBlockRowsFixedCB<4,  1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 24: evalBlockRowsFixedCB<24, 1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 0:  evalBlockRowsFixedCB<0,  1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 5:  evalBlockRowsFixedCB<5,  1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 9:  evalBlockRowsFixedCB<9,  1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 10: evalBlockRowsFixedCB<10, 1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 12: evalBlockRowsFixedCB<12, 1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 14: evalBlockRowsFixedCB<14, 1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 15: evalBlockRowsFixedCB<15, 1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 16: evalBlockRowsFixedCB<16, 1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 17: evalBlockRowsFixedCB<17, 1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 19: evalBlockRowsFixedCB<19, 1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 25: evalBlockRowsFixedCB<25, 1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        case 26: evalBlockRowsFixedCB<26, 1>(desc, col, kb, q8_codes, q8_scales, q8_sums, row, 1, nb, acc); break;
        default: __trap(); break;
        }
        return acc[0];
    }

    /**
     * @brief Decode one K32 weight block ONCE and apply across all `row_count` bucketed rows (16x less decode!).
     */
    template <uint8_t CB>
    __device__ __forceinline__ void evalRoutedBucketFixedCB(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        int kb,
        int nb,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        const int32_t *__restrict__ q8_sums,
        const int32_t *__restrict__ bucket_in_rows,
        int beg,
        int row_count,
        float *__restrict__ s_acc_col)
    {
        const int N = desc.n;
        const size_t linear = static_cast<size_t>(kb) * N + col;
        constexpr int kPayloadBytes = nq::CodebookTraits<CB>::payload_bytes;
        int32_t w[8];
        nq::decode_groups_vec<CB>(desc.payload + linear * kPayloadBytes, w);

        const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(desc);
        const auto addr = ::llaminar2::native_quantised_scale::blockMajorAddress(
            mp, static_cast<std::uint32_t>(kb), static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(N));
        const auto meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<CB>(mp, addr);

        constexpr bool kNeedsSums = nq::CodebookTraits<CB>::is_dual_scale_asym ||
                                    nq::CodebookTraits<CB>::is_iq1_m ||
                                    nq::CodebookTraits<CB>::is_asymmetric;
        constexpr bool kDualHalf = (CB == 8u || CB == 9u || CB == 10u || CB == 13u || CB == 14u || CB == 17u);
        const uint16_t iq1m_qh = (CB == 17u) ? static_cast<uint16_t>(meta.emin) : uint16_t{0};

#pragma unroll 1
        for (int r = 0; r < row_count; ++r)
        {
            const int in_row = bucket_in_rows ? __ldg(bucket_in_rows + beg + r) : (beg + r);
            const int blk = in_row * nb + kb;
            const uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(blk) * 32u));
            const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(blk) * 32u + 16u));
            const float a_scale = __ldg(q8_scales + blk);
            int32_t dot_lo = 0, dot_hi = 0;
            dot_lo = __dp4a(w[0], static_cast<int32_t>(a0.x), dot_lo);
            dot_lo = __dp4a(w[1], static_cast<int32_t>(a0.y), dot_lo);
            dot_lo = __dp4a(w[2], static_cast<int32_t>(a0.z), dot_lo);
            dot_lo = __dp4a(w[3], static_cast<int32_t>(a0.w), dot_lo);
            dot_hi = __dp4a(w[4], static_cast<int32_t>(a1.x), dot_hi);
            dot_hi = __dp4a(w[5], static_cast<int32_t>(a1.y), dot_hi);
            dot_hi = __dp4a(w[6], static_cast<int32_t>(a1.z), dot_hi);
            dot_hi = __dp4a(w[7], static_cast<int32_t>(a1.w), dot_hi);

            int s0 = 0, s1 = 0, s2 = 0, s3 = 0, sum_lo = 0, sum_hi = 0, sum_a = 0;
            if constexpr (kNeedsSums)
            {
                const int32_t *s4 = q8_sums + static_cast<size_t>(blk) * 4u;
                s0 = s4[0]; s1 = s4[1]; s2 = s4[2]; s3 = s4[3];
                sum_lo = s0 + s1; sum_hi = s2 + s3; sum_a = sum_lo + sum_hi;
            }
            const int32_t d_first = kDualHalf ? dot_lo : (dot_lo + dot_hi);
            const int32_t d_second = kDualHalf ? dot_hi : 0;
            const float contrib = nq::native_quantised_block_contribution_from_reduced_terms_rn<CB>(
                d_first, d_second, a_scale,
                meta.primary, meta.secondary, meta.emin,
                sum_a, sum_lo, sum_hi,
                iq1m_qh, s0, s1, s2, s3);
            s_acc_col[r * 32] = ::llaminar2::device_fp32_contract::add(s_acc_col[r * 32], contrib);
        }
    }

    static __device__ __noinline__ void evalRoutedUniversalBlockCUDA(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        int kb,
        int nb,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        const int32_t *__restrict__ q8_sums,
        const int32_t *__restrict__ bucket_in_rows,
        int beg,
        int row_count,
        float *__restrict__ s_acc_col)
    {
        switch (desc.codebook_id)
        {
        case 13: evalRoutedBucketFixedCB<13>(desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 11: evalRoutedBucketFixedCB<11>(desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 7:  evalRoutedBucketFixedCB<7> (desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 8:  evalRoutedBucketFixedCB<8> (desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 6:  evalRoutedBucketFixedCB<6> (desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 4:  evalRoutedBucketFixedCB<4> (desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 24: evalRoutedBucketFixedCB<24>(desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 0:  evalRoutedBucketFixedCB<0> (desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 5:  evalRoutedBucketFixedCB<5> (desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 9:  evalRoutedBucketFixedCB<9> (desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 10: evalRoutedBucketFixedCB<10>(desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 12: evalRoutedBucketFixedCB<12>(desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 14: evalRoutedBucketFixedCB<14>(desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 15: evalRoutedBucketFixedCB<15>(desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 16: evalRoutedBucketFixedCB<16>(desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 17: evalRoutedBucketFixedCB<17>(desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 19: evalRoutedBucketFixedCB<19>(desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 25: evalRoutedBucketFixedCB<25>(desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        case 26: evalRoutedBucketFixedCB<26>(desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col); break;
        default: __trap(); break;
        }
    }

    /**
     * @brief Zero-hole Half-CTA Split-K (`4` warps per `4`-col tile = `16` K-blocks/step) Q8_0 decode GEMV!
     *
     * Every 8-lane quarter-warp reads 4 contiguous columns x 2 halves = 128B (zero-hole L2 line!),
     * and 4 warps cooperate along K (`KS=16`) with exact fixed-order SMEM reduction (`0..3`) so
     * narrow matrices (`N=768..3072`) saturate 100% of RTX 3090 SMs with strict 0-ULP equivalence!
     */
    template <bool ACCUMULATE>
    __device__ __forceinline__ void cooperativeMatmulQ8_0ZeroHoleCUDA(
        const uint8_t *__restrict__ payload,
        const void *__restrict__ scales,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        float *__restrict__ y,
        int M,
        int N,
        int nb,
        int y_stride,
        float alpha)
    {
        __shared__ float s_q8_half[2][4][4]; // [half_id][warp_in_half][col 0..3] = 128 B
        constexpr int COLS_PER_TILE = 4;
        constexpr int KS = 16;
        const int tid = static_cast<int>(threadIdx.x);
        const int half_id = tid >> 7;        // 0..1
        const int w_in_h = (tid >> 5) & 3;   // 0..3
        const int lane = tid & 31;
        const int q = lane >> 3;             // 0..3
        const int in_q = lane & 7;           // 0..7
        const int c = in_q >> 1;             // 0..3 contiguous columns
        const int h = in_q & 1;              // 0..1 16B half
        const int k_start = (w_in_h << 2) + q; // 0..15
        const int n_col_tiles = (N + COLS_PER_TILE - 1) >> 2;
        const int total_tiles = M * n_col_tiles;
        const auto *sc16 = static_cast<const uint16_t *>(scales);

        for (int base = static_cast<int>(blockIdx.x) * 2; base < total_tiles; base += static_cast<int>(gridDim.x) * 2)
        {
            const int tile = base + half_id;
            const bool active_tile = (tile < total_tiles);
            int row = 0, col = 0;
            bool valid_col = false;
            float acc = 0.0f;
            if (active_tile)
            {
                row = tile / n_col_tiles;
                const int ct = tile - row * n_col_tiles;
                col = (ct << 2) + c;
                valid_col = (col < N);
                if (valid_col && k_start < nb)
                {
                    const int row_blk_base = row * nb;
                    const size_t init_lin = static_cast<size_t>(k_start) * N + col;
                    uint4 w4_cur = __ldcs(reinterpret_cast<const uint4 *>(payload + init_lin * 32u + static_cast<size_t>(h) * 16u));
                    uint16_t sc_cur = (h == 0) ? __ldcs(sc16 + init_lin) : uint16_t{0};
#pragma unroll 1
                    for (int kb = k_start; kb < nb; kb += KS)
                    {
                        const int kb_nxt = kb + KS;
                        uint4 w4_nxt{};
                        uint16_t sc_nxt = 0u;
                        if (kb_nxt < nb)
                        {
                            const size_t nxt_lin = static_cast<size_t>(kb_nxt) * N + col;
                            w4_nxt = __ldcs(reinterpret_cast<const uint4 *>(payload + nxt_lin * 32u + static_cast<size_t>(h) * 16u));
                            if (h == 0)
                                sc_nxt = __ldcs(sc16 + nxt_lin);
                        }
                        const int ablk = row_blk_base + kb;
                        const uint4 a4 = __ldg(reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u + static_cast<size_t>(h) * 16u));
                        int32_t dot = 0;
                        dot = __dp4a(static_cast<int32_t>(w4_cur.x), static_cast<int32_t>(a4.x), dot);
                        dot = __dp4a(static_cast<int32_t>(w4_cur.y), static_cast<int32_t>(a4.y), dot);
                        dot = __dp4a(static_cast<int32_t>(w4_cur.z), static_cast<int32_t>(a4.z), dot);
                        dot = __dp4a(static_cast<int32_t>(w4_cur.w), static_cast<int32_t>(a4.w), dot);
                        dot += __shfl_xor_sync(__activemask(), dot, 1);
                        if (h == 0)
                        {
                            const float w_scale = __half2float(__ushort_as_half(sc_cur));
                            const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                ::llaminar2::device_fp32_contract::multiply(w_scale, __ldg(q8_scales + ablk)),
                                static_cast<float>(dot));
                            acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                        }
                        w4_cur = w4_nxt;
                        sc_cur = sc_nxt;
                    }
                }
                acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
                acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
                if (q == 0 && h == 0)
                    s_q8_half[half_id][w_in_h][c] = acc;
            }
            __syncthreads();
            if (active_tile && w_in_h == 0 && q == 0 && h == 0 && valid_col)
            {
                float s = ::llaminar2::device_fp32_contract::add(
                    ::llaminar2::device_fp32_contract::add(s_q8_half[half_id][0][c], s_q8_half[half_id][1][c]),
                    ::llaminar2::device_fp32_contract::add(s_q8_half[half_id][2][c], s_q8_half[half_id][3][c]));
                const float val = s * alpha;
                float &dst = y[static_cast<size_t>(row) * y_stride + col];
                dst = ACCUMULATE ? (dst + val) : val;
            }
            __syncthreads();
        }
    }

    /** @brief Zero-hole contiguous 8-col x 4-K warp32 MXFP4 (cb=25) decode GEMV (128B/8-lanes). */
    template <bool ACCUMULATE>
    __device__ __forceinline__ void cooperativeMatmulMXFP4ZeroHoleCUDA(
        const DeviceNativeQuantisedMatrixDesc &desc,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        float *__restrict__ y,
        int M,
        int N,
        int nb,
        int y_stride,
        float alpha)
    {
        constexpr int COLS_PER_WARP = 8;
        constexpr int KS = 4;
        constexpr int RT = 2;
        const int tid = static_cast<int>(threadIdx.x);
        const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
        const int warp_id = gtid >> 5;
        const int total_warps = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
        const int lane = tid & 31;
        const int q = lane >> 3;
        const int c = lane & 7;
        const int n_col_tiles = (N + COLS_PER_WARP - 1) >> 3;
        const int n_row_tiles = (M + RT - 1) / RT;
        const int total_tiles = n_row_tiles * n_col_tiles;
        const auto *sc16 = static_cast<const uint16_t *>(desc.scales);

        for (int tile = warp_id; tile < total_tiles; tile += total_warps)
        {
            const int rt = tile / n_col_tiles;
            const int ct = tile - rt * n_col_tiles;
            const int col = (ct << 3) + c;
            const bool valid_col = (col < N);
            const int row_base = rt * RT;
            const int row_count = min(RT, M - row_base);
            float acc[RT] = {0.0f, 0.0f};
            if (valid_col)
            {
                for (int kb = q; kb < nb; kb += KS)
                {
                    const size_t linear = static_cast<size_t>(kb) * N + col;
                    int32_t w[8];
                    nq::decode_groups_vec<25u>(desc.payload + linear * 16u, w);
                    const uint16_t raw_sc = ::llaminar2::native_quantised_scale::loadStagedPrimary(
                        25u, sc16, static_cast<std::uint32_t>(linear));
                    const float w_scale = ::llaminar2::native_quantised_scale::stagedNativeScale(raw_sc);
#pragma unroll 1
                    for (int r = 0; r < RT; ++r)
                    {
                        if (r >= row_count)
                            break;
                        const int ablk = (row_base + r) * nb + kb;
                        const uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u));
                        const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u + 16u));
                        int32_t dot = 0;
                        dot = __dp4a(w[0], static_cast<int32_t>(a0.x), dot);
                        dot = __dp4a(w[1], static_cast<int32_t>(a0.y), dot);
                        dot = __dp4a(w[2], static_cast<int32_t>(a0.z), dot);
                        dot = __dp4a(w[3], static_cast<int32_t>(a0.w), dot);
                        dot = __dp4a(w[4], static_cast<int32_t>(a1.x), dot);
                        dot = __dp4a(w[5], static_cast<int32_t>(a1.y), dot);
                        dot = __dp4a(w[6], static_cast<int32_t>(a1.z), dot);
                        dot = __dp4a(w[7], static_cast<int32_t>(a1.w), dot);
                        const float contrib = ::llaminar2::device_fp32_contract::multiply(
                            ::llaminar2::device_fp32_contract::multiply(w_scale, __ldg(q8_scales + ablk)),
                            static_cast<float>(dot));
                        acc[r] = ::llaminar2::device_fp32_contract::add(acc[r], contrib);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RT; ++r)
            {
                if (r < row_count)
                {
                    float s = acc[r];
                    s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor_sync(0xffffffffu, s, 16));
                    s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor_sync(0xffffffffu, s, 8));
                    if (q == 0 && valid_col)
                    {
                        const float val = s * alpha;
                        float &dst = y[static_cast<size_t>(row_base + r) * y_stride + col];
                        dst = ACCUMULATE ? (dst + val) : val;
                    }
                }
            }
        }
    }

    /** @brief Coalesced 4-col x 8-K-split warp32 GEMV for arbitrary NativeQuantised codebook CB (0-ULP!). */
    template <uint8_t CB, bool ACCUMULATE, int RT = 2>
    __device__ __forceinline__ void cooperativeMatmulWarp32CB(
        const DeviceNativeQuantisedMatrixDesc &desc,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        const int32_t *__restrict__ q8_sums,
        float *__restrict__ y,
        int M,
        int N,
        int nb,
        int y_stride,
        float alpha)
    {
        constexpr int COLS_PER_WARP = 4;
        constexpr int KS = 8;
        const int tid = static_cast<int>(threadIdx.x);
        const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
        const int warp_id = gtid >> 5;
        const int total_warps = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
        const int lane = tid & 31;
        const int c = lane & 3;
        const int kq = lane >> 2; // 0..7
        const int n_col_tiles = (N + COLS_PER_WARP - 1) >> 2;
        const int n_row_tiles = (M + RT - 1) / RT;
        const int total_tiles = n_row_tiles * n_col_tiles;

        for (int tile = warp_id; tile < total_tiles; tile += total_warps)
        {
            const int rt = tile / n_col_tiles;
            const int ct = tile - rt * n_col_tiles;
            const int col = (ct << 2) + c;
            const int row_base = rt * RT;
            const int row_count = min(RT, M - row_base);
            float acc[RT];
#pragma unroll
            for (int r = 0; r < RT; ++r)
                acc[r] = 0.0f;
            if (col < N)
            {
                for (int kb = kq; kb < nb; kb += KS)
                    evalBlockRowsFixedCB<CB, RT>(desc, col, kb, q8_codes, q8_scales, q8_sums, row_base, row_count, nb, acc);
            }
#pragma unroll
            for (int r = 0; r < RT; ++r)
            {
                if (r < row_count)
                {
                    float s = acc[r];
                    s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor_sync(0xffffffffu, s, 16));
                    s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor_sync(0xffffffffu, s, 8));
                    s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor_sync(0xffffffffu, s, 4));
                    if (kq == 0 && col < N)
                    {
                        const float val = s * alpha;
                        float &dst = y[static_cast<size_t>(row_base + r) * y_stride + col];
                        dst = ACCUMULATE ? (dst + val) : val;
                    }
                }
            }
        }
    }

    /** @brief Universal 19-codebook dispatcher calling single-block `__noinline__` evaluator (0B spills, <90 KB .text!). */
    template <bool ACCUMULATE>
    __device__ __forceinline__ void cooperativeMatmulUniversalCUDA(
        const DeviceNativeQuantisedMatrixDesc &desc,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        const int32_t *__restrict__ q8_sums,
        float *__restrict__ y,
        int M,
        int N,
        int nb,
        int y_stride,
        float alpha)
    {
        constexpr int COLS_PER_WARP = 4;
        constexpr int KS = 8;
        const int tid = static_cast<int>(threadIdx.x);
        const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
        const int warp_id = gtid >> 5;
        const int total_warps = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
        const int lane = tid & 31;
        const int c = lane & 3;
        const int kq = lane >> 2; // 0..7
        const int n_col_tiles = (N + COLS_PER_WARP - 1) >> 2;
        const int total_tiles = M * n_col_tiles;

        for (int tile = warp_id; tile < total_tiles; tile += total_warps)
        {
            const int row = tile / n_col_tiles;
            const int ct = tile - row * n_col_tiles;
            const int col = (ct << 2) + c;
            float acc = 0.0f;
            if (col < N)
            {
                for (int kb = kq; kb < nb; kb += KS)
                {
                    const float contrib = evalSingleBlockUniversalCUDA(desc, col, kb, q8_codes, q8_scales, q8_sums, row, nb);
                    acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                }
            }
            acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
            acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
            acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
            if (kq == 0 && col < N)
            {
                const float val = acc * alpha;
                float &dst = y[static_cast<size_t>(row) * y_stride + col];
                dst = ACCUMULATE ? (dst + val) : val;
            }
        }
    }

    /**
     * @brief Roofline grid-cooperative projection Y[M, N] = X[M, K] @ W^T across ALL codebooks & floating formats.
     */
    template <uint8_t CB>
    static __device__ __noinline__ void callPersistentImma128x128CUDA(
        rp::PrefillImma128Shared *smem_imma,
        const int8_t *q8_codes,
        const float *q8_scales,
        const DeviceNativeQuantisedMatrixDesc &nq,
        int M,
        float *y,
        int y_stride)
    {
        rp::persistentImma128x128<CB, rp::PrefillEpilogueKind::DirectStore, 64>(
            *smem_imma, q8_codes, q8_scales, nq, M, y, nullptr, y_stride,
            static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
    }

    static __device__ __noinline__ void callPhaseFastFloatGemm64x64CUDA(
        NemoChonkCUDAPrefillShared *smem,
        const float *A,
        const void *B,
        float *C,
        int M,
        int N,
        int K,
        int C_stride,
        float alpha,
        MatrixEncoding b_enc)
    {
        phaseFastFP32Gemm64x64CUDA(*smem, A, B, C, M, N, K, C_stride, alpha, b_enc);
    }

    template <bool ACCUMULATE = false, bool ALLOW_PREFILL_GEMM = false, bool FAST_ONLY = false, bool ALLOW_FP32_GEMM = false, bool ALLOW_NARROW_Q8 = true, bool STRICT_Q8 = false>
    __device__ __forceinline__ void cooperativeMatmul(
        const float *__restrict__ x_fp32,
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        const int32_t *__restrict__ q8_sums,
        const MatrixDesc &w,
        float *__restrict__ y,
        int M,
        int y_stride,
        float alpha = 1.0f,
        NemoChonkCUDAPrefillShared *smem_gemm = nullptr)
    {
        const int N = w.rows;
        const int K = w.cols;
        if (N <= 0 || K <= 0 || M <= 0)
            return;

        if constexpr (!STRICT_Q8)
        {
            if (w.encoding != MatrixEncoding::NativeQuantised)
            {
                if constexpr (!ACCUMULATE && ALLOW_PREFILL_GEMM && (ALLOW_FP32_GEMM || !FAST_ONLY))
                {
                    const bool is_fast_float = (w.encoding == MatrixEncoding::FP32) ||
                                               (!FAST_ONLY && (w.encoding == MatrixEncoding::BF16 || w.encoding == MatrixEncoding::FP16));
                    if (is_fast_float && M >= 8 && smem_gemm != nullptr && (K & 3) == 0)
                    {
                        if constexpr (FAST_ONLY)
                            phaseFastFP32Gemm64x64CUDA(*smem_gemm, x_fp32, w.floating_data, y, M, N, K, y_stride, alpha, MatrixEncoding::FP32);
                        else
                            callPhaseFastFloatGemm64x64CUDA(smem_gemm, x_fp32, w.floating_data, y, M, N, K, y_stride, alpha, w.encoding);
                        return;
                    }
                }
                // 2-warp (64 threads/col) streaming float4 Split-K: 4 cols/CTA = 1,312 slots -> 1 wave on router_w (N=512), 0 idle tail!
                __shared__ float s_fp32_half[4][2];
                const int tid = static_cast<int>(threadIdx.x);
                const int pair_in_cta = tid >> 6;  // 0..3 (4 cols per CTA)
                const int sub_warp = (tid >> 5) & 1; // 0..1 (2 warps per col)
                const int lane64 = tid & 63;
                const int lane = tid & 31;
                const int global_pair = static_cast<int>(blockIdx.x) * 4 + pair_in_cta;
                const int total_pairs = static_cast<int>(gridDim.x) * 4;
                const int total = M * N;
                const int n_iters = (total + total_pairs - 1) / total_pairs;
#pragma unroll 1
                for (int it = 0; it < n_iters; ++it)
                {
                    const int idx = global_pair + it * total_pairs;
                    const bool active = (idx < total);
                    float sum = 0.0f;
                    int m = 0, col = 0;
                    if (active)
                    {
                        m = idx / N;
                        col = idx - m * N;
                        const float *xm = x_fp32 + static_cast<size_t>(m) * K;
                        if (w.encoding == MatrixEncoding::FP32)
                        {
                            const float *wc = static_cast<const float *>(w.floating_data) + static_cast<size_t>(col) * K;
                            if ((K & 3) == 0)
                            {
                                const float4 *xm4 = reinterpret_cast<const float4 *>(xm);
                                const float4 *wc4 = reinterpret_cast<const float4 *>(wc);
                                const int k4 = K >> 2;
#pragma unroll 1
                                for (int k = lane64; k < k4; k += 64)
                                {
                                    const float4 a = __ldg(xm4 + k);
                                    const float4 b = __ldcs(wc4 + k);
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.x, b.x));
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.y, b.y));
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.z, b.z));
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.w, b.w));
                                }
                            }
                            else
                            {
                                for (int k = lane64; k < K; k += 64)
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(__ldg(xm + k), __ldcs(wc + k)));
                            }
                        }
                        else if constexpr (!FAST_ONLY)
                        {
                            const bool is_bf16 = (w.encoding == MatrixEncoding::BF16);
                            if ((K & 3) == 0)
                            {
                                const float4 *xm4 = reinterpret_cast<const float4 *>(xm);
                                const uint2 *wc2 = reinterpret_cast<const uint2 *>(
                                    static_cast<const uint8_t *>(w.floating_data) + static_cast<size_t>(col) * K * 2u);
                                const int k4 = K >> 2;
#pragma unroll 1
                                for (int k = lane64; k < k4; k += 64)
                                {
                                    const float4 a = __ldg(xm4 + k);
                                    const uint2 u2 = __ldcs(wc2 + k);
                                    const float4 b = is_bf16 ? unpackBF16x4CUDA(u2) : unpackFP16x4CUDA(u2);
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.x, b.x));
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.y, b.y));
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.z, b.z));
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(a.w, b.w));
                                }
                            }
                            else if (is_bf16)
                            {
                                const __nv_bfloat16 *wc = static_cast<const __nv_bfloat16 *>(w.floating_data) + static_cast<size_t>(col) * K;
                                for (int k = lane64; k < K; k += 64)
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(xm[k], __bfloat162float(__ldg(wc + k))));
                            }
                            else
                            {
                                const __half *wc = static_cast<const __half *>(w.floating_data) + static_cast<size_t>(col) * K;
                                for (int k = lane64; k < K; k += 64)
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(xm[k], __half2float(__ldg(wc + k))));
                            }
                        }
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 16));
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 8));
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 4));
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
                    }
                    if (lane == 0)
                        s_fp32_half[pair_in_cta][sub_warp] = sum;
                    __syncthreads();
                    if (active && lane64 == 0)
                    {
                        const float tot = ::llaminar2::device_fp32_contract::add(
                            s_fp32_half[pair_in_cta][0], s_fp32_half[pair_in_cta][1]);
                        const float val = tot * alpha;
                        float &dst = y[static_cast<size_t>(m) * y_stride + col];
                        dst = ACCUMULATE ? (dst + val) : val;
                    }
                    __syncthreads();
                }
                return;
            }
        }

        const uint8_t cb = w.nq.codebook_id;
        const int nb = static_cast<int>(w.nq.blocks_per_row);

        // 328 TOPS INT8 Tensor Core IMMA (`cp.async` + `ldmatrix` + `mma.sync.m16n8k32.s8`) for prefill Q8_0 (+ Q6_K in Universal),
        // and 16-row 1x-decode SMEM-tiled universal GEMM for all other codebooks (Q5_K/Q4_K/IQ4_XS/MXFP4/... -> 16x faster, 0B spills!).
        if constexpr (!ACCUMULATE && ALLOW_PREFILL_GEMM)
        {
            if (smem_gemm != nullptr && alpha == 1.0f && N >= 64 && (!ALLOW_NARROW_Q8 || M > 16))
            {
                if (cb == 19u)
                {
                    if constexpr (FAST_ONLY)
                    {
                        rp::persistentImma128x128<19u, rp::PrefillEpilogueKind::DirectStore, 64>(
                            smem_gemm->imma, q8_codes, q8_scales, w.nq, M, y, nullptr, y_stride,
                            static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x));
                    }
                    else
                    {
                        callPersistentImma128x128CUDA<19u>(&smem_gemm->imma, q8_codes, q8_scales, w.nq, M, y, y_stride);
                    }
                    return;
                }
                if constexpr (!FAST_ONLY)
                {
                    if (cb == 8u)
                    {
                        callPersistentImma128x128CUDA<8u>(&smem_gemm->imma, q8_codes, q8_scales, w.nq, M, y, y_stride);
                        return;
                    }
                    if (M > 16)
                    {
                        // 16-row x 32-col warp-tiled universal GEMM overlaid in s_gemm (8 warps x 2 KB = 16 KB, 1x weight decode!)
                        const int tid = static_cast<int>(threadIdx.x);
                        const int warp_in_cta = tid >> 5;
                        const int lane = tid & 31;
                        const int warp_id = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid) >> 5;
                        const int total_warps = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
                        const int col_tiles = (N + 31) >> 5;
                        const int m_tiles = (M + 15) >> 4;
                        const int total_tiles = m_tiles * col_tiles;
                        float *s_acc_col = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(smem_gemm) + warp_in_cta * 2048u) + lane;
                        for (int tile = warp_id; tile < total_tiles; tile += total_warps)
                        {
                            const int mt = tile / col_tiles;
                            const int ct = tile - mt * col_tiles;
                            const int beg = mt << 4;
                            const int rc = min(16, M - beg);
                            const int col = (ct << 5) + lane;
                            if (col < N)
                            {
                                for (int r = 0; r < rc; ++r)
                                    s_acc_col[r * 32] = 0.0f;
#pragma unroll 1
                                for (int kb = 0; kb < nb; ++kb)
                                    evalRoutedUniversalBlockCUDA(w.nq, col, kb, nb, q8_codes, q8_scales, q8_sums, nullptr, beg, rc, s_acc_col);
                                for (int r = 0; r < rc; ++r)
                                    y[static_cast<size_t>(beg + r) * y_stride + col] = s_acc_col[r * 32];
                            }
                        }
                        __syncthreads();
                        return;
                    }
                }
            }
        }

        if (cb == 19u)
        {
            if constexpr (ALLOW_NARROW_Q8 || !ALLOW_PREFILL_GEMM || !FAST_ONLY)
            {
                cooperativeMatmulQ8_0ZeroHoleCUDA<ACCUMULATE>(
                    w.nq.payload, w.nq.scales, q8_codes, q8_scales, y, M, N, nb, y_stride, alpha);
            }
        }
        else if constexpr (!FAST_ONLY)
        {
            if (cb == 25u)
            {
                cooperativeMatmulMXFP4ZeroHoleCUDA<ACCUMULATE>(
                    w.nq, q8_codes, q8_scales, y, M, N, nb, y_stride, alpha);
            }
            else
            {
                cooperativeMatmulUniversalCUDA<ACCUMULATE>(
                    w.nq, q8_codes, q8_scales, q8_sums, y, M, N, nb, y_stride, alpha);
            }
        }
    }

    /** @brief Compact SMEM-staged Q8_0 projection slot for flat multi-projection decode GEMV. */
    struct alignas(16) BatchQ8ProjSlotCUDA
    {
        const uint8_t *payload;
        const void *scales;
        float *y;
        int N;
        int nb;
        int y_stride;
        float alpha;
        int tile_end;
    };

    __device__ __forceinline__ void fillBatchQ8SlotCUDA(
        BatchQ8ProjSlotCUDA &slot,
        const MatrixDesc &w,
        float *y,
        int y_stride,
        float alpha,
        int &running_tiles,
        bool &all_q8)
    {
        if (w.encoding != MatrixEncoding::NativeQuantised || w.nq.codebook_id != 19u)
            all_q8 = false;
        const int n_ct = (w.rows > 0 && w.cols > 0) ? ((w.rows + 3) >> 2) : 0;
        running_tiles += n_ct;
        slot.payload = w.nq.payload;
        slot.scales = w.nq.scales;
        slot.y = y;
        slot.N = w.rows;
        slot.nb = static_cast<int>(w.nq.blocks_per_row);
        slot.y_stride = y_stride;
        slot.alpha = alpha;
        slot.tile_end = running_tiles;
    }

    /** @brief Fused flat multi-projection ZERO-__syncthreads(), ZERO-SMEM 1-warp32 (`4c x 2h x 4k`) Q8_0 decode GEMV. */
    __device__ __forceinline__ void cooperativeMatmulBatchQ8DecodeCUDA(
        const int8_t *__restrict__ q8_codes,
        const float *__restrict__ q8_scales,
        const BatchQ8ProjSlotCUDA *s_projs,
        int num_projs,
        int M)
    {
        const int total_col_tiles = s_projs[num_projs - 1].tile_end;
        if (total_col_tiles <= 0 || M <= 0)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
        const int warp_id = gtid >> 5;
        const int total_warps = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
        const int lane = tid & 31;
        const int q = lane >> 3;        // 0..3 K-split
        const int in_q = lane & 7;      // 0..7
        const int c = in_q >> 1;        // 0..3 col
        const int h = in_q & 1;         // 0..1 half
        const int total_tiles = M * total_col_tiles;

        for (int tile = warp_id; tile < total_tiles; tile += total_warps)
        {
            const int row = tile / total_col_tiles;
            const int gct = tile - row * total_col_tiles;
            int p = 0;
            int p_start = 0;
            for (int k = 0; k < num_projs; ++k)
            {
                const int te = s_projs[k].tile_end;
                if (gct < te)
                {
                    p = k;
                    break;
                }
                p_start = te;
            }
            const int ct = gct - p_start;
            const BatchQ8ProjSlotCUDA slot = s_projs[p];
            const int col = (ct << 2) + c;
            float acc = 0.0f;
            if (col < slot.N && q < slot.nb)
            {
                const auto *sc16 = static_cast<const uint16_t *>(slot.scales);
                const int row_blk_base = row * slot.nb;
                const size_t init_lin = static_cast<size_t>(q) * slot.N + col;
                uint4 w4_cur = __ldcs(reinterpret_cast<const uint4 *>(slot.payload + init_lin * 32u + static_cast<size_t>(h) * 16u));
                uint16_t sc_cur = (h == 0) ? __ldg(sc16 + init_lin) : uint16_t{0};
#pragma unroll 1
                for (int kb = q; kb < slot.nb; kb += 4)
                {
                    const int kb_nxt = kb + 4;
                    uint4 w4_nxt{};
                    uint16_t sc_nxt = 0u;
                    if (kb_nxt < slot.nb)
                    {
                        const size_t nxt_lin = static_cast<size_t>(kb_nxt) * slot.N + col;
                        w4_nxt = __ldcs(reinterpret_cast<const uint4 *>(slot.payload + nxt_lin * 32u + static_cast<size_t>(h) * 16u));
                        if (h == 0)
                            sc_nxt = __ldg(sc16 + nxt_lin);
                    }
                    const int ablk = row_blk_base + kb;
                    const uint4 a4 = __ldg(reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u + static_cast<size_t>(h) * 16u));
                    int32_t dot = 0;
                    dot = __dp4a(static_cast<int32_t>(w4_cur.x), static_cast<int32_t>(a4.x), dot);
                    dot = __dp4a(static_cast<int32_t>(w4_cur.y), static_cast<int32_t>(a4.y), dot);
                    dot = __dp4a(static_cast<int32_t>(w4_cur.z), static_cast<int32_t>(a4.z), dot);
                    dot = __dp4a(static_cast<int32_t>(w4_cur.w), static_cast<int32_t>(a4.w), dot);
                    dot += __shfl_xor_sync(__activemask(), dot, 1);
                    if (h == 0)
                    {
                        const float w_scale = __half2float(__ushort_as_half(sc_cur));
                        const float contrib = ::llaminar2::device_fp32_contract::multiply(
                            ::llaminar2::device_fp32_contract::multiply(w_scale, __ldg(q8_scales + ablk)),
                            static_cast<float>(dot));
                        acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                    }
                    w4_cur = w4_nxt;
                    sc_cur = sc_nxt;
                }
            }
            acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
            acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
            if (q == 0 && h == 0 && col < slot.N)
                slot.y[static_cast<size_t>(row) * slot.y_stride + col] = acc * slot.alpha;
        }
    }

    /** @brief Grid-cooperative 3-stream Wide Residual write: S = mix @ S + write_w * update. */
    __device__ __forceinline__ void cooperativeWideResWrite(
        float *__restrict__ streams,
        const float *__restrict__ mix,
        const float *__restrict__ write_w,
        const float *__restrict__ update,
        int M,
        int H)
    {
        const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
        const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
        const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
        const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
        const int total = M * H;
        const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
        const int gstride = gridDim.x * blockDim.x;
        for (int idx = gtid; idx < total; idx += gstride)
        {
            const int m = idx / H;
            const int c = idx - m * H;
            float *sm = streams + static_cast<size_t>(m) * 3 * H;
            const float s0 = sm[0 * H + c];
            const float s1 = sm[1 * H + c];
            const float s2 = sm[2 * H + c];
            const float u = update[idx];
            sm[0 * H + c] = m00 * s0 + m01 * s1 + m02 * s2 + w0 * u;
            sm[1 * H + c] = m10 * s0 + m11 * s1 + m12 * s2 + w1 * u;
            sm[2 * H + c] = m20 * s0 + m21 * s1 + m22 * s2 + w2 * u;
        }
    }

    /** @brief Grid-cooperative 3-stream Wide Residual read + RMSNorm: 1 CTA per row. */
    __device__ __forceinline__ void cooperativeWideResReadNorm(
        const float *__restrict__ streams,
        const float *__restrict__ read_w,
        const float *__restrict__ norm_w,
        float *__restrict__ out,
        int M,
        int H,
        float eps,
        float *smem_reduce)
    {
        const float w0 = read_w[0], w1 = read_w[1], w2 = read_w[2];
        for (int m = blockIdx.x; m < M; m += gridDim.x)
        {
            const float *sm = streams + static_cast<size_t>(m) * 3 * H;
            float *om = out + static_cast<size_t>(m) * H;
            float local_ss = 0.0f;
            for (int c = threadIdx.x; c < H; c += blockDim.x)
            {
                const float v = w0 * sm[0 * H + c] + w1 * sm[1 * H + c] + w2 * sm[2 * H + c];
                om[c] = v;
                local_ss += v * v;
            }
            const float ss = blockReduceSum(local_ss, smem_reduce);
            const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
            for (int c = threadIdx.x; c < H; c += blockDim.x)
                om[c] = om[c] * inv * norm_w[c];
        }
    }

    /**
     * @brief Fused WideResWrite + WideResReadNorm + Q8_0 quantization (plus optional fused MoE shortcut read+norm).
     *
     * When `grid_par != nullptr && partial_ss != nullptr && H == 3072 && M <= 16`, parallelizes across
     * `12 CTAs/row` (1 channel/thread, zero loop, fixed 0..11 reduction order -> 0-ULP serial-row equivalence!).
     */
    __device__ __forceinline__ void cooperativeFusedWideResWriteReadNormQuantQ8CUDA(
        float *__restrict__ streams,
        const float *__restrict__ mix,
        const float *__restrict__ write_w,
        const float *__restrict__ update,
        const float *__restrict__ read_w,
        const float *__restrict__ norm_w,
        float *__restrict__ out,
        int8_t *__restrict__ q8_codes,
        float *__restrict__ q8_scales,
        int32_t *__restrict__ q8_sums,
        int M,
        int H,
        float eps,
        float *smem_reduce,
        cg::grid_group *grid_par = nullptr,
        float *partial_ss = nullptr,
        const float *sc_read_w = nullptr,
        const float *sc_norm_w = nullptr,
        float *sc_out = nullptr,
        const float *update2 = nullptr,
        int update2_stride = 0)
    {
        const bool do_write = (mix != nullptr);
        const int tid = static_cast<int>(threadIdx.x);
        const int warp_in_cta = tid >> 5;
        const int lane = tid & 31;
        const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
        const int nb = H >> 5;

        if (grid_par != nullptr && partial_ss != nullptr && H == 3072 && M <= 16 && blockDim.x == 256u)
        {
            constexpr int kChunks = 12; // 12 * 256 = 3072
            const bool do_sc = (sc_read_w != nullptr && sc_norm_w != nullptr && sc_out != nullptr);
            const int total_tasks = M * kChunks;
#pragma unroll 1
            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
            {
                const int m = task / kChunks;
                const int ch = task - m * kChunks;
                const int c = (ch << 8) + tid;
                float *sm = streams + static_cast<size_t>(m) * 3 * H;
                float s0 = sm[0 * H + c];
                float s1 = sm[1 * H + c];
                float s2 = sm[2 * H + c];
                if (do_write)
                {
                    float u = update[static_cast<size_t>(m) * H + c];
                    if (update2 != nullptr)
                        u += update2[static_cast<size_t>(m) * update2_stride + c];
                    const float n0 = __ldg(mix + 0) * s0 + __ldg(mix + 1) * s1 + __ldg(mix + 2) * s2 + __ldg(write_w + 0) * u;
                    const float n1 = __ldg(mix + 3) * s0 + __ldg(mix + 4) * s1 + __ldg(mix + 5) * s2 + __ldg(write_w + 1) * u;
                    const float n2 = __ldg(mix + 6) * s0 + __ldg(mix + 7) * s1 + __ldg(mix + 8) * s2 + __ldg(write_w + 2) * u;
                    sm[0 * H + c] = n0;
                    sm[1 * H + c] = n1;
                    sm[2 * H + c] = n2;
                    s0 = n0; s1 = n1; s2 = n2;
                }
                const float v = __ldg(read_w + 0) * s0 + __ldg(read_w + 1) * s1 + __ldg(read_w + 2) * s2;
                out[static_cast<size_t>(m) * H + c] = v;
                const float ch_ss = blockReduceSum(v * v, smem_reduce);
                if (tid == 0)
                    partial_ss[m * kChunks + ch] = ch_ss;
                if (do_sc)
                {
                    const float sv = __ldg(sc_read_w + 0) * s0 + __ldg(sc_read_w + 1) * s1 + __ldg(sc_read_w + 2) * s2;
                    sc_out[static_cast<size_t>(m) * H + c] = sv;
                    const float sc_ss = blockReduceSum(sv * sv, smem_reduce);
                    if (tid == 0)
                        partial_ss[16 * kChunks + m * kChunks + ch] = sc_ss;
                }
            }
            grid_par->sync();

#pragma unroll 1
            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
            {
                const int m = task / kChunks;
                const int ch = task - m * kChunks;
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < kChunks; ++i)
                    ss += partial_ss[m * kChunks + i];
                const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
                const int kb = (ch << 3) + warp_in_cta; // 8 Q8 blocks per 256-thread chunk
                const int c = (kb << 5) + lane;
                float *om = out + static_cast<size_t>(m) * H;
                const float val = om[c] * inv * __ldg(norm_w + c);
                om[c] = val;
                float amax = fabsf(val);
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                const float scale = amax * (1.0f / 127.0f);
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int qi = __float2int_rn(val * inv_s);
                qi = max(-127, min(127, qi));
                const int ablk = m * nb + kb;
                q8_codes[static_cast<size_t>(ablk) * 32u + lane] = static_cast<int8_t>(qi);
                if (lane == 0)
                    q8_scales[ablk] = scale;
                if (q8_sums)
                {
                    int sg = qi;
                    sg += __shfl_xor_sync(0xffffffffu, sg, 4);
                    sg += __shfl_xor_sync(0xffffffffu, sg, 2);
                    sg += __shfl_xor_sync(0xffffffffu, sg, 1);
                    if ((lane & 7) == 0)
                        q8_sums[static_cast<size_t>(ablk) * 4u + (lane >> 3)] = sg;
                }
                if (do_sc)
                {
                    float sc_ss = 0.0f;
#pragma unroll
                    for (int i = 0; i < kChunks; ++i)
                        sc_ss += partial_ss[16 * kChunks + m * kChunks + i];
                    const float sc_inv = rsqrtf(sc_ss / static_cast<float>(H) + eps);
                    float *scm = sc_out + static_cast<size_t>(m) * H;
                    scm[c] = scm[c] * sc_inv * __ldg(sc_norm_w + c);
                }
            }
            return;
        }

#pragma unroll 1
        for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x))
        {
            float *sm = streams + static_cast<size_t>(m) * 3 * H;
            float *om = out + static_cast<size_t>(m) * H;
            const float *um = do_write ? (update + static_cast<size_t>(m) * H) : nullptr;
            float local_ss = 0.0f;
#pragma unroll 1
            for (int c = tid; c < H; c += static_cast<int>(blockDim.x))
            {
                float s0 = sm[0 * H + c];
                float s1 = sm[1 * H + c];
                float s2 = sm[2 * H + c];
                if (do_write)
                {
                    float u = um[c];
                    if (update2 != nullptr)
                        u += update2[static_cast<size_t>(m) * update2_stride + c];
                    const float n0 = __ldg(mix + 0) * s0 + __ldg(mix + 1) * s1 + __ldg(mix + 2) * s2 + __ldg(write_w + 0) * u;
                    const float n1 = __ldg(mix + 3) * s0 + __ldg(mix + 4) * s1 + __ldg(mix + 5) * s2 + __ldg(write_w + 1) * u;
                    const float n2 = __ldg(mix + 6) * s0 + __ldg(mix + 7) * s1 + __ldg(mix + 8) * s2 + __ldg(write_w + 2) * u;
                    sm[0 * H + c] = n0;
                    sm[1 * H + c] = n1;
                    sm[2 * H + c] = n2;
                    s0 = n0; s1 = n1; s2 = n2;
                }
                const float v = __ldg(read_w + 0) * s0 + __ldg(read_w + 1) * s1 + __ldg(read_w + 2) * s2;
                om[c] = v;
                local_ss += v * v;
            }
            const float ss = blockReduceSum(local_ss, smem_reduce);
            const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
#pragma unroll 1
            for (int kb = warp_in_cta; kb < nb; kb += warps_per_cta)
            {
                const int c = (kb << 5) + lane;
                const float val = om[c] * inv * norm_w[c];
                om[c] = val;
                float amax = fabsf(val);
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                const float scale = amax * (1.0f / 127.0f);
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int qi = __float2int_rn(val * inv_s);
                qi = max(-127, min(127, qi));
                const int ablk = m * nb + kb;
                q8_codes[static_cast<size_t>(ablk) * 32u + lane] = static_cast<int8_t>(qi);
                if (lane == 0)
                    q8_scales[ablk] = scale;
                if (q8_sums)
                {
                    int sg = qi;
                    sg += __shfl_xor_sync(0xffffffffu, sg, 4);
                    sg += __shfl_xor_sync(0xffffffffu, sg, 2);
                    sg += __shfl_xor_sync(0xffffffffu, sg, 1);
                    if ((lane & 7) == 0)
                        q8_sums[static_cast<size_t>(ablk) * 4u + (lane >> 3)] = sg;
                }
            }
        }
        if (sc_read_w != nullptr && sc_norm_w != nullptr && sc_out != nullptr)
            cooperativeWideResReadNorm(streams, sc_read_w, sc_norm_w, sc_out, M, H, eps, smem_reduce);
    }

    /** @brief Grid-cooperative plain RMSNorm: 1 CTA per row. */
    __device__ __forceinline__ void cooperativeRMSNorm(
        const float *__restrict__ in,
        const float *__restrict__ norm_w,
        float *__restrict__ out,
        int M,
        int H,
        float eps,
        float *smem_reduce)
    {
        for (int m = blockIdx.x; m < M; m += gridDim.x)
        {
            const float *im = in + static_cast<size_t>(m) * H;
            float *om = out + static_cast<size_t>(m) * H;
            float local_ss = 0.0f;
            for (int c = threadIdx.x; c < H; c += blockDim.x)
            {
                const float v = im[c];
                local_ss += v * v;
            }
            const float ss = blockReduceSum(local_ss, smem_reduce);
            const float inv = rsqrtf(ss / static_cast<float>(H) + eps);
            for (int c = threadIdx.x; c < H; c += blockDim.x)
                om[c] = im[c] * inv * norm_w[c];
        }
    }

    /** @brief Grid-cooperative affine LayerNorm: 1 CTA per row. */
    __device__ __forceinline__ void cooperativeLayerNorm(
        const float *__restrict__ in,
        const float *__restrict__ w,
        const float *__restrict__ b,
        float *__restrict__ out,
        int M,
        int D,
        float eps,
        float *smem_reduce)
    {
        for (int m = blockIdx.x; m < M; m += gridDim.x)
        {
            const float *im = in + static_cast<size_t>(m) * D;
            float *om = out + static_cast<size_t>(m) * D;
            float local_sum = 0.0f;
            for (int c = threadIdx.x; c < D; c += blockDim.x)
                local_sum += im[c];
            const float mean = blockReduceSum(local_sum, smem_reduce) / static_cast<float>(D);
            float local_var = 0.0f;
            for (int c = threadIdx.x; c < D; c += blockDim.x)
            {
                const float d = im[c] - mean;
                local_var += d * d;
            }
            const float inv = rsqrtf(blockReduceSum(local_var, smem_reduce) / static_cast<float>(D) + eps);
            for (int c = threadIdx.x; c < D; c += blockDim.x)
                om[c] = (im[c] - mean) * inv * w[c] + b[c];
        }
    }

    /** @brief Fused previous-layer post-AllReduce epilogue executed inside consumer megakernel. */
    template <bool ALLOW_PREFILL_GEMM = false, bool FAST_ONLY = false, bool STRICT_Q8 = false>
    __device__ __forceinline__ void cooperativePrevEpilogue(
        cg::grid_group &grid,
        const PrevEpilogueDesc &ep,
        float *__restrict__ streams,
        int M,
        int H,
        int D_latent,
        float *scratch_fp32,
        float *smem_reduce,
        NemoChonkCUDAPrefillShared *smem_gemm = nullptr,
        float *par_ss = nullptr,
        bool defer_wideres_write = false)
    {
        if (ep.kind == PrevEpilogueKind::None)
            return;
        if (ep.kind == PrevEpilogueKind::InitWideResFromEmbed)
        {
            const int total = M * H;
            const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
            const int gstride = gridDim.x * blockDim.x;
            for (int idx = gtid; idx < total; idx += gstride)
            {
                const int m = idx / H;
                const int c = idx - m * H;
                const float v = ep.prev_ar_buf[idx];
                float *sm = streams + static_cast<size_t>(m) * 3 * H;
                sm[0 * H + c] = v;
                sm[1 * H + c] = v;
                sm[2 * H + c] = v;
            }
            grid.sync();
            return;
        }
        if (ep.kind == PrevEpilogueKind::PlainWideResWrite)
        {
            cooperativeWideResWrite(streams, ep.hc_mix, ep.hc_write, ep.prev_ar_buf, M, H);
            grid.sync();
            return;
        }

        const int stride = H + D_latent;
        const bool defer = defer_wideres_write && (ep.kind == PrevEpilogueKind::MoELatentUpWideResWrite);
        float *normed_lat = scratch_fp32;
        float *ffn_out = defer ? (scratch_fp32 + static_cast<size_t>(M) * H)
                               : (normed_lat + static_cast<size_t>(M) * D_latent);
        const int nb_lat = D_latent >> 5;
        int8_t *q8_codes = alignUp16Ptr<int8_t>(
            defer ? (normed_lat + static_cast<size_t>(M) * D_latent)
                  : (ffn_out + static_cast<size_t>(M) * H));
        float *q8_scales = alignUp16Ptr<float>(q8_codes + static_cast<size_t>(M) * D_latent);
        int32_t *q8_sums = alignUp16Ptr<int32_t>(q8_scales + static_cast<size_t>(M) * nb_lat);

        // Fused routed_norm + Q8 quantization (3-CTA/row parallel when D_latent==768 && M<=16!)
        const bool need_q8 = (ep.latent_up.encoding == MatrixEncoding::NativeQuantised);
        const int tid_e = static_cast<int>(threadIdx.x);
        const int warp_e = tid_e >> 5;
        const int lane_e = tid_e & 31;
        const int warps_cta = static_cast<int>(blockDim.x) >> 5;
        if (par_ss != nullptr && D_latent == 768 && M <= 16 && blockDim.x == 256u)
        {
            constexpr int kLatChunks = 3;
            const int total_lat = M * kLatChunks;
#pragma unroll 1
            for (int task = static_cast<int>(blockIdx.x); task < total_lat; task += static_cast<int>(gridDim.x))
            {
                const int m = task / kLatChunks;
                const int ch = task - m * kLatChunks;
                const int c = (ch << 8) + tid_e;
                const float v = ep.prev_ar_buf[static_cast<size_t>(m) * stride + H + c];
                const float ch_ss = blockReduceSum(v * v, smem_reduce);
                if (tid_e == 0)
                    par_ss[m * kLatChunks + ch] = ch_ss;
            }
            grid.sync();
#pragma unroll 1
            for (int task = static_cast<int>(blockIdx.x); task < total_lat; task += static_cast<int>(gridDim.x))
            {
                const int m = task / kLatChunks;
                const int ch = task - m * kLatChunks;
                const float ss = par_ss[m * kLatChunks + 0] + par_ss[m * kLatChunks + 1] + par_ss[m * kLatChunks + 2];
                const float inv = rsqrtf(ss / static_cast<float>(D_latent) + ep.rms_eps);
                const float *src = ep.prev_ar_buf + static_cast<size_t>(m) * stride + H;
                float *dst = normed_lat + static_cast<size_t>(m) * D_latent;
                if (need_q8)
                {
                    const int kb = (ch << 3) + warp_e;
                    const int c = (kb << 5) + lane_e;
                    const float val = src[c] * inv * __ldg(ep.routed_norm_w + c);
                    dst[c] = val;
                    float amax = fabsf(val);
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    const float scale = amax * (1.0f / 127.0f);
                    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    const int qi = max(-127, min(127, __float2int_rn(val * inv_s)));
                    const int ablk = m * nb_lat + kb;
                    q8_codes[static_cast<size_t>(ablk) * 32u + lane_e] = static_cast<int8_t>(qi);
                    if (lane_e == 0)
                        q8_scales[ablk] = scale;
                    if constexpr (!FAST_ONLY)
                    {
                        int sg = qi;
                        sg += __shfl_xor_sync(0xffffffffu, sg, 4);
                        sg += __shfl_xor_sync(0xffffffffu, sg, 2);
                        sg += __shfl_xor_sync(0xffffffffu, sg, 1);
                        if ((lane_e & 7) == 0)
                            q8_sums[static_cast<size_t>(ablk) * 4u + (lane_e >> 3)] = sg;
                    }
                }
                else
                {
                    const int c = (ch << 8) + tid_e;
                    dst[c] = src[c] * inv * __ldg(ep.routed_norm_w + c);
                }
            }
            grid.sync();
        }
        else
        {
            for (int m = blockIdx.x; m < M; m += gridDim.x)
            {
                const float *src = ep.prev_ar_buf + static_cast<size_t>(m) * stride + H;
                float *dst = normed_lat + static_cast<size_t>(m) * D_latent;
                float local_ss = 0.0f;
                for (int c = tid_e; c < D_latent; c += static_cast<int>(blockDim.x))
                {
                    const float v = src[c];
                    local_ss += v * v;
                }
                const float ss = blockReduceSum(local_ss, smem_reduce);
                const float inv = rsqrtf(ss / static_cast<float>(D_latent) + ep.rms_eps);
                if (need_q8)
                {
                    for (int kb = warp_e; kb < nb_lat; kb += warps_cta)
                    {
                        const int c = (kb << 5) + lane_e;
                        const float val = src[c] * inv * ep.routed_norm_w[c];
                        dst[c] = val;
                        float amax = fabsf(val);
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        const float scale = amax * (1.0f / 127.0f);
                        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        const int qi = max(-127, min(127, __float2int_rn(val * inv_s)));
                        const int ablk = m * nb_lat + kb;
                        q8_codes[static_cast<size_t>(ablk) * 32u + lane_e] = static_cast<int8_t>(qi);
                        if (lane_e == 0)
                            q8_scales[ablk] = scale;
                        if constexpr (!FAST_ONLY)
                        {
                            int sg = qi;
                            sg += __shfl_xor_sync(0xffffffffu, sg, 4);
                            sg += __shfl_xor_sync(0xffffffffu, sg, 2);
                            sg += __shfl_xor_sync(0xffffffffu, sg, 1);
                            if ((lane_e & 7) == 0)
                                q8_sums[static_cast<size_t>(ablk) * 4u + (lane_e >> 3)] = sg;
                        }
                    }
                }
                else
                {
                    for (int c = tid_e; c < D_latent; c += static_cast<int>(blockDim.x))
                        dst[c] = src[c] * inv * ep.routed_norm_w[c];
                }
            }
            grid.sync();
        }

        cooperativeMatmul<false, ALLOW_PREFILL_GEMM, FAST_ONLY, false, false, STRICT_Q8>(
            normed_lat, q8_codes, q8_scales, q8_sums, ep.latent_up, ffn_out, M, H, 1.0f, smem_gemm);
        grid.sync();

        if (defer)
            return;

        const int total = M * H;
        const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
        const int gstride = gridDim.x * blockDim.x;
        if (ep.kind == PrevEpilogueKind::MoELatentUpWideResWrite)
        {
            const float m00 = ep.hc_mix[0], m01 = ep.hc_mix[1], m02 = ep.hc_mix[2];
            const float m10 = ep.hc_mix[3], m11 = ep.hc_mix[4], m12 = ep.hc_mix[5];
            const float m20 = ep.hc_mix[6], m21 = ep.hc_mix[7], m22 = ep.hc_mix[8];
            const float w0 = ep.hc_write[0], w1 = ep.hc_write[1], w2 = ep.hc_write[2];
            for (int idx = gtid; idx < total; idx += gstride)
            {
                const int m = idx / H;
                const int c = idx - m * H;
                const float u = ffn_out[idx] + ep.prev_ar_buf[static_cast<size_t>(m) * stride + c];
                float *sm = streams + static_cast<size_t>(m) * 3 * H;
                const float s0 = sm[0 * H + c], s1 = sm[1 * H + c], s2 = sm[2 * H + c];
                sm[0 * H + c] = m00 * s0 + m01 * s1 + m02 * s2 + w0 * u;
                sm[1 * H + c] = m10 * s0 + m11 * s1 + m12 * s2 + w1 * u;
                sm[2 * H + c] = m20 * s0 + m21 * s1 + m22 * s2 + w2 * u;
            }
        }
        else
        {
            for (int idx = gtid; idx < total; idx += gstride)
            {
                const int m = idx / H;
                const int c = idx - m * H;
                streams[idx] += ffn_out[idx] + ep.prev_ar_buf[static_cast<size_t>(m) * stride + c];
            }
        }
        grid.sync();
    }

} // namespace llaminar2::cuda::nemochonk
