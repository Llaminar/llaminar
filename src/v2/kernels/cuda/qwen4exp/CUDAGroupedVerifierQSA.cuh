/**
 * @file CUDAGroupedVerifierQSA.cuh
 * @brief Persistent cooperative CUDA M = 1..16 MTP Grouped Verifier QSA Pre & Post megakernels.
 *
 * Collapses all participant-local QSA verifier work across M = 1..16 speculative tokens into:
 *   1. `cudaGroupedVerifierQSAPreKernel<Mode>` (1 cooperative launch, 2 CTAs/SM = 160 CTAs on sm_86):
 *      - Pre-append replay, optional absorbed `qsa_snapshot_prior`, & `row_params_out[0..live_rows-1]`
 *      - Roofline block-major HC Prefix (`fastHCWriteNormQ8` -> 1-ahead coalesced `uint4` XOR `ldmatrix.x4`
 *        `fastPhaseHCDown16ColLdm` || overlapped `HC_Inj` -> `fastHCDownReduce2BufSiluTwoTerm` ->
 *        80-CTA fused `fastHCUpReadQ8Fused80`, eliminating `read_logits_out` re-read & 1 `grid.sync()`!)
 *      - Roofline block-major `Wq` (direct `Q`/`fa_gate` split), `Wk`, `Wv`, `qsa_key`, ranking-guarded
 *        `qsa_query`:
 *          * `Q8Only`: 1-ahead coalesced `ld.global.cs.v4.u32` + block-major XOR `ldmatrix.x4` IMMA
 *            (`fastQ8Tile32PrefQSA` + continuous cross-`p_base` `fastQ8Tile16PrefQSA`)
 *          * `Q6Fast` / `Q5Fast`: 1-ahead coalesced `uint4` + block-major `mma.m16n8k16.s8` (2x TC for Q6_K)
 *            (`fastQ56Tile32PrefQSA` + 2-part/warp `fastQ56Tile16Kb16QSA`)
 *          * Wave-2-hidden concurrent 4-col BF16/FP16/FP32 Indexer Key || Query on idle tail CTAs
 *      - Per-(row, head) Q/K RMSNorm + 64-dim split-half RoPE + FP16 KV ring append
 *        + canonical device `ring_head` / `cached_tokens` advance
 *   2. `cudaGroupedVerifierQSAPostKernel<Mode>` (1 cooperative launch):
 *      - Exact `foldAttentionPrefix` (Parts=33 or 8) + sigmoid `fa_gate` + block-major `SingleQ8`
 *      - Roofline 1-wave 16-col `Wo` (`fastQ8Tile16PrefQSA` for `Q8Only`, `fastQ56Tile16Kb16QSA` for
 *        `Q6Fast`/`Q5Fast`, `verifierDenseTile16Kb16LdmTmma` for `Q4Fast`/M=1) -> `attn_proj` (0-ULP!)
 */
#pragma once

#include "kernels/common/NativeCounter64.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierFloat.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierMma.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"
#include "tensors/NativeQuantisedSuperblockMetadata.h"
#include "tensors/TensorKernels.h"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_qsa
{
    namespace detail
    {
        /** @brief Streaming global FP32 store (avoid L1/L2 pollution on dead-in-layer outputs). */
        __device__ __forceinline__ void stGlobalCsF32(float *p, float v)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v));
#else
            *p = v;
#endif
        }

        /** @brief Streaming global float4 store for coalesced dead-in-layer writes. */
        __device__ __forceinline__ void stGlobalCsF4(float4 *p, float4 v)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
            *p = v;
#endif
        }

        __device__ __forceinline__ void prefetchGlobalL2(const void *p)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
            (void)p;
#endif
        }

        /** @brief Zero-accumulated m16n8k16.s8 IMMA (2x tensor-core throughput for dual-scale Q6_K halves). */
        __device__ __forceinline__ void mmaM16N8K16Zero(
            int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};\n"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(a0), "r"(a1), "r"(b0));
#else
            (void)a0; (void)a1; (void)b0;
            d[0] = d[1] = d[2] = d[3] = 0;
#endif
        }

        /** @brief Exact 0-ULP Q5_K block contribution using pre-converted float(act_sum). */
        __device__ __forceinline__ float evalQ5f(
            int32_t dot, float sc, float w_d, float w_m, float smf)
        {
            using namespace device_fp32_contract;
            return add(multiply(multiply(sc, w_d), static_cast<float>(dot)),
                       multiply(multiply(sc, w_m), smf));
        }

        __device__ __forceinline__ unsigned readTidFresh()
        {
            return threadIdx.x;
        }

        /** @brief 2-col-per-CTA register-only 2x-unrolled router projection across 64 idle Wave-2 CTAs (0-ULP). */
        __device__ __forceinline__ void fastFloatRouterProjection2Col(
            const float *__restrict__ x_fp32,
            const void *__restrict__ w_ptr,
            std::uint8_t encoding_u8,
            float *__restrict__ out,
            int live_rows,
            int N,
            int K,
            int cta_id,
            int num_ctas)
        {
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const int r0 = static_cast<int>(warp);
            const int r1 = r0 + 8;
            if (r0 >= live_rows)
                return;
            const bool has_r1 = (r1 < live_rows);
            const int k_vec4 = K >> 2;
            const float4 *xp0 = reinterpret_cast<const float4 *>(x_fp32) + static_cast<std::size_t>(r0) * k_vec4;
            const float4 *xp1 = reinterpret_cast<const float4 *>(x_fp32) + static_cast<std::size_t>(has_r1 ? r1 : 0) * k_vec4;
            auto fma4 = [](float s, float4 xf, float4 wf) __attribute__((always_inline)) -> float {
                s = fmaf(xf.x, wf.x, s); s = fmaf(xf.y, wf.y, s);
                s = fmaf(xf.z, wf.z, s); s = fmaf(xf.w, wf.w, s);
                return s;
            };
            auto load_wf = [&](std::size_t w_off, int kv) __attribute__((always_inline)) -> float4 {
                if (encoding_u8 == 3u)
                {
                    const uint2 w2 = __ldg(reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(w_ptr) + w_off) + kv);
                    return make_float4(
                        __uint_as_float((w2.x & 0xffffu) << 16), __uint_as_float(w2.x & 0xffff0000u),
                        __uint_as_float((w2.y & 0xffffu) << 16), __uint_as_float(w2.y & 0xffff0000u));
                }
                else if (encoding_u8 == 2u)
                {
                    const uint2 w2 = __ldg(reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(w_ptr) + w_off) + kv);
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.y));
                    return make_float4(f0.x, f0.y, f1.x, f1.y);
                }
                else
                {
                    return __ldg(reinterpret_cast<const float4 *>(static_cast<const float *>(w_ptr) + w_off) + kv);
                }
            };
#pragma unroll 1
            for (int c0 = cta_id * 2; c0 < N; c0 += num_ctas * 2)
            {
                const std::size_t wo0 = static_cast<std::size_t>(c0) * K;
                const std::size_t wo1 = static_cast<std::size_t>(c0 + 1) * K;
                float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                int kv = static_cast<int>(lane);
#pragma unroll 1
                for (; kv + 32 < k_vec4; kv += 64)
                {
                    const float4 x0a = __ldg(xp0 + kv), x0b = __ldg(xp0 + kv + 32);
                    const float4 w0a = load_wf(wo0, kv), w1a = load_wf(wo1, kv);
                    const float4 w0b = load_wf(wo0, kv + 32), w1b = load_wf(wo1, kv + 32);
                    a00 = fma4(a00, x0a, w0a); a01 = fma4(a01, x0a, w1a);
                    a00 = fma4(a00, x0b, w0b); a01 = fma4(a01, x0b, w1b);
                    if (has_r1)
                    {
                        const float4 x1a = __ldg(xp1 + kv), x1b = __ldg(xp1 + kv + 32);
                        a10 = fma4(a10, x1a, w0a); a11 = fma4(a11, x1a, w1a);
                        a10 = fma4(a10, x1b, w0b); a11 = fma4(a11, x1b, w1b);
                    }
                }
                for (; kv < k_vec4; kv += 32)
                {
                    const float4 x0 = __ldg(xp0 + kv);
                    const float4 w0 = load_wf(wo0, kv), w1 = load_wf(wo1, kv);
                    a00 = fma4(a00, x0, w0); a01 = fma4(a01, x0, w1);
                    if (has_r1)
                    {
                        const float4 x1 = __ldg(xp1 + kv);
                        a10 = fma4(a10, x1, w0); a11 = fma4(a11, x1, w1);
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    a00 += __shfl_xor_sync(0xffffffffu, a00, off);
                    a01 += __shfl_xor_sync(0xffffffffu, a01, off);
                    if (has_r1)
                    {
                        a10 += __shfl_xor_sync(0xffffffffu, a10, off);
                        a11 += __shfl_xor_sync(0xffffffffu, a11, off);
                    }
                }
                if (lane == 0u)
                {
                    out[static_cast<std::size_t>(r0) * N + c0] = a00;
                    out[static_cast<std::size_t>(r0) * N + c0 + 1] = a01;
                    if (has_r1)
                    {
                        out[static_cast<std::size_t>(r1) * N + c0] = a10;
                        out[static_cast<std::size_t>(r1) * N + c0 + 1] = a11;
                    }
                }
            }
        }

        /** @brief Fast-path eligibility for block-major 1-ahead coalesced uint4 Q8_0 (19u) 32-col tiles. */
        __device__ __forceinline__ bool q8FastEligible32(const DeviceNativeQuantisedMatrixDesc &w)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            return ((static_cast<unsigned>(w.n) & 31u) == 0u) &&
                   ((reinterpret_cast<std::uintptr_t>(w.payload) & 15u) == 0u);
#else
            (void)w;
            return false;
#endif
        }

        /** @brief Fast-path eligibility for block-major 1-ahead coalesced uint4 Q8_0 (19u) 16-col tiles. */
        __device__ __forceinline__ bool q8FastEligible16(const DeviceNativeQuantisedMatrixDesc &w)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            return ((static_cast<unsigned>(w.n) & 15u) == 0u) &&
                   ((reinterpret_cast<std::uintptr_t>(w.payload) & 15u) == 0u);
#else
            (void)w;
            return false;
#endif
        }

        /** @brief Fast-path eligibility for coalesced uint4 superblock-coded Q5_K (7u) / Q6_K (8u) tiles. */
        template <std::uint8_t CB, unsigned CPT>
        __device__ __forceinline__ bool q56FastEligible(const DeviceNativeQuantisedMatrixDesc &w)
        {
            static_assert(CB == 7u || CB == 8u);
            static_assert(CPT == 16u || CPT == 32u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (w.codebook_id != CB)
                return false;
            if ((reinterpret_cast<std::uintptr_t>(w.payload) & 15u) != 0u)
                return false;
            if ((static_cast<unsigned>(w.n) & (CPT - 1u)) != 0u)
                return false;
            const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(w);
            if (!mp.coded() || mp.code_bit_shift != 0u)
                return false;
            if constexpr (CB == 7u)
            {
                return ((reinterpret_cast<std::uintptr_t>(mp.primary) & 3u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(mp.secondary) & 3u) == 0u);
            }
            return true;
#else
            (void)w;
            return false;
#endif
        }

        /** @brief Phase-overlaid shared memory for QSA Pre & Post (<= 23,552 B -> 2 CTAs/SM in 48 KB / 3 in 100 KB). */
        union VerifierQSAShared
        {
            float norm_256[256];
            grouped_verifier::VerifierProjectShared proj; // <= 23,552 B
            /** @brief Non-overlaid 16-col Q8_0 workspace for P1b HCDown, Wq-tail/Wk/Wv, and Post Wo (18,176 B). */
            struct
            {
                alignas(16) uint4 w_u4[8][16][2];   // 4,096 B
                alignas(16) uint4 a_u4[8][16][2];   // 4,096 B
                alignas(16) float w_slo[8][16];     //   512 B
                alignas(16) float w_shi[8][16];     //   512 B
                alignas(16) float a_sc[8][16];      //   512 B
                alignas(16) int16_t a_sm[8][16];    //   256 B
                alignas(16) float part[8][16][16];  // 8,192 B (non-overlaid -> skips overlay sync!)
            } s16;
            /** @brief Compact 32-col ldm/direct-raw workspace for Wq full waves (16,384 B). */
            union
            {
                struct
                {
                    alignas(16) uint4 w_u4[8][32][2];   // 8,192 B (overlays raw[8][64] = 8,192 B)
                    alignas(16) uint4 a_u4[8][16][2];   // 4,096 B
                    alignas(16) float w_slo[8][32];     // 1,024 B
                    alignas(16) float w_shi[8][32];     // 1,024 B
                    alignas(16) float a_sc[8][16];      //   512 B
                    alignas(16) float a_smf[8][16];     //   512 B
                } s;                                    // 15,360 B <= 16,384 B
                alignas(16) float part[8][16][32];      // 16,384 B
            } s32;
            /** @brief Parallel 2-partition/warp 16-col Kb16 Q5_K/Q6_K workspace (20,992 B <= 23,552 B). */
            union
            {
                struct
                {
                    alignas(16) uint4 w_u4[8][32][2];   // 8,192 B
                    alignas(16) uint4 a_u4[16][16][2];  // 8,192 B
                    alignas(16) float w_slo[8][32];     // 1,024 B
                    alignas(16) float w_shi[8][32];     // 1,024 B (overlays uint32_t sec[8][32] for Q5_K)
                    alignas(16) float a_sc[16][16];     // 1,024 B
                    alignas(16) float a_smf[16][16];    // 1,024 B
                    alignas(16) uint32_t pri[8][16];    //   512 B
                } s;                                    // 20,992 B <= 23,552 B
                alignas(16) float part[16][16][16];     // 16,384 B
            } s16k;
            /** @brief 8-warp parallel HCDown partial staging for exact ascending warp-0 fold (8,192 B). */
            struct
            {
                alignas(16) float vals[64][32];         // 8,192 B
            } hd_red;
            /** @brief 80-CTA fused HCUp + ResidualRead + Q8 workspace (15,616 B). */
            union
            {
                struct
                {
                    alignas(16) uint4 ap[10][16][2];    // 5,120 B
                    alignas(16) uint4 ar[10][16][2];    // 5,120 B
                    alignas(16) uint4 wu[8][16][2];     // 4,096 B
                    alignas(16) float sp[10][16];       //   640 B
                    alignas(16) float sr[10][16];       //   640 B
                } u;
                alignas(16) float rl[4][16][32];        // 8,192 B
            } hcup;
            struct
            {
                float vals[256];
                float warp_sums[8];
                float s_sin[128];
                float s_cos[128];
            } post;
        };
        static_assert(sizeof(VerifierQSAShared) <= 23552u,
            "VerifierQSAShared must stay <= 23552B for 2 CTAs/SM in 48 KB SMEM / 3 in 100 KB MaxShared on sm_86");

        __device__ __forceinline__ float verifierHeadRMSNorm256(
            float val, const float *__restrict__ gamma, float eps, float *warp_sums)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            float sq = val * val;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1)
                sq += __shfl_xor_sync(0xffffffffu, sq, m);
            if (lane == 0u) warp_sums[warp] = sq;
            __syncthreads();
            const float total =
                ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])) +
                ((warp_sums[4] + warp_sums[5]) + (warp_sums[6] + warp_sums[7]));
            const float inv_rms = rsqrtf(total / 256.0f + eps);
            return val * inv_rms * gamma[tid];
        }

        // ---------------------------------------------------------------------
        // Phase 1a: Concurrent float4 HC Write + BranchRMSNorm + Block-Major SingleQ8 (0-ULP!)
        // ---------------------------------------------------------------------
        __device__ __forceinline__ void fastHCWriteNormQ8(
            VerifierQSAShared &sh,
            int live_rows,
            int row_capacity,
            bool block_major,
            int hidden,
            float hc_eps,
            bool has_previous_write,
            const float *__restrict__ prev_residual,
            const float *__restrict__ prev_block,
            const float *__restrict__ prev_gates,
            float *__restrict__ trunk_out,
            const float *__restrict__ norm_gain,
            float *__restrict__ normalized_out,
            int8_t *__restrict__ norm_q8_codes,
            float *__restrict__ norm_q8_scales,
            const DeviceNativeQuantisedMatrixDesc *__restrict__ prefetch_down,
            int cta_id,
            int num_ctas)
        {
            const bool aligned16 =
                ((reinterpret_cast<std::uintptr_t>(trunk_out) & 15u) == 0u) &&
                (!has_previous_write ||
                 (((reinterpret_cast<std::uintptr_t>(prev_residual) & 15u) == 0u) &&
                  ((reinterpret_cast<std::uintptr_t>(prev_block) & 15u) == 0u)));
            if ((hidden != 2048 && hidden != 2560) || !aligned16)
            {
                grouped_verifier::verifierHCWriteNormQ8(
                    sh.proj, live_rows, hidden, hc_eps,
                    has_previous_write, prev_residual, prev_block, prev_gates,
                    trunk_out, norm_gain, normalized_out,
                    norm_q8_codes, norm_q8_scales, prefetch_down, cta_id, num_ctas);
                return;
            }
            const unsigned tid = threadIdx.x;
            const int total_tasks = live_rows * 4;
            const int kHidden = hidden;
            const int kWidth = kHidden * 4;
            const int kBlocksPerBranch = kHidden >> 5;
            const int kQuads = kHidden >> 2;
            const int kStrides = kHidden >> 8;
            const bool has_r2 = (kHidden == 2560);

            for (int task = cta_id; task < total_tasks; task += num_ctas)
            {
                const int row = task >> 2;
                const int br = task & 3;
                const std::size_t r1 = static_cast<std::size_t>(row) * kHidden;
                const std::size_t br_off = static_cast<std::size_t>(br) * kHidden;
                const std::size_t br_base = static_cast<std::size_t>(row) * kWidth + br_off;
                const float gb = has_previous_write
                    ? qwen4exp::branch_norm_native::residualGate(__ldg(prev_gates + static_cast<std::size_t>(row) * 4u + br))
                    : 0.0f;

                float sq_sum = 0.0f;
                auto *post4_w = reinterpret_cast<float4 *>(sh.proj.hc_norm.post);
                auto *tr4 = reinterpret_cast<float4 *>(trunk_out + br_base);
                if (has_previous_write)
                {
                    const auto *pr4 = reinterpret_cast<const float4 *>(prev_residual + br_base);
                    const auto *pb4 = reinterpret_cast<const float4 *>(prev_block + r1);
                    const float4 r0 = __ldg(pr4 + tid);
                    const float4 b0 = __ldg(pb4 + tid);
                    const float4 r1v = __ldg(pr4 + tid + 256u);
                    const float4 b1v = __ldg(pb4 + tid + 256u);
                    float4 r2{}, b2{};
                    if (has_r2 && tid < 128u)
                    {
                        r2 = __ldg(pr4 + tid + 512u);
                        b2 = __ldg(pb4 + tid + 512u);
                    }
                    auto mk = [&](float4 rv, float4 bv) __attribute__((always_inline)) {
                        return make_float4(
                            qwen4exp::branch_norm_native::residualValue(rv.x, gb, bv.x),
                            qwen4exp::branch_norm_native::residualValue(rv.y, gb, bv.y),
                            qwen4exp::branch_norm_native::residualValue(rv.z, gb, bv.z),
                            qwen4exp::branch_norm_native::residualValue(rv.w, gb, bv.w));
                    };
                    const float4 v0 = mk(r0, b0);
                    stGlobalCsF4(tr4 + tid, v0);
                    post4_w[tid] = v0;
                    const float4 v1 = mk(r1v, b1v);
                    stGlobalCsF4(tr4 + tid + 256u, v1);
                    post4_w[tid + 256u] = v1;
                    if (has_r2 && tid < 128u)
                    {
                        const float4 v2 = mk(r2, b2);
                        stGlobalCsF4(tr4 + tid + 512u, v2);
                        post4_w[tid + 512u] = v2;
                    }
                }
                else
                {
                    const float4 r0 = __ldg(tr4 + tid);
                    const float4 r1v = __ldg(tr4 + tid + 256u);
                    float4 r2{};
                    if (has_r2 && tid < 128u)
                        r2 = __ldg(tr4 + tid + 512u);
                    post4_w[tid] = r0;
                    post4_w[tid + 256u] = r1v;
                    if (has_r2 && tid < 128u)
                        post4_w[tid + 512u] = r2;
                }
                __syncthreads();
                // Exact ascending stride-256 fmaf order from conflict-free SMEM post[].
#pragma unroll 1
                for (int k = 0; k < kStrides; ++k)
                {
                    const float v = sh.proj.hc_norm.post[static_cast<int>(tid) + k * 256];
                    sq_sum = fmaf(v, v, sq_sum);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, sh.proj.hc_norm.norm256);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, kHidden, hc_eps);

                const auto *post4 = reinterpret_cast<const float4 *>(sh.proj.hc_norm.post);
                const auto *gain4 = reinterpret_cast<const float4 *>(norm_gain + br_off);
                auto *out4 = normalized_out ? reinterpret_cast<float4 *>(normalized_out + br_base) : nullptr;
                const std::size_t q_blk_base = (static_cast<std::size_t>(row) * 4u + br) * kBlocksPerBranch;
                const std::size_t br_blk_base = static_cast<std::size_t>(br) * kBlocksPerBranch;
                const std::size_t rc_s = static_cast<std::size_t>(row_capacity);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int q = static_cast<int>(tid); q < kQuads; q += 256)
                {
                    const float4 pv = post4[q];
                    const float4 gv = __ldg(gain4 + q);
                    const float4 nv = make_float4(
                        qwen4exp::branch_norm_native::normalizedElement(pv.x, inv_rms, gv.x),
                        qwen4exp::branch_norm_native::normalizedElement(pv.y, inv_rms, gv.y),
                        qwen4exp::branch_norm_native::normalizedElement(pv.z, inv_rms, gv.z),
                        qwen4exp::branch_norm_native::normalizedElement(pv.w, inv_rms, gv.w));
                    if (out4 != nullptr)
                        out4[q] = nv;
                    const unsigned lb = static_cast<unsigned>(q >> 3);
                    const std::size_t q_blk = block_major
                        ? ((br_blk_base + lb) * rc_s + static_cast<unsigned>(row))
                        : (q_blk_base + lb);
                    grouped_verifier::verifierQuantizeQuad32(
                        nv, norm_q8_codes + q_blk * 32u + (static_cast<unsigned>(q) & 7u) * 4u,
                        norm_q8_scales + q_blk, tid & 7u);
                }
                if (task + num_ctas < total_tasks)
                    __syncthreads();
            }
        }

        // ---------------------------------------------------------------------
        // Phase 1b: Single-Wave 16-Col/Warp uint4 + XOR-Swizzled ldmatrix.x4 HC Down || Concurrent HC Inj
        // ---------------------------------------------------------------------
        __device__ __forceinline__ void fastPhaseHCDown16ColLdm(
            const VerifierProjection &hc_down,
            int live_rows,
            int row_capacity,
            bool block_major,
            int hidden,
            int low_rank,
            unsigned hd_slots0,
            float *__restrict__ tmp0,
            float *__restrict__ tmp1,
            unsigned hd_slots1,
            float *__restrict__ tmp2,
            unsigned hd_slots2,
            float *__restrict__ tmp3,
            unsigned hd_slots3,
            bool has_float_inj,
            bool has_quant_inj,
            const float *__restrict__ normalized_out,
            const void *__restrict__ hc_injection_weights,
            std::uint8_t hc_injection_encoding,
            float *__restrict__ injection_out,
            const VerifierProjection &hc_injection_quant,
            const int8_t *__restrict__ norm_codes,
            const float *__restrict__ norm_scales,
            VerifierQSAShared &sh,
            int cta_id,
            int num_ctas)
        {
            const bool use_fast_ldm16 =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                block_major && (live_rows >= 2) &&
                ((reinterpret_cast<std::uintptr_t>(hc_down.weights.payload) & 15u) == 0u) &&
                ((static_cast<unsigned>(low_rank) & 15u) == 0u);
#else
                false;
#endif
            const unsigned hd_kb = static_cast<unsigned>(hc_down.k_partitions);
            const unsigned hd_tiles = (use_fast_ldm16 || live_rows == 1)
                ? (static_cast<unsigned>(low_rank) >> 4)
                : (static_cast<unsigned>(low_rank) >> 3);
            const unsigned hd_tasks = hd_tiles * hd_kb;
            const unsigned full_warps = static_cast<unsigned>(num_ctas) * 8u;
            const unsigned hd_waves = max(1u, (hd_tasks + full_warps - 1u) / full_warps);
            const unsigned per_wave_warps = (hd_tasks + hd_waves - 1u) / hd_waves;
            const unsigned hd_min_ctas = max(1u, (per_wave_warps + 7u) >> 3);
            const unsigned avail_inj = (static_cast<unsigned>(num_ctas) > hd_min_ctas)
                ? (static_cast<unsigned>(num_ctas) - hd_min_ctas) : 0u;
            const unsigned min_inj = has_float_inj ? 4u : (has_quant_inj ? 1u : 0u);
            const bool overlap_inj = (min_inj > 0u) && (avail_inj >= min_inj);
            const unsigned inj_groups = (overlap_inj && has_float_inj)
                ? min(static_cast<unsigned>(live_rows), min(11u, max(1u, avail_inj >> 2)))
                : 1u;
            const int hd_ctas = overlap_inj
                ? (num_ctas - static_cast<int>(has_float_inj ? (4u * inj_groups) : 1u))
                : num_ctas;

            if (cta_id < hd_ctas)
            {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if (use_fast_ldm16)
                {
                    const unsigned tiles16 = hd_tiles;
                    const unsigned tid_hd = readTidFresh();
                    const unsigned warp = tid_hd >> 5;
                    const unsigned lane = tid_hd & 31u;
                    const unsigned wc = lane >> 1;
                    const unsigned wh = lane & 1u;
                    const unsigned lr = lane >> 2;
                    const unsigned kw = lane & 3u;
                    const unsigned rc0 = kw * 2u;
                    const unsigned rc1 = rc0 + 1u;
                    const bool has_hi = (live_rows > 8);
                    const auto &w = hc_down.weights;
                    const unsigned n = static_cast<unsigned>(w.n);
                    const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
                    const std::size_t rc_s = static_cast<std::size_t>(row_capacity);
                    const unsigned bps = static_cast<unsigned>(hc_down.blocks_per_partition);
                    const auto *wsp = static_cast<const uint16_t *>(w.scales);
                    const unsigned total_warps = static_cast<unsigned>(hd_ctas) * 8u;
                    const unsigned g_warp = warp * static_cast<unsigned>(hd_ctas) + static_cast<unsigned>(cta_id);
                    const uint32_t wA = __cvta_generic_to_shared(
                        &sh.s16.w_u4[warp][lane & 15u][(lane >> 4) ^ (lane & 1u)]);
                    const uint32_t aL = __cvta_generic_to_shared(
                        &sh.s16.a_u4[warp][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]);

                    for (unsigned task = g_warp; task < hd_tasks; task += total_warps)
                    {
                        const unsigned p = task / tiles16;
                        const unsigned col0 = (task - p * tiles16) * 16u;
                        const unsigned b_begin = p * bps;
                        const unsigned b_end = min(blocks, b_begin + bps);
                        float al[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float ah[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                        if (b_begin < b_end)
                        {
                            auto ldw = [&](unsigned b, uint4 &pw, uint16_t &sc) __attribute__((always_inline)) {
                                const std::size_t lin = static_cast<std::size_t>(b) * n + col0;
                                pw = grouped_verifier::ldGlobalCsU4(
                                    reinterpret_cast<const uint4 *>(w.payload + lin * 32u) + lane);
                                if (lane < 16u)
                                    sc = grouped_verifier::ldGlobalCsU16(wsp + lin + lane);
                            };
                            uint4 pwc{}, pwn{};
                            uint16_t scc = 0u, scn = 0u;
                            ldw(b_begin, pwc, scc);
#pragma unroll 1
                            for (unsigned b = b_begin; b < b_end; ++b)
                            {
                                if (b + 1u < b_end)
                                    ldw(b + 1u, pwn, scn);
                                if (static_cast<int>(wc) < live_rows)
                                    sh.s16.a_u4[warp][wc][wh ^ (wc & 1u)] = __ldg(
                                        reinterpret_cast<const uint4 *>(norm_codes + static_cast<std::size_t>(b) * rc_s * 32u) + lane);
                                if (static_cast<int>(lane) < live_rows)
                                    sh.s16.a_sc[warp][lane] = __ldg(
                                        norm_scales + static_cast<std::size_t>(b) * rc_s + lane);
                                sh.s16.w_u4[warp][wc][wh ^ (wc & 1u)] = pwc;
                                if (lane < 16u)
                                    sh.s16.w_slo[warp][lane] = __half2float(__ushort_as_half(scc));
                                __syncwarp(0xffffffffu);
                                const float w0 = sh.s16.w_slo[warp][lr];
                                const float w1 = sh.s16.w_slo[warp][lr + 8u];

                                uint32_t wa[4], xb[2];
                                grouped_verifier::verifierLdmatrixX4(wa, wA);
                                grouped_verifier::verifierLdmatrixX2(xb, aL);
                                int32_t dl[4] = {0, 0, 0, 0};
                                grouped_verifier::mmaM16N8K32(dl, wa, xb);
                                float s0 = sh.s16.a_sc[warp][rc0];
                                float s1 = sh.s16.a_sc[warp][rc1];
                                al[0] = __fadd_rn(al[0], device_native_quantised_contract::singleScaleBlock(dl[0], w0, s0));
                                al[1] = __fadd_rn(al[1], device_native_quantised_contract::singleScaleBlock(dl[1], w0, s1));
                                al[2] = __fadd_rn(al[2], device_native_quantised_contract::singleScaleBlock(dl[2], w1, s0));
                                al[3] = __fadd_rn(al[3], device_native_quantised_contract::singleScaleBlock(dl[3], w1, s1));
                                if (has_hi)
                                {
                                    grouped_verifier::verifierLdmatrixX2(xb, aL + 256u);
                                    int32_t dh[4] = {0, 0, 0, 0};
                                    grouped_verifier::mmaM16N8K32(dh, wa, xb);
                                    s0 = sh.s16.a_sc[warp][8u + rc0];
                                    s1 = sh.s16.a_sc[warp][8u + rc1];
                                    ah[0] = __fadd_rn(ah[0], device_native_quantised_contract::singleScaleBlock(dh[0], w0, s0));
                                    ah[1] = __fadd_rn(ah[1], device_native_quantised_contract::singleScaleBlock(dh[1], w0, s1));
                                    ah[2] = __fadd_rn(ah[2], device_native_quantised_contract::singleScaleBlock(dh[2], w1, s0));
                                    ah[3] = __fadd_rn(ah[3], device_native_quantised_contract::singleScaleBlock(dh[3], w1, s1));
                                }
                                __syncwarp(0xffffffffu);
                                pwc = pwn;
                                scc = scn;
                            }
                        }

                        float *dst_buf = tmp0;
                        unsigned dst_slots = hd_slots0;
                        unsigned dst_slot = p;
                        if (p >= hd_slots0 + hd_slots1 + hd_slots2 && tmp3 != nullptr)
                        {
                            dst_buf = tmp3; dst_slots = hd_slots3; dst_slot = p - (hd_slots0 + hd_slots1 + hd_slots2);
                        }
                        else if (p >= hd_slots0 + hd_slots1 && tmp2 != nullptr)
                        {
                            dst_buf = tmp2; dst_slots = hd_slots2; dst_slot = p - (hd_slots0 + hd_slots1);
                        }
                        else if (p >= hd_slots0)
                        {
                            dst_buf = tmp1; dst_slots = hd_slots1; dst_slot = p - hd_slots0;
                        }
                        if (dst_slot >= dst_slots)
                            __trap();
                        auto st_row = [&](unsigned r, float v0, float v1) __attribute__((always_inline)) {
                            if (static_cast<int>(r) < live_rows)
                            {
                                const std::size_t o =
                                    (static_cast<std::size_t>(r) * dst_slots + dst_slot) * n + col0 + lr;
                                dst_buf[o] = v0;
                                dst_buf[o + 8u] = v1;
                            }
                        };
                        st_row(rc0, al[0], al[2]);
                        st_row(rc1, al[1], al[3]);
                        if (has_hi)
                        {
                            st_row(8u + rc0, ah[0], ah[2]);
                            st_row(8u + rc1, ah[1], ah[3]);
                        }
                    }
                }
                else
#endif
                {
                    grouped_verifier::verifierHCDownQ8AllWarps(
                        hc_down, live_rows, norm_codes, norm_scales,
                        hd_slots0, tmp0, tmp1, hd_slots1,
                        cta_id, hd_ctas, tmp2, hd_slots2, nullptr, tmp3, hd_slots3);
                }
            }

            const bool run_inj = overlap_inj
                ? (cta_id >= hd_ctas)
                : (has_float_inj ? (cta_id < 4) : (has_quant_inj && cta_id == 0));
            if (run_inj)
            {
                if (!overlap_inj)
                    __syncthreads();
                if (has_float_inj)
                {
                    const unsigned task = overlap_inj ? static_cast<unsigned>(cta_id - hd_ctas) : static_cast<unsigned>(cta_id);
                    const unsigned col_start = overlap_inj ? (task & 3u) : task;
                    const unsigned col_step  = overlap_inj ? 4u : static_cast<unsigned>(num_ctas);
                    const unsigned grp = overlap_inj ? (task >> 2) : 0u;
                    const int r_begin = static_cast<int>((grp * static_cast<unsigned>(live_rows)) / inj_groups);
                    const int r_end   = static_cast<int>(((grp + 1u) * static_cast<unsigned>(live_rows)) / inj_groups);
#pragma unroll 1
                    for (unsigned col = col_start; col < 4u; col += col_step)
                    {
                        grouped_verifier::verifierFloatingRowProjectionSlice(
                            normalized_out, hc_injection_weights, hc_injection_encoding,
                            injection_out, r_begin, r_end, 4, hidden * 4, sh.proj,
                            static_cast<int>(col));
                    }
                }
                else if (has_quant_inj)
                {
                    grouped_verifier::verifierHCQuantInjQ8Fast(
                        hc_injection_quant, live_rows, norm_codes, norm_scales, sh.proj);
                }
            }
        }

        // ---------------------------------------------------------------------
        // Phase 1b_Red: 8-Warp Parallel Concurrent Register Loads -> Warp-0 Exact Ascending Fold
        // ---------------------------------------------------------------------
        __device__ __forceinline__ void fastHCDownReduce2BufSiluTwoTerm(
            VerifierQSAShared &sh,
            int live_rows,
            int low_rank,
            unsigned kb,
            unsigned slots0,
            const float *__restrict__ tmp0,
            unsigned slots1,
            const float *__restrict__ tmp1,
            unsigned slots2,
            const float *__restrict__ tmp2,
            unsigned slots3,
            const float *__restrict__ tmp3,
            float *__restrict__ raw_down,
            float *__restrict__ activated_down,
            int8_t *__restrict__ prim_codes,
            float *__restrict__ prim_scales,
            int8_t *__restrict__ res_codes,
            float *__restrict__ res_scales,
            int cta_id,
            int num_ctas)
        {
            if (kb == 0u)
                return;
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const int blocks_per_row = low_rank / 32;
            const int total_blocks = live_rows * blocks_per_row;
            const std::size_t lr = static_cast<std::size_t>(low_rank);
            const unsigned s01 = slots0 + slots1;
            const unsigned s012 = s01 + slots2;
            const unsigned s0123 = s012 + slots3;
            if (kb > s0123)
                __trap();

            struct TwoTermOut
            {
                float *activated;
                signed char *primary;
                float *primaryScales;
                signed char *residual;
                float *residualScales;
            } out_view{
                activated_down,
                reinterpret_cast<signed char *>(prim_codes),
                prim_scales,
                reinterpret_cast<signed char *>(res_codes),
                res_scales
            };

            for (int blk = cta_id; blk < total_blocks; blk += num_ctas)
            {
                const int row = blk / blocks_per_row;
                const int col = (blk - row * blocks_per_row) * 32 + static_cast<int>(lane);
                float raw = 0.0f;
#pragma unroll 1
                for (unsigned kb_base = 0u; kb_base < kb; kb_base += 64u)
                {
                    const unsigned chunk = min(64u, kb - kb_base);
#pragma unroll 1
                    for (unsigned i = 0u; i < 8u; ++i)
                    {
                        const unsigned ls = warp + i * 8u;
                        if (ls < chunk)
                        {
                            const unsigned s = kb_base + ls;
                            float v = 0.0f;
                            if (s < slots0)
                                v = __ldg(tmp0 + (static_cast<std::size_t>(row) * slots0 + s) * lr + col);
                            else if (s < s01)
                                v = __ldg(tmp1 + (static_cast<std::size_t>(row) * slots1 + (s - slots0)) * lr + col);
                            else if (s < s012 && tmp2 != nullptr)
                                v = __ldg(tmp2 + (static_cast<std::size_t>(row) * slots2 + (s - s01)) * lr + col);
                            else if (tmp3 != nullptr)
                                v = __ldg(tmp3 + (static_cast<std::size_t>(row) * slots3 + (s - s012)) * lr + col);
                            sh.hd_red.vals[ls][lane] = v;
                        }
                    }
                    __syncthreads();
                    if (warp == 0u)
                    {
                        unsigned s = 0u;
                        if (kb_base == 0u)
                        {
                            raw = sh.hd_red.vals[0][lane];
                            s = 1u;
                        }
#pragma unroll 1
                        for (; s + 3u < chunk; s += 4u)
                        {
                            const float v0 = sh.hd_red.vals[s + 0u][lane];
                            const float v1 = sh.hd_red.vals[s + 1u][lane];
                            const float v2 = sh.hd_red.vals[s + 2u][lane];
                            const float v3 = sh.hd_red.vals[s + 3u][lane];
                            raw = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(raw, v0), v1), v2), v3);
                        }
                        for (; s < chunk; ++s)
                            raw = __fadd_rn(raw, sh.hd_red.vals[s][lane]);
                    }
                    if (kb_base + 64u < kb)
                        __syncthreads();
                }
                if (warp == 0u)
                {
                    const std::size_t off = static_cast<std::size_t>(row) * lr + col;
                    if (activated_down != raw_down)
                        stGlobalCsF32(raw_down + off, raw);
                    if (activated_down != nullptr)
                        hc_down_publication::publish<hc_down_publication::OriginalScalePublication, true>(raw, out_view, off);
                    else
                        hc_down_publication::publish<hc_down_publication::OriginalScalePublication, false>(raw, out_view, off);
                }
                if (blk + num_ctas < total_blocks)
                    __syncthreads();
            }
        }

        // ---------------------------------------------------------------------
        // Phase 1c+1d: 80-CTA 100%-Fused HCUp + ResidualRead + Block-Major SingleQ8
        //              Eliminates P1d phase, 1 grid.sync(), and read_logits global re-read!
        // ---------------------------------------------------------------------
        __device__ __forceinline__ void fastHCUpReadQ8Fused80(
            VerifierQSAShared &sh,
            const DeviceNativeQuantisedMatrixDesc &w,
            int live_rows,
            int row_capacity,
            bool block_major,
            const int8_t *__restrict__ prim_codes,
            const float *__restrict__ prim_scales,
            const int8_t *__restrict__ res_codes,
            const float *__restrict__ res_scales,
            const float *__restrict__ normalized_branches,
            float *__restrict__ read_logits_out,
            float *__restrict__ mixed_out,
            int8_t *__restrict__ q8_codes_out,
            float *__restrict__ q8_scales_out,
            unsigned cta_id)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const unsigned n_up = static_cast<unsigned>(w.n);
            const unsigned H = n_up >> 2;
            const unsigned h_blks = H >> 5;
            const unsigned r_blks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned r_dim = r_blks << 5;
            if (cta_id >= h_blks)
                return;
            const unsigned blk = cta_id;
            const unsigned ch0 = blk * 32u;
            const unsigned tid = detail::readTidFresh();
            unsigned warp;
            asm volatile("shr.u32 %0, %1, 5;" : "=r"(warp) : "r"(tid));
            const unsigned lane = tid & 31u;
            const unsigned br = warp & 3u;
            const unsigned hi16 = warp >> 2;
            const unsigned col0 = br * H + ch0 + hi16 * 16u;
            const unsigned wc = lane >> 1;
            const unsigned wh = lane & 1u;
            const unsigned lr = lane >> 2;
            const unsigned kw = lane & 3u;
            const unsigned rc0 = kw * 2u;
            const unsigned rc1 = rc0 + 1u;
            const bool has_hi = (live_rows > 8);

            // Stage all r_blks (8 or 10) blocks of prim & res activations once across 256 threads.
            const unsigned total_act_u4 = static_cast<unsigned>(live_rows) * (r_blks << 1);
            for (unsigned idx = tid; idx < total_act_u4; idx += 256u)
            {
                const unsigned rb = idx >> 1;
                const unsigned hh = idx & 1u;
                const unsigned rr = (r_blks == 8u) ? (rb >> 3) : ((rb * 52429u) >> 19);
                const unsigned bb = rb - rr * r_blks;
                sh.hcup.u.ap[bb][rr][hh ^ (rr & 1u)] = __ldg(
                    reinterpret_cast<const uint4 *>(prim_codes + static_cast<std::size_t>(rr) * r_dim + bb * 32u) + hh);
                sh.hcup.u.ar[bb][rr][hh ^ (rr & 1u)] = __ldg(
                    reinterpret_cast<const uint4 *>(res_codes + static_cast<std::size_t>(rr) * r_dim + bb * 32u) + hh);
                if (hh == 0u)
                {
                    sh.hcup.u.sp[bb][rr] = __ldg(prim_scales + static_cast<std::size_t>(rr) * r_blks + bb);
                    sh.hcup.u.sr[bb][rr] = __ldg(res_scales + static_cast<std::size_t>(rr) * r_blks + bb);
                }
            }

            const uint4 *pw_p = reinterpret_cast<const uint4 *>(w.payload + static_cast<std::size_t>(col0) * 32u) + lane;
            const uint16_t *ws_p = static_cast<const uint16_t *>(w.scales) + col0 + lane;
            const unsigned pw_step = n_up << 1;
            uint4 w0{}, w1{};
            uint16_t s0 = 0u, s1 = 0u;
            w0 = grouped_verifier::ldGlobalCsU4(pw_p);
            if (lane < 16u) s0 = grouped_verifier::ldGlobalCsU16(ws_p);
            pw_p += pw_step; ws_p += n_up;
            w1 = grouped_verifier::ldGlobalCsU4(pw_p);
            if (lane < 16u) s1 = grouped_verifier::ldGlobalCsU16(ws_p);
            pw_p += pw_step; ws_p += n_up;
            __syncthreads();

            const uint32_t wA = __cvta_generic_to_shared(
                &sh.hcup.u.wu[warp][lane & 15u][(lane >> 4) ^ (lane & 1u)]);
            const uint32_t apBase = __cvta_generic_to_shared(
                &sh.hcup.u.ap[0][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]);
            const uint32_t arBase = __cvta_generic_to_shared(
                &sh.hcup.u.ar[0][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]);

            float pl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float ph[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float rlA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float rhA[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
            for (unsigned b = 0u; b < r_blks; ++b)
            {
                uint4 w2{};
                uint16_t s2 = 0u;
                if (b + 2u < r_blks)
                {
                    w2 = grouped_verifier::ldGlobalCsU4(pw_p);
                    if (lane < 16u) s2 = grouped_verifier::ldGlobalCsU16(ws_p);
                    pw_p += pw_step; ws_p += n_up;
                }
                sh.hcup.u.wu[warp][wc][wh ^ (wc & 1u)] = w0;
                const float mw = (lane < 16u) ? __half2float(__ushort_as_half(s0)) : 0.0f;
                const float ws0 = __shfl_sync(0xffffffffu, mw, lr);
                const float ws1 = __shfl_sync(0xffffffffu, mw, lr + 8u);
                __syncwarp(0xffffffffu);

                uint32_t wa[4], xb[2];
                grouped_verifier::verifierLdmatrixX4(wa, wA);
                const uint32_t bo = b * 512u;
                {
                    grouped_verifier::verifierLdmatrixX2(xb, apBase + bo);
                    int32_t d[4] = {0, 0, 0, 0};
                    grouped_verifier::mmaM16N8K32(d, wa, xb);
                    float a0 = sh.hcup.u.sp[b][rc0], a1 = sh.hcup.u.sp[b][rc1];
                    pl[0] = __fadd_rn(pl[0], device_native_quantised_contract::singleScaleBlock(d[0], ws0, a0));
                    pl[1] = __fadd_rn(pl[1], device_native_quantised_contract::singleScaleBlock(d[1], ws0, a1));
                    pl[2] = __fadd_rn(pl[2], device_native_quantised_contract::singleScaleBlock(d[2], ws1, a0));
                    pl[3] = __fadd_rn(pl[3], device_native_quantised_contract::singleScaleBlock(d[3], ws1, a1));
                    if (has_hi)
                    {
                        grouped_verifier::verifierLdmatrixX2(xb, apBase + bo + 256u);
                        int32_t dh[4] = {0, 0, 0, 0};
                        grouped_verifier::mmaM16N8K32(dh, wa, xb);
                        a0 = sh.hcup.u.sp[b][8u + rc0];
                        a1 = sh.hcup.u.sp[b][8u + rc1];
                        ph[0] = __fadd_rn(ph[0], device_native_quantised_contract::singleScaleBlock(dh[0], ws0, a0));
                        ph[1] = __fadd_rn(ph[1], device_native_quantised_contract::singleScaleBlock(dh[1], ws0, a1));
                        ph[2] = __fadd_rn(ph[2], device_native_quantised_contract::singleScaleBlock(dh[2], ws1, a0));
                        ph[3] = __fadd_rn(ph[3], device_native_quantised_contract::singleScaleBlock(dh[3], ws1, a1));
                    }
                }
                {
                    grouped_verifier::verifierLdmatrixX2(xb, arBase + bo);
                    int32_t d[4] = {0, 0, 0, 0};
                    grouped_verifier::mmaM16N8K32(d, wa, xb);
                    float a0 = sh.hcup.u.sr[b][rc0], a1 = sh.hcup.u.sr[b][rc1];
                    rlA[0] = __fadd_rn(rlA[0], device_native_quantised_contract::singleScaleBlock(d[0], ws0, a0));
                    rlA[1] = __fadd_rn(rlA[1], device_native_quantised_contract::singleScaleBlock(d[1], ws0, a1));
                    rlA[2] = __fadd_rn(rlA[2], device_native_quantised_contract::singleScaleBlock(d[2], ws1, a0));
                    rlA[3] = __fadd_rn(rlA[3], device_native_quantised_contract::singleScaleBlock(d[3], ws1, a1));
                    if (has_hi)
                    {
                        grouped_verifier::verifierLdmatrixX2(xb, arBase + bo + 256u);
                        int32_t dh[4] = {0, 0, 0, 0};
                        grouped_verifier::mmaM16N8K32(dh, wa, xb);
                        a0 = sh.hcup.u.sr[b][8u + rc0];
                        a1 = sh.hcup.u.sr[b][8u + rc1];
                        rhA[0] = __fadd_rn(rhA[0], device_native_quantised_contract::singleScaleBlock(dh[0], ws0, a0));
                        rhA[1] = __fadd_rn(rhA[1], device_native_quantised_contract::singleScaleBlock(dh[1], ws0, a1));
                        rhA[2] = __fadd_rn(rhA[2], device_native_quantised_contract::singleScaleBlock(dh[2], ws1, a0));
                        rhA[3] = __fadd_rn(rhA[3], device_native_quantised_contract::singleScaleBlock(dh[3], ws1, a1));
                    }
                }
                __syncwarp(0xffffffffu);
                w0 = w1; s0 = s1; w1 = w2; s1 = s2;
            }
            __syncthreads();

            auto st_r = [&](unsigned r, float v0, float v1) __attribute__((always_inline)) {
                if (static_cast<int>(r) < live_rows)
                {
                    sh.hcup.rl[br][r][hi16 * 16u + lr] = v0;
                    sh.hcup.rl[br][r][hi16 * 16u + lr + 8u] = v1;
                    const std::size_t o = static_cast<std::size_t>(r) * n_up + col0 + lr;
                    stGlobalCsF32(read_logits_out + o, v0);
                    stGlobalCsF32(read_logits_out + o + 8u, v1);
                }
            };
            st_r(rc0, device_fp32_contract::add(pl[0], rlA[0]), device_fp32_contract::add(pl[2], rlA[2]));
            st_r(rc1, device_fp32_contract::add(pl[1], rlA[1]), device_fp32_contract::add(pl[3], rlA[3]));
            if (has_hi)
            {
                st_r(8u + rc0, device_fp32_contract::add(ph[0], rhA[0]), device_fp32_contract::add(ph[2], rhA[2]));
                st_r(8u + rc1, device_fp32_contract::add(ph[1], rhA[1]), device_fp32_contract::add(ph[3], rhA[3]));
            }
            __syncthreads();

            for (int r = static_cast<int>(warp); r < live_rows; r += 8)
            {
                const std::size_t r4 = static_cast<std::size_t>(r) * n_up + ch0 + lane;
                float sum = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int b = 0; b < 4; ++b)
                    sum = qwen4exp::branch_norm_native::appendReadBranch(
                        sum, sh.hcup.rl[b][r][lane], __ldg(normalized_branches + r4 + static_cast<std::size_t>(b) * H));
                sum = __fmul_rn(sum, 0.25f);
                const std::size_t r1 = static_cast<std::size_t>(r) * H + ch0 + lane;
                if (mixed_out != nullptr)
                    mixed_out[r1] = sum;
                const std::size_t qb = block_major
                    ? (static_cast<std::size_t>(blk) * static_cast<unsigned>(row_capacity) + static_cast<unsigned>(r))
                    : (static_cast<std::size_t>(r) * h_blks + blk);
                grouped_verifier::verifierQuantizeBlock32(
                    sum, q8_codes_out + qb * 32u, q8_scales_out + qb, lane);
            }
#else
            (void)sh; (void)w; (void)live_rows; (void)row_capacity; (void)block_major;
            (void)prim_codes; (void)prim_scales; (void)res_codes; (void)res_scales;
            (void)normalized_branches; (void)read_logits_out; (void)mixed_out;
            (void)q8_codes_out; (void)q8_scales_out; (void)cta_id;
#endif
        }

        /** @brief General warp-distributed ResidualRead + SingleQ8 (supports both block-major and row-major). */
        __device__ __forceinline__ void fastHCReadNormQ8Exact(
            int live_rows,
            int row_capacity,
            bool block_major,
            int hidden,
            const float *__restrict__ normalized_branches,
            const float *__restrict__ read_logits,
            float *__restrict__ mixed_out,
            int8_t *__restrict__ q8_codes_out,
            float *__restrict__ q8_scales_out,
            int cta_id,
            int num_ctas)
        {
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const int blocks = hidden / 32;
            const int total_blks = live_rows * blocks;
            const int total_warps = num_ctas * 8;
            const int g_warp = static_cast<int>(warp) * num_ctas + cta_id;
            for (int task = g_warp; task < total_blks; task += total_warps)
            {
                const int row = task / blocks;
                const int blk = task - row * blocks;
                const int ch = blk * 32 + static_cast<int>(lane);
                const std::size_t r4 = static_cast<std::size_t>(row) * (hidden * 4);
                const std::size_t r1 = static_cast<std::size_t>(row) * hidden;
                float sum = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int br = 0; br < 4; ++br)
                {
                    const std::size_t idx = r4 + static_cast<std::size_t>(br) * hidden + ch;
                    sum = qwen4exp::branch_norm_native::appendReadBranch(
                        sum, __ldg(read_logits + idx), __ldg(normalized_branches + idx));
                }
                sum = __fmul_rn(sum, 0.25f);
                if (mixed_out != nullptr)
                    mixed_out[r1 + ch] = sum;
                const std::size_t qb = block_major
                    ? (static_cast<std::size_t>(blk) * static_cast<unsigned>(row_capacity) + static_cast<unsigned>(row))
                    : (static_cast<std::size_t>(row) * blocks + blk);
                grouped_verifier::verifierQuantizeBlock32(
                    sum, q8_codes_out + qb * 32u, q8_scales_out + qb, lane);
            }
        }

        // ---------------------------------------------------------------------
        // Roofline Block-Major 1-Ahead Coalesced uint4 + XOR ldmatrix.x4 Q8_0 32-Col Tile
        // ---------------------------------------------------------------------
        template <bool SplitQGate>
        __device__ __forceinline__ void fastQ8Tile32PrefQSA(
            const GroupedVerifierQSAPreInvocation &inv,
            unsigned col0,
            int live_rows,
            VerifierQSAShared &sh)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const auto &proj = inv.wq;
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned kb = static_cast<unsigned>(proj.k_partitions);
            const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const std::size_t rc_s = static_cast<std::size_t>(inv.row_capacity);
            const unsigned tid = readTidFresh();
            unsigned warp;
            asm volatile("shr.u32 %0, %1, 5;" : "=r"(warp) : "r"(tid));
            const unsigned lane = tid & 31u;
            const unsigned lr = lane >> 2;
            const unsigned kw = lane & 3u;
            const unsigned rc0 = kw * 2u, rc1 = rc0 + 1u;
            const unsigned wc = lane >> 1, wh = lane & 1u;
            const bool has_hi = (live_rows > 8);
            const unsigned oc = tid & 31u;
            const unsigned or0 = tid >> 5;
            const uint32_t wA = __cvta_generic_to_shared(&sh.s32.s.w_u4[warp][lane & 15u][(lane >> 4) ^ (lane & 1u)]);
            const uint32_t aL = __cvta_generic_to_shared(&sh.s32.s.a_u4[warp][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]);
            float o0 = 0.0f, o1 = 0.0f;
            unsigned pb = 0u;
#pragma unroll 1
            while (pb < kb)
            {
                const unsigned rem_p = kb - pb;
                const unsigned p_bb = pb * bps;
                const unsigned p_be = min(blocks, p_bb + bps);
                const unsigned p_cnt = (p_be > p_bb) ? (p_be - p_bb) : 0u;
                const bool bp_one_part = (rem_p <= 4u) && (p_cnt > 1u) && (p_cnt <= 8u);
                const unsigned chunk = bp_one_part ? p_cnt : min(8u, rem_p);
                float alA[4] = {}, ahA[4] = {}, alB[4] = {}, ahB[4] = {};
                if (warp < chunk)
                {
                    const unsigned bb = bp_one_part ? (p_bb + warp) : ((pb + warp) * bps);
                    const unsigned be = bp_one_part ? (bb + 1u) : min(blocks, bb + bps);
                    if (bb < be)
                    {
                        auto ldw = [&](unsigned b, uint4 &p0, uint4 &p1, uint16_t &sc) __attribute__((always_inline)) {
                            const std::size_t lin = static_cast<std::size_t>(b) * n + col0;
                            const uint4 *pb4 = reinterpret_cast<const uint4 *>(w.payload + lin * 32u);
                            p0 = grouped_verifier::ldGlobalCsU4(pb4 + lane);
                            p1 = grouped_verifier::ldGlobalCsU4(pb4 + 32u + lane);
                            sc = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + lin + lane);
                        };
                        uint4 p0c{}, p1c{}, p0n{}, p1n{};
                        uint16_t scc = 0u, scn = 0u;
                        ldw(bb, p0c, p1c, scc);
#pragma unroll 1
                        for (unsigned b = bb; b < be; ++b)
                        {
                            if (b + 1u < be) ldw(b + 1u, p0n, p1n, scn);
                            const auto *ac_base = reinterpret_cast<const int8_t *>(
                                static_cast<const unsigned char *>(inv.scratch) + inv.scratch_off[6]);
                            const auto *as_base = reinterpret_cast<const float *>(
                                static_cast<const unsigned char *>(inv.scratch) + inv.scratch_off[7]);
                            if (static_cast<int>(wc) < live_rows)
                                sh.s32.s.a_u4[warp][wc][wh ^ (wc & 1u)] = __ldg(
                                    reinterpret_cast<const uint4 *>(ac_base + static_cast<std::size_t>(b) * rc_s * 32u) + lane);
                            if (static_cast<int>(lane) < live_rows)
                                sh.s32.s.a_sc[warp][lane] = __ldg(as_base + static_cast<std::size_t>(b) * rc_s + lane);
                            sh.s32.s.w_u4[warp][wc][wh ^ (wc & 1u)] = p0c;
                            sh.s32.s.w_u4[warp][16u + wc][wh ^ (wc & 1u)] = p1c;
                            sh.s32.s.w_slo[warp][lane] = __half2float(__ushort_as_half(scc));
                            __syncwarp(0xffffffffu);
                            uint32_t xbL[2], xbH[2];
                            grouped_verifier::verifierLdmatrixX2(xbL, aL);
                            if (has_hi) grouped_verifier::verifierLdmatrixX2(xbH, aL + 256u);
                            auto rh = [&](uint32_t wa_a, unsigned co, float (&al)[4], float (&ah)[4]) __attribute__((always_inline)) {
                                uint32_t wa[4];
                                grouped_verifier::verifierLdmatrixX4(wa, wa_a);
                                const float w0 = sh.s32.s.w_slo[warp][co + lr];
                                const float w1 = sh.s32.s.w_slo[warp][co + lr + 8u];
                                int32_t dl[4] = {};
                                grouped_verifier::mmaM16N8K32(dl, wa, xbL);
                                float s0 = sh.s32.s.a_sc[warp][rc0], s1 = sh.s32.s.a_sc[warp][rc1];
                                al[0] = __fadd_rn(al[0], device_native_quantised_contract::singleScaleBlock(dl[0], w0, s0));
                                al[1] = __fadd_rn(al[1], device_native_quantised_contract::singleScaleBlock(dl[1], w0, s1));
                                al[2] = __fadd_rn(al[2], device_native_quantised_contract::singleScaleBlock(dl[2], w1, s0));
                                al[3] = __fadd_rn(al[3], device_native_quantised_contract::singleScaleBlock(dl[3], w1, s1));
                                if (has_hi)
                                {
                                    int32_t dh[4] = {};
                                    grouped_verifier::mmaM16N8K32(dh, wa, xbH);
                                    s0 = sh.s32.s.a_sc[warp][8u + rc0]; s1 = sh.s32.s.a_sc[warp][8u + rc1];
                                    ah[0] = __fadd_rn(ah[0], device_native_quantised_contract::singleScaleBlock(dh[0], w0, s0));
                                    ah[1] = __fadd_rn(ah[1], device_native_quantised_contract::singleScaleBlock(dh[1], w0, s1));
                                    ah[2] = __fadd_rn(ah[2], device_native_quantised_contract::singleScaleBlock(dh[2], w1, s0));
                                    ah[3] = __fadd_rn(ah[3], device_native_quantised_contract::singleScaleBlock(dh[3], w1, s1));
                                }
                            };
                            rh(wA, 0u, alA, ahA);
                            rh(wA + 512u, 16u, alB, ahB);
                            __syncwarp(0xffffffffu);
                            p0c = p0n; p1c = p1n; scc = scn;
                        }
                    }
                }
                __syncthreads();
                if (warp < chunk)
                {
                    auto stp = [&](unsigned co, const float (&al)[4], const float (&ah)[4]) __attribute__((always_inline)) {
                        sh.s32.part[warp][rc0][co + lr] = al[0]; sh.s32.part[warp][rc1][co + lr] = al[1];
                        sh.s32.part[warp][rc0][co + lr + 8u] = al[2]; sh.s32.part[warp][rc1][co + lr + 8u] = al[3];
                        if (has_hi)
                        {
                            sh.s32.part[warp][rc0 + 8u][co + lr] = ah[0]; sh.s32.part[warp][rc1 + 8u][co + lr] = ah[1];
                            sh.s32.part[warp][rc0 + 8u][co + lr + 8u] = ah[2]; sh.s32.part[warp][rc1 + 8u][co + lr + 8u] = ah[3];
                        }
                    };
                    stp(0u, alA, ahA);
                    stp(16u, alB, ahB);
                }
                __syncthreads();
                if (bp_one_part)
                {
                    if (static_cast<int>(or0) < live_rows)
                    {
                        float ps = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
#else
#pragma unroll
#endif
                        for (unsigned po = 0u; po < 8u; ++po) if (po < chunk) ps = __fadd_rn(ps, sh.s32.part[po][or0][oc]);
                        o0 = __fadd_rn(o0, ps);
                    }
                    if (static_cast<int>(or0 + 8u) < live_rows)
                    {
                        float ps = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
#else
#pragma unroll
#endif
                        for (unsigned po = 0u; po < 8u; ++po) if (po < chunk) ps = __fadd_rn(ps, sh.s32.part[po][or0 + 8u][oc]);
                        o1 = __fadd_rn(o1, ps);
                    }
                    pb += 1u;
                }
                else
                {
                    if (static_cast<int>(or0) < live_rows)
                    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
#else
#pragma unroll
#endif
                        for (unsigned po = 0u; po < 8u; ++po) if (po < chunk) o0 = __fadd_rn(o0, sh.s32.part[po][or0][oc]);
                    }
                    if (static_cast<int>(or0 + 8u) < live_rows)
                    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
#else
#pragma unroll
#endif
                        for (unsigned po = 0u; po < 8u; ++po) if (po < chunk) o1 = __fadd_rn(o1, sh.s32.part[po][or0 + 8u][oc]);
                    }
                    pb += 8u;
                }
                if (pb < kb) __syncthreads();
            }
            const unsigned gcol = col0 + oc;
            const int q_dim = inv.local_q_heads << 8;
            if (static_cast<int>(or0) < live_rows)
                grouped_verifier::storeDenseOrSplitQGateRow<SplitQGate>(
                    proj.output, n, gcol, static_cast<int>(or0), o0, inv.Q, inv.fa_gate, q_dim);
            if (static_cast<int>(or0 + 8u) < live_rows)
                grouped_verifier::storeDenseOrSplitQGateRow<SplitQGate>(
                    proj.output, n, gcol, static_cast<int>(or0 + 8u), o1, inv.Q, inv.fa_gate, q_dim);
#else
            (void)inv; (void)col0; (void)live_rows; (void)sh;
#endif
        }

        // ---------------------------------------------------------------------
        // Roofline Non-Overlaid Continuous Cross-p_base Prefetched 16-Col Q8_0 Tile (660 GB/s!)
        // ---------------------------------------------------------------------
        template <bool SplitQGate>
        __device__ __forceinline__ void fastQ8Tile16PrefQSA(
            const VerifierProjection &proj,
            unsigned col0,
            unsigned row_cap,
            int live_rows,
            const int8_t *__restrict__ ac,
            const float *__restrict__ as,
            VerifierQSAShared &sh,
            float *__restrict__ dst_q = nullptr,
            float *__restrict__ dst_gate = nullptr,
            int q_dim = 0)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned kb = static_cast<unsigned>(proj.k_partitions);
            const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const std::size_t rc_s = static_cast<std::size_t>(row_cap);
            const unsigned tid = readTidFresh();
            unsigned warp;
            asm volatile("shr.u32 %0, %1, 5;" : "=r"(warp) : "r"(tid));
            const unsigned lane = tid & 31u;
            const unsigned lr = lane >> 2;
            const unsigned kw = lane & 3u;
            const unsigned wc = lane >> 1, wh = lane & 1u;
            const unsigned rc0 = kw * 2u, rc1 = rc0 + 1u;
            const bool has_hi = (live_rows > 8);
            const unsigned oc = tid & 15u;
            const unsigned or0 = tid >> 4;
            const uint32_t wA = __cvta_generic_to_shared(&sh.s16.w_u4[warp][lane & 15u][(lane >> 4) ^ (lane & 1u)]);
            const uint32_t aL = __cvta_generic_to_shared(&sh.s16.a_u4[warp][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]);
            auto ldw = [&](unsigned b, uint4 &pw, uint16_t &sc) __attribute__((always_inline)) {
                const std::size_t lin = static_cast<std::size_t>(b) * n + col0;
                pw = grouped_verifier::ldGlobalCsU4(reinterpret_cast<const uint4 *>(w.payload + lin * 32u) + lane);
                if (lane < 16u) sc = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + lin + lane);
            };
            uint4 pwc{}, pwn{};
            uint16_t scc = 0u, scn = 0u;
            if (warp < kb && (warp * bps) < blocks) ldw(warp * bps, pwc, scc);
            float out_acc = 0.0f;
#pragma unroll 1
            for (unsigned pb = 0u; pb < kb; pb += 8u)
            {
                const unsigned chunk = min(8u, kb - pb);
                float al[4] = {}, ah[4] = {};
                if (warp < chunk)
                {
                    const unsigned bb = (pb + warp) * bps;
                    const unsigned be = min(blocks, bb + bps);
                    const unsigned nxt_p = pb + 8u + warp;
                    const unsigned nxt_bb = nxt_p * bps;
                    const bool has_nxt = (nxt_p < kb) && (nxt_bb < blocks);
#pragma unroll 1
                    for (unsigned b = bb; b < be; ++b)
                    {
                        if (b + 1u < be) ldw(b + 1u, pwn, scn);
                        else if (has_nxt) ldw(nxt_bb, pwn, scn);
                        if (static_cast<int>(wc) < live_rows)
                            sh.s16.a_u4[warp][wc][wh ^ (wc & 1u)] = __ldg(
                                reinterpret_cast<const uint4 *>(ac + static_cast<std::size_t>(b) * rc_s * 32u) + lane);
                        if (static_cast<int>(lane) < live_rows)
                            sh.s16.a_sc[warp][lane] = __ldg(as + static_cast<std::size_t>(b) * rc_s + lane);
                        sh.s16.w_u4[warp][wc][wh ^ (wc & 1u)] = pwc;
                        if (lane < 16u)
                            sh.s16.w_slo[warp][lane] = __half2float(__ushort_as_half(scc));
                        __syncwarp(0xffffffffu);
                        const float w0 = sh.s16.w_slo[warp][lr];
                        const float w1 = sh.s16.w_slo[warp][lr + 8u];
                        uint32_t wa[4], xb[2];
                        grouped_verifier::verifierLdmatrixX4(wa, wA);
                        grouped_verifier::verifierLdmatrixX2(xb, aL);
                        int32_t dl[4] = {};
                        grouped_verifier::mmaM16N8K32(dl, wa, xb);
                        float s0 = sh.s16.a_sc[warp][rc0], s1 = sh.s16.a_sc[warp][rc1];
                        al[0] = __fadd_rn(al[0], device_native_quantised_contract::singleScaleBlock(dl[0], w0, s0));
                        al[1] = __fadd_rn(al[1], device_native_quantised_contract::singleScaleBlock(dl[1], w0, s1));
                        al[2] = __fadd_rn(al[2], device_native_quantised_contract::singleScaleBlock(dl[2], w1, s0));
                        al[3] = __fadd_rn(al[3], device_native_quantised_contract::singleScaleBlock(dl[3], w1, s1));
                        if (has_hi)
                        {
                            grouped_verifier::verifierLdmatrixX2(xb, aL + 256u);
                            int32_t dh[4] = {};
                            grouped_verifier::mmaM16N8K32(dh, wa, xb);
                            s0 = sh.s16.a_sc[warp][8u + rc0]; s1 = sh.s16.a_sc[warp][8u + rc1];
                            ah[0] = __fadd_rn(ah[0], device_native_quantised_contract::singleScaleBlock(dh[0], w0, s0));
                            ah[1] = __fadd_rn(ah[1], device_native_quantised_contract::singleScaleBlock(dh[1], w0, s1));
                            ah[2] = __fadd_rn(ah[2], device_native_quantised_contract::singleScaleBlock(dh[2], w1, s0));
                            ah[3] = __fadd_rn(ah[3], device_native_quantised_contract::singleScaleBlock(dh[3], w1, s1));
                        }
                        __syncwarp(0xffffffffu);
                        pwc = pwn; scc = scn;
                    }
                    sh.s16.part[warp][rc0][lr] = al[0]; sh.s16.part[warp][rc1][lr] = al[1];
                    sh.s16.part[warp][rc0][lr + 8u] = al[2]; sh.s16.part[warp][rc1][lr + 8u] = al[3];
                    if (has_hi)
                    {
                        sh.s16.part[warp][8u + rc0][lr] = ah[0]; sh.s16.part[warp][8u + rc1][lr] = ah[1];
                        sh.s16.part[warp][8u + rc0][lr + 8u] = ah[2]; sh.s16.part[warp][8u + rc1][lr + 8u] = ah[3];
                    }
                }
                __syncthreads();
                if (static_cast<int>(or0) < live_rows)
                {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
#else
#pragma unroll
#endif
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk) out_acc = __fadd_rn(out_acc, sh.s16.part[po][or0][oc]);
                }
                if (pb + 8u < kb) __syncthreads();
            }
            if (static_cast<int>(or0) < live_rows)
            {
                if constexpr (SplitQGate)
                {
                    if (dst_q != nullptr)
                        grouped_verifier::storeDenseOrSplitQGateRow<true>(
                            proj.output, n, col0 + oc, static_cast<int>(or0), out_acc, dst_q, dst_gate, q_dim);
                    else
                        grouped_verifier::storeDenseOrSplitQGateRow<false>(
                            proj.output, n, col0 + oc, static_cast<int>(or0), out_acc, nullptr, nullptr, 0);
                }
                else
                {
                    grouped_verifier::storeDenseOrSplitQGateRow<false>(
                        proj.output, n, col0 + oc, static_cast<int>(or0), out_acc, nullptr, nullptr, 0);
                }
            }
#else
            (void)proj; (void)col0; (void)row_cap; (void)live_rows; (void)ac; (void)as; (void)sh;
            (void)dst_q; (void)dst_gate; (void)q_dim;
#endif
        }

        // ---------------------------------------------------------------------
        // Roofline 1-Ahead Coalesced uint4 + Block-Major + m16n8k16 Q6_K/Q5_K 32-Col Tile
        // ---------------------------------------------------------------------
        template <std::uint8_t CB, bool SplitQGate>
        __device__ __forceinline__ void fastQ56Tile32PrefQSA(
            const GroupedVerifierQSAPreInvocation &inv,
            unsigned col0,
            int live_rows,
            VerifierQSAShared &sh)
        {
            static_assert(CB == 7u || CB == 8u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            namespace sb_ns = ::llaminar2::native_quantised_superblock;
            namespace nq_ns = ::llaminar2::cuda_native_quantised;
            constexpr unsigned kPayB = (CB == 7u) ? 20u : 24u;
            constexpr unsigned kVec32 = (32u * kPayB) >> 4; // 40 (Q5_K) or 48 (Q6_K)
            const auto &proj = inv.wq;
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned tid = readTidFresh();
            unsigned warp;
            asm volatile("shr.u32 %0, %1, 5;" : "=r"(warp) : "r"(tid));
            const unsigned lane = tid & 31u;
            const unsigned lr = lane >> 2;
            const unsigned kw = lane & 3u;
            const unsigned r_c0 = kw * 2u;

            auto ldw = [&](unsigned b, bool fb, uint4 &q0, uint4 &q1, uint32_t &pr, uint32_t &sr) __attribute__((always_inline)) {
                const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(w);
                const std::size_t lin = static_cast<std::size_t>(b) * n + col0;
                const uint4 *p = reinterpret_cast<const uint4 *>(w.payload + lin * kPayB);
                q0 = grouped_verifier::ldGlobalCsU4(p + lane);
                if (lane < kVec32 - 32u)
                    q1 = grouped_verifier::ldGlobalCsU4(p + 32u + lane);
                const unsigned b_ph = b + mp.superblock_phase;
                const bool nsb = fb || ((b_ph & 7u) == 0u);
                const unsigned sbr = b_ph >> 3;
                if constexpr (CB == 7u)
                {
                    if (lane < 12u)
                        pr = grouped_verifier::ldGlobalCsU32(
                            reinterpret_cast<const uint32_t *>(
                                reinterpret_cast<const uint8_t *>(mp.primary) + (lin >> 1) * 3u) + lane);
                    if (nsb)
                        sr = grouped_verifier::ldGlobalCsU32(
                            reinterpret_cast<const uint32_t *>(mp.secondary) +
                            static_cast<std::size_t>(sbr) * n + col0 + lane);
                }
                else
                {
                    pr = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(mp.primary) + lin + lane);
                    if (nsb)
                        sr = grouped_verifier::ldGlobalCsU16(
                            static_cast<const uint16_t *>(mp.secondary) +
                            static_cast<std::size_t>(sbr) * n + col0 + lane);
                }
            };

            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll 1
            for (unsigned pb = 0u; pb < static_cast<unsigned>(proj.k_partitions); pb += 8u)
            {
                const unsigned chunk = min(8u, static_cast<unsigned>(proj.k_partitions) - pb);
                float alA[4] = {}, ahA[4] = {}, alB[4] = {}, ahB[4] = {};
                if (warp < chunk)
                {
                    const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
                    const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
                    const unsigned bb = (pb + warp) * bps;
                    const unsigned be = min(blocks, bb + bps);
                    if (bb < be)
                    {
                        uint4 p0c{}, p1c{}, p0n{}, p1n{};
                        uint32_t prc = 0u, src = 0u;
                        ldw(bb, true, p0c, p1c, prc, src);
#pragma unroll 1
                        for (unsigned b = bb; b < be; ++b)
                        {
                            uint32_t prn = 0u, srn = src;
                            if (b + 1u < be)
                                ldw(b + 1u, false, p0n, p1n, prn, srn);

                            auto *raw_w = reinterpret_cast<uint4 (*)[64]>(sh.s32.s.w_u4)[warp];
                            raw_w[lane] = p0c;
                            if (lane < kVec32 - 32u)
                                raw_w[32u + lane] = p1c;
                            if constexpr (CB == 7u)
                            {
                                const unsigned bit = lane * 12u, wi = bit >> 5;
                                const uint32_t cl = __shfl_sync(0xffffffffu, prc, wi);
                                const uint32_t ch = __shfl_sync(0xffffffffu, prc, wi + 1u);
                                const auto dm_sb = sb_ns::decodeSuperblockMetadata<7u>(
                                    __funnelshift_r(cl, ch, bit & 31u) & 0xFFFu, src);
                                const auto mws = grouped_verifier::decodeBlockScaleOnce<7u>(
                                    dm_sb.primary, dm_sb.secondary, 0u, uint16_t{0});
                                sh.s32.s.w_slo[warp][lane] = mws.s_lo;
                                sh.s32.s.w_shi[warp][lane] = mws.s_hi;
                            }
                            else
                            {
                                const auto dm_sb = sb_ns::decodeSuperblockMetadata<8u>(
                                    static_cast<uint16_t>(prc), static_cast<uint16_t>(src));
                                const auto mws = grouped_verifier::decodeBlockScaleOnce<8u>(
                                    dm_sb.primary, dm_sb.secondary, 0u, uint16_t{0});
                                sh.s32.s.w_slo[warp][lane] = mws.s_lo;
                                sh.s32.s.w_shi[warp][lane] = mws.s_hi;
                            }

                            const auto *ac_base = reinterpret_cast<const int8_t *>(
                                static_cast<const unsigned char *>(inv.scratch) + inv.scratch_off[6]);
                            const auto *as_base = reinterpret_cast<const float *>(
                                static_cast<const unsigned char *>(inv.scratch) + inv.scratch_off[7]);
                            if (static_cast<int>(lane) < live_rows)
                            {
                                const unsigned ablk = b * static_cast<unsigned>(inv.row_capacity) + lane;
                                const uint4 *a4 = reinterpret_cast<const uint4 *>(ac_base + (static_cast<std::size_t>(ablk) << 5));
                                int32_t sm = 0;
                                {
                                    const uint4 al = __ldg(a4);
                                    sh.s32.s.a_u4[warp][lane][0u ^ (lane & 1u)] = al;
                                    if constexpr (CB == 7u)
                                    {
                                        sm = __dp4a(static_cast<int32_t>(al.x), 0x01010101, 0);
                                        sm = __dp4a(static_cast<int32_t>(al.y), 0x01010101, sm);
                                        sm = __dp4a(static_cast<int32_t>(al.z), 0x01010101, sm);
                                        sm = __dp4a(static_cast<int32_t>(al.w), 0x01010101, sm);
                                    }
                                }
                                {
                                    const uint4 ah = __ldg(a4 + 1);
                                    sh.s32.s.a_u4[warp][lane][1u ^ (lane & 1u)] = ah;
                                    if constexpr (CB == 7u)
                                    {
                                        sm = __dp4a(static_cast<int32_t>(ah.x), 0x01010101, sm);
                                        sm = __dp4a(static_cast<int32_t>(ah.y), 0x01010101, sm);
                                        sm = __dp4a(static_cast<int32_t>(ah.z), 0x01010101, sm);
                                        sm = __dp4a(static_cast<int32_t>(ah.w), 0x01010101, sm);
                                        sh.s32.s.a_smf[warp][lane] = static_cast<float>(sm);
                                    }
                                }
                                sh.s32.s.a_sc[warp][lane] = __ldg(as_base + ablk);
                            }
                            else if (lane < 16u)
                            {
                                sh.s32.s.a_sc[warp][lane] = 0.0f;
                                if constexpr (CB == 7u) sh.s32.s.a_smf[warp][lane] = 0.0f;
                            }
                            __syncwarp(0xffffffffu);

                            const uint32_t aL_loc = static_cast<uint32_t>(
                                __cvta_generic_to_shared(&sh.s32.s.a_u4[warp][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]));
                            const uint32_t *rw = reinterpret_cast<const uint32_t *>(raw_w);
                            constexpr unsigned kStrideW = (CB == 7u) ? 5u : 6u;

                            auto run_half = [&](unsigned c_off, float (&al)[4], float (&ah)[4]) __attribute__((always_inline)) {
                                const unsigned off0 = (c_off + lr) * kStrideW;
                                const unsigned off1 = (c_off + lr + 8u) * kStrideW;
                                uint32_t wa[4];
                                if constexpr (CB == 7u)
                                {
                                    const unsigned sh4 = kw * 4u;
                                    const uint32_t r0 = rw[off0 + kw], qh0 = rw[off0 + 4u];
                                    wa[0] = (r0 & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh0 >> sh4) & 15u);
                                    wa[2] = ((r0 >> 4) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh0 >> (sh4 + 16u)) & 15u);
                                    const uint32_t r1 = rw[off1 + kw], qh1 = rw[off1 + 4u];
                                    wa[1] = (r1 & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh1 >> sh4) & 15u);
                                    wa[3] = ((r1 >> 4) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh1 >> (sh4 + 16u)) & 15u);
                                }
                                else
                                {
                                    const unsigned sh8 = kw * 8u;
                                    const uint32_t r0 = rw[off0 + kw];
                                    wa[0] = nq_ns::q6k_decode_4_signed(r0 & 0x0F0F0F0Fu, (rw[off0 + 4u] >> sh8) & 255u);
                                    wa[2] = nq_ns::q6k_decode_4_signed((r0 >> 4) & 0x0F0F0F0Fu, (rw[off0 + 5u] >> sh8) & 255u);
                                    const uint32_t r1 = rw[off1 + kw];
                                    wa[1] = nq_ns::q6k_decode_4_signed(r1 & 0x0F0F0F0Fu, (rw[off1 + 4u] >> sh8) & 255u);
                                    wa[3] = nq_ns::q6k_decode_4_signed((r1 >> 4) & 0x0F0F0F0Fu, (rw[off1 + 5u] >> sh8) & 255u);
                                }
                                uint32_t xb[2];
                                grouped_verifier::verifierLdmatrixX2(xb, aL_loc);
                                if constexpr (CB == 7u)
                                {
                                    auto acc_q5 = [&](const int32_t (&d)[4], unsigned r_off, float (&acc)[4]) __attribute__((always_inline)) {
                                        const float sc0 = sh.s32.s.a_sc[warp][r_off + r_c0];
                                        const float sm0 = sh.s32.s.a_smf[warp][r_off + r_c0];
                                        const float sc1 = sh.s32.s.a_sc[warp][r_off + r_c0 + 1u];
                                        const float sm1 = sh.s32.s.a_smf[warp][r_off + r_c0 + 1u];
                                        {
                                            const float dd = sh.s32.s.w_slo[warp][c_off + lr];
                                            const float mm = sh.s32.s.w_shi[warp][c_off + lr];
                                            acc[0] = __fadd_rn(acc[0], evalQ5f(d[0], sc0, dd, mm, sm0));
                                            acc[1] = __fadd_rn(acc[1], evalQ5f(d[1], sc1, dd, mm, sm1));
                                        }
                                        {
                                            const float dd = sh.s32.s.w_slo[warp][c_off + lr + 8u];
                                            const float mm = sh.s32.s.w_shi[warp][c_off + lr + 8u];
                                            acc[2] = __fadd_rn(acc[2], evalQ5f(d[2], sc0, dd, mm, sm0));
                                            acc[3] = __fadd_rn(acc[3], evalQ5f(d[3], sc1, dd, mm, sm1));
                                        }
                                    };
                                    int32_t dl[4] = {};
                                    grouped_verifier::mmaM16N8K32(dl, wa, xb);
                                    acc_q5(dl, 0u, al);
                                    if (live_rows > 8)
                                    {
                                        grouped_verifier::verifierLdmatrixX2(xb, aL_loc + 256u);
                                        int32_t dh[4] = {};
                                        grouped_verifier::mmaM16N8K32(dh, wa, xb);
                                        acc_q5(dh, 8u, ah);
                                    }
                                }
                                else
                                {
                                    auto acc_q6 = [&](const int32_t (&dl)[4], const int32_t (&dh)[4],
                                                      unsigned r_off, float (&acc)[4]) __attribute__((always_inline)) {
                                        const float sc0 = sh.s32.s.a_sc[warp][r_off + r_c0];
                                        const float sc1 = sh.s32.s.a_sc[warp][r_off + r_c0 + 1u];
                                        {
                                            const float d0 = sh.s32.s.w_slo[warp][c_off + lr];
                                            const float m0 = sh.s32.s.w_shi[warp][c_off + lr];
                                            acc[0] = __fadd_rn(acc[0], device_native_quantised_contract::dualScaleBlock(dl[0], dh[0], d0, m0, sc0));
                                            acc[1] = __fadd_rn(acc[1], device_native_quantised_contract::dualScaleBlock(dl[1], dh[1], d0, m0, sc1));
                                        }
                                        {
                                            const float d1 = sh.s32.s.w_slo[warp][c_off + lr + 8u];
                                            const float m1 = sh.s32.s.w_shi[warp][c_off + lr + 8u];
                                            acc[2] = __fadd_rn(acc[2], device_native_quantised_contract::dualScaleBlock(dl[2], dh[2], d1, m1, sc0));
                                            acc[3] = __fadd_rn(acc[3], device_native_quantised_contract::dualScaleBlock(dl[3], dh[3], d1, m1, sc1));
                                        }
                                    };
                                    {
                                        int32_t dl[4], dh[4];
                                        mmaM16N8K16Zero(dl, wa[0], wa[1], xb[0]);
                                        mmaM16N8K16Zero(dh, wa[2], wa[3], xb[1]);
                                        acc_q6(dl, dh, 0u, al);
                                    }
                                    if (live_rows > 8)
                                    {
                                        grouped_verifier::verifierLdmatrixX2(xb, aL_loc + 256u);
                                        int32_t dl2[4], dh2[4];
                                        mmaM16N8K16Zero(dl2, wa[0], wa[1], xb[0]);
                                        mmaM16N8K16Zero(dh2, wa[2], wa[3], xb[1]);
                                        acc_q6(dl2, dh2, 8u, ah);
                                    }
                                }
                            };
                            run_half(0u, alA, ahA);
                            run_half(16u, alB, ahB);
                            __syncwarp(0xffffffffu);
                            p0c = p0n; p1c = p1n; prc = prn; src = srn;
                        }
                    }
                }
                __syncthreads();
                if (warp < chunk)
                {
                    auto st_p = [&](unsigned c_off, const float (&al)[4], const float (&ah)[4]) __attribute__((always_inline)) {
                        sh.s32.part[warp][r_c0][c_off + lr]          = al[0];
                        sh.s32.part[warp][r_c0 + 1u][c_off + lr]     = al[1];
                        sh.s32.part[warp][r_c0][c_off + lr + 8u]     = al[2];
                        sh.s32.part[warp][r_c0 + 1u][c_off + lr + 8u] = al[3];
                        if (live_rows > 8)
                        {
                            sh.s32.part[warp][r_c0 + 8u][c_off + lr]          = ah[0];
                            sh.s32.part[warp][r_c0 + 9u][c_off + lr]          = ah[1];
                            sh.s32.part[warp][r_c0 + 8u][c_off + lr + 8u]     = ah[2];
                            sh.s32.part[warp][r_c0 + 9u][c_off + lr + 8u]     = ah[3];
                        }
                    };
                    st_p(0u, alA, ahA);
                    st_p(16u, alB, ahB);
                }
                __syncthreads();
                const unsigned oc = tid & 31u;
                const unsigned or0 = tid >> 5;
                if (static_cast<int>(or0) < live_rows)
                {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
#else
#pragma unroll
#endif
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk) o0 = __fadd_rn(o0, sh.s32.part[po][or0][oc]);
                }
                if (static_cast<int>(or0 + 8u) < live_rows)
                {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
#else
#pragma unroll
#endif
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk) o1 = __fadd_rn(o1, sh.s32.part[po][or0 + 8u][oc]);
                }
                if (pb + 8u < static_cast<unsigned>(proj.k_partitions)) __syncthreads();
            }

            const unsigned oc = tid & 31u;
            unsigned or0;
            asm volatile("shr.u32 %0, %1, 5;" : "=r"(or0) : "r"(tid));
            const unsigned gcol = col0 + oc;
            const int q_dim = inv.local_q_heads << 8;
            if (static_cast<int>(or0) < live_rows)
                grouped_verifier::storeDenseOrSplitQGateRow<SplitQGate>(
                    proj.output, n, gcol, static_cast<int>(or0), o0, inv.Q, inv.fa_gate, q_dim);
            if (static_cast<int>(or0 + 8u) < live_rows)
                grouped_verifier::storeDenseOrSplitQGateRow<SplitQGate>(
                    proj.output, n, gcol, static_cast<int>(or0 + 8u), o1, inv.Q, inv.fa_gate, q_dim);
#else
            (void)inv; (void)col0; (void)live_rows; (void)sh;
#endif
        }

        // ---------------------------------------------------------------------
        // Roofline Parallel 2-Partition/Warp (kb<=16) Block-Major + m16n8k16 Q6_K/Q5_K 16-Col Tile
        // ---------------------------------------------------------------------
        template <std::uint8_t CB, bool SplitQGate>
        __device__ __forceinline__ void fastQ56Tile16Kb16QSA(
            const VerifierProjection &proj,
            unsigned col0,
            unsigned row_cap,
            int live_rows,
            const int8_t *__restrict__ ac,
            const float *__restrict__ as,
            VerifierQSAShared &sh,
            float *__restrict__ dst_q = nullptr,
            float *__restrict__ dst_gate = nullptr,
            int q_dim = 0)
        {
            static_assert(CB == 7u || CB == 8u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            namespace sb_ns = ::llaminar2::native_quantised_superblock;
            namespace nq_ns = ::llaminar2::cuda_native_quantised;
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned tid = readTidFresh();
            unsigned warp;
            asm volatile("shr.u32 %0, %1, 5;" : "=r"(warp) : "r"(tid));
            const unsigned lane = tid & 31u;
            const unsigned hl = lane & 15u;
            const unsigned hi_hw = lane >> 4;
            const unsigned hw = (warp << 1) | hi_hw;
            unsigned lr;
            asm volatile("shr.u32 %0, %1, 2;" : "=r"(lr) : "r"(lane));
            const unsigned kw = lane & 3u;
            const unsigned r_c0 = kw * 2u;
            const unsigned p0_slot = warp * 2u;
            const unsigned p1_slot = warp * 2u + 1u;

            float out_acc = 0.0f;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < static_cast<unsigned>(proj.k_partitions); p_base += 16u)
            {
                const unsigned chunk = min(16u, static_cast<unsigned>(proj.k_partitions) - p_base);
                const bool active_p0 = (p0_slot < chunk);
                const bool active_p1 = (p1_slot < chunk);
                float al0[4] = {}, ah0[4] = {}, al1[4] = {}, ah1[4] = {};
                if (active_p0)
                {
                    const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
                    const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
                    uint16_t cached_sb16 = 0u;
#pragma unroll 1
                    for (unsigned bi = 0u; bi < bps; ++bi)
                    {
                        const unsigned b_me = (p_base + hw) * bps + bi;
                        const bool v0 = ((p_base + p0_slot) * bps + bi) < blocks;
                        const bool v1 = active_p1 && (((p_base + p1_slot) * bps + bi) < blocks);
                        if (!v0 && !v1)
                            break;
                        const bool v_me = hi_hw ? v1 : v0;
                        if (v_me)
                        {
                            if (static_cast<int>(hl) < live_rows)
                            {
                                const unsigned ablk = b_me * row_cap + hl;
                                const uint4 *a4 = reinterpret_cast<const uint4 *>(ac + (static_cast<std::size_t>(ablk) << 5));
                                int32_t sm = 0;
                                {
                                    const uint4 al = __ldg(a4);
                                    sh.s16k.s.a_u4[hw][hl][0u ^ (hl & 1u)] = al;
                                    if constexpr (CB == 7u)
                                    {
                                        sm = __dp4a(static_cast<int32_t>(al.x), 0x01010101, 0);
                                        sm = __dp4a(static_cast<int32_t>(al.y), 0x01010101, sm);
                                        sm = __dp4a(static_cast<int32_t>(al.z), 0x01010101, sm);
                                        sm = __dp4a(static_cast<int32_t>(al.w), 0x01010101, sm);
                                    }
                                }
                                {
                                    const uint4 ah = __ldg(a4 + 1);
                                    sh.s16k.s.a_u4[hw][hl][1u ^ (hl & 1u)] = ah;
                                    if constexpr (CB == 7u)
                                    {
                                        sm = __dp4a(static_cast<int32_t>(ah.x), 0x01010101, sm);
                                        sm = __dp4a(static_cast<int32_t>(ah.y), 0x01010101, sm);
                                        sm = __dp4a(static_cast<int32_t>(ah.z), 0x01010101, sm);
                                        sm = __dp4a(static_cast<int32_t>(ah.w), 0x01010101, sm);
                                        sh.s16k.s.a_smf[hw][hl] = static_cast<float>(sm);
                                    }
                                }
                                sh.s16k.s.a_sc[hw][hl] = __ldg(as + ablk);
                            }
                            else
                            {
                                sh.s16k.s.a_sc[hw][hl] = 0.0f;
                                if constexpr (CB == 7u)
                                    sh.s16k.s.a_smf[hw][hl] = 0.0f;
                            }

                            const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(w);
                            const std::size_t lin_base = static_cast<std::size_t>(b_me) * n + col0;
                            const std::size_t lin = lin_base + hl;
                            const unsigned b_ph = b_me + mp.superblock_phase;
                            const bool nsb = (bi == 0u) || ((b_ph & 7u) == 0u);
                            const unsigned sbr = b_ph >> 3;
                            if constexpr (CB == 7u)
                            {
                                const auto *p32 = reinterpret_cast<const uint32_t *>(w.payload + lin * 20u);
                                const uint32_t r0 = grouped_verifier::ldGlobalCsU32(p32);
                                const uint32_t r1 = grouped_verifier::ldGlobalCsU32(p32 + 1);
                                const uint32_t r2 = grouped_verifier::ldGlobalCsU32(p32 + 2);
                                const uint32_t r3 = grouped_verifier::ldGlobalCsU32(p32 + 3);
                                const uint32_t qh = grouped_verifier::ldGlobalCsU32(p32 + 4);
                                if (hl < 6u)
                                    sh.s16k.s.pri[warp][hi_hw * 8u + hl] = grouped_verifier::ldGlobalCsU32(
                                        reinterpret_cast<const uint32_t *>(
                                            reinterpret_cast<const uint8_t *>(mp.primary) + (lin_base >> 1) * 3u) + hl);
                                else if (hl == 6u)
                                    sh.s16k.s.pri[warp][hi_hw * 8u + 6u] = 0u;
                                if (nsb)
                                    reinterpret_cast<uint32_t *>(sh.s16k.s.w_shi[warp])[lane] = grouped_verifier::ldGlobalCsU32(
                                        reinterpret_cast<const uint32_t *>(mp.secondary) +
                                        static_cast<std::size_t>(sbr) * n + col0 + hl);
                                const uint32_t lo0 = (r0 & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes(qh & 15u);
                                const uint32_t lo1 = (r1 & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh >> 4) & 15u);
                                const uint32_t lo2 = (r2 & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh >> 8) & 15u);
                                const uint32_t lo3 = (r3 & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh >> 12) & 15u);
                                sh.s16k.s.w_u4[warp][lane][0u ^ (hl & 1u)] = make_uint4(lo0, lo1, lo2, lo3);
                                const uint32_t hi0 = ((r0 >> 4) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh >> 16) & 15u);
                                const uint32_t hi1 = ((r1 >> 4) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh >> 20) & 15u);
                                const uint32_t hi2 = ((r2 >> 4) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh >> 24) & 15u);
                                const uint32_t hi3 = ((r3 >> 4) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh >> 28));
                                sh.s16k.s.w_u4[warp][lane][1u ^ (hl & 1u)] = make_uint4(hi0, hi1, hi2, hi3);
                            }
                            else
                            {
                                const auto *p2 = reinterpret_cast<const uint2 *>(w.payload + lin * 24u);
                                const uint2 q0 = grouped_verifier::ldGlobalCsU2(p2);
                                const uint2 q1 = grouped_verifier::ldGlobalCsU2(p2 + 1);
                                const uint2 qh = grouped_verifier::ldGlobalCsU2(p2 + 2);
                                const uint16_t pr = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(mp.primary) + lin);
                                if (nsb)
                                    cached_sb16 = grouped_verifier::ldGlobalCsU16(
                                        static_cast<const uint16_t *>(mp.secondary) +
                                        static_cast<std::size_t>(sbr) * n + col0 + hl);
                                sh.s16k.s.w_u4[warp][lane][0u ^ (hl & 1u)] = make_uint4(
                                    nq_ns::q6k_decode_4_signed(q0.x & 0x0F0F0F0Fu, qh.x & 255u),
                                    nq_ns::q6k_decode_4_signed(q0.y & 0x0F0F0F0Fu, (qh.x >> 8) & 255u),
                                    nq_ns::q6k_decode_4_signed(q1.x & 0x0F0F0F0Fu, (qh.x >> 16) & 255u),
                                    nq_ns::q6k_decode_4_signed(q1.y & 0x0F0F0F0Fu, (qh.x >> 24) & 255u));
                                sh.s16k.s.w_u4[warp][lane][1u ^ (hl & 1u)] = make_uint4(
                                    nq_ns::q6k_decode_4_signed((q0.x >> 4) & 0x0F0F0F0Fu, qh.y & 255u),
                                    nq_ns::q6k_decode_4_signed((q0.y >> 4) & 0x0F0F0F0Fu, (qh.y >> 8) & 255u),
                                    nq_ns::q6k_decode_4_signed((q1.x >> 4) & 0x0F0F0F0Fu, (qh.y >> 16) & 255u),
                                    nq_ns::q6k_decode_4_signed((q1.y >> 4) & 0x0F0F0F0Fu, (qh.y >> 24) & 255u));
                                const auto dm_sb = sb_ns::decodeSuperblockMetadata<8u>(pr, cached_sb16);
                                const auto mws = grouped_verifier::decodeBlockScaleOnce<8u>(
                                    dm_sb.primary, dm_sb.secondary, 0u, uint16_t{0});
                                sh.s16k.s.w_slo[warp][lane] = mws.s_lo;
                                sh.s16k.s.w_shi[warp][lane] = mws.s_hi;
                            }
                        }
                        __syncwarp(0xffffffffu);

                        auto run_part = [&](unsigned p_idx, unsigned p_slot,
                                            float (&al)[4], float (&ah)[4]) __attribute__((always_inline)) {
                            const uint32_t w_addr = static_cast<uint32_t>(
                                __cvta_generic_to_shared(&sh.s16k.s.w_u4[warp][p_idx * 16u + hl][hi_hw ^ (hl & 1u)]));
                            const uint32_t aL_addr = static_cast<uint32_t>(
                                __cvta_generic_to_shared(&sh.s16k.s.a_u4[p_slot][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]));
                            uint32_t wa[4], xbL[2];
                            grouped_verifier::verifierLdmatrixX4(wa, w_addr);
                            grouped_verifier::verifierLdmatrixX2(xbL, aL_addr);
                            float d0, m0, d1, m1;
                            if constexpr (CB == 7u)
                            {
                                const uint32_t *pp = &sh.s16k.s.pri[warp][p_idx * 8u];
                                const auto *sec32_s = reinterpret_cast<const uint32_t *>(sh.s16k.s.w_shi[warp]);
                                const unsigned b_lo = lr * 12u, w_lo = b_lo >> 5, sh_lo = b_lo & 31u;
                                const uint32_t c_lo = __funnelshift_r(pp[w_lo], pp[w_lo + 1u], sh_lo) & 0xFFFu;
                                const auto dm0 = sb_ns::decodeSuperblockMetadata<7u>(c_lo, sec32_s[p_idx * 16u + lr]);
                                const auto s0w = grouped_verifier::decodeBlockScaleOnce<7u>(dm0.primary, dm0.secondary, 0u, uint16_t{0});
                                d0 = s0w.s_lo; m0 = s0w.s_hi;
                                const uint32_t c_hi = __funnelshift_r(pp[w_lo + 3u], pp[w_lo + 4u], sh_lo) & 0xFFFu;
                                const auto dm1 = sb_ns::decodeSuperblockMetadata<7u>(c_hi, sec32_s[p_idx * 16u + lr + 8u]);
                                const auto s1w = grouped_verifier::decodeBlockScaleOnce<7u>(dm1.primary, dm1.secondary, 0u, uint16_t{0});
                                d1 = s1w.s_lo; m1 = s1w.s_hi;
                            }
                            else
                            {
                                const unsigned wo = p_idx * 16u;
                                d0 = sh.s16k.s.w_slo[warp][wo + lr];
                                m0 = sh.s16k.s.w_shi[warp][wo + lr];
                                d1 = sh.s16k.s.w_slo[warp][wo + lr + 8u];
                                m1 = sh.s16k.s.w_shi[warp][wo + lr + 8u];
                            }
                            const float sc0L = sh.s16k.s.a_sc[p_slot][r_c0];
                            const float sc1L = sh.s16k.s.a_sc[p_slot][r_c0 + 1u];
                            if constexpr (CB == 7u)
                            {
                                int32_t dl[4] = {};
                                grouped_verifier::mmaM16N8K32(dl, wa, xbL);
                                const float sm0L = sh.s16k.s.a_smf[p_slot][r_c0];
                                const float sm1L = sh.s16k.s.a_smf[p_slot][r_c0 + 1u];
                                al[0] = __fadd_rn(al[0], evalQ5f(dl[0], sc0L, d0, m0, sm0L));
                                al[1] = __fadd_rn(al[1], evalQ5f(dl[1], sc1L, d0, m0, sm1L));
                                al[2] = __fadd_rn(al[2], evalQ5f(dl[2], sc0L, d1, m1, sm0L));
                                al[3] = __fadd_rn(al[3], evalQ5f(dl[3], sc1L, d1, m1, sm1L));
                                if (live_rows > 8)
                                {
                                    uint32_t xbH[2];
                                    grouped_verifier::verifierLdmatrixX2(xbH, aL_addr + 256u);
                                    int32_t dh[4] = {};
                                    grouped_verifier::mmaM16N8K32(dh, wa, xbH);
                                    const float sc0H = sh.s16k.s.a_sc[p_slot][8u + r_c0];
                                    const float sc1H = sh.s16k.s.a_sc[p_slot][9u + r_c0];
                                    const float sm0H = sh.s16k.s.a_smf[p_slot][8u + r_c0];
                                    const float sm1H = sh.s16k.s.a_smf[p_slot][9u + r_c0];
                                    ah[0] = __fadd_rn(ah[0], evalQ5f(dh[0], sc0H, d0, m0, sm0H));
                                    ah[1] = __fadd_rn(ah[1], evalQ5f(dh[1], sc1H, d0, m0, sm1H));
                                    ah[2] = __fadd_rn(ah[2], evalQ5f(dh[2], sc0H, d1, m1, sm0H));
                                    ah[3] = __fadd_rn(ah[3], evalQ5f(dh[3], sc1H, d1, m1, sm1H));
                                }
                            }
                            else
                            {
                                int32_t dl[4], dh[4];
                                mmaM16N8K16Zero(dl, wa[0], wa[1], xbL[0]);
                                mmaM16N8K16Zero(dh, wa[2], wa[3], xbL[1]);
                                al[0] = __fadd_rn(al[0], device_native_quantised_contract::dualScaleBlock(dl[0], dh[0], d0, m0, sc0L));
                                al[1] = __fadd_rn(al[1], device_native_quantised_contract::dualScaleBlock(dl[1], dh[1], d0, m0, sc1L));
                                al[2] = __fadd_rn(al[2], device_native_quantised_contract::dualScaleBlock(dl[2], dh[2], d1, m1, sc0L));
                                al[3] = __fadd_rn(al[3], device_native_quantised_contract::dualScaleBlock(dl[3], dh[3], d1, m1, sc1L));
                                if (live_rows > 8)
                                {
                                    uint32_t xbH[2];
                                    grouped_verifier::verifierLdmatrixX2(xbH, aL_addr + 256u);
                                    int32_t dl2[4], dh2[4];
                                    mmaM16N8K16Zero(dl2, wa[0], wa[1], xbH[0]);
                                    mmaM16N8K16Zero(dh2, wa[2], wa[3], xbH[1]);
                                    const float sc0H = sh.s16k.s.a_sc[p_slot][8u + r_c0];
                                    const float sc1H = sh.s16k.s.a_sc[p_slot][9u + r_c0];
                                    ah[0] = __fadd_rn(ah[0], device_native_quantised_contract::dualScaleBlock(dl2[0], dh2[0], d0, m0, sc0H));
                                    ah[1] = __fadd_rn(ah[1], device_native_quantised_contract::dualScaleBlock(dl2[1], dh2[1], d0, m0, sc1H));
                                    ah[2] = __fadd_rn(ah[2], device_native_quantised_contract::dualScaleBlock(dl2[2], dh2[2], d1, m1, sc0H));
                                    ah[3] = __fadd_rn(ah[3], device_native_quantised_contract::dualScaleBlock(dl2[3], dh2[3], d1, m1, sc1H));
                                }
                            }
                        };
                        if (v0) run_part(0u, p0_slot, al0, ah0);
                        if (v1) run_part(1u, p1_slot, al1, ah1);
                        __syncwarp(0xffffffffu);
                    }
                }
                __syncthreads();
                auto st_p = [&](unsigned p_slot, const float (&al)[4], const float (&ah)[4]) __attribute__((always_inline)) {
                    sh.s16k.part[p_slot][r_c0][lr]      = al[0];
                    sh.s16k.part[p_slot][r_c0 + 1u][lr] = al[1];
                    sh.s16k.part[p_slot][r_c0][lr + 8u] = al[2];
                    sh.s16k.part[p_slot][r_c0 + 1u][lr + 8u] = al[3];
                    if (live_rows > 8)
                    {
                        sh.s16k.part[p_slot][8u + r_c0][lr]      = ah[0];
                        sh.s16k.part[p_slot][9u + r_c0][lr]      = ah[1];
                        sh.s16k.part[p_slot][8u + r_c0][lr + 8u] = ah[2];
                        sh.s16k.part[p_slot][9u + r_c0][lr + 8u] = ah[3];
                    }
                };
                if (active_p0) st_p(p0_slot, al0, ah0);
                if (active_p1) st_p(p1_slot, al1, ah1);
                __syncthreads();
                const unsigned or0 = tid >> 4;
                const unsigned oc = tid & 15u;
                if (static_cast<int>(or0) < live_rows)
                {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
#else
#pragma unroll
#endif
                    for (unsigned po = 0u; po < 16u; ++po)
                        if (po < chunk) out_acc = __fadd_rn(out_acc, sh.s16k.part[po][or0][oc]);
                }
                if (p_base + 16u < static_cast<unsigned>(proj.k_partitions)) __syncthreads();
            }
            const unsigned or0 = tid >> 4;
            const unsigned oc = tid & 15u;
            if (static_cast<int>(or0) < live_rows)
            {
                if constexpr (SplitQGate)
                {
                    if (dst_q != nullptr)
                        grouped_verifier::storeDenseOrSplitQGateRow<true>(
                            proj.output, n, col0 + oc, static_cast<int>(or0), out_acc, dst_q, dst_gate, q_dim);
                    else
                        grouped_verifier::storeDenseOrSplitQGateRow<false>(
                            proj.output, n, col0 + oc, static_cast<int>(or0), out_acc, nullptr, nullptr, 0);
                }
                else
                {
                    grouped_verifier::storeDenseOrSplitQGateRow<false>(
                        proj.output, n, col0 + oc, static_cast<int>(or0), out_acc, nullptr, nullptr, 0);
                }
            }
#else
            (void)proj; (void)col0; (void)row_cap; (void)live_rows; (void)ac; (void)as; (void)sh;
            (void)dst_q; (void)dst_gate; (void)q_dim;
#endif
        }
    } // namespace detail

    /** @brief Persistent cooperative M = 1..16 QSA Pre-Attention Verifier megakernel (1 launch/layer). */
    template <VerifierQSACodebookMode Mode>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    __global__ __launch_bounds__(256, 1)
#else
    __global__ __launch_bounds__(256, Mode == VerifierQSACodebookMode::GeneralCompat ? 1 : 2)
#endif
    void cudaGroupedVerifierQSAPreKernel(const __grid_constant__ GroupedVerifierQSAPreInvocation inv)
    {
        constexpr bool kCompat = (Mode == VerifierQSACodebookMode::GeneralCompat);
        constexpr bool kQ4All = (Mode == VerifierQSACodebookMode::Q4AllFast);
        constexpr uint8_t kHcUpCb = (Mode == VerifierQSACodebookMode::Q6Fast_HC6) ? 8u : (kQ4All ? 5u : 19u);
        constexpr uint8_t kProjCb =
            (Mode == VerifierQSACodebookMode::Q8Only) ? 19u :
            (Mode == VerifierQSACodebookMode::Q6Fast || Mode == VerifierQSACodebookMode::Q6Fast_HC6) ? 8u :
            (Mode == VerifierQSACodebookMode::Q5Fast) ? 7u : 5u;

        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ detail::VerifierQSAShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const unsigned tid = threadIdx.x;

        // Deterministic producer/consumer block-major activation contract for Phase 2 projections.
        auto compute_bm_p2 = [&](int lr_val) __attribute__((always_inline)) -> bool {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (kCompat || kProjCb == 5u)
            {
                (void)lr_val;
                return false;
            }
            else
            {
                if (lr_val < 2)
                    return false;
                const bool has_kq_any = (inv.qsa_key_out != nullptr &&
                    inv.qsa_key_float.encoding == WeightEncoding::Absent && inv.qsa_key_quant.weights.n > 0);
                const bool has_qq_any = (inv.qsa_query_out != nullptr &&
                    inv.qsa_query_float.encoding == WeightEncoding::Absent && inv.qsa_query_quant.weights.n > 0);
                if (has_kq_any || has_qq_any)
                    return false;
                if constexpr (kProjCb == 19u)
                {
                    return detail::q8FastEligible32(inv.wq.weights) &&
                           detail::q8FastEligible16(inv.wk.weights) &&
                           detail::q8FastEligible16(inv.wv.weights);
                }
                else
                {
                    return detail::q56FastEligible<kProjCb, 32u>(inv.wq.weights) &&
                           detail::q56FastEligible<kProjCb, 16u>(inv.wk.weights) &&
                           detail::q56FastEligible<kProjCb, 16u>(inv.wv.weights);
                }
            }
#else
            (void)lr_val;
            return false;
#endif
        };

        // Phase 0: Pre-append replay, optional absorbed qsa_snapshot_prior, & row_params_out[0..live_rows-1]
        if (cta_id == 0 && inv.d_ring_head != nullptr)
        {
            const int prefix = *inv.d_cached_tokens;
            const int cursor = *inv.d_ring_head;
            const int cap = inv.kv_token_capacity;
            const int origin = (cursor >= prefix) ? (cursor - prefix) : (cursor - prefix + cap);
            const int pos0 = inv.position_ids_device[0];
            if (tid == 0u && inv.replay_out != nullptr)
            {
                if (cursor < 0 || cursor >= cap || prefix < 0 || prefix + live_rows > cap || pos0 < prefix)
                    __trap();
                *inv.replay_out = {prefix, live_rows, pos0 - prefix};
            }
            if (inv.transaction_prior_out != nullptr)
            {
                const int prior_rows = (live_rows > 0) ? (prefix % 4) : 0;
                if (tid < 128u && inv.accepted_partial_in != nullptr)
                {
                    for (int r = 0; r < prior_rows; ++r)
                        inv.transaction_prior_out->partial[r * 128 + tid] = inv.accepted_partial_in[r * 128 + tid];
                }
                if (tid == 0u)
                {
                    inv.transaction_prior_out->replay = {prefix, live_rows, pos0 - prefix};
                    inv.transaction_prior_out->row_capacity = inv.row_capacity;
                    if (inv.prior_traffic_out != nullptr)
                        *inv.prior_traffic_out = {16u, static_cast<std::uint32_t>(prior_rows * 128 * sizeof(float))};
                    if (inv.prior_work_counters.bound())
                    {
                        (void)llaminar2::addNativeCounter64(
                            inv.prior_work_counters.metric(llaminar2::qwen4exp::QwenSparseWorkCounter::PriorHeader), 16u);
                        (void)llaminar2::addNativeCounter64(
                            inv.prior_work_counters.metric(llaminar2::qwen4exp::QwenSparseWorkCounter::PriorPayload),
                            static_cast<std::uint64_t>(prior_rows) * 128u * sizeof(float));
                    }
                }
            }
            if (static_cast<int>(tid) < live_rows && inv.row_params_out != nullptr)
            {
                const int r = static_cast<int>(tid);
                const int pos_r = (inv.tree_meta != nullptr)
                    ? (pos0 + static_cast<int>(inv.tree_meta->logical_depth[r]))
                    : inv.position_ids_device[r];
                inv.row_params_out[r] = {prefix + r + 1, cap, pos_r, 0, origin, cap};
            }
        }

        auto *sb = static_cast<unsigned char *>(inv.scratch);

        // Phase 1: Roofline Block-Major Exact 0-ULP HC Prefix (-1 grid.sync() via fastHCUpReadQ8Fused80!)
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
            auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
            const bool has_quant_inj_p1 = (inv.injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const bool bm_p1 =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                (!kQ4All) && (live_rows >= 2) && (inv.hidden == 2048 || inv.hidden == 2560) && !has_quant_inj_p1 &&
                ((reinterpret_cast<std::uintptr_t>(inv.trunk_out) & 15u) == 0u) &&
                (!inv.has_previous_write ||
                 (((reinterpret_cast<std::uintptr_t>(inv.prev_write_residual) & 15u) == 0u) &&
                  ((reinterpret_cast<std::uintptr_t>(inv.prev_write_block) & 15u) == 0u))) &&
                ((reinterpret_cast<std::uintptr_t>(inv.hc_down.weights.payload) & 15u) == 0u) &&
                ((static_cast<unsigned>(inv.low_rank) & 15u) == 0u);
#else
                false;
#endif
            if constexpr (kCompat)
            {
                grouped_verifier::verifierHCWriteNormQ8(
                    sh.proj, live_rows, inv.hidden, inv.hc_eps,
                    inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                    inv.trunk_out, inv.norm_gain, inv.normalized_out,
                    norm_codes, norm_scales, &inv.hc_down.weights, cta_id, num_ctas);
            }
            else
            {
                detail::fastHCWriteNormQ8(
                    sh, live_rows, inv.row_capacity, bm_p1, inv.hidden, inv.hc_eps,
                    inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                    inv.trunk_out, inv.norm_gain, inv.normalized_out,
                    norm_codes, norm_scales, &inv.hc_down.weights, cta_id, num_ctas);
            }
            grid.sync();

            const bool has_float_inj = (inv.injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                 inv.hc_injection.encoding == WeightEncoding::FP16 ||
                 inv.hc_injection.encoding == WeightEncoding::BF16);
            const bool has_quant_inj = (inv.injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const unsigned inj_tasks = has_float_inj ? 4u : (has_quant_inj ? 1u : 0u);

            const unsigned hd_kb = inv.hc_down.isFloating() ? 0u : static_cast<unsigned>(inv.hc_down.k_partitions);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = (static_cast<unsigned>(inv.local_q_heads) * 256u) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots2 = (inv.fa_gate != nullptr) ? hd_slots1 : 0u;
            const unsigned hd_slots3 = (inv.mixed_out != nullptr)
                ? (static_cast<unsigned>(inv.hidden) / static_cast<unsigned>(inv.low_rank))
                : 0u;
            const bool use_allwarp_hd = (!inv.hc_down.isFloating()) && (inv.hc_down.weights.codebook_id == 19u) &&
                (hd_kb >= 8u) && ((static_cast<unsigned>(inv.low_rank) & 15u) == 0u) &&
                (hd_kb <= hd_slots0 + hd_slots1 + hd_slots2 + hd_slots3) && (num_ctas >= 1);

            if constexpr (kQ4All)
            {
                const unsigned down_tasks = (static_cast<unsigned>(inv.low_rank) + 31u) >> 5;
#pragma unroll 1
                for (unsigned task = static_cast<unsigned>(cta_id); task < inj_tasks + down_tasks; task += static_cast<unsigned>(num_ctas))
                {
                    if (task < inj_tasks)
                    {
                        if (has_float_inj)
                            grouped_verifier::verifierFloatingRowProjection(
                                inv.normalized_out, inv.hc_injection.floating_weights,
                                static_cast<std::uint8_t>(inv.hc_injection.encoding),
                                inv.injection_out, live_rows, 4, inv.hidden * 4, sh.proj,
                                static_cast<int>(task), 4);
                        else
                            grouped_verifier::verifierProjectTile32<19, false, false>(
                                inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                    else
                    {
                        const unsigned tile = task - inj_tasks;
                        grouped_verifier::verifierProjectTile32<5, false, false>(
                            inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                }
            }
            else if constexpr (!kCompat)
            {
                detail::fastPhaseHCDown16ColLdm(
                    inv.hc_down, live_rows, inv.row_capacity, bm_p1, inv.hidden, inv.low_rank,
                    hd_slots0, inv.read_logits_out, inv.Q, hd_slots1, inv.fa_gate, hd_slots2,
                    inv.mixed_out, hd_slots3,
                    has_float_inj, has_quant_inj, inv.normalized_out,
                    inv.hc_injection.floating_weights, static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.injection_out, inv.hc_injection_quant, norm_codes, norm_scales,
                    sh, cta_id, num_ctas);
            }
            else if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownAndInj<true>(
                    inv.hc_down, live_rows, inv.hidden, inv.low_rank,
                    hd_slots0, inv.read_logits_out, inv.Q, hd_slots1,
                    has_float_inj, has_quant_inj, inv.normalized_out,
                    inv.hc_injection.floating_weights, static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.injection_out, inv.hc_injection_quant, norm_codes, norm_scales,
                    sh.proj, cta_id, num_ctas, inv.fa_gate, hd_slots2, inv.mixed_out, hd_slots3);
            }
            else
            {
                const bool down_float = inv.hc_down.isFloating();
                const bool down_q8 = (!down_float) && (inv.hc_down.weights.codebook_id == 19u);
                if (down_float)
                {
                    grouped_verifier::runVerifierFloatProjection(
                        inv.normalized_out, inv.hc_down, inv.hc_down.output, nullptr,
                        live_rows, inv.low_rank, cta_id, num_ctas, sh.norm_256);
                }
                const unsigned down_tasks = down_float ? 0u
                    : (down_q8 ? ((static_cast<unsigned>(inv.low_rank) + 3u) >> 2)
                               : ((static_cast<unsigned>(inv.low_rank) + 31u) >> 5));
#pragma unroll 1
                for (unsigned task = static_cast<unsigned>(cta_id); task < inj_tasks + down_tasks; task += static_cast<unsigned>(num_ctas))
                {
                    if (task < inj_tasks)
                    {
                        if (has_float_inj)
                            grouped_verifier::verifierFloatingRowProjection(
                                inv.normalized_out, inv.hc_injection.floating_weights,
                                static_cast<std::uint8_t>(inv.hc_injection.encoding),
                                inv.injection_out, live_rows, 4, inv.hidden * 4, sh.proj,
                                static_cast<int>(task), 4);
                        else
                            grouped_verifier::verifierProjectTile32Dynamic(
                                inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                    else if (down_q8)
                    {
                        const unsigned tile4 = task - inj_tasks;
                        grouped_verifier::verifierHCDownQ8SubWarp4Col(
                            inv.hc_down, tile4 << 2, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                    else
                    {
                        const unsigned tile = task - inj_tasks;
                        grouped_verifier::verifierProjectTile32Dynamic(inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                }
            }
            grid.sync();

            auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
            auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
            auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
            auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
            if constexpr (kQ4All)
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    live_rows, inv.low_rank, inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            else if constexpr (!kCompat)
            {
                detail::fastHCDownReduce2BufSiluTwoTerm(
                    sh, live_rows, inv.low_rank, hd_kb,
                    hd_slots0, inv.read_logits_out,
                    hd_slots1, inv.Q,
                    hd_slots2, inv.fa_gate,
                    hd_slots3, inv.mixed_out,
                    inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            else if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    live_rows, inv.low_rank, hd_kb, hd_slots0, inv.read_logits_out,
                    hd_slots1, inv.Q, inv.hc_down.output,
                    (retained_prefill::isFloatingWeightEncoding(inv.hc_up_float.encoding) && inv.activated_down_out == nullptr)
                        ? inv.hc_down.output : inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    cta_id, num_ctas, hd_slots2, inv.fa_gate, hd_slots3, inv.mixed_out);
            }
            else if (retained_prefill::isFloatingWeightEncoding(inv.hc_up_float.encoding))
            {
                float *act_down = inv.activated_down_out ? inv.activated_down_out : inv.hc_down.output;
                retained_prefill::phasePrefillHCDownSiluFloatOnly(
                    live_rows, inv.low_rank, inv.hc_down.output, act_down, nullptr, 1, cta_id, num_ctas);
            }
            else
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    live_rows, inv.low_rank, inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            grid.sync();

            if constexpr (!kCompat)
            {
                const bool bm_p2_w = compute_bm_p2(live_rows);
                if constexpr (kHcUpCb == 19u)
                {
                    const bool use_fused_hcup_80 =
                        (live_rows >= 1) && (live_rows <= 16) &&
                        (inv.low_rank == 256 || inv.low_rank == 320) &&
                        (inv.hidden == 2048 || inv.hidden == 2560) &&
                        (inv.hc_up_weights.n == inv.hidden * 4) &&
                        (inv.hc_up_weights.blocks_per_row == (inv.low_rank >> 5)) &&
                        (num_ctas >= (inv.hidden >> 5)) &&
                        ((reinterpret_cast<std::uintptr_t>(inv.hc_up_weights.payload) & 15u) == 0u);
                    if (use_fused_hcup_80)
                    {
                        auto *sb_u = static_cast<unsigned char *>(inv.scratch);
                        detail::fastHCUpReadQ8Fused80(
                            sh, inv.hc_up_weights, live_rows, inv.row_capacity, bm_p2_w,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                            inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                            reinterpret_cast<int8_t *>(sb_u + inv.scratch_off[6]),
                            reinterpret_cast<float *>(sb_u + inv.scratch_off[7]),
                            static_cast<unsigned>(cta_id));
                        grid.sync();
                    }
                    else
                    {
                        grouped_verifier::verifierTwoTermUpQ8Fast(
                            inv.hc_up_weights, live_rows,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                            inv.read_logits_out, sh.proj, cta_id, num_ctas);
                        grid.sync();
                        auto *sb_r = static_cast<unsigned char *>(inv.scratch);
                        detail::fastHCReadNormQ8Exact(
                            live_rows, inv.row_capacity, bm_p2_w, inv.hidden,
                            inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                            reinterpret_cast<int8_t *>(sb_r + inv.scratch_off[6]),
                            reinterpret_cast<float *>(sb_r + inv.scratch_off[7]),
                            cta_id, num_ctas);
                        grid.sync();
                    }
                }
                else
                {
                    const unsigned up_tiles = (static_cast<unsigned>(inv.hidden * 4) + 255u) >> 8;
                    for (unsigned tile = static_cast<unsigned>(cta_id); tile < up_tiles; tile += static_cast<unsigned>(num_ctas))
                        grouped_verifier::verifierTwoTermUpTile256<kHcUpCb>(
                            inv.hc_up_weights, tile << 8, live_rows,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.read_logits_out);
                    grid.sync();
                    auto *sb_r = static_cast<unsigned char *>(inv.scratch);
                    detail::fastHCReadNormQ8Exact(
                        live_rows, inv.row_capacity, bm_p2_w, inv.hidden,
                        inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                        reinterpret_cast<int8_t *>(sb_r + inv.scratch_off[6]),
                        reinterpret_cast<float *>(sb_r + inv.scratch_off[7]),
                        cta_id, num_ctas);
                    grid.sync();
                }
            }
            else
            {
                if (retained_prefill::isFloatingWeightEncoding(inv.hc_up_float.encoding))
                {
                    const float *act_down = inv.activated_down_out ? inv.activated_down_out : inv.hc_down.output;
                    grouped_verifier::runVerifierFloatOperand(
                        act_down, inv.hc_up_float, inv.read_logits_out,
                        live_rows, cta_id, num_ctas, sh.norm_256);
                }
                else if (inv.hc_up_weights.codebook_id == 19u)
                {
                    grouped_verifier::verifierTwoTermUpQ8Fast(
                        inv.hc_up_weights, live_rows,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.read_logits_out, sh.proj, cta_id, num_ctas);
                }
                else
                {
                    const unsigned up_tiles = (static_cast<unsigned>(inv.hidden * 4) + 255u) >> 8;
                    for (unsigned tile = static_cast<unsigned>(cta_id); tile < up_tiles; tile += static_cast<unsigned>(num_ctas))
                        grouped_verifier::verifierTwoTermUpTile256Dynamic(
                            inv.hc_up_weights, tile << 8, live_rows,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.read_logits_out);
                }
                grid.sync();
                auto *mix_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
                auto *mix_scales = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
                grouped_verifier::verifierHCReadNormQ8(
                    sh.proj, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                    false, nullptr, 0.0f, false, nullptr,
                    mix_codes, mix_scales, nullptr, nullptr, cta_id, num_ctas);
                grid.sync();
            }
        }

        int prefix = 0;
        int cursor = 0;
        int cap = 0;
        int base_pos = 0;
        {
            const int lr2 = inv.live_rows ? *inv.live_rows : inv.row_capacity;
            const bool bm_p2 = compute_bm_p2(lr2);

            // Phase 2: Roofline Block-Major Wq(split) + Wk + Wv + Wave-2-hidden Indexer Key || Query
            auto compute_wq_rem = [&](unsigned gd, bool bm_flag) __attribute__((always_inline)) -> unsigned {
                const unsigned wq_n = static_cast<unsigned>(inv.wq.weights.n);
                const unsigned wq_tiles32 = (wq_n + 31u) >> 5;
                const unsigned wq_full_waves = wq_tiles32 / gd;
                const unsigned wq_rem32 = wq_tiles32 - wq_full_waves * gd;
                const bool allow_tail16 = bm_flag
                    ? ((kProjCb == 19u) || (static_cast<unsigned>(inv.wq.k_partitions) >= 9u))
                    : ((kProjCb == 5u) && (static_cast<unsigned>(inv.wq.k_partitions) >= 9u));
                const bool split_tail = (wq_rem32 > 0u) && (wq_rem32 * 2u <= gd) && allow_tail16;
                if (!split_tail) return wq_rem32;
                const unsigned wq_tail16 = (wq_n - ((wq_full_waves * gd) << 5) + 15u) >> 4;
                return wq_tail16 % gd;
            };
            {
                unsigned cta2, gd2;
                asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cta2));
                asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(gd2));

                if constexpr (kCompat)
                {
                    auto *mix_codes  = reinterpret_cast<int8_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[6]);
                    auto *mix_scales = reinterpret_cast<float *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[7]);
                    const bool has_key_quant = (inv.qsa_key_out != nullptr &&
                        inv.qsa_key_float.encoding == WeightEncoding::Absent && inv.qsa_key_quant.weights.n > 0);
                    const bool run_query_q = (inv.qsa_query_out != nullptr) &&
                        (!inv.qsa_query_ranking_only || (*inv.d_cached_tokens + lr2) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
                    const bool has_qry_quant = (run_query_q &&
                        inv.qsa_query_float.encoding == WeightEncoding::Absent && inv.qsa_query_quant.weights.n > 0);
                    const int q_dim_p2 = inv.local_q_heads << 8;
                    const unsigned wq_tiles = inv.wq.isFloating() ? 0u : ((static_cast<unsigned>(inv.wq.weights.n) + 15u) >> 4);
                    const unsigned wk_tiles = inv.wk.isFloating() ? 0u : ((static_cast<unsigned>(inv.wk.weights.n) + 15u) >> 4);
                    const unsigned wv_tiles = inv.wv.isFloating() ? 0u : ((static_cast<unsigned>(inv.wv.weights.n) + 15u) >> 4);
                    const unsigned key_tasks = has_key_quant ? ((static_cast<unsigned>(inv.qsa_key_quant.weights.n) + 15u) >> 4) : 0u;
                    const unsigned qry_tasks = has_qry_quant ? ((static_cast<unsigned>(inv.qsa_query_quant.weights.n) + 15u) >> 4) : 0u;
                    const unsigned qkv_end = wq_tiles + wk_tiles + wv_tiles;
                    const unsigned key_end = qkv_end + key_tasks;
                    const unsigned total_p2 = key_end + qry_tasks;
                    for (unsigned tile = cta2; tile < total_p2; tile += gd2)
                    {
                        if (tile < wq_tiles)
                        {
                            grouped_verifier::verifierTile16Dp4aRow8Dynamic<true>(
                                inv.wq, tile << 4, lr2, mix_codes, mix_scales, sh.proj, inv.Q, inv.fa_gate, q_dim_p2);
                        }
                        else
                        {
                            const VerifierProjection *proj_p = &inv.qsa_query_quant;
                            unsigned local_t = tile - key_end;
                            if (tile < wq_tiles + wk_tiles)
                            {
                                proj_p = &inv.wk;
                                local_t = tile - wq_tiles;
                            }
                            else if (tile < qkv_end)
                            {
                                proj_p = &inv.wv;
                                local_t = tile - wq_tiles - wk_tiles;
                            }
                            else if (tile < key_end)
                            {
                                proj_p = &inv.qsa_key_quant;
                                local_t = tile - qkv_end;
                            }
                            grouped_verifier::verifierTile16Dp4aRow8Dynamic(
                                *proj_p, local_t << 4, lr2, mix_codes, mix_scales, sh.proj);
                        }
                    }
                    if (inv.wq.isFloating())
                    {
                        __syncthreads();
                        const bool split_qg = (inv.Q != nullptr && inv.fa_gate != nullptr);
                        grouped_verifier::runVerifierFloatProjection(
                            inv.mixed_out, inv.wq, split_qg ? inv.Q : inv.wq.output, split_qg ? inv.fa_gate : nullptr,
                            lr2, split_qg ? q_dim_p2 : inv.wq.float_n,
                            static_cast<int>(cta2), static_cast<int>(gd2), sh.norm_256,
                            split_qg ? grouped_verifier::VerifierFloatEpilogue::QSASplitQGate
                                     : grouped_verifier::VerifierFloatEpilogue::DirectStore);
                    }
                    if (inv.wk.isFloating())
                    {
                        __syncthreads();
                        grouped_verifier::runVerifierFloatProjection(
                            inv.mixed_out, inv.wk, inv.wk.output, nullptr,
                            lr2, inv.wk.float_n, static_cast<int>(cta2), static_cast<int>(gd2), sh.norm_256);
                    }
                    if (inv.wv.isFloating())
                    {
                        __syncthreads();
                        grouped_verifier::runVerifierFloatProjection(
                            inv.mixed_out, inv.wv, inv.wv.output, nullptr,
                            lr2, inv.wv.float_n, static_cast<int>(cta2), static_cast<int>(gd2), sh.norm_256);
                    }
                }
                else
                {
                    if constexpr (kProjCb == 19u || kProjCb == 8u || kProjCb == 7u)
                    {
                        if (bm_p2)
                        {
                            // Fast Roofline Path (Block-Major, 1-ahead coalesced uint4, XOR ldmatrix/m16n8k16)
                            {
                                const unsigned wq_n = static_cast<unsigned>(inv.wq.weights.n);
                                const unsigned wq_tiles32 = (wq_n + 31u) >> 5;
                                const unsigned wq_full_waves = wq_tiles32 / gd2;
                                const unsigned wq_rem32 = wq_tiles32 - wq_full_waves * gd2;
                                const bool allow_tail16 =
                                    (kProjCb == 19u) || (static_cast<unsigned>(inv.wq.k_partitions) >= 9u);
                                const bool split_wq_tail16 = (wq_rem32 > 0u) && (wq_rem32 * 2u <= gd2) && allow_tail16;
                                const unsigned wq_t32_count = split_wq_tail16 ? (wq_full_waves * gd2) : wq_tiles32;
#pragma unroll 1
                                for (unsigned tile = cta2; tile < wq_t32_count; tile += gd2)
                                {
                                    if constexpr (kProjCb == 19u)
                                        detail::fastQ8Tile32PrefQSA<true>(inv, tile << 5, lr2, sh);
                                    else
                                        detail::fastQ56Tile32PrefQSA<kProjCb, true>(inv, tile << 5, lr2, sh);
                                    __syncthreads();
                                }
                            }
                            // Pass A2: Trailing 16-col Wq (direct __grid_constant__ inv.wq from c[0x0], 0 copy regs)
                            {
                                unsigned c_t, g_t;
                                asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(c_t));
                                asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(g_t));
                                const unsigned wq_n = static_cast<unsigned>(inv.wq.weights.n);
                                const unsigned wq_tiles32 = (wq_n + 31u) >> 5;
                                const unsigned wq_full_waves = wq_tiles32 / g_t;
                                const unsigned wq_rem32 = wq_tiles32 - wq_full_waves * g_t;
                                const bool allow_tail16 =
                                    (kProjCb == 19u) || (static_cast<unsigned>(inv.wq.k_partitions) >= 9u);
                                if ((wq_rem32 > 0u) && (wq_rem32 * 2u <= g_t) && allow_tail16)
                                {
                                    const unsigned wq_tail_col0 = (wq_full_waves * g_t) << 5;
                                    const unsigned wq_tail16 = (wq_n - wq_tail_col0 + 15u) >> 4;
                                    if (c_t < wq_tail16)
                                    {
                                        const auto *mc = reinterpret_cast<const int8_t *>(
                                            static_cast<const unsigned char *>(inv.scratch) + inv.scratch_off[6]);
                                        const auto *ms = reinterpret_cast<const float *>(
                                            static_cast<const unsigned char *>(inv.scratch) + inv.scratch_off[7]);
                                        if constexpr (kProjCb == 19u)
                                            detail::fastQ8Tile16PrefQSA<true>(
                                                inv.wq, wq_tail_col0 + (c_t << 4), static_cast<unsigned>(inv.row_capacity),
                                                lr2, mc, ms, sh, inv.Q, inv.fa_gate, inv.local_q_heads << 8);
                                        else
                                            detail::fastQ56Tile16Kb16QSA<kProjCb, true>(
                                                inv.wq, wq_tail_col0 + (c_t << 4), static_cast<unsigned>(inv.row_capacity),
                                                lr2, mc, ms, sh, inv.Q, inv.fa_gate, inv.local_q_heads << 8);
                                        __syncthreads();
                                    }
                                }
                            }
                            // Pass B: Shifted 16-col Wk + Wv (direct c[0x0] members; quant indexer uses !bm_p2)
                            {
                                unsigned c_b, g_b;
                                asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(c_b));
                                asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(g_b));
                                const unsigned wq_rem_ctas = compute_wq_rem(g_b, bm_p2);
                                const unsigned cta_b = (c_b + g_b - wq_rem_ctas) % g_b;
                                const unsigned wk_tiles = (static_cast<unsigned>(inv.wk.weights.n) + 15u) >> 4;
                                const unsigned wv_tiles = (static_cast<unsigned>(inv.wv.weights.n) + 15u) >> 4;
                                const unsigned kv_end = wk_tiles + wv_tiles;
                                const auto *mc = reinterpret_cast<const int8_t *>(
                                    static_cast<const unsigned char *>(inv.scratch) + inv.scratch_off[6]);
                                const auto *ms = reinterpret_cast<const float *>(
                                    static_cast<const unsigned char *>(inv.scratch) + inv.scratch_off[7]);
                                auto run_fast_b = [&](const VerifierProjection &p_ref, unsigned col_b) __attribute__((always_inline)) {
                                    if constexpr (kProjCb == 19u)
                                        detail::fastQ8Tile16PrefQSA<false>(
                                            p_ref, col_b, static_cast<unsigned>(inv.row_capacity), lr2, mc, ms, sh);
                                    else
                                        detail::fastQ56Tile16Kb16QSA<kProjCb, false>(
                                            p_ref, col_b, static_cast<unsigned>(inv.row_capacity), lr2, mc, ms, sh);
                                };
#pragma unroll 1
                                for (unsigned tile = cta_b; tile < kv_end; tile += g_b)
                                {
                                    if (tile < wk_tiles) run_fast_b(inv.wk, tile << 4);
                                    else run_fast_b(inv.wv, (tile - wk_tiles) << 4);
                                    __syncthreads();
                                }
                            }
                        }
                        else
                        {
                            // Exact row-major path (M=1, unaligned test, or quantized indexer)
                            auto *mc = reinterpret_cast<int8_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[6]);
                            auto *ms = reinterpret_cast<float *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[7]);
                            const unsigned wq_n = static_cast<unsigned>(inv.wq.weights.n);
                            const unsigned wq_tiles32 = (wq_n + 31u) >> 5;
#pragma unroll 1
                            for (unsigned tile = cta2; tile < wq_tiles32; tile += gd2)
                            {
                                grouped_verifier::verifierDenseTile32LdmTmma<kProjCb, true>(
                                    inv.wq, tile << 5, lr2, mc, ms, sh.proj, inv.Q, inv.fa_gate, inv.local_q_heads << 8);
                                __syncthreads();
                            }
                            const unsigned wq_rem_ctas = wq_tiles32 % gd2;
                            const unsigned cta_b = (cta2 + gd2 - wq_rem_ctas) % gd2;
                            const unsigned wk_tiles = (static_cast<unsigned>(inv.wk.weights.n) + 15u) >> 4;
                            const unsigned wv_tiles = (static_cast<unsigned>(inv.wv.weights.n) + 15u) >> 4;
                            const bool has_kq = (inv.qsa_key_out != nullptr &&
                                inv.qsa_key_float.encoding == WeightEncoding::Absent && inv.qsa_key_quant.weights.n > 0);
                            const bool run_qq = (inv.qsa_query_out != nullptr) &&
                                (!inv.qsa_query_ranking_only || (*inv.d_cached_tokens + lr2) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
                            const bool has_qq = (run_qq &&
                                inv.qsa_query_float.encoding == WeightEncoding::Absent && inv.qsa_query_quant.weights.n > 0);
                            const unsigned kv_end = wk_tiles + wv_tiles;
                            const unsigned key_end = kv_end + (has_kq ? ((static_cast<unsigned>(inv.qsa_key_quant.weights.n) + 15u) >> 4) : 0u);
                            const unsigned tot_b = key_end + (has_qq ? ((static_cast<unsigned>(inv.qsa_query_quant.weights.n) + 15u) >> 4) : 0u);
                            auto run_rm_idx = [&](const VerifierProjection &p_ref, unsigned col_b) __attribute__((always_inline)) {
                                if (p_ref.weights.codebook_id == kProjCb)
                                    grouped_verifier::verifierDenseTile16Kb16LdmTmma<kProjCb, false>(
                                        p_ref, col_b, lr2, mc, ms, sh.proj);
                                else if constexpr (kProjCb != 19u)
                                {
                                    if (p_ref.weights.codebook_id == 19u)
                                        grouped_verifier::verifierDenseTile16Kb16LdmTmma<19u, false>(
                                            p_ref, col_b, lr2, mc, ms, sh.proj);
                                    else
                                        __trap();
                                }
                                else
                                    __trap();
                            };
#pragma unroll 1
                            for (unsigned tile = cta_b; tile < tot_b; tile += gd2)
                            {
                                const VerifierProjection *p_ref = &inv.qsa_query_quant;
                                unsigned col_b = (tile - key_end) << 4;
                                if (tile < wk_tiles)
                                {
                                    p_ref = &inv.wk;
                                    col_b = tile << 4;
                                }
                                else if (tile < kv_end)
                                {
                                    p_ref = &inv.wv;
                                    col_b = (tile - wk_tiles) << 4;
                                }
                                else if (tile < key_end)
                                {
                                    p_ref = &inv.qsa_key_quant;
                                    col_b = (tile - kv_end) << 4;
                                }
                                run_rm_idx(*p_ref, col_b);
                                __syncthreads();
                            }
                        }
                    }
                    else
                    {
                        // Q4Fast (kProjCb == 5u): row-major verifierDenseTile32 + verifierDenseTile16 (direct c[0x0])
                        auto *mc = reinterpret_cast<int8_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[6]);
                        auto *ms = reinterpret_cast<float *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[7]);
                        const unsigned wq_n = static_cast<unsigned>(inv.wq.weights.n);
                        const unsigned wq_tiles32 = (wq_n + 31u) >> 5;
                        const unsigned wq_full_waves = wq_tiles32 / gd2;
                        const unsigned wq_rem32 = wq_tiles32 - wq_full_waves * gd2;
                        const bool split_wq_tail16 =
                            (wq_rem32 > 0u) && (wq_rem32 * 2u <= gd2) && (static_cast<unsigned>(inv.wq.k_partitions) >= 9u);
                        const unsigned wq_t32_count = split_wq_tail16 ? (wq_full_waves * gd2) : wq_tiles32;
#pragma unroll 1
                        for (unsigned tile = cta2; tile < wq_t32_count; tile += gd2)
                        {
                            grouped_verifier::verifierDenseTile32LdmTmma<kProjCb, true>(
                                inv.wq, tile << 5, lr2, mc, ms, sh.proj, inv.Q, inv.fa_gate, inv.local_q_heads << 8);
                            __syncthreads();
                        }
                        if (split_wq_tail16)
                        {
                            const unsigned wq_tail_col0 = (wq_full_waves * gd2) << 5;
                            const unsigned wq_tail16 = (wq_n - wq_tail_col0 + 15u) >> 4;
                            if (cta2 < wq_tail16)
                            {
                                grouped_verifier::verifierDenseTile16Kb16LdmTmma<kProjCb, true>(
                                    inv.wq, wq_tail_col0 + (cta2 << 4), lr2, mc, ms, sh.proj,
                                    inv.Q, inv.fa_gate, inv.local_q_heads << 8);
                                __syncthreads();
                            }
                        }
                        const unsigned wq_rem_ctas = compute_wq_rem(gd2, bm_p2);
                        const unsigned cta_b = (cta2 + gd2 - wq_rem_ctas) % gd2;
                        const unsigned wk_tiles = (static_cast<unsigned>(inv.wk.weights.n) + 15u) >> 4;
                        const unsigned wv_tiles = (static_cast<unsigned>(inv.wv.weights.n) + 15u) >> 4;
                        const bool has_kq = (inv.qsa_key_out != nullptr &&
                            inv.qsa_key_float.encoding == WeightEncoding::Absent && inv.qsa_key_quant.weights.n > 0);
                        const bool run_qq = (inv.qsa_query_out != nullptr) &&
                            (!inv.qsa_query_ranking_only || (*inv.d_cached_tokens + lr2) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
                        const bool has_qq = (run_qq &&
                            inv.qsa_query_float.encoding == WeightEncoding::Absent && inv.qsa_query_quant.weights.n > 0);
                        const unsigned kv_end = wk_tiles + wv_tiles;
                        const unsigned key_end = kv_end + (has_kq ? ((static_cast<unsigned>(inv.qsa_key_quant.weights.n) + 15u) >> 4) : 0u);
                        const unsigned tot_b = key_end + (has_qq ? ((static_cast<unsigned>(inv.qsa_query_quant.weights.n) + 15u) >> 4) : 0u);
                        auto run_q4_b = [&](const VerifierProjection &p_ref, unsigned col_b) __attribute__((always_inline)) {
                            if (p_ref.weights.codebook_id == kProjCb)
                                grouped_verifier::verifierDenseTile16Kb16LdmTmma<kProjCb, false>(
                                    p_ref, col_b, lr2, mc, ms, sh.proj);
                            else if (p_ref.weights.codebook_id == 19u)
                                grouped_verifier::verifierDenseTile16Kb16LdmTmma<19u, false>(
                                    p_ref, col_b, lr2, mc, ms, sh.proj);
                            else
                                __trap();
                        };
#pragma unroll 1
                        for (unsigned tile = cta_b; tile < tot_b; tile += gd2)
                        {
                            if (tile < wk_tiles) run_q4_b(inv.wk, tile << 4);
                            else if (tile < kv_end) run_q4_b(inv.wv, (tile - wk_tiles) << 4);
                            else if (tile < key_end) run_q4_b(inv.qsa_key_quant, (tile - kv_end) << 4);
                            else run_q4_b(inv.qsa_query_quant, (tile - key_end) << 4);
                            __syncthreads();
                        }
                    }
                }
            }
            // Roofline concurrent 4-col Indexer Key || Query on the remaining Wave-2 CTAs
            const int lr_f = (inv.live_rows ? *inv.live_rows : inv.row_capacity);
            const bool has_key_float = (inv.qsa_key_out != nullptr && inv.qsa_key_float.encoding != WeightEncoding::Absent);
            const bool run_query_f = (inv.qsa_query_out != nullptr) &&
                (!inv.qsa_query_ranking_only || (*inv.d_cached_tokens + lr_f) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
            const bool has_qry_float = (run_query_f && inv.qsa_query_float.encoding != WeightEncoding::Absent);
            if (has_key_float || has_qry_float)
            {
                unsigned cta_u, nc_u;
                asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cta_u));
                asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(nc_u));
                const int nc_f = static_cast<int>(nc_u);
                const unsigned kv_t16 =
                    ((static_cast<unsigned>(inv.wk.weights.n) + 15u) >> 4) +
                    ((static_cast<unsigned>(inv.wv.weights.n) + 15u) >> 4);
                const unsigned wq_rem_f = kCompat
                    ? (((static_cast<unsigned>(inv.wq.weights.n) + 15u) >> 4) % nc_u)
                    : compute_wq_rem(nc_u, compute_bm_p2(lr_f));
                const unsigned p2_rem = (wq_rem_f + kv_t16) % nc_u;
                const int adj_cta = static_cast<int>((cta_u + nc_u - p2_rem) % nc_u);
                const int free_wave_ctas = (p2_rem > 0u) ? (nc_f - static_cast<int>(p2_rem)) : nc_f;
                const int key_need = has_key_float
                    ? ((lr_f >= 4 && (inv.qsa_key_float.n & 3) == 0)
                        ? (inv.qsa_key_float.n >> 2)
                        : max(1, (inv.qsa_key_float.n + 7) >> 3))
                    : 0;
                const int qry_need = has_qry_float
                    ? ((lr_f >= 4 && (inv.qsa_query_float.n & 3) == 0)
                        ? (inv.qsa_query_float.n >> 2)
                        : max(1, (inv.qsa_query_float.n + 7) >> 3))
                    : 0;
                const auto enc_k = static_cast<std::uint8_t>(inv.qsa_key_float.encoding);
                const bool use_kf2 = (!kCompat) && has_key_float && !has_qry_float && (lr_f >= 4) &&
                    ((inv.hidden & 3) == 0) && ((inv.qsa_key_float.n & 1) == 0) &&
                    (enc_k == 2u || enc_k == 3u || enc_k == 4u) &&
                    (free_wave_ctas >= (inv.qsa_key_float.n >> 1));
                if (use_kf2)
                {
                    const int n2 = inv.qsa_key_float.n >> 1;
                    if (adj_cta < n2)
                    {
                        detail::fastFloatRouterProjection2Col(
                            inv.mixed_out, inv.qsa_key_float.floating_weights, enc_k,
                            inv.qsa_key_out, lr_f, inv.qsa_key_float.n, inv.hidden, adj_cta, n2);
                    }
                }
                else
                {
                const int total_need = key_need + qry_need;
                const bool split_kq = (has_key_float && has_qry_float && nc_f >= 2);
                const int key_cap = (!has_qry_float && free_wave_ctas >= 16) ? free_wave_ctas : nc_f;
                const int key_ctas = split_kq
                    ? ((total_need <= nc_f) ? key_need : max(1, (nc_f * key_need) / total_need))
                    : (has_key_float ? min(key_cap, key_need) : 0);
                const int qry_ctas = split_kq
                    ? ((total_need <= nc_f) ? qry_need : (nc_f - key_ctas))
                    : (has_qry_float ? min(nc_f, qry_need) : 0);
                const int n_passes = split_kq ? 1 : 2;
#pragma unroll 1
                for (int fp = 0; fp < n_passes; ++fp)
                {
                    const bool is_q = split_kq ? (adj_cta >= key_ctas) : (fp == 1);
                    if (split_kq)
                    {
                        if (adj_cta >= key_ctas + qry_ctas) continue;
                    }
                    else
                    {
                        if (!(is_q ? has_qry_float : has_key_float)) continue;
                        if (adj_cta >= (is_q ? qry_ctas : key_ctas)) continue;
                    }
                    const auto &f_desc = is_q ? inv.qsa_query_float : inv.qsa_key_float;
                    float *f_out = is_q ? inv.qsa_query_out : inv.qsa_key_out;
                    const int eff_cta = (split_kq && is_q) ? (adj_cta - key_ctas) : adj_cta;
                    const int eff_nc  = is_q ? qry_ctas : key_ctas;
                    grouped_verifier::verifierFloatRouterProjection4Col<false>(
                        inv.mixed_out, f_desc.floating_weights,
                        static_cast<std::uint8_t>(f_desc.encoding),
                        f_out, lr_f, f_desc.n, inv.hidden, eff_cta, eff_nc);
                }
                }
            }
            // Hoist read-only KV ring scalars BEFORE Phase 2 grid.sync() to eliminate Phase 3's extra grid.sync()!
            prefix = inv.d_cached_tokens ? *inv.d_cached_tokens : 0;
            cursor = inv.d_ring_head ? *inv.d_ring_head : 0;
            cap = inv.kv_token_capacity;
            base_pos = inv.position_ids_device[0];
            grid.sync();
        }

        // Phase 3: Per-(row, head) Q/K RMSNorm + 64-dim RoPE (chain or tree logical_depth) + FP16 KV append
        {
            unsigned tid3, cta3_u, nc3_u;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid3));
            asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cta3_u));
            asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(nc3_u));
            const int cta3 = static_cast<int>(cta3_u);
            const int nc3 = static_cast<int>(nc3_u);
            const int lr3 = inv.live_rows ? *inv.live_rows : inv.row_capacity;
            const int n_q = inv.local_q_heads;
            const int n_kv = inv.local_kv_heads;
            const int heads_per_row = n_q + n_kv;
            const int total_tasks = lr3 * heads_per_row;
            const int rotary_dim = inv.rotary_dim;
            const int half_rotary = rotary_dim >> 1;

            if (cta3 == 0 && tid3 == 0u && inv.d_ring_head != nullptr)
            {
                *inv.d_ring_head = (cursor + lr3) % cap;
                const int next_cached = prefix + lr3;
                *inv.d_cached_tokens = (next_cached > cap) ? cap : next_cached;
            }

            const int q_dim = inv.local_q_heads << 8;
            const int kv_dim = inv.local_kv_heads << 8;
            for (int task = cta3; task < total_tasks; task += nc3)
            {
                const int r = task / heads_per_row;
                const int h = task - r * heads_per_row;
                const int pos_r = (inv.tree_meta != nullptr)
                    ? (base_pos + static_cast<int>(inv.tree_meta->logical_depth[r]))
                    : inv.position_ids_device[r];

                if (static_cast<int>(tid3) < half_rotary)
                {
                    const float exponent = (2.0f * static_cast<float>(tid3)) / static_cast<float>(rotary_dim);
                    const float inv_freq = expf(inv.rope_neg_log_theta * exponent);
                    __sincosf(static_cast<float>(pos_r) * inv_freq, &sh.post.s_sin[tid3], &sh.post.s_cos[tid3]);
                }
                __syncthreads();

                if (h < n_q)
                {
                    float *q_head = inv.Q + static_cast<std::size_t>(r) * q_dim + h * 256;
                    float val = q_head[tid3];
                    if (inv.q_norm_gamma != nullptr)
                        val = detail::verifierHeadRMSNorm256(val, inv.q_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                    sh.post.vals[tid3] = val;
                    __syncthreads();
                    float out = val;
                    if (static_cast<int>(tid3) < half_rotary)
                        out = sh.post.vals[tid3] * sh.post.s_cos[tid3] -
                              sh.post.vals[tid3 + half_rotary] * sh.post.s_sin[tid3];
                    else if (static_cast<int>(tid3) < rotary_dim)
                    {
                        const int p = static_cast<int>(tid3) - half_rotary;
                        out = sh.post.vals[p] * sh.post.s_sin[p] + sh.post.vals[tid3] * sh.post.s_cos[p];
                    }
                    q_head[tid3] = out;
                    __syncthreads();
                }
                else
                {
                    const int kv_h = h - n_q;
                    float *k_head = inv.wk.output + static_cast<std::size_t>(r) * kv_dim + kv_h * 256;
                    const float *v_head = inv.wv.output + static_cast<std::size_t>(r) * kv_dim + kv_h * 256;
                    float kval = k_head[tid3];
                    const float vval = v_head[tid3];
                    if (inv.k_norm_gamma != nullptr)
                        kval = detail::verifierHeadRMSNorm256(kval, inv.k_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                    if (!inv.skip_k_rope)
                    {
                        sh.post.vals[tid3] = kval;
                        __syncthreads();
                        if (static_cast<int>(tid3) < half_rotary)
                            kval = sh.post.vals[tid3] * sh.post.s_cos[tid3] -
                                   sh.post.vals[tid3 + half_rotary] * sh.post.s_sin[tid3];
                        else if (static_cast<int>(tid3) < rotary_dim)
                        {
                            const int p = static_cast<int>(tid3) - half_rotary;
                            kval = sh.post.vals[p] * sh.post.s_sin[p] + sh.post.vals[tid3] * sh.post.s_cos[p];
                        }
                        __syncthreads();
                    }
                    k_head[tid3] = kval;
                    if (inv.kv_keys_data != nullptr)
                    {
                    const int phys = (cursor + r) % cap;
                    const std::size_t byte_off =
                        static_cast<std::size_t>(phys) * inv.kv_token_stride_bytes +
                        static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
                    if (inv.kv_is_q8_1)
                    {
#pragma unroll 1
                        for (int is_v = 0; is_v < 2; ++is_v)
                        {
                            const float kv_val = is_v ? vval : kval;
                            const auto basis = is_v ? inv.kv_v_hadamard_basis : inv.kv_k_hadamard_basis;
                            const int rdim = is_v ? 0 : rotary_dim;
                            const float rot = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                                kv_val, sh.post.vals, static_cast<int>(tid3), 256, basis, rdim);
                            auto *dst = reinterpret_cast<Q8_1Block *>(
                                static_cast<unsigned char *>(is_v ? inv.kv_values_data : inv.kv_keys_data) + byte_off);
                            llaminar2::kv_hadamard::quantizeWarp32ToQ81Block(
                                rot, dst + (tid3 >> 5), static_cast<int>(tid3 & 31u));
                        }
                    }
                    else
                    {
                        auto *k_dst = reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_keys_data) + byte_off);
                        auto *v_dst = reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_values_data) + byte_off);
                        k_dst[tid3] = __float2half_rn(kval);
                        v_dst[tid3] = __float2half_rn(vval);
                    }
                    }
                }
            }
        }
    }

    /** @brief Persistent cooperative M = 1..16 QSA Post-Attention Verifier megakernel (1 launch/layer). */
    template <VerifierQSACodebookMode Mode>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    __global__ __launch_bounds__(
        256,
        (Mode == VerifierQSACodebookMode::GeneralCompat || Mode == VerifierQSACodebookMode::Q8Only) ? 1 : 2)
#else
    __global__ __launch_bounds__(
        256,
        Mode == VerifierQSACodebookMode::GeneralCompat ? 1 : (Mode == VerifierQSACodebookMode::Q8Only ? 2 : 3))
#endif
    void cudaGroupedVerifierQSAPostKernel(const __grid_constant__ GroupedVerifierQSAPostInvocation inv)
    {
        constexpr bool kCompat = (Mode == VerifierQSACodebookMode::GeneralCompat);
        constexpr uint8_t kWoCb =
            (Mode == VerifierQSACodebookMode::Q8Only) ? 19u :
            (Mode == VerifierQSACodebookMode::Q6Fast) ? 8u :
            (Mode == VerifierQSACodebookMode::Q5Fast) ? 7u : 5u;

        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ detail::VerifierQSAShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *q8_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
        auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);

        bool bm_post = false;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (!kCompat)
        {
            if constexpr (kWoCb == 19u)
                bm_post = (live_rows >= 2) && detail::q8FastEligible16(inv.wo.weights);
            else if constexpr (kWoCb == 8u || kWoCb == 7u)
                bm_post = (live_rows >= 2) && detail::q56FastEligible<kWoCb, 16u>(inv.wo.weights);
        }
#endif

        // Phase 1: Exact fixed-order attention partial fold + sigmoid fa_gate + inline block-major SingleQ8
        {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const int n_q = inv.local_q_heads;
        const int feature_dim = n_q * 256;
        const int blocks_per_row = feature_dim / 32;
        const int parts = inv.attention_parts;
        const int total_rh = live_rows * n_q;

        // Single-wave 2-head/CTA fold when total_rh > num_ctas (e.g. M=16: 256 tasks -> 128 CTAs in 1 wave!)
        // + 4x-unrolled __ldg cold-L2 hiding on BOTH 2-head and 1-head paths (no Wo prefetch stall before grid.sync!).
        if (total_rh > num_ctas && inv.gpu_partials != nullptr &&
            inv.v_hadamard_basis == llaminar2::kv_hadamard::KVHadamardBasis::None)
        {
            const int half_cta = static_cast<int>(tid >> 7); // 0 or 1
            const unsigned h_tid = tid & 127u;               // 0..127 (handles dims h_tid and h_tid+128)
            const unsigned h_warp = warp & 3u;               // 0..3
            const int pairs = (total_rh + 1) >> 1;
            for (int pair_idx = cta_id; pair_idx < pairs; pair_idx += num_ctas)
            {
                const int task = pair_idx * 2 + half_cta;
                const bool valid_t = (task < total_rh);
                int r = 0, h = 0, fold_parts = 8;
                const llaminar2::qwen4exp::QwenSparseAttentionPartial *pbase = nullptr;
                if (valid_t)
                {
                    r = task / n_q;
                    h = task - r * n_q;
                    pbase = inv.gpu_partials + (static_cast<std::size_t>(r) * n_q + h) * parts;
                    if (parts == 33)
                    {
                        const int selected = inv.selected_count ? inv.selected_count[r] : 0;
                        if (selected <= 8 * 64) fold_parts = 8;
                        else if (selected <= 12 * 64) fold_parts = 12;
                        else if (selected <= 16 * 64) fold_parts = 16;
                        else if (selected <= 32 * 64) fold_parts = 32;
                        else fold_parts = 33;
                    }
                    if (static_cast<int>(h_tid) < fold_parts)
                    {
                        sh.post.vals[half_cta * 72 + h_tid] = pbase[h_tid].maximum;
                        sh.post.vals[half_cta * 72 + 36 + h_tid] = pbase[h_tid].denominator;
                    }
                }
                __syncthreads();
                if (valid_t)
                {
                    const float *m_s = &sh.post.vals[half_cta * 72];
                    const float *d_s = &sh.post.vals[half_cta * 72 + 36];
                    float max_val = -INFINITY;
#pragma unroll 1
                    for (int p = 0; p < fold_parts; ++p)
                        max_val = fmaxf(max_val, m_s[p]);
                    float denom = 0.0f, num0 = 0.0f, num1 = 0.0f;
                    int p = 0;
#pragma unroll 1
                    for (; p + 1 < fold_parts; p += 2)
                    {
                        const float pd0 = d_s[p + 0], pd1 = d_s[p + 1];
                        const float w00 = (pd0 == 0.0f) ? 0.0f : __ldg(&pbase[p + 0].weighted[h_tid]);
                        const float w10 = (pd0 == 0.0f) ? 0.0f : __ldg(&pbase[p + 0].weighted[h_tid + 128u]);
                        const float w01 = (pd1 == 0.0f) ? 0.0f : __ldg(&pbase[p + 1].weighted[h_tid]);
                        const float w11 = (pd1 == 0.0f) ? 0.0f : __ldg(&pbase[p + 1].weighted[h_tid + 128u]);
                        const float sc0 = (pd0 == 0.0f) ? 0.0f : expf(m_s[p + 0] - max_val);
                        const float sc1 = (pd1 == 0.0f) ? 0.0f : expf(m_s[p + 1] - max_val);
                        denom = fmaf(pd0, sc0, denom); num0 = fmaf(w00, sc0, num0); num1 = fmaf(w10, sc0, num1);
                        denom = fmaf(pd1, sc1, denom); num0 = fmaf(w01, sc1, num0); num1 = fmaf(w11, sc1, num1);
                    }
#pragma unroll 1
                    for (; p < fold_parts; ++p)
                    {
                        const float pm = m_s[p];
                        const float pd = d_s[p];
                        const float sc = (pd == 0.0f) ? 0.0f : expf(pm - max_val);
                        const float w0 = (pd == 0.0f) ? 0.0f : __ldg(&pbase[p].weighted[h_tid]);
                        const float w1 = (pd == 0.0f) ? 0.0f : __ldg(&pbase[p].weighted[h_tid + 128u]);
                        denom = fmaf(pd, sc, denom);
                        num0 = fmaf(w0, sc, num0);
                        num1 = fmaf(w1, sc, num1);
                    }
                    if (fold_parts < parts) { num0 = fmaf(0.0f, 0.0f, num0); num1 = fmaf(0.0f, 0.0f, num1); }
                    if (fold_parts + 1 < parts) { num0 = fmaf(0.0f, 0.0f, num0); num1 = fmaf(0.0f, 0.0f, num1); }
                    if (h_tid == 0u && inv.observations != nullptr)
                    {
                        llaminar2::qwen4exp::QwenSparseAttentionObservation obs{};
#pragma unroll 1
                        for (int p_obs = 0; p_obs < fold_parts; ++p_obs)
                        {
                            obs.key_elements += pbase[p_obs].key_elements;
                            obs.value_elements += pbase[p_obs].value_elements;
                        }
                        obs.selected_tokens = inv.selected_count ? inv.selected_count[r] : 0;
                        inv.observations[static_cast<std::size_t>(r) * n_q + h] = obs;
                    }
                    if (!(isfinite(denom) && denom > 0.0f))
                        __trap();
                    const std::size_t off0 = static_cast<std::size_t>(r) * feature_dim + h * 256u + h_tid;
                    const float g0 = (1.0f / (1.0f + expf(-__ldg(inv.fa_gate + off0)))) * (num0 / denom);
                    const float g1 = (1.0f / (1.0f + expf(-__ldg(inv.fa_gate + off0 + 128u)))) * (num1 / denom);
                    detail::stGlobalCsF32(inv.attn_output + off0, g0);
                    detail::stGlobalCsF32(inv.attn_output + off0 + 128u, g1);

                    const std::size_t lb0 = static_cast<std::size_t>(h) * 8u + h_warp;
                    const std::size_t qb0 = bm_post
                        ? (lb0 * static_cast<unsigned>(inv.row_capacity) + static_cast<unsigned>(r))
                        : (static_cast<std::size_t>(r) * blocks_per_row + lb0);
                    grouped_verifier::verifierQuantizeBlock32(g0, q8_codes + qb0 * 32u, q8_scales + qb0, lane);

                    const std::size_t lb1 = lb0 + 4u;
                    const std::size_t qb1 = bm_post
                        ? (lb1 * static_cast<unsigned>(inv.row_capacity) + static_cast<unsigned>(r))
                        : (static_cast<std::size_t>(r) * blocks_per_row + lb1);
                    grouped_verifier::verifierQuantizeBlock32(g1, q8_codes + qb1 * 32u, q8_scales + qb1, lane);
                }
                if (pair_idx + num_ctas < pairs)
                    __syncthreads();
            }
        }
        else
        {
            for (int task = cta_id; task < total_rh; task += num_ctas)
            {
                const int r = task / n_q;
                const int h = task - r * n_q;
                const std::size_t off = static_cast<std::size_t>(r) * feature_dim + h * 256u + tid;
                float attn_val = 0.0f;
                if (inv.gpu_partials != nullptr)
                {
                    const auto *pbase = inv.gpu_partials + (static_cast<std::size_t>(r) * n_q + h) * parts;

                    // Exact live prefix partition count matching cudaQwenSparseFP16TilesOnly / CUDARetainedQSA.cu!
                    int fold_parts = 8;
                    if (parts == 33)
                    {
                        const int selected = inv.selected_count ? inv.selected_count[r] : 0;
                        if (selected <= 8 * 64)
                            fold_parts = 8;
                        else if (selected <= 12 * 64)
                            fold_parts = 12;
                        else if (selected <= 16 * 64)
                            fold_parts = 16;
                        else if (selected <= 32 * 64)
                            fold_parts = 32;
                        else
                            fold_parts = 33;
                    }

                    if (static_cast<int>(tid) < fold_parts)
                    {
                        sh.post.vals[tid] = pbase[tid].maximum;
                        sh.post.vals[33u + tid] = pbase[tid].denominator;
                    }
                    __syncthreads();

                    float max_val = -INFINITY;
#pragma unroll 1
                    for (int p = 0; p < fold_parts; ++p)
                        max_val = fmaxf(max_val, sh.post.vals[p]);

                    float denom = 0.0f;
                    float num = 0.0f;
                    int p = 0;
#pragma unroll 1
                    for (; p + 3 < fold_parts; p += 4)
                    {
                        const float pd0 = sh.post.vals[33 + p + 0];
                        const float pd1 = sh.post.vals[33 + p + 1];
                        const float pd2 = sh.post.vals[33 + p + 2];
                        const float pd3 = sh.post.vals[33 + p + 3];
                        const float w0 = (pd0 == 0.0f) ? 0.0f : __ldg(&pbase[p + 0].weighted[tid]);
                        const float w1 = (pd1 == 0.0f) ? 0.0f : __ldg(&pbase[p + 1].weighted[tid]);
                        const float w2 = (pd2 == 0.0f) ? 0.0f : __ldg(&pbase[p + 2].weighted[tid]);
                        const float w3 = (pd3 == 0.0f) ? 0.0f : __ldg(&pbase[p + 3].weighted[tid]);
                        {
                            const float sc = (pd0 == 0.0f) ? 0.0f : expf(sh.post.vals[p + 0] - max_val);
                            denom = fmaf(pd0, sc, denom); num = fmaf(w0, sc, num);
                        }
                        {
                            const float sc = (pd1 == 0.0f) ? 0.0f : expf(sh.post.vals[p + 1] - max_val);
                            denom = fmaf(pd1, sc, denom); num = fmaf(w1, sc, num);
                        }
                        {
                            const float sc = (pd2 == 0.0f) ? 0.0f : expf(sh.post.vals[p + 2] - max_val);
                            denom = fmaf(pd2, sc, denom); num = fmaf(w2, sc, num);
                        }
                        {
                            const float sc = (pd3 == 0.0f) ? 0.0f : expf(sh.post.vals[p + 3] - max_val);
                            denom = fmaf(pd3, sc, denom); num = fmaf(w3, sc, num);
                        }
                    }
#pragma unroll 1
                    for (; p < fold_parts; ++p)
                    {
                        const float pm = sh.post.vals[p];
                        const float pd = sh.post.vals[33 + p];
                        const float sc = (pd == 0.0f) ? 0.0f : expf(pm - max_val);
                        const float weighted = (pd == 0.0f) ? 0.0f : __ldg(&pbase[p].weighted[tid]);
                        denom = fmaf(pd, sc, denom);
                        num = fmaf(weighted, sc, num);
                    }
                    if (fold_parts < parts)
                        num = fmaf(0.0f, 0.0f, num);
                    if (fold_parts + 1 < parts)
                        num = fmaf(0.0f, 0.0f, num);
                    if (tid == 0u && inv.observations != nullptr)
                    {
                        llaminar2::qwen4exp::QwenSparseAttentionObservation obs{};
#pragma unroll 1
                        for (int p_obs = 0; p_obs < fold_parts; ++p_obs)
                        {
                            obs.key_elements += pbase[p_obs].key_elements;
                            obs.value_elements += pbase[p_obs].value_elements;
                        }
                        obs.selected_tokens = inv.selected_count ? inv.selected_count[r] : 0;
                        inv.observations[static_cast<std::size_t>(r) * n_q + h] = obs;
                    }
                    if (!(isfinite(denom) && denom > 0.0f))
                        __trap();
                    attn_val = num / denom;
                    if (inv.v_hadamard_basis != llaminar2::kv_hadamard::KVHadamardBasis::None)
                    {
                        __syncthreads();
                        attn_val = llaminar2::kv_hadamard::applyInverseHadamardBlockCoop(
                            attn_val, sh.post.vals, static_cast<int>(tid), 256,
                            inv.v_hadamard_basis, 0);
                    }
                    if (task + num_ctas < total_rh)
                        __syncthreads();
                }
                else
                {
                    attn_val = inv.attn_output[off];
                }
                const float gate = 1.0f / (1.0f + expf(-__ldg(inv.fa_gate + off)));
                const float gated = gate * attn_val;
                detail::stGlobalCsF32(inv.attn_output + off, gated);

                const std::size_t lb_idx = static_cast<std::size_t>(h) * 8u + warp;
                const std::size_t q_blk = bm_post
                    ? (lb_idx * static_cast<unsigned>(inv.row_capacity) + static_cast<unsigned>(r))
                    : (static_cast<std::size_t>(r) * blocks_per_row + lb_idx);
                grouped_verifier::verifierQuantizeBlock32(
                    gated, q8_codes + q_blk * 32u, q8_scales + q_blk, lane);
            }
        }
        }
        grid.sync();

        // Phase 2: Roofline 1-wave 16-col Wo -> attn_proj (160 tiles16 = 1.000 wave, 0-ULP!)
        const unsigned wo_tiles = inv.wo.isFloating() ? 0u : ((static_cast<unsigned>(inv.wo.weights.n) + 15u) >> 4);
        if constexpr (kCompat)
        {
            if (inv.wo.isFloating())
            {
                grouped_verifier::runVerifierFloatProjection(
                    inv.attn_output, inv.wo, inv.wo.output, nullptr,
                    live_rows, inv.wo.float_n, cta_id, num_ctas, sh.norm_256);
            }
            else
            {
                for (unsigned tile = static_cast<unsigned>(cta_id); tile < wo_tiles; tile += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierTile16Dp4aRow8Dynamic(inv.wo, tile << 4, live_rows, q8_codes, q8_scales, sh.proj);
            }
        }
        else if constexpr (kWoCb == 19u)
        {
            if (bm_post)
            {
                for (unsigned tile = static_cast<unsigned>(cta_id); tile < wo_tiles; tile += static_cast<unsigned>(num_ctas))
                {
                    detail::fastQ8Tile16PrefQSA<false>(
                        inv.wo, tile << 4, static_cast<unsigned>(inv.row_capacity), live_rows,
                        q8_codes, q8_scales, sh);
                    if (tile + static_cast<unsigned>(num_ctas) < wo_tiles)
                        __syncthreads();
                }
            }
            else
            {
                for (unsigned tile = static_cast<unsigned>(cta_id); tile < wo_tiles; tile += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierDenseTile16Kb16LdmTmma<19u>(inv.wo, tile << 4, live_rows, q8_codes, q8_scales, sh.proj);
            }
        }
        else if constexpr (kWoCb == 8u || kWoCb == 7u)
        {
            if (bm_post)
            {
                for (unsigned tile = static_cast<unsigned>(cta_id); tile < wo_tiles; tile += static_cast<unsigned>(num_ctas))
                {
                    detail::fastQ56Tile16Kb16QSA<kWoCb, false>(
                        inv.wo, tile << 4, static_cast<unsigned>(inv.row_capacity), live_rows,
                        q8_codes, q8_scales, sh);
                    if (tile + static_cast<unsigned>(num_ctas) < wo_tiles)
                        __syncthreads();
                }
            }
            else
            {
                for (unsigned tile = static_cast<unsigned>(cta_id); tile < wo_tiles; tile += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierDenseTile16Kb16LdmTmma<kWoCb>(inv.wo, tile << 4, live_rows, q8_codes, q8_scales, sh.proj);
            }
        }
        else
        {
            for (unsigned tile = static_cast<unsigned>(cta_id); tile < wo_tiles; tile += static_cast<unsigned>(num_ctas))
                grouped_verifier::verifierDenseTile16Kb16LdmTmma<kWoCb>(inv.wo, tile << 4, live_rows, q8_codes, q8_scales, sh.proj);
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_qsa
