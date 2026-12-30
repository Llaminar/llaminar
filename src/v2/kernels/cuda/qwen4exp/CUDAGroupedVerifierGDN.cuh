/**
 * @file CUDAGroupedVerifierGDN.cuh
 * @brief Persistent cooperative per-layer CUDA M = 1..16 MTP Grouped Verifier GDN megakernel.
 *
 * Collapses the entire participant-local GDN verifier layer (HC Prefix + QKV/Z/Alpha/Beta +
 * fused sequential ShortConv1d + SiLU + Q/K L2Norm + overlapped register-direct GDN Recurrence
 * with optional per-row rollback snapshots + GatedRMSNorm + Q8 + ssm_out) into ONE resident
 * cooperative CUDA launch (`2 CTAs/SM`, `160 CTAs` on 82-SM `sm_86`, `<= 24 KiB` SMEM, `0B`
 * register spills) while sharing every weight matrix across all live speculative rows
 * (`1 <= live_rows <= 16`) and guaranteeing strict 0-ULP serial-row byte equivalence.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.h"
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

namespace llaminar2::cuda::grouped_verifier_gdn
{
    namespace detail
    {
        /** @brief Streaming global FP32 store (bypass L1/L2 pollution for dead-in-layer outputs). */
        __device__ __forceinline__ void stGlobalCsF32(float *p, float v)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v));
#else
            *p = v;
#endif
        }

        /** @brief Streaming global FP32 load (avoid L1/L2 thrashing on large cold recurrence state). */
        __device__ __forceinline__ float ldGlobalCsF32(const float *p)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            float v;
            asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(p));
            return v;
#else
            return *p;
#endif
        }

        /** @brief Streaming global float4 load for ValueMajor recurrence state. */
        __device__ __forceinline__ float4 ldGlobalCsF4(const float4 *p)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            float4 v;
            asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
            return v;
#else
            return *p;
#endif
        }

        /** @brief Streaming global float4 store (bypass L1/L2 pollution on coalesced dead-in-layer writes). */
        __device__ __forceinline__ void stGlobalCsF4(float4 *p, float4 v)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
            *p = v;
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

        /** @brief Phase-local threadIdx.x accessor (plain builtin preserves ptxas S2R rematerialization). */
        __device__ __forceinline__ unsigned readTidFresh()
        {
            return threadIdx.x;
        }

        /** @brief Full-warp SHFL.IDX FP32 helper (exact 0-ULP). */
        __device__ __forceinline__ float shflIdxF32(float v, int src_lane)
        {
            return __shfl_sync(0xffffffffu, v, src_lane);
        }

        /** @brief Recompute dead-scratch_off[0] int16_t Q8 activation sum pointer locally per phase. */
        __device__ __forceinline__ std::int16_t *localActSumsBuf(
            const GroupedVerifierGDNInvocation &inv)
        {
            const int n_z_dim = inv.n_v_heads * 128;
            const int max_q8_blks = max(inv.hidden, n_z_dim) / 32;
            const std::size_t sum_bytes = static_cast<std::size_t>(inv.row_capacity) *
                static_cast<std::size_t>(max_q8_blks) * sizeof(std::int16_t);
            const bool ok = (inv.scratch_off[1] >= inv.scratch_off[0] + sum_bytes) &&
                            (inv.scratch_off[0] + sum_bytes <= inv.scratch_off[6]);
            return ok ? reinterpret_cast<std::int16_t *>(
                            static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[0])
                      : nullptr;
        }

        /** @brief Exact warp32 Q8 block quantization matching verifierQuantizeBlock32, with optional int16 block sum. */
        template <bool MaybeWriteSum>
        __device__ __forceinline__ void quantizeBlock32WithSum(
            float val,
            int8_t *__restrict__ dst_codes,
            float *__restrict__ dst_scale,
            int16_t *__restrict__ dst_sum,
            unsigned lane)
        {
            float amax = fabsf(val);
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
            const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = 1.0f / scale;
            const int32_t q = static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, val * inv))));
            dst_codes[lane] = static_cast<int8_t>(q);
            if constexpr (MaybeWriteSum)
            {
                if (dst_sum != nullptr)
                {
                    int32_t qsum = q;
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1)
                        qsum += __shfl_xor_sync(0xffffffffu, qsum, mask);
                    if (lane == 0u)
                    {
                        *dst_scale = scale;
                        *dst_sum = static_cast<int16_t>(qsum);
                    }
                    return;
                }
            }
            if (lane == 0u)
                *dst_scale = scale;
        }

        /**
         * @brief Exact 1-column 256-thread SMEM-burst float router projection (`verifierFloatRouterProjection4Col<false>`).
         *
         * Loads the entire weight column (`K <= 4096`, `<= 16 KiB` pre-converted to `float4`) across all
         * 256 threads in ONE parallel DRAM burst (`~0.45 us` vs 20 serial cold round-trips = `9.1 us`!),
         * then runs a single unified FP32 loop (4-in-flight `float4` `__ldg` on L2-hot `mixed_out`) with
         * bit-identical stride-32 `fmaf` order and XOR-butterfly warp reduction across all `<=16` rows.
         */
        __device__ __forceinline__ void fastFloatRouterProjection1ColSmem(
            const float *__restrict__ x_fp32,
            const void *__restrict__ w_ptr,
            std::uint8_t encoding_u8,
            float *__restrict__ out,
            int live_rows,
            int col,
            int N,
            int K,
            float4 *__restrict__ sw)
        {
            const unsigned tid = threadIdx.x;
            const int k_vec4 = K >> 2;
            const std::size_t w_off = static_cast<std::size_t>(col) * K;
            if (encoding_u8 == 3u)
            {
                const auto *wp = reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(w_ptr) + w_off);
                for (int i = static_cast<int>(tid); i < k_vec4; i += 256)
                {
                    const uint2 w2 = __ldg(wp + i);
                    sw[i] = make_float4(
                        __uint_as_float((w2.x & 0xffffu) << 16), __uint_as_float(w2.x & 0xffff0000u),
                        __uint_as_float((w2.y & 0xffffu) << 16), __uint_as_float(w2.y & 0xffff0000u));
                }
            }
            else if (encoding_u8 == 2u)
            {
                const auto *wp = reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(w_ptr) + w_off);
                for (int i = static_cast<int>(tid); i < k_vec4; i += 256)
                {
                    const uint2 w2 = __ldg(wp + i);
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.y));
                    sw[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
                }
            }
            else
            {
                const auto *wp = reinterpret_cast<const float4 *>(static_cast<const float *>(w_ptr) + w_off);
                for (int i = static_cast<int>(tid); i < k_vec4; i += 256)
                    sw[i] = __ldg(wp + i);
            }
            __syncthreads();

            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const int r0 = static_cast<int>(warp);
            const int r1 = r0 + 8;
            if (r0 < live_rows)
            {
                const bool has_r1 = (r1 < live_rows);
                const float4 *xp0 = reinterpret_cast<const float4 *>(x_fp32) + static_cast<std::size_t>(r0) * k_vec4;
                const float4 *xp1 = reinterpret_cast<const float4 *>(x_fp32) + static_cast<std::size_t>(has_r1 ? r1 : 0) * k_vec4;
                auto fma4 = [](float s, float4 xf, float4 wf) __attribute__((always_inline)) -> float {
                    s = fmaf(xf.x, wf.x, s); s = fmaf(xf.y, wf.y, s);
                    s = fmaf(xf.z, wf.z, s); s = fmaf(xf.w, wf.w, s);
                    return s;
                };
                float a0 = 0.0f, a1 = 0.0f;
                int kv = static_cast<int>(lane);
#pragma unroll 1
                for (; kv + 32 < k_vec4; kv += 64)
                {
                    const float4 x0a = __ldg(xp0 + kv), x0b = __ldg(xp0 + kv + 32);
                    const float4 wa = sw[kv], wb = sw[kv + 32];
                    a0 = fma4(a0, x0a, wa); a0 = fma4(a0, x0b, wb);
                    if (has_r1)
                    {
                        const float4 x1a = __ldg(xp1 + kv), x1b = __ldg(xp1 + kv + 32);
                        a1 = fma4(a1, x1a, wa); a1 = fma4(a1, x1b, wb);
                    }
                }
                for (; kv < k_vec4; kv += 32)
                {
                    const float4 wf = sw[kv];
                    a0 = fma4(a0, __ldg(xp0 + kv), wf);
                    if (has_r1)
                        a1 = fma4(a1, __ldg(xp1 + kv), wf);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    a0 += __shfl_xor_sync(0xffffffffu, a0, off);
                    if (has_r1) a1 += __shfl_xor_sync(0xffffffffu, a1, off);
                }
                if (lane == 0u)
                {
                    out[static_cast<std::size_t>(r0) * N + col] = a0;
                    if (has_r1)
                        out[static_cast<std::size_t>(r1) * N + col] = a1;
                }
            }
            __syncthreads();
        }

        /** @brief Phase-overlaid shared memory (<= 24 KiB -> fits 2 CTAs/SM in 48 KB SMEM / 80 KB L1 on sm_86). */
        union VerifierGDNShared
        {
            float norm_256[256];
            grouped_verifier::VerifierProjectShared proj; // 23,552 B
            /** @brief Non-overlaid 16-col tile workspace for P1b HCDown and P4 ssm_out (18,176 B). */
            struct
            {
                alignas(16) uint4 w_u4[8][16][2];   // 4,096 B (also overlays raw Q5_K/Q6_K staging)
                alignas(16) uint4 a_u4[8][16][2];   // 4,096 B
                alignas(16) float w_slo[8][16];     //   512 B
                alignas(16) float w_shi[8][16];     //   512 B
                alignas(16) float a_sc[8][16];      //   512 B
                alignas(16) int16_t a_sm[8][16];    //   256 B
                alignas(16) float part[8][16][16];  // 8,192 B (non-overlaid -> skips overlay sync!)
            } s16;
            /** @brief Compact 32-col ldm/direct-raw workspace for P2 QKV+Z + fused ShortConv1d (16,384 B). */
            union
            {
                struct
                {
                    alignas(16) uint4 w_u4[8][32][2];   // 8,192 B (also overlays raw[8][64] = 8,192 B, pow2 stride!)
                    alignas(16) uint4 a_u4[8][16][2];   // 4,096 B
                    alignas(16) float w_slo[8][32];     // 1,024 B
                    alignas(16) float w_shi[8][32];     // 1,024 B
                    alignas(16) float a_sc[8][16];      //   512 B
                    alignas(16) float a_smf[8][16];     //   512 B (pre-converted float(act_sum))
                } s;                                    // 15,360 B <= 16,384 B
                alignas(16) float part[8][16][32];      // 16,384 B
            } s32;
            /** @brief Parallel 2-partition/warp 16-col Kb16 Q5_K/Q6_K workspace (20,864 B <= 23,552 B). */
            union
            {
                struct
                {
                    alignas(16) uint4 w_u4[8][32][2];   // 8,192 B
                    alignas(16) uint4 a_u4[16][16][2];  // 8,192 B
                    alignas(16) float w_slo[8][32];     // 1,024 B
                    alignas(16) float w_shi[8][32];     // 1,024 B (also overlays uint32_t sec[8][32] for Q5_K)
                    alignas(16) float a_sc[16][16];     // 1,024 B
                    alignas(16) float a_smf[16][16];    // 1,024 B
                    alignas(16) uint32_t pri[8][16];    //   512 B (pow2 stride: 2x8 u32 Q5_K primary metadata, 0 SHFL!)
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
            /** @brief 4-row recurrence staging (used for tree_meta, full state snapshots, kCompat, small grids). */
            struct
            {
                alignas(16) float q_local[4][128];  // 2,048 B
                alignas(16) float k_local[4][128];  // 2,048 B
                alignas(16) float v_local[4][32];   //   512 B
                alignas(16) float out_buf[4][32];   //   512 B
                alignas(16) float del_buf[4][32];   //   512 B
                float warp_sums[8];
                float decay[4];
                float beta_h[4];
                alignas(16) float s[32][128];       // 16,384 B (SMEM-resident st[16] on cold/compat path -> -16 regs!)
            } rec;                                  // 22,080 B <= 23,552 B
            /** @brief 1-pass <=16-row linear recurrence staging with 0-SHFL LDS.128 reduction (22,672 B). */
            struct
            {
                alignas(16) float4 q4[16][4][8];    // 8,192 B
                alignas(16) float4 k4[16][4][8];    // 8,192 B
                alignas(16) float v_local[16][32];  // 2,048 B
                alignas(16) float out_local[16][32];// 2,048 B
                alignas(16) float red[2][8][4][8];  // 2,048 B (double-buffered 0-SHFL LDS.128 fold)
                float decay[16];                    //    64 B
                float beta_h[16];                   //    64 B
                int meta[4];                        //    16 B (CTA-uniform h, v_begin, v_cnt)
            } rec16;                                // 22,672 B <= 23,552 B
            alignas(16) float s_stage[128][33];     // 16,896 B (coalesced KeyMajor <-> register transpose)
        };
        static_assert(sizeof(VerifierGDNShared) <= 23552u,
            "VerifierGDNShared must stay <= 23552B (2*(23552+1024)=49152B) for 2 CTAs/SM on sm_86");

        // ---------------------------------------------------------------------
        // Phase 1a: Concurrent 2x5-wave HC Write + RMSNorm + Q8 (0-ULP, zero M>=2 prefetch storm)
        // ---------------------------------------------------------------------
        __device__ __forceinline__ void fastHCWriteNormQ8(
            VerifierGDNShared &sh,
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

            for (int task = cta_id; task < total_tasks; task += num_ctas)
            {
                const int row = task >> 2;
                const int br = task & 3;
                const std::size_t r1 = static_cast<std::size_t>(row) * static_cast<unsigned>(hidden);
                const std::size_t br_off = static_cast<std::size_t>(br) * static_cast<unsigned>(hidden);
                const std::size_t br_base = static_cast<std::size_t>(row) * (static_cast<unsigned>(hidden) * 4u) + br_off;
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
                    auto mk = [&](float4 rv, float4 bv) __attribute__((always_inline)) {
                        return make_float4(
                            qwen4exp::branch_norm_native::residualValue(rv.x, gb, bv.x),
                            qwen4exp::branch_norm_native::residualValue(rv.y, gb, bv.y),
                            qwen4exp::branch_norm_native::residualValue(rv.z, gb, bv.z),
                            qwen4exp::branch_norm_native::residualValue(rv.w, gb, bv.w));
                    };
                    const float4 v0 = mk(__ldg(pr4 + tid), __ldg(pb4 + tid));
                    stGlobalCsF4(tr4 + tid, v0);
                    post4_w[tid] = v0;
                    const float4 v1 = mk(__ldg(pr4 + tid + 256u), __ldg(pb4 + tid + 256u));
                    stGlobalCsF4(tr4 + tid + 256u, v1);
                    post4_w[tid + 256u] = v1;
                    if (hidden == 2560 && tid < 128u)
                    {
                        const float4 v2 = mk(__ldg(pr4 + tid + 512u), __ldg(pb4 + tid + 512u));
                        stGlobalCsF4(tr4 + tid + 512u, v2);
                        post4_w[tid + 512u] = v2;
                    }
                }
                else
                {
                    post4_w[tid] = __ldg(tr4 + tid);
                    post4_w[tid + 256u] = __ldg(tr4 + tid + 256u);
                    if (hidden == 2560 && tid < 128u)
                        post4_w[tid + 512u] = __ldg(tr4 + tid + 512u);
                }
                __syncthreads();
                // Exact ascending stride-256 fmaf order from conflict-free SMEM post[].
                const int k_strides = hidden >> 8;
#pragma unroll 1
                for (int k = 0; k < k_strides; ++k)
                {
                    const float v = sh.proj.hc_norm.post[static_cast<int>(tid) + k * 256];
                    sq_sum = fmaf(v, v, sq_sum);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, sh.proj.hc_norm.norm256);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, hidden, hc_eps);

                const auto *post4 = reinterpret_cast<const float4 *>(sh.proj.hc_norm.post);
                const auto *gain4 = reinterpret_cast<const float4 *>(norm_gain + br_off);
                auto *out4 = normalized_out ? reinterpret_cast<float4 *>(normalized_out + br_base) : nullptr;
                const std::size_t k_blocks_br = static_cast<unsigned>(hidden) >> 5;
                const std::size_t q_blk_base = (static_cast<std::size_t>(row) * 4u + br) * k_blocks_br;
                const std::size_t br_blk_base = static_cast<std::size_t>(br) * k_blocks_br;
                const std::size_t rc_s = static_cast<std::size_t>(row_capacity);
                const int k_quads = hidden >> 2;
#pragma unroll 1
                for (int q = static_cast<int>(tid); q < k_quads; q += 256)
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
            bool has_float_inj,
            bool has_quant_inj,
            const float *__restrict__ normalized_out,
            const void *__restrict__ hc_injection_weights,
            std::uint8_t hc_injection_encoding,
            float *__restrict__ injection_out,
            const VerifierProjection &hc_injection_quant,
            const int8_t *__restrict__ norm_codes,
            const float *__restrict__ norm_scales,
            VerifierGDNShared &sh,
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
                        if (p >= hd_slots0 + hd_slots1 && tmp2 != nullptr)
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
                        cta_id, hd_ctas, tmp2, hd_slots2);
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
            VerifierGDNShared &sh,
            int live_rows,
            int low_rank,
            unsigned kb,
            unsigned slots0,
            const float *__restrict__ tmp0,
            unsigned slots1,
            const float *__restrict__ tmp1,
            unsigned slots2,
            const float *__restrict__ tmp2,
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
            const unsigned s012 = s01 + (tmp2 != nullptr ? slots2 : 0u);
            if (kb > s012)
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
                    float rv[8];
#pragma unroll
                    for (unsigned i = 0u; i < 8u; ++i)
                    {
                        const unsigned ls = warp + i * 8u;
                        if (ls < chunk)
                        {
                            const unsigned s = kb_base + ls;
                            if (s < slots0)
                                rv[i] = __ldg(tmp0 + (static_cast<std::size_t>(row) * slots0 + s) * lr + col);
                            else if (s < s01)
                                rv[i] = __ldg(tmp1 + (static_cast<std::size_t>(row) * slots1 + (s - slots0)) * lr + col);
                            else if (tmp2 != nullptr)
                                rv[i] = __ldg(tmp2 + (static_cast<std::size_t>(row) * slots2 + (s - s01)) * lr + col);
                            else
                                rv[i] = 0.0f;
                        }
                    }
#pragma unroll
                    for (unsigned i = 0u; i < 8u; ++i)
                    {
                        const unsigned ls = warp + i * 8u;
                        if (ls < chunk)
                            sh.hd_red.vals[ls][lane] = rv[i];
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
        // Phase 1c+1d: 80-CTA 100%-Fused HCUp + ResidualRead + SingleQ8 (+ fp16)
        //              Eliminates P1d phase, 1 grid.sync(), read_logits re-read & mixed_out re-read!
        // ---------------------------------------------------------------------
        template <bool WriteActSums, bool EvenOdd>
        __device__ __forceinline__ void fastHCUpReadQ8Fused80(
            VerifierGDNShared &sh,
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
            __half *__restrict__ mixed_fp16,
            int8_t *__restrict__ q8_codes_out,
            float *__restrict__ q8_scales_out,
            int16_t *__restrict__ q8_sums_out,
            unsigned cta_id)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const unsigned h_blks0 = static_cast<unsigned>(w.n) >> 7;
            const bool active = EvenOdd ? ((cta_id & 1u) == 0u && cta_id < (h_blks0 << 1)) : (cta_id < h_blks0);
            if (!active)
                return;
            const unsigned blk = EvenOdd ? (cta_id >> 1) : cta_id;
            const unsigned ch0 = blk * 32u;
            const unsigned tid = detail::readTidFresh();
            // Break cross-phase ptxas CSE of `warp`/`tid` from P2 fastQ8Tile32Pref into P4 fastQ56Tile16Kb16 (0B spills on E8 Q8_Q6).
            unsigned warp;
            asm volatile("shr.u32 %0, %1, 5;" : "=r"(warp) : "r"(tid));
            const unsigned lane = tid & 31u;
            const unsigned br = warp & 3u;
            const unsigned hi16 = warp >> 2;
            const unsigned col0 = br * (static_cast<unsigned>(w.n) >> 2) + ch0 + hi16 * 16u;
            const bool has_hi = (live_rows > 8);

            // Stage all r_blks (8 or 10) blocks of prim & res activations once across 256 threads.
            {
                const unsigned r_blks_s = static_cast<unsigned>(w.blocks_per_row);
                const unsigned r_dim_s = r_blks_s << 5;
                const unsigned total_act_u4 = static_cast<unsigned>(live_rows) * (r_blks_s << 1);
                for (unsigned idx = tid; idx < total_act_u4; idx += 256u)
                {
                    const unsigned rb = idx >> 1;
                    const unsigned hh = idx & 1u;
                    const unsigned rr = (r_blks_s == 8u) ? (rb >> 3) : ((rb * 52429u) >> 19);
                    const unsigned bb = rb - rr * r_blks_s;
                    sh.hcup.u.ap[bb][rr][hh ^ (rr & 1u)] = __ldg(
                        reinterpret_cast<const uint4 *>(prim_codes + static_cast<std::size_t>(rr) * r_dim_s + bb * 32u) + hh);
                    sh.hcup.u.ar[bb][rr][hh ^ (rr & 1u)] = __ldg(
                        reinterpret_cast<const uint4 *>(res_codes + static_cast<std::size_t>(rr) * r_dim_s + bb * 32u) + hh);
                    if (hh == 0u)
                    {
                        sh.hcup.u.sp[bb][rr] = __ldg(prim_scales + static_cast<std::size_t>(rr) * r_blks_s + bb);
                        sh.hcup.u.sr[bb][rr] = __ldg(res_scales + static_cast<std::size_t>(rr) * r_blks_s + bb);
                    }
                }
            }

            // 1-ahead streaming load with in-loop offset & lane-coord recomputation (0B spills on Q8Only!).
            uint4 w0 = grouped_verifier::ldGlobalCsU4(
                reinterpret_cast<const uint4 *>(w.payload + static_cast<std::size_t>(col0) * 32u) + lane);
            uint16_t s0 = (lane < 16u)
                ? grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + col0 + lane)
                : 0u;
            __syncthreads();

            float pl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float ph[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float rlA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float rhA[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
            for (unsigned b = 0u; b < static_cast<unsigned>(w.blocks_per_row); ++b)
            {
                const unsigned wc = lane >> 1;
                const unsigned wh = lane & 1u;
                const unsigned lr = lane >> 2;
                const unsigned rc0 = (lane & 3u) * 2u;
                const unsigned rc1 = rc0 + 1u;
                sh.hcup.u.wu[warp][wc][wh ^ (wc & 1u)] = w0;
                const float mw = (lane < 16u) ? __half2float(__ushort_as_half(s0)) : 0.0f;
                const float ws0 = __shfl_sync(0xffffffffu, mw, lr);
                const float ws1 = __shfl_sync(0xffffffffu, mw, lr + 8u);
                if (b + 1u < static_cast<unsigned>(w.blocks_per_row))
                {
                    const std::size_t nxt_e = static_cast<std::size_t>(b + 1u) * static_cast<unsigned>(w.n) + col0;
                    w0 = grouped_verifier::ldGlobalCsU4(
                        reinterpret_cast<const uint4 *>(w.payload + nxt_e * 32u) + lane);
                    if (lane < 16u)
                        s0 = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + nxt_e + lane);
                }
                __syncwarp(0xffffffffu);

                uint32_t wa[4], xb[2];
                grouped_verifier::verifierLdmatrixX4(wa, static_cast<uint32_t>(__cvta_generic_to_shared(
                    &sh.hcup.u.wu[warp][lane & 15u][(lane >> 4) ^ (lane & 1u)])));
                {
                    const uint32_t ap_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.hcup.u.ap[b][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]));
                    grouped_verifier::verifierLdmatrixX2(xb, ap_addr);
                    int32_t d[4] = {0, 0, 0, 0};
                    grouped_verifier::mmaM16N8K32(d, wa, xb);
                    float a0 = sh.hcup.u.sp[b][rc0], a1 = sh.hcup.u.sp[b][rc1];
                    pl[0] = __fadd_rn(pl[0], device_native_quantised_contract::singleScaleBlock(d[0], ws0, a0));
                    pl[1] = __fadd_rn(pl[1], device_native_quantised_contract::singleScaleBlock(d[1], ws0, a1));
                    pl[2] = __fadd_rn(pl[2], device_native_quantised_contract::singleScaleBlock(d[2], ws1, a0));
                    pl[3] = __fadd_rn(pl[3], device_native_quantised_contract::singleScaleBlock(d[3], ws1, a1));
                    if (has_hi)
                    {
                        grouped_verifier::verifierLdmatrixX2(xb, ap_addr + 256u);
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
                    const uint32_t ar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                        &sh.hcup.u.ar[b][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]));
                    grouped_verifier::verifierLdmatrixX2(xb, ar_addr);
                    int32_t d[4] = {0, 0, 0, 0};
                    grouped_verifier::mmaM16N8K32(d, wa, xb);
                    float a0 = sh.hcup.u.sr[b][rc0], a1 = sh.hcup.u.sr[b][rc1];
                    rlA[0] = __fadd_rn(rlA[0], device_native_quantised_contract::singleScaleBlock(d[0], ws0, a0));
                    rlA[1] = __fadd_rn(rlA[1], device_native_quantised_contract::singleScaleBlock(d[1], ws0, a1));
                    rlA[2] = __fadd_rn(rlA[2], device_native_quantised_contract::singleScaleBlock(d[2], ws1, a0));
                    rlA[3] = __fadd_rn(rlA[3], device_native_quantised_contract::singleScaleBlock(d[3], ws1, a1));
                    if (has_hi)
                    {
                        grouped_verifier::verifierLdmatrixX2(xb, ar_addr + 256u);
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
            }
            __syncthreads();

            const unsigned lr = lane >> 2;
            const unsigned rc0 = (lane & 3u) * 2u;
            const unsigned rc1 = rc0 + 1u;

            const unsigned n_up = static_cast<unsigned>(w.n);
            const unsigned H = n_up >> 2;
            const unsigned h_blks = H >> 5;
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
#pragma unroll
                for (int b = 0; b < 4; ++b)
                    sum = qwen4exp::branch_norm_native::appendReadBranch(
                        sum, sh.hcup.rl[b][r][lane], __ldg(normalized_branches + r4 + static_cast<std::size_t>(b) * H));
                sum = __fmul_rn(sum, 0.25f);
                const std::size_t r1 = static_cast<std::size_t>(r) * H + ch0 + lane;
                if (mixed_out != nullptr)
                    mixed_out[r1] = sum;
                if (mixed_fp16 != nullptr)
                    mixed_fp16[r1] = __float2half_rn(sum);
                const std::size_t qb = block_major
                    ? (static_cast<std::size_t>(blk) * static_cast<unsigned>(row_capacity) + static_cast<unsigned>(r))
                    : (static_cast<std::size_t>(r) * h_blks + blk);
                quantizeBlock32WithSum<WriteActSums>(
                    sum, q8_codes_out + qb * 32u, q8_scales_out + qb,
                    (WriteActSums && q8_sums_out != nullptr) ? (q8_sums_out + qb) : nullptr, lane);
            }
#endif
        }

        /** @brief General warp-distributed ResidualRead + SingleQ8 (+ optional int16 act_sums). */
        template <bool WriteActSums>
        __device__ __forceinline__ void fastHCReadNormQ8Exact(
            int live_rows,
            int row_capacity,
            bool block_major,
            int hidden,
            const float *__restrict__ normalized_branches,
            const float *__restrict__ read_logits,
            float *__restrict__ mixed_out,
            __half *__restrict__ fp16_out,
            int8_t *__restrict__ q8_codes_out,
            float *__restrict__ q8_scales_out,
            int16_t *__restrict__ q8_sums_out,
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
#pragma unroll
                for (int br = 0; br < 4; ++br)
                {
                    const std::size_t idx = r4 + static_cast<std::size_t>(br) * hidden + ch;
                    sum = qwen4exp::branch_norm_native::appendReadBranch(
                        sum, __ldg(read_logits + idx), __ldg(normalized_branches + idx));
                }
                sum = __fmul_rn(sum, 0.25f);
                if (mixed_out != nullptr)
                    mixed_out[r1 + ch] = sum;
                if (fp16_out != nullptr)
                    fp16_out[r1 + ch] = __float2half_rn(sum);
                const std::size_t qb = block_major
                    ? (static_cast<std::size_t>(blk) * static_cast<unsigned>(row_capacity) + static_cast<unsigned>(row))
                    : (static_cast<std::size_t>(row) * blocks + blk);
                quantizeBlock32WithSum<WriteActSums>(
                    sum, q8_codes_out + qb * 32u, q8_scales_out + qb,
                    (WriteActSums && q8_sums_out != nullptr) ? (q8_sums_out + qb) : nullptr, lane);
            }
        }

        // ---------------------------------------------------------------------
        // Phase 2 + 3a: 8-Warp Parallel Exact 4-Tap FIR ShortConv1d + SiLU Epilogue
        //               (0-ULP linear & prefix-tree, coalesced conv_state read & snapshot write!)
        // ---------------------------------------------------------------------
        template <bool FromSmem, bool AllowTree = true>
        __device__ __forceinline__ void shortConv1dSiluTileColsParallel(
            const GroupedVerifierGDNInvocation &inv,
            unsigned col0,
            unsigned col_count,
            int live_rows,
            float (&part)[8][16][32])
        {
            const unsigned tid = threadIdx.x;
            // Break cross-phase ptxas CSE of `or0 << 9` between P2 ShortConv and P3b recurrence (0B spills on Q5_Q5_HC6).
#if defined(__CUDA_ARCH__)
            unsigned or0;
            asm volatile("shr.u32 %0, %1, 5;" : "=r"(or0) : "r"(tid)); // warp id: 0..7 (warp-uniform row!)
#else
            const unsigned or0 = tid >> 5;   // warp id: 0..7 (warp-uniform row!)
#endif
            const unsigned oc  = tid & 31u;  // lane id: 0..31 (column within tile)
            const int n_qkv = inv.qkv.weights.n;
            const unsigned eff_cols = (col0 < static_cast<unsigned>(n_qkv))
                ? min(col_count, static_cast<unsigned>(n_qkv) - col0) : 0u;
            if (eff_cols == 0u)
                return;

            auto *hist = reinterpret_cast<float (*)[32]>(&part[0][0][0]);
            const unsigned n_cs = eff_cols * 3u;
            if constexpr (!FromSmem)
            {
                if (tid < n_cs)
                {
                    const unsigned cc = tid / 3u;
                    const unsigned tap = tid - cc * 3u;
                    hist[tap][cc] = inv.convStatePtr()[static_cast<std::size_t>(col0) * 3u + tid];
                }
                if (oc < eff_cols)
                {
                    if (static_cast<int>(or0) < live_rows)
                        hist[3u + or0][oc] = inv.qkv.output[static_cast<std::size_t>(or0) * n_qkv + col0 + oc];
                    if (static_cast<int>(or0 + 8u) < live_rows)
                        hist[3u + or0 + 8u][oc] = inv.qkv.output[static_cast<std::size_t>(or0 + 8u) * n_qkv + col0 + oc];
                }
                __syncthreads();
            }

            if (static_cast<int>(or0) >= live_rows)
                return;

            const bool col_valid = (oc < eff_cols);
            const int ch = static_cast<int>(col0 + oc);
            float4 cwv{};
            const bool has_bias = (inv.conv_bias != nullptr);
            float bias = 0.0f;
            if (col_valid)
            {
                cwv = __ldg(reinterpret_cast<const float4 *>(
                    inv.conv_weight + static_cast<std::size_t>(ch) * 4u));
                if (has_bias)
                    bias = __ldg(inv.conv_bias + ch);
            }
            const bool is_linear = (!AllowTree) || (inv.tree_meta == nullptr);
            const bool has_snap = (inv.conv_state_snapshots != nullptr);
            float *sb3 = &part[2u + (or0 >> 2)][(or0 & 3u) * 4u][0];

            auto eval_row = [&](int r) __attribute__((always_inline)) {
                float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, x = 0.0f;
                if (col_valid)
                {
                    if (!AllowTree || is_linear)
                    {
                        h0 = hist[r + 0][oc];
                        h1 = hist[r + 1][oc];
                        h2 = hist[r + 2][oc];
                        x  = hist[r + 3][oc];
                    }
                    else
                    {
                        const auto *tm = inv.tree_meta;
                        asm volatile("" : "+l"(tm)); // Prevent hoisting cold tree pointer across QKV IMMA loop.
                        const int p1 = static_cast<int>(tm->parent_row[r]);
                        const int p2 = (p1 >= 0) ? static_cast<int>(tm->parent_row[p1]) : -1;
                        const int p3 = (p2 >= 0) ? static_cast<int>(tm->parent_row[p2]) : -1;
                        const float s0 = hist[0][oc], s1 = hist[1][oc], s2 = hist[2][oc];
                        h2 = (p1 >= 0) ? hist[3 + p1][oc] : s2;
                        h1 = (p1 < 0) ? s1 : ((p2 >= 0) ? hist[3 + p2][oc] : s2);
                        h0 = (p1 < 0) ? s0 : ((p2 < 0) ? s1 : ((p3 >= 0) ? hist[3 + p3][oc] : s2));
                        x  = hist[3 + r][oc];
                    }
                    float y = 0.0f;
                    y += h0 * cwv.x;
                    y += h1 * cwv.y;
                    y += h2 * cwv.z;
                    y += x  * cwv.w;
                    if (has_bias)
                        y += bias;
                    inv.gdn_recurrence_in[static_cast<std::size_t>(r) * n_qkv + ch] = y / (1.0f + expf(-y));
                }
                if (has_snap)
                {
                    if (col_valid)
                    {
                        sb3[oc * 3u + 0u] = h1;
                        sb3[oc * 3u + 1u] = h2;
                        sb3[oc * 3u + 2u] = x;
                    }
                    __syncwarp(0xffffffffu);
                    float *snap_row = inv.conv_state_snapshots +
                        (static_cast<std::size_t>(r) * n_qkv + col0) * 3u;
                    if (oc < n_cs) stGlobalCsF32(snap_row + oc, sb3[oc]);
                    if (oc + 32u < n_cs) stGlobalCsF32(snap_row + oc + 32u, sb3[oc + 32u]);
                    if (oc + 64u < n_cs) stGlobalCsF32(snap_row + oc + 64u, sb3[oc + 64u]);
                    __syncwarp(0xffffffffu);
                }
                else if (is_linear && r == live_rows - 1 && col_valid)
                {
                    float *cs = inv.convStatePtr() + static_cast<std::size_t>(ch) * 3u;
                    cs[0] = h1;
                    cs[1] = h2;
                    cs[2] = x;
                }
            };

            eval_row(static_cast<int>(or0));
            if (static_cast<int>(or0 + 8u) < live_rows)
                eval_row(static_cast<int>(or0 + 8u));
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

        /** @brief Fast-path eligibility for coalesced uint4 superblock-coded Q5_K (7u) / Q6_K (8u) tiles. */
        template <std::uint8_t CB, unsigned CPT>
        __device__ __forceinline__ bool q56FastEligible(const DeviceNativeQuantisedMatrixDesc &w)
        {
            static_assert(CB == 7u || CB == 8u);
            static_assert(CPT == 16u || CPT == 32u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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

        /**
         * @brief True 1-ahead coalesced uint4 Q5_K/Q6_K 32-col tile with block-major/row-major XOR
         *        ldmatrix.x2 activations, direct-raw transposed IMMA (`m16n8k16` for Q6_K = 2x
         *        tensor-core throughput), pre-converted float Q5_K act_sums, single-load xbH (M > 8),
         *        and optional inline ShortConv1d.
         *
         * Caller guarantees q56FastEligible<CB, 32u>(proj.weights) and col0 + 32 <= w.n on sm_80+.
         */
        template <std::uint8_t CB, bool AllowConv>
        __device__ __forceinline__ void fastQ56Tile32Pref(
            const GroupedVerifierGDNInvocation &inv,
            const VerifierProjection &proj,
            unsigned col0,
            bool block_major,
            int live_rows,
            const int8_t *__restrict__ ac,
            const float *__restrict__ as,
            VerifierGDNShared &sh)
        {
            static_assert(CB == 7u || CB == 8u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            (void)ac; (void)as;
            namespace sb_ns = ::llaminar2::native_quantised_superblock;
            namespace nq_ns = ::llaminar2::cuda_native_quantised;
            constexpr unsigned kPayB = (CB == 7u) ? 20u : 24u;
            constexpr unsigned kVec32 = (32u * kPayB) >> 4; // 40 (Q5_K) or 48 (Q6_K)
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned tid = detail::readTidFresh();
            // Break cross-phase ptxas CSE of `warp`/`tid` from P2 fastQ8Tile32Pref into P4 fastQ56Tile16Kb16 (0B spills on E8 Q8_Q6).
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
                            // Issue next block FIRST before consuming p0c/p1c -> true 1-ahead DRAM overlap!
                            if (b + 1u < be)
                                ldw(b + 1u, false, p0n, p1n, prn, srn);

                            // Retire p0c/p1c/prc/src into SMEM right after issuing p0n/p1n to cut 10 live regs
                            // before allocating activation uint4 registers al/ah (p0n/p1n remain in flight!).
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

                            const std::uint8_t *ac_base = reinterpret_cast<const std::uint8_t *>(
                                static_cast<const unsigned char *>(inv.scratch) + inv.scratch_off[6]);
                            const float *as_base = reinterpret_cast<const float *>(
                                static_cast<const unsigned char *>(inv.scratch) + inv.scratch_off[7]);
                            // Stage activations (contiguous block-major for M>=2 cuts L1/L2 cachelines 4x!).
                            if (static_cast<int>(lane) < live_rows)
                            {
                                const unsigned ablk = block_major
                                    ? (b * static_cast<unsigned>(inv.row_capacity) + lane)
                                    : (lane * blocks + b);
                                const uint4 *a4 = reinterpret_cast<const uint4 *>(ac_base + (ablk << 5));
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
#pragma unroll
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk) o0 = __fadd_rn(o0, sh.s32.part[po][or0][oc]);
                }
                if (static_cast<int>(or0 + 8u) < live_rows)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk) o1 = __fadd_rn(o1, sh.s32.part[po][or0 + 8u][oc]);
                }
                if (pb + 8u < static_cast<unsigned>(proj.k_partitions)) __syncthreads();
            }

            constexpr unsigned col_cnt = 32u;
            const unsigned oc = tid & 31u;
            // Recompute epilogue row index after the K-loop so ptxas does not hoist or0*n above for(pb) (0B spills).
            unsigned or0;
            asm volatile("shr.u32 %0, %1, 5;" : "=r"(or0) : "r"(tid));
            if constexpr (AllowConv)
            {
                const std::uint32_t *s_chk = inv.serving_seats;
#if defined(__CUDA_ARCH__)
                asm volatile("" : "+l"(s_chk));
#endif
                if (!(s_chk != nullptr && (inv.serving_request_count > 1 || inv.serving_conv_trace != nullptr)))
                {
                    __syncthreads();
                    auto *hist = reinterpret_cast<float (*)[32]>(&sh.s32.part[0][0][0]);
                    if (tid < col_cnt * 3u)
                    {
                        const unsigned cc = tid / 3u;
                        hist[tid - cc * 3u][cc] = inv.convStatePtr()[static_cast<std::size_t>(col0) * 3u + tid];
                    }
                    if (static_cast<int>(or0) < live_rows)
                    {
                        stGlobalCsF32(proj.output + (or0 * n + col0 + oc), o0);
                        hist[3u + or0][oc] = o0;
                    }
                    if (static_cast<int>(or0 + 8u) < live_rows)
                    {
                        stGlobalCsF32(proj.output + ((or0 + 8u) * n + col0 + oc), o1);
                        hist[3u + or0 + 8u][oc] = o1;
                    }
                    __syncthreads();
                    shortConv1dSiluTileColsParallel<true, true>(inv, col0, col_cnt, live_rows, sh.s32.part);
                    return;
                }
            }
            if (static_cast<int>(or0) < live_rows)
                proj.output[or0 * n + col0 + oc] = o0;
            if (static_cast<int>(or0 + 8u) < live_rows)
                proj.output[(or0 + 8u) * n + col0 + oc] = o1;
#else
            (void)inv; (void)proj; (void)col0; (void)block_major; (void)live_rows; (void)ac; (void)as; (void)sh;
#endif
        }

        /**
         * @brief Parallel 2-partition/warp (`p_base += 16`) 0-SHFL ldmatrix.x4 Q5_K/Q6_K 16-col tile
         *        with contiguous block-major activation staging (`bm_p4`).
         *
         * All 32 lanes decode and stage both partitions' activations (`a_u4[16][16][2]`, block-major
         * for `M >= 2` -> 4x fewer L1/L2 cachelines!) and weights (`w_u4[8][32][2]`) in parallel with
         * only 2 `__syncwarp()`s per K-block, coalesced 32-bit `Q5_K` primary metadata (0 `LDG.U8`,
         * 0 `SHFL`), pre-converted `float a_smf`, and `m16n8k16.s8` IMMA (2x tensor-core throughput)
         * for `Q6_K`. Low register footprint (`~95r` Q5_K / `~82r` Q6_K -> 0B spills across all E0..E8).
         * Caller guarantees `q56FastEligible<CB, 16u>(proj.weights)` and `col0 + 16 <= w.n` on sm_80+.
         */
        template <std::uint8_t CB>
        __device__ __forceinline__ void fastQ56Tile16Kb16(
            const VerifierProjection &proj,
            unsigned col0,
            bool block_major,
            unsigned row_cap,
            int live_rows,
            const int8_t *__restrict__ ac,
            const float *__restrict__ as,
            const std::int16_t *__restrict__ a_sums,
            VerifierGDNShared &sh)
        {
            static_assert(CB == 7u || CB == 8u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            namespace sb_ns = ::llaminar2::native_quantised_superblock;
            namespace nq_ns = ::llaminar2::cuda_native_quantised;
            constexpr unsigned kPayB = (CB == 7u) ? 20u : 24u;
            constexpr unsigned kVec16 = (16u * kPayB) >> 4;
            constexpr unsigned kStrideW = (CB == 7u) ? 5u : 6u;
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned tid = detail::readTidFresh();
            // Break cross-phase ptxas CSE of `warp`/`tid` from P2 fastQ8Tile32Pref into P4 fastQ56Tile16Kb16 (0B spills on E8 Q8_Q6).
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
            const unsigned kb = static_cast<unsigned>(proj.k_partitions);
            const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);

            auto ldw = [&](unsigned b_idx, bool fb, uint4 &q0, uint4 &q1, uint32_t &pr, uint32_t &sr) __attribute__((always_inline)) {
                const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(w);
                const std::size_t lin_base = static_cast<std::size_t>(b_idx) * n + col0;
                const uint4 *p4 = reinterpret_cast<const uint4 *>(w.payload + lin_base * kPayB);
                q0 = grouped_verifier::ldGlobalCsU4(p4 + hl);
                if (hl < kVec16 - 16u)
                    q1 = grouped_verifier::ldGlobalCsU4(p4 + 16u + hl);
                const unsigned b_ph = b_idx + mp.superblock_phase;
                const bool nsb = fb || ((b_ph & 7u) == 0u);
                const unsigned sbr = b_ph >> 3;
                if constexpr (CB == 7u)
                {
                    if (hl < 6u)
                        pr = grouped_verifier::ldGlobalCsU32(
                            reinterpret_cast<const uint32_t *>(
                                reinterpret_cast<const uint8_t *>(mp.primary) + (lin_base >> 1) * 3u) + hl);
                    if (nsb)
                        sr = grouped_verifier::ldGlobalCsU32(
                            reinterpret_cast<const uint32_t *>(mp.secondary) +
                            static_cast<std::size_t>(sbr) * n + col0 + hl);
                }
                else
                {
                    pr = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(mp.primary) + lin_base + hl);
                    if (nsb)
                        sr = grouped_verifier::ldGlobalCsU16(
                            static_cast<const uint16_t *>(mp.secondary) +
                            static_cast<std::size_t>(sbr) * n + col0 + hl);
                }
            };

            float out_acc = 0.0f;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
            {
                const unsigned chunk = min(16u, kb - p_base);
                const bool active_p0 = (p0_slot < chunk);
                const bool active_p1 = (p1_slot < chunk);
                float al0[4] = {}, ah0[4] = {}, al1[4] = {}, ah1[4] = {};
                if (active_p0)
                {
                    uint4 q0c{}, q1c{};
                    uint32_t prc = 0u, src = 0u;
                    const unsigned b_start_me = (p_base + hw) * bps;
                    if ((hi_hw ? active_p1 : active_p0) && b_start_me < blocks)
                        ldw(b_start_me, true, q0c, q1c, prc, src);
#pragma unroll 1
                    for (unsigned bi = 0u; bi < bps; ++bi)
                    {
                        const unsigned b_me = b_start_me + bi;
                        const bool v0 = ((p_base + p0_slot) * bps + bi) < blocks;
                        const bool v1 = active_p1 && (((p_base + p1_slot) * bps + bi) < blocks);
                        if (!v0 && !v1)
                            break;
                        const bool v_me = hi_hw ? v1 : v0;

                        auto *raw_hw = reinterpret_cast<uint4 (*)[2][32]>(sh.s16k.s.w_u4)[warp][hi_hw];
                        if (v_me)
                        {
                            raw_hw[hl] = q0c;
                            if (hl < kVec16 - 16u)
                                raw_hw[16u + hl] = q1c;
                            // Decode metadata ONCE per col into bank-conflict-free w_slo/w_shi.
                            if constexpr (CB == 7u)
                            {
                                const unsigned bit = hl * 12u, wi = bit >> 5;
                                const uint32_t cl = __shfl_sync(0xffffffffu, prc, hi_hw * 16u + wi);
                                const uint32_t ch = __shfl_sync(0xffffffffu, prc, hi_hw * 16u + wi + 1u);
                                const auto dm_sb = sb_ns::decodeSuperblockMetadata<7u>(
                                    __funnelshift_r(cl, ch, bit & 31u) & 0xFFFu, src);
                                const auto mws = grouped_verifier::decodeBlockScaleOnce<7u>(
                                    dm_sb.primary, dm_sb.secondary, 0u, uint16_t{0});
                                sh.s16k.s.w_slo[warp][lane] = mws.s_lo;
                                sh.s16k.s.w_shi[warp][lane] = mws.s_hi;
                            }
                            else
                            {
                                const auto dm_sb = sb_ns::decodeSuperblockMetadata<8u>(
                                    static_cast<uint16_t>(prc), static_cast<uint16_t>(src));
                                const auto mws = grouped_verifier::decodeBlockScaleOnce<8u>(
                                    dm_sb.primary, dm_sb.secondary, 0u, uint16_t{0});
                                sh.s16k.s.w_slo[warp][lane] = mws.s_lo;
                                sh.s16k.s.w_shi[warp][lane] = mws.s_hi;
                            }

                            // Issue NEXT block NOW into same regs (overlaps with activation stage + decode + MMA).
                            if (bi + 1u < bps && (b_me + 1u) < blocks)
                                ldw(b_me + 1u, false, q0c, q1c, prc, src);

                            if (static_cast<int>(hl) < live_rows)
                            {
                                const unsigned ablk = block_major
                                    ? (b_me * row_cap + hl)
                                    : (hl * blocks + b_me);
                                const uint4 *a4 = reinterpret_cast<const uint4 *>(ac + (static_cast<std::size_t>(ablk) << 5));
                                const uint4 al = __ldg(a4);
                                const uint4 ah = __ldg(a4 + 1);
                                sh.s16k.s.a_u4[hw][hl][0u ^ (hl & 1u)] = al;
                                sh.s16k.s.a_u4[hw][hl][1u ^ (hl & 1u)] = ah;
                                if constexpr (CB == 7u)
                                {
                                    if (a_sums != nullptr)
                                    {
                                        sh.s16k.s.a_smf[hw][hl] = static_cast<float>(__ldg(a_sums + ablk));
                                    }
                                    else
                                    {
                                        int32_t sm = __dp4a(static_cast<int32_t>(al.x), 0x01010101, 0);
                                        sm = __dp4a(static_cast<int32_t>(al.y), 0x01010101, sm);
                                        sm = __dp4a(static_cast<int32_t>(al.z), 0x01010101, sm);
                                        sm = __dp4a(static_cast<int32_t>(al.w), 0x01010101, sm);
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
                        }
                        __syncwarp(0xffffffffu);

                        auto run_part = [&](unsigned p_idx, unsigned p_slot,
                                            float (&al)[4], float (&ah)[4]) __attribute__((always_inline)) {
                            const uint32_t *rw = reinterpret_cast<const uint32_t *>(
                                reinterpret_cast<uint4 (*)[2][32]>(sh.s16k.s.w_u4)[warp][p_idx]);
                            const unsigned off0 = lr * kStrideW;
                            const unsigned off1 = (lr + 8u) * kStrideW;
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
                            const uint32_t aL_addr = static_cast<uint32_t>(
                                __cvta_generic_to_shared(&sh.s16k.s.a_u4[p_slot][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]));
                            const unsigned wo = p_idx * 16u;
                            if constexpr (CB == 7u)
                            {
                                uint32_t xbL[2];
                                grouped_verifier::verifierLdmatrixX2(xbL, aL_addr);
                                int32_t dl[4] = {};
                                grouped_verifier::mmaM16N8K32(dl, wa, xbL);
                                int32_t dh[4] = {};
                                if (live_rows > 8)
                                {
                                    uint32_t xbH[2];
                                    grouped_verifier::verifierLdmatrixX2(xbH, aL_addr + 256u);
                                    grouped_verifier::mmaM16N8K32(dh, wa, xbH);
                                }
                                const float d0 = sh.s16k.s.w_slo[warp][wo + lr];
                                const float m0 = sh.s16k.s.w_shi[warp][wo + lr];
                                const float d1 = sh.s16k.s.w_slo[warp][wo + lr + 8u];
                                const float m1 = sh.s16k.s.w_shi[warp][wo + lr + 8u];
                                const float sc0L = sh.s16k.s.a_sc[p_slot][r_c0];
                                const float sc1L = sh.s16k.s.a_sc[p_slot][r_c0 + 1u];
                                const float sm0L = sh.s16k.s.a_smf[p_slot][r_c0];
                                const float sm1L = sh.s16k.s.a_smf[p_slot][r_c0 + 1u];
                                al[0] = __fadd_rn(al[0], evalQ5f(dl[0], sc0L, d0, m0, sm0L));
                                al[1] = __fadd_rn(al[1], evalQ5f(dl[1], sc1L, d0, m0, sm1L));
                                al[2] = __fadd_rn(al[2], evalQ5f(dl[2], sc0L, d1, m1, sm0L));
                                al[3] = __fadd_rn(al[3], evalQ5f(dl[3], sc1L, d1, m1, sm1L));
                                if (live_rows > 8)
                                {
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
                                uint32_t xbL[2];
                                grouped_verifier::verifierLdmatrixX2(xbL, aL_addr);
                                int32_t dl[4], dh[4];
                                mmaM16N8K16Zero(dl, wa[0], wa[1], xbL[0]);
                                mmaM16N8K16Zero(dh, wa[2], wa[3], xbL[1]);
                                const float sc0L = sh.s16k.s.a_sc[p_slot][r_c0];
                                const float sc1L = sh.s16k.s.a_sc[p_slot][r_c0 + 1u];
                                {
                                    const float d0 = sh.s16k.s.w_slo[warp][wo + lr];
                                    const float m0 = sh.s16k.s.w_shi[warp][wo + lr];
                                    al[0] = __fadd_rn(al[0], device_native_quantised_contract::dualScaleBlock(dl[0], dh[0], d0, m0, sc0L));
                                    al[1] = __fadd_rn(al[1], device_native_quantised_contract::dualScaleBlock(dl[1], dh[1], d0, m0, sc1L));
                                }
                                {
                                    const float d1 = sh.s16k.s.w_slo[warp][wo + lr + 8u];
                                    const float m1 = sh.s16k.s.w_shi[warp][wo + lr + 8u];
                                    al[2] = __fadd_rn(al[2], device_native_quantised_contract::dualScaleBlock(dl[2], dh[2], d1, m1, sc0L));
                                    al[3] = __fadd_rn(al[3], device_native_quantised_contract::dualScaleBlock(dl[3], dh[3], d1, m1, sc1L));
                                }
                                if (live_rows > 8)
                                {
                                    grouped_verifier::verifierLdmatrixX2(xbL, aL_addr + 256u);
                                    mmaM16N8K16Zero(dl, wa[0], wa[1], xbL[0]);
                                    mmaM16N8K16Zero(dh, wa[2], wa[3], xbL[1]);
                                    const float sc0H = sh.s16k.s.a_sc[p_slot][8u + r_c0];
                                    const float sc1H = sh.s16k.s.a_sc[p_slot][9u + r_c0];
                                    {
                                        const float d0 = sh.s16k.s.w_slo[warp][wo + lr];
                                        const float m0 = sh.s16k.s.w_shi[warp][wo + lr];
                                        ah[0] = __fadd_rn(ah[0], device_native_quantised_contract::dualScaleBlock(dl[0], dh[0], d0, m0, sc0H));
                                        ah[1] = __fadd_rn(ah[1], device_native_quantised_contract::dualScaleBlock(dl[1], dh[1], d0, m0, sc1H));
                                    }
                                    {
                                        const float d1 = sh.s16k.s.w_slo[warp][wo + lr + 8u];
                                        const float m1 = sh.s16k.s.w_shi[warp][wo + lr + 8u];
                                        ah[2] = __fadd_rn(ah[2], device_native_quantised_contract::dualScaleBlock(dl[2], dh[2], d1, m1, sc0H));
                                        ah[3] = __fadd_rn(ah[3], device_native_quantised_contract::dualScaleBlock(dl[3], dh[3], d1, m1, sc1H));
                                    }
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
#pragma unroll
                    for (unsigned po = 0u; po < 16u; ++po)
                        if (po < chunk) out_acc = __fadd_rn(out_acc, sh.s16k.part[po][or0][oc]);
                }
                if (p_base + 16u < kb)
                    __syncthreads();
            }
            const unsigned or0 = tid >> 4;
            const unsigned oc = tid & 15u;
            if (static_cast<int>(or0) < live_rows)
                proj.output[static_cast<std::size_t>(or0) * n + col0 + oc] = out_acc;
#else
            (void)proj; (void)col0; (void)block_major; (void)row_cap; (void)live_rows; (void)ac; (void)as; (void)a_sums; (void)sh;
#endif
        }

        /** @brief Block-major 1-ahead coalesced uint4 + XOR ldmatrix.x4 Q8_0 32-col tile with optional inline ShortConv1d.
         *  Caller guarantees block_major layout, live_rows >= 2, col0 + 32 <= w.n, and 16B-aligned payload on sm_80+. */
        template <bool AllowConv>
        __device__ __forceinline__ void fastQ8Tile32Pref(
            const GroupedVerifierGDNInvocation &inv,
            const VerifierProjection &proj,
            unsigned col0,
            int live_rows,
            const int8_t *__restrict__ ac,
            const float *__restrict__ as,
            VerifierGDNShared &sh)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            {
                const unsigned kb = static_cast<unsigned>(proj.k_partitions);
                const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
                const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
                const std::size_t rc_s = static_cast<std::size_t>(inv.row_capacity);
                const unsigned tid = threadIdx.x;
                const unsigned warp = tid >> 5;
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
                                if (static_cast<int>(wc) < live_rows)
                                    sh.s32.s.a_u4[warp][wc][wh ^ (wc & 1u)] = __ldg(
                                        reinterpret_cast<const uint4 *>(ac + static_cast<std::size_t>(b) * rc_s * 32u) + lane);
                                if (static_cast<int>(lane) < live_rows)
                                    sh.s32.s.a_sc[warp][lane] = __ldg(as + static_cast<std::size_t>(b) * rc_s + lane);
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
#pragma unroll
                            for (unsigned po = 0u; po < 8u; ++po) if (po < chunk) ps = __fadd_rn(ps, sh.s32.part[po][or0][oc]);
                            o0 = __fadd_rn(o0, ps);
                        }
                        if (static_cast<int>(or0 + 8u) < live_rows)
                        {
                            float ps = 0.0f;
#pragma unroll
                            for (unsigned po = 0u; po < 8u; ++po) if (po < chunk) ps = __fadd_rn(ps, sh.s32.part[po][or0 + 8u][oc]);
                            o1 = __fadd_rn(o1, ps);
                        }
                        pb += 1u;
                    }
                    else
                    {
                        if (static_cast<int>(or0) < live_rows)
                        {
#pragma unroll
                            for (unsigned po = 0u; po < 8u; ++po) if (po < chunk) o0 = __fadd_rn(o0, sh.s32.part[po][or0][oc]);
                        }
                        if (static_cast<int>(or0 + 8u) < live_rows)
                        {
#pragma unroll
                            for (unsigned po = 0u; po < 8u; ++po) if (po < chunk) o1 = __fadd_rn(o1, sh.s32.part[po][or0 + 8u][oc]);
                        }
                        pb += 8u;
                    }
                    if (pb < kb) __syncthreads();
                }
                if constexpr (AllowConv)
                {
                    const std::uint32_t *s_chk = inv.serving_seats;
#if defined(__CUDA_ARCH__)
                    asm volatile("" : "+l"(s_chk));
#endif
                    if (!(s_chk != nullptr && (inv.serving_request_count > 1 || inv.serving_conv_trace != nullptr)))
                    {
                        __syncthreads();
                        auto *hist = reinterpret_cast<float (*)[32]>(&sh.s32.part[0][0][0]);
                        if (tid < 96u)
                        {
                            const unsigned cc = tid / 3u;
                            hist[tid - cc * 3u][cc] = inv.convStatePtr()[static_cast<std::size_t>(col0) * 3u + tid];
                        }
                        if (static_cast<int>(or0) < live_rows)
                        {
                            stGlobalCsF32(proj.output + static_cast<std::size_t>(or0) * n + col0 + oc, o0);
                            hist[3u + or0][oc] = o0;
                        }
                        if (static_cast<int>(or0 + 8u) < live_rows)
                        {
                            stGlobalCsF32(proj.output + static_cast<std::size_t>(or0 + 8u) * n + col0 + oc, o1);
                            hist[3u + or0 + 8u][oc] = o1;
                        }
                        __syncthreads();
                        shortConv1dSiluTileColsParallel<true, true>(inv, col0, 32u, live_rows, sh.s32.part);
                        return;
                    }
                }
                if (static_cast<int>(or0) < live_rows) proj.output[static_cast<std::size_t>(or0) * n + col0 + oc] = o0;
                if (static_cast<int>(or0 + 8u) < live_rows) proj.output[static_cast<std::size_t>(or0 + 8u) * n + col0 + oc] = o1;
            }
#else
            (void)inv; (void)proj; (void)col0; (void)live_rows; (void)ac; (void)as; (void)sh;
#endif
        }

        /** @brief Phase 4 non-overlaid continuous cross-p_base prefetched 16-col Q8_0 ssm_out tile (660 GB/s). */
        __device__ __forceinline__ void fastOutQ8Tile16Pref(
            const GroupedVerifierGDNInvocation &inv,
            const VerifierProjection &proj,
            unsigned col0,
            bool block_major,
            int live_rows,
            const int8_t *__restrict__ ac,
            const float *__restrict__ as,
            VerifierGDNShared &sh)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            if (block_major && live_rows >= 2 && (col0 + 16u <= n) && ((col0 & 15u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(w.payload) & 15u) == 0u))
            {
                const unsigned kb = static_cast<unsigned>(proj.k_partitions);
                const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
                const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
                const std::size_t rc_s = static_cast<std::size_t>(inv.row_capacity);
                const unsigned tid = threadIdx.x;
                // Break cross-phase ptxas CSE of `warp << 10` across P1..P4 (0B spills on E0/E5 with P3-M4v2/M5 Common.cuh).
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
#pragma unroll
                        for (unsigned po = 0u; po < 8u; ++po)
                            if (po < chunk) out_acc = __fadd_rn(out_acc, sh.s16.part[po][or0][oc]);
                    }
                    if (pb + 8u < kb) __syncthreads();
                }
                if (static_cast<int>(or0) < live_rows)
                    proj.output[static_cast<std::size_t>(or0) * n + col0 + oc] = out_acc;
                return;
            }
#endif
            grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(proj, col0, live_rows, ac, as, sh.proj);
        }
    } // namespace detail

    /**
     * @brief Persistent cooperative M = 1..16 MTP Grouped Verifier GDN megakernel (1 launch/layer).
     *
     * Strictly 0-ULP bit-equivalent to serial M=1 `CUDARetainedGDN` across every row m in [0, live_rows).
     */
    template <VerifierGDNCodebookMode Mode>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    __global__ __launch_bounds__(256, 1)
#else
    __global__ __launch_bounds__(256, Mode == VerifierGDNCodebookMode::GeneralCompat ? 1 : 2)
#endif
    void cudaGroupedVerifierGDNKernel(const __grid_constant__ GroupedVerifierGDNInvocation inv)
    {
        constexpr bool kCompat = (Mode == VerifierGDNCodebookMode::GeneralCompat);
        constexpr uint8_t kHcUpCb = (Mode == VerifierGDNCodebookMode::Q5_Q5_HC6) ? 8u : 19u;
        constexpr uint8_t kQkvCb =
            (Mode == VerifierGDNCodebookMode::Q8Only || Mode == VerifierGDNCodebookMode::Q8_Q6 ||
             Mode == VerifierGDNCodebookMode::Q8_Q6_Q8) ? 19u :
            (Mode == VerifierGDNCodebookMode::Q6_Q8 || Mode == VerifierGDNCodebookMode::Q6_Q6) ? 8u : 7u;
        constexpr uint8_t kZCb =
            (Mode == VerifierGDNCodebookMode::Q5_Q6_Q8 || Mode == VerifierGDNCodebookMode::Q5_Q6_Q5 ||
             Mode == VerifierGDNCodebookMode::Q5_Q6_Q6 || Mode == VerifierGDNCodebookMode::Q8_Q6_Q8) ? 8u : kQkvCb;
        constexpr uint8_t kOutCb =
            (Mode == VerifierGDNCodebookMode::Q6_Q6 || Mode == VerifierGDNCodebookMode::Q8_Q6 ||
             Mode == VerifierGDNCodebookMode::Q5_Q6_Q6) ? 8u :
            (Mode == VerifierGDNCodebookMode::Q5_Q5 || Mode == VerifierGDNCodebookMode::Q5_Q5_HC6 ||
             Mode == VerifierGDNCodebookMode::Q5_Q6_Q5) ? 7u : 19u;

        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ detail::VerifierGDNShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        auto *sb = static_cast<unsigned char *>(inv.scratch);

        // ---------------------------------------------------------------------
        // Phase 1: Roofline Multi-row exact HC Prefix
        // ---------------------------------------------------------------------
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
            auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
            const bool has_quant_inj_p1 = (inv.injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const bool bm_p1 =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                (live_rows >= 2) && (inv.hidden == 2048 || inv.hidden == 2560) && !has_quant_inj_p1 &&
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
            const unsigned qkv_n_eff = inv.qkv.isFloating()
                ? static_cast<unsigned>(inv.qkv.float_n) : static_cast<unsigned>(inv.qkv.weights.n);
            const unsigned z_n_eff = inv.z.isFloating()
                ? static_cast<unsigned>(inv.z.float_n) : static_cast<unsigned>(inv.z.weights.n);
            const unsigned hd_slots1 = qkv_n_eff / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots2 = (inv.z.output != nullptr)
                ? (z_n_eff / static_cast<unsigned>(inv.low_rank))
                : 0u;
            const bool use_allwarp_hd_2buf = (!inv.hc_down.isFloating()) && (inv.hc_down.weights.codebook_id == 19u) &&
                (hd_kb >= 8u) && ((static_cast<unsigned>(inv.low_rank) & 15u) == 0u) &&
                (hd_kb <= hd_slots0 + hd_slots1) && (num_ctas >= 1);

            if constexpr (!kCompat)
            {
                detail::fastPhaseHCDown16ColLdm(
                    inv.hc_down, live_rows, inv.row_capacity, bm_p1, inv.hidden, inv.low_rank,
                    hd_slots0, inv.read_logits_out, inv.qkv.output, hd_slots1,
                    use_allwarp_hd_2buf ? nullptr : inv.z.output,
                    use_allwarp_hd_2buf ? 0u : hd_slots2,
                    has_float_inj, has_quant_inj, inv.normalized_out,
                    inv.hc_injection.floating_weights, static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.injection_out, inv.hc_injection_quant, norm_codes, norm_scales,
                    sh, cta_id, num_ctas);
            }
            else if (use_allwarp_hd_2buf)
            {
                grouped_verifier::phaseVerifierHCDownAndInj<true>(
                    inv.hc_down, live_rows, inv.hidden, inv.low_rank,
                    hd_slots0, inv.read_logits_out, inv.qkv.output, hd_slots1,
                    has_float_inj, has_quant_inj, inv.normalized_out,
                    inv.hc_injection.floating_weights, static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.injection_out, inv.hc_injection_quant, norm_codes, norm_scales,
                    sh.proj, cta_id, num_ctas);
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
                        grouped_verifier::verifierProjectTile32Dynamic(
                            inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                }
            }
            grid.sync();

            auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
            auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
            auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
            auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
            if constexpr (!kCompat)
            {
                detail::fastHCDownReduce2BufSiluTwoTerm(
                    sh, live_rows, inv.low_rank, hd_kb,
                    hd_slots0, inv.read_logits_out,
                    hd_slots1, inv.qkv.output,
                    use_allwarp_hd_2buf ? 0u : hd_slots2,
                    use_allwarp_hd_2buf ? nullptr : inv.z.output,
                    inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            else if (use_allwarp_hd_2buf)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    live_rows, inv.low_rank, hd_kb, hd_slots0, inv.read_logits_out,
                    hd_slots1, inv.qkv.output, inv.hc_down.output,
                    (retained_prefill::isFloatingWeightEncoding(inv.hc_up_float.encoding) && inv.activated_down_out == nullptr)
                        ? inv.hc_down.output : inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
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

            constexpr bool kNeedP2Sums = false;

            if constexpr (!kCompat)
            {
                std::int16_t *p1_sums = nullptr;
                bool bm_p2_w = false;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if constexpr (kQkvCb == 19u && kZCb == 19u)
                {
                    bm_p2_w = (live_rows >= 2) &&
                        detail::q8FastEligible32(inv.qkv.weights) &&
                        detail::q8FastEligible32(inv.z.weights);
                }
                else if constexpr (kQkvCb == 19u && (kZCb == 7u || kZCb == 8u))
                {
                    bm_p2_w = (live_rows >= 2) &&
                        detail::q8FastEligible32(inv.qkv.weights) &&
                        detail::q56FastEligible<kZCb, 32u>(inv.z.weights);
                }
                else if constexpr ((kQkvCb == 7u || kQkvCb == 8u) && (kZCb == 7u || kZCb == 8u))
                {
                    bm_p2_w = (live_rows >= 2) &&
                        detail::q56FastEligible<kQkvCb, 32u>(inv.qkv.weights) &&
                        detail::q56FastEligible<kZCb, 32u>(inv.z.weights);
                }
#endif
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
                        auto *mixed_fp16 = (inv.alpha_weights != nullptr || inv.beta_weights != nullptr)
                            ? reinterpret_cast<__half *>(sb_u + inv.scratch_off[8])
                            : nullptr;
                        detail::fastHCUpReadQ8Fused80<kNeedP2Sums, false>(
                            sh, inv.hc_up_weights, live_rows, inv.row_capacity, bm_p2_w,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                            inv.normalized_out, inv.read_logits_out, inv.mixed_out, mixed_fp16,
                            reinterpret_cast<int8_t *>(sb_u + inv.scratch_off[6]),
                            reinterpret_cast<float *>(sb_u + inv.scratch_off[7]),
                            p1_sums, static_cast<unsigned>(cta_id));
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
                        auto *mixed_fp16 = (inv.alpha_weights != nullptr || inv.beta_weights != nullptr)
                            ? reinterpret_cast<__half *>(sb_r + inv.scratch_off[8])
                            : nullptr;
                        detail::fastHCReadNormQ8Exact<kNeedP2Sums>(
                            live_rows, inv.row_capacity, bm_p2_w, inv.hidden, inv.normalized_out, inv.read_logits_out,
                            inv.mixed_out, mixed_fp16,
                            reinterpret_cast<int8_t *>(sb_r + inv.scratch_off[6]),
                            reinterpret_cast<float *>(sb_r + inv.scratch_off[7]),
                            p1_sums, cta_id, num_ctas);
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
                    auto *mixed_fp16 = (inv.alpha_weights != nullptr || inv.beta_weights != nullptr)
                        ? reinterpret_cast<__half *>(sb_r + inv.scratch_off[8])
                        : nullptr;
                    detail::fastHCReadNormQ8Exact<kNeedP2Sums>(
                        live_rows, inv.row_capacity, bm_p2_w, inv.hidden, inv.normalized_out, inv.read_logits_out,
                        inv.mixed_out, mixed_fp16,
                        reinterpret_cast<int8_t *>(sb_r + inv.scratch_off[6]),
                        reinterpret_cast<float *>(sb_r + inv.scratch_off[7]),
                        p1_sums, cta_id, num_ctas);
                    grid.sync();
                }
            }
            else
            {
                auto *q8_codes   = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
                auto *q8_scales  = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
                auto *mixed_fp16 = (inv.alpha_weights != nullptr || inv.beta_weights != nullptr)
                    ? reinterpret_cast<__half *>(sb + inv.scratch_off[8])
                    : nullptr;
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
                grouped_verifier::verifierHCReadNormQ8(
                    sh.proj, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                    false, nullptr, 0.0f, false, nullptr,
                    q8_codes, q8_scales, nullptr, nullptr, cta_id, num_ctas, mixed_fp16);
                grid.sync();
            }
        }

        // ---------------------------------------------------------------------
        // Phase 2 + 3a: 98%-Balanced QKV + Z + Overlapped AB + Fused ShortConv1d + SiLU (-1 grid.sync()!)
        // ---------------------------------------------------------------------
        {
            const int lr2 = inv.live_rows ? *inv.live_rows : inv.row_capacity;
            const unsigned cta2 = blockIdx.x;
            const unsigned gd2 = gridDim.x;
            unsigned qz_rem = 0u;

            // Compute qz_rem up front so L2-hot alpha_alt/beta_alt can run at TOP of P2
            // (before 15.5 MB of QKV+Z weights evict mixed_out from L2!), using 1 parallel
            // 256-thread DRAM burst per column (5.1 KB -> ~0.45 us vs 20 serial round-trips = 9 us!).
            if constexpr (!kCompat)
            {
                const unsigned qkv_t0 = (static_cast<unsigned>(inv.qkv.weights.n) + 31u) >> 5;
                const unsigned z_t0   = (static_cast<unsigned>(inv.z.weights.n) + 31u) >> 5;
                // Place AlphaBeta on the trailing 1-tile CTAs (after QKV+Z 32-col tiles mod gd2) -> hidden behind 2-tile CTAs.
                const unsigned pre_rem = (qkv_t0 + z_t0) % gd2;
                const bool run_a = (inv.alpha_output != nullptr && inv.alpha_weights == nullptr &&
                                    inv.alpha_alt.encoding != WeightEncoding::Absent);
                const bool run_b = (inv.beta_output != nullptr && inv.beta_weights == nullptr &&
                                    inv.beta_alt.encoding != WeightEncoding::Absent);
                if (run_a || run_b)
                {
                    const auto enc_a = static_cast<std::uint8_t>(inv.alpha_alt.encoding);
                    const auto enc_b = static_cast<std::uint8_t>(inv.beta_alt.encoding);
                    const bool enc_ok = (!run_a || enc_a == 2u || enc_a == 3u || enc_a == 4u) &&
                                        (!run_b || enc_b == 2u || enc_b == 3u || enc_b == 4u);
                    const unsigned a_cols = run_a ? static_cast<unsigned>(inv.n_v_heads) : 0u;
                    const unsigned b_cols = run_b ? static_cast<unsigned>(inv.n_v_heads) : 0u;
                    const unsigned tot_cols = a_cols + b_cols;
                    if (enc_ok && (lr2 >= 4) && ((inv.n_v_heads & 3) == 0) &&
                        ((inv.hidden & 3) == 0) && (inv.hidden <= 4096) &&
                        (tot_cols > 0u) && (tot_cols <= gd2))
                    {
                        const unsigned ab_id = (cta2 + gd2 - pre_rem) % gd2;
                        if (ab_id < tot_cols)
                        {
                            const bool is_b = (ab_id >= a_cols);
                            const int col = static_cast<int>(is_b ? (ab_id - a_cols) : ab_id);
                            const auto &f_desc = is_b ? inv.beta_alt : inv.alpha_alt;
                            float *f_out = is_b ? inv.beta_output : inv.alpha_output;
                            detail::fastFloatRouterProjection1ColSmem(
                                inv.mixed_out, f_desc.floating_weights,
                                static_cast<std::uint8_t>(f_desc.encoding),
                                f_out, lr2, col, inv.n_v_heads, inv.hidden,
                                reinterpret_cast<float4 *>(&sh.s32.part[0][0][0]));
                        }
                    }
                }
            }

            if constexpr (kCompat)
            {
                auto *sb2 = static_cast<unsigned char *>(inv.scratch);
                auto *q8_codes  = reinterpret_cast<int8_t *>(sb2 + inv.scratch_off[6]);
                auto *q8_scales = reinterpret_cast<float *>(sb2 + inv.scratch_off[7]);
                const unsigned qkv_tiles = inv.qkv.isFloating() ? 0u : ((static_cast<unsigned>(inv.qkv.weights.n) + 15u) >> 4);
                const unsigned z_tiles = inv.z.isFloating() ? 0u : ((static_cast<unsigned>(inv.z.weights.n) + 15u) >> 4);
                const unsigned qz_tiles = qkv_tiles + z_tiles;
                qz_rem = qz_tiles % gd2;
                for (unsigned tile = cta2; tile < qz_tiles; tile += gd2)
                {
                    const bool is_qkv = (tile < qkv_tiles);
                    const VerifierProjection *proj_p = is_qkv ? &inv.qkv : &inv.z;
                    const unsigned col_base = (is_qkv ? tile : (tile - qkv_tiles)) << 4;
                    grouped_verifier::verifierTile16Dp4aRow8Dynamic(
                        *proj_p, col_base, lr2, q8_codes, q8_scales, sh.proj);
                }
                if (inv.qkv.isFloating())
                {
                    __syncthreads();
                    grouped_verifier::runVerifierFloatProjection(
                        inv.mixed_out, inv.qkv, inv.qkv.output, nullptr,
                        lr2, inv.qkv.float_n, static_cast<int>(cta2), static_cast<int>(gd2), sh.norm_256);
                }
                if (inv.z.isFloating())
                {
                    __syncthreads();
                    grouped_verifier::runVerifierFloatProjection(
                        inv.mixed_out, inv.z, inv.z.output, nullptr,
                        lr2, inv.z.float_n, static_cast<int>(cta2), static_cast<int>(gd2), sh.norm_256);
                }
            }
            else
            {
                if constexpr (kQkvCb == 19u && kZCb == 19u)
                {
                    auto *sb2 = static_cast<unsigned char *>(inv.scratch);
                    auto *q8_codes  = reinterpret_cast<int8_t *>(sb2 + inv.scratch_off[6]);
                    auto *q8_scales = reinterpret_cast<float *>(sb2 + inv.scratch_off[7]);
                    const bool bm_q8 =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        (lr2 >= 2) &&
                        ((static_cast<unsigned>(inv.qkv.weights.n) & 31u) == 0u) &&
                        ((static_cast<unsigned>(inv.z.weights.n) & 31u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(inv.qkv.weights.payload) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(inv.z.weights.payload) & 15u) == 0u);
#else
                        false;
#endif
                    if (bm_q8)
                    {
#pragma unroll 1
                        for (unsigned col0 = cta2 << 5; col0 < static_cast<unsigned>(inv.qkv.weights.n); col0 += (gd2 << 5))
                        {
                            detail::fastQ8Tile32Pref<true>(inv, inv.qkv, col0, lr2, q8_codes, q8_scales, sh);
                            __syncthreads();
                        }
                        const unsigned qkv_tiles = (static_cast<unsigned>(inv.qkv.weights.n) + 31u) >> 5;
                        const unsigned z_gen0 = (cta2 < qkv_tiles)
                            ? (cta2 + gd2 * ((qkv_tiles - cta2 + gd2 - 1u) / gd2))
                            : cta2;
#pragma unroll 1
                        for (unsigned col0 = (z_gen0 - qkv_tiles) << 5; col0 < static_cast<unsigned>(inv.z.weights.n); col0 += (gd2 << 5))
                        {
                            detail::fastQ8Tile32Pref<false>(inv, inv.z, col0, lr2, q8_codes, q8_scales, sh);
                            __syncthreads();
                        }
                    }
                    else
                    {
                        const unsigned qkv_t16 = (static_cast<unsigned>(inv.qkv.weights.n) + 15u) >> 4;
                        const unsigned z_t16   = (static_cast<unsigned>(inv.z.weights.n) + 15u) >> 4;
                        const unsigned tot_t16 = qkv_t16 + z_t16;
#pragma unroll 1
                        for (unsigned tile = cta2; tile < tot_t16; tile += gd2)
                        {
                            const bool is_qkv = (tile < qkv_t16);
                            const VerifierProjection &proj = is_qkv ? inv.qkv : inv.z;
                            const unsigned col_base = (is_qkv ? tile : (tile - qkv_t16)) << 4;
                            grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                                proj, col_base, lr2, q8_codes, q8_scales, sh.proj);
                            __syncthreads();
                            if (is_qkv && !inv.isMultiOrDraftServing())
                            {
                                detail::shortConv1dSiluTileColsParallel<false>(inv, col_base, 16u, lr2, sh.s32.part);
                                __syncthreads();
                            }
                        }
                    }
                    const unsigned qkv_tiles = (static_cast<unsigned>(inv.qkv.weights.n) + 31u) >> 5;
                    const unsigned z_tiles = (static_cast<unsigned>(inv.z.weights.n) + 31u) >> 5;
                    qz_rem = (qkv_tiles + z_tiles) % gd2;
                }
                else if constexpr (kQkvCb == 19u && (kZCb == 7u || kZCb == 8u))
                {
                    // Mixed QKV=Q8_0 (19u) + Z=Q5_K/Q6_K (7u/8u), e.g. UD-IQ2_XS & UD-Q2_K_XL (36/36 GDN layers).
                    // Separate lexical scopes keep QKV live state disjoint from Z (0B spills, 160 CTAs on sm_86).
                    {
                        auto *sb_q = static_cast<unsigned char *>(inv.scratch);
                        auto *q8_codes  = reinterpret_cast<int8_t *>(sb_q + inv.scratch_off[6]);
                        auto *q8_scales = reinterpret_cast<float *>(sb_q + inv.scratch_off[7]);
                        const bool bm_q8 =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            (lr2 >= 2) &&
                            detail::q8FastEligible32(inv.qkv.weights) &&
                            detail::q56FastEligible<kZCb, 32u>(inv.z.weights);
#else
                            false;
#endif
                        if (bm_q8)
                        {
#pragma unroll 1
                            for (unsigned col0 = blockIdx.x << 5;
                                 col0 < static_cast<unsigned>(inv.qkv.weights.n);
                                 col0 += (gridDim.x << 5))
                            {
                                detail::fastQ8Tile32Pref<true>(inv, inv.qkv, col0, lr2, q8_codes, q8_scales, sh);
                                __syncthreads();
                            }
                        }
                        else
                        {
#pragma unroll 1
                            for (unsigned col_base = blockIdx.x << 4;
                                 col_base < static_cast<unsigned>(inv.qkv.weights.n);
                                 col_base += (gridDim.x << 4))
                            {
                                grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                                    inv.qkv, col_base, lr2, q8_codes, q8_scales, sh.proj);
                                __syncthreads();
                                if (!inv.isMultiOrDraftServing())
                                {
                                    detail::shortConv1dSiluTileColsParallel<false>(
                                        inv, col_base, 16u, lr2, sh.s32.part);
                                    __syncthreads();
                                }
                            }
                        }
                    }
                    {
                        const bool q_ok =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            detail::q8FastEligible32(inv.qkv.weights);
#else
                            false;
#endif
                        const bool z_ok = detail::q56FastEligible<kZCb, 32u>(inv.z.weights);
                        const unsigned z_n = static_cast<unsigned>(inv.z.weights.n);
                        if (z_ok)
                        {
                            const unsigned qt = (static_cast<unsigned>(inv.qkv.weights.n) + 31u) >> 5;
                            unsigned t = blockIdx.x;
#pragma unroll 1
                            while (t < qt)
                                t += gridDim.x;
                            unsigned z_state = ((t - qt) << 5) | (((lr2 >= 2) && q_ok) ? 2u : 0u);
#pragma unroll 1
                            while ((z_state & ~7u) < static_cast<unsigned>(inv.z.weights.n))
                            {
                                const unsigned col0 = z_state & ~7u;
                                const bool is_bm = (z_state & 2u) != 0u;
                                detail::fastQ56Tile32Pref<kZCb, false>(
                                    inv, inv.z, col0, is_bm, lr2, nullptr, nullptr, sh);
                                __syncthreads();
                                z_state += (gridDim.x << 5);
                            }
                        }
                        else
                        {
#pragma unroll 1
                            for (unsigned col_base = blockIdx.x << 4;
                                 col_base < static_cast<unsigned>(inv.z.weights.n);
                                 col_base += (gridDim.x << 4))
                            {
                                const auto *sb_z = static_cast<const unsigned char *>(inv.scratch);
                                grouped_verifier::verifierTile16Dp4aRow8<kZCb, false, false>(
                                    inv.z, col_base, lr2,
                                    reinterpret_cast<const int8_t *>(sb_z + inv.scratch_off[6]),
                                    reinterpret_cast<const float *>(sb_z + inv.scratch_off[7]),
                                    sh.proj);
                                __syncthreads();
                            }
                        }
                        qz_rem = (((static_cast<unsigned>(inv.qkv.weights.n) + 31u) >> 5) + ((z_n + 31u) >> 5)) % gridDim.x;
                    }
                }
                else
                {
                    // Topology-general grid-strided 32-col 1-ahead coalesced uint4 Q5_K/Q6_K tiles
                    // reading contiguous block-major Q8 activations when live_rows >= 2 (4x fewer L1/L2 cachelines).
                    // Separate QKV/Z scopes prevent holding eligibility flags live across QKV into Z (0B spills).
                    {
                        const bool q_ok = detail::q56FastEligible<kQkvCb, 32u>(inv.qkv.weights);
                        const bool z_ok = detail::q56FastEligible<kZCb, 32u>(inv.z.weights);
                        if (q_ok)
                        {
                            // Pack block_major flag into bit 1 of 32-aligned col0 (1 live scalar, 0B spills).
                            unsigned q_state = (blockIdx.x << 5) | (((lr2 >= 2) && z_ok) ? 2u : 0u);
#pragma unroll 1
                            while ((q_state & ~7u) < static_cast<unsigned>(inv.qkv.weights.n))
                            {
                                const unsigned col0 = q_state & ~7u;
                                const bool is_bm = (q_state & 2u) != 0u;
                                detail::fastQ56Tile32Pref<kQkvCb, true>(
                                    inv, inv.qkv, col0, is_bm, lr2, nullptr, nullptr, sh);
                                __syncthreads();
                                q_state += (gridDim.x << 5);
                            }
                        }
                        else
                        {
#pragma unroll 1
                            for (unsigned col_base = blockIdx.x << 4;
                                 col_base < static_cast<unsigned>(inv.qkv.weights.n);
                                 col_base += (gridDim.x << 4))
                            {
                                const auto *sb_q = static_cast<const unsigned char *>(inv.scratch);
                                grouped_verifier::verifierTile16Dp4aRow8<kQkvCb, false, false>(
                                    inv.qkv, col_base, lr2,
                                    reinterpret_cast<const int8_t *>(sb_q + inv.scratch_off[6]),
                                    reinterpret_cast<const float *>(sb_q + inv.scratch_off[7]),
                                    sh.proj);
                                __syncthreads();
                                if (!inv.isMultiOrDraftServing())
                                {
                                    detail::shortConv1dSiluTileColsParallel<false>(
                                        inv, col_base, 16u, lr2, sh.s32.part);
                                    __syncthreads();
                                }
                            }
                        }
                    }
                    {
                        const bool q_ok = detail::q56FastEligible<kQkvCb, 32u>(inv.qkv.weights);
                        const bool z_ok = detail::q56FastEligible<kZCb, 32u>(inv.z.weights);
                        const unsigned z_n = static_cast<unsigned>(inv.z.weights.n);
                        if (z_ok)
                        {
                            const unsigned qt = (static_cast<unsigned>(inv.qkv.weights.n) + 31u) >> 5;
                            unsigned t = blockIdx.x;
#pragma unroll 1
                            while (t < qt)
                                t += gridDim.x;
                            unsigned z_state = ((t - qt) << 5) | (((lr2 >= 2) && q_ok) ? 2u : 0u);
#pragma unroll 1
                            while ((z_state & ~7u) < static_cast<unsigned>(inv.z.weights.n))
                            {
                                const unsigned col0 = z_state & ~7u;
                                const bool is_bm = (z_state & 2u) != 0u;
                                detail::fastQ56Tile32Pref<kZCb, false>(
                                    inv, inv.z, col0, is_bm, lr2, nullptr, nullptr, sh);
                                __syncthreads();
                                z_state += (gridDim.x << 5);
                            }
                        }
                        else
                        {
#pragma unroll 1
                            for (unsigned col_base = blockIdx.x << 4;
                                 col_base < static_cast<unsigned>(inv.z.weights.n);
                                 col_base += (gridDim.x << 4))
                            {
                                const auto *sb_z = static_cast<const unsigned char *>(inv.scratch);
                                grouped_verifier::verifierTile16Dp4aRow8<kZCb, false, false>(
                                    inv.z, col_base, lr2,
                                    reinterpret_cast<const int8_t *>(sb_z + inv.scratch_off[6]),
                                    reinterpret_cast<const float *>(sb_z + inv.scratch_off[7]),
                                    sh.proj);
                                __syncthreads();
                            }
                        }
                        qz_rem = (((static_cast<unsigned>(inv.qkv.weights.n) + 31u) >> 5) + ((z_n + 31u) >> 5)) % gridDim.x;
                    }
                }
            }

            const unsigned ab_cta0 = (cta2 + gd2 - qz_rem) % gd2;
            const int lr_ab = inv.live_rows ? *inv.live_rows : inv.row_capacity;
            if (inv.alpha_weights != nullptr || inv.beta_weights != nullptr)
            {
                auto *mixed_fp16 = reinterpret_cast<__half *>(
                    static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[8]);
                const unsigned alpha_cols = (inv.alpha_output != nullptr && inv.alpha_weights != nullptr)
                    ? static_cast<unsigned>(inv.n_v_heads) : 0u;
                const unsigned beta_cols = (inv.beta_output != nullptr && inv.beta_weights != nullptr)
                    ? static_cast<unsigned>(inv.n_v_heads) : 0u;
                const unsigned total_ab = alpha_cols + beta_cols;
                if (ab_cta0 < total_ab)
                    __syncthreads();
                for (unsigned col_t = ab_cta0; col_t < total_ab; col_t += gd2)
                {
                    const bool is_a = (col_t < alpha_cols);
                    const unsigned col = is_a ? col_t : (col_t - alpha_cols);
                    const uint16_t *w_ab = is_a ? inv.alpha_weights : inv.beta_weights;
                    float *out_ab = is_a ? inv.alpha_output : inv.beta_output;
                    grouped_verifier::verifierHalfRowProjection(
                        mixed_fp16, w_ab, out_ab, lr_ab,
                        inv.n_v_heads, inv.hidden, sh.proj, static_cast<int>(col), inv.n_v_heads);
                }
            }
            {
                const bool run_a = (inv.alpha_output != nullptr && inv.alpha_weights == nullptr &&
                                    inv.alpha_alt.encoding != WeightEncoding::Absent);
                const bool run_b = (inv.beta_output != nullptr && inv.beta_weights == nullptr &&
                                    inv.beta_alt.encoding != WeightEncoding::Absent);
                const auto enc_a = static_cast<std::uint8_t>(inv.alpha_alt.encoding);
                const auto enc_b = static_cast<std::uint8_t>(inv.beta_alt.encoding);
                const bool enc_ok = (!run_a || enc_a == 2u || enc_a == 3u || enc_a == 4u) &&
                                    (!run_b || enc_b == 2u || enc_b == 3u || enc_b == 4u);
                const unsigned tot_cols = (run_a ? static_cast<unsigned>(inv.n_v_heads) : 0u) +
                                          (run_b ? static_cast<unsigned>(inv.n_v_heads) : 0u);
                const bool already_done = (!kCompat) && enc_ok && (lr_ab >= 4) &&
                    ((inv.n_v_heads & 3) == 0) && ((inv.hidden & 3) == 0) &&
                    (inv.hidden <= 4096) && (tot_cols > 0u) && (tot_cols <= gd2);
                if ((run_a || run_b) && !already_done)
                {
                    const int gd_i = static_cast<int>(gd2);
                    const int ab_need = (lr_ab >= 4 && (inv.n_v_heads & 3) == 0)
                        ? (inv.n_v_heads >> 2)
                        : max(1, (inv.n_v_heads + 7) >> 3);
                    const int a_need = run_a ? ab_need : 0;
                    const int b_need = run_b ? ab_need : 0;
                    const int tot_need = a_need + b_need;
                    const bool split_ab = (run_a && run_b && gd_i >= 2);
                    const int a_ctas = split_ab
                        ? ((tot_need <= gd_i) ? a_need : max(1, (gd_i * a_need) / tot_need))
                        : (run_a ? min(gd_i, a_need) : 0);
                    const int b_ctas = split_ab
                        ? ((tot_need <= gd_i) ? b_need : (gd_i - a_ctas))
                        : (run_b ? min(gd_i, b_need) : 0);
                    const int n_passes = split_ab ? 1 : 2;
#pragma unroll 1
                    for (int fp = 0; fp < n_passes; ++fp)
                    {
                        const bool is_b = split_ab ? (static_cast<int>(ab_cta0) >= a_ctas) : (fp == 1);
                        if (split_ab)
                        {
                            if (static_cast<int>(ab_cta0) >= a_ctas + b_ctas) continue;
                        }
                        else
                        {
                            if (!(is_b ? run_b : run_a)) continue;
                            if (static_cast<int>(ab_cta0) >= (is_b ? b_ctas : a_ctas)) continue;
                        }
                        const auto &f_desc = is_b ? inv.beta_alt : inv.alpha_alt;
                        float *f_out = is_b ? inv.beta_output : inv.alpha_output;
                        const int eff_cta = (split_ab && is_b)
                            ? (static_cast<int>(ab_cta0) - a_ctas) : static_cast<int>(ab_cta0);
                        const int eff_nc = is_b ? b_ctas : a_ctas;
                        grouped_verifier::verifierFloatRouterProjection4Col<false>(
                            inv.mixed_out, f_desc.floating_weights, static_cast<std::uint8_t>(f_desc.encoding),
                            f_out, lr_ab, inv.n_v_heads, inv.hidden, eff_cta, eff_nc);
                    }
                }
            }
            grid.sync();
        }

        // Phase 3a standalone ShortConv1d + SiLU is needed for kCompat and multi-seat/draft serving.
        const int n_qkv = inv.qkv.isFloating() ? inv.qkv.float_n : inv.qkv.weights.n;
        const bool multi_or_draft_serving = inv.isMultiOrDraftServing();
        if (multi_or_draft_serving)
        {
            const unsigned tid = threadIdx.x;
            const int req_w = (inv.serving_width > 0)
                ? inv.serving_width
                : (inv.serving_request_count > 0 ? (live_rows / inv.serving_request_count) : live_rows);
            const int req_cnt = (req_w > 0) ? (live_rows / req_w) : 0;
            if (req_w <= 0 || req_cnt <= 0 || req_cnt > inv.serving_request_count ||
                live_rows != req_cnt * req_w)
                __trap();
            const std::size_t total_ch = static_cast<std::size_t>(req_cnt) * static_cast<std::size_t>(n_qkv);
            for (std::size_t task = static_cast<std::size_t>(cta_id) * 256u + tid;
                 task < total_ch;
                 task += static_cast<std::size_t>(num_ctas) * 256u)
            {
                const int req = static_cast<int>(task / static_cast<std::size_t>(n_qkv));
                const int ch = static_cast<int>(task - static_cast<std::size_t>(req) * static_cast<std::size_t>(n_qkv));
                const float *cw = inv.conv_weight + static_cast<std::size_t>(ch) * 4u;
                const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
                const bool has_bias = (inv.conv_bias != nullptr);
                const float bias = has_bias ? inv.conv_bias[ch] : 0.0f;
                const std::size_t seat = static_cast<std::size_t>(inv.serving_seats[req]);
                float *cs = inv.conv_state + seat * inv.conv_seat_stride + static_cast<std::size_t>(ch) * 3u;
                float s0 = cs[0], s1 = cs[1], s2 = cs[2];
                const int row0 = req * req_w;
                for (int lr = 0; lr < req_w; ++lr)
                {
                    const std::size_t idx = static_cast<std::size_t>(row0 + lr) * n_qkv + ch;
                    const float x = inv.qkv.output[idx];
                    float y = 0.0f;
                    y += s0 * w0;
                    y += s1 * w1;
                    y += s2 * w2;
                    y += x * w3;
                    if (has_bias)
                        y += bias;
                    inv.gdn_recurrence_in[idx] = y / (1.0f + expf(-y));
                    s0 = s1; s1 = s2; s2 = x;
                    if (inv.serving_conv_trace != nullptr)
                        inv.serving_conv_trace[idx] = x;
                }
                if (inv.serving_conv_trace == nullptr)
                {
                    cs[0] = s0; cs[1] = s1; cs[2] = s2;
                }
            }
            grid.sync();
        }
        else if constexpr (kCompat)
        {
            const unsigned tid = threadIdx.x;
            for (int ch = cta_id * 256 + static_cast<int>(tid); ch < n_qkv; ch += num_ctas * 256)
            {
                const float *cw = inv.conv_weight + static_cast<std::size_t>(ch) * 4u;
                const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
                const bool has_bias = (inv.conv_bias != nullptr);
                const float bias = has_bias ? inv.conv_bias[ch] : 0.0f;
                float *cs = inv.convStatePtr() + static_cast<std::size_t>(ch) * 3u;
                float s0 = cs[0], s1 = cs[1], s2 = cs[2];

                if (inv.tree_meta == nullptr)
                {
                    for (int r = 0; r < live_rows; ++r)
                    {
                        const std::size_t idx = static_cast<std::size_t>(r) * n_qkv + ch;
                        const float x = inv.qkv.output[idx];
                        float y = 0.0f;
                        y += s0 * w0;
                        y += s1 * w1;
                        y += s2 * w2;
                        y += x * w3;
                        if (has_bias)
                            y += bias;
                        inv.gdn_recurrence_in[idx] = y / (1.0f + expf(-y));
                        s0 = s1; s1 = s2; s2 = x;
                        if (inv.conv_state_snapshots != nullptr)
                        {
                            float *snap = inv.conv_state_snapshots + (static_cast<std::size_t>(r) * n_qkv + ch) * 3u;
                            snap[0] = s0; snap[1] = s1; snap[2] = s2;
                        }
                    }
                    if (inv.conv_state_snapshots == nullptr)
                    {
                        cs[0] = s0; cs[1] = s1; cs[2] = s2;
                    }
                }
                else
                {
                    for (int r = 0; r < live_rows; ++r)
                    {
                        const int p1 = static_cast<int>(inv.tree_meta->parent_row[r]);
                        const int p2 = (p1 >= 0) ? static_cast<int>(inv.tree_meta->parent_row[p1]) : -1;
                        const int p3 = (p2 >= 0) ? static_cast<int>(inv.tree_meta->parent_row[p2]) : -1;
                        const float h2 = (p1 >= 0) ? inv.qkv.output[static_cast<std::size_t>(p1) * n_qkv + ch] : s2;
                        const float h1 = (p1 < 0) ? s1
                            : ((p2 >= 0) ? inv.qkv.output[static_cast<std::size_t>(p2) * n_qkv + ch] : s2);
                        const float h0 = (p1 < 0) ? s0
                            : ((p2 < 0) ? s1
                                : ((p3 >= 0) ? inv.qkv.output[static_cast<std::size_t>(p3) * n_qkv + ch] : s2));
                        const std::size_t idx = static_cast<std::size_t>(r) * n_qkv + ch;
                        const float x = inv.qkv.output[idx];
                        float y = 0.0f;
                        y += h0 * w0;
                        y += h1 * w1;
                        y += h2 * w2;
                        y += x * w3;
                        if (has_bias)
                            y += bias;
                        inv.gdn_recurrence_in[idx] = y / (1.0f + expf(-y));
                        if (inv.conv_state_snapshots != nullptr)
                        {
                            float *snap = inv.conv_state_snapshots + (static_cast<std::size_t>(r) * n_qkv + ch) * 3u;
                            snap[0] = h1; snap[1] = h2; snap[2] = x;
                        }
                    }
                }
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 3b: Overlapped (S_load || Q/K/V/alpha/beta precomp) + Single-Load L2Norm
        //           + Register-Resident k4 + Inline st.global.cs Flush GDN Recurrence (0-ULP!)
        // ---------------------------------------------------------------------
        {
            const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
            const unsigned tid = detail::readTidFresh();
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const int n_qkv = inv.qkv.weights.n;
            constexpr float kQueryScale = 0x1.6a09e6p-4f;
            constexpr unsigned kChunksPerHead = 4u;
            const int n_v = inv.n_v_heads;
            const int n_k = inv.n_k_heads;
            const int n_z = n_v * 128;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            const unsigned total_chunks = static_cast<unsigned>(n_v) * kChunksPerHead;
            const uint16_t leaf_mask = (inv.tree_meta != nullptr)
                ? inv.tree_meta->is_leaf_mask
                : static_cast<uint16_t>(1u << (live_rows - 1));

            const unsigned cta3 = blockIdx.x;
            const unsigned gd3 = gridDim.x;

            const bool use_fast_rec16 =
                (!kCompat) &&
                (!multi_or_draft_serving) &&
                (inv.tree_meta == nullptr) &&
                (inv.recurrence_state_snapshots == nullptr) &&
                (n_v > 0) &&
                (static_cast<int>(gd3) >= n_v * 4);
            bool ran_fast_rec16 = false;
            if constexpr (!kCompat)
            {
                if (use_fast_rec16)
                {
                    ran_fast_rec16 = true;
                    const int eff_ctas = min(static_cast<int>(gd3), n_v * 32);
                    if (static_cast<int>(cta3) < eff_ctas)
                    {
                        const int base_cph = eff_ctas / n_v;
                        const int extra_h  = eff_ctas % n_v;
                        const int big_ctas = extra_h * (base_cph + 1);
                        int h = 0, c_idx = 0, c_cnt = 0;
                        if (static_cast<int>(cta3) < big_ctas)
                        {
                            c_cnt = base_cph + 1;
                            h = static_cast<int>(cta3) / c_cnt;
                            c_idx = static_cast<int>(cta3) - h * c_cnt;
                        }
                        else
                        {
                            c_cnt = base_cph;
                            const int rem = static_cast<int>(cta3) - big_ctas;
                            h = extra_h + rem / c_cnt;
                            c_idx = rem - (h - extra_h) * c_cnt;
                        }
                        const int v_begin = (c_idx * 128) / c_cnt;
                        const int v_end   = ((c_idx + 1) * 128) / c_cnt;
                        const int v_cnt   = v_end - v_begin;
                        int source_head = (h + inv.global_v_offset) % n_k;
                        if (source_head < 0) source_head += n_k;

                        const unsigned d_sp = lane & 7u;
                        const int d_rbase = static_cast<int>(d_sp) * 16;
                        const int v_sub = static_cast<int>(warp) * 4 + static_cast<int>(lane >> 3);
                        const bool active_v = (v_sub < v_cnt);
                        const int my_vi = v_begin + v_sub;
                        float *S_head = inv.recurrenceStatePtr() + static_cast<std::size_t>(h) * 128u * 128u;
                        const bool is_key_major = (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous);

                        // Issue all 16 cold recurrence-state loads concurrently into registers FIRST.
                        float st[16];
                        if (is_key_major)
                        {
                            if (static_cast<int>(lane) < v_cnt)
                            {
#pragma unroll
                                for (int ki = 0; ki < 16; ++ki)
                                    st[ki] = detail::ldGlobalCsF32(
                                        S_head + static_cast<std::size_t>(warp + static_cast<unsigned>(ki) * 8u) * 128u + v_begin + lane);
                            }
                        }
                        else if (active_v)
                        {
                            const auto *sp = reinterpret_cast<const float4 *>(
                                S_head + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll
                            for (int jg = 0; jg < 4; ++jg)
                            {
                                const float4 v4 = detail::ldGlobalCsF4(sp + jg);
                                st[jg * 4 + 0] = v4.x; st[jg * 4 + 1] = v4.y;
                                st[jg * 4 + 2] = v4.z; st[jg * 4 + 3] = v4.w;
                            }
                        }

                        // While S is in flight from GDDR6X, overlap row [warp] Q/K/V/alpha/beta in registers
                        // (row [warp+8] runs right after s_stage transpose to cut peak register count by 11!).
                        float q0a = 0.0f, q1a = 0.0f, q2a = 0.0f, q3a = 0.0f;
                        float k0a = 0.0f, k1a = 0.0f, k2a = 0.0f, k3a = 0.0f;
                        float va = 0.0f, deca = 0.0f, bha = 0.0f;
                        const float dtb = __ldg(inv.dt_bias + h);
                        const float alh = __ldg(inv.A_log + h);
                        const bool has_deltas = (inv.recurrence_compact_deltas != nullptr);

                        auto prep_r = [&](int r,
                                          float &q0, float &q1, float &q2, float &q3,
                                          float &k0, float &k1, float &k2, float &k3,
                                          float &vv, float &dv, float &bhv) __attribute__((always_inline)) {
                            const float *rec_row = inv.gdn_recurrence_in + static_cast<std::size_t>(r) * n_qkv;
                            const float *q_src = rec_row + static_cast<std::size_t>(source_head) * 128u;
                            q0 = __ldg(q_src + lane);
                            q1 = __ldg(q_src + lane + 32u);
                            q2 = __ldg(q_src + lane + 64u);
                            q3 = __ldg(q_src + lane + 96u);
                            float qsc = kQueryScale;
                            if (inv.use_qk_l2norm)
                            {
                                float q_sum = 0.0f;
                                q_sum = __fmaf_rn(q0, q0, q_sum);
                                q_sum = __fmaf_rn(q1, q1, q_sum);
                                q_sum = __fmaf_rn(q2, q2, q_sum);
                                q_sum = __fmaf_rn(q3, q3, q_sum);
#pragma unroll
                                for (int off = 16; off > 0; off >>= 1)
                                    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
                                qsc = kQueryScale / sqrtf(q_sum + 1e-6f);
                            }
                            q0 *= qsc; q1 *= qsc; q2 *= qsc; q3 *= qsc;

                            const float *k_src = rec_row + key_span + static_cast<std::size_t>(source_head) * 128u;
                            k0 = __ldg(k_src + lane);
                            k1 = __ldg(k_src + lane + 32u);
                            k2 = __ldg(k_src + lane + 64u);
                            k3 = __ldg(k_src + lane + 96u);
                            float ksc = 1.0f;
                            if (inv.use_qk_l2norm)
                            {
                                float k_sum = 0.0f;
                                k_sum = __fmaf_rn(k0, k0, k_sum);
                                k_sum = __fmaf_rn(k1, k1, k_sum);
                                k_sum = __fmaf_rn(k2, k2, k_sum);
                                k_sum = __fmaf_rn(k3, k3, k_sum);
#pragma unroll
                                for (int off = 16; off > 0; off >>= 1)
                                    k_sum += __shfl_xor_sync(0xffffffffu, k_sum, off);
                                ksc = 1.0f / sqrtf(k_sum + 1e-6f);
                            }
                            k0 *= ksc; k1 *= ksc; k2 *= ksc; k3 *= ksc;

                            if (static_cast<int>(lane) < v_cnt)
                                vv = __ldg(rec_row + 2u * key_span + static_cast<std::size_t>(h) * 128u + v_begin + lane);
                            if (lane == 0u)
                            {
                                const float x = __ldg(inv.alpha_output + static_cast<std::size_t>(r) * n_v + h) + dtb;
                                const float spv = (x > 20.0f) ? x : log1pf(expf(x));
                                dv = expf(alh * spv);
                                bhv = 1.0f / (1.0f + expf(-__ldg(inv.beta_output + static_cast<std::size_t>(r) * n_v + h)));
                                if (c_idx == 0 && has_deltas)
                                {
                                    float *d_row = inv.recurrence_compact_deltas +
                                        (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                    detail::stGlobalCsF32(d_row + 256, dv);
                                }
                            }
                            if (c_idx == 0 && has_deltas)
                            {
                                float *d_row = inv.recurrence_compact_deltas +
                                    (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                detail::stGlobalCsF32(d_row + lane, k0);
                                detail::stGlobalCsF32(d_row + lane + 32u, k1);
                                detail::stGlobalCsF32(d_row + lane + 64u, k2);
                                detail::stGlobalCsF32(d_row + lane + 96u, k3);
                            }
                        };
                        if (static_cast<int>(warp) < live_rows)
                            prep_r(static_cast<int>(warp), q0a, q1a, q2a, q3a, k0a, k1a, k2a, k3a, va, deca, bha);

                        if (is_key_major)
                        {
                            if (static_cast<int>(lane) < v_cnt)
                            {
#pragma unroll
                                for (int ki = 0; ki < 16; ++ki)
                                    sh.s_stage[warp + static_cast<unsigned>(ki) * 8u][lane] = st[ki];
                            }
                            __syncthreads();
                            if (active_v)
                            {
#pragma unroll
                                for (int j = 0; j < 16; ++j)
                                    st[j] = sh.s_stage[d_rbase + j][v_sub];
                            }
                            __syncthreads();
                        }

                        // Deposit pre-normalized Q/K/V/decay/beta into zero-bank-conflict q4/k4[r][jg][d_sp].
                        const unsigned si = ((((lane & 15u) >> 2) * 8u) + (lane >> 4)) * 4u + (lane & 3u);
                        auto put_r = [&](int r,
                                         float q0, float q1, float q2, float q3,
                                         float k0, float k1, float k2, float k3,
                                         float vv, float dv, float bhv) __attribute__((always_inline)) {
                            float *qf = reinterpret_cast<float *>(&sh.rec16.q4[r][0][0]);
                            float *kf = reinterpret_cast<float *>(&sh.rec16.k4[r][0][0]);
                            qf[si] = q0; qf[si + 8u] = q1; qf[si + 16u] = q2; qf[si + 24u] = q3;
                            kf[si] = k0; kf[si + 8u] = k1; kf[si + 16u] = k2; kf[si + 24u] = k3;
                            if (static_cast<int>(lane) < v_cnt)
                                sh.rec16.v_local[r][lane] = vv;
                            if (lane == 0u)
                            {
                                sh.rec16.decay[r] = dv;
                                sh.rec16.beta_h[r] = bhv;
                            }
                        };
                        if (static_cast<int>(warp) < live_rows)
                            put_r(static_cast<int>(warp), q0a, q1a, q2a, q3a, k0a, k1a, k2a, k3a, va, deca, bha);
                        if (static_cast<int>(warp + 8u) < live_rows)
                        {
                            prep_r(static_cast<int>(warp + 8u), q0a, q1a, q2a, q3a, k0a, k1a, k2a, k3a, va, deca, bha);
                            put_r(static_cast<int>(warp + 8u), q0a, q1a, q2a, q3a, k0a, k1a, k2a, k3a, va, deca, bha);
                        }
                        if (tid == 0u)
                        {
                            sh.rec16.meta[0] = h;
                            sh.rec16.meta[1] = v_begin;
                            sh.rec16.meta[2] = v_cnt;
                        }
                        __syncthreads();

                        if (static_cast<int>(warp) * 4 < v_cnt)
                        {
#pragma unroll 1
                            for (int r = 0; r < live_rows; ++r)
                            {
                                const float decay = sh.rec16.decay[r];
                                const float4 k0 = sh.rec16.k4[r][0][d_sp];
                                const float4 k1 = sh.rec16.k4[r][1][d_sp];
                                const float4 k2 = sh.rec16.k4[r][2][d_sp];
                                const float4 k3 = sh.rec16.k4[r][3][d_sp];
                                // 16 independent FMULs first -> breaks 4-cycle FMUL->FFMA RAW stalls.
                                st[0]  = __fmul_rn(st[0],  decay);
                                st[1]  = __fmul_rn(st[1],  decay);
                                st[2]  = __fmul_rn(st[2],  decay);
                                st[3]  = __fmul_rn(st[3],  decay);
                                st[4]  = __fmul_rn(st[4],  decay);
                                st[5]  = __fmul_rn(st[5],  decay);
                                st[6]  = __fmul_rn(st[6],  decay);
                                st[7]  = __fmul_rn(st[7],  decay);
                                st[8]  = __fmul_rn(st[8],  decay);
                                st[9]  = __fmul_rn(st[9],  decay);
                                st[10] = __fmul_rn(st[10], decay);
                                st[11] = __fmul_rn(st[11], decay);
                                st[12] = __fmul_rn(st[12], decay);
                                st[13] = __fmul_rn(st[13], decay);
                                st[14] = __fmul_rn(st[14], decay);
                                st[15] = __fmul_rn(st[15], decay);

                                float pkv = 0.0f;
                                pkv += st[0]  * k0.x; pkv += st[1]  * k0.y; pkv += st[2]  * k0.z; pkv += st[3]  * k0.w;
                                pkv += st[4]  * k1.x; pkv += st[5]  * k1.y; pkv += st[6]  * k1.z; pkv += st[7]  * k1.w;
                                pkv += st[8]  * k2.x; pkv += st[9]  * k2.y; pkv += st[10] * k2.z; pkv += st[11] * k2.w;
                                pkv += st[12] * k3.x; pkv += st[13] * k3.y; pkv += st[14] * k3.z; pkv += st[15] * k3.w;

                                // Double-buffered 0-SHFL LDS.128 reduction (eliminates 15 SHFLs/row + 16 __syncwarp()s!).
                                const unsigned v_in_w = lane >> 3;
                                const unsigned rb = static_cast<unsigned>(r) & 1u;
                                sh.rec16.red[rb][warp][v_in_w][d_sp] = pkv;
                                __syncwarp(0xffffffffu);
                                const float4 kp03 = *reinterpret_cast<const float4 *>(&sh.rec16.red[rb][warp][v_in_w][0]);
                                const float4 kp47 = *reinterpret_cast<const float4 *>(&sh.rec16.red[rb][warp][v_in_w][4]);
                                const float kv = (((((((__fadd_rn(0.0f, kp03.x) + kp03.y) + kp03.z) + kp03.w) +
                                                    kp47.x) + kp47.y) + kp47.z) + kp47.w);
                                const float delta = (sh.rec16.v_local[r][v_sub] - kv) * sh.rec16.beta_h[r];
                                if (d_sp == 0u)
                                    sh.rec16.v_local[r][v_sub] = delta;

                                // Staggered st+=k*delta ahead of pout FMA (zero 4-cycle RAW stalls, 0 extra regs).
                                st[0] += k0.x * delta; st[1] += k0.y * delta; st[2] += k0.z * delta; st[3] += k0.w * delta;
                                st[4] += k1.x * delta; st[5] += k1.y * delta; st[6] += k1.z * delta; st[7] += k1.w * delta;
                                float pout = 0.0f;
                                {
                                    const float4 q0 = sh.rec16.q4[r][0][d_sp];
                                    pout += st[0] * q0.x; pout += st[1] * q0.y; pout += st[2] * q0.z; pout += st[3] * q0.w;
                                }
                                st[8]  += k2.x * delta; st[9]  += k2.y * delta; st[10] += k2.z * delta; st[11] += k2.w * delta;
                                {
                                    const float4 q1 = sh.rec16.q4[r][1][d_sp];
                                    pout += st[4] * q1.x; pout += st[5] * q1.y; pout += st[6] * q1.z; pout += st[7] * q1.w;
                                }
                                st[12] += k3.x * delta; st[13] += k3.y * delta; st[14] += k3.z * delta; st[15] += k3.w * delta;
                                {
                                    const float4 q2 = sh.rec16.q4[r][2][d_sp];
                                    pout += st[8] * q2.x; pout += st[9] * q2.y; pout += st[10] * q2.z; pout += st[11] * q2.w;
                                }
                                {
                                    const float4 q3 = sh.rec16.q4[r][3][d_sp];
                                    pout += st[12] * q3.x; pout += st[13] * q3.y; pout += st[14] * q3.z; pout += st[15] * q3.w;
                                }

                                sh.rec16.red[rb][warp][v_in_w][d_sp] = pout;
                                __syncwarp(0xffffffffu);
                                if (d_sp == 0u)
                                {
                                    const float4 op03 = *reinterpret_cast<const float4 *>(&sh.rec16.red[rb][warp][v_in_w][0]);
                                    const float4 op47 = *reinterpret_cast<const float4 *>(&sh.rec16.red[rb][warp][v_in_w][4]);
                                    const float out_vi = (((((((__fadd_rn(0.0f, op03.x) + op03.y) + op03.z) + op03.w) +
                                                            op47.x) + op47.y) + op47.z) + op47.w);
                                    sh.rec16.out_local[r][v_sub] = out_vi;
                                }
                            }
                        }

                        // Coalesced warp-per-row flush of attn_output + compact_deltas AFTER the <=16-row loop.
                        __syncthreads();
                        {
                            const int hm = sh.rec16.meta[0];
                            const int vb_m = sh.rec16.meta[1];
                            const int vc_m = sh.rec16.meta[2];
                            if (static_cast<int>(lane) < vc_m)
                            {
                                const int v_col_g = hm * 128 + vb_m + static_cast<int>(lane);
                                for (int r = static_cast<int>(warp); r < live_rows; r += 8)
                                {
                                    inv.attn_output[static_cast<std::size_t>(r) * n_z + v_col_g] = sh.rec16.out_local[r][lane];
                                    if (inv.recurrence_compact_deltas != nullptr)
                                    {
                                        float *d_row = inv.recurrence_compact_deltas +
                                            (static_cast<std::size_t>(r) * n_v + hm) * kCompactRecurrenceDeltaFloatsPerHead;
                                        detail::stGlobalCsF32(d_row + 128 + vb_m + lane, sh.rec16.v_local[r][lane]);
                                    }
                                }
                            }
                            if (inv.recurrence_compact_deltas == nullptr)
                            {
                                float *S_dst = inv.recurrenceStatePtr() + static_cast<std::size_t>(hm) * 128u * 128u;
                                if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                                {
                                    __syncthreads();
                                    if (v_sub < vc_m)
                                    {
#pragma unroll
                                        for (int j = 0; j < 16; ++j)
                                            sh.s_stage[d_rbase + j][v_sub] = st[j];
                                    }
                                    __syncthreads();
                                    if (static_cast<int>(lane) < vc_m)
                                    {
#pragma unroll 1
                                        for (int ki = 0; ki < 16; ++ki)
                                            detail::stGlobalCsF32(
                                                S_dst + static_cast<std::size_t>(warp + static_cast<unsigned>(ki) * 8u) * 128u + vb_m + lane,
                                                sh.s_stage[warp + static_cast<unsigned>(ki) * 8u][lane]);
                                    }
                                }
                                else if (v_sub < vc_m)
                                {
                                    auto *sp = reinterpret_cast<float4 *>(
                                        S_dst + static_cast<std::size_t>(vb_m + v_sub) * 128u + d_rbase);
#pragma unroll
                                    for (int jg = 0; jg < 4; ++jg)
                                        detail::stGlobalCsF4(sp + jg, make_float4(
                                            st[jg * 4 + 0], st[jg * 4 + 1], st[jg * 4 + 2], st[jg * 4 + 3]));
                                }
                            }
                        }
                    }
                }
            }

            if (!ran_fast_rec16)
            {
                const unsigned tid = detail::readTidFresh();
                const unsigned warp = tid >> 5;
                const unsigned lane = tid & 31u;
                int req_w = live_rows;
                int req_cnt = 1;
                if (multi_or_draft_serving)
                {
                    req_w = (inv.serving_width > 0)
                        ? inv.serving_width
                        : (inv.serving_request_count > 0 ? (live_rows / inv.serving_request_count) : live_rows);
                    req_cnt = (req_w > 0) ? (live_rows / req_w) : 0;
                    if (req_w <= 0 || req_cnt <= 0 || req_cnt > inv.serving_request_count ||
                        live_rows != req_cnt * req_w)
                        __trap();
                }
                const unsigned total_req_chunks = static_cast<unsigned>(req_cnt) * total_chunks;
            for (unsigned rc = cta3; rc < total_req_chunks; rc += gd3)
            {
                const int req = multi_or_draft_serving ? static_cast<int>(rc / total_chunks) : 0;
                const unsigned chunk = multi_or_draft_serving ? (rc - static_cast<unsigned>(req) * total_chunks) : rc;
                const int row_offset = req * req_w;
                const int h = static_cast<int>(chunk / kChunksPerHead);
                const int c = static_cast<int>(chunk % kChunksPerHead);
                int source_head = (h + inv.global_v_offset) % n_k;
                if (source_head < 0) source_head += n_k;

                const int vi0 = c * 32 + static_cast<int>(warp) * 4;
                const int v_local = static_cast<int>(lane >> 3);
                const int my_vi = vi0 + v_local;
                const unsigned d_sp = lane & 7u;
                const int d_rbase = static_cast<int>(d_sp) * 16;
                const int fold_src_base = static_cast<int>(lane & ~7u);

                float *S_head = (multi_or_draft_serving
                    ? (inv.recurrence_state + static_cast<std::size_t>(inv.serving_seats[req]) * inv.rec_seat_stride)
                    : inv.recurrenceStatePtr()) + static_cast<std::size_t>(h) * 128u * 128u;
                const unsigned v_col0 = warp * 4u + static_cast<unsigned>(v_local);
                float *st = &sh.rec.s[v_col0][d_rbase];
                if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                {
                    __syncthreads();
#pragma unroll 1
                    for (unsigned idx = tid; idx < 128u * 32u; idx += 256u)
                    {
                        const unsigned k_idx = idx >> 5;
                        const unsigned v_sub = idx & 31u;
                        sh.rec.s[v_sub][k_idx] = S_head[static_cast<std::size_t>(k_idx) * 128u + c * 32 + v_sub];
                    }
                    __syncthreads();
                }
                else
                {
                    const auto *sp = reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll
                    for (int jg = 0; jg < 4; ++jg)
                    {
                        const float4 v4 = sp[jg];
                        st[jg * 4 + 0] = v4.x; st[jg * 4 + 1] = v4.y;
                        st[jg * 4 + 2] = v4.z; st[jg * 4 + 3] = v4.w;
                    }
                }

                int cur_state_row = -1;
#pragma unroll 1
                for (int r_base = 0; r_base < req_w; r_base += 4)
                {
                    const int r_cnt = min(4, req_w - r_base);
                    if (warp < 4u)
                    {
                        const int rb = static_cast<int>(warp);
                        if (rb < r_cnt)
                        {
                            const int r = row_offset + r_base + rb;
                            const float *rec_row = inv.gdn_recurrence_in + static_cast<std::size_t>(r) * n_qkv;
                            const float *q_src = rec_row + static_cast<std::size_t>(source_head) * 128u;
                            const float q0 = q_src[lane], q1 = q_src[lane + 32u], q2 = q_src[lane + 64u], q3 = q_src[lane + 96u];
                            float scale = kQueryScale;
                            if (inv.use_qk_l2norm)
                            {
                                float q_sum = 0.0f;
                                q_sum = __fmaf_rn(q0, q0, q_sum);
                                q_sum = __fmaf_rn(q1, q1, q_sum);
                                q_sum = __fmaf_rn(q2, q2, q_sum);
                                q_sum = __fmaf_rn(q3, q3, q_sum);
#pragma unroll
                                for (int off = 16; off > 0; off >>= 1)
                                    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
                                scale = kQueryScale / sqrtf(q_sum + 1e-6f);
                            }
                            sh.rec.q_local[rb][lane]       = q0 * scale;
                            sh.rec.q_local[rb][lane + 32u] = q1 * scale;
                            sh.rec.q_local[rb][lane + 64u] = q2 * scale;
                            sh.rec.q_local[rb][lane + 96u] = q3 * scale;
                            if (lane == 0u)
                            {
                                const float x = inv.alpha_output[static_cast<std::size_t>(r) * n_v + h] + inv.dt_bias[h];
                                const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                                sh.rec.decay[rb] = expf(inv.A_log[h] * sp);
                                sh.rec.beta_h[rb] = 1.0f / (1.0f + expf(-inv.beta_output[static_cast<std::size_t>(r) * n_v + h]));
                            }
                        }
                    }
                    else
                    {
                        const int rb = static_cast<int>(warp - 4u);
                        if (rb < r_cnt)
                        {
                            const int r = row_offset + r_base + rb;
                            const float *rec_row = inv.gdn_recurrence_in + static_cast<std::size_t>(r) * n_qkv;
                            const float *k_src = rec_row + key_span + static_cast<std::size_t>(source_head) * 128u;
                            const float k0 = k_src[lane], k1 = k_src[lane + 32u], k2 = k_src[lane + 64u], k3 = k_src[lane + 96u];
                            float scale = 1.0f;
                            if (inv.use_qk_l2norm)
                            {
                                float k_sum = 0.0f;
                                k_sum = __fmaf_rn(k0, k0, k_sum);
                                k_sum = __fmaf_rn(k1, k1, k_sum);
                                k_sum = __fmaf_rn(k2, k2, k_sum);
                                k_sum = __fmaf_rn(k3, k3, k_sum);
#pragma unroll
                                for (int off = 16; off > 0; off >>= 1)
                                    k_sum += __shfl_xor_sync(0xffffffffu, k_sum, off);
                                scale = 1.0f / sqrtf(k_sum + 1e-6f);
                            }
                            sh.rec.k_local[rb][lane]       = k0 * scale;
                            sh.rec.k_local[rb][lane + 32u] = k1 * scale;
                            sh.rec.k_local[rb][lane + 64u] = k2 * scale;
                            sh.rec.k_local[rb][lane + 96u] = k3 * scale;
                            sh.rec.v_local[rb][lane] = __ldg(
                                rec_row + 2u * key_span + static_cast<std::size_t>(h) * 128u + c * 32 + lane);
                        }
                    }
                    __syncthreads();

                    const unsigned v_col = warp * 4u + static_cast<unsigned>(v_local);
                    if (inv.tree_meta == nullptr)
                    {
#pragma unroll 1
                        for (int rb = 0; rb < r_cnt; ++rb)
                        {
                            const int r = r_base + rb;
                            const float decay = sh.rec.decay[rb];
                            const float beta_h = sh.rec.beta_h[rb];
                            const auto *k4p = reinterpret_cast<const float4 *>(sh.rec.k_local[rb] + d_rbase);
                            const auto *q4p = reinterpret_cast<const float4 *>(sh.rec.q_local[rb] + d_rbase);

                            float pkv = 0.0f;
#pragma unroll 1
                            for (int jg = 0; jg < 4; ++jg)
                            {
                                const float4 kv4 = k4p[jg];
                                st[jg * 4 + 0] = __fmul_rn(st[jg * 4 + 0], decay); pkv += st[jg * 4 + 0] * kv4.x;
                                st[jg * 4 + 1] = __fmul_rn(st[jg * 4 + 1], decay); pkv += st[jg * 4 + 1] * kv4.y;
                                st[jg * 4 + 2] = __fmul_rn(st[jg * 4 + 2], decay); pkv += st[jg * 4 + 2] * kv4.z;
                                st[jg * 4 + 3] = __fmul_rn(st[jg * 4 + 3], decay); pkv += st[jg * 4 + 3] * kv4.w;
                            }

                            float kv = 0.0f;
#pragma unroll 1
                            for (int s = 0; s < 8; ++s)
                            {
                                const float ps = detail::shflIdxF32(pkv, fold_src_base + s);
                                if (d_sp == 0u) kv += ps;
                            }
                            float my_delta = 0.0f;
                            if (d_sp == 0u)
                            {
                                my_delta = (sh.rec.v_local[rb][v_col] - kv) * beta_h;
                                sh.rec.del_buf[rb][v_col] = my_delta;
                            }
                            const float delta = detail::shflIdxF32(my_delta, fold_src_base);

                            float pout = 0.0f;
#pragma unroll 1
                            for (int jg = 0; jg < 4; ++jg)
                            {
                                const float4 kv4 = k4p[jg];
                                const float4 qv4 = q4p[jg];
                                st[jg * 4 + 0] += kv4.x * delta; pout += st[jg * 4 + 0] * qv4.x;
                                st[jg * 4 + 1] += kv4.y * delta; pout += st[jg * 4 + 1] * qv4.y;
                                st[jg * 4 + 2] += kv4.z * delta; pout += st[jg * 4 + 2] * qv4.z;
                                st[jg * 4 + 3] += kv4.w * delta; pout += st[jg * 4 + 3] * qv4.w;
                            }

                            if (inv.recurrence_state_snapshots != nullptr && ((leaf_mask >> r) & 1u) == 0u)
                            {
                                float *S_snap = inv.recurrence_state_snapshots +
                                    (static_cast<std::size_t>(r) * n_v + h) * 128u * 128u;
                                if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                                {
#pragma unroll 1
                                    for (int j = 0; j < 16; ++j)
                                        S_snap[static_cast<std::size_t>(d_rbase + j) * 128u + my_vi] = st[j];
                                }
                                else
                                {
                                    auto *sp = reinterpret_cast<float4 *>(S_snap + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll 1
                                    for (int jg = 0; jg < 4; ++jg)
                                        sp[jg] = make_float4(st[jg * 4 + 0], st[jg * 4 + 1], st[jg * 4 + 2], st[jg * 4 + 3]);
                                }
                            }

                            float out_vi = 0.0f;
#pragma unroll 1
                            for (int s = 0; s < 8; ++s)
                            {
                                const float ps = detail::shflIdxF32(pout, fold_src_base + s);
                                if (d_sp == 0u) out_vi += ps;
                            }
                            if (d_sp == 0u)
                                sh.rec.out_buf[rb][v_col] = out_vi;
                        }
                        __syncthreads();
                        if (warp < 4u)
                        {
                            const int rb = static_cast<int>(warp);
                            if (rb < r_cnt)
                            {
                                const int r = row_offset + r_base + rb;
                                inv.attn_output[static_cast<std::size_t>(r) * n_z + h * 128 + c * 32 + lane] = sh.rec.out_buf[rb][lane];
                                if (inv.recurrence_compact_deltas != nullptr)
                                {
                                    float *d_row = inv.recurrence_compact_deltas +
                                        (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                    d_row[128 + c * 32 + lane] = sh.rec.del_buf[rb][lane];
                                }
                                if (inv.serving_rec_trace != nullptr)
                                {
                                    constexpr std::size_t kServingTraceFloats = ((128u + 1u + 128u + 15u) / 16u) * 16u;
                                    float *t_row = inv.serving_rec_trace +
                                        (static_cast<std::size_t>(r) * n_v + h) * kServingTraceFloats;
                                    t_row[129 + c * 32 + lane] = sh.rec.del_buf[rb][lane];
                                }
                            }
                        }
                        else if (c == 0 && (inv.recurrence_compact_deltas != nullptr || inv.serving_rec_trace != nullptr))
                        {
                            const int rb = static_cast<int>(warp - 4u);
                            if (rb < r_cnt)
                            {
                                const int r = row_offset + r_base + rb;
                                if (inv.recurrence_compact_deltas != nullptr)
                                {
                                    float *d_row = inv.recurrence_compact_deltas +
                                        (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                    d_row[lane]       = sh.rec.k_local[rb][lane];
                                    d_row[lane + 32u] = sh.rec.k_local[rb][lane + 32u];
                                    d_row[lane + 64u] = sh.rec.k_local[rb][lane + 64u];
                                    d_row[lane + 96u] = sh.rec.k_local[rb][lane + 96u];
                                    if (lane == 0u) d_row[256] = sh.rec.decay[rb];
                                }
                                if (inv.serving_rec_trace != nullptr)
                                {
                                    constexpr std::size_t kServingTraceFloats = ((128u + 1u + 128u + 15u) / 16u) * 16u;
                                    float *t_row = inv.serving_rec_trace +
                                        (static_cast<std::size_t>(r) * n_v + h) * kServingTraceFloats;
                                    t_row[lane]       = sh.rec.k_local[rb][lane];
                                    t_row[lane + 32u] = sh.rec.k_local[rb][lane + 32u];
                                    t_row[lane + 64u] = sh.rec.k_local[rb][lane + 64u];
                                    t_row[lane + 96u] = sh.rec.k_local[rb][lane + 96u];
                                    if (lane == 0u) t_row[128] = sh.rec.decay[rb];
                                }
                            }
                        }
                        __syncthreads();
                    }
                    else
                    {
#pragma unroll 1
                        for (int rb = 0; rb < r_cnt; ++rb)
                        {
                            const int r = r_base + rb;
                            const int parent = static_cast<int>(inv.tree_meta->parent_row[r]);
                            if (parent != cur_state_row)
                            {
                                const bool reload_from_snap = (parent >= 0 && inv.recurrence_state_snapshots != nullptr);
                                const float *S_src = reload_from_snap
                                    ? (inv.recurrence_state_snapshots + (static_cast<std::size_t>(parent) * n_v + h) * 128u * 128u)
                                    : S_head;
                                if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                                {
#pragma unroll 1
                                    for (int j = 0; j < 16; ++j)
                                        st[j] = S_src[static_cast<std::size_t>(d_rbase + j) * 128u + my_vi];
                                }
                                else
                                {
                                    const auto *sp = reinterpret_cast<const float4 *>(S_src + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll 1
                                    for (int jg = 0; jg < 4; ++jg)
                                    {
                                        const float4 v4 = sp[jg];
                                        st[jg * 4 + 0] = v4.x; st[jg * 4 + 1] = v4.y;
                                        st[jg * 4 + 2] = v4.z; st[jg * 4 + 3] = v4.w;
                                    }
                                }
                                if (parent >= 0 && !reload_from_snap && inv.recurrence_compact_deltas != nullptr)
                                {
                                    uint64_t packed_path = 0u;
                                    int plen = 0;
                                    for (int cur = parent; cur >= 0 && plen < kMaxVerifierRows; ++plen)
                                    {
                                        packed_path = (packed_path << 4) | (static_cast<uint64_t>(cur) & 0xFu);
                                        cur = static_cast<int>(inv.tree_meta->parent_row[cur]);
                                    }
#pragma unroll 1
                                    for (int step = 0; step < plen; ++step)
                                    {
                                        const int ar = static_cast<int>(packed_path & 0xFu);
                                        packed_path >>= 4;
                                        const float *ad = inv.recurrence_compact_deltas +
                                            (static_cast<std::size_t>(ar) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                        const float a_dec = ad[256];
                                        const float a_del = ad[128 + my_vi];
#pragma unroll 1
                                        for (int j = 0; j < 16; ++j)
                                            st[j] = fmaf(ad[d_rbase + j], a_del, __fmul_rn(st[j], a_dec));
                                    }
                                }
                            }

                            const float decay = sh.rec.decay[rb];
                            const float beta_h = sh.rec.beta_h[rb];
                            const float *q_cur = sh.rec.q_local[rb];
                            const float *k_cur = sh.rec.k_local[rb];

                            float pkv = 0.0f;
#pragma unroll 1
                            for (int j = 0; j < 16; ++j)
                            {
                                st[j] = __fmul_rn(st[j], decay);
                                pkv += st[j] * k_cur[d_rbase + j];
                            }
                            float kv = 0.0f;
#pragma unroll 1
                            for (int s = 0; s < 8; ++s)
                            {
                                const float ps = detail::shflIdxF32(pkv, fold_src_base + s);
                                if (d_sp == 0u) kv += ps;
                            }
                            float my_delta = 0.0f;
                            if (d_sp == 0u)
                                my_delta = (sh.rec.v_local[rb][v_col] - kv) * beta_h;
                            const float delta = detail::shflIdxF32(my_delta, fold_src_base);

                            float pout = 0.0f;
#pragma unroll 1
                            for (int j = 0; j < 16; ++j)
                            {
                                st[j] += k_cur[d_rbase + j] * delta;
                                pout += st[j] * q_cur[d_rbase + j];
                            }
                            cur_state_row = r;

                            if (inv.recurrence_compact_deltas != nullptr)
                            {
                                float *d_row = inv.recurrence_compact_deltas +
                                    (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                if (c == 0)
                                {
                                    if (tid < 128u) d_row[tid] = k_cur[tid];
                                    else if (tid == 128u) d_row[256] = decay;
                                }
                                if (d_sp == 0u) d_row[128 + my_vi] = my_delta;
                            }
                            if (inv.recurrence_state_snapshots != nullptr && ((leaf_mask >> r) & 1u) == 0u)
                            {
                                float *S_snap = inv.recurrence_state_snapshots +
                                    (static_cast<std::size_t>(r) * n_v + h) * 128u * 128u;
                                if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                                {
#pragma unroll 1
                                    for (int j = 0; j < 16; ++j)
                                        S_snap[static_cast<std::size_t>(d_rbase + j) * 128u + my_vi] = st[j];
                                }
                                else
                                {
                                    auto *sp = reinterpret_cast<float4 *>(S_snap + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll 1
                                    for (int jg = 0; jg < 4; ++jg)
                                        sp[jg] = make_float4(st[jg * 4 + 0], st[jg * 4 + 1], st[jg * 4 + 2], st[jg * 4 + 3]);
                                }
                            }

                            float out_vi = 0.0f;
#pragma unroll 1
                            for (int s = 0; s < 8; ++s)
                            {
                                const float ps = detail::shflIdxF32(pout, fold_src_base + s);
                                if (d_sp == 0u) out_vi += ps;
                            }
                            if (d_sp == 0u)
                                inv.attn_output[static_cast<std::size_t>(r) * n_z + h * 128 + my_vi] = out_vi;
                        }
                        __syncthreads();
                    }
                }

                if (inv.recurrence_compact_deltas == nullptr && inv.serving_rec_trace == nullptr && inv.tree_meta == nullptr)
                {
                    if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                    {
                        __syncthreads();
#pragma unroll 1
                        for (unsigned idx = tid; idx < 128u * 32u; idx += 256u)
                        {
                            const unsigned k_idx = idx >> 5;
                            const unsigned v_sub = idx & 31u;
                            S_head[static_cast<std::size_t>(k_idx) * 128u + c * 32 + v_sub] = sh.rec.s[v_sub][k_idx];
                        }
                        __syncthreads();
                    }
                    else
                    {
                        auto *sp = reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll
                        for (int jg = 0; jg < 4; ++jg)
                            sp[jg] = make_float4(st[jg * 4 + 0], st[jg * 4 + 1], st[jg * 4 + 2], st[jg * 4 + 3]);
                    }
                }
            }
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 3c: All-CTA 2-heads/CTA GatedRMSNorm + SingleQ8 (+ precomputed Q5_K act_sums)
        // ---------------------------------------------------------------------
        {
            const int cta_id = static_cast<int>(blockIdx.x);
            const int num_ctas = static_cast<int>(gridDim.x);
            const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const unsigned tid = detail::readTidFresh();
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const int n_v = inv.n_v_heads;
            const int n_z = n_v * 128;
            const int blocks_per_row = n_z / 32;
            const int total_heads = live_rows * n_v;
            const int half_cta = static_cast<int>(tid >> 7);
            const unsigned h_tid = tid & 127u;
            const unsigned h_warp = warp & 3u;
            auto *q8_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
            constexpr bool kNeedP4Sums = (!kCompat && kOutCb == 7u);
            std::int16_t *p3_sums = kNeedP4Sums ? detail::localActSumsBuf(inv) : nullptr;

            bool bm_p4_w = false;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (!kCompat)
            {
                if constexpr (kOutCb == 19u)
                {
                    bm_p4_w = (live_rows >= 2) &&
                        ((static_cast<unsigned>(inv.ssm_out.weights.n) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(inv.ssm_out.weights.payload) & 15u) == 0u);
                }
                else if constexpr (kOutCb == 7u || kOutCb == 8u)
                {
                    bm_p4_w = (live_rows >= 2) &&
                        detail::q56FastEligible<kOutCb, 16u>(inv.ssm_out.weights);
                }
            }
#endif
            for (int base_task = cta_id * 2; base_task < total_heads; base_task += num_ctas * 2)
            {
                const int task = base_task + half_cta;
                const bool valid_task = (task < total_heads);
                float val = 0.0f;
                int r = 0, h = 0;
                std::size_t head_off = 0u;
                if (valid_task)
                {
                    r = task / n_v;
                    h = task - r * n_v;
                    head_off = static_cast<std::size_t>(r) * n_z + h * 128;
                    val = __ldg(inv.attn_output + head_off + h_tid);
                    float sum_sq = val * val;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
                    if (lane == 0u) sh.rec.warp_sums[warp] = sum_sq;
                }
                __syncthreads();
                if (valid_task)
                {
                    const unsigned w_base = static_cast<unsigned>(half_cta) * 4u;
                    float tot = 0.0f;
#pragma unroll
                    for (unsigned w = 0u; w < 4u; ++w) tot += sh.rec.warp_sums[w_base + w];
                    const float inv_rms = rsqrtf(tot / 128.0f + inv.ssm_norm_eps);
                    const float g_eff = inv.ssm_norm_subtract_one
                        ? (1.0f + __ldg(inv.ssm_norm_gamma + h_tid))
                        : __ldg(inv.ssm_norm_gamma + h_tid);
                    const float z = __ldg(inv.z.output + head_off + h_tid);
                    const float gate = (inv.ssm_norm_activation == GatedNormActivation::SiLU)
                        ? (z / (1.0f + expf(-z)))
                        : (inv.ssm_norm_activation == GatedNormActivation::Sigmoid
                               ? (1.0f / (1.0f + expf(-z))) : z);
                    const float out_val = (val * inv_rms) * g_eff * gate;
                    detail::stGlobalCsF32(inv.attn_output + head_off + h_tid, out_val);
                    const std::size_t lb_idx = static_cast<std::size_t>(h) * 4u + h_warp;
                    const std::size_t blk = bm_p4_w
                        ? (lb_idx * static_cast<unsigned>(inv.row_capacity) + static_cast<unsigned>(r))
                        : (static_cast<std::size_t>(r) * blocks_per_row + lb_idx);
                    detail::quantizeBlock32WithSum<kNeedP4Sums>(
                        out_val, q8_codes + blk * 32u, q8_scales + blk,
                        (kNeedP4Sums && p3_sums != nullptr) ? (p3_sums + blk) : nullptr, lane);
                }
                if (base_task + num_ctas * 2 < total_heads)
                    __syncthreads();
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 4: Non-Overlaid Continuous Cross-p_base Prefetched 16-Col ssm_out (160 tiles = 1 wave!)
        // ---------------------------------------------------------------------
        {
            const int lr4 = inv.live_rows ? *inv.live_rows : inv.row_capacity;
            if constexpr (kCompat)
            {
                const unsigned cta4 = blockIdx.x;
                const unsigned gd4 = gridDim.x;
                if (inv.ssm_out.isFloating())
                {
                    grouped_verifier::runVerifierFloatProjection(
                        inv.attn_output, inv.ssm_out, inv.ssm_out.output, nullptr,
                        lr4, inv.ssm_out.float_n, static_cast<int>(cta4), static_cast<int>(gd4), sh.norm_256);
                }
                else
                {
                    auto *sb4 = static_cast<unsigned char *>(inv.scratch);
                    auto *q8_codes  = reinterpret_cast<int8_t *>(sb4 + inv.scratch_off[6]);
                    auto *q8_scales = reinterpret_cast<float *>(sb4 + inv.scratch_off[7]);
                    const unsigned out_tiles = (static_cast<unsigned>(inv.ssm_out.weights.n) + 15u) >> 4;
                    for (unsigned tile = cta4; tile < out_tiles; tile += gd4)
                        grouped_verifier::verifierTile16Dp4aRow8Dynamic(
                            inv.ssm_out, tile << 4, lr4, q8_codes, q8_scales, sh.proj);
                }
            }
            else
            {
                if constexpr (kOutCb == 19u)
                {
                    const unsigned cta4 = blockIdx.x;
                    const unsigned gd4 = gridDim.x;
                    auto *sb4 = static_cast<unsigned char *>(inv.scratch);
                    auto *q8_codes  = reinterpret_cast<int8_t *>(sb4 + inv.scratch_off[6]);
                    auto *q8_scales = reinterpret_cast<float *>(sb4 + inv.scratch_off[7]);
                    const unsigned out_tiles = (static_cast<unsigned>(inv.ssm_out.weights.n) + 15u) >> 4;
                    const bool bm_p4_r =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        (lr4 >= 2) &&
                        ((static_cast<unsigned>(inv.ssm_out.weights.n) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(inv.ssm_out.weights.payload) & 15u) == 0u);
#else
                        false;
#endif
                    for (unsigned tile = cta4; tile < out_tiles; tile += gd4)
                    {
                        detail::fastOutQ8Tile16Pref(
                            inv, inv.ssm_out, tile << 4, bm_p4_r, lr4, q8_codes, q8_scales, sh);
                        if (tile + gd4 < out_tiles)
                            __syncthreads();
                    }
                }
                else
                {
                    if (detail::q56FastEligible<kOutCb, 16u>(inv.ssm_out.weights))
                    {
#pragma unroll 1
                        for (unsigned col0 = blockIdx.x << 4;
                             col0 < static_cast<unsigned>(inv.ssm_out.weights.n);
                             col0 += (gridDim.x << 4))
                        {
                            const auto *sb4 = static_cast<const unsigned char *>(inv.scratch);
                            detail::fastQ56Tile16Kb16<kOutCb>(
                                inv.ssm_out, col0, (lr4 >= 2), static_cast<unsigned>(inv.row_capacity), lr4,
                                reinterpret_cast<const int8_t *>(sb4 + inv.scratch_off[6]),
                                reinterpret_cast<const float *>(sb4 + inv.scratch_off[7]),
                                (kOutCb == 7u) ? detail::localActSumsBuf(inv) : nullptr,
                                sh);
                            if (col0 + (gridDim.x << 4) < static_cast<unsigned>(inv.ssm_out.weights.n))
                                __syncthreads();
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (unsigned col0 = blockIdx.x << 4;
                             col0 < static_cast<unsigned>(inv.ssm_out.weights.n);
                             col0 += (gridDim.x << 4))
                        {
                            const auto *sb4 = static_cast<const unsigned char *>(inv.scratch);
                            grouped_verifier::verifierTile16Dp4aRow8<kOutCb, false, false>(
                                inv.ssm_out, col0, lr4,
                                reinterpret_cast<const int8_t *>(sb4 + inv.scratch_off[6]),
                                reinterpret_cast<const float *>(sb4 + inv.scratch_off[7]),
                                sh.proj);
                            if (col0 + (gridDim.x << 4) < static_cast<unsigned>(inv.ssm_out.weights.n))
                                __syncthreads();
                        }
                    }
                }
            }
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_gdn
