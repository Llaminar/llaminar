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
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierMma.cuh"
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
            /** @brief Compact 32-col ldm workspace for P2 Q8_0 QKV+Z + fused ShortConv1d (16,384 B). */
            union
            {
                struct
                {
                    alignas(16) uint4 w_u4[8][32][2];   // 8,192 B (overlays raw[8][48] = 6,144 B)
                    alignas(16) uint4 a_u4[8][16][2];   // 4,096 B
                    alignas(16) float w_slo[8][32];     // 1,024 B
                    alignas(16) float w_shi[8][32];     // 1,024 B
                    alignas(16) float a_sc[8][16];      //   512 B
                    alignas(16) int16_t a_sm[8][16];    //   256 B
                } s;
                alignas(16) float part[8][16][32];      // 16,384 B
            } s32;
            /** @brief Non-overlaid 32-col coalesced uint4 Q5_K/Q6_K direct-IMMA workspace (23,296 B <= 23,552 B). */
            struct
            {
                alignas(16) uint4 raw[8][48];           //  6,144 B (Q5_K uses 40, Q6_K uses 48)
                alignas(16) float part[8][16][32];      // 16,384 B (non-overlaid -> skips pre-store sync!)
                alignas(16) float a_sc[8][16];          //    512 B (saves 8 live regs in Q5_K inner loop)
                alignas(16) int16_t a_sm[8][16];        //    256 B
            } q32;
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
            /** @brief 1-pass <=16-row linear recurrence staging with inline flush (18,560 B). */
            struct
            {
                alignas(16) float4 q4[16][4][8];    // 8,192 B
                alignas(16) float4 k4[16][4][8];    // 8,192 B
                alignas(16) float v_local[16][32];  // 2,048 B
                float decay[16];                    //    64 B
                float beta_h[16];                   //    64 B
                int meta[4];                        //    16 B (CTA-uniform h, v_begin, v_cnt)
            } rec16;                                // 18,576 B <= 23,552 B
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
            if (hidden != 2560 || live_rows == 1)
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
            constexpr int kHidden = 2560;
            constexpr int kWidth = kHidden * 4;
            constexpr int kBlocksPerBranch = kHidden / 32;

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

                // Issue two 5-element concurrent __ldg waves while preserving exact ascending stride-256 fmaf order.
                float sq_sum = 0.0f;
#pragma unroll
                for (int wv = 0; wv < 2; ++wv)
                {
                    const int base_ch = wv * 1280 + static_cast<int>(tid);
                    float pr[5], pb[5];
                    if (has_previous_write)
                    {
#pragma unroll
                        for (int k = 0; k < 5; ++k)
                        {
                            const int ch = base_ch + k * 256;
                            pr[k] = __ldg(prev_residual + br_base + ch);
                            pb[k] = __ldg(prev_block + r1 + ch);
                        }
#pragma unroll
                        for (int k = 0; k < 5; ++k)
                        {
                            const int ch = base_ch + k * 256;
                            const float v = qwen4exp::branch_norm_native::residualValue(pr[k], gb, pb[k]);
                            stGlobalCsF32(trunk_out + br_base + ch, v);
                            sh.proj.hc_norm.post[ch] = v;
                            sq_sum = fmaf(v, v, sq_sum);
                        }
                    }
                    else
                    {
#pragma unroll
                        for (int k = 0; k < 5; ++k)
                            pr[k] = __ldg(trunk_out + br_base + base_ch + k * 256);
#pragma unroll
                        for (int k = 0; k < 5; ++k)
                        {
                            const int ch = base_ch + k * 256;
                            sh.proj.hc_norm.post[ch] = pr[k];
                            sq_sum = fmaf(pr[k], pr[k], sq_sum);
                        }
                    }
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, sh.proj.hc_norm.norm256);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, kHidden, hc_eps);

                const auto *post4 = reinterpret_cast<const float4 *>(sh.proj.hc_norm.post);
                const auto *gain4 = reinterpret_cast<const float4 *>(norm_gain + br_off);
                auto *out4 = normalized_out ? reinterpret_cast<float4 *>(normalized_out + br_base) : nullptr;
                const std::size_t q_blk_base = (static_cast<std::size_t>(row) * 4u + br) * kBlocksPerBranch;
                const std::size_t br_blk_base = static_cast<std::size_t>(br) * kBlocksPerBranch;
                const std::size_t rc_s = static_cast<std::size_t>(row_capacity);
                constexpr int kQuads = kHidden >> 2; // 640 quads -> 3 iters/thread
#pragma unroll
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
            const bool active = EvenOdd ? ((cta_id & 1u) == 0u && cta_id < 160u) : (cta_id < 80u);
            if (!active)
                return;
            const unsigned blk = EvenOdd ? (cta_id >> 1) : cta_id; // 0..79
            const unsigned ch0 = blk * 32u;
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned br = warp & 3u;
            const unsigned hi16 = warp >> 2;
            const unsigned col0 = br * 2560u + ch0 + hi16 * 16u;
            const unsigned wc = lane >> 1;
            const unsigned wh = lane & 1u;
            const unsigned lr = lane >> 2;
            const unsigned kw = lane & 3u;
            const unsigned rc0 = kw * 2u;
            const unsigned rc1 = rc0 + 1u;
            const bool has_hi = (live_rows > 8);

            // Stage all 10 blocks of prim & res activations once across 256 threads.
            const unsigned total_act_u4 = static_cast<unsigned>(live_rows) * 20u;
            for (unsigned idx = tid; idx < total_act_u4; idx += 256u)
            {
                const unsigned rb = idx >> 1;
                const unsigned hh = idx & 1u;
                const unsigned rr = rb / 10u;
                const unsigned bb = rb - rr * 10u;
                sh.hcup.u.ap[bb][rr][hh ^ (rr & 1u)] = __ldg(
                    reinterpret_cast<const uint4 *>(prim_codes + static_cast<std::size_t>(rr) * 320u + bb * 32u) + hh);
                sh.hcup.u.ar[bb][rr][hh ^ (rr & 1u)] = __ldg(
                    reinterpret_cast<const uint4 *>(res_codes + static_cast<std::size_t>(rr) * 320u + bb * 32u) + hh);
                if (hh == 0u)
                {
                    sh.hcup.u.sp[bb][rr] = __ldg(prim_scales + static_cast<std::size_t>(rr) * 10u + bb);
                    sh.hcup.u.sr[bb][rr] = __ldg(res_scales + static_cast<std::size_t>(rr) * 10u + bb);
                }
            }

            const auto *wsp = static_cast<const uint16_t *>(w.scales);
            auto ldw = [&](unsigned b, uint4 &pw, uint16_t &sc) __attribute__((always_inline)) {
                const std::size_t lin = static_cast<std::size_t>(b) * 10240u + col0;
                pw = grouped_verifier::ldGlobalCsU4(reinterpret_cast<const uint4 *>(w.payload + lin * 32u) + lane);
                if (lane < 16u)
                    sc = grouped_verifier::ldGlobalCsU16(wsp + lin + lane);
            };
            uint4 w0{}, w1{};
            uint16_t s0 = 0u, s1 = 0u;
            ldw(0u, w0, s0);
            ldw(1u, w1, s1);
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
            for (unsigned b = 0u; b < 10u; ++b)
            {
                uint4 w2{};
                uint16_t s2 = 0u;
                if (b + 2u < 10u)
                    ldw(b + 2u, w2, s2);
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
                    const std::size_t o = static_cast<std::size_t>(r) * 10240u + col0 + lr;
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
                const std::size_t r4 = static_cast<std::size_t>(r) * 10240u + ch0 + lane;
                float sum = 0.0f;
#pragma unroll
                for (int b = 0; b < 4; ++b)
                    sum = qwen4exp::branch_norm_native::appendReadBranch(
                        sum, sh.hcup.rl[b][r][lane], __ldg(normalized_branches + r4 + static_cast<std::size_t>(b) * 2560u));
                sum = __fmul_rn(sum, 0.25f);
                const std::size_t r1 = static_cast<std::size_t>(r) * 2560u + ch0 + lane;
                if (mixed_out != nullptr)
                    mixed_out[r1] = sum;
                if (mixed_fp16 != nullptr)
                    mixed_fp16[r1] = __float2half_rn(sum);
                const std::size_t qb = block_major
                    ? (static_cast<std::size_t>(blk) * static_cast<unsigned>(row_capacity) + static_cast<unsigned>(r))
                    : (static_cast<std::size_t>(r) * 80u + blk);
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
            const unsigned or0 = tid >> 5;   // warp id: 0..7 (warp-uniform row!)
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
                    hist[tap][cc] = inv.conv_state[static_cast<std::size_t>(col0) * 3u + tid];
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
                        const int p1 = static_cast<int>(inv.tree_meta->parent_row[r]);
                        const int p2 = (p1 >= 0) ? static_cast<int>(inv.tree_meta->parent_row[p1]) : -1;
                        const int p3 = (p2 >= 0) ? static_cast<int>(inv.tree_meta->parent_row[p2]) : -1;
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
                    float *cs = inv.conv_state + static_cast<std::size_t>(ch) * 3u;
                    cs[0] = h1;
                    cs[1] = h2;
                    cs[2] = x;
                }
            };

            eval_row(static_cast<int>(or0));
            if (static_cast<int>(or0 + 8u) < live_rows)
                eval_row(static_cast<int>(or0 + 8u));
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
         * @brief Continuous cross-p_base 1-ahead coalesced uint4 Q5_K/Q6_K 32-col tile with direct
         *        register-fragment transposed m16n8k32.s8 IMMA and optional inline parallel ShortConv1d.
         *
         * Key economies vs unfused ldmatrix.x4 and direct non-transposed dir32:
         * - Zero w_u4/a_u4 SMEM transpose and zero ldmatrix: unpacks wa[0..3] straight from warp-private
         *   sh.q32.raw[8][48] (6,144 B) and loads row-major xb[0..1] via L1-cached __ldg (M = 1..16!).
         * - All 16 FP32 accumulators (alA/ahA/alB/ahB) stay in registers (zero SMEM RMW per K-block!).
         * - Only 2 IMMAs/block at M <= 8 for Q5_K (half of dir32!), weight scales decoded once/block
         *   and broadcast via __shfl_sync (zero w_slo/w_shi SMEM), in-warp 2-dp4a+shfl Q5_K act sums
         *   (zero global act_sums R/W and zero block-major scatter overhead!).
         * - Non-overlaid sh.q32.part[8][16][32] eliminates pre-store __syncthreads(); last block of each
         *   8-warp chunk prefetches first block of the next chunk across the partition reduction barrier.
         * - Caller guarantees q56FastEligible<CB, 32u>(proj.weights) and col0 + 32 <= w.n on sm_80+.
         */
        template <std::uint8_t CB, bool AllowConv>
        __device__ __forceinline__ void fastQ56Tile32Pref(
            const GroupedVerifierGDNInvocation &inv,
            const VerifierProjection &proj,
            unsigned col0,
            int live_rows,
            const int8_t *__restrict__ ac,
            const float *__restrict__ as,
            VerifierGDNShared &sh)
        {
            static_assert(CB == 7u || CB == 8u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            namespace sb_ns = ::llaminar2::native_quantised_superblock;
            namespace nq_ns = ::llaminar2::cuda_native_quantised;
            constexpr unsigned kPayB = (CB == 7u) ? 20u : 24u;
            constexpr unsigned kVec16 = (32u * kPayB) >> 4; // 40 (Q5_K) or 48 (Q6_K)
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned lr = lane >> 2;
            const unsigned kw = lane & 3u;

            auto ldw = [&](unsigned b, bool first_b, uint4 &p0, uint4 &p1, uint32_t &pr, uint32_t &sr) __attribute__((always_inline)) {
                const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(w);
                const std::size_t lin = static_cast<std::size_t>(b) * n + col0;
                const uint4 *pb4 = reinterpret_cast<const uint4 *>(w.payload + lin * kPayB);
                p0 = grouped_verifier::ldGlobalCsU4(pb4 + lane);
                if (lane < kVec16 - 32u)
                    p1 = grouped_verifier::ldGlobalCsU4(pb4 + 32u + lane);
                const unsigned b_ph = b + mp.superblock_phase;
                const bool new_sb = first_b || ((b_ph & 7u) == 0u);
                const unsigned sbr = b_ph >> 3;
                if constexpr (CB == 7u)
                {
                    if (lane < 12u)
                        pr = grouped_verifier::ldGlobalCsU32(
                            reinterpret_cast<const uint32_t *>(
                                reinterpret_cast<const uint8_t *>(mp.primary) + (lin >> 1) * 3u) + lane);
                    if (new_sb)
                        sr = grouped_verifier::ldGlobalCsU32(
                            reinterpret_cast<const uint32_t *>(mp.secondary) +
                            static_cast<std::size_t>(sbr) * n + col0 + lane);
                }
                else
                {
                    pr = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(mp.primary) + lin + lane);
                    if (new_sb)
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
                if (warp < chunk)
                {
                    float alA[4] = {}, ahA[4] = {}, alB[4] = {}, ahB[4] = {};
                    const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
                    const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
                    const unsigned bb = (pb + warp) * bps;
                    const unsigned be = min(blocks, bb + bps);
                    if (bb < be)
                    {
                        uint4 p0c{}, p1c{};
                        uint32_t prc = 0u, src = 0u;
                        ldw(bb, true, p0c, p1c, prc, src);
#pragma unroll 1
                        for (unsigned b = bb; b < be; ++b)
                        {
                            sh.q32.raw[warp][lane] = p0c;
                            if (lane < kVec16 - 32u)
                                sh.q32.raw[warp][32u + lane] = p1c;
                            uint4 p0n{}, p1n{};
                            uint32_t prn = 0u, srn = src;
                            if (b + 1u < be)
                                ldw(b + 1u, false, p0n, p1n, prn, srn);

                            grouped_verifier::DecodedVerifierBlockScale my_ws{};
                            if constexpr (CB == 7u)
                            {
                                const unsigned bit = lane * 12u, wi = bit >> 5;
                                const uint32_t cl = __shfl_sync(0xffffffffu, prc, wi);
                                const uint32_t ch = __shfl_sync(0xffffffffu, prc, min(wi + 1u, 11u));
                                const auto dm_sb = sb_ns::decodeSuperblockMetadata<7u>(
                                    __funnelshift_r(cl, ch, bit & 31u) & 0xFFFu, src);
                                my_ws = grouped_verifier::decodeBlockScaleOnce<7u>(
                                    dm_sb.primary, dm_sb.secondary, 0u, uint16_t{0});
                                reinterpret_cast<float *>(&sh.q32.raw[warp][40])[lane] = my_ws.s_lo;
                            }
                            else
                            {
                                const auto dm_sb = sb_ns::decodeSuperblockMetadata<8u>(
                                    static_cast<uint16_t>(prc), static_cast<uint16_t>(src));
                                my_ws = grouped_verifier::decodeBlockScaleOnce<8u>(
                                    dm_sb.primary, dm_sb.secondary, 0u, uint16_t{0});
                            }

                            const uint32_t *aw = reinterpret_cast<const uint32_t *>(ac);
                            const bool valid_rL = (static_cast<int>(lr) < live_rows);
                            const std::size_t offL = (static_cast<std::size_t>(lr) * blocks + b) * 8u + kw;
                            const uint32_t xbL[2] = {
                                valid_rL ? __ldg(aw + offL) : 0u,
                                valid_rL ? __ldg(aw + offL + 4u) : 0u
                            };
                            if (kw == 0u)
                                sh.q32.a_sc[warp][lr] = valid_rL ? __ldg(as + static_cast<std::size_t>(lr) * blocks + b) : 0.0f;
                            if constexpr (CB == 7u)
                            {
                                int32_t smL = __dp4a(static_cast<int32_t>(xbL[0]), 0x01010101, 0);
                                smL = __dp4a(static_cast<int32_t>(xbL[1]), 0x01010101, smL);
                                smL += __shfl_xor_sync(0xffffffffu, smL, 1);
                                smL += __shfl_xor_sync(0xffffffffu, smL, 2);
                                if (kw == 0u)
                                    sh.q32.a_sm[warp][lr] = static_cast<int16_t>(smL);
                            }
                            if (live_rows > 8)
                            {
                                const bool valid_rH = (static_cast<int>(lr + 8u) < live_rows);
                                if (kw == 0u)
                                    sh.q32.a_sc[warp][lr + 8u] = valid_rH ? __ldg(as + static_cast<std::size_t>(lr + 8u) * blocks + b) : 0.0f;
                                if constexpr (CB == 7u)
                                {
                                    const std::size_t offH = (static_cast<std::size_t>(lr + 8u) * blocks + b) * 8u + kw;
                                    const uint32_t h0 = valid_rH ? __ldg(aw + offH) : 0u;
                                    const uint32_t h1 = valid_rH ? __ldg(aw + offH + 4u) : 0u;
                                    int32_t smH = __dp4a(static_cast<int32_t>(h0), 0x01010101, 0);
                                    smH = __dp4a(static_cast<int32_t>(h1), 0x01010101, smH);
                                    smH += __shfl_xor_sync(0xffffffffu, smH, 1);
                                    smH += __shfl_xor_sync(0xffffffffu, smH, 2);
                                    if (kw == 0u)
                                        sh.q32.a_sm[warp][lr + 8u] = static_cast<int16_t>(smH);
                                }
                            }

                            __syncwarp(0xffffffffu);
                            const uint32_t *rw = reinterpret_cast<const uint32_t *>(sh.q32.raw[warp]);
                            auto run_half = [&](unsigned c_off, float (&al)[4], float (&ah)[4]) __attribute__((always_inline)) {
                                const unsigned c0 = c_off + lr;
                                const unsigned c1 = c0 + 8u;
                                uint32_t wa[4];
                                if constexpr (CB == 7u)
                                {
                                    const unsigned sh4 = kw * 4u;
                                    const uint32_t r0 = rw[c0 * 5u + kw];
                                    const uint32_t qh0 = rw[c0 * 5u + 4u];
                                    wa[0] = (r0 & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh0 >> sh4) & 15u);
                                    wa[2] = ((r0 >> 4) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh0 >> (sh4 + 16u)) & 15u);
                                    const uint32_t r1 = rw[c1 * 5u + kw];
                                    const uint32_t qh1 = rw[c1 * 5u + 4u];
                                    wa[1] = (r1 & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh1 >> sh4) & 15u);
                                    wa[3] = ((r1 >> 4) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh1 >> (sh4 + 16u)) & 15u);
                                }
                                else
                                {
                                    const unsigned sh8 = kw * 8u;
                                    const uint32_t r0 = rw[c0 * 6u + kw];
                                    wa[0] = nq_ns::q6k_decode_4_signed(r0 & 0x0F0F0F0Fu, (rw[c0 * 6u + 4u] >> sh8) & 255u);
                                    wa[2] = nq_ns::q6k_decode_4_signed((r0 >> 4) & 0x0F0F0F0Fu, (rw[c0 * 6u + 5u] >> sh8) & 255u);
                                    const uint32_t r1 = rw[c1 * 6u + kw];
                                    wa[1] = nq_ns::q6k_decode_4_signed(r1 & 0x0F0F0F0Fu, (rw[c1 * 6u + 4u] >> sh8) & 255u);
                                    wa[3] = nq_ns::q6k_decode_4_signed((r1 >> 4) & 0x0F0F0F0Fu, (rw[c1 * 6u + 5u] >> sh8) & 255u);
                                }
                                grouped_verifier::DecodedVerifierBlockScale ws0{}, ws1{};
                                if constexpr (CB == 7u)
                                {
                                    const float *slo_s = reinterpret_cast<const float *>(&sh.q32.raw[warp][40]);
                                    ws0.s_lo = slo_s[c0];
                                    ws1.s_lo = slo_s[c1];
                                }
                                else
                                {
                                    ws0.s_lo = __shfl_sync(0xffffffffu, my_ws.s_lo, c0);
                                    ws1.s_lo = __shfl_sync(0xffffffffu, my_ws.s_lo, c1);
                                }
                                ws0.s_hi = __shfl_sync(0xffffffffu, my_ws.s_hi, c0);
                                ws1.s_hi = __shfl_sync(0xffffffffu, my_ws.s_hi, c1);
                                auto dm = [&](const uint32_t (&xb)[2], unsigned r_off, float (&acc)[4]) __attribute__((always_inline)) {
                                    int32_t dl[4] = {}, dh[4] = {};
                                    if constexpr (CB == 8u)
                                    {
                                        const uint32_t x0[2] = {xb[0], 0u};
                                        const uint32_t x1[2] = {0u, xb[1]};
                                        grouped_verifier::mmaM16N8K32(dl, wa, x0);
                                        grouped_verifier::mmaM16N8K32(dh, wa, x1);
                                    }
                                    else
                                    {
                                        grouped_verifier::mmaM16N8K32(dl, wa, xb);
                                    }
                                    const float sc0 = sh.q32.a_sc[warp][r_off + kw * 2u];
                                    const float sc1 = sh.q32.a_sc[warp][r_off + kw * 2u + 1u];
                                    const int32_t s0 = (CB == 7u) ? static_cast<int32_t>(sh.q32.a_sm[warp][r_off + kw * 2u]) : 0;
                                    const int32_t s1 = (CB == 7u) ? static_cast<int32_t>(sh.q32.a_sm[warp][r_off + kw * 2u + 1u]) : 0;
                                    acc[0] = __fadd_rn(acc[0], grouped_verifier::evalReducedTermsPreDecoded<CB>(dl[0], dh[0], sc0, ws0, s0, 0, 0, 0));
                                    acc[1] = __fadd_rn(acc[1], grouped_verifier::evalReducedTermsPreDecoded<CB>(dl[1], dh[1], sc1, ws0, s1, 0, 0, 0));
                                    acc[2] = __fadd_rn(acc[2], grouped_verifier::evalReducedTermsPreDecoded<CB>(dl[2], dh[2], sc0, ws1, s0, 0, 0, 0));
                                    acc[3] = __fadd_rn(acc[3], grouped_verifier::evalReducedTermsPreDecoded<CB>(dl[3], dh[3], sc1, ws1, s1, 0, 0, 0));
                                };
                                dm(xbL, 0u, al);
                                if (live_rows > 8)
                                {
                                    const bool valid_rH = (static_cast<int>(lr + 8u) < live_rows);
                                    const std::size_t offH = (static_cast<std::size_t>(lr + 8u) * blocks + b) * 8u + kw;
                                    const uint32_t xbH[2] = {
                                        valid_rH ? __ldg(aw + offH) : 0u,
                                        valid_rH ? __ldg(aw + offH + 4u) : 0u
                                    };
                                    dm(xbH, 8u, ah);
                                }
                            };
                            run_half(0u, alA, ahA);
                            run_half(16u, alB, ahB);
                            __syncwarp(0xffffffffu);
                            p0c = p0n; p1c = p1n; prc = prn; src = srn;
                        }
                    }
                    auto st_p = [&](unsigned c_off, const float (&al)[4], const float (&ah)[4]) __attribute__((always_inline)) {
                        sh.q32.part[warp][kw * 2u][c_off + lr]          = al[0];
                        sh.q32.part[warp][kw * 2u + 1u][c_off + lr]     = al[1];
                        sh.q32.part[warp][kw * 2u][c_off + lr + 8u]     = al[2];
                        sh.q32.part[warp][kw * 2u + 1u][c_off + lr + 8u] = al[3];
                        if (live_rows > 8)
                        {
                            sh.q32.part[warp][kw * 2u + 8u][c_off + lr]          = ah[0];
                            sh.q32.part[warp][kw * 2u + 9u][c_off + lr]          = ah[1];
                            sh.q32.part[warp][kw * 2u + 8u][c_off + lr + 8u]     = ah[2];
                            sh.q32.part[warp][kw * 2u + 9u][c_off + lr + 8u]     = ah[3];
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
                        if (po < chunk) o0 = __fadd_rn(o0, sh.q32.part[po][or0][oc]);
                }
                if (static_cast<int>(or0 + 8u) < live_rows)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk) o1 = __fadd_rn(o1, sh.q32.part[po][or0 + 8u][oc]);
                }
                if (pb + 8u < static_cast<unsigned>(proj.k_partitions)) __syncthreads();
            }

            const unsigned oc = tid & 31u;
            const unsigned or0 = tid >> 5;
            if constexpr (AllowConv)
            {
                __syncthreads();
                auto *hist = reinterpret_cast<float (*)[32]>(&sh.q32.part[0][0][0]);
                if (tid < 96u)
                {
                    const unsigned cc = tid / 3u;
                    hist[tid - cc * 3u][cc] = inv.conv_state[static_cast<std::size_t>(col0) * 3u + tid];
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
                shortConv1dSiluTileColsParallel<true, true>(inv, col0, 32u, live_rows, sh.q32.part);
                return;
            }
            if (static_cast<int>(or0) < live_rows)
                proj.output[static_cast<std::size_t>(or0) * n + col0 + oc] = o0;
            if (static_cast<int>(or0 + 8u) < live_rows)
                proj.output[static_cast<std::size_t>(or0 + 8u) * n + col0 + oc] = o1;
#else
            (void)inv; (void)proj; (void)col0; (void)live_rows; (void)ac; (void)as; (void)sh;
#endif
        }

        /**
         * @brief Phase 4 continuous cross-p_base 1-ahead coalesced uint4 Q5_K/Q6_K 16-col ssm_out tile
         *        with direct register-fragment transposed m16n8k32.s8 IMMA (zero w_u4/a_u4 transpose!).
         *
         * Single coalesced uint4 payload load per lane (`lane < 20` Q5_K, `lane < 24` Q6_K),
         * non-overlaid sh.s16.part[8][16][16], strict 0-ULP ascending partition fold, M = 1..16.
         * Caller guarantees q56FastEligible<CB, 16u>(proj.weights) and col0 + 16 <= w.n on sm_80+.
         */
        template <std::uint8_t CB>
        __device__ __forceinline__ void fastOutQ56Tile16Pref(
            const VerifierProjection &proj,
            unsigned col0,
            int live_rows,
            const int8_t *__restrict__ ac,
            const float *__restrict__ as,
            VerifierGDNShared &sh)
        {
            static_assert(CB == 7u || CB == 8u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            namespace sb_ns = ::llaminar2::native_quantised_superblock;
            namespace nq_ns = ::llaminar2::cuda_native_quantised;
            constexpr unsigned kPayB = (CB == 7u) ? 20u : 24u;
            constexpr unsigned kVec16 = (16u * kPayB) >> 4; // 20 (Q5_K) or 24 (Q6_K)
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned kb = static_cast<unsigned>(proj.k_partitions);
            const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(w);
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned lr = lane >> 2;
            const unsigned kw = lane & 3u;
            const unsigned r_c0 = kw * 2u;
            const bool has_hi = (live_rows > 8);
            const uint32_t *aw = reinterpret_cast<const uint32_t *>(ac);

            auto ldw = [&](unsigned b, bool first_b, uint4 &p0, uint32_t &pr, uint32_t &sr) __attribute__((always_inline)) {
                const std::size_t lin = static_cast<std::size_t>(b) * n + col0;
                const uint4 *pb4 = reinterpret_cast<const uint4 *>(w.payload + lin * kPayB);
                if (lane < kVec16)
                    p0 = grouped_verifier::ldGlobalCsU4(pb4 + lane);
                const unsigned b_ph = b + mp.superblock_phase;
                const bool new_sb = first_b || ((b_ph & 7u) == 0u);
                const unsigned sbr = b_ph >> 3;
                if constexpr (CB == 7u)
                {
                    if (lane < 6u)
                        pr = grouped_verifier::ldGlobalCsU32(
                            reinterpret_cast<const uint32_t *>(
                                reinterpret_cast<const uint8_t *>(mp.primary) + (lin >> 1) * 3u) + lane);
                    if (new_sb && lane < 16u)
                        sr = grouped_verifier::ldGlobalCsU32(
                            reinterpret_cast<const uint32_t *>(mp.secondary) +
                            static_cast<std::size_t>(sbr) * n + col0 + lane);
                }
                else
                {
                    if (lane < 16u)
                    {
                        pr = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(mp.primary) + lin + lane);
                        if (new_sb)
                            sr = grouped_verifier::ldGlobalCsU16(
                                static_cast<const uint16_t *>(mp.secondary) +
                                static_cast<std::size_t>(sbr) * n + col0 + lane);
                    }
                }
            };

            uint4 *raw4 = &sh.s16.w_u4[warp][0][0];
            float out_acc = 0.0f;
            const unsigned or0 = tid >> 4;
            const unsigned oc = tid & 15u;
#pragma unroll 1
            for (unsigned pb = 0u; pb < kb; pb += 8u)
            {
                const unsigned chunk = min(8u, kb - pb);
                if (warp < chunk)
                {
                    float al[4] = {}, ah[4] = {};
                    const unsigned bb = (pb + warp) * bps;
                    const unsigned be = min(blocks, bb + bps);
                    if (bb < be)
                    {
                        uint4 p0c{};
                        uint32_t prc = 0u, src = 0u;
                        ldw(bb, true, p0c, prc, src);
#pragma unroll 1
                        for (unsigned b = bb; b < be; ++b)
                        {
                            if (lane < kVec16)
                                raw4[lane] = p0c;
                            uint4 p0n{};
                            uint32_t prn = 0u, srn = src;
                            if (b + 1u < be)
                                ldw(b + 1u, false, p0n, prn, srn);

                        grouped_verifier::DecodedVerifierBlockScale my_ws{};
                        if constexpr (CB == 7u)
                        {
                            const unsigned c_idx = lane & 15u;
                            const unsigned bit = c_idx * 12u, wi = bit >> 5;
                            const uint32_t cl = __shfl_sync(0xffffffffu, prc, wi);
                            const uint32_t ch = __shfl_sync(0xffffffffu, prc, min(wi + 1u, 5u));
                            if (lane < 16u)
                            {
                                const auto dm_sb = sb_ns::decodeSuperblockMetadata<7u>(
                                    __funnelshift_r(cl, ch, bit & 31u) & 0xFFFu, src);
                                my_ws = grouped_verifier::decodeBlockScaleOnce<7u>(
                                    dm_sb.primary, dm_sb.secondary, 0u, uint16_t{0});
                            }
                        }
                        else
                        {
                            if (lane < 16u)
                            {
                                const auto dm_sb = sb_ns::decodeSuperblockMetadata<8u>(
                                    static_cast<uint16_t>(prc), static_cast<uint16_t>(src));
                                my_ws = grouped_verifier::decodeBlockScaleOnce<8u>(
                                    dm_sb.primary, dm_sb.secondary, 0u, uint16_t{0});
                            }
                        }

                        const bool valid_rL = (static_cast<int>(lr) < live_rows);
                        const std::size_t offL = (static_cast<std::size_t>(lr) * blocks + b) * 8u + kw;
                        const uint32_t xbL[2] = {
                            valid_rL ? __ldg(aw + offL) : 0u,
                            valid_rL ? __ldg(aw + offL + 4u) : 0u
                        };
                        if (kw == 0u)
                            sh.s16.a_sc[warp][lr] = valid_rL ? __ldg(as + static_cast<std::size_t>(lr) * blocks + b) : 0.0f;
                        if constexpr (CB == 7u)
                        {
                            int32_t smL = __dp4a(static_cast<int32_t>(xbL[0]), 0x01010101, 0);
                            smL = __dp4a(static_cast<int32_t>(xbL[1]), 0x01010101, smL);
                            smL += __shfl_xor_sync(0xffffffffu, smL, 1);
                            smL += __shfl_xor_sync(0xffffffffu, smL, 2);
                            if (kw == 0u)
                                sh.s16.a_sm[warp][lr] = static_cast<int16_t>(smL);
                        }
                        uint32_t xbH[2] = {0u, 0u};
                        if (has_hi)
                        {
                            const bool valid_rH = (static_cast<int>(lr + 8u) < live_rows);
                            const std::size_t offH = (static_cast<std::size_t>(lr + 8u) * blocks + b) * 8u + kw;
                            xbH[0] = valid_rH ? __ldg(aw + offH) : 0u;
                            xbH[1] = valid_rH ? __ldg(aw + offH + 4u) : 0u;
                            if (kw == 0u)
                                sh.s16.a_sc[warp][lr + 8u] = valid_rH ? __ldg(as + static_cast<std::size_t>(lr + 8u) * blocks + b) : 0.0f;
                            if constexpr (CB == 7u)
                            {
                                int32_t smH = __dp4a(static_cast<int32_t>(xbH[0]), 0x01010101, 0);
                                smH = __dp4a(static_cast<int32_t>(xbH[1]), 0x01010101, smH);
                                smH += __shfl_xor_sync(0xffffffffu, smH, 1);
                                smH += __shfl_xor_sync(0xffffffffu, smH, 2);
                                if (kw == 0u)
                                    sh.s16.a_sm[warp][lr + 8u] = static_cast<int16_t>(smH);
                            }
                        }

                        __syncwarp(0xffffffffu);
                        const uint32_t *rw = reinterpret_cast<const uint32_t *>(raw4);
                        const unsigned c0 = lr;
                        const unsigned c1 = lr + 8u;
                        uint32_t wa[4];
                        if constexpr (CB == 7u)
                        {
                            const unsigned sh4 = kw * 4u;
                            const uint32_t r0 = rw[c0 * 5u + kw];
                            const uint32_t qh0 = rw[c0 * 5u + 4u];
                            wa[0] = (r0 & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh0 >> sh4) & 15u);
                            wa[2] = ((r0 >> 4) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh0 >> (sh4 + 16u)) & 15u);
                            const uint32_t r1 = rw[c1 * 5u + kw];
                            const uint32_t qh1 = rw[c1 * 5u + 4u];
                            wa[1] = (r1 & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh1 >> sh4) & 15u);
                            wa[3] = ((r1 >> 4) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((qh1 >> (sh4 + 16u)) & 15u);
                        }
                        else
                        {
                            const unsigned sh8 = kw * 8u;
                            const uint32_t r0 = rw[c0 * 6u + kw];
                            wa[0] = nq_ns::q6k_decode_4_signed(r0 & 0x0F0F0F0Fu, (rw[c0 * 6u + 4u] >> sh8) & 255u);
                            wa[2] = nq_ns::q6k_decode_4_signed((r0 >> 4) & 0x0F0F0F0Fu, (rw[c0 * 6u + 5u] >> sh8) & 255u);
                            const uint32_t r1 = rw[c1 * 6u + kw];
                            wa[1] = nq_ns::q6k_decode_4_signed(r1 & 0x0F0F0F0Fu, (rw[c1 * 6u + 4u] >> sh8) & 255u);
                            wa[3] = nq_ns::q6k_decode_4_signed((r1 >> 4) & 0x0F0F0F0Fu, (rw[c1 * 6u + 5u] >> sh8) & 255u);
                        }
                        grouped_verifier::DecodedVerifierBlockScale ws0{}, ws1{};
                        ws0.s_lo = __shfl_sync(0xffffffffu, my_ws.s_lo, c0);
                        ws0.s_hi = __shfl_sync(0xffffffffu, my_ws.s_hi, c0);
                        ws1.s_lo = __shfl_sync(0xffffffffu, my_ws.s_lo, c1);
                        ws1.s_hi = __shfl_sync(0xffffffffu, my_ws.s_hi, c1);
                        auto dm = [&](const uint32_t (&xb)[2], unsigned r_off, float (&acc)[4]) __attribute__((always_inline)) {
                            int32_t dl[4] = {}, dh[4] = {};
                            if constexpr (CB == 8u)
                            {
                                const uint32_t x0[2] = {xb[0], 0u};
                                const uint32_t x1[2] = {0u, xb[1]};
                                grouped_verifier::mmaM16N8K32(dl, wa, x0);
                                grouped_verifier::mmaM16N8K32(dh, wa, x1);
                            }
                            else
                            {
                                grouped_verifier::mmaM16N8K32(dl, wa, xb);
                            }
                            const float sc0 = sh.s16.a_sc[warp][r_off + r_c0];
                            const float sc1 = sh.s16.a_sc[warp][r_off + r_c0 + 1u];
                            const int32_t s0 = (CB == 7u) ? static_cast<int32_t>(sh.s16.a_sm[warp][r_off + r_c0]) : 0;
                            const int32_t s1 = (CB == 7u) ? static_cast<int32_t>(sh.s16.a_sm[warp][r_off + r_c0 + 1u]) : 0;
                            acc[0] = __fadd_rn(acc[0], grouped_verifier::evalReducedTermsPreDecoded<CB>(dl[0], dh[0], sc0, ws0, s0, 0, 0, 0));
                            acc[1] = __fadd_rn(acc[1], grouped_verifier::evalReducedTermsPreDecoded<CB>(dl[1], dh[1], sc1, ws0, s1, 0, 0, 0));
                            acc[2] = __fadd_rn(acc[2], grouped_verifier::evalReducedTermsPreDecoded<CB>(dl[2], dh[2], sc0, ws1, s0, 0, 0, 0));
                            acc[3] = __fadd_rn(acc[3], grouped_verifier::evalReducedTermsPreDecoded<CB>(dl[3], dh[3], sc1, ws1, s1, 0, 0, 0));
                        };
                        dm(xbL, 0u, al);
                        if (has_hi)
                            dm(xbH, 8u, ah);
                        __syncwarp(0xffffffffu);
                        p0c = p0n; prc = prn; src = srn;
                        }
                    }
                    sh.s16.part[warp][r_c0][lr]           = al[0];
                    sh.s16.part[warp][r_c0 + 1u][lr]      = al[1];
                    sh.s16.part[warp][r_c0][lr + 8u]      = al[2];
                    sh.s16.part[warp][r_c0 + 1u][lr + 8u] = al[3];
                    if (has_hi)
                    {
                        sh.s16.part[warp][r_c0 + 8u][lr]           = ah[0];
                        sh.s16.part[warp][r_c0 + 9u][lr]           = ah[1];
                        sh.s16.part[warp][r_c0 + 8u][lr + 8u]      = ah[2];
                        sh.s16.part[warp][r_c0 + 9u][lr + 8u]      = ah[3];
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
#else
            (void)proj; (void)col0; (void)live_rows; (void)ac; (void)as; (void)sh;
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
#pragma unroll 1
                for (unsigned pb = 0u; pb < kb; pb += 8u)
                {
                    const unsigned chunk = min(8u, kb - pb);
                    float alA[4] = {}, ahA[4] = {}, alB[4] = {}, ahB[4] = {};
                    if (warp < chunk)
                    {
                        const unsigned bb = (pb + warp) * bps;
                        const unsigned be = min(blocks, bb + bps);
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
                    if (pb + 8u < kb) __syncthreads();
                }
                if constexpr (AllowConv)
                {
                    __syncthreads();
                    auto *hist = reinterpret_cast<float (*)[32]>(&sh.s32.part[0][0][0]);
                    if (tid < 96u)
                    {
                        const unsigned cc = tid / 3u;
                        hist[tid - cc * 3u][cc] = inv.conv_state[static_cast<std::size_t>(col0) * 3u + tid];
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
                const unsigned warp = tid >> 5;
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
    __global__ __launch_bounds__(256, Mode == VerifierGDNCodebookMode::GeneralCompat ? 1 : 2)
    void cudaGroupedVerifierGDNKernel(const __grid_constant__ GroupedVerifierGDNInvocation inv)
    {
        constexpr bool kCompat = (Mode == VerifierGDNCodebookMode::GeneralCompat);
        constexpr uint8_t kQkvCb =
            (Mode == VerifierGDNCodebookMode::Q8Only) ? 19u :
            (Mode == VerifierGDNCodebookMode::Q6_Q8 || Mode == VerifierGDNCodebookMode::Q6_Q6) ? 8u : 7u;
        constexpr uint8_t kZCb =
            (Mode == VerifierGDNCodebookMode::Q5_Q6_Q8 || Mode == VerifierGDNCodebookMode::Q5_Q6_Q5 ||
             Mode == VerifierGDNCodebookMode::Q5_Q6_Q6) ? 8u : kQkvCb;
        constexpr uint8_t kOutCb =
            (Mode == VerifierGDNCodebookMode::Q6_Q6 || Mode == VerifierGDNCodebookMode::Q5_Q6_Q6) ? 8u :
            (Mode == VerifierGDNCodebookMode::Q5_Q5 || Mode == VerifierGDNCodebookMode::Q5_Q6_Q5) ? 7u : 19u;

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
                (live_rows >= 2) && (inv.hidden == 2560) && !has_quant_inj_p1 &&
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

            const unsigned hd_kb = static_cast<unsigned>(inv.hc_down.k_partitions);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = static_cast<unsigned>(inv.qkv.weights.n) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots2 = (inv.z.output != nullptr)
                ? (static_cast<unsigned>(inv.z.weights.n) / static_cast<unsigned>(inv.low_rank))
                : 0u;
            const bool use_allwarp_hd_2buf = (inv.hc_down.weights.codebook_id == 19u) &&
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
            else if (inv.hc_down.weights.codebook_id == 19u)
            {
                const unsigned down_tiles4 = (static_cast<unsigned>(inv.low_rank) + 3u) >> 2;
                for (unsigned task = static_cast<unsigned>(cta_id); task < inj_tasks + down_tiles4; task += static_cast<unsigned>(num_ctas))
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
                    else
                    {
                        const unsigned tile4 = task - inj_tasks;
                        grouped_verifier::verifierHCDownQ8SubWarp4Col(
                            inv.hc_down, tile4 << 2, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                }
            }
            else
            {
                const unsigned down_tiles = (static_cast<unsigned>(inv.low_rank) + 31u) >> 5;
                for (unsigned task = static_cast<unsigned>(cta_id); task < inj_tasks + down_tiles; task += static_cast<unsigned>(num_ctas))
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
                    hd_slots1, inv.qkv.output, inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            else
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    live_rows, inv.low_rank, inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            grid.sync();

            auto *q8_codes   = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *q8_scales  = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
            auto *mixed_fp16 = (inv.alpha_weights != nullptr || inv.beta_weights != nullptr)
                ? reinterpret_cast<__half *>(sb + inv.scratch_off[8])
                : nullptr;
            constexpr bool kNeedP2Sums = false;

            if constexpr (!kCompat)
            {
                std::int16_t *p1_sums = nullptr;
                const bool bm_p2_w =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    (kQkvCb == 19u && kZCb == 19u) && (live_rows >= 2) &&
                    ((static_cast<unsigned>(inv.qkv.weights.n) & 31u) == 0u) &&
                    ((static_cast<unsigned>(inv.z.weights.n) & 31u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(inv.qkv.weights.payload) & 15u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(inv.z.weights.payload) & 15u) == 0u);
#else
                    false;
#endif
                const bool use_fused_hcup_80 =
                    (live_rows >= 2) && (inv.low_rank == 320) && (inv.hidden == 2560) &&
                    (inv.hc_up_weights.n == 10240) && (inv.hc_up_weights.blocks_per_row == 10) &&
                    (num_ctas >= 80) &&
                    ((reinterpret_cast<std::uintptr_t>(inv.hc_up_weights.payload) & 15u) == 0u);
                if (use_fused_hcup_80)
                {
                    detail::fastHCUpReadQ8Fused80<kNeedP2Sums, false>(
                        sh, inv.hc_up_weights, live_rows, inv.row_capacity, bm_p2_w,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.normalized_out, inv.read_logits_out, inv.mixed_out, mixed_fp16,
                        q8_codes, q8_scales, p1_sums, static_cast<unsigned>(cta_id));
                    grid.sync();
                }
                else
                {
                    grouped_verifier::verifierTwoTermUpQ8Fast(
                        inv.hc_up_weights, live_rows,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.read_logits_out, sh.proj, cta_id, num_ctas);
                    grid.sync();
                    detail::fastHCReadNormQ8Exact<kNeedP2Sums>(
                        live_rows, inv.row_capacity, bm_p2_w, inv.hidden, inv.normalized_out, inv.read_logits_out,
                        inv.mixed_out, mixed_fp16, q8_codes, q8_scales, p1_sums, cta_id, num_ctas);
                    grid.sync();
                }
            }
            else
            {
                if (inv.hc_up_weights.codebook_id == 19u)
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
            auto *sb2 = static_cast<unsigned char *>(inv.scratch);
            auto *q8_codes   = reinterpret_cast<int8_t *>(sb2 + inv.scratch_off[6]);
            auto *q8_scales  = reinterpret_cast<float *>(sb2 + inv.scratch_off[7]);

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
                const unsigned qkv_tiles = (static_cast<unsigned>(inv.qkv.weights.n) + 15u) >> 4;
                const unsigned z_tiles = (static_cast<unsigned>(inv.z.weights.n) + 15u) >> 4;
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
            }
            else
            {
                if constexpr (kQkvCb == 19u && kZCb == 19u)
                {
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
                            if (is_qkv)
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
                else
                {
                    // Full aligned 32-col QKV (160 tiles + inline parallel ShortConv1d) + Z (96 tiles);
                    // L2-hot AB ran at top of P2 on Wave-2-idle CTAs [96..143] (0 us wall cost!).
                    if (detail::q56FastEligible<kQkvCb, 32u>(inv.qkv.weights))
                    {
#pragma unroll 1
                        for (unsigned col0 = cta2 << 5; col0 < static_cast<unsigned>(inv.qkv.weights.n); col0 += (gd2 << 5))
                        {
                            detail::fastQ56Tile32Pref<kQkvCb, true>(
                                inv, inv.qkv, col0, lr2, q8_codes, q8_scales, sh);
                            __syncthreads();
                        }
                    }
                    else
                    {
                        const unsigned qkv_t16 = (static_cast<unsigned>(inv.qkv.weights.n) + 15u) >> 4;
#pragma unroll 1
                        for (unsigned tile = cta2; tile < qkv_t16; tile += gd2)
                        {
                            const unsigned col_base = tile << 4;
                            grouped_verifier::verifierTile16Dp4aRow8<kQkvCb, false, false>(
                                inv.qkv, col_base, lr2, q8_codes, q8_scales, sh.proj);
                            __syncthreads();
                            detail::shortConv1dSiluTileColsParallel<false>(
                                inv, col_base, 16u, lr2, sh.s32.part);
                            __syncthreads();
                        }
                    }
                    const unsigned qkv_tiles = (static_cast<unsigned>(inv.qkv.weights.n) + 31u) >> 5;
                    const unsigned z_gen0 = (cta2 < qkv_tiles)
                        ? (cta2 + gd2 * ((qkv_tiles - cta2 + gd2 - 1u) / gd2))
                        : cta2;
                    if (detail::q56FastEligible<kZCb, 32u>(inv.z.weights))
                    {
#pragma unroll 1
                        for (unsigned col0 = (z_gen0 - qkv_tiles) << 5; col0 < static_cast<unsigned>(inv.z.weights.n); col0 += (gd2 << 5))
                        {
                            detail::fastQ56Tile32Pref<kZCb, false>(
                                inv, inv.z, col0, lr2, q8_codes, q8_scales, sh);
                            __syncthreads();
                        }
                    }
                    else
                    {
                        const unsigned z_t16 = (static_cast<unsigned>(inv.z.weights.n) + 15u) >> 4;
#pragma unroll 1
                        for (unsigned tile = cta2; tile < z_t16; tile += gd2)
                        {
                            grouped_verifier::verifierTile16Dp4aRow8<kZCb, false, false>(
                                inv.z, tile << 4, lr2, q8_codes, q8_scales, sh.proj);
                            __syncthreads();
                        }
                    }
                    const unsigned z_tiles = (static_cast<unsigned>(inv.z.weights.n) + 31u) >> 5;
                    qz_rem = (qkv_tiles + z_tiles) % gd2;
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

        // Phase 3a standalone ShortConv1d + SiLU is ONLY needed for kCompat (!kCompat fused it into Phase 2!).
        const int n_qkv = inv.qkv.weights.n;
        if constexpr (kCompat)
        {
            const unsigned tid = threadIdx.x;
            for (int ch = cta_id * 256 + static_cast<int>(tid); ch < n_qkv; ch += num_ctas * 256)
            {
                const float *cw = inv.conv_weight + static_cast<std::size_t>(ch) * 4u;
                const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
                const bool has_bias = (inv.conv_bias != nullptr);
                const float bias = has_bias ? inv.conv_bias[ch] : 0.0f;
                float *cs = inv.conv_state + static_cast<std::size_t>(ch) * 3u;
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
                        const int fold_src_base = static_cast<int>(lane & ~7u);
                        const int v_sub = static_cast<int>(warp) * 4 + static_cast<int>(lane >> 3);
                        const bool active_v = (v_sub < v_cnt);
                        const int my_vi = v_begin + v_sub;
                        float *S_head = inv.recurrence_state + static_cast<std::size_t>(h) * 128u * 128u;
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
                                const float beta_h = sh.rec16.beta_h[r];
                                const float4 k0 = sh.rec16.k4[r][0][d_sp];
                                const float4 k1 = sh.rec16.k4[r][1][d_sp];
                                const float4 k2 = sh.rec16.k4[r][2][d_sp];
                                const float4 k3 = sh.rec16.k4[r][3][d_sp];
                                float pkv = 0.0f;
                                st[0]  = __fmul_rn(st[0],  decay); pkv += st[0]  * k0.x;
                                st[1]  = __fmul_rn(st[1],  decay); pkv += st[1]  * k0.y;
                                st[2]  = __fmul_rn(st[2],  decay); pkv += st[2]  * k0.z;
                                st[3]  = __fmul_rn(st[3],  decay); pkv += st[3]  * k0.w;
                                st[4]  = __fmul_rn(st[4],  decay); pkv += st[4]  * k1.x;
                                st[5]  = __fmul_rn(st[5],  decay); pkv += st[5]  * k1.y;
                                st[6]  = __fmul_rn(st[6],  decay); pkv += st[6]  * k1.z;
                                st[7]  = __fmul_rn(st[7],  decay); pkv += st[7]  * k1.w;
                                st[8]  = __fmul_rn(st[8],  decay); pkv += st[8]  * k2.x;
                                st[9]  = __fmul_rn(st[9],  decay); pkv += st[9]  * k2.y;
                                st[10] = __fmul_rn(st[10], decay); pkv += st[10] * k2.z;
                                st[11] = __fmul_rn(st[11], decay); pkv += st[11] * k2.w;
                                st[12] = __fmul_rn(st[12], decay); pkv += st[12] * k3.x;
                                st[13] = __fmul_rn(st[13], decay); pkv += st[13] * k3.y;
                                st[14] = __fmul_rn(st[14], decay); pkv += st[14] * k3.z;
                                st[15] = __fmul_rn(st[15], decay); pkv += st[15] * k3.w;

                                // Preserve IEEE-754 +0.0f exactness (0.0f + -0.0f == +0.0f) while skipping s=0 SHFL!
                                float kv = __fadd_rn(0.0f, pkv);
#pragma unroll
                                for (int s = 1; s < 8; ++s)
                                {
                                    const float ps = detail::shflIdxF32(pkv, fold_src_base + s);
                                    if (d_sp == 0u) kv += ps;
                                }
                                float my_delta = 0.0f;
                                if (d_sp == 0u && active_v)
                                {
                                    my_delta = (sh.rec16.v_local[r][v_sub] - kv) * beta_h;
                                    if (inv.recurrence_compact_deltas != nullptr)
                                    {
                                        const int hm = sh.rec16.meta[0];
                                        float *d_row = inv.recurrence_compact_deltas +
                                            (static_cast<std::size_t>(r) * n_v + hm) * kCompactRecurrenceDeltaFloatsPerHead;
                                        detail::stGlobalCsF32(d_row + 128 + sh.rec16.meta[1] + v_sub, my_delta);
                                    }
                                }
                                const float delta = detail::shflIdxF32(my_delta, fold_src_base);

                                float pout = 0.0f;
                                {
                                    const float4 q0 = sh.rec16.q4[r][0][d_sp];
                                    st[0]  += k0.x * delta; pout += st[0]  * q0.x;
                                    st[1]  += k0.y * delta; pout += st[1]  * q0.y;
                                    st[2]  += k0.z * delta; pout += st[2]  * q0.z;
                                    st[3]  += k0.w * delta; pout += st[3]  * q0.w;
                                }
                                {
                                    const float4 q1 = sh.rec16.q4[r][1][d_sp];
                                    st[4]  += k1.x * delta; pout += st[4]  * q1.x;
                                    st[5]  += k1.y * delta; pout += st[5]  * q1.y;
                                    st[6]  += k1.z * delta; pout += st[6]  * q1.z;
                                    st[7]  += k1.w * delta; pout += st[7]  * q1.w;
                                }
                                {
                                    const float4 q2 = sh.rec16.q4[r][2][d_sp];
                                    st[8]  += k2.x * delta; pout += st[8]  * q2.x;
                                    st[9]  += k2.y * delta; pout += st[9]  * q2.y;
                                    st[10] += k2.z * delta; pout += st[10] * q2.z;
                                    st[11] += k2.w * delta; pout += st[11] * q2.w;
                                }
                                {
                                    const float4 q3 = sh.rec16.q4[r][3][d_sp];
                                    st[12] += k3.x * delta; pout += st[12] * q3.x;
                                    st[13] += k3.y * delta; pout += st[13] * q3.y;
                                    st[14] += k3.z * delta; pout += st[14] * q3.z;
                                    st[15] += k3.w * delta; pout += st[15] * q3.w;
                                }

                                float out_vi = __fadd_rn(0.0f, pout);
#pragma unroll
                                for (int s = 1; s < 8; ++s)
                                {
                                    const float ps = detail::shflIdxF32(pout, fold_src_base + s);
                                    if (d_sp == 0u) out_vi += ps;
                                }
                                if (d_sp == 0u && active_v)
                                    inv.attn_output[static_cast<std::size_t>(r) * n_z + sh.rec16.meta[0] * 128 + sh.rec16.meta[1] + v_sub] = out_vi;
                            }
                        }

                        if (inv.recurrence_compact_deltas == nullptr)
                        {
                            const int hm = sh.rec16.meta[0];
                            const int vb_m = sh.rec16.meta[1];
                            const int vc_m = sh.rec16.meta[2];
                            float *S_dst = inv.recurrence_state + static_cast<std::size_t>(hm) * 128u * 128u;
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
                                    sp[jg] = make_float4(st[jg * 4 + 0], st[jg * 4 + 1], st[jg * 4 + 2], st[jg * 4 + 3]);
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
            for (unsigned chunk = cta3; chunk < total_chunks; chunk += gd3)
            {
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

                float *S_head = inv.recurrence_state + static_cast<std::size_t>(h) * 128u * 128u;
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
                for (int r_base = 0; r_base < live_rows; r_base += 4)
                {
                    const int r_cnt = min(4, live_rows - r_base);
                    if (warp < 4u)
                    {
                        const int rb = static_cast<int>(warp);
                        if (rb < r_cnt)
                        {
                            const int r = r_base + rb;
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
                            const int r = r_base + rb;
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
                                const int r = r_base + rb;
                                inv.attn_output[static_cast<std::size_t>(r) * n_z + h * 128 + c * 32 + lane] = sh.rec.out_buf[rb][lane];
                                if (inv.recurrence_compact_deltas != nullptr)
                                {
                                    float *d_row = inv.recurrence_compact_deltas +
                                        (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                    d_row[128 + c * 32 + lane] = sh.rec.del_buf[rb][lane];
                                }
                            }
                        }
                        else if (c == 0 && inv.recurrence_compact_deltas != nullptr)
                        {
                            const int rb = static_cast<int>(warp - 4u);
                            if (rb < r_cnt)
                            {
                                const int r = r_base + rb;
                                float *d_row = inv.recurrence_compact_deltas +
                                    (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                d_row[lane]       = sh.rec.k_local[rb][lane];
                                d_row[lane + 32u] = sh.rec.k_local[rb][lane + 32u];
                                d_row[lane + 64u] = sh.rec.k_local[rb][lane + 64u];
                                d_row[lane + 96u] = sh.rec.k_local[rb][lane + 96u];
                                if (lane == 0u) d_row[256] = sh.rec.decay[rb];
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

                if (inv.recurrence_compact_deltas == nullptr && inv.tree_meta == nullptr)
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
            constexpr bool kNeedP4Sums = false;
            std::int16_t *p3_sums = nullptr;

            const bool bm_p4_w =
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                (!kCompat) && (kOutCb == 19u) && (live_rows >= 2) &&
                ((static_cast<unsigned>(inv.ssm_out.weights.n) & 15u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(inv.ssm_out.weights.payload) & 15u) == 0u);
#else
                false;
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
            const unsigned cta4 = blockIdx.x;
            const unsigned gd4 = gridDim.x;
            const int lr4 = inv.live_rows ? *inv.live_rows : inv.row_capacity;
            auto *sb4 = static_cast<unsigned char *>(inv.scratch);
            auto *q8_codes  = reinterpret_cast<int8_t *>(sb4 + inv.scratch_off[6]);
            auto *q8_scales = reinterpret_cast<float *>(sb4 + inv.scratch_off[7]);
            const unsigned out_tiles = (static_cast<unsigned>(inv.ssm_out.weights.n) + 15u) >> 4;
            if constexpr (kCompat)
            {
                for (unsigned tile = cta4; tile < out_tiles; tile += gd4)
                    grouped_verifier::verifierTile16Dp4aRow8Dynamic(
                        inv.ssm_out, tile << 4, lr4, q8_codes, q8_scales, sh.proj);
            }
            else
            {
                if constexpr (kOutCb == 19u)
                {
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
                        for (unsigned tile = cta4; tile < out_tiles; tile += gd4)
                        {
                            detail::fastOutQ56Tile16Pref<kOutCb>(
                                inv.ssm_out, tile << 4, lr4, q8_codes, q8_scales, sh);
                            if (tile + gd4 < out_tiles)
                                __syncthreads();
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (unsigned tile = cta4; tile < out_tiles; tile += gd4)
                        {
                            grouped_verifier::verifierTile16Dp4aRow8<kOutCb, false, false>(
                                inv.ssm_out, tile << 4, lr4, q8_codes, q8_scales, sh.proj);
                            if (tile + gd4 < out_tiles)
                                __syncthreads();
                        }
                    }
                }
            }
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_gdn
