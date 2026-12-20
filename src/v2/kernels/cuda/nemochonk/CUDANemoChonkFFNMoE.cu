/**
 * @file CUDANemoChonkFFNMoE.cu
 * @brief Persistent cooperative CUDA megakernel for NemoChonk Dense FFN and
 *        Latent Shortcut MoE (clamped ReLU^2, single fused AllReduce output).
 *
 * Roofline sm_86 architecture:
 *   - Decode (`M <= 16`): `DecodeFast` (`3 CTAs/SM`), 256-thread parallel deterministic top-K
 *     router (`E <= 512`), zero-hole warp32 `Q8_0`/`MXFP4` + coalesced `IQ2_S`/`IQ3_S` routed
 *     experts, non-local expert skipping, and strict 0-ULP serial-row byte equivalence for MTP!
 *   - Prefill (`M > 16`): `PrefillFast` (`2 CTAs/SM`, 21 KB overlaid SMEM), `328 TOPS` INT8 IMMA
 *     (`persistentImma128x128<19u>`) for dense/shared/latent Q8_0 GEMMs, 64x64x16 SMEM FP32 GEMM
 *     for `router_w`, and deterministic `RT_B=8` expert-bucketed warp32 routed UP/DOWN GEMM
 *     (amortizes `IQ2_S`/`IQ3_S`/`MXFP4`/`Q8_0` decode up to 8x across active tokens!).
 *   - Complete 19-codebook + FP32/FP16/BF16 coverage via `DecodeUniversal` / `PrefillUniversal`.
 */
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "CUDANemoChonkMegakernels.h"
#include "CUDANemoChonkCommon.cuh"
#include <stdexcept>

namespace llaminar2::cuda::nemochonk
{
    namespace
    {
        constexpr int kFFNThreads = 256;
        constexpr int kBucketRT = 16;

        /** @brief Exact sm_80+ INT8 Tensor Core MMA: 16x8x16 (`dot_lo` or `dot_hi` for dual-scale IQ2_S/IQ3_S, 0-ULP!). */
        __device__ __forceinline__ int4 mmaM16N8K16S8(uint32_t a0, uint32_t a1, uint32_t b0)
        {
            int4 d = make_int4(0, 0, 0, 0);
#if __CUDA_ARCH__ >= 800
            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                         : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                         : "r"(a0), "r"(a1), "r"(b0));
#endif
            return d;
        }

        /** @brief Exact sm_80+ INT8 Tensor Core MMA: 16x8x32 (`MXFP4`/`Q8_0` single-scale block32, 0-ULP!). */
        __device__ __forceinline__ int4 mmaM16N8K32S8(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
        {
            int4 d = make_int4(0, 0, 0, 0);
#if __CUDA_ARCH__ >= 800
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
            return d;
        }

        /**
         * @brief 256-thread parallel deterministic top-K router (`E <= 512`, 0-ULP, 0B spills at 3 CTAs/SM!).
         */
        __device__ __forceinline__ void cooperativeRouterTopK(
            const float *__restrict__ router_logits,
            const float *__restrict__ router_bias,
            int32_t *__restrict__ topk_ids,
            float *__restrict__ topk_w,
            int M,
            int E,
            int K,
            bool router_bias_on_logits,
            bool expert_norm,
            float expert_scale,
            float *s_sc,
            float *s_pr)
        {
            __shared__ float s_wval[8];
            __shared__ int s_widx[8];
            __shared__ float s_prob_best[16];
            __shared__ int s_id_best[16];

            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;

            for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x))
            {
                const float *lm = router_logits + static_cast<size_t>(m) * E;
                int32_t *ids = topk_ids + static_cast<size_t>(m) * K;
                float *ws = topk_w + static_cast<size_t>(m) * K;

                if (E <= 512)
                {
                    for (int e = tid; e < E; e += 256)
                    {
                        const float l = lm[e];
                        const float p = 1.0f / (1.0f + expf(-l));
                        const float bias = router_bias ? router_bias[e] : 0.0f;
                        s_pr[e] = p;
                        s_sc[e] = (router_bias_on_logits ? l : p) + bias;
                    }
                    __syncthreads();

                    for (int k = 0; k < K; ++k)
                    {
                        float best_v = -INFINITY;
                        int best_i = E;
                        for (int e = tid; e < E; e += 256)
                        {
                            const float v = s_sc[e];
                            if (v > best_v || (v == best_v && e < best_i))
                            {
                                best_v = v;
                                best_i = e;
                            }
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                        {
                            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                            const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                            if (ov > best_v || (ov == best_v && oi < best_i))
                            {
                                best_v = ov;
                                best_i = oi;
                            }
                        }
                        if (lane == 0)
                        {
                            s_wval[warp] = best_v;
                            s_widx[warp] = best_i;
                        }
                        __syncthreads();
                        if (tid == 0)
                        {
                            float bv = s_wval[0];
                            int bi = s_widx[0];
#pragma unroll
                            for (int w = 1; w < 8; ++w)
                            {
                                if (s_wval[w] > bv || (s_wval[w] == bv && s_widx[w] < bi))
                                {
                                    bv = s_wval[w];
                                    bi = s_widx[w];
                                }
                            }
                            s_id_best[k] = bi;
                            s_prob_best[k] = (bi < E) ? s_pr[bi] : 0.0f;
                            if (bi < E)
                                s_sc[bi] = -INFINITY;
                        }
                        __syncthreads();
                    }

                    if (tid == 0)
                    {
                        float w_sum = 0.0f;
                        for (int k = 0; k < K; ++k)
                            w_sum += s_prob_best[k];
                        const float inv_sum = expert_norm ? (1.0f / fmaxf(w_sum, 1e-20f)) : 1.0f;
                        for (int k = 0; k < K; ++k)
                        {
                            ids[k] = s_id_best[k];
                            ws[k] = s_prob_best[k] * inv_sum * expert_scale;
                        }
                    }
                    __syncthreads();
                }
                else if (tid == 0)
                {
                    for (int k = 0; k < K; ++k) { ids[k] = -1; ws[k] = -INFINITY; }
                    for (int e = 0; e < E; ++e)
                    {
                        const float l = lm[e];
                        const float p = 1.0f / (1.0f + expf(-l));
                        const float bias = router_bias ? router_bias[e] : 0.0f;
                        const float sc = (router_bias_on_logits ? l : p) + bias;
                        if (sc > ws[K - 1] || (sc == ws[K - 1] && e < ids[K - 1]))
                        {
                            int pos = K - 1;
                            while (pos > 0 && (sc > ws[pos - 1] || (sc == ws[pos - 1] && e < ids[pos - 1])))
                            {
                                ws[pos] = ws[pos - 1];
                                ids[pos] = ids[pos - 1];
                                --pos;
                            }
                            ws[pos] = sc;
                            ids[pos] = e;
                        }
                    }
                    float w_sum = 0.0f;
                    for (int k = 0; k < K; ++k)
                    {
                        const int bi = ids[k];
                        const float p = (bi >= 0 && bi < E) ? (1.0f / (1.0f + expf(-lm[bi]))) : 0.0f;
                        ws[k] = p;
                        w_sum += p;
                    }
                    const float inv_sum = (expert_norm ? (1.0f / fmaxf(w_sum, 1e-20f)) : 1.0f) * expert_scale;
                    for (int k = 0; k < K; ++k)
                        ws[k] *= inv_sum;
                }
            }
        }

        /** @brief Quantize only locally-owned routed_hidden slots [M*K, F_exp] -> Q8. */
        __device__ __forceinline__ void cooperativeQuantizeActiveRoutedQ8(
            const MatrixDesc *__restrict__ routed_up_exps,
            const int32_t *__restrict__ topk_ids,
            const float *__restrict__ x,
            int8_t *__restrict__ q8_codes,
            float *__restrict__ q8_scales,
            int32_t *__restrict__ q8_sums,
            int total_slots,
            int K_dim)
        {
            const int nb = K_dim >> 5;
            const int total_blocks = total_slots * nb;
            const int global_warp = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
            const int total_warps = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;

            for (int blk = global_warp; blk < total_blocks; blk += total_warps)
            {
                const int slot = blk / nb;
                if (routed_up_exps[topk_ids[slot]].rows <= 0)
                    continue;
                const int kb = blk - slot * nb;
                const float v = x[static_cast<size_t>(slot) * K_dim + (kb << 5) + lane];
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

        /** @brief Universal inline routed expert evaluator for 1-slot decode (all 19 codebooks via shared __noinline__ single-block decoder). */
        __device__ __forceinline__ void evalRoutedUniversalSingleRowCUDA(
            const DeviceNativeQuantisedMatrixDesc &desc,
            int col,
            int k_start,
            int k_stride,
            int nb,
            const int8_t *__restrict__ q8_codes,
            const float *__restrict__ q8_scales,
            const int32_t *__restrict__ q8_sums,
            int in_row,
            float &acc_out)
        {
            float acc = 0.0f;
            for (int kb = k_start; kb < nb; kb += k_stride)
            {
                const float contrib = evalSingleBlockUniversalCUDA(desc, col, kb, q8_codes, q8_scales, q8_sums, in_row, nb);
                acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
            }
            acc_out = acc;
        }

        /** @brief Universal inline routed expert evaluator for bucketed prefill (all 19 codebooks, 1x weight decode across all rc rows!). */
        __device__ __forceinline__ void evalRoutedUniversalBucketCUDA(
            const DeviceNativeQuantisedMatrixDesc &desc,
            int col,
            int nb,
            const int8_t *__restrict__ q8_codes,
            const float *__restrict__ q8_scales,
            const int32_t *__restrict__ q8_sums,
            const int32_t *__restrict__ bucket_in_rows,
            int beg,
            int row_count,
            float *__restrict__ s_acc_col)
        {
#pragma unroll 1
            for (int kb = 0; kb < nb; ++kb)
            {
                evalRoutedUniversalBlockCUDA(
                    desc, col, kb, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, row_count, s_acc_col);
            }
        }

        /**
         * @brief Fused 16-col x 2-K warp32-pair Routed UP -> direct Q8 quantization for CUDA DecodeFast (`M <= 16`)!
         *
         * 4x better DRAM coalescing for IQ2_S (`16 x 9B = 144B` contiguous vs `36B`), 1 shuffle instead of 3,
         * and writes quantized Q8 blocks directly into `routed_hidden` overlay (eliminates routed_hidden FP32
         * global roundtrip, `cooperativeQuantizeActiveRoutedQ8`, and 1 full `grid.sync()` across all 28 MoE layers!).
         */
        __device__ __forceinline__ void cooperativeRoutedUpFusedQ8CUDA(
            const MatrixDesc *__restrict__ exps,
            const int32_t *__restrict__ topk_ids,
            const int8_t *__restrict__ q8_in_codes,
            const float *__restrict__ q8_in_scales,
            int8_t *__restrict__ q8_out_codes,
            float *__restrict__ q8_out_scales,
            int M,
            int K_topk,
            int K_in,
            int N_out,
            float relu_clamp)
        {
            __shared__ float s_pair_amax[4][2];
            const int total_q8_blocks = M * K_topk * (N_out >> 5);
            const int total_cta_iters = (total_q8_blocks + 3) >> 2;

#pragma unroll 1
            for (int cta_tile = static_cast<int>(blockIdx.x); cta_tile < total_cta_iters; cta_tile += static_cast<int>(gridDim.x))
            {
                const int warp = static_cast<int>(threadIdx.x) >> 5;
                const int pair = warp >> 1;
                const int half = warp & 1;
                const int lane = static_cast<int>(threadIdx.x) & 31;
                const int q2 = lane >> 4;
                const int c16 = lane & 15;
                const int nb = K_in >> 5;
                const int nb_out = N_out >> 5;
                const int blk_idx = (cta_tile << 2) + pair;
                float val = 0.0f;
                bool active_blk = false;

                if (blk_idx < total_q8_blocks)
                {
                    const int slot_idx = blk_idx / nb_out;
                    const int kb_out = blk_idx - slot_idx * nb_out;
                    const int eid = topk_ids[slot_idx];
                    const MatrixDesc &mat = exps[eid];
                    if (mat.rows > 0 && mat.cols > 0)
                    {
                        active_blk = true;
                        const int in_row = slot_idx / K_topk;
                        const int col_base = (kb_out << 5) + (half << 4);
                        const uint8_t cb = mat.nq.codebook_id;

                        if (cb == 13u || cb == 11u) // IQ2_S / IQ3_S: 16-col x 2-K coalesced (144B/208B!)
                        {
                            const int col = col_base + c16;
                            float acc[1] = {0.0f};
                            if (col < mat.rows)
                            {
                                if (cb == 13u)
                                {
#pragma unroll 1
                                    for (int kb = q2; kb < nb; kb += 2)
                                        evalBlockRowsFixedCB<13u, 1>(mat.nq, col, kb, q8_in_codes, q8_in_scales, nullptr, in_row, 1, nb, acc);
                                }
                                else
                                {
#pragma unroll 1
                                    for (int kb = q2; kb < nb; kb += 2)
                                        evalBlockRowsFixedCB<11u, 1>(mat.nq, col, kb, q8_in_codes, q8_in_scales, nullptr, in_row, 1, nb, acc);
                                }
                            }
                            float s = ::llaminar2::device_fp32_contract::add(acc[0], __shfl_xor_sync(0xffffffffu, acc[0], 16));
                            val = (col < mat.rows) ? clampedReluSqr(s, relu_clamp) : 0.0f;
                        }
                        else if (cb == 25u) // MXFP4: 16-col x 2-K coalesced (256B = 2 full 128B lines!)
                        {
                            const int col = col_base + c16;
                            float acc = 0.0f;
                            if (col < mat.rows && q2 < nb)
                            {
                                const auto *sc8 = reinterpret_cast<const uint8_t *>(mat.nq.scales);
#pragma unroll 1
                                for (int kb = q2; kb < nb; kb += 2)
                                {
                                    const size_t lin = static_cast<size_t>(kb) * mat.nq.n + col;
                                    const uint4 raw_cur = __ldcs(reinterpret_cast<const uint4 *>(mat.nq.payload + lin * 16u));
                                    const uint8_t sc_cur = __ldg(sc8 + lin);
                                    int32_t w[8];
                                    nq::decode_groups_vec<25u>(reinterpret_cast<const uint8_t *>(&raw_cur), w);
                                    const float w_scale = ::llaminar2::native_quantised_scale::e8m0Scale(sc_cur);
                                    const int ablk = in_row * nb + kb;
                                    const uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(q8_in_codes + static_cast<size_t>(ablk) * 32u));
                                    const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(q8_in_codes + static_cast<size_t>(ablk) * 32u + 16u));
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
                                        ::llaminar2::device_fp32_contract::multiply(w_scale, __ldg(q8_in_scales + ablk)),
                                        static_cast<float>(dot));
                                    acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                                }
                            }
                            acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
                            val = (col < mat.rows) ? clampedReluSqr(acc, relu_clamp) : 0.0f;
                        }
                        else if (cb == 19u) // Q8_0: 16-col x 2-K coalesced
                        {
                            const int col = col_base + c16;
                            float acc = 0.0f;
                            if (col < mat.rows && q2 < nb)
                            {
                                const auto *sc16 = static_cast<const uint16_t *>(mat.nq.scales);
#pragma unroll 1
                                for (int kb = q2; kb < nb; kb += 2)
                                {
                                    const size_t lin = static_cast<size_t>(kb) * mat.nq.n + col;
                                    const uint4 w0 = __ldcs(reinterpret_cast<const uint4 *>(mat.nq.payload + lin * 32u));
                                    const uint4 w1 = __ldcs(reinterpret_cast<const uint4 *>(mat.nq.payload + lin * 32u + 16u));
                                    const float w_scale = __half2float(__ushort_as_half(__ldg(sc16 + lin)));
                                    const int ablk = in_row * nb + kb;
                                    const uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(q8_in_codes + static_cast<size_t>(ablk) * 32u));
                                    const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(q8_in_codes + static_cast<size_t>(ablk) * 32u + 16u));
                                    int32_t dot = 0;
                                    dot = __dp4a(static_cast<int32_t>(w0.x), static_cast<int32_t>(a0.x), dot);
                                    dot = __dp4a(static_cast<int32_t>(w0.y), static_cast<int32_t>(a0.y), dot);
                                    dot = __dp4a(static_cast<int32_t>(w0.z), static_cast<int32_t>(a0.z), dot);
                                    dot = __dp4a(static_cast<int32_t>(w0.w), static_cast<int32_t>(a0.w), dot);
                                    dot = __dp4a(static_cast<int32_t>(w1.x), static_cast<int32_t>(a1.x), dot);
                                    dot = __dp4a(static_cast<int32_t>(w1.y), static_cast<int32_t>(a1.y), dot);
                                    dot = __dp4a(static_cast<int32_t>(w1.z), static_cast<int32_t>(a1.z), dot);
                                    dot = __dp4a(static_cast<int32_t>(w1.w), static_cast<int32_t>(a1.w), dot);
                                    const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                        ::llaminar2::device_fp32_contract::multiply(w_scale, __ldg(q8_in_scales + ablk)),
                                        static_cast<float>(dot));
                                    acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                                }
                            }
                            acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
                            val = (col < mat.rows) ? clampedReluSqr(acc, relu_clamp) : 0.0f;
                        }
                    }
                }

                // 16-lane max within each half-warp (q2==0 holds lanes 0..15)
                float am16 = (active_blk && q2 == 0) ? fabsf(val) : 0.0f;
                am16 = fmaxf(am16, __shfl_xor_sync(0xffffffffu, am16, 8));
                am16 = fmaxf(am16, __shfl_xor_sync(0xffffffffu, am16, 4));
                am16 = fmaxf(am16, __shfl_xor_sync(0xffffffffu, am16, 2));
                am16 = fmaxf(am16, __shfl_xor_sync(0xffffffffu, am16, 1));
                if (lane == 0)
                    s_pair_amax[pair][half] = am16;
                __syncthreads();
                if (active_blk && q2 == 0)
                {
                    const float amax = fmaxf(s_pair_amax[pair][0], s_pair_amax[pair][1]);
                    const float scale = ::llaminar2::device_q8_activation_contract::scale(amax);
                    const int8_t qv = static_cast<int8_t>(::llaminar2::device_q8_activation_contract::quantize(val, scale));
                    q8_out_codes[static_cast<size_t>(blk_idx) * 32u + (half << 4) + c16] = qv;
                    if (half == 0 && c16 == 0)
                        q8_out_scales[blk_idx] = scale;
                }
                __syncthreads();
            }
        }

        /**
         * @brief Pure Warp32 zero-hole, zero-__syncthreads() routed expert decode GEMV (`M <= 16`, 0-ULP!).
         *
         * 100% warp utilization on BOTH Routed UP (`D=768, nb=24 -> F_exp=2048`) and Routed DOWN (`F_exp=2048 -> D=768`):
         *   - IQ2_S (13) / IQ3_S (11) / universal: 1 warp32 per 4 cols (4-col x 8-K-split -> 0 idle warps, 0 __syncthreads!)
         *   - MXFP4 (25): 1 warp32 per 8 cols (8-col x 4-K-split -> 0 __syncthreads!)
         *   - Q8_0 (19): 1 warp32 per 4 cols (4-col x 2-half x 4-K-split, 1-ahead __ldcs -> 0 __syncthreads!)
         */
        template <bool APPLY_RELU_SQR, bool kFastOnly>
        __device__ __forceinline__ void cooperativeRoutedDecodeCUDA(
            const MatrixDesc *__restrict__ exps,
            const int32_t *__restrict__ topk_ids,
            const float *__restrict__ x_fp32,
            const int8_t *__restrict__ q8_codes,
            const float *__restrict__ q8_scales,
            const int32_t *__restrict__ q8_sums,
            float *__restrict__ out_buf,
            int M,
            int K_topk,
            int K_in,
            int N_out,
            float relu_clamp)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
            const int warp_id = gtid >> 5;
            const int total_warps = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
            const int lane = tid & 31;
            const int q4 = lane >> 3;        // 0..3 K-split (8-col coalesced!)
            const int in_q8 = lane & 7;      // 0..7 contiguous cols
            const int c4 = lane & 3;         // 0..3 (for Q8_0 2-half & universal)
            const int kq8 = lane >> 2;       // 0..7
            const int nb = K_in >> 5;
            const int total_slots = M * K_topk;
            // Coalesced 8-col warp32 tiles: 10*768/8=960 tiles (DOWN) -> 2x better DRAM coalescing + full 82-SM saturation!
            const int col_tiles = (N_out + 7) >> 3;
            const int total_tiles = total_slots * col_tiles;

            for (int tile = warp_id; tile < total_tiles; tile += total_warps)
            {
                const int slot_idx = tile / col_tiles;
                const int ct = tile - slot_idx * col_tiles;
                const int eid = topk_ids[slot_idx];
                const MatrixDesc &mat = exps[eid];
                if (mat.rows <= 0 || mat.cols <= 0)
                    continue;
                const int col_base = ct << 3;
                const int in_row = APPLY_RELU_SQR ? (slot_idx / K_topk) : slot_idx;

                if (mat.encoding == MatrixEncoding::NativeQuantised)
                {
                    const uint8_t cb = mat.nq.codebook_id;
                    if (cb == 13u || cb == 11u) // IQ2_S / IQ3_S: 8-col x 4-K-split warp32 (2x coalesced, 2 shuffles!)
                    {
                        const int col = col_base + in_q8;
                        float acc[1] = {0.0f};
                        if (col < mat.rows)
                        {
                            if (cb == 13u)
                            {
#pragma unroll 1
                                for (int kb = q4; kb < nb; kb += 4)
                                    evalBlockRowsFixedCB<13u, 1>(mat.nq, col, kb, q8_codes, q8_scales, nullptr, in_row, 1, nb, acc);
                            }
                            else
                            {
#pragma unroll 1
                                for (int kb = q4; kb < nb; kb += 4)
                                    evalBlockRowsFixedCB<11u, 1>(mat.nq, col, kb, q8_codes, q8_scales, nullptr, in_row, 1, nb, acc);
                            }
                        }
                        float s = acc[0];
                        s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor_sync(0xffffffffu, s, 16));
                        s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor_sync(0xffffffffu, s, 8));
                        if (q4 == 0 && col < N_out)
                            out_buf[static_cast<size_t>(slot_idx) * N_out + col] =
                                (col < mat.rows) ? (APPLY_RELU_SQR ? clampedReluSqr(s, relu_clamp) : s) : 0.0f;
                    }
                    else if (cb == 25u) // MXFP4: 8-col x 4-K-split warp32 (full 128B line, __ldcs + native 1B E8M0 scale!)
                    {
                        const int col = col_base + in_q8;
                        float acc = 0.0f;
                        if (col < mat.rows && q4 < nb)
                        {
                            const auto *sc8 = reinterpret_cast<const uint8_t *>(mat.nq.scales);
#pragma unroll 1
                            for (int kb = q4; kb < nb; kb += 4)
                            {
                                const size_t lin = static_cast<size_t>(kb) * mat.nq.n + col;
                                const uint4 raw_cur = __ldcs(reinterpret_cast<const uint4 *>(mat.nq.payload + lin * 16u));
                                const uint8_t sc_cur = __ldg(sc8 + lin);
                                int32_t w[8];
                                nq::decode_groups_vec<25u>(reinterpret_cast<const uint8_t *>(&raw_cur), w);
                                const float w_scale = ::llaminar2::native_quantised_scale::e8m0Scale(sc_cur);
                                const int ablk = in_row * nb + kb;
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
                                acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                            }
                        }
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
                        if (q4 == 0 && col < N_out)
                            out_buf[static_cast<size_t>(slot_idx) * N_out + col] =
                                (col < mat.rows) ? (APPLY_RELU_SQR ? clampedReluSqr(acc, relu_clamp) : acc) : 0.0f;
                    }
                    else if (cb == 19u) // Q8_0: 2 x (4-col x 2-half x 4-K-split) warp32
                    {
                        const int c = in_q8 >> 1;
                        const int h = in_q8 & 1;
                        const auto *sc16 = static_cast<const uint16_t *>(mat.nq.scales);
#pragma unroll 1
                        for (int sub = 0; sub < 2; ++sub)
                        {
                            const int col = col_base + sub * 4 + c;
                            float acc = 0.0f;
                            if (col < mat.rows && q4 < nb)
                            {
#pragma unroll 1
                                for (int kb = q4; kb < nb; kb += 4)
                                {
                                    const size_t lin = static_cast<size_t>(kb) * mat.nq.n + col;
                                    const uint4 w4_cur = __ldcs(reinterpret_cast<const uint4 *>(mat.nq.payload + lin * 32u + static_cast<size_t>(h) * 16u));
                                    const uint16_t sc_cur = (h == 0) ? __ldcs(sc16 + lin) : uint16_t{0};
                                    const int ablk = in_row * nb + kb;
                                    const uint4 a4 = __ldg(reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u + static_cast<size_t>(h) * 16u));
                                    int32_t dot = 0;
                                    dot = __dp4a(static_cast<int32_t>(w4_cur.x), static_cast<int32_t>(a4.x), dot);
                                    dot = __dp4a(static_cast<int32_t>(w4_cur.y), static_cast<int32_t>(a4.y), dot);
                                    dot = __dp4a(static_cast<int32_t>(w4_cur.z), static_cast<int32_t>(a4.z), dot);
                                    dot = __dp4a(static_cast<int32_t>(w4_cur.w), static_cast<int32_t>(a4.w), dot);
                                    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                                    if (h == 0)
                                    {
                                        const float w_scale = __half2float(__ushort_as_half(sc_cur));
                                        const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                            ::llaminar2::device_fp32_contract::multiply(w_scale, __ldg(q8_scales + ablk)),
                                            static_cast<float>(dot));
                                        acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                                    }
                                }
                            }
                            acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
                            acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
                            if (q4 == 0 && h == 0 && col < N_out)
                                out_buf[static_cast<size_t>(slot_idx) * N_out + col] =
                                    (col < mat.rows) ? (APPLY_RELU_SQR ? clampedReluSqr(acc, relu_clamp) : acc) : 0.0f;
                        }
                    }
                    else if constexpr (!kFastOnly)
                    {
                        for (int sub = 0; sub < 2; ++sub)
                        {
                            const int col = col_base + sub * 4 + c4;
                            float acc_s = 0.0f;
                            if (col < mat.rows)
                                evalRoutedUniversalSingleRowCUDA(mat.nq, col, kq8, 8, nb, q8_codes, q8_scales, q8_sums, in_row, acc_s);
                            acc_s = ::llaminar2::device_fp32_contract::add(acc_s, __shfl_xor_sync(0xffffffffu, acc_s, 16));
                            acc_s = ::llaminar2::device_fp32_contract::add(acc_s, __shfl_xor_sync(0xffffffffu, acc_s, 8));
                            acc_s = ::llaminar2::device_fp32_contract::add(acc_s, __shfl_xor_sync(0xffffffffu, acc_s, 4));
                            if (kq8 == 0 && col < N_out)
                                out_buf[static_cast<size_t>(slot_idx) * N_out + col] =
                                    (col < mat.rows) ? (APPLY_RELU_SQR ? clampedReluSqr(acc_s, relu_clamp) : acc_s) : 0.0f;
                        }
                    }
                }
                else
                {
                    const float *xm = x_fp32 + static_cast<size_t>(in_row) * K_in;
                    for (int sub = 0; sub < 8; ++sub)
                    {
                        const int col = col_base + sub;
                        if (col >= N_out)
                            break;
                        float sum = 0.0f;
                        if (col < mat.rows)
                        {
                            if (mat.encoding == MatrixEncoding::FP32)
                            {
                                const float *wc = static_cast<const float *>(mat.floating_data) + static_cast<size_t>(col) * K_in;
                                for (int d = lane; d < K_in; d += 32)
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(xm[d], wc[d]));
                            }
                            else if constexpr (!kFastOnly)
                            {
                                if (mat.encoding == MatrixEncoding::FP16)
                                {
                                    const __half *wc = static_cast<const __half *>(mat.floating_data) + static_cast<size_t>(col) * K_in;
                                    for (int d = lane; d < K_in; d += 32)
                                        sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(xm[d], __half2float(wc[d])));
                                }
                                else
                                {
                                    const __nv_bfloat16 *wc = static_cast<const __nv_bfloat16 *>(mat.floating_data) + static_cast<size_t>(col) * K_in;
                                    for (int d = lane; d < K_in; d += 32)
                                        sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(xm[d], __bfloat162float(wc[d])));
                                }
                            }
                        }
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 16));
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 8));
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 4));
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
                        if (lane == 0)
                            out_buf[static_cast<size_t>(slot_idx) * N_out + col] =
                                (col < mat.rows) ? (APPLY_RELU_SQR ? clampedReluSqr(sum, relu_clamp) : sum) : 0.0f;
                    }
                }
            }
        }

        /**
         * @brief Warp-local INT8 Tensor Core (`mma.sync.m16n8k16`/`m16n8k32`) expert-bucketed (`kBucketRT=16`) routed GEMM for prefill (`M > 16`).
         *
         * - Fast path (`IQ2_S`, `IQ3_S`, `MXFP4`, `Q8_0`): 1 warp owns `16 rows x 32 cols` (`4` `n=8` Tensor Core tiles),
         *   zero-bank-conflict XOR-swizzled `8 KB` weight staging + `2 KB` scales inside dead `s_gemm`, `16` FP32 acc regs,
         *   exact `0-ULP` dual-scale (`m16n8k16`) & single-scale (`m16n8k32`) block32 arithmetic!
         * - When `APPLY_RELU_SQR && q8_out_codes != nullptr` (Routed UP): fuses `clampedReluSqr` + Q8 quantization directly
         *   into `q8_out_codes`/`q8_out_scales`(+`q8_out_sums` for Universal), eliminating the `84 MiB` `routed_hidden` roundtrip!
         */
        template <bool APPLY_RELU_SQR, bool kFastOnly>
        __device__ __forceinline__ void cooperativeRoutedBucketedPrefillCUDA(
            NemoChonkCUDAPrefillShared *s_gemm,
            const MatrixDesc *__restrict__ exps,
            const int32_t *__restrict__ active_exps,
            const int32_t *__restrict__ exp_offsets,
            const int32_t *__restrict__ exp_chunk_prefix,
            const int32_t *__restrict__ bucket_slots,
            const int32_t *__restrict__ bucket_in_rows,
            int n_active,
            int total_chunks,
            const float *__restrict__ x_fp32,
            const int8_t *__restrict__ q8_codes,
            const float *__restrict__ q8_scales,
            const int32_t *__restrict__ q8_sums,
            float *__restrict__ out_buf,
            int K_in,
            int N_out,
            float relu_clamp,
            int8_t *__restrict__ q8_out_codes = nullptr,
            float *__restrict__ q8_out_scales = nullptr,
            int32_t *__restrict__ q8_out_sums = nullptr)
        {
            if (n_active <= 0 || total_chunks <= 0)
                return;
            constexpr int TILE_COLS = 32;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp_in_cta = tid >> 5;
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
            const int warp_id = gtid >> 5;
            const int total_warps = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
            const int lane = tid & 31;
            const int group = lane >> 2; // 0..7
            const int t4 = lane & 3;     // 0..3
            const int nb = K_in >> 5;
            const int nb_out = N_out >> 5;
            const int col_tiles = (N_out + TILE_COLS - 1) >> 5;
            const int total_tiles = total_chunks * col_tiles;

            // Overlaid inside dead s_gemm (<= 21.2 KB): each of the 8 warps owns a 100% DISJOINT 2 KB slice!
            // Zero cross-warp SMEM overlap and zero __syncthreads() needed between K-loop and epilogue!
            union WarpRoutedSmem
            {
                struct
                {
                    int32_t w[8][32];  // 1024 B
                    float sc_lo[32];   //  128 B
                    float sc_hi[32];   //  128 B
                } k;
                float out[kBucketRT][32]; // 2048 B
            };
            static_assert(sizeof(WarpRoutedSmem) == 2048u);
            static_assert(8u * sizeof(WarpRoutedSmem) + 5120u <= sizeof(NemoChonkCUDAPrefillShared));
            WarpRoutedSmem *w_smem = reinterpret_cast<WarpRoutedSmem *>(s_gemm) + warp_in_cta;
            float *s_acc_col = &w_smem->out[0][lane];

            // Preload compact 4 KB IQ2_S perm LUT + 1 KB sign LUT into SMEM tail (eliminates 241M random L1/TEX misses!)
            uint32_t *s_iq2s_perm = reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(s_gemm) + 16384u);
            uint32_t *s_iq2s_sign = s_iq2s_perm + 1024u;
            if constexpr (kFastOnly)
            {
                for (int i = tid; i < 1024; i += 256)
                {
                    const uint64_t g = __ldg(&nq::d_iq2s_grid[i]);
                    const uint32_t lo = static_cast<uint32_t>(g);
                    const uint32_t hi = static_cast<uint32_t>(g >> 32u);
                    s_iq2s_perm[i] =
                        (((lo >> 4u) & 3u) << 0u)  | (((lo >> 12u) & 3u) << 4u)  |
                        (((lo >> 20u) & 3u) << 8u) | (((lo >> 28u) & 3u) << 12u) |
                        (((hi >> 4u) & 3u) << 16u) | (((hi >> 12u) & 3u) << 20u) |
                        (((hi >> 20u) & 3u) << 24u)| (((hi >> 28u) & 3u) << 28u);
                }
                s_iq2s_sign[tid] =
                    (((tid >> 0u) & 1u) << 2u)  | (((tid >> 1u) & 1u) << 6u)  |
                    (((tid >> 2u) & 1u) << 10u) | (((tid >> 3u) & 1u) << 14u) |
                    (((tid >> 4u) & 1u) << 18u) | (((tid >> 5u) & 1u) << 22u) |
                    (((tid >> 6u) & 1u) << 26u) | (((tid >> 7u) & 1u) << 30u);
                __syncthreads();
            }

            for (int tile = warp_id; tile < total_tiles; tile += total_warps)
            {
                const int chunk_id = tile / col_tiles;
                const int ct = tile - chunk_id * col_tiles;

                // Binary search active expert owning `chunk_id` (<= 9 steps for E=512)
                int lo = 0, hi = n_active - 1;
                while (lo < hi)
                {
                    const int mid = (lo + hi) >> 1;
                    if (exp_chunk_prefix[mid + 1] <= chunk_id)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                const int ae = lo;
                const int eid = active_exps[ae];
                const MatrixDesc &mat = exps[eid];
                if (mat.rows <= 0 || mat.cols <= 0)
                    continue;

                const int local_chunk = chunk_id - exp_chunk_prefix[ae];
                const int beg = exp_offsets[ae] + local_chunk * kBucketRT;
                const int end = min(exp_offsets[ae + 1], beg + kBucketRT);
                const int rc = end - beg;
                const int col_base = ct << 5;
                const int col = col_base + lane;

                if (mat.encoding == MatrixEncoding::NativeQuantised)
                {
                    if constexpr (kFastOnly)
                    {
                        const uint8_t cb = mat.nq.codebook_id;
                        const bool is_dual = (cb == 13u);
                        const int in_row_0 = (group < rc) ? __ldg(bucket_in_rows + beg + group) : __ldg(bucket_in_rows + beg);
                        const int in_row_8 = (group + 8 < rc) ? __ldg(bucket_in_rows + beg + group + 8) : __ldg(bucket_in_rows + beg);
                        float acc[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                                           {0.0f, 0.0f, 0.0f, 0.0f},
                                           {0.0f, 0.0f, 0.0f, 0.0f},
                                           {0.0f, 0.0f, 0.0f, 0.0f}};
                        const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(mat.nq);
                        const bool valid_col = (col < mat.rows);

#pragma unroll 1
                        for (int kb = 0; kb < nb; ++kb)
                        {
                            // 1. Decode 32 weight columns once (1 col/lane -> 100% coalesced) into 0-bank-conflict SMEM
                            int32_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                            float sc_lo = 0.0f, sc_hi = 0.0f;
                            if (cb == 13u)
                            {
                                // Coalesced 288B uint32_t staging (3 coalesced LDG.E.32 vs 9 uncoalesced byte loads!)
                                // + SMEM s_iq2s_perm[1024] & s_iq2s_sign[256] + 2x __byte_perm PRMT decode!
                                const uint8_t *tile_pay = mat.nq.payload + (static_cast<size_t>(kb) * mat.nq.n + col_base) * 9u;
                                const bool fast_pay = ((col_base + 32 <= mat.rows) && ((reinterpret_cast<uintptr_t>(tile_pay) & 3u) == 0u));
                                uint32_t *s_pay32 = reinterpret_cast<uint32_t *>(w_smem->k.w);
                                if (fast_pay)
                                {
                                    const uint32_t *p32 = reinterpret_cast<const uint32_t *>(tile_pay);
                                    s_pay32[lane] = __ldcs(p32 + lane);
                                    s_pay32[lane + 32] = __ldcs(p32 + lane + 32);
                                    if (lane < 8)
                                        s_pay32[lane + 64] = __ldcs(p32 + lane + 64);
                                }
                                __syncwarp();
                                if (valid_col)
                                {
                                    const uint8_t *lp = fast_pay
                                                            ? (reinterpret_cast<const uint8_t *>(s_pay32) + lane * 9)
                                                            : (mat.nq.payload + (static_cast<size_t>(kb) * mat.nq.n + col) * 9u);
                                    const uint8_t qh = lp[4];
#pragma unroll
                                    for (int l = 0; l < 4; ++l)
                                    {
                                        const int idx = static_cast<int>(lp[l]) | (static_cast<int>((qh >> (2 * l)) & 3u) << 8);
                                        const uint32_t c = s_iq2s_perm[idx] | s_iq2s_sign[lp[5 + l]];
                                        w[l * 2]     = static_cast<int32_t>(__byte_perm(0x002B1908u, 0x00D5E7F8u, c));
                                        w[l * 2 + 1] = static_cast<int32_t>(__byte_perm(0x002B1908u, 0x00D5E7F8u, c >> 16u));
                                    }
                                    const auto addr = ::llaminar2::native_quantised_scale::blockMajorAddress(
                                        mp, static_cast<std::uint32_t>(kb), static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(mat.nq.n));
                                    const auto meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<13u>(mp, addr);
                                    const auto sc = nq::native_quantised_dual_scales_rn<13u>(meta.primary, meta.secondary);
                                    sc_lo = sc.low;
                                    sc_hi = sc.high;
                                }
                                __syncwarp();
                            }
                            else if (valid_col)
                            {
                                const size_t linear = static_cast<size_t>(kb) * mat.nq.n + col;
                                if (cb == 11u)
                                {
                                    nq::decode_groups_vec<11u>(mat.nq.payload + linear * nq::CodebookTraits<11u>::payload_bytes, w);
                                    const auto addr = ::llaminar2::native_quantised_scale::blockMajorAddress(
                                        mp, static_cast<std::uint32_t>(kb), static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(mat.nq.n));
                                    const auto meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<11u>(mp, addr);
                                    sc_lo = nq::native_quantised_single_scale_rn<11u>(meta.primary, meta.secondary);
                                }
                                else if (cb == 25u)
                                {
                                    nq::decode_groups_vec<25u>(mat.nq.payload + linear * 16u, w);
                                    const auto *sc8 = reinterpret_cast<const uint8_t *>(mat.nq.scales);
                                    sc_lo = ::llaminar2::native_quantised_scale::e8m0Scale(__ldg(sc8 + linear));
                                }
                                else // cb == 19u (Q8_0)
                                {
                                    const uint4 w0 = __ldcs(reinterpret_cast<const uint4 *>(mat.nq.payload + linear * 32u));
                                    const uint4 w1 = __ldcs(reinterpret_cast<const uint4 *>(mat.nq.payload + linear * 32u + 16u));
                                    w[0] = static_cast<int32_t>(w0.x); w[1] = static_cast<int32_t>(w0.y);
                                    w[2] = static_cast<int32_t>(w0.z); w[3] = static_cast<int32_t>(w0.w);
                                    w[4] = static_cast<int32_t>(w1.x); w[5] = static_cast<int32_t>(w1.y);
                                    w[6] = static_cast<int32_t>(w1.z); w[7] = static_cast<int32_t>(w1.w);
                                    const auto *sc16 = static_cast<const uint16_t *>(mat.nq.scales);
                                    sc_lo = __half2float(__ushort_as_half(__ldg(sc16 + linear)));
                                }
                            }
#pragma unroll
                            for (int kw = 0; kw < 8; ++kw)
                                w_smem->k.w[kw][lane ^ ((kw & 3) << 3)] = w[kw];
                            w_smem->k.sc_lo[lane] = sc_lo;
                            if (is_dual)
                                w_smem->k.sc_hi[lane] = sc_hi;
                            __syncwarp();

                            // 2. Load 16x32 INT8 activation fragment A once across the warp (4 uint32/thread!)
                            const int blk0 = in_row_0 * nb + kb;
                            const int blk8 = in_row_8 * nb + kb;
                            const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t *>(q8_codes + static_cast<size_t>(blk0) * 32u + t4 * 4u));
                            const uint32_t a1 = __ldg(reinterpret_cast<const uint32_t *>(q8_codes + static_cast<size_t>(blk8) * 32u + t4 * 4u));
                            const uint32_t a2 = __ldg(reinterpret_cast<const uint32_t *>(q8_codes + static_cast<size_t>(blk0) * 32u + 16u + t4 * 4u));
                            const uint32_t a3 = __ldg(reinterpret_cast<const uint32_t *>(q8_codes + static_cast<size_t>(blk8) * 32u + 16u + t4 * 4u));
                            const float as0 = __ldg(q8_scales + blk0);
                            const float as8 = __ldg(q8_scales + blk8);

                            // 3. 4 n=8 Tensor Core tiles (284 TOPS INT8 IMMA, 0-ULP exact!)
#pragma unroll
                            for (int nt = 0; nt < 4; ++nt)
                            {
                                const int sw_col = ((nt ^ t4) << 3) + group;
                                const uint32_t b0 = static_cast<uint32_t>(w_smem->k.w[t4][sw_col]);
                                const uint32_t b1 = static_cast<uint32_t>(w_smem->k.w[t4 + 4][sw_col]);
                                const int c0 = (nt << 3) + (t4 << 1);
                                const float slo0 = w_smem->k.sc_lo[c0];
                                const float slo1 = w_smem->k.sc_lo[c0 + 1];
                                if (is_dual)
                                {
                                    const float shi0 = w_smem->k.sc_hi[c0];
                                    const float shi1 = w_smem->k.sc_hi[c0 + 1];
                                    const int4 d_lo = mmaM16N8K16S8(a0, a1, b0);
                                    const int4 d_hi = mmaM16N8K16S8(a2, a3, b1);
                                    acc[nt][0] = ::llaminar2::device_fp32_contract::add(
                                        acc[nt][0], ::llaminar2::device_native_quantised_contract::dualScaleBlock(d_lo.x, d_hi.x, slo0, shi0, as0));
                                    acc[nt][1] = ::llaminar2::device_fp32_contract::add(
                                        acc[nt][1], ::llaminar2::device_native_quantised_contract::dualScaleBlock(d_lo.y, d_hi.y, slo1, shi1, as0));
                                    acc[nt][2] = ::llaminar2::device_fp32_contract::add(
                                        acc[nt][2], ::llaminar2::device_native_quantised_contract::dualScaleBlock(d_lo.z, d_hi.z, slo0, shi0, as8));
                                    acc[nt][3] = ::llaminar2::device_fp32_contract::add(
                                        acc[nt][3], ::llaminar2::device_native_quantised_contract::dualScaleBlock(d_lo.w, d_hi.w, slo1, shi1, as8));
                                }
                                else
                                {
                                    const int4 d = mmaM16N8K32S8(a0, a1, a2, a3, b0, b1);
                                    acc[nt][0] = ::llaminar2::device_fp32_contract::add(
                                        acc[nt][0], ::llaminar2::device_native_quantised_contract::singleScaleBlock(d.x, slo0, as0));
                                    acc[nt][1] = ::llaminar2::device_fp32_contract::add(
                                        acc[nt][1], ::llaminar2::device_native_quantised_contract::singleScaleBlock(d.y, slo1, as0));
                                    acc[nt][2] = ::llaminar2::device_fp32_contract::add(
                                        acc[nt][2], ::llaminar2::device_native_quantised_contract::singleScaleBlock(d.z, slo0, as8));
                                    acc[nt][3] = ::llaminar2::device_fp32_contract::add(
                                        acc[nt][3], ::llaminar2::device_native_quantised_contract::singleScaleBlock(d.w, slo1, as8));
                                }
                            }
                            __syncwarp();
                        }

                        // 4. Scatter acc[4][4] into warp-local w_smem->out[16][32] for 100% coalesced store or direct Q8 quantization!
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt)
                        {
                            const int c0 = (nt << 3) + (t4 << 1);
                            w_smem->out[group][c0] = acc[nt][0];
                            w_smem->out[group][c0 + 1] = acc[nt][1];
                            w_smem->out[group + 8][c0] = acc[nt][2];
                            w_smem->out[group + 8][c0 + 1] = acc[nt][3];
                        }
                        __syncwarp();

                        if constexpr (APPLY_RELU_SQR)
                        {
                            if (q8_out_codes != nullptr)
                            {
                                const int kb_out = col_base >> 5;
#pragma unroll 1
                                for (int r = 0; r < rc; ++r)
                                {
                                    const int s_id = __ldg(bucket_slots + beg + r);
                                    const float v = valid_col ? clampedReluSqr(w_smem->out[r][lane], relu_clamp) : 0.0f;
                                    const float amax = warpReduceMax(fabsf(v));
                                    const float sc_q = ::llaminar2::device_q8_activation_contract::scale(amax);
                                    const int8_t qv = static_cast<int8_t>(::llaminar2::device_q8_activation_contract::quantize(v, sc_q));
                                    const size_t out_blk = static_cast<size_t>(s_id) * nb_out + kb_out;
                                    q8_out_codes[out_blk * 32u + lane] = qv;
                                    if (lane == 0)
                                        q8_out_scales[out_blk] = sc_q;
                                }
                                __syncwarp();
                                continue;
                            }
                        }
                        if (col < N_out)
                        {
#pragma unroll 1
                            for (int r = 0; r < rc; ++r)
                            {
                                const int s_id = __ldg(bucket_slots + beg + r);
                                const float v = w_smem->out[r][lane];
                                out_buf[static_cast<size_t>(s_id) * N_out + col] =
                                    valid_col ? (APPLY_RELU_SQR ? clampedReluSqr(v, relu_clamp) : v) : 0.0f;
                            }
                        }
                        __syncwarp();
                        continue;
                    }
                    else
                    {
                        for (int r = 0; r < rc; ++r)
                            s_acc_col[r * 32] = 0.0f;
                        if (col < mat.rows)
                            evalRoutedUniversalBucketCUDA(mat.nq, col, nb, q8_codes, q8_scales, q8_sums, bucket_in_rows, beg, rc, s_acc_col);
                        if constexpr (APPLY_RELU_SQR)
                        {
                            if (q8_out_codes != nullptr)
                            {
                                const int kb_out = col_base >> 5;
                                for (int r = 0; r < rc; ++r)
                                {
                                    const int s_id = __ldg(bucket_slots + beg + r);
                                    const float v = (col < mat.rows) ? clampedReluSqr(s_acc_col[r * 32], relu_clamp) : 0.0f;
                                    const float amax = warpReduceMax(fabsf(v));
                                    const float sc_q = ::llaminar2::device_q8_activation_contract::scale(amax);
                                    const int8_t qv = static_cast<int8_t>(::llaminar2::device_q8_activation_contract::quantize(v, sc_q));
                                    const size_t out_blk = static_cast<size_t>(s_id) * nb_out + kb_out;
                                    q8_out_codes[out_blk * 32u + lane] = qv;
                                    if (q8_out_sums != nullptr)
                                    {
                                        int s8 = static_cast<int>(qv);
                                        s8 += __shfl_xor_sync(0xffffffffu, s8, 1);
                                        s8 += __shfl_xor_sync(0xffffffffu, s8, 2);
                                        s8 += __shfl_xor_sync(0xffffffffu, s8, 4);
                                        if ((lane & 7) == 0)
                                            q8_out_sums[out_blk * 4u + (lane >> 3)] = s8;
                                    }
                                    if (lane == 0)
                                        q8_out_scales[out_blk] = sc_q;
                                }
                                continue;
                            }
                        }
                        if (col < N_out)
                        {
                            for (int r = 0; r < rc; ++r)
                            {
                                const int s_id = __ldg(bucket_slots + beg + r);
                                const float v = s_acc_col[r * 32];
                                out_buf[static_cast<size_t>(s_id) * N_out + col] =
                                    (col < mat.rows) ? (APPLY_RELU_SQR ? clampedReluSqr(v, relu_clamp) : v) : 0.0f;
                            }
                        }
                        continue;
                    }
                }

                // FP32 / FP16 / BF16 fallback
                for (int r = 0; r < rc; ++r)
                {
                    const int s_id = __ldg(bucket_slots + beg + r);
                    const int in_row = __ldg(bucket_in_rows + beg + r);
                    const float *xm = x_fp32 + static_cast<size_t>(in_row) * K_in;
                    for (int sub = 0; sub < TILE_COLS; ++sub)
                    {
                        const int c_fp = col_base + sub;
                        if (c_fp >= N_out)
                            break;
                        float sum = 0.0f;
                        if (c_fp < mat.rows)
                        {
                            if (mat.encoding == MatrixEncoding::FP32)
                            {
                                const float *wc = static_cast<const float *>(mat.floating_data) + static_cast<size_t>(c_fp) * K_in;
                                for (int d = lane; d < K_in; d += 32)
                                    sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(xm[d], wc[d]));
                            }
                            else if constexpr (!kFastOnly)
                            {
                                if (mat.encoding == MatrixEncoding::FP16)
                                {
                                    const __half *wc = static_cast<const __half *>(mat.floating_data) + static_cast<size_t>(c_fp) * K_in;
                                    for (int d = lane; d < K_in; d += 32)
                                        sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(xm[d], __half2float(wc[d])));
                                }
                                else
                                {
                                    const __nv_bfloat16 *wc = static_cast<const __nv_bfloat16 *>(mat.floating_data) + static_cast<size_t>(c_fp) * K_in;
                                    for (int d = lane; d < K_in; d += 32)
                                        sum = ::llaminar2::device_fp32_contract::add(sum, ::llaminar2::device_fp32_contract::multiply(xm[d], __bfloat162float(wc[d])));
                                }
                            }
                        }
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 16));
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 8));
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 4));
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
                        sum = ::llaminar2::device_fp32_contract::add(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
                        if (lane == 0)
                            out_buf[static_cast<size_t>(s_id) * N_out + c_fp] =
                                (c_fp < mat.rows) ? (APPLY_RELU_SQR ? clampedReluSqr(sum, relu_clamp) : sum) : 0.0f;
                    }
                }
            }
        }

        template <bool kPrefill, bool kFastOnly, int kMode = 0>
        __device__ __forceinline__ void runNemoChonkFFNMoEBody(
            const FFNMoEMegakernelInvocation &inv,
            float *s_reduce,
            NemoChonkCUDAPrefillShared *s_gemm,
            float *s_router_sc,
            float *s_router_pr)
        {
            // kMode: 0 = runtime is_moe (Universal), 1 = Dense-only, 2 = MoE-only
            cg::grid_group grid = cg::this_grid();

            const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
            if (M <= 0)
                return;

            const int H = inv.d_model;
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int gstride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);

            float *scratch = static_cast<float *>(inv.scratch);
            float *cur = scratch;

            // 1. Fold mixer output into streams + FFN RMSNorm (+ fused Q8 quant in decode -> cuts 2 grid.sync!)
            if constexpr (kMode != 2)
            {
                if (kMode == 1 || !inv.is_moe)
                {
                    const int F = inv.dense_up.rows;
                    float *hidden = cur + static_cast<size_t>(M) * H;
                    const int max_k = max(H, F);
                    const int max_nb = max_k >> 5;
                    int8_t *q8_codes = alignUp16Ptr<int8_t>(hidden + static_cast<size_t>(M) * F);
                    float *q8_scales = alignUp16Ptr<float>(q8_codes + static_cast<size_t>(M) * max_k);
                    int32_t *q8_sums = alignUp16Ptr<int32_t>(q8_scales + static_cast<size_t>(M) * max_nb);

                    if constexpr (!kPrefill)
                    {
                        float *norm_ss = (inv.scratch_bytes >= 2048u)
                                             ? reinterpret_cast<float *>(static_cast<uint8_t *>(inv.scratch) + (inv.scratch_bytes - 2048u))
                                             : nullptr;
                        if (!inv.is_mtp_plain_residual)
                        {
                            cooperativeFusedWideResWriteReadNormQuantQ8CUDA(
                                inv.streams, inv.hc_attn_mix, inv.hc_attn_write, inv.attn_out,
                                inv.hc_ffn_read, inv.ffn_norm_w,
                                cur, q8_codes, q8_scales, kFastOnly ? nullptr : q8_sums,
                                M, H, inv.rms_eps, s_reduce, &grid, norm_ss);
                            grid.sync();
                        }
                        else
                        {
                            const int total = M * H;
                            for (int idx = gtid; idx < total; idx += gstride)
                                inv.streams[idx] += inv.attn_out[idx];
                            grid.sync();
                            cooperativeRMSNorm(inv.streams, inv.ffn_norm_w, cur, M, H, inv.rms_eps, s_reduce);
                            grid.sync();
                            cooperativeQuantizeRowsQ8(cur, q8_codes, q8_scales, q8_sums, M, H);
                            grid.sync();
                        }
                    }
                    else
                    {
                        if (inv.is_mtp_plain_residual)
                        {
                            const int total = M * H;
                            for (int idx = gtid; idx < total; idx += gstride)
                                inv.streams[idx] += inv.attn_out[idx];
                            grid.sync();
                            cooperativeRMSNorm(inv.streams, inv.ffn_norm_w, cur, M, H, inv.rms_eps, s_reduce);
                        }
                        else
                        {
                            cooperativeWideResWrite(inv.streams, inv.hc_attn_mix, inv.hc_attn_write, inv.attn_out, M, H);
                            grid.sync();
                            cooperativeWideResReadNorm(inv.streams, inv.hc_ffn_read, inv.ffn_norm_w, cur, M, H, inv.rms_eps, s_reduce);
                        }
                        grid.sync();
                        cooperativeQuantizeRowsQ8(cur, q8_codes, q8_scales, q8_sums, M, H);
                        grid.sync();
                    }
                    cooperativeMatmul<false, kPrefill, kFastOnly, false, false, kFastOnly>(
                        cur, q8_codes, q8_scales, q8_sums, inv.dense_up, hidden, M, F, 1.0f, s_gemm);
                    grid.sync();

                    if constexpr (kFastOnly)
                    {
                        cooperativeQuantizeRowsQ8<true>(hidden, q8_codes, q8_scales, q8_sums, M, F, inv.relu_clamp);
                        grid.sync();
                    }
                    else
                    {
                        const int total_h = M * F;
                        for (int i = gtid; i < total_h; i += gstride)
                            hidden[i] = clampedReluSqr(hidden[i], inv.relu_clamp);
                        grid.sync();
                        cooperativeQuantizeRowsQ8(hidden, q8_codes, q8_scales, q8_sums, M, F);
                        grid.sync();
                    }
                    cooperativeMatmul<false, kPrefill, kFastOnly, false, false, kFastOnly>(
                        hidden, q8_codes, q8_scales, q8_sums, inv.dense_down, inv.output_buf, M, H, 1.0f, s_gemm);
                    return;
                }
            }

            if constexpr (kMode == 1)
                return;

            // Latent Shortcut MoE path
            const int D = inv.d_latent;      // 768
            const int E = inv.num_experts;   // 512
            const int K = inv.top_k;         // 10
            const int F_sh = inv.shared_up.rows;
            const int F_exp = inv.expert_intermediate > 0
                                  ? inv.expert_intermediate
                                  : (inv.routed_up_exps[0].rows > 0 ? inv.routed_up_exps[0].rows : F_sh);
            const int out_stride = H + D;
            const int max_q_rows = max(M, M * K);
            const int max_q_k = max(max(H, F_sh), max(D, F_exp));
            const int max_q_nb = max_q_k >> 5;

            auto sh_hidden_ptr       = [&]() -> float * { return cur + static_cast<size_t>(M) * H; };
            auto latent_ptr          = [&]() -> float * { return sh_hidden_ptr() + static_cast<size_t>(M) * F_sh; };
            auto router_logits_ptr   = [&]() -> float * { return latent_ptr() + static_cast<size_t>(M) * D; };
            auto topk_ids_ptr        = [&]() -> int32_t * { return reinterpret_cast<int32_t *>(router_logits_ptr() + static_cast<size_t>(M) * E); };
            auto topk_w_ptr          = [&]() -> float * { return reinterpret_cast<float *>(topk_ids_ptr() + static_cast<size_t>(M) * K); };
            auto routed_slot_out_ptr = [&]() -> float * { return topk_w_ptr() + static_cast<size_t>(M) * K; };
            const int rh_rows = min(M, 16);
            auto routed_hidden_ptr   = [&]() -> float * { return routed_slot_out_ptr() + static_cast<size_t>(M) * K * D; };
            auto q8_codes_ptr        = [&]() -> int8_t * { return alignUp16Ptr<int8_t>(routed_hidden_ptr() + static_cast<size_t>(rh_rows) * K * F_exp); };
            auto q8_scales_ptr       = [&]() -> float * { return alignUp16Ptr<float>(q8_codes_ptr() + static_cast<size_t>(max_q_rows) * max_q_k); };
            auto q8_sums_ptr         = [&]() -> int32_t * { return alignUp16Ptr<int32_t>(q8_scales_ptr() + static_cast<size_t>(max_q_rows) * max_q_nb); };

            if constexpr (!kPrefill)
            {
                // 6-barrier Decode MoE pipeline (cut from 12 -> 6 grid.sync using dual Q8 slots inside q8_codes!):
                // Slot 0 = cur / sh_hidden; Slot 1 = shortcut_in / latent (always fits: 2*M*H << 10*M*4096).
                const size_t sc_c_off = static_cast<size_t>(M) * max(H, F_sh);
                const size_t sc_s_off = static_cast<size_t>(M) * (max(H, F_sh) >> 5);
                int8_t *q8_sc_codes = alignUp16Ptr<int8_t>(q8_codes_ptr() + sc_c_off);
                float *q8_sc_scales = alignUp16Ptr<float>(q8_scales_ptr() + sc_s_off);
                int32_t *q8_sc_sums = alignUp16Ptr<int32_t>(q8_sums_ptr() + sc_s_off * 4u);

                // Phase 1: 12-CTA/row Fused WideResWrite + ReadNorm + QuantQ8(cur) AND QuantQ8(shortcut_in) -> 1 grid.sync!
                float *norm_ss = (inv.scratch_bytes >= 2048u)
                                     ? reinterpret_cast<float *>(static_cast<uint8_t *>(inv.scratch) + (inv.scratch_bytes - 2048u))
                                     : nullptr;
                if (!inv.is_mtp_plain_residual)
                {
                    cooperativeFusedWideResWriteReadNormQuantQ8CUDA(
                        inv.streams, inv.hc_attn_mix, inv.hc_attn_write, inv.attn_out,
                        inv.hc_ffn_read, inv.ffn_norm_w,
                        cur, q8_codes_ptr(), q8_scales_ptr(), kFastOnly ? nullptr : q8_sums_ptr(),
                        M, H, inv.rms_eps, s_reduce, &grid, norm_ss);
                }
                else
                {
                    const int total = M * H;
                    for (int idx = gtid; idx < total; idx += gstride)
                        inv.streams[idx] += inv.attn_out[idx];
                    grid.sync();
                    cooperativeRMSNorm(inv.streams, inv.ffn_norm_w, cur, M, H, inv.rms_eps, s_reduce);
                    grid.sync();
                    cooperativeQuantizeRowsQ8(cur, q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, H);
                }
                const float *sc_in = inv.shortcut_in ? inv.shortcut_in : cur;
                cooperativeQuantizeRowsQ8(sc_in, q8_sc_codes, q8_sc_scales, q8_sc_sums, M, H);
                grid.sync();

                // Phase 2: shared_up + latent_down + router_w back-to-back -> 1 grid.sync!
                cooperativeMatmul<false, false, kFastOnly, false, false, kFastOnly>(
                    cur, q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.shared_up, sh_hidden_ptr(), M, F_sh, 1.0f, nullptr);
                cooperativeMatmul<false, false, kFastOnly, false, false, kFastOnly>(
                    sc_in, q8_sc_codes, q8_sc_scales, q8_sc_sums, inv.latent_down, latent_ptr(), M, D, 1.0f, nullptr);
                cooperativeMatmul<false, false, kFastOnly, false, false, false>(
                    sc_in, nullptr, nullptr, nullptr, inv.router_w, router_logits_ptr(), M, E, 1.0f, nullptr);
                grid.sync();

                // Phase 3: RouterTopK + fused relu_sqr QuantQ8(sh_hidden -> slot 0) + QuantQ8(latent -> slot 1) -> 1 grid.sync!
                cooperativeRouterTopK(
                    router_logits_ptr(), inv.router_bias, topk_ids_ptr(), topk_w_ptr(),
                    M, E, K, inv.router_bias_on_logits, inv.expert_norm, inv.expert_scale,
                    s_router_sc, s_router_pr);
                if constexpr (kFastOnly)
                {
                    cooperativeQuantizeRowsQ8<true>(sh_hidden_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, F_sh, inv.relu_clamp);
                }
                else
                {
                    for (int i = gtid; i < M * F_sh; i += gstride)
                        sh_hidden_ptr()[i] = clampedReluSqr(sh_hidden_ptr()[i], inv.relu_clamp);
                    grid.sync();
                    cooperativeQuantizeRowsQ8(sh_hidden_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, F_sh);
                }
                cooperativeQuantizeRowsQ8(latent_ptr(), q8_sc_codes, q8_sc_scales, q8_sc_sums, M, D);
                grid.sync();

                // Phase 4-5: shared_down (reads slot 0) + FUSED 16-col routed_up->Q8 (writes directly into routed_hidden overlay -> -1 grid.sync!)
                cooperativeMatmul<false, false, kFastOnly, false, false, kFastOnly>(
                    sh_hidden_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.shared_down, inv.output_buf, M, out_stride, 1.0f, nullptr);
                if constexpr (kFastOnly)
                {
                    int8_t *q8_rt_codes = reinterpret_cast<int8_t *>(routed_hidden_ptr());
                    const size_t rt_c_bytes = (static_cast<size_t>(M) * K * F_exp + 15u) & ~size_t{15u};
                    float *q8_rt_scales = reinterpret_cast<float *>(q8_rt_codes + rt_c_bytes);
                    cooperativeRoutedUpFusedQ8CUDA(
                        inv.routed_up_exps, topk_ids_ptr(), q8_sc_codes, q8_sc_scales,
                        q8_rt_codes, q8_rt_scales, M, K, D, F_exp, inv.relu_clamp);
                    grid.sync();
                    cooperativeRoutedDecodeCUDA<false, true>(
                        inv.routed_down_exps, topk_ids_ptr(), routed_hidden_ptr(), q8_rt_codes, q8_rt_scales, nullptr,
                        routed_slot_out_ptr(), M, K, F_exp, D, 0.0f);
                    grid.sync();
                }
                else
                {
                    cooperativeRoutedDecodeCUDA<true, false>(
                        inv.routed_up_exps, topk_ids_ptr(), latent_ptr(), q8_sc_codes, q8_sc_scales, q8_sc_sums,
                        routed_hidden_ptr(), M, K, D, F_exp, inv.relu_clamp);
                    grid.sync();
                    cooperativeQuantizeActiveRoutedQ8(
                        inv.routed_up_exps, topk_ids_ptr(), routed_hidden_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M * K, F_exp);
                    grid.sync();
                    cooperativeRoutedDecodeCUDA<false, false>(
                        inv.routed_down_exps, topk_ids_ptr(), routed_hidden_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(),
                        routed_slot_out_ptr(), M, K, F_exp, D, 0.0f);
                    grid.sync();
                }
            }
            else
            {
                // Prefill path
                if (inv.is_mtp_plain_residual)
                {
                    const int total = M * H;
                    for (int idx = gtid; idx < total; idx += gstride)
                        inv.streams[idx] += inv.attn_out[idx];
                    grid.sync();
                    cooperativeRMSNorm(inv.streams, inv.ffn_norm_w, cur, M, H, inv.rms_eps, s_reduce);
                }
                else
                {
                    cooperativeWideResWrite(inv.streams, inv.hc_attn_mix, inv.hc_attn_write, inv.attn_out, M, H);
                    grid.sync();
                    cooperativeWideResReadNorm(inv.streams, inv.hc_ffn_read, inv.ffn_norm_w, cur, M, H, inv.rms_eps, s_reduce);
                }
                grid.sync();

                const float *sc_in = inv.shortcut_in ? inv.shortcut_in : cur;
                cooperativeQuantizeRowsQ8(cur, q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, H);
                grid.sync();
                cooperativeMatmul<false, kPrefill, kFastOnly, false, false, kFastOnly>(
                    cur, q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.shared_up, sh_hidden_ptr(), M, F_sh, 1.0f, s_gemm);
                cooperativeMatmul<false, kPrefill, kFastOnly, true, false, false>(
                    sc_in, nullptr, nullptr, nullptr, inv.router_w, router_logits_ptr(), M, E, 1.0f, s_gemm);
                grid.sync();

                cooperativeQuantizeRowsQ8(sc_in, q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, H);
                if constexpr (!kFastOnly)
                {
                    for (int i = gtid; i < M * F_sh; i += gstride)
                        sh_hidden_ptr()[i] = clampedReluSqr(sh_hidden_ptr()[i], inv.relu_clamp);
                }
                cooperativeRouterTopK(
                    router_logits_ptr(), inv.router_bias, topk_ids_ptr(), topk_w_ptr(),
                    M, E, K, inv.router_bias_on_logits, inv.expert_norm, inv.expert_scale,
                    s_router_sc, s_router_pr);
                grid.sync();

                cooperativeMatmul<false, kPrefill, kFastOnly, false, false, kFastOnly>(
                    sc_in, q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.latent_down, latent_ptr(), M, D, 1.0f, s_gemm);
                grid.sync();

                cooperativeQuantizeRowsQ8<kFastOnly>(sh_hidden_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, F_sh, inv.relu_clamp);
                grid.sync();
                cooperativeMatmul<false, kPrefill, kFastOnly, false, false, kFastOnly>(
                    sh_hidden_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.shared_down, inv.output_buf, M, out_stride, 1.0f, s_gemm);
                grid.sync();

                // Overlay latent's tiny Q8 [M, D] inside dead `cur` ([M, H], H=3072 >> D=768) so Routed UP can
                // fuse directly into `q8_codes_ptr()`/`q8_scales_ptr()` without aliasing OR touching routed_hidden!
                int8_t *q8_lat_codes = alignUp16Ptr<int8_t>(cur);
                float *q8_lat_scales = alignUp16Ptr<float>(q8_lat_codes + static_cast<size_t>(M) * D);
                int32_t *q8_lat_sums = alignUp16Ptr<int32_t>(q8_lat_scales + static_cast<size_t>(M) * (D >> 5));
                cooperativeQuantizeRowsQ8(latent_ptr(), q8_lat_codes, q8_lat_scales, q8_lat_sums, M, D);

                const int total_slots = M * K;
                bool ran_bucketed = false;
                if (M > 16 && E <= 512)
                {
                    ran_bucketed = true;
                    int32_t *bucket_base = q8_sums_ptr() + static_cast<size_t>(max_q_rows) * max_q_nb * 4u;
                    int32_t *active_exps = bucket_base;                    // [E]
                    int32_t *exp_offsets = active_exps + E;                // [E + 1]
                    int32_t *exp_chunk_prefix = exp_offsets + (E + 1);     // [E + 1]
                    int32_t *bucket_meta = exp_chunk_prefix + (E + 1);     // [4]: [n_active, total_chunks, any_float_routed]
                    int32_t *bucket_slots = bucket_meta + 4;               // [M * K]
                    int32_t *bucket_rows = bucket_slots + total_slots;     // [M * K] precomputed s / K

                    if (blockIdx.x == 0)
                    {
                        int32_t *s_cnt = reinterpret_cast<int32_t *>(s_gemm);
                        int32_t *s_eid_to_ae = s_cnt + 512;
                        int32_t *s_cur = s_eid_to_ae + 512;
                        const int tid = static_cast<int>(threadIdx.x);
                        for (int e = tid; e < E; e += 256)
                        {
                            s_cnt[e] = 0;
                            s_eid_to_ae[e] = -1;
                        }
                        __syncthreads();
                        for (int s = tid; s < total_slots; s += 256)
                        {
                            const int eid = topk_ids_ptr()[s];
                            if (inv.routed_up_exps[eid].rows > 0)
                                atomicAdd(&s_cnt[eid], 1);
                        }
                        __syncthreads();
                        if (tid == 0)
                        {
                            int n_act = 0;
                            int off = 0;
                            int ch = 0;
                            int any_float = 0;
                            for (int e = 0; e < E; ++e)
                            {
                                const int c = s_cnt[e];
                                if (c > 0)
                                {
                                    if (inv.routed_up_exps[e].encoding != MatrixEncoding::NativeQuantised ||
                                        inv.routed_down_exps[e].encoding != MatrixEncoding::NativeQuantised)
                                        any_float = 1;
                                    s_eid_to_ae[e] = n_act;
                                    active_exps[n_act] = e;
                                    exp_offsets[n_act] = off;
                                    exp_chunk_prefix[n_act] = ch;
                                    s_cur[e] = off;
                                    off += c;
                                    ch += (c + kBucketRT - 1) / kBucketRT;
                                    ++n_act;
                                }
                            }
                            exp_offsets[n_act] = off;
                            exp_chunk_prefix[n_act] = ch;
                            bucket_meta[0] = n_act;
                            bucket_meta[1] = ch;
                            bucket_meta[2] = any_float;
                        }
                        __syncthreads();
                        for (int s = tid; s < total_slots; s += 256)
                        {
                            const int eid = topk_ids_ptr()[s];
                            if (s_eid_to_ae[eid] >= 0)
                            {
                                const int pos = atomicAdd(&s_cur[eid], 1);
                                bucket_slots[pos] = s;
                                bucket_rows[pos] = s / K;
                            }
                        }
                    }
                    grid.sync();

                    const int n_active = bucket_meta[0];
                    const int total_chunks = bucket_meta[1];
                    const bool any_float_routed = (bucket_meta[2] != 0);

                    if (!any_float_routed || kFastOnly)
                    {
                        // Fused Routed UP -> direct Q8 (ZERO routed_hidden roundtrip, -1 grid.sync, -81 MiB VRAM!)
                        cooperativeRoutedBucketedPrefillCUDA<true, kFastOnly>(
                            s_gemm, inv.routed_up_exps, active_exps, exp_offsets, exp_chunk_prefix, bucket_slots, bucket_rows,
                            n_active, total_chunks, latent_ptr(), q8_lat_codes, q8_lat_scales, q8_lat_sums,
                            nullptr, D, F_exp, inv.relu_clamp,
                            q8_codes_ptr(), q8_scales_ptr(), kFastOnly ? nullptr : q8_sums_ptr());
                        grid.sync();

                        cooperativeRoutedBucketedPrefillCUDA<false, kFastOnly>(
                            s_gemm, inv.routed_down_exps, active_exps, exp_offsets, exp_chunk_prefix, bucket_slots, bucket_slots,
                            n_active, total_chunks, nullptr, q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(),
                            routed_slot_out_ptr(), F_exp, D, 0.0f);
                        grid.sync();
                    }
                    else
                    {
                        // Floating routed weights at M > 16: process in 16-row chunks inside bounded 16*K*F_exp routed_hidden!
                        for (int m0 = 0; m0 < M; m0 += 16)
                        {
                            const int cm = min(16, M - m0);
                            const int s0 = m0 * K;
                            cooperativeRoutedDecodeCUDA<true, false>(
                                inv.routed_up_exps, topk_ids_ptr() + s0, latent_ptr() + static_cast<size_t>(m0) * D,
                                q8_lat_codes + static_cast<size_t>(m0) * D,
                                q8_lat_scales + static_cast<size_t>(m0) * (D >> 5),
                                q8_lat_sums + static_cast<size_t>(m0) * (D >> 5) * 4u,
                                routed_hidden_ptr(), cm, K, D, F_exp, inv.relu_clamp);
                            grid.sync();
                            cooperativeQuantizeActiveRoutedQ8(
                                inv.routed_up_exps, topk_ids_ptr() + s0, routed_hidden_ptr(),
                                q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), cm * K, F_exp);
                            grid.sync();
                            cooperativeRoutedDecodeCUDA<false, false>(
                                inv.routed_down_exps, topk_ids_ptr() + s0, routed_hidden_ptr(),
                                q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(),
                                routed_slot_out_ptr() + static_cast<size_t>(s0) * D, cm, K, F_exp, D, 0.0f);
                            grid.sync();
                        }
                    }
                }
                if (!ran_bucketed)
                {
                    grid.sync();
                    for (int m0 = 0; m0 < M; m0 += 16)
                    {
                        const int cm = min(16, M - m0);
                        const int s0 = m0 * K;
                        cooperativeRoutedDecodeCUDA<true, kFastOnly>(
                            inv.routed_up_exps, topk_ids_ptr() + s0, latent_ptr() + static_cast<size_t>(m0) * D,
                            q8_lat_codes + static_cast<size_t>(m0) * D,
                            q8_lat_scales + static_cast<size_t>(m0) * (D >> 5),
                            q8_lat_sums + static_cast<size_t>(m0) * (D >> 5) * 4u,
                            routed_hidden_ptr(), cm, K, D, F_exp, inv.relu_clamp);
                        grid.sync();

                        cooperativeQuantizeActiveRoutedQ8(
                            inv.routed_up_exps, topk_ids_ptr() + s0, routed_hidden_ptr(),
                            q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), cm * K, F_exp);
                        grid.sync();

                        cooperativeRoutedDecodeCUDA<false, kFastOnly>(
                            inv.routed_down_exps, topk_ids_ptr() + s0, routed_hidden_ptr(),
                            q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(),
                            routed_slot_out_ptr() + static_cast<size_t>(s0) * D, cm, K, F_exp, D, 0.0f);
                        grid.sync();
                    }
                }
            }

            // 6. Deterministic fixed-order top-K weighted fold into output_buf[m * out_stride + H..H+D-1]
            const int total_out_d = M * D;
            for (int idx = gtid; idx < total_out_d; idx += gstride)
            {
                const int m = idx / D;
                const int d = idx - m * D;
                float sum = 0.0f;
                for (int k = 0; k < K; ++k)
                {
                    const int slot = m * K + k;
                    if (inv.routed_down_exps[topk_ids_ptr()[slot]].rows <= 0)
                        continue;
                    sum = ::llaminar2::device_fp32_contract::add(
                        sum,
                        ::llaminar2::device_fp32_contract::multiply(
                            routed_slot_out_ptr()[static_cast<size_t>(slot) * D + d],
                            topk_w_ptr()[slot]));
                }
                inv.output_buf[static_cast<size_t>(m) * out_stride + H + d] = sum;
            }
        }

        __global__ __launch_bounds__(kFFNThreads, 4)
        void cudaNemoChonkDenseDecodeFastKernel(const __grid_constant__ FFNMoEMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            runNemoChonkFFNMoEBody<false, true, 1>(inv, s_reduce, nullptr, nullptr, nullptr);
        }

        __global__ __launch_bounds__(kFFNThreads, 2)
        void cudaNemoChonkMoEDecodeFastKernel(const __grid_constant__ FFNMoEMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ float s_sc[512];
            __shared__ float s_pr[512];
            runNemoChonkFFNMoEBody<false, true, 2>(inv, s_reduce, nullptr, s_sc, s_pr);
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ >= 1200)
        __global__ __launch_bounds__(kFFNThreads, 1)
#else
        __global__ __launch_bounds__(kFFNThreads, 2)
#endif
        void cudaNemoChonkDensePrefillFastKernel(const __grid_constant__ FFNMoEMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkCUDAPrefillShared s_gemm;
            runNemoChonkFFNMoEBody<true, true, 1>(inv, s_reduce, &s_gemm, nullptr, nullptr);
        }

        __global__ __launch_bounds__(kFFNThreads, 1)
        void cudaNemoChonkMoEPrefillFastKernel(const __grid_constant__ FFNMoEMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkCUDAPrefillShared s_gemm;
            float *s_ov = reinterpret_cast<float *>(&s_gemm);
            runNemoChonkFFNMoEBody<true, true, 2>(inv, s_reduce, &s_gemm, s_ov, s_ov + 512);
        }

        __global__ __launch_bounds__(kFFNThreads, 1)
        void cudaNemoChonkFFNMoEDecodeUniversalKernel(const __grid_constant__ FFNMoEMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ float s_sc[512];
            __shared__ float s_pr[512];
            runNemoChonkFFNMoEBody<false, false, 0>(inv, s_reduce, nullptr, s_sc, s_pr);
        }

        __global__ __launch_bounds__(kFFNThreads, 1)
        void cudaNemoChonkDensePrefillUniversalKernel(const __grid_constant__ FFNMoEMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkCUDAPrefillShared s_gemm;
            runNemoChonkFFNMoEBody<true, false, 1>(inv, s_reduce, &s_gemm, nullptr, nullptr);
        }

        __global__ __launch_bounds__(kFFNThreads, 1)
        void cudaNemoChonkMoEPrefillUniversalKernel(const __grid_constant__ FFNMoEMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkCUDAPrefillShared s_gemm;
            float *s_ov = reinterpret_cast<float *>(&s_gemm);
            runNemoChonkFFNMoEBody<true, false, 2>(inv, s_reduce, &s_gemm, s_ov, s_ov + 512);
        }
    } // namespace

    void launchNemoChonkFFNMoE(const FFNMoEMegakernelInvocation &inv, void *stream_ptr)
    {
        const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
        if (!stream)
            throw std::invalid_argument("launchNemoChonkFFNMoE requires an explicit non-null CUDA stream");

        const bool is_prefill = (inv.max_rows > 16);
        bool all_fast = false;
        if (!inv.is_moe)
        {
            all_fast = isStrictQ8Matrix(inv.dense_up) && isStrictQ8Matrix(inv.dense_down);
        }
        else
        {
            const bool f_exp_q8_aligned = (inv.expert_intermediate >= 32) && ((inv.expert_intermediate & 31) == 0);
            all_fast = inv.routed_fast_cuda_hot && f_exp_q8_aligned &&
                       isStrictQ8Matrix(inv.shared_up) && isStrictQ8Matrix(inv.shared_down) &&
                       isFastQ8OnlyMatrix(inv.router_w) && isStrictQ8Matrix(inv.latent_down);
        }

        const void *kernel_fn = nullptr;
        if (is_prefill)
        {
            if (all_fast)
                kernel_fn = inv.is_moe ? reinterpret_cast<const void *>(cudaNemoChonkMoEPrefillFastKernel)
                                       : reinterpret_cast<const void *>(cudaNemoChonkDensePrefillFastKernel);
            else
                kernel_fn = inv.is_moe ? reinterpret_cast<const void *>(cudaNemoChonkMoEPrefillUniversalKernel)
                                       : reinterpret_cast<const void *>(cudaNemoChonkDensePrefillUniversalKernel);
        }
        else
        {
            if (all_fast)
                kernel_fn = inv.is_moe ? reinterpret_cast<const void *>(cudaNemoChonkMoEDecodeFastKernel)
                                       : reinterpret_cast<const void *>(cudaNemoChonkDenseDecodeFastKernel);
            else
                kernel_fn = reinterpret_cast<const void *>(cudaNemoChonkFFNMoEDecodeUniversalKernel);
        }

        int device = 0;
        cudaGetDevice(&device);
        int sm_count = 0;
        sm_count = cudaHardwareMetadata().at(device).sm_count; // Immutable startup hardware authority
        int max_blocks_per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel_fn, kFFNThreads, 0);
        const int grid_blocks = max(1, sm_count * max(1, max_blocks_per_sm));

        FFNMoEMegakernelInvocation arg = inv;
        void *args[] = {&arg};
        const cudaError_t err = cudaLaunchCooperativeKernel(
            kernel_fn, dim3(grid_blocks), dim3(kFFNThreads), args, 0, stream);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("cudaNemoChonkFFNMoEKernel launch failed: ") + cudaGetErrorString(err));
    }

} // namespace llaminar2::cuda::nemochonk
