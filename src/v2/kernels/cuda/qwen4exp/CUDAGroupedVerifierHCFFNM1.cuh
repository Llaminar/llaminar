/**
 * @file CUDAGroupedVerifierHCFFNM1.cuh
 * @brief Dedicated <=80-reg (3 CTAs/SM = 240 CTAs) M=1 persistent cooperative CUDA HC+MoE FFN megakernel
 *        (strict 0-ULP bit-identical to cudaGroupedVerifierHCFFNKernel!).
 *
 * Dispatched by `prepareCUDAGroupedVerifierHCFFN` whenever `inv.row_capacity == 1` across all
 * specialized codebook shards (covering ALL 48 layers of ordinary M=1 decode AND all 7x/15x
 * `blk.48` 1L MTP drafter steps with zero host/planning changes).
 *
 * Key sm_86 roofline wins over the multi-M (128-reg, 160-CTA, 459 KB) kernel:
 * - <= 80 regs/thread & <= 11.3 KB SMEM -> 3 CTAs/SM (240 resident CTAs, ~2x smaller `.text` per shard).
 * - P1a: Zero-stall 4-CTA `HC Write + RMSNorm + Q8` (eliminates 4 MB L2 prefetch stall).
 * - P1b: Zero-fence pipelined `Q8_0 HC Down` + overlapped `HC Inj` + `Reduce+SiLU+TwoTerm`.
 * - P1c: 160-CTA 1-wave pipelined `uint2` `Q8_0 HC Up` + 80-warp parallel `HC Read + Q8 + FP16`.
 * - P2a: Overlapped 4-way weight-prefetched `Router` + 100%-coalesced 1-sync `Shared Q8 Gate/Up` + `SharedGateDot`.
 * - P2b: 2-stage 8-warp parallel register-resident `Softmax + Top-K + Compaction`.
 * - P3a: Dynamic work-stealing `Routed Gate+Up` (eliminates 2:1 SM clustering on tail wave) with
 *   pure-SMEM `IQ2_XXS` LUT and dedicated fast paths for `IQ2_XXS (15)`, `IQ2_XS (14)`, `IQ2_S (13)` in `ShardIQ2`.
 * - P3b+4: 240/240 100%-grid 1-wave `200`-CTA `128`-col (`2` thr/col `128B`-coalesced + 1-blk prefetch) `Q2_0 Routed Down`
 *   overlapped with `40`-CTA `64`-col `Shared Q8 Down`, followed by deterministic `RouteFold + SharedGateAdd`.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.cuh"

namespace llaminar2::cuda::grouped_verifier_hc_ffn
{
    namespace m1_detail
    {
        struct VerifierHCFFNM1Shared
        {
            union
            {
                struct
                {
                    float norm256[256];
                    float post[2560];
                } hc_norm; // 11,264 B
                float hc_up_logits[4][32]; // 512 B
                float inj_reduce[256];     // 1,024 B
                struct
                {
                    float top_val[16];
                    int32_t top_idx[16];
                    float warp_max[8];
                    int32_t warp_idx[8];
                    float cand_val[128];   // 8 warps * up to 16 top_k
                    int32_t cand_idx[128]; // 8 warps * up to 16 top_k
                } router; // 1,216 B
                struct
                {
                    float partials[48][16];    // 3,072 B (fits kb <= 48 in 1 sync!)
                    uint32_t iq2_xxs_lut[256]; // 1,024 B (IQ2_XXS, cb=15)
                    uint32_t iq2_xs_lut[512];  // 2,048 B (IQ2_XS,  cb=14)
                    uint32_t iq2_s_lut[1024];  // 4,096 B (IQ2_S,   cb=13)
                } dp16; // 10,240 B <= 11,264 B (hc_norm) -> ZERO extra SMEM!
                struct
                {
                    alignas(16) int8_t codes[1024]; // 1,024 B
                    alignas(16) float scales[32];   //   128 B
                    int16_t s0[32];                 //    64 B
                    int16_t s1[32];                 //    64 B
                    int16_t s2[32];                 //    64 B
                    int16_t s3[32];                 //    64 B
                    unsigned col_finished;          //     4 B
                } dn1; // 1,412 B
            };
            int loop_meta[8]; // 32 B, outside union
        };
        static_assert(sizeof(VerifierHCFFNM1Shared) <= 12288u,
                      "VerifierHCFFNM1Shared must fit 4 CTAs/SM inside default 48 KB SMEM");

        /** @brief M=1 HC Write + RMSNorm + Q8 (0-ULP identical to verifierHCWriteNormQ8, zero L2 prefetch storm). */
        __device__ __forceinline__ void m1HCWriteNormQ8(
            VerifierHCFFNM1Shared &sh,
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
            int cta_id,
            int num_ctas)
        {
            const unsigned tid = threadIdx.x;
            const unsigned lane = tid & 31u;
            const int blocks_per_branch = hidden / 32;
            const bool use_smem_post = (hidden <= 2560);

            if (cta_id < 4)
            {
                for (int br = cta_id; br < 4; br += num_ctas)
                {
                    const std::size_t br_off = static_cast<std::size_t>(br) * hidden;
                    const float gb = has_previous_write
                        ? qwen4exp::branch_norm_native::residualGate(prev_gates[br])
                        : 0.0f;

                    float sq_sum = 0.0f;
#pragma unroll 2
                    for (int ch = static_cast<int>(tid); ch < hidden; ch += 256)
                    {
                        float v;
                        if (has_previous_write)
                        {
                            v = qwen4exp::branch_norm_native::residualValue(
                                prev_residual[br_off + ch], gb, prev_block[ch]);
                            trunk_out[br_off + ch] = v;
                        }
                        else
                        {
                            v = trunk_out[br_off + ch];
                        }
                        if (use_smem_post)
                            sh.hc_norm.post[ch] = v;
                        sq_sum = fmaf(v, v, sq_sum);
                    }
                    const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, sh.hc_norm.norm256);
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, hidden, hc_eps);

                    if (use_smem_post && (hidden & 127) == 0)
                    {
                        const auto *post4 = reinterpret_cast<const float4 *>(sh.hc_norm.post);
                        const auto *gain4 = reinterpret_cast<const float4 *>(norm_gain + br_off);
                        auto *out4 = normalized_out ? reinterpret_cast<float4 *>(normalized_out + br_off) : nullptr;
                        const std::size_t q_blk_base = static_cast<std::size_t>(br) * blocks_per_branch;
                        const int quads = hidden >> 2;
                        for (int q = static_cast<int>(tid); q < quads; q += 256)
                        {
                            const float4 pv = post4[q];
                            const float4 gv = gain4[q];
                            const float4 nv = make_float4(
                                qwen4exp::branch_norm_native::normalizedElement(pv.x, inv_rms, gv.x),
                                qwen4exp::branch_norm_native::normalizedElement(pv.y, inv_rms, gv.y),
                                qwen4exp::branch_norm_native::normalizedElement(pv.z, inv_rms, gv.z),
                                qwen4exp::branch_norm_native::normalizedElement(pv.w, inv_rms, gv.w));
                            if (out4 != nullptr)
                                out4[q] = nv;
                            const std::size_t q_blk = q_blk_base + static_cast<unsigned>(q >> 3);
                            grouped_verifier::verifierQuantizeQuad32(
                                nv, norm_q8_codes + q_blk * 32u + (static_cast<unsigned>(q) & 7u) * 4u,
                                norm_q8_scales + q_blk, tid & 7u);
                        }
                    }
                    else
                    {
                        for (int blk = static_cast<int>(tid >> 5); blk < blocks_per_branch; blk += 8)
                        {
                            const int ch = blk * 32 + static_cast<int>(lane);
                            const float pv = use_smem_post ? sh.hc_norm.post[ch] : trunk_out[br_off + ch];
                            const float nval = qwen4exp::branch_norm_native::normalizedElement(pv, inv_rms, norm_gain[br_off + ch]);
                            if (normalized_out != nullptr)
                                normalized_out[br_off + ch] = nval;
                            const std::size_t q_blk = static_cast<std::size_t>(br) * blocks_per_branch + blk;
                            grouped_verifier::verifierQuantizeBlock32(
                                nval, norm_q8_codes + q_blk * 32u, norm_q8_scales + q_blk, lane);
                        }
                    }
                    if (br + num_ctas < 4)
                        __syncthreads();
                }
            }
        }

        /** @brief M=1 floating HC injection (1 CTA per col 0..3, 0-ULP identical to verifierFloatingRowProjectionSlice). */
        __device__ __forceinline__ void m1FloatingInjCol(
            const float *__restrict__ x_fp32,
            const void *__restrict__ w_ptr,
            std::uint8_t encoding_u8,
            float *__restrict__ out,
            int K,
            VerifierHCFFNM1Shared &sh,
            int col)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const std::size_t w_row_off = static_cast<std::size_t>(col) * K;
            float a0 = 0.0f;
            if (encoding_u8 == 3u)
            {
                const auto *wb = static_cast<const std::uint16_t *>(w_ptr) + w_row_off;
                int k = static_cast<int>(tid);
#pragma unroll 1
                for (; k + 768 < K; k += 1024)
                {
                    const float v0 = __ldg(x_fp32 + k),       w0 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k)) << 16);
                    const float v1 = __ldg(x_fp32 + k + 256), w1 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k + 256)) << 16);
                    const float v2 = __ldg(x_fp32 + k + 512), w2 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k + 512)) << 16);
                    const float v3 = __ldg(x_fp32 + k + 768), w3 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k + 768)) << 16);
                    a0 = fmaf(v0, w0, a0);
                    a0 = fmaf(v1, w1, a0);
                    a0 = fmaf(v2, w2, a0);
                    a0 = fmaf(v3, w3, a0);
                }
                for (; k < K; k += 256)
                    a0 = fmaf(__ldg(x_fp32 + k), __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k)) << 16), a0);
            }
            else
            {
                for (int k = static_cast<int>(tid); k < K; k += 256)
                {
                    const float wv = (encoding_u8 == 2u)
                        ? __half2float(__ushort_as_half(__ldg(static_cast<const std::uint16_t *>(w_ptr) + w_row_off + k)))
                        : __ldg(static_cast<const float *>(w_ptr) + w_row_off + k);
                    a0 = fmaf(__ldg(x_fp32 + k), wv, a0);
                }
            }
            sh.inj_reduce[tid] = a0;
            __syncthreads();
            if (warp == 0u)
                grouped_verifier::verifierReduceRow256ByWarp(sh.inj_reduce, out + col, lane);
            __syncthreads();
        }

        /** @brief M=1 Q8_0 N<=4 HC injection (1 CTA, 0-ULP identical to verifierHCQuantInjQ8Fast). */
        __device__ __forceinline__ void m1QuantInjQ8Fast(
            const VerifierProjection &proj,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            VerifierHCFFNM1Shared &sh)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned col = lane >> 3;
            const unsigned q8 = lane & 7u;
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned kb = static_cast<unsigned>(proj.k_partitions);
            const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const auto *wt_w = reinterpret_cast<const uint32_t *>(w.payload);
            const auto *act_w = reinterpret_cast<const uint32_t *>(act_codes);

            float out_tot = 0.0f;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
            {
                const unsigned chunk = min(8u, kb - p_base);
                float a0 = 0.0f;
                if (warp < chunk)
                {
                    const unsigned b_begin = (p_base + warp) * bps;
                    const unsigned b_end = min(blocks, b_begin + bps);
                    const bool valid_col = (col < n);
#pragma unroll 1
                    for (unsigned b = b_begin; b < b_end; ++b)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                        const int32_t wv = valid_col ? static_cast<int32_t>(grouped_verifier::ldGlobalCsU32(wt_w + elem * 8u + q8)) : 0;
                        const float ws = (q8 == 0u && valid_col) ? __half2float(__ushort_as_half(grouped_verifier::ldGlobalCsU16(w_scales + elem))) : 0.0f;
                        const int32_t av = static_cast<int32_t>(__ldg(act_w + b * 8u + q8));
                        int32_t d = __dp4a(wv, av, 0);
                        d += __shfl_xor_sync(0xffffffffu, d, 1);
                        d += __shfl_xor_sync(0xffffffffu, d, 2);
                        d += __shfl_xor_sync(0xffffffffu, d, 4);
                        if (q8 == 0u && valid_col)
                            a0 = __fadd_rn(a0, device_native_quantised_contract::singleScaleBlock(d, ws, __ldg(act_scales + b)));
                    }
                    if (q8 == 0u && valid_col)
                        sh.dp16.partials[warp][col] = a0;
                }
                __syncthreads();
                if (tid < n)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk) out_tot = __fadd_rn(out_tot, sh.dp16.partials[po][tid]);
                }
                __syncthreads();
            }
            if (tid < n)
                proj.output[tid] = out_tot;
        }

        /**
         * @brief M=1 80-CTA 4-col/CTA 128B-coalesced LDG.64 CTA-Local Q8_0 HC Down (ALL 16 K-partitions
         *        inside one CTA -> ZERO tmp0 writes, ZERO 16-way global __ldcg loop, 2-blk prefetch,
         *        2x higher warp occupancy [640 vs 320 warps], strict 0-ULP!).
         */
        __device__ __forceinline__ void m1HCDownQ8CtaLocal80(
            const GroupedVerifierHCFFNInvocation &inv,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            int cta_id,
            int hd_ctas,
            VerifierHCFFNM1Shared &sh,
            std::uint32_t *__restrict__ hc_down_done,
            int8_t *__restrict__ prim_codes,
            float *__restrict__ prim_scales,
            int8_t *__restrict__ res_codes,
            float *__restrict__ res_scales)
        {
            const unsigned tid = threadIdx.x;
            const unsigned p = tid >> 4;             // 0..15 (ALL 16 K-partitions in one CTA!)
            const unsigned h_lane = tid & 15u;       // 0..15
            const unsigned c_in4 = h_lane >> 2;      // 0..3 (4 contiguous cols -> 128B exact cache line!)
            const unsigned q4 = h_lane & 3u;         // 0..3 (4 thr x uint2 [8B] = 32B/block)
            const auto &w = inv.hc_down.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned bps = static_cast<unsigned>(inv.hc_down.blocks_per_partition);
            const unsigned tiles4 = n >> 2;
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const auto *w_u2 = reinterpret_cast<const uint2 *>(w.payload);
            const auto *a_i2 = reinterpret_cast<const int2 *>(act_codes);

            struct TwoTermOut
            {
                float *activated;
                signed char *primary;
                float *primaryScales;
                signed char *residual;
                float *residualScales;
            } out_view{
                inv.hc_activated_down_out,
                reinterpret_cast<signed char *>(prim_codes),
                prim_scales,
                reinterpret_cast<signed char *>(res_codes),
                res_scales
            };

#pragma unroll 1
            for (unsigned tile4 = static_cast<unsigned>(cta_id); tile4 < tiles4; tile4 += static_cast<unsigned>(hd_ctas))
            {
                const unsigned col_base4 = tile4 << 2;
                const unsigned col = col_base4 + c_in4;
                const unsigned b_begin = p * bps;
                const unsigned b_end = min(blocks, b_begin + bps);
                float s0 = 0.0f;
                if (b_begin < b_end)
                {
                    std::size_t elem = static_cast<std::size_t>(b_begin) * n + col;
                    uint2 w_cur = grouped_verifier::ldGlobalCsU2(w_u2 + elem * 4u + q4);
#pragma unroll 1
                    for (unsigned b = b_begin; b < b_end; ++b)
                    {
                        uint2 w_nxt{};
                        if (b + 1u < b_end)
                            w_nxt = grouped_verifier::ldGlobalCsU2(w_u2 + (elem + n) * 4u + q4);
                        const int2 av = __ldg(a_i2 + b * 4u + q4);
                        int32_t d = __dp4a(static_cast<int32_t>(w_cur.y), av.y,
                                           __dp4a(static_cast<int32_t>(w_cur.x), av.x, 0));
                        d += __shfl_xor_sync(0xffffffffu, d, 1);
                        d += __shfl_xor_sync(0xffffffffu, d, 2);
                        if (q4 == 0u)
                        {
                            const float ws = __half2float(__ushort_as_half(grouped_verifier::ldGlobalCsU16(w_scales + elem)));
                            s0 = __fadd_rn(s0, device_native_quantised_contract::singleScaleBlock(d, ws, __ldg(act_scales + b)));
                        }
                        elem += n;
                        w_cur = w_nxt;
                    }
                }
                if (q4 == 0u)
                    sh.dp16.partials[p][c_in4] = s0;
                __syncthreads();
                if (tid < 4u)
                {
                    float raw = sh.dp16.partials[0][tid];
#pragma unroll
                    for (unsigned k = 1u; k < 16u; ++k)
                        raw = __fadd_rn(raw, sh.dp16.partials[k][tid]);
                    inv.hc_read_logits_out[col_base4 + tid] = raw;
                }
                __threadfence();
                __syncthreads();
                const unsigned blk32 = tile4 >> 3;
                if (tid == 0u)
                    sh.loop_meta[7] = static_cast<int>(atomicAdd(hc_down_done + blk32, 1u) + 1u);
                __syncthreads();
                if (sh.loop_meta[7] == 8 && (tid >> 5) == 0u)
                {
                    const unsigned col32 = blk32 * 32u + (tid & 31u);
                    const float raw = __ldcg(inv.hc_read_logits_out + col32);
                    if (inv.hc_activated_down_out != inv.hc_down.output)
                        inv.hc_down.output[col32] = raw;
                    if (inv.hc_activated_down_out != nullptr)
                        hc_down_publication::publish<hc_down_publication::OriginalScalePublication, true>(raw, out_view, col32);
                    else
                        hc_down_publication::publish<hc_down_publication::OriginalScalePublication, false>(raw, out_view, col32);
                }
                if (tile4 + static_cast<unsigned>(hd_ctas) < tiles4)
                    __syncthreads();
            }
        }

        /**
         * @brief Shared 2-stage 8-warp parallel Softmax + Top-K + Compaction (uses coherent `__ldcg`
         *        on `router_logits` so the last Router CTA can run immediately inside Phase 2a without
         *        a separate Phase 2b `grid.sync()`, strict 0-ULP!).
         */
        __device__ __forceinline__ void m1RunTopKAndCompact(
            const GroupedVerifierHCFFNInvocation &inv,
            VerifierHCFFNM1Shared &sh)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            auto *router_logits  = reinterpret_cast<float *>(sb + inv.scratch_off[10]);
            const std::uint8_t *local_mask = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                : inv.direct_local_mask;
            auto *active_experts = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13]);
            auto *counters       = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
            auto *packed_src     = counters + 8;

            if (inv.num_experts <= 512 && inv.top_k <= 16)
            {
                const int e0 = static_cast<int>(tid);
                const int e1 = e0 + 256;
                float v0 = (e0 < inv.num_experts) ? __ldcg(router_logits + e0) : -INFINITY;
                float v1 = (e1 < inv.num_experts) ? __ldcg(router_logits + e1) : -INFINITY;
                float rmax = fmaxf(v0, v1);
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                if (lane == 0u) sh.router.warp_max[warp] = rmax;
                __syncthreads();
                float max_val = sh.router.warp_max[0];
#pragma unroll
                for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                __syncthreads();
                v0 = (e0 < inv.num_experts) ? expf(v0 - max_val) : 0.0f;
                v1 = (e1 < inv.num_experts) ? expf(v1 - max_val) : 0.0f;
                float rsum = v0 + v1;
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                if (lane == 0u) sh.router.warp_max[warp] = rsum;
                __syncthreads();
                float gs = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                float p0 = (e0 < inv.num_experts) ? (v0 * inv_sum) : -2.0f;
                float p1 = (e1 < inv.num_experts) ? (v1 * inv_sum) : -2.0f;
                __syncthreads();

                const int tk = inv.top_k;
#pragma unroll 1
                for (int k = 0; k < tk; ++k)
                {
                    float bv = p0;
                    int32_t bi = e0;
                    if (p1 > bv || (p1 == bv && e1 < bi)) { bv = p1; bi = e1; }
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                    {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0u)
                    {
                        const unsigned dst = warp * static_cast<unsigned>(tk) + static_cast<unsigned>(k);
                        sh.router.cand_val[dst] = bv;
                        sh.router.cand_idx[dst] = bi;
                    }
                    if (e0 == bi) p0 = -2.0f;
                    if (e1 == bi) p1 = -2.0f;
                }
                __syncthreads();

                if (warp == 0u)
                {
                    const int n_cand = 8 * tk;
                    float cv[4];
                    int32_t ci[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        const int idx = static_cast<int>(lane) + i * 32;
                        cv[i] = (idx < n_cand) ? sh.router.cand_val[idx] : -2.0f;
                        ci[i] = (idx < n_cand) ? sh.router.cand_idx[idx] : inv.num_experts;
                    }
#pragma unroll 1
                    for (int k = 0; k < tk; ++k)
                    {
                        float bv = cv[0];
                        int32_t bi = ci[0];
#pragma unroll
                        for (int i = 1; i < 4; ++i)
                        {
                            if (cv[i] > bv || (cv[i] == bv && ci[i] < bi)) { bv = cv[i]; bi = ci[i]; }
                        }
#pragma unroll
                        for (int m = 16; m > 0; m >>= 1)
                        {
                            const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) { sh.router.top_val[k] = bv; sh.router.top_idx[k] = bi; }
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            if (ci[i] == bi) cv[i] = -2.0f;
                    }
                }
                __syncthreads();
            }
            else
            {
                float rmax = -INFINITY;
                for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                    rmax = fmaxf(rmax, __ldcg(router_logits + e));
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                if (lane == 0u) sh.router.warp_max[warp] = rmax;
                __syncthreads();
                float max_val = sh.router.warp_max[0];
#pragma unroll
                for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                __syncthreads();
                float rsum = 0.0f;
                for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                {
                    const float pv = expf(__ldcg(router_logits + e) - max_val);
                    router_logits[e] = pv;
                    rsum += pv;
                }
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                if (lane == 0u) sh.router.warp_max[warp] = rsum;
                __syncthreads();
                float gs = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                    router_logits[e] *= inv_sum;
                __syncthreads();
                for (int k = 0; k < inv.top_k; ++k)
                {
                    float bv = -1.0f;
                    int32_t bi = inv.num_experts;
                    for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                    {
                        const float v = router_logits[e];
                        if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                    }
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                    {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0u) { sh.router.warp_max[warp] = bv; sh.router.warp_idx[warp] = bi; }
                    __syncthreads();
                    if (tid == 0u)
                    {
                        float gv = -1.0f; int32_t gi = inv.num_experts;
                        for (int w = 0; w < 8; ++w)
                        {
                            if (sh.router.warp_max[w] > gv || (sh.router.warp_max[w] == gv && sh.router.warp_idx[w] < gi))
                            { gv = sh.router.warp_max[w]; gi = sh.router.warp_idx[w]; }
                        }
                        sh.router.top_val[k] = gv;
                        sh.router.top_idx[k] = gi;
                        router_logits[gi] = -2.0f;
                    }
                    __syncthreads();
                }
            }

            if (static_cast<int>(tid) < inv.top_k)
            {
                const int32_t eid = sh.router.top_idx[tid];
                float wv = sh.router.top_val[tid];
                if (inv.norm_topk_prob)
                {
                    float ts = 0.0f;
                    for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                    if (ts > 0.0f) wv /= ts;
                }
                inv.routing_indices_out[tid] = static_cast<float>(eid);
                inv.routing_weights_out[tid] = wv;
                sh.router.cand_idx[tid] = (local_mask == nullptr || __ldg(local_mask + eid) != 0u) ? 1 : 0;
            }
            {
                const int max_dn_tiles = min(inv.num_experts, static_cast<int>((static_cast<unsigned>(inv.hidden) + 127u) >> 7));
                auto *dn_done = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
                for (int t = static_cast<int>(tid); t < max_dn_tiles; t += 256)
                    dn_done[t] = 0u;
            }
            __syncthreads();
            if (tid == 0u)
            {
                int n_active = 0;
                for (int slot = 0; slot < inv.top_k; ++slot)
                {
                    if (sh.router.cand_idx[slot] != 0)
                    {
                        active_experts[n_active] = sh.router.top_idx[slot];
                        packed_src[n_active] = slot;
                        ++n_active;
                    }
                }
                counters[0] = n_active;
            }
        }

        /**
         * @brief M=1 All-Warps Q8_0 HC Down (int4 512B coalesced + 1-blk prefetch) with optional atomic
         *        last-warp Reduce+SiLU+TwoTerm publication (eliminates 1 full `grid.sync()`, strict 0-ULP!).
         */
        __device__ __forceinline__ void m1HCDownQ8Pipelined(
            const VerifierProjection &proj,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            unsigned slots0,
            float *__restrict__ tmp0,
            float *__restrict__ tmp1,
            unsigned slots1,
            int cta_id,
            int hd_ctas,
            std::uint32_t *__restrict__ hc_down_done = nullptr,
            float *__restrict__ activated_down = nullptr,
            int8_t *__restrict__ prim_codes = nullptr,
            float *__restrict__ prim_scales = nullptr,
            int8_t *__restrict__ res_codes = nullptr,
            float *__restrict__ res_scales = nullptr)
        {
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const unsigned half_lane = lane >> 1;
            const unsigned half_part = lane & 1u;
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned kb = static_cast<unsigned>(proj.k_partitions);
            const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const auto *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
            const auto *a_i4 = reinterpret_cast<const int4 *>(act_codes);
            const unsigned total_warps = static_cast<unsigned>(hd_ctas) * 8u;
            const unsigned g_warp = warp * static_cast<unsigned>(hd_ctas) + static_cast<unsigned>(cta_id);
            const unsigned tiles16 = n >> 4;
            const unsigned total_tasks = tiles16 * kb;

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
            const unsigned n0 = min(kb, slots0);
            const unsigned n1 = (kb > slots0) ? min(kb - slots0, slots1) : 0u;
            const std::size_t lr = static_cast<std::size_t>(n);

            for (unsigned task = g_warp; task < total_tasks; task += total_warps)
            {
                const unsigned p = task / tiles16;
                const unsigned tile16 = task - p * tiles16;
                const unsigned col = tile16 * 16u + half_lane;
                const unsigned b_begin = p * bps;
                const unsigned b_end = min(blocks, b_begin + bps);
                float s0 = 0.0f;
                if (b_begin < b_end)
                {
                    std::size_t elem = static_cast<std::size_t>(b_begin) * n + col;
                    uint4 w_cur = grouped_verifier::ldGlobalCsU4(w_u4 + elem * 2u + half_part);
                    uint16_t sc_cur = (half_part == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                    for (unsigned b = b_begin; b < b_end; ++b)
                    {
                        uint4 w_nxt{};
                        uint16_t sc_nxt = 0u;
                        if (b + 1u < b_end)
                        {
                            const std::size_t e_nxt = elem + n;
                            w_nxt = grouped_verifier::ldGlobalCsU4(w_u4 + e_nxt * 2u + half_part);
                            if (half_part == 0u)
                                sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                        }
                        const int4 av = __ldg(a_i4 + b * 2u + half_part);
                        int32_t d = __dp4a(static_cast<int32_t>(w_cur.w), av.w,
                                           __dp4a(static_cast<int32_t>(w_cur.z), av.z,
                                                  __dp4a(static_cast<int32_t>(w_cur.y), av.y,
                                                         __dp4a(static_cast<int32_t>(w_cur.x), av.x, 0))));
                        d += __shfl_xor_sync(0xffffffffu, d, 1);
                        if (half_part == 0u)
                        {
                            const float ws = __half2float(__ushort_as_half(sc_cur));
                            s0 = __fadd_rn(s0, device_native_quantised_contract::singleScaleBlock(d, ws, __ldg(act_scales + b)));
                        }
                        elem += n;
                        w_cur = w_nxt;
                        sc_cur = sc_nxt;
                    }
                }
                if (half_part == 0u)
                {
                    float *dst_buf = (p >= slots0) ? tmp1 : tmp0;
                    const unsigned dst_slot = (p >= slots0) ? (p - slots0) : p;
                    dst_buf[static_cast<std::size_t>(dst_slot) * n + col] = s0;
                }
                if (hc_down_done != nullptr)
                {
                    // Every storing thread (half_part == 0) fences its global store before lane 0 increments
                    // the 32-col block completion counter; the final warp reduces in exact serial partition order.
                    if (half_part == 0u)
                        __threadfence();
                    __syncwarp();
                    const unsigned blk32 = tile16 >> 1;
                    unsigned finished = (lane == 0u) ? (atomicAdd(hc_down_done + blk32, 1u) + 1u) : 0u;
                    finished = __shfl_sync(0xffffffffu, finished, 0);
                    if (finished == 2u * kb)
                    {
                        const unsigned col32 = blk32 * 32u + lane;
                        const float *p0 = tmp0 + col32;
                        float raw = __ldcg(p0);
                        unsigned s = 1u;
#pragma unroll 1
                        for (; s + 3u < n0; s += 4u)
                        {
                            const float v0 = __ldcg(p0 + (s + 0u) * lr);
                            const float v1 = __ldcg(p0 + (s + 1u) * lr);
                            const float v2 = __ldcg(p0 + (s + 2u) * lr);
                            const float v3 = __ldcg(p0 + (s + 3u) * lr);
                            raw = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(raw, v0), v1), v2), v3);
                        }
                        for (; s < n0; ++s)
                            raw = __fadd_rn(raw, __ldcg(p0 + s * lr));
                        if (n1 > 0u)
                        {
                            const float *p1 = tmp1 + col32;
                            unsigned s1 = 0u;
#pragma unroll 1
                            for (; s1 + 3u < n1; s1 += 4u)
                            {
                                const float v0 = __ldcg(p1 + (s1 + 0u) * lr);
                                const float v1 = __ldcg(p1 + (s1 + 1u) * lr);
                                const float v2 = __ldcg(p1 + (s1 + 2u) * lr);
                                const float v3 = __ldcg(p1 + (s1 + 3u) * lr);
                                raw = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(raw, v0), v1), v2), v3);
                            }
                            for (; s1 < n1; ++s1)
                                raw = __fadd_rn(raw, __ldcg(p1 + s1 * lr));
                        }
                        if (activated_down != proj.output)
                            proj.output[col32] = raw;
                        if (activated_down != nullptr)
                            hc_down_publication::publish<hc_down_publication::OriginalScalePublication, true>(raw, out_view, col32);
                        else
                            hc_down_publication::publish<hc_down_publication::OriginalScalePublication, false>(raw, out_view, col32);
                    }
                }
            }
        }

        /**
         * @brief M=1 All-Warps IQ4_NL (cb=4) HC Down (uint2 256B coalesced + 1-blk prefetch) with optional atomic
         *        last-warp Reduce+SiLU+TwoTerm publication (strict 0-ULP match to verifierProjectTile32<4>!).
         */
        __device__ __forceinline__ void m1HCDownIQ4NLPipelined(
            const VerifierProjection &proj,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            unsigned slots0,
            float *__restrict__ tmp0,
            float *__restrict__ tmp1,
            unsigned slots1,
            int cta_id,
            int hd_ctas,
            std::uint32_t *__restrict__ hc_down_done = nullptr,
            float *__restrict__ activated_down = nullptr,
            int8_t *__restrict__ prim_codes = nullptr,
            float *__restrict__ prim_scales = nullptr,
            int8_t *__restrict__ res_codes = nullptr,
            float *__restrict__ res_scales = nullptr)
        {
            using namespace ::llaminar2::cuda_native_quantised;
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const unsigned half_lane = lane >> 1;
            const unsigned half_part = lane & 1u;
            const auto &w = proj.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned kb = static_cast<unsigned>(proj.k_partitions);
            const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const auto *w_u2 = reinterpret_cast<const uint2 *>(w.payload);
            const auto *a_i2 = reinterpret_cast<const int2 *>(act_codes);
            const unsigned total_warps = static_cast<unsigned>(hd_ctas) * 8u;
            const unsigned g_warp = warp * static_cast<unsigned>(hd_ctas) + static_cast<unsigned>(cta_id);
            const unsigned tiles16 = n >> 4;
            const unsigned total_tasks = tiles16 * kb;
            const unsigned n0 = min(kb, slots0);
            const unsigned n1 = (kb > slots0) ? min(kb - slots0, slots1) : 0u;
            const std::size_t lr = static_cast<std::size_t>(n);

#pragma unroll 1
            for (unsigned task = g_warp; task < total_tasks; task += total_warps)
            {
                const unsigned p = task / tiles16;
                const unsigned tile16 = task - p * tiles16;
                const unsigned col = tile16 * 16u + half_lane;
                const unsigned b_begin = p * bps;
                const unsigned b_end = min(blocks, b_begin + bps);
                float s0 = 0.0f;
                std::size_t elem = static_cast<std::size_t>(b_begin) * n + col;
#pragma unroll 1
                for (unsigned b = b_begin; b < b_end; ++b)
                {
                    const uint2 w_cur = grouped_verifier::ldGlobalCsU2(w_u2 + elem * 2u + half_part);
                    const uint16_t sc_cur = (half_part == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
                    uint32_t l0, h0, l1, h1;
                    nibble_lut_decode_word<4>(w_cur.x, l0, h0);
                    nibble_lut_decode_word<4>(w_cur.y, l1, h1);
                    const int2 av_lo = __ldg(a_i2 + b * 4u + half_part);
                    const int2 av_hi = __ldg(a_i2 + b * 4u + 2u + half_part);
                    int32_t d = __dp4a(static_cast<int32_t>(h1), av_hi.y,
                                       __dp4a(static_cast<int32_t>(h0), av_hi.x,
                                              __dp4a(static_cast<int32_t>(l1), av_lo.y,
                                                     __dp4a(static_cast<int32_t>(l0), av_lo.x, 0))));
                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                    if (half_part == 0u)
                    {
                        const float ws = __half2float(__ushort_as_half(sc_cur));
                        s0 = __fadd_rn(s0, device_native_quantised_contract::singleScaleBlock(d, ws, __ldg(act_scales + b)));
                    }
                    elem += n;
                }
                if (half_part == 0u)
                {
                    float *dst_buf = (p >= slots0) ? tmp1 : tmp0;
                    const unsigned dst_slot = (p >= slots0) ? (p - slots0) : p;
                    dst_buf[static_cast<std::size_t>(dst_slot) * n + col] = s0;
                }
                if (hc_down_done != nullptr)
                {
                    if (half_part == 0u)
                        __threadfence();
                    __syncwarp();
                    const unsigned blk32 = tile16 >> 1;
                    unsigned finished = (lane == 0u) ? (atomicAdd(hc_down_done + blk32, 1u) + 1u) : 0u;
                    finished = __shfl_sync(0xffffffffu, finished, 0);
                    if (finished == 2u * kb)
                    {
                        const unsigned col32 = blk32 * 32u + lane;
                        const float *p0 = tmp0 + col32;
                        float raw = __fadd_rn(0.0f, __ldcg(p0));
#pragma unroll 1
                        for (unsigned s = 1u; s < n0; ++s)
                            raw = __fadd_rn(raw, __ldcg(p0 + s * lr));
                        if (n1 > 0u)
                        {
                            const float *p1 = tmp1 + col32;
#pragma unroll 1
                            for (unsigned s1 = 0u; s1 < n1; ++s1)
                                raw = __fadd_rn(raw, __ldcg(p1 + s1 * lr));
                        }
                        if (activated_down != proj.output)
                            proj.output[col32] = raw;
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
                        if (activated_down != nullptr)
                            hc_down_publication::publish<hc_down_publication::OriginalScalePublication, true>(raw, out_view, col32);
                        else
                            hc_down_publication::publish<hc_down_publication::OriginalScalePublication, false>(raw, out_view, col32);
                    }
                }
            }
        }

        /**
         * @brief M=1 80-CTA 1-sync fused Q8_0 HC Up + HC Read + Q8 (`2` thr/col `uint4` 512B coalesced + 1-blk prefetch, 0-ULP!).
         */
        __device__ __forceinline__ void m1HCUpReadQ8Fused80(
            const DeviceNativeQuantisedMatrixDesc &w,
            int hidden,
            const float *__restrict__ hc_normalized,
            const int8_t *__restrict__ prim_codes,
            const float *__restrict__ prim_scales,
            const int8_t *__restrict__ res_codes,
            const float *__restrict__ res_scales,
            float *__restrict__ read_logits_out,
            float *__restrict__ mixed_out,
            int8_t *__restrict__ ffn_codes,
            float *__restrict__ ffn_scales,
            VerifierHCFFNM1Shared &sh,
            int cta_id,
            int num_ctas)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned br = warp >> 1;          // 0..3
            const unsigned half16 = warp & 1u;      // 0..1 (16 cols each -> 32 cols total)
            const unsigned col_l = lane >> 1;       // 0..15
            const unsigned hp = lane & 1u;          // 0..1 (2 threads x 16B = 32B/block)
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const auto *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
            const auto *ap_i4 = reinterpret_cast<const int4 *>(prim_codes);
            const auto *ar_i4 = reinterpret_cast<const int4 *>(res_codes);
            const unsigned ch_tiles32 = static_cast<unsigned>(hidden) >> 5;
            float *s_logits = &sh.dp16.partials[0][0]; // [4][32] = 128 floats <= 768 floats

            for (unsigned tile32 = static_cast<unsigned>(cta_id); tile32 < ch_tiles32; tile32 += static_cast<unsigned>(num_ctas))
            {
                const unsigned ch_in_tile = half16 * 16u + col_l;
                const unsigned ch = tile32 * 32u + ch_in_tile;
                const unsigned col = br * static_cast<unsigned>(hidden) + ch;

                float acc_p = 0.0f;
                float acc_r = 0.0f;
                if (blocks > 0u)
                {
                    std::size_t elem = static_cast<std::size_t>(col);
                    uint4 w_cur = grouped_verifier::ldGlobalCsU4(w_u4 + elem * 2u + hp);
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        uint4 w_nxt{};
                        if (b + 1u < blocks)
                            w_nxt = grouped_verifier::ldGlobalCsU4(w_u4 + (elem + n) * 2u + hp);
                        int32_t dp, dr;
                        {
                            const int4 ap = __ldg(ap_i4 + b * 2u + hp);
                            dp = __dp4a(static_cast<int32_t>(w_cur.w), ap.w,
                                        __dp4a(static_cast<int32_t>(w_cur.z), ap.z,
                                               __dp4a(static_cast<int32_t>(w_cur.y), ap.y,
                                                      __dp4a(static_cast<int32_t>(w_cur.x), ap.x, 0))));
                        }
                        {
                            const int4 ar = __ldg(ar_i4 + b * 2u + hp);
                            dr = __dp4a(static_cast<int32_t>(w_cur.w), ar.w,
                                        __dp4a(static_cast<int32_t>(w_cur.z), ar.z,
                                               __dp4a(static_cast<int32_t>(w_cur.y), ar.y,
                                                      __dp4a(static_cast<int32_t>(w_cur.x), ar.x, 0))));
                        }
                        dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                        dr += __shfl_xor_sync(0xffffffffu, dr, 1);
                        if (hp == 0u)
                        {
                            const float ws = __half2float(__ushort_as_half(grouped_verifier::ldGlobalCsU16(w_scales + elem)));
                            acc_p = __fadd_rn(acc_p, device_native_quantised_contract::singleScaleBlock(dp, ws, __ldg(prim_scales + b)));
                            acc_r = __fadd_rn(acc_r, device_native_quantised_contract::singleScaleBlock(dr, ws, __ldg(res_scales + b)));
                        }
                        elem += n;
                        w_cur = w_nxt;
                    }
                }
                if (hp == 0u)
                {
                    const float logit = device_fp32_contract::add(acc_p, acc_r);
                    read_logits_out[col] = logit;
                    s_logits[br * 32u + ch_in_tile] = logit;
                }
                __syncthreads();

                if (warp == 0u)
                {
                    const unsigned c = tile32 * 32u + lane;
                    float sum = 0.0f;
#pragma unroll
                    for (unsigned b_idx = 0u; b_idx < 4u; ++b_idx)
                    {
                        const std::size_t idx = static_cast<std::size_t>(b_idx) * static_cast<unsigned>(hidden) + c;
                        sum = qwen4exp::branch_norm_native::appendReadBranch(
                            sum, s_logits[b_idx * 32u + lane], __ldg(hc_normalized + idx));
                    }
                    sum = __fmul_rn(sum, 0.25f);
                    if (mixed_out != nullptr)
                        mixed_out[c] = sum;
                    grouped_verifier::verifierQuantizeBlock32(
                        sum, ffn_codes + tile32 * 32u, ffn_scales + tile32, lane);
                }
                if (tile32 + static_cast<unsigned>(num_ctas) < ch_tiles32)
                    __syncthreads();
            }
        }

        /** @brief M=1 standalone Q8_0 HC Up (used only when apply_ffn_norm == true). */
        __device__ __forceinline__ void m1HCUpQ8Only(
            const DeviceNativeQuantisedMatrixDesc &w,
            const int8_t *__restrict__ prim_codes,
            const float *__restrict__ prim_scales,
            const int8_t *__restrict__ res_codes,
            const float *__restrict__ res_scales,
            float *__restrict__ out,
            int cta_id,
            int num_ctas)
        {
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const unsigned half_lane = lane >> 1;
            const unsigned half_part = lane & 1u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const unsigned total_warps = static_cast<unsigned>(num_ctas) * 8u;
            const unsigned g_warp = warp * static_cast<unsigned>(num_ctas) + static_cast<unsigned>(cta_id);
            const unsigned total_tiles16 = (n + 15u) >> 4;

            for (unsigned tile = g_warp; tile < total_tiles16; tile += total_warps)
            {
                const unsigned col = tile * 16u + half_lane;
                const bool valid_col = col < n;
                float acc0 = 0.0f;
                for (unsigned b = 0u; b < blocks; ++b)
                {
                    uint4 wu = make_uint4(0u, 0u, 0u, 0u);
                    float ws = 0.0f;
                    if (valid_col)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                        wu = grouped_verifier::ldGlobalCsU4(reinterpret_cast<const uint4 *>(w.payload + elem * 32u) + half_part);
                        if (half_part == 0u)
                            ws = __half2float(__ushort_as_half(grouped_verifier::ldGlobalCsU16(w_scales + elem)));
                    }
                    const float ws_use = __shfl_sync(0xffffffffu, ws, lane & ~1u);
                    const int4 ap = __ldg(reinterpret_cast<const int4 *>(prim_codes + b * 32u) + half_part);
                    int32_t dp = __dp4a(static_cast<int32_t>(wu.w), ap.w, __dp4a(static_cast<int32_t>(wu.z), ap.z,
                                        __dp4a(static_cast<int32_t>(wu.y), ap.y, __dp4a(static_cast<int32_t>(wu.x), ap.x, 0))));
                    dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                    const int4 ar = __ldg(reinterpret_cast<const int4 *>(res_codes + b * 32u) + half_part);
                    int32_t dr = __dp4a(static_cast<int32_t>(wu.w), ar.w, __dp4a(static_cast<int32_t>(wu.z), ar.z,
                                        __dp4a(static_cast<int32_t>(wu.y), ar.y, __dp4a(static_cast<int32_t>(wu.x), ar.x, 0))));
                    dr += __shfl_xor_sync(0xffffffffu, dr, 1);
                    const int32_t d_use = (half_part == 0u) ? dp : dr;
                    const float sc_use = (half_part == 0u) ? __ldg(prim_scales + b) : __ldg(res_scales + b);
                    acc0 = __fadd_rn(acc0, device_native_quantised_contract::singleScaleBlock(d_use, ws_use, sc_use));
                }
                const float other = __shfl_xor_sync(0xffffffffu, acc0, 1);
                if (half_part == 0u && valid_col)
                    out[col] = device_fp32_contract::add(acc0, other);
            }
        }

        /**
         * @brief M=1 80-CTA 1-sync fused IQ4_NL (cb=4) HC Up + HC Read + Q8 (2 thr/col uint2 coalesced, strict 0-ULP!).
         */
        __device__ __forceinline__ void m1HCUpReadIQ4NLFused80(
            const DeviceNativeQuantisedMatrixDesc &w,
            int hidden,
            const float *__restrict__ hc_normalized,
            const int8_t *__restrict__ prim_codes,
            const float *__restrict__ prim_scales,
            const int8_t *__restrict__ res_codes,
            const float *__restrict__ res_scales,
            float *__restrict__ read_logits_out,
            float *__restrict__ mixed_out,
            int8_t *__restrict__ ffn_codes,
            float *__restrict__ ffn_scales,
            VerifierHCFFNM1Shared &sh,
            int cta_id,
            int num_ctas)
        {
            using namespace ::llaminar2::cuda_native_quantised;
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned br = warp >> 1;
            const unsigned half16 = warp & 1u;
            const unsigned col_l = lane >> 1;
            const unsigned hp = lane & 1u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const auto *w_u2 = reinterpret_cast<const uint2 *>(w.payload);
            const auto *ap_i2 = reinterpret_cast<const int2 *>(prim_codes);
            const auto *ar_i2 = reinterpret_cast<const int2 *>(res_codes);
            const unsigned ch_tiles32 = static_cast<unsigned>(hidden) >> 5;
            float *s_logits = &sh.dp16.partials[0][0];

            for (unsigned tile32 = static_cast<unsigned>(cta_id); tile32 < ch_tiles32; tile32 += static_cast<unsigned>(num_ctas))
            {
                const unsigned ch_in_tile = half16 * 16u + col_l;
                const unsigned ch = tile32 * 32u + ch_in_tile;
                const unsigned col = br * static_cast<unsigned>(hidden) + ch;

                float acc_p = 0.0f;
                float acc_r = 0.0f;
                std::size_t elem = static_cast<std::size_t>(col);
#pragma unroll 1
                for (unsigned b = 0u; b < blocks; ++b)
                {
                    const uint2 w_cur = grouped_verifier::ldGlobalCsU2(w_u2 + elem * 2u + hp);
                    const uint16_t sc_cur = (hp == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
                    uint32_t l0, h0, l1, h1;
                    nibble_lut_decode_word<4>(w_cur.x, l0, h0);
                    nibble_lut_decode_word<4>(w_cur.y, l1, h1);
                    const int2 ap_lo = __ldg(ap_i2 + b * 4u + hp);
                    const int2 ap_hi = __ldg(ap_i2 + b * 4u + 2u + hp);
                    const int2 ar_lo = __ldg(ar_i2 + b * 4u + hp);
                    const int2 ar_hi = __ldg(ar_i2 + b * 4u + 2u + hp);
                    int32_t dp = __dp4a(static_cast<int32_t>(h1), ap_hi.y,
                                        __dp4a(static_cast<int32_t>(h0), ap_hi.x,
                                               __dp4a(static_cast<int32_t>(l1), ap_lo.y,
                                                      __dp4a(static_cast<int32_t>(l0), ap_lo.x, 0))));
                    int32_t dr = __dp4a(static_cast<int32_t>(h1), ar_hi.y,
                                        __dp4a(static_cast<int32_t>(h0), ar_hi.x,
                                               __dp4a(static_cast<int32_t>(l1), ar_lo.y,
                                                      __dp4a(static_cast<int32_t>(l0), ar_lo.x, 0))));
                    dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                    dr += __shfl_xor_sync(0xffffffffu, dr, 1);
                    if (hp == 0u)
                    {
                        const float ws = __half2float(__ushort_as_half(sc_cur));
                        acc_p = __fadd_rn(acc_p, device_native_quantised_contract::singleScaleBlock(dp, ws, __ldg(prim_scales + b)));
                        acc_r = __fadd_rn(acc_r, device_native_quantised_contract::singleScaleBlock(dr, ws, __ldg(res_scales + b)));
                    }
                    elem += n;
                }
                if (hp == 0u)
                {
                    const float logit = device_fp32_contract::add(acc_p, acc_r);
                    read_logits_out[col] = logit;
                    s_logits[br * 32u + ch_in_tile] = logit;
                }
                __syncthreads();

                if (warp == 0u)
                {
                    const unsigned c = tile32 * 32u + lane;
                    float sum = 0.0f;
#pragma unroll
                    for (unsigned b_idx = 0u; b_idx < 4u; ++b_idx)
                    {
                        const std::size_t idx = static_cast<std::size_t>(b_idx) * static_cast<unsigned>(hidden) + c;
                        sum = qwen4exp::branch_norm_native::appendReadBranch(
                            sum, s_logits[b_idx * 32u + lane], __ldg(hc_normalized + idx));
                    }
                    sum = __fmul_rn(sum, 0.25f);
                    if (mixed_out != nullptr)
                        mixed_out[c] = sum;
                    grouped_verifier::verifierQuantizeBlock32(
                        sum, ffn_codes + tile32 * 32u, ffn_scales + tile32, lane);
                }
                if (tile32 + static_cast<unsigned>(num_ctas) < ch_tiles32)
                    __syncthreads();
            }
        }

        /** @brief M=1 standalone IQ4_NL (cb=4) HC Up (used only when apply_ffn_norm == true). */
        __device__ __forceinline__ void m1HCUpIQ4NLOnly(
            const DeviceNativeQuantisedMatrixDesc &w,
            const int8_t *__restrict__ prim_codes,
            const float *__restrict__ prim_scales,
            const int8_t *__restrict__ res_codes,
            const float *__restrict__ res_scales,
            float *__restrict__ out,
            int cta_id,
            int num_ctas)
        {
            using namespace ::llaminar2::cuda_native_quantised;
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const unsigned half_lane = lane >> 1;
            const unsigned half_part = lane & 1u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const auto *w_u2 = reinterpret_cast<const uint2 *>(w.payload);
            const auto *ap_i2 = reinterpret_cast<const int2 *>(prim_codes);
            const auto *ar_i2 = reinterpret_cast<const int2 *>(res_codes);
            const unsigned total_warps = static_cast<unsigned>(num_ctas) * 8u;
            const unsigned g_warp = warp * static_cast<unsigned>(num_ctas) + static_cast<unsigned>(cta_id);
            const unsigned total_tiles16 = (n + 15u) >> 4;

            for (unsigned tile = g_warp; tile < total_tiles16; tile += total_warps)
            {
                const unsigned col = tile * 16u + half_lane;
                const bool valid_col = col < n;
                float acc_p = 0.0f;
                float acc_r = 0.0f;
                for (unsigned b = 0u; b < blocks; ++b)
                {
                    uint2 wu = make_uint2(0u, 0u);
                    float ws = 0.0f;
                    if (valid_col)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                        wu = grouped_verifier::ldGlobalCsU2(w_u2 + elem * 2u + half_part);
                        if (half_part == 0u)
                            ws = __half2float(__ushort_as_half(grouped_verifier::ldGlobalCsU16(w_scales + elem)));
                    }
                    uint32_t l0, h0, l1, h1;
                    nibble_lut_decode_word<4>(wu.x, l0, h0);
                    nibble_lut_decode_word<4>(wu.y, l1, h1);
                    const int2 ap_lo = __ldg(ap_i2 + b * 4u + half_part);
                    const int2 ap_hi = __ldg(ap_i2 + b * 4u + 2u + half_part);
                    const int2 ar_lo = __ldg(ar_i2 + b * 4u + half_part);
                    const int2 ar_hi = __ldg(ar_i2 + b * 4u + 2u + half_part);
                    int32_t dp = __dp4a(static_cast<int32_t>(h1), ap_hi.y,
                                        __dp4a(static_cast<int32_t>(h0), ap_hi.x,
                                               __dp4a(static_cast<int32_t>(l1), ap_lo.y,
                                                      __dp4a(static_cast<int32_t>(l0), ap_lo.x, 0))));
                    int32_t dr = __dp4a(static_cast<int32_t>(h1), ar_hi.y,
                                        __dp4a(static_cast<int32_t>(h0), ar_hi.x,
                                               __dp4a(static_cast<int32_t>(l1), ar_lo.y,
                                                      __dp4a(static_cast<int32_t>(l0), ar_lo.x, 0))));
                    dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                    dr += __shfl_xor_sync(0xffffffffu, dr, 1);
                    if (half_part == 0u && valid_col)
                    {
                        acc_p = __fadd_rn(acc_p, device_native_quantised_contract::singleScaleBlock(dp, ws, __ldg(prim_scales + b)));
                        acc_r = __fadd_rn(acc_r, device_native_quantised_contract::singleScaleBlock(dr, ws, __ldg(res_scales + b)));
                    }
                }
                if (half_part == 0u && valid_col)
                    out[col] = device_fp32_contract::add(acc_p, acc_r);
            }
        }

        /** @brief M=1 HC Read + FFN RMSNorm + Q8 + SharedGate (used only when apply_ffn_norm == true). */
        __device__ __forceinline__ void m1HCReadApplyFFNNormQ8(
            VerifierHCFFNM1Shared &sh,
            int hidden,
            const float *__restrict__ normalized_branches,
            const float *__restrict__ read_logits,
            float *__restrict__ mixed_out,
            const float *__restrict__ ffn_norm_gain,
            float ffn_eps,
            bool ffn_norm_subtract_one,
            float *__restrict__ ffn_normalized_out,
            int8_t *__restrict__ q8_codes_out,
            float *__restrict__ q8_scales_out,
            const float *__restrict__ shared_gate_vec,
            float *__restrict__ shared_gate_out)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const int blocks = hidden / 32;
            const bool use_smem_mixed = (hidden <= 2560);
            float sh_gate_acc = 0.0f;
            float sq_sum = 0.0f;
#pragma unroll 2
            for (int ch = static_cast<int>(tid); ch < hidden; ch += 256)
            {
                float sum = 0.0f;
#pragma unroll
                for (int br = 0; br < 4; ++br)
                {
                    const std::size_t idx = static_cast<std::size_t>(br) * hidden + ch;
                    sum = qwen4exp::branch_norm_native::appendReadBranch(sum, read_logits[idx], normalized_branches[idx]);
                }
                sum = __fmul_rn(sum, 0.25f);
                mixed_out[ch] = sum;
                if (use_smem_mixed) sh.hc_norm.post[ch] = sum;
                sq_sum = fmaf(sum, sum, sq_sum);
            }
            const float total_sq = qwen4exp::branch_norm_native::squareSum(sq_sum, sh.hc_norm.norm256);
            const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, hidden, ffn_eps);
            if (use_smem_mixed && (hidden & 127) == 0)
            {
                const auto *post4 = reinterpret_cast<const float4 *>(sh.hc_norm.post);
                const auto *gain4 = reinterpret_cast<const float4 *>(ffn_norm_gain);
                auto *out4 = ffn_normalized_out ? reinterpret_cast<float4 *>(ffn_normalized_out) : nullptr;
                const auto *sg4 = (shared_gate_vec && shared_gate_out)
                    ? reinterpret_cast<const float4 *>(shared_gate_vec) : nullptr;
                const int quads = hidden >> 2;
                for (int q = static_cast<int>(tid); q < quads; q += 256)
                {
                    const float4 mv = post4[q];
                    const float4 gv = gain4[q];
                    const float gx = ffn_norm_subtract_one ? (1.0f + gv.x) : gv.x;
                    const float gy = ffn_norm_subtract_one ? (1.0f + gv.y) : gv.y;
                    const float gz = ffn_norm_subtract_one ? (1.0f + gv.z) : gv.z;
                    const float gw = ffn_norm_subtract_one ? (1.0f + gv.w) : gv.w;
                    const float4 nv = make_float4(
                        qwen4exp::branch_norm_native::normalizedElement(mv.x, inv_rms, gx),
                        qwen4exp::branch_norm_native::normalizedElement(mv.y, inv_rms, gy),
                        qwen4exp::branch_norm_native::normalizedElement(mv.z, inv_rms, gz),
                        qwen4exp::branch_norm_native::normalizedElement(mv.w, inv_rms, gw));
                    if (out4 != nullptr) out4[q] = nv;
                    const std::size_t q_blk = static_cast<unsigned>(q >> 3);
                    grouped_verifier::verifierQuantizeQuad32(
                        nv, q8_codes_out + q_blk * 32u + (static_cast<unsigned>(q) & 7u) * 4u,
                        q8_scales_out + q_blk, tid & 7u);
                    if (sg4 != nullptr)
                    {
                        const float4 sv = sg4[q];
                        sh_gate_acc = fmaf(nv.x, sv.x, sh_gate_acc);
                        sh_gate_acc = fmaf(nv.y, sv.y, sh_gate_acc);
                        sh_gate_acc = fmaf(nv.z, sv.z, sh_gate_acc);
                        sh_gate_acc = fmaf(nv.w, sv.w, sh_gate_acc);
                    }
                }
            }
            else
            {
                for (int blk = static_cast<int>(warp); blk < blocks; blk += 8)
                {
                    const int ch = blk * 32 + static_cast<int>(lane);
                    const float g = ffn_norm_subtract_one ? (1.0f + ffn_norm_gain[ch]) : ffn_norm_gain[ch];
                    const float mv = use_smem_mixed ? sh.hc_norm.post[ch] : mixed_out[ch];
                    const float nval = qwen4exp::branch_norm_native::normalizedElement(mv, inv_rms, g);
                    if (ffn_normalized_out != nullptr) ffn_normalized_out[ch] = nval;
                    grouped_verifier::verifierQuantizeBlock32(
                        nval, q8_codes_out + static_cast<std::size_t>(blk) * 32u, q8_scales_out + blk, lane);
                    if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
                        sh_gate_acc = fmaf(nval, shared_gate_vec[ch], sh_gate_acc);
                }
            }
            __syncthreads();
            if (shared_gate_vec != nullptr && shared_gate_out != nullptr)
            {
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1)
                    sh_gate_acc = __fadd_rn(sh_gate_acc, __shfl_xor_sync(0xffffffffu, sh_gate_acc, mask));
                if (lane == 0u) sh.hc_norm.norm256[warp] = sh_gate_acc;
                __syncthreads();
                if (tid == 0u)
                {
                    float s = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) s = __fadd_rn(s, sh.hc_norm.norm256[w]);
                    shared_gate_out[0] = 1.0f / (1.0f + expf(-s));
                }
            }
        }

        /** @brief M=1 4-way weight-prefetched FP32/FP16/BF16 Router (0-ULP identical sequential fmaf order!). */
        __device__ __forceinline__ void m1FloatRouterWarp(
            const float *__restrict__ x_fp32,
            const void *__restrict__ w_ptr,
            std::uint8_t encoding_u8,
            float *__restrict__ out,
            int N,
            int K,
            int rtr_cta_id,
            int rtr_num_ctas)
        {
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const int total_warps = rtr_num_ctas * 8;
            const int g_warp = static_cast<int>(warp) * rtr_num_ctas + rtr_cta_id;
            const int k_vec4 = K >> 2;
            const float4 *xp = reinterpret_cast<const float4 *>(x_fp32);

            auto run_enc = [&](auto enc_tag) __attribute__((always_inline)) {
                constexpr std::uint8_t kEnc = enc_tag.value;
                auto load_wf = [&](std::size_t w_off, int kv) __attribute__((always_inline)) -> float4 {
                    if constexpr (kEnc == 3u)
                    {
                        const uint2 w2 = grouped_verifier::ldGlobalCsU2(
                            reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(w_ptr) + w_off) + kv);
                        return make_float4(
                            __uint_as_float((w2.x & 0xffffu) << 16), __uint_as_float(w2.x & 0xffff0000u),
                            __uint_as_float((w2.y & 0xffffu) << 16), __uint_as_float(w2.y & 0xffff0000u));
                    }
                    else if constexpr (kEnc == 2u)
                    {
                        const uint2 w2 = grouped_verifier::ldGlobalCsU2(
                            reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(w_ptr) + w_off) + kv);
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.x));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.y));
                        return make_float4(f0.x, f0.y, f1.x, f1.y);
                    }
                    else
                    {
                        const uint4 u = grouped_verifier::ldGlobalCsU4(
                            reinterpret_cast<const uint4 *>(static_cast<const float *>(w_ptr) + w_off) + kv);
                        return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                    }
                };
                if constexpr (kEnc == 2u)
                {
                    if ((K & 7) == 0)
                    {
                        const int k_vec8 = K >> 3;
                        auto acc_u4 = [&](float s, uint4 w4, int kv8) __attribute__((always_inline)) -> float {
                            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.x));
                            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.y));
                            const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.z));
                            const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&w4.w));
                            const float4 x0 = __ldg(xp + kv8 * 2);
                            const float4 x1 = __ldg(xp + kv8 * 2 + 1);
                            s = fmaf(x0.x, f0.x, s); s = fmaf(x0.y, f0.y, s); s = fmaf(x0.z, f1.x, s); s = fmaf(x0.w, f1.y, s);
                            s = fmaf(x1.x, f2.x, s); s = fmaf(x1.y, f2.y, s); s = fmaf(x1.z, f3.x, s); s = fmaf(x1.w, f3.y, s);
                            return s;
                        };
                        for (int col = g_warp; col < N; col += total_warps)
                        {
                            const auto *wp8 = reinterpret_cast<const uint4 *>(
                                static_cast<const uint16_t *>(w_ptr) + static_cast<std::size_t>(col) * K);
                            float s = 0.0f;
                            int kv8 = static_cast<int>(lane);
#pragma unroll 1
                            for (; kv8 + 96 < k_vec8; kv8 += 128)
                            {
                                // 4x uint4 (16B LDG.E.128, 512B/warp coalesced, 64B/lane in flight) -> matches FP16 DRAM MLP!
                                const uint4 w0 = grouped_verifier::ldGlobalCsU4(wp8 + kv8);
                                const uint4 w1 = grouped_verifier::ldGlobalCsU4(wp8 + kv8 + 32);
                                const uint4 w2 = grouped_verifier::ldGlobalCsU4(wp8 + kv8 + 64);
                                const uint4 w3 = grouped_verifier::ldGlobalCsU4(wp8 + kv8 + 96);
                                s = acc_u4(s, w0, kv8);
                                s = acc_u4(s, w1, kv8 + 32);
                                s = acc_u4(s, w2, kv8 + 64);
                                s = acc_u4(s, w3, kv8 + 96);
                            }
#pragma unroll 1
                            for (; kv8 < k_vec8; kv8 += 32)
                            {
                                const uint4 w0 = grouped_verifier::ldGlobalCsU4(wp8 + kv8);
                                s = acc_u4(s, w0, kv8);
                            }
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1)
                                s += __shfl_xor_sync(0xffffffffu, s, off);
                            if (lane == 0u)
                                out[col] = s;
                        }
                        return;
                    }
                }
                for (int col = g_warp; col < N; col += total_warps)
                {
                    const std::size_t w_off = static_cast<std::size_t>(col) * K;
                    float s = 0.0f;
                    int kv = static_cast<int>(lane);
#pragma unroll 1
                    for (; kv + 96 < k_vec4; kv += 128)
                    {
                        // 4x DRAM weight MLP (16 regs); x is 10 KB L1D-hot! Exact sequential fmaf order -> 0-ULP!
                        const float4 w0 = load_wf(w_off, kv);
                        const float4 w1 = load_wf(w_off, kv + 32);
                        const float4 w2 = load_wf(w_off, kv + 64);
                        const float4 w3 = load_wf(w_off, kv + 96);
                        {
                            const float4 x0 = __ldg(xp + kv);
                            s = fmaf(x0.x, w0.x, s); s = fmaf(x0.y, w0.y, s); s = fmaf(x0.z, w0.z, s); s = fmaf(x0.w, w0.w, s);
                        }
                        {
                            const float4 x1 = __ldg(xp + kv + 32);
                            s = fmaf(x1.x, w1.x, s); s = fmaf(x1.y, w1.y, s); s = fmaf(x1.z, w1.z, s); s = fmaf(x1.w, w1.w, s);
                        }
                        {
                            const float4 x2 = __ldg(xp + kv + 64);
                            s = fmaf(x2.x, w2.x, s); s = fmaf(x2.y, w2.y, s); s = fmaf(x2.z, w2.z, s); s = fmaf(x2.w, w2.w, s);
                        }
                        {
                            const float4 x3 = __ldg(xp + kv + 96);
                            s = fmaf(x3.x, w3.x, s); s = fmaf(x3.y, w3.y, s); s = fmaf(x3.z, w3.z, s); s = fmaf(x3.w, w3.w, s);
                        }
                    }
#pragma unroll 1
                    for (; kv < k_vec4; kv += 32)
                    {
                        const float4 w0 = load_wf(w_off, kv);
                        const float4 x0 = __ldg(xp + kv);
                        s = fmaf(x0.x, w0.x, s); s = fmaf(x0.y, w0.y, s); s = fmaf(x0.z, w0.z, s); s = fmaf(x0.w, w0.w, s);
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        s += __shfl_xor_sync(0xffffffffu, s, off);
                    if (lane == 0u)
                        out[col] = s;
                }
            };

            if (encoding_u8 == 3u) run_enc(std::integral_constant<std::uint8_t, 3u>{});
            else if (encoding_u8 == 2u) run_enc(std::integral_constant<std::uint8_t, 2u>{});
            else run_enc(std::integral_constant<std::uint8_t, 1u>{});
        }

        /**
         * @brief M=1 100%-coalesced Q8_0 16-col Tile (for Shared Gate/Up, 2 thr/col `512B` coalesced, 1 sync for kb<=48!).
         */
        __device__ __forceinline__ void m1Tile16Q8Coalesced(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned kb,
            unsigned bps,
            unsigned col_base16,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst,
            unsigned dst_row_base)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned half_lane = lane >> 1;
            const unsigned half_part = lane & 1u;
            const unsigned n = static_cast<unsigned>(w.n);
            if (col_base16 >= n) return;
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned col = col_base16 + half_lane;
            const bool valid_col = col < n;
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const auto *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
            const auto *a_i4 = reinterpret_cast<const int4 *>(act_codes);

            float out_acc = 0.0f;
#pragma unroll 1
            for (unsigned p_chunk = 0u; p_chunk < kb; p_chunk += 48u)
            {
                const unsigned lim = min(48u, kb - p_chunk);
#pragma unroll 1
                for (unsigned po = warp; po < lim; po += 8u)
                {
                    const unsigned b_begin = (p_chunk + po) * bps;
                    const unsigned b_end = min(blocks, b_begin + bps);
                    float a0 = 0.0f;
                    if (valid_col && b_begin < b_end)
                    {
#pragma unroll 1
                        for (unsigned b = b_begin; b < b_end; ++b)
                        {
                            const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                            const uint4 wu = grouped_verifier::ldGlobalCsU4(w_u4 + elem * 2u + half_part);
                            const float ws = (half_part == 0u) ? __half2float(__ushort_as_half(grouped_verifier::ldGlobalCsU16(w_scales + elem))) : 0.0f;
                            const int4 av = __ldg(a_i4 + b * 2u + half_part);
                            int32_t d = __dp4a(static_cast<int32_t>(wu.w), av.w,
                                               __dp4a(static_cast<int32_t>(wu.z), av.z,
                                                      __dp4a(static_cast<int32_t>(wu.y), av.y,
                                                             __dp4a(static_cast<int32_t>(wu.x), av.x, 0))));
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            if (half_part == 0u)
                                a0 = __fadd_rn(a0, device_native_quantised_contract::singleScaleBlock(d, ws, __ldg(act_scales + b)));
                        }
                        if (half_part == 0u)
                            sh.dp16.partials[po][half_lane] = a0;
                    }
                    else if (valid_col && half_part == 0u)
                    {
                        sh.dp16.partials[po][half_lane] = 0.0f;
                    }
                }
                __syncthreads();
                if (tid < 16u && (col_base16 + tid) < n)
                {
#pragma unroll 4
                    for (unsigned po = 0u; po < lim; ++po)
                        out_acc = __fadd_rn(out_acc, sh.dp16.partials[po][tid]);
                }
                if (p_chunk + 48u < kb)
                    __syncthreads();
            }
            if (tid < 16u && (col_base16 + tid) < n)
                dst[static_cast<std::size_t>(dst_row_base) * n + col_base16 + tid] = out_acc;
        }

        /**
         * @brief M=1 1-block pipelined streaming-load + SMEM-LUT 16-col engine for IQ2_XXS (15), IQ2_XS (14), IQ2_S (13).
         *
         * Overlaps block `b+1` streaming `ld.global.cs` payload & metadata loads with block `b` SMEM-LUT
         * decode + streaming 2-reg `dp4a` (saving 6 weight regs vs 8-word staging!) and caches superblock
         * `d` across consecutive blocks in the same 8-block superblock. Strict 0-ULP bit-identical!
         */
        template <uint8_t CodebookId>
        __device__ __forceinline__ void m1Tile16Iq2Pipelined(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned kb,
            unsigned bps,
            unsigned col_base16,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst,
            unsigned dst_row_base,
            const uint32_t *__restrict__ smem_iq2_lut)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
            static_assert(CodebookId == 13u || CodebookId == 14u || CodebookId == 15u);
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            namespace sb = ::llaminar2::native_quantised_superblock;
            constexpr auto kForm = grouped_verifier::verifierPrimaryMetadataForm<CodebookId>();
            constexpr bool kLowOnly = (CodebookId == 15u);
            constexpr unsigned kHighBits = (CodebookId == 13u) ? 2u : 1u;
            constexpr unsigned kPayloadBytes = kLowOnly ? 8u : 9u;
            constexpr uint32_t kPositive = 0x002b1908u;
            constexpr uint32_t kNegative = 0x00d5e7f8u;

            const unsigned tid = threadIdx.x;
            const unsigned hw = tid >> 4;
            const unsigned hl = tid & 15u;
            const unsigned n = static_cast<unsigned>(w.n);
            if (col_base16 >= n) return;
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned col = col_base16 + hl;
            const bool valid_col = col < n;
            const bool aligned4 = ((n & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w.payload) & 3u) == 0u);
            const auto meta_planes = metadataPlanes(w);

            struct PrefetchedIq2
            {
                uint32_t idx0;
                uint32_t sgn;
                uint32_t hi;
                uint32_t code;
                uint16_t sb_raw;
            };

            std::size_t cached_sb_idx = ~std::size_t{0};
            uint16_t cached_sb_raw = 0u;

            auto load_blk = [&](unsigned blk) __attribute__((always_inline)) -> PrefetchedIq2 {
                PrefetchedIq2 r{};
                const std::size_t elem = static_cast<std::size_t>(blk) * n + col;
                const uint8_t *payload = w.payload + elem * kPayloadBytes;
                if constexpr (kLowOnly)
                {
                    const uint2 v = grouped_verifier::ldGlobalCsU2(reinterpret_cast<const uint2 *>(payload));
                    r.idx0 = v.x;
                    r.sgn = v.y;
                    r.hi = 0u;
                    r.code = grouped_verifier::extractTopBits4(v.y);
                }
                else if (aligned4)
                {
                    const unsigned off = reinterpret_cast<uintptr_t>(payload) & 3u;
                    const uint32_t *w32 = reinterpret_cast<const uint32_t *>(payload - off);
                    const unsigned sh8 = off << 3;
                    const uint32_t w0 = grouped_verifier::ldGlobalCsU32(w32);
                    const uint32_t w1 = grouped_verifier::ldGlobalCsU32(w32 + 1);
                    const uint32_t w2 = grouped_verifier::ldGlobalCsU32(w32 + 2);
                    r.idx0 = __funnelshift_r(w0, w1, sh8);
                    r.hi = (w1 >> sh8) & 0xffu;
                    r.sgn = __funnelshift_rc(w1, w2, sh8 + 8u);
                    if constexpr (CodebookId == 14u)
                        r.code = grouped_verifier::extractTopBits4(r.sgn) | ((r.hi >> 4) << 4);
                }
                else
                {
                    r.idx0 = uint32_t{payload[0]} | (uint32_t{payload[1]} << 8) |
                             (uint32_t{payload[2]} << 16) | (uint32_t{payload[3]} << 24);
                    r.hi = payload[4];
                    r.sgn = uint32_t{payload[5]} | (uint32_t{payload[6]} << 8) |
                            (uint32_t{payload[7]} << 16) | (uint32_t{payload[8]} << 24);
                    if constexpr (CodebookId == 14u)
                        r.code = grouped_verifier::extractTopBits4(r.sgn) | ((r.hi >> 4) << 4);
                }
                const auto addr = blockMajorAddress(meta_planes, blk, col, n);
                if constexpr (CodebookId == 13u && kForm == NativeQuantisedMetadataReadForm::CodedByteAligned)
                {
                    using Element = std::conditional_t<sb::superblockCodePlaneBits(CodebookId) == 16u, std::uint16_t, std::uint8_t>;
                    if constexpr (sizeof(Element) == 2u)
                        r.code = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(static_cast<const void *>(meta_planes.primary)) + addr.linear);
                    else
                        r.code = static_cast<const uint8_t *>(static_cast<const void *>(meta_planes.primary))[addr.linear];
                }
                if (addr.superblock != cached_sb_idx)
                {
                    cached_sb_idx = addr.superblock;
                    cached_sb_raw = sb::loadSuperblock<CodebookId>(meta_planes.secondary, addr.superblock);
                }
                r.sb_raw = cached_sb_raw;
                return r;
            };

            float out_acc = 0.0f;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
            {
                const unsigned chunk = min(16u, kb - p_base);
                float a0 = 0.0f;
                if (hw < chunk && valid_col)
                {
                    const unsigned b_begin = (p_base + hw) * bps;
                    const unsigned b_end = min(blocks, b_begin + bps);
                    if (b_begin < b_end)
                    {
                        PrefetchedIq2 cur = load_blk(b_begin);
#pragma unroll 1
                        for (unsigned b = b_begin; b < b_end; ++b)
                        {
                            PrefetchedIq2 nxt{};
                            if (b + 1u < b_end)
                                nxt = load_blk(b + 1u);

                            uint32_t signs = cur.sgn;
                            if constexpr (CodebookId == 15u || CodebookId == 14u)
                            {
                                const uint32_t low = signs & 0x7f7f7f7fu;
                                uint32_t p = low ^ (low >> 4);
                                p ^= (p >> 2);
                                p ^= (p >> 1);
                                signs = low | ((p & 0x01010101u) << 7);
                            }

                            const int4 *a4 = reinterpret_cast<const int4 *>(act_codes + b * 32u);
                            int32_t dot_lo = 0;
                            {
                                const int4 al = __ldg(a4);
                                uint32_t idx0 = cur.idx0 & 0xffu;
                                if constexpr (!kLowOnly) idx0 |= (cur.hi & ((1u << kHighBits) - 1u)) << 8;
                                const uint32_t sel0 = smem_iq2_lut[idx0] | verifier_iq2_sign_selectors(signs & 0xffu);
                                dot_lo = __dp4a(static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel0)), al.x, 0);
                                dot_lo = __dp4a(static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel0 >> 16)), al.y, dot_lo);

                                uint32_t idx1 = (cur.idx0 >> 8) & 0xffu;
                                if constexpr (!kLowOnly) idx1 |= ((cur.hi >> kHighBits) & ((1u << kHighBits) - 1u)) << 8;
                                const uint32_t sel1 = smem_iq2_lut[idx1] | verifier_iq2_sign_selectors((signs >> 8) & 0xffu);
                                dot_lo = __dp4a(static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel1)), al.z, dot_lo);
                                dot_lo = __dp4a(static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel1 >> 16)), al.w, dot_lo);
                            }
                            int32_t dot_hi = 0;
                            {
                                const int4 ah = __ldg(a4 + 1);
                                uint32_t idx2 = (cur.idx0 >> 16) & 0xffu;
                                if constexpr (!kLowOnly) idx2 |= ((cur.hi >> (2u * kHighBits)) & ((1u << kHighBits) - 1u)) << 8;
                                const uint32_t sel2 = smem_iq2_lut[idx2] | verifier_iq2_sign_selectors((signs >> 16) & 0xffu);
                                dot_hi = __dp4a(static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel2)), ah.x, 0);
                                dot_hi = __dp4a(static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel2 >> 16)), ah.y, dot_hi);

                                uint32_t idx3 = (cur.idx0 >> 24) & 0xffu;
                                if constexpr (!kLowOnly) idx3 |= ((cur.hi >> (3u * kHighBits)) & ((1u << kHighBits) - 1u)) << 8;
                                const uint32_t sel3 = smem_iq2_lut[idx3] | verifier_iq2_sign_selectors((signs >> 24) & 0xffu);
                                dot_hi = __dp4a(static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel3)), ah.z, dot_hi);
                                dot_hi = __dp4a(static_cast<int32_t>(__byte_perm(kPositive, kNegative, sel3 >> 16)), ah.w, dot_hi);
                            }

                            const StagedBlockMetadata meta = sb::decodeSuperblockMetadata<CodebookId>(cur.code, cur.sb_raw);
                            const grouped_verifier::DecodedVerifierBlockScale ws =
                                grouped_verifier::decodeBlockScaleOnce<CodebookId>(meta.primary, meta.secondary, meta.emin, 0u);
                            a0 = __fadd_rn(a0, grouped_verifier::evalReducedTermsPreDecoded<CodebookId>(
                                dot_lo, dot_hi, __ldg(act_scales + b), ws, 0, 0, 0, 0));
                            cur = nxt;
                        }
                    }
                }
                if (hw < chunk)
                    sh.dp16.partials[hw][hl] = a0;
                __syncthreads();
                if (hw == 0u && valid_col)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 16u; ++po)
                        if (po < chunk) out_acc = __fadd_rn(out_acc, sh.dp16.partials[po][hl]);
                }
                if (p_base + 16u < kb)
                    __syncthreads();
            }
            if (hw == 0u && valid_col)
                dst[static_cast<std::size_t>(dst_row_base) * n + col] = out_acc;
#else
            m1Tile16Fast<CodebookId, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base, smem_iq2_lut);
#endif
        }

        /** @brief M=1 16-col hoisted-metadata DP4A engine (zero SMEM act staging, <= 48 regs!). */
        template <uint8_t CodebookId, bool PrimaryOnly = true, bool CacheQ6Sb = false>
        __device__ __forceinline__ void m1Tile16Fast(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned kb,
            unsigned bps,
            unsigned col_base16,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst,
            unsigned dst_row_base,
            const uint32_t *__restrict__ smem_iq2_lut = nullptr)
        {
            const unsigned tid = threadIdx.x;
            const unsigned hw = tid >> 4;
            const unsigned hl = tid & 15u;
            const unsigned n = static_cast<unsigned>(w.n);
            if (col_base16 >= n) return;
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned col = col_base16 + hl;
            const bool valid_col = col < n;

            grouped_verifier::withVerifierMetadataForm<CodebookId, PrimaryOnly>(
                ::llaminar2::native_quantised_scale::metadataPlanes(w), [&](auto form_tag) __attribute__((always_inline)) {
                constexpr auto kForm = form_tag.value;
                float out_acc = 0.0f;
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
                {
                    const unsigned chunk = min(16u, kb - p_base);
                    float a0 = 0.0f;
                    if (hw < chunk && valid_col)
                    {
                        const unsigned b_begin = (p_base + hw) * bps;
                        const unsigned b_end = min(blocks, b_begin + bps);
                        const auto mp = ::llaminar2::native_quantised_scale::metadataPlanes(w);
                        constexpr bool kCacheSbM1 =
                            (CodebookId == 5u || CodebookId == 7u ||
                             (CodebookId == 8u && CacheQ6Sb) ||
                             CodebookId == 12u || CodebookId == 16u || CodebookId == 17u || CodebookId == 24u);
                        std::size_t cached_sb_idx = ~std::size_t{0};
                        uint32_t cached_sb_raw = 0u;
                        (void)cached_sb_idx; (void)cached_sb_raw;
#pragma unroll 1
                        for (unsigned b = b_begin; b < b_end; ++b)
                        {
                            int32_t ww[8];
                            grouped_verifier::DecodedVerifierBlockScale ws;
                            if constexpr (kCacheSbM1)
                            {
                                grouped_verifier::decodeSingleColBlockWordsAs<CodebookId, kForm>(
                                    w, mp, b, col, ww, ws, smem_iq2_lut, &cached_sb_idx, &cached_sb_raw);
                            }
                            else
                            {
                                grouped_verifier::decodeSingleColBlockWordsAs<CodebookId, kForm>(
                                    w, mp, b, col, ww, ws, smem_iq2_lut);
                            }
                            a0 = __fadd_rn(a0, grouped_verifier::evalDirectBlockContribution<CodebookId>(
                                ww, act_codes + b * 32u, __ldg(act_scales + b), ws));
                        }
                    }
                    if (hw < chunk)
                        sh.dp16.partials[hw][hl] = a0;
                    __syncthreads();
                    if (hw == 0u && valid_col)
                    {
#pragma unroll
                        for (unsigned po = 0u; po < 16u; ++po)
                            if (po < chunk) out_acc = __fadd_rn(out_acc, sh.dp16.partials[po][hl]);
                    }
                    if (p_base + 16u < kb)
                        __syncthreads();
                }
                if (hw == 0u && valid_col)
                    dst[static_cast<std::size_t>(dst_row_base) * n + col] = out_acc;
            });
        }

        /** @brief M=1 16-col shard-pruned fallback (zero SMEM act staging, handles non-primary metadata & secondary codebooks). */
        template <PrefillHCFFNCodebookShard Shard>
        __device__ __forceinline__ void m1Tile16Fallback(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned kb,
            unsigned bps,
            unsigned col_base16,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst,
            unsigned dst_row_base)
        {
            constexpr bool kAllowSums = detail::shardNeedsActSums<Shard>();
            const unsigned tid = threadIdx.x;
            const unsigned hw = tid >> 4;
            const unsigned hl = tid & 15u;
            const unsigned n = static_cast<unsigned>(w.n);
            if (col_base16 >= n) return;
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned col = col_base16 + hl;
            const bool valid_col = col < n;
            float out_acc = 0.0f;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 16u)
            {
                const unsigned chunk = min(16u, kb - p_base);
                float a0 = 0.0f;
                if (hw < chunk && valid_col)
                {
                    const unsigned b_begin = (p_base + hw) * bps;
                    const unsigned b_end = min(blocks, b_begin + bps);
#pragma unroll 1
                    for (unsigned b = b_begin; b < b_end; ++b)
                    {
                        int32_t ww[8];
                        grouped_verifier::DecodedVerifierBlockScale ws;
                        const uint8_t mode = detail::dispatchDecodeSingleCol<Shard, false>(w, b, col, ww, ws);
                        a0 = __fadd_rn(a0, grouped_verifier::evalDirectBlockByMode<kAllowSums>(
                            mode, ww, act_codes + b * 32u, __ldg(act_scales + b), ws));
                    }
                }
                if (hw < chunk)
                    sh.dp16.partials[hw][hl] = a0;
                __syncthreads();
                if (hw == 0u && valid_col)
                {
#pragma unroll
                    for (unsigned po = 0u; po < 16u; ++po)
                        if (po < chunk) out_acc = __fadd_rn(out_acc, sh.dp16.partials[po][hl]);
                }
                if (p_base + 16u < kb)
                    __syncthreads();
            }
            if (hw == 0u && valid_col)
                dst[static_cast<std::size_t>(dst_row_base) * n + col] = out_acc;
        }

        /** @brief M=1 Gate/Up 16-col shard dispatcher (includes coalesced Q8_0 + SMEM-LUT IQ2_XXS/XS/S in ShardIQ2!). */
        template <PrefillHCFFNCodebookShard Shard, bool Routed>
        __device__ __forceinline__ void m1DispatchTile16(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned kb,
            unsigned bps,
            unsigned col_base16,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst,
            unsigned dst_row_base,
            unsigned iq2_lut_mode = 0u)
        {
            if constexpr (!Routed)
            {
                if (w.codebook_id == 19u)
                {
                    m1Tile16Q8Coalesced(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                    return;
                }
                if constexpr (Shard != PrefillHCFFNCodebookShard::ShardQ45a &&
                              Shard != PrefillHCFFNCodebookShard::ShardQ45b)
                {
                    if (w.codebook_id == 8u && grouped_verifier::verifierUsesPrimaryMetadataForm<8>(w))
                    {
                        m1Tile16Fast<8, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                }
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if (w.codebook_id == 4u)
                    {
                        m1Tile16Fast<4, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                }
                m1Tile16Fallback<Shard>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
            }
            else
            {
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
                {
                    if (w.codebook_id == 15u && grouped_verifier::verifierUsesPrimaryMetadataForm<15>(w))
                    {
                        m1Tile16Iq2Pipelined<15>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base, sh.dp16.iq2_xxs_lut);
                        return;
                    }
                    if (w.codebook_id == 14u && grouped_verifier::verifierUsesPrimaryMetadataForm<14>(w))
                    {
                        m1Tile16Iq2Pipelined<14>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base, sh.dp16.iq2_xs_lut);
                        return;
                    }
                    if (w.codebook_id == 13u && grouped_verifier::verifierUsesPrimaryMetadataForm<13>(w))
                    {
                        m1Tile16Iq2Pipelined<13>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base, sh.dp16.iq2_s_lut);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
                {
                    if (w.codebook_id == 13u && grouped_verifier::verifierUsesPrimaryMetadataForm<13>(w))
                    {
                        m1Tile16Iq2Pipelined<13>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base, sh.dp16.iq2_s_lut);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ1)
                {
                    if (w.codebook_id == 16u && grouped_verifier::verifierUsesPrimaryMetadataForm<16>(w))
                    {
                        m1Tile16Fast<16, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                    if (w.codebook_id == 17u && grouped_verifier::verifierUsesPrimaryMetadataForm<17>(w))
                    {
                        m1Tile16Fast<17, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
                {
                    if (w.codebook_id == 5u && grouped_verifier::verifierUsesPrimaryMetadataForm<5>(w))
                    {
                        m1Tile16Fast<5, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                {
                    if (w.codebook_id == 7u)
                    {
                        m1Tile16Fast<7, false>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                    if (w.codebook_id == 19u)
                    {
                        m1Tile16Q8Coalesced(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
                {
                    if (w.codebook_id == 12u && grouped_verifier::verifierUsesPrimaryMetadataForm<12>(w))
                    {
                        m1Tile16Fast<12, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base, sh.dp16.iq2_xxs_lut);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
                {
                    if (w.codebook_id == 24u)
                    {
                        m1Tile16Fast<24, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                {
                    if (w.codebook_id == 8u && grouped_verifier::verifierUsesPrimaryMetadataForm<8>(w))
                    {
                        m1Tile16Fast<8, true, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if (w.codebook_id == 13u && grouped_verifier::verifierUsesPrimaryMetadataForm<13>(w))
                    {
                        m1Tile16Iq2Pipelined<13>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base, sh.dp16.iq2_s_lut);
                        return;
                    }
                    if (w.codebook_id == 12u && grouped_verifier::verifierUsesPrimaryMetadataForm<12>(w))
                    {
                        m1Tile16Fast<12, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base, sh.dp16.iq2_xxs_lut);
                        return;
                    }
                    if (w.codebook_id == 4u)
                    {
                        m1Tile16Fast<4, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                {
                    if (w.codebook_id == 0u)
                    {
                        m1Tile16Fast<0, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                    if (w.codebook_id == 5u && grouped_verifier::verifierUsesPrimaryMetadataForm<5>(w))
                    {
                        m1Tile16Fast<5, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                    if (w.codebook_id == 6u)
                    {
                        m1Tile16Fast<6, true>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
                        return;
                    }
                }
                m1Tile16Fallback<Shard>(w, kb, bps, col_base16, act_codes, act_scales, sh, dst, dst_row_base);
            }
        }

        /**
         * @brief M=1 40-CTA 64-col Q8_0 Shared Down (`4` thr/col `256B`-coalesced + 1-blk prefetch, fits 40 idle CTAs of P3b!).
         */
        __device__ __forceinline__ void m1SharedQ8Down64FromF32(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base64,
            const float *__restrict__ sh_gate_f32,
            const float *__restrict__ sh_up_f32,
            float *__restrict__ dst_out,
            VerifierHCFFNM1Shared &sh)
        {
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            for (unsigned bi = warp; bi < blocks; bi += 8u)
            {
                const unsigned off = bi * 32u + lane;
                const float g = __ldg(sh_gate_f32 + off);
                const float u = __ldg(sh_up_f32 + off);
                const float y = (g / (1.0f + expf(-g))) * u;
                grouped_verifier::verifierQuantizeBlock32(y, sh.dn1.codes + bi * 32u, &sh.dn1.scales[bi], lane);
            }
            __syncthreads();

            const unsigned n = static_cast<unsigned>(w.n);
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const auto *w_u2 = reinterpret_cast<const uint2 *>(w.payload);
            const auto *a_u2 = reinterpret_cast<const uint2 *>(sh.dn1.codes);
            const unsigned col_l = lane >> 2;
            const unsigned q4 = lane & 3u;
            const unsigned col = col_base64 + warp * 8u + col_l;
            const bool valid_col = col < n;

            float s0 = 0.0f;
            if (blocks > 0u && valid_col)
            {
                std::size_t elem = static_cast<std::size_t>(col);
                uint2 w_cur = grouped_verifier::ldGlobalCsU2(w_u2 + elem * 4u + q4);
                uint16_t sc_cur = (q4 == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                for (unsigned b = 0u; b < blocks; ++b)
                {
                    uint2 w_nxt{};
                    uint16_t sc_nxt = 0u;
                    if (b + 1u < blocks)
                    {
                        const std::size_t e_nxt = elem + n;
                        w_nxt = grouped_verifier::ldGlobalCsU2(w_u2 + e_nxt * 4u + q4);
                        if (q4 == 0u)
                            sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                    }
                    const uint2 av = a_u2[b * 4u + q4];
                    int32_t d = __dp4a(static_cast<int32_t>(w_cur.y), static_cast<int32_t>(av.y),
                                       __dp4a(static_cast<int32_t>(w_cur.x), static_cast<int32_t>(av.x), 0));
                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                    d += __shfl_xor_sync(0xffffffffu, d, 2);
                    if (q4 == 0u)
                    {
                        const float ws = __half2float(__ushort_as_half(sc_cur));
                        s0 = __fadd_rn(s0, device_native_quantised_contract::singleScaleBlock(d, ws, sh.dn1.scales[b]));
                    }
                    elem += n;
                    w_cur = w_nxt;
                    sc_cur = sc_nxt;
                }
                if (q4 == 0u)
                    dst_out[col] = s0;
            }
            __syncthreads();
        }

        /**
         * @brief M=1 200-CTA 128-col Q2_0 Routed Down (`2` thr/col `128B`-coalesced + 1-blk prefetch, 0-ULP!).
         *
         * Doubles active CTAs from 100 -> 200 (2.5 CTAs/SM, 1.000 wave on 320 CTAs!), halves unpack+dp4a work
         * per thread (`4` dp4a vs `8`), and streams 128B contiguous cache lines per warp with 1-block-ahead prefetch!
         */
        __device__ __forceinline__ void m1DirectDownQ2_0_128(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base128,
            const float *__restrict__ g_f32,
            const float *__restrict__ u_f32,
            unsigned row_base,
            int inter_dim,
            VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst_row_out,
            bool fence_out = false)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const std::size_t r_off = static_cast<std::size_t>(row_base) * static_cast<unsigned>(inter_dim);

            for (unsigned b = warp; b < blocks; b += 8u)
            {
                const float g = __ldg(g_f32 + r_off + b * 32u + lane);
                const float u = __ldg(u_f32 + r_off + b * 32u + lane);
                const float y = (g / (1.0f + expf(-g))) * u;
                grouped_verifier::verifierQuantizeBlock32(y, sh.dn1.codes + b * 32u, &sh.dn1.scales[b], lane);
            }
            __syncthreads();

            const unsigned half_lane = lane >> 1;
            const unsigned half = lane & 1u;
            const unsigned col = col_base128 + warp * 16u + half_lane;
            const auto *w_u32 = reinterpret_cast<const uint32_t *>(w.payload);
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const auto *a_i4 = reinterpret_cast<const int4 *>(sh.dn1.codes);

            if (col < n && blocks > 0u)
            {
                std::size_t elem = static_cast<std::size_t>(col);
                uint32_t w_cur = grouped_verifier::ldGlobalCsU32(w_u32 + elem * 2u + half);
                uint16_t sc_cur = (half == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
                float a0 = 0.0f;
#pragma unroll 1
                for (unsigned b = 0u; b < blocks; ++b)
                {
                    uint32_t w_nxt = 0u;
                    uint16_t sc_nxt = 0u;
                    if (b + 1u < blocks)
                    {
                        const std::size_t e_nxt = elem + n;
                        w_nxt = grouped_verifier::ldGlobalCsU32(w_u32 + e_nxt * 2u + half);
                        if (half == 0u)
                            sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                    }
                    const auto expand_q2_0 = [](uint32_t byte) __attribute__((always_inline)) {
                        const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                        const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                        return static_cast<int32_t>(__byte_perm(0x020100ffu, 0u, sel));
                    };
                    const int4 av = a_i4[b * 2u + half];
                    int32_t d = __dp4a(expand_q2_0(w_cur & 0xffu), av.x, 0);
                    d = __dp4a(expand_q2_0((w_cur >> 8) & 0xffu), av.y, d);
                    d = __dp4a(expand_q2_0((w_cur >> 16) & 0xffu), av.z, d);
                    d = __dp4a(expand_q2_0((w_cur >> 24) & 0xffu), av.w, d);
                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                    if (half == 0u)
                    {
                        const float ws = __half2float(__ushort_as_half(sc_cur));
                        a0 = __fadd_rn(a0, device_native_quantised_contract::singleScaleBlock(d, ws, sh.dn1.scales[b]));
                    }
                    elem += n;
                    w_cur = w_nxt;
                    sc_cur = sc_nxt;
                }
                if (half == 0u)
                {
                    dst_row_out[col] = a0;
                }
            }
            // CTA __syncthreads() followed by tid==0 GPU-scope atom.acq_rel.gpu (in caller) cumulatively
            // releases all 128 global stores without 128 per-thread membar.gl stalls!
            (void)fence_out;
            __syncthreads();
        }

        /**
         * @brief M=1 200-CTA 128-col coalesced pipelined Large-Quant & Q4_0 Routed/Shared Down (`2` thr/col, 0-ULP!).
         *
         * Supports `Q4_0 (0)`, `IQ4_NL (4)`, `Q4_K (5)`, `Q5_0 (6)`, `Q5_K/Q5_1 (7, PrimaryOnly=false)`,
         * `Q6_K (8)`, and `Q8_0 (19)`. Pipelines `ld.global.cs` weight loads 1-block-ahead on `Q8_0`,
         * `Q5_1 PerBlock`, `Q4_0`, and `Q6_K`, and caches superblock metadata on `Q4_K`, `Q5_K`, `Q6_K`.
         */
        template <uint8_t CB, bool PrimaryOnly = true>
        __device__ __forceinline__ void m1DirectDownCoalesced128(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base128,
            const float *__restrict__ g_f32,
            const float *__restrict__ u_f32,
            unsigned row_base,
            int inter_dim,
            VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst_row_out,
            bool fence_out = false)
        {
            static_assert(CB == 0u || CB == 4u || CB == 5u || CB == 6u || CB == 7u || CB == 8u || CB == 19u);
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            using Traits = CodebookTraits<CB>;
            constexpr bool kNeedsSums = Traits::is_asymmetric;

            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const std::size_t r_off = static_cast<std::size_t>(row_base) * static_cast<unsigned>(inter_dim);

            for (unsigned b = warp; b < blocks; b += 8u)
            {
                const float g = __ldg(g_f32 + r_off + b * 32u + lane);
                const float u = __ldg(u_f32 + r_off + b * 32u + lane);
                const float y = (g / (1.0f + expf(-g))) * u;
                int8_t *dst_c = sh.dn1.codes + b * 32u;
                grouped_verifier::verifierQuantizeBlock32(y, dst_c, &sh.dn1.scales[b], lane);
                if constexpr (kNeedsSums)
                {
                    __syncwarp();
                    if (lane == 0u)
                    {
                        const int4 *a4 = reinterpret_cast<const int4 *>(dst_c);
                        const int4 lo = a4[0], hi = a4[1];
                        sh.dn1.s0[b] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                        sh.dn1.s1[b] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                        sh.dn1.s2[b] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                        sh.dn1.s3[b] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                    }
                }
            }
            __syncthreads();

            const unsigned half_lane = lane >> 1;
            const unsigned half = lane & 1u;
            const unsigned col = col_base128 + warp * 16u + half_lane;
            const bool valid_col = (col < n);
            const auto *a_i4 = reinterpret_cast<const int4 *>(sh.dn1.codes);

            grouped_verifier::withVerifierMetadataForm<CB, PrimaryOnly>(metadataPlanes(w), [&](auto form_tag) __attribute__((always_inline)) {
                constexpr auto kForm = form_tag.value;
                float a0 = 0.0f;
                if constexpr (CB == 19u)
                {
                    if (blocks > 0u && valid_col)
                    {
                        const auto *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
                        const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                        std::size_t elem = static_cast<std::size_t>(col);
                        uint4 w_cur = grouped_verifier::ldGlobalCsU4(w_u4 + elem * 2u + half);
                        uint16_t sc_cur = (half == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint4 w_nxt{};
                            uint16_t sc_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const std::size_t e_nxt = elem + n;
                                w_nxt = grouped_verifier::ldGlobalCsU4(w_u4 + e_nxt * 2u + half);
                                if (half == 0u)
                                    sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                            }
                            const int4 av = a_i4[b * 2u + half];
                            int32_t d = __dp4a(static_cast<int32_t>(w_cur.w), av.w,
                                               __dp4a(static_cast<int32_t>(w_cur.z), av.z,
                                                      __dp4a(static_cast<int32_t>(w_cur.y), av.y,
                                                             __dp4a(static_cast<int32_t>(w_cur.x), av.x, 0))));
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            if (half == 0u)
                            {
                                const float ws = __half2float(__ushort_as_half(sc_cur));
                                a0 = __fadd_rn(a0, device_native_quantised_contract::singleScaleBlock(d, ws, sh.dn1.scales[b]));
                            }
                            elem += n;
                            w_cur = w_nxt;
                            sc_cur = sc_nxt;
                        }
                    }
                }
                else if constexpr (CB == 0u)
                {
                    if (blocks > 0u && valid_col)
                    {
                        const auto *w_u2 = reinterpret_cast<const uint2 *>(w.payload);
                        const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                        const auto *a_i2 = reinterpret_cast<const int2 *>(sh.dn1.codes);
                        std::size_t elem = static_cast<std::size_t>(col);
                        uint2 w_cur = grouped_verifier::ldGlobalCsU2(w_u2 + elem * 2u + half);
                        uint16_t sc_cur = (half == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint2 w_nxt{};
                            uint16_t sc_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const std::size_t e_nxt = elem + n;
                                w_nxt = grouped_verifier::ldGlobalCsU2(w_u2 + e_nxt * 2u + half);
                                if (half == 0u)
                                    sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                            }
                            const uint32_t l0 = (((w_cur.x & 0x0F0F0F0Fu) ^ 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                            const uint32_t h0 = ((((w_cur.x >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                            const uint32_t l1 = (((w_cur.y & 0x0F0F0F0Fu) ^ 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                            const uint32_t h1 = ((((w_cur.y >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                            const int2 av_lo = a_i2[b * 4u + half];
                            const int2 av_hi = a_i2[b * 4u + 2u + half];
                            int32_t dl = __dp4a(static_cast<int32_t>(h1), av_hi.y,
                                                __dp4a(static_cast<int32_t>(h0), av_hi.x,
                                                       __dp4a(static_cast<int32_t>(l1), av_lo.y,
                                                              __dp4a(static_cast<int32_t>(l0), av_lo.x, 0))));
                            dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                            if (half == 0u)
                            {
                                const float ws = __half2float(__ushort_as_half(sc_cur));
                                a0 = __fadd_rn(a0, device_native_quantised_contract::singleScaleBlock(dl, ws, sh.dn1.scales[b]));
                            }
                            elem += n;
                            w_cur = w_nxt;
                            sc_cur = sc_nxt;
                        }
                    }
                }
                else if constexpr (CB == 7u && kForm == NativeQuantisedMetadataReadForm::PerBlock)
                {
                    if (blocks > 0u && valid_col)
                    {
                        const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                        const auto *w_mins   = static_cast<const uint16_t *>(w.mins);
                        const auto *a_i2     = reinterpret_cast<const int2 *>(sh.dn1.codes);
                        std::size_t elem = static_cast<std::size_t>(col);
                        const uint32_t *p32_0 = reinterpret_cast<const uint32_t *>(w.payload + elem * 20u);
                        uint32_t ql0_cur = grouped_verifier::ldGlobalCsU32(p32_0 + half * 2u);
                        uint32_t ql1_cur = grouped_verifier::ldGlobalCsU32(p32_0 + half * 2u + 1u);
                        uint32_t qh_cur  = (half == 0u) ? grouped_verifier::ldGlobalCsU32(p32_0 + 4) : 0u;
                        uint32_t sm_cur  = 0u;
                        if (half == 0u)
                        {
                            const uint32_t sc0 = grouped_verifier::ldGlobalCsU16(w_scales + elem);
                            const uint32_t mn0 = (w_mins != nullptr) ? grouped_verifier::ldGlobalCsU16(w_mins + elem) : 0u;
                            sm_cur = sc0 | (mn0 << 16);
                        }
                        const unsigned g0 = half * 2u;
                        const unsigned g1 = g0 + 1u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint32_t ql0_nxt = 0u, ql1_nxt = 0u, qh_nxt = 0u, sm_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const std::size_t e_nxt = elem + n;
                                const uint32_t *p32_n = reinterpret_cast<const uint32_t *>(w.payload + e_nxt * 20u);
                                ql0_nxt = grouped_verifier::ldGlobalCsU32(p32_n + half * 2u);
                                ql1_nxt = grouped_verifier::ldGlobalCsU32(p32_n + half * 2u + 1u);
                                if (half == 0u)
                                {
                                    qh_nxt = grouped_verifier::ldGlobalCsU32(p32_n + 4);
                                    const uint32_t scn = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                                    const uint32_t mnn = (w_mins != nullptr) ? grouped_verifier::ldGlobalCsU16(w_mins + e_nxt) : 0u;
                                    sm_nxt = scn | (mnn << 16);
                                }
                            }
                            const uint32_t qh = __shfl_sync(0xffffffffu, qh_cur, lane & ~1u);
                            const uint32_t l0 = (ql0_cur & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g0 * 4u)) & 0xFu);
                            const uint32_t h0 = ((ql0_cur >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g0 * 4u + 16u)) & 0xFu);
                            const uint32_t l1 = (ql1_cur & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g1 * 4u)) & 0xFu);
                            const uint32_t h1 = ((ql1_cur >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g1 * 4u + 16u)) & 0xFu);
                            const int2 av_lo = a_i2[b * 4u + half];
                            const int2 av_hi = a_i2[b * 4u + 2u + half];
                            int32_t dl = __dp4a(static_cast<int32_t>(h1), av_hi.y,
                                                __dp4a(static_cast<int32_t>(h0), av_hi.x,
                                                       __dp4a(static_cast<int32_t>(l1), av_lo.y,
                                                              __dp4a(static_cast<int32_t>(l0), av_lo.x, 0))));
                            dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                            if (half == 0u)
                            {
                                const auto ws = grouped_verifier::decodeBlockScaleOnce<7>(
                                    static_cast<uint16_t>(sm_cur & 0xFFFFu),
                                    static_cast<uint16_t>(sm_cur >> 16), 0u, uint16_t{0});
                                a0 = __fadd_rn(a0, grouped_verifier::evalReducedTermsPreDecoded<7>(
                                    dl, 0, sh.dn1.scales[b], ws,
                                    static_cast<int32_t>(sh.dn1.s0[b]),
                                    static_cast<int32_t>(sh.dn1.s1[b]),
                                    static_cast<int32_t>(sh.dn1.s2[b]),
                                    static_cast<int32_t>(sh.dn1.s3[b])));
                            }
                            elem += n;
                            ql0_cur = ql0_nxt;
                            ql1_cur = ql1_nxt;
                            qh_cur  = qh_nxt;
                            sm_cur  = sm_nxt;
                        }
                    }
                }
                else
                {
                    const auto *a_i2 = reinterpret_cast<const int2 *>(sh.dn1.codes);
                    std::size_t cached_sb_idx = ~std::size_t{0};
                    uint32_t cached_sb_raw = 0u;
                    (void)cached_sb_idx;
                    (void)cached_sb_raw;
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                        const int2 av_lo = a_i2[b * 4u + half];
                        const int2 av_hi = a_i2[b * 4u + 2u + half];
                        const int32_t ax0 = av_lo.x;
                        const int32_t ax1 = av_lo.y;
                        const int32_t bx0 = av_hi.x;
                        const int32_t bx1 = av_hi.y;
                        int32_t dl = 0, dh = 0;
                        if constexpr (CB == 4u)
                        {
                            const uint2 w_cur = valid_col
                                ? grouped_verifier::ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + elem * 16u) + half)
                                : make_uint2(0u, 0u);
                            uint32_t l0, h0, l1, h1;
                            nibble_lut_decode_word<4>(w_cur.x, l0, h0);
                            nibble_lut_decode_word<4>(w_cur.y, l1, h1);
                            dl = __dp4a(static_cast<int32_t>(h1), bx1,
                                        __dp4a(static_cast<int32_t>(h0), bx0,
                                               __dp4a(static_cast<int32_t>(l1), ax1,
                                                      __dp4a(static_cast<int32_t>(l0), ax0, 0))));
                            dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                        }
                        else if constexpr (CB == 5u)
                        {
                            const uint2 w_cur = valid_col
                                ? grouped_verifier::ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + elem * 16u) + half)
                                : make_uint2(0u, 0u);
                            const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu;
                            const uint32_t h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
                            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu;
                            const uint32_t h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
                            dl = __dp4a(static_cast<int32_t>(h1), bx1,
                                        __dp4a(static_cast<int32_t>(h0), bx0,
                                               __dp4a(static_cast<int32_t>(l1), ax1,
                                                      __dp4a(static_cast<int32_t>(l0), ax0, 0))));
                            dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                        }
                        else if constexpr (CB == 7u || CB == 6u)
                        {
                            // 20B/col is 4-byte aligned (NOT 8-byte aligned on odd elem) -> 4-byte ld.global.cs!
                            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(w.payload + elem * 20u);
                            const uint32_t ql0 = valid_col ? grouped_verifier::ldGlobalCsU32(p32 + half * 2u) : 0u;
                            const uint32_t ql1 = valid_col ? grouped_verifier::ldGlobalCsU32(p32 + half * 2u + 1u) : 0u;
                            uint32_t qh = (valid_col && half == 0u) ? grouped_verifier::ldGlobalCsU32(p32 + 4) : 0u;
                            qh = __shfl_sync(0xffffffffu, qh, lane & ~1u);
                            const unsigned g0 = half * 2u;
                            const unsigned g1 = g0 + 1u;
                            uint32_t l0 = (ql0 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g0 * 4u)) & 0xFu);
                            uint32_t h0 = ((ql0 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g0 * 4u + 16u)) & 0xFu);
                            uint32_t l1 = (ql1 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g1 * 4u)) & 0xFu);
                            uint32_t h1 = ((ql1 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g1 * 4u + 16u)) & 0xFu);
                            if constexpr (CB == 6u)
                            {
                                l0 = __vsub4(l0, 0x10101010u); h0 = __vsub4(h0, 0x10101010u);
                                l1 = __vsub4(l1, 0x10101010u); h1 = __vsub4(h1, 0x10101010u);
                            }
                            dl = __dp4a(static_cast<int32_t>(h1), bx1,
                                        __dp4a(static_cast<int32_t>(h0), bx0,
                                               __dp4a(static_cast<int32_t>(l1), ax1,
                                                      __dp4a(static_cast<int32_t>(l0), ax0, 0))));
                            dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                        }
                        else // CB == 8u (Q6_K, 24B/col is 8-byte aligned, dual-scale!)
                        {
                            const uint2 *p2 = reinterpret_cast<const uint2 *>(w.payload + elem * 24u);
                            const uint2 ql = valid_col ? grouped_verifier::ldGlobalCsU2(p2 + half) : make_uint2(0u, 0u);
                            uint2 qh = (valid_col && half == 0u) ? grouped_verifier::ldGlobalCsU2(p2 + 2) : make_uint2(0u, 0u);
                            qh.x = __shfl_sync(0xffffffffu, qh.x, lane & ~1u);
                            qh.y = __shfl_sync(0xffffffffu, qh.y, lane & ~1u);
                            const unsigned sh0 = half * 16u;
                            const uint32_t l0 = q6k_decode_4_signed(ql.x & 0x0F0F0F0Fu, (qh.x >> sh0) & 0xFFu);
                            const uint32_t h0 = q6k_decode_4_signed((ql.x >> 4) & 0x0F0F0F0Fu, (qh.y >> sh0) & 0xFFu);
                            const uint32_t l1 = q6k_decode_4_signed(ql.y & 0x0F0F0F0Fu, (qh.x >> (sh0 + 8u)) & 0xFFu);
                            const uint32_t h1 = q6k_decode_4_signed((ql.y >> 4) & 0x0F0F0F0Fu, (qh.y >> (sh0 + 8u)) & 0xFFu);
                            dl = __dp4a(static_cast<int32_t>(l1), ax1, __dp4a(static_cast<int32_t>(l0), ax0, 0));
                            dh = __dp4a(static_cast<int32_t>(h1), bx1, __dp4a(static_cast<int32_t>(h0), bx0, 0));
                            dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                            dh += __shfl_xor_sync(0xffffffffu, dh, 1);
                        }
                        if (half == 0u && valid_col)
                        {
                            const auto mp = metadataPlanes(w);
                            const auto addr = blockMajorAddress(mp, b, col, n);
                            const auto meta = grouped_verifier::loadVerifierBlockMetadataCached<CB, kForm>(
                                mp, addr, 0u, cached_sb_idx, cached_sb_raw);
                            const auto ws = grouped_verifier::decodeBlockScaleOnce<CB>(
                                meta.primary, meta.secondary, meta.emin, uint16_t{0});
                            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                            if constexpr (kNeedsSums)
                            {
                                s0 = sh.dn1.s0[b]; s1 = sh.dn1.s1[b]; s2 = sh.dn1.s2[b]; s3 = sh.dn1.s3[b];
                            }
                            a0 = __fadd_rn(a0, grouped_verifier::evalReducedTermsPreDecoded<CB>(
                                dl, dh, sh.dn1.scales[b], ws, s0, s1, s2, s3));
                        }
                    }
                }
                if (half == 0u && valid_col)
                {
                    dst_row_out[col] = a0;
                }
                (void)fence_out;
                __syncthreads();
            });
        }

        /** @brief M=1 1-row SwiGLU-Q8 stage into sh.dn1 + 256-col hoisted-metadata DP4A Down (0-ULP!). */
        template <uint8_t CB, bool PrimaryOnly = true>
        __device__ __forceinline__ void m1DirectDownFast(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base256,
            const float *__restrict__ g_f32,
            const float *__restrict__ u_f32,
            unsigned row_base,
            int inter_dim,
            VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst_row_out)
        {
            using Traits = ::llaminar2::cuda_native_quantised::CodebookTraits<CB>;
            constexpr bool kNeedsSums = Traits::is_asymmetric || Traits::is_dual_scale_asym || Traits::is_iq1_m;
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const std::size_t r_off = static_cast<std::size_t>(row_base) * static_cast<unsigned>(inter_dim);

            for (unsigned b = warp; b < blocks; b += 8u)
            {
                const float g = __ldg(g_f32 + r_off + b * 32u + lane);
                const float u = __ldg(u_f32 + r_off + b * 32u + lane);
                const float y = (g / (1.0f + expf(-g))) * u;
                int8_t *dst_c = sh.dn1.codes + b * 32u;
                grouped_verifier::verifierQuantizeBlock32(y, dst_c, &sh.dn1.scales[b], lane);
                if constexpr (kNeedsSums)
                {
                    __syncwarp();
                    if (lane == 0u)
                    {
                        const int4 *a4 = reinterpret_cast<const int4 *>(dst_c);
                        const int4 lo = a4[0], hi = a4[1];
                        sh.dn1.s0[b] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                        sh.dn1.s1[b] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                        sh.dn1.s2[b] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                        sh.dn1.s3[b] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                    }
                }
            }
            __syncthreads();

            const unsigned col = col_base256 + tid;
            const auto meta_planes = ::llaminar2::native_quantised_scale::metadataPlanes(w);
            grouped_verifier::withVerifierMetadataForm<CB, PrimaryOnly>(meta_planes, [&](auto form_tag) __attribute__((always_inline)) {
                constexpr auto kForm = form_tag.value;
                if (col < n)
                {
                    float a0 = 0.0f;
                    std::size_t cached_sb_idx = ~std::size_t{0};
                    uint32_t cached_sb_raw = 0u;
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        int32_t ww[8];
                        grouped_verifier::DecodedVerifierBlockScale ws;
                        grouped_verifier::decodeSingleColBlockWordsAs<CB, kForm>(
                            w, meta_planes, b, col, ww, ws, nullptr, &cached_sb_idx, &cached_sb_raw);
                        const int4 *a4 = reinterpret_cast<const int4 *>(sh.dn1.codes + b * 32u);
                        const int4 al = a4[0], ah = a4[1];
                        const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                        const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        if constexpr (kNeedsSums)
                        {
                            s0 = sh.dn1.s0[b]; s1 = sh.dn1.s1[b]; s2 = sh.dn1.s2[b]; s3 = sh.dn1.s3[b];
                        }
                        a0 = __fadd_rn(a0, grouped_verifier::evalReducedTermsPreDecoded<CB>(
                            dl, dh, sh.dn1.scales[b], ws, s0, s1, s2, s3));
                    }
                    dst_row_out[col] = a0;
                }
                __syncthreads();
            });
        }

        /** @brief M=1 256-col Down shard dispatcher (`bps == 1`, zero multi-row bloat, 0-ULP!). */
        template <PrefillHCFFNCodebookShard Shard, bool IsShared = false>
        __device__ __forceinline__ void m1DispatchDirectDown(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base256,
            const float *__restrict__ g_f32,
            const float *__restrict__ u_f32,
            unsigned row_base,
            int inter_dim,
            VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst_row_out)
        {
            if constexpr (!IsShared)
            {
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                              Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                              Shard == PrefillHCFFNCodebookShard::ShardHomA2)
                {
                    if (w.codebook_id == 26u)
                    {
                        m1DirectDownFast<26, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                        return;
                    }
                    if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                                  Shard == PrefillHCFFNCodebookShard::ShardIQc)
                    {
                        if (w.codebook_id == 4u)
                        {
                            m1DirectDownFast<4, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                            return;
                        }
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ1)
                {
                    if (w.codebook_id == 16u && grouped_verifier::verifierUsesPrimaryMetadataForm<16>(w))
                    {
                        m1DirectDownFast<16, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                        return;
                    }
                    if (w.codebook_id == 17u && grouped_verifier::verifierUsesPrimaryMetadataForm<17>(w))
                    {
                        m1DirectDownFast<17, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                                   Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                {
                    if (w.codebook_id == 7u)
                    {
                        m1DirectDownFast<7, false>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                        return;
                    }
                    if (w.codebook_id == 19u)
                    {
                        m1DirectDownFast<19, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if (w.codebook_id == 4u)
                    {
                        m1DirectDownFast<4, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                        return;
                    }
                    if (w.codebook_id == 6u)
                    {
                        m1DirectDownFast<6, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                        return;
                    }
                    if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                    {
                        if (w.codebook_id == 26u)
                        {
                            m1DirectDownFast<26, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                            return;
                        }
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                {
                    if (w.codebook_id == 8u && grouped_verifier::verifierUsesPrimaryMetadataForm<8>(w))
                    {
                        m1DirectDownFast<8, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                        return;
                    }
                    if (w.codebook_id == 19u)
                    {
                        m1DirectDownFast<19, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                        return;
                    }
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                {
                    if (w.codebook_id == 0u)
                    {
                        m1DirectDownFast<0, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                        return;
                    }
                    if (w.codebook_id == 5u && grouped_verifier::verifierUsesPrimaryMetadataForm<5>(w))
                    {
                        m1DirectDownFast<5, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                        return;
                    }
                    if (w.codebook_id == 6u)
                    {
                        m1DirectDownFast<6, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                        return;
                    }
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if (w.codebook_id == 4u)
                {
                    m1DirectDownFast<4, true>(w, col_base256, g_f32, u_f32, row_base, inter_dim, sh, dst_row_out);
                    return;
                }
            }

            constexpr bool kAllowSums = detail::shardNeedsActSums<Shard>();
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const std::size_t r_off = static_cast<std::size_t>(row_base) * static_cast<unsigned>(inter_dim);
            for (unsigned b = warp; b < blocks; b += 8u)
            {
                const float g = __ldg(g_f32 + r_off + b * 32u + lane);
                const float u = __ldg(u_f32 + r_off + b * 32u + lane);
                const float y = (g / (1.0f + expf(-g))) * u;
                int8_t *dst_c = sh.dn1.codes + b * 32u;
                grouped_verifier::verifierQuantizeBlock32(y, dst_c, &sh.dn1.scales[b], lane);
                if constexpr (kAllowSums)
                {
                    __syncwarp();
                    if (lane == 0u)
                    {
                        const int4 *a4 = reinterpret_cast<const int4 *>(dst_c);
                        const int4 lo = a4[0], hi = a4[1];
                        sh.dn1.s0[b] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                        sh.dn1.s1[b] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                        sh.dn1.s2[b] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                        sh.dn1.s3[b] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                    }
                }
            }
            __syncthreads();
            const unsigned col = col_base256 + tid;
            if (col < n)
            {
                float a0 = 0.0f;
#pragma unroll 1
                for (unsigned b = 0u; b < blocks; ++b)
                {
                    int32_t ww[8];
                    grouped_verifier::DecodedVerifierBlockScale ws;
                    const uint8_t mode = detail::dispatchDecodeSingleCol<Shard, true>(w, b, col, ww, ws);
                    const int4 *a4 = reinterpret_cast<const int4 *>(sh.dn1.codes + b * 32u);
                    const int4 al = a4[0], ah = a4[1];
                    const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                    const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                    const float sc = sh.dn1.scales[b];
                    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    if constexpr (kAllowSums)
                    {
                        if (mode >= 2u)
                        {
                            s0 = sh.dn1.s0[b]; s1 = sh.dn1.s1[b]; s2 = sh.dn1.s2[b]; s3 = sh.dn1.s3[b];
                        }
                    }
                    a0 = __fadd_rn(a0, grouped_verifier::evalReducedTermsByMode<kAllowSums>(
                        mode, dl, dh, sc, ws, s0, s1, s2, s3));
                }
                dst_row_out[col] = a0;
            }
            __syncthreads();
        }
    } // namespace m1_detail

    /**
     * @brief Compact <=64-reg (4 CTAs/SM = 320 CTAs) M=1 persistent cooperative CUDA HC+MoE FFN megakernel
     *        (strict 0-ULP bit-identical to cudaGroupedVerifierHCFFNKernel!).
     */
    template <PrefillHCFFNCodebookShard Shard>
    __global__ __launch_bounds__(256, 3)
    void cudaGroupedVerifierHCFFNM1Kernel(const __grid_constant__ GroupedVerifierHCFFNInvocation inv)
    {
        const int live_rows = inv.live_rows ? *inv.live_rows : 1;
        if (live_rows <= 0)
            return;

        __shared__ m1_detail::VerifierHCFFNM1Shared sh;
        auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;

        // ---------------------------------------------------------------------
        // Phase 1a: Zero-stall 4-CTA HC Write + RMSNorm + Q8 (Sync #1)
        // ---------------------------------------------------------------------
        {
            const int cta_id = detail::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            if (cta_id == 0 && tid < 8u)
                reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[tid] = 0;
            const unsigned lr_blks = static_cast<unsigned>(inv.low_rank >> 5);
            if (cta_id == 0 && lr_blks <= static_cast<unsigned>(inv.num_experts))
            {
                auto *hd_done = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
                for (unsigned bi = tid; bi < lr_blks; bi += 256u)
                    hd_done[bi] = 0u;
            }

            m1_detail::m1HCWriteNormQ8(
                sh, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.hc_norm_gain, inv.hc_normalized_out,
                reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]),
                reinterpret_cast<float *>(sb + inv.scratch_off[1]),
                cta_id, num_ctas);
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 1b: Zero-Fence HCDownAllWarps + HCInj -> grid.sync -> Reduce/SiLU/TwoTerm
        // ---------------------------------------------------------------------
        {
            const int cta_id = detail::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const auto *norm_codes  = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[0]);
            const auto *norm_scales = reinterpret_cast<const float *>(sb + inv.scratch_off[1]);
            auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
            auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
            auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
            auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);

            const bool has_float_inj = (inv.hc_injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                 inv.hc_injection.encoding == WeightEncoding::FP16 ||
                 inv.hc_injection.encoding == WeightEncoding::BF16);
            const bool has_quant_inj = (inv.hc_injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const unsigned aw_inj_tasks = has_float_inj ? 4u : (has_quant_inj ? 1u : 0u);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = (static_cast<unsigned>(inv.top_k) * static_cast<unsigned>(inv.hidden)) / static_cast<unsigned>(inv.low_rank);
            const int hd_ctas = num_ctas - static_cast<int>(aw_inj_tasks);

            const bool hc_dn_iq4 =
                (Shard == PrefillHCFFNCodebookShard::ShardIQd) && (inv.hc_down.weights.codebook_id == 4u);
            const bool fuse_hc_down_reduce =
                ((inv.hc_down.weights.codebook_id == 19u) || hc_dn_iq4) &&
                ((inv.low_rank & 31) == 0) &&
                (static_cast<unsigned>(inv.low_rank >> 5) <= static_cast<unsigned>(inv.num_experts)) &&
                (static_cast<unsigned>(inv.hc_down.k_partitions) <= hd_slots0 + hd_slots1) &&
                (hd_ctas > 0);
            const bool use_cta_local80 = fuse_hc_down_reduce &&
                (inv.hc_down.weights.codebook_id == 19u) &&
                (inv.hc_down.k_partitions == 16) &&
                (inv.low_rank > 0) &&
                (inv.hc_down.output != nullptr) &&
                (inv.hc_read_logits_out != nullptr);
            auto *hd_done = fuse_hc_down_reduce
                ? reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]) : nullptr;

            if (cta_id < hd_ctas)
            {
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if (inv.hc_down.weights.codebook_id == 4u)
                    {
                        m1_detail::m1HCDownIQ4NLPipelined(
                            inv.hc_down, norm_codes, norm_scales,
                            hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                            cta_id, hd_ctas,
                            hd_done, inv.hc_activated_down_out,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc);
                    }
                    else if (use_cta_local80)
                    {
                        m1_detail::m1HCDownQ8CtaLocal80(
                            inv, norm_codes, norm_scales, cta_id, hd_ctas, sh,
                            hd_done, down_p_codes, down_p_sc, down_r_codes, down_r_sc);
                    }
                    else
                    {
                        m1_detail::m1HCDownQ8Pipelined(
                            inv.hc_down, norm_codes, norm_scales,
                            hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                            cta_id, hd_ctas,
                            hd_done, inv.hc_activated_down_out,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc);
                    }
                }
                else
                {
                    if (use_cta_local80)
                    {
                        m1_detail::m1HCDownQ8CtaLocal80(
                            inv, norm_codes, norm_scales, cta_id, hd_ctas, sh,
                            hd_done, down_p_codes, down_p_sc, down_r_codes, down_r_sc);
                    }
                    else
                    {
                        m1_detail::m1HCDownQ8Pipelined(
                            inv.hc_down, norm_codes, norm_scales,
                            hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                            cta_id, hd_ctas,
                            hd_done, inv.hc_activated_down_out,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc);
                    }
                }
            }
            else
            {
                const unsigned task = static_cast<unsigned>(cta_id - hd_ctas);
                if (has_float_inj)
                {
                    m1_detail::m1FloatingInjCol(
                        inv.hc_normalized_out, inv.hc_injection.floating_weights,
                        static_cast<std::uint8_t>(inv.hc_injection.encoding),
                        inv.hc_injection_out, inv.hidden * 4, sh, static_cast<int>(task));
                }
                else if (has_quant_inj)
                {
                    if (inv.hc_injection_quant.weights.n <= 4)
                    {
                        m1_detail::m1QuantInjQ8Fast(inv.hc_injection_quant, norm_codes, norm_scales, sh);
                    }
                    else
                    {
                        m1_detail::m1Tile16Q8Coalesced(
                            inv.hc_injection_quant.weights,
                            static_cast<unsigned>(inv.hc_injection_quant.k_partitions),
                            static_cast<unsigned>(inv.hc_injection_quant.blocks_per_partition),
                            0u, norm_codes, norm_scales, sh, inv.hc_injection_quant.output, 0u);
                    }
                }
            }
            grid.sync();

            if (!fuse_hc_down_reduce)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    1, inv.low_rank, static_cast<unsigned>(inv.hc_down.k_partitions),
                    hd_slots0, inv.hc_read_logits_out, hd_slots1, inv.route_partials,
                    inv.hc_down.output, inv.hc_activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
                grid.sync();
            }
        }

        // ---------------------------------------------------------------------
        // Phase 1c: 1-Sync Fused 80-CTA Q8_0 HC Up + HC Read + Q8 + FP16 (eliminates 1 grid.sync()!)
        // ---------------------------------------------------------------------
        {
            const int cta_id = detail::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const auto *down_p_codes = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[2]);
            const auto *down_p_sc    = reinterpret_cast<const float *>(sb + inv.scratch_off[3]);
            const auto *down_r_codes = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[4]);
            const auto *down_r_sc    = reinterpret_cast<const float *>(sb + inv.scratch_off[5]);
            auto *ffn_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *ffn_scales = reinterpret_cast<float *>(sb + inv.scratch_off[7]);

            if (inv.ffn_norm_gain == nullptr && (inv.hidden & 31) == 0)
            {
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if (inv.hc_up_weights.codebook_id == 4u)
                    {
                        m1_detail::m1HCUpReadIQ4NLFused80(
                            inv.hc_up_weights, inv.hidden, inv.hc_normalized_out,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                            inv.hc_read_logits_out, inv.hc_mixed_out,
                            ffn_codes, ffn_scales,
                            sh, cta_id, num_ctas);
                    }
                    else
                    {
                        m1_detail::m1HCUpReadQ8Fused80(
                            inv.hc_up_weights, inv.hidden, inv.hc_normalized_out,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                            inv.hc_read_logits_out, inv.hc_mixed_out,
                            ffn_codes, ffn_scales,
                            sh, cta_id, num_ctas);
                    }
                }
                else
                {
                    m1_detail::m1HCUpReadQ8Fused80(
                        inv.hc_up_weights, inv.hidden, inv.hc_normalized_out,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_read_logits_out, inv.hc_mixed_out,
                        ffn_codes, ffn_scales,
                        sh, cta_id, num_ctas);
                }
                grid.sync();
            }
            else
            {
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if (inv.hc_up_weights.codebook_id == 4u)
                    {
                        m1_detail::m1HCUpIQ4NLOnly(
                            inv.hc_up_weights, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                            inv.hc_read_logits_out, cta_id, num_ctas);
                    }
                    else
                    {
                        m1_detail::m1HCUpQ8Only(
                            inv.hc_up_weights, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                            inv.hc_read_logits_out, cta_id, num_ctas);
                    }
                }
                else
                {
                    m1_detail::m1HCUpQ8Only(
                        inv.hc_up_weights, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_read_logits_out, cta_id, num_ctas);
                }
                grid.sync();
                if (cta_id == 0)
                {
                    m1_detail::m1HCReadApplyFFNNormQ8(
                        sh, inv.hidden, inv.hc_normalized_out, inv.hc_read_logits_out, inv.hc_mixed_out,
                        inv.ffn_norm_gain, inv.ffn_eps, inv.ffn_norm_subtract_one, inv.ffn_normalized_out,
                        ffn_codes, ffn_scales, inv.shared_gate_inp,
                        reinterpret_cast<float *>(sb + inv.scratch_off[9]));
                }
                grid.sync();
            }
        }

        // ---------------------------------------------------------------------
        // Phase 2a+2b Fused: Full-Warp Router -> Atomic Last-CTA TopK+Compaction || Shared GU || SharedGateDot
        //   Eliminates Phase 2b and its entire grid.sync() #5 with ZERO spin-waiting!
        // ---------------------------------------------------------------------
        {
            if (tid == 0u)
                sh.loop_meta[6] = 0;
            __syncthreads();
            const int sh_gu_tasks = (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
                ? ((inv.shared_intermediate >> 4) * 2) : 0;
            const int rtr_need = max(1, (inv.num_experts + 7) >> 3);

            if (static_cast<int>(gridDim.x) >= sh_gu_tasks + rtr_need)
            {
                const int cta_id = detail::readCtaIdFresh();
                if (cta_id < rtr_need)
                {
                    auto *sb = static_cast<unsigned char *>(inv.scratch);
                    const float *ffn_in = (inv.ffn_norm_gain != nullptr) ? inv.ffn_normalized_out : inv.hc_mixed_out;
                    m1_detail::m1FloatRouterWarp(
                        ffn_in, inv.router_weights_alt.floating_weights,
                        static_cast<std::uint8_t>(inv.router_weights_alt.encoding),
                        reinterpret_cast<float *>(sb + inv.scratch_off[10]),
                        inv.num_experts, inv.hidden, cta_id, rtr_need);
                    __threadfence();
                    __syncthreads();
                    if (tid == 0u)
                    {
                        auto *rtr_done = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[14]) + 1u;
                        const unsigned done = atomicAdd(rtr_done, 1u) + 1u;
                        sh.loop_meta[6] = (done == static_cast<unsigned>(rtr_need)) ? 1 : 0;
                    }
                    __syncthreads();
                }
                else if (cta_id < rtr_need + sh_gu_tasks)
                {
                    auto *sb = static_cast<unsigned char *>(inv.scratch);
                    const int task = cta_id - rtr_need;
                    const int sh_gu_half = sh_gu_tasks >> 1;
                    const bool is_up = (task >= sh_gu_half);
                    const unsigned t = static_cast<unsigned>(is_up ? (task - sh_gu_half) : task);
                    const auto &p_desc = is_up ? inv.shared_up : inv.shared_gate;
                    float *dst_f32 = reinterpret_cast<float *>(sb + inv.scratch_off[0]) +
                        (is_up ? static_cast<unsigned>(inv.shared_intermediate) : 0u);
                    m1_detail::m1DispatchTile16<Shard, false>(
                        p_desc.weights, static_cast<unsigned>(p_desc.k_partitions),
                        static_cast<unsigned>(p_desc.blocks_per_partition),
                        t << 4,
                        reinterpret_cast<const int8_t *>(sb + inv.scratch_off[6]),
                        reinterpret_cast<const float *>(sb + inv.scratch_off[7]),
                        sh, dst_f32, 0u);
                }
                if (inv.ffn_norm_gain == nullptr && inv.shared_gate_inp != nullptr && warp == 0u)
                {
                    const int sg_cta = (static_cast<int>(gridDim.x) > rtr_need + sh_gu_tasks) ? (rtr_need + sh_gu_tasks) : 0;
                    if (detail::readCtaIdFresh() == sg_cta)
                    {
                        auto *sb = static_cast<unsigned char *>(inv.scratch);
                        grouped_verifier::verifierSharedGateDotWarp(
                            inv.hc_mixed_out, inv.shared_gate_inp,
                            reinterpret_cast<float *>(sb + inv.scratch_off[9]), inv.hidden);
                    }
                }
            }
            else
            {
                const int cta_id = detail::readCtaIdFresh();
                const int num_ctas = static_cast<int>(gridDim.x);
                const bool overlap_sh = (sh_gu_tasks > 0) && (num_ctas > sh_gu_tasks);
                const unsigned sh_step = overlap_sh ? (static_cast<unsigned>(num_ctas) / static_cast<unsigned>(sh_gu_tasks)) : 1u;
                const unsigned u_cta = static_cast<unsigned>(cta_id);
                const bool is_sh_cta = overlap_sh && ((u_cta % sh_step) == 0u) && ((u_cta / sh_step) < static_cast<unsigned>(sh_gu_tasks));

                if (!is_sh_cta)
                {
                    auto *sb = static_cast<unsigned char *>(inv.scratch);
                    const bool apply_ffn_norm = (inv.ffn_norm_gain != nullptr);
                    const float *ffn_in = apply_ffn_norm ? inv.ffn_normalized_out : inv.hc_mixed_out;
                    const int rtr_num_ctas = overlap_sh ? (num_ctas - sh_gu_tasks) : num_ctas;
                    const int rtr_cta_id = overlap_sh
                        ? (cta_id - static_cast<int>(min(static_cast<unsigned>(sh_gu_tasks), (u_cta / sh_step) + 1u)))
                        : cta_id;

                    m1_detail::m1FloatRouterWarp(
                        ffn_in, inv.router_weights_alt.floating_weights,
                        static_cast<std::uint8_t>(inv.router_weights_alt.encoding),
                        reinterpret_cast<float *>(sb + inv.scratch_off[10]),
                        inv.num_experts, inv.hidden, rtr_cta_id, rtr_num_ctas);

                    if (!apply_ffn_norm && inv.shared_gate_inp != nullptr)
                    {
                        const unsigned g_warp = warp * static_cast<unsigned>(rtr_num_ctas) + static_cast<unsigned>(rtr_cta_id);
                        const unsigned total_warps = static_cast<unsigned>(rtr_num_ctas) * 8u;
                        const unsigned base_w = (inv.num_experts < static_cast<int>(total_warps))
                            ? static_cast<unsigned>(inv.num_experts) : 0u;
                        if (g_warp == base_w)
                            grouped_verifier::verifierSharedGateDotWarp(
                                ffn_in, inv.shared_gate_inp,
                                reinterpret_cast<float *>(sb + inv.scratch_off[9]), inv.hidden);
                    }
                }

                int sh_init = sh_gu_tasks;
                int sh_stride = num_ctas;
                if (sh_gu_tasks > 0)
                {
                    if (overlap_sh)
                    {
                        if (is_sh_cta) sh_init = static_cast<int>(u_cta / sh_step);
                        sh_stride = sh_gu_tasks;
                    }
                    else
                    {
                        sh_init = cta_id;
                    }
                }
#pragma unroll 1
                for (int task = sh_init; task < sh_gu_tasks; task += sh_stride)
                {
                    auto *sb = static_cast<unsigned char *>(inv.scratch);
                    const int sh_gu_half = sh_gu_tasks >> 1;
                    const bool is_up = (task >= sh_gu_half);
                    const unsigned t = static_cast<unsigned>(is_up ? (task - sh_gu_half) : task);
                    const auto &p_desc = is_up ? inv.shared_up : inv.shared_gate;
                    float *dst_f32 = reinterpret_cast<float *>(sb + inv.scratch_off[0]) +
                        (is_up ? static_cast<unsigned>(inv.shared_intermediate) : 0u);
                    m1_detail::m1DispatchTile16<Shard, false>(
                        p_desc.weights, static_cast<unsigned>(p_desc.k_partitions),
                        static_cast<unsigned>(p_desc.blocks_per_partition),
                        t << 4,
                        reinterpret_cast<const int8_t *>(sb + inv.scratch_off[6]),
                        reinterpret_cast<const float *>(sb + inv.scratch_off[7]),
                        sh, dst_f32, 0u);
                }
                grid.sync();
                if (tid == 0u)
                    sh.loop_meta[6] = (cta_id == 0) ? 1 : 0;
                __syncthreads();
            }

            if (detail::readLmFresh(sh.loop_meta, 6) != 0)
                m1_detail::m1RunTopKAndCompact(inv, sh);
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 3a: Dynamic Work-Stealing Routed Gate + Up (SMEM LUTs for IQ2_XXS/XS/S)
        //           + Tail-Overlapped Shared Q8 Down (fills 40 of 80 idle Wave-2 CTAs!)
        // ---------------------------------------------------------------------
        {
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const auto *ffn_codes  = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[6]);
            const auto *ffn_scales = reinterpret_cast<const float *>(sb + inv.scratch_off[7]);
            const bool has_shared = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
            const bool fast_sh_q8_dn = has_shared && (inv.shared_down.weights.codebook_id == 19u);
            constexpr bool kAllowShQ6Down128 =
                (Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQb);
            const bool fast_sh_q6_dn = kAllowShQ6Down128 && has_shared &&
                (inv.shared_down.weights.codebook_id == 8u) && ((inv.hidden & 127) == 0);
            const int d256_sh = static_cast<int>((static_cast<unsigned>(inv.hidden) + 255u) >> 8);
            const int d128_sh = static_cast<int>((static_cast<unsigned>(inv.hidden) + 127u) >> 7);
            const int d64_sh  = static_cast<int>((static_cast<unsigned>(inv.hidden) + 63u) >> 6);
            const int sh_dn_tasks = has_shared ? (fast_sh_q8_dn ? d64_sh : (fast_sh_q6_dn ? d128_sh : d256_sh)) : 0;

            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
            {
                if ((inv.routed_gate_up_codebook_mask & (1ULL << 15)) != 0u)
                    grouped_verifier::stageVerifierIq2XxsLutNoSync(sh.dp16.iq2_xxs_lut, tid);
                if ((inv.routed_gate_up_codebook_mask & (1ULL << 14)) != 0u)
                    grouped_verifier::stageVerifierIq2XsLutNoSync(sh.dp16.iq2_xs_lut, tid);
                if ((inv.routed_gate_up_codebook_mask & (1ULL << 13)) != 0u)
                    grouped_verifier::stageVerifierIq2SLutNoSync(sh.dp16.iq2_s_lut, tid);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if ((inv.routed_gate_up_codebook_mask & (1ULL << 13)) != 0u)
                    grouped_verifier::stageVerifierIq2SLutNoSync(sh.dp16.iq2_s_lut, tid);
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if ((inv.routed_gate_up_codebook_mask & (1ULL << 12)) != 0u)
                        sh.dp16.iq2_xxs_lut[tid] = __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + tid);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
            {
                sh.dp16.iq2_xxs_lut[tid] = __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + tid);
            }

            if (tid == 0u)
            {
                const int n_act = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[0];
                const int rt_tiles16 = inv.routed_intermediate >> 4;
                sh.loop_meta[0] = rt_tiles16 * 2;
                sh.loop_meta[1] = rt_tiles16;
                sh.loop_meta[2] = n_act * rt_tiles16 * 2;
                sh.loop_meta[3] = n_act;
            }
            __syncthreads();

            const int gd = static_cast<int>(gridDim.x);
            const int total_gu = sh.loop_meta[2];
            const int total_p3a = total_gu + sh_dn_tasks;
            const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
            const unsigned bps_rt = (static_cast<unsigned>(inv.hidden >> 5) + kb_rt - 1u) / kb_rt;

            // Monotonic queue: [0, total_gu) = Routed Gate+Up (uses sh.dp16),
            // [total_gu, total_gu + sh_dn_tasks) = Shared Down (uses sh.dn1; safe because a CTA
            // never returns to Routed GU once it enters the Shared Down tail!).
            const int c_fresh = detail::readCtaIdFresh();
            int task = c_fresh;
#pragma unroll 1
            while (task < total_p3a)
            {
                if (task < total_gu)
                {
                    const int per_exp = sh.loop_meta[0];
                    const int rt_tiles16 = sh.loop_meta[1];
                    const int ae = task / per_exp;
                    const int rem = task - ae * per_exp;
                    const bool is_up = (rem >= rt_tiles16);
                    const unsigned t16 = static_cast<unsigned>(is_up ? (rem - rt_tiles16) : rem);
                    const int32_t eid = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13])[ae];
                    const auto *rt_exp = inv.runtime_layer
                        ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                    const DeviceNativeQuantisedMatrixDesc &w_cur = is_up
                        ? (rt_exp ? rt_exp[eid].up : inv.direct_up_descs[eid])
                        : (rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid]);
                    const std::size_t rt_half_off = is_up
                        ? (static_cast<std::size_t>(inv.top_k) * static_cast<std::size_t>(inv.routed_intermediate))
                        : 0u;
                    float *dst_f32 = reinterpret_cast<float *>(sb + inv.scratch_off[17]) + rt_half_off;
                    m1_detail::m1DispatchTile16<Shard, true>(
                        w_cur, kb_rt, bps_rt, t16 << 4, ffn_codes, ffn_scales, sh, dst_f32, static_cast<unsigned>(ae));
                }
                else
                {
                    const int sh_task = task - total_gu;
                    const float *sh_g = reinterpret_cast<const float *>(sb + inv.scratch_off[0]);
                    const float *sh_u = sh_g + static_cast<unsigned>(inv.shared_intermediate);
                    if (fast_sh_q8_dn)
                    {
                        m1_detail::m1SharedQ8Down64FromF32(
                            inv.shared_down.weights, static_cast<unsigned>(sh_task) << 6,
                            sh_g, sh_u, inv.shared_output, sh);
                    }
                    else if constexpr (kAllowShQ6Down128)
                    {
                        if (fast_sh_q6_dn)
                        {
                            m1_detail::m1DirectDownCoalesced128<8, false>(
                                inv.shared_down.weights, static_cast<unsigned>(sh_task) << 7,
                                sh_g, sh_u, 0u, inv.shared_intermediate, sh, inv.shared_output, false);
                        }
                        else
                        {
                            m1_detail::m1DispatchDirectDown<Shard, true>(
                                inv.shared_down.weights, static_cast<unsigned>(sh_task * 256),
                                sh_g, sh_u, 0u, inv.shared_intermediate, sh, inv.shared_output);
                        }
                    }
                    else
                    {
                        m1_detail::m1DispatchDirectDown<Shard, true>(
                            inv.shared_down.weights, static_cast<unsigned>(sh_task * 256),
                            sh_g, sh_u, 0u, inv.shared_intermediate, sh, inv.shared_output);
                    }
                }
                if (total_p3a <= gd)
                    break;
                __syncthreads();
                if (tid == 0u)
                {
                    auto *gu_cursor = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[14]) + 4u;
                    sh.loop_meta[4] = gd + static_cast<int>(atomicAdd(gu_cursor, 1u));
                }
                __syncthreads();
                task = sh.loop_meta[4];
            }

            const std::uint8_t *local_mask = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                : inv.direct_local_mask;
            if (local_mask != nullptr)
            {
                for (int p = c_fresh; p < inv.top_k; p += gd)
                {
                    const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[p]);
                    if (local_mask[eid] == 0u)
                    {
                        float *dst = inv.route_partials + static_cast<std::size_t>(p) * inv.hidden;
                        for (int c = static_cast<int>(tid); c < inv.hidden; c += 256)
                            dst[c] = 0.0f;
                    }
                }
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 3b + 4: Pure 200-CTA 128-col Q2_0 Routed Down + Atomic Last-CTA Fold (ELIMINATES grid.sync() #7!)
        // ---------------------------------------------------------------------
        {
            const int n_act = sh.loop_meta[3];
            const int d256 = static_cast<int>((static_cast<unsigned>(inv.hidden) + 255u) >> 8);
            const int d128 = static_cast<int>((static_cast<unsigned>(inv.hidden) + 127u) >> 7);
            constexpr bool kCanQ2_128 =
                (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQd ||
                 Shard == PrefillHCFFNCodebookShard::ShardHomA2);
            constexpr bool kCanLargeQuant128 =
                (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                 Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                 Shard == PrefillHCFFNCodebookShard::ShardHomA1);
            const int gd = static_cast<int>(gridDim.x);

            if constexpr (kCanQ2_128 || kCanLargeQuant128)
            {
                bool can_128 = false;
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    can_128 = (inv.routed_down_codebook_mask == (1ULL << 26)) ||
                              (inv.routed_down_codebook_mask == (1ULL << 4)) ||
                              (inv.routed_down_codebook_mask == (1ULL << 6));
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQc)
                {
                    can_128 = (inv.routed_down_codebook_mask == (1ULL << 26)) ||
                              (inv.routed_down_codebook_mask == (1ULL << 4));
                }
                else if constexpr (kCanQ2_128)
                {
                    can_128 = (inv.routed_down_codebook_mask == (1ULL << 26));
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                                   Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                {
                    can_128 = (inv.routed_down_codebook_mask != 0u) &&
                              ((inv.routed_down_codebook_mask & ~((1ULL << 7) | (1ULL << 19))) == 0u);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQb)
                {
                    can_128 = (inv.routed_down_codebook_mask != 0u) &&
                              ((inv.routed_down_codebook_mask & ~((1ULL << 4) | (1ULL << 6))) == 0u);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                {
                    can_128 = (inv.routed_down_codebook_mask != 0u) &&
                              ((inv.routed_down_codebook_mask & ~((1ULL << 8) | (1ULL << 19))) == 0u);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                {
                    can_128 = (inv.routed_down_codebook_mask != 0u) &&
                              ((inv.routed_down_codebook_mask & ~((1ULL << 0) | (1ULL << 5) | (1ULL << 6))) == 0u);
                }
                if (can_128 && (n_act > 0) && ((inv.hidden & 127) == 0) && (d128 <= inv.num_experts))
                {
                    if (tid == 0u)
                    {
                        sh.loop_meta[5] = detail::readCtaIdFresh();
                        sh.loop_meta[6] = n_act * d128;
                    }
                    __syncthreads();
#pragma unroll 1
                    while (detail::readLmFresh(sh.loop_meta, 5) < detail::readLmFresh(sh.loop_meta, 6))
                    {
                        {
                            const int task = detail::readLmFresh(sh.loop_meta, 5);
                            const int d128_loc = static_cast<int>(static_cast<unsigned>(inv.hidden) >> 7);
                            auto *sb = static_cast<unsigned char *>(inv.scratch);
                            const int ae = task / d128_loc;
                            const int col_tile = task - ae * d128_loc;
                            const unsigned col_b = static_cast<unsigned>(col_tile) << 7;
                            const int32_t eid = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13])[ae];
                            const int32_t slot = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[8 + ae];
                            const auto *rt_exp = inv.runtime_layer
                                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                            const DeviceNativeQuantisedMatrixDesc *d_ptr = rt_exp ? &rt_exp[eid].down : &inv.direct_down_descs[eid];
                            const std::size_t rt_half_floats =
                                static_cast<std::size_t>(inv.top_k) * static_cast<std::size_t>(inv.routed_intermediate);
                            const float *g_v = reinterpret_cast<const float *>(sb + inv.scratch_off[17]);
                            const float *u_v = g_v + rt_half_floats;
                            float *dst_row_out = inv.route_partials + static_cast<std::size_t>(slot) * inv.hidden;

                            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                            {
                                if (d_ptr->codebook_id == 26u)
                                    m1_detail::m1DirectDownQ2_0_128(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                                else if (d_ptr->codebook_id == 4u)
                                    m1_detail::m1DirectDownCoalesced128<4, true>(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                                else
                                    m1_detail::m1DirectDownCoalesced128<6, true>(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                                               Shard == PrefillHCFFNCodebookShard::ShardIQc)
                            {
                                if (d_ptr->codebook_id == 26u)
                                    m1_detail::m1DirectDownQ2_0_128(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                                else
                                    m1_detail::m1DirectDownCoalesced128<4, true>(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                            }
                            else if constexpr (kCanQ2_128)
                            {
                                m1_detail::m1DirectDownQ2_0_128(
                                    *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                                               Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                            {
                                if (d_ptr->codebook_id == 19u)
                                    m1_detail::m1DirectDownCoalesced128<19, true>(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                                else
                                    m1_detail::m1DirectDownCoalesced128<7, false>(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                               Shard == PrefillHCFFNCodebookShard::ShardIQb)
                            {
                                if (d_ptr->codebook_id == 4u)
                                    m1_detail::m1DirectDownCoalesced128<4, true>(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                                else
                                    m1_detail::m1DirectDownCoalesced128<6, true>(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                            {
                                if (d_ptr->codebook_id == 19u)
                                    m1_detail::m1DirectDownCoalesced128<19, true>(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                                else
                                    m1_detail::m1DirectDownCoalesced128<8, false>(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                            }
                            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
                            {
                                if (d_ptr->codebook_id == 0u)
                                    m1_detail::m1DirectDownCoalesced128<0, true>(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                                else if (d_ptr->codebook_id == 5u)
                                    m1_detail::m1DirectDownCoalesced128<5, false>(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                                else
                                    m1_detail::m1DirectDownCoalesced128<6, true>(
                                        *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out, true);
                            }
                        }

                        {
                            const int task = detail::readLmFresh(sh.loop_meta, 5);
                            const int d128_loc = static_cast<int>(static_cast<unsigned>(inv.hidden) >> 7);
                            const int col_tile = task - (task / d128_loc) * d128_loc;
                            const unsigned col_b = static_cast<unsigned>(col_tile) << 7;
                            auto *dn_done = reinterpret_cast<std::uint32_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[11]);
                            if (tid == 0u)
                            {
                                std::uint32_t prev = 0u;
                                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                             : "=r"(prev) : "l"(dn_done + col_tile) : "memory");
                                sh.dn1.col_finished = prev + 1u;
                            }
                            __syncthreads();
                            if (sh.dn1.col_finished == static_cast<unsigned>(detail::readLmFresh(sh.loop_meta, 3)))
                            {
                                if (tid < 128u)
                                {
                                    const int col = static_cast<int>(col_b) + static_cast<int>(tid);
                                    if (col < inv.hidden)
                                    {
                                        float sum = 0.0f;
                                        for (int s = 0; s < inv.top_k; ++s)
                                        {
                                            const float wv = inv.routing_weights_out[s];
                                            const float pv = __ldcg(inv.route_partials + static_cast<std::size_t>(s) * inv.hidden + col);
                                            sum = __fadd_rn(sum, __fmul_rn(wv, pv));
                                        }
                                        if (inv.routed_out != nullptr)
                                            inv.routed_out[col] = sum;
                                        if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
                                        {
                                            const auto *sh_gate_fac = reinterpret_cast<const float *>(
                                                static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[9]);
                                            sum = __fadd_rn(sum, __fmul_rn(sh_gate_fac[0], __ldcg(inv.shared_output + col)));
                                        }
                                        inv.combined_out[col] = sum;
                                    }
                                }
                            }
                        }
                        const int next_t = detail::readLmFresh(sh.loop_meta, 5) + static_cast<int>(gridDim.x);
                        if (next_t >= detail::readLmFresh(sh.loop_meta, 6))
                            break;
                        __syncthreads();
                        if (tid == 0u)
                            sh.loop_meta[5] = next_t;
                        __syncthreads();
                    }
                    return;
                }
            }

            const bool use_atomic_fold = (n_act > 0) && (d256 <= inv.num_experts);
            const int total_dn_tasks = n_act * d256;

#pragma unroll 1
            for (int task = detail::readCtaIdFresh(); task < total_dn_tasks; task += gd)
            {
                auto *sb = static_cast<unsigned char *>(inv.scratch);
                const int ae = task / d256;
                const int col_tile = task - ae * d256;
                const unsigned col_b = static_cast<unsigned>(col_tile) << 8;
                const int32_t eid = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13])[ae];
                const int32_t slot = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[8 + ae];
                const auto *rt_exp = inv.runtime_layer
                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                const DeviceNativeQuantisedMatrixDesc *d_ptr = rt_exp ? &rt_exp[eid].down : &inv.direct_down_descs[eid];
                const std::size_t rt_half_floats =
                    static_cast<std::size_t>(inv.top_k) * static_cast<std::size_t>(inv.routed_intermediate);
                const float *g_v = reinterpret_cast<const float *>(sb + inv.scratch_off[17]);
                const float *u_v = g_v + rt_half_floats;
                float *dst_row_out = inv.route_partials + static_cast<std::size_t>(slot) * inv.hidden;

                m1_detail::m1DispatchDirectDown<Shard>(
                    *d_ptr, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate, sh, dst_row_out);
                if (use_atomic_fold)
                {
                    __threadfence();
                    __syncthreads();
                    auto *dn_done = reinterpret_cast<std::uint32_t *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[11]);
                    if (tid == 0u)
                        sh.dn1.col_finished = atomicAdd(dn_done + col_tile, 1u) + 1u;
                    __syncthreads();
                    if (sh.dn1.col_finished == static_cast<unsigned>(n_act))
                    {
                        const int col = static_cast<int>(col_b) + static_cast<int>(tid);
                        if (col < inv.hidden)
                        {
                            float sum = 0.0f;
                            for (int s = 0; s < inv.top_k; ++s)
                            {
                                const float wv = inv.routing_weights_out[s];
                                const float pv = __ldcg(inv.route_partials + static_cast<std::size_t>(s) * inv.hidden + col);
                                sum = __fadd_rn(sum, __fmul_rn(wv, pv));
                            }
                            if (inv.routed_out != nullptr)
                                inv.routed_out[col] = sum;
                            if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
                            {
                                const auto *sh_gate_fac = reinterpret_cast<const float *>(
                                    static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[9]);
                                sum = __fadd_rn(sum, __fmul_rn(sh_gate_fac[0], __ldcg(inv.shared_output + col)));
                            }
                            inv.combined_out[col] = sum;
                        }
                    }
                    if (task + gd < total_dn_tasks)
                        __syncthreads();
                }
            }

            if (!use_atomic_fold)
            {
                if (n_act > 0)
                    grid.sync();
                const bool has_shared = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
                const auto *sh_gate_fac = reinterpret_cast<const float *>(
                    static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[9]);
                for (int col = detail::readCtaIdFresh() * 256 + static_cast<int>(tid); col < inv.hidden; col += gd * 256)
                {
                    float sum = 0.0f;
                    for (int slot = 0; slot < inv.top_k; ++slot)
                    {
                        const float wv = inv.routing_weights_out[slot];
                        const float pv = inv.route_partials[static_cast<std::size_t>(slot) * inv.hidden + col];
                        sum = __fadd_rn(sum, __fmul_rn(wv, pv));
                    }
                    if (inv.routed_out != nullptr)
                        inv.routed_out[col] = sum;
                    if (has_shared)
                        sum = __fadd_rn(sum, __fmul_rn(sh_gate_fac[0], inv.shared_output[col]));
                    inv.combined_out[col] = sum;
                }
            }
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn
