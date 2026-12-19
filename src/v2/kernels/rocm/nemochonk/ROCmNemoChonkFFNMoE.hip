/**
 * @file ROCmNemoChonkFFNMoE.hip
 * @brief Persistent cooperative ROCm/HIP megakernel for NemoChonk Dense FFN and
 *        Latent Shortcut MoE (clamped ReLU^2, single fused AllReduce output).
 */
#include "ROCmNemoChonkMegakernels.h"
#include "ROCmNemoChonkCommon.cuh"
#include <stdexcept>

namespace llaminar2::rocm::nemochonk
{
    namespace
    {
        constexpr int kFFNThreads = 256;

        /**
         * @brief Zero-barrier 1-wave64 register-resident deterministic top-K router (`E <= 512`, 0-ULP!).
         *
         * Each wave64 owns one token row `m`, holding `E <= 512` scores & probs in 8 registers/lane
         * (`e = lane + i * 64`). Finds Top-K with ZERO `__syncthreads()` and ZERO LDS!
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
            float expert_scale)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
            const int wave_id = gtid >> 6;
            const int total_waves = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 6;
            const int lane = tid & 63;

            if (E <= 512 && K <= 16)
            {
                for (int m = wave_id; m < M; m += total_waves)
                {
                    const float *lm = router_logits + static_cast<size_t>(m) * E;
                    int32_t *ids = topk_ids + static_cast<size_t>(m) * K;
                    float *ws = topk_w + static_cast<size_t>(m) * K;

                    float sc[8];
                    float pr[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        const int e = (i << 6) + lane;
                        if (e < E)
                        {
                            const float l = lm[e];
                            const float p = 1.0f / (1.0f + expf(-l));
                            const float bias = router_bias ? router_bias[e] : 0.0f;
                            pr[i] = p;
                            sc[i] = (router_bias_on_logits ? l : p) + bias;
                        }
                        else
                        {
                            pr[i] = 0.0f;
                            sc[i] = -INFINITY;
                        }
                    }

                    float w_sum = 0.0f;
                    for (int k = 0; k < K; ++k)
                    {
                        float bv = sc[0];
                        int bi = lane;
                        float bp = pr[0];
#pragma unroll
                        for (int i = 1; i < 8; ++i)
                        {
                            const int e = (i << 6) + lane;
                            if (sc[i] > bv || (sc[i] == bv && e < bi))
                            {
                                bv = sc[i];
                                bi = e;
                                bp = pr[i];
                            }
                        }
#pragma unroll
                        for (int off = 32; off > 0; off >>= 1)
                        {
                            const float ov = __shfl_xor(bv, off, 64);
                            const int oi = __shfl_xor(bi, off, 64);
                            const float op = __shfl_xor(bp, off, 64);
                            if (ov > bv || (ov == bv && oi < bi))
                            {
                                bv = ov;
                                bi = oi;
                                bp = op;
                            }
                        }
                        if (lane == 0)
                        {
                            ids[k] = bi;
                            ws[k] = bp;
                            w_sum += bp;
                        }
                        if ((bi & 63) == lane)
                        {
                            const int wi = bi >> 6;
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                if (i == wi)
                                    sc[i] = -INFINITY;
                        }
                    }
                    if (lane == 0)
                    {
                        const float inv_sum = (expert_norm ? (1.0f / fmaxf(w_sum, 1e-20f)) : 1.0f) * expert_scale;
                        for (int k = 0; k < K; ++k)
                            ws[k] *= inv_sum;
                    }
                }
                return;
            }

            // General fallback for E > 512 or K > 16 (zero local arrays!)
            for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x))
            {
                if (tid != 0)
                    continue;
                const float *lm = router_logits + static_cast<size_t>(m) * E;
                int32_t *ids = topk_ids + static_cast<size_t>(m) * K;
                float *ws = topk_w + static_cast<size_t>(m) * K;
                for (int k = 0; k < K; ++k) { ids[k] = -1; ws[k] = -INFINITY; }
                for (int e = 0; e < E; ++e)
                {
                    const float l = lm[e];
                    const float p = 1.0f / (1.0f + expf(-l));
                    const float bias = router_bias ? router_bias[e] : 0.0f;
                    const float s = (router_bias_on_logits ? l : p) + bias;
                    if (s > ws[K - 1] || (s == ws[K - 1] && e < ids[K - 1]))
                    {
                        int pos = K - 1;
                        while (pos > 0 && (s > ws[pos - 1] || (s == ws[pos - 1] && e < ids[pos - 1])))
                        {
                            ws[pos] = ws[pos - 1];
                            ids[pos] = ids[pos - 1];
                            --pos;
                        }
                        ws[pos] = s;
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

        /** @brief Coalesced 4-col x 16-K-split wave64 routed UP for decode / MTP verifier (M < 16). */
        /** @brief Quantize only locally-owned routed_hidden slots [M*K, F_exp] -> Q8 (skips q8_sums when kFastOnly!). */
        template <bool kNeedSums = true>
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
            const int global_subwarp = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
            const int total_subwarps = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;

            for (int blk = global_subwarp; blk < total_blocks; blk += total_subwarps)
            {
                const int slot = blk / nb;
                if (routed_up_exps[topk_ids[slot]].rows <= 0)
                    continue;
                const int kb = blk - slot * nb;
                const float v = x[static_cast<size_t>(slot) * K_dim + (kb << 5) + lane];
                const float amax = warp32ReduceMax(fabsf(v));
                const float scale = ::llaminar2::device_q8_activation_contract::scale(amax);
                const int8_t q = static_cast<int8_t>(::llaminar2::device_q8_activation_contract::quantize(v, scale));
                q8_codes[static_cast<size_t>(blk) * 32u + lane] = q;
                if constexpr (kNeedSums)
                {
                    const int qi = static_cast<int>(q);
                    int s8 = qi;
                    s8 += __shfl_xor(s8, 1, 32);
                    s8 += __shfl_xor(s8, 2, 32);
                    s8 += __shfl_xor(s8, 4, 32);
                    if ((lane & 7) == 0)
                        q8_sums[static_cast<size_t>(blk) * 4u + (lane >> 3)] = s8;
                }
                if (lane == 0)
                    q8_scales[blk] = scale;
            }
        }

        /** @brief Zero-hole 16-col x 4-K (MXFP4) / 8-col x 2-half x 4-K (Q8_0) wave64 routed UP (M < 16). */
        template <bool kFastOnly>
        __device__ __forceinline__ void cooperativeRoutedUp(
            ::llaminar2::NativeEmbeddingIQTables iq_tables,
            const MatrixDesc *__restrict__ routed_up_exps,
            const int32_t *__restrict__ topk_ids,
            const float *__restrict__ latent,
            const int8_t *__restrict__ q8_codes,
            const float *__restrict__ q8_scales,
            const int32_t *__restrict__ q8_sums,
            float *__restrict__ routed_hidden,
            int M,
            int K,
            int D,
            int F_exp,
            float relu_clamp,
            int wave_id_override = -1,
            int total_waves_override = 0)
        {
            constexpr int TILE_COLS = 16;
            const int tid = static_cast<int>(threadIdx.x);
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
            const int wave_id = (wave_id_override >= 0) ? wave_id_override : (gtid >> 6);
            const int total_waves = (total_waves_override > 0) ? total_waves_override : ((static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 6);
            const int lane = tid & 63;
            const int q = lane >> 4;        // 0..3 K-split
            const int in_q = lane & 15;     // 0..15
            const int nb_d = D >> 5;
            const int total_slots = M * K;
            const int col_tiles = (F_exp + TILE_COLS - 1) >> 4;
            const int total_tiles = total_slots * col_tiles;

            for (int tile = wave_id; tile < total_tiles; tile += total_waves)
            {
                const int slot_idx = tile / col_tiles;
                const int ct = tile - slot_idx * col_tiles;
                const int eid = topk_ids[slot_idx];
                const MatrixDesc up_e = routed_up_exps[eid];
                if (up_e.rows <= 0)
                    continue;
                const int m = slot_idx / K;
                const int col_base = ct << 4;

                if (up_e.encoding == MatrixEncoding::NativeQuantised)
                {
                    const uint8_t cb = __builtin_amdgcn_readfirstlane(up_e.nq.codebook_id);
                    if (cb == kNativeQuantisedMXFP4Codebook)
                    {
                        const int col = col_base + in_q;
                        float acc = 0.0f;
                        if (col < up_e.rows && q < nb_d)
                        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            const auto r_pay = fast_gemm_detail::makeNtBufRsrc(up_e.nq.payload);
#endif
                            const auto *sc8 = reinterpret_cast<const std::uint8_t *>(up_e.nq.scales);
                            const std::uint32_t uN = static_cast<std::uint32_t>(up_e.nq.n);
                            const std::uint32_t init_lin = static_cast<std::uint32_t>(q) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            uint4 raw_cur = fast_gemm_detail::loadBufNt4(r_pay, init_lin * 16u);
#else
                            uint4 raw_cur = pu::loadMaybeNTU4<true>(up_e.nq.payload + static_cast<size_t>(init_lin) * 16u);
#endif
                            std::uint8_t sc_cur = sc8[init_lin];
                            for (int kb = q; kb < nb_d; kb += 4)
                            {
                                // Load VMEM activation scale BEFORE next-iter NT HBM2 prefetch (keeps vmcnt non-blocking, +0 extra VGPRs!)
                                const int ablk = m * nb_d + kb;
                                const float a_sc = q8_scales[ablk];
                                const int kb_nxt = kb + 4;
                                uint4 raw_nxt{};
                                std::uint8_t sc_nxt = 0u;
                                if (kb_nxt < nb_d)
                                {
                                    const std::uint32_t nxt_lin = static_cast<std::uint32_t>(kb_nxt) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                    raw_nxt = fast_gemm_detail::loadBufNt4(r_pay, nxt_lin * 16u);
#else
                                    raw_nxt = pu::loadMaybeNTU4<true>(up_e.nq.payload + static_cast<size_t>(nxt_lin) * 16u);
#endif
                                    sc_nxt = sc8[nxt_lin];
                                }
                                const float w_scale = ::llaminar2::native_quantised_scale::e8m0Scale(sc_cur);
                                int32_t w[8];
                                fast_gemm_detail::fastMXFP4Decode16B(raw_cur, w);
                                const uint4 a0 = fast_gemm_detail::loadSAddrU4(q8_codes, static_cast<std::uint32_t>(ablk) * 32u);
                                const uint4 a1 = fast_gemm_detail::loadSAddrU4(q8_codes, static_cast<std::uint32_t>(ablk) * 32u + 16u);
                                int32_t dot = 0;
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[0], static_cast<int32_t>(a0.x), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[1], static_cast<int32_t>(a0.y), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[2], static_cast<int32_t>(a0.z), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[3], static_cast<int32_t>(a0.w), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[4], static_cast<int32_t>(a1.x), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[5], static_cast<int32_t>(a1.y), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[6], static_cast<int32_t>(a1.z), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[7], static_cast<int32_t>(a1.w), dot);
                                const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                    ::llaminar2::device_fp32_contract::multiply(w_scale, a_sc),
                                    static_cast<float>(dot));
                                acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                                raw_cur = raw_nxt;
                                sc_cur = sc_nxt;
                            }
                        }
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 32, 64));
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 16, 64));
                        if (q == 0 && col < F_exp)
                            routed_hidden[static_cast<size_t>(slot_idx) * F_exp + col] =
                                (col < up_e.rows) ? clampedReluSqr(acc, relu_clamp) : 0.0f;
                        continue;
                    }
                    if (cb == 19u)
                    {
                        const int c8 = in_q >> 1;
                        const int h = in_q & 1;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        const auto r_pay = fast_gemm_detail::makeNtBufRsrc(up_e.nq.payload);
                        const auto r_sc = fast_gemm_detail::makeNtBufRsrc(up_e.nq.scales);
#endif
                        const auto *sc16 = static_cast<const std::uint16_t *>(up_e.nq.scales);
                        for (int sub = 0; sub < 2; ++sub)
                        {
                            const int col = col_base + sub * 8 + c8;
                            float acc = 0.0f;
                            if (col < up_e.rows)
                            {
                                for (int kb = q; kb < nb_d; kb += 4)
                                {
                                    const std::uint32_t linear = static_cast<std::uint32_t>(kb) * static_cast<std::uint32_t>(up_e.nq.n) +
                                                                 static_cast<std::uint32_t>(col);
                                    const std::uint32_t pay_off = linear * 32u + static_cast<std::uint32_t>(h) * 16u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                    const uint4 w4 = fast_gemm_detail::loadBufNt4(r_pay, pay_off);
                                    const float w_scale = (h == 0)
                                        ? __half2float(__ushort_as_half(fast_gemm_detail::loadBufNt16(r_sc, linear * 2u)))
                                        : 0.0f;
#else
                                    const uint4 w4 = pu::loadMaybeNTU4<true>(up_e.nq.payload + pay_off);
                                    const float w_scale = (h == 0) ? __half2float(__ushort_as_half(sc16[linear])) : 0.0f;
#endif
                                    const int ablk = m * nb_d + kb;
                                    const uint4 a4 = *reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u + static_cast<size_t>(h) * 16u);
                                    int32_t dot = 0;
                                    dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4.x), static_cast<int32_t>(a4.x), dot);
                                    dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4.y), static_cast<int32_t>(a4.y), dot);
                                    dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4.z), static_cast<int32_t>(a4.z), dot);
                                    dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4.w), static_cast<int32_t>(a4.w), dot);
                                    dot += __shfl_xor(dot, 1, 64);
                                    if (h == 0)
                                    {
                                        const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                            ::llaminar2::device_fp32_contract::multiply(w_scale, q8_scales[ablk]),
                                            static_cast<float>(dot));
                                        acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                                    }
                                }
                            }
                            acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 32, 64));
                            acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 16, 64));
                            if (q == 0 && h == 0 && col < F_exp)
                                routed_hidden[static_cast<size_t>(slot_idx) * F_exp + col] =
                                    (col < up_e.rows) ? clampedReluSqr(acc, relu_clamp) : 0.0f;
                        }
                        continue;
                    }
                    if constexpr (!kFastOnly)
                    {
                        rocm_q8_residual::NativeDecoder decoder(iq_tables);
                        const int clane4 = lane & 3;
                        const int klane16 = lane >> 2;
                        for (int sub = 0; sub < 4; ++sub)
                        {
                            const int col = col_base + sub * 4 + clane4;
                            float acc[1] = {0.0f};
                            if (col < up_e.rows)
                            {
                                for (int kb = klane16; kb < nb_d; kb += 16)
                                    evalUniversalBlockRows<1>(decoder, up_e.nq, col, kb, q8_codes, q8_scales, q8_sums, m, 1, nb_d, acc);
                            }
                            float s = acc[0];
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 32, 64));
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 16, 64));
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 8, 64));
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 4, 64));
                            if (klane16 == 0 && col < F_exp)
                                routed_hidden[static_cast<size_t>(slot_idx) * F_exp + col] =
                                    (col < up_e.rows) ? clampedReluSqr(s, relu_clamp) : 0.0f;
                        }
                    }
                }
                else if (up_e.encoding == MatrixEncoding::FP32)
                {
                    const int col = col_base + in_q;
                    float acc = 0.0f;
                    if (col < up_e.rows)
                    {
                        const float *xm = latent + static_cast<size_t>(m) * D;
                        const float *wc = static_cast<const float *>(up_e.floating_data) + static_cast<size_t>(col) * D;
                        for (int d = q; d < D; d += 4)
                            acc = ::llaminar2::device_fp32_contract::add(acc, ::llaminar2::device_fp32_contract::multiply(xm[d], wc[d]));
                    }
                    acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 32, 64));
                    acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 16, 64));
                    if (q == 0 && col < F_exp)
                        routed_hidden[static_cast<size_t>(slot_idx) * F_exp + col] =
                            (col < up_e.rows) ? clampedReluSqr(acc, relu_clamp) : 0.0f;
                }
            }
        }

        /** @brief Zero-hole 1-wave64-per-16-col 1-ahead pipelined routed DOWN (M < 16, ZERO __syncthreads!). */
        template <bool kFastOnly>
        __device__ __forceinline__ void cooperativeRoutedDown(
            ::llaminar2::NativeEmbeddingIQTables iq_tables,
            const MatrixDesc *__restrict__ routed_down_exps,
            const int32_t *__restrict__ topk_ids,
            const float *__restrict__ routed_hidden,
            const int8_t *__restrict__ q8_codes,
            const float *__restrict__ q8_scales,
            const int32_t *__restrict__ q8_sums,
            float *__restrict__ routed_slot_out,
            int M,
            int K,
            int D,
            int F_exp)
        {
            constexpr int TILE_COLS = 8;
            const int tid = static_cast<int>(threadIdx.x);
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
            const int wave_id = gtid >> 6;
            const int total_waves = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 6;
            const int lane = tid & 63;
            const int q8 = lane >> 3;         // 0..7 K-split for 8-col MXFP4
            const int c8 = lane & 7;          // 0..7 col for 8-col MXFP4
            const int q4 = lane >> 4;         // 0..3 K-split for 8-col Q8_0
            const int in_q16 = lane & 15;     // 0..15
            const int nb_f = F_exp >> 5;
            const int total_slots = M * K;
            const int col_tiles = (D + TILE_COLS - 1) >> 3;
            const int total_tiles = total_slots * col_tiles;

            for (int tile = wave_id; tile < total_tiles; tile += total_waves)
            {
                const int slot_idx = tile / col_tiles;
                const int ct = tile - slot_idx * col_tiles;
                const int eid = topk_ids[slot_idx];
                const MatrixDesc dn_e = routed_down_exps[eid];
                if (dn_e.rows <= 0 || dn_e.cols <= 0)
                    continue;
                const int col_base = ct << 3;

                if (dn_e.encoding == MatrixEncoding::NativeQuantised)
                {
                    const uint8_t cb = __builtin_amdgcn_readfirstlane(dn_e.nq.codebook_id);
                    if (cb == kNativeQuantisedMXFP4Codebook)
                    {
                        const int col = col_base + c8;
                        float acc = 0.0f;
                        if (col < D && q8 < nb_f)
                        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            const auto r_pay = fast_gemm_detail::makeNtBufRsrc(dn_e.nq.payload);
#endif
                            const auto *sc8 = reinterpret_cast<const std::uint8_t *>(dn_e.nq.scales);
                            const std::uint32_t uN = static_cast<std::uint32_t>(dn_e.nq.n);
                            const std::uint32_t init_lin = static_cast<std::uint32_t>(q8) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            uint4 raw_cur = fast_gemm_detail::loadBufNt4(r_pay, init_lin * 16u);
#else
                            uint4 raw_cur = pu::loadMaybeNTU4<true>(dn_e.nq.payload + static_cast<size_t>(init_lin) * 16u);
#endif
                            std::uint8_t sc_cur = sc8[init_lin];
                            for (int kb = q8; kb < nb_f; kb += 8)
                            {
                                // Load VMEM activation scale BEFORE next-iter NT HBM2 prefetch (keeps vmcnt non-blocking, +0 extra VGPRs!)
                                const int ablk = slot_idx * nb_f + kb;
                                const float a_sc = q8_scales[ablk];
                                const int kb_nxt = kb + 8;
                                uint4 raw_nxt{};
                                std::uint8_t sc_nxt = 0u;
                                if (kb_nxt < nb_f)
                                {
                                    const std::uint32_t nxt_lin = static_cast<std::uint32_t>(kb_nxt) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                    raw_nxt = fast_gemm_detail::loadBufNt4(r_pay, nxt_lin * 16u);
#else
                                    raw_nxt = pu::loadMaybeNTU4<true>(dn_e.nq.payload + static_cast<size_t>(nxt_lin) * 16u);
#endif
                                    sc_nxt = sc8[nxt_lin];
                                }
                                const float w_scale = ::llaminar2::native_quantised_scale::e8m0Scale(sc_cur);
                                int32_t w[8];
                                fast_gemm_detail::fastMXFP4Decode16B(raw_cur, w);
                                const uint4 a0 = fast_gemm_detail::loadSAddrU4(q8_codes, static_cast<std::uint32_t>(ablk) * 32u);
                                const uint4 a1 = fast_gemm_detail::loadSAddrU4(q8_codes, static_cast<std::uint32_t>(ablk) * 32u + 16u);
                                int32_t dot = 0;
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[0], static_cast<int32_t>(a0.x), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[1], static_cast<int32_t>(a0.y), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[2], static_cast<int32_t>(a0.z), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[3], static_cast<int32_t>(a0.w), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[4], static_cast<int32_t>(a1.x), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[5], static_cast<int32_t>(a1.y), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[6], static_cast<int32_t>(a1.z), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(w[7], static_cast<int32_t>(a1.w), dot);
                                const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                    ::llaminar2::device_fp32_contract::multiply(w_scale, a_sc),
                                    static_cast<float>(dot));
                                acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                                raw_cur = raw_nxt;
                                sc_cur = sc_nxt;
                            }
                        }
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 32, 64));
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 16, 64));
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 8, 64));
                        if (q8 == 0 && col < D)
                            routed_slot_out[static_cast<size_t>(slot_idx) * D + col] = acc;
                        continue;
                    }
                    if (cb == 19u)
                    {
                        const int c_q8 = in_q16 >> 1;
                        const int h = in_q16 & 1;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        const auto r_pay = fast_gemm_detail::makeNtBufRsrc(dn_e.nq.payload);
                        const auto r_sc = fast_gemm_detail::makeNtBufRsrc(dn_e.nq.scales);
#endif
                        const auto *sc16 = static_cast<const std::uint16_t *>(dn_e.nq.scales);
                        const int col = col_base + c_q8;
                        float acc = 0.0f;
                        if (col < D)
                        {
                            for (int kb = q4; kb < nb_f; kb += 4)
                            {
                                const std::uint32_t linear = static_cast<std::uint32_t>(kb) * static_cast<std::uint32_t>(dn_e.nq.n) +
                                                             static_cast<std::uint32_t>(col);
                                const std::uint32_t pay_off = linear * 32u + static_cast<std::uint32_t>(h) * 16u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                const uint4 w4 = fast_gemm_detail::loadBufNt4(r_pay, pay_off);
                                const float w_scale = (h == 0)
                                    ? __half2float(__ushort_as_half(fast_gemm_detail::loadBufNt16(r_sc, linear * 2u)))
                                    : 0.0f;
#else
                                const uint4 w4 = pu::loadMaybeNTU4<true>(dn_e.nq.payload + pay_off);
                                const float w_scale = (h == 0) ? __half2float(__ushort_as_half(sc16[linear])) : 0.0f;
#endif
                                const int ablk = slot_idx * nb_f + kb;
                                const uint4 a4 = *reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u + static_cast<size_t>(h) * 16u);
                                int32_t dot = 0;
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4.x), static_cast<int32_t>(a4.x), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4.y), static_cast<int32_t>(a4.y), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4.z), static_cast<int32_t>(a4.z), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w4.w), static_cast<int32_t>(a4.w), dot);
                                dot += __shfl_xor(dot, 1, 64);
                                if (h == 0)
                                {
                                    const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                        ::llaminar2::device_fp32_contract::multiply(w_scale, q8_scales[ablk]),
                                        static_cast<float>(dot));
                                    acc = ::llaminar2::device_fp32_contract::add(acc, contrib);
                                }
                            }
                        }
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 32, 64));
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 16, 64));
                        if (q4 == 0 && h == 0 && col < D)
                            routed_slot_out[static_cast<size_t>(slot_idx) * D + col] = acc;
                        continue;
                    }
                    if constexpr (!kFastOnly)
                    {
                        rocm_q8_residual::NativeDecoder decoder(iq_tables);
                        const int clane4 = lane & 3;
                        const int klane16 = lane >> 2;
                        for (int sub = 0; sub < 2; ++sub)
                        {
                            const int col = col_base + sub * 4 + clane4;
                            float acc[1] = {0.0f};
                            if (col < D)
                            {
                                for (int kb = klane16; kb < nb_f; kb += 16)
                                    evalUniversalBlockRows<1>(decoder, dn_e.nq, col, kb, q8_codes, q8_scales, q8_sums, slot_idx, 1, nb_f, acc);
                            }
                            float s = acc[0];
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 32, 64));
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 16, 64));
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 8, 64));
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor(s, 4, 64));
                            if (klane16 == 0 && col < D)
                                routed_slot_out[static_cast<size_t>(slot_idx) * D + col] = s;
                        }
                    }
                }
                else if (dn_e.encoding == MatrixEncoding::FP32)
                {
                    const int col = col_base + c8;
                    float acc = 0.0f;
                    if (col < D)
                    {
                        const float *xm = routed_hidden + static_cast<size_t>(slot_idx) * F_exp;
                        const float *wc = static_cast<const float *>(dn_e.floating_data) + static_cast<size_t>(col) * F_exp;
                        for (int f = q8; f < F_exp; f += 8)
                            acc = ::llaminar2::device_fp32_contract::add(acc, ::llaminar2::device_fp32_contract::multiply(xm[f], wc[f]));
                    }
                    acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 32, 64));
                    acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 16, 64));
                    acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor(acc, 8, 64));
                    if (q8 == 0 && col < D)
                        routed_slot_out[static_cast<size_t>(slot_idx) * D + col] = acc;
                }
            }
        }

        /** @brief Deterministic in-kernel expert bucketing + fused 64x64/RT_B=16 Routed UP->Q8 & DOWN (ZERO routed_hidden roundtrip!). */
        template <bool kFastOnly>
        __device__ __forceinline__ void cooperativeBucketedRoutedUpDown(
            const ROCmGridSync &grid,
            ::llaminar2::NativeEmbeddingIQTables iq_tables,
            NemoChonkPrefillGemmShared *s_gemm,
            const MatrixDesc *__restrict__ routed_up_exps,
            const MatrixDesc *__restrict__ routed_down_exps,
            const int32_t *__restrict__ topk_ids,
            const float *__restrict__ latent,
            const int8_t *__restrict__ q8_in_codes,
            const float *__restrict__ q8_in_scales,
            const int32_t *__restrict__ q8_in_sums,
            int8_t *__restrict__ q8_codes,
            float *__restrict__ q8_scales,
            int32_t *__restrict__ q8_sums,
            float *__restrict__ routed_hidden,
            float *__restrict__ routed_slot_out,
            int32_t *__restrict__ bucket_scratch,
            int M,
            int E,
            int K,
            int D,
            int F_exp,
            float relu_clamp)
        {
            const int total_slots = M * K;
            int32_t *exp_counts = bucket_scratch;
            int32_t *exp_offsets = exp_counts + E;
            int32_t *heavy_exps = exp_offsets + E + 1;
            int32_t *heavy_tile_prefix = heavy_exps + E;
            int32_t *heavy_meta = heavy_tile_prefix + E + 1;
            int32_t *sorted_slots = heavy_meta + 8;
            int32_t *sorted_rows = sorted_slots + total_slots;

            const int tid = static_cast<int>(threadIdx.x);
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
            const int gstride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
            const int wave_id = gtid >> 6;
            const int total_waves = gstride >> 6;
            const int lane = tid & 63;

            // 1. Deterministic 0-atomic count per locally-owned expert (skips 75% non-local experts on TP=4!)
            for (int e = wave_id; e < E; e += total_waves)
            {
                if (routed_up_exps[e].rows <= 0)
                {
                    if (lane == 0)
                        exp_counts[e] = 0;
                    continue;
                }
                int cnt = 0;
                for (int s = lane; s < total_slots; s += 64)
                    cnt += (topk_ids[s] == e) ? 1 : 0;
                // Wave64 sum
                cnt += __shfl_xor(cnt, 32, 64);
                cnt += __shfl_xor(cnt, 16, 64);
                cnt += __shfl_xor(cnt, 8, 64);
                cnt += __shfl_xor(cnt, 4, 64);
                cnt += __shfl_xor(cnt, 2, 64);
                cnt += __shfl_xor(cnt, 1, 64);
                if (lane == 0)
                    exp_counts[e] = cnt;
            }
            grid.sync();

            // 2. Exclusive prefix sum + batched heavy-expert tile prefix (c >= 9) for UP (MXFP4 & Q8_0!) on block 0, thread 0
            constexpr int kHeavyMin = 9;
            const int up_n_tiles = (F_exp + 63) >> 6;
            if (blockIdx.x == 0 && tid == 0)
            {
                int acc = 0;
                int n_hm = 0, t_hm = 0;
                int heavy_cb = -1;
                for (int e = 0; e < E; ++e)
                {
                    exp_offsets[e] = acc;
                    const int c = exp_counts[e];
                    acc += c;
                    if (s_gemm != nullptr && c >= kHeavyMin)
                    {
                        const MatrixDesc &up_e = routed_up_exps[e];
                        if (up_e.encoding == MatrixEncoding::NativeQuantised && up_e.rows == F_exp &&
                            (up_e.nq.codebook_id == kNativeQuantisedMXFP4Codebook || up_e.nq.codebook_id == 19u))
                        {
                            if (heavy_cb < 0)
                                heavy_cb = static_cast<int>(up_e.nq.codebook_id);
                            if (static_cast<int>(up_e.nq.codebook_id) == heavy_cb)
                            {
                                heavy_exps[n_hm] = e;
                                heavy_tile_prefix[n_hm] = t_hm;
                                t_hm += ((c + 63) >> 6) * up_n_tiles;
                                ++n_hm;
                            }
                        }
                    }
                }
                exp_offsets[E] = acc;
                heavy_tile_prefix[n_hm] = t_hm;
                heavy_meta[0] = n_hm;
                heavy_meta[1] = t_hm;
                heavy_meta[2] = heavy_cb;
            }
            grid.sync();

            // 3. Deterministic ascending-slot scatter per expert (1 thread per expert, <4 us)
            for (int e = gtid; e < E; e += gstride)
            {
                int pos = exp_offsets[e];
                const int end = exp_offsets[e + 1];
                if (pos < end)
                {
                    for (int s = 0; s < total_slots; ++s)
                    {
                        if (topk_ids[s] == e)
                        {
                            sorted_slots[pos] = s;
                            sorted_rows[pos] = s / K;
                            ++pos;
                        }
                    }
                }
            }
            grid.sync();

            // 4a. Single flat persistent 64x64 ping-pong GEMM batched across ALL heavy MXFP4 or Q8_0 experts -> DIRECT Q8!
            const int up_heavy_cb = heavy_meta[2];
            if (s_gemm != nullptr)
            {
                const int n_hm = heavy_meta[0];
                const int t_hm = heavy_meta[1];
                if (n_hm > 0 && t_hm > 0)
                {
                    if (up_heavy_cb == static_cast<int>(kNativeQuantisedMXFP4Codebook))
                    {
                        phaseFastBatchedRoutedGemm64x64<true, true>(
                            *s_gemm, q8_in_codes, q8_in_scales,
                            routed_up_exps, exp_offsets, heavy_exps, heavy_tile_prefix, n_hm, t_hm,
                            nullptr, F_exp, D, F_exp,
                            sorted_rows, sorted_slots, true, relu_clamp,
                            q8_codes, q8_scales);
                    }
                    else if (up_heavy_cb == 19)
                    {
                        phaseFastBatchedRoutedGemm64x64<false, true>(
                            *s_gemm, q8_in_codes, q8_in_scales,
                            routed_up_exps, exp_offsets, heavy_exps, heavy_tile_prefix, n_hm, t_hm,
                            nullptr, F_exp, D, F_exp,
                            sorted_rows, sorted_slots, true, relu_clamp,
                            q8_codes, q8_scales);
                    }
                }
            }

            // 4b. Coalesced 64-col wave64 RT_B=16 LDS-accumulated Routed UP -> DIRECT Q8 for light experts (1 <= cnt < 16) and other codebooks!
            // Overlays [4 waves][16 rows][64 lanes] = 16 KB inside dead s_gemm so EVERY light expert is decoded ONCE (0 extra VGPRs!)
            rocm_q8_residual::NativeDecoder decoder(iq_tables);
            constexpr int RT_B = 16;
            const int wave_in_cta = tid >> 6;
            float *s_acc_col = reinterpret_cast<float *>(s_gemm) + wave_in_cta * (RT_B * 64) + lane;
            const int nb_d = D >> 5;
            const int nb_f = F_exp >> 5;
            const int up_col_tiles = (F_exp + 63) >> 6;
            const int total_up_expert_tiles = E * up_col_tiles;
            const int sub_blk = lane >> 5;
            const int sub_lane = lane & 31;
            for (int et = wave_id; et < total_up_expert_tiles; et += total_waves)
            {
                const int e = et / up_col_tiles;
                const int ct = et - e * up_col_tiles;
                const int beg = exp_offsets[e];
                const int end = exp_offsets[e + 1];
                if (beg >= end)
                    continue;
                const MatrixDesc up_e = routed_up_exps[e];
                const uint8_t cb = (up_e.encoding == MatrixEncoding::NativeQuantised)
                    ? __builtin_amdgcn_readfirstlane(up_e.nq.codebook_id)
                    : uint8_t{255};
                if (s_gemm != nullptr && (end - beg) >= kHeavyMin && up_e.encoding == MatrixEncoding::NativeQuantised &&
                    up_e.rows == F_exp && static_cast<int>(cb) == up_heavy_cb)
                    continue;
                const int col = (ct << 6) + lane;
                const bool valid_col = (col < F_exp);
                if (!valid_col)
                    continue;
                if constexpr (kFastOnly)
                {
                    if (cb == kNativeQuantisedMXFP4Codebook && col < up_e.rows)
                    {
                        // Single-pass pipelined RT_REG=8 MXFP4 Routed UP -> direct Q8 (reads weights EXACTLY ONCE for all cnt<=8!)
                        constexpr int RT_REG = 8;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        const auto r_pay = fast_gemm_detail::makeNtBufRsrc(up_e.nq.payload);
#endif
                        const auto *sc8 = reinterpret_cast<const std::uint8_t *>(up_e.nq.scales);
                        const std::uint32_t uN = static_cast<std::uint32_t>(up_e.nq.n);
                        const int kb_out = (ct << 1) + sub_blk;
                        const void *q8c_uni = fast_gemm_detail::readfirstlanePtr(q8_in_codes);
                        const void *q8s_uni = fast_gemm_detail::readfirstlanePtr(q8_in_scales);
                        const int beg_u = __builtin_amdgcn_readfirstlane(beg);
                        const int end_u = __builtin_amdgcn_readfirstlane(end);
                        for (int p = beg_u; p < end_u; p += RT_REG)
                        {
                            const int cnt = __builtin_amdgcn_readfirstlane(min(RT_REG, end_u - p));
                            int rows_r[RT_REG];
                            float acc[RT_REG];
#pragma unroll
                            for (int r = 0; r < RT_REG; ++r)
                            {
                                rows_r[r] = __builtin_amdgcn_readfirstlane((r < cnt) ? sorted_rows[p + r] : 0);
                                acc[r] = 0.0f;
                            }
                            const std::uint32_t init_ln = static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            uint4 raw_cur = fast_gemm_detail::loadBufNt4(r_pay, init_ln * 16u);
#else
                            uint4 raw_cur = pu::loadMaybeNTU4<true>(up_e.nq.payload + static_cast<size_t>(init_ln) * 16u);
#endif
                            std::uint8_t sc_cur = sc8[init_ln];
#pragma unroll 1
                            for (int kb = 0; kb < nb_d; ++kb)
                            {
                                const int kb_nxt = kb + 1;
                                uint4 raw_nxt{};
                                std::uint8_t sc_nxt = 0u;
                                if (kb_nxt < nb_d)
                                {
                                    const std::uint32_t nxt_ln = static_cast<std::uint32_t>(kb_nxt) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                    raw_nxt = fast_gemm_detail::loadBufNt4(r_pay, nxt_ln * 16u);
#else
                                    raw_nxt = pu::loadMaybeNTU4<true>(up_e.nq.payload + static_cast<size_t>(nxt_ln) * 16u);
#endif
                                    sc_nxt = sc8[nxt_ln];
                                }
                                const float w_scale = ::llaminar2::native_quantised_scale::e8m0Scale(sc_cur);
                                std::uint32_t w0, w1, w2, w3;
                                fast_gemm_detail::fastMXFP4DecodeWord(raw_cur.x, w0, w1);
                                fast_gemm_detail::fastMXFP4DecodeWord(raw_cur.y, w2, w3);
                                int32_t dot_lo[RT_REG];
#pragma unroll
                                for (int r = 0; r < RT_REG; ++r)
                                {
                                    int32_t d = 0;
                                    if (r < cnt)
                                    {
                                        const std::uint32_t ablk = static_cast<std::uint32_t>(rows_r[r] * nb_d + kb);
                                        const uint4 a0 = fast_gemm_detail::loadSAddrU4(q8c_uni, ablk * 32u);
                                        d = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0), static_cast<int32_t>(a0.x), d);
                                        d = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1), static_cast<int32_t>(a0.y), d);
                                        d = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w2), static_cast<int32_t>(a0.z), d);
                                        d = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w3), static_cast<int32_t>(a0.w), d);
                                    }
                                    dot_lo[r] = d;
                                }
                                fast_gemm_detail::fastMXFP4DecodeWord(raw_cur.z, w0, w1);
                                fast_gemm_detail::fastMXFP4DecodeWord(raw_cur.w, w2, w3);
#pragma unroll
                                for (int r = 0; r < RT_REG; ++r)
                                {
                                    if (r < cnt)
                                    {
                                        const std::uint32_t ablk = static_cast<std::uint32_t>(rows_r[r] * nb_d + kb);
                                        const uint4 a1 = fast_gemm_detail::loadSAddrU4(q8c_uni, ablk * 32u + 16u);
                                        const float a_sc = __uint_as_float(fast_gemm_detail::loadSAddrU32(q8s_uni, ablk * 4u));
                                        int32_t dot = dot_lo[r];
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0), static_cast<int32_t>(a1.x), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1), static_cast<int32_t>(a1.y), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w2), static_cast<int32_t>(a1.z), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w3), static_cast<int32_t>(a1.w), dot);
                                        const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                            ::llaminar2::device_fp32_contract::multiply(w_scale, a_sc),
                                            static_cast<float>(dot));
                                        acc[r] = ::llaminar2::device_fp32_contract::add(acc[r], contrib);
                                    }
                                }
                                raw_cur = raw_nxt;
                                sc_cur = sc_nxt;
                            }
#pragma unroll
                            for (int r = 0; r < RT_REG; ++r)
                            {
                                if (r < cnt)
                                {
                                    const float v = clampedReluSqr(acc[r], relu_clamp);
                                    float am = fabsf(v);
                                    am = fmaxf(am, __shfl_xor(am, 16, 32));
                                    am = fmaxf(am, __shfl_xor(am, 8, 32));
                                    am = fmaxf(am, __shfl_xor(am, 4, 32));
                                    am = fmaxf(am, __shfl_xor(am, 2, 32));
                                    am = fmaxf(am, __shfl_xor(am, 1, 32));
                                    const float sc_q = ::llaminar2::device_q8_activation_contract::scale(am);
                                    const int8_t qv = static_cast<int8_t>(::llaminar2::device_q8_activation_contract::quantize(v, sc_q));
                                    const size_t out_blk = static_cast<size_t>(sorted_slots[p + r]) * nb_f + kb_out;
                                    q8_codes[out_blk * 32u + sub_lane] = qv;
                                    if (sub_lane == 0)
                                        q8_scales[out_blk] = sc_q;
                                }
                            }
                        }
                        continue;
                    }
                }
                for (int p = beg; p < end; p += RT_B)
                {
                    const int cnt = min(RT_B, end - p);
                    for (int r = 0; r < cnt; ++r)
                        s_acc_col[r * 64] = 0.0f;
                    if (col < up_e.rows)
                    {
                        if (up_e.encoding == MatrixEncoding::NativeQuantised)
                        {
                            if (cb == kNativeQuantisedMXFP4Codebook)
                            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                const auto r_pay = fast_gemm_detail::makeNtBufRsrc(up_e.nq.payload);
#endif
                                const auto *sc8 = reinterpret_cast<const std::uint8_t *>(up_e.nq.scales);
                                const std::uint32_t uN = static_cast<std::uint32_t>(up_e.nq.n);
                                for (int kb = 0; kb < nb_d; ++kb)
                                {
                                    const std::uint32_t linear = static_cast<std::uint32_t>(kb) * uN + static_cast<std::uint32_t>(col);
                                    const float w_scale = ::llaminar2::native_quantised_scale::e8m0Scale(sc8[linear]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                    const uint4 raw = fast_gemm_detail::loadBufNt4(r_pay, linear * 16u);
#else
                                    const uint4 raw = pu::loadMaybeNTU4<true>(up_e.nq.payload + static_cast<size_t>(linear) * 16u);
#endif
                                    int32_t w[8];
                                    fast_gemm_detail::fastMXFP4Decode16B(raw, w);
#pragma unroll 1
                                    for (int r = 0; r < cnt; ++r)
                                    {
                                        const int ablk = sorted_rows[p + r] * nb_d + kb;
                                        const uint4 a0 = *reinterpret_cast<const uint4 *>(q8_in_codes + static_cast<size_t>(ablk) * 32u);
                                        const uint4 a1 = *reinterpret_cast<const uint4 *>(q8_in_codes + static_cast<size_t>(ablk) * 32u + 16u);
                                        int32_t dot = 0;
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[0], static_cast<int32_t>(a0.x), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[1], static_cast<int32_t>(a0.y), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[2], static_cast<int32_t>(a0.z), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[3], static_cast<int32_t>(a0.w), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[4], static_cast<int32_t>(a1.x), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[5], static_cast<int32_t>(a1.y), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[6], static_cast<int32_t>(a1.z), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[7], static_cast<int32_t>(a1.w), dot);
                                        const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                            ::llaminar2::device_fp32_contract::multiply(w_scale, q8_in_scales[ablk]),
                                            static_cast<float>(dot));
                                        s_acc_col[r * 64] = ::llaminar2::device_fp32_contract::add(s_acc_col[r * 64], contrib);
                                    }
                                }
                            }
                            else
                            {
                            for (int kb = 0; kb < nb_d; ++kb)
                            {
                                const std::uint32_t linear = static_cast<std::uint32_t>(kb) * static_cast<std::uint32_t>(up_e.nq.n) +
                                                             static_cast<std::uint32_t>(col);
                                if (cb == 19u)
                                {
                                    const uint8_t *pay = up_e.nq.payload + static_cast<size_t>(linear) * 32u;
                                    const uint4 w0 = pu::loadMaybeNTU4<true>(pay);
                                    const uint4 w1 = pu::loadMaybeNTU4<true>(pay + 16);
                                    const float w_scale = decoder.fp16_bits_to_float(
                                        static_cast<const std::uint16_t *>(up_e.nq.scales)[linear]);
#pragma unroll 1
                                    for (int r = 0; r < cnt; ++r)
                                    {
                                        const int ablk = sorted_rows[p + r] * nb_d + kb;
                                        const uint4 a0 = *reinterpret_cast<const uint4 *>(q8_in_codes + static_cast<size_t>(ablk) * 32u);
                                        const uint4 a1 = *reinterpret_cast<const uint4 *>(q8_in_codes + static_cast<size_t>(ablk) * 32u + 16u);
                                        int32_t dot = 0;
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.x), static_cast<int32_t>(a0.x), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.y), static_cast<int32_t>(a0.y), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.z), static_cast<int32_t>(a0.z), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.w), static_cast<int32_t>(a0.w), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.x), static_cast<int32_t>(a1.x), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.y), static_cast<int32_t>(a1.y), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.z), static_cast<int32_t>(a1.z), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.w), static_cast<int32_t>(a1.w), dot);
                                        const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                            ::llaminar2::device_fp32_contract::multiply(w_scale, q8_in_scales[ablk]),
                                            static_cast<float>(dot));
                                        s_acc_col[r * 64] = ::llaminar2::device_fp32_contract::add(s_acc_col[r * 64], contrib);
                                    }
                                }
                                else if constexpr (!kFastOnly)
                                {
                                    // Universal 20-codebook decode once, apply across all cnt active rows!
                                    const pu::UniversalDecodedBlock blk = pu::decodeUniversalWeightBlock<true, true>(
                                        decoder, up_e.nq, static_cast<uint32_t>(kb), static_cast<uint32_t>(col), static_cast<uint32_t>(up_e.nq.n));
                                    const uint32_t kind = blk.flags_qh >> 16u;
#pragma unroll 1
                                    for (int r = 0; r < cnt; ++r)
                                    {
                                        const int ablk = sorted_rows[p + r] * nb_d + kb;
                                        const int32_t *a = reinterpret_cast<const int32_t *>(q8_in_codes + static_cast<size_t>(ablk) * 32u);
                                        const float a_scale = q8_in_scales[ablk];
                                        int32_t dot_lo = 0, dot_hi = 0;
                                        dot_lo = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[0], a[0], dot_lo);
                                        dot_lo = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[1], a[1], dot_lo);
                                        dot_lo = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[2], a[2], dot_lo);
                                        dot_lo = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[3], a[3], dot_lo);
                                        dot_hi = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[4], a[4], dot_hi);
                                        dot_hi = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[5], a[5], dot_hi);
                                        dot_hi = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[6], a[6], dot_hi);
                                        dot_hi = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[7], a[7], dot_hi);
                                        float contrib = 0.0f;
                                        if (kind == pu::kKindSingleSym)
                                        {
                                            contrib = ::llaminar2::device_fp32_contract::multiply(
                                                ::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale),
                                                static_cast<float>(dot_lo + dot_hi));
                                        }
                                        else if (kind == pu::kKindSingleAsym)
                                        {
                                            const int32_t *s4 = q8_in_sums + static_cast<size_t>(ablk) * 4u;
                                            const int32_t sum_a = s4[0] + s4[1] + s4[2] + s4[3];
                                            contrib = ::llaminar2::device_fp32_contract::add(
                                                ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale), static_cast<float>(dot_lo + dot_hi)),
                                                ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.m_lo, a_scale), static_cast<float>(sum_a)));
                                        }
                                        else if (kind == pu::kKindDualSym)
                                        {
                                            contrib = ::llaminar2::device_fp32_contract::add(
                                                ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale), static_cast<float>(dot_lo)),
                                                ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_hi, a_scale), static_cast<float>(dot_hi)));
                                        }
                                        else if (kind == pu::kKindDualAsym)
                                        {
                                            const int32_t *s4 = q8_in_sums + static_cast<size_t>(ablk) * 4u;
                                            contrib = ::llaminar2::device_fp32_contract::add(
                                                ::llaminar2::device_fp32_contract::add(
                                                    ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale), static_cast<float>(dot_lo)),
                                                    ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.m_lo, a_scale), static_cast<float>(s4[0] + s4[1]))),
                                                ::llaminar2::device_fp32_contract::add(
                                                    ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_hi, a_scale), static_cast<float>(dot_hi)),
                                                    ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.m_hi, a_scale), static_cast<float>(s4[2] + s4[3]))));
                                        }
                                        else
                                        {
                                            const uint32_t qh = blk.flags_qh & 0xFFFFu;
                                            const int32_t *s4 = q8_in_sums + static_cast<size_t>(ablk) * 4u;
                                            const float d0 = static_cast<float>(dot_lo) + ((qh & 1u) ? -0.125f : 0.125f) * static_cast<float>(s4[0]) + ((qh & 2u) ? -0.125f : 0.125f) * static_cast<float>(s4[1]);
                                            const float d1 = static_cast<float>(dot_hi) + ((qh & 4u) ? -0.125f : 0.125f) * static_cast<float>(s4[2]) + ((qh & 8u) ? -0.125f : 0.125f) * static_cast<float>(s4[3]);
                                            contrib = ::llaminar2::device_fp32_contract::add(
                                                ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale), d0),
                                                ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_hi, a_scale), d1));
                                        }
                                        s_acc_col[r * 64] = ::llaminar2::device_fp32_contract::add(s_acc_col[r * 64], contrib);
                                    }
                                }
                            }
                            }
                        }
                        else if (up_e.encoding == MatrixEncoding::FP32)
                        {
                            const float *wc = static_cast<const float *>(up_e.floating_data) + static_cast<size_t>(col) * D;
                            for (int d = 0; d < D; ++d)
                            {
                                const float wv = wc[d];
#pragma unroll 1
                                for (int r = 0; r < cnt; ++r)
                                    s_acc_col[r * 64] = ::llaminar2::device_fp32_contract::add(s_acc_col[r * 64], ::llaminar2::device_fp32_contract::multiply(latent[static_cast<size_t>(sorted_rows[p + r]) * D + d], wv));
                            }
                        }
                    }
                    // Fused half-wave32 Q8 quantization directly into q8_codes/q8_scales (+ q8_sums for Universal)!
                    const int kb_out = (ct << 1) + sub_blk;
                    for (int r = 0; r < cnt; ++r)
                    {
                        const float v = (col < up_e.rows) ? clampedReluSqr(s_acc_col[r * 64], relu_clamp) : 0.0f;
                        float am = fabsf(v);
                        am = fmaxf(am, __shfl_xor(am, 16, 32));
                        am = fmaxf(am, __shfl_xor(am, 8, 32));
                        am = fmaxf(am, __shfl_xor(am, 4, 32));
                        am = fmaxf(am, __shfl_xor(am, 2, 32));
                        am = fmaxf(am, __shfl_xor(am, 1, 32));
                        const float sc_q = ::llaminar2::device_q8_activation_contract::scale(am);
                        const int8_t qv = static_cast<int8_t>(::llaminar2::device_q8_activation_contract::quantize(v, sc_q));
                        const size_t out_blk = static_cast<size_t>(sorted_slots[p + r]) * nb_f + kb_out;
                        q8_codes[out_blk * 32u + sub_lane] = qv;
                        if constexpr (!kFastOnly)
                        {
                            int s8 = static_cast<int>(qv);
                            s8 += __shfl_xor(s8, 1, 32);
                            s8 += __shfl_xor(s8, 2, 32);
                            s8 += __shfl_xor(s8, 4, 32);
                            if ((sub_lane & 7) == 0)
                                q8_sums[out_blk * 4u + (sub_lane >> 3)] = s8;
                        }
                        if (sub_lane == 0)
                            q8_scales[out_blk] = sc_q;
                    }
                }
            }

            // 5. Build heavy DOWN tile prefix (c >= 9, MXFP4 or Q8_0 -> 100% CU saturation!)
            const int dn_n_tiles = (D + 63) >> 6;
            if (s_gemm != nullptr && blockIdx.x == 0 && tid == 0)
            {
                int n_hm = 0, t_hm = 0;
                int heavy_cb = -1;
                for (int e = 0; e < E; ++e)
                {
                    const int c = exp_offsets[e + 1] - exp_offsets[e];
                    if (c >= kHeavyMin)
                    {
                        const MatrixDesc &dn_e = routed_down_exps[e];
                        if (dn_e.encoding == MatrixEncoding::NativeQuantised && dn_e.rows == D && dn_e.cols == F_exp &&
                            (dn_e.nq.codebook_id == kNativeQuantisedMXFP4Codebook || dn_e.nq.codebook_id == 19u))
                        {
                            if (heavy_cb < 0)
                                heavy_cb = static_cast<int>(dn_e.nq.codebook_id);
                            if (static_cast<int>(dn_e.nq.codebook_id) == heavy_cb)
                            {
                                heavy_exps[n_hm] = e;
                                heavy_tile_prefix[n_hm] = t_hm;
                                t_hm += ((c + 63) >> 6) * dn_n_tiles;
                                ++n_hm;
                            }
                        }
                    }
                }
                heavy_tile_prefix[n_hm] = t_hm;
                heavy_meta[0] = n_hm;
                heavy_meta[1] = t_hm;
                heavy_meta[2] = heavy_cb;
            }
            grid.sync();

            // 6a. Single flat persistent 64x64 ping-pong GEMM batched across ALL heavy MXFP4 or Q8_0 experts DOWN!
            const int dn_heavy_cb = heavy_meta[2];
            if (s_gemm != nullptr)
            {
                const int n_hm = heavy_meta[0];
                const int t_hm = heavy_meta[1];
                if (n_hm > 0 && t_hm > 0)
                {
                    if (dn_heavy_cb == static_cast<int>(kNativeQuantisedMXFP4Codebook))
                    {
                        phaseFastBatchedRoutedGemm64x64<true, false>(
                            *s_gemm, q8_codes, q8_scales,
                            routed_down_exps, exp_offsets, heavy_exps, heavy_tile_prefix, n_hm, t_hm,
                            routed_slot_out, D, F_exp, D,
                            sorted_slots, sorted_slots, false, 0.0f);
                    }
                    else if (dn_heavy_cb == 19)
                    {
                        phaseFastBatchedRoutedGemm64x64<false, false>(
                            *s_gemm, q8_codes, q8_scales,
                            routed_down_exps, exp_offsets, heavy_exps, heavy_tile_prefix, n_hm, t_hm,
                            routed_slot_out, D, F_exp, D,
                            sorted_slots, sorted_slots, false, 0.0f);
                    }
                }
            }

            // 6b. Coalesced 64-col wave64 Routed DOWN for light experts (1 <= cnt <= 8) and other 18 codebooks
            const int dn_col_tiles = (D + 63) >> 6;
            const int total_dn_expert_tiles = E * dn_col_tiles;
            for (int et = wave_id; et < total_dn_expert_tiles; et += total_waves)
            {
                const int e = et / dn_col_tiles;
                const int ct = et - e * dn_col_tiles;
                const int beg = exp_offsets[e];
                const int end = exp_offsets[e + 1];
                if (beg >= end)
                    continue;
                const MatrixDesc dn_e = routed_down_exps[e];
                const uint8_t cb = (dn_e.encoding == MatrixEncoding::NativeQuantised)
                    ? __builtin_amdgcn_readfirstlane(dn_e.nq.codebook_id)
                    : uint8_t{255};
                if (s_gemm != nullptr && (end - beg) >= kHeavyMin && dn_e.encoding == MatrixEncoding::NativeQuantised &&
                    dn_e.rows == D && dn_e.cols == F_exp && static_cast<int>(cb) == dn_heavy_cb)
                    continue;
                const int col = (ct << 6) + lane;
                if (col >= D)
                    continue;
                if constexpr (kFastOnly)
                {
                    if (cb == kNativeQuantisedMXFP4Codebook && dn_e.rows > 0 && dn_e.cols > 0)
                    {
                        // Single-pass pipelined RT_REG=8 MXFP4 Routed DOWN (reads weights EXACTLY ONCE for all cnt<=8!)
                        constexpr int RT_REG = 8;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        const auto r_pay = fast_gemm_detail::makeNtBufRsrc(dn_e.nq.payload);
#endif
                        const auto *sc8 = reinterpret_cast<const std::uint8_t *>(dn_e.nq.scales);
                        const std::uint32_t uN = static_cast<std::uint32_t>(dn_e.nq.n);
                        const void *q8c_uni = fast_gemm_detail::readfirstlanePtr(q8_codes);
                        const void *q8s_uni = fast_gemm_detail::readfirstlanePtr(q8_scales);
                        const int beg_u = __builtin_amdgcn_readfirstlane(beg);
                        const int end_u = __builtin_amdgcn_readfirstlane(end);
                        for (int p = beg_u; p < end_u; p += RT_REG)
                        {
                            const int cnt = __builtin_amdgcn_readfirstlane(min(RT_REG, end_u - p));
                            int slots_r[RT_REG];
                            float acc[RT_REG];
#pragma unroll
                            for (int r = 0; r < RT_REG; ++r)
                            {
                                slots_r[r] = __builtin_amdgcn_readfirstlane((r < cnt) ? sorted_slots[p + r] : 0);
                                acc[r] = 0.0f;
                            }
                            const std::uint32_t init_ln = static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            uint4 raw_cur = fast_gemm_detail::loadBufNt4(r_pay, init_ln * 16u);
#else
                            uint4 raw_cur = pu::loadMaybeNTU4<true>(dn_e.nq.payload + static_cast<size_t>(init_ln) * 16u);
#endif
                            std::uint8_t sc_cur = sc8[init_ln];
#pragma unroll 1
                            for (int kb = 0; kb < nb_f; ++kb)
                            {
                                const int kb_nxt = kb + 1;
                                uint4 raw_nxt{};
                                std::uint8_t sc_nxt = 0u;
                                if (kb_nxt < nb_f)
                                {
                                    const std::uint32_t nxt_ln = static_cast<std::uint32_t>(kb_nxt) * uN + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                    raw_nxt = fast_gemm_detail::loadBufNt4(r_pay, nxt_ln * 16u);
#else
                                    raw_nxt = pu::loadMaybeNTU4<true>(dn_e.nq.payload + static_cast<size_t>(nxt_ln) * 16u);
#endif
                                    sc_nxt = sc8[nxt_ln];
                                }
                                const float w_scale = ::llaminar2::native_quantised_scale::e8m0Scale(sc_cur);
                                std::uint32_t w0, w1, w2, w3;
                                fast_gemm_detail::fastMXFP4DecodeWord(raw_cur.x, w0, w1);
                                fast_gemm_detail::fastMXFP4DecodeWord(raw_cur.y, w2, w3);
                                int32_t dot_lo[RT_REG];
#pragma unroll
                                for (int r = 0; r < RT_REG; ++r)
                                {
                                    int32_t d = 0;
                                    if (r < cnt)
                                    {
                                        const std::uint32_t ablk = static_cast<std::uint32_t>(slots_r[r] * nb_f + kb);
                                        const uint4 a0 = fast_gemm_detail::loadSAddrU4(q8c_uni, ablk * 32u);
                                        d = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0), static_cast<int32_t>(a0.x), d);
                                        d = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1), static_cast<int32_t>(a0.y), d);
                                        d = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w2), static_cast<int32_t>(a0.z), d);
                                        d = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w3), static_cast<int32_t>(a0.w), d);
                                    }
                                    dot_lo[r] = d;
                                }
                                fast_gemm_detail::fastMXFP4DecodeWord(raw_cur.z, w0, w1);
                                fast_gemm_detail::fastMXFP4DecodeWord(raw_cur.w, w2, w3);
#pragma unroll
                                for (int r = 0; r < RT_REG; ++r)
                                {
                                    if (r < cnt)
                                    {
                                        const std::uint32_t ablk = static_cast<std::uint32_t>(slots_r[r] * nb_f + kb);
                                        const uint4 a1 = fast_gemm_detail::loadSAddrU4(q8c_uni, ablk * 32u + 16u);
                                        const float a_sc = __uint_as_float(fast_gemm_detail::loadSAddrU32(q8s_uni, ablk * 4u));
                                        int32_t dot = dot_lo[r];
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0), static_cast<int32_t>(a1.x), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1), static_cast<int32_t>(a1.y), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w2), static_cast<int32_t>(a1.z), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w3), static_cast<int32_t>(a1.w), dot);
                                        const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                            ::llaminar2::device_fp32_contract::multiply(w_scale, a_sc),
                                            static_cast<float>(dot));
                                        acc[r] = ::llaminar2::device_fp32_contract::add(acc[r], contrib);
                                    }
                                }
                                raw_cur = raw_nxt;
                                sc_cur = sc_nxt;
                            }
#pragma unroll
                            for (int r = 0; r < RT_REG; ++r)
                            {
                                if (r < cnt)
                                    routed_slot_out[static_cast<size_t>(slots_r[r]) * D + col] = acc[r];
                            }
                        }
                        continue;
                    }
                }
                for (int p = beg; p < end; p += RT_B)
                {
                    const int cnt = min(RT_B, end - p);
                    for (int r = 0; r < cnt; ++r)
                        s_acc_col[r * 64] = 0.0f;
                    if (dn_e.rows > 0 && dn_e.cols > 0)
                    {
                        if (dn_e.encoding == MatrixEncoding::NativeQuantised)
                        {
                            if (cb == kNativeQuantisedMXFP4Codebook)
                            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                const auto r_pay = fast_gemm_detail::makeNtBufRsrc(dn_e.nq.payload);
#endif
                                const auto *sc8 = reinterpret_cast<const std::uint8_t *>(dn_e.nq.scales);
                                const std::uint32_t uN = static_cast<std::uint32_t>(dn_e.nq.n);
                                for (int kb = 0; kb < nb_f; ++kb)
                                {
                                    const std::uint32_t linear = static_cast<std::uint32_t>(kb) * uN + static_cast<std::uint32_t>(col);
                                    const float w_scale = ::llaminar2::native_quantised_scale::e8m0Scale(sc8[linear]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                    const uint4 raw = fast_gemm_detail::loadBufNt4(r_pay, linear * 16u);
#else
                                    const uint4 raw = pu::loadMaybeNTU4<true>(dn_e.nq.payload + static_cast<size_t>(linear) * 16u);
#endif
                                    int32_t w[8];
                                    fast_gemm_detail::fastMXFP4Decode16B(raw, w);
#pragma unroll 1
                                    for (int r = 0; r < cnt; ++r)
                                    {
                                        const int ablk = sorted_slots[p + r] * nb_f + kb;
                                        const uint4 a0 = *reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u);
                                        const uint4 a1 = *reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u + 16u);
                                        int32_t dot = 0;
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[0], static_cast<int32_t>(a0.x), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[1], static_cast<int32_t>(a0.y), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[2], static_cast<int32_t>(a0.z), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[3], static_cast<int32_t>(a0.w), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[4], static_cast<int32_t>(a1.x), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[5], static_cast<int32_t>(a1.y), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[6], static_cast<int32_t>(a1.z), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(w[7], static_cast<int32_t>(a1.w), dot);
                                        const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                            ::llaminar2::device_fp32_contract::multiply(w_scale, q8_scales[ablk]),
                                            static_cast<float>(dot));
                                        s_acc_col[r * 64] = ::llaminar2::device_fp32_contract::add(s_acc_col[r * 64], contrib);
                                    }
                                }
                            }
                            else
                            {
                            for (int kb = 0; kb < nb_f; ++kb)
                            {
                                const std::uint32_t linear = static_cast<std::uint32_t>(kb) * static_cast<std::uint32_t>(dn_e.nq.n) +
                                                             static_cast<std::uint32_t>(col);
                                if (cb == 19u)
                                {
                                    const uint8_t *pay = dn_e.nq.payload + static_cast<size_t>(linear) * 32u;
                                    const uint4 w0 = pu::loadMaybeNTU4<true>(pay);
                                    const uint4 w1 = pu::loadMaybeNTU4<true>(pay + 16);
                                    const float w_scale = decoder.fp16_bits_to_float(
                                        static_cast<const std::uint16_t *>(dn_e.nq.scales)[linear]);
#pragma unroll 1
                                    for (int r = 0; r < cnt; ++r)
                                    {
                                        const int ablk = sorted_slots[p + r] * nb_f + kb;
                                        const uint4 a0 = *reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u);
                                        const uint4 a1 = *reinterpret_cast<const uint4 *>(q8_codes + static_cast<size_t>(ablk) * 32u + 16u);
                                        int32_t dot = 0;
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.x), static_cast<int32_t>(a0.x), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.y), static_cast<int32_t>(a0.y), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.z), static_cast<int32_t>(a0.z), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.w), static_cast<int32_t>(a0.w), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.x), static_cast<int32_t>(a1.x), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.y), static_cast<int32_t>(a1.y), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.z), static_cast<int32_t>(a1.z), dot);
                                        dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.w), static_cast<int32_t>(a1.w), dot);
                                        const float contrib = ::llaminar2::device_fp32_contract::multiply(
                                            ::llaminar2::device_fp32_contract::multiply(w_scale, q8_scales[ablk]),
                                            static_cast<float>(dot));
                                        s_acc_col[r * 64] = ::llaminar2::device_fp32_contract::add(s_acc_col[r * 64], contrib);
                                    }
                                }
                                else if constexpr (!kFastOnly)
                                {
                                    const pu::UniversalDecodedBlock blk = pu::decodeUniversalWeightBlock<true, true>(
                                        decoder, dn_e.nq, static_cast<uint32_t>(kb), static_cast<uint32_t>(col), static_cast<uint32_t>(dn_e.nq.n));
                                    const uint32_t kind = blk.flags_qh >> 16u;
#pragma unroll 1
                                    for (int r = 0; r < cnt; ++r)
                                    {
                                        const int ablk = sorted_slots[p + r] * nb_f + kb;
                                        const int32_t *a = reinterpret_cast<const int32_t *>(q8_codes + static_cast<size_t>(ablk) * 32u);
                                        const float a_scale = q8_scales[ablk];
                                        int32_t dot_lo = 0, dot_hi = 0;
                                        dot_lo = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[0], a[0], dot_lo);
                                        dot_lo = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[1], a[1], dot_lo);
                                        dot_lo = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[2], a[2], dot_lo);
                                        dot_lo = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[3], a[3], dot_lo);
                                        dot_hi = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[4], a[4], dot_hi);
                                        dot_hi = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[5], a[5], dot_hi);
                                        dot_hi = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[6], a[6], dot_hi);
                                        dot_hi = ::llaminar2::rocm_integer_contract::signedDot4(blk.w[7], a[7], dot_hi);
                                        float contrib = 0.0f;
                                        if (kind == pu::kKindSingleSym)
                                            contrib = ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale), static_cast<float>(dot_lo + dot_hi));
                                        else if (kind == pu::kKindSingleAsym)
                                        {
                                            const int32_t *s4 = q8_sums + static_cast<size_t>(ablk) * 4u;
                                            contrib = ::llaminar2::device_fp32_contract::add(
                                                ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale), static_cast<float>(dot_lo + dot_hi)),
                                                ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.m_lo, a_scale), static_cast<float>(s4[0] + s4[1] + s4[2] + s4[3])));
                                        }
                                        else if (kind == pu::kKindDualSym)
                                            contrib = ::llaminar2::device_fp32_contract::add(
                                                ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale), static_cast<float>(dot_lo)),
                                                ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_hi, a_scale), static_cast<float>(dot_hi)));
                                        else if (kind == pu::kKindDualAsym)
                                        {
                                            const int32_t *s4 = q8_sums + static_cast<size_t>(ablk) * 4u;
                                            contrib = ::llaminar2::device_fp32_contract::add(
                                                ::llaminar2::device_fp32_contract::add(
                                                    ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale), static_cast<float>(dot_lo)),
                                                    ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.m_lo, a_scale), static_cast<float>(s4[0] + s4[1]))),
                                                ::llaminar2::device_fp32_contract::add(
                                                    ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_hi, a_scale), static_cast<float>(dot_hi)),
                                                    ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.m_hi, a_scale), static_cast<float>(s4[2] + s4[3]))));
                                        }
                                        else
                                        {
                                            const uint32_t qh = blk.flags_qh & 0xFFFFu;
                                            const int32_t *s4 = q8_sums + static_cast<size_t>(ablk) * 4u;
                                            const float d0 = static_cast<float>(dot_lo) + ((qh & 1u) ? -0.125f : 0.125f) * static_cast<float>(s4[0]) + ((qh & 2u) ? -0.125f : 0.125f) * static_cast<float>(s4[1]);
                                            const float d1 = static_cast<float>(dot_hi) + ((qh & 4u) ? -0.125f : 0.125f) * static_cast<float>(s4[2]) + ((qh & 8u) ? -0.125f : 0.125f) * static_cast<float>(s4[3]);
                                            contrib = ::llaminar2::device_fp32_contract::add(
                                                ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_lo, a_scale), d0),
                                                ::llaminar2::device_fp32_contract::multiply(::llaminar2::device_fp32_contract::multiply(blk.s_hi, a_scale), d1));
                                        }
                                        s_acc_col[r * 64] = ::llaminar2::device_fp32_contract::add(s_acc_col[r * 64], contrib);
                                    }
                                }
                            }
                            }
                        }
                        else if (dn_e.encoding == MatrixEncoding::FP32)
                        {
                            const float *wc = static_cast<const float *>(dn_e.floating_data) + static_cast<size_t>(col) * F_exp;
                            for (int f = 0; f < F_exp; ++f)
                            {
                                const float wv = wc[f];
#pragma unroll 1
                                for (int r = 0; r < cnt; ++r)
                                    s_acc_col[r * 64] = ::llaminar2::device_fp32_contract::add(s_acc_col[r * 64], ::llaminar2::device_fp32_contract::multiply(routed_hidden[static_cast<size_t>(sorted_slots[p + r]) * F_exp + f], wv));
                            }
                        }
                    }
                    for (int r = 0; r < cnt; ++r)
                        routed_slot_out[static_cast<size_t>(sorted_slots[p + r]) * D + col] = s_acc_col[r * 64];
                }
            }
        }

        template <bool kPrefill, bool kFastOnly, int kMode = 0>
        __device__ __forceinline__ void runNemoChonkFFNMoEBody(
            const FFNMoEMegakernelInvocation &inv,
            ::llaminar2::NativeEmbeddingIQTables iq_tables,
            float *s_reduce,
            void *s_gemm)
        {
            ROCmGridSync grid{inv.grid_barrier};

            const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
            if (M <= 0)
                return;

            const int H = inv.d_model;
            const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
            const int gstride = gridDim.x * blockDim.x;

            float *scratch = static_cast<float *>(inv.scratch);
            float *cur = scratch;

            // Dedicated Dense FFN fast/universal branch (kMode == 1 or !inv.is_moe)
            if constexpr (kMode != 2)
            {
                if (kMode == 1 || !inv.is_moe)
                {
                    const int F_dense = inv.dense_up.rows;
                    float *dense_hidden = cur + static_cast<size_t>(M) * H;
                    const int max_k = max(H, F_dense);
                    int8_t *q8_codes = reinterpret_cast<int8_t *>(dense_hidden + static_cast<size_t>(M) * F_dense);
                    float *q8_scales = reinterpret_cast<float *>(q8_codes + static_cast<size_t>(M) * max_k);
                    int32_t *q8_sums = reinterpret_cast<int32_t *>(q8_scales + static_cast<size_t>(M) * (max_k >> 5));

                    if constexpr (!kPrefill)
                    {
                        float *par_ss = (inv.scratch_bytes >= 2048u)
                            ? reinterpret_cast<float *>(static_cast<uint8_t *>(inv.scratch) + inv.scratch_bytes - 2048u)
                            : nullptr;
                        if (!inv.is_mtp_plain_residual)
                        {
                            cooperativeFusedWideResWriteReadNormQuantQ8(
                                inv.streams, inv.hc_attn_mix, inv.hc_attn_write, inv.attn_out,
                                inv.hc_ffn_read, inv.ffn_norm_w,
                                cur, q8_codes, q8_scales, kFastOnly ? nullptr : q8_sums,
                                M, H, inv.rms_eps, s_reduce, &grid, par_ss);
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
                    cooperativeMatmul<false, kPrefill, kFastOnly, kFastOnly && !kPrefill>(iq_tables, cur, q8_codes, q8_scales, q8_sums,
                                                       inv.dense_up, dense_hidden, M, F_dense, 1.0f, s_gemm);
                    grid.sync();
                    if (inv.dense_down.encoding == MatrixEncoding::NativeQuantised)
                    {
                        cooperativeQuantizeRowsQ8(dense_hidden, q8_codes, q8_scales, q8_sums, M, F_dense, true, inv.relu_clamp);
                    }
                    else
                    {
                        const int total_h = M * F_dense;
                        for (int i = gtid; i < total_h; i += gstride)
                            dense_hidden[i] = clampedReluSqr(dense_hidden[i], inv.relu_clamp);
                    }
                    grid.sync();
                    cooperativeMatmul<false, kPrefill, kFastOnly, kFastOnly && !kPrefill>(iq_tables, dense_hidden, q8_codes, q8_scales, q8_sums,
                                                       inv.dense_down, inv.output_buf, M, H, 1.0f, s_gemm);
                    return;
                }
            }
            if constexpr (kMode == 1)
                return;

            // Latent Shortcut MoE path (kMode == 0 or 2)
            const int D = inv.d_latent;
            const int E = inv.num_experts;
            const int K = inv.top_k;
            const int F_sh = inv.shared_up.rows;
            const int F_exp = inv.expert_intermediate > 0
                                  ? inv.expert_intermediate
                                  : (inv.routed_up_exps[0].rows > 0 ? inv.routed_up_exps[0].rows : F_sh);
            const int out_stride = H + D;

            auto sh_hidden_ptr = [&]() { return cur + static_cast<size_t>(M) * H; };
            auto latent_ptr = [&]() { return sh_hidden_ptr() + static_cast<size_t>(M) * F_sh; };
            auto router_logits_ptr = [&]() { return latent_ptr() + static_cast<size_t>(M) * D; };
            auto topk_ids_ptr = [&]() { return reinterpret_cast<int32_t *>(router_logits_ptr() + static_cast<size_t>(M) * E); };
            auto topk_w_ptr = [&]() { return reinterpret_cast<float *>(topk_ids_ptr() + static_cast<size_t>(M) * K); };
            auto routed_slot_out_ptr = [&]() { return topk_w_ptr() + static_cast<size_t>(M) * K; };
            auto routed_hidden_ptr = [&]() { return routed_slot_out_ptr() + static_cast<size_t>(M) * K * D; };

            const int rh_rows = min(M, 16);
            const int max_q_rows = max(M, M * K);
            const int max_q_k = max(max(H, F_sh), max(D, F_exp));
            auto q8_codes_ptr = [&]() { return reinterpret_cast<int8_t *>(routed_hidden_ptr() + static_cast<size_t>(rh_rows) * K * F_exp); };
            auto q8_scales_ptr = [&]() { return reinterpret_cast<float *>(q8_codes_ptr() + static_cast<size_t>(max_q_rows) * max_q_k); };
            auto q8_sums_ptr = [&]() { return reinterpret_cast<int32_t *>(q8_scales_ptr() + static_cast<size_t>(max_q_rows) * (max_q_k >> 5)); };

            if constexpr (!kPrefill)
            {
                // 6-barrier Decode MoE pipeline (cut from 12 -> 6 grid.sync using dual Q8 slots inside q8_codes!)
                const size_t sc_c_off = static_cast<size_t>(M) * max(H, F_sh);
                const size_t sc_s_off = static_cast<size_t>(M) * (max(H, F_sh) >> 5);
                int8_t *q8_sc_codes = q8_codes_ptr() + sc_c_off;
                float *q8_sc_scales = q8_scales_ptr() + sc_s_off;
                int32_t *q8_sc_sums = q8_sums_ptr() + sc_s_off * 4u;

                // Phase 1: Fused 12-CTA/row WideResWrite+ReadNorm+QuantQ8(cur) AND QuantQ8(shortcut_in) -> 1 grid.sync!
                float *par_ss = (inv.scratch_bytes >= 2048u)
                    ? reinterpret_cast<float *>(static_cast<uint8_t *>(inv.scratch) + inv.scratch_bytes - 2048u)
                    : nullptr;
                if (!inv.is_mtp_plain_residual)
                {
                    cooperativeFusedWideResWriteReadNormQuantQ8(
                        inv.streams, inv.hc_attn_mix, inv.hc_attn_write, inv.attn_out,
                        inv.hc_ffn_read, inv.ffn_norm_w,
                        cur, q8_codes_ptr(), q8_scales_ptr(), kFastOnly ? nullptr : q8_sums_ptr(),
                        M, H, inv.rms_eps, s_reduce, &grid, par_ss);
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

                // Phase 2: Concurrent wave-partitioned shared_up + latent_down + router_w -> 1 grid.sync!
                // On 240 CTAs (960 resident waves): waves 0..511 run router_w (512 cols) CONCURRENTLY while
                // waves 512..959 (448 waves) run shared_up (512 tiles) + latent_down (384 tiles) = 896 tiles (2.00/wave)!
                const int total_waves_moe = gstride >> 6;
                const int wave_id_moe = gtid >> 6;
                const bool conc_p2 = kFastOnly && (total_waves_moe >= 640) &&
                                     (inv.router_w.encoding == MatrixEncoding::FP32) && (E == 512) && ((H & 3) == 0);
                if (!conc_p2 || wave_id_moe < 512)
                {
                    cooperativeMatmul<false, false, kFastOnly, false>(
                        iq_tables, sc_in, nullptr, nullptr, nullptr,
                        inv.router_w, router_logits_ptr(), M, E, 1.0f, nullptr,
                        conc_p2 ? wave_id_moe : -1, conc_p2 ? 512 : 0);
                }
                if (!conc_p2 || wave_id_moe >= 512)
                {
                    const int w_q8 = conc_p2 ? (wave_id_moe - 512) : -1;
                    const int nw_q8 = conc_p2 ? (total_waves_moe - 512) : 0;
                    cooperativeMatmul<false, false, kFastOnly, kFastOnly>(
                        iq_tables, cur, q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(),
                        inv.shared_up, sh_hidden_ptr(), M, F_sh, 1.0f, nullptr,
                        w_q8, nw_q8);
                    cooperativeMatmul<false, false, kFastOnly, kFastOnly>(
                        iq_tables, sc_in, q8_sc_codes, q8_sc_scales, q8_sc_sums,
                        inv.latent_down, latent_ptr(), M, D, 1.0f, nullptr,
                        w_q8, nw_q8);
                }
                grid.sync();

                // Phase 3: RouterTopK + fused relu_sqr QuantQ8(sh_hidden -> slot 0) + QuantQ8(latent -> slot 1) -> 1 grid.sync!
                cooperativeRouterTopK(router_logits_ptr(), inv.router_bias, topk_ids_ptr(), topk_w_ptr(),
                                      M, E, K, inv.router_bias_on_logits, inv.expert_norm, inv.expert_scale);
                if (inv.shared_down.encoding == MatrixEncoding::NativeQuantised)
                {
                    cooperativeQuantizeRowsQ8(sh_hidden_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, F_sh, true, inv.relu_clamp);
                }
                else
                {
                    for (int i = gtid; i < M * F_sh; i += gstride)
                        sh_hidden_ptr()[i] = clampedReluSqr(sh_hidden_ptr()[i], inv.relu_clamp);
                }
                cooperativeQuantizeRowsQ8(latent_ptr(), q8_sc_codes, q8_sc_scales, q8_sc_sums, M, D);
                grid.sync();

                // Phase 4: Concurrent wave-partitioned shared_down (slot 0) + routed_up (slots 1..K)!
                // On 960 waves: M==1 assigns 320 waves to shared_down (384 tiles) + 640 waves to routed_up (640 tiles = 1 pass!);
                // M>1 assigns 128 waves to shared_down + 832 waves to routed_up (~3 balanced passes each at M=4!).
                const bool conc_p4 = kFastOnly && (total_waves_moe >= 640);
                const int sh_waves = (M == 1) ? 320 : 128;
                if (!conc_p4 || wave_id_moe < sh_waves)
                {
                    cooperativeMatmul<false, false, kFastOnly, kFastOnly>(
                        iq_tables, sh_hidden_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(),
                        inv.shared_down, inv.output_buf, M, out_stride, 1.0f, nullptr,
                        conc_p4 ? wave_id_moe : -1, conc_p4 ? sh_waves : 0);
                }
                if (!conc_p4 || wave_id_moe >= sh_waves)
                {
                    cooperativeRoutedUp<kFastOnly>(
                        iq_tables, inv.routed_up_exps, topk_ids_ptr(), latent_ptr(),
                        q8_sc_codes, q8_sc_scales, q8_sc_sums,
                        routed_hidden_ptr(), M, K, D, F_exp, inv.relu_clamp,
                        conc_p4 ? (wave_id_moe - sh_waves) : -1,
                        conc_p4 ? (total_waves_moe - sh_waves) : 0);
                }
                grid.sync();

                // Phase 5: quantize active routed_hidden -> Q8 (only active M*K slots!)
                cooperativeQuantizeActiveRoutedQ8<true>(inv.routed_up_exps, topk_ids_ptr(), routed_hidden_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M * K, F_exp);
                grid.sync();

                // Phase 6: routed_down -> routed_slot_out
                cooperativeRoutedDown<kFastOnly>(iq_tables, inv.routed_down_exps, topk_ids_ptr(), routed_hidden_ptr(),
                                                 q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(),
                                                 routed_slot_out_ptr(), M, K, D, F_exp);
                grid.sync();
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

                const float *sc_in = inv.shortcut_in ? inv.shortcut_in : cur;
                for (int step = 0; step < 3; ++step)
                {
                    const float *x_in = nullptr;
                    int x_k = 0;
                    MatrixDesc mw{};
                    float *y_out = nullptr;
                    int y_stride = 0;
                    bool fuse_relu = false;
                    if (step == 0)
                    {
                        x_in = cur; x_k = H; mw = inv.shared_up; y_out = sh_hidden_ptr(); y_stride = F_sh;
                    }
                    else if (step == 1)
                    {
                        if (inv.shared_down.encoding != MatrixEncoding::NativeQuantised)
                        {
                            for (int i = gtid; i < M * F_sh; i += gstride)
                                sh_hidden_ptr()[i] = clampedReluSqr(sh_hidden_ptr()[i], inv.relu_clamp);
                        }
                        x_in = sc_in; x_k = H; mw = inv.latent_down; y_out = latent_ptr(); y_stride = D;
                    }
                    else
                    {
                        fuse_relu = (inv.shared_down.encoding == MatrixEncoding::NativeQuantised);
                        x_in = sh_hidden_ptr(); x_k = F_sh; mw = inv.shared_down;
                        y_out = (!kFastOnly && M >= 16) ? cur : inv.output_buf;
                        y_stride = (!kFastOnly && M >= 16) ? H : out_stride;
                    }
                    cooperativeQuantizeRowsQ8(x_in, q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, x_k, fuse_relu, inv.relu_clamp);
                    grid.sync();
                    cooperativeMatmul<false, kPrefill, kFastOnly>(iq_tables, x_in, q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(),
                                                       mw, y_out, M, y_stride, 1.0f, s_gemm);
                    if (step == 0)
                    {
                        cooperativeMatmul<false, kPrefill, kFastOnly>(iq_tables, sc_in, nullptr, nullptr, nullptr,
                                                           inv.router_w, router_logits_ptr(), M, E, 1.0f, s_gemm);
                    }
                    else if (step == 1)
                    {
                        cooperativeRouterTopK(router_logits_ptr(), inv.router_bias, topk_ids_ptr(), topk_w_ptr(),
                                              M, E, K, inv.router_bias_on_logits, inv.expert_norm, inv.expert_scale);
                    }
                    grid.sync();
                }

                if constexpr (!kFastOnly)
                {
                    if (M >= 16)
                    {
                        const int total_mh = M * H;
                        for (int idx = gtid; idx < total_mh; idx += gstride)
                        {
                            const int m = idx / H;
                            const int c = idx - m * H;
                            inv.output_buf[static_cast<size_t>(m) * out_stride + c] = cur[idx];
                        }
                        grid.sync();
                    }
                }

                // Overlay latent's tiny Q8 [M, D] inside dead `cur` ([M, H]) so Routed UP writes directly to q8_codes_ptr()!
                int8_t *q8_lat_codes = reinterpret_cast<int8_t *>(cur);
                const size_t lat_c_bytes = (static_cast<size_t>(M) * D + 15u) & ~size_t{15u};
                float *q8_lat_scales = reinterpret_cast<float *>(q8_lat_codes + lat_c_bytes);
                const size_t lat_s_bytes = (static_cast<size_t>(M) * (D >> 5) * sizeof(float) + 15u) & ~size_t{15u};
                int32_t *q8_lat_sums = reinterpret_cast<int32_t *>(reinterpret_cast<uint8_t *>(q8_lat_scales) + lat_s_bytes);
                cooperativeQuantizeRowsQ8(latent_ptr(), q8_lat_codes, q8_lat_scales, q8_lat_sums, M, D);
                grid.sync();

                if (kFastOnly || M >= 16)
                {
                    auto *bucket_scratch = reinterpret_cast<int32_t *>(
                        q8_sums_ptr() + static_cast<size_t>(max_q_rows) * (max_q_k >> 5) * 4u);
                    cooperativeBucketedRoutedUpDown<kFastOnly>(
                        grid, iq_tables,
                        reinterpret_cast<NemoChonkPrefillGemmShared *>(s_gemm),
                        inv.routed_up_exps, inv.routed_down_exps,
                        topk_ids_ptr(), latent_ptr(),
                        q8_lat_codes, q8_lat_scales, q8_lat_sums,
                        q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(),
                        routed_hidden_ptr(), routed_slot_out_ptr(),
                        bucket_scratch,
                        M, E, K, D, F_exp, inv.relu_clamp);
                    grid.sync();
                }
                else if constexpr (!kFastOnly)
                {
                    cooperativeRoutedUp<kFastOnly>(iq_tables, inv.routed_up_exps, topk_ids_ptr(), latent_ptr(),
                                        q8_lat_codes, q8_lat_scales, q8_lat_sums,
                                        routed_hidden_ptr(), M, K, D, F_exp, inv.relu_clamp);
                    grid.sync();
                    cooperativeQuantizeActiveRoutedQ8(inv.routed_up_exps, topk_ids_ptr(), routed_hidden_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M * K, F_exp);
                    grid.sync();
                    cooperativeRoutedDown<kFastOnly>(iq_tables, inv.routed_down_exps, topk_ids_ptr(), routed_hidden_ptr(),
                                          q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(),
                                          routed_slot_out_ptr(), M, K, D, F_exp);
                    grid.sync();
                }
            }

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
        void rocmNemoChonkDenseDecodeFastKernel(FFNMoEMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            ::llaminar2::NativeEmbeddingIQTables dummy_iq{};
            runNemoChonkFFNMoEBody<false, true, 1>(inv, dummy_iq, s_reduce, nullptr);
        }

        __global__ __launch_bounds__(kFFNThreads, 4)
        void rocmNemoChonkMoEDecodeFastKernel(FFNMoEMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            ::llaminar2::NativeEmbeddingIQTables dummy_iq{};
            runNemoChonkFFNMoEBody<false, true, 2>(inv, dummy_iq, s_reduce, nullptr);
        }

        __global__ __launch_bounds__(kFFNThreads, 2)
        void rocmNemoChonkDensePrefillFastKernel(FFNMoEMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkPrefillGemmShared s_gemm;
            ::llaminar2::NativeEmbeddingIQTables dummy_iq{};
            runNemoChonkFFNMoEBody<true, true, 1>(inv, dummy_iq, s_reduce, &s_gemm);
        }

        __global__ __launch_bounds__(kFFNThreads, 2)
        void rocmNemoChonkMoEPrefillFastKernel(FFNMoEMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkPrefillGemmShared s_gemm;
            ::llaminar2::NativeEmbeddingIQTables dummy_iq{};
            runNemoChonkFFNMoEBody<true, true, 2>(inv, dummy_iq, s_reduce, &s_gemm);
        }

        __global__ __launch_bounds__(kFFNThreads, 1)
        void rocmNemoChonkFFNMoEDecodeUniversalKernel(FFNMoEMegakernelInvocation inv, ::llaminar2::NativeEmbeddingIQTables iq_tables)
        {
            __shared__ float s_reduce[16];
            runNemoChonkFFNMoEBody<false, false, 0>(inv, iq_tables, s_reduce, nullptr);
        }

        __global__ __launch_bounds__(kFFNThreads, 1)
        void rocmNemoChonkDensePrefillUniversalKernel(FFNMoEMegakernelInvocation inv, ::llaminar2::NativeEmbeddingIQTables iq_tables)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkPrefillGemmShared s_gemm;
            runNemoChonkFFNMoEBody<true, false, 1>(inv, iq_tables, s_reduce, &s_gemm);
        }

        __global__ __launch_bounds__(kFFNThreads, 1)
        void rocmNemoChonkMoEPrefillUniversalKernel(FFNMoEMegakernelInvocation inv, ::llaminar2::NativeEmbeddingIQTables iq_tables)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkPrefillGemmShared s_gemm;
            runNemoChonkFFNMoEBody<true, false, 2>(inv, iq_tables, s_reduce, &s_gemm);
        }

        bool isFastFFNInvocation(const FFNMoEMegakernelInvocation &inv, bool use_prefill) noexcept
        {
            const auto checkDense = [&](const MatrixDesc &m) noexcept {
                return use_prefill ? isFastQ8MXFP4Matrix(m) : isStrictQ8Matrix(m);
            };
            if (!inv.is_moe)
                return checkDense(inv.dense_up) && checkDense(inv.dense_down);
            return inv.routed_fast_q8_mxfp4 &&
                   isFastQ8MXFP4Matrix(inv.router_w) &&
                   checkDense(inv.latent_down) &&
                   checkDense(inv.shared_up) &&
                   checkDense(inv.shared_down);
        }
    } // namespace

    void launchNemoChonkFFNMoE(const FFNMoEMegakernelInvocation &inv, void *stream_ptr)
    {
        const hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
        if (!stream)
            throw std::invalid_argument("launchNemoChonkFFNMoE requires an explicit non-null HIP stream");
        int device = 0;
        (void)hipGetDevice(&device);
        int cu_count = 0;
        (void)hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, device);
        const bool use_prefill = (inv.max_rows >= 16);
        const bool use_fast = isFastFFNInvocation(inv, use_prefill);
        const void *fn = use_fast
            ? (inv.is_moe
                   ? (use_prefill ? reinterpret_cast<const void *>(rocmNemoChonkMoEPrefillFastKernel)
                                  : reinterpret_cast<const void *>(rocmNemoChonkMoEDecodeFastKernel))
                   : (use_prefill ? reinterpret_cast<const void *>(rocmNemoChonkDensePrefillFastKernel)
                                  : reinterpret_cast<const void *>(rocmNemoChonkDenseDecodeFastKernel)))
            : (use_prefill
                   ? (inv.is_moe ? reinterpret_cast<const void *>(rocmNemoChonkMoEPrefillUniversalKernel)
                                 : reinterpret_cast<const void *>(rocmNemoChonkDensePrefillUniversalKernel))
                   : reinterpret_cast<const void *>(rocmNemoChonkFFNMoEDecodeUniversalKernel));
        int max_blocks_per_cu = 0;
        (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, fn, kFFNThreads, 0);
        const int max_coop = max(1, cu_count * max(1, max_blocks_per_cu));
        const int grid_blocks = max_coop;

        if (!inv.grid_barrier)
            throw std::invalid_argument("launchNemoChonkFFNMoE requires non-null zero-initialized grid_barrier");
        if (use_fast)
        {
            if (inv.is_moe)
            {
                if (use_prefill)
                    hipLaunchKernelGGL(rocmNemoChonkMoEPrefillFastKernel, dim3(grid_blocks), dim3(kFFNThreads), 0, stream, inv);
                else
                    hipLaunchKernelGGL(rocmNemoChonkMoEDecodeFastKernel, dim3(grid_blocks), dim3(kFFNThreads), 0, stream, inv);
            }
            else
            {
                if (use_prefill)
                    hipLaunchKernelGGL(rocmNemoChonkDensePrefillFastKernel, dim3(grid_blocks), dim3(kFFNThreads), 0, stream, inv);
                else
                    hipLaunchKernelGGL(rocmNemoChonkDenseDecodeFastKernel, dim3(grid_blocks), dim3(kFFNThreads), 0, stream, inv);
            }
        }
        else
        {
            ::llaminar2::NativeEmbeddingIQTables iq_tables{};
            if (!rocmNativeEmbeddingIQTableView(device, &iq_tables))
                throw std::runtime_error("launchNemoChonkFFNMoE: rocmNativeEmbeddingIQTableView failed");
            if (use_prefill)
            {
                if (inv.is_moe)
                    hipLaunchKernelGGL(rocmNemoChonkMoEPrefillUniversalKernel, dim3(grid_blocks), dim3(kFFNThreads), 0, stream, inv, iq_tables);
                else
                    hipLaunchKernelGGL(rocmNemoChonkDensePrefillUniversalKernel, dim3(grid_blocks), dim3(kFFNThreads), 0, stream, inv, iq_tables);
            }
            else
                hipLaunchKernelGGL(rocmNemoChonkFFNMoEDecodeUniversalKernel, dim3(grid_blocks), dim3(kFFNThreads), 0, stream, inv, iq_tables);
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess)
            throw std::runtime_error(std::string("rocmNemoChonkFFNMoEKernel launch failed: ") + hipGetErrorString(err));
    }

} // namespace llaminar2::rocm::nemochonk
