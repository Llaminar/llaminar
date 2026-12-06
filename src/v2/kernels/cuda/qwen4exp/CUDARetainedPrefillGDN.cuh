/**
 * @file CUDARetainedPrefillGDN.cuh
 * @brief Persistent cooperative per-layer CUDA Pre-Attention Full GDN Prefill megakernel.
 *
 * Mirrors ROCmRetainedPrefillGDN.h for full backend symmetry on sm_86+:
 * collapses the entire participant-local GDN prefill chain (HC write + BranchRMSNorm +
 * injection + HC Down + /4-SiLU + Two-Term Q8 + HC Up + ResidualRead + QKV/Z/a/b +
 * ShortConv1d + SiLU + Q/K L2Norm + GDN Recurrence [chunkwise WY for M >= 192,
 * exact serial for M < 192] + GatedRMSNorm + SingleQ8 + ssm_out) into ONE resident
 * cooperative sm_86 Tensor-Core (`mma.sync.m16n8k32` + `cp.async`) megakernel launch!
 *
 * Covers all 9 Unsloth QFN dense codebook pairs via dedicated zero-spill specializations
 * plus a guarded `GeneralCompat` entry covering all 19 NativeQuantised codebooks.
 */
#pragma once

#include "kernels/common/GatedNormActivation.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill_gdn
{
    using retained_prefill::PrefillImmaShared;
    using retained_prefill::PrefillMatrixOperand;
    using retained_prefill::PrefillTwoTermImmaShared;
    using retained_prefill::WeightEncoding;

    /** @brief Compile-time codebook specialization for CUDA persistent prefill GDN megakernels. */
    enum class PrefillGDNCodebookMode : std::uint8_t
    {
        Q8Only = 0,
        Q6_Q8,
        Q6_Q6,
        Q8_Q6,
        Q5_Q8,
        Q5_Q5,
        Q6_Q5,
        Q4_Q8,
        Q4_Q4,
        GeneralCompat,
    };

    /** @brief Classify (hc_down, hc_up, w_qkv, w_z, ssm_out) codebooks into a specialized or compat mode. */
    [[nodiscard]] constexpr PrefillGDNCodebookMode selectPrefillGDNCodebookMode(
        std::uint8_t hc_down_cb,
        std::uint8_t hc_up_cb,
        std::uint8_t qkv_cb,
        std::uint8_t z_cb,
        std::uint8_t ssm_out_cb,
        bool common_fast_ok = true) noexcept
    {
        if (!common_fast_ok || hc_down_cb != 19u || hc_up_cb != 19u || qkv_cb != z_cb)
            return PrefillGDNCodebookMode::GeneralCompat;
        if (qkv_cb == 19u && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q8Only;
        if (qkv_cb == 8u  && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q6_Q8;
        if (qkv_cb == 8u  && ssm_out_cb == 8u)  return PrefillGDNCodebookMode::Q6_Q6;
        if (qkv_cb == 19u && ssm_out_cb == 8u)  return PrefillGDNCodebookMode::Q8_Q6;
        if (qkv_cb == 7u  && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q5_Q8;
        if (qkv_cb == 7u  && ssm_out_cb == 7u)  return PrefillGDNCodebookMode::Q5_Q5;
        if (qkv_cb == 8u  && ssm_out_cb == 7u)  return PrefillGDNCodebookMode::Q6_Q5;
        if (qkv_cb == 5u  && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q4_Q8;
        if (qkv_cb == 5u  && ssm_out_cb == 5u)  return PrefillGDNCodebookMode::Q4_Q4;
        return PrefillGDNCodebookMode::GeneralCompat;
    }

    /** @brief Return whether @p mode uses the explicit guarded all-19 compatibility layer. */
    [[nodiscard]] constexpr bool isPrefillGDNCompatCodebookMode(PrefillGDNCodebookMode mode) noexcept
    {
        return mode == PrefillGDNCodebookMode::GeneralCompat;
    }

    /** @brief Complete immutable participant-local CUDA prefill GDN invocation sealed before capture. */
    struct PrefillGDNInvocation
    {
        int row_capacity = 0;
        const std::int32_t *live_rows = nullptr; ///< Device-owned live token count; null => row_capacity.
        int hidden = 2560;
        int low_rank = 320;
        float hc_eps = 1e-6f;

        // Phase 1: Optional previous HC write + BranchRMSNorm + Injection
        bool has_previous_write = false;
        const float *prev_write_residual = nullptr;
        const float *prev_write_block = nullptr;
        const float *prev_write_gates = nullptr;
        float *trunk_out = nullptr;
        const float *norm_gain = nullptr;
        float *normalized_out = nullptr;
        PrefillMatrixOperand injection{};
        float *injection_out = nullptr;

        // Phase 2-3: HC Down (/4-SiLU + 2-term Q8) + HC Up + ResidualRead
        PrefillMatrixOperand hc_down{};
        float *raw_down_out = nullptr;
        float *activated_down_out = nullptr;
        PrefillMatrixOperand hc_up{};
        float *read_logits_out = nullptr;
        float *mixed_out = nullptr;

        // Phase 4: GDN Projections (QKV + Z + alpha + beta)
        PrefillMatrixOperand w_qkv{};
        PrefillMatrixOperand w_z{};
        PrefillMatrixOperand w_a{};
        PrefillMatrixOperand w_b{};
        float *qkv_out = nullptr;
        float *z_out = nullptr;
        float *a_out = nullptr;
        float *b_out = nullptr;

        // Phase 5-6: ShortConv1d (k=4) + SiLU + Q/K L2Norm + GDN Recurrence + GatedRMSNorm
        const float *conv_weight = nullptr;
        const float *conv_bias = nullptr;
        float *conv_state = nullptr;            ///< [N_qkv, 3] FP32 updated in-place.
        float *gdn_recurrence_in = nullptr;     ///< [M, N_qkv] FP32 post-conv SiLU output.
        const float *A_log = nullptr;           ///< [n_v_heads] FP32.
        const float *dt_bias = nullptr;         ///< [n_v_heads] FP32.
        float *recurrence_state = nullptr;      ///< [n_v_heads, 128, 128] ValueMajorKeyContiguous.
        float *attn_output = nullptr;           ///< [M, n_v_heads * 128] FP32.
        const float *ssm_norm_gamma = nullptr;  ///< [128] FP32.
        float ssm_norm_eps = 1e-6f;
        bool ssm_norm_subtract_one = false;
        GatedNormActivation ssm_norm_activation = GatedNormActivation::SiLU;
        int n_k_heads = 0;
        int n_v_heads = 0;
        int global_v_offset = 0;
        bool use_qk_l2norm = true;

        // Phase 7: ssm_out projection
        PrefillMatrixOperand ssm_out{};
        float *attn_proj_out = nullptr;

        // Overlaid scratch bank (offsets populated by populateCUDAPrefillGDNScratchOffsets)
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[16] = {};
        NativeEmbeddingIQTables iq_tables{};
    };

    /**
     * @brief Compute exact overlaid scratch offsets and total byte size for CUDA Prefill GDN.
     *
     * Offsets:
     *   [0] norm_q8_codes   [M, 4H] int8
     *   [1] norm_q8_scales  [M, 4H/32] float
     *   [2] norm_q8_sums    [M, 4H/32, 4] int16
     *   [3] down_prim_codes [M, R] int8
     *   [4] down_prim_sc    [M, R/32] float
     *   [5] down_res_codes  [M, R] int8
     *   [6] down_res_sc     [M, R/32] float
     *   [7] mixed_q8_codes  [M, H] int8  (reused for gdn_out_q8_codes [M, n_v*128])
     *   [8] mixed_q8_scales [M, max(H, n_v*128)/32] float
     *   [9] mixed_q8_sums   [M, max(H, n_v*128)/32, 4] int16
     *  [10] q_norm          [M, n_k, 128] float
     *  [11] k_norm          [M, n_k, 128] float
     *  [12] wy_g_cum        [n_v, nchunks, 64] float
     *  [13] wy_w            [n_v, M, 128] float
     *  [14] wy_u0           [n_v, M, 128] float
     *  [15] wy_a_intra      [n_v, nchunks, 64, 64] float
     */
    [[nodiscard]] inline std::size_t populateCUDAPrefillGDNScratchOffsets(
        int row_capacity,
        int hidden,
        int low_rank,
        int n_k_heads,
        int n_v_heads,
        std::size_t (&off)[16]) noexcept
    {
        using retained_prefill::alignUp64;
        const std::size_t M = static_cast<std::size_t>(row_capacity);
        const std::size_t H = static_cast<std::size_t>(hidden);
        const std::size_t R = static_cast<std::size_t>(low_rank);
        const std::size_t nk = static_cast<std::size_t>(n_k_heads);
        const std::size_t nv = static_cast<std::size_t>(n_v_heads);
        const std::size_t nz = nv * 128u;
        const std::size_t max_q8_dim = (H > nz) ? H : nz;
        const std::size_t nchunks = (M + 63u) / 64u;

        std::size_t cur = 0u;
        auto alloc = [&](int idx, std::size_t bytes) {
            off[idx] = cur;
            cur = alignUp64(cur + bytes);
        };
        alloc(0, M * (4u * H) * sizeof(int8_t));
        alloc(1, M * (4u * H / 32u) * sizeof(float));
        alloc(2, M * (4u * H / 32u) * 4u * sizeof(int16_t));
        alloc(3, M * R * sizeof(int8_t));
        alloc(4, M * (R / 32u) * sizeof(float));
        alloc(5, M * R * sizeof(int8_t));
        alloc(6, M * (R / 32u) * sizeof(float));
        alloc(7, M * max_q8_dim * sizeof(int8_t));
        alloc(8, M * (max_q8_dim / 32u) * sizeof(float));
        alloc(9, M * (max_q8_dim / 32u) * 4u * sizeof(int16_t));
        alloc(10, M * nk * 128u * sizeof(float));
        alloc(11, M * nk * 128u * sizeof(float));
        alloc(12, nv * nchunks * 64u * sizeof(float));
        alloc(13, nv * M * 128u * sizeof(float));
        alloc(14, nv * M * 128u * sizeof(float));
        alloc(15, nv * nchunks * 64u * 64u * sizeof(float));
        return cur;
    }

    namespace detail
    {
        /** @brief Phase-overlaid shared memory (<= 28 KB -> 3 CTAs/SM = 246 CTAs on RTX 3090). */
        union PrefillGDNShared
        {
            float norm_256[256];
            PrefillImmaShared imma;
            PrefillTwoTermImmaShared two_term;
            struct
            {
                alignas(16) float mat[64][65];     // 16,640 B (M / L_inv for 64x64 WY chunk)
                alignas(16) float g_cum[64];       //    256 B
                alignas(16) float beta[64];        //    256 B
                alignas(16) float vec_a[128];      //    512 B
                alignas(16) float vec_b[128];      //    512 B
            } wy;                                  // 18,176 B
            struct
            {
                alignas(16) float q_buf[128];
                alignas(16) float k_buf[128];
                alignas(16) float u_chunk[64][16]; // 4,096 B (64 tokens x 16 V rows)
                alignas(16) float g_cum[64];       //   256 B
                alignas(16) float warp_sums[8];
            } rec;
        };
        static_assert(sizeof(PrefillGDNShared) <= 25600u,
            "PrefillGDNShared must fit 3+ CTAs/SM on sm_86");

        /** @brief Phase 5a: Causal ShortConv1d (k=4) + SiLU + conv_state tail update. */
        __device__ __forceinline__ void phase5ShortConvAndNorm(
            const PrefillGDNInvocation &inv,
            int live_rows,
            float *__restrict__ q_norm_out,
            float *__restrict__ k_norm_out,
            int cta_id,
            int num_ctas)
        {
            const int n_qkv = inv.w_qkv.n;
            const int tid = static_cast<int>(threadIdx.x);
            const int total_threads = num_ctas * 256;
            const int gtid = cta_id * 256 + tid;

            // 1. Causal 4-tap ShortConv1d + SiLU over every channel
            for (int ch = gtid; ch < n_qkv; ch += total_threads)
            {
                const float *cw = inv.conv_weight + static_cast<std::size_t>(ch) * 4u;
                const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
                const float bias = inv.conv_bias ? inv.conv_bias[ch] : 0.0f;
                float *cs = inv.conv_state + static_cast<std::size_t>(ch) * 3u;
                float s0 = cs[0], s1 = cs[1], s2 = cs[2];

                for (int t = 0; t < live_rows; ++t)
                {
                    const std::size_t idx = static_cast<std::size_t>(t) * n_qkv + ch;
                    const float x = inv.qkv_out[idx];
                    const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x, w3, bias))));
                    inv.gdn_recurrence_in[idx] = y / (1.0f + expf(-y));
                    s0 = s1;
                    s1 = s2;
                    s2 = x;
                }
                cs[0] = s0;
                cs[1] = s1;
                cs[2] = s2;
            }
        }

        /** @brief Phase 5b: Compact Q/K L2Norm (1/sqrt(128) scale on Q) into scratch planes. */
        __device__ __forceinline__ void phase5bQKL2Norm(
            const PrefillGDNInvocation &inv,
            int live_rows,
            float *__restrict__ q_norm_out,
            float *__restrict__ k_norm_out,
            int cta_id,
            int num_ctas)
        {
            constexpr float kQueryScale = 0x1.6a09e6p-4f; // Exact 1/sqrt(128)
            const int n_qkv = inv.w_qkv.n;
            const int n_k = inv.n_k_heads;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            const int total_pairs = live_rows * n_k;
            const int warp = static_cast<int>(threadIdx.x >> 5);
            const int lane = static_cast<int>(threadIdx.x & 31u);
            const int total_warps = num_ctas * 8;

            for (int idx = cta_id * 8 + warp; idx < total_pairs; idx += total_warps)
            {
                const int t = idx / n_k;
                const int kh = idx - t * n_k;
                const float *row_in = inv.gdn_recurrence_in + static_cast<std::size_t>(t) * n_qkv;
                const float *qs = row_in + static_cast<std::size_t>(kh) * 128u;
                const float *ks = row_in + key_span + static_cast<std::size_t>(kh) * 128u;

                float qv[4], kv[4];
                float q_sq = 0.0f, k_sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int d = lane + i * 32;
                    qv[i] = qs[d];
                    kv[i] = ks[d];
                    q_sq = fmaf(qv[i], qv[i], q_sq);
                    k_sq = fmaf(kv[i], kv[i], k_sq);
                }
                if (inv.use_qk_l2norm)
                {
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                    {
                        q_sq += __shfl_xor_sync(0xffffffffu, q_sq, m);
                        k_sq += __shfl_xor_sync(0xffffffffu, k_sq, m);
                    }
                    const float q_inv = kQueryScale / sqrtf(q_sq + 1e-6f);
                    const float k_inv = 1.0f / sqrtf(k_sq + 1e-6f);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        qv[i] *= q_inv;
                        kv[i] *= k_inv;
                    }
                }
                else
                {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        qv[i] *= kQueryScale;
                }
                const std::size_t dst_off = static_cast<std::size_t>(idx) * 128u;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int d = lane + i * 32;
                    q_norm_out[dst_off + d] = qv[i];
                    k_norm_out[dst_off + d] = kv[i];
                }
            }
        }

        /** @brief Phase 6 (Short M < 192): Exact deterministic serial per-head GDN recurrence. */
        __device__ __forceinline__ void phase6SerialRecurrence(
            const PrefillGDNInvocation &inv,
            PrefillGDNShared &sh,
            int live_rows,
            const float *__restrict__ q_norm,
            const float *__restrict__ k_norm,
            int cta_id,
            int num_ctas)
        {
            const int n_v = inv.n_v_heads;
            const int n_k = inv.n_k_heads;
            const int n_qkv = inv.w_qkv.n;
            const int n_z = n_v * 128;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            constexpr int kSlicesPerHead = 8; // 16 V rows per CTA (2 V rows per warp)
            const int total_slices = n_v * kSlicesPerHead;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;

            for (int slice = cta_id; slice < total_slices; slice += num_ctas)
            {
                const int h = slice / kSlicesPerHead;
                const int sl = slice - h * kSlicesPerHead;
                int kh = (h + inv.global_v_offset) % n_k;
                if (kh < 0) kh += n_k;

                const int vi0 = sl * 16 + warp * 2;
                const int vi1 = vi0 + 1;
                float *S_head = inv.recurrence_state + static_cast<std::size_t>(h) * 128u * 128u;
                float4 sv0 = *reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(vi0) * 128u + lane * 4);
                float4 sv1 = *reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(vi1) * 128u + lane * 4);

                const float a_log_h = inv.A_log[h];
                const float dt_b_h = inv.dt_bias[h];

                for (int t = 0; t < live_rows; ++t)
                {
                    if (tid < 128)
                    {
                        const std::size_t qk_off = (static_cast<std::size_t>(t) * n_k + kh) * 128u + tid;
                        sh.rec.q_buf[tid] = q_norm[qk_off];
                        sh.rec.k_buf[tid] = k_norm[qk_off];
                    }
                    __syncthreads();

                    const float a_val = inv.a_out[static_cast<std::size_t>(t) * n_v + h] + dt_b_h;
                    const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
                    const float decay = expf(a_log_h * sp);
                    const float beta = 1.0f / (1.0f + expf(-inv.b_out[static_cast<std::size_t>(t) * n_v + h]));

                    const float4 kv4 = *reinterpret_cast<const float4 *>(sh.rec.k_buf + lane * 4);
                    const float4 qv4 = *reinterpret_cast<const float4 *>(sh.rec.q_buf + lane * 4);

                    sv0.x *= decay; sv0.y *= decay; sv0.z *= decay; sv0.w *= decay;
                    sv1.x *= decay; sv1.y *= decay; sv1.z *= decay; sv1.w *= decay;

                    float kv0 = fmaf(sv0.x, kv4.x, fmaf(sv0.y, kv4.y, fmaf(sv0.z, kv4.z, sv0.w * kv4.w)));
                    float kv1 = fmaf(sv1.x, kv4.x, fmaf(sv1.y, kv4.y, fmaf(sv1.z, kv4.z, sv1.w * kv4.w)));
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                    {
                        kv0 += __shfl_xor_sync(0xffffffffu, kv0, m);
                        kv1 += __shfl_xor_sync(0xffffffffu, kv1, m);
                    }

                    const float *v_row = inv.gdn_recurrence_in + static_cast<std::size_t>(t) * n_qkv +
                                         2u * key_span + static_cast<std::size_t>(h) * 128u;
                    const float d0 = (v_row[vi0] - kv0) * beta;
                    const float d1 = (v_row[vi1] - kv1) * beta;

                    sv0.x = fmaf(kv4.x, d0, sv0.x); sv0.y = fmaf(kv4.y, d0, sv0.y);
                    sv0.z = fmaf(kv4.z, d0, sv0.z); sv0.w = fmaf(kv4.w, d0, sv0.w);
                    sv1.x = fmaf(kv4.x, d1, sv1.x); sv1.y = fmaf(kv4.y, d1, sv1.y);
                    sv1.z = fmaf(kv4.z, d1, sv1.z); sv1.w = fmaf(kv4.w, d1, sv1.w);

                    float o0 = fmaf(sv0.x, qv4.x, fmaf(sv0.y, qv4.y, fmaf(sv0.z, qv4.z, sv0.w * qv4.w)));
                    float o1 = fmaf(sv1.x, qv4.x, fmaf(sv1.y, qv4.y, fmaf(sv1.z, qv4.z, sv1.w * qv4.w)));
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                    {
                        o0 += __shfl_xor_sync(0xffffffffu, o0, m);
                        o1 += __shfl_xor_sync(0xffffffffu, o1, m);
                    }
                    if (lane == 0)
                    {
                        float *out_h = inv.attn_output + static_cast<std::size_t>(t) * n_z + h * 128;
                        out_h[vi0] = o0;
                        out_h[vi1] = o1;
                    }
                    __syncthreads();
                }

                *reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(vi0) * 128u + lane * 4) = sv0;
                *reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(vi1) * 128u + lane * 4) = sv1;
            }
        }

        /** @brief Phase 6a (Long M >= 192): Parallel Chunkwise WY (C=64) L_inv, W, U0, and Intra-A. */
        __device__ __forceinline__ void phase6aWYChunkPrep(
            const PrefillGDNInvocation &inv,
            PrefillGDNShared &sh,
            int live_rows,
            const float *__restrict__ q_norm,
            const float *__restrict__ k_norm,
            float *__restrict__ wy_g_cum,
            float *__restrict__ wy_w,
            float *__restrict__ wy_u0,
            float *__restrict__ wy_a_intra,
            int cta_id,
            int num_ctas)
        {
            constexpr int C = 64;
            const int n_v = inv.n_v_heads;
            const int n_k = inv.n_k_heads;
            const int n_qkv = inv.w_qkv.n;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            const int nchunks = (live_rows + C - 1) / C;
            const int total_tasks = n_v * nchunks;
            const int tid = static_cast<int>(threadIdx.x);

            for (int task = cta_id; task < total_tasks; task += num_ctas)
            {
                const int h = task / nchunks;
                const int cid = task - h * nchunks;
                const int t0 = cid * C;
                const int clen = min(C, live_rows - t0);
                int kh = (h + inv.global_v_offset) % n_k;
                if (kh < 0) kh += n_k;

                // 1. Compute g_cum[0..clen-1] and beta[0..clen-1]
                if (tid == 0)
                {
                    const float a_log_h = inv.A_log[h];
                    const float dt_b_h = inv.dt_bias[h];
                    float g_run = 0.0f;
                    for (int i = 0; i < clen; ++i)
                    {
                        const int t = t0 + i;
                        const float x = inv.a_out[static_cast<std::size_t>(t) * n_v + h] + dt_b_h;
                        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                        g_run += a_log_h * sp;
                        sh.wy.g_cum[i] = g_run;
                        sh.wy.beta[i] = 1.0f / (1.0f + expf(-inv.b_out[static_cast<std::size_t>(t) * n_v + h]));
                    }
                    for (int i = clen; i < C; ++i)
                    {
                        sh.wy.g_cum[i] = g_run;
                        sh.wy.beta[i] = 0.0f;
                    }
                }
                __syncthreads();

                if (tid < C)
                    wy_g_cum[(static_cast<std::size_t>(h) * nchunks + cid) * C + tid] = sh.wy.g_cum[tid];

                // 2. Build lower-triangular M[i][j] = beta[i] * exp(g_cum[i] - g_cum[j]) * <k_i, k_j>
                //    AND store A_intra[i][j] = exp(g_cum[i] - g_cum[j]) * <q_i, k_j> (j <= i)
                float *a_dst = wy_a_intra + (static_cast<std::size_t>(h) * nchunks + cid) * (C * C);
                for (int pair = tid; pair < C * C; pair += 256)
                {
                    const int i = pair >> 6;
                    const int j = pair & 63;
                    if (i < clen && j <= i)
                    {
                        const float *ki = k_norm + (static_cast<std::size_t>(t0 + i) * n_k + kh) * 128u;
                        const float *qi = q_norm + (static_cast<std::size_t>(t0 + i) * n_k + kh) * 128u;
                        const float *kj = k_norm + (static_cast<std::size_t>(t0 + j) * n_k + kh) * 128u;
                        float dot_kk = 0.0f;
                        float dot_qk = 0.0f;
#pragma unroll 4
                        for (int d = 0; d < 128; ++d)
                        {
                            const float kjd = kj[d];
                            dot_kk = fmaf(ki[d], kjd, dot_kk);
                            dot_qk = fmaf(qi[d], kjd, dot_qk);
                        }
                        const float dec = expf(sh.wy.g_cum[i] - sh.wy.g_cum[j]);
                        a_dst[i * C + j] = dec * dot_qk;
                        sh.wy.mat[i][j] = (j < i) ? (sh.wy.beta[i] * dec * dot_kk) : 1.0f;
                    }
                    else
                    {
                        a_dst[i * C + j] = 0.0f;
                        sh.wy.mat[i][j] = (i == j) ? 1.0f : 0.0f;
                    }
                }
                __syncthreads();

                // 3. In-place unit lower-triangular inversion L_inv = (I + M)^{-1}
                //    Row-by-row forward substitution across 64 threads (j < i).
                //    MUST separate reading row M[i][p] from writing L_inv[i][j] via __syncthreads()
                //    so Warp 1 (j=32..63) and sm_86 ITS threads cannot overwrite M[i][p] while
                //    earlier threads (j < p) are still reading it!
                for (int i = 1; i < clen; ++i)
                {
                    float s = 0.0f;
                    if (tid < i)
                    {
                        const int j = tid;
                        s = -sh.wy.mat[i][j];
                        for (int p = j + 1; p < i; ++p)
                            s = fmaf(-sh.wy.mat[i][p], sh.wy.mat[p][j], s);
                    }
                    __syncthreads();
                    if (tid < i)
                        sh.wy.mat[i][tid] = s;
                    __syncthreads();
                }

                // 4. Materialize W[t, 0..127] and U0[t, 0..127]
                float *w_dst = wy_w + (static_cast<std::size_t>(h) * live_rows + t0) * 128u;
                float *u_dst = wy_u0 + (static_cast<std::size_t>(h) * live_rows + t0) * 128u;
                for (int elem = tid; elem < clen * 128; elem += 256)
                {
                    const int i = elem >> 7;
                    const int d = elem & 127;
                    float w_acc = 0.0f;
                    float u_acc = 0.0f;
                    for (int j = 0; j <= i; ++j)
                    {
                        const float linv = sh.wy.mat[i][j];
                        const float bj = sh.wy.beta[j];
                        const float k_jd = k_norm[(static_cast<std::size_t>(t0 + j) * n_k + kh) * 128u + d];
                        const float v_jd = inv.gdn_recurrence_in[
                            static_cast<std::size_t>(t0 + j) * n_qkv + 2u * key_span + static_cast<std::size_t>(h) * 128u + d];
                        w_acc = fmaf(linv * bj * expf(sh.wy.g_cum[j]), k_jd, w_acc);
                        u_acc = fmaf(linv * bj, v_jd, u_acc);
                    }
                    w_dst[elem] = w_acc;
                    u_dst[elem] = u_acc;
                }
                __syncthreads();
            }
        }

        /** @brief Phase 6b (Long M >= 192): Parallel-across-(head, V-slice) WY state prop + output. */
        __device__ __forceinline__ void phase6bWYStatePropAndOutput(
            const PrefillGDNInvocation &inv,
            PrefillGDNShared &sh,
            int live_rows,
            const float *__restrict__ q_norm,
            const float *__restrict__ k_norm,
            const float *__restrict__ wy_g_cum,
            const float *__restrict__ wy_w,
            const float *__restrict__ wy_u0,
            const float *__restrict__ wy_a_intra,
            int cta_id,
            int num_ctas)
        {
            constexpr int C = 64;
            const int n_v = inv.n_v_heads;
            const int n_k = inv.n_k_heads;
            const int n_z = n_v * 128;
            const int nchunks = (live_rows + C - 1) / C;
            constexpr int kSlicesPerHead = 8; // 16 V rows per CTA (2 V rows per warp)
            const int total_slices = n_v * kSlicesPerHead;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;

            for (int slice = cta_id; slice < total_slices; slice += num_ctas)
            {
                const int h = slice / kSlicesPerHead;
                const int sl = slice - h * kSlicesPerHead;
                int kh = (h + inv.global_v_offset) % n_k;
                if (kh < 0) kh += n_k;

                const int vi0 = sl * 16 + warp * 2;
                const int vi1 = vi0 + 1;
                float *S_head = inv.recurrence_state + static_cast<std::size_t>(h) * 128u * 128u;
                float4 sv0 = *reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(vi0) * 128u + lane * 4);
                float4 sv1 = *reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(vi1) * 128u + lane * 4);

                for (int cid = 0; cid < nchunks; ++cid)
                {
                    const int t0 = cid * C;
                    const int clen = min(C, live_rows - t0);
                    if (tid < C)
                        sh.rec.g_cum[tid] = wy_g_cum[(static_cast<std::size_t>(h) * nchunks + cid) * C + tid];
                    __syncthreads();

                    const float *w_chunk = wy_w + (static_cast<std::size_t>(h) * live_rows + t0) * 128u;
                    const float *u0_chunk = wy_u0 + (static_cast<std::size_t>(h) * live_rows + t0) * 128u;
                    const float *a_chunk = wy_a_intra + (static_cast<std::size_t>(h) * nchunks + cid) * (C * C);

                    // 1. Compute U_eff[i, v] = U0[i, v] - <W[i, :], S[v, :]> for i=0..clen-1
                    for (int i = 0; i < clen; ++i)
                    {
                        const float4 wv4 = *reinterpret_cast<const float4 *>(w_chunk + i * 128 + lane * 4);
                        float ws0 = fmaf(wv4.x, sv0.x, fmaf(wv4.y, sv0.y, fmaf(wv4.z, sv0.z, wv4.w * sv0.w)));
                        float ws1 = fmaf(wv4.x, sv1.x, fmaf(wv4.y, sv1.y, fmaf(wv4.z, sv1.z, wv4.w * sv1.w)));
#pragma unroll
                        for (int m = 16; m > 0; m >>= 1)
                        {
                            ws0 += __shfl_xor_sync(0xffffffffu, ws0, m);
                            ws1 += __shfl_xor_sync(0xffffffffu, ws1, m);
                        }
                        if (lane == 0)
                        {
                            sh.rec.u_chunk[i][warp * 2 + 0] = u0_chunk[i * 128 + vi0] - ws0;
                            sh.rec.u_chunk[i][warp * 2 + 1] = u0_chunk[i * 128 + vi1] - ws1;
                        }
                    }
                    __syncthreads();

                    // 2. Output O[i, v] = exp(g_cum[i]) * <q_i, S[v, :]> + sum_{j<=i} A[i,j] * U_eff[j, v]
                    for (int i = 0; i < clen; ++i)
                    {
                        const float *qi = q_norm + (static_cast<std::size_t>(t0 + i) * n_k + kh) * 128u;
                        const float4 qv4 = *reinterpret_cast<const float4 *>(qi + lane * 4);
                        float o0 = fmaf(qv4.x, sv0.x, fmaf(qv4.y, sv0.y, fmaf(qv4.z, sv0.z, qv4.w * sv0.w)));
                        float o1 = fmaf(qv4.x, sv1.x, fmaf(qv4.y, sv1.y, fmaf(qv4.z, sv1.z, qv4.w * sv1.w)));
#pragma unroll
                        for (int m = 16; m > 0; m >>= 1)
                        {
                            o0 += __shfl_xor_sync(0xffffffffu, o0, m);
                            o1 += __shfl_xor_sync(0xffffffffu, o1, m);
                        }
                        if (lane == 0)
                        {
                            const float eg = expf(sh.rec.g_cum[i]);
                            float y0 = eg * o0;
                            float y1 = eg * o1;
                            const float *ai = a_chunk + i * C;
                            for (int j = 0; j <= i; ++j)
                            {
                                const float aij = ai[j];
                                y0 = fmaf(aij, sh.rec.u_chunk[j][warp * 2 + 0], y0);
                                y1 = fmaf(aij, sh.rec.u_chunk[j][warp * 2 + 1], y1);
                            }
                            float *out_h = inv.attn_output + static_cast<std::size_t>(t0 + i) * n_z + h * 128;
                            out_h[vi0] = y0;
                            out_h[vi1] = y1;
                        }
                    }

                    // 3. State update at chunk boundary:
                    //    S[v, k] = exp(g_end) * S[v, k] + sum_{i=0..clen-1} exp(g_end - g[i]) * k_i[k] * U_eff[i, v]
                    const float g_end = sh.rec.g_cum[clen - 1];
                    const float chunk_dec = expf(g_end);
                    sv0.x *= chunk_dec; sv0.y *= chunk_dec; sv0.z *= chunk_dec; sv0.w *= chunk_dec;
                    sv1.x *= chunk_dec; sv1.y *= chunk_dec; sv1.z *= chunk_dec; sv1.w *= chunk_dec;
                    for (int i = 0; i < clen; ++i)
                    {
                        const float dec_i = expf(g_end - sh.rec.g_cum[i]);
                        const float u0_d = dec_i * sh.rec.u_chunk[i][warp * 2 + 0];
                        const float u1_d = dec_i * sh.rec.u_chunk[i][warp * 2 + 1];
                        const float *ki = k_norm + (static_cast<std::size_t>(t0 + i) * n_k + kh) * 128u;
                        const float4 kv4 = *reinterpret_cast<const float4 *>(ki + lane * 4);
                        sv0.x = fmaf(kv4.x, u0_d, sv0.x); sv0.y = fmaf(kv4.y, u0_d, sv0.y);
                        sv0.z = fmaf(kv4.z, u0_d, sv0.z); sv0.w = fmaf(kv4.w, u0_d, sv0.w);
                        sv1.x = fmaf(kv4.x, u1_d, sv1.x); sv1.y = fmaf(kv4.y, u1_d, sv1.y);
                        sv1.z = fmaf(kv4.z, u1_d, sv1.z); sv1.w = fmaf(kv4.w, u1_d, sv1.w);
                    }
                    __syncthreads();
                }

                *reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(vi0) * 128u + lane * 4) = sv0;
                *reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(vi1) * 128u + lane * 4) = sv1;
            }
        }

        /** @brief Phase 6d: Fused GatedRMSNorm(attn_output, Z, gamma) + SingleQ8 into scratch. */
        __device__ __forceinline__ void phase6dGatedNormQ8(
            const PrefillGDNInvocation &inv,
            int live_rows,
            int8_t *__restrict__ out_q8_codes,
            float *__restrict__ out_q8_scales,
            int16_t *__restrict__ out_q8_sums,
            int cta_id,
            int num_ctas)
        {
            const int n_v = inv.n_v_heads;
            const int n_z = n_v * 128;
            const int blocks_per_row = n_z / 32;
            const int total_heads = live_rows * n_v;
            const int warp = static_cast<int>(threadIdx.x >> 5);
            const int lane = static_cast<int>(threadIdx.x & 31u);
            const int total_warps = num_ctas * 8;

            for (int idx = cta_id * 8 + warp; idx < total_heads; idx += total_warps)
            {
                const int t = idx / n_v;
                const int h = idx - t * n_v;
                const std::size_t base = static_cast<std::size_t>(t) * n_z + h * 128;
                float vals[4];
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    vals[i] = inv.attn_output[base + i * 32 + lane];
                    sq = fmaf(vals[i], vals[i], sq);
                }
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    sq += __shfl_xor_sync(0xffffffffu, sq, m);
                const float inv_rms = rsqrtf(sq / 128.0f + inv.ssm_norm_eps);

#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int d = i * 32 + lane;
                    const float g_eff = inv.ssm_norm_subtract_one
                        ? (1.0f + inv.ssm_norm_gamma[d]) : inv.ssm_norm_gamma[d];
                    const float z = inv.z_out[base + d];
                    float gate;
                    if (inv.ssm_norm_activation == GatedNormActivation::SiLU)
                        gate = z / (1.0f + expf(-z));
                    else if (inv.ssm_norm_activation == GatedNormActivation::Sigmoid)
                        gate = 1.0f / (1.0f + expf(-z));
                    else
                        gate = z;
                    const float y = vals[i] * inv_rms * g_eff * gate;
                    inv.attn_output[base + d] = y;
                    const std::size_t q_blk = static_cast<std::size_t>(t) * blocks_per_row + h * 4 + i;
                    retained_prefill::quantizeWarp32BlockQ8(
                        y,
                        out_q8_codes + q_blk * 32u,
                        out_q8_scales + q_blk,
                        out_q8_sums + q_blk * 4u,
                        static_cast<unsigned>(lane));
                }
            }
        }
    } // namespace detail

    /**
     * @brief Resident cooperative sm_86 Full GDN Prefill megakernel (1 launch per GDN layer).
     *
     * Compiled at 3 CTAs/SM (`246` resident CTAs on RTX 3090) for specialized modes and
     * 2 CTAs/SM for `GeneralCompat`, strictly `0B` register spills.
     */
    template <PrefillGDNCodebookMode Mode>
    __global__ __launch_bounds__(256, Mode == PrefillGDNCodebookMode::GeneralCompat ? 1 : 2)
    void cudaRetainedPrefillGDNKernel(const __grid_constant__ PrefillGDNInvocation inv)
    {
        constexpr bool kCompat = (Mode == PrefillGDNCodebookMode::GeneralCompat);
        constexpr uint8_t kQkvCb =
            (Mode == PrefillGDNCodebookMode::Q8Only || Mode == PrefillGDNCodebookMode::Q8_Q6) ? 19u :
            (Mode == PrefillGDNCodebookMode::Q6_Q8 || Mode == PrefillGDNCodebookMode::Q6_Q6 || Mode == PrefillGDNCodebookMode::Q6_Q5) ? 8u :
            (Mode == PrefillGDNCodebookMode::Q5_Q8 || Mode == PrefillGDNCodebookMode::Q5_Q5) ? 7u : 5u;
        constexpr uint8_t kOutCb =
            (Mode == PrefillGDNCodebookMode::Q6_Q6 || Mode == PrefillGDNCodebookMode::Q8_Q6) ? 8u :
            (Mode == PrefillGDNCodebookMode::Q5_Q5 || Mode == PrefillGDNCodebookMode::Q6_Q5) ? 7u :
            (Mode == PrefillGDNCodebookMode::Q4_Q4) ? 5u : 19u;

        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0)
            return;

        __shared__ detail::PrefillGDNShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);

        auto sptr = [&](int idx) -> unsigned char * {
            return static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[idx];
        };

        // Phase 1: Optional previous HC Write + BranchRMSNorm(4H) + SingleQ8 + Injection
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sptr(0));
            auto *norm_scales = reinterpret_cast<float *>(sptr(1));
            auto *norm_sums   = reinterpret_cast<int16_t *>(sptr(2));
            retained_prefill::phasePrefillHCWriteNormQ8(
                sh.norm_256, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.norm_gain, inv.normalized_out,
                norm_codes, norm_scales, norm_sums, inv.injection, inv.injection_out, cta_id, num_ctas);
            grid.sync();

            // Optional quantised HC injection (compat path)
            if constexpr (kCompat)
            {
                if (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection_out != nullptr)
                {
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, norm_codes, norm_scales, norm_sums, inv.injection.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.injection_out, 4});
                }
            }

            // Phase 2a: HC Down [R, 4H]
            if constexpr (kCompat)
            {
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, norm_codes, norm_scales, norm_sums, inv.hc_down.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.raw_down_out, inv.low_rank});
            }
            else
            {
                retained_prefill::persistentImmaGemmTileLoop<19>(
                    sh.imma, norm_codes, norm_scales, nullptr, inv.hc_down.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.raw_down_out, inv.low_rank});
            }
            grid.sync();
        }

        // Phase 2b + 3a: /4-SiLU + Two-Term Q8 -> HC Up [4H, R]
        {
            auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(3));
            auto *down_p_sc    = reinterpret_cast<float *>(sptr(4));
            auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(5));
            auto *down_r_sc    = reinterpret_cast<float *>(sptr(6));
            retained_prefill::phasePrefillHCDownSiluTwoTerm(
                live_rows, inv.low_rank, inv.raw_down_out, inv.activated_down_out,
                down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            grid.sync();

            if constexpr (kCompat)
            {
                retained_prefill::dispatchTwoTermImmaGemmAll19(
                    sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_up.quantised, live_rows, inv.read_logits_out, cta_id, num_ctas);
            }
            else
            {
                retained_prefill::persistentTwoTermImmaGemm<19>(
                    sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_up.quantised, live_rows, inv.read_logits_out, cta_id, num_ctas);
            }
            grid.sync();
        }

        // Phase 3b + 4: HC ResidualRead + SingleQ8(mixed) -> QKV + Z + Alpha + Beta
        {
            auto *q8_codes  = reinterpret_cast<int8_t *>(sptr(7));
            auto *q8_scales = reinterpret_cast<float *>(sptr(8));
            auto *q8_sums   = reinterpret_cast<int16_t *>(sptr(9));
            retained_prefill::phasePrefillHCReadNormQ8(
                sh.norm_256, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                false, nullptr, 0.0f, false, nullptr,
                q8_codes, q8_scales, q8_sums, nullptr, nullptr, cta_id, num_ctas);
            grid.sync();

            if constexpr (kCompat)
            {
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, q8_codes, q8_scales, q8_sums, inv.w_qkv.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.qkv_out, inv.w_qkv.n});
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, q8_codes, q8_scales, q8_sums, inv.w_z.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.z_out, inv.w_z.n});
            }
            else
            {
                retained_prefill::persistentImmaGemmTileLoop<kQkvCb>(
                    sh.imma, q8_codes, q8_scales, q8_sums, inv.w_qkv.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.qkv_out, inv.w_qkv.n});
                retained_prefill::persistentImmaGemmTileLoop<kQkvCb>(
                    sh.imma, q8_codes, q8_scales, q8_sums, inv.w_z.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.z_out, inv.w_z.n});
            }
            for (int ctrl = 0; ctrl < 2; ++ctrl)
            {
                const PrefillMatrixOperand &w_ctrl = (ctrl == 0) ? inv.w_a : inv.w_b;
                float *out_ctrl = (ctrl == 0) ? inv.a_out : inv.b_out;
                if (w_ctrl.encoding == WeightEncoding::NativeQuantised)
                {
                    if constexpr (kCompat)
                        retained_prefill::dispatchImmaGemmAll19(
                            sh.imma, q8_codes, q8_scales, q8_sums, w_ctrl.quantised, live_rows,
                            cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{out_ctrl, inv.n_v_heads});
                    else if (w_ctrl.quantised.codebook_id == 19u)
                        retained_prefill::persistentImmaGemmTileLoop<19>(
                            sh.imma, q8_codes, q8_scales, nullptr, w_ctrl.quantised, live_rows,
                            cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{out_ctrl, inv.n_v_heads});
                    else if (w_ctrl.quantised.codebook_id == kQkvCb)
                        retained_prefill::persistentImmaGemmTileLoop<kQkvCb>(
                            sh.imma, q8_codes, q8_scales, q8_sums, w_ctrl.quantised, live_rows,
                            cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{out_ctrl, inv.n_v_heads});
                    else
                        __trap();
                }
                else
                {
                    retained_prefill::persistentFloatingProjection(
                        inv.mixed_out, w_ctrl, out_ctrl, live_rows, cta_id, num_ctas);
                }
            }
            grid.sync();
        }

        // Phase 5 + 6: Causal ShortConv1d + SiLU + Q/K L2Norm + Recurrence (WY or Serial)
        {
            auto *q_norm = reinterpret_cast<float *>(sptr(10));
            auto *k_norm = reinterpret_cast<float *>(sptr(11));
            detail::phase5ShortConvAndNorm(inv, live_rows, q_norm, k_norm, cta_id, num_ctas);
            grid.sync();
            detail::phase5bQKL2Norm(inv, live_rows, q_norm, k_norm, cta_id, num_ctas);
            grid.sync();

            if (live_rows >= 192)
            {
                auto *wy_g_cum   = reinterpret_cast<float *>(sptr(12));
                auto *wy_w       = reinterpret_cast<float *>(sptr(13));
                auto *wy_u0      = reinterpret_cast<float *>(sptr(14));
                auto *wy_a_intra = reinterpret_cast<float *>(sptr(15));
                detail::phase6aWYChunkPrep(
                    inv, sh, live_rows, q_norm, k_norm, wy_g_cum, wy_w, wy_u0, wy_a_intra, cta_id, num_ctas);
                grid.sync();
                detail::phase6bWYStatePropAndOutput(
                    inv, sh, live_rows, q_norm, k_norm, wy_g_cum, wy_w, wy_u0, wy_a_intra, cta_id, num_ctas);
            }
            else
            {
                detail::phase6SerialRecurrence(inv, sh, live_rows, q_norm, k_norm, cta_id, num_ctas);
            }
            grid.sync();
        }

        // Phase 6d + 7: GatedRMSNorm + SingleQ8(gdn_out) -> ssm_out
        {
            auto *q8_codes  = reinterpret_cast<int8_t *>(sptr(7));
            auto *q8_scales = reinterpret_cast<float *>(sptr(8));
            auto *q8_sums   = reinterpret_cast<int16_t *>(sptr(9));
            detail::phase6dGatedNormQ8(inv, live_rows, q8_codes, q8_scales, q8_sums, cta_id, num_ctas);
            grid.sync();

            if constexpr (kCompat)
            {
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, q8_codes, q8_scales, q8_sums, inv.ssm_out.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.attn_proj_out, inv.hidden});
            }
            else
            {
                retained_prefill::persistentImmaGemmTileLoop<kOutCb>(
                    sh.imma, q8_codes, q8_scales, q8_sums, inv.ssm_out.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.attn_proj_out, inv.hidden});
            }
        }
    }
} // namespace llaminar2::cuda::retained_prefill_gdn
