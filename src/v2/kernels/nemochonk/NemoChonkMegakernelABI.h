/**
 * @file NemoChonkMegakernelABI.h
 * @brief Backend-symmetric, trivially copyable ABI for NemoChonk persistent
 *        cooperative per-layer megakernels (CUDA sm_86, ROCm gfx906, CPU).
 *
 * Every invocation struct is sealed before graph capture (zero host pointers,
 * zero hot-path allocations, zero blocking syncs, exact non-null streams).
 *
 * All weight descriptors support the complete NativeQuantised codebook surface
 * (Q8_0, MXFP4, IQ2_S, IQ3_S, Q4_K, Q6_K, Q5_K, Q4_0, IQ4_NL, IQ4_XS, ...)
 * as well as floating formats (F32, F16, BF16). Compile-time specializations
 * accelerate hot pairs while universal codebook entry points guarantee total
 * coverage without ever falling back to unfused stages.
 *
 * Grouped MTP verification (M = 1..16) enforces 0-ULP serial-row byte
 * equivalence against M = 1 decode on every backend.
 */
#pragma once

#include "../common/DeviceNativeQuantisedMatrixDesc.h"
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace llaminar2::nemochonk
{
    /** @brief Matrix storage class accepted by every NemoChonk megakernel projection. */
    enum class MatrixEncoding : std::uint8_t
    {
        NativeQuantised = 0, ///< Prepared DeviceNativeQuantisedMatrixDesc (all 20+ codebooks incl. Q8_0, MXFP4, IQ2_S, IQ3_S).
        FP32 = 1,            ///< Row-major contiguous FP32 [N, K].
        FP16 = 2,            ///< Row-major contiguous FP16 [N, K].
        BF16 = 3,            ///< Row-major contiguous BF16 [N, K].
        CPUNativeQuantised = 4, ///< CPU prepared CPUNativeQuantisedPackedWeights* stored in floating_data (CPU only).
    };

    /** @brief Unified matrix descriptor (trivially copyable, sealed before graph capture). */
    struct MatrixDesc
    {
        MatrixEncoding encoding = MatrixEncoding::NativeQuantised;
        DeviceNativeQuantisedMatrixDesc nq{}; ///< Valid when encoding == NativeQuantised.
        const void *floating_data = nullptr;  ///< Valid when encoding != NativeQuantised (or CPUNativeQuantisedPackedWeights*).
        int rows = 0;                         ///< Output dimension N.
        int cols = 0;                         ///< Input dimension K.
    };
    static_assert(std::is_trivially_copyable_v<MatrixDesc>);

    /** @brief Optional fused previous-layer post-AllReduce epilogue folded into a consumer megakernel. */
    enum class PrevEpilogueKind : std::uint8_t
    {
        None = 0,                        ///< No prologue action (streams already initialized).
        PlainWideResWrite = 1,           ///< Fold previous mixer/dense-FFN output [M, H] into 3-stream wide residual.
        MoELatentUpWideResWrite = 2,     ///< Fold previous MoE fused-AR [M, H + 768]: routed_norm -> latent_up + shared -> wide_res_write.
        MTPPlainResidualMoELatentUp = 3, ///< MTP blk.40 post-AR: residual + shared + (routed_norm -> latent_up) -> shared_head_norm.
        InitWideResFromEmbed = 4,        ///< Layer 0: broadcast [M, H] embedding in prev_ar_buf into all 3 wide-res streams [M, 3, H].
    };

    /** @brief Fused previous-layer epilogue payload (zero separate post-AllReduce launch). */
    struct PrevEpilogueDesc
    {
        PrevEpilogueKind kind = PrevEpilogueKind::None;
        const float *prev_ar_buf = nullptr;     ///< [M, H] (Plain) or [M, H + D_latent] (MoE fused AR).
        const float *hc_mix = nullptr;          ///< [3, 3] FP32 (or nullptr if unused).
        const float *hc_write = nullptr;        ///< [3] FP32.
        const float *routed_norm_w = nullptr;   ///< [D_latent] FP32 (MoE only).
        MatrixDesc latent_up{};                 ///< [H, D_latent] (MoE only).
        float rms_eps = 1e-5f;
    };
    static_assert(std::is_trivially_copyable_v<PrevEpilogueDesc>);

    /**
     * @brief Invocation for persistent cooperative GDP (Gated DeltaProduct, P=3) layer megakernel.
     *
     * Executes in one resident cooperative launch (Prefill M=1..512+, Decode M=1, Verifier M=1..16):
     *   1. Optional prev_epilogue (updates 3-stream `streams` in-place).
     *   2. `cur = RMSNorm(wide_read(hc_attn_read, streams), attn_norm)`
     *      and (if `has_moe_shortcut`) `shortcut = RMSNorm(wide_read(hc_moe_read, streams), ffn_pre_exp_norm)`.
     *   3. Local head-sharded projections: `Q`, `K[0..2]`, `V[0..2]`, `G`, `alpha`, `beta[0..2]`.
     *   4. Depthwise causal `conv1d(k=4) + SiLU` on `[Q, K0..2, V0..2]` updating `conv_state` (with optional MTP snapshot).
     *   5. L2 norm (`fmaxf(sqrtf(sum), 1e-6f)`) on `q, k[0..2]`, `beta = sigmoid`, `g = softplus(alpha + dt_b) * ssm_a`.
     *   6. Exact 3-step Householder DeltaProduct recurrence on compact `[h_local, 128, 64]` state
     *      (decay on step 0, readout `q / sqrt(128)` on step 2).
     *   7. `o = RMSNorm_per_head64(o * SiLU(G), rms_eps) * ssm_norm`.
     *   8. Output projection `Wo_local` -> `mixer_out [M, H]` (partial sum for PeerPush AllReduce).
     */
    struct GDPMegakernelInvocation
    {
        PrevEpilogueDesc prev_epilogue{};

        float *streams = nullptr;              ///< 3-stream wide residual [M, 3, H] (in/out).
        float *shortcut_out = nullptr;         ///< Optional MoE shortcut [M, H] (written iff has_moe_shortcut).
        float *mixer_out = nullptr;            ///< Output partial [M, H] for PeerPush AllReduce.

        const float *hc_attn_read = nullptr;   ///< [3] FP32.
        const float *attn_norm_w = nullptr;    ///< [H] FP32.
        const float *hc_moe_read = nullptr;    ///< [3] FP32 (iff has_moe_shortcut).
        const float *ffn_pre_exp_norm_w = nullptr; ///< [H] FP32 (iff has_moe_shortcut).
        bool has_moe_shortcut = false;

        MatrixDesc wq{};                       ///< [h_local * 128, H]
        MatrixDesc wk[3]{};                    ///< 3 x [h_local * 128, H]
        MatrixDesc wv[3]{};                    ///< 3 x [h_local * 64, H]
        MatrixDesc wg{};                       ///< [h_local * 64, H]
        MatrixDesc ssm_alpha{};                ///< [h_local, H]
        MatrixDesc ssm_beta[3]{};              ///< 3 x [h_local, H]
        MatrixDesc wo{};                       ///< [H, h_local * 64]

        const float *conv_q_w = nullptr;       ///< [h_local * 128, 4] FP32
        const float *conv_k_w[3]{};            ///< 3 x [h_local * 128, 4] FP32
        const float *conv_v_w[3]{};            ///< 3 x [h_local * 64, 4] FP32
        const float *ssm_a = nullptr;          ///< [h_local] FP32 (already negative -exp(A_log))
        const float *ssm_dt_bias = nullptr;    ///< [h_local] FP32
        const float *ssm_norm_w = nullptr;     ///< [h_local * 64] FP32

        float *conv_state = nullptr;           ///< Persistent conv state [3, local_channels] (row-major [tap, ch]).
        float *ssm_state = nullptr;            ///< Persistent compact GDP state [h_local, 128, 64].
        float *conv_snapshot = nullptr;        ///< Optional MTP pre-transaction snapshot [3, local_channels].
        float *ssm_snapshot = nullptr;         ///< Optional MTP pre-transaction snapshot [h_local, 128, 64].
        bool save_mtp_snapshot = false;

        int d_model = 3072;
        int h_local = 0;                       ///< Local GDP heads (24 / TP).
        int d_k = 128;
        int d_v = 64;
        int max_rows = 1;                      ///< Capacity rows (graph capture bound).
        const int *device_live_rows = nullptr; ///< Optional device-owned live row count (nullptr => use max_rows).
        float rms_eps = 1e-5f;
        float decay_min = 0.0f;                ///< Negative lower clamp if < 0, else unclamped.
        bool verifier_serial_mode = false;     ///< True for MTP grouped verifier (0-ULP serial-row byte equivalence).

        void *scratch = nullptr;               ///< Overlaid persistent megakernel scratch bank.
        std::size_t scratch_bytes = 0;
        std::uint32_t *grid_barrier = nullptr; ///< Zero-initialized 64B self-resetting grid barrier (ROCm HIP-graph safe).
    };
    static_assert(std::is_trivially_copyable_v<GDPMegakernelInvocation>);

    /**
     * @brief Invocation for persistent cooperative NoPE Sparse MQA + DSA Lightning Indexer megakernel.
     *
     * Handles both trunk MQA+DSA layers (3-stream wide residual) and MTP `blk.40` (plain residual).
     */
    struct MQADSAMegakernelInvocation
    {
        PrevEpilogueDesc prev_epilogue{};

        float *streams = nullptr;              ///< [M, 3, H] (trunk) or [M, H] (MTP plain residual).
        float *shortcut_out = nullptr;         ///< Optional MoE shortcut [M, H].
        float *mixer_out = nullptr;            ///< Output partial [M, H] for PeerPush AllReduce.

        const float *hc_attn_read = nullptr;   ///< [3] FP32 (nullptr for MTP plain residual).
        const float *attn_norm_w = nullptr;    ///< [H] FP32.
        const float *hc_moe_read = nullptr;    ///< [3] FP32 (iff trunk + has_moe_shortcut).
        const float *ffn_pre_exp_norm_w = nullptr; ///< [H] FP32 (iff has_moe_shortcut).
        bool is_mtp_plain_residual = false;
        bool has_moe_shortcut = false;

        MatrixDesc wq{};                       ///< [local_q_heads * head_dim, H]
        MatrixDesc wk{};                       ///< [head_dim, H] (1 KV head)
        MatrixDesc wv{};                       ///< [head_dim, H] (1 KV head)
        MatrixDesc wo{};                       ///< [H, local_q_heads * head_dim]

        // DSA Lightning Indexer weights
        const float *idx_q_norm_w = nullptr;   ///< [H] FP32
        const float *idx_q_norm_b = nullptr;   ///< [H] FP32
        const float *idx_k_norm_w = nullptr;   ///< [idx_dim] FP32
        const float *idx_k_norm_b = nullptr;   ///< [idx_dim] FP32
        MatrixDesc idx_q_b{};                  ///< [idx_heads * idx_dim, H]
        MatrixDesc idx_k{};                    ///< [idx_dim, H]
        MatrixDesc idx_proj{};                 ///< [idx_heads, H]

        // Persistent KV cache (1 KV head x head_dim) and DSA Indexer K cache (1 x idx_dim)
        float *kv_k_cache = nullptr;           ///< [max_ctx, head_dim] FP32 (or FP16 via kv_is_fp16)
        float *kv_v_cache = nullptr;           ///< [max_ctx, head_dim] FP32
        float *idx_k_cache = nullptr;          ///< [max_ctx, idx_dim] FP32
        bool kv_is_fp16 = false;

        int d_model = 3072;
        int local_q_heads = 0;                 ///< 16 / TP
        int head_dim = 256;
        int idx_heads = 4;
        int idx_dim = 128;
        int idx_top_k = 2048;
        int max_ctx = 0;
        int max_rows = 1;
        int past_len = 0;                      ///< Host past_len when device_past_len == nullptr.
        const int *device_past_len = nullptr;  ///< Device-owned live KV length before current rows.
        const int *device_live_rows = nullptr; ///< Optional device-owned live row count.
        int *device_cached_tokens_mut = nullptr; ///< Optional device cached_tokens advanced by M (MTP blk.40).
        int *device_ring_head_mut = nullptr;     ///< Optional device ring_head advanced by M % max_ctx.
        bool kv_cache_only = false;              ///< True for MTP shifted prefill (append K/V/idx_k only).
        float rms_eps = 1e-5f;
        float ln_eps = 1e-6f;
        bool verifier_serial_mode = false;

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::uint32_t *grid_barrier = nullptr;
    };
    static_assert(std::is_trivially_copyable_v<MQADSAMegakernelInvocation>);

    /**
     * @brief Invocation for persistent cooperative Dense FFN & Latent Shortcut MoE megakernel.
     *
     * - Dense FFN mode (`is_moe == false`):
     *     wide_res_write(attn_out) -> cur = RMSNorm(wide_read(hc_ffn_read), ffn_norm)
     *     -> clamped_relu_sqr(cur @ dense_up) @ dense_down -> output_buf [M, H].
     * - Latent Shortcut MoE mode (`is_moe == true`):
     *     wide_res_write(attn_out) (or plain residual add for MTP) -> cur = RMSNorm(..., ffn_norm)
     *     -> shared_partial[H] = clamped_relu_sqr(cur @ shared_up) @ shared_down
     *     -> router(shortcut @ router_w -> sigmoid + bias -> topK -> renorm * scale)
     *     -> latent[768] = shortcut @ latent_down
     *     -> routed_partial[768] = sum_k w_k * (clamped_relu_sqr(latent @ up_exp[e]) @ down_exp[e])
     *     -> writes contiguous [shared_partial (H) | routed_partial (768)] into output_buf [M, H + 768]
     *        so ONE SINGLE PeerPush AllReduce reduces both!
     */
    struct FFNMoEMegakernelInvocation
    {
        float *streams = nullptr;              ///< [M, 3, H] (trunk) or [M, H] (MTP plain residual).
        const float *attn_out = nullptr;       ///< Reduced mixer output [M, H].
        const float *shortcut_in = nullptr;    ///< Pre-mixer shortcut [M, H] (MoE only).
        float *output_buf = nullptr;           ///< [M, H] (Dense) or [M, H + D_latent] (MoE fused AR).

        const float *hc_attn_mix = nullptr;    ///< [3, 3] FP32 (nullptr for MTP).
        const float *hc_attn_write = nullptr;  ///< [3] FP32 (nullptr for MTP).
        const float *hc_ffn_read = nullptr;    ///< [3] FP32 (nullptr for MTP).
        const float *ffn_norm_w = nullptr;     ///< [H] FP32.
        bool is_mtp_plain_residual = false;
        bool is_moe = false;

        // Dense FFN (is_moe == false)
        MatrixDesc dense_up{};                 ///< [d_ff_local, H]
        MatrixDesc dense_down{};               ///< [H, d_ff_local]

        // Latent Shortcut MoE (is_moe == true)
        MatrixDesc router_w{};                 ///< [E, H] (F32 in canonical GGUFs)
        const float *router_bias = nullptr;    ///< [E] FP32
        MatrixDesc latent_down{};              ///< [D_latent, H]
        MatrixDesc shared_up{};                ///< [F_shared_local, H]
        MatrixDesc shared_down{};              ///< [H, F_shared_local]

        // Routed experts: array of E per-expert prepared descriptors (either all E experts
        // sharded along F_local, or ExpertIdApportioned with rows==0 for non-local experts).
        const MatrixDesc *routed_up_exps = nullptr;   ///< [E] device/host descriptors [F_local, D_latent]
        const MatrixDesc *routed_down_exps = nullptr; ///< [E] device/host descriptors [D_latent, F_local]
        bool routed_fast_q8_mxfp4 = false;            ///< True when every active routed expert is Q8_0/MXFP4/FP32.
        bool routed_fast_cuda_hot = false;            ///< True when every active routed expert is Q8_0/MXFP4/IQ2_S/IQ3_S/FP32.

        int d_model = 3072;
        int d_latent = 768;
        int num_experts = 512;
        int top_k = 10;
        int expert_intermediate = 0; ///< Per-expert local F_exp (required when experts are ID-apportioned across TP ranks).
        float expert_scale = 3.16f;
        bool expert_norm = true;
        bool router_bias_on_logits = false;
        float relu_clamp = 16.0f;
        float rms_eps = 1e-5f;

        int max_rows = 1;
        const int *device_live_rows = nullptr;
        bool verifier_serial_mode = false;

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::uint32_t *grid_barrier = nullptr;
    };
    static_assert(std::is_trivially_copyable_v<FFNMoEMegakernelInvocation>);

    /**
     * @brief Invocation for trunk final Wide-Residual readout or MTP blk.40 input mix.
     */
    struct HeadMTPMegakernelInvocation
    {
        enum class Mode : std::uint8_t
        {
            TrunkFinalReadout = 0, ///< Optional L39 write -> wide_read(hc_head_read) -> RMSNorm(output_norm) -> [M, H].
            MTPInputMix = 1,       ///< RMSNorm(embd, enorm) || RMSNorm(hidden, hnorm) -> @ eh_proj -> [M, H].
            MTPFinalReadout = 2,   ///< residual + shared + (routed_norm -> latent_up) -> RMSNorm(shared_head_norm) -> [M, H].
        };

        Mode mode = Mode::TrunkFinalReadout;
        PrevEpilogueDesc prev_epilogue{};

        float *streams = nullptr;              ///< [M, 3, H] (TrunkFinalReadout) or [M, H] (MTP residual).
        const float *embd_in = nullptr;        ///< [M, H] (MTPInputMix).
        const float *hidden_in = nullptr;      ///< [M, H] (MTPInputMix).
        float *output = nullptr;               ///< [M, H] ready for LMHead or MTP attention.
        float *pre_norm_hidden_out = nullptr;  ///< Optional [M, H] pre-output_norm hc_head_read(streams) for MTP TrunkFinalReadout.

        const float *hc_head_read = nullptr;   ///< [3] FP32 (TrunkFinalReadout).
        const float *norm_w = nullptr;         ///< [H] FP32 (output_norm or shared_head_norm or enorm).
        const float *hnorm_w = nullptr;        ///< [H] FP32 (MTPInputMix).
        MatrixDesc eh_proj{};                  ///< [H, 2*H] (MTPInputMix).

        int d_model = 3072;
        int d_latent = 768;
        int max_rows = 1;
        const int *device_live_rows = nullptr;
        int *device_cached_tokens_mut = nullptr; ///< Canonical device cached_tokens advanced by M at trunk end.
        int *device_ring_head_mut = nullptr;     ///< Canonical device ring_head advanced by M % max_ctx at trunk end.
        int max_ctx = 0;                         ///< Sequence capacity for clamping cached_tokens / wrapping ring_head.
        float rms_eps = 1e-5f;
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::uint32_t *grid_barrier = nullptr;
    };
    static_assert(std::is_trivially_copyable_v<HeadMTPMegakernelInvocation>);

    inline bool isFastQ8MXFP4Matrix(const MatrixDesc &m) noexcept
    {
        if (m.rows <= 0 || m.cols <= 0)
            return true;
        if (m.encoding == MatrixEncoding::FP32)
            return true;
        return m.encoding == MatrixEncoding::NativeQuantised &&
               (m.nq.codebook_id == 19u || m.nq.codebook_id == 25u);
    }

    inline bool isStrictQ8Matrix(const MatrixDesc &m) noexcept
    {
        if (m.rows <= 0 || m.cols <= 0)
            return true;
        return m.encoding == MatrixEncoding::NativeQuantised && m.nq.codebook_id == 19u;
    }

    inline bool isFastQ8OnlyMatrix(const MatrixDesc &m) noexcept
    {
        if (m.rows <= 0 || m.cols <= 0)
            return true;
        if (m.encoding == MatrixEncoding::FP32)
            return true;
        return m.encoding == MatrixEncoding::NativeQuantised && m.nq.codebook_id == 19u;
    }

    inline bool isFastCUDAHotMatrix(const MatrixDesc &m) noexcept
    {
        if (m.rows <= 0 || m.cols <= 0)
            return true;
        if (m.encoding == MatrixEncoding::FP32)
            return true;
        return m.encoding == MatrixEncoding::NativeQuantised &&
               (m.nq.codebook_id == 19u || m.nq.codebook_id == 25u ||
                m.nq.codebook_id == 13u || m.nq.codebook_id == 11u);
    }

    /** @brief Compute exact scratch byte budgets for each NemoChonk megakernel family. */
    [[nodiscard]] inline std::size_t gdpScratchBytes(int max_rows, int d_model, int h_local, int d_k, int d_v) noexcept
    {
        const std::size_t r = static_cast<std::size_t>(max_rows);
        const std::size_t h = static_cast<std::size_t>(d_model);
        const std::size_t q_dim = static_cast<std::size_t>(h_local) * d_k;
        const std::size_t v_dim = static_cast<std::size_t>(h_local) * d_v;
        const std::size_t max_k = h > v_dim ? h : v_dim;
        const std::size_t q8_bytes = r * (max_k + (max_k >> 5) * (sizeof(float) + 4u * sizeof(std::int32_t)));
        const std::size_t wy_w_bytes = (r >= 8u) ? (3u * r * q_dim * sizeof(float) + 256u) : 0u;
        const std::size_t tail_bytes = q8_bytes > wy_w_bytes ? q8_bytes : wy_w_bytes;
        const std::size_t fp32_floats = r * (h + 4u * q_dim + 5u * v_dim + 4u * static_cast<std::size_t>(h_local));
        const std::size_t epilogue_floats = r * (h + 768u);
        const std::size_t total = (fp32_floats > epilogue_floats ? fp32_floats : epilogue_floats) * sizeof(float) + tail_bytes + 4096u;
        return (total + 4095u) & ~std::size_t{4095u};
    }

    [[nodiscard]] inline std::size_t mqaDsaScratchBytes(int max_rows, int d_model, int local_q_heads,
                                                        int head_dim, int idx_heads, int idx_dim,
                                                        int max_ctx, int idx_top_k) noexcept
    {
        const std::size_t r = static_cast<std::size_t>(max_rows);
        const std::size_t h = static_cast<std::size_t>(d_model);
        const std::size_t q_dim = static_cast<std::size_t>(local_q_heads) * head_dim;
        const std::size_t max_k = h > q_dim ? h : q_dim;
        const std::size_t q8_bytes = r * (max_k + (max_k >> 5) * (sizeof(float) + 4u * sizeof(std::int32_t))) + 256u;
        const std::size_t score_rows = r < 64u ? r : 64u;
        const std::size_t floats =
            r * (2u * h +                                                   // cur + idx_q_ln
                 2u * q_dim +                                               // Q + attn_out
                 2u * static_cast<std::size_t>(head_dim) +                  // K + V
                 static_cast<std::size_t>(idx_dim) +                        // idx_k_raw
                 static_cast<std::size_t>(idx_heads) * idx_dim +            // idx_q
                 static_cast<std::size_t>(idx_heads) +                      // idx_w
                 static_cast<std::size_t>(idx_top_k)) +                     // idx_topk (int32)
            score_rows * static_cast<std::size_t>(max_ctx);                 // tiled idx_scores (<= 64 rows!)
        const std::size_t split_kv_bytes =
            (r <= 16u) ? (r * static_cast<std::size_t>(local_q_heads) * 32u * (static_cast<std::size_t>(head_dim) + 2u) * sizeof(float)) : 0u;
        const std::size_t radix_bytes = (256u * 256u + 528u) * sizeof(std::int32_t);
        const std::size_t total = floats * sizeof(float) + q8_bytes + split_kv_bytes + radix_bytes + 4096u;
        return (total + 4095u) & ~std::size_t{4095u};
    }

    [[nodiscard]] inline std::size_t ffnMoeScratchBytes(int max_rows, int d_model, bool is_moe,
                                                        int f_local, int d_latent,
                                                        int num_experts, int top_k, int f_exp) noexcept
    {
        const std::size_t r = static_cast<std::size_t>(max_rows);
        const std::size_t h = static_cast<std::size_t>(d_model);
        if (!is_moe)
        {
            const std::size_t f = static_cast<std::size_t>(f_local);
            const std::size_t max_k = h > f ? h : f;
            const std::size_t q8_bytes = r * (max_k + (max_k >> 5) * (sizeof(float) + 4u * sizeof(std::int32_t)));
            const std::size_t total = r * (h + f) * sizeof(float) + q8_bytes + 4096u;
            return (total + 4095u) & ~std::size_t{4095u};
        }
        const std::size_t d = static_cast<std::size_t>(d_latent);
        const std::size_t fsh = static_cast<std::size_t>(f_local);
        const std::size_t fe = static_cast<std::size_t>(f_exp);
        const std::size_t k = static_cast<std::size_t>(top_k);
        const std::size_t max_q_rows = r * (k > 1u ? k : 1u);
        std::size_t max_k = h > fsh ? h : fsh;
        if (d > max_k) max_k = d;
        if (fe > max_k) max_k = fe;
        const std::size_t q8_bytes = max_q_rows * (max_k + (max_k >> 5) * (sizeof(float) + 4u * sizeof(std::int32_t)));
        // Routed UP fuses directly into Q8 for all NativeQuantised prefill (M > 16); routed_hidden
        // is only materialized for decode/MTP (M <= 16) or 16-row floating prefill chunks (saves ~81 MiB/GPU!).
        const std::size_t routed_hidden_rows = r < 16u ? r : 16u;
        const std::size_t floats =
            r * (h + fsh + d + static_cast<std::size_t>(num_experts) + k * 2u + k * d) +
            routed_hidden_rows * k * fe;
        const std::size_t bucket_bytes =
            (static_cast<std::size_t>(num_experts) * 5u + r * k * 2u + 32u) * sizeof(std::int32_t);
        const std::size_t total = floats * sizeof(float) + q8_bytes + bucket_bytes + 4096u;
        return (total + 4095u) & ~std::size_t{4095u};
    }

    [[nodiscard]] inline std::size_t headMtpScratchBytes(int max_rows, int d_model, int d_latent) noexcept
    {
        const std::size_t r = static_cast<std::size_t>(max_rows);
        const std::size_t two_h = static_cast<std::size_t>(d_model) * 2u;
        const std::size_t q8_bytes = r * (two_h + (two_h >> 5) * (sizeof(float) + 4u * sizeof(std::int32_t)));
        const std::size_t floats = r * (two_h + static_cast<std::size_t>(d_latent));
        const std::size_t total = floats * sizeof(float) + q8_bytes + 4096u;
        return (total + 4095u) & ~std::size_t{4095u};
    }

} // namespace llaminar2::nemochonk
