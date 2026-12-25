/**
 * @file ROCmGroupedVerifierQSA.h
 * @brief Persistent cooperative per-layer ROCm Grouped MTP Verifier QSA Pre- & Post-Attention
 *        megakernel ABIs.
 *
 * Collapses each sparse-attention grouped verifier layer around the standalone
 * `qsa_indexer` and `selectedAttentionFP16Tiles` stages:
 *   - Pre-Attention (1 launch): optional prev HC write + BranchRMSNorm + inj +
 *     HC down/up TwoTermQ8 + ResidualRead + QSA prepareReplay + snapshotPrior +
 *     Wq(direct Q/fa_gate split)/Wk/Wv + qsa_key/query + QK RMSNorm + 64-dim RoPE +
 *     speculative FP16 KV append (no ring advance) + retainCandidates.
 *   - Post-Attention (1 launch): exact sigmoid fa_gate + SingleQ8 + Wo projection.
 *
 * Preserves 0-ULP serial-M1 equivalence across all 19 NativeQuantised codebooks
 * plus FP16/BF16/FP32 indexer/injection weights.
 */
#pragma once

#include "collective/PeerPushReduction.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierCommon.cuh"
#include "kernels/attention/AttentionDeviceParams.h"
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include "kernels/qwen4exp/QwenSparseReplay.h"

#include <hip/hip_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier_qsa
{
    using grouped_verifier::VerifierHCPrefixArgs;
    using grouped_verifier::VerifierMatrixOperand;
    using grouped_verifier::WeightEncoding;

    /** @brief Optional fused MTP InputMix prefix (`norm_hidden` + `norm_embedding` + `concat` + `eh_proj`). */
    struct VerifierMTPInputMixPrefixArgs
    {
        float eps = 1e-6f;
        const float *hidden_in = nullptr;           ///< [M, 4*H]
        const float *hidden_norm_gamma = nullptr;   ///< [4*H]
        float *norm_hidden_out = nullptr;           ///< [M, 4*H]
        const float *embedding_in = nullptr;        ///< [M, H]
        float *embedding_in_out = nullptr;          ///< Optional mutable [M, H] for inline AR#0 in-place writeback
        bool inline_embedding_peer_push_enabled = false;
        PeerPushBinding inline_embedding_peer_push{};
        const float *embedding_norm_gamma = nullptr;///< [H]
        float *norm_embedding_out = nullptr;        ///< [M, H]
        float *concat_out = nullptr;                ///< Optional [4*M, 2*H]
        VerifierMatrixOperand fc{};                 ///< [H, 2*H] NativeQuantised
        float *projected_out = nullptr;             ///< [4*M, H] (also == hc.trunk_out)
    };

    /** @brief Complete immutable grouped verifier QSA Pre-Attention invocation. */
    struct GroupedVerifierQSAPreInvocation
    {
        // Active geometry & live row count authority
        int row_capacity = 0;
        const std::int32_t *live_rows = nullptr;

        // Optional Phase 0: MTP predictor InputMix fused directly ahead of DenseFA HC Prefix
        bool has_mtp_input_mix = false;
        VerifierMTPInputMixPrefixArgs mtp_mix{};

        // Phases 1-3: HC Prefix
        VerifierHCPrefixArgs hc{};

        // QSA Replay & SnapshotPrior (executed before KV append / indexer when has_qsa_indexer is true)
        bool has_qsa_indexer = true;
        // Dense FA inline FP16 KV append WITH ring-head & cached-token advance (blk.48 predictor).
        bool has_dense_kv_append = false;
        const std::int32_t *d_cached_tokens = nullptr;
        const std::int32_t *d_ring_head = nullptr;
        std::int32_t *d_cached_tokens_mut = nullptr;
        std::int32_t *d_ring_head_mut = nullptr;
        const std::int32_t *position_ids_device = nullptr;
        int first_position = 0;
        int kv_token_capacity = 0;
        qwen4exp::QwenSparseReplay *replay_out = nullptr;
        attention::AttentionDeviceParams *row_params_out = nullptr;

        bool has_snapshot_prior = false;
        const float *accepted_partial = nullptr; ///< [4, 128]
        qwen4exp::QwenSparseTransactionPrior *transaction_prior = nullptr;
        qwen4exp::QwenSparsePriorTraffic *prior_traffic = nullptr;
        qwen4exp::QwenSparseWorkCounterRow prior_work_counters{};

        // Phase 4: QKV + Indexer Key/Query projections
        VerifierMatrixOperand wq{};
        VerifierMatrixOperand wk{};
        VerifierMatrixOperand wv{};
        VerifierMatrixOperand qsa_key{};
        VerifierMatrixOperand qsa_query{};
        bool has_query_proj = false;
        bool query_ranking_only_guard = false;
        float *Q_out = nullptr;        ///< [M, local_q_heads * 256]
        float *fa_gate_out = nullptr;  ///< [M, local_q_heads * 256]
        float *K_out = nullptr;        ///< [M, local_kv_heads * 256]
        float *V_out = nullptr;        ///< [M, local_kv_heads * 256]
        float *raw_key_out = nullptr;  ///< [M, 128]
        float *query_out = nullptr;    ///< [M, 512]

        // Phase 5: Q/K RMSNorm + 64-dim RoPE + Speculative FP16 KV append (no ring advance)
        const float *q_norm_gamma = nullptr;
        const float *k_norm_gamma = nullptr;
        float qk_norm_eps = 1e-6f;
        int local_q_heads = 0;
        int local_kv_heads = 0;
        int rotary_dim = 64;
        float rope_neg_log_theta = 0.0f;
        bool skip_k_rope = false;
        void *kv_keys_data = nullptr;
        void *kv_values_data = nullptr;
        std::size_t kv_token_stride_bytes = 0;
        std::size_t kv_head_stride_bytes = 0;
        bool kv_is_q8_1 = false;
        llaminar2::kv_hadamard::KVHadamardBasis kv_k_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::None;
        llaminar2::kv_hadamard::KVHadamardBasis kv_v_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::None;

        // RetainCandidates (copies live * 128 raw_key floats to retained_raw_key_out)
        bool has_retain_candidates = false;
        float *retained_raw_key_out = nullptr;
        std::uint64_t *retained_copied_bytes = nullptr;
        qwen4exp::QwenSparseWorkCounterRow retain_work_counters{};

        // Optional fused M=1 ProvenNoRanking indexer (pool block + identity selection in Phase 5)
        bool has_no_ranking_indexer = false;
        qwen4exp::QwenSparseIndexer no_ranking_indexer{};

        // Workspace scratch & IQ tables
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Complete immutable grouped verifier QSA Post-Attention invocation. */
    struct GroupedVerifierQSAPostInvocation
    {
        int row_capacity = 0;
        const std::int32_t *live_rows = nullptr;
        int hidden = 2560;
        int feature_dim = 0; ///< local_q_heads * 256
        float *attn_in_out = nullptr; ///< [M, feature_dim] (gated in-place)
        const float *fa_gate = nullptr; ///< [M, feature_dim]
        VerifierMatrixOperand wo{}; ///< [H, feature_dim]
        float *attn_proj_out = nullptr; ///< [M, H]
        bool has_fused_attn_reduce = false; ///< Fused M=1 virtual-33 FP16 attention partition reduce in Phase 1.
        const qwen4exp::QwenSparseAttentionPartial *fused_gpu_partials = nullptr;
        const std::int32_t *fused_selected_count = nullptr;
        qwen4exp::QwenSparseAttentionObservation *fused_observations = nullptr;
        bool has_fused_commit_partial = false; ///< Fused M=1 QSA partial-key commit in Phase 1 (CTA kGrid-1).
        const qwen4exp::QwenSparseReplay *fused_commit_replay = nullptr;
        const float *fused_commit_prior_partial = nullptr;
        const float *fused_commit_raw_keys = nullptr;
        const std::int32_t *fused_commit_accepted_rows = nullptr;
        float *fused_commit_partial_keys = nullptr;
        qwen4exp::QwenSparseWorkCounterRow fused_commit_work_counters{};
        bool inline_out_peer_push_enabled = false; ///< Fused Mode-1 P==4 2560-float PeerPush AR on attn_proj_out (60th-CTA epilogue).
        PeerPushBinding inline_out_peer_push{};
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        NativeEmbeddingIQTables iq_tables{};
    };

    struct GroupedVerifierQSAPreAdmission
    {
        GroupedVerifierQSAPreInvocation invocation{};
        const void *function = nullptr;
        unsigned grid_blocks = 0;
        unsigned block_threads = 256;
        int device_ordinal = -1;
    };

    struct GroupedVerifierQSAPostAdmission
    {
        GroupedVerifierQSAPostInvocation invocation{};
        const void *function = nullptr;
        unsigned grid_blocks = 0;
        unsigned block_threads = 256;
        int device_ordinal = -1;
    };

    [[nodiscard]] std::size_t groupedVerifierQSAPreScratchBytes(
        int row_capacity, int hidden, int low_rank) noexcept;

    [[nodiscard]] std::size_t groupedVerifierQSAPostScratchBytes(
        int row_capacity, int feature_dim) noexcept;

    /** @brief Device-free pure host QSA Pre-Attention kernel selector shared by admission and unit tests. */
    [[nodiscard]] const void *resolveROCmGroupedVerifierQSAPreKernel(
        const GroupedVerifierQSAPreInvocation &invocation,
        bool &needs_iq,
        bool &uses_compat) noexcept;

    /** @brief Device-free pure host QSA Post-Attention kernel selector shared by admission and unit tests. */
    [[nodiscard]] const void *resolveROCmGroupedVerifierQSAPostKernel(
        const GroupedVerifierQSAPostInvocation &invocation,
        bool &needs_iq,
        bool &uses_compat) noexcept;

    /** @brief True iff the ROCm device is a 60-CU wave64 GFX9 GPU supporting fused M=1 60x1024 inline PeerPush kernels. */
    [[nodiscard]] bool supportsROCm60CUWave64GFX9InlinePeerPush(int device_ordinal) noexcept;

    [[nodiscard]] hipError_t prepareROCmGroupedVerifierQSAPre(
        const GroupedVerifierQSAPreInvocation &invocation,
        int device_ordinal,
        GroupedVerifierQSAPreAdmission &admission) noexcept;

    [[nodiscard]] hipError_t launchROCmGroupedVerifierQSAPre(
        const GroupedVerifierQSAPreAdmission &admission,
        hipStream_t stream) noexcept;

    [[nodiscard]] hipError_t prepareROCmGroupedVerifierQSAPost(
        const GroupedVerifierQSAPostInvocation &invocation,
        int device_ordinal,
        GroupedVerifierQSAPostAdmission &admission) noexcept;

    [[nodiscard]] hipError_t launchROCmGroupedVerifierQSAPost(
        const GroupedVerifierQSAPostAdmission &admission,
        hipStream_t stream) noexcept;

} // namespace llaminar2::rocm::grouped_verifier_qsa
