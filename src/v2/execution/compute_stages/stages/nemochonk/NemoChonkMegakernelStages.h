/**
 * @file NemoChonkMegakernelStages.h
 * @brief Backend-symmetric IComputeStage wrappers for NemoChonk persistent
 *        cooperative megakernels (GDP, MQA+DSA, FFN/MoE, Head/MTP).
 *
 * Each stage resolves prepared NativeQuantised/floating weight descriptors once
 * outside graph capture and dispatches cleanly to CUDA, ROCm, or CPU on an exact
 * non-null stream. Stages never allocate or upload device storage: every arena
 * buffer, FP32 control tensor, cooperative grid barrier and routed-expert
 * descriptor table is made device-resident by the graph builder's
 * NemoChonkStageResidency before the stage is constructed. A stage only reads
 * the resulting pointers and fails fatally if one is missing.
 */
#pragma once

#include "execution/compute_stages/IComputeStage.h"
#include "execution/moe/CpuRoutedExpertStoragePolicy.h"
#include "kernels/cpu/nemochonk/CPUNemoChonkMegakernels.h"
#include "kernels/nemochonk/NemoChonkMegakernelABI.h"
#include "loaders/PreparedWeightStore.h"
#include "models/nemochonk/NemoChonkBufferId.h"
#include "tensors/Tensors.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kernels/cpu/nemochonk/CPUNemoChonkMegakernels.h"

namespace llaminar2
{
    class CpuRoutedExpertStorageCache;
    class IKVCache;
    class PooledKVBlockForward;

    /** @brief Matrix operand reference resolved before capture (direct ITensorGemm, PreparedWeightStore, or TensorBase). */
    struct NemoChonkMatrixRef
    {
        ITensorGemm *direct_engine = nullptr; ///< Optional pre-resolved engine (e.g. ExpertGemmRegistry).
        TensorBase *tensor = nullptr;
        PreparedWeightRef prepared_ref{};
        int rows = 0; ///< Output rows N.
        int cols = 0; ///< Input cols K.
    };

    /**
     * @brief Resolve one matrix operand into the megakernel ABI descriptor (no allocation, no upload).
     * @param ref Prepared engine, PreparedWeightStore reference, or device-resident floating tensor.
     * @param store Prepared weight store owning NativeQuantised/floating GPU engines.
     * @param device Exact participant device.
     * @throws std::invalid_argument when a GPU fallback floating tensor is not already device-resident.
     */
    nemochonk::MatrixDesc resolveNemoChonkMatrixDesc(const NemoChonkMatrixRef &ref, PreparedWeightStore *store, DeviceId device);

    /** @return Whether @p ref resolves through a prepared engine (so its TensorBase never needs residency). */
    bool nemochonkMatrixUsesPreparedEngine(const NemoChonkMatrixRef &ref, PreparedWeightStore *store);

    /** @brief Previous-layer post-AllReduce epilogue parameters folded into a consumer stage. */
    struct NemoChonkPrevEpilogueParams
    {
        nemochonk::PrevEpilogueKind kind = nemochonk::PrevEpilogueKind::None;
        TensorBase *prev_ar_buf = nullptr;
        BufferId prev_ar_buf_id = BufferId::HIDDEN_STATE;
        TensorBase *hc_mix = nullptr;
        TensorBase *hc_write = nullptr;
        TensorBase *routed_norm_w = nullptr;
        NemoChonkMatrixRef latent_up{};
        float rms_eps = 1e-5f;
    };

    /** @brief Optional CPU exact-shortcut router parameters to launch SSD expert prefetch before mixer compute. */
    struct NemoChonkCPUShortcutPrefetchParams
    {
        std::shared_ptr<CpuRoutedExpertStorageCache> storage_cache;
        std::shared_ptr<cpu::nemochonk::CPUShortcutRouteHandoff> handoff;
        CpuRoutedExpertAccessPhase access_phase = CpuRoutedExpertAccessPhase::Decode;
        NemoChonkMatrixRef router_w{};
        TensorBase *router_bias = nullptr;
        int num_experts = 0;
        int top_k = 0;
        float expert_scale = 3.16f;
        bool expert_norm = true;
        bool router_bias_on_logits = false;
    };

    /** @brief Persistent cooperative GDP (P=3) megakernel stage. */
    class NemoChonkGDPMegakernelStage final : public IComputeStage
    {
    public:
        struct Params
        {
            int layer_idx = 0;
            int gdp_layer_ordinal = 0;
            DeviceId device;
            PreparedWeightStore *prepared_store = nullptr;
            NemoChonkPrevEpilogueParams prev_epilogue{};

            TensorBase *streams = nullptr;
            TensorBase *shortcut_out = nullptr;
            TensorBase *mixer_out = nullptr;
            TensorBase *scratch = nullptr;
            /// Zeroed 16-word cooperative grid barrier owned by this stage, bound by NemoChonkStageResidency (GPU only).
            std::shared_ptr<TensorBase> grid_barrier;

            TensorBase *hc_attn_read = nullptr;
            TensorBase *attn_norm_w = nullptr;
            TensorBase *hc_moe_read = nullptr;
            TensorBase *ffn_pre_exp_norm_w = nullptr;
            bool has_moe_shortcut = false;

            NemoChonkMatrixRef wq{};
            NemoChonkMatrixRef wk[3]{};
            NemoChonkMatrixRef wv[3]{};
            NemoChonkMatrixRef wg{};
            NemoChonkMatrixRef ssm_alpha{};
            NemoChonkMatrixRef ssm_beta[3]{};
            NemoChonkMatrixRef wo{};

            TensorBase *conv_q_w = nullptr;
            TensorBase *conv_k_w[3]{};
            TensorBase *conv_v_w[3]{};
            TensorBase *ssm_a = nullptr;
            TensorBase *ssm_dt_bias = nullptr;
            TensorBase *ssm_norm_w = nullptr;

            TensorBase *conv_state = nullptr;
            TensorBase *ssm_state = nullptr;
            TensorBase *conv_snapshot = nullptr;
            TensorBase *ssm_snapshot = nullptr;
            bool save_mtp_snapshot = false;
            int snapshot_slots = 1;
            /** The requests of a CPU serving step with their own state; it then replaces conv_state and ssm_state. */
            std::vector<cpu::nemochonk::GDPRequest> requests;

            int d_model = 3072;
            int h_local = 0;
            int d_k = 128;
            int d_v = 64;
            int batch_size = 1;
            int max_rows = 1;
            const std::int32_t *device_live_rows = nullptr;
            float rms_eps = 1e-5f;
            float decay_min = -100.0f;
            bool verifier_serial_mode = false;
            NemoChonkCPUShortcutPrefetchParams cpu_shortcut_prefetch{};
        };

        explicit NemoChonkGDPMegakernelStage(Params params);

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        bool execute(IDeviceContext *ctx) override;
        StageBufferContract bufferContract() const override;
        ComputeStageType type() const override { return ComputeStageType::MODEL_MEGAKERNEL; }
        const char *stageTypeName() const override { return "NEMOCHONK_GDP_MEGAKERNEL"; }
        std::string name() const override { return "nemochonk_gdp_L" + std::to_string(params_.layer_idx); }
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override { return true; }
        std::uint64_t graphCaptureVariantSignature() const override;
        bool hasVerifierStateCapture() const override { return params_.save_mtp_snapshot; }
        bool requiresVerifierStateCaptureForPublication() const override { return params_.save_mtp_snapshot; }
        bool restoreVerifierStateCaptureRow(int row, void *stream = nullptr) override;
        bool restoreVerifierStateCaptureRows(const int *rows, int requests, void *stream = nullptr) override;
        /** @brief Plan the copies that give the live state back the saved state after its last accepted row. */
        bool planCPUVerifierStateRestoreRows(const int *rows, int requests,
                                             std::vector<CPUVerifierStateRestorePlan> &plans) override;
        bool restoreVerifierStateCaptureRowFromDeviceIndex(std::span<const int> device_row_index_view, void *stream) override;
        void clearVerifierStateCaptureBindingAfterPublication() override {}
        bool hasDynamicParams() const override { return !params_.device.is_gpu(); }
        void updateDynamicParams(int /*pos_offset*/, int seq_len) override
        {
            if (params_.device.is_gpu() || seq_len <= 0 || inv_.device_live_rows || has_prefill_replay_rows_)
                return;
            int total_rows = std::max(1, params_.batch_size) * seq_len;
            if (!params_.requests.empty())
            {
                int req_rows = 0;
                for (const auto &r : params_.requests)
                    req_rows += r.rows;
                total_rows = req_rows > 0 ? req_rows : (static_cast<int>(params_.requests.size()) * seq_len);
            }
            params_.max_rows = total_rows;
            inv_.max_rows = total_rows;
        }
        bool hasPrefillReplayParams() const override { return !params_.device.is_gpu(); }
        void updatePrefillReplayParams(const PrefillReplayParams &p) override
        {
            if (params_.device.is_gpu() || inv_.device_live_rows)
                return;
            if (p.real_seq_len > 0)
            {
                const int total_rows = std::max(1, params_.batch_size) * p.real_seq_len;
                params_.max_rows = total_rows;
                inv_.max_rows = total_rows;
                has_prefill_replay_rows_ = true;
            }
            else
            {
                has_prefill_replay_rows_ = false;
            }
        }

    protected:
        StageDumpInfo buildDumpInfoImpl() const override { return StageDumpInfo{}; }

    private:
        Params params_;
        nemochonk::GDPMegakernelInvocation inv_{};
        cpu::nemochonk::CPUShortcutPrefetchContext cpu_shortcut_ctx_{};
        bool bound_ = false;
        bool has_prefill_replay_rows_ = false;
        void bindInvocation();
    };

    /** @brief Persistent cooperative NoPE Sparse MQA + DSA Lightning Indexer megakernel stage. */
    class NemoChonkMQADSAMegakernelStage final : public IComputeStage
    {
    public:
        struct Params
        {
            /** The requests of a CPU serving step, one seat each with the same number of rows; their
             * pages then replace the cache banks. */
            std::vector<PooledKVBlockForward *> seats;
            int section = 0; ///< Page section with K and V of this layer; the indexer keys are in the next one.
            int layer_idx = 0;
            int mqa_layer_ordinal = 0;
            DeviceId device;
            PreparedWeightStore *prepared_store = nullptr;
            NemoChonkPrevEpilogueParams prev_epilogue{};

            TensorBase *streams = nullptr;
            BufferId streams_buffer_id = nemochonk::NEMOCHONK_STREAMS;
            TensorBase *shortcut_out = nullptr;
            TensorBase *mixer_out = nullptr;
            TensorBase *scratch = nullptr;
            /// Zeroed 16-word cooperative grid barrier owned by this stage, bound by NemoChonkStageResidency (GPU only).
            std::shared_ptr<TensorBase> grid_barrier;

            TensorBase *hc_attn_read = nullptr;
            TensorBase *attn_norm_w = nullptr;
            TensorBase *hc_moe_read = nullptr;
            TensorBase *ffn_pre_exp_norm_w = nullptr;
            bool has_moe_shortcut = false;
            bool is_mtp_plain_residual = false;
            bool kv_cache_only = false;

            NemoChonkMatrixRef wq{};
            NemoChonkMatrixRef wk{};
            NemoChonkMatrixRef wv{};
            NemoChonkMatrixRef wo{};

            TensorBase *idx_q_norm_w = nullptr;
            TensorBase *idx_q_norm_b = nullptr;
            TensorBase *idx_k_norm_w = nullptr;
            TensorBase *idx_k_norm_b = nullptr;
            NemoChonkMatrixRef idx_q_b{};
            NemoChonkMatrixRef idx_k{};
            NemoChonkMatrixRef idx_proj{};

            TensorBase *kv_k_cache = nullptr;
            TensorBase *kv_v_cache = nullptr;
            TensorBase *idx_k_cache = nullptr;

            int d_model = 3072;
            int local_q_heads = 0;
            int head_dim = 256;
            int idx_heads = 4;
            int idx_dim = 128;
            int idx_top_k = 2048;
            int max_seq_len = 8192;
            int batch_size = 1;
            int max_rows = 1;
            int past_len = 0;
            const std::int32_t *device_live_rows = nullptr;
            const std::int32_t *device_past_len = nullptr;
            int *device_cached_tokens_mut = nullptr;
            int *device_ring_head_mut = nullptr;
            IKVCache *cpu_kv_cache = nullptr;
            float rms_eps = 1e-5f;
            float ln_eps = 1e-6f;
            bool verifier_serial_mode = false;
            NemoChonkCPUShortcutPrefetchParams cpu_shortcut_prefetch{};
        };

        explicit NemoChonkMQADSAMegakernelStage(Params params);

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        bool execute(IDeviceContext *ctx) override;
        StageBufferContract bufferContract() const override;
        ComputeStageType type() const override { return ComputeStageType::MODEL_MEGAKERNEL; }
        const char *stageTypeName() const override { return "NEMOCHONK_MQA_DSA_MEGAKERNEL"; }
        std::string name() const override { return "nemochonk_mqa_dsa_L" + std::to_string(params_.layer_idx); }
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override { return true; }
        std::uint64_t graphCaptureVariantSignature() const override;
        bool hasDynamicParams() const override { return !params_.device.is_gpu(); }
        void updateDynamicParams(int pos_offset, int seq_len) override
        {
            if (params_.device.is_gpu())
                return;
            if (!inv_.device_past_len && pos_offset >= 0 && !has_prefill_replay_rows_)
            {
                params_.past_len = pos_offset;
                inv_.past_len = pos_offset;
            }
            if (seq_len > 0 && !inv_.device_live_rows && !has_prefill_replay_rows_)
            {
                const int total_rows = !params_.seats.empty()
                                           ? (static_cast<int>(params_.seats.size()) * seq_len)
                                           : (std::max(1, params_.batch_size) * seq_len);
                params_.max_rows = total_rows;
                inv_.max_rows = total_rows;
            }
        }
        void updateDynamicPositionIds(const int *position_ids, int seq_len) override
        {
            if (!params_.device.is_gpu() && !inv_.device_past_len && !has_prefill_replay_rows_ &&
                position_ids && seq_len > 0 && position_ids[0] >= 0)
            {
                params_.past_len = position_ids[0];
                inv_.past_len = position_ids[0];
            }
        }
        bool hasPrefillReplayParams() const override { return !params_.device.is_gpu(); }
        void updatePrefillReplayParams(const PrefillReplayParams &p) override
        {
            if (params_.device.is_gpu())
                return;
            if (!inv_.device_past_len && p.token_offset >= 0)
            {
                params_.past_len = p.token_offset;
                inv_.past_len = p.token_offset;
            }
            if (!inv_.device_live_rows)
            {
                if (p.real_seq_len > 0)
                {
                    const int total_rows = !params_.seats.empty()
                                               ? (static_cast<int>(params_.seats.size()) * p.real_seq_len)
                                               : (std::max(1, params_.batch_size) * p.real_seq_len);
                    params_.max_rows = total_rows;
                    inv_.max_rows = total_rows;
                    has_prefill_replay_rows_ = true;
                }
                else
                {
                    has_prefill_replay_rows_ = false;
                }
            }
        }

    protected:
        StageDumpInfo buildDumpInfoImpl() const override { return StageDumpInfo{}; }

    private:
        Params params_;
        nemochonk::MQADSAMegakernelInvocation inv_{};
        cpu::nemochonk::CPUShortcutPrefetchContext cpu_shortcut_ctx_{};
        bool bound_ = false;
        bool has_prefill_replay_rows_ = false;
        void bindInvocation();
    };

    /** @brief Persistent cooperative Dense FFN / Latent Shortcut MoE megakernel stage. */
    class NemoChonkFFNMoEMegakernelStage final : public IComputeStage
    {
    public:
        struct Params
        {
            int layer_idx = 0;
            DeviceId device;
            PreparedWeightStore *prepared_store = nullptr;

            TensorBase *streams = nullptr;
            BufferId streams_buffer_id = nemochonk::NEMOCHONK_STREAMS;
            TensorBase *attn_out = nullptr;
            TensorBase *shortcut_in = nullptr;
            TensorBase *output_buf = nullptr;
            BufferId output_buf_id = nemochonk::NEMOCHONK_MOE_FUSED_AR;
            TensorBase *scratch = nullptr;
            /// Zeroed 16-word cooperative grid barrier owned by this stage, bound by NemoChonkStageResidency (GPU only).
            std::shared_ptr<TensorBase> grid_barrier;

            TensorBase *hc_attn_mix = nullptr;
            TensorBase *hc_attn_write = nullptr;
            TensorBase *hc_ffn_read = nullptr;
            TensorBase *ffn_norm_w = nullptr;
            bool is_mtp_plain_residual = false;
            bool is_moe = false;

            // Dense FFN weights
            NemoChonkMatrixRef dense_up{};
            NemoChonkMatrixRef dense_down{};

            // MoE weights
            NemoChonkMatrixRef shared_up{};
            NemoChonkMatrixRef shared_down{};
            NemoChonkMatrixRef router_w{};
            TensorBase *router_bias = nullptr;
            NemoChonkMatrixRef latent_down{};
            std::vector<NemoChonkMatrixRef> routed_up_exps;
            std::vector<NemoChonkMatrixRef> routed_down_exps;
            /// Routed-expert MatrixDesc[num_experts] tables (device-resident on GPU, host on CPU) bound by NemoChonkStageResidency.
            std::shared_ptr<TensorBase> routed_up_table;
            std::shared_ptr<TensorBase> routed_down_table;
            bool routed_fast_q8_mxfp4 = false; ///< Every routed expert is Q8_0/MXFP4 fast-path eligible.
            bool routed_fast_cuda_hot = false; ///< Every routed expert is CUDA hot-path NativeQuantised.
            int resolved_expert_intermediate = 0; ///< Expert intermediate width observed from routed descriptors.

            /// Optional CPU SSD routed-expert cache (when managing layer_idx, static routed tables are omitted).
            std::shared_ptr<CpuRoutedExpertStorageCache> cpu_expert_storage_cache;
            std::shared_ptr<cpu::nemochonk::CPUShortcutRouteHandoff> cpu_shortcut_handoff;
            int next_moe_layer_idx = -1;
            CpuRoutedExpertAccessPhase cpu_access_phase = CpuRoutedExpertAccessPhase::Decode;

            int d_model = 3072;
            int d_latent = 768;
            int num_experts = 512;
            int top_k = 10;
            int expert_intermediate = 0;
            int batch_size = 1;
            int max_rows = 1;
            const std::int32_t *device_live_rows = nullptr;
            float rms_eps = 1e-5f;
            float relu_clamp = 16.0f;
            float expert_scale = 3.16f;
            bool expert_norm = true;
            bool router_bias_on_logits = false;
            bool verifier_serial_mode = false;
        };

        explicit NemoChonkFFNMoEMegakernelStage(Params params);

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        bool execute(IDeviceContext *ctx) override;
        StageBufferContract bufferContract() const override;
        ComputeStageType type() const override { return ComputeStageType::MODEL_MEGAKERNEL; }
        const char *stageTypeName() const override { return "NEMOCHONK_FFN_MOE_MEGAKERNEL"; }
        std::string name() const override { return "nemochonk_ffn_moe_L" + std::to_string(params_.layer_idx); }
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override { return true; }
        std::uint64_t graphCaptureVariantSignature() const override;
        bool hasDynamicParams() const override { return !params_.device.is_gpu(); }
        void updateDynamicParams(int /*pos_offset*/, int seq_len) override
        {
            if (params_.device.is_gpu() || seq_len <= 0 || inv_.device_live_rows || has_prefill_replay_rows_)
                return;
            const int total_rows = std::max(1, params_.batch_size) * seq_len;
            params_.max_rows = total_rows;
            inv_.max_rows = total_rows;
        }
        bool hasPrefillReplayParams() const override { return !params_.device.is_gpu(); }
        void updatePrefillReplayParams(const PrefillReplayParams &p) override
        {
            if (params_.device.is_gpu() || inv_.device_live_rows)
                return;
            if (p.real_seq_len > 0)
            {
                const int total_rows = std::max(1, params_.batch_size) * p.real_seq_len;
                params_.max_rows = total_rows;
                inv_.max_rows = total_rows;
                has_prefill_replay_rows_ = true;
            }
            else
            {
                has_prefill_replay_rows_ = false;
            }
        }

    protected:
        StageDumpInfo buildDumpInfoImpl() const override { return StageDumpInfo{}; }

    private:
        Params params_;
        nemochonk::FFNMoEMegakernelInvocation inv_{};
        cpu::nemochonk::CPUFFNMoEStorageContext cpu_storage_ctx_{};
        bool bound_ = false;
        bool has_prefill_replay_rows_ = false;
        void bindInvocation();
    };

    /** @brief Persistent cooperative TrunkFinalReadout / MTPInputMix / MTPFinalReadout stage. */
    class NemoChonkHeadMTPMegakernelStage final : public IComputeStage
    {
    public:
        struct Params
        {
            std::string stage_name = "nemochonk_head_mtp";
            DeviceId device;
            PreparedWeightStore *prepared_store = nullptr;
            nemochonk::HeadMTPMegakernelInvocation::Mode mode =
                nemochonk::HeadMTPMegakernelInvocation::Mode::TrunkFinalReadout;
            NemoChonkPrevEpilogueParams prev_epilogue{};

            TensorBase *streams = nullptr;
            BufferId streams_buffer_id = nemochonk::NEMOCHONK_STREAMS;
            TensorBase *embd_in = nullptr;
            BufferId embd_buffer_id = BufferId::MTP_EMBEDDING;
            TensorBase *hidden_in = nullptr;
            BufferId hidden_in_buffer_id = BufferId::HIDDEN_STATE;
            TensorBase *output = nullptr;
            BufferId output_buffer_id = BufferId::NORMALIZED;
            TensorBase *pre_norm_hidden_out = nullptr;
            BufferId pre_norm_hidden_buffer_id = BufferId::HIDDEN_STATE;
            TensorBase *scratch = nullptr;
            /// Zeroed 16-word cooperative grid barrier owned by this stage, bound by NemoChonkStageResidency (GPU only).
            std::shared_ptr<TensorBase> grid_barrier;

            TensorBase *hc_head_read = nullptr;
            TensorBase *norm_w = nullptr;
            TensorBase *hnorm_w = nullptr;
            NemoChonkMatrixRef eh_proj{};

            int d_model = 3072;
            int d_latent = 768;
            int batch_size = 1;
            int max_rows = 1;
            const std::int32_t *device_live_rows = nullptr;
            int *device_cached_tokens_mut = nullptr;
            int *device_ring_head_mut = nullptr;
            IKVCache *cpu_kv_cache = nullptr;
            int max_ctx = 0;
            float rms_eps = 1e-5f;
        };

        explicit NemoChonkHeadMTPMegakernelStage(Params params);

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        bool execute(IDeviceContext *ctx) override;
        StageBufferContract bufferContract() const override;
        ComputeStageType type() const override { return ComputeStageType::MODEL_MEGAKERNEL; }
        const char *stageTypeName() const override { return "NEMOCHONK_HEAD_MTP_MEGAKERNEL"; }
        std::string name() const override { return params_.stage_name; }
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override { return true; }
        std::uint64_t graphCaptureVariantSignature() const override;
        bool hasDynamicParams() const override { return !params_.device.is_gpu(); }
        void updateDynamicParams(int /*pos_offset*/, int seq_len) override
        {
            if (params_.device.is_gpu() || seq_len <= 0 || inv_.device_live_rows || has_prefill_replay_rows_)
                return;
            const int total_rows = std::max(1, params_.batch_size) * seq_len;
            params_.max_rows = total_rows;
            inv_.max_rows = total_rows;
        }
        bool hasPrefillReplayParams() const override { return !params_.device.is_gpu(); }
        void updatePrefillReplayParams(const PrefillReplayParams &p) override
        {
            if (params_.device.is_gpu() || inv_.device_live_rows)
                return;
            if (p.real_seq_len > 0)
            {
                const int total_rows = std::max(1, params_.batch_size) * p.real_seq_len;
                params_.max_rows = total_rows;
                inv_.max_rows = total_rows;
                has_prefill_replay_rows_ = true;
            }
            else
            {
                has_prefill_replay_rows_ = false;
            }
        }

    protected:
        StageDumpInfo buildDumpInfoImpl() const override { return StageDumpInfo{}; }

    private:
        Params params_;
        nemochonk::HeadMTPMegakernelInvocation inv_{};
        bool bound_ = false;
        bool has_prefill_replay_rows_ = false;
        void bindInvocation();
    };

} // namespace llaminar2
