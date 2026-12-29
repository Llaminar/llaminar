/**
 * @file RetainedCUDAPrefillQSAStage.cpp
 * @brief Persistent cooperative per-layer CUDA QSA Pre-Attention & Post-Attention Prefill stages.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAPrefillQSAStage.h"

#ifdef HAVE_CUDA
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/AttentionOutputGateStage.h"
#include "execution/compute_stages/stages/FusedQKVGEMMStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/compute_stages/stages/QGateSplitStage.h"
#include "execution/compute_stages/stages/QKNormStage.h"
#include "execution/compute_stages/stages/RoPEStage.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "execution/compute_stages/stages/qwen4exp/PrefillSPHCContract.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/compute_stages/stages/qwen4exp/QwenSparseAttentionStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/IKVCache.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillQSA.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace llaminar2
{
namespace
{
    namespace native = cuda::retained_prefill_qsa;
    constexpr const char *kPreScratchBank = "qfn_cuda_megakernel_scratch";
    constexpr const char *kPostScratchBank = "qfn_cuda_megakernel_scratch";
    constexpr int kHeadDim = 256;

    void require(bool condition, const char *message)
    {
        if (!condition)
            throw std::invalid_argument(message);
    }

    const std::int32_t *resolveLiveRowsDevicePtr(
        const std::optional<Qwen4ExpIntInput> &input,
        const std::int32_t *fallback_device_ptr,
        DeviceId device)
    {
        if (input.has_value())
        {
            if (const auto *native_in = std::get_if<Qwen4ExpNativeIntInput>(&input->value))
            {
                require(native_in->owner == device && native_in->data != nullptr && native_in->capacity >= 1,
                    "RetainedCUDAPrefillQSA live_rows native input owner mismatch");
                return native_in->data;
            }
            if (const auto *arena_in = std::get_if<Qwen4ExpIntBinding>(&input->value))
            {
                require(arena_in->tensor != nullptr, "RetainedCUDAPrefillQSA live_rows arena tensor missing");
                const auto *base = static_cast<const std::uint8_t *>(arena_in->tensor->gpu_data_ptr());
                require(base != nullptr, "RetainedCUDAPrefillQSA live_rows arena tensor not device-resident");
                return reinterpret_cast<const std::int32_t *>(base + arena_in->byteOffset);
            }
        }
        return fallback_device_ptr;
    }

    bool isSupportedCodebook(int cb) noexcept
    {
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 24 || cb == 25 || cb == 26;
    }

    bool exportOperand(
        ITensorGemm *engine,
        int n,
        int k,
        bool allow_floating,
        native::PrefillMatrixOperand &out)
    {
        if (!engine) return false;
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (engine->exportNativeQuantisedMatrixDesc(qdesc) &&
            qdesc.valid() && qdesc.n == n && qdesc.k == k &&
            isSupportedCodebook(qdesc.codebook_id))
        {
            out.encoding = native::WeightEncoding::NativeQuantised;
            out.quantised = qdesc;
            out.floating_weights = nullptr;
            out.n = n;
            out.k = k;
            return true;
        }
        if (allow_floating)
        {
            ContiguousFloatingPointWeightDescriptor fdesc{};
            if (engine->exportContiguousFloatingPointWeights(fdesc) &&
                fdesc.valid() && fdesc.n == n && fdesc.k == k)
            {
                if (fdesc.type == TensorType::FP16) out.encoding = native::WeightEncoding::FP16;
                else if (fdesc.type == TensorType::BF16) out.encoding = native::WeightEncoding::BF16;
                else if (fdesc.type == TensorType::FP32) out.encoding = native::WeightEncoding::FP32;
                else return false;
                out.quantised = {};
                out.floating_weights = fdesc.data;
                out.n = n;
                out.k = k;
                return true;
            }
        }
        return false;
    }

    bool isEngineSupported(
        PreparedWeightStore *store,
        const std::optional<PreparedWeightRef> &ref,
        const std::optional<OriginalOutputSlice> &slice,
        const ITensor *weight,
        DeviceId device,
        int n,
        int k,
        bool allow_floating)
    {
        ITensorGemm *eng = nullptr;
        if (slice)
            eng = slice->retainedEngine();
        else
        {
            if (!store || !ref || ref->device != device) return false;
            eng = store->gemmKernel(*ref);
        }
        if (!eng) return false;
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (eng->inspectPreparedNativeQuantisedMatrixDesc(qdesc) &&
            qdesc.n == n && qdesc.k == k && isSupportedCodebook(qdesc.codebook_id))
            return true;
        if (allow_floating)
        {
            if (weight)
            {
                const auto wt = weight->native_type();
                if (wt == TensorType::FP16 || wt == TensorType::BF16 || wt == TensorType::FP32)
                    return true;
            }
            ContiguousFloatingPointWeightDescriptor fdesc{};
            if (eng->exportContiguousFloatingPointWeights(fdesc) && fdesc.valid() &&
                fdesc.n == n && fdesc.k == k &&
                (fdesc.type == TensorType::FP16 || fdesc.type == TensorType::BF16 || fdesc.type == TensorType::FP32))
                return true;
        }
        return false;
    }

    struct BufferLeaseSlot
    {
        TensorBase *tensor = nullptr;
        BufferId id = BufferId::HIDDEN_STATE;
        std::size_t offset = 0;
        std::size_t bytes = 0;
        std::shared_ptr<const CapturedDeviceStorageLease> lease;
    };

    struct PrefillQSAPreDecl
    {
        DeviceId device;
        std::string terminal_name;
        int row_capacity = 0;
        int hidden = 0;
        int low_rank = 0;
        float hc_eps = 1e-6f;
        decltype(Qwen4ExpPrimitiveStage::Params::rows) hc_rows;

        std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> prev_write;
        Qwen4ExpPrimitiveStage::BranchRMSNorm branch_norm;
        std::optional<GEMMStage::Params> injection;
        GEMMStage::Params hc_down;
        std::optional<Qwen4ExpPrimitiveStage::ResidualDown> hc_activation;
        GEMMStage::Params hc_up;
        Qwen4ExpPrimitiveStage::ResidualRead read;

        FusedQKVGEMMStage::Params qkv;
        std::optional<QGateSplitStage::Params> split;
        std::optional<QKNormStage::Params> q_norm;
        std::optional<QKNormStage::Params> k_norm;
        RoPEStage::Params rope;
        std::optional<QwenSparseAttentionStage::Params> replay_stage;
        std::optional<KVCacheAppendStage::Params> kv_append;
        GEMMStage::Params key_proj;
        std::optional<GEMMStage::Params> query_proj;
        bool terminal_row_only = false;
        int local_q_heads = 0;
        int local_kv_heads = 0;
        TensorBase *q_out = nullptr;
        BufferId q_out_id = BufferId::Q_PROJ;
        TensorBase *gate_out = nullptr;
        BufferId gate_out_id = BufferId::FA_GATE;
        const ITensor *q_norm_gamma = nullptr;
        const ITensor *k_norm_gamma = nullptr;
        float qk_norm_eps = 1e-6f;
    };

    class RetainedCUDAPrefillQSAPreStage final : public IComputeStage, public IWorkspaceConsumer, public IPrefillHCPrefixStage
    {
    public:
        explicit RetainedCUDAPrefillQSAPreStage(PrefillQSAPreDecl decl)
            : IComputeStage(decl.device), decl_(std::move(decl))
        {
            hc_prefix_desc_ = PrefillHCPrefixDescriptor{
                .site_kind = PrefillSPHCSiteKind::QSA,
                .device = decl_.device,
                .row_capacity = decl_.row_capacity,
                .hidden = decl_.hidden,
                .low_rank = decl_.low_rank,
                .hc_eps = decl_.hc_eps,
                .hc_rows = decl_.hc_rows,
                .prev_write = decl_.prev_write,
                .branch_norm = decl_.branch_norm,
                .injection = decl_.injection,
                .hc_down = decl_.hc_down,
                .hc_activation = decl_.hc_activation,
                .hc_up = decl_.hc_up,
                .read = decl_.read,
                .iq4nl_hc_fast = false,
            };
            rebuildPorts();
        }

        const PrefillHCPrefixDescriptor &hcPrefixDescriptor() const noexcept override { return *hc_prefix_desc_; }
        bool canSkipHCPrefix() const noexcept override { return !admission_.has_value() && !skip_hc_prefix_; }
        void enableSkipHCPrefix() override
        {
            require(!admission_.has_value() && !skip_hc_prefix_,
                "RetainedCUDAPrefillQSAPre skip_hc_prefix must be enabled cold once");
            skip_hc_prefix_ = true;
            rebuildPorts();
        }

        void rebuildPorts()
        {
            inputs_.clear();
            outputs_.clear();
            weights_.clear();
            const std::size_t uM = static_cast<std::size_t>(decl_.row_capacity);
            const std::size_t uH = static_cast<std::size_t>(decl_.hidden);
            const std::size_t uR = static_cast<std::size_t>(decl_.low_rank);
            const std::size_t q_elems = static_cast<std::size_t>(decl_.local_q_heads) * kHeadDim;
            const std::size_t kv_elems = static_cast<std::size_t>(decl_.local_kv_heads) * kHeadDim;

            auto addIn = [&](TensorBase *t, BufferId id, std::size_t off, std::size_t bytes) {
                require(t != nullptr, "RetainedCUDAPrefillQSAPre input tensor missing");
                inputs_.push_back({t, id, off, bytes, {}});
            };
            auto addOut = [&](TensorBase *t, BufferId id, std::size_t off, std::size_t bytes) {
                require(t != nullptr, "RetainedCUDAPrefillQSAPre output tensor missing");
                outputs_.push_back({t, id, off, bytes, {}});
            };

            if (skip_hc_prefix_)
            {
                addIn(decl_.read.output.tensor, decl_.read.output.buffer, 0, uM * uH * sizeof(float));
            }
            else if (decl_.prev_write)
            {
                addIn(decl_.prev_write->residual.tensor, decl_.prev_write->residual.buffer, 0, uM * 4u * uH * sizeof(float));
                addIn(decl_.prev_write->block.tensor, decl_.prev_write->block.buffer, 0, uM * uH * sizeof(float));
                addIn(decl_.prev_write->gateLogits.tensor, decl_.prev_write->gateLogits.buffer, 0, uM * 4u * sizeof(float));
                addOut(decl_.prev_write->output.tensor, decl_.prev_write->output.buffer, 0, uM * 4u * uH * sizeof(float));
            }
            else
            {
                addIn(decl_.branch_norm.input.tensor, decl_.branch_norm.input.buffer, 0, uM * 4u * uH * sizeof(float));
            }

            if (decl_.hc_rows.liveRows)
            {
                if (const auto *b = std::get_if<Qwen4ExpIntBinding>(&decl_.hc_rows.liveRows->value))
                    addIn(b->tensor, b->buffer, b->byteOffset, sizeof(std::int32_t));
            }
            if (decl_.replay_stage)
            {
                const auto &prep = std::get<QwenSparseAttentionStage::PrepareReplay>(decl_.replay_stage->operation);
                if (const auto *pos_in = std::get_if<Qwen4ExpIntInput>(&prep.positionIds))
                {
                    if (const auto *b = std::get_if<Qwen4ExpIntBinding>(&pos_in->value))
                        addIn(b->tensor, b->buffer, b->byteOffset, uM * sizeof(std::int32_t));
                }
            }

            if (!skip_hc_prefix_)
            {
                addOut(decl_.branch_norm.output.tensor, decl_.branch_norm.output.buffer, 0, uM * 4u * uH * sizeof(float));
                if (decl_.injection)
                    addOut(dynamic_cast<TensorBase *>(decl_.injection->C), *decl_.injection->c_buffer_id, 0, uM * 4u * sizeof(float));
                addOut(dynamic_cast<TensorBase *>(decl_.hc_down.C), *decl_.hc_down.c_buffer_id, 0, uM * uR * sizeof(float));
                if (decl_.hc_activation)
                    addOut(decl_.hc_activation->output.tensor, decl_.hc_activation->output.buffer, 0, uM * uR * sizeof(float));
                else if (decl_.hc_up.hc_residual_down)
                    addOut(decl_.hc_up.hc_residual_down->activated, decl_.hc_up.hc_residual_down->buffer, 0, uM * uR * sizeof(float));
                addOut(dynamic_cast<TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id, 0, uM * 4u * uH * sizeof(float));
                addOut(decl_.read.output.tensor, decl_.read.output.buffer, 0, uM * uH * sizeof(float));
            }

            idx_q_ = outputs_.size();
            addOut(decl_.q_out, decl_.q_out_id, 0, uM * q_elems * sizeof(float));
            idx_gate_ = outputs_.size();
            addOut(decl_.gate_out, decl_.gate_out_id, 0, uM * q_elems * sizeof(float));
            idx_k_ = outputs_.size();
            addOut(dynamic_cast<TensorBase *>(decl_.qkv.output_k), *decl_.qkv.output_k_buffer_id, 0, uM * kv_elems * sizeof(float));
            idx_v_ = outputs_.size();
            addOut(dynamic_cast<TensorBase *>(decl_.qkv.output_v), *decl_.qkv.output_v_buffer_id, 0, uM * kv_elems * sizeof(float));
            if (decl_.replay_stage)
            {
                const auto &prep = std::get<QwenSparseAttentionStage::PrepareReplay>(decl_.replay_stage->operation);
                idx_replay_ = outputs_.size();
                addOut(decl_.replay_stage->replay.tensor, decl_.replay_stage->replay.buffer,
                    decl_.replay_stage->replay.byteOffset, sizeof(llaminar2::qwen4exp::QwenSparseReplay));
                idx_row_params_ = outputs_.size();
                addOut(prep.rowParameters->tensor, prep.rowParameters->buffer,
                    prep.rowParameters->byteOffset, uM * sizeof(llaminar2::attention::AttentionDeviceParams));
            }
            idx_key_ = outputs_.size();
            addOut(dynamic_cast<TensorBase *>(decl_.key_proj.C), *decl_.key_proj.c_buffer_id, 0, uM * 128u * sizeof(float));
            if (decl_.query_proj)
            {
                idx_query_ = outputs_.size();
                addOut(dynamic_cast<TensorBase *>(decl_.query_proj->C), *decl_.query_proj->c_buffer_id, 0, uM * 512u * sizeof(float));
            }

            weights_.push_back(const_cast<TensorBase *>(decl_.branch_norm.gain.tensor));
            if (decl_.q_norm_gamma)
                weights_.push_back(const_cast<TensorBase *>(dynamic_cast<const TensorBase *>(decl_.q_norm_gamma)));
            if (decl_.k_norm_gamma)
                weights_.push_back(const_cast<TensorBase *>(dynamic_cast<const TensorBase *>(decl_.k_norm_gamma)));
        }

        ComputeStageType type() const override { return ComputeStageType::GEMM_FUSED_QKV; }
        std::string name() const override { return decl_.terminal_name; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }
        bool isGraphCapturable() const override { return admission_.has_value(); }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
        bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        {
            return GraphLaunchPreparationPolicy::CaptureOnly;
        }
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }

        void updateDynamicDevicePositionIds(const void *position_ids_device, int seq_len) override
        {
            if (seq_len != decl_.row_capacity)
                throw std::invalid_argument("RetainedCUDAPrefillQSAPre dynamic position_ids length mismatch");
            if (admission_ && admission_->invocation.position_ids_device != position_ids_device)
                throw std::logic_error("RetainedCUDAPrefillQSAPre position_ids pointer mutated after capture");
            decl_.rope.position_ids_device = position_ids_device;
        }

        StageBufferContract bufferContract() const override
        {
            StageBufferContract c;
            auto hasOut = [&](BufferId id) {
                return std::any_of(outputs_.begin(), outputs_.end(), [&](const auto &o) { return o.id == id; });
            };
            auto hasIn = [&](BufferId id) {
                return std::any_of(inputs_.begin(), inputs_.end(), [&](const auto &in) { return in.id == id; });
            };
            auto added = [](const auto &views, BufferId id) {
                return std::any_of(views.begin(), views.end(), [&](const auto &v) { return v.id == id; });
            };
            for (const auto &in : inputs_)
            {
                if (hasOut(in.id))
                {
                    if (!added(c.inouts, in.id)) c.addPreallocatedInOut(in.id);
                }
                else if (!added(c.inputs, in.id)) c.addInput(in.id);
            }
            for (const auto &out : outputs_)
            {
                if (!hasIn(out.id) && !added(c.outputs, out.id)) c.addOutput(out.id);
            }
            for (auto *w : weights_) if (w) c.addWeight(w);
            if (decl_.injection)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.injection->B), decl_.injection->prepared_store, *decl_.injection->prepared_ref);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.hc_down.B), decl_.hc_down.prepared_store, *decl_.hc_down.prepared_ref);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.hc_up.B), decl_.hc_up.prepared_store, *decl_.hc_up.prepared_ref);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.qkv.wq), decl_.qkv.prepared_store, *decl_.qkv.prepared_ref_q);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.qkv.wk), decl_.qkv.prepared_store, *decl_.qkv.prepared_ref_k);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.qkv.wv), decl_.qkv.prepared_store, *decl_.qkv.prepared_ref_v);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.key_proj.B), decl_.key_proj.prepared_store, *decl_.key_proj.prepared_ref);
            if (decl_.query_proj)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.query_proj->B), decl_.query_proj->prepared_store, *decl_.query_proj->prepared_ref);
            return c;
        }

        StageBufferRequirements getBufferRequirements() const override { return {}; }

        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override
        {
            WorkspaceRequirements req;
            const std::size_t bytes = native::retainedCUDAPrefillQSAPreScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank);
            req.buffers.emplace_back(kPreScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            if (admission_ && workspace_ != workspace)
                throw std::logic_error("RetainedCUDAPrefillQSAPre workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            if (admission_)
                throw std::logic_error("RetainedCUDAPrefillQSAPre must retire before workspace unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2 && !isGraphCaptureActive(),
                "RetainedCUDAPrefillQSAPre requires valid context, workspace, and cold stream");
            if (admission_)
            {
                validateStorage(stream);
                return true;
            }
            setGPUStream(stream);

            for (auto &in : inputs_)
                in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.offset + in.bytes);
            for (auto &out : outputs_)
                out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.offset + out.bytes);

            const std::size_t scratch_bytes = native::retainedCUDAPrefillQSAPreScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank);
            scratch_ = workspace_->retainBuffer(kPreScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedCUDAPrefillQSAPre failed to retain scratch bank");

            auto outPtr = [&](std::size_t idx) -> void * {
                return static_cast<std::uint8_t *>(outputs_[idx].tensor->gpu_data_ptr()) + outputs_[idx].offset;
            };
            auto weightPtr = [](const ITensor *t) -> const float * {
                const auto *tb = dynamic_cast<const TensorBase *>(t);
                return tb ? static_cast<const float *>(tb->gpu_data_ptr()) : nullptr;
            };

            void *kv_keys_data = nullptr;
            void *kv_values_data = nullptr;
            std::size_t kv_token_stride_bytes = 0;
            std::size_t kv_head_stride_bytes = 0;
            bool is_q8_1_kv = false;
            llaminar2::kv_hadamard::KVHadamardBasis kv_k_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::None;
            llaminar2::kv_hadamard::KVHadamardBasis kv_v_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::None;
            int *ring_head = nullptr;
            int *cached_tokens = nullptr;
            int kv_token_capacity = 0;
            const std::int32_t *kv_live_rows_fallback = nullptr;
            if (decl_.kv_append)
            {
                const auto &kva = *decl_.kv_append;
                kv_live_rows_fallback = kva.request_sequence_lengths_device;
                const auto *row_params_ptr = static_cast<const attention::AttentionDeviceParams *>(outPtr(idx_row_params_));
                const attention::AttentionKeyCachePolicy kv_key_policy{
                    .encoding = decl_.rope.skip_k
                                    ? attention::AttentionKeyCacheEncoding::PreRotaryDeviceTransform
                                    : attention::AttentionKeyCacheEncoding::PostRotary,
                    .rope_theta = decl_.rope.theta_base,
                    .partial_rotary_factor = decl_.rope.partial_rotary_factor,
                };
                if (kva.kv_cache->k_precision() == ActivationPrecision::Q8_1)
                    kva.kv_cache->configureQ81KeyCachePolicy(kv_key_policy);
                const auto kv_view = kva.kv_cache->acquireSparseAttentionNativeView(
                    kva.layer_idx, kva.seq_idx, row_params_ptr, kv_key_policy, stream);
                is_q8_1_kv = (kv_view.keys.codec == TensorType::Q8_1 && kv_view.values.codec == TensorType::Q8_1);
                require(((kv_view.keys.codec == TensorType::FP16 && kv_view.values.codec == TensorType::FP16) ||
                         is_q8_1_kv) &&
                        kv_view.keys.data && kv_view.values.data &&
                        kv_view.keys.token_stride_bytes == kv_view.values.token_stride_bytes &&
                        kv_view.keys.head_stride_bytes == kv_view.values.head_stride_bytes,
                    "RetainedCUDAPrefillQSAPre requires native FP16 or Q8_1 ring KV banks");
                kv_keys_data = const_cast<void *>(kv_view.keys.data);
                kv_values_data = const_cast<void *>(kv_view.values.data);
                kv_token_stride_bytes = kv_view.keys.token_stride_bytes;
                kv_head_stride_bytes = kv_view.keys.head_stride_bytes;
                if (is_q8_1_kv)
                {
                    kv_k_hadamard_basis = kv_view.keys.q81_hadamard_basis;
                    kv_v_hadamard_basis = kv_view.values.q81_hadamard_basis;
                }
                ring_head = kva.kv_cache->mutableDeviceRingHeadPtr(kva.layer_idx, kva.seq_idx);
                cached_tokens = kva.kv_cache->mutableDeviceCachedTokenCountPtr(kva.layer_idx, kva.seq_idx);
                require(ring_head && cached_tokens, "RetainedCUDAPrefillQSAPre missing canonical KV ring cursors");
                kv_token_capacity = kva.kv_cache->max_seq_len();
            }

            const int H = decl_.hidden;
            const int R = decl_.low_rank;
            native::PrefillQSAPreInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = resolveLiveRowsDevicePtr(decl_.hc_rows.liveRows, kv_live_rows_fallback, device());
            inv.hidden = H;
            inv.low_rank = R;
            inv.hc_eps = decl_.hc_eps;
            inv.skip_hc_prefix = skip_hc_prefix_;

            inv.has_previous_write = decl_.prev_write.has_value();
            if (decl_.prev_write)
            {
                inv.prev_write_residual = static_cast<const float *>(decl_.prev_write->residual.tensor->gpu_data_ptr());
                inv.prev_write_block = static_cast<const float *>(decl_.prev_write->block.tensor->gpu_data_ptr());
                inv.prev_write_gates = static_cast<const float *>(decl_.prev_write->gateLogits.tensor->gpu_data_ptr());
                inv.trunk_out = static_cast<float *>(decl_.prev_write->output.tensor->gpu_data_ptr());
            }
            else
            {
                inv.trunk_out = static_cast<float *>(decl_.branch_norm.input.tensor->gpu_data_ptr());
            }
            inv.norm_gain = static_cast<const float *>(decl_.branch_norm.gain.tensor->gpu_data_ptr());

            if (decl_.injection)
            {
                auto *eng = decl_.injection->prepared_store->gemmKernel(*decl_.injection->prepared_ref);
                require(exportOperand(eng, 4, 4 * H, true, inv.injection),
                    "RetainedCUDAPrefillQSAPre failed to export injection operand");
                inv.injection_out = static_cast<float *>(decl_.injection->C->gpu_data_ptr());
            }
            inv.normalized_out = static_cast<float *>(decl_.branch_norm.output.tensor->gpu_data_ptr());

            require(exportOperand(decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref), R, 4 * H, true, inv.hc_down),
                "RetainedCUDAPrefillQSAPre failed to export hc_down operand");
            inv.raw_down_out = static_cast<float *>(decl_.hc_down.C->gpu_data_ptr());
            inv.activated_down_out = static_cast<float *>(
                decl_.hc_activation
                    ? decl_.hc_activation->output.tensor->gpu_data_ptr()
                    : (decl_.hc_up.hc_residual_down ? decl_.hc_up.hc_residual_down->activated->gpu_data_ptr() : decl_.hc_down.C->gpu_data_ptr()));
            require(exportOperand(decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref), 4 * H, R, true, inv.hc_up),
                "RetainedCUDAPrefillQSAPre failed to export hc_up operand");
            inv.read_logits_out = static_cast<float *>(decl_.hc_up.C->gpu_data_ptr());
            inv.mixed_out = static_cast<float *>(decl_.read.output.tensor->gpu_data_ptr());

            auto resolveQKVEng = [&](const std::optional<PreparedWeightRef> &ref,
                                     const std::optional<OriginalOutputSlice> &slice) -> ITensorGemm * {
                return slice ? slice->retainedEngine() : decl_.qkv.prepared_store->gemmKernel(*ref);
            };
            require(exportOperand(resolveQKVEng(decl_.qkv.prepared_ref_q, decl_.qkv.original_output_slice_q), decl_.qkv.n_q, H, true, inv.wq) &&
                    exportOperand(resolveQKVEng(decl_.qkv.prepared_ref_k, decl_.qkv.original_output_slice_k), decl_.qkv.n_k, H, true, inv.wk) &&
                    exportOperand(resolveQKVEng(decl_.qkv.prepared_ref_v, decl_.qkv.original_output_slice_v), decl_.qkv.n_v, H, true, inv.wv),
                "RetainedCUDAPrefillQSAPre failed to export QKV operands");

            require(exportOperand(decl_.key_proj.prepared_store->gemmKernel(*decl_.key_proj.prepared_ref), 128, H, true, inv.qsa_key),
                "RetainedCUDAPrefillQSAPre failed to export qsa_key operand");
            if (decl_.query_proj)
            {
                require(exportOperand(decl_.query_proj->prepared_store->gemmKernel(*decl_.query_proj->prepared_ref), 512, H, true, inv.qsa_query),
                    "RetainedCUDAPrefillQSAPre failed to export qsa_query operand");
                inv.qsa_query_ranking_only = decl_.query_proj->projection_row_work.has_value();
                inv.qsa_query_out = static_cast<float *>(outPtr(idx_query_));
            }

            inv.Q = static_cast<float *>(outPtr(idx_q_));
            inv.fa_gate = static_cast<float *>(outPtr(idx_gate_));
            inv.K = static_cast<float *>(outPtr(idx_k_));
            inv.V = static_cast<float *>(outPtr(idx_v_));
            inv.qsa_key_out = static_cast<float *>(outPtr(idx_key_));
            inv.q_norm_gamma = decl_.q_norm_gamma ? weightPtr(decl_.q_norm_gamma) : nullptr;
            inv.k_norm_gamma = decl_.k_norm_gamma ? weightPtr(decl_.k_norm_gamma) : nullptr;
            inv.qk_norm_eps = decl_.qk_norm_eps;
            inv.local_q_heads = decl_.local_q_heads;
            inv.local_kv_heads = decl_.local_kv_heads;
            inv.rotary_dim = std::max(8, static_cast<int>(std::lround(
                static_cast<double>(kHeadDim) * static_cast<double>(decl_.rope.partial_rotary_factor))));
            inv.rope_neg_log_theta = -std::log(decl_.rope.theta_base);
            inv.skip_k_rope = decl_.rope.skip_k;

            if (decl_.rope.position_ids_device)
                inv.position_ids_device = static_cast<const std::int32_t *>(decl_.rope.position_ids_device);
            else if (decl_.replay_stage)
            {
                const auto &prep = std::get<QwenSparseAttentionStage::PrepareReplay>(decl_.replay_stage->operation);
                if (const auto *pos_in = std::get_if<Qwen4ExpIntInput>(&prep.positionIds))
                    inv.position_ids_device = resolveLiveRowsDevicePtr(*pos_in, nullptr, device());
                else if (const auto *contig = std::get_if<QwenSparseAttentionStage::PrepareReplay::ContiguousPositions>(&prep.positionIds))
                    inv.first_position = contig->first;
                else
                    inv.first_position = decl_.rope.pos_offset;
            }
            else
                inv.first_position = decl_.rope.pos_offset;

            inv.d_ring_head = ring_head;
            inv.d_cached_tokens = cached_tokens;
            inv.kv_token_capacity = kv_token_capacity;
            inv.kv_keys_data = kv_keys_data;
            inv.kv_values_data = kv_values_data;
            inv.kv_token_stride_bytes = kv_token_stride_bytes;
            inv.kv_head_stride_bytes = kv_head_stride_bytes;
            inv.kv_is_q8_1 = is_q8_1_kv;
            inv.kv_k_hadamard_basis = kv_k_hadamard_basis;
            inv.kv_v_hadamard_basis = kv_v_hadamard_basis;
            if (decl_.replay_stage)
            {
                inv.replay_out = static_cast<llaminar2::qwen4exp::QwenSparseReplay *>(outPtr(idx_replay_));
                inv.row_params_out = static_cast<llaminar2::attention::AttentionDeviceParams *>(outPtr(idx_row_params_));
            }
            inv.terminal_row_only = decl_.terminal_row_only;
            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            workspace_id_ = workspace_->id();
            admission_ = native::prepareCUDARetainedPrefillQSAPre(device(), inv, workspace_id_);
            prepared_stream_ = stream;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedCUDAPrefillQSAPre participant changed");
            const auto execution = gpuExecution();
            validateStorage(execution.nativeStream());
            for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
            for (auto *w : weights_) if (w) execution.requirePreparedInput(w);
            for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
            native::launchCUDARetainedPrefillQSAPre(*admission_, execution.nativeStream(), workspace_id_);
            for (const auto &out : outputs_) execution.publish(out.tensor);
            PerfStatsCollector::addCounter("qfn_cuda_megakernel",
                "cuda_retained_prefill_qsa_pre_launched", 1.0,
                "graph_capture", device().toString(),
                {{"compat", native::isPrefillQSAPreCompatCodebookMode(admission_->mode) ? "1" : "0"},
                 {"grid", std::to_string(admission_->grid)}});
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t h = 0xcbf29ce484222325ull ^ 0x5153415052454355ull;
            auto mix = [&](std::uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
            mix(static_cast<std::uint64_t>(decl_.row_capacity));
            mix(static_cast<std::uint64_t>(decl_.hidden));
            mix(static_cast<std::uint64_t>(decl_.low_rank));
            mix(static_cast<std::uint64_t>(decl_.prev_write.has_value()));
            mix(static_cast<std::uint64_t>(decl_.query_proj.has_value()));
            mix(static_cast<std::uint64_t>(decl_.terminal_row_only));
            mix(static_cast<std::uint64_t>(skip_hc_prefix_));
            mix(reinterpret_cast<std::uintptr_t>(decl_.rope.position_ids_device));
            if (admission_)
            {
                mix(static_cast<std::uint64_t>(admission_->mode));
                mix(admission_->grid);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.kv_keys_data));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.kv_values_data));
                mix(static_cast<std::uint64_t>(admission_->invocation.kv_is_q8_1));
                mix(static_cast<std::uint64_t>(admission_->invocation.kv_k_hadamard_basis));
                mix(static_cast<std::uint64_t>(admission_->invocation.kv_v_hadamard_basis));
                mix(static_cast<std::uint64_t>(admission_->invocation.hc_down.encoding));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.hc_down.floating_weights));
                mix(static_cast<std::uint64_t>(admission_->invocation.hc_up.encoding));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.hc_up.floating_weights));
                mix(static_cast<std::uint64_t>(admission_->invocation.wq.encoding));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.wq.floating_weights));
                mix(workspace_id_);
            }
            return h ? h : 1u;
        }

        void invalidateKernelDynamicState() override
        {
            admission_.reset();
            scratch_.reset();
            for (auto &in : inputs_) in.lease.reset();
            for (auto &out : outputs_) out.lease.reset();
            prepared_stream_ = nullptr;
            workspace_id_ = 0;
        }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addScalarInt("cuda_retained_prefill_qsa_pre", 1);
            return info;
        }

    private:
        void validateStorage(void *stream) const
        {
            if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
                prepared_stream_ != stream || !scratch_ ||
                scratch_->data() != admission_->invocation.scratch)
                throw std::logic_error("RetainedCUDAPrefillQSAPre workspace/stream identity changed");
            for (const auto &in : inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.offset + in.bytes);
            for (const auto &out : outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.offset + out.bytes);
        }

        PrefillQSAPreDecl decl_;
        std::optional<PrefillHCPrefixDescriptor> hc_prefix_desc_;
        bool skip_hc_prefix_ = false;
        std::vector<BufferLeaseSlot> inputs_;
        std::vector<BufferLeaseSlot> outputs_;
        std::vector<TensorBase *> weights_;
        std::size_t idx_q_ = 0, idx_gate_ = 0, idx_k_ = 0, idx_v_ = 0;
        std::size_t idx_replay_ = 0, idx_row_params_ = 0, idx_key_ = 0, idx_query_ = 0;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> scratch_;
        void *prepared_stream_ = nullptr;
        std::uint64_t workspace_id_ = 0;
        std::optional<native::PrefillQSAPreAdmission> admission_;
    };

    struct PrefillQSAPostDecl
    {
        DeviceId device;
        std::string terminal_name;
        int row_capacity = 0;
        int hidden = 0;
        int feature_dim = 0;
        std::optional<Qwen4ExpIntInput> live_rows_input;
        const std::int32_t *live_rows_fallback = nullptr;
        AttentionOutputGateStage::Params gate;
        GEMMStage::Params wo;
        bool terminal_row_only = false;
    };

    class RetainedCUDAPrefillQSAPostStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        explicit RetainedCUDAPrefillQSAPostStage(PrefillQSAPostDecl decl)
            : IComputeStage(decl.device), decl_(std::move(decl))
        {
            const std::size_t uM = static_cast<std::size_t>(decl_.row_capacity);
            const std::size_t uH = static_cast<std::size_t>(decl_.hidden);
            const std::size_t uF = static_cast<std::size_t>(decl_.feature_dim);
            inputs_.push_back({dynamic_cast<TensorBase *>(decl_.gate.input), *decl_.gate.input_buffer_id, 0, uM * uF * sizeof(float), {}});
            inputs_.push_back({dynamic_cast<TensorBase *>(decl_.gate.gate), *decl_.gate.gate_buffer_id, 0, uM * uF * sizeof(float), {}});
            if (decl_.live_rows_input)
            {
                if (const auto *b = std::get_if<Qwen4ExpIntBinding>(&decl_.live_rows_input->value))
                    inputs_.push_back({b->tensor, b->buffer, b->byteOffset, sizeof(std::int32_t), {}});
            }
            outputs_.push_back({dynamic_cast<TensorBase *>(decl_.gate.output), *decl_.gate.output_buffer_id, 0, uM * uF * sizeof(float), {}});
            outputs_.push_back({dynamic_cast<TensorBase *>(decl_.wo.C), *decl_.wo.c_buffer_id, 0, uM * uH * sizeof(float), {}});
        }

        ComputeStageType type() const override { return ComputeStageType::GEMM; }
        std::string name() const override { return decl_.terminal_name; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }
        bool isGraphCapturable() const override { return admission_.has_value(); }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
        bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        {
            return GraphLaunchPreparationPolicy::CaptureOnly;
        }
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }

        StageBufferContract bufferContract() const override
        {
            StageBufferContract c;
            c.addPreallocatedInOut(*decl_.gate.input_buffer_id);
            c.addInput(*decl_.gate.gate_buffer_id);
            if (decl_.live_rows_input)
            {
                if (const auto *b = std::get_if<Qwen4ExpIntBinding>(&decl_.live_rows_input->value))
                    c.addInput(b->buffer);
            }
            c.addOutput(*decl_.wo.c_buffer_id);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.wo.B), decl_.wo.prepared_store, *decl_.wo.prepared_ref);
            return c;
        }

        StageBufferRequirements getBufferRequirements() const override { return {}; }

        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override
        {
            WorkspaceRequirements req;
            const std::size_t bytes = native::retainedCUDAPrefillQSAPostScratchBytes(
                decl_.row_capacity, decl_.feature_dim, decl_.hidden);
            req.buffers.emplace_back(kPostScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            if (admission_ && workspace_ != workspace)
                throw std::logic_error("RetainedCUDAPrefillQSAPost workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            if (admission_)
                throw std::logic_error("RetainedCUDAPrefillQSAPost must retire before workspace unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2 && !isGraphCaptureActive(),
                "RetainedCUDAPrefillQSAPost requires valid context, workspace, and cold stream");
            if (admission_)
            {
                validateStorage(stream);
                return true;
            }
            setGPUStream(stream);
            for (auto &in : inputs_)
                in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.offset + in.bytes);
            for (auto &out : outputs_)
                out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.offset + out.bytes);

            const std::size_t scratch_bytes = native::retainedCUDAPrefillQSAPostScratchBytes(
                decl_.row_capacity, decl_.feature_dim, decl_.hidden);
            scratch_ = workspace_->retainBuffer(kPostScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedCUDAPrefillQSAPost failed to retain scratch bank");

            native::PrefillQSAPostInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = resolveLiveRowsDevicePtr(decl_.live_rows_input, decl_.live_rows_fallback, device());
            inv.hidden = decl_.hidden;
            inv.feature_dim = decl_.feature_dim;
            inv.attn_in_out = static_cast<float *>(outputs_[0].tensor->gpu_data_ptr());
            inv.fa_gate = static_cast<const float *>(inputs_[1].tensor->gpu_data_ptr());
            require(exportOperand(decl_.wo.prepared_store->gemmKernel(*decl_.wo.prepared_ref),
                                  decl_.hidden, decl_.feature_dim, true, inv.wo),
                "RetainedCUDAPrefillQSAPost failed to export Wo operand");
            inv.wo_out = static_cast<float *>(outputs_[1].tensor->gpu_data_ptr());
            inv.terminal_row_only = decl_.terminal_row_only;
            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            workspace_id_ = workspace_->id();
            admission_ = native::prepareCUDARetainedPrefillQSAPost(device(), inv, workspace_id_);
            prepared_stream_ = stream;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedCUDAPrefillQSAPost participant changed");
            const auto execution = gpuExecution();
            validateStorage(execution.nativeStream());
            for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
            for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
            native::launchCUDARetainedPrefillQSAPost(*admission_, execution.nativeStream(), workspace_id_);
            for (const auto &out : outputs_) execution.publish(out.tensor);
            PerfStatsCollector::addCounter("qfn_cuda_megakernel",
                "cuda_retained_prefill_qsa_post_launched", 1.0,
                "graph_capture", device().toString(),
                {{"compat", native::isPrefillQSAPostCompatCodebookMode(admission_->mode) ? "1" : "0"},
                 {"grid", std::to_string(admission_->grid)}});
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t h = 0xcbf29ce484222325ull ^ 0x515341504f535443ull;
            auto mix = [&](std::uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
            mix(static_cast<std::uint64_t>(decl_.row_capacity));
            mix(static_cast<std::uint64_t>(decl_.hidden));
            mix(static_cast<std::uint64_t>(decl_.feature_dim));
            mix(static_cast<std::uint64_t>(decl_.terminal_row_only));
            if (admission_)
            {
                mix(static_cast<std::uint64_t>(admission_->mode));
                mix(admission_->grid);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
                mix(static_cast<std::uint64_t>(admission_->invocation.wo.encoding));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.wo.quantised.payload));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.wo.floating_weights));
                mix(workspace_id_);
            }
            return h ? h : 1u;
        }

        void invalidateKernelDynamicState() override
        {
            admission_.reset();
            scratch_.reset();
            for (auto &in : inputs_) in.lease.reset();
            for (auto &out : outputs_) out.lease.reset();
            prepared_stream_ = nullptr;
            workspace_id_ = 0;
        }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addScalarInt("cuda_retained_prefill_qsa_post", 1);
            return info;
        }

    private:
        void validateStorage(void *stream) const
        {
            if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
                prepared_stream_ != stream || !scratch_ ||
                scratch_->data() != admission_->invocation.scratch)
                throw std::logic_error("RetainedCUDAPrefillQSAPost workspace/stream identity changed");
            for (const auto &in : inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.offset + in.bytes);
            for (const auto &out : outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.offset + out.bytes);
        }

        PrefillQSAPostDecl decl_;
        std::vector<BufferLeaseSlot> inputs_;
        std::vector<BufferLeaseSlot> outputs_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> scratch_;
        void *prepared_stream_ = nullptr;
        std::uint64_t workspace_id_ = 0;
        std::optional<native::PrefillQSAPostAdmission> admission_;
    };
} // namespace

bool lowerRetainedCUDAPrefillQSA(
    ComputeGraph &graph,
    const std::string &layerPrefix,
    const std::string &previousInputBoundary,
    bool terminalRowOnly,
    bool *terminalRowOnlyApplied)
{
    if (terminalRowOnlyApplied) *terminalRowOnlyApplied = false;
    using Primitive = Qwen4ExpPrimitiveStage;
    const std::string qkv_name = layerPrefix + "qkv_proj";
    const std::string split_name = layerPrefix + "q_gate_split";
    const std::string q_norm_name = layerPrefix + "q_norm";
    const std::string k_norm_name = layerPrefix + "k_norm";
    const std::string rope_name = layerPrefix + "rope";
    const std::string replay_name = layerPrefix + "qsa_prepare_replay";
    const std::string kv_append_name = layerPrefix + "kv_append";
    const std::string key_proj_name = layerPrefix + "qsa_key_proj";
    const std::string query_proj_name = layerPrefix + "qsa_query_proj";
    const std::string gate_name = layerPrefix + "attn_output_gate";
    const std::string wo_name = layerPrefix + "wo_proj";

    const auto *qkv_node = graph.getNode(qkv_name);
    const auto *split_node = graph.getNode(split_name);
    const auto *rope_node = graph.getNode(rope_name);
    const auto *replay_node = graph.getNode(replay_name);
    const auto *kva_node = graph.getNode(kv_append_name);
    const auto *key_node = graph.getNode(key_proj_name);
    const auto *query_node = graph.getNode(query_proj_name);
    const auto *q_norm_node = graph.getNode(q_norm_name);
    const auto *k_norm_node = graph.getNode(k_norm_name);

    const auto *qkv_stage = qkv_node ? dynamic_cast<const FusedQKVGEMMStage *>(qkv_node->stage.get()) : nullptr;
    const auto *split_stage = split_node ? dynamic_cast<const QGateSplitStage *>(split_node->stage.get()) : nullptr;
    const auto *rope_stage = rope_node ? dynamic_cast<const RoPEStage *>(rope_node->stage.get()) : nullptr;
    const auto *replay_stage = replay_node ? dynamic_cast<const QwenSparseAttentionStage *>(replay_node->stage.get()) : nullptr;
    const auto *kva_stage = kva_node ? dynamic_cast<const KVCacheAppendStage *>(kva_node->stage.get()) : nullptr;
    const auto *key_stage = key_node ? dynamic_cast<const GEMMStage *>(key_node->stage.get()) : nullptr;
    const auto *query_stage = query_node ? dynamic_cast<const GEMMStage *>(query_node->stage.get()) : nullptr;
    const auto *q_norm_stage = q_norm_node ? dynamic_cast<const QKNormStage *>(q_norm_node->stage.get()) : nullptr;
    const auto *k_norm_stage = k_norm_node ? dynamic_cast<const QKNormStage *>(k_norm_node->stage.get()) : nullptr;

    if (!qkv_stage || !rope_stage || !key_stage)
        return false;

    const auto &qkv = qkv_stage->getParams();
    const auto &rp = rope_stage->getParams();
    const auto &kp = key_stage->getParams();
    const bool paged_serving = (!kva_stage && !split_stage && !replay_stage && rp.attention_input.has_value());
    if (!paged_serving && (!split_stage || !replay_stage || !kva_stage))
        return false;

    const int M = qkv.m;
    const int H = qkv.k;
    int local_q_heads = 0;
    int local_kv_heads = 0;
    TensorBase *q_out = nullptr;
    BufferId q_out_id = BufferId::Q_PROJ;
    TensorBase *gate_out = nullptr;
    BufferId gate_out_id = BufferId::FA_GATE;
    const ITensor *q_norm_gamma = nullptr;
    const ITensor *k_norm_gamma = nullptr;
    float qk_norm_eps = 1e-6f;
    if (paged_serving)
    {
        const auto &ai = *rp.attention_input;
        if (rp.seq_len != M || rp.head_dim != kHeadDim || rp.n_heads <= 0 || rp.n_kv_heads <= 0 ||
            !rp.Q || !rp.q_buffer_id || !ai.gate || !ai.gate_buffer_id || !rp.position_ids_device ||
            qkv.n_q != rp.n_heads * 2 * kHeadDim ||
            qkv.n_k != rp.n_kv_heads * kHeadDim ||
            qkv.n_v != rp.n_kv_heads * kHeadDim)
            return false;
        local_q_heads = rp.n_heads;
        local_kv_heads = rp.n_kv_heads;
        q_out = dynamic_cast<TensorBase *>(rp.Q);
        q_out_id = *rp.q_buffer_id;
        gate_out = dynamic_cast<TensorBase *>(ai.gate);
        gate_out_id = *ai.gate_buffer_id;
        q_norm_gamma = ai.q_gamma;
        k_norm_gamma = ai.k_gamma;
        qk_norm_eps = ai.eps;
    }
    else
    {
        const auto &sp = split_stage->getParams();
        const auto &rprep = replay_stage->getParams();
        const auto *prep = std::get_if<QwenSparseAttentionStage::PrepareReplay>(&rprep.operation);
        const auto &kva = kva_stage->getParams();
        if (sp.seq_len != M || sp.head_dim != kHeadDim || sp.n_heads <= 0 ||
            qkv.n_q != sp.n_heads * 2 * kHeadDim ||
            !sp.output_q || !sp.output_q_buffer_id || !sp.output_gate || !sp.output_gate_buffer_id ||
            !prep || !prep->rowParameters || rprep.rowCapacity != M ||
            !kva.kv_cache || !kva.kv_cache->isGraphCaptureReady() ||
            !((kva.kv_cache->k_precision() == ActivationPrecision::FP16 &&
               kva.kv_cache->v_precision() == ActivationPrecision::FP16) ||
              (kva.kv_cache->k_precision() == ActivationPrecision::Q8_1 &&
               kva.kv_cache->v_precision() == ActivationPrecision::Q8_1)) ||
            kva.num_tokens != M || kva.batch_size != 1 ||
            kva.append_semantics != KVCacheAppendSemantics::Standard ||
            qkv.n_k != kva.kv_cache->local_n_kv_heads() * kHeadDim ||
            qkv.n_v != kva.kv_cache->local_n_kv_heads() * kHeadDim ||
            !kva.kv_cache->mutableDeviceRingHeadPtr(kva.layer_idx, kva.seq_idx) ||
            !kva.kv_cache->mutableDeviceCachedTokenCountPtr(kva.layer_idx, kva.seq_idx))
            return false;
        local_q_heads = sp.n_heads;
        local_kv_heads = kva.kv_cache->local_n_kv_heads();
        q_out = dynamic_cast<TensorBase *>(sp.output_q);
        q_out_id = *sp.output_q_buffer_id;
        gate_out = dynamic_cast<TensorBase *>(sp.output_gate);
        gate_out_id = *sp.output_gate_buffer_id;
        q_norm_gamma = q_norm_stage ? q_norm_stage->getParams().gamma : nullptr;
        k_norm_gamma = k_norm_stage ? k_norm_stage->getParams().gamma : nullptr;
        qk_norm_eps = q_norm_stage ? q_norm_stage->getParams().eps
                                   : (k_norm_stage ? k_norm_stage->getParams().eps : 1e-6f);
    }
    if (!qkv.device_id.is_cuda() || M <= 1 || H <= 0 || (H % 64) != 0 ||
        qkv.projection_set != AttentionProjectionSet::QueryKeyValue ||
        qkv.bias_q || qkv.bias_k || qkv.bias_v ||
        !qkv.prepared_store || !qkv.prepared_ref_q || !qkv.prepared_ref_k || !qkv.prepared_ref_v ||
        !qkv.input || !qkv.input_buffer_id || !qkv.output_k || !qkv.output_k_buffer_id ||
        !qkv.output_v || !qkv.output_v_buffer_id ||
        !q_out || !gate_out ||
        rp.Q_out || rp.K_out || rp.operand_set != RoPEOperandSet::QueryAndOptionalKey ||
        kp.m != M || kp.n != 128 || kp.k != H || kp.bias || kp.bias_tensor ||
        !kp.prepared_store || !kp.prepared_ref || !kp.C || !kp.c_buffer_id || kp.A != qkv.input)
        return false;

    if (query_stage)
    {
        const auto &qp = query_stage->getParams();
        if (qp.m != M || qp.n != 512 || qp.k != H || qp.bias || qp.bias_tensor ||
            !qp.prepared_store || !qp.prepared_ref || !qp.C || !qp.c_buffer_id || qp.A != qkv.input)
            return false;
    }

    std::string read_name;
    for (const auto &dep : qkv_node->dependencies)
    {
        const auto *node = graph.getNode(dep);
        const auto *prim = node ? dynamic_cast<const Primitive *>(node->stage.get()) : nullptr;
        const auto *read = prim ? std::get_if<Primitive::ResidualRead>(&prim->getParams().operation) : nullptr;
        if (read && read->output.tensor == qkv.input && read->output.buffer == *qkv.input_buffer_id && read->output.byteOffset == 0)
        {
            if (!read_name.empty()) return false;
            read_name = dep;
        }
    }
    if (read_name.empty()) return false;

    Qwen4ExpFullNativeHCRegion region;
    try
    {
        region = Qwen4ExpHyperconnectionBuilder::describeFullNativeReadRegion(
            graph, previousInputBoundary, read_name, Qwen4ExpHCInjectionOwnership::DiscoverInRegion);
    }
    catch (...) { return false; }

    const auto *norm_node = graph.getNode(region.branch_norm);
    const auto *down_node = graph.getNode(region.down);
    const auto *up_node = graph.getNode(region.up);
    const auto *read_node = graph.getNode(region.read);
    if (!norm_node || !down_node || !up_node || !read_node) return false;

    const auto *norm_stage = dynamic_cast<const Primitive *>(norm_node->stage.get());
    const auto *down_stage = dynamic_cast<const GEMMStage *>(down_node->stage.get());
    const auto *up_stage = dynamic_cast<const GEMMStage *>(up_node->stage.get());
    const auto *read_stage = dynamic_cast<const Primitive *>(read_node->stage.get());
    if (!norm_stage || !down_stage || !up_stage || !read_stage) return false;

    const auto *norm_op = std::get_if<Primitive::BranchRMSNorm>(&norm_stage->getParams().operation);
    const auto *read_op = std::get_if<Primitive::ResidualRead>(&read_stage->getParams().operation);
    if (!norm_op || !read_op) return false;
    const auto &dp = down_stage->getParams();
    const auto &up = up_stage->getParams();

    const bool hc_up_two_term =
        (up.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8) &&
        up.hc_residual_down.has_value() && region.activation.empty();
    std::optional<Primitive::ResidualDown> hc_act_op;
    if (!hc_up_two_term)
    {
        if (region.activation.empty()) return false;
        const auto *act_node = graph.getNode(region.activation);
        const auto *act_stage = act_node ? dynamic_cast<const Primitive *>(act_node->stage.get()) : nullptr;
        const auto *act = act_stage ? std::get_if<Primitive::ResidualDown>(&act_stage->getParams().operation) : nullptr;
        if (!act || act_stage->getParams().rows.capacity != M || act->lowRank != dp.n ||
            act->input.byteOffset != 0 || act->output.byteOffset != 0 ||
            !up.B || (up.B->native_type() != TensorType::FP16 &&
                      up.B->native_type() != TensorType::BF16 &&
                      up.B->native_type() != TensorType::FP32))
            return false;
        hc_act_op = *act;
    }

    if (norm_stage->getParams().rows.capacity != M ||
        dp.m != M || up.m != M || dp.n <= 0 || (dp.n % 32) != 0 ||
        dp.k != 4 * H || up.n != 4 * H || up.k != dp.n ||
        !dp.C || !dp.c_buffer_id || !up.C || !up.c_buffer_id)
        return false;

    const DeviceId dev = qkv.device_id;
    if (!isEngineSupported(dp.prepared_store, dp.prepared_ref, std::nullopt, dp.B, dev, dp.n, 4 * H, true) ||
        !isEngineSupported(up.prepared_store, up.prepared_ref, std::nullopt, up.B, dev, 4 * H, dp.n, true) ||
        !isEngineSupported(qkv.prepared_store, qkv.prepared_ref_q, qkv.original_output_slice_q, qkv.wq, dev, qkv.n_q, H, true) ||
        !isEngineSupported(qkv.prepared_store, qkv.prepared_ref_k, qkv.original_output_slice_k, qkv.wk, dev, qkv.n_k, H, true) ||
        !isEngineSupported(qkv.prepared_store, qkv.prepared_ref_v, qkv.original_output_slice_v, qkv.wv, dev, qkv.n_v, H, true) ||
        !isEngineSupported(kp.prepared_store, kp.prepared_ref, std::nullopt, kp.B, dev, 128, H, true))
        return false;

    if (query_stage)
    {
        const auto &qp = query_stage->getParams();
        if (!isEngineSupported(qp.prepared_store, qp.prepared_ref, std::nullopt, qp.B, dev, 512, H, true))
            return false;
    }

    std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> prev_write_opt;
    if (!region.previous_write.empty())
    {
        const auto *pw_node = graph.getNode(region.previous_write);
        const auto *pw_prim = pw_node ? dynamic_cast<const Primitive *>(pw_node->stage.get()) : nullptr;
        const auto *pw_op = pw_prim ? std::get_if<Primitive::ResidualWrite>(&pw_prim->getParams().operation) : nullptr;
        if (pw_op && pw_op->output.tensor == norm_op->input.tensor &&
            pw_op->output.buffer == norm_op->input.buffer &&
            pw_op->output.byteOffset == 0 && pw_op->residual.byteOffset == 0 &&
            pw_op->block.byteOffset == 0 && pw_op->gateLogits.byteOffset == 0)
        {
            prev_write_opt = *pw_op;
        }
        else
        {
            region.previous_write.clear();
            region.injection.clear();
        }
    }
    if (region.injection == graph.terminalNode())
        region.injection.clear();

    std::optional<GEMMStage::Params> inj_opt;
    if (!region.injection.empty())
    {
        const auto *inj_node = graph.getNode(region.injection);
        const auto *inj_stage = inj_node ? dynamic_cast<const GEMMStage *>(inj_node->stage.get()) : nullptr;
        if (inj_stage && inj_stage->getParams().m == M && inj_stage->getParams().n == 4 &&
            inj_stage->getParams().k == 4 * H && inj_stage->getParams().C && inj_stage->getParams().c_buffer_id &&
            isEngineSupported(inj_stage->getParams().prepared_store, inj_stage->getParams().prepared_ref,
                              std::nullopt, inj_stage->getParams().B, dev, 4, 4 * H, true))
        {
            inj_opt = inj_stage->getParams();
        }
        else
        {
            region.injection.clear();
        }
    }

    // Pre-check Post-Attention eligibility + Track 31B terminal-row-only lightcone qualification
    // BEFORE lowering Pre-Attention so Pre, Indexer, Attention, Post, and wo_allreduce commit atomically.
    const auto *gate_node = graph.getNode(gate_name);
    const auto *wo_node = graph.getNode(wo_name);
    const auto *gate_stage = gate_node ? dynamic_cast<const AttentionOutputGateStage *>(gate_node->stage.get()) : nullptr;
    const auto *wo_stage = wo_node ? dynamic_cast<const GEMMStage *>(wo_node->stage.get()) : nullptr;
    bool post_eligible = false;
    if (gate_stage && wo_stage)
    {
        const auto &gp = gate_stage->getParams();
        const auto &wp = wo_stage->getParams();
        post_eligible = (gp.seq_len == M && gp.feature_dim > 0 && (gp.feature_dim % 64) == 0 &&
            gp.input && gp.input == gp.output && gp.input_buffer_id && gp.output_buffer_id &&
            *gp.input_buffer_id == *gp.output_buffer_id && gp.gate && gp.gate_buffer_id &&
            wp.m == M && wp.n == H && wp.k == gp.feature_dim && wp.A == gp.output &&
            !wp.bias && !wp.bias_tensor && wp.alpha == 1.0f && wp.beta == 0.0f &&
            wp.prepared_store && wp.prepared_ref && wp.C && wp.c_buffer_id &&
            isEngineSupported(wp.prepared_store, wp.prepared_ref, std::nullopt, wp.B, dev, H, gp.feature_dim, true));
    }

    const std::string indexer_name = layerPrefix + "qsa_indexer";
    const std::string retain_name = layerPrefix + "qsa_retain_candidates";
    const std::string attention_name = layerPrefix + "attention";
    const std::string wo_allreduce_name = layerPrefix + "wo_allreduce";
    const std::string trim_attn_name = layerPrefix + "trim_attn_stage";
    auto *indexer_node_mut = graph.getNode(indexer_name);
    auto *indexer_stage_mut = indexer_node_mut
        ? dynamic_cast<QwenSparseAttentionStage *>(indexer_node_mut->stage.get())
        : nullptr;
    auto *attention_node_mut = graph.getNode(attention_name);
    auto *attention_stage_mut = attention_node_mut
        ? dynamic_cast<QwenSparseAttentionStage *>(attention_node_mut->stage.get())
        : nullptr;
    auto *wo_allreduce_node_mut = graph.getNode(wo_allreduce_name);
    auto *wo_allreduce_stage_mut = wo_allreduce_node_mut
        ? dynamic_cast<TPAllreduceStage *>(wo_allreduce_node_mut->stage.get())
        : nullptr;

    bool use_terminal_row_only = false;
    if (terminalRowOnly && post_eligible && indexer_stage_mut != nullptr &&
        attention_stage_mut != nullptr && !graph.getNode(retain_name) &&
        graph.getNode(trim_attn_name) != nullptr && M > 16)
    {
        const auto *idx_op = std::get_if<QwenSparseAttentionStage::Indexer>(
            &indexer_stage_mut->getParams().operation);
        const auto *attn_op = std::get_if<QwenSparseAttentionStage::SelectedAttention>(
            &attention_stage_mut->getParams().operation);
        const bool ar_ok = (!wo_allreduce_node_mut) ||
            (wo_allreduce_stage_mut != nullptr &&
             wo_allreduce_stage_mut->params().sidebands.empty() &&
             wo_allreduce_stage_mut->params().sideband_workspace_bindings.empty() &&
             !wo_allreduce_stage_mut->params().request_rows &&
             wo_allreduce_stage_mut->params().count == static_cast<std::size_t>(M) * static_cast<std::size_t>(H));
        if (idx_op && !idx_op->transactionPrior.has_value() &&
            attn_op &&
            (attn_op->arithmetic == qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals ||
             attn_op->arithmetic == qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33) &&
            !attn_op->native.keyPolicy.transformsOnRead() &&
            attn_op->native.cache.k_precision() == ActivationPrecision::FP16 &&
            attn_op->native.cache.v_precision() == ActivationPrecision::FP16 &&
            attn_op->queryHeads > 0 && ar_ok)
        {
            use_terminal_row_only = true;
        }
    }

    if (!paged_serving && kva_stage->getParams().kv_cache->k_precision() == ActivationPrecision::Q8_1)
    {
        kva_stage->getParams().kv_cache->configureQ81KeyCachePolicy({
            .encoding = rp.skip_k
                            ? attention::AttentionKeyCacheEncoding::PreRotaryDeviceTransform
                            : attention::AttentionKeyCacheEncoding::PostRotary,
            .rope_theta = rp.theta_base,
            .partial_rotary_factor = rp.partial_rotary_factor,
        });
    }

    const std::string pre_terminal_name = paged_serving ? rope_name : kv_append_name;
    PrefillQSAPreDecl pre_decl{
        .device = dev,
        .terminal_name = pre_terminal_name,
        .row_capacity = M,
        .hidden = H,
        .low_rank = dp.n,
        .hc_eps = norm_op->epsilon,
        .hc_rows = norm_stage->getParams().rows,
        .prev_write = std::move(prev_write_opt),
        .branch_norm = *norm_op,
        .injection = std::move(inj_opt),
        .hc_down = dp,
        .hc_activation = std::move(hc_act_op),
        .hc_up = up,
        .read = *read_op,
        .qkv = qkv,
        .split = split_stage ? std::optional{split_stage->getParams()} : std::nullopt,
        .q_norm = q_norm_stage ? std::optional{q_norm_stage->getParams()} : std::nullopt,
        .k_norm = k_norm_stage ? std::optional{k_norm_stage->getParams()} : std::nullopt,
        .rope = rp,
        .replay_stage = replay_stage ? std::optional{replay_stage->getParams()} : std::nullopt,
        .kv_append = kva_stage ? std::optional{kva_stage->getParams()} : std::nullopt,
        .key_proj = kp,
        .query_proj = query_stage ? std::optional{query_stage->getParams()} : std::nullopt,
        .terminal_row_only = use_terminal_row_only,
        .local_q_heads = local_q_heads,
        .local_kv_heads = local_kv_heads,
        .q_out = q_out,
        .q_out_id = q_out_id,
        .gate_out = gate_out,
        .gate_out_id = gate_out_id,
        .q_norm_gamma = q_norm_gamma,
        .k_norm_gamma = k_norm_gamma,
        .qk_norm_eps = qk_norm_eps,
    };

    const auto post_live_rows_input = pre_decl.hc_rows.liveRows;
    const std::int32_t *post_live_rows_fallback = kva_stage ? kva_stage->getParams().request_sequence_lengths_device : nullptr;

    bool pre_lowered = false;
    {
        GraphComposer composer(graph);
        std::vector<GraphNodeRef> members;
        if (!region.previous_write.empty()) members.push_back(composer.ref(region.previous_write));
        members.push_back(composer.ref(region.branch_norm));
        members.push_back(composer.ref(region.down));
        if (!region.activation.empty()) members.push_back(composer.ref(region.activation));
        members.push_back(composer.ref(region.up));
        members.push_back(composer.ref(region.read));
        if (!region.injection.empty()) members.push_back(composer.ref(region.injection));
        members.push_back(composer.ref(qkv_name));
        if (split_stage) members.push_back(composer.ref(split_name));
        if (q_norm_stage) members.push_back(composer.ref(q_norm_name));
        if (k_norm_stage) members.push_back(composer.ref(k_norm_name));
        if (!paged_serving) members.push_back(composer.ref(rope_name));
        if (replay_stage) members.push_back(composer.ref(replay_name));
        members.push_back(composer.ref(key_proj_name));
        if (query_stage) members.push_back(composer.ref(query_proj_name));
        GraphNodeRef pre_terminal = composer.ref(pre_terminal_name);
        members.push_back(pre_terminal);
        try
        {
            (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                .members = std::move(members),
                .terminal = pre_terminal,
                .replacement = std::make_unique<RetainedCUDAPrefillQSAPreStage>(std::move(pre_decl)),
                .capture_policy = graph.defaultLocalRegionCapturePolicy(),
            });
            pre_lowered = true;
        }
        catch (const std::exception &e)
        {
            LOG_WARN("[RetainedCUDAPrefillQSA] " << layerPrefix << " pre lowering exception: " << e.what());
            return false;
        }
    }

    bool post_lowered = false;
    if (post_eligible)
    {
        const auto &gp = gate_stage->getParams();
        const auto &wp = wo_stage->getParams();
        PrefillQSAPostDecl post_decl{
            .device = dev,
            .terminal_name = wo_name,
            .row_capacity = M,
            .hidden = H,
            .feature_dim = gp.feature_dim,
            .live_rows_input = post_live_rows_input,
            .live_rows_fallback = post_live_rows_fallback,
            .gate = gp,
            .wo = wp,
            .terminal_row_only = use_terminal_row_only,
        };
        GraphComposer composer(graph);
        GraphNodeRef post_terminal = composer.ref(wo_name);
        std::vector<GraphNodeRef> post_members{composer.ref(gate_name), post_terminal};
        try
        {
            (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                .members = std::move(post_members),
                .terminal = post_terminal,
                .replacement = std::make_unique<RetainedCUDAPrefillQSAPostStage>(std::move(post_decl)),
                .capture_policy = graph.defaultLocalRegionCapturePolicy(),
            });
            post_lowered = true;
        }
        catch (const std::exception &e)
        {
            if (use_terminal_row_only)
                throw std::logic_error("[RetainedCUDAPrefillQSA] Track 31B terminal-row-only post lowering failed after pre commit");
            LOG_WARN("[RetainedCUDAPrefillQSA] " << layerPrefix << " post lowering exception: " << e.what());
        }
    }

    if (use_terminal_row_only && post_lowered)
    {
        indexer_stage_mut->enableTerminalRowOnly();
        attention_stage_mut->enableTerminalRowOnly();
        if (wo_allreduce_node_mut && wo_allreduce_stage_mut)
        {
            TPAllreduceStage::Params ar_params = wo_allreduce_stage_mut->params();
            ar_params.count = static_cast<std::size_t>(H);
            ar_params.live_rows.reset();
            wo_allreduce_node_mut->stage = std::make_unique<TPAllreduceStage>(std::move(ar_params));
        }
        if (terminalRowOnlyApplied) *terminalRowOnlyApplied = true;
    }

    return pre_lowered;
}
} // namespace llaminar2
#else
namespace llaminar2
{
bool lowerRetainedCUDAPrefillQSA(ComputeGraph &, const std::string &, const std::string &, bool, bool *terminalRowOnlyApplied)
{
    if (terminalRowOnlyApplied) *terminalRowOnlyApplied = false;
    return false;
}
} // namespace llaminar2
#endif
