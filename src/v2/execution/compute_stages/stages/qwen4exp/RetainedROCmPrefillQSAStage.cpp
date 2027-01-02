/**
 * @file RetainedROCmPrefillQSAStage.cpp
 * @brief Persistent cooperative per-layer ROCm QSA Pre-Attention & Post-Attention Prefill stages.
 *
 * Mirrors RetainedROCmPrefillGDNStage.cpp and RetainedROCmQSAAttentionStage.cpp:
 *  - Pre-Attention collapses 15 stages (optional previous HC ResidualWrite,
 *    BranchRMSNorm, optional HC injection, HC down, HC up, ResidualRead,
 *    fused QKV, q_gate_split, q_norm, k_norm, RoPE, qsa_prepare_replay,
 *    qsa_key_proj, optional qsa_query_proj, kv_append) into ONE resident
 *    cooperative megakernel via @ref lowerLocalMegakernelRegion.
 *  - Post-Attention collapses attn_output_gate + wo_proj into ONE resident
 *    cooperative megakernel via @ref lowerLocalMegakernelRegion.
 *
 * Supports ALL 18 NativeQuantised codebooks plus BF16/FP16/FP32 indexer and
 * injection weights across arbitrary ROCm topologies, with complete capture
 * identity validation and zero hot-path allocations or host synchronizations.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedROCmPrefillQSAStage.h"

#ifdef HAVE_ROCM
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
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSA.h"
namespace llaminar2::rocm::retained_prefill_qsa
{
    hipError_t prepareROCmRetainedPrefillQSAPre(
        const PrefillQSAPreInvocation &invocation, int device, PrefillQSAPreAdmission &admission, bool reserve_coresidency);
    hipError_t prepareROCmRetainedPrefillQSAPost(
        const PrefillQSAPostInvocation &invocation, int device, PrefillQSAPostAdmission &admission, bool reserve_coresidency);
    hipError_t prepareROCmRetainedPrefillPLE(
        const PrefillPLEInvocation &invocation, int device, PrefillPLEAdmission &admission, bool reserve_coresidency);
}
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <hip/hip_runtime_api.h>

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

extern "C" bool rocmGemv_native_quantised_query_serial_m1_config(
    std::uint8_t codebook_id, int N, int K, int *kb, int *target_waves_per_cu);

namespace llaminar2
{
namespace
{
    namespace native = rocm::retained_prefill_qsa;
    constexpr const char *kPreScratchBank = "qfn_retained_prefill_qsa_pre";
    constexpr const char *kPostScratchBank = "qfn_retained_prefill_qsa_post";
    constexpr std::size_t kBarrierInitBytes = 512u;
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
                    "RetainedROCmPrefillQSA live_rows native input owner mismatch");
                return native_in->data;
            }
            if (const auto *arena_in = std::get_if<Qwen4ExpIntBinding>(&input->value))
            {
                require(arena_in->tensor != nullptr, "RetainedROCmPrefillQSA live_rows arena tensor missing");
                const auto *base = static_cast<const std::uint8_t *>(arena_in->tensor->gpu_data_ptr());
                require(base != nullptr, "RetainedROCmPrefillQSA live_rows arena tensor not device-resident");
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
        native::MatrixOperand &out)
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
        {
            eng = slice->retainedEngine();
        }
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
        QGateSplitStage::Params split;
        std::optional<QKNormStage::Params> q_norm;
        std::optional<QKNormStage::Params> k_norm;
        RoPEStage::Params rope;
        QwenSparseAttentionStage::Params replay_stage;
        KVCacheAppendStage::Params kv_append;
        GEMMStage::Params key_proj;
        std::optional<GEMMStage::Params> query_proj;
        bool direct_fp16_kv_only = false;
        bool prepool_qsa_keys = false;
        bool terminal_row_only = false;
        bool reserve_coresidency = false;
    };

    class RetainedROCmPrefillQSAPreStage final : public IComputeStage, public IWorkspaceConsumer, public IPrefillHCPrefixStage
    {
    public:
        explicit RetainedROCmPrefillQSAPreStage(PrefillQSAPreDecl decl)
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
                "RetainedROCmPrefillQSAPre skip_hc_prefix must be enabled cold once");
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
            const std::size_t q_elems = static_cast<std::size_t>(decl_.split.n_heads) * kHeadDim;
            const std::size_t kv_elems = static_cast<std::size_t>(decl_.kv_append.kv_cache->local_n_kv_heads()) * kHeadDim;

            auto addIn = [&](TensorBase *t, BufferId id, std::size_t off, std::size_t bytes) {
                require(t != nullptr, "RetainedROCmPrefillQSAPre input tensor missing");
                inputs_.push_back({t, id, off, bytes, {}});
            };
            auto addOut = [&](TensorBase *t, BufferId id, std::size_t off, std::size_t bytes) {
                require(t != nullptr, "RetainedROCmPrefillQSAPre output tensor missing");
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
            const auto &prep = std::get<QwenSparseAttentionStage::PrepareReplay>(decl_.replay_stage.operation);
            if (const auto *pos_in = std::get_if<Qwen4ExpIntInput>(&prep.positionIds))
            {
                if (const auto *b = std::get_if<Qwen4ExpIntBinding>(&pos_in->value))
                    addIn(b->tensor, b->buffer, b->byteOffset, uM * sizeof(std::int32_t));
            }

            // Outputs matching all replaced stages (same arena buffer contracts)
            if (!skip_hc_prefix_)
            {
                addOut(decl_.branch_norm.output.tensor, decl_.branch_norm.output.buffer, 0, uM * 4u * uH * sizeof(float));
                if (decl_.injection)
                    addOut(dynamic_cast<TensorBase *>(decl_.injection->C), *decl_.injection->c_buffer_id, 0, uM * 4u * sizeof(float));
                addOut(dynamic_cast<TensorBase *>(decl_.hc_down.C), *decl_.hc_down.c_buffer_id, 0, uM * uR * sizeof(float));
                if (decl_.hc_up.hc_residual_down)
                    addOut(decl_.hc_up.hc_residual_down->activated, decl_.hc_up.hc_residual_down->buffer, 0, uM * uR * sizeof(float));
                else if (decl_.hc_activation)
                    addOut(decl_.hc_activation->output.tensor, decl_.hc_activation->output.buffer, 0, uM * uR * sizeof(float));
                addOut(dynamic_cast<TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id, 0, uM * 4u * uH * sizeof(float));
                addOut(decl_.read.output.tensor, decl_.read.output.buffer, 0, uM * uH * sizeof(float));
            }
            // Core QSA outputs (indices remembered via named members below).
            // Under K4a direct-to-FP16 KV staging, intermediate FP32 K/V are never written.
            idx_q_ = outputs_.size();
            addOut(dynamic_cast<TensorBase *>(decl_.split.output_q), *decl_.split.output_q_buffer_id, 0, uM * q_elems * sizeof(float));
            idx_gate_ = outputs_.size();
            addOut(dynamic_cast<TensorBase *>(decl_.split.output_gate), *decl_.split.output_gate_buffer_id, 0, uM * q_elems * sizeof(float));
            if (!decl_.direct_fp16_kv_only)
            {
                idx_k_ = outputs_.size();
                addOut(dynamic_cast<TensorBase *>(decl_.qkv.output_k), *decl_.qkv.output_k_buffer_id, 0, uM * kv_elems * sizeof(float));
                idx_v_ = outputs_.size();
                addOut(dynamic_cast<TensorBase *>(decl_.qkv.output_v), *decl_.qkv.output_v_buffer_id, 0, uM * kv_elems * sizeof(float));
            }
            idx_replay_ = outputs_.size();
            addOut(decl_.replay_stage.replay.tensor, decl_.replay_stage.replay.buffer,
                decl_.replay_stage.replay.byteOffset, sizeof(llaminar2::qwen4exp::QwenSparseReplay));
            idx_row_params_ = outputs_.size();
            addOut(prep.rowParameters->tensor, prep.rowParameters->buffer,
                prep.rowParameters->byteOffset, uM * sizeof(llaminar2::attention::AttentionDeviceParams));
            idx_key_ = outputs_.size();
            addOut(dynamic_cast<TensorBase *>(decl_.key_proj.C), *decl_.key_proj.c_buffer_id, 0, uM * 128u * sizeof(float));
            if (decl_.query_proj)
            {
                idx_query_ = outputs_.size();
                addOut(dynamic_cast<TensorBase *>(decl_.query_proj->C), *decl_.query_proj->c_buffer_id, 0, uM * 512u * sizeof(float));
            }

            weights_.push_back(const_cast<TensorBase *>(decl_.branch_norm.gain.tensor));
            if (decl_.q_norm && decl_.q_norm->gamma)
                weights_.push_back(const_cast<TensorBase *>(dynamic_cast<const TensorBase *>(decl_.q_norm->gamma)));
            if (decl_.k_norm && decl_.k_norm->gamma)
                weights_.push_back(const_cast<TensorBase *>(dynamic_cast<const TensorBase *>(decl_.k_norm->gamma)));
        }

        ComputeStageType type() const override { return ComputeStageType::GEMM_FUSED_QKV; }
        std::string name() const override { return decl_.terminal_name; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_ROCM; }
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
                throw std::invalid_argument("RetainedROCmPrefillQSAPre dynamic position_ids length mismatch");
            if (admission_ && admission_->invocation.position_ids_device != position_ids_device)
                throw std::logic_error("RetainedROCmPrefillQSAPre position_ids pointer mutated after capture");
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
            const std::size_t bytes = native::retainedROCmPrefillQSAPreScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank);
            req.buffers.emplace_back(kPreScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            if (admission_ && workspace_ != workspace)
                throw std::logic_error("RetainedROCmPrefillQSAPre workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            if (admission_)
                throw std::logic_error("RetainedROCmPrefillQSAPre must retire before workspace unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2 && !isGraphCaptureActive(),
                "RetainedROCmPrefillQSAPre requires valid context, workspace, and cold stream");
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

            const std::size_t scratch_bytes = native::retainedROCmPrefillQSAPreScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank);
            scratch_ = workspace_->retainBuffer(kPreScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedROCmPrefillQSAPre failed to retain scratch bank");
            auto *hip_stream = static_cast<hipStream_t>(stream);
            if (hipMemsetAsync(scratch_->data(), 0, kBarrierInitBytes, hip_stream) != hipSuccess)
                throw std::runtime_error("RetainedROCmPrefillQSAPre failed to zero barrier counters");

            auto outPtr = [&](std::size_t idx) -> void * {
                return static_cast<std::uint8_t *>(outputs_[idx].tensor->gpu_data_ptr()) + outputs_[idx].offset;
            };
            auto weightPtr = [](const ITensor *t) -> const float * {
                const auto *tb = dynamic_cast<const TensorBase *>(t);
                return tb ? static_cast<const float *>(tb->gpu_data_ptr()) : nullptr;
            };

            const auto &kva = decl_.kv_append;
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
            const bool is_q8_1_kv =
                (kv_view.keys.codec == TensorType::Q8_1 && kv_view.values.codec == TensorType::Q8_1);
            require(((kv_view.keys.codec == TensorType::FP16 && kv_view.values.codec == TensorType::FP16) ||
                     is_q8_1_kv) &&
                    kv_view.keys.data && kv_view.values.data &&
                    kv_view.keys.token_stride_bytes == kv_view.values.token_stride_bytes &&
                    kv_view.keys.head_stride_bytes == kv_view.values.head_stride_bytes,
                "RetainedROCmPrefillQSAPre requires native FP16 or Q8_1 ring KV banks");

            int *ring_head = kva.kv_cache->mutableDeviceRingHeadPtr(kva.layer_idx, kva.seq_idx);
            int *cached_tokens = kva.kv_cache->mutableDeviceCachedTokenCountPtr(kva.layer_idx, kva.seq_idx);
            require(ring_head && cached_tokens, "RetainedROCmPrefillQSAPre missing canonical KV ring cursors");

            const int H = decl_.hidden;
            const int R = decl_.low_rank;
            native::PrefillQSAPreInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = resolveLiveRowsDevicePtr(decl_.hc_rows.liveRows, kva.request_sequence_lengths_device, device());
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
                    "RetainedROCmPrefillQSAPre failed to export injection operand");
                inv.injection_out = static_cast<float *>(decl_.injection->C->gpu_data_ptr());
            }
            inv.normalized_out = static_cast<float *>(decl_.branch_norm.output.tensor->gpu_data_ptr());

            require(exportOperand(decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref), R, 4 * H, true, inv.hc_down),
                "RetainedROCmPrefillQSAPre failed to export hc_down operand");
            require(exportOperand(decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref), 4 * H, R, true, inv.hc_up),
                "RetainedROCmPrefillQSAPre failed to export hc_up operand");
            inv.hc_up_two_term = decl_.hc_up.hc_residual_down.has_value() &&
                (inv.hc_up.encoding == native::WeightEncoding::NativeQuantised);
            if (inv.hc_up_two_term)
            {
                // HC down raw/activated FP32 buffers are internal to the lowered megakernel (consumed via
                // two-term Q8 scratch in Phase 3); skip unread FP32 HBM stores during Phase 2b.
                inv.raw_down_out = nullptr;
                inv.activated_down_out = nullptr;
            }
            else
            {
                inv.raw_down_out = static_cast<float *>(decl_.hc_down.C->gpu_data_ptr());
                inv.activated_down_out = decl_.hc_activation
                    ? static_cast<float *>(decl_.hc_activation->output.tensor->gpu_data_ptr())
                    : (decl_.hc_up.hc_residual_down
                           ? static_cast<float *>(decl_.hc_up.hc_residual_down->activated->gpu_data_ptr())
                           : inv.raw_down_out);
            }
            inv.read_logits_out = static_cast<float *>(decl_.hc_up.C->gpu_data_ptr());
            inv.mixed_out = static_cast<float *>(decl_.read.output.tensor->gpu_data_ptr());

            auto resolveQKVEng = [&](const std::optional<PreparedWeightRef> &ref,
                                     const std::optional<OriginalOutputSlice> &slice) -> ITensorGemm * {
                return slice ? slice->retainedEngine() : decl_.qkv.prepared_store->gemmKernel(*ref);
            };
            require(exportOperand(resolveQKVEng(decl_.qkv.prepared_ref_q, decl_.qkv.original_output_slice_q), decl_.qkv.n_q, H, true, inv.wq) &&
                    exportOperand(resolveQKVEng(decl_.qkv.prepared_ref_k, decl_.qkv.original_output_slice_k), decl_.qkv.n_k, H, true, inv.wk) &&
                    exportOperand(resolveQKVEng(decl_.qkv.prepared_ref_v, decl_.qkv.original_output_slice_v), decl_.qkv.n_v, H, true, inv.wv),
                "RetainedROCmPrefillQSAPre failed to export QKV operands");

            require(exportOperand(decl_.key_proj.prepared_store->gemmKernel(*decl_.key_proj.prepared_ref), 128, H, true, inv.qsa_key),
                "RetainedROCmPrefillQSAPre failed to export qsa_key operand");
            inv.prepool_qsa_keys = decl_.prepool_qsa_keys &&
                (inv.qsa_key.encoding != native::WeightEncoding::NativeQuantised &&
                 inv.qsa_key.encoding != native::WeightEncoding::Absent);
            inv.terminal_row_only = decl_.terminal_row_only;
            if (decl_.query_proj)
            {
                require(exportOperand(decl_.query_proj->prepared_store->gemmKernel(*decl_.query_proj->prepared_ref), 512, H, true, inv.qsa_query),
                    "RetainedROCmPrefillQSAPre failed to export qsa_query operand");
                inv.qsa_query_ranking_only = decl_.query_proj->projection_row_work.has_value();
                inv.qsa_query_out = static_cast<float *>(outPtr(idx_query_));
            }

            inv.Q = static_cast<float *>(outPtr(idx_q_));
            inv.fa_gate = static_cast<float *>(outPtr(idx_gate_));
            inv.direct_fp16_kv_only = decl_.direct_fp16_kv_only;
            inv.K = inv.direct_fp16_kv_only ? nullptr : static_cast<float *>(outPtr(idx_k_));
            inv.V = inv.direct_fp16_kv_only ? nullptr : static_cast<float *>(outPtr(idx_v_));
            inv.qsa_key_out = static_cast<float *>(outPtr(idx_key_));
            inv.q_norm_gamma = decl_.q_norm ? weightPtr(decl_.q_norm->gamma) : nullptr;
            inv.k_norm_gamma = decl_.k_norm ? weightPtr(decl_.k_norm->gamma) : nullptr;
            inv.qk_norm_eps = decl_.q_norm ? decl_.q_norm->eps : (decl_.k_norm ? decl_.k_norm->eps : 1e-6f);
            inv.local_q_heads = decl_.split.n_heads;
            inv.local_kv_heads = kva.kv_cache->local_n_kv_heads();
            inv.rotary_dim = std::max(8, static_cast<int>(std::lround(
                static_cast<double>(kHeadDim) * static_cast<double>(decl_.rope.partial_rotary_factor))));
            inv.rope_neg_log_theta = -std::log(decl_.rope.theta_base);
            inv.skip_k_rope = decl_.rope.skip_k;

            const auto &prep = std::get<QwenSparseAttentionStage::PrepareReplay>(decl_.replay_stage.operation);
            if (decl_.rope.position_ids_device)
            {
                inv.position_ids_device = static_cast<const std::int32_t *>(decl_.rope.position_ids_device);
            }
            else if (const auto *pos_in = std::get_if<Qwen4ExpIntInput>(&prep.positionIds))
            {
                inv.position_ids_device = resolveLiveRowsDevicePtr(*pos_in, nullptr, device());
            }
            else if (const auto *contig = std::get_if<QwenSparseAttentionStage::PrepareReplay::ContiguousPositions>(&prep.positionIds))
            {
                inv.first_position = contig->first;
            }
            else
            {
                inv.first_position = decl_.rope.pos_offset;
            }

            inv.d_ring_head = ring_head;
            inv.d_cached_tokens = cached_tokens;
            inv.kv_token_capacity = kva.kv_cache->max_seq_len();
            inv.kv_keys_data = const_cast<void *>(kv_view.keys.data);
            inv.kv_values_data = const_cast<void *>(kv_view.values.data);
            inv.kv_token_stride_bytes = kv_view.keys.token_stride_bytes;
            inv.kv_head_stride_bytes = kv_view.keys.head_stride_bytes;
            inv.kv_is_q8_1 = is_q8_1_kv;
            inv.kv_k_hadamard_basis = is_q8_1_kv
                ? kv_view.keys.q81_hadamard_basis
                : llaminar2::kv_hadamard::KVHadamardBasis::None;
            inv.kv_v_hadamard_basis = is_q8_1_kv
                ? kv_view.values.q81_hadamard_basis
                : llaminar2::kv_hadamard::KVHadamardBasis::None;
            inv.replay_out = static_cast<llaminar2::qwen4exp::QwenSparseReplay *>(outPtr(idx_replay_));
            inv.row_params_out = static_cast<llaminar2::attention::AttentionDeviceParams *>(outPtr(idx_row_params_));
            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            native::PrefillQSAPreAdmission adm{};
            const hipError_t st = native::prepareROCmRetainedPrefillQSAPre(inv, device().ordinal, adm, decl_.reserve_coresidency);
            if (st != hipSuccess)
                throw std::runtime_error("RetainedROCmPrefillQSAPre admission failed: " + std::string(hipGetErrorString(st)));
            admission_ = adm;
            prepared_stream_ = stream;
            workspace_id_ = workspace_->id();
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedROCmPrefillQSAPre participant changed");
            const auto execution = gpuExecution();
            validateStorage(execution.nativeStream());
            for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
            for (auto *w : weights_) if (w) execution.requirePreparedInput(w);
            for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
            const hipError_t st = native::launchROCmRetainedPrefillQSAPre(
                *admission_, static_cast<hipStream_t>(execution.nativeStream()));
            if (st != hipSuccess)
                throw std::runtime_error("RetainedROCmPrefillQSAPre launch failed: " + std::string(hipGetErrorString(st)));
            for (const auto &out : outputs_) execution.publish(out.tensor);
            PerfStatsCollector::addCounter("qfn_prefill_megakernel",
                "rocm_retained_prefill_qsa_pre_launched", 1.0,
                "graph_capture", device().toString(),
                {{"general_codebooks", admission_->general_codebooks ? "1" : "0"},
                 {"direct_fp16_kv_only", decl_.direct_fp16_kv_only ? "1" : "0"},
                 {"grid", std::to_string(admission_->grid)}});
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t h = 0xcbf29ce484222325ull ^ 0x5153415052453131ull;
            auto mix = [&](std::uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
            mix(static_cast<std::uint64_t>(decl_.row_capacity));
            mix(static_cast<std::uint64_t>(decl_.hidden));
            mix(static_cast<std::uint64_t>(decl_.low_rank));
            mix(static_cast<std::uint64_t>(decl_.prev_write.has_value()));
            mix(static_cast<std::uint64_t>(decl_.query_proj.has_value()));
            mix(static_cast<std::uint64_t>(decl_.direct_fp16_kv_only));
            mix(static_cast<std::uint64_t>(decl_.prepool_qsa_keys));
            mix(static_cast<std::uint64_t>(decl_.terminal_row_only));
            mix(static_cast<std::uint64_t>(skip_hc_prefix_));
            mix(reinterpret_cast<std::uintptr_t>(decl_.rope.position_ids_device));
            if (admission_)
            {
                mix(reinterpret_cast<std::uintptr_t>(admission_->function));
                mix(admission_->grid);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.kv_keys_data));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.kv_values_data));
                mix(static_cast<std::uint64_t>(admission_->invocation.kv_is_q8_1));
                mix(static_cast<std::uint64_t>(admission_->invocation.kv_k_hadamard_basis));
                mix(static_cast<std::uint64_t>(admission_->invocation.kv_v_hadamard_basis));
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
            info.addScalarInt("rocm_retained_prefill_qsa_pre", 1);
            return info;
        }

    private:
        void validateStorage(void *stream) const
        {
            if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
                prepared_stream_ != stream || !scratch_ ||
                scratch_->data() != admission_->invocation.scratch)
                throw std::logic_error("RetainedROCmPrefillQSAPre workspace/stream identity changed");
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
        bool reserve_coresidency = false;
    };

    class RetainedROCmPrefillQSAPostStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        explicit RetainedROCmPrefillQSAPostStage(PrefillQSAPostDecl decl)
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
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_ROCM; }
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
            const std::size_t bytes = native::retainedROCmPrefillQSAPostScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.feature_dim);
            req.buffers.emplace_back(kPostScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            if (admission_ && workspace_ != workspace)
                throw std::logic_error("RetainedROCmPrefillQSAPost workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            if (admission_)
                throw std::logic_error("RetainedROCmPrefillQSAPost must retire before workspace unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2 && !isGraphCaptureActive(),
                "RetainedROCmPrefillQSAPost requires valid context, workspace, and cold stream");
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

            const std::size_t scratch_bytes = native::retainedROCmPrefillQSAPostScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.feature_dim);
            scratch_ = workspace_->retainBuffer(kPostScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedROCmPrefillQSAPost failed to retain scratch bank");
            auto *hip_stream = static_cast<hipStream_t>(stream);
            if (hipMemsetAsync(scratch_->data(), 0, kBarrierInitBytes, hip_stream) != hipSuccess)
                throw std::runtime_error("RetainedROCmPrefillQSAPost failed to zero barrier counters");

            native::PrefillQSAPostInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = resolveLiveRowsDevicePtr(decl_.live_rows_input, decl_.live_rows_fallback, device());
            inv.hidden = decl_.hidden;
            inv.feature_dim = decl_.feature_dim;
            inv.attn_in_out = static_cast<float *>(outputs_[0].tensor->gpu_data_ptr());
            inv.fa_gate = static_cast<const float *>(inputs_[1].tensor->gpu_data_ptr());
            require(exportOperand(decl_.wo.prepared_store->gemmKernel(*decl_.wo.prepared_ref),
                                  decl_.hidden, decl_.feature_dim, true, inv.wo),
                "RetainedROCmPrefillQSAPost failed to export Wo operand");
            inv.wo_out = static_cast<float *>(outputs_[1].tensor->gpu_data_ptr());
            inv.terminal_row_only = decl_.terminal_row_only;
            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            native::PrefillQSAPostAdmission adm{};
            const hipError_t st = native::prepareROCmRetainedPrefillQSAPost(inv, device().ordinal, adm, decl_.reserve_coresidency);
            if (st != hipSuccess)
                throw std::runtime_error("RetainedROCmPrefillQSAPost admission failed: " + std::string(hipGetErrorString(st)));
            admission_ = adm;
            prepared_stream_ = stream;
            workspace_id_ = workspace_->id();
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedROCmPrefillQSAPost participant changed");
            const auto execution = gpuExecution();
            validateStorage(execution.nativeStream());
            for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
            for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
            const hipError_t st = native::launchROCmRetainedPrefillQSAPost(
                *admission_, static_cast<hipStream_t>(execution.nativeStream()));
            if (st != hipSuccess)
                throw std::runtime_error("RetainedROCmPrefillQSAPost launch failed: " + std::string(hipGetErrorString(st)));
            for (const auto &out : outputs_) execution.publish(out.tensor);
            PerfStatsCollector::addCounter("qfn_prefill_megakernel",
                "rocm_retained_prefill_qsa_post_launched", 1.0,
                "graph_capture", device().toString(),
                {{"general_codebooks", admission_->general_codebooks ? "1" : "0"},
                 {"grid", std::to_string(admission_->grid)}});
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t h = 0xcbf29ce484222325ull ^ 0x515341504f535431ull;
            auto mix = [&](std::uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
            mix(static_cast<std::uint64_t>(decl_.row_capacity));
            mix(static_cast<std::uint64_t>(decl_.hidden));
            mix(static_cast<std::uint64_t>(decl_.feature_dim));
            mix(static_cast<std::uint64_t>(decl_.terminal_row_only));
            if (admission_)
            {
                mix(reinterpret_cast<std::uintptr_t>(admission_->function));
                mix(admission_->grid);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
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
            info.addScalarInt("rocm_retained_prefill_qsa_post", 1);
            return info;
        }

    private:
        void validateStorage(void *stream) const
        {
            if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
                prepared_stream_ != stream || !scratch_ ||
                scratch_->data() != admission_->invocation.scratch)
                throw std::logic_error("RetainedROCmPrefillQSAPost workspace/stream identity changed");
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

    struct PrefillPLEDecl
    {
        DeviceId device;
        std::string terminal_name;
        int row_capacity = 0;
        int hidden = 0;
        float eps = 1e-6f;
        decltype(Qwen4ExpPrimitiveStage::Params::rows) rows;
        std::optional<Qwen4ExpIntBinding> ngram_ids;
        GEMMStage::Params key_proj;
        GEMMStage::Params value_proj;
        Qwen4ExpPrimitiveStage::BranchRMSNorm key_norm;
        Qwen4ExpPrimitiveStage::BranchRMSNorm query_norm;
        Qwen4ExpPrimitiveStage::PLEGate gate;
        Qwen4ExpPrimitiveStage::BranchRMSNorm conv_norm;
        Qwen4ExpPrimitiveStage::PLEConv conv;
        bool reserve_coresidency = false;
    };

    class RetainedROCmPrefillPLEStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        explicit RetainedROCmPrefillPLEStage(PrefillPLEDecl decl)
            : IComputeStage(decl.device), decl_(std::move(decl))
        {
            const std::size_t uM = static_cast<std::size_t>(decl_.row_capacity);
            const std::size_t uH = static_cast<std::size_t>(decl_.hidden);
            auto addIn = [&](TensorBase *t, BufferId id, std::size_t off, std::size_t bytes) {
                require(t != nullptr, "RetainedROCmPrefillPLE input tensor missing");
                inputs_.push_back({t, id, off, bytes, {}});
            };
            auto addOut = [&](TensorBase *t, BufferId id, std::size_t off, std::size_t bytes) {
                require(t != nullptr, "RetainedROCmPrefillPLE output tensor missing");
                outputs_.push_back({t, id, off, bytes, {}});
            };

            idx_emb_ = inputs_.size();
            addIn(const_cast<TensorBase *>(dynamic_cast<const TensorBase *>(decl_.key_proj.A)), *decl_.key_proj.a_buffer_id, 0, uM * uH * sizeof(float));
            idx_prior_ = inputs_.size();
            addIn(decl_.conv.priorHistory.tensor, decl_.conv.priorHistory.buffer,
                  decl_.conv.priorHistory.byteOffset, 9u * 4u * uH * sizeof(float));
            idx_trunk_in_ = inputs_.size();
            addIn(decl_.conv.residual.tensor, decl_.conv.residual.buffer,
                  decl_.conv.residual.byteOffset, uM * 4u * uH * sizeof(float));
            if (decl_.ngram_ids)
            {
                idx_ids_ = inputs_.size();
                addIn(decl_.ngram_ids->tensor, decl_.ngram_ids->buffer,
                      decl_.ngram_ids->byteOffset, uM * 16u * sizeof(std::int64_t));
            }
            if (decl_.rows.liveRows)
            {
                if (const auto *b = std::get_if<Qwen4ExpIntBinding>(&decl_.rows.liveRows->value))
                    addIn(b->tensor, b->buffer, b->byteOffset, sizeof(std::int32_t));
            }

            idx_key_out_ = outputs_.size();
            addOut(dynamic_cast<TensorBase *>(decl_.key_proj.C), *decl_.key_proj.c_buffer_id, 0, uM * 4u * uH * sizeof(float));
            idx_val_out_ = outputs_.size();
            addOut(dynamic_cast<TensorBase *>(decl_.value_proj.C), *decl_.value_proj.c_buffer_id, 0, uM * uH * sizeof(float));
            idx_gated_out_ = outputs_.size();
            addOut(decl_.gate.gated.tensor, decl_.gate.gated.buffer,
                   decl_.gate.gated.byteOffset, uM * 4u * uH * sizeof(float));
            idx_norm_out_ = outputs_.size();
            addOut(decl_.conv_norm.output.tensor, decl_.conv_norm.output.buffer,
                   decl_.conv_norm.output.byteOffset, uM * 4u * uH * sizeof(float));
            idx_trunk_out_ = outputs_.size();
            addOut(decl_.conv.output.tensor, decl_.conv.output.buffer,
                   decl_.conv.output.byteOffset, uM * 4u * uH * sizeof(float));

            weights_.push_back(const_cast<TensorBase *>(decl_.key_norm.gain.tensor));
            weights_.push_back(const_cast<TensorBase *>(decl_.query_norm.gain.tensor));
            weights_.push_back(const_cast<TensorBase *>(decl_.conv_norm.gain.tensor));
            weights_.push_back(const_cast<TensorBase *>(decl_.conv.weights.tensor));
        }

        ComputeStageType type() const override { return ComputeStageType::MODEL_MEGAKERNEL; }
        const char *stageTypeName() const override { return "QWEN4EXP_PLE_CONV"; }
        std::string name() const override { return decl_.terminal_name; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_ROCM; }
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
            c.addPreparedWeight(const_cast<ITensor *>(decl_.key_proj.B), decl_.key_proj.prepared_store, *decl_.key_proj.prepared_ref);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.value_proj.B), decl_.value_proj.prepared_store, *decl_.value_proj.prepared_ref);
            return c;
        }

        StageBufferRequirements getBufferRequirements() const override { return {}; }

        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override
        {
            WorkspaceRequirements req;
            const std::size_t bytes = native::retainedROCmPrefillPLEScratchBytes(
                decl_.row_capacity, decl_.hidden);
            req.buffers.emplace_back(kPreScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            if (admission_ && workspace_ != workspace)
                throw std::logic_error("RetainedROCmPrefillPLE workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            if (admission_)
                throw std::logic_error("RetainedROCmPrefillPLE must retire before workspace unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2 && !isGraphCaptureActive(),
                "RetainedROCmPrefillPLE requires valid context, workspace, and cold stream");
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

            const std::size_t scratch_bytes = native::retainedROCmPrefillPLEScratchBytes(
                decl_.row_capacity, decl_.hidden);
            scratch_ = workspace_->retainBuffer(kPreScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedROCmPrefillPLE failed to retain scratch bank");
            auto *hip_stream = static_cast<hipStream_t>(stream);
            if (hipMemsetAsync(scratch_->data(), 0, kBarrierInitBytes, hip_stream) != hipSuccess)
                throw std::runtime_error("RetainedROCmPrefillPLE failed to zero barrier counters");

            auto ptrAt = [](const BufferLeaseSlot &s) -> void * {
                return static_cast<std::uint8_t *>(s.tensor->gpu_data_ptr()) + s.offset;
            };
            native::PrefillPLEInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = resolveLiveRowsDevicePtr(decl_.rows.liveRows, nullptr, device());
            inv.hidden = decl_.hidden;
            inv.eps = decl_.eps;
            if (idx_ids_ != std::size_t(-1))
                inv.ngram_ids = static_cast<const std::int64_t *>(ptrAt(inputs_[idx_ids_]));
            inv.embedding = static_cast<const float *>(ptrAt(inputs_[idx_emb_]));
            require(exportOperand(decl_.key_proj.prepared_store->gemmKernel(*decl_.key_proj.prepared_ref),
                                  4 * decl_.hidden, decl_.hidden, true, inv.w_key),
                "RetainedROCmPrefillPLE failed to export ple_key operand");
            require(exportOperand(decl_.value_proj.prepared_store->gemmKernel(*decl_.value_proj.prepared_ref),
                                  decl_.hidden, decl_.hidden, true, inv.w_value),
                "RetainedROCmPrefillPLE failed to export ple_value operand");
            auto resolveExactBpp = [](const native::MatrixOperand &op, int N, int K) -> int {
                const int bpr = K >> 5;
                if (op.encoding != native::WeightEncoding::NativeQuantised || bpr <= 0)
                    return bpr;
                int kb = 0;
                const std::uint8_t cb = op.quantised.source_identity_present
                    ? op.quantised.source_codebook_id
                    : op.quantised.codebook_id;
                if (rocmGemv_native_quantised_query_serial_m1_config(cb, N, K, &kb, nullptr) &&
                    kb > 0 && kb <= bpr)
                    return (bpr + kb - 1) / kb;
                return bpr;
            };
            inv.key_bpp = resolveExactBpp(inv.w_key, 4 * decl_.hidden, decl_.hidden);
            inv.value_bpp = resolveExactBpp(inv.w_value, decl_.hidden, decl_.hidden);
            inv.key_norm_gain = static_cast<const float *>(decl_.key_norm.gain.tensor->gpu_data_ptr());
            inv.query_norm_gain = static_cast<const float *>(decl_.query_norm.gain.tensor->gpu_data_ptr());
            inv.conv_norm_gain = static_cast<const float *>(decl_.conv_norm.gain.tensor->gpu_data_ptr());
            inv.conv_weights = static_cast<const float *>(decl_.conv.weights.tensor->gpu_data_ptr());
            inv.prior_conv_history = static_cast<const float *>(ptrAt(inputs_[idx_prior_]));
            inv.key_buf = static_cast<float *>(ptrAt(outputs_[idx_key_out_]));
            inv.value_buf = static_cast<float *>(ptrAt(outputs_[idx_val_out_]));
            inv.gated_buf = static_cast<float *>(ptrAt(outputs_[idx_gated_out_]));
            inv.normalized_out = static_cast<float *>(ptrAt(outputs_[idx_norm_out_]));
            inv.trunk_in_out = static_cast<float *>(ptrAt(outputs_[idx_trunk_out_]));
            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            native::PrefillPLEAdmission adm{};
            const hipError_t st = native::prepareROCmRetainedPrefillPLE(inv, device().ordinal, adm, decl_.reserve_coresidency);
            if (st != hipSuccess)
                throw std::runtime_error("RetainedROCmPrefillPLE admission failed: " + std::string(hipGetErrorString(st)));
            admission_ = adm;
            prepared_stream_ = stream;
            workspace_id_ = workspace_->id();
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedROCmPrefillPLE participant changed");
            const auto execution = gpuExecution();
            validateStorage(execution.nativeStream());
            for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
            for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
            const hipError_t st = native::launchROCmRetainedPrefillPLE(
                *admission_, static_cast<hipStream_t>(execution.nativeStream()));
            if (st != hipSuccess)
                throw std::runtime_error("RetainedROCmPrefillPLE launch failed: " + std::string(hipGetErrorString(st)));
            for (const auto &out : outputs_) execution.publish(out.tensor);
            PerfStatsCollector::addCounter("qfn_prefill_megakernel",
                "rocm_retained_prefill_ple_launched", 1.0,
                "graph_capture", device().toString(),
                {{"general_codebooks", admission_->general_codebooks ? "1" : "0"},
                 {"dedup_enabled", admission_->invocation.ngram_ids ? "1" : "0"},
                 {"grid", std::to_string(admission_->grid)}});
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t h = 0xcbf29ce484222325ull ^ 0x504c455052454631ull;
            auto mix = [&](std::uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
            mix(static_cast<std::uint64_t>(decl_.row_capacity));
            mix(static_cast<std::uint64_t>(decl_.hidden));
            mix(decl_.ngram_ids.has_value() ? 1ull : 0ull);
            if (admission_)
            {
                mix(reinterpret_cast<std::uintptr_t>(admission_->function));
                mix(admission_->grid);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.ngram_ids));
                mix(static_cast<std::uint64_t>(admission_->invocation.key_bpp));
                mix(static_cast<std::uint64_t>(admission_->invocation.value_bpp));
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
            info.addScalarInt("rocm_retained_prefill_ple", 1);
            return info;
        }

    private:
        void validateStorage(void *stream) const
        {
            if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
                prepared_stream_ != stream || !scratch_ ||
                scratch_->data() != admission_->invocation.scratch)
                throw std::logic_error("RetainedROCmPrefillPLE workspace/stream identity changed");
            for (const auto &in : inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.offset + in.bytes);
            for (const auto &out : outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.offset + out.bytes);
        }

        PrefillPLEDecl decl_;
        std::vector<BufferLeaseSlot> inputs_;
        std::vector<BufferLeaseSlot> outputs_;
        std::vector<TensorBase *> weights_;
        std::size_t idx_emb_ = 0;
        std::size_t idx_prior_ = 0;
        std::size_t idx_trunk_in_ = 0;
        std::size_t idx_ids_ = std::size_t(-1);
        std::size_t idx_key_out_ = 0;
        std::size_t idx_val_out_ = 0;
        std::size_t idx_gated_out_ = 0;
        std::size_t idx_norm_out_ = 0;
        std::size_t idx_trunk_out_ = 0;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> scratch_;
        void *prepared_stream_ = nullptr;
        std::uint64_t workspace_id_ = 0;
        std::optional<native::PrefillPLEAdmission> admission_;
    };
    struct PrefillQSAHCReadRegion
    {
        std::string previous_write;
        std::string branch_norm;
        std::string down;
        std::string activation;
        std::string up;
        std::string read;
        std::string injection;
    };

    bool discoverPrefillQSAHCReadRegion(
        const ComputeGraph &graph,
        const std::string &previous_write,
        const std::string &read_name,
        PrefillQSAHCReadRegion &out)
    {
        using Primitive = Qwen4ExpPrimitiveStage;
        const auto *read_node = graph.getNode(read_name);
        const auto *read_prim = read_node ? dynamic_cast<const Primitive *>(read_node->stage.get()) : nullptr;
        const auto *read_op = read_prim ? std::get_if<Primitive::ResidualRead>(&read_prim->getParams().operation) : nullptr;
        if (!read_op) return false;

        std::string norm_name, up_name, act_name, down_name, inj_name;
        const Primitive *norm_prim = nullptr;
        const GEMMStage *up_stage = nullptr;
        const Primitive *act_prim = nullptr;
        const GEMMStage *down_stage = nullptr;
        for (const auto &dep : read_node->dependencies)
        {
            const auto *node = graph.getNode(dep);
            if (!node) continue;
            if (const auto *prim = dynamic_cast<const Primitive *>(node->stage.get()))
            {
                if (const auto *n = std::get_if<Primitive::BranchRMSNorm>(&prim->getParams().operation);
                    n && n->output.tensor == read_op->normalized.tensor &&
                    n->output.buffer == read_op->normalized.buffer)
                {
                    if (norm_prim) return false;
                    norm_prim = prim;
                    norm_name = dep;
                }
            }
            if (const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get());
                gemm && gemm->getParams().C == read_op->gateLogits.tensor)
            {
                if (up_stage) return false;
                up_stage = gemm;
                up_name = dep;
            }
        }
        if (!norm_prim || !up_stage) return false;
        const auto *up_node = graph.getNode(up_name);
        for (const auto &dep : up_node->dependencies)
        {
            const auto *node = graph.getNode(dep);
            if (!node) continue;
            if (const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get());
                gemm && gemm->getParams().C == up_stage->getParams().A)
            {
                if (down_stage || act_prim) return false;
                down_stage = gemm;
                down_name = dep;
            }
            else if (const auto *prim = dynamic_cast<const Primitive *>(node->stage.get()))
            {
                if (const auto *rd = std::get_if<Primitive::ResidualDown>(&prim->getParams().operation);
                    rd && rd->output.tensor == up_stage->getParams().A)
                {
                    if (down_stage || act_prim) return false;
                    act_prim = prim;
                    act_name = dep;
                }
            }
        }
        if (act_prim)
        {
            const auto &rd = std::get<Primitive::ResidualDown>(act_prim->getParams().operation);
            const auto *act_node = graph.getNode(act_name);
            for (const auto &dep : act_node->dependencies)
            {
                const auto *node = graph.getNode(dep);
                const auto *gemm = node ? dynamic_cast<const GEMMStage *>(node->stage.get()) : nullptr;
                if (gemm && gemm->getParams().C == rd.input.tensor)
                {
                    if (down_stage) return false;
                    down_stage = gemm;
                    down_name = dep;
                }
            }
        }
        if (!down_stage) return false;

        const auto &dp = down_stage->getParams();
        const auto &up_p = up_stage->getParams();
        if (dp.force_decode_equivalent_verifier_prefill || up_p.force_decode_equivalent_verifier_prefill ||
            dp.request_rows || up_p.request_rows ||
            dp.hc_short_k_read || up_p.hc_short_k_read ||
            dp.gated_norm || up_p.gated_norm)
            return false;

        const auto &norm_op = std::get<Primitive::BranchRMSNorm>(norm_prim->getParams().operation);
        for (const auto &name : graph.getExecutionOrder())
        {
            const auto *node = graph.getNode(name);
            const auto *gemm = node ? dynamic_cast<const GEMMStage *>(node->stage.get()) : nullptr;
            if (!gemm || gemm == down_stage || gemm == up_stage) continue;
            const auto &gp = gemm->getParams();
            if (gp.A == norm_op.output.tensor && gp.n == 4 && gp.k == 4 * norm_op.hidden &&
                std::find(node->dependencies.begin(), node->dependencies.end(), norm_name) != node->dependencies.end())
            {
                if (!inj_name.empty()) return false;
                inj_name = name;
            }
        }
        out = {previous_write, norm_name, down_name, act_name, up_name, read_name, inj_name};
        return true;
    }
} // namespace

bool lowerRetainedROCmPrefillQSA(
    ComputeGraph &graph,
    const std::string &layerPrefix,
    const std::string &previousInputBoundary,
    bool terminalRowOnly,
    bool *terminalRowOnlyApplied,
    bool reserveCoresidency)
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

    if (!qkv_stage || !split_stage || !rope_stage || !replay_stage || !kva_stage || !key_stage)
    {
        LOG_DEBUG("[RetainedROCmPrefillQSA] " << layerPrefix << " missing stage");
        return false;
    }

    const auto &qkv = qkv_stage->getParams();
    const auto &sp = split_stage->getParams();
    const auto &rp = rope_stage->getParams();
    const auto &rprep = replay_stage->getParams();
    const auto *prep = std::get_if<QwenSparseAttentionStage::PrepareReplay>(&rprep.operation);
    const auto &kva = kva_stage->getParams();
    const auto &kp = key_stage->getParams();

    const int M = qkv.m;
    const int H = qkv.k;
    if (!qkv.device_id.is_rocm() || M <= 1 || H <= 0 || (H % 64) != 0 ||
        qkv.projection_set != AttentionProjectionSet::QueryKeyValue ||
        qkv.bias_q || qkv.bias_k || qkv.bias_v ||
        !qkv.prepared_store || !qkv.prepared_ref_q || !qkv.prepared_ref_k || !qkv.prepared_ref_v ||
        !qkv.input || !qkv.input_buffer_id || !qkv.output_k || !qkv.output_k_buffer_id ||
        !qkv.output_v || !qkv.output_v_buffer_id ||
        sp.seq_len != M || sp.head_dim != kHeadDim || sp.n_heads <= 0 ||
        qkv.n_q != sp.n_heads * 2 * kHeadDim ||
        !sp.output_q || !sp.output_q_buffer_id || !sp.output_gate || !sp.output_gate_buffer_id ||
        rp.Q_out || rp.K_out || rp.operand_set != RoPEOperandSet::QueryAndOptionalKey ||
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
        !kva.kv_cache->mutableDeviceCachedTokenCountPtr(kva.layer_idx, kva.seq_idx) ||
        kp.m != M || kp.n != 128 || kp.k != H || kp.bias || kp.bias_tensor ||
        kp.quantized_operand_precision != QuantizedActivationOperandPrecision::SingleQ8 ||
        !kp.prepared_store || !kp.prepared_ref || !kp.C || !kp.c_buffer_id || kp.A != qkv.input)
    {
        LOG_DEBUG("[RetainedROCmPrefillQSA] " << layerPrefix << " param guard skipped lowering");
        return false;
    }

    if (query_stage)
    {
        const auto &qp = query_stage->getParams();
        if (qp.m != M || qp.n != 512 || qp.k != H || qp.bias || qp.bias_tensor ||
            qp.quantized_operand_precision != QuantizedActivationOperandPrecision::SingleQ8 ||
            !qp.prepared_store || !qp.prepared_ref || !qp.C || !qp.c_buffer_id || qp.A != qkv.input)
            return false;
    }

    // Locate the HC ResidualRead feeding qkv_proj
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

    PrefillQSAHCReadRegion region;
    if (!discoverPrefillQSAHCReadRegion(graph, previousInputBoundary, read_name, region))
        return false;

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

    std::optional<Primitive::ResidualDown> hc_act_op;
    if (!region.activation.empty())
    {
        const auto *act_node = graph.getNode(region.activation);
        const auto *act_stage = act_node ? dynamic_cast<const Primitive *>(act_node->stage.get()) : nullptr;
        const auto *rd = act_stage ? std::get_if<Primitive::ResidualDown>(&act_stage->getParams().operation) : nullptr;
        if (!rd || rd->lowRank != dp.n || rd->input.byteOffset != 0 || rd->output.byteOffset != 0)
            return false;
        hc_act_op = *rd;
    }

    const bool two_term_up =
        (up.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8 &&
         up.hc_residual_down.has_value());
    const bool activation_up = (!up.hc_residual_down.has_value() && hc_act_op.has_value());
    if (norm_stage->getParams().rows.capacity != M ||
        dp.quantized_operand_precision != QuantizedActivationOperandPrecision::SingleQ8 ||
        (!two_term_up && !activation_up) ||
        dp.m != M || up.m != M || dp.n <= 0 || (dp.n % 32) != 0 ||
        dp.k != 4 * H || up.n != 4 * H || up.k != dp.n ||
        !dp.C || !dp.c_buffer_id || !up.C || !up.c_buffer_id)
        return false;

    // Validate all weights (ALL 18 codebooks + BF16/FP16/FP32)
    const DeviceId dev = qkv.device_id;
    const bool ok_down = isEngineSupported(dp.prepared_store, dp.prepared_ref, std::nullopt, dp.B, dev, dp.n, 4 * H, true);
    const bool ok_up = isEngineSupported(up.prepared_store, up.prepared_ref, std::nullopt, up.B, dev, 4 * H, dp.n, true);
    const bool ok_q = isEngineSupported(qkv.prepared_store, qkv.prepared_ref_q, qkv.original_output_slice_q, qkv.wq, dev, qkv.n_q, H, true);
    const bool ok_k = isEngineSupported(qkv.prepared_store, qkv.prepared_ref_k, qkv.original_output_slice_k, qkv.wk, dev, qkv.n_k, H, true);
    const bool ok_v = isEngineSupported(qkv.prepared_store, qkv.prepared_ref_v, qkv.original_output_slice_v, qkv.wv, dev, qkv.n_v, H, true);
    const bool ok_key = isEngineSupported(kp.prepared_store, kp.prepared_ref, std::nullopt, kp.B, dev, 128, H, true);
    if (!ok_down || !ok_up || !ok_q || !ok_k || !ok_v || !ok_key)
    {
        LOG_DEBUG("[RetainedROCmPrefillQSA] " << layerPrefix << " engine guard skipped lowering");
        return false;
    }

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

    // Enable K4a Direct-to-FP16 KV staging (36 -> 6 GiB) iff kv_append consumes qkv's local K/V
    // directly, Wk/Wv are NativeQuantised (floating shard requires FP32 K/V fallback when Overlay B
    // cannot stage large M), and no external node outside this lowered region consumes K_PROJ/V_PROJ.
    const bool kv_is_floating =
        (qkv.wk && (qkv.wk->native_type() == TensorType::BF16 || qkv.wk->native_type() == TensorType::FP16 || qkv.wk->native_type() == TensorType::FP32)) ||
        (qkv.wv && (qkv.wv->native_type() == TensorType::BF16 || qkv.wv->native_type() == TensorType::FP16 || qkv.wv->native_type() == TensorType::FP32));
    bool direct_fp16_kv_only = !kv_is_floating &&
                               (kva.K == qkv.output_k && kva.V == qkv.output_v &&
                                (!rp.K || rp.K == qkv.output_k));
    if (direct_fp16_kv_only)
    {
        std::vector<std::string> member_names;
        if (!region.previous_write.empty()) member_names.push_back(region.previous_write);
        member_names.push_back(region.branch_norm);
        member_names.push_back(region.down);
        if (!region.activation.empty()) member_names.push_back(region.activation);
        member_names.push_back(region.up);
        member_names.push_back(region.read);
        if (!region.injection.empty()) member_names.push_back(region.injection);
        member_names.push_back(qkv_name);
        member_names.push_back(split_name);
        if (q_norm_stage) member_names.push_back(q_norm_name);
        if (k_norm_stage) member_names.push_back(k_norm_name);
        member_names.push_back(rope_name);
        member_names.push_back(replay_name);
        member_names.push_back(key_proj_name);
        if (query_stage) member_names.push_back(query_proj_name);
        member_names.push_back(kv_append_name);

        const auto isMember = [&](const std::string &nm) {
            return std::find(member_names.begin(), member_names.end(), nm) != member_names.end();
        };
        const BufferId k_buf = *qkv.output_k_buffer_id;
        const BufferId v_buf = *qkv.output_v_buffer_id;
        bool seen_region = false;
        bool k_live = true;
        bool v_live = true;
        for (const auto &node_name : graph.getExecutionOrder())
        {
            if (isMember(node_name))
            {
                seen_region = true;
                continue;
            }
            if (!seen_region || (!k_live && !v_live)) continue;
            const auto *node = graph.getNode(node_name);
            if (!node || !node->stage) continue;
            const auto contract = node->stage->bufferContract();
            auto containsBuf = [](const auto &views, BufferId id) {
                return std::any_of(views.begin(), views.end(), [&](const auto &view) {
                    return view.id == id;
                });
            };
            const bool reads_k = containsBuf(contract.inputs, k_buf) || containsBuf(contract.inouts, k_buf);
            const bool reads_v = containsBuf(contract.inputs, v_buf) || containsBuf(contract.inouts, v_buf);
            if ((k_live && reads_k) || (v_live && reads_v))
            {
                direct_fp16_kv_only = false;
                break;
            }
            if (containsBuf(contract.outputs, k_buf)) k_live = false;
            if (containsBuf(contract.outputs, v_buf)) v_live = false;
        }
    }

    // Enable exact 4-token linear commutation pre-pooling for floating qsa_key iff
    // qsa_indexer is an ordinary FP32 single-request stage without RetainCandidates
    // and no external stage other than qsa_indexer / qsa_commit_partial reads rawKey.
    const std::string indexer_name = layerPrefix + "qsa_indexer";
    const std::string commit_name = layerPrefix + "qsa_commit_partial";
    const std::string retain_name = layerPrefix + "qsa_retain_candidates";
    auto *indexer_node_mut = graph.getNode(indexer_name);
    auto *indexer_stage_mut = indexer_node_mut
        ? dynamic_cast<QwenSparseAttentionStage *>(indexer_node_mut->stage.get())
        : nullptr;
    const bool key_is_floating = kp.B != nullptr &&
        (kp.B->native_type() == TensorType::BF16 ||
         kp.B->native_type() == TensorType::FP16 ||
         kp.B->native_type() == TensorType::FP32);
    bool prepool_qsa_keys = false;
    if (key_is_floating && indexer_stage_mut != nullptr && !graph.getNode(retain_name))
    {
        const auto *idx_op = std::get_if<QwenSparseAttentionStage::Indexer>(
            &indexer_stage_mut->getParams().operation);
        if (idx_op && !idx_op->transactionPrior.has_value() &&
            idx_op->representation == qwen4exp::QwenSparseScalar::FP32 &&
            idx_op->rawKey.tensor == kp.C && idx_op->rawKey.buffer == *kp.c_buffer_id &&
            idx_op->rawKey.byteOffset == 0)
        {
            prepool_qsa_keys = true;
            const BufferId raw_key_buf = *kp.c_buffer_id;
            bool seen_key_proj = false;
            for (const auto &node_name : graph.getExecutionOrder())
            {
                if (node_name == key_proj_name) { seen_key_proj = true; continue; }
                if (!seen_key_proj) continue;
                if (node_name == indexer_name || node_name == commit_name) continue;
                const auto *node = graph.getNode(node_name);
                if (!node || !node->stage) continue;
                const auto contract = node->stage->bufferContract();
                auto containsBuf = [](const auto &views, BufferId id) {
                    return std::any_of(views.begin(), views.end(), [&](const auto &view) {
                        return view.id == id;
                    });
                };
                if (containsBuf(contract.inputs, raw_key_buf) || containsBuf(contract.inouts, raw_key_buf))
                {
                    prepool_qsa_keys = false;
                    break;
                }
                if (containsBuf(contract.outputs, raw_key_buf))
                    break;
            }
        }
    }

    // Pre-check Post-Attention lowering eligibility + Track 31B terminal-row-only lightcone qualification
    // BEFORE lowering Pre-Attention so Pre, Indexer, Attention, Post, and wo_allreduce commit atomically!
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
            wp.quantized_operand_precision == QuantizedActivationOperandPrecision::SingleQ8 &&
            !wp.bias && !wp.bias_tensor && wp.alpha == 1.0f && wp.beta == 0.0f &&
            wp.prepared_store && wp.prepared_ref && wp.C && wp.c_buffer_id &&
            isEngineSupported(wp.prepared_store, wp.prepared_ref, std::nullopt, wp.B, dev, H, gp.feature_dim, true));
    }

    const std::string attention_name = layerPrefix + "attention";
    const std::string wo_allreduce_name = layerPrefix + "wo_allreduce";
    const std::string trim_attn_name = layerPrefix + "trim_attn_stage";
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
            attn_op->arithmetic == qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals &&
            !attn_op->native.keyPolicy.transformsOnRead() &&
            attn_op->native.cache.k_precision() == ActivationPrecision::FP16 &&
            attn_op->native.cache.v_precision() == ActivationPrecision::FP16 &&
            attn_op->queryHeads > 0 && ar_ok)
        {
            use_terminal_row_only = true;
        }
    }

    if (kva.kv_cache->k_precision() == ActivationPrecision::Q8_1)
    {
        kva.kv_cache->configureQ81KeyCachePolicy({
            .encoding = rp.skip_k
                            ? attention::AttentionKeyCacheEncoding::PreRotaryDeviceTransform
                            : attention::AttentionKeyCacheEncoding::PostRotary,
            .rope_theta = rp.theta_base,
            .partial_rotary_factor = rp.partial_rotary_factor,
        });
    }

    // Lower Pre-Attention megakernel (15 stages -> 1 persistent cooperative megakernel!)
    PrefillQSAPreDecl pre_decl{
        .device = dev,
        .terminal_name = kv_append_name,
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
        .split = sp,
        .q_norm = q_norm_stage ? std::optional{q_norm_stage->getParams()} : std::nullopt,
        .k_norm = k_norm_stage ? std::optional{k_norm_stage->getParams()} : std::nullopt,
        .rope = rp,
        .replay_stage = rprep,
        .kv_append = kva,
        .key_proj = kp,
        .query_proj = query_stage ? std::optional{query_stage->getParams()} : std::nullopt,
        .direct_fp16_kv_only = direct_fp16_kv_only,
        .prepool_qsa_keys = prepool_qsa_keys,
        .terminal_row_only = use_terminal_row_only,
        .reserve_coresidency = reserveCoresidency,
    };

    const auto post_live_rows_input = pre_decl.hc_rows.liveRows;
    const std::int32_t *post_live_rows_fallback = kva.request_sequence_lengths_device;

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
        members.push_back(composer.ref(split_name));
        if (q_norm_stage) members.push_back(composer.ref(q_norm_name));
        if (k_norm_stage) members.push_back(composer.ref(k_norm_name));
        members.push_back(composer.ref(rope_name));
        members.push_back(composer.ref(replay_name));
        members.push_back(composer.ref(key_proj_name));
        if (query_stage) members.push_back(composer.ref(query_proj_name));
        GraphNodeRef pre_terminal = composer.ref(kv_append_name);
        members.push_back(pre_terminal);
        try
        {
            (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                .members = std::move(members),
                .terminal = pre_terminal,
                .replacement = std::make_unique<RetainedROCmPrefillQSAPreStage>(std::move(pre_decl)),
                .capture_policy = graph.defaultLocalRegionCapturePolicy(),
            });
            if (prepool_qsa_keys && indexer_stage_mut)
                indexer_stage_mut->enablePrepooledRawKeys();
            pre_lowered = true;
        }
        catch (const std::exception &e)
        {
            LOG_WARN("[RetainedROCmPrefillQSA] " << layerPrefix << " pre lowering exception: " << e.what());
            return false;
        }
    }

    // Lower Post-Attention megakernel (attn_output_gate + wo_proj -> 1 persistent cooperative megakernel!)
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
            .reserve_coresidency = reserveCoresidency,
        };
        GraphComposer composer(graph);
        GraphNodeRef post_terminal = composer.ref(wo_name);
        std::vector<GraphNodeRef> post_members{composer.ref(gate_name), post_terminal};
        try
        {
            (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                .members = std::move(post_members),
                .terminal = post_terminal,
                .replacement = std::make_unique<RetainedROCmPrefillQSAPostStage>(std::move(post_decl)),
                .capture_policy = graph.defaultLocalRegionCapturePolicy(),
            });
            post_lowered = true;
        }
        catch (...)
        {
            if (use_terminal_row_only)
                throw std::logic_error("[RetainedROCmPrefillQSA] Track 31B terminal-row-only post lowering failed after pre commit");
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

bool lowerRetainedROCmPrefillPLE(
    ComputeGraph &graph,
    const std::string &plePrefix,
    bool reserveCoresidency)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const std::string hash_name = plePrefix + "hash";
    const std::string key_name = plePrefix + "key";
    const std::string val_name = plePrefix + "value";
    const std::string key_norm_name = plePrefix + "key_norm";
    const std::string query_norm_name = plePrefix + "query_norm";
    const std::string gate_name = plePrefix + "gate";
    const std::string conv_norm_name = plePrefix + "conv_norm";
    const std::string conv_name = plePrefix + "convolution";

    auto getStage = [&](const std::string &n) -> const IComputeStage * {
        const auto *node = graph.getNode(n);
        return node ? node->stage.get() : nullptr;
    };
    const auto *key_st = dynamic_cast<const GEMMStage *>(getStage(key_name));
    const auto *val_st = dynamic_cast<const GEMMStage *>(getStage(val_name));
    const auto *kn_st = dynamic_cast<const Primitive *>(getStage(key_norm_name));
    const auto *qn_st = dynamic_cast<const Primitive *>(getStage(query_norm_name));
    const auto *gate_st = dynamic_cast<const Primitive *>(getStage(gate_name));
    const auto *cn_st = dynamic_cast<const Primitive *>(getStage(conv_norm_name));
    const auto *conv_st = dynamic_cast<const Primitive *>(getStage(conv_name));
    if (!key_st || !val_st || !kn_st || !qn_st || !gate_st || !cn_st || !conv_st)
        return false;

    const auto &kp = key_st->getParams();
    const auto &vp = val_st->getParams();
    const auto *kn_op = std::get_if<Primitive::BranchRMSNorm>(&kn_st->getParams().operation);
    const auto *qn_op = std::get_if<Primitive::BranchRMSNorm>(&qn_st->getParams().operation);
    const auto *gate_op = std::get_if<Primitive::PLEGate>(&gate_st->getParams().operation);
    const auto *cn_op = std::get_if<Primitive::BranchRMSNorm>(&cn_st->getParams().operation);
    const auto *conv_op = std::get_if<Primitive::PLEConv>(&conv_st->getParams().operation);
    if (!kn_op || !qn_op || !gate_op || !cn_op || !conv_op)
        return false;

    const DeviceId dev = kp.device_id;
    const int M = kp.m;
    const int H = kp.k;
    if (!dev.is_rocm() || M <= 1 || H <= 0 || (H % 64) != 0 ||
        kp.n != 4 * H || vp.m != M || vp.n != H || vp.k != H ||
        kp.A != vp.A || !kp.a_buffer_id || !vp.a_buffer_id || *kp.a_buffer_id != *vp.a_buffer_id ||
        !kp.c_buffer_id || !vp.c_buffer_id ||
        !kp.prepared_store || !kp.prepared_ref || !vp.prepared_store || !vp.prepared_ref ||
        kp.force_decode_equivalent_verifier_prefill || vp.force_decode_equivalent_verifier_prefill ||
        kp.bias || kp.bias_tensor || vp.bias || vp.bias_tensor ||
        kp.alpha != 1.0f || kp.beta != 0.0f || vp.alpha != 1.0f || vp.beta != 0.0f ||
        kn_op->hidden != H || qn_op->hidden != H || gate_op->hidden != H ||
        cn_op->hidden != H || conv_op->channels != 4 * H ||
        kn_op->epsilon != qn_op->epsilon || kn_op->epsilon != cn_op->epsilon ||
        conv_op->residual.tensor != conv_op->output.tensor ||
        conv_op->residual.buffer != conv_op->output.buffer ||
        conv_op->residual.byteOffset != conv_op->output.byteOffset ||
        qn_op->input.tensor != conv_op->residual.tensor ||
        qn_op->input.buffer != conv_op->residual.buffer ||
        !isEngineSupported(kp.prepared_store, kp.prepared_ref, std::nullopt, kp.B, dev, 4 * H, H, true) ||
        !isEngineSupported(vp.prepared_store, vp.prepared_ref, std::nullopt, vp.B, dev, H, H, true))
        return false;

    std::optional<Qwen4ExpIntBinding> ngram_ids;
    if (const auto *hash_st = dynamic_cast<const Primitive *>(getStage(hash_name)))
    {
        if (const auto *hash_op = std::get_if<Primitive::NgramHash>(&hash_st->getParams().operation))
            ngram_ids = hash_op->outputWords;
    }

    PrefillPLEDecl decl{
        .device = dev,
        .terminal_name = conv_name,
        .row_capacity = M,
        .hidden = H,
        .eps = kn_op->epsilon,
        .rows = conv_st->getParams().rows,
        .ngram_ids = ngram_ids,
        .key_proj = kp,
        .value_proj = vp,
        .key_norm = *kn_op,
        .query_norm = *qn_op,
        .gate = *gate_op,
        .conv_norm = *cn_op,
        .conv = *conv_op,
        .reserve_coresidency = reserveCoresidency,
    };

    GraphComposer composer(graph);
    GraphNodeRef terminal = composer.ref(conv_name);
    std::vector<GraphNodeRef> members{
        composer.ref(key_name),
        composer.ref(val_name),
        composer.ref(key_norm_name),
        composer.ref(query_norm_name),
        composer.ref(gate_name),
        composer.ref(conv_norm_name),
        terminal,
    };
    try
    {
        (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
            .members = std::move(members),
            .terminal = terminal,
            .replacement = std::make_unique<RetainedROCmPrefillPLEStage>(std::move(decl)),
            .capture_policy = graph.defaultLocalRegionCapturePolicy(),
        });
        return true;
    }
    catch (const std::exception &e)
    {
        LOG_WARN("[RetainedROCmPrefillPLE] " << plePrefix << " lowering exception: " << e.what());
        return false;
    }
}
} // namespace llaminar2
#else
namespace llaminar2
{
bool lowerRetainedROCmPrefillQSA(ComputeGraph &, const std::string &, const std::string &, bool, bool *applied, bool)
{
    if (applied) *applied = false;
    return false;
}
bool lowerRetainedROCmPrefillPLE(ComputeGraph &, const std::string &, bool)
{
    return false;
}
} // namespace llaminar2
#endif
