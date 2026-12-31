/**
 * @file RetainedCUDAGroupedVerifierQSAStage.cpp
 * @brief Persistent cooperative per-layer CUDA M = 1..16 Grouped Verifier QSA Pre & Post stages.
 *
 * Pre-Attention absorbs optional previous HC ResidualWrite, BranchRMSNorm, optional HC injection,
 * HC down, HC up, ResidualRead, Fused QKV, q_gate_split, q_norm, k_norm, RoPE,
 * qsa_prepare_replay, optional qsa_snapshot_prior (verbatim in Phase 0 before KV append!),
 * qsa_key_proj, optional qsa_query_proj, and kv_append into ONE resident cooperative megakernel.
 *
 * Post-Attention absorbs SelectedAttention (launching cudaQwenSparseFP16TilesOnly),
 * attn_output_gate, and wo_proj into ONE stage around the standalone qsa_indexer and
 * qsa_retain_candidates (which remains separate for MTPSpecStatePublisher).
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAGroupedVerifierQSAStage.h"

#ifdef HAVE_CUDA
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/AttentionOutputGateStage.h"
#include "execution/compute_stages/stages/FusedQKVGEMMStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/compute_stages/stages/QGateSplitStage.h"
#include "execution/compute_stages/stages/QKNormStage.h"
#include "execution/compute_stages/stages/RoPEStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/compute_stages/stages/qwen4exp/QwenSparseAttentionStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/IKVCache.h"
#include "kernels/cuda/attention/CUDAQwenSparseAttention.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillHostPolicy.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <cuda_runtime_api.h>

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
    namespace native = cuda::grouped_verifier_qsa;
    constexpr const char *kPreScratchBank = "qfn_cuda_megakernel_scratch";
    constexpr const char *kPostScratchBank = "qfn_cuda_megakernel_scratch";
    constexpr int kHeadDim = 256;

    void require(bool condition, const char *message)
    {
        if (!condition)
            throw std::invalid_argument(message);
    }

    bool isSupportedCodebook(int cb) noexcept
    {
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 24 || cb == 25 || cb == 26;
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
                    "RetainedCUDAGroupedVerifierQSA live_rows native input owner mismatch");
                return native_in->data;
            }
            if (const auto *arena_in = std::get_if<Qwen4ExpIntBinding>(&input->value))
            {
                require(arena_in->tensor != nullptr, "RetainedCUDAGroupedVerifierQSA live_rows arena tensor missing");
                const auto *base = static_cast<const std::uint8_t *>(arena_in->tensor->gpu_data_ptr());
                require(base != nullptr, "RetainedCUDAGroupedVerifierQSA live_rows arena tensor not device-resident");
                return reinterpret_cast<const std::int32_t *>(base + arena_in->byteOffset);
            }
        }
        return fallback_device_ptr;
    }

    bool bindVerifierProjection(
        ITensorGemm *engine,
        float *output,
        int n,
        int k,
        int sm_count,
        native::VerifierProjection &proj,
        const std::optional<OriginalOutputSlice> &slice = std::nullopt)
    {
        proj = {};
        if (!engine) return false;
        DeviceNativeQuantisedMatrixDesc desc{};
        if (engine->exportNativeQuantisedMatrixDesc(desc) &&
            desc.valid() && desc.n == n && desc.k == k &&
            isSupportedCodebook(desc.codebook_id) &&
            desc.source_identity_present)
        {
            const std::uint8_t policy_cb = slice ? slice->sourceIdentity().codebook_id : desc.source_codebook_id;
            const int policy_n = slice ? slice->policyColumns() : n;
            int ordered = 0, partitions = 0;
            if (!cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                    policy_cb, policy_n, k, sm_count, &ordered, &partitions) ||
                partitions <= 0 || partitions > k / 32 || (!ordered && partitions != 1))
                return false;
            proj.encoding = native::WeightEncoding::NativeQuantised;
            proj.weights = desc;
            proj.output = output;
            proj.k_partitions = partitions;
            proj.blocks_per_partition = (k / 32 + partitions - 1) / partitions;
            proj.ordered_kpar = (ordered != 0);
            return true;
        }
        ContiguousFloatingPointWeightDescriptor fdesc{};
        if (engine->exportContiguousFloatingPointWeights(fdesc) &&
            fdesc.valid() && fdesc.n == n && fdesc.k == k)
        {
            if (fdesc.type == TensorType::FP16) proj.encoding = native::WeightEncoding::FP16;
            else if (fdesc.type == TensorType::BF16) proj.encoding = native::WeightEncoding::BF16;
            else if (fdesc.type == TensorType::FP32) proj.encoding = native::WeightEncoding::FP32;
            else return false;
            proj.floating_weights = fdesc.data;
            proj.float_n = n;
            proj.float_k = k;
            proj.output = output;
            proj.k_partitions = 1;
            proj.blocks_per_partition = 1;
            proj.ordered_kpar = false;
            return true;
        }
        return false;
    }

    bool exportFloatOperand(
        ITensorGemm *engine,
        int n,
        int k,
        native::PrefillMatrixOperand &out)
    {
        if (!engine) return false;
        ContiguousFloatingPointWeightDescriptor fdesc{};
        if (!engine->exportContiguousFloatingPointWeights(fdesc) ||
            !fdesc.valid() || fdesc.n != n || fdesc.k != k)
            return false;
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
        if (slice) eng = slice->retainedEngine();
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

    struct VerifierQSAPreDecl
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
        std::optional<QwenSparseAttentionStage::SnapshotPrior> snapshot_prior;
        std::optional<KVCacheAppendStage::Params> kv_append;
        std::optional<GEMMStage::Params> key_proj;
        std::optional<GEMMStage::Params> query_proj;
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

    class RetainedCUDAGroupedVerifierQSAPreStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        explicit RetainedCUDAGroupedVerifierQSAPreStage(VerifierQSAPreDecl decl)
            : IComputeStage(decl.device), decl_(std::move(decl))
        {
            const std::size_t uM = static_cast<std::size_t>(decl_.row_capacity);
            const std::size_t uH = static_cast<std::size_t>(decl_.hidden);
            const std::size_t uR = static_cast<std::size_t>(decl_.low_rank);
            const std::size_t q_elems = static_cast<std::size_t>(decl_.local_q_heads) * kHeadDim;
            const std::size_t kv_elems = static_cast<std::size_t>(decl_.local_kv_heads) * kHeadDim;

            auto addIn = [&](TensorBase *t, BufferId id, std::size_t off, std::size_t bytes) {
                require(t != nullptr, "RetainedCUDAGroupedVerifierQSAPre input tensor missing");
                inputs_.push_back({t, id, off, bytes, {}});
            };
            auto addOut = [&](TensorBase *t, BufferId id, std::size_t off, std::size_t bytes) {
                require(t != nullptr, "RetainedCUDAGroupedVerifierQSAPre output tensor missing");
                outputs_.push_back({t, id, off, bytes, {}});
            };

            if (decl_.prev_write)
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
            if (decl_.snapshot_prior)
            {
                idx_accepted_partial_ = inputs_.size();
                addIn(decl_.snapshot_prior->acceptedPartial.tensor, decl_.snapshot_prior->acceptedPartial.buffer,
                    decl_.snapshot_prior->acceptedPartial.byteOffset, 4u * 128u * sizeof(float));
            }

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
            if (decl_.key_proj)
            {
                idx_key_ = outputs_.size();
                addOut(dynamic_cast<TensorBase *>(decl_.key_proj->C), *decl_.key_proj->c_buffer_id, 0, uM * 128u * sizeof(float));
            }
            if (decl_.query_proj)
            {
                idx_query_ = outputs_.size();
                addOut(dynamic_cast<TensorBase *>(decl_.query_proj->C), *decl_.query_proj->c_buffer_id, 0, uM * 512u * sizeof(float));
            }
            if (decl_.snapshot_prior)
            {
                idx_tx_prior_ = outputs_.size();
                addOut(decl_.snapshot_prior->output.storage.tensor, decl_.snapshot_prior->output.storage.buffer,
                    decl_.snapshot_prior->output.storage.byteOffset, sizeof(llaminar2::qwen4exp::QwenSparseTransactionPrior));
                idx_prior_traffic_ = outputs_.size();
                addOut(decl_.snapshot_prior->traffic.tensor, decl_.snapshot_prior->traffic.buffer,
                    decl_.snapshot_prior->traffic.byteOffset, sizeof(llaminar2::qwen4exp::QwenSparsePriorTraffic));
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
                throw std::invalid_argument("RetainedCUDAGroupedVerifierQSAPre dynamic position_ids length mismatch");
            if (admission_ && admission_->invocation.position_ids_device != position_ids_device)
                throw std::logic_error("RetainedCUDAGroupedVerifierQSAPre position_ids pointer mutated after capture");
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
            if (decl_.key_proj)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.key_proj->B), decl_.key_proj->prepared_store, *decl_.key_proj->prepared_ref);
            if (decl_.query_proj)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.query_proj->B), decl_.query_proj->prepared_store, *decl_.query_proj->prepared_ref);
            return c;
        }

        StageBufferRequirements getBufferRequirements() const override { return {}; }

        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override
        {
            WorkspaceRequirements req;
            const std::size_t bytes = native::groupedVerifierQSAPreScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank);
            req.buffers.emplace_back(kPreScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            if (admission_ && workspace_ != workspace)
                throw std::logic_error("RetainedCUDAGroupedVerifierQSAPre workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            if (admission_)
                throw std::logic_error("RetainedCUDAGroupedVerifierQSAPre must retire before workspace unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2 && !isGraphCaptureActive(),
                "RetainedCUDAGroupedVerifierQSAPre requires valid context, workspace, and cold stream");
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

            const std::size_t scratch_bytes = native::groupedVerifierQSAPreScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank);
            scratch_ = workspace_->retainBuffer(kPreScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedCUDAGroupedVerifierQSAPre failed to retain scratch");

            const auto &hw = cudaHardwareMetadata().at(device().ordinal);
            auto inPtr = [&](std::size_t idx) -> const void * {
                return static_cast<const std::uint8_t *>(inputs_[idx].tensor->gpu_data_ptr()) + inputs_[idx].offset;
            };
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
            bool kv_is_q8_1 = false;
            kv_hadamard::KVHadamardBasis kv_k_hadamard_basis = kv_hadamard::KVHadamardBasis::None;
            kv_hadamard::KVHadamardBasis kv_v_hadamard_basis = kv_hadamard::KVHadamardBasis::None;
            int *ring_head = nullptr;
            int *cached_tokens = nullptr;
            int kv_token_capacity = 0;
            const std::int32_t *kv_live_rows_fallback = nullptr;
            if (decl_.kv_append)
            {
                const auto &kva = *decl_.kv_append;
                kv_live_rows_fallback = kva.request_sequence_lengths_device;
                const attention::AttentionKeyCachePolicy kv_key_policy{
                    .encoding = decl_.rope.skip_k
                                    ? attention::AttentionKeyCacheEncoding::PreRotaryDeviceTransform
                                    : attention::AttentionKeyCacheEncoding::PostRotary,
                    .rope_theta = decl_.rope.theta_base,
                    .partial_rotary_factor = decl_.rope.partial_rotary_factor,
                };
                if (kva.kv_cache->k_precision() == ActivationPrecision::Q8_1)
                    kva.kv_cache->configureQ81KeyCachePolicy(kv_key_policy);
                if (decl_.replay_stage)
                {
                    const auto *row_params_ptr = static_cast<const attention::AttentionDeviceParams *>(outPtr(idx_row_params_));
                    const auto kv_view = kva.kv_cache->acquireSparseAttentionNativeView(
                        kva.layer_idx, kva.seq_idx, row_params_ptr, kv_key_policy, stream);
                    kv_is_q8_1 = (kv_view.keys.codec == TensorType::Q8_1 && kv_view.values.codec == TensorType::Q8_1);
                    require(((kv_view.keys.codec == TensorType::FP16 && kv_view.values.codec == TensorType::FP16) || kv_is_q8_1) &&
                            kv_view.keys.data && kv_view.values.data &&
                            kv_view.keys.token_stride_bytes == kv_view.values.token_stride_bytes &&
                            kv_view.keys.head_stride_bytes == kv_view.values.head_stride_bytes,
                        "RetainedCUDAGroupedVerifierQSAPre requires native FP16 or Q8_1 ring KV banks");
                    kv_keys_data = const_cast<void *>(kv_view.keys.data);
                    kv_values_data = const_cast<void *>(kv_view.values.data);
                    kv_token_stride_bytes = kv_view.keys.token_stride_bytes;
                    kv_head_stride_bytes = kv_view.keys.head_stride_bytes;
                    kv_k_hadamard_basis = kv_view.keys.q81_hadamard_basis;
                    kv_v_hadamard_basis = kv_view.values.q81_hadamard_basis;
                }
                else
                {
                    const auto ring_view = kva.kv_cache->describeDeviceReadStorage({
                        .layer = kva.layer_idx,
                        .first_sequence = kva.seq_idx,
                        .request_count = 1,
                        .kind = IKVCache::DeviceReadStorageKind::NativeRing,
                    });
                    kv_is_q8_1 = ring_view.has_value() && ring_view->type == TensorType::Q8_1;
                    require(ring_view.has_value() && (ring_view->type == TensorType::FP16 || kv_is_q8_1) &&
                            ring_view->key && ring_view->value &&
                            ring_view->columns == static_cast<std::size_t>(kva.kv_cache->local_n_kv_heads()) * kHeadDim,
                        "RetainedCUDAGroupedVerifierQSAPre dense FA requires native FP16 or Q8_1 ring KV storage");
                    kv_keys_data = ring_view->key;
                    kv_values_data = ring_view->value;
                    if (kv_is_q8_1)
                    {
                        constexpr std::size_t kQ81HeadBytes = (kHeadDim / Q8_1Block::BLOCK_SIZE) * sizeof(Q8_1Block);
                        kv_head_stride_bytes = kQ81HeadBytes;
                        kv_token_stride_bytes = static_cast<std::size_t>(kva.kv_cache->local_n_kv_heads()) * kQ81HeadBytes;
                        const auto hpol = kva.kv_cache->q81HadamardPolicy();
                        kv_k_hadamard_basis = hpol.k_basis;
                        kv_v_hadamard_basis = hpol.v_basis;
                    }
                    else
                    {
                        kv_token_stride_bytes = ring_view->columns * sizeof(std::uint16_t);
                        kv_head_stride_bytes = static_cast<std::size_t>(kHeadDim) * sizeof(std::uint16_t);
                    }
                }
                if (kv_is_q8_1)
                    kva.kv_cache->markQ81DataWritten();

                ring_head = kva.kv_cache->mutableDeviceRingHeadPtr(kva.layer_idx, kva.seq_idx);
                cached_tokens = kva.kv_cache->mutableDeviceCachedTokenCountPtr(kva.layer_idx, kva.seq_idx);
                require(ring_head && cached_tokens, "RetainedCUDAGroupedVerifierQSAPre missing canonical KV ring cursors");
                kv_token_capacity = kva.kv_cache->max_seq_len();
            }

            const int H = decl_.hidden;
            const int R = decl_.low_rank;
            native::GroupedVerifierQSAPreInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = resolveLiveRowsDevicePtr(decl_.hc_rows.liveRows, kv_live_rows_fallback, device());
            inv.hidden = H;
            inv.low_rank = R;
            inv.hc_eps = decl_.hc_eps;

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
            inv.normalized_out = static_cast<float *>(decl_.branch_norm.output.tensor->gpu_data_ptr());

            if (decl_.injection)
            {
                auto *eng = decl_.injection->prepared_store->gemmKernel(*decl_.injection->prepared_ref);
                inv.injection_out = static_cast<float *>(decl_.injection->C->gpu_data_ptr());
                if (!exportFloatOperand(eng, 4, 4 * H, inv.hc_injection))
                {
                    inv.hc_injection.encoding = native::WeightEncoding::NativeQuantised;
                    require(bindVerifierProjection(eng, inv.injection_out, 4, 4 * H, hw.sm_count, inv.hc_injection_quant),
                        "RetainedCUDAGroupedVerifierQSAPre unsupported injection encoding");
                }
            }

            require(bindVerifierProjection(decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref),
                                           static_cast<float *>(decl_.hc_down.C->gpu_data_ptr()),
                                           R, 4 * H, hw.sm_count, inv.hc_down),
                "RetainedCUDAGroupedVerifierQSAPre unsupported hc_down encoding");
            inv.activated_down_out = static_cast<float *>(
                decl_.hc_activation
                    ? decl_.hc_activation->output.tensor->gpu_data_ptr()
                    : (decl_.hc_up.hc_residual_down ? decl_.hc_up.hc_residual_down->activated->gpu_data_ptr() : decl_.hc_down.C->gpu_data_ptr()));
            {
                auto *up_eng = decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref);
                if (!(up_eng && up_eng->exportNativeQuantisedMatrixDesc(inv.hc_up_weights) &&
                      inv.hc_up_weights.valid() && inv.hc_up_weights.n == 4 * H && inv.hc_up_weights.k == R &&
                      isSupportedCodebook(inv.hc_up_weights.codebook_id)))
                {
                    inv.hc_up_weights = {};
                    require(exportFloatOperand(up_eng, 4 * H, R, inv.hc_up_float),
                        "RetainedCUDAGroupedVerifierQSAPre unsupported hc_up encoding");
                }
            }
            inv.read_logits_out = static_cast<float *>(decl_.hc_up.C->gpu_data_ptr());
            inv.mixed_out = static_cast<float *>(decl_.read.output.tensor->gpu_data_ptr());

            auto resolveQKVEng = [&](const std::optional<PreparedWeightRef> &ref,
                                     const std::optional<OriginalOutputSlice> &slice) -> ITensorGemm * {
                return slice ? slice->retainedEngine() : decl_.qkv.prepared_store->gemmKernel(*ref);
            };
            // Wq output is written into scratch or Q/fa_gate directly inside the kernel; output ptr is non-null placeholder (Q).
            inv.Q = static_cast<float *>(outPtr(idx_q_));
            inv.fa_gate = static_cast<float *>(outPtr(idx_gate_));
            require(bindVerifierProjection(resolveQKVEng(decl_.qkv.prepared_ref_q, decl_.qkv.original_output_slice_q),
                                           inv.Q, decl_.qkv.n_q, H, hw.sm_count, inv.wq, decl_.qkv.original_output_slice_q) &&
                    bindVerifierProjection(resolveQKVEng(decl_.qkv.prepared_ref_k, decl_.qkv.original_output_slice_k),
                                           static_cast<float *>(outPtr(idx_k_)), decl_.qkv.n_k, H, hw.sm_count, inv.wk, decl_.qkv.original_output_slice_k) &&
                    bindVerifierProjection(resolveQKVEng(decl_.qkv.prepared_ref_v, decl_.qkv.original_output_slice_v),
                                           static_cast<float *>(outPtr(idx_v_)), decl_.qkv.n_v, H, hw.sm_count, inv.wv, decl_.qkv.original_output_slice_v),
                "RetainedCUDAGroupedVerifierQSAPre unsupported QKV encoding");

            if (decl_.key_proj)
            {
                inv.qsa_key_out = static_cast<float *>(outPtr(idx_key_));
                auto *k_eng = decl_.key_proj->prepared_store->gemmKernel(*decl_.key_proj->prepared_ref);
                if (!exportFloatOperand(k_eng, 128, H, inv.qsa_key_float))
                {
                    inv.qsa_key_float = {};
                    require(bindVerifierProjection(k_eng, inv.qsa_key_out, 128, H, hw.sm_count, inv.qsa_key_quant),
                        "RetainedCUDAGroupedVerifierQSAPre unsupported qsa_key encoding");
                }
            }
            if (decl_.query_proj)
            {
                auto *q_eng = decl_.query_proj->prepared_store->gemmKernel(*decl_.query_proj->prepared_ref);
                inv.qsa_query_out = static_cast<float *>(outPtr(idx_query_));
                inv.qsa_query_ranking_only = decl_.query_proj->projection_row_work.has_value();
                if (!exportFloatOperand(q_eng, 512, H, inv.qsa_query_float))
                {
                    inv.qsa_query_float = {};
                    require(bindVerifierProjection(q_eng, inv.qsa_query_out, 512, H, hw.sm_count, inv.qsa_query_quant),
                        "RetainedCUDAGroupedVerifierQSAPre unsupported qsa_query encoding");
                }
            }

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
            {
                inv.position_ids_device = static_cast<const std::int32_t *>(decl_.rope.position_ids_device);
            }
            else if (decl_.replay_stage)
            {
                const auto &prep = std::get<QwenSparseAttentionStage::PrepareReplay>(decl_.replay_stage->operation);
                if (const auto *pos_in = std::get_if<Qwen4ExpIntInput>(&prep.positionIds))
                    inv.position_ids_device = resolveLiveRowsDevicePtr(*pos_in, nullptr, device());
            }
            require(inv.position_ids_device != nullptr, "RetainedCUDAGroupedVerifierQSAPre requires device position_ids");

            inv.d_ring_head = ring_head;
            inv.d_cached_tokens = cached_tokens;
            inv.kv_token_capacity = kv_token_capacity;
            inv.kv_keys_data = kv_keys_data;
            inv.kv_values_data = kv_values_data;
            inv.kv_token_stride_bytes = kv_token_stride_bytes;
            inv.kv_head_stride_bytes = kv_head_stride_bytes;
            inv.kv_is_q8_1 = kv_is_q8_1;
            inv.kv_k_hadamard_basis = kv_k_hadamard_basis;
            inv.kv_v_hadamard_basis = kv_v_hadamard_basis;
            if (decl_.replay_stage)
            {
                inv.replay_out = static_cast<llaminar2::qwen4exp::QwenSparseReplay *>(outPtr(idx_replay_));
                inv.row_params_out = static_cast<llaminar2::attention::AttentionDeviceParams *>(outPtr(idx_row_params_));
            }

            if (decl_.snapshot_prior)
            {
                if (decl_.snapshot_prior->terminalCounters)
                    decl_.snapshot_prior->terminalCounters->requireFor(device());
                inv.accepted_partial_in = static_cast<const float *>(inPtr(idx_accepted_partial_));
                inv.transaction_prior_out = static_cast<llaminar2::qwen4exp::QwenSparseTransactionPrior *>(outPtr(idx_tx_prior_));
                inv.prior_traffic_out = static_cast<llaminar2::qwen4exp::QwenSparsePriorTraffic *>(outPtr(idx_prior_traffic_));
                inv.prior_work_counters = decl_.snapshot_prior->terminalCounters
                    ? decl_.snapshot_prior->terminalCounters->native()
                    : llaminar2::qwen4exp::QwenSparseWorkCounterRow{};
            }

            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            workspace_id_ = workspace_->id();
            admission_ = native::prepareCUDAGroupedVerifierQSAPre(device(), inv, workspace_id_);
            prepared_stream_ = stream;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedCUDAGroupedVerifierQSAPre participant changed");
            const auto execution = gpuExecution();
            validateStorage(execution.nativeStream());
            for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
            for (auto *w : weights_) if (w) execution.requirePreparedInput(w);
            for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
            native::launchCUDAGroupedVerifierQSAPre(*admission_, execution.nativeStream(), workspace_id_);
            for (const auto &out : outputs_) execution.publish(out.tensor);
            PerfStatsCollector::addCounter("qfn_cuda_megakernel",
                "cuda_grouped_verifier_qsa_pre_launched", 1.0,
                "graph_capture", device().toString(),
                {{"compat", native::isVerifierQSACompatCodebookMode(admission_->mode) ? "1" : "0"},
                 {"grid", std::to_string(admission_->grid)}});
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t h = 0xcbf29ce484222325ull ^ 0x4756515341505245ull;
            auto mix = [&](std::uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
            mix(static_cast<std::uint64_t>(decl_.row_capacity));
            mix(static_cast<std::uint64_t>(decl_.hidden));
            mix(static_cast<std::uint64_t>(decl_.low_rank));
            mix(static_cast<std::uint64_t>(decl_.prev_write.has_value()));
            mix(static_cast<std::uint64_t>(decl_.snapshot_prior.has_value()));
            mix(static_cast<std::uint64_t>(decl_.query_proj.has_value()));
            mix(reinterpret_cast<std::uintptr_t>(decl_.rope.position_ids_device));
            if (decl_.snapshot_prior && decl_.snapshot_prior->terminalCounters)
                mix(decl_.snapshot_prior->terminalCounters->captureIdentity());
            if (admission_)
            {
                mix(static_cast<std::uint64_t>(admission_->mode));
                mix(admission_->grid);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.kv_keys_data));
                mix(static_cast<std::uint64_t>(admission_->invocation.hc_down.encoding));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.hc_down.floating_weights));
                mix(static_cast<std::uint64_t>(admission_->invocation.hc_up_float.encoding));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.hc_up_float.floating_weights));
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
            info.addScalarInt("cuda_grouped_verifier_qsa_pre", 1);
            return info;
        }

    private:
        void validateStorage(void *stream) const
        {
            if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
                prepared_stream_ != stream || !scratch_ ||
                scratch_->data() != admission_->invocation.scratch)
                throw std::logic_error("RetainedCUDAGroupedVerifierQSAPre workspace/stream identity changed");
            for (const auto &in : inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.offset + in.bytes);
            for (const auto &out : outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.offset + out.bytes);
        }

        VerifierQSAPreDecl decl_;
        std::vector<BufferLeaseSlot> inputs_;
        std::vector<BufferLeaseSlot> outputs_;
        std::vector<TensorBase *> weights_;
        std::size_t idx_accepted_partial_ = 0;
        std::size_t idx_q_ = 0, idx_gate_ = 0, idx_k_ = 0, idx_v_ = 0;
        std::size_t idx_replay_ = 0, idx_row_params_ = 0, idx_key_ = 0, idx_query_ = 0;
        std::size_t idx_tx_prior_ = 0, idx_prior_traffic_ = 0;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> scratch_;
        void *prepared_stream_ = nullptr;
        std::uint64_t workspace_id_ = 0;
        std::optional<native::GroupedVerifierQSAPreAdmission> admission_;
    };

    struct VerifierQSAPostDecl
    {
        DeviceId device;
        std::string terminal_name;
        int row_capacity = 0;
        int hidden = 0;
        std::optional<Qwen4ExpIntInput> live_rows_input;
        const std::int32_t *live_rows_fallback = nullptr;
        QwenSparseAttentionStage::Params attn_stage;
        std::optional<QwenSparseAttentionStage::CommitPartial> commit_partial;
        AttentionOutputGateStage::Params gate;
        GEMMStage::Params wo;
    };

    class RetainedCUDAGroupedVerifierQSAPostStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        explicit RetainedCUDAGroupedVerifierQSAPostStage(VerifierQSAPostDecl decl)
            : IComputeStage(decl.device),
              decl_(std::move(decl)),
              attn_sel_(std::get<QwenSparseAttentionStage::SelectedAttention>(decl_.attn_stage.operation))
        {
            const std::size_t uM = static_cast<std::size_t>(decl_.row_capacity);
            const std::size_t uH = static_cast<std::size_t>(decl_.hidden);
            const std::size_t q_heads = static_cast<std::size_t>(attn_sel_.queryHeads);
            const std::size_t uF = q_heads * kHeadDim;
            const std::size_t parts = (attn_sel_.arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33) ? 33u : 8u;
            if (attn_sel_.native.cache.k_precision() == ActivationPrecision::Q8_1)
                attn_sel_.native.cache.configureQ81KeyCachePolicy(attn_sel_.native.keyPolicy);

            inputs_.push_back({decl_.attn_stage.replay.tensor, decl_.attn_stage.replay.buffer,
                decl_.attn_stage.replay.byteOffset, sizeof(llaminar2::qwen4exp::QwenSparseReplay), {}});
            inputs_.push_back({attn_sel_.query.tensor, attn_sel_.query.buffer,
                attn_sel_.query.byteOffset, uM * uF * sizeof(float), {}});
            inputs_.push_back({attn_sel_.selected.tensor, attn_sel_.selected.buffer,
                attn_sel_.selected.byteOffset, uM * 2051u * sizeof(std::int32_t), {}});
            inputs_.push_back({attn_sel_.selectedCount.tensor, attn_sel_.selectedCount.buffer,
                attn_sel_.selectedCount.byteOffset, uM * sizeof(std::int32_t), {}});
            inputs_.push_back({attn_sel_.rowParameters->tensor, attn_sel_.rowParameters->buffer,
                attn_sel_.rowParameters->byteOffset, uM * sizeof(llaminar2::attention::AttentionDeviceParams), {}});
            inputs_.push_back({dynamic_cast<TensorBase *>(decl_.gate.gate), *decl_.gate.gate_buffer_id,
                0, uM * uF * sizeof(float), {}});
            if (decl_.live_rows_input)
            {
                if (const auto *b = std::get_if<Qwen4ExpIntBinding>(&decl_.live_rows_input->value))
                    inputs_.push_back({b->tensor, b->buffer, b->byteOffset, sizeof(std::int32_t), {}});
            }
            if (decl_.commit_partial)
            {
                const auto &cp = *decl_.commit_partial;
                inputs_.push_back({cp.priorPartial.tensor, cp.priorPartial.buffer,
                    cp.priorPartial.byteOffset, 4u * 128u * sizeof(float), {}});
                inputs_.push_back({cp.rawKey.tensor, cp.rawKey.buffer,
                    cp.rawKey.byteOffset, uM * 128u * sizeof(float), {}});
                if (const auto *b = std::get_if<Qwen4ExpIntBinding>(&cp.acceptedRows.value))
                    inputs_.push_back({b->tensor, b->buffer, b->byteOffset, sizeof(std::int32_t), {}});
            }

            outputs_.push_back({attn_sel_.gpuPartials->tensor, attn_sel_.gpuPartials->buffer,
                attn_sel_.gpuPartials->byteOffset, uM * q_heads * parts * sizeof(llaminar2::qwen4exp::QwenSparseAttentionPartial), {}});
            outputs_.push_back({attn_sel_.output.tensor, attn_sel_.output.buffer,
                attn_sel_.output.byteOffset, uM * uF * sizeof(float), {}});
            outputs_.push_back({dynamic_cast<TensorBase *>(decl_.wo.C), *decl_.wo.c_buffer_id,
                0, uM * uH * sizeof(float), {}});
            if (attn_sel_.observations)
            {
                outputs_.push_back({attn_sel_.observations->tensor, attn_sel_.observations->buffer,
                    attn_sel_.observations->byteOffset, uM * q_heads * sizeof(llaminar2::qwen4exp::QwenSparseAttentionObservation), {}});
            }
            if (decl_.commit_partial)
            {
                const auto &cp = *decl_.commit_partial;
                outputs_.push_back({cp.outputPartial.tensor, cp.outputPartial.buffer,
                    cp.outputPartial.byteOffset, 4u * 128u * sizeof(float), {}});
            }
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
            for (const auto &in : inputs_) c.addInput(in.id);
            for (const auto &out : outputs_) c.addOutput(out.id);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.wo.B), decl_.wo.prepared_store, *decl_.wo.prepared_ref);
            return c;
        }

        StageBufferRequirements getBufferRequirements() const override { return {}; }

        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override
        {
            WorkspaceRequirements req;
            const std::size_t bytes = native::groupedVerifierQSAPostScratchBytes(
                decl_.row_capacity, attn_sel_.queryHeads);
            req.buffers.emplace_back(kPostScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            if (admission_ && workspace_ != workspace)
                throw std::logic_error("RetainedCUDAGroupedVerifierQSAPost workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            if (admission_)
                throw std::logic_error("RetainedCUDAGroupedVerifierQSAPost must retire before workspace unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2 && !isGraphCaptureActive(),
                "RetainedCUDAGroupedVerifierQSAPost requires valid context, workspace, and cold stream");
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

            const std::size_t scratch_bytes = native::groupedVerifierQSAPostScratchBytes(
                decl_.row_capacity, attn_sel_.queryHeads);
            scratch_ = workspace_->retainBuffer(kPostScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedCUDAGroupedVerifierQSAPost failed to retain scratch");

            auto ptrAt = [](TensorBase *t, std::size_t off) -> void * {
                return static_cast<std::uint8_t *>(t->gpu_data_ptr()) + off;
            };
            const auto *replay_ptr = static_cast<const llaminar2::qwen4exp::QwenSparseReplay *>(
                ptrAt(decl_.attn_stage.replay.tensor, decl_.attn_stage.replay.byteOffset));
            const auto *row_params_ptr = static_cast<const attention::AttentionDeviceParams *>(
                ptrAt(attn_sel_.rowParameters->tensor, attn_sel_.rowParameters->byteOffset));

            auto kv = attn_sel_.native.cache.acquireSparseAttentionNativeView(
                attn_sel_.native.layer, attn_sel_.native.sequence,
                row_params_ptr, attn_sel_.native.keyPolicy, stream);
            kv.key_rotary_source = attn_sel_.keyRotarySource;
            kv.key_rotary_dim = attn_sel_.keyRotaryDim;
            if (attn_sel_.native.keyPolicy.transformsOnRead() &&
                attn_sel_.keyRotarySource == llaminar2::qwen4exp::QwenSparseRotarySource::CanonicalEngineTheta)
            {
                kv.key_negative_log_theta = -std::log(attn_sel_.native.keyPolicy.rope_theta);
            }
            if (attn_sel_.keyCosine)
            {
                kv.key_cosine = static_cast<const float *>(attn_sel_.keyCosine->tensor->gpu_data_ptr());
                kv.key_sine = static_cast<const float *>(attn_sel_.keySine->tensor->gpu_data_ptr());
                kv.key_position_capacity = attn_sel_.keyPositionCapacity;
            }

            attn_args_ = llaminar2::qwen4exp::QwenSparseAttention{
                .replay = replay_ptr,
                .query = static_cast<const float *>(ptrAt(attn_sel_.query.tensor, attn_sel_.query.byteOffset)),
                .kv = kv,
                .selected = static_cast<const std::int32_t *>(ptrAt(attn_sel_.selected.tensor, attn_sel_.selected.byteOffset)),
                .selected_count = static_cast<const std::int32_t *>(ptrAt(attn_sel_.selectedCount.tensor, attn_sel_.selectedCount.byteOffset)),
                .gate = nullptr,
                .output = static_cast<float *>(ptrAt(attn_sel_.output.tensor, attn_sel_.output.byteOffset)),
                .gpu_partials = static_cast<llaminar2::qwen4exp::QwenSparseAttentionPartial *>(
                    ptrAt(attn_sel_.gpuPartials->tensor, attn_sel_.gpuPartials->byteOffset)),
                .observations = attn_sel_.observations
                    ? static_cast<llaminar2::qwen4exp::QwenSparseAttentionObservation *>(
                          ptrAt(attn_sel_.observations->tensor, attn_sel_.observations->byteOffset))
                    : nullptr,
                .row_capacity = decl_.row_capacity,
                .token_capacity = decl_.attn_stage.tokenCapacity,
                .query_heads = attn_sel_.queryHeads,
                .kv_heads = attn_sel_.kvHeads,
                .query_head_start = attn_sel_.queryHeadStart,
                .kv_head_start = attn_sel_.kvHeadStart,
                .gqa_group_size = attn_sel_.gqaGroupSize,
                .arithmetic = attn_sel_.arithmetic};

            commit_args_.reset();
            if (decl_.commit_partial)
            {
                const auto &cp = *decl_.commit_partial;
                const std::int32_t *accepted_ptr = nullptr;
                if (const auto *b = std::get_if<Qwen4ExpIntBinding>(&cp.acceptedRows.value))
                    accepted_ptr = static_cast<const std::int32_t *>(ptrAt(b->tensor, b->byteOffset));
                else
                    accepted_ptr = std::get<Qwen4ExpNativeIntInput>(cp.acceptedRows.value).data;
                commit_args_.emplace(llaminar2::qwen4exp::QwenSparsePartialCommit{
                    .replay = replay_ptr,
                    .prior_partial = static_cast<const float *>(ptrAt(cp.priorPartial.tensor, cp.priorPartial.byteOffset)),
                    .raw_keys = static_cast<const float *>(ptrAt(cp.rawKey.tensor, cp.rawKey.byteOffset)),
                    .acceptance = AcceptedRequestPrefixes::counted(
                        DeviceRequestRowRanges::deviceCounted(1, decl_.row_capacity, &replay_ptr->live_rows),
                        accepted_ptr),
                    .partial_keys = static_cast<float *>(ptrAt(cp.outputPartial.tensor, cp.outputPartial.byteOffset)),
                    .token_capacity = decl_.attn_stage.tokenCapacity});
            }

            const auto &hw = cudaHardwareMetadata().at(device().ordinal);
            native::GroupedVerifierQSAPostInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = resolveLiveRowsDevicePtr(decl_.live_rows_input, decl_.live_rows_fallback, device());
            inv.local_q_heads = attn_sel_.queryHeads;
            inv.hidden = decl_.hidden;
            inv.attention_parts = (attn_sel_.arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33) ? 33 : 8;
            inv.v_hadamard_basis = (attn_args_.kv.values.codec == TensorType::Q8_1)
                                       ? attn_args_.kv.values.q81_hadamard_basis
                                       : kv_hadamard::KVHadamardBasis::None;
            inv.gpu_partials = attn_args_.gpu_partials;
            inv.selected_count = attn_args_.selected_count;
            inv.observations = attn_args_.observations;
            inv.fa_gate = static_cast<const float *>(dynamic_cast<const TensorBase *>(decl_.gate.gate)->gpu_data_ptr());
            inv.attn_output = attn_args_.output;
            require(bindVerifierProjection(decl_.wo.prepared_store->gemmKernel(*decl_.wo.prepared_ref),
                                           static_cast<float *>(dynamic_cast<TensorBase *>(decl_.wo.C)->gpu_data_ptr()),
                                           decl_.hidden, attn_sel_.queryHeads * kHeadDim, hw.sm_count, inv.wo),
                "RetainedCUDAGroupedVerifierQSAPost unsupported Wo encoding");
            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            workspace_id_ = workspace_->id();
            admission_ = native::prepareCUDAGroupedVerifierQSAPost(device(), inv, workspace_id_);
            prepared_stream_ = stream;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedCUDAGroupedVerifierQSAPost participant changed");
            const auto execution = gpuExecution();
            validateStorage(execution.nativeStream());
            for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
            for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
            auto *cuda_stream = static_cast<cudaStream_t>(execution.nativeStream());
            if (attn_args_.kv.keys.codec == TensorType::Q8_1)
                llaminar2::qwen4exp::cudaQwenSparseQ81TilesOnly(attn_args_, cuda_stream);
            else
                llaminar2::qwen4exp::cudaQwenSparseFP16TilesOnly(attn_args_, cuda_stream);
            if (commit_args_)
                llaminar2::qwen4exp::cudaQwenSparseCommitPartial(*commit_args_, cuda_stream);
            native::launchCUDAGroupedVerifierQSAPost(*admission_, execution.nativeStream(), workspace_id_);
            for (const auto &out : outputs_) execution.publish(out.tensor);
            PerfStatsCollector::addCounter("qfn_cuda_megakernel",
                "cuda_grouped_verifier_qsa_post_launched", 1.0,
                "graph_capture", device().toString(),
                {{"compat", native::isVerifierQSACompatCodebookMode(admission_->mode) ? "1" : "0"},
                 {"grid", std::to_string(admission_->grid)}});
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t h = 0xcbf29ce484222325ull ^ 0x4756515341504f53ull;
            auto mix = [&](std::uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
            mix(static_cast<std::uint64_t>(decl_.row_capacity));
            mix(static_cast<std::uint64_t>(decl_.hidden));
            mix(static_cast<std::uint64_t>(attn_sel_.queryHeads));
            mix(static_cast<std::uint64_t>(attn_sel_.arithmetic));
            mix(static_cast<std::uint64_t>(attn_sel_.gqaGroupSize));
            mix(decl_.commit_partial ? 1ull : 0ull);
            if (admission_)
            {
                mix(static_cast<std::uint64_t>(admission_->mode));
                mix(admission_->grid);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
                mix(static_cast<std::uint64_t>(admission_->invocation.wo.encoding));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.wo.weights.payload));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.wo.floating_weights));
                mix(workspace_id_);
            }
            return h ? h : 1u;
        }

        void invalidateKernelDynamicState() override
        {
            admission_.reset();
            commit_args_.reset();
            scratch_.reset();
            for (auto &in : inputs_) in.lease.reset();
            for (auto &out : outputs_) out.lease.reset();
            prepared_stream_ = nullptr;
            workspace_id_ = 0;
        }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addScalarInt("cuda_grouped_verifier_qsa_post", 1);
            return info;
        }

    private:
        void validateStorage(void *stream) const
        {
            if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
                prepared_stream_ != stream || !scratch_ ||
                scratch_->data() != admission_->invocation.scratch)
                throw std::logic_error("RetainedCUDAGroupedVerifierQSAPost workspace/stream identity changed");
            for (const auto &in : inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.offset + in.bytes);
            for (const auto &out : outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.offset + out.bytes);
        }

        VerifierQSAPostDecl decl_;
        QwenSparseAttentionStage::SelectedAttention attn_sel_;
        llaminar2::qwen4exp::QwenSparseAttention attn_args_{};
        std::optional<llaminar2::qwen4exp::QwenSparsePartialCommit> commit_args_;
        std::vector<BufferLeaseSlot> inputs_;
        std::vector<BufferLeaseSlot> outputs_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> scratch_;
        void *prepared_stream_ = nullptr;
        std::uint64_t workspace_id_ = 0;
        std::optional<native::GroupedVerifierQSAPostAdmission> admission_;
    };

    struct VerifierDenseFAPostDecl
    {
        DeviceId device;
        std::string terminal_name;
        int row_capacity = 0;
        int hidden = 0;
        int local_q_heads = 0;
        std::optional<Qwen4ExpIntInput> live_rows_input;
        const std::int32_t *live_rows_fallback = nullptr;
        AttentionOutputGateStage::Params gate;
        GEMMStage::Params wo;
    };

    /** @brief Fused DenseFA post-attention stage (`attn_output_gate` + SingleQ8 + `wo_proj` -> 1 launch). */
    class RetainedCUDAGroupedVerifierDenseFAPostStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        explicit RetainedCUDAGroupedVerifierDenseFAPostStage(VerifierDenseFAPostDecl decl)
            : IComputeStage(decl.device), decl_(std::move(decl))
        {
            const std::size_t uM = static_cast<std::size_t>(decl_.row_capacity);
            const std::size_t uH = static_cast<std::size_t>(decl_.hidden);
            const std::size_t uF = static_cast<std::size_t>(decl_.local_q_heads) * kHeadDim;
            inputs_.push_back({dynamic_cast<TensorBase *>(decl_.gate.input), *decl_.gate.input_buffer_id,
                0, uM * uF * sizeof(float), {}});
            inputs_.push_back({dynamic_cast<TensorBase *>(decl_.gate.gate), *decl_.gate.gate_buffer_id,
                0, uM * uF * sizeof(float), {}});
            if (decl_.live_rows_input)
            {
                if (const auto *b = std::get_if<Qwen4ExpIntBinding>(&decl_.live_rows_input->value))
                    inputs_.push_back({b->tensor, b->buffer, b->byteOffset, sizeof(std::int32_t), {}});
            }
            outputs_.push_back({dynamic_cast<TensorBase *>(decl_.gate.output), *decl_.gate.output_buffer_id,
                0, uM * uF * sizeof(float), {}});
            outputs_.push_back({dynamic_cast<TensorBase *>(decl_.wo.C), *decl_.wo.c_buffer_id,
                0, uM * uH * sizeof(float), {}});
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
            for (const auto &in : inputs_) c.addInput(in.id);
            for (const auto &out : outputs_) c.addOutput(out.id);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.wo.B), decl_.wo.prepared_store, *decl_.wo.prepared_ref);
            return c;
        }

        StageBufferRequirements getBufferRequirements() const override { return {}; }

        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override
        {
            WorkspaceRequirements req;
            const std::size_t bytes = native::groupedVerifierQSAPostScratchBytes(
                decl_.row_capacity, decl_.local_q_heads);
            req.buffers.emplace_back(kPostScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            if (admission_ && workspace_ != workspace)
                throw std::logic_error("RetainedCUDAGroupedVerifierDenseFAPost workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            if (admission_)
                throw std::logic_error("RetainedCUDAGroupedVerifierDenseFAPost must retire before workspace unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2 && !isGraphCaptureActive(),
                "RetainedCUDAGroupedVerifierDenseFAPost requires valid context, workspace, and cold stream");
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

            const std::size_t scratch_bytes = native::groupedVerifierQSAPostScratchBytes(
                decl_.row_capacity, decl_.local_q_heads);
            scratch_ = workspace_->retainBuffer(kPostScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedCUDAGroupedVerifierDenseFAPost failed to retain scratch");

            const auto &hw = cudaHardwareMetadata().at(device().ordinal);
            native::GroupedVerifierQSAPostInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = resolveLiveRowsDevicePtr(decl_.live_rows_input, decl_.live_rows_fallback, device());
            inv.local_q_heads = decl_.local_q_heads;
            inv.hidden = decl_.hidden;
            inv.attention_parts = 0;
            inv.gpu_partials = nullptr;
            inv.selected_count = nullptr;
            inv.observations = nullptr;
            inv.fa_gate = static_cast<const float *>(dynamic_cast<const TensorBase *>(decl_.gate.gate)->gpu_data_ptr());
            inv.attn_output = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.gate.output)->gpu_data_ptr());
            require(bindVerifierProjection(decl_.wo.prepared_store->gemmKernel(*decl_.wo.prepared_ref),
                                           static_cast<float *>(dynamic_cast<TensorBase *>(decl_.wo.C)->gpu_data_ptr()),
                                           decl_.hidden, decl_.local_q_heads * kHeadDim, hw.sm_count, inv.wo),
                "RetainedCUDAGroupedVerifierDenseFAPost unsupported Wo encoding");
            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            workspace_id_ = workspace_->id();
            admission_ = native::prepareCUDAGroupedVerifierQSAPost(device(), inv, workspace_id_);
            prepared_stream_ = stream;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(),
                "RetainedCUDAGroupedVerifierDenseFAPost participant changed");
            const auto execution = gpuExecution();
            validateStorage(execution.nativeStream());
            for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
            for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
            native::launchCUDAGroupedVerifierQSAPost(*admission_, execution.nativeStream(), workspace_id_);
            for (const auto &out : outputs_) execution.publish(out.tensor);
            PerfStatsCollector::addCounter("qfn_cuda_megakernel",
                "cuda_grouped_verifier_dense_fa_post_launched", 1.0,
                "graph_capture", device().toString(),
                {{"compat", native::isVerifierQSACompatCodebookMode(admission_->mode) ? "1" : "0"},
                 {"grid", std::to_string(admission_->grid)}});
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t h = 0xcbf29ce484222325ull ^ 0x444641504f535431ull;
            auto mix = [&](std::uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
            mix(static_cast<std::uint64_t>(device().ordinal));
            mix(static_cast<std::uint64_t>(decl_.row_capacity));
            mix(static_cast<std::uint64_t>(decl_.hidden));
            mix(static_cast<std::uint64_t>(decl_.local_q_heads));
            if (admission_)
            {
                validateStorage(prepared_stream_);
                mix(static_cast<std::uint64_t>(admission_->mode));
                mix(admission_->grid);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
                mix(static_cast<std::uint64_t>(admission_->invocation.wo.encoding));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.wo.weights.payload));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.wo.floating_weights));
                mix(reinterpret_cast<std::uintptr_t>(prepared_stream_));
                mix(workspace_id_);
                for (const auto &in : inputs_) mix(reinterpret_cast<std::uintptr_t>(in.tensor->gpu_data_ptr()));
                for (const auto &out : outputs_) mix(reinterpret_cast<std::uintptr_t>(out.tensor->gpu_data_ptr()));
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
            info.addScalarInt("cuda_grouped_verifier_dense_fa_post", 1);
            return info;
        }

    private:
        void validateStorage(void *stream) const
        {
            if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
                prepared_stream_ != stream || !scratch_ ||
                scratch_->data() != admission_->invocation.scratch)
                throw std::logic_error("RetainedCUDAGroupedVerifierDenseFAPost workspace/stream identity changed");
            for (const auto &in : inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.offset + in.bytes);
            for (const auto &out : outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.offset + out.bytes);
        }

        VerifierDenseFAPostDecl decl_;
        std::vector<BufferLeaseSlot> inputs_;
        std::vector<BufferLeaseSlot> outputs_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> scratch_;
        void *prepared_stream_ = nullptr;
        std::uint64_t workspace_id_ = 0;
        std::optional<native::GroupedVerifierQSAPostAdmission> admission_;
    };
} // namespace

bool lowerRetainedCUDAGroupedVerifierQSA(
    ComputeGraph &graph,
    const std::string &layerPrefix,
    const std::string &previousInputBoundary)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const std::string qkv_name = layerPrefix + "qkv_proj";
    const std::string split_name = layerPrefix + "q_gate_split";
    const std::string q_norm_name = layerPrefix + "q_norm";
    const std::string k_norm_name = layerPrefix + "k_norm";
    const std::string rope_name = layerPrefix + "rope";
    const std::string replay_name = layerPrefix + "qsa_prepare_replay";
    const std::string snapshot_name = layerPrefix + "qsa_snapshot_prior";
    const std::string kv_append_name = layerPrefix + "kv_append";
    const std::string key_proj_name = layerPrefix + "qsa_key_proj";
    const std::string query_proj_name = layerPrefix + "qsa_query_proj";
    const std::string attn_name = layerPrefix + "attention";
    const std::string gate_name = layerPrefix + "attn_output_gate";
    const std::string wo_name = layerPrefix + "wo_proj";

    const auto *qkv_node = graph.getNode(qkv_name);
    const auto *split_node = graph.getNode(split_name);
    const auto *rope_node = graph.getNode(rope_name);
    const auto *replay_node = graph.getNode(replay_name);
    const auto *snapshot_node = graph.getNode(snapshot_name);
    const auto *kva_node = graph.getNode(kv_append_name);
    const auto *key_node = graph.getNode(key_proj_name);
    const auto *query_node = graph.getNode(query_proj_name);
    const auto *q_norm_node = graph.getNode(q_norm_name);
    const auto *k_norm_node = graph.getNode(k_norm_name);

    const auto *qkv_stage = qkv_node ? dynamic_cast<const FusedQKVGEMMStage *>(qkv_node->stage.get()) : nullptr;
    const auto *split_stage = split_node ? dynamic_cast<const QGateSplitStage *>(split_node->stage.get()) : nullptr;
    const auto *rope_stage = rope_node ? dynamic_cast<const RoPEStage *>(rope_node->stage.get()) : nullptr;
    const auto *replay_stage = replay_node ? dynamic_cast<const QwenSparseAttentionStage *>(replay_node->stage.get()) : nullptr;
    const auto *snapshot_stage = snapshot_node ? dynamic_cast<const QwenSparseAttentionStage *>(snapshot_node->stage.get()) : nullptr;
    const auto *kva_stage = kva_node ? dynamic_cast<const KVCacheAppendStage *>(kva_node->stage.get()) : nullptr;
    const auto *key_stage = key_node ? dynamic_cast<const GEMMStage *>(key_node->stage.get()) : nullptr;
    const auto *query_stage = query_node ? dynamic_cast<const GEMMStage *>(query_node->stage.get()) : nullptr;
    const auto *q_norm_stage = q_norm_node ? dynamic_cast<const QKNormStage *>(q_norm_node->stage.get()) : nullptr;
    const auto *k_norm_stage = k_norm_node ? dynamic_cast<const QKNormStage *>(k_norm_node->stage.get()) : nullptr;

    if (!qkv_stage || !rope_stage)
        return false;

    const auto &qkv = qkv_stage->getParams();
    const auto &rp = rope_stage->getParams();
    const bool paged_serving = (!kva_stage && !split_stage && rp.attention_input.has_value());
    if (!paged_serving && (!split_stage || !kva_stage))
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
            !rp.Q || !rp.q_buffer_id || !ai.gate || !ai.gate_buffer_id ||
            !rp.position_ids_device || replay_stage || snapshot_stage ||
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
        const auto &kva = kva_stage->getParams();
        if (sp.seq_len != M || sp.head_dim != kHeadDim || sp.n_heads <= 0 ||
            qkv.n_q != sp.n_heads * 2 * kHeadDim ||
            !sp.output_q || !sp.output_q_buffer_id || !sp.output_gate || !sp.output_gate_buffer_id ||
            !kva.kv_cache || !kva.kv_cache->isGraphCaptureReady() ||
            !((kva.kv_cache->k_precision() == ActivationPrecision::FP16 &&
               kva.kv_cache->v_precision() == ActivationPrecision::FP16) ||
              (kva.kv_cache->k_precision() == ActivationPrecision::Q8_1 &&
               kva.kv_cache->v_precision() == ActivationPrecision::Q8_1)) ||
            kva.num_tokens != M || kva.batch_size != 1 ||
            (kva.append_semantics != KVCacheAppendSemantics::Standard &&
             kva.append_semantics != KVCacheAppendSemantics::DecodeEquivalentVerifier) ||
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
    if (!qkv.device_id.is_cuda() || M < 1 || M > native::kMaxVerifierRows || H <= 0 || (H % 64) != 0 ||
        qkv.projection_set != AttentionProjectionSet::QueryKeyValue ||
        qkv.bias_q || qkv.bias_k || qkv.bias_v ||
        !qkv.prepared_store || !qkv.prepared_ref_q || !qkv.prepared_ref_k || !qkv.prepared_ref_v ||
        !qkv.input || !qkv.input_buffer_id || !qkv.output_k || !qkv.output_k_buffer_id ||
        !qkv.output_v || !qkv.output_v_buffer_id ||
        !q_out || !gate_out ||
        rp.Q_out || rp.K_out || rp.operand_set != RoPEOperandSet::QueryAndOptionalKey)
        return false;

    if (replay_stage)
    {
        const auto &rprep = replay_stage->getParams();
        const auto *prep = std::get_if<QwenSparseAttentionStage::PrepareReplay>(&rprep.operation);
        if (!prep || !prep->rowParameters || rprep.rowCapacity != M)
            return false;
    }
    else if (!rp.position_ids_device)
    {
        return false;
    }

    if (key_stage)
    {
        const auto &kp = key_stage->getParams();
        if (kp.m != M || kp.n != 128 || kp.k != H || kp.bias || kp.bias_tensor ||
            !kp.prepared_store || !kp.prepared_ref || !kp.C || !kp.c_buffer_id || kp.A != qkv.input)
            return false;
    }

    std::optional<QwenSparseAttentionStage::SnapshotPrior> snapshot_opt;
    if (snapshot_stage)
    {
        const auto *sp_op = std::get_if<QwenSparseAttentionStage::SnapshotPrior>(&snapshot_stage->getParams().operation);
        if (!sp_op) return false;
        snapshot_opt = *sp_op;
    }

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
        const auto hc_arith = qkv.force_decode_equivalent_verifier_prefill
            ? Qwen4ExpProjectionArithmetic::DecodeEquivalentVerifier
            : Qwen4ExpProjectionArithmetic::Ordinary;
        region = Qwen4ExpHyperconnectionBuilder::describeFullNativeReadRegion(
            graph, previousInputBoundary, read_name, Qwen4ExpHCInjectionOwnership::DiscoverInRegion,
            hc_arith);
    }
    catch (...)
    {
        if (M != 1) return false;
        try
        {
            region = Qwen4ExpHyperconnectionBuilder::describeFullNativeReadRegion(
                graph, previousInputBoundary, read_name, Qwen4ExpHCInjectionOwnership::DiscoverInRegion,
                Qwen4ExpProjectionArithmetic::Ordinary);
        }
        catch (...) { return false; }
    }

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
        !isEngineSupported(qkv.prepared_store, qkv.prepared_ref_v, qkv.original_output_slice_v, qkv.wv, dev, qkv.n_v, H, true))
        return false;

    if (key_stage)
    {
        const auto &kp = key_stage->getParams();
        if (!isEngineSupported(kp.prepared_store, kp.prepared_ref, std::nullopt, kp.B, dev, 128, H, true))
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

    const std::string pre_terminal_name = paged_serving ? rope_name : kv_append_name;
    VerifierQSAPreDecl pre_decl{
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
        .snapshot_prior = std::move(snapshot_opt),
        .kv_append = kva_stage ? std::optional{kva_stage->getParams()} : std::nullopt,
        .key_proj = key_stage ? std::optional{key_stage->getParams()} : std::nullopt,
        .query_proj = query_stage ? std::optional{query_stage->getParams()} : std::nullopt,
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
        if (replay_stage) members.push_back(composer.ref(replay_name));
        if (snapshot_stage) members.push_back(composer.ref(snapshot_name));
        if (key_stage) members.push_back(composer.ref(key_proj_name));
        if (query_stage) members.push_back(composer.ref(query_proj_name));
        if (!paged_serving) members.push_back(composer.ref(rope_name));
        GraphNodeRef pre_terminal = composer.ref(pre_terminal_name);
        members.push_back(pre_terminal);
        try
        {
            (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                .members = std::move(members),
                .terminal = pre_terminal,
                .replacement = std::make_unique<RetainedCUDAGroupedVerifierQSAPreStage>(std::move(pre_decl)),
            });
            pre_lowered = true;
        }
        catch (const std::exception &e)
        {
            LOG_WARN("[RetainedCUDAGroupedVerifierQSA] " << layerPrefix << " pre lowering exception: " << e.what());
            return false;
        }
    }

    // Lower Post-Attention (attention + attn_output_gate + wo_proj -> 1 stage)
    const auto *attn_node = graph.getNode(attn_name);
    const auto *gate_node = graph.getNode(gate_name);
    const auto *wo_node = graph.getNode(wo_name);
    const auto *attn_stage = attn_node ? dynamic_cast<const QwenSparseAttentionStage *>(attn_node->stage.get()) : nullptr;
    const auto *gate_stage = gate_node ? dynamic_cast<const AttentionOutputGateStage *>(gate_node->stage.get()) : nullptr;
    const auto *wo_stage = wo_node ? dynamic_cast<const GEMMStage *>(wo_node->stage.get()) : nullptr;
    if (attn_stage && gate_stage && wo_stage)
    {
        const auto &ap = attn_stage->getParams();
        const auto *sel = std::get_if<QwenSparseAttentionStage::SelectedAttention>(&ap.operation);
        const auto &gp = gate_stage->getParams();
        const auto &wp = wo_stage->getParams();
        const bool post_q8_1_ok =
            sel && sel->arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::FixedFP32 &&
            sel->native.cache.k_precision() == ActivationPrecision::Q8_1 &&
            sel->native.cache.v_precision() == ActivationPrecision::Q8_1;
        if (sel && ap.rowCapacity == M &&
            (sel->arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals ||
             sel->arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33 ||
             post_q8_1_ok) &&
            sel->rowParameters && sel->gpuPartials && !sel->gate.has_value() &&
            gp.seq_len == M && gp.feature_dim == sel->queryHeads * kHeadDim &&
            gp.input == sel->output.tensor && gp.output == sel->output.tensor && gp.gate_buffer_id &&
            wp.m == M && wp.n == H && wp.k == sel->queryHeads * kHeadDim &&
            wp.A == gp.output && !wp.bias && !wp.bias_tensor && wp.alpha == 1.0f && wp.beta == 0.0f &&
            wp.prepared_store && wp.prepared_ref && wp.C && wp.c_buffer_id &&
            isEngineSupported(wp.prepared_store, wp.prepared_ref, std::nullopt, wp.B, dev, H, sel->queryHeads * kHeadDim, true))
        {
            const std::string commit_name = layerPrefix + "qsa_commit_partial";
            const auto *commit_node = graph.getNode(commit_name);
            const auto *commit_stage = commit_node ? dynamic_cast<const QwenSparseAttentionStage *>(commit_node->stage.get()) : nullptr;
            std::optional<QwenSparseAttentionStage::CommitPartial> commit_partial;
            if (commit_stage && commit_stage->getParams().rowCapacity == M &&
                std::holds_alternative<QwenSparseAttentionStage::CommitPartial>(commit_stage->getParams().operation))
            {
                commit_partial = std::get<QwenSparseAttentionStage::CommitPartial>(commit_stage->getParams().operation);
            }
            VerifierQSAPostDecl post_decl{
                .device = dev,
                .terminal_name = wo_name,
                .row_capacity = M,
                .hidden = H,
                .live_rows_input = post_live_rows_input,
                .live_rows_fallback = post_live_rows_fallback,
                .attn_stage = ap,
                .commit_partial = std::move(commit_partial),
                .gate = gp,
                .wo = wp,
            };
            GraphComposer composer(graph);
            GraphNodeRef post_terminal = composer.ref(wo_name);
            std::vector<GraphNodeRef> post_members{composer.ref(attn_name), composer.ref(gate_name), post_terminal};
            if (post_decl.commit_partial)
                post_members.push_back(composer.ref(commit_name));
            try
            {
                (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                    .members = std::move(post_members),
                    .terminal = post_terminal,
                    .replacement = std::make_unique<RetainedCUDAGroupedVerifierQSAPostStage>(std::move(post_decl)),
                });
            }
            catch (const std::exception &e)
            {
                LOG_WARN("[RetainedCUDAGroupedVerifierQSA] " << layerPrefix << " post lowering exception: " << e.what());
            }
        }
    }
    else if (gate_stage && wo_stage)
    {
        // Dense AttentionComputeStage post-attention fusion: attn_output_gate + SingleQ8 + wo_proj -> 1 launch.
        const auto &gp = gate_stage->getParams();
        const auto &wp = wo_stage->getParams();
        if (gp.seq_len == M && gp.feature_dim > 0 && (gp.feature_dim % kHeadDim) == 0 &&
            gp.input && gp.input == gp.output && gp.input_buffer_id && gp.output_buffer_id &&
            *gp.input_buffer_id == *gp.output_buffer_id && gp.gate && gp.gate_buffer_id &&
            wp.m == M && wp.n == H && wp.k == gp.feature_dim && wp.A == gp.output &&
            wp.quantized_operand_precision == QuantizedActivationOperandPrecision::SingleQ8 &&
            !wp.bias && !wp.bias_tensor && wp.alpha == 1.0f && wp.beta == 0.0f &&
            wp.prepared_store && wp.prepared_ref && wp.C && wp.c_buffer_id &&
            isEngineSupported(wp.prepared_store, wp.prepared_ref, std::nullopt, wp.B, dev, H, gp.feature_dim, true))
        {
            VerifierDenseFAPostDecl post_decl{
                .device = dev,
                .terminal_name = wo_name,
                .row_capacity = M,
                .hidden = H,
                .local_q_heads = gp.feature_dim / kHeadDim,
                .live_rows_input = post_live_rows_input,
                .live_rows_fallback = post_live_rows_fallback,
                .gate = gp,
                .wo = wp,
            };
            GraphComposer composer(graph);
            GraphNodeRef post_terminal = composer.ref(wo_name);
            try
            {
                (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                    .members = {composer.ref(gate_name), post_terminal},
                    .terminal = post_terminal,
                    .replacement = std::make_unique<RetainedCUDAGroupedVerifierDenseFAPostStage>(std::move(post_decl)),
                });
            }
            catch (const std::exception &e)
            {
                LOG_WARN("[RetainedCUDAGroupedVerifierDenseFA] " << layerPrefix << " post lowering exception: " << e.what());
            }
        }
    }

    return pre_lowered;
}
} // namespace llaminar2
#else
namespace llaminar2
{
bool lowerRetainedCUDAGroupedVerifierQSA(ComputeGraph &, const std::string &, const std::string &)
{
    return false;
}
} // namespace llaminar2
#endif
