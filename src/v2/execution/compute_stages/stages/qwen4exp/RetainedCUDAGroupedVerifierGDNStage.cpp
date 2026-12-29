/**
 * @file RetainedCUDAGroupedVerifierGDNStage.cpp
 * @brief Persistent cooperative per-layer CUDA M = 1..16 Grouped Verifier GDN stage & lowerer.
 *
 * Collapses the entire participant-local M = 1..16 Grouped Verifier GDN region
 * (optional previous HC ResidualWrite, BranchRMSNorm, optional HC injection,
 * HC down, HC up, ResidualRead, GDN QKV/Z/alpha/beta, ShortConv1d + per-row conv
 * snapshot, serial-M1 bit-exact GDNRecurrence + compact per-(row,head) delta
 * snapshot, GatedRMSNorm, and ssm_out) into ONE resident cooperative megakernel
 * node via @ref lowerLocalMegakernelRegion.
 *
 * Implements full MTP verifier state capture/restoration (`hasVerifierStateCapture`,
 * `restoreVerifierStateCaptureRow`, `restoreVerifierStateCaptureRowFromDeviceIndex`)
 * with 0-ULP serial-M1 bit-exactness and compact 14 MB (36L) recurrence snapshot
 * footprint instead of 906 MB dense snapshots.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAGroupedVerifierGDNStage.h"

#ifdef HAVE_CUDA
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/GDNProjectionStage.h"
#include "execution/compute_stages/stages/GDNRecurrenceStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/GatedRMSNormStage.h"
#include "execution/compute_stages/stages/ShortConv1dStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/IKVCache.h"
#include "kernels/cuda/gdn/CUDAGatedDeltaNet.h"
#include "kernels/cuda/gdn/CUDAShortConvolution.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillHostPolicy.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <bit>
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
#include "utils/Logger.h"

namespace llaminar2
{
namespace
{
    namespace native = cuda::grouped_verifier_gdn;
    constexpr const char *kScratchBank = "qfn_cuda_megakernel_scratch";
    constexpr const char *kCompactRecSnapPrefix = "qfn_cuda_verifier_gdn_rec_compact_";

    void require(bool condition, const char *message)
    {
        if (!condition)
            throw std::invalid_argument(message);
    }

    bool isSupportedCodebook(int cb) noexcept
    {
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 24 || cb == 25 || cb == 26;
    }

    const std::int32_t *resolveLiveRowsDevicePtr(const std::optional<Qwen4ExpIntInput> &input, DeviceId device)
    {
        if (!input.has_value())
            return nullptr;
        if (const auto *native_in = std::get_if<Qwen4ExpNativeIntInput>(&input->value))
        {
            require(native_in->owner == device && native_in->data != nullptr && native_in->capacity >= 1,
                "RetainedCUDAGroupedVerifierGDN live_rows native input owner mismatch");
            return native_in->data;
        }
        if (const auto *arena_in = std::get_if<Qwen4ExpIntBinding>(&input->value))
        {
            require(arena_in->tensor != nullptr, "RetainedCUDAGroupedVerifierGDN live_rows arena tensor missing");
            const auto *base = static_cast<const std::uint8_t *>(arena_in->tensor->gpu_data_ptr());
            require(base != nullptr, "RetainedCUDAGroupedVerifierGDN live_rows arena tensor not device-resident");
            return reinterpret_cast<const std::int32_t *>(base + arena_in->byteOffset);
        }
        return nullptr;
    }

    std::string workspaceStableId(const std::string &ns, int layer_idx)
    {
        const std::string layer_id = "layer" + std::to_string(layer_idx);
        if (ns.empty() || ns == layer_id)
            return layer_id;
        return ns + "_" + layer_id;
    }

    bool bindVerifierProjection(
        ITensorGemm *engine,
        float *output,
        int n,
        int k,
        int sm_count,
        native::VerifierProjection &proj)
    {
        proj = {};
        if (!engine || !output) return false;
        DeviceNativeQuantisedMatrixDesc desc{};
        if (engine->exportNativeQuantisedMatrixDesc(desc) &&
            desc.valid() && desc.n == n && desc.k == k &&
            isSupportedCodebook(desc.codebook_id) &&
            desc.source_identity_present)
        {
            int ordered = 0, partitions = 0;
            if (!cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                    desc.source_codebook_id, n, k, sm_count, &ordered, &partitions) ||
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
        DeviceId device,
        int n,
        int k,
        bool allow_floating)
    {
        if (!store || !ref || ref->device != device) return false;
        ITensorGemm *eng = store->gemmKernel(*ref);
        if (!eng) return false;
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (eng->inspectPreparedNativeQuantisedMatrixDesc(qdesc) &&
            qdesc.n == n && qdesc.k == k && isSupportedCodebook(qdesc.codebook_id))
            return true;
        if (allow_floating)
        {
            ContiguousFloatingPointWeightDescriptor fdesc{};
            if (eng->exportContiguousFloatingPointWeights(fdesc) && fdesc.valid() &&
                fdesc.n == n && fdesc.k == k &&
                (fdesc.type == TensorType::FP16 || fdesc.type == TensorType::BF16 || fdesc.type == TensorType::FP32))
                return true;
        }
        return false;
    }

    struct GroupedVerifierGDNDeclaration
    {
        DeviceId device;
        int row_capacity = 0;
        int hidden = 0;
        int low_rank = 0;
        float hc_eps = 1e-6f;
        Qwen4ExpStageRows hc_rows{};

        std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> prev_write;
        Qwen4ExpPrimitiveStage::BranchRMSNorm branch_norm;
        std::optional<GEMMStage::Params> injection;
        GEMMStage::Params hc_down;
        std::optional<Qwen4ExpPrimitiveStage::ResidualDown> hc_activation;
        GEMMStage::Params hc_up;
        Qwen4ExpPrimitiveStage::ResidualRead read;
        GDNProjectionStage::Params gdn_proj;
        ShortConv1dStage::Params conv;
        GDNRecurrenceStage::Params rec;
        GatedRMSNormStage::Params norm;
        GEMMStage::Params out_proj;
    };

    class RetainedCUDAGroupedVerifierGDNStage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        explicit RetainedCUDAGroupedVerifierGDNStage(GroupedVerifierGDNDeclaration decl)
            : IComputeStage(decl.device), decl_(std::move(decl))
        {
            require(device().is_cuda() && decl_.row_capacity >= 1 && decl_.row_capacity <= native::kMaxVerifierRows &&
                decl_.hidden > 0 && (decl_.hidden % 64) == 0 &&
                decl_.low_rank > 0 && (decl_.low_rank % 32) == 0,
                "RetainedCUDAGroupedVerifierGDN requires valid CUDA M=1..16 geometry");

            const int conv_req_rows = std::max(decl_.conv.verifier_state_capture_rows, decl_.conv.speculative_state_slot_rows);
            const int rec_req_rows = std::max(decl_.rec.verifier_state_capture_rows, decl_.rec.speculative_state_slot_rows);
            if (conv_req_rows > 0 || rec_req_rows > 0 || decl_.rec.gpu_retained_workspace.has_value())
                capture_rows_ = decl_.row_capacity;

            conv_state_size_ = decl_.conv.channels * (decl_.conv.kernel_size - 1);
            conv_snap_bank_ = std::string(ShortConv1dStage::WS_SPECULATIVE_STATE_SLOTS) + "_" +
                workspaceStableId(decl_.conv.workspace_namespace, decl_.conv.layer_idx);
            rec_snap_bank_ = std::string(kCompactRecSnapPrefix) +
                workspaceStableId(decl_.rec.workspace_namespace, decl_.rec.layer_idx);

            auto addInput = [&](TensorBase *t, BufferId id, std::size_t elems) {
                require(t && t->native_type() == TensorType::FP32, "RetainedCUDAGroupedVerifierGDN input must be FP32");
                if (std::none_of(inputs_.begin(), inputs_.end(), [&](const Port &p) { return p.tensor == t; }))
                    inputs_.push_back({t, id, elems * sizeof(float), {}});
            };
            auto addOutput = [&](TensorBase *t, BufferId id, std::size_t elems) {
                require(t && t->native_type() == TensorType::FP32, "RetainedCUDAGroupedVerifierGDN output must be FP32");
                if (std::none_of(outputs_.begin(), outputs_.end(), [&](const Port &p) { return p.tensor == t; }))
                    outputs_.push_back({t, id, elems * sizeof(float), {}});
            };

            const std::size_t M = static_cast<std::size_t>(decl_.row_capacity);
            const std::size_t H = static_cast<std::size_t>(decl_.hidden);
            const std::size_t R = static_cast<std::size_t>(decl_.low_rank);

            if (decl_.prev_write)
            {
                addInput(decl_.prev_write->residual.tensor, decl_.prev_write->residual.buffer, M * 4u * H);
                addInput(decl_.prev_write->block.tensor, decl_.prev_write->block.buffer, M * H);
                addInput(decl_.prev_write->gateLogits.tensor, decl_.prev_write->gateLogits.buffer, M * 4u);
                addOutput(decl_.prev_write->output.tensor, decl_.prev_write->output.buffer, M * 4u * H);
            }
            else
            {
                addInput(decl_.branch_norm.input.tensor, decl_.branch_norm.input.buffer, M * 4u * H);
            }
            addOutput(decl_.branch_norm.output.tensor, decl_.branch_norm.output.buffer, M * 4u * H);
            if (decl_.injection)
                addOutput(dynamic_cast<TensorBase *>(decl_.injection->C), *decl_.injection->c_buffer_id, M * 4u);
            addOutput(dynamic_cast<TensorBase *>(decl_.hc_down.C), *decl_.hc_down.c_buffer_id, M * R);
            if (decl_.hc_activation)
                addOutput(decl_.hc_activation->output.tensor, decl_.hc_activation->output.buffer, M * R);
            else if (decl_.hc_up.hc_residual_down)
                addOutput(decl_.hc_up.hc_residual_down->activated, decl_.hc_up.hc_residual_down->buffer, M * R);
            addOutput(dynamic_cast<TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id, M * 4u * H);
            addOutput(decl_.read.output.tensor, decl_.read.output.buffer, M * H);

            addOutput(dynamic_cast<TensorBase *>(decl_.gdn_proj.output_qkv), *decl_.gdn_proj.output_qkv_buffer_id,
                M * static_cast<std::size_t>(decl_.gdn_proj.n_qkv));
            addOutput(dynamic_cast<TensorBase *>(decl_.gdn_proj.output_z), *decl_.gdn_proj.output_z_buffer_id,
                M * static_cast<std::size_t>(decl_.gdn_proj.n_z));
            addOutput(dynamic_cast<TensorBase *>(decl_.gdn_proj.output_a), *decl_.gdn_proj.output_a_buffer_id,
                M * static_cast<std::size_t>(decl_.gdn_proj.n_a));
            addOutput(dynamic_cast<TensorBase *>(decl_.gdn_proj.output_b), *decl_.gdn_proj.output_b_buffer_id,
                M * static_cast<std::size_t>(decl_.gdn_proj.n_b));

            addOutput(dynamic_cast<TensorBase *>(decl_.conv.output), *decl_.conv.output_buffer_id,
                M * static_cast<std::size_t>(decl_.conv.channels));
            addOutput(dynamic_cast<TensorBase *>(decl_.rec.output), *decl_.rec.output_buffer_id,
                M * static_cast<std::size_t>(decl_.gdn_proj.n_z));
            addOutput(dynamic_cast<TensorBase *>(decl_.out_proj.C), *decl_.out_proj.c_buffer_id, M * H);

            weights_.push_back(const_cast<TensorBase *>(decl_.branch_norm.gain.tensor));
            weights_.push_back(const_cast<ITensor *>(decl_.conv.weight));
            if (decl_.conv.bias) weights_.push_back(const_cast<ITensor *>(decl_.conv.bias));
            weights_.push_back(const_cast<ITensor *>(decl_.rec.A_log));
            weights_.push_back(const_cast<ITensor *>(decl_.rec.dt_bias));
            weights_.push_back(const_cast<ITensor *>(decl_.norm.gamma));
        }

        ComputeStageType type() const override { return ComputeStageType::GDN_PROJECTION; }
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

        bool hasVerifierStateCapture() const override { return capture_rows_ > 0; }
        bool requiresVerifierStateCaptureForPublication() const override { return capture_rows_ > 0; }

        bool restoreVerifierStateCaptureRow(int row, void *stream) override
        {
            if (capture_rows_ <= 0) return false;
            if (row < 0) return true;
            void *s = stream ? stream : stream_;
            if (!s || row >= capture_rows_ || !conv_state_ || !rec_state_ ||
                !conv_snap_ || !rec_snap_)
                return false;
            const auto *conv_src = static_cast<const float *>(conv_snap_->data()) +
                static_cast<std::size_t>(row) * static_cast<std::size_t>(conv_state_size_);
            cudaGDN_gpu_memcpy_async(conv_state_, conv_src, static_cast<std::size_t>(conv_state_size_), s);
            return native::launchCUDAGroupedVerifierGDNRestoreRecurrenceCompactHostRow(
                rec_state_, static_cast<const float *>(rec_snap_->data()),
                row, capture_rows_, decl_.rec.n_heads, device().ordinal, s,
                decl_.rec.kernel->recurrenceStateLayout());
        }

        bool restoreVerifierStateCaptureRowFromDeviceIndex(std::span<const int> row_view, void *stream) override
        {
            if (capture_rows_ <= 0 || row_view.empty() || !row_view.data() || !stream ||
                !conv_state_ || !rec_state_ || !conv_snap_ || !rec_snap_)
                return false;
            if (!cudaGDN_gpu_copy_capture_row_from_device_index(
                    conv_state_, static_cast<const float *>(conv_snap_->data()),
                    row_view.data(), capture_rows_, conv_state_size_, device().ordinal, stream))
                return false;
            return native::launchCUDAGroupedVerifierGDNRestoreRecurrenceCompact(
                rec_state_, static_cast<const float *>(rec_snap_->data()),
                row_view.data(), capture_rows_, decl_.rec.n_heads, device().ordinal, stream,
                decl_.rec.kernel->recurrenceStateLayout());
        }

        bool extractBatchedRestoreEntry(
            native::BatchedGDNRestoreLayerEntry &entry,
            int &row_capacity,
            int &n_v_heads,
            int &conv_state_size,
            int &device_ordinal,
            GDNRecurrenceStateLayout &layout) const noexcept
        {
            if (capture_rows_ <= 0 || !conv_state_ || !rec_state_ ||
                !conv_snap_ || !rec_snap_ || !decl_.rec.kernel ||
                decl_.rec.n_heads <= 0 || conv_state_size_ < 0 ||
                device().ordinal < 0)
                return false;
            entry = {
                .recurrence_state = rec_state_,
                .compact_deltas = static_cast<const float *>(rec_snap_->data()),
                .conv_state = conv_state_,
                .conv_snap = static_cast<const float *>(conv_snap_->data()),
            };
            row_capacity = capture_rows_;
            n_v_heads = decl_.rec.n_heads;
            conv_state_size = conv_state_size_;
            device_ordinal = device().ordinal;
            layout = decl_.rec.kernel->recurrenceStateLayout();
            return true;
        }

        void clearVerifierStateCaptureBindingAfterPublication() override {}

        StageBufferContract bufferContract() const override
        {
            StageBufferContract contract;
            for (const auto &in : inputs_) contract.addInput(in.id);
            for (const auto &out : outputs_) contract.addOutput(out.id);
            for (auto *w : weights_) contract.addWeight(w);
            if (decl_.injection)
                contract.addPreparedWeight(const_cast<ITensor *>(decl_.injection->B),
                    decl_.injection->prepared_store, *decl_.injection->prepared_ref);
            contract.addPreparedWeight(const_cast<ITensor *>(decl_.hc_down.B),
                decl_.hc_down.prepared_store, *decl_.hc_down.prepared_ref);
            contract.addPreparedWeight(const_cast<ITensor *>(decl_.hc_up.B),
                decl_.hc_up.prepared_store, *decl_.hc_up.prepared_ref);
            contract.addPreparedWeight(const_cast<ITensor *>(decl_.gdn_proj.w_qkv),
                decl_.gdn_proj.prepared_store, *decl_.gdn_proj.prepared_ref_qkv);
            contract.addPreparedWeight(const_cast<ITensor *>(decl_.gdn_proj.w_z),
                decl_.gdn_proj.prepared_store, *decl_.gdn_proj.prepared_ref_z);
            contract.addPreparedWeight(const_cast<ITensor *>(decl_.gdn_proj.w_a),
                decl_.gdn_proj.prepared_store, *decl_.gdn_proj.prepared_ref_a);
            contract.addPreparedWeight(const_cast<ITensor *>(decl_.gdn_proj.w_b),
                decl_.gdn_proj.prepared_store, *decl_.gdn_proj.prepared_ref_b);
            contract.addPreparedWeight(const_cast<ITensor *>(decl_.out_proj.B),
                decl_.out_proj.prepared_store, *decl_.out_proj.prepared_ref);
            return contract;
        }

        StageBufferRequirements getBufferRequirements() const override
        {
            StageBufferRequirements req;
            for (std::size_t i = 0; i < inputs_.size(); ++i)
                req.addInput("in_" + std::to_string(i), inputs_[i].tensor->shape(), BufferTensorType::FP32);
            for (std::size_t i = 0; i < outputs_.size(); ++i)
                req.addOutput("out_" + std::to_string(i), outputs_[i].tensor->shape(), BufferTensorType::FP32);
            return req;
        }

        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            WorkspaceRequirements req;
            const std::size_t bytes = native::groupedVerifierGDNScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank, decl_.rec.n_heads);
            req.buffers.emplace_back(kScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            if (capture_rows_ > 0)
            {
                const std::size_t conv_bytes = static_cast<std::size_t>(capture_rows_) *
                    static_cast<std::size_t>(conv_state_size_) * sizeof(float);
                const std::size_t rec_bytes = native::groupedVerifierGDNCompactRecurrenceBytes(
                    capture_rows_, decl_.rec.n_heads);
                req.buffers.emplace_back(conv_snap_bank_, conv_bytes, 256, true);
                req.buffers.emplace_back(rec_snap_bank_, rec_bytes, 256, true);
            }
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            require(!admission_ || workspace_ == workspace,
                "RetainedCUDAGroupedVerifierGDN workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            require(!admission_, "RetainedCUDAGroupedVerifierGDN must retire before workspace unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ &&
                workspace_->device() == device() && reinterpret_cast<std::uintptr_t>(stream) > 2 &&
                !isGraphCaptureActive(),
                "RetainedCUDAGroupedVerifierGDN requires valid participant, workspace, and cold stream");
            if (admission_)
            {
                validateStorage(stream);
                return true;
            }
            setGPUStream(stream);

            for (auto &in : inputs_)
                in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.bytes);
            for (auto &out : outputs_)
                out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.bytes);

            const std::size_t scratch_bytes = native::groupedVerifierGDNScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank, decl_.rec.n_heads);
            scratch_ = workspace_->retainBuffer(kScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedCUDAGroupedVerifierGDN failed to retain scratch");

            if (capture_rows_ > 0)
            {
                const std::size_t conv_bytes = static_cast<std::size_t>(capture_rows_) *
                    static_cast<std::size_t>(conv_state_size_) * sizeof(float);
                const std::size_t rec_bytes = native::groupedVerifierGDNCompactRecurrenceBytes(
                    capture_rows_, decl_.rec.n_heads);
                conv_snap_ = workspace_->retainBuffer(conv_snap_bank_, 0, conv_bytes);
                rec_snap_ = workspace_->retainBuffer(rec_snap_bank_, 0, rec_bytes);
                require(conv_snap_ && conv_snap_->data() && rec_snap_ && rec_snap_->data(),
                    "RetainedCUDAGroupedVerifierGDN failed to retain verifier state snapshot banks");
            }

            const auto &hw = cudaHardwareMetadata().at(device().ordinal);
            auto resolveEngine = [&](PreparedWeightStore *store, const PreparedWeightRef &ref, const ITensor *weight) -> ITensorGemm * {
                require(store && ref.device == device(), "RetainedCUDAGroupedVerifierGDN prepared ref device mismatch");
                const auto b = store->binding(ref);
                ITensorGemm *eng = store->gemmKernel(ref);
                require(b && b->immutable && b->tensor == weight && eng,
                    "RetainedCUDAGroupedVerifierGDN prepared weight binding or engine missing");
                return eng;
            };

            eng_down_ = resolveEngine(decl_.hc_down.prepared_store, *decl_.hc_down.prepared_ref, decl_.hc_down.B);
            eng_up_ = resolveEngine(decl_.hc_up.prepared_store, *decl_.hc_up.prepared_ref, decl_.hc_up.B);
            eng_qkv_ = resolveEngine(decl_.gdn_proj.prepared_store, *decl_.gdn_proj.prepared_ref_qkv, decl_.gdn_proj.w_qkv);
            eng_z_ = resolveEngine(decl_.gdn_proj.prepared_store, *decl_.gdn_proj.prepared_ref_z, decl_.gdn_proj.w_z);
            eng_a_ = resolveEngine(decl_.gdn_proj.prepared_store, *decl_.gdn_proj.prepared_ref_a, decl_.gdn_proj.w_a);
            eng_b_ = resolveEngine(decl_.gdn_proj.prepared_store, *decl_.gdn_proj.prepared_ref_b, decl_.gdn_proj.w_b);
            eng_out_ = resolveEngine(decl_.out_proj.prepared_store, *decl_.out_proj.prepared_ref, decl_.out_proj.B);
            if (decl_.injection)
                eng_inj_ = resolveEngine(decl_.injection->prepared_store, *decl_.injection->prepared_ref, decl_.injection->B);

            const auto *conv_kernel = dynamic_cast<const CUDAShortConvolution *>(decl_.conv.kernel);
            const auto *rec_kernel = dynamic_cast<const CUDAGatedDeltaNet *>(decl_.rec.kernel);
            const int rec_state_size = decl_.rec.n_heads * decl_.rec.d_k * decl_.rec.d_v;
            conv_state_ = conv_kernel ? conv_kernel->borrowedLiveDeviceState(conv_state_size_) : nullptr;
            rec_state_ = rec_kernel ? rec_kernel->borrowedLiveDeviceState(rec_state_size) : nullptr;
            require(conv_state_ && rec_state_,
                "RetainedCUDAGroupedVerifierGDN requires bound CUDA conv and recurrence device state");

            auto fptr = [](const ITensor *t) -> const float * {
                const auto *tb = dynamic_cast<const TensorBase *>(t);
                return tb ? static_cast<const float *>(tb->gpu_data_ptr()) : nullptr;
            };
            auto mptr = [](ITensor *t) -> float * {
                auto *tb = dynamic_cast<TensorBase *>(t);
                return tb ? static_cast<float *>(tb->gpu_data_ptr()) : nullptr;
            };

            const std::int32_t *live_rows = decl_.rec.request_seq_lens_device;
            if (!live_rows && decl_.gdn_proj.verifier_row_range)
                live_rows = decl_.gdn_proj.verifier_row_range->countOwner();
            if (!live_rows && decl_.gdn_proj.prefill_live_rows)
                live_rows = decl_.gdn_proj.prefill_live_rows->countOwner();
            if (!live_rows)
                live_rows = resolveLiveRowsDevicePtr(decl_.hc_rows.liveRows, device());

            native::GroupedVerifierGDNInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = live_rows;
            inv.hidden = decl_.hidden;
            inv.low_rank = decl_.low_rank;
            inv.hc_eps = decl_.hc_eps;

            if (decl_.prev_write)
            {
                inv.has_previous_write = true;
                inv.prev_write_residual = fptr(decl_.prev_write->residual.tensor);
                inv.prev_write_block = fptr(decl_.prev_write->block.tensor);
                inv.prev_write_gates = fptr(decl_.prev_write->gateLogits.tensor);
                inv.trunk_out = mptr(decl_.prev_write->output.tensor);
            }
            else
            {
                inv.has_previous_write = false;
                inv.trunk_out = mptr(decl_.branch_norm.input.tensor);
            }
            inv.norm_gain = fptr(decl_.branch_norm.gain.tensor);
            inv.normalized_out = mptr(decl_.branch_norm.output.tensor);

            if (decl_.injection)
            {
                inv.injection_out = mptr(decl_.injection->C);
                if (!exportFloatOperand(eng_inj_, 4, 4 * decl_.hidden, inv.hc_injection))
                {
                    inv.hc_injection.encoding = native::WeightEncoding::NativeQuantised;
                    require(bindVerifierProjection(eng_inj_, inv.injection_out, 4, 4 * decl_.hidden, hw.sm_count, inv.hc_injection_quant),
                        "RetainedCUDAGroupedVerifierGDN unsupported HC injection encoding");
                }
            }

            require(bindVerifierProjection(eng_down_, mptr(decl_.hc_down.C), decl_.low_rank, 4 * decl_.hidden, hw.sm_count, inv.hc_down),
                "RetainedCUDAGroupedVerifierGDN unsupported HC down encoding");
            inv.activated_down_out = decl_.hc_activation
                ? mptr(decl_.hc_activation->output.tensor)
                : (decl_.hc_up.hc_residual_down
                       ? mptr(decl_.hc_up.hc_residual_down->activated) : mptr(decl_.hc_down.C));
            if (!(eng_up_->exportNativeQuantisedMatrixDesc(inv.hc_up_weights) &&
                  inv.hc_up_weights.valid() && inv.hc_up_weights.n == 4 * decl_.hidden &&
                  inv.hc_up_weights.k == decl_.low_rank && isSupportedCodebook(inv.hc_up_weights.codebook_id)))
            {
                inv.hc_up_weights = {};
                require(exportFloatOperand(eng_up_, 4 * decl_.hidden, decl_.low_rank, inv.hc_up_float),
                    "RetainedCUDAGroupedVerifierGDN unsupported HC up encoding");
            }
            inv.read_logits_out = mptr(decl_.hc_up.C);
            inv.mixed_out = mptr(decl_.read.output.tensor);

            require(bindVerifierProjection(eng_qkv_, mptr(decl_.gdn_proj.output_qkv), decl_.gdn_proj.n_qkv, decl_.hidden, hw.sm_count, inv.qkv),
                "RetainedCUDAGroupedVerifierGDN unsupported GDN QKV encoding");
            require(bindVerifierProjection(eng_z_, mptr(decl_.gdn_proj.output_z), decl_.gdn_proj.n_z, decl_.hidden, hw.sm_count, inv.z),
                "RetainedCUDAGroupedVerifierGDN unsupported GDN Z encoding");

            inv.alpha_output = mptr(decl_.gdn_proj.output_a);
            inv.beta_output = mptr(decl_.gdn_proj.output_b);
            {
                ContiguousFloatingPointWeightDescriptor fa{}, fb{};
                if (eng_a_->exportContiguousFloatingPointWeights(fa) && fa.valid() && fa.type == TensorType::FP16 &&
                    eng_a_->floatingActivationOperandPrecision() == FloatingActivationOperandPrecision::FP16RNE)
                    inv.alpha_weights = static_cast<const std::uint16_t *>(fa.data);
                else if (!exportFloatOperand(eng_a_, decl_.gdn_proj.n_a, decl_.hidden, inv.alpha_alt))
                {
                    inv.alpha_alt.encoding = native::WeightEncoding::NativeQuantised;
                    require(bindVerifierProjection(eng_a_, inv.alpha_output, decl_.gdn_proj.n_a, decl_.hidden, hw.sm_count, inv.alpha_quant) &&
                            !inv.alpha_quant.isFloating(),
                        "RetainedCUDAGroupedVerifierGDN unsupported alpha weight encoding");
                }

                if (eng_b_->exportContiguousFloatingPointWeights(fb) && fb.valid() && fb.type == TensorType::FP16 &&
                    eng_b_->floatingActivationOperandPrecision() == FloatingActivationOperandPrecision::FP16RNE)
                    inv.beta_weights = static_cast<const std::uint16_t *>(fb.data);
                else if (!exportFloatOperand(eng_b_, decl_.gdn_proj.n_b, decl_.hidden, inv.beta_alt))
                {
                    inv.beta_alt.encoding = native::WeightEncoding::NativeQuantised;
                    require(bindVerifierProjection(eng_b_, inv.beta_output, decl_.gdn_proj.n_b, decl_.hidden, hw.sm_count, inv.beta_quant) &&
                            !inv.beta_quant.isFloating(),
                        "RetainedCUDAGroupedVerifierGDN unsupported beta weight encoding");
                }
            }

            inv.conv_weight = fptr(decl_.conv.weight);
            inv.conv_bias = decl_.conv.bias ? fptr(decl_.conv.bias) : nullptr;
            inv.conv_state = conv_state_;
            inv.conv_state_snapshots = conv_snap_ ? static_cast<float *>(conv_snap_->data()) : nullptr;
            inv.gdn_recurrence_in = mptr(decl_.conv.output);
            inv.A_log = fptr(decl_.rec.A_log);
            inv.dt_bias = fptr(decl_.rec.dt_bias);
            inv.recurrence_state = rec_state_;
            inv.serving_seats = decl_.conv.serving_seats;
            inv.conv_seat_stride = static_cast<std::size_t>(conv_state_size_);
            inv.rec_seat_stride = static_cast<std::size_t>(rec_state_size);
            inv.serving_request_count = decl_.conv.serving_seats ? std::max(1, decl_.conv.request_count) : 1;
            inv.serving_width = decl_.conv.serving_seats
                ? (decl_.conv.request_seq_len > 0 ? decl_.conv.request_seq_len : decl_.row_capacity / inv.serving_request_count)
                : 0;
            if (decl_.conv.serving_drafts)
            {
                inv.serving_conv_trace = conv_kernel ? conv_kernel->borrowedDraftTrace() : nullptr;
                inv.serving_rec_trace = rec_kernel ? rec_kernel->borrowedDraftTrace() : nullptr;
                require(inv.serving_conv_trace && inv.serving_rec_trace,
                    "RetainedCUDAGroupedVerifierGDN serving drafts require bound conv and recurrence traces");
            }
            inv.state_layout = decl_.rec.kernel->recurrenceStateLayout();
            inv.recurrence_state_snapshots = nullptr;
            inv.recurrence_compact_deltas = rec_snap_ ? static_cast<float *>(rec_snap_->data()) : nullptr;
            inv.attn_output = mptr(decl_.rec.output);
            inv.ssm_norm_gamma = fptr(decl_.norm.gamma);
            inv.ssm_norm_eps = decl_.norm.eps;
            inv.ssm_norm_subtract_one = decl_.norm.subtract_one;
            inv.ssm_norm_activation = decl_.norm.gate_activation;
            inv.n_k_heads = decl_.rec.n_k_heads;
            inv.n_v_heads = decl_.rec.n_heads;
            inv.global_v_offset = decl_.rec.global_v_head_offset;
            inv.use_qk_l2norm = decl_.rec.use_qk_l2norm;

            require(bindVerifierProjection(eng_out_, mptr(decl_.out_proj.C), decl_.hidden, decl_.gdn_proj.n_z, hw.sm_count, inv.ssm_out),
                "RetainedCUDAGroupedVerifierGDN unsupported ssm_out encoding");

            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            workspace_id_ = workspace_->id();
            admission_ = native::prepareCUDAGroupedVerifierGDN(device(), inv, workspace_id_);
            stream_ = stream;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedCUDAGroupedVerifierGDN participant changed");
            const auto execution = gpuExecution();
            validateStorage(execution.nativeStream());
            for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
            for (auto *w : weights_) execution.requirePreparedInput(w);
            for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);

            native::launchCUDAGroupedVerifierGDN(*admission_, execution.nativeStream(), workspace_id_);

            if (decl_.rec.sequence_state_cache &&
                !decl_.rec.sequence_state_cache->advanceRecurrentSequenceState(
                    decl_.rec.layer_idx, decl_.rec.request_count,
                    decl_.rec.seq_len == 1 ? nullptr : decl_.rec.request_seq_lens_device,
                    decl_.rec.request_seq_len > 0 ? decl_.rec.request_seq_len : decl_.rec.seq_len,
                    execution.nativeStream()))
            {
                throw std::runtime_error("RetainedCUDAGroupedVerifierGDN recurrent sequence frontier advance failed");
            }

            for (const auto &out : outputs_) execution.publish(out.tensor);

            PerfStatsCollector::addCounter("qfn_cuda_megakernel",
                "cuda_grouped_verifier_gdn_megakernel_calls", 1.0,
                "graph_capture", device().toString(),
                {{"row_cap", std::to_string(decl_.row_capacity)},
                 {"n_v_heads", std::to_string(decl_.rec.n_heads)},
                 {"compat", native::isVerifierGDNCompatCodebookMode(admission_->mode) ? "1" : "0"}});
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t sig = 0x475647444E435544ull; // "GVGDNCUD"
            const auto mix = [&](std::uint64_t v) { sig = (sig ^ v) * 1099511628211ull; };
            mix(static_cast<std::uint64_t>(decl_.row_capacity));
            mix(static_cast<std::uint64_t>(decl_.hidden));
            mix(static_cast<std::uint64_t>(decl_.low_rank));
            mix(static_cast<std::uint64_t>(decl_.rec.n_k_heads));
            mix(static_cast<std::uint64_t>(decl_.rec.n_heads));
            mix(static_cast<std::uint64_t>(capture_rows_));
            mix(decl_.prev_write.has_value() ? 1ull : 0ull);
            mix(decl_.injection.has_value() ? 1ull : 0ull);
            if (admission_)
            {
                validateStorage(stream_);
                const auto &inv = admission_->invocation;
                mix(static_cast<std::uint64_t>(admission_->mode));
                mix(admission_->grid);
                mix(reinterpret_cast<std::uintptr_t>(inv.live_rows));
                mix(reinterpret_cast<std::uintptr_t>(inv.scratch));
                mix(reinterpret_cast<std::uintptr_t>(inv.conv_state));
                mix(reinterpret_cast<std::uintptr_t>(inv.recurrence_state));
                mix(reinterpret_cast<std::uintptr_t>(inv.serving_seats));
                mix(static_cast<std::uint64_t>(inv.conv_seat_stride));
                mix(static_cast<std::uint64_t>(inv.rec_seat_stride));
                mix(static_cast<std::uint64_t>(inv.serving_request_count));
                mix(static_cast<std::uint64_t>(inv.serving_width));
                mix(reinterpret_cast<std::uintptr_t>(inv.serving_conv_trace));
                mix(reinterpret_cast<std::uintptr_t>(inv.serving_rec_trace));
                mix(reinterpret_cast<std::uintptr_t>(inv.conv_state_snapshots));
                mix(reinterpret_cast<std::uintptr_t>(inv.recurrence_compact_deltas));
                mix(static_cast<std::uint64_t>(inv.hc_down.encoding));
                mix(reinterpret_cast<std::uintptr_t>(inv.hc_down.floating_weights));
                mix(static_cast<std::uint64_t>(inv.hc_up_float.encoding));
                mix(reinterpret_cast<std::uintptr_t>(inv.hc_up_float.floating_weights));
                mix(static_cast<std::uint64_t>(inv.qkv.encoding));
                mix(reinterpret_cast<std::uintptr_t>(inv.qkv.floating_weights));
                mix(static_cast<std::uint64_t>(inv.z.encoding));
                mix(reinterpret_cast<std::uintptr_t>(inv.z.floating_weights));
                mix(static_cast<std::uint64_t>(inv.ssm_out.encoding));
                mix(reinterpret_cast<std::uintptr_t>(inv.ssm_out.floating_weights));
                mix(reinterpret_cast<std::uintptr_t>(inv.alpha_quant.weights.payload));
                mix(reinterpret_cast<std::uintptr_t>(inv.beta_quant.weights.payload));
                mix(reinterpret_cast<std::uintptr_t>(stream_));
                mix(workspace_id_);
                for (const auto &in : inputs_) mix(reinterpret_cast<std::uintptr_t>(in.tensor->gpu_data_ptr()));
                for (const auto &out : outputs_) mix(reinterpret_cast<std::uintptr_t>(out.tensor->gpu_data_ptr()));
            }
            return sig ? sig : 1ull;
        }

        void invalidateKernelDynamicState() override
        {
            admission_.reset();
            scratch_.reset();
            conv_snap_.reset();
            rec_snap_.reset();
            for (auto &in : inputs_) in.lease.reset();
            for (auto &out : outputs_) out.lease.reset();
            eng_down_ = eng_up_ = eng_qkv_ = eng_z_ = eng_a_ = eng_b_ = eng_out_ = eng_inj_ = nullptr;
            conv_state_ = nullptr;
            rec_state_ = nullptr;
            stream_ = nullptr;
            workspace_id_ = 0;
        }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addScalarInt("cuda_grouped_verifier_gdn", 1);
            info.addScalarInt("capture_rows", capture_rows_);
            for (const auto &out : outputs_)
                info.addOutput("output", out.tensor,
                    static_cast<std::size_t>(decl_.row_capacity), out.tensor->cols());
            return info;
        }

    private:
        struct Port
        {
            TensorBase *tensor = nullptr;
            BufferId id{};
            std::size_t bytes = 0;
            std::shared_ptr<const CapturedDeviceStorageLease> lease;
        };

        void validateStorage(void *stream) const
        {
            require(admission_ && stream == stream_ && workspace_ &&
                workspace_->id() == workspace_id_ &&
                workspace_->getBuffer(kScratchBank) == scratch_->data(),
                "RetainedCUDAGroupedVerifierGDN captured stream or workspace generation changed");
            if (capture_rows_ > 0)
            {
                require(conv_snap_ && workspace_->getBuffer(conv_snap_bank_) == conv_snap_->data() &&
                    rec_snap_ && workspace_->getBuffer(rec_snap_bank_) == rec_snap_->data(),
                    "RetainedCUDAGroupedVerifierGDN snapshot workspace changed");
            }
            for (const auto &in : inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.bytes);
            for (const auto &out : outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.bytes);
            const auto *conv_kernel = dynamic_cast<const CUDAShortConvolution *>(decl_.conv.kernel);
            const auto *rec_kernel = dynamic_cast<const CUDAGatedDeltaNet *>(decl_.rec.kernel);
            require(conv_kernel &&
                conv_kernel->borrowedLiveDeviceState(conv_state_size_) == conv_state_ &&
                rec_kernel &&
                rec_kernel->borrowedLiveDeviceState(decl_.rec.n_heads * decl_.rec.d_k * decl_.rec.d_v) == rec_state_,
                "RetainedCUDAGroupedVerifierGDN live recurrent state owner changed");
        }

        GroupedVerifierGDNDeclaration decl_;
        int capture_rows_ = 0;
        int conv_state_size_ = 0;
        std::string conv_snap_bank_;
        std::string rec_snap_bank_;
        std::vector<Port> inputs_;
        std::vector<Port> outputs_;
        std::vector<ITensor *> weights_;
        ITensorGemm *eng_down_ = nullptr;
        ITensorGemm *eng_up_ = nullptr;
        ITensorGemm *eng_qkv_ = nullptr;
        ITensorGemm *eng_z_ = nullptr;
        ITensorGemm *eng_a_ = nullptr;
        ITensorGemm *eng_b_ = nullptr;
        ITensorGemm *eng_out_ = nullptr;
        ITensorGemm *eng_inj_ = nullptr;
        float *conv_state_ = nullptr;
        float *rec_state_ = nullptr;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::uint64_t workspace_id_ = 0;
        void *stream_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> scratch_;
        std::shared_ptr<const WorkspaceBufferLease> conv_snap_;
        std::shared_ptr<const WorkspaceBufferLease> rec_snap_;
        std::optional<native::GroupedVerifierGDNAdmission> admission_;
    };
} // namespace

bool lowerRetainedCUDAGroupedVerifierGDN(
    ComputeGraph &graph,
    const std::string &gdnProjectionName,
    const std::string &previousInputBoundary)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const auto *target = graph.getNode(gdnProjectionName);
    const auto *projection = target ? dynamic_cast<const GDNProjectionStage *>(target->stage.get()) : nullptr;
    if (!projection) return false;
    const auto &pp = projection->getParams();
    if (!pp.device_id.is_cuda() || pp.m < 1 || pp.m > native::kMaxVerifierRows ||
        pp.k <= 0 || (pp.k % 64) != 0 ||
        pp.qkv_operand_precision != QuantizedActivationOperandPrecision::SingleQ8 ||
        !pp.input || !pp.input_buffer_id || !pp.prepared_store ||
        !pp.output_qkv || !pp.output_qkv_buffer_id ||
        !pp.output_z || !pp.output_z_buffer_id ||
        !pp.output_a || !pp.output_a_buffer_id ||
        !pp.output_b || !pp.output_b_buffer_id)
    {
        return false;
    }

    std::string read_name;
    for (const auto &dep : target->dependencies)
    {
        const auto *node = graph.getNode(dep);
        const auto *prim = node ? dynamic_cast<const Primitive *>(node->stage.get()) : nullptr;
        const auto *read = prim ? std::get_if<Primitive::ResidualRead>(&prim->getParams().operation) : nullptr;
        if (read && read->output.tensor == pp.input && read->output.buffer == *pp.input_buffer_id &&
            read->output.byteOffset == 0)
        {
            if (!read_name.empty()) return false;
            read_name = dep;
        }
    }
    if (read_name.empty()) return false;

    const auto *boundary = previousInputBoundary.empty() ? nullptr : graph.getNode(previousInputBoundary);
    const auto *boundary_prim = boundary ? dynamic_cast<const Primitive *>(boundary->stage.get()) : nullptr;
    const auto *boundary_write = boundary_prim
        ? std::get_if<Primitive::ResidualWrite>(&boundary_prim->getParams().operation) : nullptr;

    Qwen4ExpFullNativeHCRegion region;
    try
    {
        const auto hc_arith = pp.force_decode_equivalent_verifier_prefill
            ? Qwen4ExpProjectionArithmetic::DecodeEquivalentVerifier
            : Qwen4ExpProjectionArithmetic::Ordinary;
        region = Qwen4ExpHyperconnectionBuilder::describeFullNativeReadRegion(
            graph, previousInputBoundary, read_name, Qwen4ExpHCInjectionOwnership::DiscoverInRegion,
            hc_arith);
    }
    catch (...)
    {
        return false;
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
        if (!act || act_stage->getParams().rows.capacity != pp.m || act->lowRank != dp.n ||
            act->input.byteOffset != 0 || act->output.byteOffset != 0 ||
            !up.B || (up.B->native_type() != TensorType::FP16 &&
                      up.B->native_type() != TensorType::BF16 &&
                      up.B->native_type() != TensorType::FP32))
            return false;
        hc_act_op = *act;
    }

    if (norm_stage->getParams().rows.capacity != pp.m ||
        dp.m != pp.m || up.m != pp.m || dp.n <= 0 || (dp.n % 32) != 0 ||
        dp.k != 4 * pp.k || up.n != 4 * pp.k || up.k != dp.n ||
        !dp.C || !dp.c_buffer_id || !up.C || !up.c_buffer_id ||
        norm_op->input.byteOffset != 0 || norm_op->output.byteOffset != 0 ||
        read_op->output.byteOffset != 0 || read_op->gateLogits.byteOffset != 0)
    {
        return false;
    }

    std::optional<Primitive::ResidualWrite> prev_write_op;
    if (boundary_write &&
        boundary_write->output.tensor == norm_op->input.tensor &&
        boundary_write->output.buffer == norm_op->input.buffer &&
        boundary_write->output.byteOffset == 0 &&
        boundary_write->residual.byteOffset == 0 &&
        boundary_write->block.byteOffset == 0 &&
        boundary_write->gateLogits.byteOffset == 0 &&
        boundary_prim->getParams().rows.capacity == pp.m &&
        std::find(norm_node->dependencies.begin(), norm_node->dependencies.end(),
            previousInputBoundary) != norm_node->dependencies.end())
    {
        prev_write_op = *boundary_write;
    }
    else
    {
        region.previous_write.clear();
    }

    std::optional<GEMMStage::Params> inj_params;
    if (!region.injection.empty() && region.injection != graph.terminalNode())
    {
        const auto *inj_node = graph.getNode(region.injection);
        const auto *inj_stage = inj_node ? dynamic_cast<const GEMMStage *>(inj_node->stage.get()) : nullptr;
        if (inj_stage)
        {
            const auto &ip = inj_stage->getParams();
            if (ip.device_id == pp.device_id && ip.m == pp.m && ip.n == 4 && ip.k == 4 * pp.k &&
                ip.A == norm_op->output.tensor && ip.C && ip.c_buffer_id &&
                !ip.bias && !ip.bias_tensor && ip.alpha == 1.0f && ip.beta == 0.0f &&
                isEngineSupported(ip.prepared_store, ip.prepared_ref, pp.device_id, 4, 4 * pp.k, true))
            {
                inj_params = ip;
            }
            else
            {
                region.injection.clear();
            }
        }
        else
        {
            region.injection.clear();
        }
    }
    else
    {
        region.injection.clear();
    }

    const auto proj_consumers = graph.directConsumersOf(gdnProjectionName);
    if (proj_consumers.size() != 1) return false;
    const std::string conv_name = proj_consumers[0];
    const auto *conv_node = graph.getNode(conv_name);
    const auto *conv_stage = conv_node ? dynamic_cast<const ShortConv1dStage *>(conv_node->stage.get()) : nullptr;
    if (!conv_stage) return false;

    const auto conv_consumers = graph.directConsumersOf(conv_name);
    if (conv_consumers.size() != 1) return false;
    const std::string rec_name = conv_consumers[0];
    const auto *rec_node = graph.getNode(rec_name);
    const auto *rec_stage = rec_node ? dynamic_cast<const GDNRecurrenceStage *>(rec_node->stage.get()) : nullptr;
    if (!rec_stage) return false;

    const auto rec_consumers = graph.directConsumersOf(rec_name);
    if (rec_consumers.size() != 1) return false;

    std::string gated_norm_name;
    std::string out_proj_name;
    const ComputeNode *out_node = nullptr;
    const GEMMStage *out_stage = nullptr;
    GatedRMSNormStage::Params gn{};

    const auto *rec_next_node = graph.getNode(rec_consumers[0]);
    if (const auto *gn_stage = rec_next_node
            ? dynamic_cast<const GatedRMSNormStage *>(rec_next_node->stage.get()) : nullptr)
    {
        gated_norm_name = rec_consumers[0];
        gn = gn_stage->getParams();
        const auto gn_consumers = graph.directConsumersOf(gated_norm_name);
        if (gn_consumers.size() != 1) return false;
        out_proj_name = gn_consumers[0];
        out_node = graph.getNode(out_proj_name);
        out_stage = out_node ? dynamic_cast<const GEMMStage *>(out_node->stage.get()) : nullptr;
    }
    else if (const auto *direct_out = rec_next_node
            ? dynamic_cast<const GEMMStage *>(rec_next_node->stage.get()) : nullptr)
    {
        if (!direct_out->getParams().gated_norm.has_value()) return false;
        out_proj_name = rec_consumers[0];
        out_node = rec_next_node;
        out_stage = direct_out;
        const auto &embedded = *direct_out->getParams().gated_norm;
        gn.device_id = pp.device_id;
        gn.input = rec_stage->getParams().output;
        gn.output = rec_stage->getParams().output;
        gn.gate = const_cast<ITensor *>(embedded.gate);
        gn.gamma = embedded.gamma;
        gn.eps = embedded.parameters.eps;
        gn.subtract_one = embedded.parameters.subtract_one;
        gn.seq_len = pp.m;
        gn.feature_dim = pp.n_z;
        gn.norm_dim = embedded.parameters.norm_dim;
        gn.gate_activation = embedded.parameters.activation;
    }
    if (!out_node || !out_stage) return false;

    const bool out_deps_closed = std::all_of(
        out_node->dependencies.begin(), out_node->dependencies.end(),
        [&](const std::string &dep) {
            return dep == gdnProjectionName || dep == conv_name ||
                   dep == rec_name || (!gated_norm_name.empty() && dep == gated_norm_name);
        });
    if (!out_deps_closed) return false;

    const auto &cp = conv_stage->getParams();
    const auto &rp = rec_stage->getParams();
    const auto &op = out_stage->getParams();
    const bool is_serving = (cp.serving_seats != nullptr);
    const int req_cnt = std::max(1, cp.request_count);
    const int req_w = cp.request_seq_len > 0 ? cp.request_seq_len : (pp.m / req_cnt);
    if (cp.device_id != pp.device_id || rp.device_id != pp.device_id ||
        gn.device_id != pp.device_id || op.device_id != pp.device_id ||
        cp.seq_len != pp.m || cp.request_count != rp.request_count ||
        (!is_serving && cp.request_count != 1) ||
        (is_serving && (cp.request_count < 1 || req_cnt * req_w != pp.m || cp.request_seq_len != rp.request_seq_len)) ||
        cp.kernel_size != 4 ||
        cp.channels != pp.n_qkv || (pp.n_qkv & 7) != 0 ||
        cp.input != pp.output_qkv || !cp.output || !cp.output_buffer_id || !cp.weight ||
        cp.serving_seats != rp.serving_seats || cp.serving_drafts != rp.serving_drafts ||
        (!is_serving && (cp.serving_drafts || rp.serving_drafts)) ||
        (is_serving &&
         (cp.verifier_state_capture_rows != 0 || rp.verifier_state_capture_rows != 0 ||
          cp.speculative_state_slot_rows != 0 || rp.speculative_state_slot_rows != 0 ||
          rp.gpu_retained_workspace.has_value())) ||
        dynamic_cast<const CUDAShortConvolution *>(cp.kernel) == nullptr ||
        rp.seq_len != pp.m || rp.d_k != 128 || rp.d_v != 128 ||
        rp.n_heads != pp.n_a || rp.n_heads != pp.n_b || rp.n_heads <= 0 ||
        rp.n_heads * 128 != pp.n_z || (pp.n_z & 7) != 0 ||
        rp.n_k_heads <= 0 || 2 * rp.n_k_heads * 128 + rp.n_heads * 128 != pp.n_qkv ||
        rp.Q != cp.output || rp.K != cp.output || rp.V != cp.output ||
        rp.alpha != pp.output_a || rp.beta != pp.output_b ||
        !rp.A_log || !rp.dt_bias || !rp.output || !rp.output_buffer_id ||
        dynamic_cast<const CUDAGatedDeltaNet *>(rp.kernel) == nullptr ||
        !validGDNRecurrenceStateLayout(rp.kernel->recurrenceStateLayout()) ||
        gn.seq_len != pp.m || gn.feature_dim != pp.n_z || gn.norm_dim != 128 ||
        gn.input != rp.output || gn.output != rp.output || gn.gate != pp.output_z ||
        !gn.gamma || gn.gamma->numel() != 128 ||
        !std::isfinite(gn.eps) || gn.eps <= 0.0f ||
        op.m != pp.m || op.n != pp.k || op.k != pp.n_z ||
        op.A != gn.output || !op.B || !op.C || !op.c_buffer_id ||
        op.bias != nullptr || op.bias_tensor != nullptr ||
        op.alpha != 1.0f || op.beta != 0.0f)
    {
        return false;
    }

    if (!isEngineSupported(dp.prepared_store, dp.prepared_ref, pp.device_id, dp.n, dp.k, true) ||
        !isEngineSupported(up.prepared_store, up.prepared_ref, pp.device_id, up.n, up.k, true) ||
        !isEngineSupported(pp.prepared_store, pp.prepared_ref_qkv, pp.device_id, pp.n_qkv, pp.k, true) ||
        !isEngineSupported(pp.prepared_store, pp.prepared_ref_z, pp.device_id, pp.n_z, pp.k, true) ||
        !isEngineSupported(pp.prepared_store, pp.prepared_ref_a, pp.device_id, pp.n_a, pp.k, true) ||
        !isEngineSupported(pp.prepared_store, pp.prepared_ref_b, pp.device_id, pp.n_b, pp.k, true) ||
        !isEngineSupported(op.prepared_store, op.prepared_ref, pp.device_id, op.n, op.k, true))
    {
        return false;
    }

    GroupedVerifierGDNDeclaration decl{
        .device = pp.device_id,
        .row_capacity = pp.m,
        .hidden = pp.k,
        .low_rank = dp.n,
        .hc_eps = norm_op->epsilon,
        .hc_rows = norm_stage->getParams().rows,
        .prev_write = std::move(prev_write_op),
        .branch_norm = *norm_op,
        .injection = std::move(inj_params),
        .hc_down = dp,
        .hc_activation = std::move(hc_act_op),
        .hc_up = up,
        .read = *read_op,
        .gdn_proj = pp,
        .conv = cp,
        .rec = rp,
        .norm = gn,
        .out_proj = op,
    };

    auto replacement = std::make_unique<RetainedCUDAGroupedVerifierGDNStage>(std::move(decl));
    GraphComposer composer(graph);
    std::vector<GraphNodeRef> members;
    if (!region.previous_write.empty()) members.push_back(composer.ref(region.previous_write));
    members.push_back(composer.ref(region.branch_norm));
    members.push_back(composer.ref(region.down));
    if (!region.activation.empty()) members.push_back(composer.ref(region.activation));
    members.push_back(composer.ref(region.up));
    members.push_back(composer.ref(region.read));
    if (!region.injection.empty()) members.push_back(composer.ref(region.injection));
    members.push_back(composer.ref(gdnProjectionName));
    members.push_back(composer.ref(conv_name));
    members.push_back(composer.ref(rec_name));
    if (!gated_norm_name.empty()) members.push_back(composer.ref(gated_norm_name));
    const GraphNodeRef replacement_terminal = composer.ref(out_proj_name);
    members.push_back(replacement_terminal);

    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = std::move(members),
        .terminal = replacement_terminal,
        .replacement = std::move(replacement),
    });
    return true;
}

bool tryBatchPublishCUDAGroupedVerifierGDNStages(
    const std::vector<IComputeStage *> &stages,
    std::span<const int> device_row_index,
    void *stream,
    std::vector<bool> &handled,
    int &restored_count)
{
    if (!stream || !deviceVerifierStateMetadataCovers(device_row_index, 1, 1))
        return true;

    std::vector<std::size_t> indices;
    std::vector<native::BatchedGDNRestoreLayerEntry> entries;
    indices.reserve(stages.size());
    entries.reserve(stages.size());

    // Group matching GDN stages by (device, row_capacity, n_v_heads, conv_state_size, layout)
    // so arbitrary multi-layer models batch cleanly into 1 launch per <= 64 matching layers.
    for (;;)
    {
        indices.clear();
        entries.clear();
        int batch_rows = 0;
        int batch_heads = 0;
        int batch_conv_sz = 0;
        int batch_dev = -1;
        GDNRecurrenceStateLayout batch_layout = GDNRecurrenceStateLayout::KeyMajorValueContiguous;

        for (std::size_t i = 0; i < stages.size(); ++i)
        {
            if (handled[i] || stages[i] == nullptr)
                continue;
            auto *gdn_stage = dynamic_cast<RetainedCUDAGroupedVerifierGDNStage *>(stages[i]);
            if (!gdn_stage || !gdn_stage->hasVerifierStateCapture())
                continue;
            native::BatchedGDNRestoreLayerEntry e{};
            int rows = 0, heads = 0, conv_sz = 0, dev_ord = -1;
            GDNRecurrenceStateLayout layout = GDNRecurrenceStateLayout::KeyMajorValueContiguous;
            if (!gdn_stage->extractBatchedRestoreEntry(e, rows, heads, conv_sz, dev_ord, layout))
                continue;
            if (indices.empty())
            {
                batch_rows = rows;
                batch_heads = heads;
                batch_conv_sz = conv_sz;
                batch_dev = dev_ord;
                batch_layout = layout;
            }
            else if (rows != batch_rows || heads != batch_heads || conv_sz != batch_conv_sz ||
                     dev_ord != batch_dev || layout != batch_layout)
            {
                continue;
            }
            indices.push_back(i);
            entries.push_back(e);
        }

        if (indices.empty())
            break;

        if (!native::launchCUDAGroupedVerifierGDNRestoreBatched(
                entries.data(), entries.size(), device_row_index.data(),
                batch_rows, batch_heads, batch_conv_sz, batch_dev, stream, batch_layout))
        {
            LOG_ERROR("[RetainedCUDAGroupedVerifierGDN] Batched conv+recurrence restore failed for "
                      << entries.size() << " layer(s)");
            return false;
        }

        for (std::size_t idx : indices)
        {
            handled[idx] = true;
            ++restored_count;
            stages[idx]->clearVerifierStateCaptureBindingAfterPublication();
        }
    }
    return true;
}
} // namespace llaminar2
#else
namespace llaminar2
{
bool lowerRetainedCUDAGroupedVerifierGDN(ComputeGraph &, const std::string &, const std::string &)
{
    return false;
}
bool tryBatchPublishCUDAGroupedVerifierGDNStages(
    const std::vector<IComputeStage *> &,
    std::span<const int>,
    void *,
    std::vector<bool> &,
    int &)
{
    return true;
}
} // namespace llaminar2
#endif
