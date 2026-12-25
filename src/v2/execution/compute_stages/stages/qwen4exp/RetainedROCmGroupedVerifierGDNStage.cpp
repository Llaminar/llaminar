/**
 * @file RetainedROCmGroupedVerifierGDNStage.cpp
 * @brief Persistent cooperative ROCm Grouped MTP Verifier GDN megakernel stage and graph lowering.
 *
 * Collapses a participant-local GDN verifier layer (HC write/norm/inj/down/up/read,
 * GDN QKVZ/a/b projections, causal ShortConv1d with speculative snapshot capture,
 * ValueMajor GDN recurrence with ExactCorrections compact retention, GatedRMSNorm,
 * and ssm_out projection) into ONE resident cooperative kernel launch while preserving
 * 0-ULP serial-M1 equivalence and accepted-row speculative state publication.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierGDNStage.h"

#ifdef HAVE_ROCM
#include "backends/ExplicitGPUStream.h"
#include "collective/ILocalTPContext.h"
#include "collective/PeerPushReduction.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/IGraphOutputDemand.h"
#include "execution/compute_stages/stages/FullNativeHCFFNOutputDemandResolver.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "execution/compute_stages/stages/GDNProjectionStage.h"
#include "execution/compute_stages/stages/GDNRecurrenceStage.h"
#include "execution/compute_stages/stages/GDNSpeculativeWorkspaceContract.h"
#include "execution/compute_stages/stages/GatedRMSNormStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/ShortConv1dStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "kernels/IHybridKVCache.h"
#include "kernels/rocm/gdn/ROCmGatedDeltaNet.h"
#include "kernels/rocm/gdn/ROCmShortConvolution.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/DebugEnv.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" bool rocmGemv_native_quantised_query_serial_m1_config(
    uint8_t codebook_id,
    int N,
    int K,
    int *kb,
    int *target_waves_per_cu);

extern "C" bool rocmGemv_native_quantised_query_serial_m1_config_with_policy(
    uint8_t arithmetic_policy_codebook_id,
    int N,
    int K,
    int *kb,
    int *target_waves_per_cu);

namespace llaminar2
{
namespace
{
    namespace native = rocm::grouped_verifier_gdn;
    namespace common = rocm::grouped_verifier;
    constexpr const char *kScratchBank = "qfn_retained_prefill_gdn";

    void require(bool condition, const char *message)
    {
        if (!condition)
            throw std::invalid_argument(message);
    }

    const std::int32_t *resolveLiveRowsPtr(
        const std::optional<Qwen4ExpIntInput> &live_rows_input,
        const std::int32_t *fallback_ptr,
        DeviceId device)
    {
        if (live_rows_input)
        {
            if (const auto *n = std::get_if<Qwen4ExpNativeIntInput>(&live_rows_input->value))
            {
                require(n->owner == device && n->data != nullptr,
                    "RetainedROCmGroupedVerifierGDN live_rows owner mismatch");
                return n->data;
            }
            if (const auto *a = std::get_if<Qwen4ExpIntBinding>(&live_rows_input->value))
            {
                require(a->tensor != nullptr, "RetainedROCmGroupedVerifierGDN live_rows arena tensor missing");
                const void *base = a->tensor->gpu_data_ptr();
                require(base != nullptr, "RetainedROCmGroupedVerifierGDN live_rows arena tensor not on device");
                return reinterpret_cast<const std::int32_t *>(
                    static_cast<const std::byte *>(base) + a->byteOffset);
            }
        }
        return fallback_ptr;
    }

    bool exportVerifierOperand(
        ITensorGemm *eng,
        int n,
        int policy_n,
        int k,
        bool allow_floating,
        const std::optional<OriginalOutputSlice> &slice,
        common::VerifierMatrixOperand &out,
        bool two_term_kb1 = false)
    {
        out = {};
        if (!eng) return false;
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (eng->exportNativeQuantisedMatrixDesc(qdesc) && qdesc.valid() &&
            qdesc.n == n && qdesc.k == k && qdesc.source_identity_present &&
            common::isSupportedNativeCodebook(qdesc.codebook_id))
        {
            int kb = 1;
            if (!two_term_kb1)
            {
                int target_waves = 0;
                const uint8_t policy_cb = slice
                    ? canonicalDeviceVnniCodebookId(slice->sourceIdentity().codebook_id)
                    : canonicalDeviceVnniCodebookId(qdesc.source_codebook_id);
                const bool ok = slice
                    ? rocmGemv_native_quantised_query_serial_m1_config_with_policy(
                          policy_cb, policy_n, k, &kb, &target_waves)
                    : rocmGemv_native_quantised_query_serial_m1_config(
                          policy_cb, policy_n, k, &kb, &target_waves);
                if (!ok || kb <= 0 || kb > k / 32)
                    return false;
            }
            out.encoding = common::WeightEncoding::NativeQuantised;
            out.quantised = qdesc;
            out.n = n;
            out.k = k;
            out.k_partitions = kb;
            return true;
        }
        if (allow_floating)
        {
            ContiguousFloatingPointWeightDescriptor fdesc{};
            if (eng->exportContiguousFloatingPointWeights(fdesc) && fdesc.valid() &&
                fdesc.n == n && fdesc.k == k)
            {
                if (fdesc.type == TensorType::FP16) out.encoding = common::WeightEncoding::FP16;
                else if (fdesc.type == TensorType::BF16) out.encoding = common::WeightEncoding::BF16;
                else if (fdesc.type == TensorType::FP32) out.encoding = common::WeightEncoding::FP32;
                else return false;
                out.floating_weights = fdesc.data;
                out.n = n;
                out.k = k;
                out.k_partitions = 1;
                out.fp16_rne_activation =
                    (fdesc.type == TensorType::FP16 &&
                     eng->floatingActivationOperandPrecision() == FloatingActivationOperandPrecision::FP16RNE);
                return true;
            }
        }
        return false;
    }

    struct GroupedVerifierGDNDecl
    {
        DeviceId device{};
        std::string terminal_name;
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
        GEMMStage::Params out_proj;
        const ITensor *ssm_norm_gamma = nullptr;
        float ssm_norm_eps = 1e-6f;
        bool ssm_norm_subtract_one = false;
        GatedNormActivation ssm_norm_activation = GatedNormActivation::Sigmoid;
        std::string conv_slots_buf_name;
        std::size_t conv_slots_buf_bytes = 0;
        std::string rec_slots_buf_name;
        std::size_t rec_slots_buf_bytes = 0;
        std::optional<PeerPushBinding> inline_out_peer_push;
    };

    class RetainedROCmGroupedVerifierGDNStage final
        : public IComputeStage, public IWorkspaceConsumer, public IGraphOutputDemand
    {
    public:
        explicit RetainedROCmGroupedVerifierGDNStage(GroupedVerifierGDNDecl decl)
            : IComputeStage(decl.device), decl_(std::move(decl))
        {
            require(decl_.device.is_rocm() && decl_.row_capacity >= 1 &&
                    decl_.row_capacity <= common::kMaxRows &&
                    decl_.hidden > 0 && (decl_.hidden % 64) == 0 &&
                    decl_.low_rank > 0 && (decl_.low_rank % 32) == 0 &&
                    (decl_.row_capacity == 1 || decl_.rec.gpu_retained_workspace.has_value()),
                "RetainedROCmGroupedVerifierGDN requires valid ROCm grouped verifier geometry");

            const std::size_t m = static_cast<std::size_t>(decl_.row_capacity);
            const std::size_t H = static_cast<std::size_t>(decl_.hidden);
            const std::size_t R = static_cast<std::size_t>(decl_.low_rank);

            auto addIn = [&](TensorBase *t, BufferId id, std::size_t bytes) {
                require(t && t->native_type() == TensorType::FP32,
                    "RetainedROCmGroupedVerifierGDN input must be FP32");
                inputs_.push_back({t, id, bytes, {}});
            };
            auto addOut = [&](TensorBase *t, BufferId id, std::size_t bytes) {
                require(t && t->native_type() == TensorType::FP32,
                    "RetainedROCmGroupedVerifierGDN output must be FP32");
                outputs_.push_back({t, id, bytes, {}});
            };

            if (decl_.prev_write)
            {
                addIn(decl_.prev_write->residual.tensor, decl_.prev_write->residual.buffer, m * 4u * H * sizeof(float));
                addIn(decl_.prev_write->block.tensor, decl_.prev_write->block.buffer, m * H * sizeof(float));
                addIn(decl_.prev_write->gateLogits.tensor, decl_.prev_write->gateLogits.buffer, m * 4u * sizeof(float));
                addOut(decl_.prev_write->output.tensor, decl_.prev_write->output.buffer, m * 4u * H * sizeof(float));
            }
            else
            {
                addIn(decl_.branch_norm.input.tensor, decl_.branch_norm.input.buffer, m * 4u * H * sizeof(float));
            }

            addOut(decl_.branch_norm.output.tensor, decl_.branch_norm.output.buffer, m * 4u * H * sizeof(float));
            if (decl_.injection)
            {
                addOut(dynamic_cast<TensorBase *>(decl_.injection->C), *decl_.injection->c_buffer_id,
                    m * 4u * sizeof(float));
            }
            addOut(dynamic_cast<TensorBase *>(decl_.hc_down.C), *decl_.hc_down.c_buffer_id, m * R * sizeof(float));
            if (decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated &&
                decl_.hc_up.hc_residual_down->activated != decl_.hc_down.C)
            {
                addOut(decl_.hc_up.hc_residual_down->activated,
                    decl_.hc_up.hc_residual_down->buffer, m * R * sizeof(float));
            }
            else if (decl_.hc_activation && decl_.hc_activation->output.tensor &&
                     decl_.hc_activation->output.tensor != decl_.hc_down.C)
            {
                addOut(decl_.hc_activation->output.tensor,
                    decl_.hc_activation->output.buffer, m * R * sizeof(float));
            }
            addOut(dynamic_cast<TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id, m * 4u * H * sizeof(float));
            addOut(decl_.read.output.tensor, decl_.read.output.buffer, m * H * sizeof(float));
            addOut(dynamic_cast<TensorBase *>(decl_.gdn_proj.output_qkv), *decl_.gdn_proj.output_qkv_buffer_id,
                m * static_cast<std::size_t>(decl_.gdn_proj.n_qkv) * sizeof(float));
            addOut(dynamic_cast<TensorBase *>(decl_.gdn_proj.output_z), *decl_.gdn_proj.output_z_buffer_id,
                m * static_cast<std::size_t>(decl_.gdn_proj.n_z) * sizeof(float));
            addOut(dynamic_cast<TensorBase *>(decl_.gdn_proj.output_a), *decl_.gdn_proj.output_a_buffer_id,
                m * static_cast<std::size_t>(decl_.gdn_proj.n_a) * sizeof(float));
            addOut(dynamic_cast<TensorBase *>(decl_.gdn_proj.output_b), *decl_.gdn_proj.output_b_buffer_id,
                m * static_cast<std::size_t>(decl_.gdn_proj.n_b) * sizeof(float));
            addOut(dynamic_cast<TensorBase *>(decl_.conv.output), *decl_.conv.output_buffer_id,
                m * static_cast<std::size_t>(decl_.conv.channels) * sizeof(float));
            addOut(dynamic_cast<TensorBase *>(decl_.rec.output), *decl_.rec.output_buffer_id,
                m * static_cast<std::size_t>(decl_.gdn_proj.n_z) * sizeof(float));
            addOut(dynamic_cast<TensorBase *>(decl_.out_proj.C), *decl_.out_proj.c_buffer_id,
                m * H * sizeof(float));

            weights_.push_back(const_cast<TensorBase *>(decl_.branch_norm.gain.tensor));
            weights_.push_back(const_cast<ITensor *>(decl_.conv.weight));
            if (decl_.conv.bias) weights_.push_back(const_cast<ITensor *>(decl_.conv.bias));
            weights_.push_back(const_cast<ITensor *>(decl_.rec.A_log));
            weights_.push_back(const_cast<ITensor *>(decl_.rec.dt_bias));
            weights_.push_back(const_cast<ITensor *>(decl_.ssm_norm_gamma));
        }

        ComputeStageType type() const override { return ComputeStageType::GDN_PROJECTION; }
        std::string name() const override { return "RetainedROCmGroupedVerifierGDNStage"; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_ROCM; }
        bool isGraphCapturable() const override { return true; }
        bool isCollectiveStage() const override { return decl_.inline_out_peer_push.has_value(); }
        void attachInlineOutPeerPush(const PeerPushBinding &pp)
        {
            decl_.inline_out_peer_push = pp;
            admission_.reset();
        }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        {
            return GraphLaunchPreparationPolicy::CaptureOnly;
        }
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }

        bool hasVerifierStateCapture() const override { return decl_.rec.gpu_retained_workspace.has_value(); }
        bool requiresVerifierStateCaptureForPublication() const override { return decl_.rec.gpu_retained_workspace.has_value(); }
        void clearVerifierStateCaptureBindingAfterPublication() override {}

        bool restoreVerifierStateCaptureRowFromDeviceIndex(
            std::span<const int> device_row_index_view,
            void *stream) override
        {
            if (!deviceVerifierStateMetadataCovers(device_row_index_view, 1, 1) ||
                !admission_ || !retained_rec_ || !conv_slots_ || !stream)
            {
                return false;
            }
            const auto execution = gpuExecutionForVerifierPublication(stream);
            void *native_stream = execution.nativeStream();

            auto *conv_kernel = dynamic_cast<ROCmShortConvolution *>(decl_.conv.kernel);
            if (!conv_kernel)
                return false;
            const int conv_state_size = decl_.conv.channels * (decl_.conv.kernel_size - 1);
            conv_kernel->bindVerifierStateCaptureWorkspace(
                static_cast<float *>(conv_slots_->data()),
                decl_.row_capacity,
                conv_state_size);
            if (!conv_kernel->restoreVerifierStateCaptureRowFromDeviceIndex(
                    nullptr, device_row_index_view.data(), native_stream))
            {
                LOG_ERROR("[RetainedROCmGroupedVerifierGDN] Failed to publish accepted ShortConv1d state");
                return false;
            }

            const auto &geom = decl_.rec.gpu_retained_workspace->geometry();
            if (geom.requests() != 1)
                return false;
            const auto selection = gdn::GDNDenseAcceptedSelection::ownRequestFlattenedRows(
                geom, device_row_index_view.data(), device_row_index_view.size());
            if (!retained_rec_->publish(selection, native_stream))
            {
                LOG_ERROR("[RetainedROCmGroupedVerifierGDN] Failed to publish accepted GDN recurrence state");
                return false;
            }
            return true;
        }

        bool extractBatchedPublishEntry(
            std::span<const int> device_row_index_view,
            void *stream,
            void *&native_stream_out,
            ROCmBatchedShortConvRestoreEntry &conv_entry,
            int &conv_rows,
            int &conv_state_size,
            int &conv_dev,
            std::optional<gdn::GDNDenseCompactAcceptedPrefixInput> &gdn_input,
            bool &gdn_qualified_default,
            int &gdn_dev)
        {
            if (!deviceVerifierStateMetadataCovers(device_row_index_view, 1, 1) ||
                !admission_ || !retained_rec_ || !conv_slots_ || !stream)
                return false;
            const auto execution = gpuExecutionForVerifierPublication(stream);
            native_stream_out = execution.nativeStream();
            auto *conv_kernel = dynamic_cast<ROCmShortConvolution *>(decl_.conv.kernel);
            if (!conv_kernel)
                return false;
            const int state_sz = decl_.conv.channels * (decl_.conv.kernel_size - 1);
            conv_kernel->bindVerifierStateCaptureWorkspace(
                static_cast<float *>(conv_slots_->data()),
                decl_.row_capacity,
                state_sz);
            if (!conv_kernel->extractVerifierStateCapturePublishEntry(
                    conv_entry, conv_rows, conv_state_size, conv_dev))
                return false;
            const auto &geom = decl_.rec.gpu_retained_workspace->geometry();
            if (geom.requests() != 1)
                return false;
            const auto selection = gdn::GDNDenseAcceptedSelection::ownRequestFlattenedRows(
                geom, device_row_index_view.data(), device_row_index_view.size());
            return ROCmGatedDeltaNet::extractPreparedAcceptedPrefixInput(
                retained_rec_.get(), selection, gdn_input, gdn_qualified_default, gdn_dev);
        }

        StageBufferContract bufferContract() const override
        {
            StageBufferContract c;
            for (const auto &in : inputs_) c.addInput(in.id);
            for (const auto &out : outputs_) c.addOutput(out.id);
            if (decl_.hc_rows.liveRows)
            {
                if (const auto *a = std::get_if<Qwen4ExpIntBinding>(&decl_.hc_rows.liveRows->value))
                    c.addInput(a->buffer);
            }
            for (auto *w : weights_) c.addWeight(w);
            if (decl_.injection)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.injection->B),
                    decl_.injection->prepared_store, *decl_.injection->prepared_ref);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.hc_down.B),
                decl_.hc_down.prepared_store, *decl_.hc_down.prepared_ref);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.hc_up.B),
                decl_.hc_up.prepared_store, *decl_.hc_up.prepared_ref);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.gdn_proj.w_qkv),
                decl_.gdn_proj.prepared_store, *decl_.gdn_proj.prepared_ref_qkv);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.gdn_proj.w_z),
                decl_.gdn_proj.prepared_store, *decl_.gdn_proj.prepared_ref_z);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.gdn_proj.w_a),
                decl_.gdn_proj.prepared_store, *decl_.gdn_proj.prepared_ref_a);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.gdn_proj.w_b),
                decl_.gdn_proj.prepared_store, *decl_.gdn_proj.prepared_ref_b);
            c.addPreparedWeight(const_cast<ITensor *>(decl_.out_proj.B),
                decl_.out_proj.prepared_store, *decl_.out_proj.prepared_ref);
            return c;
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
            if (decl_.rec.gpu_retained_workspace.has_value())
            {
                req.buffers.emplace_back(decl_.conv_slots_buf_name, decl_.conv_slots_buf_bytes, 256, true,
                    WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
                req.buffers.emplace_back(decl_.rec_slots_buf_name, decl_.rec_slots_buf_bytes, 256, true,
                    WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            }
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            require(!admission_ || workspace_ == workspace,
                "RetainedROCmGroupedVerifierGDN workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            require(!admission_, "RetainedROCmGroupedVerifierGDN must retire before workspace unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ &&
                    workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2 &&
                    !isGraphCaptureActive(),
                "RetainedROCmGroupedVerifierGDN requires valid participant, workspace, and cold stream");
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
            require(scratch_ && scratch_->data(), "RetainedROCmGroupedVerifierGDN failed to retain scratch bank");
            const bool has_capture = decl_.rec.gpu_retained_workspace.has_value();
            std::size_t rec_actual_bytes = 0u;
            if (has_capture)
            {
                conv_slots_ = workspace_->retainBuffer(decl_.conv_slots_buf_name, 0, decl_.conv_slots_buf_bytes);
                require(conv_slots_ && conv_slots_->data(), "RetainedROCmGroupedVerifierGDN failed to retain conv slots");
                rec_actual_bytes = workspace_->getBufferSize(decl_.rec_slots_buf_name);
                require(rec_actual_bytes >= decl_.rec_slots_buf_bytes && (rec_actual_bytes % sizeof(float)) == 0,
                    "RetainedROCmGroupedVerifierGDN rec slots buffer undersized");
                rec_slots_ = workspace_->retainBuffer(decl_.rec_slots_buf_name, 0, rec_actual_bytes);
                require(rec_slots_ && rec_slots_->data(), "RetainedROCmGroupedVerifierGDN failed to retain rec slots");
            }

            auto resolveEngine = [&](PreparedWeightStore *store, const PreparedWeightRef &ref, const ITensor *weight) -> ITensorGemm * {
                require(store && ref.device == device(), "RetainedROCmGroupedVerifierGDN weight ref device mismatch");
                const auto b = store->binding(ref);
                auto *eng = store->gemmKernel(ref);
                require(b && b->immutable && b->tensor == weight && eng,
                    "RetainedROCmGroupedVerifierGDN weight engine missing");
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

            auto *conv_kernel = dynamic_cast<ROCmShortConvolution *>(decl_.conv.kernel);
            auto *rec_kernel = dynamic_cast<ROCmGatedDeltaNet *>(decl_.rec.kernel);
            const int conv_state_size = decl_.conv.channels * (decl_.conv.kernel_size - 1);
            const int rec_state_size = decl_.rec.n_heads * decl_.rec.d_k * decl_.rec.d_v;
            conv_state_ = conv_kernel ? conv_kernel->borrowedLiveDeviceState(conv_state_size) : nullptr;
            rec_state_ = rec_kernel ? rec_kernel->borrowedLiveDeviceState(rec_state_size) : nullptr;
            require(conv_state_ && rec_state_,
                "RetainedROCmGroupedVerifierGDN requires bound ROCm live conv and recurrence state");

            const std::int32_t *live_rows_ptr = resolveLiveRowsPtr(
                decl_.hc_rows.liveRows, decl_.rec.request_seq_lens_device, device());

            auto asFloatPtr = [](const ITensor *t) -> const float * {
                const auto *tb = dynamic_cast<const TensorBase *>(t);
                return tb ? static_cast<const float *>(tb->gpu_data_ptr()) : nullptr;
            };
            if (has_capture)
            {
                conv_kernel->bindVerifierStateCaptureWorkspace(
                    static_cast<float *>(conv_slots_->data()), decl_.row_capacity, conv_state_size);

                // Prepare canonical ExactCorrections compact transaction via ROCmGatedDeltaNet
                const auto &geom = decl_.rec.gpu_retained_workspace->geometry();
                const auto row_ranges = live_rows_ptr
                    ? DeviceRequestRowRanges::deviceCounted(1, decl_.row_capacity, live_rows_ptr)
                    : DeviceRequestRowRanges::fullyActiveRequests(1, decl_.row_capacity);
                gdn::MergedRecurrenceInput rec_sources{
                    .rows = row_ranges,
                    .key_heads = decl_.rec.n_k_heads > 0 ? decl_.rec.n_k_heads : decl_.rec.n_heads,
                    .value_heads = geom.heads(),
                    .key_width = geom.keyWidth(),
                    .value_width = geom.valueWidth(),
                    .global_value_offset = decl_.rec.global_v_head_offset,
                    .use_qk_l2norm = decl_.rec.use_qk_l2norm,
                    .merged = asFloatPtr(decl_.rec.Q),
                    .alpha = asFloatPtr(decl_.rec.alpha),
                    .beta_raw = asFloatPtr(decl_.rec.beta),
                    .A_log = asFloatPtr(decl_.rec.A_log),
                    .dt_bias = asFloatPtr(decl_.rec.dt_bias),
                    .output = const_cast<float *>(asFloatPtr(decl_.rec.output)),
                    .initial_state = nullptr,
                    .updated_state = nullptr,
                    .snapshots = nullptr,
                    .snapshot_stride_floats = 0,
                    .max_snapshot_rows = 0,
                    .recurrence_layout = rec_kernel->recurrenceStateLayout()};
                gdn::GDNRetainedInvocationBinding rec_binding{
                    .geometry = geom,
                    .terminal_kind = decl_.rec.gpu_retained_workspace->terminalKind(),
                    .storage = {static_cast<float *>(rec_slots_->data()), rec_actual_bytes / sizeof(float)},
                    .terminal = {},
                    .workspace_owner_identity = workspace_->id(),
                    .capture_stream = stream,
                    .verifier_kernel_policy = decl_.rec.verifier_kernel_policy};
                retained_rec_ = rec_kernel->prepareRetainedInvocation(rec_sources, rec_binding);
                require(retained_rec_ != nullptr, "RetainedROCmGroupedVerifierGDN failed to prepare compact retention");
            }

            native::GroupedVerifierGDNInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = live_rows_ptr;
            inv.hc.hidden = decl_.hidden;
            inv.hc.low_rank = decl_.low_rank;
            inv.hc.hc_eps = decl_.hc_eps;

            if (decl_.prev_write)
            {
                inv.hc.has_previous_write = true;
                inv.hc.prev_write_residual = static_cast<const float *>(decl_.prev_write->residual.tensor->gpu_data_ptr());
                inv.hc.prev_write_block = static_cast<const float *>(decl_.prev_write->block.tensor->gpu_data_ptr());
                inv.hc.prev_write_gates = static_cast<const float *>(decl_.prev_write->gateLogits.tensor->gpu_data_ptr());
                inv.hc.trunk_out = static_cast<float *>(decl_.prev_write->output.tensor->gpu_data_ptr());
            }
            else
            {
                inv.hc.has_previous_write = false;
                inv.hc.trunk_out = static_cast<float *>(decl_.branch_norm.input.tensor->gpu_data_ptr());
            }
            inv.hc.norm_gain = static_cast<const float *>(decl_.branch_norm.gain.tensor->gpu_data_ptr());
            inv.hc.normalized_out = static_cast<float *>(decl_.branch_norm.output.tensor->gpu_data_ptr());

            if (decl_.injection)
            {
                require(exportVerifierOperand(eng_inj_, 4, 4, 4 * decl_.hidden, true, std::nullopt, inv.hc.injection),
                    "RetainedROCmGroupedVerifierGDN unsupported injection operand");
                inv.hc.injection_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.injection->C)->gpu_data_ptr());
            }
            require(exportVerifierOperand(eng_down_, decl_.low_rank, decl_.low_rank, 4 * decl_.hidden,
                        true, std::nullopt, inv.hc.hc_down),
                "RetainedROCmGroupedVerifierGDN unsupported hc_down operand");
            const bool two_term_up = decl_.hc_up.hc_residual_down.has_value();
            require(exportVerifierOperand(eng_up_, 4 * decl_.hidden, 4 * decl_.hidden, decl_.low_rank,
                        true, std::nullopt, inv.hc.hc_up, two_term_up),
                "RetainedROCmGroupedVerifierGDN unsupported hc_up operand");
            inv.hc.two_term_up = two_term_up &&
                (inv.hc.hc_up.encoding == common::WeightEncoding::NativeQuantised);
            inv.hc.raw_down_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.hc_down.C)->gpu_data_ptr());
            inv.hc.activated_down_out = output_demand_.contains(FullNativeHCFFNOutputRole::HCActivated)
                ? (decl_.hc_activation
                       ? static_cast<float *>(decl_.hc_activation->output.tensor->gpu_data_ptr())
                       : ((decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
                              ? static_cast<float *>(decl_.hc_up.hc_residual_down->activated->gpu_data_ptr())
                              : inv.hc.raw_down_out))
                : nullptr;
            inv.hc.read_logits_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.hc_up.C)->gpu_data_ptr());
            inv.hc.optional_read_logits_omittable = !output_demand_.contains(FullNativeHCFFNOutputRole::HCUp);
            inv.hc.mixed_out = static_cast<float *>(decl_.read.output.tensor->gpu_data_ptr());

            require(exportVerifierOperand(eng_qkv_, decl_.gdn_proj.n_qkv, decl_.gdn_proj.n_qkv, decl_.hidden,
                        true, std::nullopt, inv.w_qkv),
                "RetainedROCmGroupedVerifierGDN unsupported w_qkv operand");
            require(exportVerifierOperand(eng_z_, decl_.gdn_proj.n_z, decl_.gdn_proj.n_z, decl_.hidden,
                        true, std::nullopt, inv.w_z),
                "RetainedROCmGroupedVerifierGDN unsupported w_z operand");
            require(exportVerifierOperand(eng_a_, decl_.gdn_proj.n_a, decl_.gdn_proj.n_a, decl_.hidden,
                        true, std::nullopt, inv.w_a),
                "RetainedROCmGroupedVerifierGDN unsupported w_a operand");
            require(exportVerifierOperand(eng_b_, decl_.gdn_proj.n_b, decl_.gdn_proj.n_b, decl_.hidden,
                        true, std::nullopt, inv.w_b),
                "RetainedROCmGroupedVerifierGDN unsupported w_b operand");

            inv.qkv_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.gdn_proj.output_qkv)->gpu_data_ptr());
            inv.z_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.gdn_proj.output_z)->gpu_data_ptr());
            inv.a_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.gdn_proj.output_a)->gpu_data_ptr());
            inv.b_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.gdn_proj.output_b)->gpu_data_ptr());

            inv.conv_weight = asFloatPtr(decl_.conv.weight);
            inv.conv_bias = decl_.conv.bias ? asFloatPtr(decl_.conv.bias) : nullptr;
            inv.conv_state = conv_state_;
            inv.conv_state_mut = has_capture ? nullptr : conv_state_;
            inv.conv_snapshots = has_capture ? static_cast<float *>(conv_slots_->data()) : nullptr;
            inv.conv_snapshot_stride = has_capture ? conv_state_size : 0;
            inv.gdn_recurrence_in = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.conv.output)->gpu_data_ptr());

            inv.A_log = asFloatPtr(decl_.rec.A_log);
            inv.dt_bias = asFloatPtr(decl_.rec.dt_bias);
            inv.rec_state_mut = has_capture ? nullptr : rec_state_;
            if (has_capture)
                inv.compact_transaction = retained_rec_->captureInput().transaction;
            else
                inv.compact_transaction.storage = nullptr;
            inv.attn_output = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.rec.output)->gpu_data_ptr());
            inv.ssm_norm_gamma = asFloatPtr(decl_.ssm_norm_gamma);
            inv.ssm_norm_eps = decl_.ssm_norm_eps;
            inv.ssm_norm_subtract_one = decl_.ssm_norm_subtract_one;
            inv.ssm_norm_activation = decl_.ssm_norm_activation;
            inv.n_k_heads = decl_.rec.n_k_heads;
            inv.n_v_heads = decl_.rec.n_heads;
            inv.global_v_offset = decl_.rec.global_v_head_offset;
            inv.use_qk_l2norm = decl_.rec.use_qk_l2norm;

            require(exportVerifierOperand(eng_out_, decl_.hidden, decl_.hidden, decl_.gdn_proj.n_z,
                        true, std::nullopt, inv.w_out),
                "RetainedROCmGroupedVerifierGDN unsupported ssm_out operand");
            inv.attn_proj_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.out_proj.C)->gpu_data_ptr());
            if (decl_.inline_out_peer_push)
            {
                inv.inline_out_peer_push_enabled = true;
                inv.inline_out_peer_push = *decl_.inline_out_peer_push;
            }

            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            native::GroupedVerifierGDNAdmission admitted{};
            require(native::prepareROCmGroupedVerifierGDN(inv, device().ordinal, admitted) == hipSuccess,
                "RetainedROCmGroupedVerifierGDN native admission failed");
            TransferEngine::instance().initializeWorkspaceMetadata(
                *scratch_, std::vector<std::byte>(common::kBarrierBytes, std::byte{0}), stream);

            workspace_id_ = workspace_->id();
            admission_ = admitted;
            stream_ = stream;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedROCmGroupedVerifierGDN participant changed");
            auto execution = gpuExecution();
            validateStorage(execution.nativeStream());

            const hipError_t st = native::launchROCmGroupedVerifierGDN(
                *admission_, static_cast<hipStream_t>(execution.nativeStream()));
            if (st != hipSuccess)
                throw std::runtime_error("RetainedROCmGroupedVerifierGDN launch failed: " +
                                         std::string(hipGetErrorString(st)));

            if (decl_.rec.sequence_state_cache &&
                !decl_.rec.sequence_state_cache->advanceRecurrentSequenceState(
                    decl_.rec.layer_idx, decl_.rec.request_count, decl_.rec.request_seq_lens_device,
                    decl_.rec.request_seq_len > 0 ? decl_.rec.request_seq_len : decl_.rec.seq_len,
                    execution.nativeStream()))
            {
                throw std::runtime_error("RetainedROCmGroupedVerifierGDN recurrent frontier advance failed");
            }

            if (PerfStatsCollector::isDomainEnabled("kernel"))
            {
                PerfStatsCollector::addCounter("kernel", "rocm_grouped_verifier_gdn_megakernel_calls",
                    1.0, "capture", device().to_string(),
                    {{"layer", std::to_string(decl_.rec.layer_idx)},
                     {"row_capacity", std::to_string(decl_.row_capacity)}});
            }

            for (const auto &out : outputs_)
                execution.publish(out.tensor);
            return true;
        }

        void invalidateKernelDynamicState() override
        {
            admission_.reset();
            retained_rec_.reset();
            scratch_.reset();
            conv_slots_.reset();
            rec_slots_.reset();
            eng_down_ = eng_up_ = eng_qkv_ = eng_z_ = eng_a_ = eng_b_ = eng_out_ = eng_inj_ = nullptr;
            conv_state_ = nullptr;
            rec_state_ = nullptr;
            stream_ = nullptr;
            workspace_id_ = 0;
            for (auto &in : inputs_) in.lease.reset();
            for (auto &out : outputs_) out.lease.reset();
        }

        uint64_t graphCaptureVariantSignature() const override
        {
            uint64_t sig = 0x71F5A903284D11C5ULL;
            auto mix = [&](uint64_t v) { sig ^= v; sig *= 1099511628211ULL; };
            mix(static_cast<uint64_t>(decl_.row_capacity));
            mix(static_cast<uint64_t>(decl_.hidden));
            mix(static_cast<uint64_t>(decl_.low_rank));
            mix(static_cast<uint64_t>(decl_.rec.n_heads));
            mix(static_cast<uint64_t>(decl_.rec.n_k_heads));
            mix(static_cast<uint64_t>(decl_.prev_write.has_value()));
            mix(static_cast<uint64_t>(decl_.injection.has_value()));
            mix(reinterpret_cast<std::uintptr_t>(decl_.rec.request_seq_lens_device));
            mix(static_cast<std::uint64_t>(output_demand_.bits()));
            mix(static_cast<uint64_t>(decl_.inline_out_peer_push.has_value() ? 1u : 0u));
            if (decl_.inline_out_peer_push)
            {
                mix(reinterpret_cast<std::uintptr_t>(decl_.inline_out_peer_push->endpoints));
                mix(reinterpret_cast<std::uintptr_t>(decl_.inline_out_peer_push->abort));
                mix(static_cast<uint64_t>(decl_.inline_out_peer_push->rank));
                mix(static_cast<uint64_t>(decl_.inline_out_peer_push->layout.participants));
                mix(static_cast<uint64_t>(decl_.inline_out_peer_push->layout.blocks));
                mix(static_cast<uint64_t>(decl_.inline_out_peer_push->layout.bank_elements));
                mix(static_cast<uint64_t>(decl_.inline_out_peer_push->layout.flag_stride));
            }
            if (admission_)
            {
                validateStorage(stream_);
                const auto &inv = admission_->invocation;
                mix(reinterpret_cast<std::uintptr_t>(admission_->function));
                mix(admission_->grid_blocks);
                mix(inv.compact_transaction.generation);
                mix(reinterpret_cast<std::uintptr_t>(inv.scratch));
                mix(reinterpret_cast<std::uintptr_t>(inv.conv_snapshots));
                mix(reinterpret_cast<std::uintptr_t>(inv.compact_transaction.storage));
                mix(reinterpret_cast<std::uintptr_t>(inv.live_rows));
                mix(reinterpret_cast<std::uintptr_t>(stream_));
                mix(workspace_id_);
                for (const auto &in : inputs_) mix(reinterpret_cast<std::uintptr_t>(in.tensor->gpu_data_ptr()));
                for (const auto &out : outputs_) mix(reinterpret_cast<std::uintptr_t>(out.tensor->gpu_data_ptr()));
            }
            return sig;
        }

        std::optional<StageDumpInfo> coldSnapshotPublicationDeclaration() const override
        {
            StageDumpInfo info;
            if (decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
                info.addOutput("hc_activated_down", decl_.hc_up.hc_residual_down->activated,
                               static_cast<std::size_t>(decl_.row_capacity), static_cast<std::size_t>(decl_.low_rank));
            else if (decl_.hc_activation && decl_.hc_activation->output.tensor)
                info.addOutput("hc_activated_down", decl_.hc_activation->output.tensor,
                               static_cast<std::size_t>(decl_.row_capacity), static_cast<std::size_t>(decl_.low_rank));
            if (auto *up_t = dynamic_cast<TensorBase *>(decl_.hc_up.C))
                info.addOutput("hc_read_logits", up_t,
                               static_cast<std::size_t>(decl_.row_capacity), static_cast<std::size_t>(4 * decl_.hidden));
            if (auto *out_t = dynamic_cast<TensorBase *>(decl_.out_proj.C))
                info.addOutput("gdn_out", out_t,
                               static_cast<std::size_t>(decl_.row_capacity), static_cast<std::size_t>(decl_.hidden));
            return info;
        }

        void sealGraphOutputDemand(
            const ComputeGraph &graph,
            const BufferArena &arena,
            std::span<const std::string> selected,
            std::uint64_t snapshot_epoch) override
        {
            const auto &order = graph.getExecutionOrder();
            const auto prod = std::find_if(order.begin(), order.end(),
                [&](const std::string &n) { return graph.getNode(n)->stage.get() == this; });
            require(prod != order.end(), "RetainedROCmGroupedVerifierGDN missing producer node in graph");
            require(!output_seal_ || (output_seal_->first == graph.topologyGeneration() && output_seal_->second == snapshot_epoch),
                "RetainedROCmGroupedVerifierGDN output demand generation changed");
            std::vector<FullNativeHCFFNOutputBinding> candidates;
            auto addCand = [&](FullNativeHCFFNOutputRole role, const TensorBase *t, BufferId id) {
                if (!t || !t->transferStorageOwner() || arena.getTensor(id) != t || t->size_bytes() == 0)
                    return;
                for (const auto &c : candidates)
                    if (c.tensor->transferStorageOwner() == t->transferStorageOwner())
                        return;
                candidates.push_back({role, *prod, t, id, 0, t->size_bytes()});
            };
            if (decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
                addCand(FullNativeHCFFNOutputRole::HCActivated, decl_.hc_up.hc_residual_down->activated,
                        decl_.hc_up.hc_residual_down->buffer);
            else if (decl_.hc_activation && decl_.hc_activation->output.tensor)
                addCand(FullNativeHCFFNOutputRole::HCActivated, decl_.hc_activation->output.tensor,
                        decl_.hc_activation->output.buffer);
            if (decl_.hc_up.c_buffer_id)
                addCand(FullNativeHCFFNOutputRole::HCUp, dynamic_cast<const TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id);
            auto obs = FullNativeHCFFNOutputDemand::none();
            auto hasCand = [&](FullNativeHCFFNOutputRole r) {
                return std::any_of(candidates.begin(), candidates.end(), [&](const auto &c) { return c.role == r; });
            };
            for (const auto &s : selected)
            {
                if (s == "hc_activated_down" && hasCand(FullNativeHCFFNOutputRole::HCActivated))
                    obs = obs.with(FullNativeHCFFNOutputRole::HCActivated);
                else if (s == "hc_read_logits" && hasCand(FullNativeHCFFNOutputRole::HCUp))
                    obs = obs.with(FullNativeHCFFNOutputRole::HCUp);
            }
            auto resolved = resolveFullNativeHCFFNOutputDemand(graph, arena, *prod, candidates, obs);
            for (auto r : {FullNativeHCFFNOutputRole::HCActivated, FullNativeHCFFNOutputRole::HCUp})
                if (!hasCand(r)) resolved = resolved.with(r);
            output_demand_ = resolved;
            output_seal_ = std::pair{graph.topologyGeneration(), snapshot_epoch};
        }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            for (const auto &in : inputs_)
                info.addInput("input", in.tensor, static_cast<std::size_t>(decl_.row_capacity), in.tensor->cols());
            for (const auto &out : outputs_)
                info.addOutput("output", out.tensor, static_cast<std::size_t>(decl_.row_capacity), out.tensor->cols());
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
            const bool has_capture = decl_.rec.gpu_retained_workspace.has_value();
            require(admission_ && (!has_capture || retained_rec_) && stream == stream_ && workspace_ &&
                    workspace_->id() == workspace_id_ &&
                    workspace_->getBuffer(kScratchBank) == scratch_->data() &&
                    (!has_capture ||
                     (conv_slots_ && rec_slots_ &&
                      workspace_->getBuffer(decl_.conv_slots_buf_name) == conv_slots_->data() &&
                      workspace_->getBuffer(decl_.rec_slots_buf_name) == rec_slots_->data())),
                "RetainedROCmGroupedVerifierGDN captured stream or workspace generation changed");
            for (const auto &in : inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.bytes);
            for (const auto &out : outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.bytes);
            const auto *conv_kernel = dynamic_cast<const ROCmShortConvolution *>(decl_.conv.kernel);
            const auto *rec_kernel = dynamic_cast<const ROCmGatedDeltaNet *>(decl_.rec.kernel);
            require(conv_kernel &&
                    conv_kernel->borrowedLiveDeviceState(decl_.conv.channels * (decl_.conv.kernel_size - 1)) == conv_state_ &&
                    rec_kernel &&
                    rec_kernel->borrowedLiveDeviceState(decl_.rec.n_heads * decl_.rec.d_k * decl_.rec.d_v) == rec_state_,
                "RetainedROCmGroupedVerifierGDN live recurrent state owner changed");
        }

        GroupedVerifierGDNDecl decl_;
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
        std::shared_ptr<const WorkspaceBufferLease> conv_slots_;
        std::shared_ptr<const WorkspaceBufferLease> rec_slots_;
        std::unique_ptr<gdn::IGDNPreparedRetainedInvocation> retained_rec_;
        FullNativeHCFFNOutputDemand output_demand_ = FullNativeHCFFNOutputDemand::all();
        std::optional<std::pair<std::uint64_t, std::uint64_t>> output_seal_;
        std::optional<native::GroupedVerifierGDNAdmission> admission_;
    };

    bool isSupportedEngine(
        PreparedWeightStore *store,
        const std::optional<PreparedWeightRef> &ref,
        DeviceId device,
        int n,
        int k,
        bool allow_floating,
        bool two_term_kb1 = false)
    {
        if (!store || !ref || ref->device != device) return false;
        ITensorGemm *eng = store->gemmKernel(*ref);
        common::VerifierMatrixOperand tmp{};
        return exportVerifierOperand(eng, n, n, k, allow_floating, std::nullopt, tmp, two_term_kb1);
    }

    struct VerifierHCReadRegion
    {
        std::string previous_write;
        std::string branch_norm;
        std::string down;
        std::string activation;
        std::string up;
        std::string read;
        std::string injection;
    };

    /** @brief Discover a verifier HC read region (allows force_decode_equivalent_verifier_prefill and FloatingNative read_activation). */
    bool discoverVerifierHCReadRegion(
        const ComputeGraph &graph,
        const std::string &previous_write,
        const std::string &read_name,
        VerifierHCReadRegion &out)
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

bool lowerRetainedROCmGroupedVerifierGDN(
    ComputeGraph &graph,
    const std::string &gdnProjectionName,
    const std::string &previousInputBoundary)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const auto *target = graph.getNode(gdnProjectionName);
    const auto *projection = target ? dynamic_cast<const GDNProjectionStage *>(target->stage.get()) : nullptr;
    if (!projection) return false;
    const auto &pp = projection->getParams();
    if (!pp.device_id.is_rocm() || pp.m < 1 || pp.m > common::kMaxRows ||
        pp.k <= 0 || (pp.k % 64) != 0 ||
        (pp.m > 1 && !pp.force_decode_equivalent_verifier_prefill) ||
        pp.qkv_operand_precision != QuantizedActivationOperandPrecision::SingleQ8 ||
        !pp.input || !pp.input_buffer_id || !pp.prepared_store ||
        !pp.output_qkv || !pp.output_qkv_buffer_id ||
        !pp.output_z || !pp.output_z_buffer_id ||
        !pp.output_a || !pp.output_a_buffer_id ||
        !pp.output_b || !pp.output_b_buffer_id)
    {
        return false;
    }

    // Locate direct HC ResidualRead feeding gdn_proj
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

    VerifierHCReadRegion region;
    if (!discoverVerifierHCReadRegion(graph, previousInputBoundary, read_name, region))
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
    if (norm_stage->getParams().rows.capacity != pp.m ||
        (!two_term_up && !activation_up) ||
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
                isSupportedEngine(ip.prepared_store, ip.prepared_ref, pp.device_id, 4, 4 * pp.k, true))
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

    // Match closed downstream chain: gdn_proj -> short_conv -> gdn_recurrence -> ssm_out
    // Note: gdn_proj may also have direct edges to gdn_recurrence (a/b) and ssm_out (z).
    const auto proj_consumers = graph.directConsumersOf(gdnProjectionName);
    std::string conv_name;
    const ShortConv1dStage *conv_stage = nullptr;
    for (const auto &c : proj_consumers)
    {
        const auto *node = graph.getNode(c);
        if (const auto *s = node ? dynamic_cast<const ShortConv1dStage *>(node->stage.get()) : nullptr)
        {
            if (conv_stage) return false;
            conv_stage = s;
            conv_name = c;
        }
    }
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
    const GatedRMSNormStage *gnorm_stage = nullptr;
    std::string out_proj_name;
    const ComputeNode *out_node = nullptr;
    const GEMMStage *out_stage = nullptr;
    {
        const auto *first_node = graph.getNode(rec_consumers[0]);
        if (first_node && dynamic_cast<const GatedRMSNormStage *>(first_node->stage.get()))
        {
            gated_norm_name = rec_consumers[0];
            gnorm_stage = dynamic_cast<const GatedRMSNormStage *>(first_node->stage.get());
            const auto gn_consumers = graph.directConsumersOf(gated_norm_name);
            if (gn_consumers.size() != 1) return false;
            out_proj_name = gn_consumers[0];
            out_node = graph.getNode(out_proj_name);
            out_stage = out_node ? dynamic_cast<const GEMMStage *>(out_node->stage.get()) : nullptr;
        }
        else
        {
            out_proj_name = rec_consumers[0];
            out_node = first_node;
            out_stage = out_node ? dynamic_cast<const GEMMStage *>(out_node->stage.get()) : nullptr;
        }
    }
    if (!out_stage) return false;

    for (const auto &c : proj_consumers)
    {
        if (c != conv_name && c != rec_name && c != gated_norm_name && c != out_proj_name)
            return false;
    }

    const auto &cp = conv_stage->getParams();
    const auto &rp = rec_stage->getParams();
    const auto &op = out_stage->getParams();
    const bool out_deps_closed = std::all_of(
        out_node->dependencies.begin(), out_node->dependencies.end(),
        [&](const std::string &dep) {
            return dep == gdnProjectionName || dep == conv_name || dep == rec_name ||
                   (!gated_norm_name.empty() && dep == gated_norm_name);
        });

    const ITensor *ssm_norm_gamma = nullptr;
    float ssm_norm_eps = 1e-6f;
    bool ssm_norm_subtract_one = false;
    GatedNormActivation ssm_norm_activation = GatedNormActivation::Sigmoid;
    if (gnorm_stage)
    {
        const auto &gp = gnorm_stage->getParams();
        if (gp.device_id != pp.device_id || gp.seq_len != pp.m || gp.feature_dim != pp.n_z ||
            gp.norm_dim != 128 || gp.input != rp.output || gp.output != rp.output ||
            gp.gate != pp.output_z || !gp.gamma || op.gated_norm.has_value())
        {
            return false;
        }
        ssm_norm_gamma = gp.gamma;
        ssm_norm_eps = gp.eps;
        ssm_norm_subtract_one = gp.subtract_one;
        ssm_norm_activation = gp.gate_activation;
    }
    else
    {
        if (!op.gated_norm.has_value() || op.gated_norm->gate != pp.output_z ||
            !op.gated_norm->gamma || op.gated_norm->parameters.norm_dim != 128 ||
            op.gated_norm->parameters.gamma_period != 128)
        {
            return false;
        }
        ssm_norm_gamma = op.gated_norm->gamma;
        ssm_norm_eps = op.gated_norm->parameters.eps;
        ssm_norm_subtract_one = op.gated_norm->parameters.subtract_one;
        ssm_norm_activation = op.gated_norm->parameters.activation;
    }

    const bool has_capture = rp.gpu_retained_workspace.has_value();
    if (!out_deps_closed ||
        cp.device_id != pp.device_id || rp.device_id != pp.device_id || op.device_id != pp.device_id ||
        cp.seq_len != pp.m || cp.request_count != 1 || cp.kernel_size != 4 ||
        cp.channels != pp.n_qkv || (pp.n_qkv & 7) != 0 ||
        cp.input != pp.output_qkv || !cp.output || !cp.output_buffer_id || !cp.weight ||
        (has_capture ? (cp.verifier_state_capture_rows < pp.m) : (pp.m != 1 || cp.verifier_state_capture_rows > 0)) ||
        dynamic_cast<const ROCmShortConvolution *>(cp.kernel) == nullptr ||
        rp.seq_len != pp.m || rp.request_count != 1 || rp.d_k != 128 || rp.d_v != 128 ||
        rp.n_heads != pp.n_a || rp.n_heads < 1 || rp.n_heads * 128 != pp.n_z ||
        rp.n_k_heads <= 0 || 2 * rp.n_k_heads * 128 + rp.n_heads * 128 != pp.n_qkv ||
        rp.Q != cp.output || rp.K != cp.output || rp.V != cp.output ||
        rp.alpha != pp.output_a || rp.beta != pp.output_b ||
        !rp.A_log || !rp.dt_bias || !rp.output || !rp.output_buffer_id ||
        (has_capture &&
         rp.gpu_retained_workspace->terminalKind() != gdn::GDNDenseCompactTerminalKind::RetainedPrefixesOnly) ||
        dynamic_cast<const ROCmGatedDeltaNet *>(rp.kernel) == nullptr ||
        rp.kernel->recurrenceStateLayout() != GDNRecurrenceStateLayout::ValueMajorKeyContiguous ||
        op.m != pp.m || op.n != pp.k || op.k != pp.n_z ||
        op.A != rp.output || !op.B || !op.C || !op.c_buffer_id ||
        op.bias || op.bias_tensor || op.alpha != 1.0f || op.beta != 0.0f ||
        op.quantized_operand_precision != QuantizedActivationOperandPrecision::SingleQ8)
    {
        return false;
    }

    // Verify all prepared weight operands have canonical serial-M1 schedules (or BF16/FP16/FP32)
    if (!isSupportedEngine(dp.prepared_store, dp.prepared_ref, pp.device_id, dp.n, 4 * pp.k, true) ||
        !isSupportedEngine(up.prepared_store, up.prepared_ref, pp.device_id, 4 * pp.k, dp.n, true, two_term_up) ||
        !isSupportedEngine(pp.prepared_store, pp.prepared_ref_qkv, pp.device_id, pp.n_qkv, pp.k, true) ||
        !isSupportedEngine(pp.prepared_store, pp.prepared_ref_z, pp.device_id, pp.n_z, pp.k, true) ||
        !isSupportedEngine(pp.prepared_store, pp.prepared_ref_a, pp.device_id, pp.n_a, pp.k, true) ||
        !isSupportedEngine(pp.prepared_store, pp.prepared_ref_b, pp.device_id, pp.n_b, pp.k, true) ||
        !isSupportedEngine(op.prepared_store, op.prepared_ref, pp.device_id, pp.k, pp.n_z, true))
    {
        return false;
    }

    // Capture exact canonical workspace buffer names from the original stages so PMA pricing matches identically
    std::string conv_slots_buf_name;
    std::size_t conv_slots_buf_bytes = 0u;
    std::string rec_slots_buf_name;
    std::size_t rec_slots_buf_bytes = 0u;
    if (has_capture)
    {
        const auto conv_ws = conv_stage->getWorkspaceRequirements(pp.m, pp.n_qkv, 4);
        const auto rec_ws = rec_stage->getWorkspaceRequirements(pp.m, pp.n_z, 128);
        if (conv_ws.buffers.empty() || rec_ws.buffers.empty())
            return false;
        conv_slots_buf_name = conv_ws.buffers[0].name;
        conv_slots_buf_bytes = conv_ws.buffers[0].size_bytes;
        rec_slots_buf_name = rec_ws.buffers[0].name;
        rec_slots_buf_bytes = rec_ws.buffers[0].size_bytes;
    }

    GroupedVerifierGDNDecl decl{
        .device = pp.device_id,
        .terminal_name = out_proj_name,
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
        .out_proj = op,
        .ssm_norm_gamma = ssm_norm_gamma,
        .ssm_norm_eps = ssm_norm_eps,
        .ssm_norm_subtract_one = ssm_norm_subtract_one,
        .ssm_norm_activation = ssm_norm_activation,
        .conv_slots_buf_name = std::move(conv_slots_buf_name),
        .conv_slots_buf_bytes = conv_slots_buf_bytes,
        .rec_slots_buf_name = std::move(rec_slots_buf_name),
        .rec_slots_buf_bytes = rec_slots_buf_bytes,
    };

    std::optional<PeerPushBinding> inline_out_pp;
    std::string inline_out_ar_name;
    if (pp.m == 1 && !has_capture &&
        ((pp.k == 2048 && dp.n == 256 && rp.n_k_heads == 4 && rp.n_heads == 8) ||
         (pp.k == 2560 && dp.n == 320 && rp.n_k_heads == 4 && rp.n_heads == 12)) &&
        !norm_stage->getParams().rows.liveRows.has_value() &&
        rp.request_seq_lens_device == nullptr &&
        rocm::grouped_verifier_qsa::supportsROCm60CUWave64GFX9InlinePeerPush(pp.device_id.ordinal))
    {
        auto expOp = [&](PreparedWeightStore *store, const std::optional<PreparedWeightRef> &ref,
                         int n, int k, bool allow_float, bool two_term_kb1,
                         common::VerifierMatrixOperand &out_op) -> bool {
            return store && ref &&
                   exportVerifierOperand(store->gemmKernel(*ref), n, n, k, allow_float, std::nullopt, out_op, two_term_kb1);
        };
        common::VerifierMatrixOperand op_hcd{}, op_hcu{}, op_qkv{}, op_z{}, op_a{}, op_b{}, op_out{}, op_inj{};
        bool inj_ok = !inj_params.has_value();
        if (inj_params && expOp(inj_params->prepared_store, inj_params->prepared_ref, 4, 4 * pp.k, true, false, op_inj))
            inj_ok = (op_inj.encoding == common::WeightEncoding::FP32 ||
                      op_inj.encoding == common::WeightEncoding::BF16 ||
                      op_inj.encoding == common::WeightEncoding::FP16 ||
                      (op_inj.encoding == common::WeightEncoding::NativeQuantised &&
                       op_inj.quantised.codebook_id == 19));
        auto isFloatEnc = [](common::WeightEncoding e) noexcept {
            return e == common::WeightEncoding::BF16 || e == common::WeightEncoding::FP16 ||
                   e == common::WeightEncoding::FP32;
        };
        auto isQ8OrFloat = [&](const common::VerifierMatrixOperand &o) noexcept {
            return isFloatEnc(o.encoding) ||
                   (o.encoding == common::WeightEncoding::NativeQuantised && o.quantised.codebook_id == 19);
        };
        if (inj_ok &&
            expOp(dp.prepared_store, dp.prepared_ref, dp.n, 4 * pp.k, true, false, op_hcd) &&
            expOp(up.prepared_store, up.prepared_ref, 4 * pp.k, dp.n, true, two_term_up, op_hcu) &&
            expOp(pp.prepared_store, pp.prepared_ref_qkv, pp.n_qkv, pp.k, true, false, op_qkv) &&
            expOp(pp.prepared_store, pp.prepared_ref_z, pp.n_z, pp.k, true, false, op_z) &&
            expOp(pp.prepared_store, pp.prepared_ref_a, pp.n_a, pp.k, true, false, op_a) &&
            expOp(pp.prepared_store, pp.prepared_ref_b, pp.n_b, pp.k, true, false, op_b) &&
            expOp(op.prepared_store, op.prepared_ref, pp.k, pp.n_z, true, false, op_out))
        {
            const bool any_float_main =
                isFloatEnc(op_hcd.encoding) || isFloatEnc(op_hcu.encoding) ||
                isFloatEnc(op_qkv.encoding) || isFloatEnc(op_z.encoding) || isFloatEnc(op_out.encoding);
            const bool float_shard_ok =
                (pp.k == 2048) && any_float_main &&
                isQ8OrFloat(op_hcd) && isQ8OrFloat(op_hcu) &&
                isQ8OrFloat(op_qkv) && isQ8OrFloat(op_z) && isQ8OrFloat(op_out) &&
                isQ8OrFloat(op_a) && isQ8OrFloat(op_b);
            bool quant_shard_ok = false;
            if (!any_float_main && two_term_up &&
                op_hcd.encoding == common::WeightEncoding::NativeQuantised &&
                op_hcu.encoding == common::WeightEncoding::NativeQuantised &&
                op_qkv.encoding == common::WeightEncoding::NativeQuantised &&
                op_z.encoding == common::WeightEncoding::NativeQuantised &&
                op_out.encoding == common::WeightEncoding::NativeQuantised &&
                op_hcd.quantised.codebook_id == 19 && op_hcd.k_partitions == 16 &&
                (op_hcu.quantised.codebook_id == 19 ||
                 (pp.k == 2048 &&
                  (op_hcu.quantised.codebook_id == 5 || op_hcu.quantised.codebook_id == 7 ||
                   op_hcu.quantised.codebook_id == 8))) &&
                op_hcu.k_partitions == 1 &&
                op_qkv.k_partitions == 16 && op_z.k_partitions == 16 && op_out.k_partitions == 16 &&
                op_a.encoding == op_b.encoding)
            {
                const bool ab_float = (op_a.encoding == common::WeightEncoding::FP16 || op_a.encoding == common::WeightEncoding::FP32);
                const bool ab_q8 = (op_a.encoding == common::WeightEncoding::NativeQuantised && op_a.quantised.codebook_id == 19);
                const int qcb = op_qkv.quantised.codebook_id;
                const int zcb = op_z.quantised.codebook_id;
                const int ocb = op_out.quantised.codebook_id;
                const auto isQ4568 = [](int cb) noexcept {
                    return cb == 5 || cb == 7 || cb == 8 || cb == 19;
                };
                quant_shard_ok = (pp.k == 2048)
                    ? ((ab_float || ab_q8) && isQ4568(qcb) && isQ4568(zcb) && isQ4568(ocb))
                    : ((ab_float && ((qcb == 19 && zcb == 19 && (ocb == 19 || ocb == 8)) ||
                                     (qcb == 8 && zcb == 8 && (ocb == 19 || ocb == 8)) ||
                                     (qcb == 19 && zcb == 8 && ocb == 19) ||
                                     (qcb == 7 && zcb == 8 && (ocb == 19 || ocb == 7)))) ||
                       (ab_q8 && qcb == 19 && zcb == 19 && ocb == 19));
            }
            const bool cb_ok = float_shard_ok || quant_shard_ok;
            if (cb_ok)
            {
                const auto consumers = graph.directConsumersOf(out_proj_name);
                if (consumers.size() == 1u && consumers.front() != graph.terminalNode())
                {
                    const auto *ar_node = graph.getNode(consumers.front());
                    const auto *ar = ar_node ? dynamic_cast<const TPAllreduceStage *>(ar_node->stage.get()) : nullptr;
                    const auto *out_tensor = dynamic_cast<const TensorBase *>(op.C);
                    if (ar_node && ar && out_tensor && ar_node->dependencies.size() == 1u &&
                        ar_node->dependencies.front() == out_proj_name)
                    {
                        const auto &ap = ar->params();
                        const std::size_t h_u = static_cast<std::size_t>(pp.k);
                        const std::size_t eff_cnt = (ap.count > 0u) ? ap.count : out_tensor->numel();
                        const std::string req_prec = ap.precision.empty() ? debugEnv().allreduce_precision : ap.precision;
                        const auto *local_tp = dynamic_cast<const ILocalTPContext *>(ap.tp_ctx);
                        if (ap.device_id == pp.device_id && ap.tensor == out_tensor &&
                            out_tensor->native_type() == TensorType::FP32 && eff_cnt == h_u &&
                            ap.sidebands.empty() && ap.sideband_workspace_bindings.empty() &&
                            !ap.live_rows.has_value() && !ap.request_rows.has_value() &&
                            req_prec != "fp16" && req_prec != "bf16" &&
                            local_tp && local_tp->isLocal() && local_tp->degree() == 4)
                        {
                            int tp_idx = -1;
                            const auto &devs = local_tp->devices();
                            for (std::size_t i = 0; i < devs.size(); ++i)
                            {
                                if (devs[i].device_type == pp.device_id.type &&
                                    devs[i].device_ordinal == pp.device_id.ordinal)
                                {
                                    tp_idx = static_cast<int>(i);
                                    break;
                                }
                            }
                            const std::size_t min_blocks = (h_u + 1023u) >> 10u;
                            PeerPushBinding pp_bind{};
                            if (tp_idx >= 0 && tp_idx < 4 &&
                                local_tp->exportPeerPushBinding(tp_idx, pp_bind) &&
                                pp_bind.endpoints != nullptr && pp_bind.abort != nullptr &&
                                pp_bind.layout.participants == 4 && pp_bind.layout.blocks >= min_blocks &&
                                pp_bind.layout.bank_elements >= h_u && pp_bind.rank == tp_idx)
                            {
                                inline_out_pp = pp_bind;
                                inline_out_ar_name = consumers.front();
                            }
                        }
                    }
                }
            }
        }
    }

    auto replacement = std::make_unique<RetainedROCmGroupedVerifierGDNStage>(std::move(decl));
    auto *replacement_raw = replacement.get();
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
    GraphNodeRef terminal = composer.ref(out_proj_name);
    members.push_back(terminal);

    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = std::move(members),
        .terminal = terminal,
        .replacement = std::move(replacement),
    });
    if (inline_out_pp && !inline_out_ar_name.empty())
    {
        replacement_raw->attachInlineOutPeerPush(*inline_out_pp);
        graph.removeNodeAndBypass(inline_out_ar_name);
    }
    return true;
}

bool tryBatchPublishROCmGroupedVerifierGDNStages(
    const std::vector<IComputeStage *> &stages,
    std::span<const int> device_row_index,
    void *stream,
    std::vector<bool> &handled,
    int &restored_count)
{
    if (!stream || !deviceVerifierStateMetadataCovers(device_row_index, 1, 1))
        return true;

    std::vector<std::size_t> indices;
    std::vector<ROCmBatchedShortConvRestoreEntry> conv_entries;
    std::vector<gdn::GDNDenseCompactAcceptedPrefixInput> gdn_inputs;
    indices.reserve(stages.size());
    conv_entries.reserve(stages.size());
    gdn_inputs.reserve(stages.size());

    void *native_stream = nullptr;
    int first_conv_rows = 0;
    int first_conv_state_size = 0;
    int first_conv_dev = -1;
    bool first_gdn_qualified = false;
    int first_gdn_dev = -1;

    for (std::size_t i = 0; i < stages.size(); ++i)
    {
        if (handled[i] || stages[i] == nullptr)
            continue;
        auto *gdn_stage = dynamic_cast<RetainedROCmGroupedVerifierGDNStage *>(stages[i]);
        if (!gdn_stage || !gdn_stage->hasVerifierStateCapture())
            continue;
        void *ns = nullptr;
        ROCmBatchedShortConvRestoreEntry ce{};
        int c_rows = 0, c_sz = 0, c_dev = -1, g_dev = -1;
        std::optional<gdn::GDNDenseCompactAcceptedPrefixInput> gi;
        bool g_qual = false;
        if (!gdn_stage->extractBatchedPublishEntry(
                device_row_index, stream, ns, ce, c_rows, c_sz, c_dev, gi, g_qual, g_dev) ||
            !gi.has_value())
            continue;
        if (indices.empty())
        {
            native_stream = ns;
            first_conv_rows = c_rows;
            first_conv_state_size = c_sz;
            first_conv_dev = c_dev;
            first_gdn_qualified = g_qual;
            first_gdn_dev = g_dev;
        }
        else if (ns != native_stream || c_rows != first_conv_rows ||
                 c_sz != first_conv_state_size || c_dev != first_conv_dev ||
                 g_qual != first_gdn_qualified || g_dev != first_gdn_dev)
        {
            continue;
        }
        indices.push_back(i);
        conv_entries.push_back(ce);
        gdn_inputs.push_back(*gi);
    }

    if (indices.size() < 2)
        return true;

    if (!rocmGDN_gpu_publish_capture_row_batched(
            conv_entries.data(),
            static_cast<int>(conv_entries.size()),
            device_row_index.data(),
            first_conv_rows,
            first_conv_state_size,
            first_conv_dev,
            native_stream))
    {
        LOG_ERROR("[RetainedROCmGroupedVerifierGDN] Batched ShortConv1d publication failed");
        return false;
    }

    rocmGDN_gpu_set_device(first_gdn_dev);
    if (!gdn::launchROCmDenseCompactAcceptedPrefixBatched(
            gdn_inputs.data(), gdn_inputs.size(), native_stream, first_gdn_qualified))
    {
        LOG_ERROR("[RetainedROCmGroupedVerifierGDN] Batched GDN recurrence publication failed");
        return false;
    }

    for (std::size_t idx : indices)
    {
        handled[idx] = true;
        ++restored_count;
        stages[idx]->clearVerifierStateCaptureBindingAfterPublication();
    }
    return true;
}

} // namespace llaminar2
#else
namespace llaminar2
{
bool lowerRetainedROCmGroupedVerifierGDN(ComputeGraph &, const std::string &, const std::string &)
{
    return false;
}
bool tryBatchPublishROCmGroupedVerifierGDNStages(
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
