/**
 * @file RetainedROCmPrefillGDNStage.cpp
 * @brief Persistent cooperative per-layer ROCm Pre-Attention Full GDN Prefill stage & lowerer.
 *
 * Collapses the entire participant-local ROCm prefill GDN pre-attention region
 * (optional previous HC residual write, branch RMSNorm, optional HC injection
 * projection, HC down /4-SiLU + 2-term Q8, HC up, residual read, GDN QKV/Z/alpha/beta
 * projections, causal ShortConv1d + SiLU + compact Q/K L2-norm, GDN recurrence
 * [chunkwise WY for live_rows >= 192, exact serial recurrence for live_rows < 192],
 * GatedRMSNorm, and ssm_out projection) into ONE resident cooperative megakernel
 * node via @ref lowerLocalMegakernelRegion.
 *
 * Supports ALL 18 NativeQuantised codebooks plus FP16/BF16/FP32 small projections,
 * preserves every original arena buffer lease and cache-owned recurrent state
 * authority, advances the sequence-state cache frontier on the exact non-null
 * stream, and validates complete capture identity before every launch.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedROCmPrefillGDNStage.h"

#ifdef HAVE_ROCM
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/GDNProjectionStage.h"
#include "execution/compute_stages/stages/GDNRecurrenceStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/GatedRMSNormStage.h"
#include "execution/compute_stages/stages/ShortConv1dStage.h"
#include "execution/compute_stages/stages/qwen4exp/PrefillSPHCContract.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/IKVCache.h"
#include "kernels/rocm/gdn/ROCmGatedDeltaNet.h"
#include "kernels/rocm/gdn/ROCmShortConvolution.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDN.h"
namespace llaminar2::rocm::retained_prefill_gdn
{
    hipError_t prepareROCmRetainedPrefillGDN(
        const PrefillGDNInvocation &invocation, int device, PrefillGDNAdmission &admission, bool reserve_coresidency);
}
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <array>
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
    namespace native = rocm::retained_prefill_gdn;
    constexpr const char *kScratchBank = "qfn_retained_prefill_gdn";
    constexpr std::size_t kBarrierInitBytes = 512u;

    void require(bool condition, const char *message)
    {
        if (!condition)
            throw std::invalid_argument(message);
    }

    /** @brief Extract a device-resident INT32 live-row pointer from a Qwen4ExpIntInput. */
    const std::int32_t *resolveLiveRowsDevicePtr(const std::optional<Qwen4ExpIntInput> &input, DeviceId device)
    {
        if (!input.has_value())
            return nullptr;
        if (const auto *native_in = std::get_if<Qwen4ExpNativeIntInput>(&input->value))
        {
            require(native_in->owner == device && native_in->data != nullptr && native_in->capacity >= 1,
                "RetainedROCmPrefillGDN live_rows native input owner mismatch");
            return native_in->data;
        }
        if (const auto *arena_in = std::get_if<Qwen4ExpIntBinding>(&input->value))
        {
            require(arena_in->tensor != nullptr, "RetainedROCmPrefillGDN live_rows arena tensor missing");
            const auto *base = static_cast<const std::uint8_t *>(arena_in->tensor->gpu_data_ptr());
            require(base != nullptr, "RetainedROCmPrefillGDN live_rows arena tensor not device-resident");
            return reinterpret_cast<const std::int32_t *>(base + arena_in->byteOffset);
        }
        return nullptr;
    }

    /** @brief Bind an immutable prepared GEMM engine to a PrefillProjectionOperand (all 18 codebooks + FP16/BF16/FP32). */
    bool exportOperand(
        ITensorGemm *engine,
        int n,
        int k,
        bool allow_floating,
        native::PrefillProjectionOperand &out)
    {
        if (!engine) return false;
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (engine->exportNativeQuantisedMatrixDesc(qdesc) &&
            qdesc.valid() && qdesc.n == n && qdesc.k == k)
        {
            const int cb = qdesc.codebook_id;
            if (cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 24 || cb == 25 || cb == 26)
            {
                out.encoding = native::WeightEncoding::NativeQuantised;
                out.quantised = qdesc;
                out.floating_weights = nullptr;
                out.n = n;
                out.k = k;
                return true;
            }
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
                out.floating_weights = fdesc.data;
                out.n = n;
                out.k = k;
                return true;
            }
        }
        return false;
    }

    /** @brief Complete sealed declaration of one participant-local ROCm prefill GDN pre-attention region. */
    struct PrefillGDNDeclaration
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
        GEMMStage::Params out_proj;
        const ITensor *ssm_norm_gamma = nullptr;
        float ssm_norm_eps = 1e-6f;
        bool ssm_norm_subtract_one = false;
        GatedNormActivation ssm_norm_activation = GatedNormActivation::Sigmoid;
        bool reserve_coresidency = false;
    };

    class RetainedROCmPrefillGDNStage final : public IComputeStage, public IWorkspaceConsumer, public IPrefillHCPrefixStage
    {
    public:
        explicit RetainedROCmPrefillGDNStage(PrefillGDNDeclaration decl)
            : IComputeStage(decl.device), decl_(std::move(decl))
        {
            require(device().is_rocm() && decl_.row_capacity > 1 &&
                decl_.hidden > 0 && (decl_.hidden % 64) == 0 &&
                decl_.low_rank > 0 && (decl_.low_rank % 32) == 0,
                "RetainedROCmPrefillGDN requires valid ROCm prefill geometry");

            hc_prefix_desc_ = PrefillHCPrefixDescriptor{
                .site_kind = PrefillSPHCSiteKind::GDN,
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
                "RetainedROCmPrefillGDN skip_hc_prefix must be enabled cold once");
            skip_hc_prefix_ = true;
            rebuildPorts();
        }

        void rebuildPorts()
        {
            inputs_.clear();
            outputs_.clear();
            weights_.clear();
            auto addInput = [&](TensorBase *t, BufferId id, std::size_t elems) {
                require(t && t->native_type() == TensorType::FP32, "RetainedROCmPrefillGDN input must be FP32");
                if (std::none_of(inputs_.begin(), inputs_.end(), [&](const Port &p) { return p.tensor == t; }))
                    inputs_.push_back({t, id, elems * sizeof(float), {}});
            };
            auto addOutput = [&](TensorBase *t, BufferId id, std::size_t elems) {
                require(t && t->native_type() == TensorType::FP32, "RetainedROCmPrefillGDN output must be FP32");
                if (std::none_of(outputs_.begin(), outputs_.end(), [&](const Port &p) { return p.tensor == t; }))
                    outputs_.push_back({t, id, elems * sizeof(float), {}});
            };

            const std::size_t M = static_cast<std::size_t>(decl_.row_capacity);
            const std::size_t H = static_cast<std::size_t>(decl_.hidden);
            const std::size_t R = static_cast<std::size_t>(decl_.low_rank);

            if (skip_hc_prefix_)
            {
                addInput(decl_.read.output.tensor, decl_.read.output.buffer, M * H);
            }
            else
            {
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
                {
                    addOutput(dynamic_cast<TensorBase *>(decl_.injection->C), *decl_.injection->c_buffer_id, M * 4u);
                }
                addOutput(dynamic_cast<TensorBase *>(decl_.hc_down.C), *decl_.hc_down.c_buffer_id, M * R);
                if (decl_.hc_up.hc_residual_down)
                {
                    addOutput(decl_.hc_up.hc_residual_down->activated,
                        decl_.hc_up.hc_residual_down->buffer, M * R);
                }
                else if (decl_.hc_activation)
                {
                    addOutput(decl_.hc_activation->output.tensor,
                        decl_.hc_activation->output.buffer, M * R);
                }
                addOutput(dynamic_cast<TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id, M * 4u * H);
                addOutput(decl_.read.output.tensor, decl_.read.output.buffer, M * H);
            }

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
            weights_.push_back(const_cast<ITensor *>(decl_.ssm_norm_gamma));
        }

        ComputeStageType type() const override { return ComputeStageType::GDN_PROJECTION; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_ROCM; }
        bool isGraphCapturable() const override { return admission_.has_value(); }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        { return GraphLaunchPreparationPolicy::CaptureOnly; }
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }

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
            const std::size_t bytes = native::retainedROCmPrefillGDNScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank,
                decl_.rec.n_k_heads, decl_.rec.n_heads);
            req.buffers.emplace_back(kScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            require(!admission_ || workspace_ == workspace,
                "RetainedROCmPrefillGDN workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            require(!admission_, "RetainedROCmPrefillGDN must retire before workspace unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ &&
                workspace_->device() == device() && reinterpret_cast<std::uintptr_t>(stream) > 2 &&
                !isGraphCaptureActive(),
                "RetainedROCmPrefillGDN requires valid participant, workspace, and non-null cold stream");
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

            const std::size_t scratch_bytes = native::retainedROCmPrefillGDNScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank,
                decl_.rec.n_k_heads, decl_.rec.n_heads);
            scratch_ = workspace_->retainBuffer(kScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedROCmPrefillGDN failed to retain workspace scratch");

            auto resolveEngine = [&](PreparedWeightStore *store, const PreparedWeightRef &ref, const ITensor *weight) -> ITensorGemm * {
                require(store && ref.device == device(), "RetainedROCmPrefillGDN prepared ref device mismatch");
                const auto b = store->binding(ref);
                ITensorGemm *eng = store->gemmKernel(ref);
                require(b && b->immutable && b->tensor == weight && eng,
                    "RetainedROCmPrefillGDN prepared weight binding or engine missing");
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

            const auto *conv_kernel = dynamic_cast<const ROCmShortConvolution *>(decl_.conv.kernel);
            const auto *rec_kernel = dynamic_cast<const ROCmGatedDeltaNet *>(decl_.rec.kernel);
            const int conv_state_size = decl_.conv.channels * (decl_.conv.kernel_size - 1);
            const int rec_state_size = decl_.rec.n_heads * decl_.rec.d_k * decl_.rec.d_v;
            conv_state_ = conv_kernel ? conv_kernel->borrowedLiveDeviceState(conv_state_size) : nullptr;
            rec_state_ = rec_kernel ? rec_kernel->borrowedLiveDeviceState(rec_state_size) : nullptr;
            require(conv_state_ && rec_state_,
                "RetainedROCmPrefillGDN requires bound ROCm conv and recurrence device state");

            auto fptr = [](const ITensor *t) -> const float * {
                const auto *tb = dynamic_cast<const TensorBase *>(t);
                return tb ? static_cast<const float *>(tb->gpu_data_ptr()) : nullptr;
            };
            auto mptr = [](ITensor *t) -> float * {
                auto *tb = dynamic_cast<TensorBase *>(t);
                return tb ? static_cast<float *>(tb->gpu_data_ptr()) : nullptr;
            };

            const std::int32_t *live_rows = decl_.rec.request_seq_lens_device;
            if (!live_rows && decl_.gdn_proj.prefill_live_rows)
                live_rows = decl_.gdn_proj.prefill_live_rows->countOwner();
            if (!live_rows)
                live_rows = resolveLiveRowsDevicePtr(decl_.hc_rows.liveRows, device());

            native::PrefillGDNInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = live_rows;
            inv.hidden = decl_.hidden;
            inv.low_rank = decl_.low_rank;
            inv.hc_eps = decl_.hc_eps;
            inv.skip_hc_prefix = skip_hc_prefix_;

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
                require(exportOperand(eng_inj_, 4, 4 * decl_.hidden, true, inv.injection),
                    "RetainedROCmPrefillGDN unsupported HC injection weight encoding");
                inv.injection_out = mptr(decl_.injection->C);
            }

            require(exportOperand(eng_down_, decl_.low_rank, 4 * decl_.hidden, true, inv.hc_down),
                "RetainedROCmPrefillGDN unsupported HC down weight encoding");
            require(exportOperand(eng_up_, 4 * decl_.hidden, decl_.low_rank, true, inv.hc_up),
                "RetainedROCmPrefillGDN unsupported HC up weight encoding");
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
                inv.raw_down_out = mptr(decl_.hc_down.C);
                inv.activated_down_out = decl_.hc_activation
                    ? mptr(decl_.hc_activation->output.tensor)
                    : (decl_.hc_up.hc_residual_down ? mptr(decl_.hc_up.hc_residual_down->activated) : inv.raw_down_out);
            }
            inv.read_logits_out = mptr(decl_.hc_up.C);
            inv.mixed_out = mptr(decl_.read.output.tensor);

            require(exportOperand(eng_qkv_, decl_.gdn_proj.n_qkv, decl_.hidden, true, inv.w_qkv),
                "RetainedROCmPrefillGDN unsupported GDN QKV weight encoding");
            require(exportOperand(eng_z_, decl_.gdn_proj.n_z, decl_.hidden, true, inv.w_z),
                "RetainedROCmPrefillGDN unsupported GDN Z weight encoding");
            require(exportOperand(eng_a_, decl_.gdn_proj.n_a, decl_.hidden, true, inv.w_a),
                "RetainedROCmPrefillGDN unsupported GDN alpha weight encoding");
            require(exportOperand(eng_b_, decl_.gdn_proj.n_b, decl_.hidden, true, inv.w_b),
                "RetainedROCmPrefillGDN unsupported GDN beta weight encoding");
            inv.qkv_out = mptr(decl_.gdn_proj.output_qkv);
            inv.z_out = mptr(decl_.gdn_proj.output_z);
            inv.a_out = mptr(decl_.gdn_proj.output_a);
            inv.b_out = mptr(decl_.gdn_proj.output_b);

            inv.conv_weight = fptr(decl_.conv.weight);
            inv.conv_bias = decl_.conv.bias ? fptr(decl_.conv.bias) : nullptr;
            inv.conv_state = conv_state_;
            inv.gdn_recurrence_in = mptr(decl_.conv.output);
            inv.A_log = fptr(decl_.rec.A_log);
            inv.dt_bias = fptr(decl_.rec.dt_bias);
            inv.recurrence_state = rec_state_;
            inv.attn_output = mptr(decl_.rec.output);
            inv.ssm_norm_gamma = fptr(decl_.ssm_norm_gamma);
            inv.ssm_norm_eps = decl_.ssm_norm_eps;
            inv.ssm_norm_subtract_one = decl_.ssm_norm_subtract_one;
            inv.ssm_norm_activation = decl_.ssm_norm_activation;
            inv.n_k_heads = decl_.rec.n_k_heads;
            inv.n_v_heads = decl_.rec.n_heads;
            inv.global_v_offset = decl_.rec.global_v_head_offset;
            inv.use_qk_l2norm = decl_.rec.use_qk_l2norm;

            require(exportOperand(eng_out_, decl_.hidden, decl_.gdn_proj.n_z, true, inv.ssm_out),
                "RetainedROCmPrefillGDN unsupported GDN ssm_out weight encoding");
            // rec.output (attn_output) is strictly internal to this lowered GDN megakernel region:
            // fuse WY output + GatedRMSNorm + SingleQ8 in-register when ssm_out is NativeQuantised;
            // retain FP32 attn_output when ssm_out is floating (BF16/FP16/FP32).
            inv.skip_attn_output_store = (inv.ssm_out.encoding == native::WeightEncoding::NativeQuantised);
            inv.attn_proj_out = mptr(decl_.out_proj.C);

            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            native::PrefillGDNAdmission admitted{};
            require(native::prepareROCmRetainedPrefillGDN(inv, device().ordinal, admitted, decl_.reserve_coresidency) == hipSuccess,
                "RetainedROCmPrefillGDN native admission failed");

            TransferEngine::instance().initializeWorkspaceMetadata(
                *scratch_, std::vector<std::byte>(kBarrierInitBytes, std::byte{0}), stream);

            workspace_id_ = workspace_->id();
            stream_ = stream;
            admission_ = admitted;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedROCmPrefillGDN participant changed");
            const auto execution = gpuExecution();
            validateStorage(execution.nativeStream());
            for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
            for (auto *w : weights_) execution.requirePreparedInput(w);
            for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);

            if (native::launchROCmRetainedPrefillGDN(*admission_, static_cast<hipStream_t>(execution.nativeStream())) != hipSuccess)
                throw std::runtime_error("RetainedROCmPrefillGDN launch failed");

            if (decl_.rec.sequence_state_cache &&
                !decl_.rec.sequence_state_cache->advanceRecurrentSequenceState(
                    decl_.rec.layer_idx, decl_.rec.seq_len, decl_.rec.request_seq_lens_device,
                    decl_.rec.request_count, execution.nativeStream()))
            {
                throw std::runtime_error("RetainedROCmPrefillGDN recurrent sequence frontier advance failed");
            }

            for (const auto &out : outputs_) execution.publish(out.tensor);

            PerfStatsCollector::addCounter("kernel", "rocm_retained_prefill_gdn_megakernel_calls",
                1.0, "graph_capture", device().toString(),
                {{"row_cap", std::to_string(decl_.row_capacity)},
                 {"h", std::to_string(decl_.hidden)},
                 {"n_v_heads", std::to_string(decl_.rec.n_heads)},
                 {"path", admission_->general_codebooks ? "general_18cb" : "q8_fast"}});
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t sig = 0x504647444E524F43ull; // "PFGDNROC"
            const auto mix = [&](std::uint64_t v) { sig = (sig ^ v) * 1099511628211ull; };
            mix(static_cast<std::uint64_t>(decl_.row_capacity));
            mix(static_cast<std::uint64_t>(decl_.hidden));
            mix(static_cast<std::uint64_t>(decl_.low_rank));
            mix(static_cast<std::uint64_t>(decl_.rec.n_k_heads));
            mix(static_cast<std::uint64_t>(decl_.rec.n_heads));
            mix(decl_.prev_write.has_value() ? 1ull : 0ull);
            mix(decl_.injection.has_value() ? 1ull : 0ull);
            mix(skip_hc_prefix_ ? 1ull : 0ull);
            if (admission_)
            {
                validateStorage(stream_);
                const auto &inv = admission_->invocation;
                mix(reinterpret_cast<std::uintptr_t>(admission_->function));
                mix(admission_->grid);
                mix(reinterpret_cast<std::uintptr_t>(inv.live_rows));
                mix(reinterpret_cast<std::uintptr_t>(inv.scratch));
                mix(reinterpret_cast<std::uintptr_t>(stream_));
                mix(workspace_id_);
                mix(reinterpret_cast<std::uintptr_t>(inv.conv_state));
                mix(reinterpret_cast<std::uintptr_t>(inv.recurrence_state));
                mix(reinterpret_cast<std::uintptr_t>(inv.hc_down.quantised.payload));
                mix(reinterpret_cast<std::uintptr_t>(inv.hc_down.floating_weights));
                mix(reinterpret_cast<std::uintptr_t>(inv.hc_up.quantised.payload));
                mix(reinterpret_cast<std::uintptr_t>(inv.hc_up.floating_weights));
                mix(reinterpret_cast<std::uintptr_t>(inv.w_qkv.quantised.payload));
                mix(reinterpret_cast<std::uintptr_t>(inv.w_qkv.floating_weights));
                mix(reinterpret_cast<std::uintptr_t>(inv.w_z.quantised.payload));
                mix(reinterpret_cast<std::uintptr_t>(inv.w_z.floating_weights));
                mix(reinterpret_cast<std::uintptr_t>(inv.ssm_out.quantised.payload));
                mix(reinterpret_cast<std::uintptr_t>(inv.ssm_out.floating_weights));
                mix(inv.hc_up_two_term ? 1ull : 0ull);
                mix(inv.skip_attn_output_store ? 1ull : 0ull);
                for (const auto &in : inputs_) mix(reinterpret_cast<std::uintptr_t>(in.tensor->gpu_data_ptr()));
                for (const auto &out : outputs_) mix(reinterpret_cast<std::uintptr_t>(out.tensor->gpu_data_ptr()));
            }
            return sig;
        }

        void invalidateKernelDynamicState() override
        {
            admission_.reset();
            scratch_.reset();
            for (auto &in : inputs_) in.lease.reset();
            for (auto &out : outputs_) out.lease.reset();
            eng_down_ = eng_up_ = eng_qkv_ = eng_z_ = eng_a_ = eng_b_ = eng_out_ = eng_inj_ = nullptr;
            conv_state_ = nullptr;
            rec_state_ = nullptr;
            stream_ = nullptr;
        }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            for (const auto &in : inputs_)
                info.addInput("input", in.tensor,
                    static_cast<std::size_t>(decl_.row_capacity), in.tensor->cols());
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
                "RetainedROCmPrefillGDN captured stream or workspace generation changed");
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
                "RetainedROCmPrefillGDN live recurrent state owner changed");
        }

        PrefillGDNDeclaration decl_;
        std::optional<PrefillHCPrefixDescriptor> hc_prefix_desc_;
        bool skip_hc_prefix_ = false;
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
        std::optional<native::PrefillGDNAdmission> admission_;
    };

    /** @brief Check whether a prepared weight is a supported NativeQuantised codebook (or optional FP16/BF16/FP32). */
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
        if (eng->inspectPreparedNativeQuantisedMatrixDesc(qdesc) && qdesc.n == n && qdesc.k == k)
        {
            const int cb = qdesc.codebook_id;
            if (cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 24 || cb == 25 || cb == 26) return true;
        }
        if (allow_floating)
        {
            ContiguousFloatingPointWeightDescriptor fdesc{};
            if (eng->exportContiguousFloatingPointWeights(fdesc) && fdesc.valid() && fdesc.n == n && fdesc.k == k &&
                (fdesc.type == TensorType::FP16 || fdesc.type == TensorType::BF16 || fdesc.type == TensorType::FP32))
                return true;
        }
        return false;
    }
    struct PrefillGDNHCReadRegion
    {
        std::string previous_write;
        std::string branch_norm;
        std::string down;
        std::string activation;
        std::string up;
        std::string read;
        std::string injection;
    };

    /** @brief Discover a participant-local prefill HC read region supporting both TwoTermQ8 and FloatingNative read_activation. */
    bool discoverPrefillGDNHCReadRegion(
        const ComputeGraph &graph,
        const std::string &previous_write,
        const std::string &read_name,
        PrefillGDNHCReadRegion &out)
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

bool lowerRetainedROCmPrefillGDN(
    ComputeGraph &graph,
    const std::string &gdnProjectionName,
    const std::string &previousInputBoundary,
    bool reserveCoresidency)
{
    using Primitive = Qwen4ExpPrimitiveStage;
    const auto *target = graph.getNode(gdnProjectionName);
    const auto *projection = target ? dynamic_cast<const GDNProjectionStage *>(target->stage.get()) : nullptr;
    if (!projection) return false;
    const auto &pp = projection->getParams();
    if (!pp.device_id.is_rocm() || pp.m <= 1 || pp.k <= 0 || (pp.k % 64) != 0 ||
        pp.force_decode_equivalent_verifier_prefill || pp.verifier_row_range.has_value() ||
        pp.qkv_operand_precision != QuantizedActivationOperandPrecision::SingleQ8 ||
        !pp.input || !pp.input_buffer_id || !pp.prepared_store ||
        !pp.output_qkv || !pp.output_qkv_buffer_id ||
        !pp.output_z || !pp.output_z_buffer_id ||
        !pp.output_a || !pp.output_a_buffer_id ||
        !pp.output_b || !pp.output_b_buffer_id)
    {
        return false;
    }

    // Locate the direct HC ResidualRead producer feeding gdn_proj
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
    PrefillGDNHCReadRegion region;
    if (!discoverPrefillGDNHCReadRegion(graph, previousInputBoundary, read_name, region))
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

    // Check optional previous ResidualWrite absorption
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

    // Check optional HC injection projection absorption (preserve as local region export)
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

    // Discover closed downstream chain: gdn_proj -> short_conv -> gdn_recurrence -> [gated_rmsnorm] -> gdn_out_proj
    // Note: gdn_proj may also have direct edges to gdn_recurrence (a/b), gated_rmsnorm (z), and gdn_out_proj (z).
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

    const bool out_deps_closed = std::all_of(
        out_node->dependencies.begin(), out_node->dependencies.end(),
        [&](const std::string &dep) {
            return dep == gdnProjectionName || dep == conv_name || dep == rec_name ||
                   (!gated_norm_name.empty() && dep == gated_norm_name);
        });
    if (!out_deps_closed) return false;

    const auto &cp = conv_stage->getParams();
    const auto &rp = rec_stage->getParams();
    const auto &op = out_stage->getParams();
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
    if (cp.device_id != pp.device_id || rp.device_id != pp.device_id || op.device_id != pp.device_id ||
        cp.seq_len != pp.m || cp.request_count != 1 || cp.kernel_size != 4 ||
        cp.channels != pp.n_qkv || (pp.n_qkv & 7) != 0 ||
        cp.input != pp.output_qkv || !cp.output || !cp.output_buffer_id || !cp.weight ||
        cp.verifier_state_capture_rows != 0 || cp.speculative_state_slot_rows != 0 ||
        dynamic_cast<const ROCmShortConvolution *>(cp.kernel) == nullptr ||
        rp.seq_len != pp.m || rp.request_count != 1 || rp.d_k != 128 || rp.d_v != 128 ||
        rp.n_heads != pp.n_a || rp.n_heads != pp.n_b || rp.n_heads <= 0 ||
        rp.n_heads * 128 != pp.n_z || (pp.n_z & 7) != 0 ||
        rp.n_k_heads <= 0 || 2 * rp.n_k_heads * 128 + rp.n_heads * 128 != pp.n_qkv ||
        rp.Q != cp.output || rp.K != cp.output || rp.V != cp.output ||
        rp.alpha != pp.output_a || rp.beta != pp.output_b ||
        !rp.A_log || !rp.dt_bias || !rp.output || !rp.output_buffer_id ||
        rp.gpu_retained_workspace.has_value() ||
        rp.verifier_state_capture_rows != 0 || rp.speculative_state_slot_rows != 0 ||
        dynamic_cast<const ROCmGatedDeltaNet *>(rp.kernel) == nullptr ||
        rp.kernel->recurrenceStateLayout() != GDNRecurrenceStateLayout::ValueMajorKeyContiguous ||
        op.m != pp.m || op.n != pp.k || op.k != pp.n_z ||
        op.A != rp.output || !op.B || !op.C || !op.c_buffer_id ||
        op.bias != nullptr || op.bias_tensor != nullptr ||
        op.alpha != 1.0f || op.beta != 0.0f)
    {
        return false;
    }

    // Verify all weight matrices are supported (all 18 NativeQuantised codebooks + BF16/FP16/FP32)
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

    PrefillGDNDeclaration decl{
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
        .out_proj = op,
        .ssm_norm_gamma = ssm_norm_gamma,
        .ssm_norm_eps = ssm_norm_eps,
        .ssm_norm_subtract_one = ssm_norm_subtract_one,
        .ssm_norm_activation = ssm_norm_activation,
        .reserve_coresidency = reserveCoresidency,
    };

    auto replacement = std::make_unique<RetainedROCmPrefillGDNStage>(std::move(decl));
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
        .capture_policy = graph.defaultLocalRegionCapturePolicy(),
    });
    return true;
}

} // namespace llaminar2
#else
namespace llaminar2
{
bool lowerRetainedROCmPrefillGDN(ComputeGraph &, const std::string &, const std::string &, bool)
{
    return false;
}
} // namespace llaminar2
#endif
