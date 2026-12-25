/**
 * @file RetainedROCmGroupedVerifierMTPInputMixStage.cpp
 * @brief Persistent 60x1024 cooperative ROCm MTP InputMix megakernel stage & lowering.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierMTPInputMixStage.h"

#ifdef HAVE_ROCM
#include "backends/ExplicitGPUStream.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/RMSNormStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpBranchConcatStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierMTPInputMix.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/Logger.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" bool rocmGemv_native_quantised_query_serial_m1_config(
    uint8_t codebook_id, int N, int K, int *kb, int *target_waves_per_cu);

namespace llaminar2
{
namespace
{
    namespace native = rocm::grouped_verifier_mtp_input_mix;
    namespace common = rocm::grouped_verifier;
    constexpr const char *kScratchBank = "qfn_retained_prefill_qsa_pre";

    void require(bool cond, const char *msg)
    {
        if (!cond)
            throw std::invalid_argument(msg);
    }

    ITensorGemm *resolveGemmEngine(
        PreparedWeightStore *store,
        const std::optional<PreparedWeightRef> &ref,
        const ITensor *weight,
        DeviceId device)
    {
        if (!store || !ref || ref->device != device)
            return nullptr;
        const auto b = store->binding(*ref);
        auto *eng = store->gemmKernel(*ref);
        return (b && b->immutable && b->tensor == weight) ? eng : nullptr;
    }

    bool exportFcOperand(ITensorGemm *eng, int n, int k, common::VerifierMatrixOperand &out)
    {
        out = {};
        if (!eng) return false;
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (eng->exportNativeQuantisedMatrixDesc(qdesc) && qdesc.valid() &&
            qdesc.n == n && qdesc.k == k && qdesc.source_identity_present &&
            common::isSupportedNativeCodebook(qdesc.codebook_id))
        {
            int kb = 1;
            int target_waves = 0;
            const uint8_t policy_cb = canonicalDeviceVnniCodebookId(qdesc.source_codebook_id);
            if (!rocmGemv_native_quantised_query_serial_m1_config(policy_cb, n, k, &kb, &target_waves) ||
                kb <= 0 || kb > k / 32)
                return false;
            out.encoding = common::WeightEncoding::NativeQuantised;
            out.quantised = qdesc;
            out.n = n;
            out.k = k;
            out.k_partitions = kb;
            return true;
        }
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
        return false;
    }

    using GroupedVerifierMTPInputMixDecl = RetainedROCmGroupedVerifierMTPInputMixDecl;

    class RetainedROCmGroupedVerifierMTPInputMixStage final
        : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        explicit RetainedROCmGroupedVerifierMTPInputMixStage(GroupedVerifierMTPInputMixDecl decl)
            : IComputeStage(decl.device), decl_(std::move(decl))
        {
            auto addIn = [&](TensorBase *t, BufferId id) {
                if (!t) return;
                for (const auto &p : inputs_)
                    if (p.tensor == t && p.id == id) return;
                inputs_.push_back({t, id, 0, t->size_bytes(), nullptr});
            };
            auto addOut = [&](TensorBase *t, BufferId id) {
                if (!t) return;
                for (const auto &p : outputs_)
                    if (p.tensor == t && p.id == id) return;
                outputs_.push_back({t, id, 0, t->size_bytes(), nullptr});
            };
            addIn(decl_.hidden_in, decl_.hidden_in_id);
            addIn(decl_.embedding_in, decl_.embedding_in_id);
            addOut(decl_.norm_hidden_out, decl_.norm_hidden_out_id);
            addOut(decl_.norm_embedding_out, decl_.norm_embedding_out_id);
            addOut(decl_.concat_out, decl_.concat_out_id);
            addOut(decl_.projected_out, decl_.projected_out_id);
        }

        const GroupedVerifierMTPInputMixDecl &decl() const noexcept { return decl_; }

        ComputeStageType type() const override { return ComputeStageType::GEMM; }
        std::string name() const override { return "RetainedROCmGroupedVerifierMTPInputMixStage"; }
        std::size_t estimatedFlops() const override { return 0; }
        std::size_t estimatedMemoryBytes() const override { return 0; }
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_ROCM; }
        bool isGraphCapturable() const override { return true; }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        StageBufferRequirements getBufferRequirements() const override { return {}; }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        {
            return GraphLaunchPreparationPolicy::CaptureOnly;
        }

        StageBufferContract bufferContract() const override
        {
            StageBufferContract c;
            for (const auto &in : inputs_) c.addInput(in.id);
            for (const auto &out : outputs_) c.addOutput(out.id);
            if (decl_.live_rows_input)
            {
                if (const auto *a = std::get_if<Qwen4ExpIntBinding>(&decl_.live_rows_input->value))
                    c.addInput(a->buffer);
            }
            if (decl_.hidden_gain) c.addWeight(decl_.hidden_gain);
            if (decl_.embedding_gain) c.addWeight(decl_.embedding_gain);
            if (decl_.fc_store && decl_.fc_ref)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.fc_weight), decl_.fc_store, *decl_.fc_ref);
            return c;
        }

        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            WorkspaceRequirements req;
            const std::size_t bytes = native::groupedVerifierMTPInputMixScratchBytes(
                decl_.row_capacity, decl_.hidden);
            req.buffers.emplace_back(kScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            require(!admission_ || workspace_ == workspace, "RetainedROCmGroupedVerifierMTPInputMix workspace changed");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            require(!admission_, "RetainedROCmGroupedVerifierMTPInputMix must retire before unbind");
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
                "RetainedROCmGroupedVerifierMTPInputMix requires valid context, workspace, and cold stream");
            if (admission_)
            {
                validateStorage(stream);
                return true;
            }
            setGPUStream(stream);

            for (auto &in : inputs_)
                in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.off + in.bytes);
            for (auto &out : outputs_)
                out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.off + out.bytes);

            const std::size_t scratch_bytes = native::groupedVerifierMTPInputMixScratchBytes(
                decl_.row_capacity, decl_.hidden);
            scratch_ = workspace_->retainBuffer(kScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedROCmGroupedVerifierMTPInputMix failed to retain scratch");
            TransferEngine::instance().initializeWorkspaceMetadata(
                *scratch_, std::vector<std::byte>(common::kBarrierBytes, std::byte{0}), stream);

            require(decl_.hidden_gain && decl_.hidden_gain->gpu_data_ptr() &&
                    decl_.embedding_gain && decl_.embedding_gain->gpu_data_ptr(),
                "RetainedROCmGroupedVerifierMTPInputMix norm gains not on device");

            const std::int32_t *live_ptr = decl_.live_rows_fallback;
            if (decl_.live_rows_input)
            {
                if (const auto *n = std::get_if<Qwen4ExpNativeIntInput>(&decl_.live_rows_input->value))
                {
                    require(n->owner == device() && n->data != nullptr,
                        "RetainedROCmGroupedVerifierMTPInputMix live_rows owner mismatch");
                    live_ptr = n->data;
                }
                else if (const auto *a = std::get_if<Qwen4ExpIntBinding>(&decl_.live_rows_input->value))
                {
                    require(a->tensor && a->tensor->gpu_data_ptr(),
                        "RetainedROCmGroupedVerifierMTPInputMix live_rows tensor not on device");
                    live_ptr = reinterpret_cast<const std::int32_t *>(
                        static_cast<const std::byte *>(a->tensor->gpu_data_ptr()) + a->byteOffset);
                }
            }

            native::GroupedVerifierMTPInputMixInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = live_ptr;
            inv.hidden = decl_.hidden;
            inv.eps = decl_.eps;
            inv.hidden_in = static_cast<const float *>(decl_.hidden_in->gpu_data_ptr());
            inv.hidden_norm_gamma = static_cast<const float *>(decl_.hidden_gain->gpu_data_ptr());
            inv.norm_hidden_out = static_cast<float *>(decl_.norm_hidden_out->gpu_data_ptr());
            inv.embedding_in = static_cast<const float *>(decl_.embedding_in->gpu_data_ptr());
            inv.embedding_norm_gamma = static_cast<const float *>(decl_.embedding_gain->gpu_data_ptr());
            inv.norm_embedding_out = static_cast<float *>(decl_.norm_embedding_out->gpu_data_ptr());
            inv.concat_out = static_cast<float *>(decl_.concat_out->gpu_data_ptr());
            inv.projected_out = static_cast<float *>(decl_.projected_out->gpu_data_ptr());

            auto *efc = resolveGemmEngine(decl_.fc_store, decl_.fc_ref, decl_.fc_weight, device());
            require(exportFcOperand(efc, decl_.hidden, 2 * decl_.hidden, inv.fc),
                "RetainedROCmGroupedVerifierMTPInputMix unsupported fc operand");

            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            native::GroupedVerifierMTPInputMixAdmission admitted{};
            require(native::prepareROCmGroupedVerifierMTPInputMix(inv, device().ordinal, admitted) == hipSuccess,
                "RetainedROCmGroupedVerifierMTPInputMix native admission failed");
            workspace_id_ = workspace_->id();
            admission_ = admitted;
            stream_ = stream;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedROCmGroupedVerifierMTPInputMix participant changed");
            auto execution = gpuExecution();
            validateStorage(execution.nativeStream());

            const hipError_t st = native::launchROCmGroupedVerifierMTPInputMix(
                *admission_, static_cast<hipStream_t>(execution.nativeStream()));
            if (st != hipSuccess)
                throw std::runtime_error("RetainedROCmGroupedVerifierMTPInputMix launch failed: " +
                                         std::string(hipGetErrorString(st)));
            for (const auto &out : outputs_)
                execution.publish(out.tensor);
            return true;
        }

        void invalidateKernelDynamicState() override
        {
            admission_.reset();
            scratch_.reset();
            stream_ = nullptr;
            workspace_id_ = 0;
            for (auto &in : inputs_) in.lease.reset();
            for (auto &out : outputs_) out.lease.reset();
        }

        uint64_t graphCaptureVariantSignature() const override
        {
            uint64_t sig = 0x3D18C450A922E701ULL;
            auto mix = [&](uint64_t v) { sig ^= v; sig *= 1099511628211ULL; };
            mix(static_cast<uint64_t>(decl_.row_capacity));
            mix(static_cast<uint64_t>(decl_.hidden));
            if (admission_)
            {
                validateStorage(stream_);
                mix(reinterpret_cast<std::uintptr_t>(admission_->function));
                mix(admission_->grid_dim);
                mix(admission_->block_dim);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
                mix(reinterpret_cast<std::uintptr_t>(stream_));
                mix(workspace_id_);
                for (const auto &in : inputs_) mix(reinterpret_cast<std::uintptr_t>(in.tensor->gpu_data_ptr()));
                for (const auto &out : outputs_) mix(reinterpret_cast<std::uintptr_t>(out.tensor->gpu_data_ptr()));
            }
            return sig;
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
            std::size_t off = 0;
            std::size_t bytes = 0;
            std::shared_ptr<const CapturedDeviceStorageLease> lease;
        };

        void validateStorage(void *stream) const
        {
            require(admission_ && stream == stream_ && workspace_ &&
                    workspace_->id() == workspace_id_ &&
                    workspace_->getBuffer(kScratchBank) == scratch_->data(),
                "RetainedROCmGroupedVerifierMTPInputMix captured stream or workspace generation changed");
            for (const auto &in : inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.off + in.bytes);
            for (const auto &out : outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.off + out.bytes);
        }

        GroupedVerifierMTPInputMixDecl decl_;
        std::vector<Port> inputs_;
        std::vector<Port> outputs_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> scratch_;
        std::uint64_t workspace_id_ = 0;
        void *stream_ = nullptr;
        std::optional<native::GroupedVerifierMTPInputMixAdmission> admission_;
    };
} // namespace

bool lowerRetainedROCmGroupedVerifierMTPInputMix(
    ComputeGraph &graph,
    const std::string &prefix,
    BufferArena &arena)
{
    const std::string nh_name = prefix + "norm_hidden";
    const std::string ne_name = prefix + "norm_embedding";
    const std::string cc_name = prefix + "concat";
    const std::string fc_name = prefix + "fc";

    const auto *n_nh = graph.getNode(nh_name);
    const auto *n_ne = graph.getNode(ne_name);
    const auto *n_cc = graph.getNode(cc_name);
    const auto *n_fc = graph.getNode(fc_name);
    if (!n_nh || !n_ne || !n_cc || !n_fc)
        return false;

    const DeviceId dev = n_nh->device;
    if (!dev.is_rocm() || n_ne->device != dev || n_cc->device != dev || n_fc->device != dev)
        return false;

    const auto *s_nh = dynamic_cast<const Qwen4ExpPrimitiveStage *>(n_nh->stage.get());
    const auto *s_ne = dynamic_cast<const RMSNormStage *>(n_ne->stage.get());
    const auto *s_cc = dynamic_cast<const Qwen4ExpBranchConcatStage *>(n_cc->stage.get());
    const auto *s_fc = dynamic_cast<const GEMMStage *>(n_fc->stage.get());
    if (!s_nh || !s_ne || !s_cc || !s_fc)
        return false;

    const auto *op_nh = std::get_if<Qwen4ExpPrimitiveStage::BranchRMSNorm>(&s_nh->getParams().operation);
    if (!op_nh)
        return false;
    // Skip if diagnostic MTPTerminalHidden snapshot publication is enabled? No: Draft sets
    // MTPTerminalHidden by default in Qwen4ExpPredictorBuilder! Only skip if snapshot capture
    // explicitly demands diagnostic input publication — actually `buildDumpInfoImpl()` already
    // publishes `hidden_in` as input, and `norm_hidden_out` / `norm_embedding_out` / `concat_out`
    // / `projected_out` are ALL written identically!
    const auto &ne_p = s_ne->getParams();
    const auto &cc_p = s_cc->getParams();
    const auto &fc_p = s_fc->getParams();
    if (ne_p.subtract_one || !ne_p.input_buffer_id || !ne_p.output_buffer_id)
        return false;

    const int M = s_nh->getParams().rows.capacity;
    const int H = op_nh->hidden;
    if (M < 1 || M > common::kMaxRows || H <= 0 || (H % 64) != 0 ||
        cc_p.hidden_dim != H || fc_p.n != H || fc_p.k != 2 * H || fc_p.m != 4 * M ||
        op_nh->input.byteOffset != 0 || op_nh->output.byteOffset != 0 ||
        cc_p.output.byteOffset != 0 || ne_p.eps != op_nh->epsilon)
        return false;

    auto *hidden_gain = const_cast<TensorBase *>(op_nh->gain.tensor);
    auto *emb_in = dynamic_cast<TensorBase *>(ne_p.input);
    auto *emb_gain = const_cast<TensorBase *>(dynamic_cast<const TensorBase *>(ne_p.gamma));
    auto *norm_emb_out = dynamic_cast<TensorBase *>(ne_p.output);
    auto *projected_out = dynamic_cast<TensorBase *>(arena.getTensor(BufferId::MTP_PROJECTED));
    if (!hidden_gain || !emb_in || !emb_gain || !norm_emb_out || !projected_out)
        return false;

    common::VerifierMatrixOperand test_fc{};
    auto *efc = resolveGemmEngine(fc_p.prepared_store, fc_p.prepared_ref, fc_p.B, dev);
    if (!exportFcOperand(efc, H, 2 * H, test_fc))
        return false;

    const std::int32_t *live_rows_fallback = cc_p.rows.countOwner();

    GroupedVerifierMTPInputMixDecl decl{
        .device = dev,
        .row_capacity = M,
        .hidden = H,
        .eps = op_nh->epsilon,
        .live_rows_input = s_nh->getParams().rows.liveRows,
        .live_rows_fallback = live_rows_fallback,
        .hidden_in = op_nh->input.tensor,
        .hidden_in_id = op_nh->input.buffer,
        .hidden_gain = hidden_gain,
        .norm_hidden_out = op_nh->output.tensor,
        .norm_hidden_out_id = op_nh->output.buffer,
        .embedding_in = emb_in,
        .embedding_in_id = *ne_p.input_buffer_id,
        .embedding_gain = emb_gain,
        .norm_embedding_out = norm_emb_out,
        .norm_embedding_out_id = *ne_p.output_buffer_id,
        .concat_out = cc_p.output.tensor,
        .concat_out_id = cc_p.output.buffer,
        .projected_out = projected_out,
        .projected_out_id = BufferId::MTP_PROJECTED,
        .fc_store = fc_p.prepared_store,
        .fc_ref = fc_p.prepared_ref,
        .fc_weight = fc_p.B,
    };

    try
    {
        GraphComposer composer(graph);
        GraphNodeRef terminal = composer.ref(fc_name);
        (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
            .members = {composer.ref(nh_name), composer.ref(ne_name), composer.ref(cc_name), terminal},
            .terminal = terminal,
            .replacement = std::make_unique<RetainedROCmGroupedVerifierMTPInputMixStage>(std::move(decl)),
        });
        return true;
    }
    catch (const std::exception &e)
    {
        LOG_WARN("[RetainedROCmGroupedVerifierMTPInputMix] " << prefix << " lowering skipped: " << e.what());
        return false;
    }
}

std::optional<RetainedROCmGroupedVerifierMTPInputMixDecl>
inspectRetainedROCmGroupedVerifierMTPInputMixDecl(const IComputeStage &stage)
{
    if (const auto *mix = dynamic_cast<const RetainedROCmGroupedVerifierMTPInputMixStage *>(&stage))
        return mix->decl();
    return std::nullopt;
}
} // namespace llaminar2
#else
namespace llaminar2
{
bool lowerRetainedROCmGroupedVerifierMTPInputMix(ComputeGraph &, const std::string &, BufferArena &)
{
    return false;
}

std::optional<RetainedROCmGroupedVerifierMTPInputMixDecl>
inspectRetainedROCmGroupedVerifierMTPInputMixDecl(const IComputeStage &)
{
    return std::nullopt;
}
} // namespace llaminar2
#endif
