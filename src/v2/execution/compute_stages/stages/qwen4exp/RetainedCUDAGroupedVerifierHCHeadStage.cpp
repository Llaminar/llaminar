/**
 * @file RetainedCUDAGroupedVerifierHCHeadStage.cpp
 * @brief Persistent cooperative CUDA terminal HC Head megakernel stage & graph lowering.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAGroupedVerifierHCHeadStage.h"

#ifdef HAVE_CUDA
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillHostPolicy.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCHead.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2
{
namespace
{
    namespace native = cuda::grouped_verifier_hc_head;
    constexpr const char *kScratchBank = "qfn_cuda_megakernel_scratch";

    void require(bool cond, const char *msg)
    {
        if (!cond)
            throw std::invalid_argument(msg);
    }

    bool isSupportedCodebook(int cb) noexcept
    {
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 24 || cb == 25 || cb == 26;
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
                    "RetainedCUDAGroupedVerifierHCHead live_rows owner mismatch");
                return n->data;
            }
            if (const auto *a = std::get_if<Qwen4ExpIntBinding>(&live_rows_input->value))
            {
                require(a->tensor && a->tensor->gpu_data_ptr(),
                    "RetainedCUDAGroupedVerifierHCHead live_rows tensor not device-resident");
                return reinterpret_cast<const std::int32_t *>(
                    static_cast<const std::byte *>(a->tensor->gpu_data_ptr()) + a->byteOffset);
            }
        }
        return fallback_ptr;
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

    bool isEngineSupported(ITensorGemm *eng, int n, int k)
    {
        if (!eng)
            return false;
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (eng->inspectPreparedNativeQuantisedMatrixDesc(qdesc) &&
            qdesc.n == n && qdesc.k == k && isSupportedCodebook(qdesc.codebook_id))
            return true;
        ContiguousFloatingPointWeightDescriptor fdesc{};
        return eng->exportContiguousFloatingPointWeights(fdesc) &&
               fdesc.valid() && fdesc.n == n && fdesc.k == k &&
               (fdesc.type == TensorType::FP16 || fdesc.type == TensorType::BF16 || fdesc.type == TensorType::FP32);
    }

    bool bindNativeQuantisedProjection(
        ITensorGemm *eng,
        float *output,
        int n,
        int k,
        int sm_count,
        bool two_term_kb1,
        native::VerifierProjection &out)
    {
        out = {};
        if (!eng || !output)
            return false;
        DeviceNativeQuantisedMatrixDesc desc{};
        if (eng->exportNativeQuantisedMatrixDesc(desc) && desc.valid() &&
            desc.n == n && desc.k == k && desc.source_identity_present &&
            isSupportedCodebook(desc.codebook_id))
        {
            int ordered = 0, partitions = 1;
            if (!two_term_kb1)
            {
                if (!cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                        desc.source_codebook_id, n, k, sm_count, &ordered, &partitions) ||
                    partitions <= 0 || partitions > k / 32 || (!ordered && partitions != 1))
                    return false;
            }
            out.encoding = cuda::retained_prefill::WeightEncoding::NativeQuantised;
            out.weights = desc;
            out.output = output;
            out.k_partitions = partitions;
            out.blocks_per_partition = (k / 32 + partitions - 1) / partitions;
            out.ordered_kpar = (ordered != 0);
            return true;
        }
        ContiguousFloatingPointWeightDescriptor fdesc{};
        if (eng->exportContiguousFloatingPointWeights(fdesc) &&
            fdesc.valid() && fdesc.n == n && fdesc.k == k)
        {
            if (fdesc.type == TensorType::FP16) out.encoding = cuda::retained_prefill::WeightEncoding::FP16;
            else if (fdesc.type == TensorType::BF16) out.encoding = cuda::retained_prefill::WeightEncoding::BF16;
            else if (fdesc.type == TensorType::FP32) out.encoding = cuda::retained_prefill::WeightEncoding::FP32;
            else return false;
            out.floating_weights = fdesc.data;
            out.float_n = n;
            out.float_k = k;
            out.output = output;
            out.k_partitions = 1;
            out.blocks_per_partition = 1;
            out.ordered_kpar = false;
            return true;
        }
        return false;
    }

    struct GroupedVerifierHCHeadDecl
    {
        DeviceId device{};
        std::string terminal_name;
        int row_capacity = 0;
        int hidden = 0;
        int low_rank = 0;
        float hc_eps = 1e-6f;
        bool two_term_up = false;
        std::optional<Qwen4ExpIntInput> live_rows_input;
        const std::int32_t *live_rows_fallback = nullptr;
        std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> prev_write;
        Qwen4ExpPrimitiveStage::BranchRMSNorm branch_norm;
        GEMMStage::Params hc_down;
        std::optional<Qwen4ExpPrimitiveStage::ResidualDown> hc_activation;
        GEMMStage::Params hc_up;
        Qwen4ExpPrimitiveStage::ResidualRead residual_read;
    };

    class RetainedCUDAGroupedVerifierHCHeadStage final
        : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        explicit RetainedCUDAGroupedVerifierHCHeadStage(GroupedVerifierHCHeadDecl decl)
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
            if (decl_.prev_write)
            {
                addIn(decl_.prev_write->residual.tensor, decl_.prev_write->residual.buffer);
                addIn(decl_.prev_write->block.tensor, decl_.prev_write->block.buffer);
                addIn(decl_.prev_write->gateLogits.tensor, decl_.prev_write->gateLogits.buffer);
                addOut(decl_.prev_write->output.tensor, decl_.prev_write->output.buffer);
            }
            else
            {
                addIn(decl_.branch_norm.input.tensor, decl_.branch_norm.input.buffer);
            }
            if (decl_.live_rows_input)
            {
                if (const auto *a = std::get_if<Qwen4ExpIntBinding>(&decl_.live_rows_input->value))
                    inputs_.push_back({a->tensor, a->buffer, a->byteOffset, sizeof(std::int32_t), nullptr});
            }
            addOut(decl_.branch_norm.output.tensor, decl_.branch_norm.output.buffer);
            if (decl_.hc_down.c_buffer_id)
                addOut(dynamic_cast<TensorBase *>(decl_.hc_down.C), *decl_.hc_down.c_buffer_id);
            if (decl_.hc_activation)
                addOut(decl_.hc_activation->output.tensor, decl_.hc_activation->output.buffer);
            else if (decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
                addOut(decl_.hc_up.hc_residual_down->activated, decl_.hc_up.hc_residual_down->buffer);
            if (decl_.hc_up.c_buffer_id)
                addOut(dynamic_cast<TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id);
            addOut(decl_.residual_read.output.tensor, decl_.residual_read.output.buffer);
        }

        ComputeStageType type() const override { return ComputeStageType::MODEL_COMPUTE; }
        const char *stageTypeName() const override { return "QWEN4EXP_BRANCH_RMS_NORM"; }
        std::string name() const override { return decl_.terminal_name; }
        std::size_t estimatedFlops() const override { return 0; }
        std::size_t estimatedMemoryBytes() const override { return 0; }
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
        bool isGraphCapturable() const override { return admission_.has_value(); }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
        bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        StageBufferRequirements getBufferRequirements() const override { return {}; }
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
            if (decl_.branch_norm.gain.tensor)
                c.addWeight(const_cast<TensorBase *>(decl_.branch_norm.gain.tensor));
            if (decl_.hc_down.prepared_store && decl_.hc_down.prepared_ref)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.hc_down.B),
                    decl_.hc_down.prepared_store, *decl_.hc_down.prepared_ref);
            if (decl_.hc_up.prepared_store && decl_.hc_up.prepared_ref)
                c.addPreparedWeight(const_cast<ITensor *>(decl_.hc_up.B),
                    decl_.hc_up.prepared_store, *decl_.hc_up.prepared_ref);
            return c;
        }

        WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override
        {
            WorkspaceRequirements req;
            const std::size_t bytes = native::groupedVerifierHCHeadScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank);
            req.buffers.emplace_back(kScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            require(!admission_ || workspace_ == workspace,
                "RetainedCUDAGroupedVerifierHCHead workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            require(!admission_, "RetainedCUDAGroupedVerifierHCHead must retire before unbind");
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
                "RetainedCUDAGroupedVerifierHCHead requires valid context, workspace, and cold stream");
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

            const std::size_t scratch_bytes = native::groupedVerifierHCHeadScratchBytes(
                decl_.row_capacity, decl_.hidden, decl_.low_rank);
            scratch_ = workspace_->retainBuffer(kScratchBank, 0, scratch_bytes);
            require(scratch_ && scratch_->data(), "RetainedCUDAGroupedVerifierHCHead failed to retain scratch");

            auto *norm_gain_t = const_cast<TensorBase *>(decl_.branch_norm.gain.tensor);
            require(norm_gain_t && norm_gain_t->gpu_data_ptr(),
                "RetainedCUDAGroupedVerifierHCHead norm_gain not device-resident");

            auto ptrAt = [](const Qwen4ExpFloatBinding &b) -> float * {
                return reinterpret_cast<float *>(static_cast<std::byte *>(b.tensor->gpu_data_ptr()) + b.byteOffset);
            };
            const auto &hw = cudaHardwareMetadata().at(device().ordinal);

            native::GroupedVerifierHCHeadInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = resolveLiveRowsPtr(decl_.live_rows_input, decl_.live_rows_fallback, device());
            inv.hidden = decl_.hidden;
            inv.low_rank = decl_.low_rank;
            inv.hc_eps = decl_.hc_eps;
            inv.two_term_up = decl_.two_term_up;

            if (decl_.prev_write)
            {
                inv.has_previous_write = true;
                inv.prev_write_residual = ptrAt(decl_.prev_write->residual);
                inv.prev_write_block = ptrAt(decl_.prev_write->block);
                inv.prev_write_gates = ptrAt(decl_.prev_write->gateLogits);
                inv.trunk_out = ptrAt(decl_.prev_write->output);
            }
            else
            {
                inv.trunk_out = ptrAt(decl_.branch_norm.input);
            }
            inv.norm_gain = static_cast<const float *>(norm_gain_t->gpu_data_ptr());
            inv.normalized_out = ptrAt(decl_.branch_norm.output);
            if (decl_.hc_activation)
                inv.activated_down_out = ptrAt(decl_.hc_activation->output);
            else if (decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
                inv.activated_down_out = static_cast<float *>(decl_.hc_up.hc_residual_down->activated->gpu_data_ptr());
            inv.mixed_out = ptrAt(decl_.residual_read.output);

            auto *down_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.hc_down.C)->gpu_data_ptr());
            auto *up_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.hc_up.C)->gpu_data_ptr());
            auto *edown = resolveGemmEngine(decl_.hc_down.prepared_store, decl_.hc_down.prepared_ref, decl_.hc_down.B, device());
            auto *eup = resolveGemmEngine(decl_.hc_up.prepared_store, decl_.hc_up.prepared_ref, decl_.hc_up.B, device());
            require(bindNativeQuantisedProjection(edown, down_out, decl_.low_rank, 4 * decl_.hidden,
                                                  hw.sm_count, false, inv.hc_down),
                "RetainedCUDAGroupedVerifierHCHead unsupported hc_down operand");
            require(bindNativeQuantisedProjection(eup, up_out, 4 * decl_.hidden, decl_.low_rank,
                                                  hw.sm_count, decl_.two_term_up, inv.hc_up),
                "RetainedCUDAGroupedVerifierHCHead unsupported hc_up operand");

            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            workspace_id_ = workspace_->id();
            admission_ = native::prepareCUDAGroupedVerifierHCHead(device(), inv, workspace_id_);
            stream_ = stream;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(),
                "RetainedCUDAGroupedVerifierHCHead participant changed");
            const auto execution = gpuExecution();
            validateStorage(execution.nativeStream());
            for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
            for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
            native::launchCUDAGroupedVerifierHCHead(*admission_, execution.nativeStream(), workspace_id_);
            for (const auto &out : outputs_) execution.publish(out.tensor);
            PerfStatsCollector::addCounter("qfn_cuda_megakernel",
                "cuda_grouped_verifier_hc_head_launched", 1.0,
                "graph_capture", device().toString(),
                {{"compat", native::isVerifierHCHeadCompatMode(admission_->mode) ? "1" : "0"},
                 {"grid", std::to_string(admission_->grid)}});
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

        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t sig = 0x9C12F83A4E7705B3ULL;
            auto mix = [&](std::uint64_t v) { sig ^= v; sig *= 1099511628211ULL; };
            mix(static_cast<std::uint64_t>(device().ordinal));
            mix(static_cast<std::uint64_t>(decl_.row_capacity));
            mix(static_cast<std::uint64_t>(decl_.hidden));
            mix(static_cast<std::uint64_t>(decl_.low_rank));
            mix(static_cast<std::uint64_t>(decl_.two_term_up));
            mix(static_cast<std::uint64_t>(decl_.prev_write.has_value()));
            if (admission_)
            {
                validateStorage(stream_);
                mix(static_cast<std::uint64_t>(admission_->mode));
                mix(admission_->grid);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.norm_gain));
                mix(static_cast<std::uint64_t>(admission_->invocation.hc_down.encoding));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.hc_down.weights.payload));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.hc_down.floating_weights));
                mix(static_cast<std::uint64_t>(admission_->invocation.hc_up.encoding));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.hc_up.weights.payload));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.hc_up.floating_weights));
                mix(reinterpret_cast<std::uintptr_t>(stream_));
                mix(workspace_id_);
                for (const auto &in : inputs_) mix(reinterpret_cast<std::uintptr_t>(in.tensor->gpu_data_ptr()));
                for (const auto &out : outputs_) mix(reinterpret_cast<std::uintptr_t>(out.tensor->gpu_data_ptr()));
            }
            return sig ? sig : 1u;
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
                    workspace_->id() == workspace_id_ && scratch_ &&
                    workspace_->getBuffer(kScratchBank) == scratch_->data(),
                "RetainedCUDAGroupedVerifierHCHead captured stream or workspace generation changed");
            for (const auto &in : inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.off + in.bytes);
            for (const auto &out : outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.off + out.bytes);
        }

        GroupedVerifierHCHeadDecl decl_;
        std::vector<Port> inputs_;
        std::vector<Port> outputs_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> scratch_;
        std::uint64_t workspace_id_ = 0;
        void *stream_ = nullptr;
        std::optional<native::GroupedVerifierHCHeadAdmission> admission_;
    };
} // namespace

bool lowerRetainedCUDAGroupedVerifierHCHead(
    ComputeGraph &graph,
    const std::string &hcPrefix,
    const std::string &readNodeName,
    const std::string &previousInputBoundary)
{
    const std::string norm_name = hcPrefix + "branch_norm";
    const std::string down_name = hcPrefix + "read_down";
    const std::string act_name = hcPrefix + "read_activation";
    const std::string up_name = hcPrefix + "read_up";
    const std::string read_name = readNodeName.empty() ? (hcPrefix + "read") : readNodeName;

    const auto *n_norm = graph.getNode(norm_name);
    const auto *n_down = graph.getNode(down_name);
    const auto *n_up = graph.getNode(up_name);
    const auto *n_read = graph.getNode(read_name);
    if (!n_norm || !n_down || !n_up || !n_read)
        return false;

    const auto *s_norm = dynamic_cast<const Qwen4ExpPrimitiveStage *>(n_norm->stage.get());
    const auto *s_down = dynamic_cast<const GEMMStage *>(n_down->stage.get());
    const auto *s_up = dynamic_cast<const GEMMStage *>(n_up->stage.get());
    const auto *s_read = dynamic_cast<const Qwen4ExpPrimitiveStage *>(n_read->stage.get());
    if (!s_norm || !s_down || !s_up || !s_read)
        return false;

    const DeviceId dev = n_norm->device;
    if (!dev.is_cuda() || n_down->device != dev || n_up->device != dev || n_read->device != dev)
        return false;

    const auto *op_norm = std::get_if<Qwen4ExpPrimitiveStage::BranchRMSNorm>(&s_norm->getParams().operation);
    const auto *op_read = std::get_if<Qwen4ExpPrimitiveStage::ResidualRead>(&s_read->getParams().operation);
    if (!op_norm || !op_read)
        return false;

    const auto &dp = s_down->getParams();
    const auto &up = s_up->getParams();
    const int M = s_norm->getParams().rows.capacity;
    const int H = op_norm->hidden;
    const int R = dp.n;
    if (M < 1 || M > native::kMaxVerifierRows || H <= 0 || (H % 64) != 0 || R <= 0 || (R % 32) != 0)
        return false;
    if (dp.m != M || up.m != M || dp.k != 4 * H || up.n != 4 * H || up.k != R ||
        dp.bias || dp.bias_tensor || up.bias || up.bias_tensor ||
        dp.alpha != 1.0f || dp.beta != 0.0f || up.alpha != 1.0f || up.beta != 0.0f ||
        !dp.C || !up.C)
        return false;

    const bool two_term = (up.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8);
    if (!two_term && up.quantized_operand_precision != QuantizedActivationOperandPrecision::SingleQ8)
        return false;

    std::optional<Qwen4ExpPrimitiveStage::ResidualDown> op_act;
    const auto *n_act = graph.getNode(act_name);
    if (!two_term)
    {
        if (!n_act || n_act->device != dev)
            return false;
        const auto *s_act = dynamic_cast<const Qwen4ExpPrimitiveStage *>(n_act->stage.get());
        if (!s_act)
            return false;
        const auto *a = std::get_if<Qwen4ExpPrimitiveStage::ResidualDown>(&s_act->getParams().operation);
        if (!a || a->lowRank != R)
            return false;
        op_act = *a;
    }

    auto *edown = resolveGemmEngine(dp.prepared_store, dp.prepared_ref, dp.B, dev);
    auto *eup = resolveGemmEngine(up.prepared_store, up.prepared_ref, up.B, dev);
    if (!isEngineSupported(edown, R, 4 * H) || !isEngineSupported(eup, 4 * H, R))
        return false;

    // Optional preceding ResidualWrite fusion (same sole-consumer boundary rule as ROCm).
    std::string prev_write_name;
    std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> prev_write_op;
    if (!previousInputBoundary.empty())
    {
        if (const auto *pw_node = graph.getNode(previousInputBoundary))
        {
            if (pw_node->device == dev)
            {
                if (const auto *pw_stage = dynamic_cast<const Qwen4ExpPrimitiveStage *>(pw_node->stage.get()))
                {
                    if (const auto *pw = std::get_if<Qwen4ExpPrimitiveStage::ResidualWrite>(&pw_stage->getParams().operation))
                    {
                        if (pw->hidden == H &&
                            pw->output.tensor == op_norm->input.tensor &&
                            pw->output.buffer == op_norm->input.buffer &&
                            pw->output.byteOffset == op_norm->input.byteOffset &&
                            pw_stage->getParams().rows.capacity == M &&
                            n_norm->dependencies.size() == 1 &&
                            n_norm->dependencies[0] == previousInputBoundary)
                        {
                            bool sole_consumer = true;
                            for (const auto &name : graph.getExecutionOrder())
                            {
                                if (name == norm_name) continue;
                                const auto *nd = graph.getNode(name);
                                for (const auto &dep : nd->dependencies)
                                {
                                    if (dep == previousInputBoundary)
                                    {
                                        sole_consumer = false;
                                        break;
                                    }
                                }
                                if (!sole_consumer) break;
                            }
                            if (sole_consumer)
                            {
                                prev_write_name = previousInputBoundary;
                                prev_write_op = *pw;
                            }
                        }
                    }
                }
            }
        }
    }

    const std::int32_t *live_rows_fallback = nullptr;
    if (dp.verifier_row_range && dp.verifier_row_range->countOwner())
        live_rows_fallback = dp.verifier_row_range->countOwner();

    GroupedVerifierHCHeadDecl decl{
        .device = dev,
        .terminal_name = read_name,
        .row_capacity = M,
        .hidden = H,
        .low_rank = R,
        .hc_eps = op_norm->epsilon,
        .two_term_up = two_term,
        .live_rows_input = s_norm->getParams().rows.liveRows,
        .live_rows_fallback = live_rows_fallback,
        .prev_write = prev_write_op,
        .branch_norm = *op_norm,
        .hc_down = dp,
        .hc_activation = op_act,
        .hc_up = up,
        .residual_read = *op_read,
    };

    try
    {
        GraphComposer composer(graph);
        std::vector<GraphNodeRef> members;
        if (!prev_write_name.empty())
            members.push_back(composer.ref(prev_write_name));
        members.push_back(composer.ref(norm_name));
        members.push_back(composer.ref(down_name));
        if (op_act)
            members.push_back(composer.ref(act_name));
        members.push_back(composer.ref(up_name));
        GraphNodeRef terminal = composer.ref(read_name);
        members.push_back(terminal);

        (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
            .members = std::move(members),
            .terminal = terminal,
            .replacement = std::make_unique<RetainedCUDAGroupedVerifierHCHeadStage>(std::move(decl)),
        });
        return true;
    }
    catch (const std::exception &e)
    {
        LOG_WARN("[RetainedCUDAGroupedVerifierHCHead] " << hcPrefix << " lowering skipped: " << e.what());
        return false;
    }
}
} // namespace llaminar2
#else
namespace llaminar2
{
bool lowerRetainedCUDAGroupedVerifierHCHead(
    ComputeGraph &, const std::string &, const std::string &, const std::string &)
{
    return false;
}
} // namespace llaminar2
#endif
