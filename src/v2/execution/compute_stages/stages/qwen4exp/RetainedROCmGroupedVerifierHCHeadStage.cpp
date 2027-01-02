/**
 * @file RetainedROCmGroupedVerifierHCHeadStage.cpp
 * @brief Persistent 60x1024 cooperative ROCm terminal HC Head megakernel stage & lowering.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierHCHeadStage.h"

#ifdef HAVE_ROCM
#include "backends/ExplicitGPUStream.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCHead.h"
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
    namespace native = rocm::grouped_verifier_hc_head;
    namespace common = rocm::grouped_verifier;
    constexpr const char *kScratchBank = "qfn_retained_prefill_qsa_pre";

    void require(bool cond, const char *msg)
    {
        if (!cond)
            throw std::invalid_argument(msg);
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
                    "RetainedROCmGroupedVerifierHCHead live_rows owner mismatch");
                return n->data;
            }
            if (const auto *a = std::get_if<Qwen4ExpIntBinding>(&live_rows_input->value))
            {
                require(a->tensor != nullptr, "RetainedROCmGroupedVerifierHCHead live_rows tensor missing");
                const void *base = a->tensor->gpu_data_ptr();
                require(base != nullptr, "RetainedROCmGroupedVerifierHCHead live_rows tensor not on device");
                return reinterpret_cast<const std::int32_t *>(
                    static_cast<const std::byte *>(base) + a->byteOffset);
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

    bool exportNativeQuantisedOperand(
        ITensorGemm *eng,
        int n,
        int k,
        bool two_term_kb1,
        common::VerifierMatrixOperand &out)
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
                const uint8_t policy_cb = canonicalDeviceVnniCodebookId(qdesc.source_codebook_id);
                if (!rocmGemv_native_quantised_query_serial_m1_config(policy_cb, n, k, &kb, &target_waves) ||
                    kb <= 0 || kb > k / 32)
                    return false;
            }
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

    struct GroupedVerifierHCHeadDecl
    {
        DeviceId device{};
        std::string terminal_name;
        int row_capacity = 0;
        int hidden = 0;
        int low_rank = 0;
        float hc_eps = 1e-6f;
        bool two_term_up = true;
        std::optional<Qwen4ExpIntInput> live_rows_input;
        const std::int32_t *live_rows_fallback = nullptr;
        std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> prev_write;
        Qwen4ExpPrimitiveStage::BranchRMSNorm branch_norm;
        GEMMStage::Params hc_down;
        std::optional<Qwen4ExpPrimitiveStage::ResidualDown> hc_activation;
        GEMMStage::Params hc_up;
        Qwen4ExpPrimitiveStage::ResidualRead residual_read;
    };

    class RetainedROCmGroupedVerifierHCHeadStage final
        : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        explicit RetainedROCmGroupedVerifierHCHeadStage(GroupedVerifierHCHeadDecl decl)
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
        std::string name() const override { return "RetainedROCmGroupedVerifierHCHeadStage"; }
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

        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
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
            require(!admission_ || workspace_ == workspace, "RetainedROCmGroupedVerifierHCHead workspace changed");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            require(!admission_, "RetainedROCmGroupedVerifierHCHead must retire before unbind");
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
                "RetainedROCmGroupedVerifierHCHead requires valid context, workspace, and cold stream");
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
            require(scratch_ && scratch_->data(), "RetainedROCmGroupedVerifierHCHead failed to retain scratch");
            TransferEngine::instance().initializeWorkspaceMetadata(
                *scratch_, std::vector<std::byte>(common::kBarrierBytes, std::byte{0}), stream);

            auto *norm_gain_t = const_cast<TensorBase *>(decl_.branch_norm.gain.tensor);
            require(norm_gain_t && norm_gain_t->gpu_data_ptr(), "RetainedROCmGroupedVerifierHCHead norm_gain not on device");

            native::GroupedVerifierHCHeadInvocation inv{};
            inv.row_capacity = decl_.row_capacity;
            inv.live_rows = resolveLiveRowsPtr(decl_.live_rows_input, decl_.live_rows_fallback, device());
            inv.two_term_up = decl_.two_term_up;

            inv.hc.hidden = decl_.hidden;
            inv.hc.low_rank = decl_.low_rank;
            inv.hc.hc_eps = decl_.hc_eps;
            inv.hc.optional_read_logits_omittable = true;

            auto ptrAt = [](const Qwen4ExpFloatBinding &b) -> float * {
                return reinterpret_cast<float *>(static_cast<std::byte *>(b.tensor->gpu_data_ptr()) + b.byteOffset);
            };
            if (decl_.prev_write)
            {
                inv.hc.has_previous_write = true;
                inv.hc.prev_write_residual = ptrAt(decl_.prev_write->residual);
                inv.hc.prev_write_block = ptrAt(decl_.prev_write->block);
                inv.hc.prev_write_gates = ptrAt(decl_.prev_write->gateLogits);
                inv.hc.trunk_out = ptrAt(decl_.prev_write->output);
            }
            else
            {
                inv.hc.trunk_out = ptrAt(decl_.branch_norm.input);
            }
            inv.hc.norm_gain = static_cast<const float *>(norm_gain_t->gpu_data_ptr());
            inv.hc.normalized_out = ptrAt(decl_.branch_norm.output);
            inv.hc.raw_down_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.hc_down.C)->gpu_data_ptr());
            if (decl_.hc_activation)
                inv.hc.activated_down_out = ptrAt(decl_.hc_activation->output);
            else if (decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
                inv.hc.activated_down_out = static_cast<float *>(decl_.hc_up.hc_residual_down->activated->gpu_data_ptr());
            inv.hc.read_logits_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.hc_up.C)->gpu_data_ptr());
            inv.hc.mixed_out = ptrAt(decl_.residual_read.output);

            auto *edown = resolveGemmEngine(decl_.hc_down.prepared_store, decl_.hc_down.prepared_ref, decl_.hc_down.B, device());
            auto *eup = resolveGemmEngine(decl_.hc_up.prepared_store, decl_.hc_up.prepared_ref, decl_.hc_up.B, device());
            require(exportNativeQuantisedOperand(edown, decl_.low_rank, 4 * decl_.hidden, false, inv.hc.hc_down),
                "RetainedROCmGroupedVerifierHCHead unsupported hc_down operand");
            require(exportNativeQuantisedOperand(eup, 4 * decl_.hidden, decl_.low_rank, decl_.two_term_up, inv.hc.hc_up),
                "RetainedROCmGroupedVerifierHCHead unsupported hc_up operand");
            inv.two_term_up = decl_.two_term_up &&
                (inv.hc.hc_up.encoding == common::WeightEncoding::NativeQuantised);
            inv.hc.two_term_up = inv.two_term_up;

            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            native::GroupedVerifierHCHeadAdmission admitted{};
            require(native::prepareROCmGroupedVerifierHCHead(inv, device().ordinal, admitted) == hipSuccess,
                "RetainedROCmGroupedVerifierHCHead native admission failed");
            workspace_id_ = workspace_->id();
            admission_ = admitted;
            stream_ = stream;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device(), "RetainedROCmGroupedVerifierHCHead participant changed");
            auto execution = gpuExecution();
            validateStorage(execution.nativeStream());

            const hipError_t st = native::launchROCmGroupedVerifierHCHead(
                *admission_, static_cast<hipStream_t>(execution.nativeStream()));
            if (st != hipSuccess)
                throw std::runtime_error("RetainedROCmGroupedVerifierHCHead launch failed: " +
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
            uint64_t sig = 0x7A41E92C5B330811ULL;
            auto mix = [&](uint64_t v) { sig ^= v; sig *= 1099511628211ULL; };
            mix(static_cast<uint64_t>(decl_.row_capacity));
            mix(static_cast<uint64_t>(decl_.hidden));
            mix(static_cast<uint64_t>(decl_.low_rank));
            mix(static_cast<uint64_t>(decl_.two_term_up));
            mix(static_cast<uint64_t>(decl_.prev_write.has_value()));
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
                "RetainedROCmGroupedVerifierHCHead captured stream or workspace generation changed");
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

bool lowerRetainedROCmGroupedVerifierHCHead(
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
    if (!dev.is_rocm() || n_down->device != dev || n_up->device != dev || n_read->device != dev)
        return false;

    const auto *op_norm = std::get_if<Qwen4ExpPrimitiveStage::BranchRMSNorm>(&s_norm->getParams().operation);
    const auto *op_read = std::get_if<Qwen4ExpPrimitiveStage::ResidualRead>(&s_read->getParams().operation);
    if (!op_norm || !op_read)
        return false;

    const int M = s_norm->getParams().rows.capacity;
    const int H = op_norm->hidden;
    const int R = s_down->getParams().n;
    if (M < 1 || M > common::kMaxRows || H <= 0 || (H % 64) != 0 || R <= 0 || (R % 32) != 0)
        return false;
    if (s_down->getParams().k != 4 * H || s_up->getParams().n != 4 * H || s_up->getParams().k != R)
        return false;

    const bool two_term = (s_up->getParams().quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8);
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

    // Verify native quantised engines exist for both down and up before mutating the graph.
    common::VerifierMatrixOperand test_dn{}, test_up{};
    auto *edown = resolveGemmEngine(s_down->getParams().prepared_store, s_down->getParams().prepared_ref, s_down->getParams().B, dev);
    auto *eup = resolveGemmEngine(s_up->getParams().prepared_store, s_up->getParams().prepared_ref, s_up->getParams().B, dev);
    if (!exportNativeQuantisedOperand(edown, R, 4 * H, false, test_dn) ||
        !exportNativeQuantisedOperand(eup, 4 * H, R, two_term, test_up))
        return false;

    // Optional preceding ResidualWrite fusion (same boundary rule as GDN/QSA).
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
                            // Ensure no external node besides branch_norm consumes previousInputBoundary.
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
    if (s_down->getParams().verifier_row_range && s_down->getParams().verifier_row_range->countOwner())
        live_rows_fallback = s_down->getParams().verifier_row_range->countOwner();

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
        .hc_down = s_down->getParams(),
        .hc_activation = op_act,
        .hc_up = s_up->getParams(),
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
            .replacement = std::make_unique<RetainedROCmGroupedVerifierHCHeadStage>(std::move(decl)),
        });
        return true;
    }
    catch (const std::exception &e)
    {
        LOG_WARN("[RetainedROCmGroupedVerifierHCHead] " << hcPrefix << " lowering skipped: " << e.what());
        return false;
    }
}
} // namespace llaminar2
#else
namespace llaminar2
{
bool lowerRetainedROCmGroupedVerifierHCHead(
    ComputeGraph &, const std::string &, const std::string &, const std::string &)
{
    return false;
}
} // namespace llaminar2
#endif
