/**
 * @file MoEIntermediateShardCUDAPrefillHCFFNStage.inc
 * @brief Persistent cooperative per-layer CUDA Post-Attention HC+Router+Shared+Routed MoE Prefill stage.
 *
 * Included inside MoEIntermediateShardPipeline.cpp's anonymous namespace so it shares
 * Binding, Stage, and descriptor-declaration authority with ResidentStage and CUDAMappedRetainedStage.
 */

#ifdef HAVE_CUDA

namespace cuda_prefill_hc_ffn = cuda::retained_prefill_hc_ffn;

namespace
{
    constexpr const char *kCUDAPrefillHCFFNScratchBank = "qfn_cuda_megakernel_scratch";

    bool exportCUDAPrefillHCFFNMatrixOperand(
        ITensorGemm *engine,
        int n,
        int k,
        bool allow_floating,
        cuda_prefill_hc_ffn::PrefillMatrixOperand &out)
    {
        if (!engine) return false;
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (engine->exportNativeQuantisedMatrixDesc(qdesc) &&
            qdesc.valid() && qdesc.n == n && qdesc.k == k)
        {
            const int cb = qdesc.codebook_id;
            if (cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 24 || cb == 25 || cb == 26)
            {
                out.encoding = cuda_prefill_hc_ffn::WeightEncoding::NativeQuantised;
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
                if (fdesc.type == TensorType::FP16) out.encoding = cuda_prefill_hc_ffn::WeightEncoding::FP16;
                else if (fdesc.type == TensorType::BF16) out.encoding = cuda_prefill_hc_ffn::WeightEncoding::BF16;
                else if (fdesc.type == TensorType::FP32) out.encoding = cuda_prefill_hc_ffn::WeightEncoding::FP32;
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

    const std::int32_t *resolveCUDAHCFFNLiveRowsPtr(
        const std::optional<Qwen4ExpIntInput> &hc_live,
        const std::int32_t *router_live,
        DeviceId device)
    {
        const std::int32_t *hc_ptr = nullptr;
        if (hc_live.has_value())
        {
            if (const auto *native_in = std::get_if<Qwen4ExpNativeIntInput>(&hc_live->value))
            {
                if (native_in->owner != device || !native_in->data || native_in->capacity < 1)
                    throw std::invalid_argument("CUDAHCFFN live_rows native input owner mismatch");
                hc_ptr = native_in->data;
            }
            else if (const auto *arena_in = std::get_if<Qwen4ExpIntBinding>(&hc_live->value))
            {
                if (!arena_in->tensor || !arena_in->tensor->gpu_data_ptr())
                    throw std::invalid_argument("CUDAHCFFN live_rows arena tensor not device-resident");
                hc_ptr = reinterpret_cast<const std::int32_t *>(
                    static_cast<const std::uint8_t *>(arena_in->tensor->gpu_data_ptr()) + arena_in->byteOffset);
            }
        }
        if (hc_ptr && router_live && hc_ptr != router_live)
            throw std::invalid_argument("CUDAHCFFN HC live_rows disagrees with router live_rows");
        return router_live ? router_live : hc_ptr;
    }
} // namespace

struct CUDAPrefillHCFFNDeclaration
{
    std::shared_ptr<Binding> binding;
    MoERoutingStage::Params router;
    SharedExpertFFNStage::Params shared;
    SharedExpertGateStage::Params gate;
    Qwen4ExpStageRows hc_rows{};
    float hc_eps = 1e-6f;
    int low_rank = 0;
    std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> prev_write;
    Qwen4ExpPrimitiveStage::BranchRMSNorm branch_norm;
    std::optional<GEMMStage::Params> injection;
    GEMMStage::Params hc_down;
    GEMMStage::Params hc_up;
    Qwen4ExpPrimitiveStage::ResidualRead read;
    std::string terminal_name;
};

class CUDARetainedPrefillHCFFNStage final : public IComputeStage, public IWorkspaceConsumer
{
public:
    explicit CUDARetainedPrefillHCFFNStage(CUDAPrefillHCFFNDeclaration decl)
        : IComputeStage(decl.binding->device()), decl_(std::move(decl))
    {
        const auto &p = decl_.binding->params;
        const int M = p.rows;
        const int H = static_cast<int>(decl_.binding->original.modelColumns());
        const int R = decl_.low_rank;

        auto addInput = [&](TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("CUDARetainedPrefillHCFFN input must be FP32");
            if (std::none_of(inputs_.begin(), inputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                inputs_.push_back({t, id, elems * sizeof(float), {}});
        };
        auto addOutput = [&](TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("CUDARetainedPrefillHCFFN output must be FP32");
            if (std::none_of(outputs_.begin(), outputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                outputs_.push_back({t, id, elems * sizeof(float), {}});
        };

        const std::size_t uM = static_cast<std::size_t>(M);
        const std::size_t uH = static_cast<std::size_t>(H);
        const std::size_t uR = static_cast<std::size_t>(R);
        const std::size_t uK = static_cast<std::size_t>(p.top_k);

        if (decl_.prev_write)
        {
            addInput(decl_.prev_write->residual.tensor, decl_.prev_write->residual.buffer, uM * 4u * uH);
            addInput(decl_.prev_write->block.tensor, decl_.prev_write->block.buffer, uM * uH);
            addInput(decl_.prev_write->gateLogits.tensor, decl_.prev_write->gateLogits.buffer, uM * 4u);
            addOutput(decl_.prev_write->output.tensor, decl_.prev_write->output.buffer, uM * 4u * uH);
        }
        else
        {
            addInput(decl_.branch_norm.input.tensor, decl_.branch_norm.input.buffer, uM * 4u * uH);
        }
        addOutput(decl_.branch_norm.output.tensor, decl_.branch_norm.output.buffer, uM * 4u * uH);
        if (decl_.injection)
            addOutput(dynamic_cast<TensorBase *>(decl_.injection->C), *decl_.injection->c_buffer_id, uM * 4u);
        addOutput(dynamic_cast<TensorBase *>(decl_.hc_down.C), *decl_.hc_down.c_buffer_id, uM * uR);
        if (decl_.hc_up.hc_residual_down)
            addOutput(decl_.hc_up.hc_residual_down->activated, decl_.hc_up.hc_residual_down->buffer, uM * uR);
        addOutput(dynamic_cast<TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id, uM * 4u * uH);
        addOutput(decl_.read.output.tensor, decl_.read.output.buffer, uM * uH);
        addOutput(decl_.router.output_indices, decl_.router.output_indices_buffer_id, uM * uK);
        addOutput(decl_.router.output_weights, decl_.router.output_weights_buffer_id, uM * uK);
        addOutput(dynamic_cast<TensorBase *>(p.route_partials.tensor), p.route_partials.id, uM * uK * uH);
        addOutput(dynamic_cast<TensorBase *>(p.output.tensor), p.output.id, uM * uH);
        addOutput(decl_.shared.output, decl_.shared.output_buffer_id, uM * uH);
        addOutput(decl_.gate.combined_output, decl_.gate.combined_output_buffer_id, uM * uH);

        weights_.push_back(const_cast<TensorBase *>(decl_.branch_norm.gain.tensor));
        weights_.push_back(decl_.router.gate_weights);
        weights_.push_back(decl_.gate.gate_inp);
    }

    ComputeStageType type() const override { return ComputeStageType::MOE_SHARED_EXPERT_GATE; }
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
        contract.addPreparedWeight(decl_.shared.gate_w, decl_.shared.prepared_store, *decl_.shared.prepared_ref_gate);
        contract.addPreparedWeight(decl_.shared.up_w, decl_.shared.prepared_store, *decl_.shared.prepared_ref_up);
        contract.addPreparedWeight(decl_.shared.down_w, decl_.shared.prepared_store, *decl_.shared.prepared_ref_down);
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

    WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override
    {
        WorkspaceRequirements req;
        const auto &p = decl_.binding->params;
        const int H = static_cast<int>(decl_.binding->original.modelColumns());
        const int Fr = static_cast<int>(decl_.binding->original.localIntermediateColumns());
        const std::size_t bytes = cuda_prefill_hc_ffn::retainedCUDAPrefillHCFFNScratchBytes(
            p.rows, H, decl_.low_rank, decl_.router.num_experts,
            p.top_k, Fr, decl_.shared.intermediate);
        req.buffers.emplace_back(kCUDAPrefillHCFFNScratchBank, bytes, 64, true,
            WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
        return req;
    }

    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        if (admission_ && workspace_ != workspace)
            throw std::logic_error("CUDARetainedPrefillHCFFN workspace changed while captured");
        workspace_ = workspace;
    }

    void unbindWorkspace() override
    {
        if (admission_)
            throw std::logic_error("CUDARetainedPrefillHCFFN must retire before workspace unbind");
        workspace_ = nullptr;
    }

    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        if (!ctx || ctx->deviceId() != device() || !workspace_ ||
            workspace_->device() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            isGraphCaptureActive())
            throw std::logic_error("CUDARetainedPrefillHCFFN requires valid participant, workspace, and cold stream");
        if (admission_)
        {
            validateStorage(stream);
            return true;
        }
        setGPUStream(stream);
        const auto &p = decl_.binding->params;
        const int H = static_cast<int>(decl_.binding->original.modelColumns());
        const int Fr = static_cast<int>(decl_.binding->original.localIntermediateColumns());

        for (auto &in : inputs_)
            in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.bytes);
        for (auto &out : outputs_)
            out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.bytes);

        const std::size_t scratch_bytes = cuda_prefill_hc_ffn::retainedCUDAPrefillHCFFNScratchBytes(
            p.rows, H, decl_.low_rank, decl_.router.num_experts,
            p.top_k, Fr, decl_.shared.intermediate);
        scratch_ = workspace_->retainBuffer(kCUDAPrefillHCFFNScratchBank, 0, scratch_bytes);
        if (!scratch_ || !scratch_->data())
            throw std::runtime_error("CUDARetainedPrefillHCFFN failed to retain scratch bank");

        auto requireWeightPtr = [&](const TensorBase *t) -> const void * {
            if (!t || !t->gpu_data_ptr())
                throw std::runtime_error("CUDARetainedPrefillHCFFN weight must be device-resident before capture");
            return t->gpu_data_ptr();
        };

        cuda_prefill_hc_ffn::PrefillHCFFNInvocation inv{};
        inv.row_capacity = p.rows;
        inv.live_rows = resolveCUDAHCFFNLiveRowsPtr(
            decl_.hc_rows.liveRows, decl_.router.active_row_count_device, device());
        inv.hidden = H;
        inv.low_rank = decl_.low_rank;
        inv.num_experts = decl_.router.num_experts;
        inv.top_k = p.top_k;
        inv.routed_intermediate = Fr;
        inv.shared_intermediate = decl_.shared.intermediate;
        inv.hc_eps = decl_.hc_eps;
        inv.norm_topk_prob = decl_.router.norm_topk_prob;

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
        inv.hc_norm_gain = static_cast<const float *>(requireWeightPtr(decl_.branch_norm.gain.tensor));
        inv.hc_normalized_out = static_cast<float *>(decl_.branch_norm.output.tensor->gpu_data_ptr());

        if (decl_.injection)
        {
            auto *eng = decl_.injection->prepared_store->gemmKernel(*decl_.injection->prepared_ref);
            if (!exportCUDAPrefillHCFFNMatrixOperand(eng, 4, 4 * H, true, inv.hc_injection))
                throw std::runtime_error("CUDARetainedPrefillHCFFN failed to export hc_injection operand");
            inv.hc_injection_out = static_cast<float *>(decl_.injection->C->gpu_data_ptr());
        }

        if (!exportCUDAPrefillHCFFNMatrixOperand(
                decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref),
                decl_.low_rank, 4 * H, false, inv.hc_down))
            throw std::runtime_error("CUDARetainedPrefillHCFFN failed to export hc_down operand");
        inv.hc_raw_down_out = static_cast<float *>(decl_.hc_down.C->gpu_data_ptr());
        inv.hc_activated_down_out = static_cast<float *>(
            decl_.hc_up.hc_residual_down ? decl_.hc_up.hc_residual_down->activated->gpu_data_ptr() : decl_.hc_down.C->gpu_data_ptr());

        if (!exportCUDAPrefillHCFFNMatrixOperand(
                decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref),
                4 * H, decl_.low_rank, false, inv.hc_up))
            throw std::runtime_error("CUDARetainedPrefillHCFFN failed to export hc_up operand");
        inv.hc_read_logits_out = static_cast<float *>(decl_.hc_up.C->gpu_data_ptr());
        inv.hc_mixed_out = static_cast<float *>(decl_.read.output.tensor->gpu_data_ptr());
        inv.ffn_norm_gain = nullptr;
        inv.ffn_normalized_out = nullptr;

        const auto rtype = decl_.router.gate_weights->native_type();
        const void *router_src_ptr = requireWeightPtr(decl_.router.gate_weights);
        if (rtype == TensorType::FP32) inv.router_weights.encoding = cuda_prefill_hc_ffn::WeightEncoding::FP32;
        else if (rtype == TensorType::FP16) inv.router_weights.encoding = cuda_prefill_hc_ffn::WeightEncoding::FP16;
        else if (rtype == TensorType::BF16) inv.router_weights.encoding = cuda_prefill_hc_ffn::WeightEncoding::BF16;
        else throw std::runtime_error("CUDARetainedPrefillHCFFN unsupported router weight dtype");
        inv.router_weights.floating_weights = router_src_ptr;
        inv.router_weights.n = decl_.router.num_experts;
        inv.router_weights.k = H;
        inv.routing_indices_out = static_cast<float *>(decl_.router.output_indices->gpu_data_ptr());
        inv.routing_weights_out = static_cast<float *>(decl_.router.output_weights->gpu_data_ptr());

        if (!exportCUDAPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_gate),
                decl_.shared.intermediate, H, false, inv.shared_gate) ||
            !exportCUDAPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_up),
                decl_.shared.intermediate, H, false, inv.shared_up) ||
            !exportCUDAPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_down),
                H, decl_.shared.intermediate, false, inv.shared_down))
            throw std::runtime_error("CUDARetainedPrefillHCFFN failed to export shared expert operands");
        inv.shared_gate_inp = static_cast<const float *>(requireWeightPtr(decl_.gate.gate_inp));
        inv.shared_output = static_cast<float *>(decl_.shared.output->gpu_data_ptr());

        inv.runtime_layer = p.runtime->deviceLayerState(decl_.binding->layer);
        if (!inv.runtime_layer)
            throw std::runtime_error("CUDARetainedPrefillHCFFN missing device runtime layer state");
        inv.record_prefill_demand = (p.demand == MoEGroupedPlanDemand::OrdinaryPrefill);
        std::uint64_t gu_mask = 0u, dn_mask = 0u;
        bool saw_valid_gu = false;
        bool gu_all_coded = true;
        for (const auto &desc : decl_.binding->descriptors)
        {
            if (desc.gate.valid())
            {
                saw_valid_gu = true;
                gu_mask |= (1ull << desc.gate.codebook_id);
                if ((desc.gate.metadata_layout & 0x80u) == 0u) gu_all_coded = false;
            }
            if (desc.up.valid())
            {
                saw_valid_gu = true;
                gu_mask |= (1ull << desc.up.codebook_id);
                if ((desc.up.metadata_layout & 0x80u) == 0u) gu_all_coded = false;
            }
            if (desc.down.valid()) dn_mask |= (1ull << desc.down.codebook_id);
        }
        bool has_cpu_cohort_peer = false;
        if (p.family && p.family->cohort())
        {
            for (const auto &member : p.family->cohort()->participants())
            {
                if (member.address.toLocalDeviceId().is_cpu())
                {
                    has_cpu_cohort_peer = true;
                    break;
                }
            }
        }
        if (gu_mask == 0u || dn_mask == 0u || has_cpu_cohort_peer)
        {
            gu_mask |= decl_.binding->descriptor_declaration.nativeGateUpEnvelope().execution_codebook_mask;
            dn_mask |= decl_.binding->descriptor_declaration.nativeDownEnvelope().execution_codebook_mask;
            gu_all_coded = false;
        }
        if (!saw_valid_gu)
            gu_all_coded = false;
        inv.routed_gate_up_codebook_mask = gu_mask;
        inv.routed_down_codebook_mask = dn_mask;
        inv.routed_gate_up_all_coded = gu_all_coded;

        inv.route_partials = static_cast<float *>(p.route_partials.tensor->gpu_data_ptr());
        inv.routed_out = static_cast<float *>(p.output.tensor->gpu_data_ptr());
        inv.combined_out = static_cast<float *>(decl_.gate.combined_output->gpu_data_ptr());

        inv.scratch = scratch_->data();
        inv.scratch_bytes = scratch_bytes;

        workspace_id_ = workspace_->id();
        admission_ = cuda_prefill_hc_ffn::prepareCUDARetainedPrefillHCFFN(device(), inv, workspace_id_);
        prepared_stream_ = stream;
        validateStorage(stream);
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ctx || ctx->deviceId() != device() || !admission_)
            throw std::logic_error("CUDARetainedPrefillHCFFN executed without valid admission");
        const auto execution = gpuExecution();
        validateStorage(execution.nativeStream());
        for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
        for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
        cuda_prefill_hc_ffn::launchCUDARetainedPrefillHCFFN(*admission_, execution.nativeStream(), workspace_id_);
        for (const auto &out : outputs_) execution.publish(out.tensor);
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_retained_prefill_hc_ffn_launched", 1.0,
            "graph_capture", device().toString(),
            {{"layer", std::to_string(decl_.binding->layer)},
             {"compat", admission_->shard == cuda_prefill_hc_ffn::PrefillHCFFNCodebookShard::GeneralCompat ? "1" : "0"},
             {"grid", std::to_string(admission_->grid)}});
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x43484346464e3131ull;
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        mix(decl_.binding->signature);
        mix(static_cast<std::uint64_t>(decl_.low_rank));
        mix(static_cast<std::uint64_t>(decl_.prev_write.has_value()));
        mix(static_cast<std::uint64_t>(decl_.injection.has_value()));
        mix(reinterpret_cast<std::uintptr_t>(decl_.gate.combined_output));
        mix(reinterpret_cast<std::uintptr_t>(decl_.gate.gate_inp));
        if (admission_)
        {
            mix(static_cast<std::uint64_t>(admission_->shard));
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
        setGPUStream(nullptr);
    }

    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo info;
        info.addScalarInt("cuda_retained_prefill_hc_ffn", 1);
        info.addScalarInt("layer", decl_.binding->layer);
        info.addOutput("combined_out", decl_.gate.combined_output,
            decl_.binding->params.rows, static_cast<int>(decl_.binding->original.modelColumns()));
        return info;
    }

private:
    struct Port
    {
        TensorBase *tensor = nullptr;
        BufferId id = BufferId::HIDDEN_STATE;
        std::size_t bytes = 0;
        std::shared_ptr<const CapturedDeviceStorageLease> lease;
    };

    void validateStorage(void *stream) const
    {
        if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
            prepared_stream_ != stream || !scratch_ ||
            scratch_->data() != admission_->invocation.scratch)
            throw std::logic_error("CUDARetainedPrefillHCFFN workspace/stream identity changed");
        if (decl_.binding->params.runtime->deviceLayerState(decl_.binding->layer) !=
            admission_->invocation.runtime_layer)
            throw std::logic_error("CUDARetainedPrefillHCFFN runtime layer storage changed");
        for (const auto &in : inputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.bytes);
        for (const auto &out : outputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.bytes);
    }

    CUDAPrefillHCFFNDeclaration decl_;
    std::vector<Port> inputs_;
    std::vector<Port> outputs_;
    std::vector<TensorBase *> weights_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::shared_ptr<const WorkspaceBufferLease> scratch_;
    void *prepared_stream_ = nullptr;
    std::uint64_t workspace_id_ = 0;
    std::optional<cuda_prefill_hc_ffn::PrefillHCFFNAdmission> admission_;
};

#endif // HAVE_CUDA
