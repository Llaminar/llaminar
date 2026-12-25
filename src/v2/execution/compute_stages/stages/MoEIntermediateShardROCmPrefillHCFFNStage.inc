/**
 * @file MoEIntermediateShardROCmPrefillHCFFNStage.inc
 * @brief Persistent cooperative per-layer ROCm Post-Attention HC+Router+Shared+Routed MoE Prefill stage.
 *
 * Included inside MoEIntermediateShardPipeline.cpp's anonymous namespace so it shares
 * Binding, Stage, and descriptor-declaration authority with ResidentStage and ROCmMappedRetainedStage.
 *
 * Collapses the entire participant-local post-attention FFN prefill region
 * (optional previous HC residual write, branch RMSNorm, optional HC injection
 * projection [preserved as export], HC down /4-SiLU + 2-term Q8, HC up,
 * residual read, MoE routing, shared expert FFN, local routed fragment compute,
 * local route fold, and local shared gate-add) into ONE resident cooperative
 * megakernel launch per layer via @ref lowerLocalMegakernelRegion.
 *
 * Supports ALL 18 NativeQuantised codebooks across HC, Shared, and Routed weights
 * plus FP16/BF16/FP32 router and injection weights, with 0B GPU spills.
 */

#ifdef HAVE_ROCM

namespace prefill_hc_ffn = rocm::retained_prefill_hc_ffn;

namespace
{
    constexpr const char *kPrefillHCFFNScratchBank = "qfn_retained_prefill_hc_ffn";
    constexpr const char *kPrefillHCFFNRouterQ8Weights = "qfn_prefill_hcffn_router_q8_w";
    constexpr const char *kPrefillHCFFNRouterQ8Scales = "qfn_prefill_hcffn_router_q8_s";
    constexpr const char *kPrefillHCFFNRouterQ8Domain = "rocm_prefill_hcffn_router_q8_t";
    constexpr std::size_t kPrefillHCFFNRouterQ8Slots = 64u;
    constexpr std::size_t kPrefillHCFFNBarrierInitBytes = 512u;

    struct PrefillHCFFNRouterQ8Publication
    {
        void *ready_event = nullptr;
        void *weights = nullptr;
        void *scales = nullptr;
        std::size_t slot = 0;
    };

    bool exportPrefillHCFFNMatrixOperand(
        ITensorGemm *engine,
        int n,
        int k,
        bool allow_floating,
        prefill_hc_ffn::MatrixOperand &out)
    {
        if (!engine) return false;
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (engine->exportNativeQuantisedMatrixDesc(qdesc) &&
            qdesc.valid() && qdesc.n == n && qdesc.k == k)
        {
            const int cb = qdesc.codebook_id;
            if (cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 24 || cb == 25 || cb == 26)
            {
                out.encoding = prefill_hc_ffn::WeightEncoding::NativeQuantised;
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
                if (fdesc.type == TensorType::FP16) out.encoding = prefill_hc_ffn::WeightEncoding::FP16;
                else if (fdesc.type == TensorType::BF16) out.encoding = prefill_hc_ffn::WeightEncoding::BF16;
                else if (fdesc.type == TensorType::FP32) out.encoding = prefill_hc_ffn::WeightEncoding::FP32;
                else return false;
                out.floating_weights = fdesc.data;
                out.n = n;
                out.k = k;
                return true;
            }
        }
        return false;
    }

    const std::int32_t *resolvePrefillHCFFNLiveRowsPtr(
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
                    throw std::invalid_argument("ROCmPrefillHCFFN live_rows native input owner mismatch");
                hc_ptr = native_in->data;
            }
            else if (const auto *arena_in = std::get_if<Qwen4ExpIntBinding>(&hc_live->value))
            {
                if (!arena_in->tensor || !arena_in->tensor->gpu_data_ptr())
                    throw std::invalid_argument("ROCmPrefillHCFFN live_rows arena tensor not device-resident");
                hc_ptr = reinterpret_cast<const std::int32_t *>(
                    static_cast<const std::uint8_t *>(arena_in->tensor->gpu_data_ptr()) + arena_in->byteOffset);
            }
        }
        if (hc_ptr && router_live && hc_ptr != router_live)
            throw std::invalid_argument("ROCmPrefillHCFFN HC live_rows disagrees with router live_rows");
        return router_live ? router_live : hc_ptr;
    }
    /** @brief Populate and flip the active DeviceMoELayerRuntime bank for single-GPU ROCm local MoE (NativeQuantised or Floating). */
    void ensureROCmSingleGPULocalMoERuntimeBankPrepared(
        const MoEExpertComputeStage::Params &c,
        int H,
        int Fr,
        void *stream)
    {
        IMoERuntimeTable *const rt = c.moe_runtime_table;
        if (!rt || c.layer_idx < 0 || c.num_experts <= 0)
            throw std::runtime_error("ROCm SingleGPU MoE HCFFN requires a valid runtime table and layer geometry");
        const bool pub_req = rt->decodeRuntimePublicationRequired(c.layer_idx);
        const auto &state = rt->hostLayerState(c.layer_idx);
        if (!pub_req && state.active_epoch > 0u)
        {
            const auto &bank = state.banks[state.active_bank & 1u];
            bool all_ready = (bank.expert_count == static_cast<uint32_t>(c.num_experts));
            const uint32_t kReady = toMoEExpertFlags(
                DeviceMoEExpertFlags::Valid | DeviceMoEExpertFlags::Resident | DeviceMoEExpertFlags::LocalCompute);
            for (int e = 0; all_ready && e < c.num_experts; ++e)
            {
                if (bank.local_compute_mask[static_cast<std::size_t>(e)] == 0u ||
                    (bank.experts[static_cast<std::size_t>(e)].flags & kReady) != kReady)
                    all_ready = false;
            }
            if (all_ready)
                return;
        }

        const int participant_count = std::max(1, c.participant_count);
        const int participant_id = std::clamp(c.my_socket_id, 0, participant_count - 1);
        MoEPlacementUpdate update{};
        update.epoch = pub_req ? 1u : (state.active_epoch + 1u);
        update.expert_count = static_cast<uint32_t>(c.num_experts);
        update.participant_id = static_cast<uint32_t>(participant_id);
        update.participant_count = static_cast<uint32_t>(participant_count);
        update.experts.resize(static_cast<std::size_t>(c.num_experts));
        update.local_compute_mask.assign(static_cast<std::size_t>(c.num_experts), 1u);
        update.replica_role.assign(static_cast<std::size_t>(c.num_experts),
                                   static_cast<uint8_t>(DeviceMoEReplicaRole::Primary));
        update.resident_participant_mask.assign(static_cast<std::size_t>(c.num_experts),
                                                1u << static_cast<uint32_t>(participant_id));

        const uint32_t flags = toMoEExpertFlags(
            DeviceMoEExpertFlags::Valid | DeviceMoEExpertFlags::Resident |
            DeviceMoEExpertFlags::LocalCompute | DeviceMoEExpertFlags::PreferredOwner);
        for (int e = 0; e < c.num_experts; ++e)
        {
            const std::size_t idx = static_cast<std::size_t>(e);
            if (idx >= c.prepared_gate_gemm.size() || idx >= c.prepared_up_gemm.size() ||
                idx >= c.prepared_down_gemm.size() ||
                !c.prepared_gate_gemm[idx] || !c.prepared_up_gemm[idx] || !c.prepared_down_gemm[idx])
                throw std::runtime_error("ROCm SingleGPU MoE HCFFN missing prepared expert GEMM at layer " +
                                         std::to_string(c.layer_idx) + " expert " + std::to_string(e));
            DeviceMoEExpertDescriptor desc{};
            if (!exportDeviceMoEExpertWeightDescriptors(
                    c.prepared_gate_gemm[idx], c.prepared_up_gemm[idx], c.prepared_down_gemm[idx],
                    H, Fr, desc) ||
                (desc.weight_format != DeviceMoEWeightFormat::NativeQuantised &&
                 !deviceMoEWeightFormatIsFloating(desc.weight_format)))
                throw std::runtime_error("ROCm SingleGPU MoE HCFFN unsupported expert weight format");
            desc.logical_expert_id = e;
            desc.owner_participant = participant_id;
            desc.local_slot = e;
            desc.flags = flags;
            update.experts[idx] = desc;
        }
        if (!rt->prepareInactiveBank(c.layer_idx, update) ||
            !rt->flipActiveBank(c.layer_idx, update.epoch, stream))
            throw std::runtime_error("ROCm SingleGPU MoE HCFFN failed to publish runtime placement bank for layer " +
                                     std::to_string(c.layer_idx));
    }

    struct ROCmSingleGPULocalMoEFFNMatch
    {
        MoEExpertComputeStage::Params compute;
        const SharedExpertGateStage *gate_stage = nullptr;
        std::string compute_name;
        std::string reduce_name;
        std::string gate_name;
        TensorBase *routed_out = nullptr;
        BufferId routed_out_buffer_id = BufferId::MOE_COMBINED_OUTPUT;
        DeviceMoEWeightFormat routed_weight_format = DeviceMoEWeightFormat::NativeQuantised;
    };

    bool discoverROCmSingleGPULocalMoEFFN(
        const ComputeGraph &graph,
        const std::vector<std::string> &order,
        DeviceId device,
        const TensorBase *mixed_tensor,
        const std::string &router_name,
        const std::string &shared_name,
        const MoERoutingStage::Params &r,
        const SharedExpertFFNStage::Params &sh,
        int min_rows,
        int max_rows,
        ROCmSingleGPULocalMoEFFNMatch &out)
    {
        const auto depends = [](const ComputeNode &node, const std::string &producer) {
            return std::find(node.dependencies.begin(), node.dependencies.end(), producer) != node.dependencies.end();
        };

        const MoEExpertComputeStage *compute_stage = nullptr;
        std::string compute_name;
        for (const auto &name : order)
        {
            const auto &node = *graph.getNode(name);
            if (node.device != device || !depends(node, router_name)) continue;
            if (const auto *comp = dynamic_cast<const MoEExpertComputeStage *>(node.stage.get()))
            {
                const auto &c = comp->declaration();
                const bool all_enabled = c.expert_mask.empty() ||
                    std::all_of(c.expert_mask.begin(), c.expert_mask.end(), [](auto v) { return v != 0; });
                if (!comp->isCollectiveStage() &&
                    c.input == mixed_tensor &&
                    c.moe_runtime_table != nullptr &&
                    c.local_expert_start == 0 &&
                    (c.local_expert_count < 0 || c.local_expert_count == r.num_experts) &&
                    c.replica_set.num_replicated == 0 &&
                    all_enabled &&
                    (c.weight_descriptor_source == MoEDecodeDescriptorSource::RuntimePlacementTable ||
                     c.weight_descriptor_source == MoEDecodeDescriptorSource::StaticDescriptorTable) &&
                    c.seq_len >= min_rows && c.seq_len <= max_rows &&
                    c.top_k == r.top_k && c.d_model > 0 && c.expert_intermediate > 0)
                {
                    if (compute_stage) return false;
                    compute_stage = comp;
                    compute_name = name;
                }
            }
        }
        if (!compute_stage) return false;

        const auto &c = compute_stage->declaration();
        const int H = c.d_model;
        const int Fr = c.expert_intermediate;
        if (c.prepared_gate_gemm.size() != static_cast<std::size_t>(r.num_experts) ||
            c.prepared_up_gemm.size() != static_cast<std::size_t>(r.num_experts) ||
            c.prepared_down_gemm.size() != static_cast<std::size_t>(r.num_experts))
            return false;
        DeviceMoEWeightFormat common_fmt = DeviceMoEWeightFormat::NativeQuantised;
        bool saw_any = false;
        for (std::size_t e = 0u; e < c.prepared_gate_gemm.size(); ++e)
        {
            if (!c.prepared_gate_gemm[e] || !c.prepared_up_gemm[e] || !c.prepared_down_gemm[e])
                return false;
            DeviceMoEExpertDescriptor desc{};
            if (!exportDeviceMoEExpertWeightDescriptors(
                    c.prepared_gate_gemm[e], c.prepared_up_gemm[e], c.prepared_down_gemm[e],
                    H, Fr, desc) ||
                (desc.weight_format != DeviceMoEWeightFormat::NativeQuantised &&
                 !deviceMoEWeightFormatIsFloating(desc.weight_format)))
                return false;
            if (!saw_any)
            {
                common_fmt = desc.weight_format;
                saw_any = true;
            }
            else if (desc.weight_format != common_fmt)
            {
                return false;
            }
        }
        if (!saw_any) return false;

        std::string reduce_name;
        TensorBase *routed_out = c.output;
        BufferId routed_out_id = c.output_buffer_id;
        std::string routed_terminal = compute_name;
        if (c.canonical_route_contributions != nullptr)
        {
            const MoECanonicalRouteReduceStage *reduce_stage = nullptr;
            for (const auto &name : order)
            {
                const auto &node = *graph.getNode(name);
                if (node.device != device || !depends(node, compute_name)) continue;
                if (const auto *rr = dynamic_cast<const MoECanonicalRouteReduceStage *>(node.stage.get());
                    rr && rr->params().reduction_role == MoECanonicalRouteReductionRole::RootOwner &&
                    rr->params().canonical_route_layout == MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots &&
                    rr->params().canonical_route_contributions == c.canonical_route_contributions &&
                    rr->params().output != nullptr)
                {
                    if (reduce_stage) return false;
                    reduce_stage = rr;
                    reduce_name = name;
                }
            }
            if (!reduce_stage) return false;
            routed_out = reduce_stage->params().output;
            routed_out_id = reduce_stage->params().output_buffer_id;
            routed_terminal = reduce_name;
        }
        if (!routed_out) return false;

        const SharedExpertGateStage *gate_stage = nullptr;
        std::string gate_name;
        for (const auto &name : order)
        {
            const auto &node = *graph.getNode(name);
            if (node.device != device || !depends(node, routed_terminal) || !depends(node, shared_name)) continue;
            if (const auto *g = dynamic_cast<const SharedExpertGateStage *>(node.stage.get()))
            {
                if (gate_stage) return false;
                gate_stage = g;
                gate_name = name;
            }
        }
        if (!gate_stage) return false;
        const auto &gt = gate_stage->declaration();
        if (gt.execution_role != SharedExpertGateStage::ExecutionRole::ReplicatedOwner ||
            gt.input != mixed_tensor || gt.shared_output != sh.output ||
            gt.routed_residual != routed_out || !gt.combined_output || !gt.gate_inp ||
            gt.gate_inp->native_type() != TensorType::FP32)
            return false;

        out.compute = c;
        out.gate_stage = gate_stage;
        out.compute_name = std::move(compute_name);
        out.reduce_name = std::move(reduce_name);
        out.gate_name = std::move(gate_name);
        out.routed_out = routed_out;
        out.routed_out_buffer_id = routed_out_id;
        out.routed_weight_format = common_fmt;
        return true;
    }
} // namespace

/** @brief Immutable declaration of one participant-local ROCm prefill HC+FFN region. */
struct ROCmPrefillHCFFNDeclaration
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
    std::optional<Qwen4ExpPrimitiveStage::ResidualDown> hc_activation;
    GEMMStage::Params hc_up;
    Qwen4ExpPrimitiveStage::ResidualRead read;
    std::string terminal_name;
    DeviceMoEWeightFormat routed_weight_format = DeviceMoEWeightFormat::NativeQuantised;
    std::optional<MoEExpertComputeStage::Params> single_gpu_compute;
    TensorBase *single_gpu_routed_out = nullptr;
    BufferId single_gpu_routed_out_buffer_id = BufferId::MOE_COMBINED_OUTPUT;
};

/** @brief Persistent cooperative per-layer ROCm Post-Attention HC+Router+Shared+Routed MoE Prefill stage. */
class ROCmRetainedPrefillHCFFNStage final : public IComputeStage, public IWorkspaceConsumer, public IPrefillHCPrefixStage
{
public:
    explicit ROCmRetainedPrefillHCFFNStage(ROCmPrefillHCFFNDeclaration decl)
        : IComputeStage(decl.binding ? decl.binding->device() : decl.single_gpu_compute->device_id),
          decl_(std::move(decl))
    {
        if (!decl_.binding && !decl_.single_gpu_compute)
            throw std::invalid_argument("ROCmRetainedPrefillHCFFN requires binding or single_gpu_compute");
        const int M = rowsCount();
        const int H = modelColumns();
        const int R = decl_.low_rank;

        hc_prefix_desc_.emplace(PrefillHCPrefixDescriptor{
            .site_kind = PrefillSPHCSiteKind::HCFFN,
            .device = device(),
            .row_capacity = M,
            .hidden = H,
            .low_rank = R,
            .hc_eps = decl_.hc_eps,
            .hc_rows = decl_.hc_rows,
            .prev_write = decl_.prev_write,
            .branch_norm = decl_.branch_norm,
            .injection = decl_.injection,
            .hc_down = decl_.hc_down,
            .hc_up = decl_.hc_up,
            .read = decl_.read,
            .iq4nl_hc_fast = detectIq4NlHCFast(),
        });

        rebuildPorts();
    }

    const PrefillHCPrefixDescriptor &hcPrefixDescriptor() const noexcept override
    {
        return *hc_prefix_desc_;
    }

    bool canSkipHCPrefix() const noexcept override
    {
        const int H = modelColumns();
        return !admission_.has_value() && !skip_hc_prefix_ &&
               (H > 0) && ((H % 32) == 0) &&
               (decl_.low_rank > 0) &&
               (decl_.read.output.tensor != nullptr);
    }

    void enableSkipHCPrefix() override
    {
        if (admission_)
            throw std::logic_error("ROCmRetainedPrefillHCFFN cannot enable skip_hc_prefix after capture admission");
        if (skip_hc_prefix_)
            return;
        skip_hc_prefix_ = true;
        rebuildPorts();
    }

    ComputeStageType type() const override { return ComputeStageType::MOE_SHARED_EXPERT_GATE; }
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
        StageBufferContract contract;
        for (const auto &in : inputs_) contract.addInput(in.id);
        for (const auto &out : outputs_) contract.addOutput(out.id);
        for (auto *w : weights_) contract.addWeight(w);
        if (!skip_hc_prefix_)
        {
            if (decl_.injection)
                contract.addPreparedWeight(const_cast<ITensor *>(decl_.injection->B),
                    decl_.injection->prepared_store, *decl_.injection->prepared_ref);
            contract.addPreparedWeight(const_cast<ITensor *>(decl_.hc_down.B),
                decl_.hc_down.prepared_store, *decl_.hc_down.prepared_ref);
            contract.addPreparedWeight(const_cast<ITensor *>(decl_.hc_up.B),
                decl_.hc_up.prepared_store, *decl_.hc_up.prepared_ref);
        }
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
        const int H = modelColumns();
        const std::size_t bytes = totalScratchBytes();
        req.buffers.emplace_back(kPrefillHCFFNScratchBank, bytes, 64, true,
            WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
        if (decl_.router.gate_weights &&
            decl_.router.gate_weights->native_type() == TensorType::FP32 &&
            debugEnv().rocm.moe_router_q8 && (H % 32) == 0)
        {
            const std::size_t E = static_cast<std::size_t>(decl_.router.num_experts);
            const std::size_t uH = static_cast<std::size_t>(H);
            req.buffers.emplace_back(
                kPrefillHCFFNRouterQ8Weights,
                kPrefillHCFFNRouterQ8Slots * E * uH * sizeof(std::int8_t),
                256, true, WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::ParticipantExecution);
            req.buffers.emplace_back(
                kPrefillHCFFNRouterQ8Scales,
                kPrefillHCFFNRouterQ8Slots * E * (uH / 32u) * sizeof(std::uint16_t),
                256, true, WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::ParticipantExecution);
        }
        return req;
    }

    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        if (admission_ && workspace_ != workspace)
            throw std::logic_error("ROCmRetainedPrefillHCFFN workspace changed while captured");
        workspace_ = workspace;
    }

    void unbindWorkspace() override
    {
        if (admission_)
            throw std::logic_error("ROCmRetainedPrefillHCFFN must retire before workspace unbind");
        workspace_ = nullptr;
    }

    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        if (!ctx || ctx->deviceId() != device() || !workspace_ ||
            workspace_->device() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            isGraphCaptureActive())
            throw std::logic_error("ROCmRetainedPrefillHCFFN requires valid participant, workspace, and non-null cold stream");
        if (admission_)
        {
            validateStorage(stream);
            return true;
        }
        setGPUStream(stream);
        const int M = rowsCount();
        const int H = modelColumns();
        const int Fr = routedIntermediate();
        const int K = topKCount();

        for (auto &in : inputs_)
            in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.bytes);
        for (auto &out : outputs_)
            out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.bytes);

        const bool floating_routed = deviceMoEWeightFormatIsFloating(decl_.routed_weight_format);
        const std::size_t base_scratch = prefill_hc_ffn::retainedROCmPrefillHCFFNScratchBytes(
            M, H, decl_.low_rank, decl_.router.num_experts,
            K, Fr, decl_.shared.intermediate, floating_routed);
        const std::size_t scratch_bytes = totalScratchBytes();
        scratch_ = workspace_->retainBuffer(kPrefillHCFFNScratchBank, 0, scratch_bytes);
        if (!scratch_ || !scratch_->data())
            throw std::runtime_error("ROCmRetainedPrefillHCFFN failed to retain scratch bank");
        auto *hip_stream = static_cast<hipStream_t>(stream);
        if (hipMemsetAsync(scratch_->data(), 0, kPrefillHCFFNBarrierInitBytes, hip_stream) != hipSuccess)
            throw std::runtime_error("ROCmRetainedPrefillHCFFN failed to zero barrier counters");

        auto requireWeightPtr = [&](const TensorBase *t) -> const void * {
            if (!t || !t->gpu_data_ptr())
                throw std::runtime_error("ROCmRetainedPrefillHCFFN weight must be device-resident before capture");
            return t->gpu_data_ptr();
        };

        prefill_hc_ffn::PrefillHCFFNInvocation inv{};
        inv.row_capacity = M;
        inv.live_rows = resolvePrefillHCFFNLiveRowsPtr(
            decl_.hc_rows.liveRows, decl_.router.active_row_count_device, device());
        inv.hidden = H;
        inv.low_rank = decl_.low_rank;
        inv.num_experts = decl_.router.num_experts;
        inv.top_k = K;
        inv.routed_intermediate = Fr;
        inv.shared_intermediate = decl_.shared.intermediate;
        inv.hc_eps = decl_.hc_eps;
        inv.norm_topk_prob = decl_.router.norm_topk_prob;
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
        inv.hc_norm_gain = static_cast<const float *>(requireWeightPtr(decl_.branch_norm.gain.tensor));
        inv.hc_normalized_out = static_cast<float *>(decl_.branch_norm.output.tensor->gpu_data_ptr());

        if (decl_.injection)
        {
            auto *eng = decl_.injection->prepared_store->gemmKernel(*decl_.injection->prepared_ref);
            if (!exportPrefillHCFFNMatrixOperand(eng, 4, 4 * H, true, inv.hc_injection))
                throw std::runtime_error("ROCmRetainedPrefillHCFFN failed to export hc_injection operand");
            inv.hc_injection_out = static_cast<float *>(decl_.injection->C->gpu_data_ptr());
        }

        if (!exportPrefillHCFFNMatrixOperand(
                decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref),
                decl_.low_rank, 4 * H, true, inv.hc_down))
            throw std::runtime_error("ROCmRetainedPrefillHCFFN failed to export hc_down operand");
        inv.hc_raw_down_out = static_cast<float *>(decl_.hc_down.C->gpu_data_ptr());
        inv.hc_activated_down_out = static_cast<float *>(
            decl_.hc_activation
                ? decl_.hc_activation->output.tensor->gpu_data_ptr()
                : (decl_.hc_up.hc_residual_down ? decl_.hc_up.hc_residual_down->activated->gpu_data_ptr() : decl_.hc_down.C->gpu_data_ptr()));

        if (!exportPrefillHCFFNMatrixOperand(
                decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref),
                4 * H, decl_.low_rank, true, inv.hc_up))
            throw std::runtime_error("ROCmRetainedPrefillHCFFN failed to export hc_up operand");
        inv.hc_up_two_term = decl_.hc_up.hc_residual_down.has_value() &&
            (inv.hc_up.encoding == prefill_hc_ffn::WeightEncoding::NativeQuantised);
        inv.hc_read_logits_out = static_cast<float *>(decl_.hc_up.C->gpu_data_ptr());
        inv.hc_mixed_out = static_cast<float *>(decl_.read.output.tensor->gpu_data_ptr());

        const auto rtype = decl_.router.gate_weights->native_type();
        const void *router_src_ptr = requireWeightPtr(decl_.router.gate_weights);
        if (rtype == TensorType::FP32 && debugEnv().rocm.moe_router_q8 && (H % 32) == 0)
        {
            const std::size_t E = static_cast<std::size_t>(decl_.router.num_experts);
            const std::size_t uH = static_cast<std::size_t>(H);
            const std::size_t w_bytes = E * uH * sizeof(std::int8_t);
            const std::size_t s_bytes = E * (uH / 32u) * sizeof(std::uint16_t);
            const PersistentWorkspacePublicationKey pub_key{
                .word0 = reinterpret_cast<std::uintptr_t>(router_src_ptr),
                .word1 = E,
                .word2 = uH,
                .word3 = 19u};
            const auto pub_res = workspace_->getOrCreatePersistentPublication(
                kPrefillHCFFNRouterQ8Domain, pub_key, kPrefillHCFFNRouterQ8Slots,
                [&](std::size_t slot) -> std::shared_ptr<void>
                {
                    void *w_buf = workspace_->getPersistentSlotBuffer(
                        kPrefillHCFFNRouterQ8Weights, kPrefillHCFFNRouterQ8Slots, slot, w_bytes);
                    void *s_buf = workspace_->getPersistentSlotBuffer(
                        kPrefillHCFFNRouterQ8Scales, kPrefillHCFFNRouterQ8Slots, slot, s_bytes);
                    if (!w_buf || !s_buf) return {};
                    hipEvent_t ready_ev = nullptr;
                    if (hipEventCreateWithFlags(&ready_ev, hipEventDisableTiming) != hipSuccess || !ready_ev)
                        return {};
                    auto pub = std::shared_ptr<PrefillHCFFNRouterQ8Publication>(
                        new PrefillHCFFNRouterQ8Publication{
                            .ready_event = static_cast<void *>(ready_ev),
                            .weights = w_buf,
                            .scales = s_buf,
                            .slot = slot},
                        [](PrefillHCFFNRouterQ8Publication *v) {
                            if (v && v->ready_event)
                                (void)hipEventDestroy(static_cast<hipEvent_t>(v->ready_event));
                            delete v;
                        });
                    if (prefill_hc_ffn::launchROCmQuantizeRouterGateTransposedQ8(
                            static_cast<const float *>(router_src_ptr),
                            static_cast<std::int8_t *>(w_buf),
                            static_cast<std::uint16_t *>(s_buf),
                            decl_.router.num_experts, H, hip_stream) != hipSuccess)
                        return {};
                    if (hipEventRecord(ready_ev, hip_stream) != hipSuccess)
                        std::terminate();
                    return pub;
                });
            if (!pub_res)
                throw std::runtime_error("ROCmRetainedPrefillHCFFN failed to publish Q8 router gate");
            auto pub = std::static_pointer_cast<PrefillHCFFNRouterQ8Publication>(pub_res.publication);
            if (hipStreamWaitEvent(hip_stream, static_cast<hipEvent_t>(pub->ready_event), 0) != hipSuccess)
                throw std::runtime_error("ROCmRetainedPrefillHCFFN failed to wait on Q8 router publication");
            router_q8_pub_ = std::move(pub);
            inv.router_weights.encoding = prefill_hc_ffn::WeightEncoding::NativeQuantised;
            inv.router_weights.floating_weights = nullptr;
            inv.router_weights.quantised = DeviceNativeQuantisedMatrixDesc{};
            inv.router_weights.quantised.payload = static_cast<const std::uint8_t *>(router_q8_pub_->weights);
            inv.router_weights.quantised.scales = router_q8_pub_->scales;
            inv.router_weights.quantised.n = decl_.router.num_experts;
            inv.router_weights.quantised.k = H;
            inv.router_weights.quantised.blocks_per_row = H / 32;
            inv.router_weights.quantised.codebook_id = 19;
        }
        else
        {
            if (rtype == TensorType::FP32) inv.router_weights.encoding = prefill_hc_ffn::WeightEncoding::FP32;
            else if (rtype == TensorType::FP16) inv.router_weights.encoding = prefill_hc_ffn::WeightEncoding::FP16;
            else if (rtype == TensorType::BF16) inv.router_weights.encoding = prefill_hc_ffn::WeightEncoding::BF16;
            else throw std::runtime_error("ROCmRetainedPrefillHCFFN unsupported router weight dtype");
            inv.router_weights.floating_weights = router_src_ptr;
        }
        inv.router_weights.n = decl_.router.num_experts;
        inv.router_weights.k = H;
        if (!exportPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_gate),
                decl_.shared.intermediate, H, true, inv.shared_gate) ||
            !exportPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_up),
                decl_.shared.intermediate, H, true, inv.shared_up) ||
            !exportPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_down),
                H, decl_.shared.intermediate, true, inv.shared_down))
            throw std::runtime_error("ROCmRetainedPrefillHCFFN failed to export shared expert operands");
        inv.routed_weight_format = decl_.routed_weight_format;
        // hc_mixed_out is internal to this lowered megakernel region; store as L2-cached packed FP16
        // for FP16 router GEMM ONLY when shared Gate/Up and routed experts consume Q8 (not FP32 hc_mixed_out).
        // When skip_hc_prefix is active, PeerPushAllGatherRowsFP32 delivers FP32 hc_mixed_out directly.
        const bool any_ffn_in_float =
            (inv.shared_gate.encoding != prefill_hc_ffn::WeightEncoding::NativeQuantised) ||
            (inv.shared_up.encoding != prefill_hc_ffn::WeightEncoding::NativeQuantised) ||
            floating_routed;
        inv.hc_mixed_internal_fp16 =
            !skip_hc_prefix_ && !any_ffn_in_float &&
            (inv.router_weights.encoding == prefill_hc_ffn::WeightEncoding::FP16) && ((H % 32) == 0);
        inv.routing_indices_out = static_cast<float *>(decl_.router.output_indices->gpu_data_ptr());
        inv.routing_weights_out = static_cast<float *>(decl_.router.output_weights->gpu_data_ptr());
        inv.shared_gate_inp = static_cast<const float *>(requireWeightPtr(decl_.gate.gate_inp));
        inv.shared_output = static_cast<float *>(decl_.shared.output->gpu_data_ptr());

        if (decl_.single_gpu_compute)
            ensureROCmSingleGPULocalMoERuntimeBankPrepared(*decl_.single_gpu_compute, H, Fr, stream);
        IMoERuntimeTable *const rt = runtimeTable();
        inv.runtime_layer = rt ? rt->deviceLayerState(layerIndex()) : nullptr;
        if (!inv.runtime_layer)
            throw std::runtime_error("ROCmRetainedPrefillHCFFN missing device runtime layer state");
        std::uint64_t gu_mask = 0u, dn_mask = 0u;
        if (decl_.binding)
        {
            const auto &p = decl_.binding->params;
            inv.record_prefill_demand = (p.demand == MoEGroupedPlanDemand::OrdinaryPrefill);
            if (!floating_routed)
            {
                for (const auto &desc : decl_.binding->descriptors)
                {
                    if (desc.gate.valid()) gu_mask |= (1ull << desc.gate.codebook_id);
                    if (desc.up.valid())   gu_mask |= (1ull << desc.up.codebook_id);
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
                }
            }
            inv.route_partials = static_cast<float *>(p.route_partials.tensor->gpu_data_ptr());
        }
        else
        {
            const auto &c = *decl_.single_gpu_compute;
            inv.record_prefill_demand = false;
            if (!floating_routed)
            {
                for (std::size_t e = 0u; e < c.prepared_gate_gemm.size(); ++e)
                {
                    if (!c.prepared_gate_gemm[e] || !c.prepared_up_gemm[e] || !c.prepared_down_gemm[e])
                        continue;
                    DeviceMoEExpertDescriptor desc{};
                    if (!exportDeviceMoEExpertWeightDescriptors(
                            c.prepared_gate_gemm[e], c.prepared_up_gemm[e], c.prepared_down_gemm[e],
                            H, Fr, desc) ||
                        desc.weight_format != DeviceMoEWeightFormat::NativeQuantised)
                        throw std::runtime_error("ROCmRetainedPrefillHCFFN SingleGPU requires NativeQuantised experts");
                    if (desc.gate.valid()) gu_mask |= (1ull << desc.gate.codebook_id);
                    if (desc.up.valid())   gu_mask |= (1ull << desc.up.codebook_id);
                    if (desc.down.valid()) dn_mask |= (1ull << desc.down.codebook_id);
                }
                if (gu_mask == 0u) gu_mask = (1ull << 19);
                if (dn_mask == 0u) dn_mask = (1ull << 19);
            }
            if (c.canonical_route_contributions)
            {
                inv.route_partials = static_cast<float *>(c.canonical_route_contributions->gpu_data_ptr());
            }
            else
            {
                const std::size_t aligned_base = (base_scratch + 63u) & ~std::size_t(63u);
                inv.route_partials = reinterpret_cast<float *>(
                    static_cast<std::uint8_t *>(scratch_->data()) + aligned_base);
            }
        }
        inv.routed_gate_up_codebook_mask = gu_mask;
        inv.routed_down_codebook_mask = dn_mask;

        // local_route_fold is internal to this megakernel; skip unread routed_out & gated shared_output HBM stores
        // and store unweighted FP16 route_partials between Phase 8 and Phase 9 (for quantized routed experts).
        inv.routed_out = nullptr;
        inv.route_partials_internal_fp16 = !floating_routed && ((inv.hidden & 3) == 0);
        inv.combined_out = static_cast<float *>(decl_.gate.combined_output->gpu_data_ptr());

        inv.scratch = scratch_->data();
        inv.scratch_bytes = base_scratch;

        prefill_hc_ffn::PrefillHCFFNAdmission adm{};
        const hipError_t st = prefill_hc_ffn::prepareROCmRetainedPrefillHCFFN(inv, device().ordinal, adm);
        if (st != hipSuccess)
            throw std::runtime_error("ROCmRetainedPrefillHCFFN kernel admission failed: " +
                std::string(hipGetErrorString(st)));

        prepared_stream_ = stream;
        workspace_id_ = workspace_->id();
        admission_ = adm;
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ctx || ctx->deviceId() != device() || !admission_)
            throw std::logic_error("ROCmRetainedPrefillHCFFN executed without valid admission");
        const auto execution = gpuExecution();
        validateStorage(execution.nativeStream());
        for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
        for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
        const hipError_t st = prefill_hc_ffn::launchROCmRetainedPrefillHCFFN(
            *admission_, static_cast<hipStream_t>(execution.nativeStream()));
        if (st != hipSuccess)
            throw std::runtime_error("ROCmRetainedPrefillHCFFN launch failed: " +
                std::string(hipGetErrorString(st)));
        for (const auto &out : outputs_) execution.publish(out.tensor);
        PerfStatsCollector::addCounter("qfn_prefill_megakernel",
            "rocm_retained_prefill_hc_ffn_launched", 1.0,
            "graph_capture", device().toString(),
            {{"layer", std::to_string(layerIndex())},
             {"general_codebooks", admission_->general_codebooks ? "1" : "0"},
             {"grid", std::to_string(admission_->grid)}});
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x52484346464e3131ull;
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        if (decl_.binding)
        {
            mix(decl_.binding->signature);
        }
        else
        {
            mix(0x53475055ull);
            mix(static_cast<std::uint64_t>(layerIndex()));
            mix(static_cast<std::uint64_t>(rowsCount()));
            mix(static_cast<std::uint64_t>(modelColumns()));
            mix(static_cast<std::uint64_t>(routedIntermediate()));
            mix(reinterpret_cast<std::uintptr_t>(decl_.single_gpu_compute->canonical_route_contributions));
            mix(reinterpret_cast<std::uintptr_t>(decl_.single_gpu_routed_out));
        }
        mix(static_cast<std::uint64_t>(decl_.low_rank));
        mix(static_cast<std::uint64_t>(decl_.prev_write.has_value()));
        mix(static_cast<std::uint64_t>(decl_.injection.has_value()));
        mix(static_cast<std::uint64_t>(skip_hc_prefix_));
        mix(reinterpret_cast<std::uintptr_t>(decl_.gate.combined_output));
        mix(reinterpret_cast<std::uintptr_t>(decl_.gate.gate_inp));
        if (admission_)
        {
            mix(reinterpret_cast<std::uintptr_t>(admission_->function));
            mix(admission_->grid);
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
            mix(static_cast<std::uint64_t>(admission_->invocation.router_weights.encoding));
            mix(static_cast<std::uint64_t>(admission_->invocation.hc_mixed_internal_fp16));
            mix(static_cast<std::uint64_t>(admission_->invocation.route_partials_internal_fp16));
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.router_weights.quantised.payload));
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.router_weights.quantised.scales));
            mix(workspace_id_);
        }
        return h ? h : 1u;
    }

    void invalidateKernelDynamicState() override
    {
        admission_.reset();
        router_q8_pub_.reset();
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
        info.addScalarInt("rocm_retained_prefill_hc_ffn", 1);
        info.addScalarInt("layer", layerIndex());
        info.addOutput("combined_out", decl_.gate.combined_output,
            rowsCount(), modelColumns());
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

    int rowsCount() const noexcept { return decl_.binding ? decl_.binding->params.rows : decl_.single_gpu_compute->seq_len; }
    int modelColumns() const noexcept { return decl_.binding ? static_cast<int>(decl_.binding->original.modelColumns()) : decl_.single_gpu_compute->d_model; }
    int routedIntermediate() const noexcept { return decl_.binding ? static_cast<int>(decl_.binding->original.localIntermediateColumns()) : decl_.single_gpu_compute->expert_intermediate; }
    int topKCount() const noexcept { return decl_.binding ? decl_.binding->params.top_k : decl_.single_gpu_compute->top_k; }
    int layerIndex() const noexcept { return decl_.binding ? decl_.binding->layer : decl_.single_gpu_compute->layer_idx; }
    IMoERuntimeTable *runtimeTable() const noexcept { return decl_.binding ? static_cast<IMoERuntimeTable *>(decl_.binding->params.runtime) : decl_.single_gpu_compute->moe_runtime_table; }

    std::size_t totalScratchBytes() const noexcept
    {
        const std::size_t base = prefill_hc_ffn::retainedROCmPrefillHCFFNScratchBytes(
            rowsCount(), modelColumns(), decl_.low_rank, decl_.router.num_experts,
            topKCount(), routedIntermediate(), decl_.shared.intermediate,
            deviceMoEWeightFormatIsFloating(decl_.routed_weight_format));
        const std::size_t partials_tail = (decl_.single_gpu_compute && !decl_.single_gpu_compute->canonical_route_contributions)
            ? (64u + static_cast<std::size_t>(rowsCount()) * static_cast<std::size_t>(topKCount()) *
                     static_cast<std::size_t>(modelColumns()) * sizeof(float))
            : 0u;
        return base + partials_tail;
    }

    void validateStorage(void *stream) const
    {
        if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
            prepared_stream_ != stream || !scratch_ ||
            scratch_->data() != admission_->invocation.scratch)
            throw std::logic_error("ROCmRetainedPrefillHCFFN workspace/stream identity changed");
        IMoERuntimeTable *const rt = runtimeTable();
        if (!rt || rt->deviceLayerState(layerIndex()) !=
            admission_->invocation.runtime_layer)
            throw std::logic_error("ROCmRetainedPrefillHCFFN runtime layer storage changed");
        for (const auto &in : inputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.bytes);
        for (const auto &out : outputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.bytes);
    }

    bool detectIq4NlHCFast() const noexcept
    {
        if (!decl_.binding || !decl_.hc_up.hc_residual_down ||
            deviceMoEWeightFormatIsFloating(decl_.routed_weight_format))
            return false;
        const int H = static_cast<int>(decl_.binding->original.modelColumns());
        const int R = decl_.low_rank;
        prefill_hc_ffn::MatrixOperand hc_dn{}, hc_up{}, sh_g{}, sh_u{}, sh_d{};
        if (!decl_.hc_down.prepared_store || !decl_.hc_down.prepared_ref ||
            !decl_.hc_up.prepared_store || !decl_.hc_up.prepared_ref ||
            !decl_.shared.prepared_store || !decl_.shared.prepared_ref_gate ||
            !decl_.shared.prepared_ref_up || !decl_.shared.prepared_ref_down)
            return false;
        if (!exportPrefillHCFFNMatrixOperand(
                decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref), R, 4 * H, false, hc_dn) ||
            !exportPrefillHCFFNMatrixOperand(
                decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref), 4 * H, R, false, hc_up) ||
            !exportPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_gate),
                decl_.shared.intermediate, H, false, sh_g) ||
            !exportPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_up),
                decl_.shared.intermediate, H, false, sh_u) ||
            !exportPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_down),
                H, decl_.shared.intermediate, false, sh_d))
            return false;
        bool inj_q = false;
        int inj_cb = -1;
        if (decl_.injection && decl_.injection->prepared_store && decl_.injection->prepared_ref)
        {
            prefill_hc_ffn::MatrixOperand inj{};
            if (exportPrefillHCFFNMatrixOperand(
                    decl_.injection->prepared_store->gemmKernel(*decl_.injection->prepared_ref), 4, 4 * H, true, inj))
            {
                inj_q = (inj.encoding == prefill_hc_ffn::WeightEncoding::NativeQuantised);
                if (inj_q) inj_cb = inj.quantised.codebook_id;
            }
        }
        std::uint64_t gu_mask = 0u, dn_mask = 0u;
        for (const auto &desc : decl_.binding->descriptors)
        {
            if (desc.gate.valid()) gu_mask |= (1ull << desc.gate.codebook_id);
            if (desc.up.valid()) gu_mask |= (1ull << desc.up.codebook_id);
            if (desc.down.valid()) dn_mask |= (1ull << desc.down.codebook_id);
        }
        if (gu_mask == 0u || dn_mask == 0u)
        {
            gu_mask |= decl_.binding->descriptor_declaration.nativeGateUpEnvelope().execution_codebook_mask;
            dn_mask |= decl_.binding->descriptor_declaration.nativeDownEnvelope().execution_codebook_mask;
        }
        const bool router_q8 =
            decl_.router.gate_weights &&
            decl_.router.gate_weights->native_type() == TensorType::FP32 &&
            debugEnv().rocm.moe_router_q8 && ((H % 32) == 0);
        const auto shard = prefill_hc_ffn::selectPrefillHCFFNCodebookShard(
            hc_dn.quantised.codebook_id,
            hc_up.quantised.codebook_id,
            sh_g.quantised.codebook_id,
            sh_u.quantised.codebook_id,
            sh_d.quantised.codebook_id,
            gu_mask,
            dn_mask,
            inj_q,
            router_q8,
            19,
            inj_cb);
        return shard == prefill_hc_ffn::PrefillHCFFNCodebookShard::ShardIQd &&
               (hc_dn.quantised.codebook_id == 4 || hc_up.quantised.codebook_id == 4);
    }

    void rebuildPorts()
    {
        inputs_.clear();
        outputs_.clear();
        weights_.clear();

        const int M = rowsCount();
        const int H = modelColumns();
        const int R = decl_.low_rank;
        const int K = topKCount();

        auto addInput = [&](TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("ROCmRetainedPrefillHCFFN input must be FP32");
            if (std::none_of(inputs_.begin(), inputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                inputs_.push_back({t, id, elems * sizeof(float), {}});
        };
        auto addOutput = [&](TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("ROCmRetainedPrefillHCFFN output must be FP32");
            if (std::none_of(outputs_.begin(), outputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                outputs_.push_back({t, id, elems * sizeof(float), {}});
        };

        const std::size_t uM = static_cast<std::size_t>(M);
        const std::size_t uH = static_cast<std::size_t>(H);
        const std::size_t uR = static_cast<std::size_t>(R);
        const std::size_t uK = static_cast<std::size_t>(K);

        if (skip_hc_prefix_)
        {
            addInput(decl_.read.output.tensor, decl_.read.output.buffer, uM * uH);
        }
        else
        {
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
            else if (decl_.hc_activation)
                addOutput(decl_.hc_activation->output.tensor, decl_.hc_activation->output.buffer, uM * uR);
            addOutput(dynamic_cast<TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id, uM * 4u * uH);
            addOutput(decl_.read.output.tensor, decl_.read.output.buffer, uM * uH);
            weights_.push_back(const_cast<TensorBase *>(decl_.branch_norm.gain.tensor));
        }

        addOutput(decl_.router.output_indices, decl_.router.output_indices_buffer_id, uM * uK);
        addOutput(decl_.router.output_weights, decl_.router.output_weights_buffer_id, uM * uK);
        if (decl_.binding)
        {
            const auto &p = decl_.binding->params;
            addOutput(dynamic_cast<TensorBase *>(p.route_partials.tensor), p.route_partials.id, uM * uK * uH);
            addOutput(dynamic_cast<TensorBase *>(p.output.tensor), p.output.id, uM * uH);
        }
        else
        {
            const auto &c = *decl_.single_gpu_compute;
            if (c.canonical_route_contributions)
                addOutput(c.canonical_route_contributions, c.canonical_route_contributions_buffer_id, uM * uK * uH);
            addOutput(decl_.single_gpu_routed_out, decl_.single_gpu_routed_out_buffer_id, uM * uH);
        }
        addOutput(decl_.shared.output, decl_.shared.output_buffer_id, uM * uH);
        addOutput(decl_.gate.combined_output, decl_.gate.combined_output_buffer_id, uM * uH);

        weights_.push_back(decl_.router.gate_weights);
        weights_.push_back(decl_.gate.gate_inp);
    }

    ROCmPrefillHCFFNDeclaration decl_;
    std::optional<PrefillHCPrefixDescriptor> hc_prefix_desc_;
    bool skip_hc_prefix_ = false;
    std::vector<Port> inputs_;
    std::vector<Port> outputs_;
    std::vector<TensorBase *> weights_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::shared_ptr<const WorkspaceBufferLease> scratch_;
    std::shared_ptr<PrefillHCFFNRouterQ8Publication> router_q8_pub_;
    void *prepared_stream_ = nullptr;
    std::uint64_t workspace_id_ = 0;
    std::optional<prefill_hc_ffn::PrefillHCFFNAdmission> admission_;
};

#endif // HAVE_ROCM
