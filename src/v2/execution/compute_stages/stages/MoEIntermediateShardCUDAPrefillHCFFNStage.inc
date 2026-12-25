/**
 * @file MoEIntermediateShardCUDAPrefillHCFFNStage.inc
 * @brief Persistent cooperative per-layer CUDA Post-Attention HC+Router+Shared+Routed MoE Prefill stage.
 *
 * Supports BOTH:
 * - Stationary `TensorSharded` (`decl_.binding != nullptr`): fuses full HC + Router + Shared +
 *   Routed MoE + RouteFold + SharedGateAdd into 1 kernel/layer.
 * - `TieredOverlay` `Apportioned` (`decl_.apportioned_compute.has_value()`): fuses HC + Router
 *   (+ runtime route ledger) + optional `MappedDispatch` (on `CUDA:0` root, with Stage-0
 *   batched prelude once on Layer 0) + Shared + Local Apportioned Routed MoE
 *   (`PublishPreweightedRouteSlots` / `PublishRawRouteSlots`) + optional `PeerRoutePublish`
 *   (on `CUDA:1` peer) into 1 kernel/layer (`O(1)` in remote lane count `N`).
 */

#ifdef HAVE_CUDA

namespace cuda_prefill_hc_ffn = cuda::retained_prefill_hc_ffn;

namespace
{
    constexpr const char *kCUDAPrefillHCFFNScratchBank = "qfn_cuda_megakernel_scratch";
    constexpr std::size_t kCUDAPrefillOverlayMaxCtas = 256u;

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

/** @brief Unified absorbed mapped outbound dispatch lanes (batch OR chained single-lane stages). */
struct CUDAMappedAbsorbedDispatchLanes
{
    std::vector<MoEOverlayMappedActivationDeviceLane> lanes;
    TensorBase *hidden = nullptr;
    TensorBase *routing_indices = nullptr;
    TensorBase *routing_weights = nullptr;
    MoEOverlayRoutePlacementDeviceBinding placement{};
    std::vector<MoEOverlayJointRouteTarget> joint_route_targets;
    const std::int32_t *active_row_count_device = nullptr;
    std::int32_t physical_rows = 0;
    std::uint32_t stage_ordinal = 0u;
    std::int32_t model_layer_index = -1;
    std::shared_ptr<MoEOverlayActivationLaneBatchState> transaction;
};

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
    std::optional<Qwen4ExpPrimitiveStage::ResidualDown> hc_activation;
    GEMMStage::Params hc_up;
    Qwen4ExpPrimitiveStage::ResidualRead read;
    std::string terminal_name;

    // Optional TieredOverlay Region-1 fields (Apportioned OR TensorSharded RouteSlots):
    std::optional<MoEExpertComputeStage::Params> apportioned_compute;
    bool apportioned_routed_floating = false;
    std::optional<MoEOverlayTicketPublishStage::Params> ticket_publish;
    std::optional<CUDAMappedAbsorbedDispatchLanes> mapped_dispatch;
    std::optional<MoECanonicalRouteReduceStage::Params> peer_route_publish;

    // Optional Single-GPU full-local MoE compute fields (used when binding == nullptr && !apportioned_compute):
    std::optional<MoEExpertComputeStage::Params> single_gpu_compute;
    TensorBase *single_gpu_routed_out = nullptr;
    BufferId single_gpu_routed_out_buffer_id = BufferId::MOE_COMBINED_OUTPUT;
    bool single_gpu_routed_floating = false;
};

class CUDARetainedPrefillHCFFNStage final : public IComputeStage, public IWorkspaceConsumer, public IPrefillHCPrefixStage
{
public:
    explicit CUDARetainedPrefillHCFFNStage(CUDAPrefillHCFFNDeclaration decl)
        : IComputeStage(decl.binding ? decl.binding->device()
                        : (decl.single_gpu_compute ? decl.single_gpu_compute->device_id
                                                   : decl.apportioned_compute->device_id)),
          decl_(std::move(decl))
    {
        const bool is_apportioned = !decl_.binding && !decl_.single_gpu_compute && decl_.apportioned_compute.has_value();
        const bool is_single_gpu = !decl_.binding && !decl_.apportioned_compute && decl_.single_gpu_compute.has_value();
        if (!decl_.binding && !is_apportioned && !is_single_gpu)
            throw std::invalid_argument("CUDARetainedPrefillHCFFN requires binding, single_gpu_compute, or apportioned_compute");

        hc_prefix_desc_.emplace(PrefillHCPrefixDescriptor{
            .site_kind = PrefillSPHCSiteKind::HCFFN,
            .device = device(),
            .row_capacity = rowsCount(),
            .hidden = modelColumns(),
            .low_rank = decl_.low_rank,
            .hc_eps = decl_.hc_eps,
            .hc_rows = decl_.hc_rows,
            .prev_write = decl_.prev_write,
            .branch_norm = decl_.branch_norm,
            .injection = decl_.injection,
            .hc_down = decl_.hc_down,
            .hc_activation = decl_.hc_activation,
            .hc_up = decl_.hc_up,
            .read = decl_.read,
            .iq4nl_hc_fast = false,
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
               (decl_.binding != nullptr || decl_.single_gpu_compute.has_value() || decl_.apportioned_compute.has_value()) &&
               (H > 0) && ((H % 32) == 0) &&
               (decl_.low_rank > 0) &&
               (decl_.read.output.tensor != nullptr);
    }

    void enableSkipHCPrefix() override
    {
        if (admission_)
            throw std::logic_error("CUDARetainedPrefillHCFFN cannot enable skip_hc_prefix after capture admission");
        if (skip_hc_prefix_)
            return;
        skip_hc_prefix_ = true;
        rebuildPorts();
    }

    ComputeStageType type() const override
    {
        if (!isOverlayMode())
            return ComputeStageType::MOE_SHARED_EXPERT_GATE;
        if (decl_.peer_route_publish)
            return ComputeStageType::MOE_CANONICAL_ROUTE_REDUCE;
        return ComputeStageType::MOE_EXPERT_FFN;
    }
    std::string name() const override { return decl_.terminal_name; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }
    bool isGraphCapturable() const override { return admission_.has_value(); }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
    bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
    bool supportsPaddedPrefillRealLengthContract() const override { return true; }
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
    {
        return decl_.ticket_publish.has_value()
                   ? GraphLaunchPreparationPolicy::CaptureAndReplay
                   : GraphLaunchPreparationPolicy::CaptureOnly;
    }
    bool isCollectiveStage() const override { return decl_.mapped_dispatch.has_value(); }
    CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
    {
        return decl_.mapped_dispatch
                   ? CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer
                   : CollectiveGraphCaptureAuthority::RuntimeBackend;
    }
    StageOwnedActivationPacketRole stageOwnedActivationPacketRole() const noexcept override
    {
        return decl_.mapped_dispatch
                   ? StageOwnedActivationPacketRole::Dispatch
                   : StageOwnedActivationPacketRole::None;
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
        const std::size_t bytes = totalScratchBytes();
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
        if (decl_.ticket_publish && decl_.ticket_publish->ticket_storage)
        {
            std::string publication_error;
            if (!decl_.ticket_publish->ticket_storage->armCapturedPublication(&publication_error))
                throw std::runtime_error(
                    "CUDARetainedPrefillHCFFN failed to arm captured ticket publication: " +
                    publication_error);
        }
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
        const int layer = layerIndex();

        for (auto &in : inputs_)
            in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.bytes);
        for (auto &out : outputs_)
            out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.bytes);

        const bool routed_floating = routedHasFloating();
        const std::size_t base_scratch = cuda_prefill_hc_ffn::retainedCUDAPrefillHCFFNScratchBytes(
            M, H, decl_.low_rank, decl_.router.num_experts, K, Fr, decl_.shared.intermediate, routed_floating);
        const std::size_t scratch_bytes = totalScratchBytes();
        scratch_ = workspace_->retainBuffer(kCUDAPrefillHCFFNScratchBank, 0, scratch_bytes);
        if (!scratch_ || !scratch_->data())
            throw std::runtime_error("CUDARetainedPrefillHCFFN failed to retain scratch bank");

        auto requireWeightPtr = [&](const TensorBase *t) -> const void * {
            if (!t || !t->gpu_data_ptr())
                throw std::runtime_error("CUDARetainedPrefillHCFFN weight must be device-resident before capture");
            return t->gpu_data_ptr();
        };

        cuda_prefill_hc_ffn::PrefillHCFFNInvocation inv{};
        inv.row_capacity = M;
        inv.live_rows = resolveCUDAHCFFNLiveRowsPtr(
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
            if (!exportCUDAPrefillHCFFNMatrixOperand(eng, 4, 4 * H, true, inv.hc_injection))
                throw std::runtime_error("CUDARetainedPrefillHCFFN failed to export hc_injection operand");
            inv.hc_injection_out = static_cast<float *>(decl_.injection->C->gpu_data_ptr());
        }

        if (!exportCUDAPrefillHCFFNMatrixOperand(
                decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref),
                decl_.low_rank, 4 * H, true, inv.hc_down))
            throw std::runtime_error("CUDARetainedPrefillHCFFN failed to export hc_down operand");
        inv.hc_raw_down_out = static_cast<float *>(decl_.hc_down.C->gpu_data_ptr());
        inv.hc_activated_down_out = static_cast<float *>(
            decl_.hc_activation
                ? decl_.hc_activation->output.tensor->gpu_data_ptr()
                : (decl_.hc_up.hc_residual_down ? decl_.hc_up.hc_residual_down->activated->gpu_data_ptr() : decl_.hc_down.C->gpu_data_ptr()));

        if (!exportCUDAPrefillHCFFNMatrixOperand(
                decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref),
                4 * H, decl_.low_rank, true, inv.hc_up))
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
                decl_.shared.intermediate, H, true, inv.shared_gate) ||
            !exportCUDAPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_up),
                decl_.shared.intermediate, H, true, inv.shared_up) ||
            !exportCUDAPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_down),
                H, decl_.shared.intermediate, true, inv.shared_down))
            throw std::runtime_error("CUDARetainedPrefillHCFFN failed to export shared expert operands");
        inv.shared_output = static_cast<float *>(decl_.shared.output->gpu_data_ptr());

        if (decl_.single_gpu_compute)
            ensureSingleGPULocalMoERuntimeBankPrepared(*decl_.single_gpu_compute, H, Fr, stream, true);
        IMoERuntimeTable *const rt = runtimeTable();
        inv.runtime_layer = rt ? rt->deviceLayerState(layer) : nullptr;
        if (!inv.runtime_layer)
            throw std::runtime_error("CUDARetainedPrefillHCFFN missing device runtime layer state");

        std::uint64_t gu_mask = 0u, dn_mask = 0u;
        bool saw_valid_gu = false;
        bool gu_all_coded = true;
        bool saw_routed_floating = routed_floating;
        const bool overlay_mode = isOverlayMode();

        if (decl_.binding)
        {
            const auto &p = decl_.binding->params;
            if (deviceMoEWeightFormatIsFloating(decl_.binding->format))
            {
                saw_routed_floating = true;
                gu_all_coded = false;
            }
            else
            {
                for (const auto &desc : decl_.binding->descriptors)
                {
                    if (deviceMoEWeightFormatIsFloating(desc.weight_format))
                    {
                        saw_routed_floating = true;
                        gu_all_coded = false;
                        continue;
                    }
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
                if (gu_mask == 0u || dn_mask == 0u || has_cpu_cohort_peer || overlay_mode)
                {
                    gu_mask |= decl_.binding->descriptor_declaration.nativeGateUpEnvelope().execution_codebook_mask;
                    dn_mask |= decl_.binding->descriptor_declaration.nativeDownEnvelope().execution_codebook_mask;
                    if (has_cpu_cohort_peer || !saw_valid_gu)
                        gu_all_coded = false;
                }
                if (!saw_valid_gu)
                    gu_all_coded = false;
            }
            inv.route_partials = static_cast<float *>(p.route_partials.tensor->gpu_data_ptr());
            if (!overlay_mode)
            {
                inv.shared_gate_inp = static_cast<const float *>(requireWeightPtr(decl_.gate.gate_inp));
                inv.record_prefill_demand = (p.demand == MoEGroupedPlanDemand::OrdinaryPrefill);
                inv.routed_out = static_cast<float *>(p.output.tensor->gpu_data_ptr());
                inv.combined_out = static_cast<float *>(decl_.gate.combined_output->gpu_data_ptr());
            }
        }
        else if (decl_.single_gpu_compute)
        {
            const auto &c = *decl_.single_gpu_compute;
            inv.shared_gate_inp = static_cast<const float *>(requireWeightPtr(decl_.gate.gate_inp));
            inv.record_prefill_demand = false;
            for (std::size_t e = 0u; e < c.prepared_gate_gemm.size(); ++e)
            {
                if (!c.prepared_gate_gemm[e] || !c.prepared_up_gemm[e] || !c.prepared_down_gemm[e])
                    continue;
                DeviceMoEExpertDescriptor desc{};
                if (!exportDeviceMoEExpertWeightDescriptors(
                        c.prepared_gate_gemm[e], c.prepared_up_gemm[e], c.prepared_down_gemm[e],
                        H, Fr, desc))
                    throw std::runtime_error("CUDARetainedPrefillHCFFN SingleGPU failed to export expert descriptors");
                if (deviceMoEWeightFormatIsFloating(desc.weight_format))
                {
                    saw_routed_floating = true;
                    gu_all_coded = false;
                    continue;
                }
                if (desc.weight_format != DeviceMoEWeightFormat::NativeQuantised)
                    throw std::runtime_error("CUDARetainedPrefillHCFFN SingleGPU unsupported expert format");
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
                if (desc.down.valid())
                    dn_mask |= (1ull << desc.down.codebook_id);
            }
            if (!saw_valid_gu && !saw_routed_floating)
            {
                gu_all_coded = false;
                if (c.gate_exps &&
                    (c.gate_exps->native_type() == TensorType::FP16 ||
                     c.gate_exps->native_type() == TensorType::BF16 ||
                     c.gate_exps->native_type() == TensorType::FP32))
                {
                    saw_routed_floating = true;
                }
                else
                {
                    gu_mask = (1ull << 19);
                    dn_mask = (1ull << 19);
                }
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
            inv.routed_out = static_cast<float *>(decl_.single_gpu_routed_out->gpu_data_ptr());
            inv.combined_out = static_cast<float *>(decl_.gate.combined_output->gpu_data_ptr());
        }
        else
        {
            const auto &c = *decl_.apportioned_compute;
            for (std::size_t e = 0u; e < c.prepared_gate_gemm.size(); ++e)
            {
                if (!c.prepared_gate_gemm[e] || !c.prepared_up_gemm[e] || !c.prepared_down_gemm[e])
                    continue;
                DeviceMoEExpertDescriptor desc{};
                if (!exportDeviceMoEExpertWeightDescriptors(
                        c.prepared_gate_gemm[e], c.prepared_up_gemm[e], c.prepared_down_gemm[e],
                        H, Fr, desc))
                    throw std::runtime_error("CUDARetainedPrefillHCFFN Apportioned failed to export expert descriptors");
                if (deviceMoEWeightFormatIsFloating(desc.weight_format))
                {
                    saw_routed_floating = true;
                    gu_all_coded = false;
                    continue;
                }
                if (desc.weight_format != DeviceMoEWeightFormat::NativeQuantised)
                    throw std::runtime_error("CUDARetainedPrefillHCFFN Apportioned unsupported expert format");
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
                if (desc.down.valid())
                    dn_mask |= (1ull << desc.down.codebook_id);
            }
            if (!saw_valid_gu && !saw_routed_floating)
            {
                gu_all_coded = false;
                if (c.gate_exps &&
                    (c.gate_exps->native_type() == TensorType::FP16 ||
                     c.gate_exps->native_type() == TensorType::BF16 ||
                     c.gate_exps->native_type() == TensorType::FP32))
                {
                    saw_routed_floating = true;
                }
                else
                {
                    gu_mask = (1ull << 19);
                    dn_mask = (1ull << 19);
                }
            }
            inv.route_partials = static_cast<float *>(c.canonical_route_contributions->gpu_data_ptr());
        }

        if (overlay_mode)
        {
            inv.shared_gate_inp = nullptr;
            // Handled bank- & quarantine-aware inside Region-1 phasePostRouterLedgerAndMeta
            // so Dynamic external histogram banks receive exact prefill evidence without double-counting.
            inv.record_prefill_demand = false;
            inv.routed_out = nullptr;
            inv.combined_out = nullptr;
            const bool is_intermediate_shard_overlay = (decl_.binding != nullptr);
            const bool record_prefill_demand = is_intermediate_shard_overlay
                ? (M > 1 && decl_.binding->params.demand == MoEGroupedPlanDemand::OrdinaryPrefill)
                : ((M > 1) &&
                   (decl_.apportioned_compute->service_phase != MoEOverlayServicePhaseHint::GroupedVerifier) &&
                   (decl_.apportioned_compute->grouped_verifier_histogram_role != MoEGroupedVerifierHistogramRole::StaticNoPublication));
            const bool preweight_route_slots = !is_intermediate_shard_overlay &&
                (decl_.apportioned_compute->canonical_route_arithmetic ==
                 MoECanonicalRouteArithmeticPolicy::PreweightedContributionThenOrderedAdd);

            // Prepare optional mapped remote dispatch (CUDA:0 root) and peer sparse publish (CUDA:1 peer).
            const cuda_mapped_overlay::MappedDispatchLane *d_dispatch_lanes = nullptr;
            std::uint32_t dispatch_lane_count = 0u;
            stage0_lane_count_ = 0u;
            if (decl_.mapped_dispatch)
            {
                const auto &dp = *decl_.mapped_dispatch;
                const auto &lanes = dp.lanes;
                if (!lanes.empty())
                {
                    const std::uint32_t bank = moeOverlayActivationBufferIndex(dp.stage_ordinal);
                    const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
                        moeOverlayActivationBufferVisit(dp.stage_ordinal));
                    const bool single_row_shared_fp32 =
                        dp.physical_rows == 1 && lanes.size() > 1u &&
                        lanes.front().shared_dispatch_hidden_rows_fp32 != nullptr &&
                        moeOverlayWirePolicyUsesSharedSingleRowHidden(cudaOverlayLanePrefillWirePolicy(lanes.front())) &&
                        std::all_of(lanes.begin(), lanes.end(), [&](const auto &lane) {
                            return lane.shared_dispatch_hidden_rows_fp32 ==
                                       lanes.front().shared_dispatch_hidden_rows_fp32 &&
                                   lane.shared_dispatch_consumer_count == lanes.size() &&
                                   cudaOverlayLanePrefillWirePolicy(lane) ==
                                       cudaOverlayLanePrefillWirePolicy(lanes.front());
                        });

                    std::vector<cuda_mapped_overlay::MappedDispatchLane> host_lanes;
                    std::vector<cuda_return_fold_gate::MappedOverlayStage0Lane> host_stage0;
                    host_lanes.reserve(lanes.size());
                    if (dp.stage_ordinal == 0u)
                        host_stage0.reserve(lanes.size());

                    for (std::size_t li = 0u; li < lanes.size(); ++li)
                    {
                        const auto &lane = lanes[li];
                        if (dp.stage_ordinal == 0u && !joinCUDAOverlayGrantInitialization(lane, stream))
                            throw std::runtime_error("CUDARetainedPrefillHCFFN failed to join grant initialization");
                        const auto payload = lane.dispatchPayload(dp.physical_rows);
                        if (!payload.valid())
                            throw std::runtime_error("CUDARetainedPrefillHCFFN invalid mapped dispatch payload");
                        MoEOverlayActivationTimelinePublishDeviceBinding pub{};
                        if (!bindCUDAOverlayTimelinePublish(lane, lane.dispatch_signal_offsets[bank], timeline, &pub))
                            throw std::runtime_error("CUDARetainedPrefillHCFFN failed to bind dispatch publication");

                        auto pkt = payload.packet;
                        auto layout = payload.selection.layout;
                        bool shared_writer = dp.transaction
                            ? dp.transaction->lanePublishesSharedDispatchPayload(li)
                            : (layout == MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows &&
                               lane.shared_dispatch_controls_device != nullptr &&
                               lane.shared_dispatch_consumer_count > 1u && li == 0u);
                        const MoEOverlayActivationEpochControl *shared_ctrls =
                            shared_writer ? lane.shared_dispatch_controls_device : nullptr;
                        std::uint32_t shared_count = shared_writer
                            ? static_cast<std::uint32_t>(dp.transaction
                                  ? dp.transaction->sharedDispatchPayloadLaneCount(li)
                                  : lane.shared_dispatch_consumer_count)
                            : 0u;
                        if (single_row_shared_fp32)
                        {
                            pkt.hidden_rows_fp32 = lane.shared_dispatch_hidden_rows_fp32;
                            layout = MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows;
                            shared_writer = (li == 0u);
                            shared_ctrls = shared_writer ? lane.shared_dispatch_controls_device : nullptr;
                            shared_count = shared_writer
                                ? static_cast<std::uint32_t>(lane.shared_dispatch_consumer_count)
                                : 0u;
                        }

                        const MoEOverlayActivationDispatchPackLaunch pack{
                            .hidden_rows_fp32 = static_cast<const float *>(dp.hidden->gpu_data_ptr()),
                            .route_expert_ids_fp32 = static_cast<const float *>(dp.routing_indices->gpu_data_ptr()),
                            .route_weights = static_cast<const float *>(dp.routing_weights->gpu_data_ptr()),
                            .placement = dp.placement,
                            .joint_route_target = cudaOverlayJointTargetForLane(dp.joint_route_targets, li),
                            .active_row_count_device = dp.active_row_count_device,
                            .packet = pkt,
                            .hidden_payload_layout = layout,
                            .control = lane.control_device,
                            .grant = lane.grant_device,
                            .target_participant_id = lane.target_participant_id,
                            .original_invocations = lane.original_invocations,
                            .retained_stage_count = lane.retained_stage_count,
                            .physical_rows = dp.physical_rows,
                            .stage_ordinal = dp.stage_ordinal,
                            .model_layer_index = dp.model_layer_index,
                            .shared_row_controls = shared_ctrls,
                            .shared_row_target_count = shared_count,
                            .shared_row_writer = shared_writer,
                            .prefill_wire_policy = cudaOverlayLanePrefillWirePolicy(lane),
                        };
                        if (!pack.valid())
                            throw std::runtime_error("CUDARetainedPrefillHCFFN invalid mapped dispatch pack launch");
                        host_lanes.push_back({.pack = pack, .publish = pub});

                        if (dp.stage_ordinal == 0u)
                        {
                            MoEOverlayActivationTimelineWaitDeviceBinding adm_wait{};
                            if (!bindCUDAOverlayTimelineWait(
                                    lane, lane.admission_signal_offset,
                                    kMoEOverlayActivationAdmissionTimeline, &adm_wait))
                                throw std::runtime_error("CUDARetainedPrefillHCFFN failed to bind admission wait");
                            host_stage0.push_back({
                                .begin = MoEOverlayOriginalNativeBeginLaunch{
                                    .original_invocations = lane.original_invocations,
                                    .control = lane.control_device,
                                    .grant = lane.grant_device,
                                    .physical_rows = dp.physical_rows,
                                    .retained_stage_count = lane.retained_stage_count,
                                },
                                .pack = pack,
                                .admission_wait = adm_wait,
                            });
                        }
                    }

                    if (!uploadCUDAMappedOverlayArray(
                            host_lanes, device(), stream, &dispatch_lanes_storage_, "cuda_overlay_dispatch_lanes") ||
                        !dispatch_lanes_storage_->requireInput(stream))
                        throw std::runtime_error("CUDARetainedPrefillHCFFN failed to upload dispatch lanes");
                    d_dispatch_lanes = static_cast<const cuda_mapped_overlay::MappedDispatchLane *>(
                        dispatch_lanes_storage_->deviceData());
                    dispatch_lane_count = static_cast<std::uint32_t>(lanes.size());

                    if (!host_stage0.empty())
                    {
                        if (!uploadCUDAMappedOverlayArray(
                                host_stage0, device(), stream, &stage0_lanes_storage_, "cuda_overlay_stage0_lanes") ||
                            !stage0_lanes_storage_->requireInput(stream))
                            throw std::runtime_error("CUDARetainedPrefillHCFFN failed to upload stage0 lanes");
                        stage0_lane_count_ = static_cast<std::uint32_t>(host_stage0.size());
                    }
                }
            }

            const MoENodeLocalRoutePublishLaunch *d_peer_publish = nullptr;
            bool peer_has_shared_payload = false;
            if (decl_.peer_route_publish)
            {
                const auto &pp = *decl_.peer_route_publish;
                if (!pp.node_local_route_exchange || !pp.node_local_route_exchange->materialized())
                    throw std::runtime_error("CUDARetainedPrefillHCFFN peer route exchange not materialized");
                const auto prod_binding = pp.node_local_route_exchange->producerBinding(device());
                if (!prod_binding.valid() || prod_binding.producer_participant != pp.route_participant_id)
                    throw std::runtime_error("CUDARetainedPrefillHCFFN invalid peer producer binding");
                peer_has_shared_payload = (prod_binding.shared_payload != nullptr);
                const MoENodeLocalRoutePublishLaunch pub_launch{
                    .lane = prod_binding,
                    .canonical_route_contributions = inv.route_partials,
                    .domain_assignment = pp.domain_route_assignment,
                    .live_route_slots = static_cast<std::uint32_t>(M * K),
                    .ownership = pp.node_local_route_ownership,
                    .payload_precision = pp.node_local_route_precision,
                };
                if (!pub_launch.valid())
                    throw std::runtime_error("CUDARetainedPrefillHCFFN invalid peer route publish launch");
                const std::vector<MoENodeLocalRoutePublishLaunch> single{pub_launch};
                if (!uploadCUDAMappedOverlayArray(
                        single, device(), stream, &peer_publish_storage_, "cuda_overlay_peer_publish") ||
                    !peer_publish_storage_->requireInput(stream))
                    throw std::runtime_error("CUDARetainedPrefillHCFFN failed to upload peer publish descriptor");
                d_peer_publish = static_cast<const MoENodeLocalRoutePublishLaunch *>(
                    peer_publish_storage_->deviceData());
            }

            auto *const cta_scratch_ptr = static_cast<std::uint8_t *>(scratch_->data()) + base_scratch;
            auto *const epoch_slot_ptr = reinterpret_cast<std::uint64_t *>(
                cta_scratch_ptr + kCUDAPrefillOverlayMaxCtas * cuda_mapped_overlay::kRegion1OverlayCtaScratchStrideBytes);
            const float *peer_shared_ptr = nullptr;
            if (decl_.peer_route_publish && decl_.peer_route_publish->node_local_shared_expert_output)
            {
                if (!decl_.shared.output || !decl_.shared.output->gpu_data_ptr())
                    throw std::runtime_error("CUDARetainedPrefillHCFFN peer shared output must be device-resident");
                peer_shared_ptr = static_cast<const float *>(decl_.shared.output->gpu_data_ptr());
            }
            cuda_mapped_overlay::MappedTicketPublishBinding ticket_binding{};
            if (decl_.ticket_publish && decl_.ticket_publish->ticket_storage)
            {
                const auto &tp = *decl_.ticket_publish;
                const auto aliases = tp.ticket_storage->capturedDeviceAliases();
                if (!aliases.valid())
                    throw std::runtime_error("CUDARetainedPrefillHCFFN ticket device aliases unavailable");
                const bool allow_ticket_exact_q8 =
                    (gu_mask != 0u && dn_mask != 0u && (tp.d_model & 31) == 0 && tp.bucket_rows > 1);
                ticket_binding = cuda_mapped_overlay::MappedTicketPublishBinding{
                    .logical_row_count_dst = aliases.logical_row_count,
                    .logical_row_count_src = tp.active_row_count_device ? tp.active_row_count_device : inv.live_rows,
                    .residency_epoch_dst = aliases.residency_epoch,
                    .residency_epoch_src = aliases.captured_request_epoch,
                    .routing_indices_dst = aliases.routing_indices,
                    .routing_weights_dst = aliases.routing_weights,
                    .hidden_rows_dst = aliases.hidden_rows,
                    .hidden_rows_src = inv.hc_mixed_out,
                    .hidden_wire_encoding_dst = allow_ticket_exact_q8 ? aliases.hidden_wire_encoding : nullptr,
                    .publication_signal_dst = aliases.publication_signal,
                    .bucket_rows = tp.bucket_rows,
                    .top_k = tp.top_k,
                    .d_model = tp.d_model,
                };
            }
            const cuda_mapped_overlay::Region1OverlayBinding ov{
                .runtime_layer = inv.runtime_layer,
                .direct_local_mask = nullptr,
                .routing_indices = inv.routing_indices_out,
                .routing_weights = inv.routing_weights_out,
                .route_partials = inv.route_partials,
                .mapped_dispatch_lanes = d_dispatch_lanes,
                .peer_route_publish = d_peer_publish,
                .peer_shared_output = peer_shared_ptr,
                .live_rows_device = inv.live_rows,
                .cta_scratch = cta_scratch_ptr,
                .epoch_slot = epoch_slot_ptr,
                .ticket_publish = ticket_binding,
                .mapped_dispatch_lane_count = dispatch_lane_count,
                .row_capacity = M,
                .top_k = K,
                .hidden = H,
                .publish_runtime_route_ledger = 1u,
                .preweight_route_slots = preweight_route_slots ? std::uint8_t{1u} : std::uint8_t{0u},
                .record_prefill_demand = record_prefill_demand ? std::uint8_t{1u} : std::uint8_t{0u},
                .skip_nonlocal_zero = (d_peer_publish != nullptr) ? std::uint8_t{1u} : std::uint8_t{0u},
                .direct_peer_shared_down =
                    (M <= 16 && inv.shared_intermediate > 0 && decl_.shared.output &&
                     peer_shared_ptr != nullptr && d_peer_publish != nullptr && peer_has_shared_payload)
                        ? std::uint8_t{1u}
                        : std::uint8_t{0u},
                .intermediate_shard_runtime = is_intermediate_shard_overlay ? std::uint8_t{1u} : std::uint8_t{0u},
                .prefolded_cohort_rows =
                    (decl_.peer_route_publish &&
                     decl_.peer_route_publish->node_local_route_ownership ==
                         MoENodeLocalRouteOwnership::ContinuationCohort &&
                     K > 0 && K <= 32 && inv.routing_weights_out != nullptr)
                        ? std::uint8_t{1u}
                        : std::uint8_t{0u},
                .prefill_peer_fp16 =
                    (M > 16 && decl_.peer_route_publish &&
                     decl_.peer_route_publish->node_local_route_ownership ==
                         MoENodeLocalRouteOwnership::ContinuationCohort &&
                     (H & 3) == 0 &&
                     fp32SumUsesFP16Transport(
                         debugEnv().allreduce_precision,
                         static_cast<std::size_t>(M) * static_cast<std::size_t>(H),
                         static_cast<std::size_t>(H),
                         debugEnv().allreduce_fp16_min_elements))
                        ? std::uint8_t{1u}
                        : std::uint8_t{0u},
            };
            const std::vector<cuda_mapped_overlay::Region1OverlayBinding> ov_vec{ov};
            if (!uploadCUDAMappedOverlayArray(
                    ov_vec, device(), stream, &overlay_binding_storage_, "cuda_overlay_region1_binding") ||
                !overlay_binding_storage_->requireInput(stream))
                throw std::runtime_error("CUDARetainedPrefillHCFFN failed to upload Region1OverlayBinding");
            inv.overlay = static_cast<const cuda_mapped_overlay::Region1OverlayBinding *>(
                overlay_binding_storage_->deviceData());
        }

        inv.routed_gate_up_codebook_mask = gu_mask;
        inv.routed_down_codebook_mask = dn_mask;
        inv.routed_gate_up_all_coded = gu_all_coded;
        inv.routed_has_floating = saw_routed_floating;

        inv.scratch = scratch_->data();
        inv.scratch_bytes = base_scratch;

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
        if (stage0_lanes_storage_ && stage0_lane_count_ > 0u)
        {
            if (!cuda_return_fold_gate::launchCUDAMappedOverlayStage0BeginAndAcquireBatch(
                    device(),
                    static_cast<const cuda_return_fold_gate::MappedOverlayStage0Lane *>(
                        stage0_lanes_storage_->deviceData()),
                    stage0_lane_count_,
                    execution.nativeStream()))
            {
                return false;
            }
        }
        cuda_prefill_hc_ffn::launchCUDARetainedPrefillHCFFN(*admission_, execution.nativeStream(), workspace_id_);
        for (const auto &out : outputs_) execution.publish(out.tensor);
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_retained_prefill_hc_ffn_launched", 1.0,
            "graph_capture", device().toString(),
            {{"layer", std::to_string(layerIndex())},
             {"compat", admission_->shard == cuda_prefill_hc_ffn::PrefillHCFFNCodebookShard::GeneralCompat ? "1" : "0"},
             {"overlay", isOverlayMode() ? "1" : "0"},
             {"grid", std::to_string(admission_->grid)}});
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x43484346464e3131ull;
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        if (!isOverlayMode())
        {
            if (decl_.binding)
                mix(decl_.binding->signature);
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
            mix(reinterpret_cast<std::uintptr_t>(decl_.gate.combined_output));
            mix(reinterpret_cast<std::uintptr_t>(decl_.gate.gate_inp));
        }
        else
        {
            if (decl_.binding)
                mix(decl_.binding->signature);
            mix(static_cast<std::uint64_t>(layerIndex()));
            mix(static_cast<std::uint64_t>(rowsCount()));
            mix(static_cast<std::uint64_t>(modelColumns()));
            mix(static_cast<std::uint64_t>(routedIntermediate()));
            mix(static_cast<std::uint64_t>(decl_.ticket_publish.has_value()));
            mix(static_cast<std::uint64_t>(decl_.mapped_dispatch.has_value()));
            mix(static_cast<std::uint64_t>(decl_.peer_route_publish.has_value()));
            if (decl_.peer_route_publish)
            {
                mix(static_cast<std::uint64_t>(
                    decl_.peer_route_publish->node_local_route_ownership ==
                        MoENodeLocalRouteOwnership::ContinuationCohort &&
                    decl_.peer_route_publish->top_k > 0 && decl_.peer_route_publish->top_k <= 32));
            }
            mix(reinterpret_cast<std::uintptr_t>(
                decl_.binding
                    ? decl_.binding->params.route_partials.tensor
                    : decl_.apportioned_compute->canonical_route_contributions));
        }
        mix(static_cast<std::uint64_t>(decl_.low_rank));
        mix(static_cast<std::uint64_t>(decl_.prev_write.has_value()));
        mix(static_cast<std::uint64_t>(decl_.injection.has_value()));
        mix(static_cast<std::uint64_t>(skip_hc_prefix_));
        if (admission_)
        {
            mix(static_cast<std::uint64_t>(admission_->shard));
            mix(admission_->grid);
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.overlay));
            mix(static_cast<std::uint64_t>(admission_->invocation.routed_has_floating));
            mix(static_cast<std::uint64_t>(admission_->invocation.hc_down.encoding));
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.hc_down.floating_weights));
            mix(static_cast<std::uint64_t>(admission_->invocation.hc_up.encoding));
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.hc_up.floating_weights));
            mix(static_cast<std::uint64_t>(admission_->invocation.shared_gate.encoding));
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.shared_gate.floating_weights));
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
        stage0_lane_count_ = 0u;
        setGPUStream(nullptr);
    }

    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo info;
        info.addScalarInt("cuda_retained_prefill_hc_ffn", 1);
        info.addScalarInt("layer", layerIndex());
        if (!isOverlayMode() && decl_.gate.combined_output)
        {
            info.addOutput("combined_out", decl_.gate.combined_output, rowsCount(), modelColumns());
        }
        else if (decl_.shared.output)
        {
            info.addOutput("shared_out", decl_.shared.output, rowsCount(), modelColumns());
        }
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

    bool isOverlayMode() const noexcept
    {
        return decl_.apportioned_compute.has_value() ||
               (decl_.binding != nullptr && decl_.binding->local_result == LocalResult::RouteSlots);
    }

    const MoEExpertComputeStage::Params &computeDecl() const noexcept
    {
        return decl_.single_gpu_compute ? *decl_.single_gpu_compute : *decl_.apportioned_compute;
    }

    int rowsCount() const noexcept { return decl_.binding ? decl_.binding->params.rows : computeDecl().seq_len; }
    int modelColumns() const noexcept { return decl_.binding ? static_cast<int>(decl_.binding->original.modelColumns()) : computeDecl().d_model; }
    int routedIntermediate() const noexcept { return decl_.binding ? static_cast<int>(decl_.binding->original.localIntermediateColumns()) : computeDecl().expert_intermediate; }
    int topKCount() const noexcept { return decl_.binding ? decl_.binding->params.top_k : computeDecl().top_k; }
    int layerIndex() const noexcept { return decl_.binding ? decl_.binding->layer : computeDecl().layer_idx; }
    IMoERuntimeTable *runtimeTable() const noexcept { return decl_.binding ? static_cast<IMoERuntimeTable *>(decl_.binding->params.runtime) : computeDecl().moe_runtime_table; }

    bool routedHasFloating() const noexcept
    {
        if (decl_.binding)
            return deviceMoEWeightFormatIsFloating(decl_.binding->format);
        if (decl_.single_gpu_compute)
            return decl_.single_gpu_routed_floating;
        return decl_.apportioned_routed_floating;
    }

    std::size_t totalScratchBytes() const noexcept
    {
        const std::size_t base = cuda_prefill_hc_ffn::retainedCUDAPrefillHCFFNScratchBytes(
            rowsCount(), modelColumns(), decl_.low_rank, decl_.router.num_experts,
            topKCount(), routedIntermediate(), decl_.shared.intermediate, routedHasFloating());
        const std::size_t overlay_tail = isOverlayMode()
            ? (kCUDAPrefillOverlayMaxCtas * cuda_mapped_overlay::kRegion1OverlayCtaScratchStrideBytes + 64u)
            : 0u;
        const std::size_t partials_tail = (decl_.single_gpu_compute && !decl_.single_gpu_compute->canonical_route_contributions)
            ? (64u + static_cast<std::size_t>(rowsCount()) * static_cast<std::size_t>(topKCount()) *
                     static_cast<std::size_t>(modelColumns()) * sizeof(float))
            : 0u;
        return base + overlay_tail + partials_tail;
    }

    void validateStorage(void *stream) const
    {
        if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
            prepared_stream_ != stream || !scratch_ ||
            scratch_->data() != admission_->invocation.scratch)
            throw std::logic_error("CUDARetainedPrefillHCFFN workspace/stream identity changed");
        IMoERuntimeTable *const rt = runtimeTable();
        if (!rt || rt->deviceLayerState(layerIndex()) != admission_->invocation.runtime_layer)
            throw std::logic_error("CUDARetainedPrefillHCFFN runtime layer storage changed");
        for (const auto &in : inputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.bytes);
        for (const auto &out : outputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.bytes);
        if (dispatch_lanes_storage_ && !dispatch_lanes_storage_->requireInput(stream))
            throw std::logic_error("CUDARetainedPrefillHCFFN dispatch lanes storage invalid");
        if (stage0_lanes_storage_ && !stage0_lanes_storage_->requireInput(stream))
            throw std::logic_error("CUDARetainedPrefillHCFFN stage0 lanes storage invalid");
        if (peer_publish_storage_ && !peer_publish_storage_->requireInput(stream))
            throw std::logic_error("CUDARetainedPrefillHCFFN peer publish storage invalid");
        if (overlay_binding_storage_ && !overlay_binding_storage_->requireInput(stream))
            throw std::logic_error("CUDARetainedPrefillHCFFN overlay binding storage invalid");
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
            if (decl_.hc_activation)
                addOutput(decl_.hc_activation->output.tensor, decl_.hc_activation->output.buffer, uM * uR);
            else if (decl_.hc_up.hc_residual_down)
                addOutput(decl_.hc_up.hc_residual_down->activated, decl_.hc_up.hc_residual_down->buffer, uM * uR);
            addOutput(dynamic_cast<TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id, uM * 4u * uH);
            addOutput(decl_.read.output.tensor, decl_.read.output.buffer, uM * uH);
            weights_.push_back(const_cast<TensorBase *>(decl_.branch_norm.gain.tensor));
        }

        addOutput(decl_.router.output_indices, decl_.router.output_indices_buffer_id, uM * uK);
        addOutput(decl_.router.output_weights, decl_.router.output_weights_buffer_id, uM * uK);
        if (!isOverlayMode())
        {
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
            weights_.push_back(decl_.gate.gate_inp);
        }
        else if (decl_.binding)
        {
            const auto &p = decl_.binding->params;
            addOutput(dynamic_cast<TensorBase *>(p.route_partials.tensor), p.route_partials.id, uM * uK * uH);
            addOutput(decl_.shared.output, decl_.shared.output_buffer_id, uM * uH);
        }
        else
        {
            const auto &c = *decl_.apportioned_compute;
            addOutput(c.canonical_route_contributions, c.canonical_route_contributions_buffer_id, uM * uK * uH);
            addOutput(decl_.shared.output, decl_.shared.output_buffer_id, uM * uH);
        }

        weights_.push_back(decl_.router.gate_weights);
    }

    CUDAPrefillHCFFNDeclaration decl_;
    std::optional<PrefillHCPrefixDescriptor> hc_prefix_desc_;
    bool skip_hc_prefix_ = false;
    std::vector<Port> inputs_;
    std::vector<Port> outputs_;
    std::vector<TensorBase *> weights_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::shared_ptr<const WorkspaceBufferLease> scratch_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> dispatch_lanes_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> stage0_lanes_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> peer_publish_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> overlay_binding_storage_;
    std::uint32_t stage0_lane_count_ = 0u;
    void *prepared_stream_ = nullptr;
    std::uint64_t workspace_id_ = 0;
    std::optional<cuda_prefill_hc_ffn::PrefillHCFFNAdmission> admission_;
};

#endif // HAVE_CUDA
