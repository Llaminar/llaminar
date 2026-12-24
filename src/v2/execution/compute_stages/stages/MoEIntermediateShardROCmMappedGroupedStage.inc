/**
 * @file MoEIntermediateShardROCmMappedGroupedStage.inc
 * @brief Persistent cooperative per-layer ROCm Mapped Continuation Post-Attention Grouped Verifier (M=1..16) stage.
 *
 * Included inside MoEIntermediateShardPipeline.cpp's anonymous namespace after
 * MoEIntermediateShardROCmGroupedVerifierHCFFNStage.inc and MoEIntermediateShardROCmMappedPrefillStage.inc.
 *
 * Collapses the entire Region-1 mapped continuation post-attention grouped verifier subgraph
 * (`M=1..16`, strict 0-ULP serial-row byte equivalence against M=1 `ROCmMappedRetainedHCFFN`):
 *   - Previous HC residual write + BranchRMSNorm + optional HC injection export
 *   - HC Down /4-SiLU + TwoTermQ8 + HC Up + ResidualRead (all 19 codebooks via `executeVerifierHCPrefix`)
 *   - Exact K_PART=8 FP16/FP32/BF16 Router + canonical TopK + runtime route slot publication
 *   - Outbound mapped dispatch absorbed cleanly inside the closed Region-1 member set:
 *       * ROCm + CPU: zero-node inline `cooperativePublishMappedDispatchTicket` (wakes CPU immediately!)
 *       * ROCm -> CUDA: 1-kernel O(1)-in-lanes `ROCmMappedOverlayDispatchPackBatch` (+ Stage-0 1-kernel rearm)
 *   - Local Shared Expert FFN (`shared_output`) + Local Routed Expert FFN (`route_partials`,
 *     supporting BOTH `IntermediateShard` unweighted and `CompleteExpert` pre-weighted slots).
 */

#ifdef HAVE_ROCM

/** @brief Immutable declaration of one ROCm mapped continuation Region-1 grouped verifier megakernel. */
struct ROCmMappedGroupedVerifierHCFFNDeclaration
{
    DeviceId device = DeviceId::invalid();
    int layer = -1;
    int rows = 0;
    int hidden = 0;
    int routed_intermediate = 0;
    int top_k = 0;
    bool intermediate_shard_runtime = true;
    bool route_partials_unweighted = true;
    DeviceMoEIntermediateShardBinding original{};
    DeviceMoERuntimeTable *runtime = nullptr;
    TensorBase *route_partials_tensor = nullptr;
    BufferId route_partials_buffer_id = BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS;
    rocm::ResidentMoEFFNExecutionMasks execution{};
    std::uint64_t base_signature = 0u;

    MoERoutingStage::Params router;
    SharedExpertFFNStage::Params shared;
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
    DeviceMoEWeightFormat routed_weight_format = DeviceMoEWeightFormat::NativeQuantised;
    bool has_floating_main = false;
    bool floating_shared = false;

    std::optional<MoEOverlayTicketPublishStage::Params> ticket_publish;
    std::optional<ROCmMappedAbsorbedDispatchLanes> dispatch_pack_batch;
    std::string terminal_name;
};

/** @brief Persistent cooperative per-layer ROCm Mapped Continuation Grouped Verifier (M=1..16) Region-1 stage. */
class ROCmMappedRetainedGroupedVerifierHCFFNStage final : public IComputeStage, public IWorkspaceConsumer
{
public:
    explicit ROCmMappedRetainedGroupedVerifierHCFFNStage(ROCmMappedGroupedVerifierHCFFNDeclaration decl)
        : IComputeStage(decl.device), decl_(std::move(decl))
    {
        const bool has_kernel = decl_.has_floating_main
            ? (rocm::fastMappedGroupedVerifierHCFFNShardFloatFunction(
                   deviceMoEWeightFormatIsFloating(decl_.routed_weight_format)) != nullptr)
            : (rocm::fastMappedGroupedVerifierHCFFNKernelFunction(decl_.execution) != nullptr);
        if (!device().is_rocm() || decl_.rows < 1 || decl_.rows > rocm::grouped_verifier::kMaxRows ||
            decl_.hidden <= 0 || decl_.routed_intermediate <= 0 || decl_.top_k <= 0 ||
            !decl_.runtime || !decl_.route_partials_tensor || !decl_.shared.output || !has_kernel)
        {
            throw std::invalid_argument("ROCmMappedRetainedGroupedVerifierHCFFNStage invalid declaration");
        }
        auto addInput = [&](TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("ROCmMappedRetainedGroupedVerifierHCFFNStage input must be FP32");
            if (std::none_of(inputs_.begin(), inputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                inputs_.push_back({t, id, elems * sizeof(float), {}});
        };
        auto addOutput = [&](TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("ROCmMappedRetainedGroupedVerifierHCFFNStage output must be FP32");
            if (std::none_of(outputs_.begin(), outputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                outputs_.push_back({t, id, elems * sizeof(float), {}});
        };

        const std::size_t uM = static_cast<std::size_t>(decl_.rows);
        const std::size_t uH = static_cast<std::size_t>(decl_.hidden);
        const std::size_t uR = static_cast<std::size_t>(decl_.low_rank);
        const std::size_t uK = static_cast<std::size_t>(decl_.top_k);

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
        addOutput(decl_.router.output_indices, decl_.router.output_indices_buffer_id, uM * uK);
        addOutput(decl_.router.output_weights, decl_.router.output_weights_buffer_id, uM * uK);
        addOutput(decl_.route_partials_tensor, decl_.route_partials_buffer_id, uM * uK * uH);
        addOutput(decl_.shared.output, decl_.shared.output_buffer_id, uM * uH);

        weights_.push_back(const_cast<TensorBase *>(decl_.branch_norm.gain.tensor));
        weights_.push_back(decl_.router.gate_weights);
    }

    ComputeStageType type() const override { return ComputeStageType::MOE_PROJECTION_PHASE; }
    std::string name() const override { return decl_.terminal_name; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_ROCM; }
    bool isCollectiveStage() const override { return decl_.dispatch_pack_batch.has_value(); }
    CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
    {
        return decl_.dispatch_pack_batch
                   ? CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer
                   : CollectiveGraphCaptureAuthority::RuntimeBackend;
    }
    StageOwnedActivationPacketRole stageOwnedActivationPacketRole() const noexcept override
    {
        return decl_.dispatch_pack_batch
                   ? StageOwnedActivationPacketRole::Dispatch
                   : StageOwnedActivationPacketRole::None;
    }
    bool isGraphCapturable() const override { return program_.has_value(); }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
    bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
    bool supportsPaddedPrefillRealLengthContract() const override { return true; }
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
    {
        return decl_.ticket_publish
                   ? GraphLaunchPreparationPolicy::CaptureAndReplay
                   : GraphLaunchPreparationPolicy::CaptureOnly;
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
        const std::size_t bytes = rocm::mappedGroupedVerifierHCFFNScratchBytes(
            decl_.rows, decl_.hidden, decl_.low_rank, decl_.router.num_experts,
            decl_.top_k, decl_.routed_intermediate, decl_.shared.intermediate,
            deviceMoEWeightFormatIsFloating(decl_.routed_weight_format), decl_.floating_shared);
        req.buffers.emplace_back(kPrefillHCFFNScratchBank, bytes, 64, true,
            WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
        if (decl_.dispatch_pack_batch)
        {
            MoEWorkspaceBuffers::add(
                req, MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER,
                rocm_rfg::kBarrierStateBytes * MoEWorkspaceBuffers::kGroupedDescriptorTableSlots,
                WorkspaceContentLifetime::SerialGraphFamily);
        }
        return req;
    }

    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        if (program_ && workspace_ != workspace)
            throw std::logic_error("ROCmMappedRetainedGroupedVerifierHCFFNStage workspace changed while captured");
        workspace_ = workspace;
    }
    void unbindWorkspace() override
    {
        if (program_)
            throw std::logic_error("ROCmMappedRetainedGroupedVerifierHCFFNStage must retire before workspace unbind");
        workspace_ = nullptr;
    }
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        if (!ctx || ctx->deviceId() != device() || !workspace_ ||
            workspace_->device() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            isGraphCaptureActive())
            throw std::logic_error("ROCmMappedRetainedGroupedVerifierHCFFNStage requires cold preparation on exact ROCm stream");

        if (decl_.ticket_publish && decl_.ticket_publish->ticket_storage)
        {
            std::string publication_error;
            if (!decl_.ticket_publish->ticket_storage->armCapturedPublication(&publication_error))
                throw std::runtime_error(
                    "ROCmMappedRetainedGroupedVerifierHCFFNStage failed to arm captured ticket publication: " +
                    publication_error);
        }
        if (program_)
        {
            validateStorage(stream);
            return true;
        }
        setGPUStream(stream);
        if (decl_.router.collect_device_runtime_histogram)
            decl_.runtime->prepareDecodeHistogramProducerStream(stream);

        for (auto &in : inputs_)
            in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.bytes);
        for (auto &out : outputs_)
            out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.bytes);

        const std::size_t scratch_bytes = rocm::mappedGroupedVerifierHCFFNScratchBytes(
            decl_.rows, decl_.hidden, decl_.low_rank, decl_.router.num_experts,
            decl_.top_k, decl_.routed_intermediate, decl_.shared.intermediate,
            deviceMoEWeightFormatIsFloating(decl_.routed_weight_format), decl_.floating_shared);
        scratch_ = workspace_->retainBuffer(kPrefillHCFFNScratchBank, 0, scratch_bytes);
        if (!scratch_ || !scratch_->data())
            throw std::runtime_error("ROCmMappedRetainedGroupedVerifierHCFFNStage failed to retain scratch bank");
        auto *hip_stream = static_cast<hipStream_t>(stream);
        if (hipMemsetAsync(scratch_->data(), 0, rocm::grouped_verifier::kBarrierBytes, hip_stream) != hipSuccess)
            throw std::runtime_error("ROCmMappedRetainedGroupedVerifierHCFFNStage failed to zero barrier counters");

        auto requireWeightPtr = [&](const TensorBase *t) -> const void * {
            if (!t || !t->gpu_data_ptr())
                throw std::runtime_error("ROCmMappedRetainedGroupedVerifierHCFFNStage weight must be device-resident");
            return t->gpu_data_ptr();
        };

        const int H = decl_.hidden;
        rocm::MappedGroupedVerifierHCFFNArgs args{};
        args.scratch = scratch_->data();
        args.scratch_bytes = scratch_bytes;
        args.row_capacity = decl_.rows;
        args.live_rows = resolvePrefillHCFFNLiveRowsPtr(
            decl_.hc_rows.liveRows, decl_.router.active_row_count_device, device());

        args.hc.hidden = H;
        args.hc.low_rank = decl_.low_rank;
        args.hc.hc_eps = decl_.hc_eps;
        args.hc.has_previous_write = decl_.prev_write.has_value();
        if (decl_.prev_write)
        {
            args.hc.prev_write_residual = static_cast<const float *>(decl_.prev_write->residual.tensor->gpu_data_ptr());
            args.hc.prev_write_block = static_cast<const float *>(decl_.prev_write->block.tensor->gpu_data_ptr());
            args.hc.prev_write_gates = static_cast<const float *>(decl_.prev_write->gateLogits.tensor->gpu_data_ptr());
            args.hc.trunk_out = static_cast<float *>(decl_.prev_write->output.tensor->gpu_data_ptr());
        }
        else
        {
            args.hc.trunk_out = static_cast<float *>(decl_.branch_norm.input.tensor->gpu_data_ptr());
        }
        args.hc.norm_gain = static_cast<const float *>(requireWeightPtr(decl_.branch_norm.gain.tensor));
        args.hc.normalized_out = static_cast<float *>(decl_.branch_norm.output.tensor->gpu_data_ptr());

        if (decl_.injection)
        {
            if (!exportVerifierHCFFNMatrixOperand(
                    decl_.injection->prepared_store->gemmKernel(*decl_.injection->prepared_ref),
                    4, 4 * H, true, false, args.hc.injection, false))
                throw std::runtime_error("ROCmMappedRetainedGroupedVerifierHCFFNStage failed to export hc_injection");
            args.hc.injection_out = static_cast<float *>(decl_.injection->C->gpu_data_ptr());
        }
        if (!exportVerifierHCFFNMatrixOperand(
                decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref),
                decl_.low_rank, 4 * H, true, false, args.hc.hc_down, false))
            throw std::runtime_error("ROCmMappedRetainedGroupedVerifierHCFFNStage failed to export hc_down");
        args.hc.raw_down_out = static_cast<float *>(decl_.hc_down.C->gpu_data_ptr());
        args.hc.activated_down_out = decl_.hc_activation
            ? static_cast<float *>(decl_.hc_activation->output.tensor->gpu_data_ptr())
            : (decl_.hc_up.hc_residual_down
                   ? static_cast<float *>(decl_.hc_up.hc_residual_down->activated->gpu_data_ptr())
                   : nullptr);
        const bool hc_up_has_two_term = decl_.hc_up.hc_residual_down.has_value();
        if (!exportVerifierHCFFNMatrixOperand(
                decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref),
                4 * H, decl_.low_rank, true, hc_up_has_two_term, args.hc.hc_up, false))
            throw std::runtime_error("ROCmMappedRetainedGroupedVerifierHCFFNStage failed to export hc_up");
        args.hc.two_term_up = hc_up_has_two_term &&
            (args.hc.hc_up.encoding == rocm::grouped_verifier::WeightEncoding::NativeQuantised);
        args.hc.read_logits_out = static_cast<float *>(decl_.hc_up.C->gpu_data_ptr());
        args.hc.mixed_out = static_cast<float *>(decl_.read.output.tensor->gpu_data_ptr());

        args.runtime = decl_.runtime->deviceLayerState(decl_.layer);
        if (!args.runtime)
            throw std::runtime_error("ROCmMappedRetainedGroupedVerifierHCFFNStage missing device runtime layer state");
        args.original = decl_.original;
        args.intermediate_shard_runtime = decl_.intermediate_shard_runtime;
        args.route_partials_unweighted = decl_.route_partials_unweighted;

        const auto rtype = decl_.router.gate_weights->native_type();
        if (rtype == TensorType::FP16) args.router_weight_type = rocm::MappedGroupedRouterWeightType::FP16;
        else if (rtype == TensorType::FP32) args.router_weight_type = rocm::MappedGroupedRouterWeightType::FP32;
        else if (rtype == TensorType::BF16) args.router_weight_type = rocm::MappedGroupedRouterWeightType::BF16;
        else throw std::runtime_error("ROCmMappedRetainedGroupedVerifierHCFFNStage unsupported router weight dtype");
        args.router_weights = requireWeightPtr(decl_.router.gate_weights);
        args.router_indices = static_cast<float *>(decl_.router.output_indices->gpu_data_ptr());
        args.router_weights_output = static_cast<float *>(decl_.router.output_weights->gpu_data_ptr());
        args.experts = decl_.router.num_experts;
        args.top_k = decl_.top_k;
        args.normalize_router_weights = decl_.router.norm_topk_prob;
        args.observe_histogram = decl_.router.collect_device_runtime_histogram;

        args.routed_columns = decl_.routed_intermediate;
        args.shared_columns = decl_.shared.intermediate;
        args.routed_weight_format = decl_.routed_weight_format;
        if (!exportVerifierHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_gate),
                decl_.shared.intermediate, H, true, false, args.shared_gate_op, true) ||
            !exportVerifierHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_up),
                decl_.shared.intermediate, H, true, false, args.shared_up_op, true) ||
            !exportVerifierHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_down),
                H, decl_.shared.intermediate, true, false, args.shared_down_op, true))
        {
            throw std::runtime_error("ROCmMappedRetainedGroupedVerifierHCFFNStage failed to export shared expert operands");
        }
        if (!decl_.floating_shared)
        {
            DeviceMoEExpertDescriptor prepared_shared{};
            if (!exportDeviceMoEExpertWeightDescriptors(
                    decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_gate),
                    decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_up),
                    decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_down),
                    H, decl_.shared.intermediate, prepared_shared))
            {
                throw std::runtime_error("ROCmMappedRetainedGroupedVerifierHCFFNStage failed to export shared expert descriptors");
            }
            args.shared_gate = prepared_shared.gate;
            args.shared_up = prepared_shared.up;
            args.shared_down = prepared_shared.down;
        }
        args.execution = decl_.execution;
        args.route_contributions = static_cast<float *>(decl_.route_partials_tensor->gpu_data_ptr());
        args.shared_output = static_cast<float *>(decl_.shared.output->gpu_data_ptr());

        // Zero-node inline early CPU dispatch ticket publication (ROCm + CPU).
        if (decl_.ticket_publish && decl_.ticket_publish->ticket_storage)
        {
            const auto aliases = decl_.ticket_publish->ticket_storage->capturedDeviceAliases();
            if (!aliases.valid())
                throw std::runtime_error("ROCmMappedRetainedGroupedVerifierHCFFNStage ticket device aliases unavailable");
            const bool allow_ticket_exact_q8 =
                (!deviceMoEWeightFormatIsFloating(decl_.routed_weight_format) &&
                 decl_.execution.routed_gate != 0u &&
                 decl_.execution.routed_down != 0u &&
                 (decl_.ticket_publish->d_model & 31) == 0 &&
                 aliases.logical_row_count != nullptr &&
                 aliases.hidden_wire_encoding != nullptr);
            const std::int32_t wire_enc_offset = allow_ticket_exact_q8
                ? static_cast<std::int32_t>(
                      reinterpret_cast<const std::int32_t *>(aliases.hidden_wire_encoding) -
                      aliases.logical_row_count)
                : 0;
            args.ticket_publish = rocm::mapped_overlay_device::MappedTicketPublishDeviceArgs{
                .logical_row_count_dst = aliases.logical_row_count,
                .logical_row_count_src = decl_.ticket_publish->active_row_count_device
                                             ? decl_.ticket_publish->active_row_count_device
                                             : args.live_rows,
                .residency_epoch_dst = aliases.residency_epoch,
                .residency_epoch_src = aliases.captured_request_epoch,
                .routing_indices_dst = aliases.routing_indices,
                .routing_indices_src = args.router_indices,
                .routing_weights_dst = aliases.routing_weights,
                .routing_weights_src = args.router_weights_output,
                .hidden_rows_dst = aliases.hidden_rows,
                .hidden_rows_src = args.hc.mixed_out,
                .publication_signal_dst = aliases.publication_signal,
                .bucket_rows = decl_.ticket_publish->bucket_rows,
                .top_k = decl_.ticket_publish->top_k,
                .d_model = decl_.ticket_publish->d_model,
                .hidden_wire_encoding_int32_offset = wire_enc_offset,
            };
        }

        // Inline zero-node ROCm -> CUDA dispatch pack batch (wakes CUDA followers right after Phase 3 TopK,
        // overlapping 100% of CUDA follower execution with ROCm Phase 4+5 and deleting 48 HIP graph nodes).
        bool dispatch_batch_is_stage0 = false;
        if (decl_.dispatch_pack_batch)
        {
            if (!dispatch_batch_.prepare(device(), *decl_.dispatch_pack_batch, workspace_, stream))
                throw std::runtime_error("ROCmMappedRetainedGroupedVerifierHCFFNStage dispatch pack batch preparation failed");
            args.dispatch_batch_lanes = dispatch_batch_.lanesDevice();
            args.dispatch_batch_lane_count = dispatch_batch_.laneCount();
            dispatch_batch_is_stage0 = (decl_.dispatch_pack_batch->stage_ordinal == 0u);
        }

        auto prog = rocm::prepareMappedGroupedVerifierHCFFN(
            device(), args, workspace_->id(), dispatch_batch_is_stage0);
        prepared_stream_ = stream;
        workspace_id_ = workspace_->id();
        args_.emplace(args);
        program_.emplace(std::move(prog));
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ctx || ctx->deviceId() != device() || !program_ || !args_)
            throw std::logic_error("ROCmMappedRetainedGroupedVerifierHCFFNStage executed without valid admission");
        const auto execution = gpuExecution();
        validateStorage(execution.nativeStream());
        for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
        for (auto *w : weights_) execution.requirePreparedInput(w);
        for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);

        if (decl_.dispatch_pack_batch)
            dispatch_batch_.launchStage0BeginOnly(device(), execution.nativeStream());

        rocm::launchMappedGroupedVerifierHCFFN(*program_, *args_, execution.nativeStream(), workspace_id_);

        if (decl_.dispatch_pack_batch && !program_->handles_inline_dispatch_batch)
            dispatch_batch_.launchDispatchOnly(execution.nativeStream(), workspace_id_);

        for (const auto &out : outputs_) execution.publish(out.tensor);
        PerfStatsCollector::addCounter("qfn_grouped_verifier_megakernel",
            "rocm_mapped_retained_grouped_verifier_hc_ffn_launched", 1.0,
            "graph_capture", device().toString(),
            {{"layer", std::to_string(decl_.layer)},
             {"inline_cpu_ticket", args_->ticket_publish.valid() ? "1" : "0"},
             {"dispatch_batch", decl_.dispatch_pack_batch ? "1" : "0"},
             {"compat", program_->is_compat ? "1" : "0"}});
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x4d41505045444756ull;
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        mix(decl_.base_signature);
        mix(static_cast<std::uint64_t>(decl_.layer));
        mix(static_cast<std::uint64_t>(decl_.rows));
        mix(static_cast<std::uint64_t>(decl_.route_partials_unweighted));
        mix(static_cast<std::uint64_t>(decl_.intermediate_shard_runtime));
        mix(static_cast<std::uint64_t>(decl_.ticket_publish.has_value()));
        mix(static_cast<std::uint64_t>(decl_.dispatch_pack_batch.has_value()));
        mix(dispatch_batch_.signature());
        if (program_)
        {
            mix(reinterpret_cast<std::uintptr_t>(program_->kernel_fn));
            mix(program_->grid);
            mix(workspace_id_);
        }
        return h ? h : 1u;
    }

    void invalidateKernelDynamicState() override
    {
        program_.reset();
        args_.reset();
        dispatch_batch_.reset();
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
        info.addScalarInt("rocm_mapped_retained_grouped_verifier_hc_ffn", 1);
        info.addScalarInt("layer", decl_.layer);
        info.addOutput("route_partials", decl_.route_partials_tensor, decl_.rows * decl_.top_k, decl_.hidden);
        info.addOutput("shared_output", decl_.shared.output, decl_.rows, decl_.hidden);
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
        if (!program_ || !args_ || !workspace_ || workspace_->id() != workspace_id_ ||
            prepared_stream_ != stream || !scratch_ || scratch_->data() != args_->scratch)
            throw std::logic_error("ROCmMappedRetainedGroupedVerifierHCFFNStage workspace/stream identity changed");
        if (decl_.runtime->deviceLayerState(decl_.layer) != args_->runtime)
            throw std::logic_error("ROCmMappedRetainedGroupedVerifierHCFFNStage runtime layer storage changed");
        if (decl_.dispatch_pack_batch)
            dispatch_batch_.validate(stream);
        for (const auto &in : inputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.bytes);
        for (const auto &out : outputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.bytes);
    }

    ROCmMappedGroupedVerifierHCFFNDeclaration decl_;
    std::vector<Port> inputs_;
    std::vector<Port> outputs_;
    std::vector<TensorBase *> weights_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::shared_ptr<const WorkspaceBufferLease> scratch_;
    ROCmMappedDispatchBatchRunner dispatch_batch_;
    void *prepared_stream_ = nullptr;
    std::uint64_t workspace_id_ = 0;
    std::optional<rocm::MappedGroupedVerifierHCFFNArgs> args_;
    std::optional<rocm::PreparedMappedGroupedVerifierHCFFN> program_;
};

#endif // HAVE_ROCM
