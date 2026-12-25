/**
 * @file MoEIntermediateShardROCmMappedPrefillStage.inc
 * @brief Persistent cooperative per-layer ROCm Mapped Continuation Post-Attention Prefill (M=2..512) stage.
 *
 * Included inside MoEIntermediateShardPipeline.cpp's anonymous namespace after
 * MoEIntermediateShardROCmPrefillHCFFNStage.inc and MoEIntermediateShardROCmMappedReturnFoldGateStage.inc.
 *
 * Collapses the entire Region-1 mapped continuation post-attention prefill subgraph:
 *   - Previous HC residual write + BranchRMSNorm + optional HC injection export
 *   - HC Down /4-SiLU + 2-term Q8 + HC Up + ResidualRead
 *   - MoE Router + TopK + device runtime route publication
 *   - Outbound mapped dispatch absorbed cleanly inside the closed Region-1 member set:
 *       * ROCm + CPU: zero-node inline `cooperativePublishMappedDispatchTicket` (wakes CPU immediately!)
 *       * ROCm -> CUDA: 1-kernel O(1)-in-lanes `ROCmMappedOverlayDispatchPackBatch` (+ Stage-0 1-kernel rearm)
 *   - Local Shared Expert FFN (`shared_output`)
 *   - Local Routed Expert FFN (`route_partials`, supporting BOTH `IntermediateShard` raw unweighted
 *     slots and `CompleteExpert` pre-weighted slots across all 18+1 NativeQuantised codebooks!)
 */

#ifdef HAVE_ROCM

/** @brief Unified absorbed mapped outbound dispatch lanes (batch OR chained single-lane stages). */
struct ROCmMappedAbsorbedDispatchLanes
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

/** @brief Immutable declaration of one ROCm mapped continuation Region-1 prefill megakernel. */
struct ROCmMappedPrefillHCFFNDeclaration
{
    DeviceId device = DeviceId::invalid();
    int layer = -1;
    int rows = 0;
    int hidden = 0;
    int routed_intermediate = 0;
    int top_k = 0;
    bool intermediate_shard_runtime = true;
    bool route_partials_unweighted = true;
    bool record_prefill_demand = false;
    DeviceMoERuntimeTable *runtime = nullptr;
    TensorBase *route_partials_tensor = nullptr;
    BufferId route_partials_buffer_id = BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS;
    std::uint64_t routed_gate_up_codebook_mask = 0u;
    std::uint64_t routed_down_codebook_mask = 0u;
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

    std::optional<MoEOverlayTicketPublishStage::Params> ticket_publish;
    std::optional<ROCmMappedAbsorbedDispatchLanes> dispatch_pack_batch;
    std::string terminal_name;
};

/** @brief Helper to prepare & launch 1-kernel O(1)-in-lanes ROCm mapped dispatch pack batch. */
struct ROCmMappedDispatchBatchRunner
{
    bool prepare(
        DeviceId device,
        const ROCmMappedAbsorbedDispatchLanes &params,
        DeviceWorkspaceManager *workspace,
        void *stream,
        bool enable_co_resident_overlap = false)
    {
        if (params.lanes.empty() || params.physical_rows <= 0 ||
            !params.hidden || !params.routing_indices || !params.routing_weights ||
            !workspace || !stream)
            return false;
        const auto &lanes = params.lanes;

        constexpr std::size_t kBarrierBytes = rocm_rfg::kBarrierStateBytes;
        auto *barrier_base = static_cast<std::uint32_t *>(workspace->getPersistentSlotBuffer(
            MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER,
            MoEWorkspaceBuffers::kGroupedDescriptorTableSlots,
            MoEWorkspaceBuffers::kGroupedDescriptorTableSlots - 2, kBarrierBytes));
        if (!barrier_base)
            return false;
        const auto barrier_offset = reinterpret_cast<const std::byte *>(barrier_base) -
            static_cast<const std::byte *>(workspace->getBuffer(MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER));
        auto barrier_lease = workspace->retainBuffer(
            MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER, barrier_offset, kBarrierBytes);
        TransferEngine::instance().initializeWorkspaceMetadata(
            *barrier_lease, std::vector<std::byte>(kBarrierBytes, std::byte{0}), stream);

        const std::uint32_t bank = moeOverlayActivationBufferIndex(params.stage_ordinal);
        const std::uint64_t timeline =
            moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(params.stage_ordinal));

        std::vector<rocm_rfg::MappedOverlayDispatchBatchLane> batch_lanes;
        batch_lanes.reserve(lanes.size());
        std::vector<MoEOverlayOriginalNativeBeginLaunch> stage0_begins;

        const bool single_row_shared_hidden =
            params.physical_rows == 1 && lanes.size() > 1u && lanes.size() <= 32u &&
            lanes.front().shared_dispatch_hidden_rows_fp32 != nullptr &&
            lanes.front().shared_dispatch_controls_device != nullptr &&
            moeOverlayWirePolicyUsesSharedSingleRowHidden(rocmMappedLanePrefillWirePolicy(lanes.front())) &&
            std::all_of(lanes.begin(), lanes.end(), [&](const auto &lane) {
                return lane.shared_dispatch_hidden_rows_fp32 ==
                           lanes.front().shared_dispatch_hidden_rows_fp32 &&
                       lane.shared_dispatch_controls_device != nullptr &&
                       lane.shared_dispatch_consumer_count == lanes.size() &&
                       rocmMappedLanePrefillWirePolicy(lane) ==
                           rocmMappedLanePrefillWirePolicy(lanes.front());
            });

        for (std::size_t lane_idx = 0u; lane_idx < lanes.size(); ++lane_idx)
        {
            const auto &lane = lanes[lane_idx];
            const auto payload = lane.dispatchPayload(params.physical_rows);
            if (!payload.valid())
                return false;

            const auto pub_res = TransferEngine::instance().bindMappedTimelineKernelPublish64(
                *lane.mapped_region, lane.dispatch_signal_offsets[bank], timeline, device);
            MoEOverlayActivationTimelinePublishDeviceBinding publish{
                .signal = pub_res.deviceSignal(),
                .value = pub_res.value(),
            };
            if (!publish.valid())
                return false;

            MoEOverlayActivationTimelineWaitDeviceBinding admission_wait{};
            bool wait_stage0 = false;
            if (params.stage_ordinal == 0u)
            {
                const auto wait_res = TransferEngine::instance().bindMappedTimelineKernelWait64(
                    *lane.mapped_region, lane.admission_signal_offset,
                    kMoEOverlayActivationAdmissionTimeline, device);
                admission_wait = {
                    .signal = wait_res.deviceSignal(),
                    .value = wait_res.value(),
                };
                if (!admission_wait.valid())
                    return false;
                wait_stage0 = true;

                if (lane.original_invocations.deviceOwned())
                {
                    stage0_begins.push_back(MoEOverlayOriginalNativeBeginLaunch{
                        .original_invocations = lane.original_invocations,
                        .control = lane.control_device,
                        .grant = lane.grant_device,
                        .physical_rows = params.physical_rows,
                        .retained_stage_count = lane.retained_stage_count,
                    });
                }
            }

            MoEOverlayJointRouteTarget joint{};
            if (lane_idx < params.joint_route_targets.size())
                joint = params.joint_route_targets[lane_idx];

            auto pkt_view = payload.packet;
            auto hidden_layout = payload.selection.layout;
            bool shared_group = params.transaction
                ? params.transaction->lanePublishesSharedDispatchPayload(lane_idx)
                : payload.requiresBulkPublication();
            std::uint32_t shared_target_count = (params.transaction && shared_group)
                ? static_cast<std::uint32_t>(params.transaction->sharedDispatchPayloadLaneCount(lane_idx))
                : 0u;
            if (!payload.selection.usesSharedPhysicalRows() && single_row_shared_hidden)
            {
                // Paired GPU followers (`CUDA:0..1`) read `shared_dispatch_hidden_rows_fp32` on M=1
                // whenever `moeOverlayWirePolicyUsesSharedSingleRowHidden` is active; write it ONCE
                // via lane 0 matching `RetainedCUDAMappedGroupedVerifierHCFFNStage`.
                pkt_view.hidden_rows_fp32 = lane.shared_dispatch_hidden_rows_fp32;
                hidden_layout = MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows;
                shared_group = (lane_idx == 0u);
                shared_target_count = shared_group ? lane.shared_dispatch_consumer_count : 0u;
            }
            MoEOverlayActivationDispatchPackLaunch pack{
                .hidden_rows_fp32 = static_cast<const float *>(params.hidden->gpu_data_ptr()),
                .route_expert_ids_fp32 = static_cast<const float *>(params.routing_indices->gpu_data_ptr()),
                .route_weights = static_cast<const float *>(params.routing_weights->gpu_data_ptr()),
                .placement = params.placement,
                .joint_route_target = joint,
                .active_row_count_device = params.active_row_count_device,
                .packet = pkt_view,
                .hidden_payload_layout = hidden_layout,
                .control = lane.control_device,
                .grant = lane.grant_device,
                .target_participant_id = lane.target_participant_id,
                .original_invocations = lane.original_invocations,
                .retained_stage_count = lane.retained_stage_count,
                .physical_rows = params.physical_rows,
                .stage_ordinal = params.stage_ordinal,
                .model_layer_index = params.model_layer_index,
                .shared_row_controls = (shared_group && shared_target_count > 0u) ? lane.shared_dispatch_controls_device : nullptr,
                .shared_row_target_count = shared_target_count,
                .shared_row_writer = shared_group,
                .prefill_wire_policy = rocmMappedLanePrefillWirePolicy(lane),
            };
            batch_lanes.push_back(rocm_rfg::MappedOverlayDispatchBatchLane{
                .pack = pack,
                .publish = publish,
                .stage0_admission_wait = admission_wait,
                .wait_stage0_admission = wait_stage0,
            });
        }

        if (!uploadROCmMappedPersistentArray(
                batch_lanes, device, stream, "rocm_mapped_dispatch_batch_lanes", &lanes_storage_))
            return false;

        if (!stage0_begins.empty())
        {
            if (!uploadROCmMappedPersistentArray(
                    stage0_begins, device, stream, "rocm_mapped_stage0_begin_lanes", &stage0_begin_storage_))
                return false;
            stage0_begin_count_ = static_cast<std::uint32_t>(stage0_begins.size());
        }
        else
        {
            stage0_begin_storage_.reset();
            stage0_begin_count_ = 0u;
        }

        std::uint32_t *routes_ready_flag = enable_co_resident_overlap ? (barrier_base + 120u) : nullptr;
        auto adm = rocm_rfg::prepareROCmMappedOverlayDispatchPackBatch(
            device,
            static_cast<const rocm_rfg::MappedOverlayDispatchBatchLane *>(lanes_storage_->deviceData()),
            static_cast<std::uint32_t>(batch_lanes.size()),
            static_cast<std::uint32_t>(params.physical_rows),
            barrier_base,
            workspace->id(),
            routes_ready_flag,
            enable_co_resident_overlap);

        barrier_slot_.reset();
        bool supports_inline_prefill = !params.lanes.empty();
        for (const auto &lane : params.lanes)
        {
            const auto policy = rocmMappedLanePrefillWirePolicy(lane);
            if (policy != MoEOverlayActivationPrefillWirePolicy::FP32Canonical &&
                policy != MoEOverlayActivationPrefillWirePolicy::ExactQ8DispatchOnly &&
                policy != MoEOverlayActivationPrefillWirePolicy::ExactQ8DispatchAllRoles)
                supports_inline_prefill = false;
        }
        barrier_lease_ = std::move(barrier_lease);
        routes_ready_flag_ = routes_ready_flag;
        supports_inline_prefill_ = supports_inline_prefill;
        admission_.emplace(std::move(adm));
        return true;
    }

    void validate(void *stream) const
    {
        if (!admission_ || !lanes_storage_ || !lanes_storage_->requireInput(stream))
            throw std::logic_error("ROCmMappedDispatchBatchRunner lane storage invalid");
        if (stage0_begin_storage_ && !stage0_begin_storage_->requireInput(stream))
            throw std::logic_error("ROCmMappedDispatchBatchRunner Stage-0 begin storage invalid");
    }

    const rocm_rfg::MappedOverlayDispatchBatchLane *lanesDevice() const noexcept
    {
        return lanes_storage_
                   ? static_cast<const rocm_rfg::MappedOverlayDispatchBatchLane *>(lanes_storage_->deviceData())
                   : nullptr;
    }

    std::uint32_t laneCount() const noexcept
    {
        return admission_ ? admission_->lane_count : 0u;
    }

    bool hasStage0Begin() const noexcept
    {
        return stage0_begin_storage_ != nullptr;
    }

    bool supportsInlinePrefillDispatch() const noexcept
    {
        return supports_inline_prefill_;
    }

    void launchStage0BeginOnly(DeviceId device, void *stream) const
    {
        if (!admission_)
            throw std::logic_error("ROCmMappedDispatchBatchRunner launched without admission");
        if (stage0_begin_storage_ && stage0_begin_count_ > 0u)
        {
            if (!rocm_rfg::launchROCmMappedOverlayBeginOriginalInvocationBatch(
                    static_cast<const MoEOverlayOriginalNativeBeginLaunch *>(stage0_begin_storage_->deviceData()),
                    stage0_begin_count_, device.ordinal, stream))
            {
                throw std::runtime_error("ROCmMappedOverlayBeginOriginalInvocationBatch launch failed");
            }
        }
    }

    std::uint32_t *routesReadyFlag() const noexcept
    {
        return routes_ready_flag_;
    }

    void launchDispatchOnly(void *stream, std::uint64_t workspace_id) const
    {
        if (!admission_)
            throw std::logic_error("ROCmMappedDispatchBatchRunner launched without admission");
        rocm_rfg::launchROCmMappedOverlayDispatchPackBatch(*admission_, stream, workspace_id);
    }

    void launch(DeviceId device, void *stream, std::uint64_t workspace_id) const
    {
        if (!admission_)
            throw std::logic_error("ROCmMappedDispatchBatchRunner launched without admission");
        launchStage0BeginOnly(device, stream);
        rocm_rfg::launchROCmMappedOverlayDispatchPackBatch(*admission_, stream, workspace_id);
    }

    void reset()
    {
        admission_.reset();
        barrier_lease_.reset();
        barrier_slot_.reset();
        stage0_begin_count_ = 0u;
        routes_ready_flag_ = nullptr;
        supports_inline_prefill_ = false;
    }

    std::uint64_t signature() const noexcept
    {
        if (!admission_) return 0u;
        return (static_cast<std::uint64_t>(admission_->lane_count) << 32u) ^
               static_cast<std::uint64_t>(stage0_begin_count_) ^
               static_cast<std::uint64_t>(admission_->co_resident_launch ? 0x9e3779b9u : 0u) ^
               reinterpret_cast<std::uintptr_t>(admission_->lanes);
    }

    std::shared_ptr<PersistentWorkspaceSlotLease> barrier_slot_;
    std::shared_ptr<const WorkspaceBufferLease> barrier_lease_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> lanes_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> stage0_begin_storage_;
    std::uint32_t stage0_begin_count_ = 0u;
    std::uint32_t *routes_ready_flag_ = nullptr;
    bool supports_inline_prefill_ = false;
    std::optional<rocm_rfg::MappedOverlayDispatchBatchAdmission> admission_;
};

/** @brief Persistent cooperative per-layer ROCm Mapped Continuation Prefill (M=2..512) Region-1 stage. */
class ROCmMappedRetainedPrefillHCFFNStage final : public IComputeStage, public IWorkspaceConsumer, public IPrefillHCPrefixStage
{
public:
    explicit ROCmMappedRetainedPrefillHCFFNStage(ROCmMappedPrefillHCFFNDeclaration decl)
        : IComputeStage(decl.device), decl_(std::move(decl))
    {
        if (!device().is_rocm() || decl_.rows <= 1 || decl_.hidden <= 0 ||
            decl_.routed_intermediate <= 0 || decl_.top_k <= 0 ||
            !decl_.runtime || !decl_.route_partials_tensor || !decl_.shared.output)
        {
            throw std::invalid_argument("ROCmMappedRetainedPrefillHCFFNStage invalid declaration");
        }
        hc_prefix_desc_.emplace(PrefillHCPrefixDescriptor{
            .site_kind = PrefillSPHCSiteKind::HCFFN,
            .device = decl_.device,
            .row_capacity = decl_.rows,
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
        return !admission_.has_value() && !skip_hc_prefix_ &&
               (decl_.hidden > 0) && ((decl_.hidden % 32) == 0) &&
               (decl_.low_rank > 0) &&
               (decl_.read.output.tensor != nullptr);
    }

    void enableSkipHCPrefix() override
    {
        if (admission_)
            throw std::logic_error("ROCmMappedRetainedPrefillHCFFNStage cannot enable skip_hc_prefix after capture admission");
        if (skip_hc_prefix_)
            return;
        skip_hc_prefix_ = true;
        rebuildPorts();
    }

    ~ROCmMappedRetainedPrefillHCFFNStage() override
    {
        rocm_rfg::destroyROCmMappedOverlayCoResidentOverlap(overlap_handles_);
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
    bool isGraphCapturable() const override { return admission_.has_value(); }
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
        const std::size_t bytes = prefill_hc_ffn::retainedROCmPrefillHCFFNScratchBytes(
            decl_.rows, decl_.hidden, decl_.low_rank, decl_.router.num_experts,
            decl_.top_k, decl_.routed_intermediate, decl_.shared.intermediate,
            deviceMoEWeightFormatIsFloating(decl_.routed_weight_format));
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
        if (admission_ && workspace_ != workspace)
            throw std::logic_error("ROCmMappedRetainedPrefillHCFFNStage workspace changed while captured");
        workspace_ = workspace;
    }
    void unbindWorkspace() override
    {
        if (admission_)
            throw std::logic_error("ROCmMappedRetainedPrefillHCFFNStage must retire before workspace unbind");
        workspace_ = nullptr;
    }
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        if (!ctx || ctx->deviceId() != device() || !workspace_ ||
            workspace_->device() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            isGraphCaptureActive())
            throw std::logic_error("ROCmMappedRetainedPrefillHCFFNStage requires cold preparation on exact ROCm stream");

        if (decl_.ticket_publish && decl_.ticket_publish->ticket_storage)
        {
            std::string publication_error;
            if (!decl_.ticket_publish->ticket_storage->armCapturedPublication(&publication_error))
                throw std::runtime_error(
                    "ROCmMappedRetainedPrefillHCFFNStage failed to arm captured ticket publication: " +
                    publication_error);
        }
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

        const std::size_t scratch_bytes = prefill_hc_ffn::retainedROCmPrefillHCFFNScratchBytes(
            decl_.rows, decl_.hidden, decl_.low_rank, decl_.router.num_experts,
            decl_.top_k, decl_.routed_intermediate, decl_.shared.intermediate,
            deviceMoEWeightFormatIsFloating(decl_.routed_weight_format));
        scratch_ = workspace_->retainBuffer(kPrefillHCFFNScratchBank, 0, scratch_bytes);
        if (!scratch_ || !scratch_->data())
            throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage failed to retain scratch bank");
        auto *hip_stream = static_cast<hipStream_t>(stream);
        if (hipMemsetAsync(scratch_->data(), 0, kPrefillHCFFNBarrierInitBytes, hip_stream) != hipSuccess)
            throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage failed to zero barrier counters");

        auto requireWeightPtr = [&](const TensorBase *t) -> const void * {
            if (!t || !t->gpu_data_ptr())
                throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage weight must be device-resident");
            return t->gpu_data_ptr();
        };

        const int H = decl_.hidden;
        const int Fr = decl_.routed_intermediate;

        prefill_hc_ffn::PrefillHCFFNInvocation inv{};
        inv.row_capacity = decl_.rows;
        inv.live_rows = resolvePrefillHCFFNLiveRowsPtr(
            decl_.hc_rows.liveRows, decl_.router.active_row_count_device, device());
        inv.hidden = H;
        inv.low_rank = decl_.low_rank;
        inv.num_experts = decl_.router.num_experts;
        inv.top_k = decl_.top_k;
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
                throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage failed to export hc_injection");
            inv.hc_injection_out = static_cast<float *>(decl_.injection->C->gpu_data_ptr());
        }
        if (!exportPrefillHCFFNMatrixOperand(
                decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref),
                decl_.low_rank, 4 * H, true, inv.hc_down))
            throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage failed to export hc_down");
        inv.hc_raw_down_out = static_cast<float *>(decl_.hc_down.C->gpu_data_ptr());
        inv.hc_activated_down_out = static_cast<float *>(
            decl_.hc_activation
                ? decl_.hc_activation->output.tensor->gpu_data_ptr()
                : (decl_.hc_up.hc_residual_down ? decl_.hc_up.hc_residual_down->activated->gpu_data_ptr()
                                                : decl_.hc_down.C->gpu_data_ptr()));
        if (!exportPrefillHCFFNMatrixOperand(
                decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref),
                4 * H, decl_.low_rank, true, inv.hc_up))
            throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage failed to export hc_up");
        inv.hc_up_two_term = decl_.hc_up.hc_residual_down.has_value() &&
            (inv.hc_up.encoding == prefill_hc_ffn::WeightEncoding::NativeQuantised);
        inv.hc_read_logits_out = static_cast<float *>(decl_.hc_up.C->gpu_data_ptr());
        inv.hc_mixed_out = static_cast<float *>(decl_.read.output.tensor->gpu_data_ptr());

        const auto rtype = decl_.router.gate_weights->native_type();
        if (rtype == TensorType::FP32) inv.router_weights.encoding = prefill_hc_ffn::WeightEncoding::FP32;
        else if (rtype == TensorType::FP16) inv.router_weights.encoding = prefill_hc_ffn::WeightEncoding::FP16;
        else if (rtype == TensorType::BF16) inv.router_weights.encoding = prefill_hc_ffn::WeightEncoding::BF16;
        else throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage unsupported router weight dtype");
        inv.router_weights.floating_weights = requireWeightPtr(decl_.router.gate_weights);
        inv.router_weights.n = decl_.router.num_experts;
        inv.router_weights.k = H;
        inv.hc_mixed_internal_fp16 = false;
        inv.routing_indices_out = static_cast<float *>(decl_.router.output_indices->gpu_data_ptr());
        inv.routing_weights_out = static_cast<float *>(decl_.router.output_weights->gpu_data_ptr());

        if (!exportPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_gate),
                decl_.shared.intermediate, H, true, inv.shared_gate) ||
            !exportPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_up),
                decl_.shared.intermediate, H, true, inv.shared_up) ||
            !exportPrefillHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_down),
                H, decl_.shared.intermediate, true, inv.shared_down))
            throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage failed to export shared expert operands");
        inv.routed_weight_format = decl_.routed_weight_format;
        inv.shared_gate_inp = nullptr;
        inv.shared_output = static_cast<float *>(decl_.shared.output->gpu_data_ptr());

        inv.runtime_layer = decl_.runtime->deviceLayerState(decl_.layer);
        if (!inv.runtime_layer)
            throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage missing device runtime layer state");
        inv.record_prefill_demand = decl_.record_prefill_demand;
        inv.routed_gate_up_codebook_mask = decl_.routed_gate_up_codebook_mask;
        inv.routed_down_codebook_mask = decl_.routed_down_codebook_mask;

        inv.route_partials = static_cast<float *>(decl_.route_partials_tensor->gpu_data_ptr());
        inv.routed_out = nullptr;
        inv.route_partials_internal_fp16 = false;
        inv.combined_out = nullptr;

        inv.mapped_route_slots_mode = true;
        inv.route_partials_unweighted = decl_.route_partials_unweighted;
        inv.mapped_intermediate_shard_runtime = decl_.intermediate_shard_runtime;

        // Zero-node inline early CPU dispatch ticket publication (ROCm + CPU).
        if (decl_.ticket_publish && decl_.ticket_publish->ticket_storage)
        {
            const auto aliases = decl_.ticket_publish->ticket_storage->capturedDeviceAliases();
            if (!aliases.valid())
                throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage ticket device aliases unavailable");
            inv.mapped_ticket_publish = rocm::mapped_overlay_device::MappedTicketPublishDeviceArgs{
                .logical_row_count_dst = aliases.logical_row_count,
                .logical_row_count_src = decl_.ticket_publish->active_row_count_device
                                             ? decl_.ticket_publish->active_row_count_device
                                             : inv.live_rows,
                .residency_epoch_dst = aliases.residency_epoch,
                .residency_epoch_src = aliases.captured_request_epoch,
                .routing_indices_dst = aliases.routing_indices,
                .routing_indices_src = inv.routing_indices_out,
                .routing_weights_dst = aliases.routing_weights,
                .routing_weights_src = inv.routing_weights_out,
                .hidden_rows_dst = aliases.hidden_rows,
                .hidden_rows_src = inv.hc_mixed_out,
                .publication_signal_dst = aliases.publication_signal,
                .bucket_rows = decl_.ticket_publish->bucket_rows,
                .top_k = decl_.ticket_publish->top_k,
                .d_model = decl_.ticket_publish->d_model,
            };
            const bool allow_ticket_exact_q8 =
                (!deviceMoEWeightFormatIsFloating(decl_.routed_weight_format) &&
                 decl_.routed_gate_up_codebook_mask != 0u &&
                 decl_.routed_down_codebook_mask != 0u &&
                 (decl_.ticket_publish->d_model & 31) == 0 &&
                 decl_.ticket_publish->bucket_rows > 1);
            inv.mapped_ticket_wire_encoding_dst =
                allow_ticket_exact_q8 ? aliases.hidden_wire_encoding : nullptr;
        }

        // Optional 1-kernel O(1)-in-lanes ROCm -> CPU/CUDA dispatch pack batch.
        // Run with the full 56-CU cooperative grid rather than a 10-CU co-resident
        // slice: rocprofv3 proved 10-CU DispatchPackBatch (v=140, 1 CTA/CU) scales
        // linearly down by ~10x (379 us -> 3,788 us) and starves PrefillHCFFN by 18%.
        if (decl_.dispatch_pack_batch)
        {
            const bool enable_overlap = false;
            if (!dispatch_batch_.prepare(device(), *decl_.dispatch_pack_batch, workspace_, stream, enable_overlap))
                throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage dispatch pack batch preparation failed");
            if (dispatch_batch_.supportsInlinePrefillDispatch() &&
                decl_.dispatch_pack_batch->stage_ordinal > 0u &&
                !dispatch_batch_.hasStage0Begin() &&
                dispatch_batch_.laneCount() > 0u)
            {
                // Inline FP32 dispatch pack directly inside the full 56-CU PrefillHCFFN
                // megakernel right after Phase 4b Top-K on stages >= 1 (Stage 0 runs
                // DispatchPackBatch for one-time grant acquisition): wakes CPU:1/remote
                // peers BEFORE GPU Shared Down + 469 GPU Routed Experts with zero CUs
                // stolen and deletes 47 trailing DispatchPackBatch HIP graph nodes.
                inv.dispatch_batch_lanes = dispatch_batch_.lanesDevice();
                inv.dispatch_batch_lane_count = dispatch_batch_.laneCount();
            }
            else if (enable_overlap)
            {
                inv.routes_ready_flag = dispatch_batch_.routesReadyFlag();
                if (!overlap_handles_.valid())
                    overlap_handles_ = rocm_rfg::createROCmMappedOverlayCoResidentOverlap(device().ordinal);
            }
        }

        inv.scratch = scratch_->data();
        inv.scratch_bytes = scratch_bytes;

        prefill_hc_ffn::PrefillHCFFNAdmission adm{};
        const hipError_t st = prefill_hc_ffn::prepareROCmRetainedPrefillHCFFN(inv, device().ordinal, adm);
        if (st != hipSuccess)
            throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage kernel admission failed: " +
                std::string(hipGetErrorString(st)));

        prepared_stream_ = stream;
        workspace_id_ = workspace_->id();
        admission_ = adm;
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ctx || ctx->deviceId() != device() || !admission_)
            throw std::logic_error("ROCmMappedRetainedPrefillHCFFNStage executed without valid admission");
        const auto execution = gpuExecution();
        validateStorage(execution.nativeStream());
        for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
        for (auto *w : weights_) execution.requirePreparedInput(w);
        for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);

        const bool inline_dispatch =
            (decl_.dispatch_pack_batch &&
             admission_->invocation.dispatch_batch_lanes != nullptr &&
             admission_->invocation.dispatch_batch_lane_count > 0u);
        if (inline_dispatch)
        {
            dispatch_batch_.launchStage0BeginOnly(device(), execution.nativeStream());
            const hipError_t st = prefill_hc_ffn::launchROCmRetainedPrefillHCFFN(
                *admission_, static_cast<hipStream_t>(execution.nativeStream()));
            if (st != hipSuccess)
                throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage launch failed: " +
                    std::string(hipGetErrorString(st)));
        }
        else if (decl_.dispatch_pack_batch && overlap_handles_.valid() &&
            admission_->invocation.routes_ready_flag != nullptr)
        {
            dispatch_batch_.launchStage0BeginOnly(device(), execution.nativeStream());
            rocm_rfg::forkROCmMappedOverlayCoResidentOverlap(overlap_handles_, execution.nativeStream());
            const hipError_t st = prefill_hc_ffn::launchROCmRetainedPrefillHCFFN(
                *admission_, static_cast<hipStream_t>(execution.nativeStream()));
            if (st != hipSuccess)
                throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage launch failed: " +
                    std::string(hipGetErrorString(st)));
            dispatch_batch_.launchDispatchOnly(overlap_handles_.overlap_stream, workspace_id_);
            rocm_rfg::joinROCmMappedOverlayCoResidentOverlap(overlap_handles_, execution.nativeStream());
        }
        else
        {
            const hipError_t st = prefill_hc_ffn::launchROCmRetainedPrefillHCFFN(
                *admission_, static_cast<hipStream_t>(execution.nativeStream()));
            if (st != hipSuccess)
                throw std::runtime_error("ROCmMappedRetainedPrefillHCFFNStage launch failed: " +
                    std::string(hipGetErrorString(st)));
            if (decl_.dispatch_pack_batch)
                dispatch_batch_.launch(device(), execution.nativeStream(), workspace_id_);
        }

        for (const auto &out : outputs_) execution.publish(out.tensor);
        PerfStatsCollector::addCounter("qfn_prefill_megakernel",
            "rocm_mapped_retained_prefill_hc_ffn_launched", 1.0,
            "graph_capture", device().toString(),
            {{"layer", std::to_string(decl_.layer)},
             {"inline_cpu_ticket", admission_->invocation.mapped_ticket_publish.valid() ? "1" : "0"},
             {"dispatch_batch", decl_.dispatch_pack_batch ? "1" : "0"},
             {"general_codebooks", admission_->general_codebooks ? "1" : "0"}});
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x4d41505045445046ull;
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        mix(decl_.base_signature);
        mix(static_cast<std::uint64_t>(decl_.layer));
        mix(static_cast<std::uint64_t>(decl_.rows));
        mix(static_cast<std::uint64_t>(decl_.route_partials_unweighted));
        mix(static_cast<std::uint64_t>(decl_.intermediate_shard_runtime));
        mix(static_cast<std::uint64_t>(decl_.ticket_publish.has_value()));
        mix(static_cast<std::uint64_t>(decl_.dispatch_pack_batch.has_value()));
        mix(static_cast<std::uint64_t>(skip_hc_prefix_));
        mix(dispatch_batch_.signature());
        if (admission_)
        {
            mix(reinterpret_cast<std::uintptr_t>(admission_->function));
            mix(admission_->grid);
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
            mix(workspace_id_);
        }
        return h ? h : 1u;
    }

    void invalidateKernelDynamicState() override
    {
        admission_.reset();
        dispatch_batch_.reset();
        rocm_rfg::destroyROCmMappedOverlayCoResidentOverlap(overlap_handles_);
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
        info.addScalarInt("rocm_mapped_retained_prefill_hc_ffn", 1);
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
        if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
            prepared_stream_ != stream || !scratch_ ||
            scratch_->data() != admission_->invocation.scratch)
            throw std::logic_error("ROCmMappedRetainedPrefillHCFFNStage workspace/stream identity changed");
        if (decl_.runtime->deviceLayerState(decl_.layer) != admission_->invocation.runtime_layer)
            throw std::logic_error("ROCmMappedRetainedPrefillHCFFNStage runtime layer storage changed");
        if (decl_.dispatch_pack_batch)
            dispatch_batch_.validate(stream);
        for (const auto &in : inputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.bytes);
        for (const auto &out : outputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.bytes);
    }

    bool detectIq4NlHCFast() const noexcept
    {
        if (!decl_.hc_up.hc_residual_down ||
            deviceMoEWeightFormatIsFloating(decl_.routed_weight_format) ||
            !decl_.hc_down.prepared_store || !decl_.hc_down.prepared_ref ||
            !decl_.hc_up.prepared_store || !decl_.hc_up.prepared_ref ||
            !decl_.shared.prepared_store || !decl_.shared.prepared_ref_gate ||
            !decl_.shared.prepared_ref_up || !decl_.shared.prepared_ref_down)
            return false;
        const int H = decl_.hidden;
        prefill_hc_ffn::MatrixOperand hc_dn{}, hc_up{}, sh_g{}, sh_u{}, sh_d{};
        if (!exportPrefillHCFFNMatrixOperand(decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref), decl_.low_rank, 4 * H, false, hc_dn) ||
            !exportPrefillHCFFNMatrixOperand(decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref), 4 * H, decl_.low_rank, false, hc_up) ||
            !exportPrefillHCFFNMatrixOperand(decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_gate), decl_.shared.intermediate, H, false, sh_g) ||
            !exportPrefillHCFFNMatrixOperand(decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_up), decl_.shared.intermediate, H, false, sh_u) ||
            !exportPrefillHCFFNMatrixOperand(decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_down), H, decl_.shared.intermediate, false, sh_d))
            return false;
        bool inj_q = false;
        std::uint8_t inj_cb = 0u;
        if (decl_.injection && decl_.injection->prepared_store && decl_.injection->prepared_ref)
        {
            prefill_hc_ffn::MatrixOperand inj{};
            if (exportPrefillHCFFNMatrixOperand(decl_.injection->prepared_store->gemmKernel(*decl_.injection->prepared_ref), 4, 4 * H, true, inj) &&
                inj.encoding == prefill_hc_ffn::WeightEncoding::NativeQuantised)
            {
                inj_q = true;
                inj_cb = inj.quantised.codebook_id;
            }
        }
        const auto shard = prefill_hc_ffn::selectPrefillHCFFNCodebookShard(
            hc_dn.quantised.codebook_id,
            hc_up.quantised.codebook_id,
            sh_g.quantised.codebook_id,
            sh_u.quantised.codebook_id,
            sh_d.quantised.codebook_id,
            decl_.routed_gate_up_codebook_mask,
            decl_.routed_down_codebook_mask,
            inj_q,
            false,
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

        auto addInput = [&](TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("ROCmMappedRetainedPrefillHCFFNStage input must be FP32");
            if (std::none_of(inputs_.begin(), inputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                inputs_.push_back({t, id, elems * sizeof(float), {}});
        };
        auto addOutput = [&](TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("ROCmMappedRetainedPrefillHCFFNStage output must be FP32");
            if (std::none_of(outputs_.begin(), outputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                outputs_.push_back({t, id, elems * sizeof(float), {}});
        };

        const std::size_t uM = static_cast<std::size_t>(decl_.rows);
        const std::size_t uH = static_cast<std::size_t>(decl_.hidden);
        const std::size_t uR = static_cast<std::size_t>(decl_.low_rank);
        const std::size_t uK = static_cast<std::size_t>(decl_.top_k);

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
        addOutput(decl_.route_partials_tensor, decl_.route_partials_buffer_id, uM * uK * uH);
        addOutput(decl_.shared.output, decl_.shared.output_buffer_id, uM * uH);
        weights_.push_back(decl_.router.gate_weights);
    }

    ROCmMappedPrefillHCFFNDeclaration decl_;
    std::optional<PrefillHCPrefixDescriptor> hc_prefix_desc_;
    bool skip_hc_prefix_ = false;
    std::vector<Port> inputs_;
    std::vector<Port> outputs_;
    std::vector<TensorBase *> weights_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::shared_ptr<const WorkspaceBufferLease> scratch_;
    ROCmMappedDispatchBatchRunner dispatch_batch_;
    rocm_rfg::MappedOverlayCoResidentOverlapHandles overlap_handles_{};
    void *prepared_stream_ = nullptr;
    std::uint64_t workspace_id_ = 0;
    std::optional<prefill_hc_ffn::PrefillHCFFNAdmission> admission_;
};

#endif // HAVE_ROCM
