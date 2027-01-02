/**
 * @file MoEIntermediateShardCUDAPrefillCpuHandoverStage.inc
 * @brief Outbound hand-over of one DeepSeek-V4 layer to the CPU expert services, in one work node.
 *
 * Included inside `MoEIntermediateShardPipeline.cpp` (within `namespace llaminar2`) behind
 * `MoEIntermediateShardCUDAMappedOverlayStage.inc`, whose timeline and upload helpers it uses.
 *
 * The stage replaces the remote activation packet and the colocated ticket. It keeps both original stages as
 * owners of their contracts: they validate the lanes and the ticket, name the arena inputs, and rearm the
 * ticket before every replay. They record nothing any more. In prefill the launch is sized by the layer's
 * existing grid control, so the hand-over adds no control node. Decode rows are all live and need none.
 */

#ifdef HAVE_CUDA

namespace cuda_prefill_handover = cuda_moe_packet;

class CUDAPrefillCpuHandoverStage final : public IComputeStage, public ICUDANativeArrivalCaptureStage
{
public:
    using GridControl = deepseek4::cuda::DenseTPPrefillGridControl;

    /**
     * @brief The remote lanes of a replaced packet publisher, with that publisher as owner of their contract.
     *
     * A bucket of several rows, or of one row with several lanes, declares one batch. One row with one lane
     * declares the scalar stage instead. Both launch the same hand-over.
     */
    struct Packets
    {
        std::unique_ptr<IComputeStage> publisher{}; ///< Validates the lanes and names the inputs; records nothing.
        std::vector<MoEOverlayMappedActivationDeviceLane> lanes;
        std::vector<MoEOverlayJointRouteTarget> joint_route_targets; ///< Empty, or one entry per lane.
        MoEOverlayRoutePlacementDeviceBinding placement{};
        TensorBase *hidden = nullptr;
        TensorBase *routing_indices = nullptr;
        TensorBase *routing_weights = nullptr;
        const std::int32_t *live_rows = nullptr;
        std::int32_t physical_rows = 0;
        std::uint32_t stage_ordinal = 0u;
        std::int32_t model_layer_index = -1;

        /** @return Lanes of a batch publisher. @param p Its parameters, with the chunk's row count bound. */
        static Packets of(MoEOverlayActivationDispatchPackBatchStage::Params p)
        {
            if (!p.transaction) throw std::invalid_argument("CUDA prefill CPU hand-over requires a lane transaction");
            const auto &t = *p.transaction;
            Packets out{.lanes = t.lanes(), .joint_route_targets = p.joint_route_targets, .placement = p.placement,
                .hidden = p.hidden, .routing_indices = p.routing_indices, .routing_weights = p.routing_weights,
                .live_rows = p.active_row_count_device, .physical_rows = t.physicalRows(),
                .stage_ordinal = t.stageOrdinal(), .model_layer_index = t.modelLayerIndex()};
            out.publisher = std::make_unique<MoEOverlayActivationDispatchPackBatchStage>(std::move(p));
            return out;
        }

        /** @return The lane of a scalar publisher. @param p Its parameters, with the chunk's row count bound. */
        static Packets of(MoEOverlayActivationDispatchPackStage::Params p)
        {
            Packets out{.lanes = {p.lane}, .joint_route_targets = {p.joint_route_target}, .placement = p.placement,
                .hidden = p.hidden, .routing_indices = p.routing_indices, .routing_weights = p.routing_weights,
                .live_rows = p.active_row_count_device, .physical_rows = p.physical_rows,
                .stage_ordinal = p.stage_ordinal, .model_layer_index = p.model_layer_index};
            out.publisher = std::make_unique<MoEOverlayActivationDispatchPackStage>(std::move(p));
            return out;
        }
    };

    /** @brief The two replaced publishers and the layer-wide owners they share. */
    struct Declaration
    {
        MoEOverlayTicketPublishStage::Params ticket;
        Packets packets;
        MoEDomainRouteAssignmentLedger assignment; ///< Negative entries name routes that the CPU serves.
        DeviceRowRange rows;                       ///< The chunk's device-counted rows, or fixed decode rows.
        std::shared_ptr<GridControl> grid;         ///< Of a counted chunk; null for fixed rows.
    };

    explicit CUDAPrefillCpuHandoverStage(Declaration declaration)
        : IComputeStage(declaration.ticket.device_id), decl_(std::move(declaration)),
          ticket_(std::make_unique<MoEOverlayTicketPublishStage>(decl_.ticket)), packets_(decl_.packets.publisher.get())
    {
        const auto &t = decl_.ticket;
        const auto &p = decl_.packets;
        const auto slots = static_cast<std::uint64_t>(t.bucket_rows) * static_cast<std::uint64_t>(t.top_k);
        if (!device().is_cuda() || !packets_ || packets_->device() != device() || p.lanes.empty() ||
            !t.ticket_storage || t.retained_hosted_dispatch || static_cast<bool>(decl_.grid) != (decl_.rows.countOwner() != nullptr) || t.bucket_rows <= 0 ||
            decl_.rows.physicalRows() != t.bucket_rows || p.physical_rows != t.bucket_rows ||
            p.model_layer_index != t.layer_idx || t.active_row_count_device != decl_.rows.countOwner() ||
            p.live_rows != decl_.rows.countOwner() || t.hidden != p.hidden ||
            t.routing_indices != p.routing_indices || t.routing_weights != p.routing_weights ||
            slots > std::numeric_limits<std::uint32_t>::max() ||
            !decl_.assignment.validFor(static_cast<std::uint32_t>(slots)))
            throw std::invalid_argument("CUDA prefill CPU hand-over requires the rows, ticket and packet batch of one layer");
    }

    ComputeStageType type() const override { return ComputeStageType::MOE_OVERLAY_ACTIVATION_DISPATCH_PACK; }
    std::string name() const override { return "moe_overlay_prefill_cpu_handover"; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }
    /** @return The endpoint capture of this participant, as of the packet batch it replaces. */
    CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
    { return CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer; }
    StageOwnedActivationPacketRole stageOwnedActivationPacketRole() const noexcept override
    { return StageOwnedActivationPacketRole::Dispatch; }
    /** @return One mutable work definition, the third role of the layer's shared control. Fixed rows need none. */
    std::size_t cudaLiveArrivalSites() const noexcept override { return decl_.grid ? 1u : 0u; }
    bool isGraphCapturable() const override { return program_.has_value(); }
    bool supportsGraphCaptureAfterLaunchPreparation() const override
    { return ticket_->supportsGraphCaptureAfterLaunchPreparation() && packets_->supportsGraphCaptureAfterLaunchPreparation(); }
    bool supportsLazyPrefillGraphCapturePreflight() const override
    { return ticket_->supportsLazyPrefillGraphCapturePreflight() && packets_->supportsLazyPrefillGraphCapturePreflight(); }
    bool supportsPaddedPrefillGraphCapturePreflight() const override
    { return ticket_->supportsPaddedPrefillGraphCapturePreflight() && packets_->supportsPaddedPrefillGraphCapturePreflight(); }
    bool supportsPaddedPrefillRealLengthContract() const override { return true; }
    /** @return Replay too, because the CPU waits for a ticket word that must be rearmed before each launch. */
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
    { return GraphLaunchPreparationPolicy::CaptureAndReplay; }
    std::string graphCaptureReadinessDebugString() const override
    { return ticket_->graphCaptureReadinessDebugString() + " | " + packets_->graphCaptureReadinessDebugString(); }
    StageBufferContract bufferContract() const override { return packets_->bufferContract(); }
    StageBufferRequirements getBufferRequirements() const override { return packets_->getBufferRequirements(); }
    StageDumpInfo buildDumpInfoImpl() const override { return ticket_->buildDumpInfoImpl(); }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        if (!ctx || ctx->deviceId() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2u || isGraphCaptureActive())
            throw std::logic_error("CUDA prefill CPU hand-over requires its CUDA context and a cold explicit stream");
        if (!program_)
        {
            setGPUStream(stream);
            bind(stream);
        }
        validateStorage(stream);
        return ticket_->prepareGraphLaunch(ctx, stream);
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ctx || ctx->deviceId() != device() || !program_ || !isGraphCaptureActive())
            throw std::logic_error("CUDA prefill CPU hand-over records only inside its prepared capture");
        const auto execution = gpuExecution();
        auto *const stream = execution.nativeStream();
        validateStorage(stream);
        for (const auto &source : sources_) execution.requirePreparedInput(source.tensor);
        decl_.ticket.ticket_storage->ticket().header->return_logical_row_count = 0;
        const auto &packets = decl_.packets;
        if (packets.stage_ordinal == 0u)
        {
            // Once per request: rearm the lanes, then wait for the scheduler's admission. The wait stays outside
            // the resident grid, which would otherwise hold the whole device until the scheduler answers.
            if (begins_ && !cuda_return_fold_gate::launchCUDAMappedOverlayBeginOriginalInvocationBatch(device(),
                    static_cast<const MoEOverlayOriginalNativeBeginLaunch *>(begins_storage_->deviceData()), begins_, stream))
                return false;
            for (const auto &lane : packets.lanes)
                TransferEngine::instance().enqueueMappedTimelineWait64(*lane.mapped_region, lane.admission_signal_offset,
                    kMoEOverlayActivationAdmissionTimeline, device(), stream);
        }
        if (decl_.grid) decl_.grid->recordCpuHandover(stream);
        else cuda_prefill_handover::recordPrefillCpuHandover(*program_, stream);
        PerfStatsCollector::addCounter("forward_graph", "dsv4_cuda_prefill_cpu_handovers", 1.0, "graph_capture",
            device().toString(), {{"layer", std::to_string(decl_.ticket.layer_idx)},
                {"remote_lanes", std::to_string(packets.lanes.size())},
                {"rows", std::to_string(decl_.ticket.bucket_rows)}});
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x4350554841444f56ull; // "CPUHADOV"
        const auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        const auto pointer = [&](const void *v) { mix(reinterpret_cast<std::uintptr_t>(v)); };
        mix(packets_->graphCaptureVariantSignature());
        mix(decl_.grid ? decl_.grid->captureSignature(GridControl::Role::CpuHandover) : 0u);
        mix(static_cast<std::uint64_t>(decl_.ticket.top_k));
        mix(static_cast<std::uint64_t>(decl_.ticket.d_model));
        pointer(decl_.ticket.ticket_storage.get());
        pointer(decl_.assignment.participant_ids);
        pointer(decl_.rows.countOwner());
        if (program_)
        {
            const auto &a = program_->arguments;
            for (const void *v : {static_cast<const void *>(a.lanes), static_cast<const void *>(a.hidden),
                     static_cast<const void *>(a.experts), static_cast<const void *>(a.weights),
                     static_cast<const void *>(a.ticket.hidden), static_cast<const void *>(a.ticket.requestEpoch),
                     static_cast<const void *>(a.ticket.publication.signal), program_->function})
                pointer(v);
            mix(a.laneCount);
            mix(a.resident);
        }
        return h ? h : 1u;
    }

    void invalidateKernelDynamicState() override
    {
        if (decl_.grid) decl_.grid->retire(GridControl::Role::CpuHandover);
        program_.reset();
        sources_.clear();
        begins_ = 0u;
        prepared_stream_ = nullptr;
        setGPUStream(nullptr);
    }

private:
    struct Source
    {
        TensorBase *tensor;
        std::size_t bytes;
        std::shared_ptr<const CapturedDeviceStorageLease> lease;
    };

    /** @brief Build the operand image of every remote lane, as the packet batch declared it. */
    std::vector<cuda_prefill_handover::PrefillCpuHandoverLane> bindLanes(void *stream)
    {
        const auto &p = decl_.packets;
        const auto &lanes = p.lanes;
        const auto ordinal = p.stage_ordinal;
        const auto bank = moeOverlayActivationBufferIndex(ordinal);
        const auto timeline = moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(ordinal));
        std::vector<cuda_prefill_handover::PrefillCpuHandoverLane> bound;
        std::vector<MoEOverlayOriginalNativeBeginLaunch> begins;
        for (std::size_t i = 0; i < lanes.size(); ++i)
        {
            const auto &lane = lanes[i];
            const auto payload = lane.dispatchPayload(p.physical_rows);
            const auto sharesMatrix = [&](const MoEOverlayMappedActivationDeviceLane &other) {
                return other.mapped_region.get() == lane.mapped_region.get() &&
                    other.shared_dispatch_hidden_offset == lane.shared_dispatch_hidden_offset;
            };
            // The first lane of a shared activation matrix writes it. One row has no shared matrix.
            const bool writer = payload.valid() && payload.selection.usesSharedPhysicalRows() &&
                std::none_of(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(i), sharesMatrix);
            std::vector<MoEOverlaySharedDispatchTarget> members;
            if (writer)
            {
                for (std::size_t m = 0; m < lanes.size(); ++m)
                    if (sharesMatrix(lanes[m]))
                        members.push_back({lanes[m].target_participant_id, cudaOverlayJointTargetForLane(p.joint_route_targets, m)});
                if (!validateMoEOverlaySharedDispatchGroup(p.placement.expert_count, p.model_layer_index, members) ||
                    !lane.shared_dispatch_controls_device || members.size() != lane.shared_dispatch_consumer_count)
                    throw std::invalid_argument("CUDA prefill CPU hand-over lost the consumers of a shared activation matrix");
            }
            if (ordinal == 0u && !joinCUDAOverlayGrantInitialization(lane, stream))
                throw std::runtime_error("CUDA prefill CPU hand-over could not join the grant initialization");
            cuda_prefill_handover::PrefillCpuHandoverLane entry{.pack = {
                .hidden_rows_fp32 = static_cast<const float *>(p.hidden->gpu_data_ptr()),
                .route_expert_ids_fp32 = static_cast<const float *>(p.routing_indices->gpu_data_ptr()),
                .route_weights = static_cast<const float *>(p.routing_weights->gpu_data_ptr()),
                .placement = p.placement,
                .joint_route_target = cudaOverlayJointTargetForLane(p.joint_route_targets, i),
                .active_row_count_device = p.live_rows,
                .packet = payload.packet,
                .hidden_payload_layout = payload.selection.layout,
                .control = lane.control_device,
                .grant = lane.grant_device,
                .target_participant_id = lane.target_participant_id,
                .original_invocations = lane.original_invocations,
                .retained_stage_count = lane.retained_stage_count,
                .physical_rows = p.physical_rows,
                .stage_ordinal = ordinal,
                .model_layer_index = p.model_layer_index,
                .shared_row_controls = writer ? lane.shared_dispatch_controls_device : nullptr,
                .shared_row_target_count = static_cast<std::uint32_t>(members.size()),
                .shared_row_writer = writer,
                .prefill_wire_policy = cudaOverlayLanePrefillWirePolicy(lane)}};
            if (!bindCUDAOverlayTimelinePublish(lane, lane.dispatch_signal_offsets[bank], timeline, &entry.publication))
                throw std::runtime_error("CUDA prefill CPU hand-over could not bind a dispatch release");
            bound.push_back(entry);
            if (ordinal == 0u && lane.original_invocations.deviceOwned())
                begins.push_back({.original_invocations = lane.original_invocations, .control = lane.control_device,
                    .grant = lane.grant_device, .physical_rows = p.physical_rows,
                    .retained_stage_count = lane.retained_stage_count});
        }
        if (!begins.empty() && !uploadCUDAMappedOverlayArray(begins, device(), stream, &begins_storage_, "cuda_prefill_handover_begins"))
            throw std::runtime_error("CUDA prefill CPU hand-over could not upload its lane rearm");
        begins_ = static_cast<std::uint32_t>(begins.size());
        return bound;
    }

    /** @brief Retain the sources, seal the program and join the layer's grid roster. */
    void bind(void *stream)
    {
        const auto &t = decl_.ticket;
        const auto rows = static_cast<std::size_t>(t.bucket_rows);
        sources_.clear();
        for (const auto &[tensor, columns] : {std::pair{t.hidden, t.d_model}, std::pair{t.routing_indices, t.top_k},
                 std::pair{t.routing_weights, t.top_k}})
        {
            const auto bytes = rows * static_cast<std::size_t>(columns) * sizeof(float);
            sources_.push_back({tensor, bytes, TransferEngine::instance().retainCapturedDeviceStorage(*tensor, device(), bytes)});
        }
        const auto lanes = bindLanes(stream);
        if (!uploadCUDAMappedOverlayArray(lanes, device(), stream, &lanes_storage_, "cuda_prefill_handover_lanes"))
            throw std::runtime_error("CUDA prefill CPU hand-over could not upload its lanes");
        const auto alias = t.ticket_storage->capturedDeviceAliases();
        if (!alias.valid() || !alias.logical_row_count || !alias.residency_epoch || !alias.captured_request_epoch)
            throw std::runtime_error("CUDA prefill CPU hand-over requires a ticket with the request's pinned placement epoch");
        program_ = cuda_prefill_handover::preparePrefillCpuHandover(device().gpu_ordinal(), {
            .lanes = static_cast<const cuda_prefill_handover::PrefillCpuHandoverLane *>(lanes_storage_->deviceData()),
            .laneCount = static_cast<std::uint32_t>(lanes.size()),
            .ticket = {.liveRows = alias.logical_row_count, .placementEpoch = alias.residency_epoch,
                .requestEpoch = alias.captured_request_epoch, .experts = alias.routing_indices,
                .weights = alias.routing_weights, .hidden = alias.hidden_rows,
                .publication = {.signal = alias.publication_signal, .value = 1u}}, // The value awaitCapturedPublication() expects.
            .hidden = static_cast<const float *>(t.hidden->gpu_data_ptr()),
            .experts = static_cast<const float *>(t.routing_indices->gpu_data_ptr()),
            .weights = static_cast<const float *>(t.routing_weights->gpu_data_ptr()),
            .participants = decl_.assignment.participant_ids,
            .liveRows = decl_.rows.countOwner(),
            .capacity = t.bucket_rows,
            .topK = t.top_k,
            .width = t.d_model}, lanes);
        if (decl_.grid) decl_.grid->bind(*program_, stream);
        prepared_stream_ = stream;
    }

    void validateStorage(void *stream) const
    {
        if (!program_ || prepared_stream_ != stream)
            throw std::logic_error("CUDA prefill CPU hand-over stream identity changed");
        for (const auto &source : sources_)
            TransferEngine::instance().requireCapturedDeviceStorage(*source.lease, *source.tensor, device(), source.bytes);
        if (!lanes_storage_->requireInput(stream) || (begins_ && !begins_storage_->requireInput(stream)))
            throw std::logic_error("CUDA prefill CPU hand-over lost its uploaded descriptors");
    }

    Declaration decl_;
    std::unique_ptr<MoEOverlayTicketPublishStage> ticket_;
    IComputeStage *packets_; ///< decl_.packets.publisher, so it lives as long as this stage.
    std::optional<cuda_prefill_handover::PrefillCpuHandoverProgram> program_;
    std::vector<Source> sources_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> lanes_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> begins_storage_;
    std::uint32_t begins_ = 0u;
    void *prepared_stream_ = nullptr;
};

#endif
