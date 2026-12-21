/**
 * @file MoEIntermediateShardCUDAMappedOverlayStage.inc
 * @brief Shared CUDA TieredOverlay host preparation helpers and Region-2 Return+Fold+Gate stage.
 *
 * Included inside `MoEIntermediateShardPipeline.cpp` (within `namespace llaminar2`) so both
 * `CUDARetainedPrefillHCFFNStage` (Region 1) and `CUDAMappedOverlayReturnFoldGateStage`
 * (Region 2, also reusable by GroupedVerifier Lane D) share identical TransferEngine timeline
 * binding, persistent storage upload, and grant-initialization join helpers.
 */

#ifdef HAVE_CUDA

namespace cuda_mapped_overlay = cuda::mapped_overlay;
namespace cuda_return_fold_gate = cuda::mapped_overlay_return_fold_gate;

namespace
{
    template <typename T>
    bool uploadCUDAMappedOverlayArray(
        const std::vector<T> &items,
        DeviceId device,
        void *stream,
        std::shared_ptr<MoEOverlayPersistentGraphStorage> *storage,
        const char *identity)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        static_assert(sizeof(T) % sizeof(std::int32_t) == 0u);
        if (!storage || items.empty() || !device.is_cuda() || !stream)
            return false;
        const std::size_t bytes = items.size() * sizeof(T);
        const std::size_t words = bytes / sizeof(std::int32_t);
        if (!*storage)
        {
            *storage = std::make_shared<MoEOverlayPersistentGraphStorage>(
                MoEOverlayPersistentGraphStorage::Config{
                    .device = device,
                    .type = MoEOverlayGraphStorageType::Int32,
                    .shape = {words},
                    .immutable_input = true,
                    .identity = identity ? identity : "cuda_mapped_overlay_array",
                });
        }
        return (*storage)->sizeBytes() == bytes &&
               (*storage)->publishImmutableBytes(items.data(), bytes, stream);
    }

    MoEOverlayActivationPrefillWirePolicy cudaOverlayLanePrefillWirePolicy(
        const MoEOverlayMappedActivationDeviceLane &lane) noexcept
    {
        if (!lane.control_host)
            return MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
        const auto raw_policy = lane.control_host->channel.prefill_wire_policy;
        return moeOverlayActivationPrefillWirePolicyValid(raw_policy)
                   ? static_cast<MoEOverlayActivationPrefillWirePolicy>(raw_policy)
                   : MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
    }

    const MoEOverlayJointRouteTarget &cudaOverlayJointTargetForLane(
        const std::vector<MoEOverlayJointRouteTarget> &memberships,
        std::size_t lane) noexcept
    {
        static constexpr MoEOverlayJointRouteTarget kOrdinary{};
        return memberships.empty() ? kOrdinary : memberships[lane];
    }

    bool bindCUDAOverlayTimelineWait(
        const MoEOverlayMappedActivationDeviceLane &lane,
        std::size_t signal_offset,
        std::uint64_t value,
        MoEOverlayActivationTimelineWaitDeviceBinding *binding)
    {
        if (!binding || !lane.mapped_region)
            return false;
        const auto resolved = TransferEngine::instance().bindMappedTimelineKernelWait64(
            *lane.mapped_region, signal_offset, value, lane.device);
        *binding = {
            .signal = resolved.deviceSignal(),
            .value = resolved.value(),
        };
        return binding->valid();
    }

    bool bindCUDAOverlayTimelinePublish(
        const MoEOverlayMappedActivationDeviceLane &lane,
        std::size_t signal_offset,
        std::uint64_t value,
        MoEOverlayActivationTimelinePublishDeviceBinding *binding)
    {
        if (!binding || !lane.mapped_region)
            return false;
        const auto resolved = TransferEngine::instance().bindMappedTimelineKernelPublish64(
            *lane.mapped_region, signal_offset, value, lane.device);
        *binding = {
            .signal = resolved.deviceSignal(),
            .value = resolved.value(),
        };
        return binding->valid();
    }

    bool joinCUDAOverlayGrantInitialization(
        const MoEOverlayMappedActivationDeviceLane &lane,
        void *stream)
    {
        if (!lane.grant_initialization_event)
            return true;
        IBackend *const backend = getBackendFor(lane.device);
        return backend && stream &&
               backend->streamWaitEvent(stream, lane.grant_initialization_event, lane.device.gpu_ordinal());
    }
} // namespace

struct CUDAMappedOverlayAbsorbedReturnLanes
{
    std::vector<MoEOverlayMappedActivationDeviceLane> lanes;
    TensorBase *canonical_route_contributions = nullptr;
    BufferId canonical_route_contributions_buffer_id = BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS;
    std::int32_t physical_rows = 0;
    std::uint32_t stage_ordinal = 0u;
    std::int32_t model_layer_index = -1;
};

struct CUDAMappedOverlayDirectP2PBroadcast
{
    std::shared_ptr<MoEOverlayNodeLocalRouteExchange> exchange;
    bool use_fp16 = false;
};

struct CUDAMappedOverlayReturnFoldGateDeclaration
{
    DeviceId device = DeviceId::invalid();
    int layer_idx = -1;
    int row_capacity = 0;
    int top_k = 0;
    int d_model = 0;
    const std::int32_t *live_rows = nullptr;
    bool slot_publication = false; ///< Publish raw participant sums in place, never a dense output.
    std::optional<CUDAMappedOverlayAbsorbedReturnLanes> return_lanes;
    std::optional<MoECanonicalRouteReduceStage::Params> route_reduce;
    std::optional<SharedExpertGateStage::Params> shared_gate;
    std::optional<CUDAMappedOverlayDirectP2PBroadcast> direct_p2p_broadcast;
    bool fuse_peer_shared_reduce = false;
    std::string terminal_name;
};

class CUDAMappedOverlayReturnFoldGateStage final : public IComputeStage, public ICUDANativeArrivalCaptureStage
{
public:
    explicit CUDAMappedOverlayReturnFoldGateStage(CUDAMappedOverlayReturnFoldGateDeclaration decl)
        : IComputeStage(decl.device), decl_(std::move(decl))
    {
        if (!device().is_cuda() || decl_.row_capacity <= 0 || decl_.d_model <= 0)
            throw std::invalid_argument("CUDAMappedOverlayReturnFoldGate requires valid CUDA geometry");
        if (!decl_.return_lanes && !decl_.route_reduce && !decl_.shared_gate)
            throw std::invalid_argument("CUDAMappedOverlayReturnFoldGate requires at least one fused phase");

        const std::size_t uM = static_cast<std::size_t>(decl_.row_capacity);
        const std::size_t uH = static_cast<std::size_t>(decl_.d_model);
        const std::size_t uK = static_cast<std::size_t>(std::max(decl_.top_k, 1));

        auto addPort = [&](std::vector<Port> &list, TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("CUDAMappedOverlayReturnFoldGate port must be FP32");
            if (std::none_of(list.begin(), list.end(), [&](const Port &p) { return p.tensor == t; }))
                list.push_back({t, id, elems * sizeof(float), {}});
        };

        if (decl_.return_lanes)
        {
            addPort(inouts_, decl_.return_lanes->canonical_route_contributions,
                    decl_.return_lanes->canonical_route_contributions_buffer_id, uM * uK * uH);
        }
        if (decl_.route_reduce)
        {
            const auto &rr = *decl_.route_reduce;
            if (!decl_.return_lanes)
            {
                addPort(inputs_, rr.canonical_route_contributions,
                        rr.canonical_route_contributions_buffer_id, uM * uK * uH);
            }
            if (rr.routing_weights)
                addPort(inputs_, rr.routing_weights, rr.routing_weights_buffer_id, uM * uK);
            if (rr.output)
                addPort(outputs_, rr.output, rr.output_buffer_id, uM * uH);
        }
        if (decl_.shared_gate)
        {
            const auto &gt = *decl_.shared_gate;
            addPort(inputs_, gt.input, gt.input_buffer_id, uM * uH);
            addPort(inouts_, gt.shared_output, gt.output_buffer_id, uM * uH);
            if (!decl_.route_reduce && gt.routed_residual)
                addPort(inputs_, gt.routed_residual, gt.residual_buffer_id, uM * uH);
            addPort(outputs_, gt.combined_output, gt.combined_output_buffer_id, uM * uH);
            if (!gt.gate_inp || gt.gate_inp->native_type() != TensorType::FP32)
                throw std::invalid_argument("CUDAMappedOverlayReturnFoldGate gate_inp must be FP32");
            weights_.push_back(gt.gate_inp);
        }
    }

    ComputeStageType type() const override
    {
        return decl_.shared_gate ? ComputeStageType::MOE_SHARED_EXPERT_GATE
                                 : ComputeStageType::MOE_CANONICAL_ROUTE_REDUCE;
    }
    std::string name() const override { return decl_.terminal_name; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }
    bool isGraphCapturable() const override { return prepared_; }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
    bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
    bool supportsPaddedPrefillRealLengthContract() const override { return true; }
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
    {
        return GraphLaunchPreparationPolicy::CaptureOnly;
    }
    std::size_t cudaLiveArrivalSites() const noexcept override { return decl_.slot_publication && decl_.live_rows ? 1u : 0u; }
    bool isCollectiveStage() const override
    {
        return decl_.return_lanes.has_value() || decl_.direct_p2p_broadcast.has_value();
    }
    CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
    {
        return isCollectiveStage()
                   ? CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer
                   : CollectiveGraphCaptureAuthority::RuntimeBackend;
    }
    StageOwnedActivationPacketRole stageOwnedActivationPacketRole() const noexcept override
    {
        return decl_.return_lanes.has_value()
                   ? StageOwnedActivationPacketRole::Return
                   : StageOwnedActivationPacketRole::None;
    }
    CoherencePolicy coherencePolicy() const override { return CoherencePolicy::FULL; }

    StageBufferContract bufferContract() const override
    {
        StageBufferContract contract;
        for (const auto &p : inputs_) contract.addInput(p.id);
        for (const auto &p : inouts_) contract.addInOut(p.id);
        for (const auto &p : outputs_) contract.addOutput(p.id);
        for (auto *w : weights_) contract.addWeight(w);
        return contract;
    }

    StageBufferRequirements getBufferRequirements() const override
    {
        StageBufferRequirements req;
        for (std::size_t i = 0; i < inputs_.size(); ++i)
            req.addInput("in_" + std::to_string(i), inputs_[i].tensor->shape(), BufferTensorType::FP32);
        for (std::size_t i = 0; i < inouts_.size(); ++i)
        {
            req.addInput("io_in_" + std::to_string(i), inouts_[i].tensor->shape(), BufferTensorType::FP32);
            req.addOutput("io_out_" + std::to_string(i), inouts_[i].tensor->shape(), BufferTensorType::FP32);
        }
        for (std::size_t i = 0; i < outputs_.size(); ++i)
            req.addOutput("out_" + std::to_string(i), outputs_[i].tensor->shape(), BufferTensorType::FP32);
        return req;
    }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        if (!ctx || ctx->deviceId() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            isGraphCaptureActive())
            throw std::logic_error("CUDAMappedOverlayReturnFoldGate requires valid CUDA device and cold stream");
        if (prepared_)
        {
            validateStorage(stream);
            return true;
        }
        setGPUStream(stream);

        for (auto &p : inputs_)
            p.lease = TransferEngine::instance().retainCapturedDeviceStorage(*p.tensor, device(), p.bytes);
        for (auto &p : inouts_)
            p.lease = TransferEngine::instance().retainCapturedDeviceStorage(*p.tensor, device(), p.bytes);
        for (auto &p : outputs_)
            p.lease = TransferEngine::instance().retainCapturedDeviceStorage(*p.tensor, device(), p.bytes);

        cuda_return_fold_gate::MappedOverlayReturnFoldGateInvocation inv{};
        inv.row_capacity = decl_.row_capacity;
        inv.top_k = decl_.top_k;
        inv.d_model = decl_.d_model;
        inv.live_rows = decl_.live_rows;

        if (decl_.return_lanes)
        {
            const auto &rl = *decl_.return_lanes;
            if (!rl.canonical_route_contributions ||
                !rl.canonical_route_contributions->gpu_data_ptr())
                throw std::runtime_error("CUDAMappedOverlayReturnFoldGate missing return lane resources");
            const auto &lanes = rl.lanes;
            if (!lanes.empty())
            {
                const std::uint32_t bank = moeOverlayActivationBufferIndex(rl.stage_ordinal);
                const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
                    moeOverlayActivationBufferVisit(rl.stage_ordinal));
                std::vector<cuda_return_fold_gate::MappedOverlayReturnLane> host_lanes;
                host_lanes.reserve(lanes.size());
                bool retire_final = false;
                for (std::size_t li = 0u; li < lanes.size(); ++li)
                {
                    const auto &lane = lanes[li];
                    const auto payload = lane.dispatchPayload(rl.physical_rows);
                    if (!payload.valid())
                        throw std::runtime_error("CUDAMappedOverlayReturnFoldGate invalid lane payload");
                    MoEOverlayActivationTimelineWaitDeviceBinding wait{};
                    if (!bindCUDAOverlayTimelineWait(lane, lane.return_signal_offsets[bank], timeline, &wait))
                        throw std::runtime_error("CUDAMappedOverlayReturnFoldGate failed to bind return timeline wait");
                    const MoEOverlayActivationReturnConsumeLaunch pkt{
                        .dispatch = payload.packet,
                        .returned = lane.returned,
                        .control = lane.control_device,
                        .grant = lane.grant_device,
                        .canonical_route_contributions_fp32 =
                            static_cast<float *>(rl.canonical_route_contributions->gpu_data_ptr()),
                        .original_invocations = lane.original_invocations,
                        .retained_stage_count = lane.retained_stage_count,
                        .physical_rows = rl.physical_rows,
                        .stage_ordinal = rl.stage_ordinal,
                        .model_layer_index = rl.model_layer_index,
                        .prefill_wire_policy = cudaOverlayLanePrefillWirePolicy(lane),
                    };
                    if (!pkt.valid())
                        throw std::runtime_error("CUDAMappedOverlayReturnFoldGate invalid return packet descriptor");
                    if (lane.original_invocations.deviceOwned() &&
                        lane.retained_stage_count != 0u &&
                        rl.stage_ordinal + 1u == lane.retained_stage_count)
                    {
                        retire_final = true;
                    }
                    host_lanes.push_back({.packet = pkt, .wait = wait});
                }
                if (!uploadCUDAMappedOverlayArray(
                        host_lanes, device(), stream, &return_lanes_storage_, "cuda_overlay_return_lanes"))
                    throw std::runtime_error("CUDAMappedOverlayReturnFoldGate failed to upload return lanes");
                if (!lane_valid_storage_)
                {
                    lane_valid_storage_ = std::make_shared<MoEOverlayPersistentGraphStorage>(
                        MoEOverlayPersistentGraphStorage::Config{
                            .device = device(),
                            .type = MoEOverlayGraphStorageType::Int32,
                            .shape = {lanes.size()},
                            .immutable_input = false,
                            .identity = "cuda_overlay_return_lane_valid",
                        });
                }
                if (!decl_.slot_publication && decl_.route_reduce && decl_.top_k > 0 && lanes.size() <= 63u && !slot_remote_tag_storage_)
                {
                    const std::size_t tag_bytes =
                        static_cast<std::size_t>(decl_.row_capacity) * static_cast<std::size_t>(decl_.top_k);
                    const std::size_t tag_words = (tag_bytes + sizeof(std::int32_t) - 1u) / sizeof(std::int32_t);
                    slot_remote_tag_storage_ = std::make_shared<MoEOverlayPersistentGraphStorage>(
                        MoEOverlayPersistentGraphStorage::Config{
                            .device = device(),
                            .type = MoEOverlayGraphStorageType::Int32,
                            .shape = {std::max<std::size_t>(1u, tag_words)},
                            .immutable_input = false,
                            .identity = "cuda_overlay_return_slot_remote_tag",
                        });
                }
                if (!return_lanes_storage_->requireInput(stream) || !lane_valid_storage_->requireOutput(stream) ||
                    (slot_remote_tag_storage_ && !slot_remote_tag_storage_->requireOutput(stream)))
                    throw std::runtime_error("CUDAMappedOverlayReturnFoldGate return storage not ready");
                inv.return_lanes = static_cast<const cuda_return_fold_gate::MappedOverlayReturnLane *>(
                    return_lanes_storage_->deviceData());
                inv.lane_valid = static_cast<std::int32_t *>(lane_valid_storage_->deviceData());
                inv.slot_remote_tag = slot_remote_tag_storage_
                    ? static_cast<std::uint8_t *>(slot_remote_tag_storage_->deviceData())
                    : nullptr;
                inv.return_lane_count = static_cast<std::uint32_t>(lanes.size());
                inv.retire_final_stage = retire_final;
            }
        }

        if (decl_.route_reduce)
        {
            const auto &rr = *decl_.route_reduce;
            inv.has_route_fold = true;
            std::uint32_t peer_count = 0u;
            const MoENodeLocalRoutePeerDeviceBinding *peers_ptr = nullptr;
            if (rr.node_local_route_exchange)
            {
                if (!rr.node_local_route_exchange->materialized())
                    throw std::runtime_error("CUDAMappedOverlayReturnFoldGate peer route exchange not materialized");
                const auto bindings = rr.node_local_route_exchange->rootPeerBindings(device());
                if (!bindings.empty())
                {
                    if (!uploadCUDAMappedOverlayArray(
                            bindings, device(), stream, &peer_bindings_storage_, "cuda_overlay_peer_bindings") ||
                        !peer_bindings_storage_->requireInput(stream))
                        throw std::runtime_error("CUDAMappedOverlayReturnFoldGate failed to upload peer bindings");
                    peers_ptr = static_cast<const MoENodeLocalRoutePeerDeviceBinding *>(
                        peer_bindings_storage_->deviceData());
                    peer_count = static_cast<std::uint32_t>(bindings.size());
                }
            }
            if (!validation_status_storage_)
            {
                validation_status_storage_ = std::make_shared<MoEOverlayPersistentGraphStorage>(
                    MoEOverlayPersistentGraphStorage::Config{
                        .device = device(),
                        .type = MoEOverlayGraphStorageType::Int32,
                        .shape = {1u},
                        .immutable_input = false,
                        .identity = "cuda_overlay_route_validation",
                    });
            }
            if (!validation_status_storage_->requireOutput(stream))
                throw std::runtime_error("CUDAMappedOverlayReturnFoldGate validation storage not ready");

            if (decl_.slot_publication)
                inv.cohort_slot_sums = static_cast<float *>(rr.canonical_route_contributions->gpu_data_ptr());
            const bool raw_cohort =
                (rr.node_local_route_ownership == MoENodeLocalRouteOwnership::ContinuationCohort);
            inv.route_consume = MoENodeLocalRouteConsumeLaunch{
                .peers = peers_ptr,
                .peer_count = peer_count,
                .root_canonical_route_contributions =
                    static_cast<const float *>(rr.canonical_route_contributions->gpu_data_ptr()),
                .domain_assignment = rr.domain_route_assignment,
                .external_route_source = rr.external_route_source,
                .dense_output = rr.output ? static_cast<float *>(rr.output->gpu_data_ptr()) : nullptr,
                .validation_status = static_cast<std::int32_t *>(validation_status_storage_->deviceData()),
                .root_participant = rr.route_participant_id >= 0 ? rr.route_participant_id : 0,
                .physical_rows = static_cast<std::uint32_t>(rr.seq_len),
                .top_k = static_cast<std::uint32_t>(rr.top_k),
                .d_model = static_cast<std::uint32_t>(rr.d_model),
                .ownership = rr.node_local_route_ownership,
                .cohort_route_weights = raw_cohort ? rr.runtime_route_weights.weights : nullptr,
                .cohort_route_capacity = raw_cohort ? rr.runtime_route_weights.capacity : 0u,
                .gated_shared_residual = nullptr,
                .payload_precision = rr.node_local_route_precision,
            };
        }

        if (decl_.shared_gate)
        {
            const auto &gt = *decl_.shared_gate;
            if (!gt.gate_inp || !gt.gate_inp->gpu_data_ptr())
                throw std::runtime_error("CUDAMappedOverlayReturnFoldGate gate_inp must be device-resident");
            if (!gate_factors_storage_)
            {
                gate_factors_storage_ = std::make_shared<MoEOverlayPersistentGraphStorage>(
                    MoEOverlayPersistentGraphStorage::Config{
                        .device = device(),
                        .type = MoEOverlayGraphStorageType::FP32,
                        .shape = {static_cast<std::size_t>(decl_.row_capacity)},
                        .immutable_input = false,
                        .identity = "cuda_overlay_shared_gate_factors",
                    });
            }
            if (!gate_factors_storage_->requireOutput(stream))
                throw std::runtime_error("CUDAMappedOverlayReturnFoldGate gate_factors storage not ready");
            inv.has_shared_gate = true;
            inv.fuse_peer_shared_reduce = decl_.fuse_peer_shared_reduce;
            inv.normalized_input = static_cast<const float *>(gt.input->gpu_data_ptr());
            inv.shared_gate_inp = static_cast<const float *>(gt.gate_inp->gpu_data_ptr());
            inv.routed_residual = (!inv.has_route_fold && gt.routed_residual)
                ? static_cast<const float *>(gt.routed_residual->gpu_data_ptr())
                : nullptr;
            inv.shared_output = static_cast<float *>(gt.shared_output->gpu_data_ptr());
            inv.combined_output = static_cast<float *>(gt.combined_output->gpu_data_ptr());
            inv.gate_factors_scratch = static_cast<float *>(gate_factors_storage_->deviceData());
        }

        if (decl_.direct_p2p_broadcast)
        {
            const auto &db = *decl_.direct_p2p_broadcast;
            if (!decl_.shared_gate || !db.exchange || !db.exchange->materialized() ||
                !db.exchange->allPeersDirectP2PFromRoot())
            {
                throw std::runtime_error(
                    "CUDAMappedOverlayReturnFoldGate direct-P2P broadcast requires materialized bidirectional P2P exchange");
            }
            db.exchange->ensureDirectP2PMailboxInitialized(device(), stream);
            inv.fuse_direct_p2p_broadcast = true;
            inv.direct_p2p_broadcast_fp16 = db.use_fp16;
            inv.dense_pub = db.exchange->densePublicationBinding(device());
            if (!inv.dense_pub.hasDirectP2PMailbox())
            {
                throw std::runtime_error(
                    "CUDAMappedOverlayReturnFoldGate direct-P2P broadcast missing VRAM mailbox binding");
            }
        }

        if (!cuda_return_fold_gate::prepareCUDAMappedOverlayReturnFoldGate(device(), inv, 0u))
            throw std::runtime_error("CUDAMappedOverlayReturnFoldGate kernel preparation failed");
        inv_ = inv;
        prepared_stream_ = stream;
        prepared_ = true;
        validateStorage(stream);
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ctx || ctx->deviceId() != device() || !prepared_)
            throw std::logic_error("CUDAMappedOverlayReturnFoldGate executed without valid preparation");
        const auto execution = gpuExecution();
        validateStorage(execution.nativeStream());
        for (const auto &p : inputs_) execution.requirePreparedInput(p.tensor);
        for (const auto &p : inouts_) execution.requirePreparedInput(p.tensor);
        for (const auto &p : outputs_) execution.requirePreparedOutput(p.tensor);
        if (!cuda_return_fold_gate::launchCUDAMappedOverlayReturnFoldGate(
                device(), inv_, execution.nativeStream()))
            return false;
        for (const auto &p : inouts_) execution.publish(p.tensor);
        for (const auto &p : outputs_) execution.publish(p.tensor);
        PerfStatsCollector::addCounter(
            "qfn_cuda_megakernel",
            "cuda_mapped_overlay_return_fold_gate_launched",
            1.0,
            "graph_capture",
            device().toString(),
            {{"layer", std::to_string(decl_.layer_idx)},
             {"lanes", std::to_string(inv_.return_lane_count)},
             {"peers", std::to_string(inv_.has_route_fold ? inv_.route_consume.peer_count : 0u)},
             {"rows", std::to_string(decl_.row_capacity)},
             {"p2p_bcast", inv_.fuse_direct_p2p_broadcast
                               ? (inv_.direct_p2p_broadcast_fp16 ? "fp16" : "fp32")
                               : "none"}});
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x5246474d41505045ull;
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        mix(static_cast<std::uint64_t>(device().ordinal));
        mix(static_cast<std::uint64_t>(decl_.layer_idx));
        mix(static_cast<std::uint64_t>(decl_.row_capacity));
        mix(static_cast<std::uint64_t>(decl_.top_k));
        mix(static_cast<std::uint64_t>(decl_.d_model));
        mix(reinterpret_cast<std::uintptr_t>(decl_.live_rows));
        mix(static_cast<std::uint64_t>(decl_.return_lanes.has_value()));
        if (decl_.return_lanes)
            mix(static_cast<std::uint64_t>(decl_.return_lanes->lanes.size()));
        mix(decl_.slot_publication);
        mix(static_cast<std::uint64_t>(decl_.route_reduce.has_value()));
        mix(static_cast<std::uint64_t>(decl_.shared_gate.has_value()));
        mix(static_cast<std::uint64_t>(decl_.direct_p2p_broadcast.has_value()));
        if (decl_.direct_p2p_broadcast)
            mix(static_cast<std::uint64_t>(decl_.direct_p2p_broadcast->use_fp16));
        mix(static_cast<std::uint64_t>(decl_.fuse_peer_shared_reduce));
        if (decl_.route_reduce)
        {
            mix(static_cast<std::uint64_t>(decl_.route_reduce->node_local_route_precision));
            mix(static_cast<std::uint64_t>(decl_.route_reduce->node_local_route_ownership));
            mix(static_cast<std::uint64_t>(decl_.route_reduce->external_route_source));
        }
        if (prepared_)
        {
            mix(reinterpret_cast<std::uintptr_t>(inv_.cohort_slot_sums));
            mix(reinterpret_cast<std::uintptr_t>(inv_.route_consume.domain_assignment.participant_ids));
            mix(reinterpret_cast<std::uintptr_t>(inv_.route_consume.peers));
            mix(reinterpret_cast<std::uintptr_t>(inv_.route_consume.validation_status));
            mix(inv_.route_consume.root_participant); mix(inv_.route_consume.peer_count);
            mix(inv_.return_lane_count);
            mix(reinterpret_cast<std::uintptr_t>(inv_.return_lanes));
            mix(reinterpret_cast<std::uintptr_t>(inv_.slot_remote_tag));
            mix(reinterpret_cast<std::uintptr_t>(inv_.combined_output));
            mix(static_cast<std::uint64_t>(inv_.fuse_direct_p2p_broadcast));
            mix(static_cast<std::uint64_t>(inv_.direct_p2p_broadcast_fp16));
            mix(reinterpret_cast<std::uintptr_t>(inv_.dense_pub.control));
            mix(reinterpret_cast<std::uintptr_t>(inv_.dense_pub.peers));
            mix(reinterpret_cast<std::uintptr_t>(inv_.dense_pub.direct_p2p_root_mailbox));
            mix(reinterpret_cast<std::uintptr_t>(inv_.dense_pub.direct_p2p_peer_mailboxes));
            mix(reinterpret_cast<std::uintptr_t>(inv_.dense_pub.direct_p2p_root_scratch));
            mix(inv_.dense_pub.peer_count);
        }
        return h ? h : 1u;
    }

    void invalidateKernelDynamicState() override
    {
        prepared_ = false;
        prepared_stream_ = nullptr;
        inv_ = {};
        for (auto &p : inputs_) p.lease.reset();
        for (auto &p : inouts_) p.lease.reset();
        for (auto &p : outputs_) p.lease.reset();
        setGPUStream(nullptr);
    }

    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo info;
        info.addScalarInt("cuda_mapped_overlay_return_fold_gate", 1);
        info.addScalarInt("layer", decl_.layer_idx);
        if (decl_.shared_gate && decl_.shared_gate->combined_output)
        {
            info.addOutput("combined_out", decl_.shared_gate->combined_output,
                           decl_.row_capacity, decl_.d_model);
        }
        else if (decl_.route_reduce && decl_.route_reduce->output)
        {
            info.addOutput("routed_out", decl_.route_reduce->output,
                           decl_.row_capacity, decl_.d_model);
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

    void validateStorage(void *stream) const
    {
        if (!prepared_ || prepared_stream_ != stream)
            throw std::logic_error("CUDAMappedOverlayReturnFoldGate stream identity changed");
        for (const auto &p : inputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*p.lease, *p.tensor, device(), p.bytes);
        for (const auto &p : inouts_)
            TransferEngine::instance().requireCapturedDeviceStorage(*p.lease, *p.tensor, device(), p.bytes);
        for (const auto &p : outputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*p.lease, *p.tensor, device(), p.bytes);
        if (return_lanes_storage_ && !return_lanes_storage_->requireInput(stream))
            throw std::logic_error("CUDAMappedOverlayReturnFoldGate return lanes storage invalid");
        if (lane_valid_storage_ && !lane_valid_storage_->requireOutput(stream))
            throw std::logic_error("CUDAMappedOverlayReturnFoldGate lane_valid storage invalid");
        if (slot_remote_tag_storage_ && !slot_remote_tag_storage_->requireOutput(stream))
            throw std::logic_error("CUDAMappedOverlayReturnFoldGate slot_remote_tag storage invalid");
        if (peer_bindings_storage_ && !peer_bindings_storage_->requireInput(stream))
            throw std::logic_error("CUDAMappedOverlayReturnFoldGate peer bindings storage invalid");
        if (validation_status_storage_ && !validation_status_storage_->requireOutput(stream))
            throw std::logic_error("CUDAMappedOverlayReturnFoldGate validation storage invalid");
        if (gate_factors_storage_ && !gate_factors_storage_->requireOutput(stream))
            throw std::logic_error("CUDAMappedOverlayReturnFoldGate gate_factors storage invalid");
    }

    CUDAMappedOverlayReturnFoldGateDeclaration decl_;
    std::vector<Port> inputs_;
    std::vector<Port> inouts_;
    std::vector<Port> outputs_;
    std::vector<TensorBase *> weights_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> return_lanes_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> lane_valid_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> slot_remote_tag_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> peer_bindings_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> validation_status_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> gate_factors_storage_;
    cuda_return_fold_gate::MappedOverlayReturnFoldGateInvocation inv_{};
    void *prepared_stream_ = nullptr;
    bool prepared_ = false;
};

struct CUDAMappedOverlayPeerReceiveCombinedDeclaration
{
    DeviceId device = DeviceId::invalid();
    int layer_idx = -1;
    int row_capacity = 0;
    int d_model = 0;
    const std::int32_t *live_rows = nullptr;
    TensorBase *combined_output = nullptr;
    BufferId combined_output_buffer_id = BufferId::ATTN_PROJ;
    std::shared_ptr<MoEOverlayNodeLocalRouteExchange> exchange;
    bool use_fp16 = false;
    std::string terminal_name;
};

class CUDAMappedOverlayPeerReceiveCombinedStage final : public IComputeStage
{
public:
    explicit CUDAMappedOverlayPeerReceiveCombinedStage(
        CUDAMappedOverlayPeerReceiveCombinedDeclaration decl)
        : IComputeStage(decl.device), decl_(std::move(decl))
    {
        if (!device().is_cuda() || decl_.row_capacity <= 0 || decl_.d_model <= 0 ||
            !decl_.combined_output || decl_.combined_output->native_type() != TensorType::FP32 ||
            !decl_.exchange)
        {
            throw std::invalid_argument(
                "CUDAMappedOverlayPeerReceiveCombined requires valid CUDA geometry, FP32 output, and exchange");
        }
        output_bytes_ = static_cast<std::size_t>(decl_.row_capacity) *
                        static_cast<std::size_t>(decl_.d_model) * sizeof(float);
    }

    ComputeStageType type() const override { return ComputeStageType::ROOTED_COLLECTIVE; }
    std::string name() const override { return decl_.terminal_name; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }
    bool isGraphCapturable() const override { return prepared_; }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
    bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
    bool supportsPaddedPrefillRealLengthContract() const override { return true; }
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
    {
        return GraphLaunchPreparationPolicy::CaptureOnly;
    }
    bool isCollectiveStage() const override { return true; }
    CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
    {
        return CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
    }
    CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }

    StageBufferContract bufferContract() const override
    {
        StageBufferContract contract;
        contract.addOutput(decl_.combined_output_buffer_id);
        return contract;
    }

    StageBufferRequirements getBufferRequirements() const override
    {
        StageBufferRequirements req;
        req.addOutput("tensor", decl_.combined_output->shape(), BufferTensorType::FP32);
        return req;
    }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        if (!ctx || ctx->deviceId() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            isGraphCaptureActive())
            throw std::logic_error("CUDAMappedOverlayPeerReceiveCombined requires valid CUDA device and cold stream");
        if (prepared_)
        {
            validateStorage(stream);
            return true;
        }
        setGPUStream(stream);
        output_lease_ = TransferEngine::instance().retainCapturedDeviceStorage(
            *decl_.combined_output, device(), output_bytes_);
        if (!decl_.exchange->materialized() || !decl_.exchange->allPeersDirectP2PFromRoot())
        {
            throw std::runtime_error(
                "CUDAMappedOverlayPeerReceiveCombined requires materialized bidirectional P2P exchange");
        }
        decl_.exchange->ensureDirectP2PMailboxInitialized(device(), stream);
        cuda_return_fold_gate::MappedOverlayPeerReceiveCombinedInvocation inv{};
        inv.row_capacity = decl_.row_capacity;
        inv.d_model = decl_.d_model;
        inv.live_rows = decl_.live_rows;
        inv.combined_output = static_cast<float *>(decl_.combined_output->gpu_data_ptr());
        inv.dense_pub = decl_.exchange->densePublicationBinding(device());
        inv.use_fp16 = decl_.use_fp16;
        if (!inv.dense_pub.hasDirectP2PMailbox())
            throw std::runtime_error("CUDAMappedOverlayPeerReceiveCombined missing VRAM mailbox binding");
        if (!cuda_return_fold_gate::prepareCUDAMappedOverlayPeerReceiveCombined(device(), inv, 0u))
            throw std::runtime_error("CUDAMappedOverlayPeerReceiveCombined kernel preparation failed");
        inv_ = inv;
        prepared_stream_ = stream;
        prepared_ = true;
        validateStorage(stream);
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ctx || ctx->deviceId() != device() || !prepared_)
            throw std::logic_error("CUDAMappedOverlayPeerReceiveCombined executed without valid preparation");
        const auto execution = gpuExecution();
        validateStorage(execution.nativeStream());
        execution.requirePreparedOutput(decl_.combined_output);
        if (!cuda_return_fold_gate::launchCUDAMappedOverlayPeerReceiveCombined(
                device(), inv_, execution.nativeStream()))
            return false;
        execution.publish(decl_.combined_output);
        PerfStatsCollector::addCounter(
            "qfn_cuda_megakernel",
            "cuda_mapped_overlay_peer_receive_combined_launched",
            1.0,
            "graph_capture",
            device().toString(),
            {{"layer", std::to_string(decl_.layer_idx)},
             {"rows", std::to_string(decl_.row_capacity)},
             {"p2p_bcast", inv_.use_fp16 ? "fp16" : "fp32"}});
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x5045455252454356ull;
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        mix(static_cast<std::uint64_t>(device().ordinal));
        mix(static_cast<std::uint64_t>(decl_.layer_idx));
        mix(static_cast<std::uint64_t>(decl_.row_capacity));
        mix(static_cast<std::uint64_t>(decl_.d_model));
        mix(reinterpret_cast<std::uintptr_t>(decl_.live_rows));
        mix(static_cast<std::uint64_t>(decl_.use_fp16));
        if (prepared_)
        {
            mix(reinterpret_cast<std::uintptr_t>(inv_.combined_output));
            mix(reinterpret_cast<std::uintptr_t>(inv_.dense_pub.control));
            mix(reinterpret_cast<std::uintptr_t>(inv_.dense_pub.local_peer));
            mix(reinterpret_cast<std::uintptr_t>(inv_.dense_pub.direct_p2p_root_mailbox));
            mix(reinterpret_cast<std::uintptr_t>(inv_.dense_pub.direct_p2p_peer_mailbox));
        }
        return h ? h : 1u;
    }

    void invalidateKernelDynamicState() override
    {
        prepared_ = false;
        prepared_stream_ = nullptr;
        inv_ = {};
        output_lease_.reset();
        setGPUStream(nullptr);
    }

    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo info;
        info.addScalarInt("cuda_mapped_overlay_peer_receive_combined", 1);
        info.addScalarInt("layer", decl_.layer_idx);
        info.addOutput("tensor", decl_.combined_output, decl_.row_capacity, decl_.d_model);
        return info;
    }

private:
    void validateStorage(void *stream) const
    {
        if (!prepared_ || prepared_stream_ != stream)
            throw std::logic_error("CUDAMappedOverlayPeerReceiveCombined stream identity changed");
        TransferEngine::instance().requireCapturedDeviceStorage(
            *output_lease_, *decl_.combined_output, device(), output_bytes_);
    }

    CUDAMappedOverlayPeerReceiveCombinedDeclaration decl_;
    std::size_t output_bytes_ = 0u;
    std::shared_ptr<const CapturedDeviceStorageLease> output_lease_;
    cuda_return_fold_gate::MappedOverlayPeerReceiveCombinedInvocation inv_{};
    void *prepared_stream_ = nullptr;
    bool prepared_ = false;
};

#endif // HAVE_CUDA
