/**
 * @file MoEIntermediateShardROCmMappedReturnFoldGateStage.inc
 * @brief Persistent cooperative ROCm Region-2 Return + Peer Sparse Fold + SharedGate stages.
 *
 * Included inside MoEIntermediateShardPipeline.cpp's anonymous namespace so it shares
 * workspace, lease, and graph-capture authorities with the other ROCm megakernel stages.
 *
 * Provides two O(1)-in-lanes / O(1)-in-peers stages:
 *   1. `ROCmMappedOverlayReturnFoldGateStage` (RootOwner): collapses
 *      `{stage_sparse(opt), canonical_ticket_consume_*(0..8), return_consume_batch(opt),
 *       ordered_reduce, shared_expert_gate(opt)}` into ONE persistent cooperative HIP kernel.
 *   2. `ROCmMappedOverlayPeerPublishStage` (NonRootParticipant): collapses
 *      `begin + payload + finish` peer sparse route publish from 3 kernels/layer to 1.
 */

#ifdef HAVE_ROCM

namespace rocm_rfg = rocm::mapped_overlay_return_fold_gate;

namespace
{
    inline MoEOverlayActivationPrefillWirePolicy rocmMappedLanePrefillWirePolicy(
        const MoEOverlayMappedActivationDeviceLane &lane) noexcept
    {
        if (!lane.control_host)
            return MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
        const auto raw_policy = lane.control_host->channel.prefill_wire_policy;
        return moeOverlayActivationPrefillWirePolicyValid(raw_policy)
                   ? static_cast<MoEOverlayActivationPrefillWirePolicy>(raw_policy)
                   : MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
    }

    template <typename T>
    bool uploadROCmMappedPersistentArray(
        const std::vector<T> &items,
        DeviceId device,
        void *stream,
        const char *identity,
        std::shared_ptr<MoEOverlayPersistentGraphStorage> *storage)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        static_assert((sizeof(T) % sizeof(std::int32_t)) == 0u);
        if (!storage || items.empty() || !device.is_rocm() || !stream)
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
                    .identity = identity,
                });
        }
        return (*storage)->sizeBytes() == bytes &&
               (*storage)->publishImmutableBytes(items.data(), bytes, stream);
    }
} // namespace

/** @brief Unified absorbed mapped return lanes (batch OR chained single-lane stages). */
struct ROCmMappedAbsorbedReturnLanes
{
    std::vector<MoEOverlayMappedActivationDeviceLane> lanes;
    TensorBase *canonical_route_contributions = nullptr;
    BufferId canonical_route_contributions_buffer_id = BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS;
    std::int32_t physical_rows = 0;
    std::uint32_t stage_ordinal = 0u;
    std::int32_t model_layer_index = -1;
    std::shared_ptr<MoEOverlayActivationLaneBatchState> transaction;
};

/** @brief Immutable declaration for one ROCm Region-2 ReturnFoldGate megakernel. */
struct ROCmMappedOverlayReturnFoldGateDeclaration
{
    MoECanonicalRouteReduceStage::Params reduce;
    std::optional<ROCmMappedAbsorbedReturnLanes> remote_return;
    std::vector<MoEOverlayTicketConsumeStage::Params> canonical_tickets;
    std::optional<SharedExpertGateStage::Params> shared_gate;
    bool fuse_mapped_dense_broadcast = false;
    bool dense_pub_fp16 = false;
    std::string terminal_name;
};

/** @brief One-kernel persistent cooperative ROCm Region-2 ReturnFoldGate stage (RootOwner). */
class ROCmMappedOverlayReturnFoldGateStage final : public IComputeStage, public IWorkspaceConsumer
{
public:
    explicit ROCmMappedOverlayReturnFoldGateStage(ROCmMappedOverlayReturnFoldGateDeclaration decl)
        : IComputeStage(decl.reduce.device_id), decl_(std::move(decl))
    {
        if (!device().is_rocm() ||
            decl_.reduce.reduction_role != MoECanonicalRouteReductionRole::RootOwner ||
            !decl_.reduce.canonical_route_contributions ||
            !decl_.reduce.output ||
            decl_.reduce.seq_len <= 0 || decl_.reduce.top_k <= 0 || decl_.reduce.d_model <= 0 ||
            decl_.canonical_tickets.size() > rocm_rfg::kMaxInlineCanonicalTickets)
        {
            throw std::invalid_argument("ROCmMappedOverlayReturnFoldGateStage requires valid ROCm RootOwner contract");
        }
        const std::size_t M = static_cast<std::size_t>(decl_.reduce.seq_len);
        const std::size_t K = static_cast<std::size_t>(decl_.reduce.top_k);
        const std::size_t H = static_cast<std::size_t>(decl_.reduce.d_model);

        auto addPort = [](std::vector<Port> &list, TensorBase *t, BufferId id, std::size_t elems) {
            if (!t) return;
            if (std::none_of(list.begin(), list.end(), [&](const Port &p) { return p.tensor == t; }))
                list.push_back({t, id, elems * sizeof(float), {}});
        };

        addPort(inputs_, decl_.reduce.canonical_route_contributions,
                decl_.reduce.canonical_route_contributions_buffer_id, M * K * H);
        if (decl_.remote_return || !decl_.canonical_tickets.empty())
        {
            addPort(outputs_, decl_.reduce.canonical_route_contributions,
                    decl_.reduce.canonical_route_contributions_buffer_id, M * K * H);
        }
        addPort(outputs_, decl_.reduce.output, decl_.reduce.output_buffer_id, M * H);

        if (decl_.shared_gate)
        {
            const auto &sg = *decl_.shared_gate;
            if (!sg.input || !sg.gate_inp || !sg.shared_output || !sg.combined_output ||
                sg.gate_inp->native_type() != TensorType::FP32 ||
                sg.seq_len != decl_.reduce.seq_len || sg.d_model != decl_.reduce.d_model)
            {
                throw std::invalid_argument("ROCmMappedOverlayReturnFoldGateStage invalid fused SharedExpertGate");
            }
            addPort(inputs_, sg.input, sg.input_buffer_id, M * H);
            addPort(inputs_, sg.shared_output, sg.output_buffer_id, M * H);
            addPort(outputs_, sg.shared_output, sg.output_buffer_id, M * H);
            addPort(outputs_, sg.combined_output, sg.combined_output_buffer_id, M * H);
            weights_.push_back(sg.gate_inp);
        }
    }

    ComputeStageType type() const override
    {
        return decl_.shared_gate ? ComputeStageType::MOE_SHARED_EXPERT_GATE
                                 : ComputeStageType::MOE_CANONICAL_ROUTE_REDUCE;
    }
    std::string name() const override { return decl_.terminal_name; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_ROCM; }
    bool isCollectiveStage() const override
    {
        return decl_.remote_return.has_value() || decl_.reduce.node_local_route_exchange != nullptr;
    }
    CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
    {
        return isCollectiveStage()
                   ? CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer
                   : CollectiveGraphCaptureAuthority::RuntimeBackend;
    }
    StageOwnedActivationPacketRole stageOwnedActivationPacketRole() const noexcept override
    {
        return decl_.remote_return.has_value()
                   ? StageOwnedActivationPacketRole::Return
                   : StageOwnedActivationPacketRole::None;
    }
    bool isGraphCapturable() const override { return admission_.has_value(); }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
    bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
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
        MoEWorkspaceBuffers::add(
            req, MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER,
            rocm_rfg::kBarrierStateBytes * MoEWorkspaceBuffers::kGroupedDescriptorTableSlots,
            WorkspaceContentLifetime::SerialGraphFamily);
        return req;
    }

    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        if (admission_ && workspace_ != workspace)
            throw std::logic_error("ROCmMappedOverlayReturnFoldGateStage workspace changed while captured");
        workspace_ = workspace;
    }
    void unbindWorkspace() override
    {
        if (admission_)
            throw std::logic_error("ROCmMappedOverlayReturnFoldGateStage must retire before workspace unbind");
        workspace_ = nullptr;
    }
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        if (!ctx || ctx->deviceId() != device() || !workspace_ ||
            workspace_->device() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            isGraphCaptureActive())
            throw std::logic_error("ROCmMappedOverlayReturnFoldGateStage requires cold preparation on exact ROCm stream");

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

        constexpr std::size_t kBarrierBytes = rocm_rfg::kBarrierStateBytes;
        // Stateless cooperativeGridSync barrier (16-bit arrival + 16-bit monotonic epoch)
        // executes strictly sequentially across SerialGraphFamily stages; share reserved
        // tail slot so 22 serving graphs x 48 layers never exhaust persistent slot IDs.
        auto *barrier_base = static_cast<std::uint32_t *>(workspace_->getPersistentSlotBuffer(
            MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER,
            MoEWorkspaceBuffers::kGroupedDescriptorTableSlots,
            MoEWorkspaceBuffers::kGroupedDescriptorTableSlots - 1, kBarrierBytes));
        if (!barrier_base)
            throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage barrier buffer unavailable");
        const auto barrier_offset = reinterpret_cast<const std::byte *>(barrier_base) -
            static_cast<const std::byte *>(workspace_->getBuffer(MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER));
        auto barrier_lease = workspace_->retainBuffer(
            MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER, barrier_offset, kBarrierBytes);
        TransferEngine::instance().initializeWorkspaceMetadata(
            *barrier_lease, std::vector<std::byte>(kBarrierBytes, std::byte{0}), stream);

        rocm_rfg::MappedOverlayReturnFoldGateInvocation inv{};
        inv.physical_rows = static_cast<std::uint32_t>(decl_.reduce.seq_len);
        inv.top_k = static_cast<std::uint32_t>(decl_.reduce.top_k);
        inv.d_model = static_cast<std::uint32_t>(decl_.reduce.d_model);
        inv.canonical_route_contributions =
            static_cast<float *>(decl_.reduce.canonical_route_contributions->gpu_data_ptr());
        inv.routed_output = static_cast<float *>(decl_.reduce.output->gpu_data_ptr());
        inv.barrier_state = barrier_base;

        // 1. Optional remote mapped return lanes (ROCm -> remote CPU NUMA / CUDA)
        if (decl_.remote_return && !decl_.remote_return->lanes.empty())
        {
            const auto &rr = *decl_.remote_return;
            const auto &lanes = rr.lanes;
            const std::uint32_t bank = moeOverlayActivationBufferIndex(rr.stage_ordinal);
            const std::uint64_t timeline =
                moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(rr.stage_ordinal));
            std::vector<MoEOverlayActivationSingleRowReturnConsumeLaunch> lane_launches;
            lane_launches.reserve(lanes.size());
            bool final_stage = false;
            for (const auto &lane : lanes)
            {
                const auto payload = lane.dispatchPayload(rr.physical_rows);
                if (!payload.valid())
                    throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage remote lane payload invalid");
                const auto resolved_wait = TransferEngine::instance().bindMappedTimelineKernelWait64(
                    *lane.mapped_region, lane.return_signal_offsets[bank], timeline, device());
                MoEOverlayActivationTimelineWaitDeviceBinding acquire{
                    .signal = resolved_wait.deviceSignal(),
                    .value = resolved_wait.value(),
                };
                if (!acquire.valid())
                    throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage remote timeline wait invalid");
                MoEOverlayActivationReturnConsumeLaunch packet{
                    .dispatch = payload.packet,
                    .returned = lane.returned,
                    .control = lane.control_device,
                    .grant = lane.grant_device,
                    .canonical_route_contributions_fp32 = inv.canonical_route_contributions,
                    .original_invocations = lane.original_invocations,
                    .retained_stage_count = lane.retained_stage_count,
                    .physical_rows = rr.physical_rows,
                    .stage_ordinal = rr.stage_ordinal,
                    .model_layer_index = rr.model_layer_index,
                    .prefill_wire_policy = rocmMappedLanePrefillWirePolicy(lane),
                };
                MoEOverlayActivationSingleRowReturnConsumeLaunch entry{
                    .packet = packet,
                    .acquire = acquire,
                };
                // ROCmMappedOverlayReturnFoldGateKernel consumes both single-row decode
                // and multi-row prefill buckets (e.g. prefill_bucket_512 on ROCm-trunk
                // topologies) via the same packet+acquire descriptor struct; validate the
                // underlying packet and acquire binding rather than enforcing physical_rows == 1.
                if (!entry.packet.valid() || !entry.acquire.valid())
                    throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage remote lane entry invalid");
                if (lane.retained_stage_count > 0u &&
                    rr.stage_ordinal + 1u == lane.retained_stage_count)
                {
                    final_stage = true;
                }
                lane_launches.push_back(entry);
            }
            if (!uploadROCmMappedPersistentArray(
                    lane_launches, device(), stream, "rocm_rfg_remote_lanes", &remote_lanes_storage_))
            {
                throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage failed uploading remote lane array");
            }
            remote_lane_valid_storage_ = std::make_shared<MoEOverlayPersistentGraphStorage>(
                MoEOverlayPersistentGraphStorage::Config{
                    .device = device(),
                    .type = MoEOverlayGraphStorageType::Int32,
                    .shape = {lanes.size()},
                    .immutable_input = false,
                    .identity = "rocm_rfg_remote_lane_valid",
                });
            if (!remote_lane_valid_storage_->requireOutput(stream))
                throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage remote lane valid storage failed");
            inv.remote_lanes = static_cast<const MoEOverlayActivationSingleRowReturnConsumeLaunch *>(
                remote_lanes_storage_->deviceData());
            inv.remote_lane_valid = static_cast<std::int32_t *>(remote_lane_valid_storage_->deviceData());
            inv.remote_lane_count = static_cast<std::uint32_t>(lanes.size());
            inv.retire_remote_lanes_on_final_stage = final_stage;
        }

        // 2. Optional 0..8 colocated CPU canonical-route tickets (ROCm + CPU)
        inv.canonical_ticket_count = static_cast<std::uint32_t>(decl_.canonical_tickets.size());
        for (std::size_t i = 0; i < decl_.canonical_tickets.size(); ++i)
        {
            const auto &tp = decl_.canonical_tickets[i];
            if (!tp.canonical_route_ticket_storage)
                throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage ticket missing canonical storage");
            const auto &st = *tp.canonical_route_ticket_storage;
            inv.canonical_tickets[i] = MoEOverlayCanonicalRouteTicketConsumeLaunch{
                .control = st.controlDeviceAlias(),
                .original_route_slots = st.metadataOnly() ? nullptr : st.originalRouteSlotsDeviceAlias(),
                .compact_route_slots = st.metadataOnly() ? nullptr : st.compactRouteSlotsDeviceAlias(),
                .compact_preweighted_contributions_fp32 = st.contributionRowsDeviceAlias(),
                .canonical_route_contributions_fp32 =
                    tp.output ? static_cast<float *>(tp.output->gpu_data_ptr()) : nullptr,
                .route_capacity = st.routeCapacity(),
                .d_model = tp.d_model,
                .payload = st.metadataOnly() ? MoEOverlayCanonicalRouteTicketPayload::ContributorCompletion
                                             : MoEOverlayCanonicalRouteTicketPayload::CanonicalRows,
                .output_fixed_point_int32_bits = tp.output_fixed_point_int32_bits ? 1u : 0u,
            };
        }

        // 3. Optional 0..P node-local continuation peer sparse lanes
        if (decl_.reduce.node_local_route_exchange)
        {
            if (!decl_.reduce.node_local_route_exchange->materialized())
                throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage node-local exchange not materialized");
            const auto bindings = decl_.reduce.node_local_route_exchange->rootPeerBindings(device());
            if (!bindings.empty())
            {
                if (!uploadROCmMappedPersistentArray(
                        bindings, device(), stream, "rocm_rfg_node_local_peers", &peer_bindings_storage_))
                {
                    throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage failed uploading peer bindings");
                }
                validation_storage_ = std::make_shared<MoEOverlayPersistentGraphStorage>(
                    MoEOverlayPersistentGraphStorage::Config{
                        .device = device(),
                        .type = MoEOverlayGraphStorageType::Int32,
                        .shape = {1u},
                        .immutable_input = false,
                        .identity = "rocm_rfg_node_local_validation",
                    });
                if (!validation_storage_->requireOutput(stream))
                    throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage validation storage failed");
                inv.peers = static_cast<const MoENodeLocalRoutePeerDeviceBinding *>(
                    peer_bindings_storage_->deviceData());
                inv.peer_count = static_cast<std::uint32_t>(bindings.size());
                inv.validation_status = static_cast<std::int32_t *>(validation_storage_->deviceData());
            }
            inv.domain_assignment = decl_.reduce.domain_route_assignment;
            inv.external_route_source = decl_.reduce.external_route_source;
            inv.root_participant = decl_.reduce.route_participant_id;
            inv.ownership = decl_.reduce.node_local_route_ownership;
            if (decl_.reduce.node_local_route_ownership == MoENodeLocalRouteOwnership::ContinuationCohort)
            {
                inv.cohort_route_weights = decl_.reduce.runtime_route_weights.weights;
                inv.cohort_route_capacity = decl_.reduce.runtime_route_weights.capacity;
                // Peers pre-fold their GPU-cohort-owned weighted slots into one [M, H] row sum
                // instead of transferring [M*K, H] raw slots (10x less P2P traffic across BOTH
                // decode/MTP and prefill, while keeping exact 0-ULP serial-vs-grouped equivalence!).
                inv.prefolded_cohort_rows =
                    (decl_.reduce.top_k <= 32 && inv.cohort_route_weights != nullptr);
            }
            inv.payload_precision = decl_.reduce.node_local_route_precision;
        }

        // 4. Optional fused SharedExpertGate (+ optional peer shared reduce & mapped dense broadcast)
        if (decl_.shared_gate)
        {
            const auto &sg = *decl_.shared_gate;
            if (!sg.gate_inp || !sg.gate_inp->gpu_data_ptr())
                throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage shared gate weight not device-resident");
            inv.fuse_shared_expert_gate = true;
            inv.live_rows = sg.active_row_count_device;
            inv.shared_gate_input = static_cast<const float *>(sg.input->gpu_data_ptr());
            inv.shared_gate_weights = static_cast<const float *>(sg.gate_inp->gpu_data_ptr());
            inv.shared_output = static_cast<float *>(sg.shared_output->gpu_data_ptr());
            inv.combined_output = static_cast<float *>(sg.combined_output->gpu_data_ptr());
            if (decl_.reduce.node_local_shared_expert_output != nullptr)
            {
                if (inv.peer_count == 0u || decl_.reduce.node_local_shared_expert_output != sg.shared_output)
                    throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage peer shared reduce requires matching peers & shared_output");
                inv.fuse_peer_shared_reduce = true;
            }
            if (decl_.fuse_mapped_dense_broadcast)
            {
                if (!decl_.reduce.node_local_route_exchange ||
                    !decl_.reduce.node_local_route_exchange->materialized())
                    throw std::runtime_error("ROCmMappedOverlayReturnFoldGateStage dense broadcast exchange not materialized");
                inv.fuse_mapped_dense_broadcast = true;
                inv.dense_pub_fp16 = decl_.dense_pub_fp16 && ((decl_.reduce.d_model & 7) == 0);
                if (decl_.reduce.node_local_route_exchange->allPeersDirectP2P() &&
                    decl_.reduce.node_local_route_exchange->allPeersDirectP2PFromRoot())
                {
                    decl_.reduce.node_local_route_exchange->ensureDirectP2PMailboxInitialized(
                        device(), stream);
                }
                inv.dense_pub = decl_.reduce.node_local_route_exchange->densePublicationBinding(
                    device());
                inv.dense_pub_peer_push_payloads =
                    decl_.reduce.node_local_route_exchange->directP2PPeerDensePayloads(device());
            }
        }

        auto adm = rocm_rfg::prepareROCmMappedOverlayReturnFoldGate(device(), inv, workspace_->id());
        prepared_stream_ = stream;
        workspace_id_ = workspace_->id();
        barrier_slot_.reset();
        barrier_lease_ = std::move(barrier_lease);
        admission_.emplace(std::move(adm));
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ctx || ctx->deviceId() != device() || !admission_)
            throw std::logic_error("ROCmMappedOverlayReturnFoldGateStage executed without admission");
        const auto execution = gpuExecution();
        validateStorage(execution.nativeStream());
        for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
        for (auto *w : weights_) execution.requirePreparedInput(w);
        for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
        rocm_rfg::launchROCmMappedOverlayReturnFoldGate(*admission_, execution.nativeStream(), workspace_id_);
        for (const auto &out : outputs_) execution.publish(out.tensor);
        PerfStatsCollector::addCounter(
            "moe_overlay_participant_graph",
            "rocm_mapped_overlay_return_fold_gate_launched", 1.0,
            "graph_capture", device().toString(),
            {{"remote_lanes", std::to_string(admission_->invocation.remote_lane_count)},
             {"cpu_tickets", std::to_string(admission_->invocation.canonical_ticket_count)},
             {"peers", std::to_string(admission_->invocation.peer_count)},
             {"fused_shared_gate", admission_->invocation.fuse_shared_expert_gate ? "1" : "0"}});
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x5246474d45474131ull;
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        mix(static_cast<std::uint64_t>(decl_.reduce.seq_len));
        mix(static_cast<std::uint64_t>(decl_.reduce.top_k));
        mix(static_cast<std::uint64_t>(decl_.reduce.d_model));
        mix(static_cast<std::uint64_t>(decl_.reduce.node_local_route_ownership));
        mix(static_cast<std::uint64_t>(decl_.reduce.node_local_route_precision));
        mix(static_cast<std::uint64_t>(admission_ && admission_->invocation.prefolded_cohort_rows));
        mix(static_cast<std::uint64_t>(decl_.remote_return.has_value()));
        mix(static_cast<std::uint64_t>(decl_.canonical_tickets.size()));
        mix(static_cast<std::uint64_t>(decl_.shared_gate.has_value()));
        if (admission_)
        {
            mix(admission_->grid_blocks);
            mix(admission_->invocation.remote_lane_count);
            mix(admission_->invocation.peer_count);
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.barrier_state));
            mix(workspace_id_);
        }
        return h ? h : 1u;
    }

    void invalidateKernelDynamicState() override
    {
        admission_.reset();
        barrier_lease_.reset();
        barrier_slot_.reset();
        for (auto &in : inputs_) in.lease.reset();
        for (auto &out : outputs_) out.lease.reset();
        prepared_stream_ = nullptr;
        workspace_id_ = 0;
        setGPUStream(nullptr);
    }

    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo info;
        info.addScalarInt("rocm_mapped_return_fold_gate", 1);
        info.addOutput("routed_output", decl_.reduce.output, decl_.reduce.seq_len, decl_.reduce.d_model);
        if (decl_.shared_gate)
            info.addOutput("combined_output", decl_.shared_gate->combined_output,
                           decl_.reduce.seq_len, decl_.reduce.d_model);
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
            prepared_stream_ != stream || !barrier_lease_ ||
            barrier_lease_->data() != admission_->invocation.barrier_state)
        {
            throw std::logic_error("ROCmMappedOverlayReturnFoldGateStage workspace/stream identity changed");
        }
        if (remote_lanes_storage_ && !remote_lanes_storage_->requireInput(stream))
            throw std::logic_error("ROCmMappedOverlayReturnFoldGateStage remote lanes storage invalid");
        if (remote_lane_valid_storage_ && !remote_lane_valid_storage_->requireOutput(stream))
            throw std::logic_error("ROCmMappedOverlayReturnFoldGateStage remote lane valid storage invalid");
        if (peer_bindings_storage_ && !peer_bindings_storage_->requireInput(stream))
            throw std::logic_error("ROCmMappedOverlayReturnFoldGateStage peer bindings storage invalid");
        if (validation_storage_ && !validation_storage_->requireOutput(stream))
            throw std::logic_error("ROCmMappedOverlayReturnFoldGateStage validation storage invalid");
        for (const auto &in : inputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.bytes);
        for (const auto &out : outputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.bytes);
    }

    ROCmMappedOverlayReturnFoldGateDeclaration decl_;
    std::vector<Port> inputs_;
    std::vector<Port> outputs_;
    std::vector<TensorBase *> weights_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::shared_ptr<PersistentWorkspaceSlotLease> barrier_slot_;
    std::shared_ptr<const WorkspaceBufferLease> barrier_lease_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> remote_lanes_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> remote_lane_valid_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> peer_bindings_storage_;
    std::shared_ptr<MoEOverlayPersistentGraphStorage> validation_storage_;
    void *prepared_stream_ = nullptr;
    std::uint64_t workspace_id_ = 0;
    std::optional<rocm_rfg::MappedOverlayReturnFoldGateAdmission> admission_;
};

/** @brief Immutable declaration for ROCm NonRootParticipant mapped dense combined broadcast receiver. */
struct ROCmMappedOverlayPeerReceiveCombinedDeclaration
{
    DeviceId device = DeviceId::invalid();
    int row_capacity = 0;
    int d_model = 0;
    const std::int32_t *live_rows = nullptr;
    TensorBase *combined_output = nullptr;
    BufferId combined_output_buffer_id = BufferId::ATTN_PROJ;
    std::shared_ptr<MoEOverlayNodeLocalRouteExchange> exchange;
    bool dense_pub_fp16 = false;
    std::string terminal_name;
};

/** @brief One-kernel persistent cooperative ROCm NonRootParticipant peer sparse route publish (or fused publish+receive) stage. */
class ROCmMappedOverlayPeerPublishStage final : public IComputeStage, public IWorkspaceConsumer
{
public:
    ROCmMappedOverlayPeerPublishStage(
        MoECanonicalRouteReduceStage::Params params,
        std::string stage_name,
        bool prefill_peer_fp16 = false,
        const std::int32_t *live_rows = nullptr,
        TensorBase *shared_gate_input = nullptr,
        BufferId shared_gate_input_buffer_id = BufferId::_COUNT,
        TensorBase *shared_gate_weights = nullptr,
        std::optional<ROCmMappedOverlayPeerReceiveCombinedDeclaration> fused_receive = std::nullopt)
        : IComputeStage(params.device_id),
          params_(std::move(params)),
          name_(std::move(stage_name)),
          prefill_peer_fp16_(prefill_peer_fp16),
          live_rows_(live_rows),
          shared_gate_input_(shared_gate_input),
          shared_gate_input_buffer_id_(shared_gate_input_buffer_id),
          shared_gate_weights_(shared_gate_weights),
          fused_receive_(std::move(fused_receive))
    {
        if (!device().is_rocm() ||
            params_.reduction_role != MoECanonicalRouteReductionRole::NonRootParticipant ||
            !params_.node_local_route_exchange ||
            !params_.canonical_route_contributions ||
            params_.seq_len <= 0 || params_.top_k <= 0 || params_.d_model <= 0)
        {
            throw std::invalid_argument("ROCmMappedOverlayPeerPublishStage requires ROCm NonRootParticipant with exchange");
        }
        if (fused_receive_)
        {
            if (fused_receive_->device != device() ||
                fused_receive_->row_capacity != params_.seq_len ||
                fused_receive_->d_model != params_.d_model ||
                !fused_receive_->combined_output || !fused_receive_->exchange)
            {
                throw std::invalid_argument("ROCmMappedOverlayPeerPublishStage invalid fused receive declaration");
            }
            fused_receive_output_bytes_ = static_cast<std::size_t>(fused_receive_->row_capacity) *
                                          static_cast<std::size_t>(fused_receive_->d_model) * sizeof(float);
        }
        input_bytes_ = static_cast<std::size_t>(params_.seq_len) *
                       static_cast<std::size_t>(params_.top_k) *
                       static_cast<std::size_t>(params_.d_model) * sizeof(float);
        if (params_.node_local_shared_expert_output != nullptr)
        {
            shared_input_bytes_ = static_cast<std::size_t>(params_.seq_len) *
                                  static_cast<std::size_t>(params_.d_model) * sizeof(float);
        }
    }

    ComputeStageType type() const override
    {
        return fused_receive_ ? ComputeStageType::ROOTED_COLLECTIVE
                              : ComputeStageType::MOE_CANONICAL_ROUTE_REDUCE;
    }
    std::string name() const override { return fused_receive_ ? fused_receive_->terminal_name : name_; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_ROCM; }
    bool isCollectiveStage() const override { return true; }
    CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
    {
        return CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
    }
    bool isGraphCapturable() const override { return admission_.has_value() || exchange_admission_.has_value(); }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
    bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
    bool supportsPaddedPrefillRealLengthContract() const override { return true; }
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
    {
        return GraphLaunchPreparationPolicy::CaptureOnly;
    }
    CoherencePolicy coherencePolicy() const override
    {
        return fused_receive_ ? CoherencePolicy::OUTPUT : CoherencePolicy::NONE;
    }

    StageBufferContract bufferContract() const override
    {
        StageBufferContract c;
        c.addInput(params_.canonical_route_contributions_buffer_id);
        if (params_.node_local_shared_expert_output != nullptr)
            c.addInput(params_.node_local_shared_expert_output_buffer_id);
        if (shared_gate_input_ != nullptr && shared_gate_input_buffer_id_ != BufferId::_COUNT)
            c.addInput(shared_gate_input_buffer_id_);
        if (shared_gate_weights_ != nullptr)
            c.addWeight(shared_gate_weights_);
        if (fused_receive_)
            c.addOutput(fused_receive_->combined_output_buffer_id);
        return c;
    }

    StageBufferRequirements getBufferRequirements() const override
    {
        StageBufferRequirements req;
        req.addInput("canonical_route_contributions",
                     params_.canonical_route_contributions->shape(), BufferTensorType::FP32);
        if (params_.node_local_shared_expert_output != nullptr)
            req.addInput("shared_expert_output",
                         params_.node_local_shared_expert_output->shape(), BufferTensorType::FP32);
        if (fused_receive_)
            req.addOutput("combined_output",
                          fused_receive_->combined_output->shape(), BufferTensorType::FP32);
        return req;
    }

    WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override
    {
        WorkspaceRequirements req;
        MoEWorkspaceBuffers::add(
            req, MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER,
            rocm_rfg::kBarrierStateBytes * MoEWorkspaceBuffers::kGroupedDescriptorTableSlots,
            WorkspaceContentLifetime::SerialGraphFamily);
        return req;
    }

    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        if ((admission_ || exchange_admission_) && workspace_ != workspace)
            throw std::logic_error("ROCmMappedOverlayPeerPublishStage workspace changed while captured");
        workspace_ = workspace;
    }
    void unbindWorkspace() override
    {
        if (admission_ || exchange_admission_)
            throw std::logic_error("ROCmMappedOverlayPeerPublishStage must retire before workspace unbind");
        workspace_ = nullptr;
    }
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        if (!ctx || ctx->deviceId() != device() || !workspace_ ||
            workspace_->device() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            isGraphCaptureActive())
            throw std::logic_error("ROCmMappedOverlayPeerPublishStage requires cold preparation on exact ROCm stream");

        if (admission_ || exchange_admission_)
        {
            validateStorage(stream);
            return true;
        }
        setGPUStream(stream);
        if (!params_.node_local_route_exchange->materialized())
            throw std::runtime_error("ROCmMappedOverlayPeerPublishStage exchange not materialized");
        const auto binding = params_.node_local_route_exchange->producerBinding(device());
        if (!binding.valid() || binding.producer_participant != params_.route_participant_id)
            throw std::runtime_error("ROCmMappedOverlayPeerPublishStage producer binding mismatch");

        input_lease_ = TransferEngine::instance().retainCapturedDeviceStorage(
            *params_.canonical_route_contributions, device(), input_bytes_);
        const float *shared_ptr = nullptr;
        if (params_.node_local_shared_expert_output != nullptr)
        {
            shared_input_lease_ = TransferEngine::instance().retainCapturedDeviceStorage(
                *params_.node_local_shared_expert_output, device(), shared_input_bytes_);
            shared_ptr = static_cast<const float *>(params_.node_local_shared_expert_output->gpu_data_ptr());
        }

        constexpr std::size_t kBarrierBytes = rocm_rfg::kBarrierStateBytes;
        auto *barrier_base = static_cast<std::uint32_t *>(workspace_->getPersistentSlotBuffer(
            MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER,
            MoEWorkspaceBuffers::kGroupedDescriptorTableSlots,
            MoEWorkspaceBuffers::kGroupedDescriptorTableSlots - 3, kBarrierBytes));
        if (!barrier_base)
            throw std::runtime_error("ROCmMappedOverlayPeerPublishStage barrier buffer unavailable");
        const auto barrier_offset = reinterpret_cast<const std::byte *>(barrier_base) -
            static_cast<const std::byte *>(workspace_->getBuffer(MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER));
        auto barrier_lease = workspace_->retainBuffer(
            MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER, barrier_offset, kBarrierBytes);
        TransferEngine::instance().initializeWorkspaceMetadata(
            *barrier_lease, std::vector<std::byte>(kBarrierBytes, std::byte{0}), stream);

        MoENodeLocalRoutePublishLaunch pub{
            .lane = binding,
            .canonical_route_contributions =
                static_cast<const float *>(params_.canonical_route_contributions->gpu_data_ptr()),
            .domain_assignment = params_.domain_route_assignment,
            .live_route_slots = static_cast<std::uint32_t>(
                static_cast<std::uint64_t>(params_.seq_len) * static_cast<std::uint64_t>(params_.top_k)),
            .ownership = params_.node_local_route_ownership,
            .payload_precision = params_.node_local_route_precision,
        };
        const bool prefolded_cohort =
            (params_.node_local_route_ownership == MoENodeLocalRouteOwnership::ContinuationCohort &&
             params_.top_k <= 32 &&
             params_.runtime_route_weights.weights != nullptr);
        if (fused_receive_)
        {
            if (!fused_receive_->exchange->materialized())
                throw std::runtime_error("ROCmMappedOverlayPeerPublishStage fused receive exchange not materialized");
            fused_receive_output_lease_ = TransferEngine::instance().retainCapturedDeviceStorage(
                *fused_receive_->combined_output, device(), fused_receive_output_bytes_);
            rocm_rfg::MappedOverlayPeerReceiveCombinedInvocation rcv{
                .physical_rows = static_cast<std::uint32_t>(fused_receive_->row_capacity),
                .d_model = static_cast<std::uint32_t>(fused_receive_->d_model),
                .live_rows = fused_receive_->live_rows,
                .combined_output = static_cast<float *>(fused_receive_->combined_output->gpu_data_ptr()),
                .dense_pub_fp16 = fused_receive_->dense_pub_fp16 && ((fused_receive_->d_model & 7) == 0),
                .dense_pub = fused_receive_->exchange->densePublicationBinding(device()),
                .barrier_state = barrier_base,
            };
            auto adm = rocm_rfg::prepareROCmMappedOverlayPeerExchange(
                device(), pub, rcv, barrier_base, workspace_->id(),
                shared_ptr, live_rows_, static_cast<std::uint32_t>(params_.seq_len),
                prefolded_cohort ? params_.runtime_route_weights.weights : nullptr,
                static_cast<std::uint32_t>(params_.top_k),
                prefolded_cohort);
            prepared_stream_ = stream;
            workspace_id_ = workspace_->id();
            barrier_slot_.reset();
            barrier_lease_ = std::move(barrier_lease);
            exchange_admission_.emplace(std::move(adm));
            return true;
        }
        const float *gate_in_ptr =
            (shared_gate_input_ != nullptr && shared_gate_weights_ != nullptr &&
             shared_gate_input_->native_type() == TensorType::FP32 &&
             shared_gate_weights_->native_type() == TensorType::FP32)
                ? static_cast<const float *>(shared_gate_input_->gpu_data_ptr())
                : nullptr;
        if (gate_in_ptr != nullptr)
        {
            const std::size_t gate_in_bytes = static_cast<std::size_t>(params_.seq_len) *
                                              static_cast<std::size_t>(params_.d_model) * sizeof(float);
            shared_gate_input_lease_ = TransferEngine::instance().retainCapturedDeviceStorage(
                *shared_gate_input_, device(), gate_in_bytes);
        }
        const float *gate_w_ptr =
            (gate_in_ptr != nullptr)
                ? static_cast<const float *>(shared_gate_weights_->gpu_data_ptr())
                : nullptr;
        auto adm = rocm_rfg::prepareROCmMappedOverlayPeerPublish(
            device(), pub, barrier_base, workspace_->id(),
            shared_ptr, live_rows_, static_cast<std::uint32_t>(params_.seq_len),
            prefolded_cohort ? params_.runtime_route_weights.weights : nullptr,
            static_cast<std::uint32_t>(params_.top_k),
            prefolded_cohort,
            prefill_peer_fp16_ && prefolded_cohort && (params_.seq_len > 16),
            gate_in_ptr,
            gate_w_ptr);
        prepared_stream_ = stream;
        workspace_id_ = workspace_->id();
        barrier_slot_.reset();
        barrier_lease_ = std::move(barrier_lease);
        admission_.emplace(std::move(adm));
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ctx || ctx->deviceId() != device() || (!admission_ && !exchange_admission_))
            throw std::logic_error("ROCmMappedOverlayPeerPublishStage executed without admission");
        const auto execution = gpuExecution();
        validateStorage(execution.nativeStream());
        execution.requirePreparedInput(params_.canonical_route_contributions);
        if (params_.node_local_shared_expert_output != nullptr)
            execution.requirePreparedInput(params_.node_local_shared_expert_output);
        if (exchange_admission_)
        {
            execution.requirePreparedOutput(fused_receive_->combined_output);
            rocm_rfg::launchROCmMappedOverlayPeerExchange(*exchange_admission_, execution.nativeStream(), workspace_id_);
            execution.publish(fused_receive_->combined_output);
            return true;
        }
        if (shared_gate_input_ != nullptr)
            execution.requirePreparedInput(shared_gate_input_);
        if (shared_gate_weights_ != nullptr)
            execution.requirePreparedInput(shared_gate_weights_);
        rocm_rfg::launchROCmMappedOverlayPeerPublish(*admission_, execution.nativeStream(), workspace_id_);
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ (fused_receive_ ? 0x5045455245584331ull : 0x5045455250554231ull);
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        mix(static_cast<std::uint64_t>(params_.seq_len));
        mix(static_cast<std::uint64_t>(params_.top_k));
        mix(static_cast<std::uint64_t>(params_.d_model));
        mix(static_cast<std::uint64_t>(params_.route_participant_id));
        mix(static_cast<std::uint64_t>(params_.node_local_route_precision));
        mix(static_cast<std::uint64_t>(admission_ && admission_->prefolded_cohort_rows));
        mix(static_cast<std::uint64_t>(admission_ && admission_->prefill_peer_fp16));
        mix(reinterpret_cast<std::uintptr_t>(live_rows_));
        mix(reinterpret_cast<std::uintptr_t>(admission_ ? admission_->shared_gate_input : nullptr));
        mix(reinterpret_cast<std::uintptr_t>(admission_ ? admission_->shared_gate_weights : nullptr));
        mix(params_.node_local_shared_expert_output != nullptr ? 1u : 0u);
        if (exchange_admission_)
        {
            mix(exchange_admission_->grid_blocks);
            mix(reinterpret_cast<std::uintptr_t>(exchange_admission_->barrier_state));
            mix(reinterpret_cast<std::uintptr_t>(exchange_admission_->shared_output));
            mix(reinterpret_cast<std::uintptr_t>(exchange_admission_->receive.combined_output));
            mix(static_cast<std::uint64_t>(exchange_admission_->receive.dense_pub_fp16));
            mix(workspace_id_);
        }
        else if (admission_)
        {
            mix(admission_->grid_blocks);
            mix(reinterpret_cast<std::uintptr_t>(admission_->barrier_state));
            mix(reinterpret_cast<std::uintptr_t>(admission_->shared_output));
            mix(workspace_id_);
        }
        return h ? h : 1u;
    }

    void invalidateKernelDynamicState() override
    {
        admission_.reset();
        exchange_admission_.reset();
        barrier_lease_.reset();
        barrier_slot_.reset();
        input_lease_.reset();
        shared_input_lease_.reset();
        shared_gate_input_lease_.reset();
        fused_receive_output_lease_.reset();
        prepared_stream_ = nullptr;
        workspace_id_ = 0;
        setGPUStream(nullptr);
    }

    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo info;
        info.addScalarInt(fused_receive_ ? "rocm_mapped_peer_exchange" : "rocm_mapped_peer_publish", 1);
        info.addScalarInt("participant", params_.route_participant_id);
        return info;
    }

private:
    void validateStorage(void *stream) const
    {
        const void *expected_barrier =
            exchange_admission_ ? static_cast<const void *>(exchange_admission_->barrier_state)
                                : (admission_ ? static_cast<const void *>(admission_->barrier_state) : nullptr);
        if (!expected_barrier || !workspace_ || workspace_->id() != workspace_id_ ||
            prepared_stream_ != stream || !barrier_lease_ ||
            barrier_lease_->data() != expected_barrier)
            throw std::logic_error("ROCmMappedOverlayPeerPublishStage workspace/stream identity changed");
        TransferEngine::instance().requireCapturedDeviceStorage(
            *input_lease_, *params_.canonical_route_contributions, device(), input_bytes_);
        if (params_.node_local_shared_expert_output != nullptr)
            TransferEngine::instance().requireCapturedDeviceStorage(
                *shared_input_lease_, *params_.node_local_shared_expert_output, device(), shared_input_bytes_);
        if (fused_receive_)
            TransferEngine::instance().requireCapturedDeviceStorage(
                *fused_receive_output_lease_, *fused_receive_->combined_output, device(), fused_receive_output_bytes_);
    }

    MoECanonicalRouteReduceStage::Params params_;
    std::string name_;
    bool prefill_peer_fp16_ = false;
    const std::int32_t *live_rows_ = nullptr;
    TensorBase *shared_gate_input_ = nullptr;
    BufferId shared_gate_input_buffer_id_ = BufferId::_COUNT;
    TensorBase *shared_gate_weights_ = nullptr;
    std::optional<ROCmMappedOverlayPeerReceiveCombinedDeclaration> fused_receive_;
    std::size_t input_bytes_ = 0;
    std::size_t shared_input_bytes_ = 0;
    std::size_t fused_receive_output_bytes_ = 0;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::shared_ptr<const CapturedDeviceStorageLease> input_lease_;
    std::shared_ptr<const CapturedDeviceStorageLease> shared_input_lease_;
    std::shared_ptr<const CapturedDeviceStorageLease> shared_gate_input_lease_;
    std::shared_ptr<const CapturedDeviceStorageLease> fused_receive_output_lease_;
    std::shared_ptr<PersistentWorkspaceSlotLease> barrier_slot_;
    std::shared_ptr<const WorkspaceBufferLease> barrier_lease_;
    void *prepared_stream_ = nullptr;
    std::uint64_t workspace_id_ = 0;
    std::optional<rocm_rfg::MappedOverlayPeerPublishAdmission> admission_;
    std::optional<rocm_rfg::MappedOverlayPeerExchangeAdmission> exchange_admission_;
};

/** @brief One-kernel ROCm NonRootParticipant receiver replacing `{SharedExpertGate, combined_broadcast}`. */
class ROCmMappedOverlayPeerReceiveCombinedStage final : public IComputeStage, public IWorkspaceConsumer, public IPrefillSPHCReplaceableDenseReceiveStage
{
public:
    explicit ROCmMappedOverlayPeerReceiveCombinedStage(ROCmMappedOverlayPeerReceiveCombinedDeclaration decl)
        : IComputeStage(decl.device), decl_(std::move(decl))
    {
        if (!device().is_rocm() || decl_.row_capacity <= 0 || decl_.d_model <= 0 ||
            !decl_.combined_output || !decl_.exchange)
        {
            throw std::invalid_argument("ROCmMappedOverlayPeerReceiveCombinedStage invalid declaration");
        }
        output_bytes_ = static_cast<std::size_t>(decl_.row_capacity) *
                        static_cast<std::size_t>(decl_.d_model) * sizeof(float);
    }

    PrefillSPHCReplaceableDenseReceiveInfo sphcDenseReceiveInfo() const override
    {
        return {
            .combined_output = decl_.combined_output,
            .combined_output_buffer_id = decl_.combined_output_buffer_id,
            .exchange = decl_.exchange,
            .dense_pub_fp16 = decl_.dense_pub_fp16,
        };
    }

    ComputeStageType type() const override { return ComputeStageType::ROOTED_COLLECTIVE; }
    std::string name() const override { return decl_.terminal_name; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_ROCM; }
    bool isCollectiveStage() const override { return true; }
    CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
    {
        return CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
    }
    bool isGraphCapturable() const override { return admission_.has_value(); }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
    bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
    bool supportsPaddedPrefillRealLengthContract() const override { return true; }
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
    {
        return GraphLaunchPreparationPolicy::CaptureOnly;
    }
    CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }

    StageBufferContract bufferContract() const override
    {
        StageBufferContract c;
        c.addOutput(decl_.combined_output_buffer_id);
        return c;
    }

    StageBufferRequirements getBufferRequirements() const override
    {
        StageBufferRequirements req;
        req.addOutput("combined_output", decl_.combined_output->shape(), BufferTensorType::FP32);
        return req;
    }

    WorkspaceRequirements getWorkspaceRequirements(int, int = 0, int = 0) const override
    {
        WorkspaceRequirements req;
        MoEWorkspaceBuffers::add(
            req, MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER,
            rocm_rfg::kBarrierStateBytes * MoEWorkspaceBuffers::kGroupedDescriptorTableSlots,
            WorkspaceContentLifetime::SerialGraphFamily);
        return req;
    }

    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        if (admission_ && workspace_ != workspace)
            throw std::logic_error("ROCmMappedOverlayPeerReceiveCombinedStage workspace changed while captured");
        workspace_ = workspace;
    }
    void unbindWorkspace() override
    {
        if (admission_)
            throw std::logic_error("ROCmMappedOverlayPeerReceiveCombinedStage must retire before workspace unbind");
        workspace_ = nullptr;
    }
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        if (!ctx || ctx->deviceId() != device() || !workspace_ ||
            workspace_->device() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            isGraphCaptureActive())
            throw std::logic_error("ROCmMappedOverlayPeerReceiveCombinedStage requires cold preparation on exact ROCm stream");

        if (admission_)
        {
            validateStorage(stream);
            return true;
        }
        setGPUStream(stream);
        if (!decl_.exchange->materialized())
            throw std::runtime_error("ROCmMappedOverlayPeerReceiveCombinedStage exchange not materialized");
        output_lease_ = TransferEngine::instance().retainCapturedDeviceStorage(
            *decl_.combined_output, device(), output_bytes_);

        constexpr std::size_t kBarrierBytes = rocm_rfg::kBarrierStateBytes;
        auto *barrier_base = static_cast<std::uint32_t *>(workspace_->getPersistentSlotBuffer(
            MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER,
            MoEWorkspaceBuffers::kGroupedDescriptorTableSlots,
            MoEWorkspaceBuffers::kGroupedDescriptorTableSlots - 4, kBarrierBytes));
        if (!barrier_base)
            throw std::runtime_error("ROCmMappedOverlayPeerReceiveCombinedStage barrier buffer unavailable");
        const auto barrier_offset = reinterpret_cast<const std::byte *>(barrier_base) -
            static_cast<const std::byte *>(workspace_->getBuffer(MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER));
        auto barrier_lease = workspace_->retainBuffer(
            MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER, barrier_offset, kBarrierBytes);
        TransferEngine::instance().initializeWorkspaceMetadata(
            *barrier_lease, std::vector<std::byte>(kBarrierBytes, std::byte{0}), stream);

        rocm_rfg::MappedOverlayPeerReceiveCombinedInvocation inv{
            .physical_rows = static_cast<std::uint32_t>(decl_.row_capacity),
            .d_model = static_cast<std::uint32_t>(decl_.d_model),
            .live_rows = decl_.live_rows,
            .combined_output = static_cast<float *>(decl_.combined_output->gpu_data_ptr()),
            .dense_pub_fp16 = decl_.dense_pub_fp16 && ((decl_.d_model & 7) == 0),
            .dense_pub = decl_.exchange->densePublicationBinding(device()),
            .barrier_state = barrier_base,
        };
        auto adm = rocm_rfg::prepareROCmMappedOverlayPeerReceiveCombined(device(), inv, workspace_->id());
        prepared_stream_ = stream;
        workspace_id_ = workspace_->id();
        barrier_slot_.reset();
        barrier_lease_ = std::move(barrier_lease);
        admission_.emplace(std::move(adm));
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ctx || ctx->deviceId() != device() || !admission_)
            throw std::logic_error("ROCmMappedOverlayPeerReceiveCombinedStage executed without admission");
        const auto execution = gpuExecution();
        validateStorage(execution.nativeStream());
        execution.requirePreparedOutput(decl_.combined_output);
        rocm_rfg::launchROCmMappedOverlayPeerReceiveCombined(*admission_, execution.nativeStream(), workspace_id_);
        execution.publish(decl_.combined_output);
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x5045455252435631ull;
        auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
        mix(static_cast<std::uint64_t>(decl_.row_capacity));
        mix(static_cast<std::uint64_t>(decl_.d_model));
        mix(reinterpret_cast<std::uintptr_t>(decl_.live_rows));
        if (admission_)
        {
            mix(admission_->grid_blocks);
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.barrier_state));
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.combined_output));
            mix(workspace_id_);
        }
        return h ? h : 1u;
    }

    void invalidateKernelDynamicState() override
    {
        admission_.reset();
        barrier_lease_.reset();
        barrier_slot_.reset();
        output_lease_.reset();
        prepared_stream_ = nullptr;
        workspace_id_ = 0;
        setGPUStream(nullptr);
    }

    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo info;
        info.addScalarInt("rocm_mapped_peer_receive_combined", 1);
        return info;
    }

private:
    void validateStorage(void *stream) const
    {
        if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
            prepared_stream_ != stream || !barrier_lease_ ||
            barrier_lease_->data() != admission_->invocation.barrier_state)
            throw std::logic_error("ROCmMappedOverlayPeerReceiveCombinedStage workspace/stream identity changed");
        TransferEngine::instance().requireCapturedDeviceStorage(
            *output_lease_, *decl_.combined_output, device(), output_bytes_);
    }

    ROCmMappedOverlayPeerReceiveCombinedDeclaration decl_;
    std::size_t output_bytes_ = 0;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::shared_ptr<const CapturedDeviceStorageLease> output_lease_;
    std::shared_ptr<PersistentWorkspaceSlotLease> barrier_slot_;
    std::shared_ptr<const WorkspaceBufferLease> barrier_lease_;
    void *prepared_stream_ = nullptr;
    std::uint64_t workspace_id_ = 0;
    std::optional<rocm_rfg::MappedOverlayPeerReceiveCombinedAdmission> admission_;
};

#endif // HAVE_ROCM
