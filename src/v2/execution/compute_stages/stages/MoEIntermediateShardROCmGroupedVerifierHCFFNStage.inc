/**
 * @file MoEIntermediateShardROCmGroupedVerifierHCFFNStage.inc
 * @brief Persistent cooperative per-layer ROCm Grouped MTP Verifier Post-Attention HC+Router+Shared+Routed MoE stage.
 *
 * Included inside MoEIntermediateShardPipeline.cpp's anonymous namespace alongside
 * MoEIntermediateShardROCmPrefillHCFFNStage.inc so it shares Binding, Stage, and
 * GroupedFFNFrontierStage authority.
 *
 * Collapses the entire participant-local grouped verifier post-attention FFN region
 * (previous HC residual write, branch RMSNorm, optional HC injection export, HC down
 * /4-SiLU + TwoTermQ8, HC up, residual read, MoE routing, shared expert FFN, local
 * routed compute + fold, and local shared gate-add — OR GroupedFFNFrontierStage)
 * into ONE resident cooperative megakernel launch per layer with 0-ULP serial-M1
 * equivalence across 1..16 rows and complete 19-codebook coverage.
 */

#ifdef HAVE_ROCM

namespace verifier_hc_ffn = rocm::grouped_verifier_hc_ffn;

namespace
{
    bool exportVerifierHCFFNMatrixOperand(
        ITensorGemm *engine,
        int n,
        int k,
        bool allow_floating,
        bool two_term_kb1,
        verifier_hc_ffn::VerifierMatrixOperand &out,
        bool moe_ordered_partitions = false)
    {
        out = {};
        if (!engine) return false;
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (engine->exportNativeQuantisedMatrixDesc(qdesc) &&
            qdesc.valid() && qdesc.n == n && qdesc.k == k &&
            qdesc.source_identity_present &&
            rocm::grouped_verifier::isSupportedNativeCodebook(qdesc.codebook_id))
        {
            int kb = 1;
            if (moe_ordered_partitions)
            {
                const std::uint8_t policy_cb = canonicalDeviceVnniCodebookId(qdesc.source_codebook_id);
                if (!MoEProjectionNumericalContract::ownsOrderedKPartitionTree(policy_cb))
                    return false;
                kb = MoEProjectionNumericalContract::orderedKPartitionsForWidth(k);
                if (kb <= 0 || kb > k / 32)
                    return false;
            }
            else if (!two_term_kb1)
            {
                const std::uint8_t policy_cb = canonicalDeviceVnniCodebookId(qdesc.source_codebook_id);
                if (!rocmGemv_native_quantised_query_serial_m1_config(policy_cb, n, k, &kb, nullptr) ||
                    kb <= 0 || kb > k / 32)
                {
                    return false;
                }
            }
            out.encoding = verifier_hc_ffn::WeightEncoding::NativeQuantised;
            out.quantised = qdesc;
            out.floating_weights = nullptr;
            out.n = n;
            out.k = k;
            out.k_partitions = kb;
            return true;
        }
        if (allow_floating)
        {
            ContiguousFloatingPointWeightDescriptor fdesc{};
            if (engine->exportContiguousFloatingPointWeights(fdesc) &&
                fdesc.valid() && fdesc.n == n && fdesc.k == k)
            {
                if (fdesc.type == TensorType::FP16) out.encoding = verifier_hc_ffn::WeightEncoding::FP16;
                else if (fdesc.type == TensorType::BF16) out.encoding = verifier_hc_ffn::WeightEncoding::BF16;
                else if (fdesc.type == TensorType::FP32) out.encoding = verifier_hc_ffn::WeightEncoding::FP32;
                else return false;
                out.floating_weights = fdesc.data;
                out.n = n;
                out.k = k;
                out.k_partitions = 1;
                out.fp16_rne_activation =
                    (fdesc.type == TensorType::FP16 &&
                     engine->floatingActivationOperandPrecision() == FloatingActivationOperandPrecision::FP16RNE);
                return true;
            }
        }
        return false;
    }

    int resolveRoutedSerialM1Partitions(std::uint32_t source_codebook_id, int /*n*/, int k) noexcept
    {
        const std::uint8_t policy_cb = canonicalDeviceVnniCodebookId(static_cast<std::uint8_t>(source_codebook_id));
        if (!MoEProjectionNumericalContract::ownsOrderedKPartitionTree(policy_cb))
            return 0;
        const int kb = MoEProjectionNumericalContract::orderedKPartitionsForWidth(k);
        if (kb < 1 || kb > k / 32 || kb > NativeQuantisedGroupedDecodePolicy::maximum_k_partitions)
            return 0;
        return kb;
    }

    struct VerifierHCFFNRegion
    {
        std::string previous_write;
        std::string branch_norm;
        std::string down;
        std::string activation;
        std::string up;
        std::string read;
        std::string injection;
    };

    bool discoverVerifierHCFFNReadRegion(
        const ComputeGraph &graph,
        const std::string &previous_write,
        const std::string &read_name,
        VerifierHCFFNRegion &out)
    {
        using HC = Qwen4ExpPrimitiveStage;
        const auto *read_node = graph.getNode(read_name);
        const auto *read_prim = read_node ? dynamic_cast<const HC *>(read_node->stage.get()) : nullptr;
        const auto *read_op = read_prim ? std::get_if<HC::ResidualRead>(&read_prim->getParams().operation) : nullptr;
        if (!read_op) return false;

        std::string norm_name, up_name, act_name, down_name, inj_name;
        const HC *norm_prim = nullptr;
        const GEMMStage *up_stage = nullptr;
        const HC *act_prim = nullptr;
        const GEMMStage *down_stage = nullptr;
        for (const auto &dep : read_node->dependencies)
        {
            const auto *node = graph.getNode(dep);
            if (!node) continue;
            if (const auto *prim = dynamic_cast<const HC *>(node->stage.get()))
            {
                if (const auto *n = std::get_if<HC::BranchRMSNorm>(&prim->getParams().operation);
                    n && n->output.tensor == read_op->normalized.tensor &&
                    n->output.buffer == read_op->normalized.buffer)
                {
                    if (norm_prim) return false;
                    norm_prim = prim;
                    norm_name = dep;
                }
            }
            if (const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get());
                gemm && gemm->getParams().C == read_op->gateLogits.tensor)
            {
                if (up_stage) return false;
                up_stage = gemm;
                up_name = dep;
            }
        }
        if (!norm_prim || !up_stage) return false;
        const auto *up_node = graph.getNode(up_name);
        for (const auto &dep : up_node->dependencies)
        {
            const auto *node = graph.getNode(dep);
            if (!node) continue;
            if (const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get());
                gemm && gemm->getParams().C == up_stage->getParams().A)
            {
                if (down_stage || act_prim) return false;
                down_stage = gemm;
                down_name = dep;
            }
            else if (const auto *prim = dynamic_cast<const HC *>(node->stage.get()))
            {
                if (const auto *rd = std::get_if<HC::ResidualDown>(&prim->getParams().operation);
                    rd && rd->output.tensor == up_stage->getParams().A)
                {
                    if (down_stage || act_prim) return false;
                    act_prim = prim;
                    act_name = dep;
                }
            }
        }
        if (act_prim)
        {
            const auto &rd = std::get<HC::ResidualDown>(act_prim->getParams().operation);
            const auto *act_node = graph.getNode(act_name);
            for (const auto &dep : act_node->dependencies)
            {
                const auto *node = graph.getNode(dep);
                const auto *gemm = node ? dynamic_cast<const GEMMStage *>(node->stage.get()) : nullptr;
                if (gemm && gemm->getParams().C == rd.input.tensor)
                {
                    if (down_stage) return false;
                    down_stage = gemm;
                    down_name = dep;
                }
            }
        }
        if (!down_stage) return false;

        const auto &norm_op = std::get<HC::BranchRMSNorm>(norm_prim->getParams().operation);
        for (const auto &name : graph.getExecutionOrder())
        {
            const auto *node = graph.getNode(name);
            const auto *gemm = node ? dynamic_cast<const GEMMStage *>(node->stage.get()) : nullptr;
            if (!gemm || gemm == down_stage || gemm == up_stage) continue;
            const auto &gp = gemm->getParams();
            if (gp.A == norm_op.output.tensor && gp.n == 4 && gp.k == 4 * norm_op.hidden &&
                std::find(node->dependencies.begin(), node->dependencies.end(), norm_name) != node->dependencies.end())
            {
                if (!inj_name.empty()) return false;
                inj_name = name;
            }
        }
        out = {previous_write, norm_name, down_name, act_name, up_name, read_name, inj_name};
        return true;
    }

} // namespace

/** @brief Immutable declaration of one participant-local ROCm grouped verifier HC+FFN region. */
struct ROCmGroupedVerifierHCFFNDeclaration
{
    std::shared_ptr<Binding> binding;
    MoERoutingStage::Params router;
    SharedExpertFFNStage::Params shared;
    TensorBase *shared_gate_inp = nullptr;
    TensorBase *combined_output = nullptr;
    BufferId combined_output_buffer_id = BufferId::FFN_OUTPUT;
    Qwen4ExpStageRows hc_rows{};
    float hc_eps = 1e-6f;
    int low_rank = 0;
    int routed_gate_kb = 1;
    int routed_up_kb = 1;
    int routed_down_kb = 1;
    std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> prev_write;
    Qwen4ExpPrimitiveStage::BranchRMSNorm branch_norm;
    std::optional<GEMMStage::Params> injection;
    GEMMStage::Params hc_down;
    std::optional<Qwen4ExpPrimitiveStage::ResidualDown> hc_activation;
    GEMMStage::Params hc_up;
    Qwen4ExpPrimitiveStage::ResidualRead read;
    std::string terminal_name;
    DeviceMoEWeightFormat routed_weight_format = DeviceMoEWeightFormat::NativeQuantised;
    bool floating_shared = false;
    std::optional<PeerPushBinding> inline_out_peer_push;
    std::optional<MoEExpertComputeStage::Params> single_gpu_compute;
    TensorBase *single_gpu_routed_out = nullptr;
    BufferId single_gpu_routed_out_buffer_id = BufferId::MOE_COMBINED_OUTPUT;
};

/** @brief Persistent cooperative per-layer ROCm Grouped Verifier HC+Router+Shared+Routed MoE stage. */
class ROCmRetainedGroupedVerifierHCFFNStage final
    : public IComputeStage, public IWorkspaceConsumer, public IGraphOutputDemand
{
public:
    explicit ROCmRetainedGroupedVerifierHCFFNStage(ROCmGroupedVerifierHCFFNDeclaration decl)
        : IComputeStage(decl.binding ? decl.binding->device() : decl.single_gpu_compute->device_id),
          decl_(std::move(decl))
    {
        if (!decl_.binding && !decl_.single_gpu_compute)
            throw std::invalid_argument("ROCmRetainedGroupedVerifierHCFFN requires binding or single_gpu_compute");
        const int M = rowsCount();
        const int H = modelColumns();
        const int R = decl_.low_rank;
        const int K = topKCount();

        auto addInput = [&](TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("ROCmRetainedGroupedVerifierHCFFN input must be FP32");
            if (std::none_of(inputs_.begin(), inputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                inputs_.push_back({t, id, elems * sizeof(float), {}});
        };
        auto addOutput = [&](TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("ROCmRetainedGroupedVerifierHCFFN output must be FP32");
            if (std::none_of(outputs_.begin(), outputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                outputs_.push_back({t, id, elems * sizeof(float), {}});
        };

        const std::size_t uM = static_cast<std::size_t>(M);
        const std::size_t uH = static_cast<std::size_t>(H);
        const std::size_t uR = static_cast<std::size_t>(R);
        const std::size_t uK = static_cast<std::size_t>(K);
        const std::size_t uFs = static_cast<std::size_t>(decl_.shared.intermediate);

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
        if (decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
            addOutput(decl_.hc_up.hc_residual_down->activated, decl_.hc_up.hc_residual_down->buffer, uM * uR);
        else if (decl_.hc_activation && decl_.hc_activation->output.tensor)
            addOutput(decl_.hc_activation->output.tensor, decl_.hc_activation->output.buffer, uM * uR);
        addOutput(dynamic_cast<TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id, uM * 4u * uH);
        addOutput(decl_.read.output.tensor, decl_.read.output.buffer, uM * uH);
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
        if (decl_.shared.gate_scratch)
            addOutput(decl_.shared.gate_scratch, decl_.shared.gate_scratch_buffer_id, uM * uFs);
        if (decl_.shared.up_scratch)
            addOutput(decl_.shared.up_scratch, decl_.shared.up_scratch_buffer_id, uM * uFs);
        addOutput(decl_.combined_output, decl_.combined_output_buffer_id, uM * uH);

        weights_.push_back(const_cast<TensorBase *>(decl_.branch_norm.gain.tensor));
        weights_.push_back(decl_.router.gate_weights);
        weights_.push_back(decl_.shared_gate_inp);
    }

    ComputeStageType type() const override { return ComputeStageType::MOE_SHARED_EXPERT_GATE; }
    std::string name() const override { return decl_.terminal_name; }
    bool isCollectiveStage() const override { return decl_.inline_out_peer_push.has_value(); }
    bool requiresAllreduce() const override { return isCollectiveStage(); }
    void attachInlineOutPeerPush(PeerPushBinding pp)
    {
        if (admission_)
            throw std::logic_error("ROCmRetainedGroupedVerifierHCFFN attachInlineOutPeerPush requires cold stage");
        decl_.inline_out_peer_push = pp;
    }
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
        const std::size_t bytes = totalScratchBytes();
        req.buffers.emplace_back(kPrefillHCFFNScratchBank, bytes, 64, true,
            WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
        return req;
    }

    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        if (admission_ && workspace_ != workspace)
            throw std::logic_error("ROCmRetainedGroupedVerifierHCFFN workspace changed while captured");
        workspace_ = workspace;
    }

    void unbindWorkspace() override
    {
        if (admission_)
            throw std::logic_error("ROCmRetainedGroupedVerifierHCFFN must retire before workspace unbind");
        workspace_ = nullptr;
    }

    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

    std::optional<StageDumpInfo> coldSnapshotPublicationDeclaration() const override
    {
        auto info = buildDumpInfoImpl();
        const int M = rowsCount();
        const int H = modelColumns();
        if (decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
            info.addOutput("hc_activated_down", decl_.hc_up.hc_residual_down->activated, M, decl_.low_rank);
        else if (decl_.hc_activation && decl_.hc_activation->output.tensor)
            info.addOutput("hc_activated_down", decl_.hc_activation->output.tensor, M, decl_.low_rank);
        if (auto *up_t = dynamic_cast<TensorBase *>(decl_.hc_up.C))
            info.addOutput("hc_read_logits", up_t, M, 4 * H);
        if (auto *routed_t = routedOutTensor())
            info.addOutput("routed_out", routed_t, M, H);
        if (decl_.shared.output)
            info.addOutput("shared_output", decl_.shared.output, M, H);
        if (decl_.shared.gate_scratch)
            info.addOutput("shared_gate", decl_.shared.gate_scratch, M, decl_.shared.intermediate);
        if (decl_.shared.up_scratch)
            info.addOutput("shared_up", decl_.shared.up_scratch, M, decl_.shared.intermediate);
        return info;
    }

    void sealGraphOutputDemand(
        const ComputeGraph &graph,
        const BufferArena &arena,
        std::span<const std::string> selected,
        std::uint64_t snapshot_epoch) override
    {
        const auto &order = graph.getExecutionOrder();
        const auto prod = std::find_if(order.begin(), order.end(),
            [&](const std::string &n) { return graph.getNode(n)->stage.get() == this; });
        if (prod == order.end())
            throw std::logic_error("ROCmRetainedGroupedVerifierHCFFN missing producer node in graph");
        if (output_seal_ && (output_seal_->first != graph.topologyGeneration() || output_seal_->second != snapshot_epoch))
            throw std::logic_error("ROCmRetainedGroupedVerifierHCFFN output demand generation changed");
        std::vector<FullNativeHCFFNOutputBinding> candidates;
        auto addCand = [&](FullNativeHCFFNOutputRole role, const TensorBase *t, BufferId id) {
            if (!t || !t->transferStorageOwner() || arena.getTensor(id) != t || t->size_bytes() == 0)
                return;
            for (const auto &c : candidates)
                if (c.tensor->transferStorageOwner() == t->transferStorageOwner())
                    return;
            candidates.push_back({role, *prod, t, id, 0, t->size_bytes()});
        };
        if (decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
            addCand(FullNativeHCFFNOutputRole::HCActivated, decl_.hc_up.hc_residual_down->activated,
                    decl_.hc_up.hc_residual_down->buffer);
        else if (decl_.hc_activation && decl_.hc_activation->output.tensor)
            addCand(FullNativeHCFFNOutputRole::HCActivated, decl_.hc_activation->output.tensor,
                    decl_.hc_activation->output.buffer);
        if (decl_.hc_up.c_buffer_id)
            addCand(FullNativeHCFFNOutputRole::HCUp, dynamic_cast<const TensorBase *>(decl_.hc_up.C), *decl_.hc_up.c_buffer_id);
        addCand(FullNativeHCFFNOutputRole::Routed, routedOutTensor(), routedOutBufferId());
        addCand(FullNativeHCFFNOutputRole::Shared, decl_.shared.output, decl_.shared.output_buffer_id);
        if (decl_.shared.gate_scratch)
            addCand(FullNativeHCFFNOutputRole::SharedGate, decl_.shared.gate_scratch, decl_.shared.gate_scratch_buffer_id);
        if (decl_.shared.up_scratch)
            addCand(FullNativeHCFFNOutputRole::SharedUp, decl_.shared.up_scratch, decl_.shared.up_scratch_buffer_id);

        auto obs = FullNativeHCFFNOutputDemand::none();
        auto hasCand = [&](FullNativeHCFFNOutputRole r) {
            return std::any_of(candidates.begin(), candidates.end(), [&](const auto &c) { return c.role == r; });
        };
        for (const auto &s : selected)
        {
            if (s == "hc_activated_down" && hasCand(FullNativeHCFFNOutputRole::HCActivated))
                obs = obs.with(FullNativeHCFFNOutputRole::HCActivated);
            else if (s == "hc_read_logits" && hasCand(FullNativeHCFFNOutputRole::HCUp))
                obs = obs.with(FullNativeHCFFNOutputRole::HCUp);
            else if (s == "routed_out" && hasCand(FullNativeHCFFNOutputRole::Routed))
                obs = obs.with(FullNativeHCFFNOutputRole::Routed);
            else if (s == "shared_output" && hasCand(FullNativeHCFFNOutputRole::Shared))
                obs = obs.with(FullNativeHCFFNOutputRole::Shared);
            else if (s == "shared_gate" && hasCand(FullNativeHCFFNOutputRole::SharedGate))
                obs = obs.with(FullNativeHCFFNOutputRole::SharedGate);
            else if (s == "shared_up" && hasCand(FullNativeHCFFNOutputRole::SharedUp))
                obs = obs.with(FullNativeHCFFNOutputRole::SharedUp);
        }
        auto resolved = resolveFullNativeHCFFNOutputDemand(graph, arena, *prod, candidates, obs);
        // Any role omitted from candidates (e.g. aliased storage) remains published conservatively.
        for (auto r : {FullNativeHCFFNOutputRole::HCActivated, FullNativeHCFFNOutputRole::HCUp,
                       FullNativeHCFFNOutputRole::Routed, FullNativeHCFFNOutputRole::Shared,
                       FullNativeHCFFNOutputRole::SharedGate, FullNativeHCFFNOutputRole::SharedUp})
        {
            if (!hasCand(r))
                resolved = resolved.with(r);
        }
        output_demand_ = resolved;
        output_seal_ = std::pair{graph.topologyGeneration(), snapshot_epoch};
    }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        if (!ctx || ctx->deviceId() != device() || !workspace_ ||
            workspace_->device() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            isGraphCaptureActive())
            throw std::logic_error("ROCmRetainedGroupedVerifierHCFFN requires valid participant, workspace, and cold stream");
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
        const std::size_t base_scratch = verifier_hc_ffn::groupedVerifierHCFFNScratchBytes(
            M, H, decl_.low_rank, decl_.router.num_experts,
            K, Fr, decl_.shared.intermediate, floating_routed, decl_.floating_shared);
        const std::size_t scratch_bytes = totalScratchBytes();
        scratch_ = workspace_->retainBuffer(kPrefillHCFFNScratchBank, 0, scratch_bytes);
        if (!scratch_ || !scratch_->data())
            throw std::runtime_error("ROCmRetainedGroupedVerifierHCFFN failed to retain scratch bank");
        auto *hip_stream = static_cast<hipStream_t>(stream);
        if (hipMemsetAsync(scratch_->data(), 0, rocm::grouped_verifier::kBarrierBytes, hip_stream) != hipSuccess)
            throw std::runtime_error("ROCmRetainedGroupedVerifierHCFFN failed to zero barrier counters");

        auto requireWeightPtr = [&](const TensorBase *t) -> const void * {
            if (!t || !t->gpu_data_ptr())
                throw std::runtime_error("ROCmRetainedGroupedVerifierHCFFN weight must be device-resident");
            return t->gpu_data_ptr();
        };

        verifier_hc_ffn::GroupedVerifierHCFFNInvocation inv{};
        inv.row_capacity = M;
        inv.live_rows = resolvePrefillHCFFNLiveRowsPtr(
            decl_.hc_rows.liveRows, decl_.router.active_row_count_device, device());
        inv.num_experts = decl_.router.num_experts;
        inv.top_k = K;
        inv.routed_intermediate = Fr;
        inv.shared_intermediate = decl_.shared.intermediate;
        inv.norm_topk_prob = decl_.router.norm_topk_prob;

        inv.hc.hidden = H;
        inv.hc.low_rank = decl_.low_rank;
        inv.hc.hc_eps = decl_.hc_eps;
        inv.hc.has_previous_write = decl_.prev_write.has_value();
        if (decl_.prev_write)
        {
            inv.hc.prev_write_residual = static_cast<const float *>(decl_.prev_write->residual.tensor->gpu_data_ptr());
            inv.hc.prev_write_block = static_cast<const float *>(decl_.prev_write->block.tensor->gpu_data_ptr());
            inv.hc.prev_write_gates = static_cast<const float *>(decl_.prev_write->gateLogits.tensor->gpu_data_ptr());
            inv.hc.trunk_out = static_cast<float *>(decl_.prev_write->output.tensor->gpu_data_ptr());
        }
        else
        {
            inv.hc.trunk_out = static_cast<float *>(decl_.branch_norm.input.tensor->gpu_data_ptr());
        }
        inv.hc.norm_gain = static_cast<const float *>(requireWeightPtr(decl_.branch_norm.gain.tensor));
        inv.hc.normalized_out = static_cast<float *>(decl_.branch_norm.output.tensor->gpu_data_ptr());

        if (decl_.injection)
        {
            auto *eng = decl_.injection->prepared_store->gemmKernel(*decl_.injection->prepared_ref);
            if (!exportVerifierHCFFNMatrixOperand(eng, 4, 4 * H, true, false, inv.hc.injection))
                throw std::runtime_error("ROCmRetainedGroupedVerifierHCFFN failed to export hc_injection");
            inv.hc.injection_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.injection->C)->gpu_data_ptr());
        }
        const bool two_term_up = decl_.hc_up.hc_residual_down.has_value();
        if (!exportVerifierHCFFNMatrixOperand(
                decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref),
                decl_.low_rank, 4 * H, true, false, inv.hc.hc_down) ||
            !exportVerifierHCFFNMatrixOperand(
                decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref),
                4 * H, decl_.low_rank, true, two_term_up, inv.hc.hc_up))
            throw std::runtime_error("ROCmRetainedGroupedVerifierHCFFN failed to export HC operands");
        inv.hc.two_term_up = two_term_up &&
            (inv.hc.hc_up.encoding == verifier_hc_ffn::WeightEncoding::NativeQuantised);
        inv.hc.raw_down_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.hc_down.C)->gpu_data_ptr());
        inv.hc.activated_down_out = output_demand_.contains(FullNativeHCFFNOutputRole::HCActivated)
            ? (decl_.hc_activation
                   ? static_cast<float *>(decl_.hc_activation->output.tensor->gpu_data_ptr())
                   : ((decl_.hc_up.hc_residual_down && decl_.hc_up.hc_residual_down->activated)
                          ? static_cast<float *>(decl_.hc_up.hc_residual_down->activated->gpu_data_ptr())
                          : inv.hc.raw_down_out))
            : nullptr;
        inv.hc.read_logits_out = static_cast<float *>(dynamic_cast<TensorBase *>(decl_.hc_up.C)->gpu_data_ptr());
        inv.hc.optional_read_logits_omittable = !output_demand_.contains(FullNativeHCFFNOutputRole::HCUp);
        inv.hc.mixed_out = static_cast<float *>(decl_.read.output.tensor->gpu_data_ptr());

        const auto rtype = decl_.router.gate_weights->native_type();
        if (rtype == TensorType::FP16) inv.router_weights.encoding = verifier_hc_ffn::WeightEncoding::FP16;
        else if (rtype == TensorType::FP32) inv.router_weights.encoding = verifier_hc_ffn::WeightEncoding::FP32;
        else if (rtype == TensorType::BF16) inv.router_weights.encoding = verifier_hc_ffn::WeightEncoding::BF16;
        else throw std::runtime_error("ROCmRetainedGroupedVerifierHCFFN unsupported router weight dtype");
        inv.router_weights.floating_weights = requireWeightPtr(decl_.router.gate_weights);
        inv.router_weights.n = decl_.router.num_experts;
        inv.router_weights.k = H;
        inv.routing_indices_out = static_cast<float *>(decl_.router.output_indices->gpu_data_ptr());
        inv.routing_weights_out = static_cast<float *>(decl_.router.output_weights->gpu_data_ptr());

        if (!exportVerifierHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_gate),
                decl_.shared.intermediate, H, true, false, inv.shared_gate, true) ||
            !exportVerifierHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_up),
                decl_.shared.intermediate, H, true, false, inv.shared_up, true) ||
            !exportVerifierHCFFNMatrixOperand(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_down),
                H, decl_.shared.intermediate, true, false, inv.shared_down, true))
            throw std::runtime_error("ROCmRetainedGroupedVerifierHCFFN failed to export shared expert operands");
        inv.shared_gate_inp = static_cast<const float *>(requireWeightPtr(decl_.shared_gate_inp));
        inv.shared_gate_scratch = (decl_.shared.gate_scratch && output_demand_.contains(FullNativeHCFFNOutputRole::SharedGate))
            ? static_cast<float *>(decl_.shared.gate_scratch->gpu_data_ptr()) : nullptr;
        inv.shared_up_scratch = (decl_.shared.up_scratch && output_demand_.contains(FullNativeHCFFNOutputRole::SharedUp))
            ? static_cast<float *>(decl_.shared.up_scratch->gpu_data_ptr()) : nullptr;
        inv.shared_output = output_demand_.contains(FullNativeHCFFNOutputRole::Shared)
            ? static_cast<float *>(decl_.shared.output->gpu_data_ptr()) : nullptr;

        if (decl_.single_gpu_compute)
            ensureROCmSingleGPULocalMoERuntimeBankPrepared(*decl_.single_gpu_compute, H, Fr, stream);
        IMoERuntimeTable *const rt = runtimeTable();
        inv.runtime_layer = rt ? rt->deviceLayerState(layerIndex()) : nullptr;
        if (!inv.runtime_layer)
            throw std::runtime_error("ROCmRetainedGroupedVerifierHCFFN missing device runtime layer state");
        inv.routed_weight_format = decl_.routed_weight_format;
        inv.routed_gate_k_partitions = decl_.routed_gate_kb;
        inv.routed_up_k_partitions = decl_.routed_up_kb;
        inv.routed_down_k_partitions = decl_.routed_down_kb;

        std::uint64_t gu_mask = 0u, dn_mask = 0u;
        if (decl_.binding)
        {
            const auto &p = decl_.binding->params;
            if (!floating_routed)
            {
                for (const auto &desc : decl_.binding->descriptors)
                {
                    if (desc.gate.valid()) gu_mask |= (1ull << desc.gate.codebook_id);
                    if (desc.up.valid())   gu_mask |= (1ull << desc.up.codebook_id);
                    if (desc.down.valid()) dn_mask |= (1ull << desc.down.codebook_id);
                }
                if (gu_mask == 0u || dn_mask == 0u)
                {
                    gu_mask |= decl_.binding->descriptor_declaration.nativeGateUpEnvelope().execution_codebook_mask;
                    dn_mask |= decl_.binding->descriptor_declaration.nativeDownEnvelope().execution_codebook_mask;
                }
            }
            inv.route_partials = static_cast<float *>(dynamic_cast<TensorBase *>(p.route_partials.tensor)->gpu_data_ptr());
        }
        else
        {
            const auto &c = *decl_.single_gpu_compute;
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
                        throw std::runtime_error("ROCmRetainedGroupedVerifierHCFFN SingleGPU requires NativeQuantised experts");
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

        inv.routed_out = output_demand_.contains(FullNativeHCFFNOutputRole::Routed)
            ? static_cast<float *>(routedOutTensor()->gpu_data_ptr()) : nullptr;
        inv.combined_out = static_cast<float *>(decl_.combined_output->gpu_data_ptr());
        if (decl_.inline_out_peer_push)
        {
            inv.inline_out_peer_push_enabled = true;
            inv.inline_out_peer_push = *decl_.inline_out_peer_push;
        }
        inv.scratch = scratch_->data();
        inv.scratch_bytes = base_scratch;

        verifier_hc_ffn::GroupedVerifierHCFFNAdmission adm{};
        const hipError_t st = verifier_hc_ffn::prepareROCmGroupedVerifierHCFFN(inv, device().ordinal, adm);
        if (st != hipSuccess)
            throw std::runtime_error("ROCmRetainedGroupedVerifierHCFFN admission failed: " +
                                     std::string(hipGetErrorString(st)));

        prepared_stream_ = stream;
        workspace_id_ = workspace_->id();
        admission_ = adm;
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ctx || ctx->deviceId() != device() || !admission_)
            throw std::logic_error("ROCmRetainedGroupedVerifierHCFFN executed without valid admission");
        const auto execution = gpuExecution();
        validateStorage(execution.nativeStream());
        for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
        for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
        const hipError_t st = verifier_hc_ffn::launchROCmGroupedVerifierHCFFN(
            *admission_, static_cast<hipStream_t>(execution.nativeStream()));
        if (st != hipSuccess)
            throw std::runtime_error("ROCmRetainedGroupedVerifierHCFFN launch failed: " +
                                     std::string(hipGetErrorString(st)));
        for (const auto &out : outputs_) execution.publish(out.tensor);
        PerfStatsCollector::addCounter("qfn_verifier_megakernel",
            "rocm_grouped_verifier_hc_ffn_launched", 1.0,
            "graph_capture", device().toString(),
            {{"layer", std::to_string(layerIndex())},
             {"compat", admission_->uses_general_compat_shard ? "1" : "0"},
             {"grid", std::to_string(admission_->grid_blocks)}});
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x56484346464e3232ull;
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
        mix(reinterpret_cast<std::uintptr_t>(decl_.combined_output));
        mix(reinterpret_cast<std::uintptr_t>(decl_.shared_gate_inp));
        mix(static_cast<std::uint64_t>(output_demand_.bits()));
        mix(static_cast<std::uint64_t>(decl_.inline_out_peer_push.has_value() ? 1u : 0u));
        if (decl_.inline_out_peer_push)
        {
            const auto &pp = *decl_.inline_out_peer_push;
            mix(reinterpret_cast<std::uintptr_t>(pp.endpoints));
            mix(reinterpret_cast<std::uintptr_t>(pp.abort));
            mix(static_cast<std::uint64_t>(pp.rank));
            mix(static_cast<std::uint64_t>(pp.layout.participants));
            mix(static_cast<std::uint64_t>(pp.layout.blocks));
            mix(static_cast<std::uint64_t>(pp.layout.bank_elements));
            mix(static_cast<std::uint64_t>(pp.layout.flag_stride));
        }
        if (admission_)
        {
            mix(reinterpret_cast<std::uintptr_t>(admission_->function));
            mix(admission_->grid_blocks);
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
        info.addScalarInt("rocm_grouped_verifier_hc_ffn", 1);
        info.addScalarInt("layer", layerIndex());
        info.addOutput("combined_out", decl_.combined_output,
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
    TensorBase *routedOutTensor() const noexcept { return decl_.binding ? dynamic_cast<TensorBase *>(decl_.binding->params.output.tensor) : decl_.single_gpu_routed_out; }
    BufferId routedOutBufferId() const noexcept { return decl_.binding ? decl_.binding->params.output.id : decl_.single_gpu_routed_out_buffer_id; }

    std::size_t totalScratchBytes() const noexcept
    {
        const std::size_t base = verifier_hc_ffn::groupedVerifierHCFFNScratchBytes(
            rowsCount(), modelColumns(), decl_.low_rank, decl_.router.num_experts,
            topKCount(), routedIntermediate(), decl_.shared.intermediate,
            deviceMoEWeightFormatIsFloating(decl_.routed_weight_format),
            decl_.floating_shared);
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
            throw std::logic_error("ROCmRetainedGroupedVerifierHCFFN workspace/stream identity changed");
        IMoERuntimeTable *const rt = runtimeTable();
        if (!rt || rt->deviceLayerState(layerIndex()) !=
            admission_->invocation.runtime_layer)
            throw std::logic_error("ROCmRetainedGroupedVerifierHCFFN runtime layer storage changed");
        for (const auto &in : inputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.bytes);
        for (const auto &out : outputs_)
            TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.bytes);
    }

    ROCmGroupedVerifierHCFFNDeclaration decl_;
    std::vector<Port> inputs_;
    std::vector<Port> outputs_;
    std::vector<TensorBase *> weights_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::shared_ptr<const WorkspaceBufferLease> scratch_;
    void *prepared_stream_ = nullptr;
    std::uint64_t workspace_id_ = 0;
    FullNativeHCFFNOutputDemand output_demand_ = FullNativeHCFFNOutputDemand::all();
    std::optional<std::pair<std::uint64_t, std::uint64_t>> output_seal_;
    std::optional<verifier_hc_ffn::GroupedVerifierHCFFNAdmission> admission_;
};

#endif // HAVE_ROCM
