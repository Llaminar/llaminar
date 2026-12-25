/**
 * @file MoEIntermediateShardCUDAGroupedVerifierHCFFNStage.inc
 * @brief Persistent cooperative per-layer CUDA M = 1..16 HC+Router+Shared+Routed MoE FFN stage.
 *
 * Covers pure-CUDA IntermediateShard M1 Decode, MTPCondition (M=1), GroupedMTPVerifier (M=1..16),
 * and 1L mtp_decode_sidecar/chained FFN (blk.48) with 0-ULP serial-M1 bit-equivalence across
 * all 19 NativeQuantised codebooks and 14 Unsloth mixes.
 */

#ifdef HAVE_CUDA

namespace cuda_verifier_hc_ffn = cuda::grouped_verifier_hc_ffn;

namespace
{
    constexpr const char *kCUDAGroupedVerifierHCFFNScratchBank = "qfn_cuda_megakernel_scratch";

    bool bindCUDAVerifierHCFFNProjection(
        ITensorGemm *engine,
        float *output,
        int n,
        int k,
        int sm_count,
        cuda_verifier_hc_ffn::VerifierProjection &proj)
    {
        proj = {};
        if (!engine) return false;
        DeviceNativeQuantisedMatrixDesc desc{};
        if (engine->exportNativeQuantisedMatrixDesc(desc) &&
            desc.valid() && desc.n == n && desc.k == k &&
            desc.source_identity_present)
        {
            const int cb = desc.codebook_id;
            if (cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 24 || cb == 25 || cb == 26)
            {
                int ordered = 0, partitions = 0;
                if (!cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                        desc.source_codebook_id, n, k, sm_count, &ordered, &partitions) ||
                    partitions <= 0 || partitions > k / 32 || (!ordered && partitions != 1))
                    return false;
                proj.encoding = cuda_verifier_hc_ffn::WeightEncoding::NativeQuantised;
                proj.weights = desc;
                proj.output = output;
                proj.k_partitions = partitions;
                proj.blocks_per_partition = (k / 32 + partitions - 1) / partitions;
                proj.ordered_kpar = (ordered != 0);
                return true;
            }
        }
        ContiguousFloatingPointWeightDescriptor fdesc{};
        if (engine->exportContiguousFloatingPointWeights(fdesc) &&
            fdesc.valid() && fdesc.n == n && fdesc.k == k)
        {
            if (fdesc.type == TensorType::FP16) proj.encoding = cuda_verifier_hc_ffn::WeightEncoding::FP16;
            else if (fdesc.type == TensorType::BF16) proj.encoding = cuda_verifier_hc_ffn::WeightEncoding::BF16;
            else if (fdesc.type == TensorType::FP32) proj.encoding = cuda_verifier_hc_ffn::WeightEncoding::FP32;
            else return false;
            proj.floating_weights = fdesc.data;
            proj.float_n = n;
            proj.float_k = k;
            proj.output = output;
            proj.k_partitions = 1;
            proj.blocks_per_partition = 1;
            proj.ordered_kpar = false;
            return true;
        }
        return false;
    }

    bool exportCUDAVerifierHCFFNFloatOperand(
        ITensorGemm *engine,
        int n,
        int k,
        cuda_verifier_hc_ffn::PrefillMatrixOperand &out)
    {
        if (!engine) return false;
        ContiguousFloatingPointWeightDescriptor fdesc{};
        if (!engine->exportContiguousFloatingPointWeights(fdesc) ||
            !fdesc.valid() || fdesc.n != n || fdesc.k != k)
            return false;
        if (fdesc.type == TensorType::FP16) out.encoding = cuda_verifier_hc_ffn::WeightEncoding::FP16;
        else if (fdesc.type == TensorType::BF16) out.encoding = cuda_verifier_hc_ffn::WeightEncoding::BF16;
        else if (fdesc.type == TensorType::FP32) out.encoding = cuda_verifier_hc_ffn::WeightEncoding::FP32;
        else return false;
        out.quantised = {};
        out.floating_weights = fdesc.data;
        out.n = n;
        out.k = k;
        return true;
    }
} // namespace

class CUDARetainedGroupedVerifierHCFFNStage final : public IComputeStage, public IWorkspaceConsumer
{
public:
    explicit CUDARetainedGroupedVerifierHCFFNStage(CUDAPrefillHCFFNDeclaration decl)
        : IComputeStage(decl.binding ? decl.binding->device() : decl.single_gpu_compute->device_id),
          decl_(std::move(decl))
    {
        if (!decl_.binding && !decl_.single_gpu_compute)
            throw std::invalid_argument("CUDARetainedGroupedVerifierHCFFN requires binding or single_gpu_compute");
        const int M = rowsCount();
        const int H = modelColumns();
        const int R = decl_.low_rank;
        const int K = topKCount();

        auto addInput = [&](TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("CUDARetainedGroupedVerifierHCFFN input must be FP32");
            if (std::none_of(inputs_.begin(), inputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                inputs_.push_back({t, id, elems * sizeof(float), {}});
        };
        auto addOutput = [&](TensorBase *t, BufferId id, std::size_t elems) {
            if (!t || t->native_type() != TensorType::FP32)
                throw std::invalid_argument("CUDARetainedGroupedVerifierHCFFN output must be FP32");
            if (std::none_of(outputs_.begin(), outputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                outputs_.push_back({t, id, elems * sizeof(float), {}});
        };

        const std::size_t uM = static_cast<std::size_t>(M);
        const std::size_t uH = static_cast<std::size_t>(H);
        const std::size_t uR = static_cast<std::size_t>(R);
        const std::size_t uK = static_cast<std::size_t>(K);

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
        const std::size_t bytes = totalScratchBytes();
        req.buffers.emplace_back(kCUDAGroupedVerifierHCFFNScratchBank, bytes, 64, true,
            WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
        return req;
    }

    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        if (admission_ && workspace_ != workspace)
            throw std::logic_error("CUDARetainedGroupedVerifierHCFFN workspace changed while captured");
        workspace_ = workspace;
    }

    void unbindWorkspace() override
    {
        if (admission_)
            throw std::logic_error("CUDARetainedGroupedVerifierHCFFN must retire before workspace unbind");
        workspace_ = nullptr;
    }

    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        if (!ctx || ctx->deviceId() != device() || !workspace_ ||
            workspace_->device() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
            isGraphCaptureActive())
            throw std::logic_error("CUDARetainedGroupedVerifierHCFFN requires valid participant, workspace, and cold stream");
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
        const auto &hw = cudaHardwareMetadata().at(device().ordinal);

        for (auto &in : inputs_)
            in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.bytes);
        for (auto &out : outputs_)
            out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.bytes);

        const std::size_t base_scratch = cuda_verifier_hc_ffn::groupedVerifierHCFFNScratchBytes(
            M, H, decl_.low_rank, decl_.router.num_experts,
            K, Fr, decl_.shared.intermediate);
        const std::size_t scratch_bytes = totalScratchBytes();
        scratch_ = workspace_->retainBuffer(kCUDAGroupedVerifierHCFFNScratchBank, 0, scratch_bytes);
        if (!scratch_ || !scratch_->data())
            throw std::runtime_error("CUDARetainedGroupedVerifierHCFFN failed to retain scratch bank");

        auto requireWeightPtr = [&](const TensorBase *t) -> const void * {
            if (!t || !t->gpu_data_ptr())
                throw std::runtime_error("CUDARetainedGroupedVerifierHCFFN weight must be device-resident before capture");
            return t->gpu_data_ptr();
        };

        cuda_verifier_hc_ffn::GroupedVerifierHCFFNInvocation inv{};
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
            inv.hc_injection_out = static_cast<float *>(decl_.injection->C->gpu_data_ptr());
            if (!exportCUDAVerifierHCFFNFloatOperand(eng, 4, 4 * H, inv.hc_injection))
            {
                inv.hc_injection.encoding = cuda_verifier_hc_ffn::WeightEncoding::NativeQuantised;
                if (!bindCUDAVerifierHCFFNProjection(eng, inv.hc_injection_out, 4, 4 * H, hw.sm_count, inv.hc_injection_quant))
                    throw std::runtime_error("CUDARetainedGroupedVerifierHCFFN failed to bind hc_injection operand");
            }
        }

        if (!bindCUDAVerifierHCFFNProjection(
                decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref),
                static_cast<float *>(decl_.hc_down.C->gpu_data_ptr()),
                decl_.low_rank, 4 * H, hw.sm_count, inv.hc_down))
            throw std::runtime_error("CUDARetainedGroupedVerifierHCFFN failed to bind hc_down operand");
        inv.hc_activated_down_out = static_cast<float *>(
            decl_.hc_activation
                ? decl_.hc_activation->output.tensor->gpu_data_ptr()
                : (decl_.hc_up.hc_residual_down ? decl_.hc_up.hc_residual_down->activated->gpu_data_ptr() : decl_.hc_down.C->gpu_data_ptr()));
        {
            auto *up_eng = decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref);
            if (!(up_eng && up_eng->exportNativeQuantisedMatrixDesc(inv.hc_up_weights) &&
                  inv.hc_up_weights.valid() && inv.hc_up_weights.n == 4 * H && inv.hc_up_weights.k == decl_.low_rank))
            {
                inv.hc_up_weights = {};
                if (!exportCUDAVerifierHCFFNFloatOperand(up_eng, 4 * H, decl_.low_rank, inv.hc_up_float))
                    throw std::runtime_error("CUDARetainedGroupedVerifierHCFFN failed to bind hc_up operand");
            }
        }
        inv.hc_read_logits_out = static_cast<float *>(decl_.hc_up.C->gpu_data_ptr());
        inv.hc_mixed_out = static_cast<float *>(decl_.read.output.tensor->gpu_data_ptr());
        inv.ffn_norm_gain = nullptr;
        inv.ffn_normalized_out = nullptr;

        const auto rtype = decl_.router.gate_weights->native_type();
        const void *router_src_ptr = requireWeightPtr(decl_.router.gate_weights);
        if (rtype == TensorType::FP16 || rtype == TensorType::FP32 || rtype == TensorType::BF16)
        {
            // Keep FP32 router activations across all floating weight encodings (`X32 x W16` on FP16),
            // matching CUDARetainedPrefillHCFFN (`persistentF32x16TC`) and eliminating FP16 activation truncation flips.
            inv.router_weights_alt.encoding = (rtype == TensorType::FP32)
                ? cuda_verifier_hc_ffn::WeightEncoding::FP32
                : (rtype == TensorType::FP16
                       ? cuda_verifier_hc_ffn::WeightEncoding::FP16
                       : cuda_verifier_hc_ffn::WeightEncoding::BF16);
            inv.router_weights_alt.floating_weights = router_src_ptr;
            inv.router_weights_alt.n = decl_.router.num_experts;
            inv.router_weights_alt.k = H;
        }
        else
        {
            throw std::runtime_error("CUDARetainedGroupedVerifierHCFFN unsupported router weight dtype");
        }
        inv.routing_indices_out = static_cast<float *>(decl_.router.output_indices->gpu_data_ptr());
        inv.routing_weights_out = static_cast<float *>(decl_.router.output_weights->gpu_data_ptr());

        if (!bindCUDAVerifierHCFFNProjection(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_gate),
                nullptr, decl_.shared.intermediate, H, hw.sm_count, inv.shared_gate) ||
            !bindCUDAVerifierHCFFNProjection(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_up),
                nullptr, decl_.shared.intermediate, H, hw.sm_count, inv.shared_up) ||
            !bindCUDAVerifierHCFFNProjection(
                decl_.shared.prepared_store->gemmKernel(*decl_.shared.prepared_ref_down),
                static_cast<float *>(decl_.shared.output->gpu_data_ptr()),
                H, decl_.shared.intermediate, hw.sm_count, inv.shared_down))
            throw std::runtime_error("CUDARetainedGroupedVerifierHCFFN failed to bind shared expert operands");
        inv.shared_gate_inp = static_cast<const float *>(requireWeightPtr(decl_.gate.gate_inp));
        inv.shared_output = static_cast<float *>(decl_.shared.output->gpu_data_ptr());

        if (decl_.single_gpu_compute)
            ensureSingleGPULocalMoERuntimeBankPrepared(*decl_.single_gpu_compute, H, Fr, stream, true);
        IMoERuntimeTable *const rt = runtimeTable();
        inv.runtime_layer = rt ? rt->deviceLayerState(layerIndex()) : nullptr;
        if (!inv.runtime_layer)
            throw std::runtime_error("CUDARetainedGroupedVerifierHCFFN missing device runtime layer state");
        std::uint64_t gu_mask = 0u, dn_mask = 0u;
        bool saw_routed_floating = false;
        if (decl_.binding)
        {
            const auto &p = decl_.binding->params;
            if (deviceMoEWeightFormatIsFloating(decl_.binding->format))
            {
                saw_routed_floating = true;
            }
            else
            {
                for (const auto &desc : decl_.binding->descriptors)
                {
                    if (deviceMoEWeightFormatIsFloating(desc.weight_format))
                    {
                        saw_routed_floating = true;
                        continue;
                    }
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
            inv.routed_out = static_cast<float *>(p.output.tensor->gpu_data_ptr());
        }
        else
        {
            const auto &c = *decl_.single_gpu_compute;
            for (std::size_t e = 0u; e < c.prepared_gate_gemm.size(); ++e)
            {
                if (!c.prepared_gate_gemm[e] || !c.prepared_up_gemm[e] || !c.prepared_down_gemm[e])
                    continue;
                DeviceMoEExpertDescriptor desc{};
                if (!exportDeviceMoEExpertWeightDescriptors(
                        c.prepared_gate_gemm[e], c.prepared_up_gemm[e], c.prepared_down_gemm[e],
                        H, Fr, desc))
                    throw std::runtime_error("CUDARetainedGroupedVerifierHCFFN SingleGPU failed to export expert descriptors");
                if (deviceMoEWeightFormatIsFloating(desc.weight_format))
                {
                    saw_routed_floating = true;
                    continue;
                }
                if (desc.weight_format != DeviceMoEWeightFormat::NativeQuantised)
                    throw std::runtime_error("CUDARetainedGroupedVerifierHCFFN SingleGPU unsupported expert format");
                if (desc.gate.valid()) gu_mask |= (1ull << desc.gate.codebook_id);
                if (desc.up.valid())   gu_mask |= (1ull << desc.up.codebook_id);
                if (desc.down.valid()) dn_mask |= (1ull << desc.down.codebook_id);
            }
            if (!saw_routed_floating)
            {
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
            inv.routed_out = static_cast<float *>(decl_.single_gpu_routed_out->gpu_data_ptr());
        }
        inv.routed_gate_up_codebook_mask = gu_mask;
        inv.routed_down_codebook_mask = dn_mask;
        inv.routed_has_floating = saw_routed_floating;
        inv.routed_gate_up_k_partitions = std::min(CUDAMoEBatchInvariantPolicy::gate_up_k_partitions, H / 32);
        inv.routed_down_k_partitions = std::min(CUDAMoEBatchInvariantPolicy::down_k_partitions, Fr / 32);

        inv.combined_out = static_cast<float *>(decl_.gate.combined_output->gpu_data_ptr());

        inv.scratch = scratch_->data();
        inv.scratch_bytes = base_scratch;

        workspace_id_ = workspace_->id();
        admission_ = cuda_verifier_hc_ffn::prepareCUDAGroupedVerifierHCFFN(device(), inv, workspace_id_);
        prepared_stream_ = stream;
        validateStorage(stream);
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        if (!ctx || ctx->deviceId() != device() || !admission_)
            throw std::logic_error("CUDARetainedGroupedVerifierHCFFN executed without valid admission");
        const auto execution = gpuExecution();
        validateStorage(execution.nativeStream());
        for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
        for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
        cuda_verifier_hc_ffn::launchCUDAGroupedVerifierHCFFN(*admission_, execution.nativeStream(), workspace_id_);
        for (const auto &out : outputs_) execution.publish(out.tensor);
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_grouped_verifier_hc_ffn_launched", 1.0,
            "graph_capture", device().toString(),
            {{"layer", std::to_string(layerIndex())},
             {"rows", std::to_string(rowsCount())},
             {"compat", admission_->shard == cuda_verifier_hc_ffn::PrefillHCFFNCodebookShard::GeneralCompat ? "1" : "0"},
             {"grid", std::to_string(admission_->grid)}});
        return true;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        std::uint64_t h = kFNV1a64OffsetBasis ^ 0x4756484346464e31ull;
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
        mix(reinterpret_cast<std::uintptr_t>(decl_.gate.combined_output));
        mix(reinterpret_cast<std::uintptr_t>(decl_.gate.gate_inp));
        if (admission_)
        {
            mix(static_cast<std::uint64_t>(admission_->shard));
            mix(admission_->grid);
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
            mix(static_cast<std::uint64_t>(admission_->invocation.routed_has_floating));
            mix(static_cast<std::uint64_t>(admission_->invocation.hc_down.encoding));
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.hc_down.floating_weights));
            mix(static_cast<std::uint64_t>(admission_->invocation.hc_up_float.encoding));
            mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.hc_up_float.floating_weights));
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
        setGPUStream(nullptr);
    }

    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo info;
        info.addScalarInt("cuda_grouped_verifier_hc_ffn", 1);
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
        const std::size_t base = cuda_verifier_hc_ffn::groupedVerifierHCFFNScratchBytes(
            rowsCount(), modelColumns(), decl_.low_rank, decl_.router.num_experts,
            topKCount(), routedIntermediate(), decl_.shared.intermediate);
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
            throw std::logic_error("CUDARetainedGroupedVerifierHCFFN workspace/stream identity changed");
        IMoERuntimeTable *const rt = runtimeTable();
        if (!rt || rt->deviceLayerState(layerIndex()) !=
            admission_->invocation.runtime_layer)
            throw std::logic_error("CUDARetainedGroupedVerifierHCFFN runtime layer storage changed");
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
    std::optional<cuda_verifier_hc_ffn::GroupedVerifierHCFFNAdmission> admission_;
};

#endif // HAVE_CUDA
