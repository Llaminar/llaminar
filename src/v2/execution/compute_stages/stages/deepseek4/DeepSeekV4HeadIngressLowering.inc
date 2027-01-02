/**
 * @file DeepSeekV4HeadIngressLowering.inc
 * @brief Contract the dense TP head after the original last FFN collective.
 *
 * Included in DeepSeekV4DecodeIngressLowering.cpp to share its prepared matrix
 * contract. Only the original normalized head result and in-place trunk leave
 * the region. The old selected-row copy has no users outside the region.
 */
namespace
{
    class RetainedHeadIngress final : public IComputeStage, public IWorkspaceConsumer,
        public ICapturedCoResidentStage, public ICUDANativeArrivalCaptureStage
    {
        enum class Access { Input, Output, InOut, Weight };
        struct Root
        {
            TensorBase *tensor;
            BufferId buffer;
            Access access;
            std::shared_ptr<const CapturedDeviceStorageLease> lease;
        };
    public:
        /** @brief The original typed primitives already prove per-operand shapes.
         * Cross-check the edges and reject any new alias before changing the DAG. */
        RetainedHeadIngress(DeviceId device, DeviceRowRange rows, PriorFFN prior, Projection mixer,
            Primitive::HCRead head, const std::int32_t *selected, std::optional<DSparkPrefillHCTapeBinding> tape = {})
            : IComputeStage(device), rows_(rows), prior_(prior), mix_(std::move(mixer)), head_(head), selected_(selected),
              tape_(std::move(tape))
        {
            const auto &w = prior_.write;
            require(!prior_.sum || (rows.physicalRows() == 1 && !rows.countOwner() && !selected_ && !tape_),
                "DeepSeek-V4 head ingress receives its FFN sum only for one fixed decode row");
            const auto live = mix_.prefill_live_rows;
            require(live.has_value() == (!selected_ && rows.countOwner() != nullptr) &&
                (!live || live->captureIdentity() == rows.captureIdentity()),
                "DeepSeek-V4 terminal mixer lost its original counted rows");
            // Live-row ownership is now sealed by the single grid selector.
            mix_.prefill_live_rows.reset();
            require(originalProjection(mix_, selected ? 1 : rows.physicalRows()) && mix_.device_id == device &&
                !mix_.transpose_B && mix_.output_range.empty() && head.head && head.gain &&
                !head.post && !head.comb && !head.mixed && head.hc == w.hc && head.hidden == w.hidden &&
                w.output.tensor == w.trunk.tensor && w.output.buffer == w.trunk.buffer && !w.output.byteOffset &&
                mix_.A == head.trunk.tensor && mix_.a_buffer_id == head.trunk.buffer && !head.trunk.byteOffset &&
                mix_.k == w.hc * w.hidden && mix_.n == w.hc && mix_.C == head.mixes.tensor &&
                mix_.c_buffer_id == head.mixes.buffer && (selected || (w.output.tensor == head.trunk.tensor &&
                w.output.buffer == head.trunk.buffer)), "DeepSeek-V4 terminal FFN and head do not form one HC region");
            // Do not turn a different GEMM policy into a fixed-order head by contraction.
            // Single rows keep Ordinary, even inside a counted multi-row bucket.
            require(mix_.prefill_projection_arithmetic == headMixStageArithmetic(
                headMixSourceArithmetic(mix_.B->native_type()), mix_.m, device),
                "DeepSeek-V4 terminal mixer differs from its frozen source arithmetic");
            const auto add = [&](FloatBinding b, Access access) {
                require(b.tensor && !b.byteOffset && b.tensor->native_type() == TensorType::FP32 &&
                    std::none_of(roots_.begin(), roots_.end(), [&](const auto &root) {
                        return root.tensor == b.tensor || root.buffer == b.buffer;
                    }), "DeepSeek-V4 terminal HC cannot alias an independent source");
                roots_.push_back({b.tensor, b.buffer, access, {}});
            };
            add(w.trunk, Access::InOut);
            add(w.block, Access::Input);
            if (prior_.routed) add(*prior_.routed, Access::Input);
            if (const auto &s = prior_.cohort; s && s->slots) add({*s->slots, s->slotBuffer}, Access::Input);
            add(w.post, Access::Input);
            add(w.comb, Access::Input);
            add(head.mixes, Access::Output);
            add(head.output, Access::Output);
            if (tape_)
            {
                require((rows.countOwner() ? tape_->rows && *tape_->rows == rows.captureIdentity()
                                           : !tape_->rows && tape_->window >= rows.physicalRows()) &&
                    tape_->root.buffer == deepseek4::DSPARK_CONTEXT_CAPTURE && tape_->root.tensor &&
                    tape_->window > 0 && tape_->ordinal >= 0 && tape_->ordinal < tape_->layers &&
                    tape_->root.tensor->shape() == std::vector<std::size_t>{static_cast<std::size_t>(tape_->window),
                        static_cast<std::size_t>(tape_->layers) * w.hidden},
                    "DeepSeek-V4 terminal tape needs the trunk rows and the original capture root");
                add(tape_->root, Access::Output);
            }
            for (auto weight : {head.scale, head.base, *head.gain})
                roots_.push_back({const_cast<TensorBase *>(weight.tensor), BufferId::_COUNT, Access::Weight, {}});
            if (hopperIngressSourceEncoding(mix_.B->native_type()) == HopperIngressWeight::Packed)
                codesCount_ = static_cast<std::size_t>(mix_.m) * mix_.k;
        }

        ComputeStageType type() const override { return ComputeStageType::MODEL_COMPUTE; }
        const char *stageTypeName() const override { return "DEEPSEEK_V4_HC_READ"; }
        bool isCollectiveStage() const override { return prior_.cohort.has_value(); }
        bool requiresAllreduce() const override { return isCollectiveStage(); }
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        {
            return isCollectiveStage() ? CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer
                                       : CollectiveGraphCaptureAuthority::RuntimeBackend;
        }
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
        bool supportsPaddedPrefillRealLengthContract() const override { return rows_.countOwner() != nullptr; }
        bool supportsLazyPrefillGraphCapturePreflight() const override { return rows_.countOwner() != nullptr; }
        std::size_t cudaLiveArrivalSites() const noexcept override { return rows_.countOwner() ? 1u : 0u; }
        bool isGraphCapturable() const override { return program_.has_value(); }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo out;
            out.addOutput("output", head_.output.tensor, mix_.m, head_.hidden);
            return out;
        }
        StageBufferContract bufferContract() const override
        {
            auto contract = StageBufferContract::build();
            for (const auto &r : roots_)
                switch (r.access)
                {
                case Access::Input: contract.addInput(r.buffer); break;
                case Access::Output: contract.addOutput(r.buffer); break;
                case Access::InOut: contract.addInOut(r.buffer); break;
                case Access::Weight: contract.addWeight(r.tensor); break;
                }
            contract.addPreparedWeight(const_cast<ITensor *>(mix_.B), mix_.prepared_store, *mix_.prepared_ref);
            return contract;
        }
        bool validatePreparedWeights(std::string *error) const override
        {
            const auto binding = mix_.prepared_store->binding(*mix_.prepared_ref);
            if (binding && binding->immutable && binding->tensor == mix_.B &&
                mix_.prepared_store->gemmKernel(*mix_.prepared_ref)) return true;
            if (error) *error = "DeepSeek-V4 missing original terminal mixer";
            return false;
        }
        /** @return Only packed matrices use the original K32 arena bank. */
        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            WorkspaceRequirements out;
            if (codesCount_) out.buffers = {{GemmWorkspaceBuffers::QUANT_A, codesCount_, 256u, true},
                {GemmWorkspaceBuffers::SCALES_A_BLOCKWISE, codesCount_ / 32u * sizeof(float), 256u, true}};
            return out;
        }
        void bindWorkspace(DeviceWorkspaceManager *w) override
        {
            require(!program_ || w == workspace_, "DeepSeek-V4 cannot replace a live head workspace");
            workspace_ = w;
        }
        void unbindWorkspace() override { bindWorkspace(nullptr); }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        /** @brief Seal original leases on the exact stream before graph recording. */
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                reinterpret_cast<std::uintptr_t>(stream) > 2u && !isGraphCaptureActive() && validatePreparedWeights(nullptr),
                "DeepSeek-V4 head requires its cold CUDA worker, prepared weights and stream");
            if (program_) { verify(stream); return true; }
            for (auto &r : roots_)
                r.lease = TransferEngine::instance().retainCapturedDeviceStorage(*r.tensor, device(), r.tensor->size_bytes());
            engine_ = mix_.prepared_store->gemmKernel(*mix_.prepared_ref);
            const auto ptr = [](auto b) { return static_cast<float *>(b.tensor->gpu_data_ptr()); };
            const auto weight = [](ImmutableWeightBinding w) { return static_cast<const float *>(w.tensor->gpu_data_ptr()); };
            const auto &w = prior_.write;
            const auto &h = head_;
            const RowExtent extent{rows_.physicalRows(), rows_.countOwner()};
            if (prior_.cohort) cohort_ = prior_.cohort->bind(device());
            if (prior_.sum) sum_ = prior_.sum->bind(device());
            cuda::HeadIngressBinding binding{
                .rows = rows_,
                .prior = {{extent, w.hc, w.hidden, ptr(w.block), ptr(w.post), ptr(w.comb), ptr(w.trunk), ptr(w.output)},
                    prior_.routed ? ptr(*prior_.routed) : nullptr, sum_, cohort_},
                .mixer = preparedProjection(mix_, *engine_),
                .read = {.extent = selected_ ? RowExtent{1, nullptr} : extent, .hc = h.hc, .hidden = h.hidden, .head = true,
                    .normEps = h.normEps, .hcEps = h.hcEps, .sinkhornIters = h.sinkhornIters, .trunk = ptr(w.trunk),
                    .mixes = ptr(h.mixes), .scale = weight(h.scale), .base = weight(h.base), .gain = weight(*h.gain),
                    .outputEps = h.outputEps, .output = ptr(h.output)}, .selectedLength = selected_};
            if (tape_)
            {
                const int retained = std::min(extent.rows, tape_->window);
                binding.tape = cuda::DSparkHCTape{{ptr(tape_->root), static_cast<std::size_t>(retained) * tape_->layers * h.hidden},
                    retained, tape_->layers, tape_->ordinal};
            }
            if (codesCount_)
            {
                require(::llaminar2::cuda::prepareNativeIQGridTablesCUDA(device().ordinal),
                    "DeepSeek-V4 terminal mixer could not prepare its IQ tables");
                codes_ = workspace_->retainBuffer(GemmWorkspaceBuffers::QUANT_A, 0u, codesCount_);
                scales_ = workspace_->retainBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE, 0u, codesCount_ / 32u * sizeof(float));
                binding.codes = {static_cast<std::int8_t *>(codes_->data()), codesCount_};
                binding.scales = {static_cast<float *>(scales_->data()), codesCount_ / 32u};
            }
            generation_ = workspace_->id();
            program_.emplace(cuda::HeadIngressProgram::prepare(device(), binding, generation_, sealCoResidentProcessors()));
            stream_ = stream;
            verify(stream);
            return true;
        }
        /** @brief Record one cooperative grid, publishing the original trunk and normalized rows. */
        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device() && isGraphCaptureActive(), "DeepSeek-V4 terminal head requires capture");
            const auto exec = gpuExecution();
            verify(exec.nativeStream());
            for (const auto &r : roots_)
            {
                if (r.access != Access::Output) exec.requirePreparedInput(r.tensor);
                if (r.access == Access::Output || r.access == Access::InOut) exec.requirePreparedOutput(r.tensor);
            }
            program_->record(exec.nativeStream(), generation_);
            for (const auto &r : roots_)
                if (r.access == Access::Output || r.access == Access::InOut) exec.publish(r.tensor);
            return true;
        }
        std::uint64_t graphCaptureVariantSignature() const override
        {
            if (program_) verify(stream_);
            std::uint64_t value = 14695981039346656037ull;
            const auto mix = [&](std::uint64_t v) { value = (value ^ v) * 1099511628211ull; };
            mix(device().ordinal); mix(rows_.physicalRows()); mix(reinterpret_cast<std::uintptr_t>(rows_.countOwner()));
            mix(reinterpret_cast<std::uintptr_t>(selected_)); mix(mix_.prepared_ref->binding_id);
            if (tape_) { mix(tape_->window); mix(tape_->layers); mix(tape_->ordinal); }
            mix(mix_.m); mix(mix_.k); mix(mix_.n); mix(codesCount_); mix(prior_.routed.has_value());
            prior_.signature(mix, cohort_);
            mix(prior_.sum.has_value()); mix(reinterpret_cast<std::uintptr_t>(sum_.endpoints));
            mix(static_cast<unsigned>(mix_.B->native_type())); mix(static_cast<unsigned>(mix_.prefill_projection_arithmetic));
            mix(std::bit_cast<std::uint32_t>(head_.normEps)); mix(std::bit_cast<std::uint32_t>(head_.hcEps));
            mix(std::bit_cast<std::uint32_t>(head_.outputEps)); mix(head_.sinkhornIters);
            for (const auto &r : roots_) { mix(reinterpret_cast<std::uintptr_t>(r.tensor)); mix(static_cast<unsigned>(r.buffer)); }
            return value ? value : 1u;
        }
        void invalidateKernelDynamicState() override
        {
            cohort_ = {};
            sum_ = {};
            program_.reset(); codes_.reset(); scales_.reset(); engine_ = nullptr; generation_ = 0; stream_ = nullptr;
            for (auto &r : roots_) r.lease.reset();
        }
        void resetSessionStatePreservingCapturedReplay() override {}
        void resetSessionStatePreservingLazyInitialization() override {}
    private:
        void verify(void *stream) const
        {
            require(program_ && stream && stream == stream_ && workspace_ && workspace_->id() == generation_ &&
                engine_ && engine_ == mix_.prepared_store->gemmKernel(*mix_.prepared_ref), "DeepSeek-V4 stale head ingress");
            prior_.verify(device(), cohort_, sum_, PeerPushBankBinding{}); // The sum behind the last layer never uses a bank.
            for (const auto &r : roots_)
                TransferEngine::instance().requireCapturedDeviceStorage(*r.lease, *r.tensor, device(), r.tensor->size_bytes());
            if (codesCount_)
                require(codes_ && scales_ && workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A) == codes_->data() &&
                    workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE) == scales_->data(),
                    "DeepSeek-V4 terminal K32 workspace changed after admission");
        }
        const DeviceRowRange rows_;
        const PriorFFN prior_;
        CohortRouteBroadcast cohort_{};
        PeerPushBinding sum_{}; ///< Resolved with the operands; checked again before every replay.
        Projection mix_;
        const Primitive::HCRead head_;
        const std::int32_t *const selected_;
        const std::optional<DSparkPrefillHCTapeBinding> tape_;
        std::vector<Root> roots_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        ITensorGemm *engine_ = nullptr;
        std::size_t codesCount_ = 0;
        std::shared_ptr<const WorkspaceBufferLease> codes_, scales_;
        std::optional<cuda::HeadIngressProgram> program_;
        void *stream_ = nullptr;
        std::uint64_t generation_ = 0;
    };
}

void lowerTerminalHeadIngress(ComputeGraph &graph, DeviceId device, DeviceRowRange rows,
    const GraphNodeRef &prior, const GraphNodeRef &mappedCombine, const GraphNodeRef &normalized,
    std::optional<DSparkPrefillHCTapeBinding> tape)
{
    const GraphComposer composer(graph);
    composer.requireMember(normalized, "DeepSeek-V4 terminal head");
    const auto publication = PriorFFN::bind(graph, device, {rows.physicalRows(), rows.countOwner()}, prior, mappedCombine);
    const auto *reader = graph.getNode(normalized.name());
    const auto *stage = dynamic_cast<const Primitive *>(reader->stage.get());
    const auto *read = stage ? std::get_if<Primitive::HCRead>(&stage->getParams().operation) : nullptr;
    require(read && read->head && stage->device() == device && reader->dependencies.size() == 1,
        "DeepSeek-V4 terminal head requires its original HC read");
    const auto mixer = composer.ref(reader->dependencies.front());
    const auto *node = graph.getNode(mixer.name());
    const auto *gemm = dynamic_cast<const GEMMStage *>(node->stage.get());
    require(gemm && node->dependencies.size() == 1 && graph.directConsumersOf(mixer.name()).size() == 1,
        "DeepSeek-V4 terminal head requires its exclusive original mixer");
    std::vector<GraphNodeRef> members;
    PriorFFN::appendCombine(graph, mappedCombine, members);
    members.push_back(prior);
    const std::int32_t *length = nullptr;
    if (node->dependencies.front() != prior.name())
    {
        const auto select = composer.ref(node->dependencies.front());
        const auto *source = graph.getNode(select.name());
        const auto *selection = dynamic_cast<const HiddenStateRowSelectStage *>(source->stage.get());
        require(selection && rows.countOwner() && rows.physicalRows() > 1 &&
            graph.directConsumersOf(select.name()).size() == 1 && selection->device() == device &&
            source->dependencies.size() == 1 && source->dependencies.front() == prior.name(),
            "DeepSeek-V4 terminal selection lost its HC producer");
        const auto &p = selection->declaration();
        require(p.selection_policy == HiddenStateRowSelectStage::SelectionPolicy::DeviceResidentRequestLength &&
            p.output_layout == HiddenStateRowSelectStage::Params::OutputLayout::BorrowedWordPrefix &&
            p.request_sequence_length_device && p.seq_len == rows.physicalRows() && p.d_model == read->hc * read->hidden &&
            p.input == publication.write.output.tensor && p.input_buffer_id == publication.write.output.buffer &&
            p.output == read->trunk.tensor && p.output_buffer_id == read->trunk.buffer,
            "DeepSeek-V4 terminal selection lost its original trunk or request length");
        length = p.request_sequence_length_device;
        members.push_back(select);
    }
    const auto &headRows = stage->getParams().rows;
    const auto *count = headRows.liveRows ? std::get_if<NativeIntInput>(&headRows.liveRows->value) : nullptr;
    require(headRows.capacity == (length ? 1 : rows.physicalRows()) &&
        (length || !rows.countOwner() ? !headRows.liveRows :
            count && count->owner == device && count->capacity == 1 && count->data == rows.countOwner()),
        "DeepSeek-V4 terminal HC read has a foreign row owner");
    members.insert(members.end(), {mixer, normalized});
    (void)lowerLocalMegakernelRegion(graph, {.members = std::move(members), .terminal = normalized,
        .replacement = std::make_unique<RetainedHeadIngress>(device, rows, publication, Projection{gemm->getParams()}, *read, length, std::move(tape))});
}
