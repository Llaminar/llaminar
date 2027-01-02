/**
 * @file DeepSeekV4ROCmLowering.cpp
 * @brief Bind the original operands of one resident layer to its three ROCm programs.
 */
#include "DeepSeekV4ROCmLowering.h"

#ifdef HAVE_ROCM
#include "DeepSeekV4PrimitiveStage.h"
#include "DeepSeekV4ResidentPostBufferContract.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "execution/compute_stages/stages/MoERoutingStage.h"
#include "execution/compute_stages/stages/ResidualAddStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/ICapturedCoResidentStage.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "execution/moe/DeviceMoEExpertDescriptorBuilder.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/rocm/deepseek4/ROCmDeepSeekV4NativeAttention.h"
#include "kernels/rocm/deepseek4/ROCmDeepSeekV4ResidentIngress.h"
#include "kernels/rocm/deepseek4/ROCmDeepSeekV4ResidentPost.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <unordered_set>

namespace llaminar2::deepseek4
{
std::optional<ROCmPrefillRows> ROCmPrefillRows::from(const ForwardInput *forward, DeviceId device,
    const StageRows &stage, const std::int32_t *positions)
{
    if (!forward || !device.is_rocm() || forward->execution_phase != ForwardExecutionPhase::Prefill ||
        forward->execution_role != ForwardExecutionRole::MainInference ||
        !executableForwardSubmissionIntent(forward->graph_submission_intent) || !forward->device_prefill_chunk)
        return std::nullopt;
    const auto *count = stage.liveRows ? std::get_if<NativeIntInput>(&stage.liveRows->value) : nullptr;
    const auto &chunk = *forward->device_prefill_chunk;
    if (!devicePrefillChunkOwnsInput(*forward) || forward->device != device || stage.capacity != forward->seq_len ||
        !positions || positions != chunk.chunk_position_ids_device || !count || count->owner != device ||
        count->data != chunk.chunk_real_rows_device || count->capacity != 1)
        throw std::invalid_argument("DeepSeek-V4 ROCm prefill needs the original chunk and its live-row owner");
    return ROCmPrefillRows{device, DeviceRowRange::deviceCounted(stage.capacity, count->data), positions};
}

std::optional<ROCmResidentRows> requireROCmResidentRows(const ForwardInput *forward, DeviceId device,
    const StageRows &stage, const std::int32_t *positions)
{
    if (!forward || !executableForwardSubmissionIntent(forward->graph_submission_intent)) return std::nullopt;
    if (const auto row = ExactDecodeRow::from(forward, device, stage, positions)) return *row;
    if (const auto rows = ROCmPrefillRows::from(forward, device, stage, positions)) return *rows;
    throw std::invalid_argument("DeepSeek-V4 ROCm: an executable forward needs the counted prefill chunk or the exact decode "
                                "row of ordinary inference; there is no unfused path");
}

namespace
{
    using Primitive = DeepSeekV4PrimitiveStage;
    using Projection = GEMMStage::Params;
    using Head = Primitive::HeadNormRope;

    void require(bool condition, const char *reason)
    {
        if (!condition) throw std::invalid_argument(std::string("DeepSeek-V4 ROCm lowering: ") + reason);
    }

    bool sameView(FloatBinding x, FloatBinding y)
    { return x.tensor == y.tensor && x.buffer == y.buffer && x.byteOffset == y.byteOffset; }

    /** @brief FNV mix of everything a captured launch embeds. */
    struct Signature
    {
        std::uint64_t value = 14695981039346656037ull;
        void mix(std::uint64_t v) { value = (value ^ v) * 1099511628211ull; }
        void address(const void *p) { mix(reinterpret_cast<std::uintptr_t>(p)); }
        void real(float v) { mix(std::bit_cast<std::uint32_t>(v)); }
        void rope(const RopePolicy &r)
        {
            mix(static_cast<std::uint64_t>(r.ropeDim)); mix(r.yarn);
            for (const auto v : {r.base, r.factor, r.rampLow, r.rampHigh}) real(v);
        }
    };

    /** @brief Named scratch of the post-attention program. All layers of a participant share it. */
    struct PostScratch
    {
        static constexpr const char *kLogits = "rocm_dsv4_router_logits", *kHiddenCodes = "rocm_dsv4_hidden_codes",
            *kHiddenScales = "rocm_dsv4_hidden_scales", *kCodes = "rocm_dsv4_activation_codes", *kScales = "rocm_dsv4_activation_scales",
            *kDown = "rocm_dsv4_contributions", *kRoutes = "rocm_dsv4_route_lists", *kDirectory = "rocm_dsv4_route_directory";

        template<class Add> static void each(std::size_t rows, const MoEExpertComputeStage::Params &p, Add add)
        {
            const auto width = std::size_t(p.d_model), inner = std::size_t(p.expert_intermediate), experts = std::size_t(p.num_experts);
            const auto routes = rows * p.top_k;
            add(kLogits, rows * experts * sizeof(float));
            add(kHiddenCodes, rows * width);
            add(kHiddenScales, rows * width / 32u * sizeof(float));
            add(kCodes, routes * inner);
            add(kScales, routes * inner / 32u * sizeof(float));
            add(kDown, routes * width * sizeof(float));
            add(kRoutes, rows * experts * sizeof(std::uint32_t));
            add(kDirectory, (1u + experts + routes) * sizeof(std::uint32_t));
        }
    };

    /** @brief Named scratch of the attention program. All layers of a participant share it. */
    struct AttentionScratch
    {
        static constexpr const char *kBank = "rocm_dsv4_key_bank", *kLists = "rocm_dsv4_key_lists",
            *kScores = "rocm_dsv4_attention_scores", *kFolds = "rocm_dsv4_attention_folds", *kIndexQueries = "rocm_dsv4_index_queries";

        static rocm::AttentionLayout layout(bool single, int rows, const Primitive::SparseAttention &a)
        { return rocm::AttentionLayout::of(single, rows, a.heads, a.format.headDim, a.window, a.access, a.poolRows, a.topK); }
        template<class Add> static void each(const rocm::AttentionLayout &l, const Primitive::IndexerTopK *indexer, Add add)
        {
            if (indexer) add(kIndexQueries, rocm::indexQueryBytes(static_cast<int>(l.rows), indexer->heads, indexer->format.headDim));
            add(kBank, l.bankCells() * sizeof(float));
            add(kLists, l.listCells() * sizeof(std::uint32_t));
            add(kScores, l.scoreCells() * sizeof(float));
            add(kFolds, l.foldCells() * sizeof(float));
        }
    };

    /** @brief Team state stays zero between launches, so no other scratch may overlay it. */
    WorkspaceDescriptor teamDescriptor()
    {
        WorkspaceDescriptor team{::llaminar2::rocm::kResidentTeamWorkspace, sizeof(::llaminar2::rocm::ResidentTeamState), 256u, true};
        team.content_lifetime = WorkspaceContentLifetime::SerialGraphFamily;
        return team;
    }

    /** @brief Shape-only node of the declaration graph, with the arena contract of the region it stands for. */
    class ROCmWorkspaceDeclaration final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        ROCmWorkspaceDeclaration(DeviceId device, WorkspaceRequirements requirements, StageBufferContract contract)
            : IComputeStage(device), requirements_(std::move(requirements)), contract_(std::move(contract)) {}
        ComputeStageType type() const override { return ComputeStageType::MOE_EXPERT_FFN; }
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_ROCM; }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }
        StageBufferContract bufferContract() const override { return contract_; }
        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override { return requirements_; }
        void bindWorkspace(DeviceWorkspaceManager *workspace) override { workspace_ = workspace; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        bool execute(IDeviceContext *) override
        { throw std::logic_error("DeepSeek-V4 ROCm workspace declaration is not executable"); }
    private:
        const WorkspaceRequirements requirements_;
        const StageBufferContract contract_;
        DeviceWorkspaceManager *workspace_ = nullptr;
    };

    /**
     * @brief Shared ownership rules of a retained ROCm program.
     *
     * A stage declares its arena views, weights and scratch when it is built.
     * Preparation leases every address, clears the team state and seals the
     * program once; recording and replay only check that nothing moved.
     */
    class ROCmResidentStage : public IComputeStage, public IWorkspaceConsumer, public ICapturedCoResidentStage
    {
    public:
        bool supportsBackend(ComputeBackendType backend) const final { return backend == ComputeBackendType::GPU_ROCM; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const final { return GraphLaunchPreparationPolicy::CaptureOnly; }
        bool supportsGraphCaptureAfterLaunchPreparation() const final { return true; }
        bool isGraphCapturable() const final { return bound_; }
        bool supportsPaddedPrefillRealLengthContract() const final { return prefill() != nullptr; }
        bool supportsLazyPrefillGraphCapturePreflight() const final { return prefill() != nullptr; }
        bool allowsZeroOutput() const final { return true; }
        size_t estimatedFlops() const final { return flops_; }

        StageBufferContract bufferContract() const final
        {
            auto contract = StageBufferContract::build();
            for (const auto &v : views_)
            {
                const char *const type = v.type == TensorType::INT32 ? "INT32" : "FP32";
                if (v.access == Access::ReadWrite) contract.addInOut(v.buffer, type);
                else if (v.access == Access::Write) contract.addOutput(v.buffer, type);
                else contract.addInput(v.buffer, type);
            }
            for (const auto &w : weights_) contract.addWeight(const_cast<TensorBase *>(w.tensor));
            for (const auto &p : prepared_) contract.addPreparedWeight(const_cast<ITensor *>(p.tensor), p.store, p.ref);
            return contract;
        }

        StageDumpInfo buildDumpInfoImpl() const final
        {
            StageDumpInfo out;
            const auto rows = static_cast<std::size_t>(extent().rows);
            for (const auto &v : views_)
                if (v.perRow && v.access != Access::Read && v.type == TensorType::FP32)
                {
                    const auto *base = static_cast<const std::byte *>(v.tensor->raw_data());
                    out.outputs.push_back({v.name, base ? base + v.offset : nullptr, rows, v.bytes / sizeof(float) / rows,
                        "FP32", sizeof(float), v.bytes, v.tensor, {}, v.offset});
                }
            return out;
        }

        bool validatePreparedWeights(std::string *error) const final
        {
            for (const auto &p : prepared_)
            {
                const auto binding = p.store->binding(p.ref);
                if (binding && binding->immutable && binding->tensor == p.tensor && p.store->gemmKernel(p.ref)) continue;
                if (error) *error = "DeepSeek-V4 ROCm stage lost an immutable prepared projection";
                return false;
            }
            return true;
        }

        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const final
        {
            WorkspaceRequirements out;
            for (const auto &s : scratch_) out.buffers.push_back({s.name, s.bytes, 256u, true});
            out.buffers.push_back(teamDescriptor());
            return out;
        }
        void bindWorkspace(DeviceWorkspaceManager *workspace) final
        {
            require(!bound_ || workspace_ == workspace, "cannot replace a retained workspace");
            workspace_ = workspace;
        }
        void unbindWorkspace() final { bindWorkspace(nullptr); }
        bool hasWorkspace() const final { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const final { return workspace_; }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) final
        {
            require(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() && stream &&
                    !isGraphCaptureActive(), "preparation needs its cold worker, workspace and stream");
            if (bound_) { verify(stream); return true; }
            require(validatePreparedWeights(nullptr), "a prepared weight is missing");
            const auto &transfer = TransferEngine::instance();
            for (auto &v : views_) v.lease = transfer.retainCapturedDeviceStorage(*v.tensor, device(), v.end());
            for (auto &w : weights_) w.lease = transfer.retainCapturedDeviceStorage(*w.tensor, device(), w.tensor->size_bytes());
            for (auto &p : prepared_) p.engine = p.store->gemmKernel(p.ref);
            for (auto &s : scratch_) s.lease = workspace_->retainBuffer(s.name, 0u, s.bytes);
            team_ = workspace_->retainBuffer(::llaminar2::rocm::kResidentTeamWorkspace, 0u, sizeof(::llaminar2::rocm::ResidentTeamState));
            ::llaminar2::rocm::resetResidentTeam(team(), stream);
            generation_ = workspace_->id();
            stream_ = stream;
            bindProgram();
            bound_ = true;
            return true;
        }

        bool execute(IDeviceContext *ctx) final
        {
            require(ctx && ctx->deviceId() == device() && isGraphCaptureActive() && bound_, "a retained program records only inside its capture");
            const auto exec = gpuExecution();
            verify(exec.nativeStream());
            for (const auto &v : views_)
            {
                if (v.access != Access::Write) exec.requirePreparedInput(v.tensor);
                if (v.access != Access::Read) exec.requirePreparedOutput(v.tensor);
            }
            for (const auto &w : weights_) exec.requirePreparedInput(const_cast<TensorBase *>(w.tensor));
            recordProgram(exec.nativeStream(), generation_);
            for (const auto &v : views_) if (v.access != Access::Read) exec.publish(v.tensor);
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const final
        {
            if (bound_) verify(stream_);
            Signature s;
            s.mix(rows_.index()); s.address(positions()); s.mix(extent().rows); s.address(extent().liveRows);
            if (const auto *d = std::get_if<ExactDecodeRow>(&rows_)) s.address(d->snapshot().cached_tokens);
            for (const auto &v : views_) { s.address(v.tensor); s.mix(v.offset); s.mix(v.bytes); s.mix(static_cast<unsigned>(v.access)); }
            for (const auto &w : weights_) { s.address(w.tensor); s.mix(w.tensor->size_bytes()); }
            for (const auto &p : prepared_) { s.mix(p.ref.binding_id); s.mix(p.columns); s.mix(p.reduction); }
            for (const auto &x : scratch_) s.mix(x.bytes);
            mixPolicy(s);
            return s.value ? s.value : 1ull;
        }

        void invalidateKernelDynamicState() final
        {
            dropProgram();
            bound_ = false;
            stream_ = nullptr;
            generation_ = 0u;
            team_.reset();
            for (auto &v : views_) v.lease.reset();
            for (auto &w : weights_) w.lease.reset();
            for (auto &p : prepared_) p.engine = nullptr;
            for (auto &s : scratch_) s.lease.reset();
        }
        void resetSessionStatePreservingCapturedReplay() final {}
        void resetSessionStatePreservingLazyInitialization() final {}

    protected:
        enum class Access { Read, Write, ReadWrite };

        ROCmResidentStage(DeviceId device, const ROCmResidentRows &rows, size_t flops)
            : IComputeStage(device), rows_(rows), flops_(flops) {}

        virtual void bindProgram() = 0;
        virtual void recordProgram(void *stream, std::uint64_t generation) = 0;
        virtual void dropProgram() = 0;
        virtual void mixPolicy(Signature &signature) const = 0;

        // ---- declaration, in data-flow order
        /**
         * @brief Admit one arena view. Repeating the same range joins its roles;
         * a range written before it is read stays an output of this stage.
         */
        void view(TensorBase *tensor, BufferId buffer, std::size_t offset, std::size_t bytes, const char *name, Access access,
            TensorType type, bool perRow)
        {
            require(tensor && tensor->native_type() == type && bytes && offset <= tensor->size_bytes() &&
                bytes <= tensor->size_bytes() - offset, "an operand lies outside its arena tensor");
            for (auto &v : views_)
            {
                if (v.tensor != tensor || v.end() <= offset || offset + bytes <= v.offset) continue;
                require(v.offset == offset && v.bytes == bytes, "operands overlap only in part");
                if (v.access == Access::Read && access != Access::Read) v.access = Access::ReadWrite;
                return;
            }
            views_.push_back({tensor, buffer, offset, bytes, name, access, type, perRow, {}});
        }
        void rowsView(FloatBinding b, std::size_t perRow, const char *name, Access access)
        { view(b.tensor, b.buffer, b.byteOffset, extent().rows * perRow * sizeof(float), name, access, TensorType::FP32, true); }
        void bankView(FloatBinding b, std::size_t cells, const char *name, Access access)
        { view(b.tensor, b.buffer, b.byteOffset, cells * sizeof(float), name, access, TensorType::FP32, false); }
        void bankView(IntBinding b, std::size_t bytes, const char *name, Access access)
        { view(b.tensor, b.buffer, b.byteOffset, bytes, name, access, TensorType::INT32, false); }
        void weight(const TensorBase *tensor, TensorType type)
        {
            require(tensor && tensor->native_type() == type, "a weight has an unexpected encoding");
            if (std::ranges::none_of(weights_, [&](const Weight &w) { return w.tensor == tensor; })) weights_.push_back({tensor, {}});
        }
        /** @brief Admit a prepared floating matrix. Quantised dense weights have no resident ROCm tile yet. */
        void preparedMatrix(const ITensor *tensor, PreparedWeightStore *store, const std::optional<PreparedWeightRef> &ref,
            int columns, int reduction)
        {
            require(tensor && store && ref && columns > 0 && reduction > 0, "a projection has no prepared weight");
            const auto type = tensor->native_type();
            require(type == TensorType::FP32 || type == TensorType::FP16 || type == TensorType::BF16,
                "dense projections must be FP32, FP16 or BF16");
            prepared_.push_back({tensor, store, *ref, columns, reduction, nullptr});
        }
        /** @brief Admit an original unfused projection between two whole arena tensors. */
        void projection(const Projection &p, FloatBinding source, int k, FloatBinding output, int n)
        {
            require(p.m == extent().rows && p.n == n && p.k == k && p.A == source.tensor && p.C == output.tensor && p.a_buffer_id &&
                    p.c_buffer_id && *p.a_buffer_id == source.buffer && *p.c_buffer_id == output.buffer && p.device_id == device() &&
                    !source.byteOffset && !output.byteOffset && p.alpha == 1.f && p.beta == 0.f && !p.bias && !p.bias_tensor &&
                    !p.bias_required && !p.needs_allreduce && !p.gate_input && !p.do_swiglu && !p.hc_down_output &&
                    !p.hc_prepublished_down && !p.hc_branch_norm_input && !p.hc_residual_down && !p.hc_short_k_read &&
                    !p.gated_norm && !p.projection_row_work && !p.request_rows && !p.verifier_row_range &&
                    !p.force_decode_equivalent_verifier_prefill &&
                    (!p.prefill_live_rows || p.prefill_live_rows->captureIdentity().count == extent().liveRows) &&
                    p.quantized_operand_precision == QuantizedActivationOperandPrecision::SingleQ8,
                "a projection carries semantics outside this region");
            preparedMatrix(p.B, p.prepared_store, p.prepared_ref, n, k);
        }
        void scratch(const char *name, std::size_t bytes) { scratch_.push_back({name, bytes, {}}); }
        template<class Source> void requirePositions(const Source &source) const
        {
            const auto *p = std::get_if<NativeIntInput>(&source.value);
            require(p && p->owner == device() && p->data == positions() && p->capacity == std::size_t(extent().rows),
                "an operand uses a foreign position bank");
        }

        // ---- binding
        [[nodiscard]] const ROCmPrefillRows *prefill() const noexcept { return std::get_if<ROCmPrefillRows>(&rows_); }
        [[nodiscard]] RowExtent extent() const noexcept
        {
            if (const auto *p = prefill()) return {p->rows.physicalRows(), p->rows.countOwner()};
            return {1, nullptr};
        }
        [[nodiscard]] const std::int32_t *positions() const noexcept
        { return prefill() ? prefill()->positions : std::get<ExactDecodeRow>(rows_).snapshot().position; }
        [[nodiscard]] ::llaminar2::rocm::ResidentTeamState *team() const
        { return static_cast<::llaminar2::rocm::ResidentTeamState *>(team_->data()); }
        static float *ptr(FloatBinding b)
        { return reinterpret_cast<float *>(static_cast<std::byte *>(b.tensor->gpu_data_ptr()) + b.byteOffset); }
        static std::uint8_t *ptr(IntBinding b)
        { return reinterpret_cast<std::uint8_t *>(static_cast<std::byte *>(b.tensor->gpu_data_ptr()) + b.byteOffset); }
        static const float *ptr(ImmutableWeightBinding w) { return static_cast<const float *>(w.tensor->gpu_data_ptr()); }
        [[nodiscard]] rocm::DenseMatrix matrix(const ITensor *tensor, int columns, int reduction) const
        {
            const auto it = std::ranges::find_if(prepared_, [&](const Prepared &p)
                { return p.tensor == tensor && p.columns == columns && p.reduction == reduction; });
            ContiguousFloatingPointWeightDescriptor d;
            require(it != prepared_.end() && it->engine && it->engine->exportContiguousFloatingPointWeights(d) && d.valid() &&
                d.type == tensor->native_type() && d.n == columns && d.k == reduction, "a prepared matrix lost its floating view");
            using E = rocm::DenseEncoding;
            return {d.data, columns, reduction, d.type == TensorType::FP32 ? E::FP32 : d.type == TensorType::FP16 ? E::FP16 : E::BF16};
        }
        template<class T> [[nodiscard]] std::span<T> scratchSpan(const char *name) const
        {
            const auto it = std::ranges::find(scratch_, std::string_view(name), [](const Scratch &s) { return std::string_view(s.name); });
            require(it != scratch_.end() && it->lease, "scratch was not declared");
            return {static_cast<T *>(it->lease->data()), it->bytes / sizeof(T)};
        }

    private:
        struct View
        {
            TensorBase *tensor;
            BufferId buffer;
            std::size_t offset, bytes;
            const char *name;
            Access access;
            TensorType type;
            bool perRow;
            std::shared_ptr<const CapturedDeviceStorageLease> lease;
            [[nodiscard]] std::size_t end() const noexcept { return offset + bytes; }
        };
        struct Weight { const TensorBase *tensor; std::shared_ptr<const CapturedDeviceStorageLease> lease; };
        struct Prepared
        {
            const ITensor *tensor;
            PreparedWeightStore *store;
            PreparedWeightRef ref;
            int columns, reduction;
            ITensorGemm *engine;
        };
        struct Scratch { const char *name; std::size_t bytes; std::shared_ptr<const WorkspaceBufferLease> lease; };

        void verify(void *stream) const
        {
            require(stream && stream == stream_ && workspace_ && workspace_->id() == generation_, "capture identity changed");
            const auto &transfer = TransferEngine::instance();
            for (const auto &v : views_) transfer.requireCapturedDeviceStorage(*v.lease, *v.tensor, device(), v.end());
            for (const auto &w : weights_) transfer.requireCapturedDeviceStorage(*w.lease, *w.tensor, device(), w.tensor->size_bytes());
            for (const auto &p : prepared_) require(p.engine && p.store->gemmKernel(p.ref) == p.engine, "a prepared source changed");
            for (const auto &s : scratch_) require(workspace_->getBuffer(s.name) == s.lease->data(), "scratch moved");
            require(workspace_->getBuffer(::llaminar2::rocm::kResidentTeamWorkspace) == team_->data(), "team state moved");
        }

        const ROCmResidentRows rows_;
        const size_t flops_;
        std::vector<View> views_;
        std::vector<Weight> weights_;
        std::vector<Prepared> prepared_;
        std::vector<Scratch> scratch_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> team_;
        void *stream_ = nullptr;
        std::uint64_t generation_ = 0u;
        bool bound_ = false;
    };

    // ------------------------------------------------------------------ before attention
    struct Compressor { Projection kv, score; Primitive::CompressorPool state; };
    struct Indexer { Compressor compressor; Projection weights, query; Head finish; };
    struct IngressDeclaration
    {
        Projection mixes;
        Primitive::HCRead read;
        Projection queryA, queryB, rawKV;
        Head bottleneck, queryFinish, rawFinish;
        std::optional<Compressor> compressor;
        std::optional<Indexer> indexer;
    };

    class ROCmIngressStage final : public ROCmResidentStage
    {
    public:
        ROCmIngressStage(DeviceId device, const ROCmResidentRows &rows, IngressDeclaration declaration, size_t flops)
            : ROCmResidentStage(device, rows, flops), d_(std::move(declaration))
        {
            const auto &h = d_.read;
            require(!h.head && h.hc > 0 && h.hidden > 0 && h.gain && h.post && h.comb && !h.mixed, "ingress needs the block hyper-connection read");
            const int width = h.hc * h.hidden;
            rowsView(h.trunk, width, "input_trunk", Access::Read);
            project(d_.mixes, h.trunk, width, h.mixes, "mixes");
            rowsView(h.output, h.hidden, "normalized", Access::Write);
            rowsView(*h.post, h.hc, "post", Access::Write);
            rowsView(*h.comb, h.hc * h.hc, "comb", Access::Write);
            for (const auto &w : {h.scale, h.base, *h.gain}) weight(w.tensor, TensorType::FP32);
            finish(d_.queryA, h.output, h.hidden, d_.bottleneck, "query_bottleneck");
            finish(d_.queryB, d_.bottleneck.data, d_.queryA.n, d_.queryFinish, "query");
            finish(d_.rawKV, h.output, h.hidden, d_.rawFinish, "raw_kv");
            if (const auto &c = d_.compressor) compress(*c, "compressor_kv", "compressor_score", "attention_carry_kv", "attention_carry_score", "attention_pool");
            if (const auto &i = d_.indexer)
            {
                require(d_.compressor.has_value(), "an indexer needs its attention compressor");
                compress(i->compressor, "indexer_kv", "indexer_score", "indexer_carry_kv", "indexer_carry_score", "indexer_pool");
                project(i->weights, h.output, h.hidden, output(i->weights), "indexer_weights");
                finish(i->query, d_.bottleneck.data, d_.queryA.n, i->finish, "indexer_query");
            }
        }
        ComputeStageType type() const override { return ComputeStageType::GEMM; }
        std::string name() const override { return "deepseek4_rocm_ingress"; }

    private:
        static FloatBinding output(const Projection &p)
        {
            auto *out = dynamic_cast<TensorBase *>(p.C);
            require(out && p.c_buffer_id, "a projection needs an arena output");
            return FloatBinding(*out, *p.c_buffer_id, 0u);
        }
        void project(const Projection &p, FloatBinding in, int k, FloatBinding out, const char *name)
        {
            projection(p, in, k, out, p.n);
            rowsView(out, p.n, name, Access::Write);
        }
        void finish(const Projection &p, FloatBinding in, int k, const Head &h, const char *name)
        {
            require(h.heads > 0 && std::int64_t(h.heads) * h.headDim == p.n, "a head transform does not cover its projection");
            project(p, in, k, h.data, name);
            if (h.positions) requirePositions(*h.positions);
            if (h.gain) weight(h.gain->tensor, TensorType::FP32);
        }
        void compress(const Compressor &c, const char *kv, const char *score, const char *carryKV, const char *carryScore, const char *pool)
        {
            const auto &s = c.state;
            const auto &g = s.geometry;
            project(c.kv, d_.read.output, d_.read.hidden, output(c.kv), kv);
            project(c.score, d_.read.output, d_.read.hidden, output(c.score), score);
            requirePositions(s.positions);
            const auto carry = std::size_t(g.stateRows()) * g.projectionWidth();
            bankView(s.stateKV, carry, carryKV, Access::ReadWrite);
            bankView(s.stateScore, carry, carryScore, Access::ReadWrite);
            bankView(s.pool, std::size_t(g.poolRows) * g.entryBytes(), pool, Access::Write);
            weight(s.ape.tensor, TensorType::FP32);
            weight(s.gain.tensor, TensorType::FP32);
        }

        void bindProgram() override
        {
            const auto rows = extent();
            const auto &h = d_.read;
            const auto bind = [&](const Projection &p) { return rocm::IngressProjection{matrix(p.B, p.n, p.k), ptr(output(p))}; };
            const auto head = [&](const Head &x) {
                return HeadNormRopeArgs{rows, x.heads, x.headDim, x.normalize, x.eps, x.gain ? ptr(*x.gain) : nullptr,
                    x.rope, x.inverse, x.quant, x.positions ? positions() : nullptr, ptr(x.data)};
            };
            const auto compressor = [&](const Compressor &c) {
                const auto &s = c.state;
                auto *const kv = ptr(s.stateKV), *const score = ptr(s.stateScore);
                return rocm::IngressCompressor{bind(c.kv), bind(c.score), {rows, s.geometry, positions(), ptr(s.kv), ptr(s.score),
                    ptr(s.ape), kv, score, ptr(s.gain), s.eps, s.rope, ptr(s.pool)}, kv, score};
            };
            rocm::ResidentIngressBinding b{.rows = rows, .mixes = bind(d_.mixes),
                .read = {.extent = rows, .hc = h.hc, .hidden = h.hidden, .normEps = h.normEps, .hcEps = h.hcEps,
                    .sinkhornIters = h.sinkhornIters, .trunk = ptr(h.trunk), .mixes = ptr(h.mixes), .scale = ptr(h.scale),
                    .base = ptr(h.base), .gain = ptr(*h.gain), .outputEps = h.outputEps, .output = ptr(h.output),
                    .post = ptr(*h.post), .comb = ptr(*h.comb)},
                .queryA = bind(d_.queryA), .queryB = bind(d_.queryB), .rawKV = bind(d_.rawKV),
                .queryBottleneck = head(d_.bottleneck), .queryFinish = head(d_.queryFinish), .rawFinish = head(d_.rawFinish),
                .team = team()};
            if (d_.compressor) b.compressor = compressor(*d_.compressor);
            if (const auto &i = d_.indexer)
                b.indexer = rocm::IngressIndexer{compressor(i->compressor), bind(i->weights), bind(i->query), head(i->finish)};
            program_.emplace(rocm::ResidentIngressProgram::prepare(device(), b, getWorkspace()->id(), sealCoResidentProcessors()));
        }
        void recordProgram(void *stream, std::uint64_t generation) override { program_->record(stream, generation); }
        void dropProgram() override { program_.reset(); }
        void mixPolicy(Signature &s) const override
        {
            const auto head = [&](const Head &x) {
                s.mix(x.heads); s.mix(x.headDim); s.mix(x.normalize); s.real(x.eps); s.rope(x.rope); s.mix(x.inverse);
                s.mix(static_cast<std::uint64_t>(x.quant));
            };
            const auto pool = [&](const Compressor &c) {
                const auto &g = c.state.geometry;
                s.mix(g.ratio); s.mix(g.headDim); s.mix(g.poolRows); s.mix(static_cast<unsigned>(g.stream)); s.mix(g.ropeDim);
                s.mix(static_cast<unsigned>(g.indexerStorage)); s.real(c.state.eps); s.rope(c.state.rope);
            };
            const auto &h = d_.read;
            s.mix(h.hc); s.mix(h.hidden); s.mix(h.sinkhornIters); s.real(h.normEps); s.real(h.hcEps); s.real(h.outputEps);
            head(d_.bottleneck); head(d_.queryFinish); head(d_.rawFinish);
            s.mix(d_.compressor.has_value()); s.mix(d_.indexer.has_value());
            if (d_.compressor) pool(*d_.compressor);
            if (d_.indexer) { pool(d_.indexer->compressor); head(d_.indexer->finish); }
        }

        const IngressDeclaration d_;
        std::optional<rocm::ResidentIngressProgram> program_;
    };

    // ------------------------------------------------------------------ attention
    class ROCmAttentionStage final : public ROCmResidentStage
    {
    public:
        ROCmAttentionStage(DeviceId device, const ROCmResidentRows &rows, Primitive::SparseAttention attention,
            Primitive::RawStore raw, std::optional<Primitive::IndexerTopK> indexer, int outputGroupHeads, size_t flops)
            : ROCmResidentStage(device, rows, flops), a_(std::move(attention)), raw_(std::move(raw)), i_(std::move(indexer)), outputGroupHeads_(outputGroupHeads)
        {
            require((a_.access == CompressedAccess::Selected) == i_.has_value() && (a_.access == CompressedAccess::None || a_.pool) &&
                !a_.splitDecodePartial && sameView(raw_.kv, a_.chunkKV) && raw_.ring.tensor == a_.rawRing.tensor &&
                raw_.ring.byteOffset == a_.rawRing.byteOffset && raw_.window == a_.window, "attention lost a state, shortlist or window role");
            requirePositions(a_.positions);
            requirePositions(raw_.positions);
            const auto width = std::size_t(a_.heads) * a_.format.headDim, rowCount = std::size_t(extent().rows);
            if (i_)
            {
                require(a_.selected && a_.selected->tensor == i_->selected.tensor &&
                    a_.selected->byteOffset == i_->selected.byteOffset && i_->poolRows == a_.poolRows && i_->topK == a_.topK,
                    "shortlist does not feed this attention");
                requirePositions(i_->positions);
                rowsView(i_->query, std::size_t(i_->heads) * i_->format.headDim, "indexer_query", Access::Read);
                rowsView(i_->weights, i_->heads, "indexer_weights", Access::Read);
                bankView(i_->pool, std::size_t(i_->poolRows) * i_->format.entryBytes(), "indexer_pool", Access::Read);
                bankView(i_->scores, std::size_t(i_->scoreRows) * i_->poolRows, "indexer_scores", Access::Write);
                bankView(i_->selected, rowCount * i_->topK * sizeof(std::int32_t), "shortlist", Access::Write);
            }
            rowsView(a_.query, width, "query", Access::Read);
            rowsView(a_.chunkKV, a_.format.headDim, "raw_kv", Access::Read);
            if (a_.pool) bankView(*a_.pool, std::size_t(a_.poolRows) * a_.format.entryBytes(), "attention_pool", Access::Read);
            bankView(a_.rawRing, std::size_t(a_.window) * a_.format.entryBytes(), "raw_ring", Access::ReadWrite);
            // Grouped rows, not token rows: no per-row dump. See NativeAttentionBinding::outputGroupHeads.
            bankView(a_.output, rowCount * width, "attention", Access::Write);
            weight(a_.sinks.tensor, TensorType::FP32);
            AttentionScratch::each(AttentionScratch::layout(!prefill(), extent().rows, a_), i_ ? &*i_ : nullptr,
                [&](const char *name, std::size_t bytes) { scratch(name, bytes); });
        }
        ComputeStageType type() const override { return ComputeStageType::MODEL_ATTENTION; }
        const char *stageTypeName() const override { return "DEEPSEEK_V4_SPARSE_ATTENTION"; }
        std::string name() const override { return "deepseek4_rocm_attention"; }

    private:
        void bindProgram() override
        {
            const auto rows = extent();
            const auto *const tokens = a_.tokens ? std::get_if<NativeIntInput>(&a_.tokens->value) : nullptr;
            require(!a_.tokens || (tokens && tokens->owner == device()), "attention tokens are not device resident");
            rocm::NativeAttentionBinding b{prefill() ? prefill()->rows : DeviceRowRange::fullyActive(1),
                {rows, a_.heads, a_.format, a_.window, a_.ratio, a_.topK, a_.access, a_.scale, a_.rope, positions(), ptr(a_.query),
                    ptr(a_.chunkKV), ptr(a_.rawRing), a_.pool ? ptr(*a_.pool) : nullptr,
                    a_.selected ? reinterpret_cast<const std::int32_t *>(ptr(*a_.selected)) : nullptr, ptr(a_.sinks), ptr(a_.output),
                    nullptr, 1, tokens ? tokens->data : nullptr, a_.imageIds},
                {rows, raw_.format, raw_.window, positions(), ptr(raw_.kv), ptr(raw_.ring)}, std::nullopt,
                prefill() ? rocm::NativeAttentionPhase::CountedPrefill : rocm::NativeAttentionPhase::FixedDecodePosition, team(),
                a_.poolRows, outputGroupHeads_, scratchSpan<float>(AttentionScratch::kBank), scratchSpan<std::uint32_t>(AttentionScratch::kLists),
                scratchSpan<float>(AttentionScratch::kScores), scratchSpan<float>(AttentionScratch::kFolds)};
            if (i_) b.indexQueries = scratchSpan<std::int8_t>(AttentionScratch::kIndexQueries);
            if (i_)
                b.indexer = IndexerTopKArgs{rows, i_->heads, i_->format, i_->ratio, i_->topK, i_->poolRows, i_->scoreRows, positions(),
                    ptr(i_->query), ptr(i_->weights), i_->weightScale, ptr(i_->pool), ptr(i_->scores),
                    reinterpret_cast<std::int32_t *>(ptr(i_->selected))};
            program_.emplace(rocm::NativeAttentionProgram::prepare(device(), b, getWorkspace()->id()));
        }
        void recordProgram(void *stream, std::uint64_t generation) override { program_->record(stream, generation); }
        void dropProgram() override { program_.reset(); }
        void mixPolicy(Signature &s) const override
        {
            s.mix(a_.heads); s.mix(a_.format.headDim); s.mix(a_.window); s.mix(a_.ratio); s.mix(a_.topK);
            s.mix(static_cast<unsigned>(a_.access)); s.mix(a_.poolRows); s.mix(outputGroupHeads_); s.real(a_.scale); s.rope(a_.rope); s.mix(i_.has_value());
            if (const auto *t = a_.tokens ? std::get_if<NativeIntInput>(&a_.tokens->value) : nullptr) s.address(t->data);
            if (i_) { s.mix(i_->heads); s.mix(i_->format.headDim); s.mix(i_->scoreRows); s.real(i_->weightScale); }
        }

        const Primitive::SparseAttention a_;
        const Primitive::RawStore raw_;
        const std::optional<Primitive::IndexerTopK> i_;
        const int outputGroupHeads_;
        std::optional<rocm::NativeAttentionProgram> program_;
    };

    // ------------------------------------------------------------------ after attention
    /** @brief Typed roles between the attention output and the feed-forward residual write. */
    struct PostRoles
    {
        const Primitive *grouped = nullptr, *attentionWrite = nullptr, *ffnRead = nullptr, *ffnWrite = nullptr;
        const GEMMStage *output = nullptr, *mix = nullptr;
        const MoERoutingStage *router = nullptr;
        const MoEExpertComputeStage *routed = nullptr;
        const SharedExpertFFNStage *shared = nullptr;
        const ResidualAddStage *combine = nullptr;
    };

    class ROCmPostStage final : public ROCmResidentStage
    {
    public:
        ROCmPostStage(DeviceId device, const ROCmResidentRows &rows, const PostRoles &cut, size_t flops)
            : ROCmResidentStage(device, rows, flops), low_(std::get<Primitive::GroupedProjection>(cut.grouped->getParams().operation)),
              output_(cut.output->getParams()), attention_(std::get<Primitive::HCWrite>(cut.attentionWrite->getParams().operation)),
              mix_(cut.mix->getParams()), read_(std::get<Primitive::HCRead>(cut.ffnRead->getParams().operation)),
              router_(cut.router->declaration()), expert_(cut.routed->declaration()),
              shared_(cut.shared ? std::optional{cut.shared->declaration()} : std::nullopt),
              terminal_(std::get<Primitive::HCWrite>(cut.ffnWrite->getParams().operation))
        {
            const auto &h = read_;
            const int width = h.hidden, hc = h.hc, topK = router_.top_k, rowCount = extent().rows;
            require(!h.head && h.gain && h.post && h.comb && !h.mixed && attention_.hidden == width && terminal_.hidden == width &&
                attention_.hc == hc && terminal_.hc == hc && sameView(h.trunk, attention_.output) && sameView(terminal_.trunk, h.trunk) &&
                sameView(terminal_.post, *h.post) && sameView(terminal_.comb, *h.comb), "both residual writes must follow one trunk");
            require(router_.input == h.output.tensor && router_.seq_len == rowCount && router_.d_model == width && router_.gate_weights &&
                router_.active_row_count_device == extent().liveRows && router_.norm_topk_prob && router_.output_indices &&
                router_.output_weights && !router_.decode_histogram && !router_.device_rebalance_route_apply && !router_.owned_rows &&
                router_.scoring_function == MoERouterScoringPolicy::Function::SqrtSoftplus && !router_.force_decode_equivalent_verifier_prefill &&
                !router_.force_grouped_verifier_prefill_for_decode, "routing is not the ordinary scored router");
            require(expert_.input == router_.input && expert_.routing_indices == router_.output_indices && expert_.seq_len == rowCount &&
                expert_.routing_weights == router_.output_weights && expert_.active_row_count_device == extent().liveRows &&
                expert_.num_experts == router_.num_experts && expert_.output && !expert_.canonical_route_contributions,
                "routed experts do not read this router");
            require(expert_.moe_runtime_table, "routed experts have no device runtime table");
            require(expert_.participant_count == 1 && expert_.routed_assignment_policy == RoutedExpertAssignmentPolicy::StaticOwner &&
                !expert_.prefill_llep_tp_ctx, "routed experts are divided between participants");
            require(expert_.routed_row_execution_policy == RoutedExpertRowExecutionPolicy::FullyReplicatedLocal,
                ("routed experts are not a complete local copy; policy " + std::to_string(static_cast<int>(expert_.routed_row_execution_policy))).c_str());
            if (shared_)
            {
                require(cut.combine && shared_->input == router_.input && shared_->seq_len == rowCount && shared_->d_model == width &&
                    shared_->active_row_count_device == extent().liveRows && shared_->output && shared_->gate_scratch && shared_->up_scratch &&
                    shared_->output_role == SharedExpertOutputRole::CompleteContribution, "shared expert is not one complete contribution");
                const auto &c = cut.combine->declaration();
                require(c.input == shared_->output && c.residual == expert_.output && c.output == terminal_.block.tensor,
                    "shared and routed results must meet in the original sum");
            }
            else require(cut.combine ? cut.combine->declaration().input == expert_.output && !cut.combine->declaration().residual &&
                cut.combine->declaration().output == terminal_.block.tensor : expert_.output == terminal_.block.tensor,
                "routed result does not reach the residual write");

            const auto rowsOf = [&](FloatBinding b, int cells, const char *name, Access access) { rowsView(b, cells, name, access); };
            const int reduced = low_.groups * low_.rank;
            rowsOf(low_.input, low_.groups * low_.groupWidth, "attention", Access::Read);
            rowsOf(low_.output, reduced, "wo_a", Access::Write);
            projection(output_, low_.output, reduced, attention_.block, width);
            rowsOf(attention_.block, width, "wo_b", Access::Write);
            rowsOf(attention_.post, hc, "post", Access::Read);
            rowsOf(attention_.comb, hc * hc, "comb", Access::Read);
            rowsOf(attention_.trunk, hc * width, "trunk", Access::Read);
            rowsOf(attention_.output, hc * width, "attention_trunk", Access::Write);
            projection(mix_, h.trunk, hc * width, h.mixes, (2 + hc) * hc);
            rowsOf(h.mixes, (2 + hc) * hc, "ffn_mixes", Access::Write);
            rowsOf(h.output, width, "ffn_normalized", Access::Write);
            rowsOf(*h.post, hc, "ffn_post", Access::Write);
            rowsOf(*h.comb, hc * hc, "ffn_comb", Access::Write);
            rowsOf({*router_.output_indices, router_.output_indices_buffer_id}, topK, "route_ids", Access::Write);
            rowsOf({*router_.output_weights, router_.output_weights_buffer_id}, topK, "route_weights", Access::Write);
            if (shared_)
            {
                rowsOf({*shared_->gate_scratch, shared_->gate_scratch_buffer_id}, shared_->intermediate, "shared_gate", Access::Write);
                rowsOf({*shared_->up_scratch, shared_->up_scratch_buffer_id}, shared_->intermediate, "shared_up", Access::Write);
                rowsOf({*shared_->output, shared_->output_buffer_id}, width, "shared", Access::Write);
                preparedMatrix(shared_->gate_w, shared_->prepared_store, shared_->prepared_ref_gate, shared_->intermediate, width);
                preparedMatrix(shared_->up_w, shared_->prepared_store, shared_->prepared_ref_up, shared_->intermediate, width);
                preparedMatrix(shared_->down_w, shared_->prepared_store, shared_->prepared_ref_down, width, shared_->intermediate);
            }
            rowsOf({*expert_.output, expert_.output_buffer_id}, width, "routed", Access::Write);
            rowsOf(terminal_.block, width, "ffn", Access::Write);
            rowsOf(terminal_.output, hc * width, "ffn_trunk", Access::Write);

            weight(low_.weight.tensor, low_.weight.tensor ? low_.weight.tensor->native_type() : TensorType::FP32);
            for (const auto &w : {h.scale, h.base, *h.gain}) weight(w.tensor, TensorType::FP32);
            weight(router_.gate_weights, router_.gate_weights->native_type());
            for (const auto *t : {router_.scoring_selection_bias, router_.scoring_image_bias}) if (t) weight(t, TensorType::FP32);
            if (router_.scoring_hash_table) weight(router_.scoring_hash_table, TensorType::INT32);

            require(expert_.top_k == topK && expert_.d_model == width, "routed experts have a different geometry");
            PostScratch::each(std::size_t(rowCount), expert_, [&](const char *name, std::size_t bytes) { scratch(name, bytes); });
        }
        ComputeStageType type() const override { return ComputeStageType::MOE_EXPERT_FFN; }
        std::string name() const override { return "deepseek4_rocm_post_attention"; }

    private:
        static rocm::DenseEncoding encodingOf(TensorType type)
        {
            require(type == TensorType::FP32 || type == TensorType::FP16 || type == TensorType::BF16, "a raw weight must be FP32, FP16 or BF16");
            return type == TensorType::FP32 ? rocm::DenseEncoding::FP32 : type == TensorType::FP16 ? rocm::DenseEncoding::FP16 : rocm::DenseEncoding::BF16;
        }

        void bindProgram() override
        {
            const auto rows = extent();
            const auto &h = read_;
            const int width = h.hidden;
            const auto write = [&](const Primitive::HCWrite &w) {
                return HCWriteArgs{rows, w.hc, w.hidden, ptr(w.block), ptr(w.post), ptr(w.comb), ptr(w.trunk), ptr(w.output)};
            };
            const auto raw = [&](const TensorBase *t) { return t ? t->gpu_data_ptr() : nullptr; };
            const auto lowType = low_.weight.tensor->native_type();
            auto *const table = dynamic_cast<DeviceMoERuntimeTable *>(expert_.moe_runtime_table);
            require(table && table->deviceId() == device() && table->containsModelLayer(expert_.layer_idx) &&
                table->movableProjections() == DeviceMoEProjectionSet::CompleteExpert && !table->decodeRuntimePublicationRequired(expert_.layer_idx),
                "the device has no published table of complete experts");
            const auto &published = table->hostLayerState(expert_.layer_idx);
            require(published.expert_count == unsigned(router_.num_experts) && published.top_k == unsigned(router_.top_k) &&
                !published.intermediate_shard.enabled(), "the published experts do not match this layer");
            // The kernel fixes one decoder and one summation order per layer.
            std::optional<DeviceNativeQuantisedMatrixDesc> first;
            for (int e = 0; e < expert_.num_experts; ++e)
            {
                DeviceMoEExpertDescriptor desc;
                const auto i = static_cast<std::size_t>(e);
                require(i < expert_.prepared_gate_gemm.size() && i < expert_.prepared_up_gemm.size() && i < expert_.prepared_down_gemm.size() &&
                    exportDeviceMoEExpertWeightDescriptors(expert_.prepared_gate_gemm[i], expert_.prepared_up_gemm[i],
                        expert_.prepared_down_gemm[i], width, expert_.expert_intermediate, desc) &&
                    desc.weight_format == DeviceMoEWeightFormat::NativeQuantised, "an expert is not a resident quantised triplet");
                if (!first) first = desc.gate;
                for (const auto *p : {&desc.gate, &desc.up, &desc.down})
                    require(p->codebook_id == first->codebook_id && p->arithmeticPolicyCodebookId() == first->arithmeticPolicyCodebookId(),
                        "experts of one layer must share one codebook");
            }
            NativeEmbeddingIQTables tables;
            require(prepareNativeEmbeddingTablesROCm(device().ordinal, expert_.gate_exps ? expert_.gate_exps->native_type() : TensorType::MXFP4, tables),
                "the codebook tables are not available");
            rocm::ResidentPostBinding b{.rows = rows,
                .lowRank = {rows, low_.groups, low_.rank, low_.groupWidth, lowType == TensorType::FP32 ? WeightFormat::FP32 :
                    lowType == TensorType::BF16 ? WeightFormat::BF16 : WeightFormat::Q8_0, raw(low_.weight.tensor), ptr(low_.input), ptr(low_.output)},
                .output = matrix(output_.B, width, low_.groups * low_.rank), .projection = ptr(attention_.block),
                .attentionWrite = write(attention_), .mix = matrix(mix_.B, mix_.n, mix_.k),
                .read = {.extent = rows, .hc = h.hc, .hidden = width, .normEps = h.normEps, .hcEps = h.hcEps, .sinkhornIters = h.sinkhornIters,
                    .trunk = ptr(h.trunk), .mixes = ptr(h.mixes), .scale = ptr(h.scale), .base = ptr(h.base), .gain = ptr(*h.gain),
                    .outputEps = h.outputEps, .output = ptr(h.output), .post = ptr(*h.post), .comb = ptr(*h.comb)},
                .router = {.gate = {raw(router_.gate_weights), router_.num_experts, width, encodingOf(router_.gate_weights->native_type())},
                    .topK = router_.top_k, .selectionBias = static_cast<const float *>(raw(router_.scoring_selection_bias)),
                    .hashTable = static_cast<const std::int32_t *>(raw(router_.scoring_hash_table)),
                    .hashVocabulary = router_.scoring_hash_table ? static_cast<int>(router_.scoring_hash_table->shape().at(0)) : 0,
                    .tokenIDs = router_.scoring_token_ids, .imageBias = static_cast<const float *>(raw(router_.scoring_image_bias)),
                    .imageBase = router_.scoring_image_sentinel_base, .imageCount = router_.scoring_image_sentinel_count,
                    .routeScale = router_.scoring_route_scale, .logits = scratchSpan<float>(PostScratch::kLogits),
                    .ids = ptr(FloatBinding{*router_.output_indices, router_.output_indices_buffer_id}),
                    .weights = ptr(FloatBinding{*router_.output_weights, router_.output_weights_buffer_id})},
                .experts = {.runtime = table->deviceLayerState(expert_.layer_idx), .count = expert_.num_experts, .intermediate = expert_.expert_intermediate,
                    .codebook = first->codebook_id, .policyCodebook = first->arithmeticPolicyCodebookId(),
                    .operandLimit = expert_.swiglu_activation.operandLimit(), .hiddenCodes = scratchSpan<std::int8_t>(PostScratch::kHiddenCodes),
                    .activationCodes = scratchSpan<std::int8_t>(PostScratch::kCodes), .hiddenScales = scratchSpan<float>(PostScratch::kHiddenScales),
                    .activationScales = scratchSpan<float>(PostScratch::kScales), .down = scratchSpan<float>(PostScratch::kDown),
                    .routes = scratchSpan<std::uint32_t>(PostScratch::kRoutes), .directory = scratchSpan<std::uint32_t>(PostScratch::kDirectory), .tables = tables},
                .routed = ptr(FloatBinding{*expert_.output, expert_.output_buffer_id}), .combined = ptr(terminal_.block),
                .terminal = write(terminal_), .team = team()};
            if (shared_)
                b.shared = rocm::ResidentSharedExpert{matrix(shared_->gate_w, shared_->intermediate, width),
                    matrix(shared_->up_w, shared_->intermediate, width), matrix(shared_->down_w, width, shared_->intermediate),
                    shared_->swiglu_activation.operandLimit(), ptr(FloatBinding{*shared_->gate_scratch, shared_->gate_scratch_buffer_id}),
                    ptr(FloatBinding{*shared_->up_scratch, shared_->up_scratch_buffer_id}), ptr(FloatBinding{*shared_->output, shared_->output_buffer_id})};
            program_.emplace(rocm::ResidentPostProgram::prepare(device(), b, getWorkspace()->id(), sealCoResidentProcessors()));
        }
        void recordProgram(void *stream, std::uint64_t generation) override { program_->record(stream, generation); }
        void dropProgram() override { program_.reset(); }
        void mixPolicy(Signature &s) const override
        {
            const auto &h = read_;
            s.mix(low_.groups); s.mix(low_.rank); s.mix(low_.groupWidth);
            s.mix(h.hc); s.mix(h.hidden); s.mix(h.sinkhornIters); s.real(h.normEps); s.real(h.hcEps); s.real(h.outputEps);
            s.mix(router_.num_experts); s.mix(router_.top_k); s.real(router_.scoring_route_scale); s.address(router_.scoring_token_ids);
            s.mix(router_.scoring_image_sentinel_base); s.mix(router_.scoring_image_sentinel_count);
            s.mix(expert_.layer_idx); s.mix(expert_.expert_intermediate); s.real(expert_.swiglu_activation.operandLimit());
            if (auto *table = dynamic_cast<DeviceMoERuntimeTable *>(expert_.moe_runtime_table)) s.address(table->deviceLayerState(expert_.layer_idx));
            if (shared_) { s.mix(shared_->intermediate); s.real(shared_->swiglu_activation.operandLimit()); }
        }

        const Primitive::GroupedProjection low_;
        const Projection output_;
        const Primitive::HCWrite attention_;
        const Projection mix_;
        const Primitive::HCRead read_;
        const MoERoutingStage::Params router_;
        const MoEExpertComputeStage::Params expert_;
        const std::optional<SharedExpertFFNStage::Params> shared_;
        const Primitive::HCWrite terminal_;
        std::optional<rocm::ResidentPostProgram> program_;
    };

    // ------------------------------------------------------------------ graph roles
    /** @brief Reads typed stages of one participant and collects them as members of a region. */
    class RegionReader
    {
    public:
        RegionReader(ComputeGraph &graph, const ROCmResidentRows &rows)
            : graph_(graph), compose_(graph), prefill_(std::get_if<ROCmPrefillRows>(&rows)),
              device_(prefill_ ? prefill_->device : std::get<ExactDecodeRow>(rows).device())
        { require(device_.is_rocm(), "needs a ROCm participant"); }

        [[nodiscard]] DeviceId device() const { return device_; }
        [[nodiscard]] bool decode() const { return !prefill_; }
        [[nodiscard]] GraphNodeRef producer(const GraphNodeRef &ref) const
        {
            const auto &edges = graph_.getNode(ref.name())->dependencies;
            require(edges.size() == 1u, "a hyper-connection read needs one mix producer");
            return compose_.ref(edges.front());
        }
        const Projection &gemm(const GraphNodeRef &ref)
        {
            const auto *s = dynamic_cast<const GEMMStage *>(&stage(ref));
            require(s, "a projection role is not an original GEMM");
            return s->getParams();
        }
        template<class Operation> const Operation &primitive(const GraphNodeRef &ref)
        {
            const auto *s = dynamic_cast<const Primitive *>(&stage(ref));
            const int capacity = prefill_ ? prefill_->rows.physicalRows() : 1;
            const auto *const count = prefill_ ? prefill_->rows.countOwner() : nullptr;
            require(s && s->getParams().rows.capacity == capacity, "a primitive has a foreign row envelope");
            const auto &live = s->getParams().rows.liveRows;
            const auto *owner = live ? std::get_if<NativeIntInput>(&live->value) : nullptr;
            require(count ? owner && owner->owner == device_ && owner->data == count && owner->capacity == 1 : !live, "a primitive has a foreign row owner");
            const auto *op = std::get_if<Operation>(&s->getParams().operation);
            require(op, "a primitive has an unexpected role");
            return *op;
        }
        void follows(const GraphNodeRef &later, const GraphNodeRef &earlier) const
        { require(graph_.hasDependency(later.name(), earlier.name()), "an original ordering edge is missing"); }
        [[nodiscard]] size_t flops() const { return flops_; }
        std::vector<GraphNodeRef> members;

    private:
        const IComputeStage &stage(const GraphNodeRef &ref)
        {
            compose_.requireMember(ref, "DeepSeek-V4 ROCm region");
            const auto *n = graph_.getNode(ref.name());
            require(n && n->device == device_, "a region contains a foreign stage");
            members.push_back(ref);
            flops_ += n->stage->estimatedFlops();
            return *n->stage;
        }

        ComputeGraph &graph_;
        const GraphComposer compose_;
        const ROCmPrefillRows *const prefill_;
        const DeviceId device_;
        size_t flops_ = 0u;
    };
} // namespace

void lowerROCmAttentionIngress(ComputeGraph &graph, const ROCmResidentRows &rows, DecodeIngressRegion region)
{
    RegionReader r(graph, rows);
    const auto &read = r.primitive<Primitive::HCRead>(region.normalized);
    IngressDeclaration d{r.gemm(r.producer(region.normalized)), read, r.gemm(region.queryA), r.gemm(region.queryB), r.gemm(region.rawKV),
        r.primitive<Head>(region.queryBottleneck), r.primitive<Head>(region.queryFinish), r.primitive<Head>(region.rawFinish), {}, {}};
    const auto compact = [&](const DecodeCompressorRegion &refs) {
        require(refs.publication.has_value(), "a compressor has no publication");
        const auto &p = *refs.publication;
        const auto &pool = r.primitive<Primitive::CompressorPool>(p.pool);
        Compressor out{r.gemm(refs.kv), r.gemm(refs.score), pool};
        r.follows(p.pool, refs.kv);
        r.follows(p.pool, refs.score);
        require(pool.kv.tensor == out.kv.C && pool.score.tensor == out.score.C && !pool.kv.byteOffset && !pool.score.byteOffset,
            "a compressor does not read its own projections");
        if (r.decode())
        {
            require(p.carry.name() == p.pool.name() && pool.carry == Primitive::CompressorCarry::CommitOriginalDecodeRow,
                "decode needs the one-row pool-and-carry publication");
            return out;
        }
        const auto &carry = r.primitive<Primitive::CompressorStore>(p.carry);
        r.follows(p.carry, p.pool);
        const auto &a = pool.geometry, &b = carry.geometry;
        require(pool.carry == Primitive::CompressorCarry::SeparatePublication && sameView(pool.kv, carry.kv) &&
            sameView(pool.score, carry.score) && sameView(pool.stateKV, carry.stateKV) && sameView(pool.stateScore, carry.stateScore) &&
            pool.ape.tensor == carry.ape.tensor && a.ratio == b.ratio && a.headDim == b.headDim && a.stream == b.stream &&
            a.poolRows == b.poolRows && a.ropeDim == b.ropeDim, "pool and carry describe different state");
        return out;
    };
    if (region.compressor) d.compressor = compact(*region.compressor);
    if (const auto &i = region.indexer)
        d.indexer = Indexer{compact(i->compressor), r.gemm(i->weights), r.gemm(i->query), r.primitive<Head>(i->queryFinish)};
    auto stage = std::make_unique<ROCmIngressStage>(r.device(), rows, std::move(d), r.flops());
    (void)lowerLocalMegakernelRegion(graph, {.members = std::move(r.members), .terminal = region.queryFinish, .replacement = std::move(stage)});
}

GraphNodeRef lowerROCmAttention(ComputeGraph &graph, const ROCmResidentRows &rows, const ROCmAttentionRegion &region)
{
    RegionReader r(graph, rows);
    std::optional<Primitive::IndexerTopK> indexer;
    if (region.shortlist)
    {
        indexer = r.primitive<Primitive::IndexerTopK>(*region.shortlist);
        r.follows(region.attention, *region.shortlist);
    }
    const auto &attention = r.primitive<Primitive::SparseAttention>(region.attention);
    const auto &raw = r.primitive<Primitive::RawStore>(region.rawStore);
    r.follows(region.rawStore, region.attention);
    const auto *const consumer = dynamic_cast<const Primitive *>(graph.getNode(region.grouped.name())->stage.get());
    const auto *const grouped = consumer ? std::get_if<Primitive::GroupedProjection>(&consumer->getParams().operation) : nullptr;
    require(grouped && sameView(grouped->input, attention.output) && grouped->groupWidth % attention.format.headDim == 0 &&
        grouped->groups * grouped->groupWidth == attention.heads * attention.format.headDim, "attention does not feed the grouped projection");
    r.follows(region.grouped, region.attention);
    auto stage = std::make_unique<ROCmAttentionStage>(r.device(), rows, attention, raw, std::move(indexer),
        grouped->groupWidth / attention.format.headDim, r.flops());
    return lowerLocalMegakernelRegion(graph, {.members = std::move(r.members), .terminal = region.rawStore, .replacement = std::move(stage)});
}

namespace
{
    /**
     * @brief Collect the typed stages between the attention write and the feed-forward write.
     *
     * Stages are recognized by type; nothing outside the known roles may be absorbed.
     * @param members Receives every absorbed node, including the attention output chain.
     */
    PostRoles postRoles(ComputeGraph &graph, DeviceId device, const ROCmPostRegion &region, std::vector<GraphNodeRef> &members)
    {
        const GraphComposer compose(graph);
        PostRoles roles;
        std::unordered_set<std::string> seen{region.attentionWrite.name(), region.ffnWrite.name()};
        std::vector<std::string> wave{region.ffnWrite.name()};
        const auto local = [&](const std::string &name) -> const IComputeStage & {
            const auto *node = graph.getNode(name);
            require(node && node->device == device && node->stage->device() == device && !node->stage->isCollectiveStage() &&
                !node->stage->isManualGraphBoundary(), "post-attention region contains a collective or a hosted expert");
            return *node->stage;
        };
        const auto take = [](auto *&role, const auto *found) {
            if (!found) return false;
            require(!role, "a post-attention role appears twice");
            role = found;
            return true;
        };
        for (std::size_t n = 0; n < wave.size(); ++n)
        {
            const auto *const stage = &local(wave[n]);
            const auto *const primitive = dynamic_cast<const Primitive *>(stage);
            const bool known = primitive
                ? (std::holds_alternative<Primitive::HCWrite>(primitive->getParams().operation) ? take(roles.ffnWrite, primitive)
                   : std::holds_alternative<Primitive::HCRead>(primitive->getParams().operation) && take(roles.ffnRead, primitive))
                : take(roles.mix, dynamic_cast<const GEMMStage *>(stage)) || take(roles.router, dynamic_cast<const MoERoutingStage *>(stage)) ||
                  take(roles.routed, dynamic_cast<const MoEExpertComputeStage *>(stage)) ||
                  take(roles.shared, dynamic_cast<const SharedExpertFFNStage *>(stage)) ||
                  take(roles.combine, dynamic_cast<const ResidualAddStage *>(stage));
            require(known, "post-attention region contains an unknown stage");
            for (const auto &producer : graph.getNode(wave[n])->dependencies)
                if (seen.insert(producer).second) wave.push_back(producer);
        }
        require(roles.ffnWrite && roles.ffnRead && roles.mix && roles.router && roles.routed, "post-attention region is incomplete");
        require(!seen.contains(region.grouped.name()) && !seen.contains(region.projection.name()), "the feed-forward branch bypasses the attention write");
        require(graph.hasDependency(region.projection.name(), region.grouped.name()) &&
            graph.hasDependency(region.attentionWrite.name(), region.projection.name()), "the attention output chain is broken");
        roles.grouped = dynamic_cast<const Primitive *>(&local(region.grouped.name()));
        roles.attentionWrite = dynamic_cast<const Primitive *>(&local(region.attentionWrite.name()));
        roles.output = dynamic_cast<const GEMMStage *>(&local(region.projection.name()));
        require(roles.grouped && std::holds_alternative<Primitive::GroupedProjection>(roles.grouped->getParams().operation) &&
            roles.attentionWrite && std::holds_alternative<Primitive::HCWrite>(roles.attentionWrite->getParams().operation) &&
            roles.output, "the attention output chain has unexpected stages");
        members = {region.grouped, region.projection, region.attentionWrite};
        for (auto name = wave.rbegin(); name != wave.rend(); ++name) members.push_back(compose.ref(*name));
        return roles;
    }
}

void lowerROCmPostAttention(ComputeGraph &graph, const ROCmResidentRows &rows, const ROCmPostRegion &region)
{
    RegionReader r(graph, rows);
    std::vector<GraphNodeRef> members;
    const auto roles = postRoles(graph, r.device(), region, members);
    // The attention chain and the residual writes must share the exact row authority.
    (void)r.primitive<Primitive::GroupedProjection>(region.grouped);
    (void)r.primitive<Primitive::HCWrite>(region.attentionWrite);
    (void)r.primitive<Primitive::HCWrite>(region.ffnWrite);
    size_t flops = 0u;
    for (const auto &member : members) flops += graph.getNode(member.name())->stage->estimatedFlops();
    auto stage = std::make_unique<ROCmPostStage>(r.device(), rows, roles, flops);
    (void)lowerLocalMegakernelRegion(graph, {.members = std::move(members), .terminal = region.ffnWrite, .replacement = std::move(stage)});
}

void declareROCmPostAttention(ComputeGraph &graph, DeviceId device, int rows, const ROCmPostRegion &region)
{
    std::vector<GraphNodeRef> members;
    const auto roles = postRoles(graph, device, region, members);
    require(rows > 0, "the declaration graph has no rows");
    WorkspaceRequirements requirements;
    PostScratch::each(std::size_t(rows), roles.routed->declaration(),
        [&](const char *name, std::size_t bytes) { requirements.buffers.push_back({name, bytes, 256u, true}); });
    // The attention that feeds this region keeps its original stage in the declaration
    // graph; its resident scratch is declared here with the rest of the layer.
    const auto producerOf = [&]<class Operation>(const std::string &consumer, std::type_identity<Operation>) {
        std::pair<const Operation *, std::string> found{};
        for (const auto &producer : graph.getNode(consumer)->dependencies)
            if (const auto *p = dynamic_cast<const Primitive *>(graph.getNode(producer)->stage.get()))
                if (const auto *o = std::get_if<Operation>(&p->getParams().operation)) found = {o, producer};
        return found;
    };
    const auto [attention, attentionName] = producerOf(region.grouped.name(), std::type_identity<Primitive::SparseAttention>{});
    require(attention, "the declaration graph has no attention before its output projection");
    const auto *const indexer = attention->access == CompressedAccess::Selected
        ? producerOf(attentionName, std::type_identity<Primitive::IndexerTopK>{}).first : nullptr;
    require((attention->access == CompressedAccess::Selected) == (indexer != nullptr), "the declaration graph has no shortlist before its attention");
    AttentionScratch::each(AttentionScratch::layout(false, rows, *attention), indexer,
        [&](const char *name, std::size_t bytes) { requirements.buffers.push_back({name, bytes, 256u, true}); });
    requirements.buffers.push_back(teamDescriptor());
    StageBufferContract contract;
    GraphArenaDependencyTracker external;
    for (const auto &member : members)
    {
        const auto original = graph.getNode(member.name())->stage->bufferContract();
        for (const auto &view : external.observeStage(original)) contract.inputs.push_back(view);
        appendResidentPostWrites(contract, original);
        contract.weight_tensors.insert(contract.weight_tensors.end(), original.weight_tensors.begin(), original.weight_tensors.end());
        contract.prepared_weights.insert(contract.prepared_weights.end(), original.prepared_weights.begin(), original.prepared_weights.end());
    }
    (void)lowerLocalMegakernelRegion(graph, {.members = std::move(members), .terminal = region.ffnWrite,
        .replacement = std::make_unique<ROCmWorkspaceDeclaration>(device, std::move(requirements), std::move(contract))});
}
} // namespace llaminar2::deepseek4
#endif
