/**
 * @file DeepSeekV4DecodeOutputLowering.cpp
 * @brief Wire the retained CUDA output component to original prepared weights and arena ownership.
 *
 * CUDA launch geometry and native reduction selection live below this stage.
 * The stage owns immutable bindings and physical leases, not a second buffer
 * allocation or a projection workspace outside the participant's planner.
 */
#include "DeepSeekV4DecodeOutputLowering.h"
#include "execution/local_execution/graph/ICapturedCoResidentStage.h"

#ifdef HAVE_CUDA
#include "DeepSeekV4PrimitiveStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeOutput.h"
#include "kernels/cuda/gemm/CUDAQuantisedGemmKernel.h"
#include "loaders/PreparedWeightStore.h"
#include "transfer/TransferEngine.h"

#include <array>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
    using Primitive = DeepSeekV4PrimitiveStage;

    /** @brief Reject foreign original bindings before a region or native lease can change. */
    void require(bool condition, const char *reason)
    {
        if (!condition) throw std::invalid_argument(reason);
    }

    /** @brief Original standalone grouped output's native view. */
    WeightFormat groupedEncoding(TensorType type)
    {
        switch (type)
        {
            case TensorType::Q8_0: return WeightFormat::Q8_0;
            case TensorType::BF16: return WeightFormat::BF16;
            case TensorType::FP32: return WeightFormat::FP32;
            default: throw std::invalid_argument("DeepSeek-V4 wo_a requires its original Q8_0, BF16, or FP32 encoding");
        }
    }

    /** @brief Positive physical view borrowed from the graph with its exact capture identity. */
    struct FloatView
    {
        FloatBinding binding;
        std::size_t elements;
        std::shared_ptr<const CapturedDeviceStorageLease> lease;

        /** @brief Resolve only the original declared FP32 range. */
        [[nodiscard]] float *pointer() const
        {
            return reinterpret_cast<float *>(static_cast<std::byte *>(binding.tensor->gpu_data_ptr()) + binding.byteOffset);
        }
        /** @return Allocation prefix containing this original subview. */
        [[nodiscard]] std::size_t extent() const noexcept { return binding.byteOffset + elements * sizeof(float); }
    };

    /** @brief Fixed original output region; this object never carries live inference state. */
    class RetainedDecodeOutput final : public IComputeStage, public IWorkspaceConsumer, public ICapturedCoResidentStage
    {
        enum View : unsigned { Attention, LowRank, Projection, Post, Comb, Trunk, Output, ViewCount };
    public:
        /** @brief Seal complete source primitive bindings before replacing their region. */
        RetainedDecodeOutput(ExactDecodeRow row, const Primitive::GroupedProjection &a,
            const GEMMStage::Params &b, const Primitive::HCWrite &hc)
            : IComputeStage(row.device()), row_(row), a_(a), b_(b), hc_(hc),
              views_{{{a.input, static_cast<std::size_t>(a.groups) * a.groupWidth, {}},
                      {a.output, static_cast<std::size_t>(b.k), {}},
                      {hc.block, static_cast<std::size_t>(b.n), {}},
                      {hc.post, static_cast<std::size_t>(hc.hc), {}},
                      {hc.comb, static_cast<std::size_t>(hc.hc) * hc.hc, {}},
                      {hc.trunk, static_cast<std::size_t>(hc.hc) * hc.hidden, {}},
                      {hc.output, static_cast<std::size_t>(hc.hc) * hc.hidden, {}}}}
        {
            require(a_.weight.tensor && b_.prepared_ref && b_.prepared_store && b_.B &&
                    b_.A == a_.output.tensor && b_.C == hc_.block.tensor &&
                    b_.a_buffer_id == a_.output.buffer && b_.c_buffer_id == hc_.block.buffer &&
                    b_.m == 1 && b_.k > 0 && b_.n > 0 && hc_.hidden == b_.n &&
                    a_.groups > 0 && a_.rank > 0 && a_.groupWidth > 0 &&
                    static_cast<std::int64_t>(a_.groups) * a_.rank == b_.k &&
                    hc_.hc > 0 && hc_.hc <= 4 && b_.alpha == 1.f && b_.beta == 0.f && !b_.bias &&
                    !b_.bias_tensor && !b_.bias_required && !b_.needs_allreduce && !b_.gate_input && !b_.do_swiglu &&
                    !b_.hc_down_output && !b_.hc_prepublished_down && !b_.hc_branch_norm_input && !b_.hc_residual_down &&
                    !b_.hc_short_k_read && !b_.gated_norm && !b_.projection_row_work && !b_.prefill_live_rows &&
                    !b_.force_decode_equivalent_verifier_prefill && !b_.verifier_row_range && !b_.request_rows &&
                    b_.quantized_operand_precision == QuantizedActivationOperandPrecision::SingleQ8,
                "DeepSeek-V4 decode output cannot absorb non-original projection semantics");
            // wo_b's ordinary GEMM sees whole tensor bases. Do not silently
            // change its original operands to smaller graph-local subviews.
            require(!a_.output.byteOffset && !hc_.block.byteOffset,
                "DeepSeek-V4 decode output cannot replace a shifted intermediate");
            for (const auto &v : views_)
                require(v.binding.tensor && v.binding.tensor->native_type() == TensorType::FP32 &&
                        v.elements && v.binding.byteOffset <= v.binding.tensor->size_bytes() &&
                        v.elements <= (v.binding.tensor->size_bytes() - v.binding.byteOffset) / sizeof(float),
                    "DeepSeek-V4 decode output has an invalid arena view");
            for (const auto destination : {LowRank, Projection, Output})
                for (unsigned source = 0u; source < ViewCount; ++source)
                {
                    if (source == destination || views_[source].binding.tensor != views_[destination].binding.tensor)
                        continue;
                    const auto &s = views_[source];
                    const auto &d = views_[destination];
                    const bool aliases = s.binding.byteOffset < d.extent() && d.binding.byteOffset < s.extent();
                    require(!aliases || (destination == Output && source == Trunk &&
                        s.binding.byteOffset == d.binding.byteOffset && s.extent() == d.extent()),
                        "DeepSeek-V4 decode output permits only exact in-place trunk aliasing");
                }
        }

        /** @return Time attribution stays under the explicit output projection, not attention or bank publication. */
        ComputeStageType type() const override { return ComputeStageType::GEMM; }
        /** @return Native selection is sealed before recording, not on request replay. */
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        { return GraphLaunchPreparationPolicy::CaptureOnly; }
        /** @return This stage requires cold native preparation. */
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        /** @return No eager, unprepared or foreign-stream path is capturable. */
        bool isGraphCapturable() const override { return static_cast<bool>(program_); }
        /** @return This concrete stage owns only the native CUDA launch. */
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }

        /** @return Original prepared source identity remains authoritative before graph construction can proceed. */
        bool validatePreparedWeights(std::string *error) const override
        {
            const auto view = b_.prepared_store->binding(*b_.prepared_ref);
            if (view && view->immutable && view->tensor == b_.B && b_.prepared_store->gemmKernel(*b_.prepared_ref))
                return true;
            if (error) *error = "DeepSeek-V4 decode output lost its original immutable prepared wo_b";
            return false;
        }

        /** @return The identical original dense K32 scratch roles; floating does not need these buffers. */
        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            if (floating()) return {};
            WorkspaceRequirements result;
            result.buffers = {{GemmWorkspaceBuffers::QUANT_A, static_cast<std::size_t>(b_.k), 256u, true},
                              {GemmWorkspaceBuffers::SCALES_A_BLOCKWISE,
                                static_cast<std::size_t>(b_.k / 32) * sizeof(float), 256u, true}};
            return result;
        }
        /** @brief Bind the original serialized projection workspace before native preparation. */
        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            require(!program_ || workspace_ == workspace, "Cannot replace retained DeepSeek-V4 output workspace");
            workspace_ = workspace;
        }
        /** @brief Only retired captures may release the original manager. */
        void unbindWorkspace() override { bindWorkspace(nullptr); }
        /** @return The graph's original workspace is wired. */
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        /** @return The graph's original participant-local workspace. */
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        /** @return Original graph memory roles, including the two observable output intermediates. */
        StageBufferContract bufferContract() const override
        {
            auto contract = StageBufferContract::build();
            for (auto v : {Attention, Post, Comb}) contract.addInput(views_[v].binding.buffer);
            for (auto v : {LowRank, Projection}) contract.addOutput(views_[v].binding.buffer);
            if (views_[Trunk].binding.buffer == views_[Output].binding.buffer)
                contract.addPreallocatedInOut(views_[Trunk].binding.buffer);
            else
            {
                contract.addInput(views_[Trunk].binding.buffer);
                contract.addOutput(views_[Output].binding.buffer);
            }
            contract.addWeight(const_cast<TensorBase *>(a_.weight.tensor));
            contract.addPreparedWeight(const_cast<ITensor *>(b_.B), b_.prepared_store, *b_.prepared_ref);
            return contract;
        }

        /** @return The same original FP32 values at the visible output boundary. */
        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo out;
            const auto append = [&](const char *name, View role) {
                const auto &v = views_[role];
                const auto *base = static_cast<const std::byte *>(v.binding.tensor->raw_data());
                out.outputs.push_back({name, base ? base + v.binding.byteOffset : nullptr, 1u, v.elements,
                    "FP32", sizeof(float), v.elements * sizeof(float), v.binding.tensor, {}, v.binding.byteOffset});
            };
            append("wo_a", LowRank);
            append("wo_b", Projection);
            append("output", Output);
            return out;
        }

        /** @brief Cold resolve of all exact original tensor, workspace and prepared-weight leases. */
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2u && !isGraphCaptureActive(),
                "DeepSeek-V4 decode output needs its original cold CUDA worker and stream");
            if (program_)
            {
                verify(stream);
                return true;
            }
            require(validatePreparedWeights(nullptr), "DeepSeek-V4 capture lost prepared wo_b ownership");
            engine_ = b_.prepared_store->gemmKernel(*b_.prepared_ref);
            const auto &transfer = TransferEngine::instance();
            for (auto &v : views_)
                v.lease = transfer.retainCapturedDeviceStorage(*v.binding.tensor, device(), v.extent());
            original_a_ = a_.weight.tensor->gpu_data_ptr();
            require(original_a_, "DeepSeek-V4 capture lost original wo_a weight address");
            weight_ = transfer.retainCapturedDeviceStorage(*a_.weight.tensor, device(), a_.weight.tensor->size_bytes());
            cuda::DecodeProjectionWeights weights;
            std::span<std::int8_t> codes;
            std::span<float> scales;
            if (floating())
            {
                ContiguousFloatingPointWeightDescriptor d;
                require(engine_->exportContiguousFloatingPointWeights(d) && d.valid() && d.type == b_.B->native_type(),
                        "DeepSeek-V4 decode output needs its original native floating weights");
                using E = cuda::FloatingDecodeProjection::Encoding;
                weights = cuda::FloatingDecodeProjection{d.type == TensorType::FP32 ? E::FP32 :
                    d.type == TensorType::FP16 ? E::FP16 : E::BF16, d.data, d.n, d.k};
            }
            else
            {
                DeviceNativeQuantisedMatrixDesc d;
                require(engine_->inspectPreparedNativeQuantisedMatrixDesc(d) && d.valid() &&
                        ::llaminar2::cuda::prepareNativeIQGridTablesCUDA(device().ordinal),
                        "DeepSeek-V4 decode output needs its original prepared native descriptor and IQ tables");
                weights = cuda::NativeDecodeProjection{d};
                codes_ = workspace_->retainBuffer(GemmWorkspaceBuffers::QUANT_A, 0u, b_.k);
                scales_ = workspace_->retainBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE, 0u, b_.k / 32 * sizeof(float));
                codes = {static_cast<std::int8_t *>(codes_->data()), static_cast<std::size_t>(b_.k)};
                scales = {static_cast<float *>(scales_->data()), static_cast<std::size_t>(b_.k / 32)};
            }
            constexpr RowExtent row{1, nullptr};
            const auto ptr = [&](View v) { return views_[v].pointer(); };
            workspace_id_ = workspace_->id();
            program_ = cuda::DecodeOutputProgram::prepare(device(), {
                {row, a_.groups, a_.rank, a_.groupWidth, groupedEncoding(a_.weight.tensor->native_type()),
                 original_a_, ptr(Attention), ptr(LowRank)}, weights, ptr(Projection),
                {row, hc_.hc, hc_.hidden, ptr(Projection), ptr(Post), ptr(Comb), ptr(Trunk), ptr(Output)},
                codes, scales}, workspace_id_, sealCoResidentProcessors());
            // This subprogram is ordered before routing and does not poll a
            // co-resident CPU/GPU service. A future survivor that does must
            // carry that explicit service's proved residency requirement.
            recording_stream_ = stream;
            verify(stream);
            return true;
        }

        /** @brief Submit precisely one original local CUDA output body during graph recording. */
        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device() && isGraphCaptureActive(),
                "Retained DeepSeek-V4 decode output cannot execute outside its original capture");
            const auto execution = gpuExecution();
            verify(execution.nativeStream());
            for (auto v : {Attention, Post, Comb, Trunk}) execution.requirePreparedInput(views_[v].binding.tensor);
            execution.requirePreparedInput(const_cast<TensorBase *>(a_.weight.tensor));
            for (auto v : {LowRank, Projection, Output}) execution.requirePreparedOutput(views_[v].binding.tensor);
            program_->record(execution.nativeStream(), workspace_id_);
            for (auto v : {LowRank, Projection, Output}) execution.publish(views_[v].binding.tensor);
            return true;
        }

        /** @return Immutable original graph variant; no live position or scratch content is read. */
        std::uint64_t graphCaptureVariantSignature() const override
        {
            if (program_) verify(recording_stream_);
            std::uint64_t h = 14695981039346656037ull;
            const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
            for (const auto &v : views_)
            {
                mix(reinterpret_cast<std::uintptr_t>(v.binding.tensor));
                mix(v.binding.byteOffset);
                mix(v.elements);
            }
            mix(reinterpret_cast<std::uintptr_t>(row_.snapshot().position));
            mix(reinterpret_cast<std::uintptr_t>(row_.snapshot().cached_tokens));
            mix(reinterpret_cast<std::uintptr_t>(a_.weight.tensor));
            mix(b_.prepared_ref->binding_id);
            mix(a_.groups); mix(a_.rank); mix(a_.groupWidth); mix(b_.n); mix(b_.k); mix(hc_.hc); mix(hc_.hidden);
            return h ? h : 1ull;
        }

        /** @brief Clear borrowed physical roots only at the existing capture retirement boundary. */
        void invalidateKernelDynamicState() override
        {
            program_.reset();
            weight_.reset();
            codes_.reset();
            scales_.reset();
            for (auto &v : views_) v.lease.reset();
            original_a_ = nullptr;
            engine_ = nullptr;
            recording_stream_ = nullptr;
            workspace_id_ = 0u;
        }
        /** @brief Retained captures have no host request state to refresh. */
        void resetSessionStatePreservingCapturedReplay() override {}
        /** @brief Lazy cold preparation has no request state to change. */
        void resetSessionStatePreservingLazyInitialization() override {}

    private:
        /** @return Storage format comes from the original immutable tensor declaration. */
        bool floating() const
        {
            const auto t = b_.B->native_type();
            return t == TensorType::FP32 || t == TensorType::FP16 || t == TensorType::BF16;
        }
        /** @brief Fail if any prepared or workspace address changed after the exact program was sealed. */
        void verify(void *stream) const
        {
            require(program_ && weight_ && engine_ && workspace_ && stream && stream == recording_stream_ &&
                    workspace_->id() == workspace_id_ && b_.prepared_store->gemmKernel(*b_.prepared_ref) == engine_ &&
                    a_.weight.tensor->gpu_data_ptr() == original_a_, "DeepSeek-V4 retained output capture identity changed");
            if (codes_)
                require(scales_ && workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A) == codes_->data() &&
                        workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE) == scales_->data(),
                    "DeepSeek-V4 retained K32 workspace changed after capture admission");
            const auto &transfer = TransferEngine::instance();
            transfer.requireCapturedDeviceStorage(*weight_, *a_.weight.tensor, device(), a_.weight.tensor->size_bytes());
            for (const auto &v : views_)
                transfer.requireCapturedDeviceStorage(*v.lease, *v.binding.tensor, device(), v.extent());
        }

        const ExactDecodeRow row_;
        const Primitive::GroupedProjection a_;
        const GEMMStage::Params b_;
        const Primitive::HCWrite hc_;
        std::array<FloatView, ViewCount> views_;
        std::shared_ptr<const CapturedDeviceStorageLease> weight_;
        std::shared_ptr<const WorkspaceBufferLease> codes_, scales_;
        std::optional<cuda::DecodeOutputProgram> program_;
        void *recording_stream_ = nullptr;
        const void *original_a_ = nullptr;
        DeviceWorkspaceManager *workspace_ = nullptr;
        ITensorGemm *engine_ = nullptr;
        std::uint64_t workspace_id_ = 0u;
    };
}

void lowerDecodeOutput(ComputeGraph &graph, ExactDecodeRow row,
    GraphNodeRef grouped, GraphNodeRef projection, GraphNodeRef trunk)
{
    require(grouped.belongsTo(graph) && projection.belongsTo(graph) && trunk.belongsTo(graph),
        "DeepSeek-V4 output lowerer received a foreign graph node");
    const auto stage = [&](const GraphNodeRef &node) -> const IComputeStage * {
        const auto *entry = graph.getNode(node.name());
        require(entry && entry->device == row.device(), "DeepSeek-V4 output lowerer lost a participant-local stage");
        return entry->stage.get();
    };
    const auto *a = dynamic_cast<const Primitive *>(stage(grouped));
    const auto *b = dynamic_cast<const GEMMStage *>(stage(projection));
    const auto *write = dynamic_cast<const Primitive *>(stage(trunk));
    const auto *groupedOp = a ? std::get_if<Primitive::GroupedProjection>(&a->getParams().operation) : nullptr;
    const auto *hcOp = write ? std::get_if<Primitive::HCWrite>(&write->getParams().operation) : nullptr;
    require(a && b && write && groupedOp && hcOp && a->getParams().rows.capacity == 1 &&
            !a->getParams().rows.liveRows && write->getParams().rows.capacity == 1 && !write->getParams().rows.liveRows,
        "DeepSeek-V4 output lowering requires original fixed-row wo_a, wo_b and HC write");
    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = {grouped, projection, trunk}, .terminal = trunk,
        .replacement = std::make_unique<RetainedDecodeOutput>(row, *groupedOp, b->getParams(), *hcOp)});
}
} // namespace llaminar2::deepseek4
#endif
