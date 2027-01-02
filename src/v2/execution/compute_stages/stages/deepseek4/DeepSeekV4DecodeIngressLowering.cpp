/**
 * @file DeepSeekV4DecodeIngressLowering.cpp
 * @brief Authenticate the original pre-attention operand DAG and lower it to one CUDA grid.
 *
 * Cold construction consumes typed primitive roles, then preserves every
 * visible intermediate with its original physical storage. Explicit bank and
 * attention consumers inherit the completed ingress edge; no host or bank
 * work is recorded inside the local tile program.
 */
#include "DeepSeekV4DecodeIngressLowering.h"
#include "../GEMMArenaReshapeStage.h"
#include "DeepSeekV4PriorFFN.h"
#include "execution/local_execution/graph/ICapturedCoResidentStage.h"
#include "models/deepseek4/DeepSeekV4CUDAArrivalWork.h"
#include "models/deepseek4/DeepSeekV4HeadMixArithmetic.h"

#ifdef HAVE_CUDA
#include "DeepSeekV4PrimitiveStage.h"
#include "../HiddenStateRowSelectStage.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4HeadIngress.h"
#include "DeepSeekV4PreSumIngress.h"
#include "models/deepseek4/DeepSeekV4IngressIdentity.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/moe/ICUDANativeArrivalCaptureStage.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressWorkspace.h"
#include "kernels/deepseek4/DeepSeekV4PrefillScratchRegions.h"
#include "utils/PerfStatsCollector.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngress.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillGridControl.h"
#include "kernels/cuda/gemm/CUDAQuantisedGemmKernel.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"

#include <algorithm>
#include <bit>
#include <array>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
std::optional<ExactPrefillIngressRows> ExactPrefillIngressRows::from(const ForwardInput *forward, DeviceId device,
    const StageRows &stage, const std::int32_t *positions)
{
    if (!forward || !device.is_cuda() || forward->execution_phase != ForwardExecutionPhase::Prefill ||
        forward->execution_role != ForwardExecutionRole::MainInference ||
        !executableForwardSubmissionIntent(forward->graph_submission_intent) || (!forward->device_prefill_chunk && !forward->serving_piece_rows_device))
        return std::nullopt;
    const auto *count = stage.liveRows ? std::get_if<NativeIntInput>(&stage.liveRows->value) : nullptr;
    const auto *const owner = prefillRowsOwner(*forward);
    if (!owner || forward->device != device || stage.capacity != forward->seq_len ||
        !positions || positions != forward->position_ids_device || !count || count->owner != device ||
        count->data != owner || count->capacity != 1)
        throw std::invalid_argument("DeepSeek-V4 prefill ingress needs the original CUDA chunk and exact live-row owner");
    // A serving piece must never fall back to the arena banks: the graph has to name the state of its request.
    return ExactPrefillIngressRows{.device = device, .rows = DeviceRowRange::deviceCounted(stage.capacity, count->data), .positions = positions,
        .servingPiece = forward->serving_piece_rows_device != nullptr};
}

namespace
{
    using Primitive = DeepSeekV4PrimitiveStage;
    /** @brief Original projection policy lowered onto its authenticated physical arena interval. */
    using LocalIngressRows = std::variant<ExactDecodeRow, ExactPrefillIngressRows, ExactVerifierIngressRows>;

    struct Projection : GEMMStage::Params
    {
        std::size_t outputOffset = 0;
    };
    using Head = Primitive::HeadNormRope;

    /** @brief Reject foreign original bindings before a contraction can mutate the graph. */
    void require(bool condition, const char *reason)
    {
        if (!condition) throw std::invalid_argument(reason);
    }

    /** @brief The original, unfused prepared GEMM has no independent epilogue or collective. */
    bool originalProjection(const Projection &p, int rows)
    {
        return p.m == rows && p.n > 0 && p.k > 0 && p.A && p.B && p.C && p.a_buffer_id && p.c_buffer_id &&
            p.prepared_ref && p.prepared_store && p.alpha == 1.f && p.beta == 0.f && !p.bias && !p.bias_tensor &&
            !p.bias_required && !p.needs_allreduce && !p.gate_input && !p.do_swiglu && !p.hc_down_output &&
            !p.hc_prepublished_down && !p.hc_branch_norm_input && !p.hc_residual_down && !p.hc_short_k_read &&
            !p.gated_norm && !p.projection_row_work && !p.prefill_live_rows && !p.request_rows &&
            !p.verifier_row_range && !p.force_decode_equivalent_verifier_prefill &&
            p.quantized_operand_precision == QuantizedActivationOperandPrecision::SingleQ8;
    }

    /** @brief Both the attention and terminal head ingress borrow the same immutable matrix ABI. */
    cuda::DecodeProjectionOutput preparedProjection(const Projection &p, ITensorGemm &engine)
    {
        auto *root = dynamic_cast<TensorBase &>(*p.C).gpu_data_ptr();
        auto *out = reinterpret_cast<float *>(static_cast<std::byte *>(root) + p.outputOffset);
        const auto type = p.B->native_type();
        if (type == TensorType::FP32 || type == TensorType::FP16 || type == TensorType::BF16)
        {
            ContiguousFloatingPointWeightDescriptor d;
            require(engine.exportContiguousFloatingPointWeights(d) && d.valid() && d.type == type,
                "DeepSeek-V4 ingress needs the original prepared floating matrix");
            using E = ::llaminar2::cuda::FloatingDecodeProjection::Encoding;
            return {::llaminar2::cuda::FloatingDecodeProjection{type == TensorType::FP32 ? E::FP32 :
                type == TensorType::FP16 ? E::FP16 : E::BF16, d.data, d.n, d.k}, out, p.n};
        }
        DeviceNativeQuantisedMatrixDesc d;
        require(engine.inspectPreparedNativeQuantisedMatrixDesc(d) && d.valid(),
            "DeepSeek-V4 ingress lost its original native-density weight view");
        return {::llaminar2::cuda::NativeDecodeProjection{d}, out, p.n};
    }

    /** @brief Quote the same original operands before count materialization and before capture. */
    std::size_t ingressSplitBytes(DeviceId device, PrefillQueryArithmetic policy, int rows,
        const Projection &mix, const Projection &queryA, const Projection &queryB,
        const HopperIngressPlan::Formats &formats, int selectorRows)
    {
        if (policy != PrefillQueryArithmetic::CountedDenseTensorParallel) return 0;
        const auto &h = cudaHardwareMetadata().at(device.ordinal);
        if (!deepSeekV4SplitIngressSelected(policy, h.sm_major, h.sm_minor)) return 0;
        using Role = HopperIngressRole;
        const auto sameFormat = [&](Role role, const Projection &p) {
            return formats[static_cast<std::size_t>(role)] == hopperIngressSourceEncoding(p.B->native_type());
        };
        require(originalProjection(mix, rows) && originalProjection(queryA, rows) && originalProjection(queryB, rows) &&
            queryA.n == queryB.k && sameFormat(Role::HCMixer,mix) && sameFormat(Role::MainQueryA,queryA) &&
            sameFormat(Role::MainQueryB,queryB),
            "DeepSeek-V4 Hopper ingress quote lost its original HC or Q-A/Q-B role or format");
        return HopperIngressPlan::resolve(formats).workspace(rows,mix.k,queryA.k,queryB.k,mix.n,selectorRows).bytes();
    }

    /** @brief The named PMA quote is prefill-only; every layer overlays the same physical capacity. */
    WorkspaceDescriptor ingressSplitBank(std::size_t bytes)
    {
        WorkspaceDescriptor descriptor{kPrefillIngressSplitBank, bytes, kIngressSplitAlignment, true,
            WorkspaceExecutionRegime::PrefillOnly};
        descriptor.alias_with = deepseek4::prefillLaunchScratchAliases();
        return descriptor;
    }

    /** @brief Declaration graphs cannot manufacture a live row pointer or record a work node. */
    class IngressWorkspaceDeclaration final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        IngressWorkspaceDeclaration(DeviceId device, std::size_t bytes) : IComputeStage(device), bytes_(bytes) {}
        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            WorkspaceRequirements out;
            out.buffers.push_back(ingressSplitBank(bytes_));
            return out;
        }
        void bindWorkspace(DeviceWorkspaceManager *workspace) override { workspace_ = workspace; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        ComputeStageType type() const override { return ComputeStageType::GEMM; }
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }
        bool execute(IDeviceContext *) override
        {
            throw std::logic_error("DeepSeek-V4 ingress split workspace declaration is not executable");
        }
    private:
        const std::size_t bytes_;
        DeviceWorkspaceManager *workspace_ = nullptr;
    };

    /** @brief Two original projections and their optional exact prefill state pair. */
    struct Compressor
    {
        Projection kv, score;
        std::optional<Primitive::CompressorPool> state;
    };
    /** @brief CSA's original local arithmetic and optional indexer-bank publisher, not shortlist or attention. */
    struct Indexer { Compressor compressor; Projection weights, query; Head finish; };
    /** @brief Closed inventory of original operator roles; no phase may synthesize a missing operand. */
    struct Declaration
    {
        Projection mixes;
        Primitive::HCRead read;
        Projection queryA, queryB, rawKV;
        Head bottleneck, queryFinish, rawFinish;
        std::optional<Compressor> compressor;
        std::optional<Indexer> indexer;
        std::optional<PriorFFN> priorFFN;
        std::optional<DSparkPrefillHCTapeBinding> priorTape; ///< DSpark mean of the trunk that priorFFN completes.
    };

    /** @brief Describe exact retained role sources before binding prepared addresses. */
    IngressSources ingressSources(const Declaration &d)
    {
        using Role = HopperIngressRole;
        IngressSources out;
        const auto put = [&](Role role, const Projection &p) {
            require(p.B,"DeepSeek-V4 Hopper ingress has no original source for a declared projection");
            out.bind(role, p.B->native_type());
        };
        put(Role::HCMixer,d.mixes); put(Role::MainQueryA,d.queryA);
        put(Role::RawKV,d.rawKV); put(Role::MainQueryB,d.queryB);
        if (d.compressor)
        {
            put(Role::CompressorKV,d.compressor->kv); put(Role::CompressorGate,d.compressor->score);
        }
        if (d.indexer)
        {
            put(Role::IndexerKV,d.indexer->compressor.kv); put(Role::IndexerGate,d.indexer->compressor.score);
            put(Role::IndexerWeight,d.indexer->weights); put(Role::IndexerQueryB,d.indexer->query);
        }
        return out;
    }

    /** @brief Bind immutable prepared weight and mutable output only during cold capture preparation. */
    class RetainedAttentionIngress final : public PreSumIngressOwner, public ICUDANativeArrivalCaptureStage
    {
        struct View
        {
            FloatBinding binding;
            std::size_t elements;
            const char *name;
            bool output;
            std::shared_ptr<const CapturedDeviceStorageLease> lease;
            bool readsOldCarry = false;
            [[nodiscard]] std::size_t extent() const noexcept { return binding.byteOffset + elements * sizeof(float); }
        };
        /** @brief Exact compact INT32 backing and its original live allocation lease. */
        struct PoolView
        {
            IntBinding binding;
            std::size_t bytes;
            std::shared_ptr<const CapturedDeviceStorageLease> lease;
            [[nodiscard]] std::size_t extent() const noexcept { return binding.byteOffset + bytes; }
        };
        struct Weight
        {
            const TensorBase *source;
            std::shared_ptr<const CapturedDeviceStorageLease> lease;
        };
        struct Engine
        {
            const Projection *original;
            ITensorGemm *engine = nullptr;
        };
    public:
        /** @brief Seal one exact phase and every externally observable original physical root. */
        RetainedAttentionIngress(DeviceId device, LocalIngressRows rows, Declaration decl)
            : PreSumIngressOwner(device), rows_(std::move(rows)), decl_(std::move(decl))
        {
            const auto &h = decl_.read;
            require(!h.head && h.hc > 0 && h.hc <= 4 && h.hidden > 0 && h.gain && h.post && h.comb &&
                    !h.mixed && (!decl_.indexer || decl_.compressor),
                "DeepSeek-V4 fixed ingress requires the original block HC read and compact-stream roles");
            match(decl_.mixes, h.trunk, h.hc * h.hidden, h.mixes, (2 + h.hc) * h.hc);
            add(h.trunk, h.hc * h.hidden, "input_trunk", false);
            add(h.mixes, decl_.mixes.n, "mixes", true);
            add(h.output, h.hidden, "normalized", true);
            add(*h.post, h.hc, "post", true);
            add(*h.comb, h.hc * h.hc, "comb", true);
            if (decl_.priorFFN)
            {
                const auto &prior = decl_.priorFFN->write;
                const auto same = [](FloatBinding x, FloatBinding y) {
                    return x.tensor == y.tensor && x.buffer == y.buffer && x.byteOffset == y.byteOffset;
                };
                require(prior.hc == h.hc && prior.hidden == h.hidden && same(prior.trunk, h.trunk) &&
                    same(prior.output, h.trunk) && same(prior.post, *h.post) && same(prior.comb, *h.comb),
                    "DeepSeek-V4 ingress cannot take foreign preceding HC publication");
                // The preceding FFN writes the trunk in place, reading its
                // coefficients before this ingress overwrites them.
                for (auto &view : views_)
                    if (view.binding.buffer == h.trunk.buffer || view.binding.buffer == h.post->buffer ||
                        view.binding.buffer == h.comb->buffer)
                        view.output = view.readsOldCarry = true;
                add(prior.block, h.hidden, "prior_reduced_ffn", false);
                if (decl_.priorFFN->routed) add(*decl_.priorFFN->routed, h.hidden, "prior_routed_broadcast", false);
                if (const auto &s = decl_.priorFFN->cohort; s && s->slots)
                    addExtent({*s->slots, s->slotBuffer}, std::size_t(s->rows) * s->width * s->topK,
                        "prior_cohort_slot_sums", false);
                if (const auto &t = decl_.priorTape)
                {
                    const auto *counted = prefill();
                    const auto e = extent();
                    const bool validVerifierTape = verifier() && t->window >= e.rows &&
                        (e.liveRows ? (t->rows && *t->rows == DeviceRowRange::deviceCounted(e.rows, e.liveRows).captureIdentity())
                                    : !t->rows);
                    require((verifier() ? validVerifierTape
                                        : counted && t->rows && *t->rows == counted->rows.captureIdentity()) &&
                        t->root.buffer == BufferId::DSPARK_CONTEXT_CAPTURE && t->root.tensor && !t->root.byteOffset &&
                        t->window > 0 && t->ordinal >= 0 && t->ordinal < t->layers &&
                        t->root.tensor->shape() == std::vector<std::size_t>{static_cast<std::size_t>(t->window),
                            static_cast<std::size_t>(t->layers) * h.hidden},
                        "DeepSeek-V4 ingress tape needs the ingress rows and the original capture root");
                    addExtent(t->root, tapeElements(*t), "prior_hc_tape", true);
                }
            }
            addWeight(h.scale); addWeight(h.base); addWeight(*h.gain);
            bindHead(decl_.queryA, h.output, h.hidden, decl_.bottleneck, "query_bottleneck");
            bindHead(decl_.queryB, decl_.bottleneck.data, decl_.queryA.n, decl_.queryFinish, "query");
            bindHead(decl_.rawKV, h.output, h.hidden, decl_.rawFinish, "raw_kv");
            if (decl_.compressor)
            {
                bindOutput(decl_.compressor->kv, h.output, h.hidden, "compressor_kv");
                bindOutput(decl_.compressor->score, h.output, h.hidden, "compressor_score");
                if (decl_.compressor->state) admitCompactState(*decl_.compressor->state, "attention_carry_kv", "attention_carry_score");
            }
            if (const auto &i = decl_.indexer)
            {
                bindOutput(i->compressor.kv, h.output, h.hidden, "indexer_kv");
                bindOutput(i->compressor.score, h.output, h.hidden, "indexer_score");
                bindOutput(i->weights, h.output, h.hidden, "indexer_weights");
                bindHead(i->query, decl_.bottleneck.data, decl_.queryA.n, i->finish, "indexer_query");
                if (i->compressor.state) admitCompactState(*i->compressor.state, "indexer_carry_kv", "indexer_carry_score");
            }
        }

        // An inline prior sum does not count here: its TPAllreduceStage stays in the graph and keeps the capture wave.
        bool isCollectiveStage() const override { return decl_.priorFFN && decl_.priorFFN->cohort.has_value(); }
        bool requiresAllreduce() const override { return isCollectiveStage(); }
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        {
            return isCollectiveStage() ? CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer
                                       : CollectiveGraphCaptureAuthority::RuntimeBackend;
        }
        /** @return This is projection compute, optionally including original compact-bank publication; not sparse attention. */
        ComputeStageType type() const override { return ComputeStageType::GEMM; }
        /** @return Supported native participant for this concrete stage. */
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }
        /** @return The original prepare boundary seals the native function once. */
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
        /** @return The stage needs its exact cold launch preparation before capture. */
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        /** @return Only a sealed native program may record. */
        bool isGraphCapturable() const override { return static_cast<bool>(program_); }
        /** @brief Copy the original cold declaration before attaching a preceding reduction. */
        std::unique_ptr<RetainedAttentionIngress> withPriorFFN(ComputeGraph &graph,
            const GraphNodeRef &prior, const GraphNodeRef &mappedCombine,
            std::optional<DSparkPrefillHCTapeBinding> tape = {}) const
        {
            require(!program_ && !workspace_ && !decl_.priorFFN,
                "DeepSeek-V4 may only attach preceding FFN during cold construction");
            auto decl = decl_;
            decl.priorFFN = PriorFFN::bind(graph, device(), extent(), prior, mappedCombine);
            decl.priorTape = std::move(tape);
            return std::make_unique<RetainedAttentionIngress>(device(), rows_, std::move(decl));
        }
        /** @brief Preserve the original prepared images and prior FFN graph edge, not any live binding. */
        std::unique_ptr<PreSumIngressOwner> forPreSum(const ExactPrefillIngressRows &rows) const
        {
            require(!workspace_ && !program_ && !cut_ && denseGridFor(rows) == rows.denseGrid,
                "DeepSeek-V4 counted pre-sum must own the complete original cold ingress");
            auto next = std::make_unique<RetainedAttentionIngress>(device(), rows_, decl_);
            next->role_ = Role::PreSum;
            return next;
        }
        /** @brief New cold operand owner; no program or lease can cross graph contraction. */
        std::unique_ptr<PreSumIngressOwner> forPreSum(const ExactDecodeRow &row) const
        {
            const auto *prior = std::get_if<ExactDecodeRow>(&rows_);
            require(prior && device() == row.device() && positions() == row.snapshot().position &&
                prior->snapshot().cached_tokens == row.snapshot().cached_tokens && !workspace_ && !program_ && !cut_,
                "DeepSeek-V4 pre-sum ingress lost the original cold position authority");
            auto next = std::make_unique<RetainedAttentionIngress>(device(), rows_, decl_);
            next->role_ = Role::PreSum;
            return next;
        }
        /** @brief New cold operand owner of the same verifier rows, with the attached previous FFN. */
        std::unique_ptr<PreSumIngressOwner> forPreSum(int width) const
        {
            require(verifier() && verifier()->width == width && !workspace_ && !program_ && !cut_,
                "DeepSeek-V4 verifier pre-sum needs the cold ingress of its own rows");
            auto next = std::make_unique<RetainedAttentionIngress>(device(), rows_, decl_);
            next->role_ = Role::PreSum;
            return next;
        }
        std::optional<cuda::DSparkHCTape> priorTape(void *stream) const override
        {
            verify(stream);
            return tapeBinding();
        }
        std::array<std::shared_ptr<const ProjectionFP8PreparedOwner>, 4> exactPlanes() const override
        {
            using Role = ProjectionFP8Role;
            return {exactPlane(decl_.queryA, Role::QueryA), exactPlane(decl_.rawKV, Role::RawKV), exactPlane(decl_.queryB, Role::QueryB),
                decl_.indexer ? exactPlane(decl_.indexer->query, Role::IndexQueryB) : nullptr};
        }
        const cuda::DecodeIngressBinding &operands(void *stream) const override
        {
            verify(stream);
            require(cut_.has_value(), "DeepSeek-V4 pre-sum has no retained ingress image");
            return *cut_;
        }
        void requireInputs(const StageGPUExecution &exec) const override
        {
            verify(exec.nativeStream());
            for (const auto &v : views_)
            {
                if (!v.output || v.readsOldCarry) exec.requirePreparedInput(v.binding.tensor);
                if (v.output) exec.requirePreparedOutput(v.binding.tensor);
            }
            for (const auto &p : pools_) exec.requirePreparedOutput(p.binding.tensor);
            for (const auto &w : weights_) exec.requirePreparedInput(const_cast<TensorBase *>(w.source));
        }
        void publishOutputs(const StageGPUExecution &exec) const override
        {
            for (const auto &v : views_) if (v.output) exec.publish(v.binding.tensor);
            for (const auto &p : pools_) exec.publish(p.binding.tensor);
        }
        /** @return The original counted TP layer identity, never a new sizing authority. */
        std::shared_ptr<cuda::DenseTPPrefillGridControl> denseGridFor(const ExactPrefillIngressRows &expected) const
        {
            const auto *p = prefill();
            require(p && p->device == expected.device && p->positions == expected.positions &&
                    p->rows.captureIdentity() == expected.rows.captureIdentity() && p->denseGrid,
                "DeepSeek-V4 dense TP post lost its original prefill layer grid roster");
            return p->denseGrid;
        }
        /** @return A materialized prefix owns one native work definition. */
        std::size_t cudaLiveArrivalSites() const noexcept override
        { return ingressCUDAArrivalSites(prefill() ? CUDAArrivalPhase::CountedPrefill : CUDAArrivalPhase::FixedDecodePosition); }
        /** @return The original live prefix protects every prefill input and output. */
        bool supportsPaddedPrefillRealLengthContract() const override { return prefill() != nullptr; }
        /** @return Exact counted operands are materialized by cold graph preparation. */
        bool supportsLazyPrefillGraphCapturePreflight() const override { return prefill() != nullptr; }

        /** @return Original graph memory roles, including snapshot and downstream bank consumers. */
        StageBufferContract bufferContract() const override
        {
            auto contract = StageBufferContract::build();
            for (const auto &v : views_)
                if (v.readsOldCarry) contract.addInOut(v.binding.buffer);
                else if (v.output) contract.addOutput(v.binding.buffer);
                else contract.addInput(v.binding.buffer);
            for (const auto &p : pools_) contract.addOutput(p.binding.buffer, "INT32");
            for (const auto &w : weights_) contract.addWeight(const_cast<TensorBase *>(w.source));
            for (const auto &e : engines_)
                contract.addPreparedWeight(const_cast<ITensor *>(e.original->B), e.original->prepared_store, *e.original->prepared_ref);
            return contract;
        }
        /** @return Original projection and post-QAT bytes at the participant frontier. */
        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo out;
            for (const auto &v : views_)
                if (v.output && !v.readsOldCarry)
                {
                    const auto *base = static_cast<const std::byte *>(v.binding.tensor->raw_data());
                    const auto rows = static_cast<std::size_t>(extent().rows);
                    out.outputs.push_back({v.name, base ? base + v.binding.byteOffset : nullptr, rows, v.elements / rows,
                        "FP32", sizeof(float), v.elements * sizeof(float), v.binding.tensor, {}, v.binding.byteOffset});
                }
            return out;
        }
        /** @return Whether every original prepared weight can be resolved without changing physical representations. */
        bool validatePreparedWeights(std::string *error) const override
        {
            for (const auto &e : engines_)
            {
                const auto &p = *e.original;
                const auto binding = p.prepared_store->binding(*p.prepared_ref);
                if (!binding || !binding->immutable || binding->tensor != p.B || !p.prepared_store->gemmKernel(*p.prepared_ref))
                {
                    if (error) *error = "DeepSeek-V4 ingress lost its immutable prepared GEMM";
                    return false;
                }
            }
            return true;
        }
        /** @return One reusable original dense pack bank for the largest live projection row. */
        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            WorkspaceRequirements out;
            const auto codes = packElements();
            if (const auto bytes = splitBankBytes()) out.buffers.push_back(ingressSplitBank(bytes));
            else if (codes)
                out.buffers = {{GemmWorkspaceBuffers::QUANT_A, codes, 256u, true},
                    {GemmWorkspaceBuffers::SCALES_A_BLOCKWISE, codes / 32u * sizeof(float), 256u, true}};
            return out;
        }
        /** @brief Only a retired stage may change its original workspace manager. */
        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            require((!program_ && !cut_) || workspace_ == workspace, "Cannot replace retained DeepSeek-V4 ingress workspace");
            workspace_ = workspace;
        }
        /** @brief Unbind after executable retirement, never while a recorded address remains live. */
        void unbindWorkspace() override { bindWorkspace(nullptr); }
        /** @return The original participant workspace is wired. */
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        /** @return Original participant workspace; the phase owns no allocation. */
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        /** @brief Prepare immutable kernels and physical leases using exact original participant ownership. */
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            require(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                    reinterpret_cast<std::uintptr_t>(stream) > 2u && !isGraphCaptureActive(),
                "DeepSeek-V4 ingress needs the original cold CUDA worker and stream");
            if (program_ || cut_) { verify(stream); return true; }
            require(validatePreparedWeights(nullptr), "DeepSeek-V4 ingress cannot resolve the original prepared source");
            const auto &transfer = TransferEngine::instance();
            for (auto &v : views_) v.lease = transfer.retainCapturedDeviceStorage(*v.binding.tensor, device(), v.extent());
            for (auto &v : pools_) v.lease = transfer.retainCapturedDeviceStorage(*v.binding.tensor, device(), v.extent());
            for (auto &w : weights_) w.lease = transfer.retainCapturedDeviceStorage(*w.source, device(), w.source->size_bytes());
            for (auto &e : engines_) e.engine = e.original->prepared_store->gemmKernel(*e.original->prepared_ref);
            const auto row = extent();
            const auto &h = decl_.read;
            cuda::DecodeIngressBinding inv{
                .mixes = project(decl_.mixes),
                .read = {.extent = row, .hc = h.hc, .hidden = h.hidden, .normEps = h.normEps, .hcEps = h.hcEps,
                    .sinkhornIters = h.sinkhornIters, .trunk = ptr(h.trunk), .mixes = ptr(h.mixes),
                    .scale = weight(h.scale), .base = weight(h.base), .gain = weight(*h.gain), .outputEps = h.outputEps,
                    .output = ptr(h.output), .post = ptr(*h.post), .comb = ptr(*h.comb)},
                .queryA = project(decl_.queryA), .queryBottleneck = finish(decl_.bottleneck),
                .queryB = project(decl_.queryB), .queryFinish = finish(decl_.queryFinish),
                .rawKV = project(decl_.rawKV), .rawFinish = finish(decl_.rawFinish)};
            if (decl_.compressor) inv.compressor = compressor(*decl_.compressor);
            if (const auto &i = decl_.indexer)
                inv.indexer = cuda::DecodeIndexerInputs{compressor(i->compressor), project(i->weights), project(i->query), finish(i->finish)};
            if (pack_width_ && !splitBankBytes())
            {
                require(::llaminar2::cuda::prepareNativeIQGridTablesCUDA(device().ordinal),
                    "DeepSeek-V4 ingress could not admit the original native IQ tables");
                const auto codes = packElements();
                codes_ = workspace_->retainBuffer(GemmWorkspaceBuffers::QUANT_A, 0u, codes);
                scales_ = workspace_->retainBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE, 0u, codes / 32u * sizeof(float));
                inv.codes = {static_cast<std::int8_t *>(codes_->data()), codes};
                inv.scales = {static_cast<float *>(scales_->data()), codes / 32u};
            }
            workspace_id_ = workspace_->id();
            if (decl_.priorFFN && decl_.priorFFN->cohort) cohort_ = decl_.priorFFN->cohort->bind(device());
            if (decl_.priorFFN && decl_.priorFFN->sum)
            {
                // The rows of a verifier are sliced from this cut, each with the channel of its row. No other multi-row form reads packets.
                require(!prefill() && (!verifier() || role_ == Role::PreSum), "DeepSeek-V4 only decode rows receive their prior sum inline");
                priorSum_ = decl_.priorFFN->sum->bind(device());
            }
            if (decl_.priorFFN && decl_.priorFFN->bankSum)
            {
                require(prefill() && prefill()->bf16Trunk, "DeepSeek-V4 only a packed prefill receives its prior sum in a bank");
                priorBank_ = decl_.priorFFN->bankSum->bindBank(device(), *decl_.priorFFN->write.block.tensor);
            }
            if (const auto *p = prefill())
            {
                cuda::PrefillIngressBinding binding{p->rows, inv};
                binding.queryArithmetic = p->queryArithmetic;
                binding.fusedSparseQuery = p->denseGrid && p->denseGrid->sparseImage() == SparseQueryImage::TransposedBF16;
                binding.bf16Trunk = p->bf16Trunk;
                if (p->denseGrid && inv.indexer) binding.indexerArithmetic = p->denseGrid->indexerArithmetic();
                if (const auto bytes = splitBankBytes())
                {
                    if (p->bf16Trunk)
                    {
                        require(HopperIngressPlan::resolve(ingressSources(decl_).formats()).kernel() == HopperIngressKernel::HotBF16,
                            "DeepSeek-V4 grouped prefill requires the prepared BF16 projection roster");
                        queryWeights_[0] = exactPlane(decl_.queryB, ProjectionFP8Role::QueryB);
                        if (decl_.indexer) queryWeights_[1] = exactPlane(decl_.indexer->query, ProjectionFP8Role::IndexQueryB);
                        binding.queryWeights = queryWeights_;
                    }
                    split_ = workspace_->retainBuffer(kPrefillIngressSplitBank, 0u, bytes);
                    binding.splitPlanes = {static_cast<std::uint16_t *>(split_->data()), bytes / sizeof(std::uint16_t)};
                }
                if (decl_.compressor && decl_.compressor->state)
                    binding.compressedAttention = compactBinding(*decl_.compressor->state);
                if (decl_.indexer && decl_.indexer->compressor.state)
                    binding.compressedIndexer = compactBinding(*decl_.indexer->compressor.state);
                if (decl_.priorFFN) binding.priorFFN = priorBinding(row);
                binding.priorTape = tapeBinding();
                const auto &native = program_.emplace(cuda::PrefillIngressProgram::prepare(device(), binding, workspace_id_, sealCoResidentProcessors()));
                if (p->denseGrid) p->denseGrid->bind(std::get<cuda::PrefillIngressProgram>(native), stream, workspace_id_);
            }
            else if (verifier())
            {
                if (decl_.priorFFN) inv.priorFFN = priorBinding(row);
                if (role_ == Role::PreSum) cut_.emplace(inv);
                else program_.emplace(cuda::PrefillIngressProgram::prepareExactProjections(device(), inv, workspace_id_, tapeBinding()));
            }
            else
            {
                if (decl_.compressor && decl_.compressor->state)
                    inv.compressor->state = compactBinding(*decl_.compressor->state);
                if (decl_.indexer && decl_.indexer->compressor.state)
                    inv.indexer->compressor.state = compactBinding(*decl_.indexer->compressor.state);
                if (decl_.priorFFN) inv.priorFFN = priorBinding(row);
                if (role_ == Role::PreSum) cut_.emplace(inv);
                else program_.emplace(cuda::DecodeIngressProgram::prepare(device(), inv, workspace_id_, sealCoResidentProcessors()));
            }
            stream_ = stream;
            verify(stream);
            return true;
        }

        /** @brief Record one exact compute node and publish all original downstream operand events. */
        bool execute(IDeviceContext *ctx) override
        {
            require(ctx && ctx->deviceId() == device() && isGraphCaptureActive(),
                "Retained DeepSeek-V4 ingress requires the original participant capture");
            const auto exec = gpuExecution();
            require(role_ == Role::Independent && program_.has_value(), "DeepSeek-V4 contracted ingress cannot record an independent launch");
            requireInputs(exec);
            if (split_ && PerfStatsCollector::isRecordFamilyEnabled("deepseek4", "counted_hopper_split_ingress_nodes"))
                PerfStatsCollector::addCounter("deepseek4", "counted_hopper_split_ingress_nodes", 1.,
                    "graph_setup", device().toString(), {{"capacity_rows", std::to_string(extent().rows)},
                        {"split_bytes", std::to_string(splitBankBytes())}});
            const auto *p = prefill();
            require(!p || !p->denseGrid, "DeepSeek-V4 counted TP ingress is recorded by its pre-sum");
            std::visit([&](const auto &program) { program.record(exec.nativeStream(), workspace_id_); }, *program_);
            publishOutputs(exec);
            return true;
        }

        /** @return Original graph identities and arithmetic metadata, never a current position or route value. */
        std::uint64_t graphCaptureVariantSignature() const override
        {
            if (program_ || cut_) verify(stream_);
            std::uint64_t h = 14695981039346656037ull;
            const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
            const auto mixFloat = [&](float value) { mix(std::bit_cast<std::uint32_t>(value)); };
            const auto mixRope = [&](const RopePolicy &r) {
                mix(static_cast<std::uint64_t>(r.ropeDim));
                mix(r.yarn ? 1u : 0u);
                for (auto value : {r.base, r.factor, r.rampLow, r.rampHigh}) mixFloat(value);
            };
            const auto mixHead = [&](const Head &hd) {
                mix(static_cast<std::uint64_t>(hd.heads));
                mix(static_cast<std::uint64_t>(hd.headDim));
                mix(hd.normalize ? 1u : 0u);
                mixFloat(hd.eps);
                mix(reinterpret_cast<std::uintptr_t>(hd.gain ? hd.gain->tensor : nullptr));
                mixRope(hd.rope);
                mix(hd.inverse ? 1u : 0u);
                mix(static_cast<std::uint64_t>(hd.quant));
            };
            mix(rows_.index());
            mix(reinterpret_cast<std::uintptr_t>(positions()));
            if (const auto &t = decl_.priorTape)
            {
                mix(reinterpret_cast<std::uintptr_t>(t->root.tensor));
                mix(reinterpret_cast<std::uintptr_t>(t->root.tensor->gpu_data_ptr()));
                mix(t->window); mix(t->layers); mix(t->ordinal);
            }
            if (const auto *p = prefill())
            {
                mix(reinterpret_cast<std::uintptr_t>(p->rows.countOwner()));
                mix(p->rows.physicalRows());
                mix(static_cast<unsigned>(p->queryArithmetic));
                if (p->seats) p->seats->identify(mix);
                mix(p->bf16Trunk); // The dense grid signature below includes the sparse operand layout.
                if (const auto bytes = splitBankBytes())
                {
                    h = ingressSources(decl_).captureSignature(h, bytes);
                    for (const auto &owner : queryWeights_)
                        if (owner)
                        {
                            mix(static_cast<unsigned>(owner->identity.role));
                            mix(owner->identity.layer); mix(owner->ordinal); mix(owner->layout.rows());
                            mix(reinterpret_cast<std::uintptr_t>(owner->codes));
                            mix(reinterpret_cast<std::uintptr_t>(owner->exponents()));
                        }
                    // Workspace layout identity: an aliased split bank changes its
                    // physical offset with the family plan (rule 13).
                    if (split_) h = mixPrefillScratchAddress(h, split_->data());
                }
                if (p->denseGrid) mix(p->denseGrid->captureSignature(cuda::DenseTPPrefillGridControl::Role::Ingress));
            }
            else if (const auto *v = verifier()) { mix(v->width); mix(reinterpret_cast<std::uintptr_t>(v->liveRows)); }
            else mix(reinterpret_cast<std::uintptr_t>(std::get<ExactDecodeRow>(rows_).snapshot().cached_tokens));
            // Authenticate every frozen HC read, head-norm/RoPE/QAT, and optional
            // folded prior-FFN scalar and weight root into the capture variant.
            mix(static_cast<std::uint64_t>(decl_.read.hc));
            mix(static_cast<std::uint64_t>(decl_.read.hidden));
            mix(decl_.read.head ? 1u : 0u);
            mix(static_cast<std::uint64_t>(decl_.read.sinkhornIters));
            mixFloat(decl_.read.normEps);
            mixFloat(decl_.read.hcEps);
            mixFloat(decl_.read.outputEps);
            mix(reinterpret_cast<std::uintptr_t>(decl_.read.scale.tensor));
            mix(reinterpret_cast<std::uintptr_t>(decl_.read.base.tensor));
            mix(reinterpret_cast<std::uintptr_t>(decl_.read.gain ? decl_.read.gain->tensor : nullptr));
            mixHead(decl_.bottleneck);
            mixHead(decl_.queryFinish);
            mixHead(decl_.rawFinish);
            mix(decl_.compressor.has_value() ? 1u : 0u);
            mix(decl_.indexer.has_value() ? 1u : 0u);
            if (decl_.indexer) mixHead(decl_.indexer->finish);
            mix(decl_.priorFFN ? (decl_.priorFFN->cohort ? 3u : decl_.priorFFN->routed ? 2u : decl_.priorFFN->sum ? 4u : decl_.priorFFN->bankSum ? 5u : 1u) : 0u);
            mix(reinterpret_cast<std::uintptr_t>(priorSum_.endpoints));
            mix(reinterpret_cast<std::uintptr_t>(priorBank_.receive)); mix(reinterpret_cast<std::uintptr_t>(priorBank_.peer.endpoints));
            if (decl_.priorFFN) decl_.priorFFN->signature(mix, cohort_);
            if (decl_.priorFFN)
            {
                const auto &prior = decl_.priorFFN->write;
                mix(static_cast<std::uint64_t>(prior.hc));
                mix(static_cast<std::uint64_t>(prior.hidden));
                for (const auto &b : {prior.block, prior.post, prior.comb, prior.trunk, prior.output})
                {
                    mix(reinterpret_cast<std::uintptr_t>(b.tensor));
                    mix(b.byteOffset);
                }
            }
            for (const auto &v : views_)
            {
                mix(reinterpret_cast<std::uintptr_t>(v.binding.tensor));
                mix(v.binding.byteOffset); mix(v.elements);
            }
            for (const auto &p : pools_)
            {
                mix(reinterpret_cast<std::uintptr_t>(p.binding.tensor));
                mix(p.binding.byteOffset); mix(p.bytes);
            }
            for (const auto &w : weights_)
            {
                mix(reinterpret_cast<std::uintptr_t>(w.source));
                mix(static_cast<std::uint64_t>(w.source->native_type()));
                mix(w.source->size_bytes());
            }
            // Same physical sizes can encode different ratios and RoPE.
            // Every policy scalar is frozen into the device argument image.
            for (const auto *state : {decl_.compressor && decl_.compressor->state ? &*decl_.compressor->state : nullptr,
                decl_.indexer && decl_.indexer->compressor.state ? &*decl_.indexer->compressor.state : nullptr})
            {
                mix(state != nullptr);
                if (!state) continue;
                mix(reinterpret_cast<std::uintptr_t>(state->gain.tensor));
                mix(reinterpret_cast<std::uintptr_t>(state->ape.tensor));
                const auto &g = state->geometry;
                mix(g.ratio); mix(g.headDim); mix(g.poolRows); mix(static_cast<unsigned>(g.stream)); mix(g.ropeDim);
                if (g.indexerStorage != IndexerStorage::MXFP4) mix(static_cast<unsigned>(g.indexerStorage));
                mixFloat(state->eps);
                mixRope(state->rope);
            }
            for (const auto &e : engines_)
            {
                mix(e.original->prepared_ref->binding_id); mix(e.original->n); mix(e.original->k);
            }
            return h ? h : 1ull;
        }
        /** @brief Retire every original physical borrow after the capture owner retires. */
        void invalidateKernelDynamicState() override
        {
            if (const auto *p = prefill(); p && p->denseGrid) p->denseGrid->retire(cuda::DenseTPPrefillGridControl::Role::Ingress);
            cohort_ = {};
            cut_.reset(); program_.reset(); queryWeights_ = {}; codes_.reset(); scales_.reset(); split_.reset(); stream_ = nullptr; workspace_id_ = 0u;
            for (auto &v : views_) v.lease.reset();
            for (auto &p : pools_) p.lease.reset();
            for (auto &w : weights_) w.lease.reset();
            for (auto &e : engines_) e.engine = nullptr;
        }
        /** @brief Replay contains no mutable host per-request state. */
        void resetSessionStatePreservingCapturedReplay() override {}
        /** @brief Preparation contains no per-request state to reset. */
        void resetSessionStatePreservingLazyInitialization() override {}

    private:
        /** @return Original device-owned chunk admission, distinguished from ordinary decode. */
        const ExactPrefillIngressRows *prefill() const noexcept { return std::get_if<ExactPrefillIngressRows>(&rows_); }
        /** @return Exact child width, never an ordinary decode or counted prefill claim. */
        const ExactVerifierIngressRows *verifier() const noexcept { return std::get_if<ExactVerifierIngressRows>(&rows_); }
        /** @return Original declared row bank and its optional device count. */
        RowExtent extent() const noexcept
        {
            if (const auto *p = prefill()) return {p->rows.physicalRows(), p->rows.countOwner()};
            if (const auto *v = verifier()) return {v->width, v->liveRows};
            return {1, nullptr};
        }
        /** @return Original device positions for the admitted phase. */
        const std::int32_t *positions() const noexcept
        {
            if (const auto *p = prefill()) return p->positions;
            if (const auto *v = verifier()) return v->positions.data;
            return std::get<ExactDecodeRow>(rows_).snapshot().position;
        }
        /** @return Borrowed logical size for the fixed workspace admission, not issued live work. */
        std::size_t packElements() const noexcept { return pack_width_ * static_cast<std::size_t>(extent().rows); }
        /** @return Index pool rows whose keys the scorer stages in the retired ingress bank. */
        int selectorRows() const
        {
            return decl_.indexer && decl_.indexer->compressor.state ? decl_.indexer->compressor.state->geometry.poolRows : 0;
        }
        /** @return One bank for the split lifetimes and the selector keys; validated again against exported device operands. */
        std::size_t splitBankBytes() const
        {
            const auto *p = prefill();
            return p ? ingressSplitBytes(device(), p->queryArithmetic, extent().rows, decl_.mixes, decl_.queryA, decl_.queryB,
                ingressSources(decl_).formats(), selectorRows()) : 0u;
        }
        /** @return Ordinary original GEMM has one of the native floating storage types. */
        static bool floating(const Projection &p)
        {
            const auto t = p.B->native_type();
            return t == TensorType::FP32 || t == TensorType::FP16 || t == TensorType::BF16;
        }
        /** @brief Admit one non-overlapping original FP32 view. */
        void add(FloatBinding b, int elements, const char *name, bool output)
        {
            require(elements > 0 && static_cast<std::size_t>(extent().rows) <=
                std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(elements),
                "DeepSeek-V4 ingress arena row extent overflows");
            addExtent(b, static_cast<std::size_t>(extent().rows) * static_cast<std::size_t>(elements), name, output);
        }
        /** @brief Admit one exact physical FP32 range; carried roots are read before they are replaced. */
        void addExtent(FloatBinding b, std::size_t count, const char *name, bool output, bool oldCarry = false)
        {
            require(b.tensor && b.tensor->native_type() == TensorType::FP32 &&
                    b.byteOffset <= b.tensor->size_bytes() && count <=
                        (b.tensor->size_bytes() - b.byteOffset) / sizeof(float), "DeepSeek-V4 ingress arena view is out of bounds");
            View v{b, count, name, output, {}, oldCarry};
            for (const auto &prior : views_)
                require(prior.binding.buffer != b.buffer && (prior.binding.tensor != b.tensor ||
                        prior.extent() <= b.byteOffset || v.extent() <= prior.binding.byteOffset),
                        "DeepSeek-V4 ingress views must not overwrite live independent operands");
            views_.push_back(v);
        }
        /** @brief Admit the two original FP32 carry roots and exactly one typed packed destination view. */
        void admitCompactState(const Primitive::CompressorPool &p, const char *kvRole, const char *scoreRole)
        {
            const auto &g = p.geometry;
            const auto *const pos = std::get_if<NativeIntInput>(&p.positions.value);
            require(pos && pos->owner == device() && pos->data == positions() &&
                pos->capacity == static_cast<std::size_t>(extent().rows) && g.headDim > 0 && g.headDim <= kMaxHeadDim &&
                (g.ratio == 4 || g.ratio == 128) && g.poolRows > 0 && g.entryBytes() > 0 && g.entryBytes() % 4 == 0,
                "DeepSeek-V4 ingress cannot bind a foreign compact publisher");
            const auto carry = static_cast<std::size_t>(g.stateRows()) * g.projectionWidth();
            addExtent(p.stateKV, carry, kvRole, true, true);
            addExtent(p.stateScore, carry, scoreRole, true, true);
            const auto *const piece = prefill();
            require(p.poolInPages == (piece && piece->seats), "DeepSeek-V4 ingress has compressed rows in the pages of a session without its seat, or the other way round");
            const auto bytes = (p.poolInPages ? 1u : static_cast<std::size_t>(g.poolRows)) * g.entryBytes();
            const PoolView pool{p.pool, bytes, {}};
            require(p.pool.tensor && p.pool.tensor->native_type() == TensorType::INT32 &&
                p.pool.byteOffset <= p.pool.tensor->size_bytes() && bytes <= p.pool.tensor->size_bytes() - p.pool.byteOffset,
                "DeepSeek-V4 ingress compressed pool lies outside its original compact bank");
            for (const auto &prior : pools_)
                require(prior.binding.buffer != p.pool.buffer && (prior.binding.tensor != p.pool.tensor ||
                    prior.extent() <= p.pool.byteOffset || pool.extent() <= prior.binding.byteOffset),
                    "DeepSeek-V4 ingress state waves may not alias independent compressed streams");
            pools_.push_back(pool);
            addWeight(p.ape); addWeight(p.gain);
        }
        /** @return Native state arguments with exactly the original prepared FP32 and packed physical views. */
        cuda::IngressCompactStateBinding compactBinding(const Primitive::CompressorPool &p) const
        {
            if (const auto *const piece = prefill(); piece && piece->seats)
            {
                const auto &seats = *piece->seats;
                const auto &own = p.geometry.stream == CompressedStream::Indexer ? seats.indexer : seats.attention;
                require(own.kv && own.score && own.entries.table && own.entries.entry_bytes == static_cast<std::uint32_t>(p.geometry.entryBytes()),
                    "DeepSeek-V4 prompt piece lacks the carry or the pages of its request");
                CompressorPoolArgs args{extent(), p.geometry, positions(), ptr(p.kv), ptr(p.score), weight(p.ape), own.kv, own.score,
                    weight(p.gain), p.eps, p.rope, own.entries.section};
                args.paged = seats.piece(own);
                return {args, own.kv, own.score};
            }
            auto *const kv = ptr(p.stateKV);
            auto *const score = ptr(p.stateScore);
            auto *const pool = reinterpret_cast<std::uint8_t *>(p.pool.tensor->gpu_data_ptr()) + p.pool.byteOffset;
            return {{extent(), p.geometry, positions(), ptr(p.kv), ptr(p.score), weight(p.ape), kv, score,
                weight(p.gain), p.eps, p.rope, pool}, kv, score};
        }
        /** @brief Connect only the original full tensor GEMM and its exact original physical dimensions. */
        void match(const Projection &p, FloatBinding source, int k, FloatBinding output, int n)
        {
            require(originalProjection(p, extent().rows) && p.A == source.tensor && p.C == output.tensor && p.k == k && p.n == n &&
                    p.a_buffer_id == source.buffer && p.c_buffer_id == output.buffer && p.device_id == device() &&
                    !source.byteOffset && output.byteOffset == p.outputOffset, "DeepSeek-V4 ingress cannot replace a non-original GEMM");
            engines_.push_back({&p, nullptr});
            if (!floating(p))
            {
                require(k % 32 == 0, "DeepSeek-V4 original native row requires complete K32 packets");
                pack_width_ = std::max(pack_width_, static_cast<std::size_t>(k));
            }
        }
        /** @brief Preflight an independent original projection with no post-transform. */
        void bindOutput(const Projection &p, FloatBinding input, int k, const char *name)
        {
            auto *out = dynamic_cast<TensorBase *>(p.C);
            require(out && p.c_buffer_id, "DeepSeek-V4 ingress projection output must own an original arena tensor");
            FloatBinding b(*out, *p.c_buffer_id, p.outputOffset);
            match(p, input, k, b, p.n);
            add(b, p.n, name, true);
        }
        /** @brief Preflight the in-place post-transform using the original position and gain. */
        void bindHead(const Projection &p, FloatBinding input, int k, const Head &h, const char *name)
        {
            require(h.heads > 0 && h.headDim > 0 && static_cast<std::int64_t>(h.heads) * h.headDim == p.n,
                "DeepSeek-V4 ingress head transform does not cover its original projection");
            match(p, input, k, h.data, p.n);
            add(h.data, p.n, name, true);
            if (h.positions)
            {
                const auto *view = std::get_if<NativeIntInput>(&h.positions->value);
                require(view && view->owner == device() && view->data == positions() &&
                    view->capacity == static_cast<std::size_t>(extent().rows),
                    "DeepSeek-V4 ingress shift or RoPE uses a foreign original position bank");
            }
            if (h.gain) addWeight(*h.gain);
        }
        /** @brief Retain an immutable original HC/RMS gain, without interpreting a prepared GEMM weight as FP32. */
        void addWeight(ImmutableWeightBinding w)
        {
            require(w.tensor && w.tensor->native_type() == TensorType::FP32, "DeepSeek-V4 ingress gain must be original FP32");
            if (std::none_of(weights_.begin(), weights_.end(), [&](const Weight &v) { return v.source == w.tensor; }))
                weights_.push_back({w.tensor, {}});
        }
        /** @return The original collective edge(s) at their retained worker addresses. */
        /** @return Elements of the retained suffix of the DSpark observation. */
        std::size_t tapeElements(const DSparkPrefillHCTapeBinding &t) const
        { return static_cast<std::size_t>(std::min(extent().rows, t.window)) * t.layers * decl_.read.hidden; }
        /** @return The native observation, or nullopt for a layer that is no tap. */
        std::optional<cuda::DSparkHCTape> tapeBinding() const
        {
            const auto &t = decl_.priorTape;
            if (!t) return std::nullopt;
            return cuda::DSparkHCTape{{ptr(t->root), tapeElements(*t)}, std::min(extent().rows, t->window), t->layers, t->ordinal};
        }
        cuda::IngressFFN priorBinding(RowExtent row) const
        {
            const auto &prior = decl_.priorFFN.value();
            const auto &h = prior.write;
            return {{row, h.hc, h.hidden, ptr(h.block), ptr(h.post), ptr(h.comb), ptr(h.trunk), ptr(h.output)},
                prior.routed ? ptr(*prior.routed) : nullptr, priorSum_, cohort_, priorBank_};
        }
        /** @return Original mutable pointer, whose lease has already been secured. */
        static float *ptr(FloatBinding x)
        {
            return reinterpret_cast<float *>(static_cast<std::byte *>(x.tensor->gpu_data_ptr()) + x.byteOffset);
        }
        /** @return Original immutable FP32 gain, already materialized and leased. */
        static const float *weight(ImmutableWeightBinding x)
        { return static_cast<const float *>(x.tensor->gpu_data_ptr()); }
        /** @return The exact original complete backend projection description. */
        cuda::DecodeProjectionOutput project(const Projection &p) const
        {
            const auto it = std::find_if(engines_.begin(), engines_.end(), [&](const Engine &e) { return e.original == &p; });
            require(it != engines_.end() && it->engine, "DeepSeek-V4 ingress prepared projection was not sealed");
            return preparedProjection(p, *it->engine);
        }
        /** @return Both original prepared inputs for a separately ordered compact-state writer. */
        cuda::DecodeCompressorInputs compressor(const Compressor &p) const { return {project(p.kv), project(p.score)}; }
        /** @return Original device head transform, after the exact projection output is complete. */
        HeadNormRopeArgs finish(const Head &h) const
        {
            return {extent(), h.heads, h.headDim, h.normalize, h.eps, h.gain ? weight(*h.gain) : nullptr,
                h.rope, h.inverse, h.quant, h.positions ? positions() : nullptr, ptr(h.data)};
        }
        /** @brief Reject a foreign prepared payload before a kernel embeds its address. */
        std::shared_ptr<const ProjectionFP8PreparedOwner> exactPlane(const Projection &p, ProjectionFP8Role role) const
        {
            const auto plane = p.prepared_store->projectionFP8Lifetime(*p.prepared_ref);
            const auto binding = p.prepared_store->binding(*p.prepared_ref);
            require(plane && binding, "DeepSeek-V4 ingress lost the FP8 plane of a projection");
            plane->requireBinding({binding->identity.layer,role}, device().ordinal, p.n, p.k);
            return plane;
        }

        /** @brief Authenticate retained address and workspace identity without queries or transfers. */
        void verify(void *stream) const
        {
            require((program_ || cut_) && workspace_ && stream && stream == stream_ && workspace_->id() == workspace_id_,
                "DeepSeek-V4 ingress capture identity changed");
            if (decl_.priorFFN) decl_.priorFFN->verify(device(), cohort_, priorSum_, priorBank_);
            const auto &transfer = TransferEngine::instance();
            for (const auto &v : views_) transfer.requireCapturedDeviceStorage(*v.lease, *v.binding.tensor, device(), v.extent());
            for (const auto &p : pools_) transfer.requireCapturedDeviceStorage(*p.lease, *p.binding.tensor, device(), p.extent());
            for (const auto &w : weights_) transfer.requireCapturedDeviceStorage(*w.lease, *w.source, device(), w.source->size_bytes());
            if (queryWeights_[0])
            {
                const auto same = [](const Projection &p, const auto &owner) {
                    return p.prepared_store->projectionFP8Lifetime(*p.prepared_ref) == owner;
                };
                require(same(decl_.queryB, queryWeights_[0]) &&
                    (!decl_.indexer || same(decl_.indexer->query, queryWeights_[1])),
                    "DeepSeek-V4 captured query owner changed");
            }
            for (const auto &e : engines_)
                require(e.engine && e.original->prepared_store->gemmKernel(*e.original->prepared_ref) == e.engine,
                    "DeepSeek-V4 ingress prepared source changed after graph admission");
            if (pack_width_ && !splitBankBytes())
                require(codes_ && scales_ && workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A) == codes_->data() &&
                    workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE) == scales_->data(),
                    "DeepSeek-V4 ingress K32 workspace changed after graph admission");
            if (splitBankBytes())
                require(split_ && workspace_->getBuffer(kPrefillIngressSplitBank) == split_->data(),
                    "DeepSeek-V4 ingress split workspace changed after graph admission");
        }

        enum class Role { Independent, PreSum };
        Role role_ = Role::Independent;
        std::optional<cuda::DecodeIngressBinding> cut_;
        const LocalIngressRows rows_;
        const Declaration decl_;
        CohortRouteBroadcast cohort_{};
        PeerPushBankBinding priorBank_{}; ///< Packed prefill form of priorSum_.
        PeerPushBinding priorSum_{}; ///< Resolved with the operands; checked again before every replay.
        std::vector<View> views_;
        std::vector<PoolView> pools_;
        std::vector<Weight> weights_;
        std::vector<Engine> engines_;
        QueryFP8Owners queryWeights_{};
        std::size_t pack_width_ = 0u;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> codes_, scales_, split_;
        std::optional<std::variant<cuda::DecodeIngressProgram, cuda::PrefillIngressProgram>> program_;
        void *stream_ = nullptr;
        std::uint64_t workspace_id_ = 0u;
    };
}

void declareCountedAttentionIngressWorkspace(ComputeGraph &graph, const ForwardInput &declaration,
    GraphNodeRef normalized, GraphNodeRef queryA, GraphNodeRef queryBottleneck, GraphNodeRef queryB,
    const HopperIngressPlan::Formats &formats, int selectorRows)
{
    const auto device = declaration.device;
    const int capacity = declaration.seq_len;
    // The maximum prefill declaration predates *chunk* publication, not the
    // allocation of its permanent request-length address. Authenticate that
    // address as ParticipantGraphCore::modelExtensionRows supplied it, without reading
    // its contents or making it executable as a DeviceRowRange.
    require(graph.isWorkspaceDeclaration() &&
        declaration.graph_submission_intent == ForwardGraphSubmissionIntent::WorkspaceDeclaration &&
        declaration.execution_role == ForwardExecutionRole::MainInference &&
        declaration.execution_phase == ForwardExecutionPhase::Prefill && declaration.batch_size == 1 &&
        device.is_cuda() && capacity > 0 && declaration.sequence_lengths_device && !declaration.device_prefill_chunk,
        "DeepSeek-V4 ingress workspace quote requires the ordinary CUDA prefill declaration and permanent request-length owner");
    const GraphComposer composer(graph);
    const auto node = [&](const GraphNodeRef &ref) -> const ComputeNode & {
        composer.requireMember(ref, "declared ingress role");
        const auto *n = graph.getNode(ref.name());
        require(n && n->device == device, "DeepSeek-V4 ingress workspace declaration has a foreign participant");
        return *n;
    };
    const auto primitive = [&](const ComputeNode &n) -> const Primitive::Operation & {
        const auto *stage = dynamic_cast<const Primitive *>(n.stage.get());
        require(stage && stage->getParams().rows.capacity == capacity,
            "DeepSeek-V4 ingress workspace declaration lost an original primitive envelope");
        const auto &rows = stage->getParams().rows.liveRows;
        const auto *owner = rows ? std::get_if<NativeIntInput>(&rows->value) : nullptr;
        require(owner && owner->owner == device && owner->capacity == 1 && owner->data == declaration.sequence_lengths_device,
            "DeepSeek-V4 ingress workspace declaration has a foreign permanent request-length binding");
        return stage->getParams().operation;
    };
    const auto &read = node(normalized);
    const auto *hc = std::get_if<Primitive::HCRead>(&primitive(read));
    const auto *bottleneck = std::get_if<Head>(&primitive(node(queryBottleneck)));
    require(hc && !hc->head && hc->gain && hc->post && hc->comb && !hc->mixed && read.dependencies.size() == 1 &&
        bottleneck && bottleneck->heads == 1 && bottleneck->normalize && bottleneck->rope.ropeDim == 0 &&
        graph.hasDependency(queryA.name(), normalized.name()) && graph.hasDependency(queryBottleneck.name(), queryA.name()) &&
        graph.hasDependency(queryB.name(), queryBottleneck.name()),
        "DeepSeek-V4 ingress workspace declaration lacks the original HC/Q projection cut");
    const auto projection = [&](const GraphNodeRef &ref) {
        const auto *gemm = dynamic_cast<const GEMMStage *>(node(ref).stage.get());
        require(gemm != nullptr, "DeepSeek-V4 ingress workspace declaration lacks an original plain projection");
        return Projection{gemm->getParams()};
    };
    const auto mix = projection(composer.ref(read.dependencies.front()));
    const auto a = projection(queryA), b = projection(queryB);
    const auto sameView = [](const TensorBase *tensor, const std::optional<BufferId> &id, FloatBinding binding) {
        return tensor == binding.tensor && id == binding.buffer && !binding.byteOffset;
    };
    require(sameView(dynamic_cast<const TensorBase *>(mix.A), mix.a_buffer_id, hc->trunk) &&
        sameView(dynamic_cast<const TensorBase *>(mix.C), mix.c_buffer_id, hc->mixes) &&
        mix.k == hc->hc * hc->hidden && mix.n == (2 + hc->hc) * hc->hc &&
        sameView(dynamic_cast<const TensorBase *>(a.A), a.a_buffer_id, hc->output) && a.k == hc->hidden &&
        sameView(dynamic_cast<const TensorBase *>(a.C), a.c_buffer_id, bottleneck->data) && a.n == bottleneck->headDim &&
        sameView(dynamic_cast<const TensorBase *>(b.A), b.a_buffer_id, bottleneck->data),
        "DeepSeek-V4 ingress workspace declaration lost original HC/Q operand roots or widths");
    const auto bytes = ingressSplitBytes(device, deepSeekV4QueryPrefillPolicy(PostAttentionBoundary::LocalIntermediateShard),
        capacity, mix, a, b, formats, selectorRows);
    if (bytes)
    {
        GraphComposer mutator(graph);
        const auto quote = mutator.add({.name = queryB.name() + "_ingress_split_workspace",
            .stage = std::make_unique<IngressWorkspaceDeclaration>(device, bytes), .device = device});
        graph.addDependency(queryB.name(), quote.name());
    }
}

/** @brief Authenticate graph roles and contract the exact original projection region. */
static void contractAttentionIngress(ComputeGraph &graph, LocalIngressRows rows, DecodeIngressRegion region)
{
    const auto *p = std::get_if<ExactPrefillIngressRows>(&rows);
    if (p) p->requireOwnState();
    const auto *v = std::get_if<ExactVerifierIngressRows>(&rows);
    if (v)
        require(v->positions.owner.is_cuda() && v->positions.data && v->width > 0 &&
            v->positions.capacity == static_cast<std::size_t>(v->width) &&
            (!region.compressor || !region.compressor->publication) &&
            (!region.indexer || !region.indexer->compressor.publication),
            "verifier ingress requires exact CUDA rows and independently owned tentative publication");
    const auto device = p ? p->device : (v ? v->positions.owner : std::get<ExactDecodeRow>(rows).device());
    const auto capacity = p ? p->rows.physicalRows() : (v ? v->width : 1);
    const auto *count = p ? p->rows.countOwner() : (v ? v->liveRows : nullptr);
    GraphComposer compose(graph);
    std::vector<GraphNodeRef> members;
    const auto node = [&](const GraphNodeRef &ref) -> const ComputeNode & {
        compose.requireMember(ref, "DeepSeek-V4 decode ingress role");
        const auto *n = graph.getNode(ref.name());
        require(n && n->device == device, "DeepSeek-V4 ingress contains a foreign stage");
        members.push_back(ref);
        return *n;
    };
    const auto gemm = [&](const GraphNodeRef &ref) -> Projection {
        const auto *stage = dynamic_cast<const GEMMStage *>(node(ref).stage.get());
        require(stage, "DeepSeek-V4 ingress projection role must reference an original GEMM");
        Projection projection{stage->getParams()};
        if (const auto *interval = dynamic_cast<const GEMMArenaReshapeStage *>(stage))
        {
            require(v != nullptr, "only exact verifier ingress may replace arena interval projections");
            const auto input = interval->inputDeclaration(), output = interval->outputDeclaration();
            require(projection.force_decode_equivalent_verifier_prefill &&
                input.device == device && output.device == device && !input.byte_offset &&
                projection.a_buffer_id == input.buffer && projection.c_buffer_id == output.buffer &&
                input.shape == std::array<std::size_t, 2>{static_cast<std::size_t>(capacity), static_cast<std::size_t>(projection.k)} &&
                output.shape == std::array<std::size_t, 2>{static_cast<std::size_t>(capacity), static_cast<std::size_t>(projection.n)},
                "verifier ingress has a foreign matrix interval");
            projection.A = const_cast<TensorBase *>(input.root);
            projection.C = const_cast<TensorBase *>(output.root);
            projection.outputOffset = output.byte_offset;
            // This policy is realized by the exact verifier native projection
            // program, not by executing the retired prepared GEMM stage.
            projection.force_decode_equivalent_verifier_prefill = false;
        }
        return projection;
    };
    const auto primitive = [&](const GraphNodeRef &ref) -> const Primitive::Operation & {
        const auto *stage = dynamic_cast<const Primitive *>(node(ref).stage.get());
        require(stage && stage->getParams().rows.capacity == capacity,
            "DeepSeek-V4 ingress has a foreign primitive row envelope");
        const auto &stageRows = stage->getParams().rows.liveRows;
        const auto *owner = stageRows ? std::get_if<NativeIntInput>(&stageRows->value) : nullptr;
        require(count ? owner && owner->owner == device && owner->data == count && owner->capacity == 1 : !stageRows,
            "DeepSeek-V4 ingress primitive did not borrow its original row authority");
        return stage->getParams().operation;
    };
    const auto &read = std::get<Primitive::HCRead>(primitive(region.normalized));
    const auto &incoming = graph.getNode(region.normalized.name())->dependencies;
    require(incoming.size() == 1u, "DeepSeek-V4 HC read must have its original mix producer");
    Declaration decl{gemm(compose.ref(incoming.front())), read, gemm(region.queryA), gemm(region.queryB), gemm(region.rawKV),
        std::get<Head>(primitive(region.queryBottleneck)), std::get<Head>(primitive(region.queryFinish)),
        std::get<Head>(primitive(region.rawFinish)), std::nullopt, std::nullopt};
    const auto compact = [&](const DecodeCompressorRegion &refs) {
        Compressor out{gemm(refs.kv), gemm(refs.score)};
        if (!refs.publication) return out;
        const auto &roles = *refs.publication;
        const auto *const pool = std::get_if<Primitive::CompressorPool>(&primitive(roles.pool));
        require(pool && graph.hasDependency(roles.pool.name(), refs.kv.name()) && graph.hasDependency(roles.pool.name(), refs.score.name()) &&
            pool->kv.tensor == out.kv.C && pool->score.tensor == out.score.C && !pool->kv.byteOffset && !pool->score.byteOffset,
            "DeepSeek-V4 ingress compact state needs its two original projection roots");
        if (!p)
        {
            require(roles.carry.name() == roles.pool.name() && pool->carry == Primitive::CompressorCarry::CommitOriginalDecodeRow,
                "DeepSeek-V4 ingress decode needs its original one-row pool-and-carry publisher");
            out.state = *pool;
            return out;
        }
        const auto *const carry = std::get_if<Primitive::CompressorStore>(&primitive(roles.carry));
        require(carry && pool->carry == Primitive::CompressorCarry::SeparatePublication &&
            graph.hasDependency(roles.carry.name(), roles.pool.name()),
            "DeepSeek-V4 ingress prefill requires its original pool-before-carry edge");
        const auto sameView = [](FloatBinding x, FloatBinding y) {
            return x.tensor == y.tensor && x.buffer == y.buffer && x.byteOffset == y.byteOffset;
        };
        const auto *const pos = std::get_if<NativeIntInput>(&carry->positions.value);
        const auto &a = pool->geometry, &b = carry->geometry;
        require(a.ratio == b.ratio && a.headDim == b.headDim && a.stream == b.stream && a.ropeDim == b.ropeDim &&
            a.indexerStorage == b.indexerStorage &&
            a.poolRows == b.poolRows && pos && pos->owner == device && pos->data == p->positions &&
            pos->capacity == static_cast<std::size_t>(capacity) && pool->ape.tensor == carry->ape.tensor &&
            sameView(pool->kv, carry->kv) && sameView(pool->score, carry->score) &&
            sameView(pool->stateKV, carry->stateKV) && sameView(pool->stateScore, carry->stateScore),
            "DeepSeek-V4 ingress compact state has incompatible original pool/carry views");
        out.state = *pool;
        return out;
    };
    if (const auto &c = region.compressor) decl.compressor = compact(*c);
    if (const auto &i = region.indexer)
        decl.indexer = Indexer{compact(i->compressor), gemm(i->weights), gemm(i->query),
            std::get<Head>(primitive(i->queryFinish))};
    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = std::move(members), .terminal = region.queryFinish,
        .replacement = std::make_unique<RetainedAttentionIngress>(device, std::move(rows), std::move(decl))});
}
void lowerAttentionIngress(ComputeGraph &graph, AttentionIngressRows rows, DecodeIngressRegion region)
{
    std::visit([&](auto exact) { contractAttentionIngress(graph, std::move(exact), std::move(region)); }, std::move(rows));
}

void lowerAttentionIngress(ComputeGraph &graph, ExactVerifierIngressRows rows, DecodeIngressRegion region)
{
    contractAttentionIngress(graph, rows, std::move(region));
}

std::unique_ptr<PreSumIngressOwner> makePreSumIngress(ComputeGraph &graph,
    const ExactPrefillIngressRows &rows, const GraphNodeRef &role)
{
    GraphComposer(graph).requireMember(role, "DeepSeek-V4 counted pre-sum ingress");
    const auto *node = graph.getNode(role.name());
    const auto *owner = dynamic_cast<const RetainedAttentionIngress *>(node->stage.get());
    require(owner && node->device == rows.device, "DeepSeek-V4 counted pre-sum cannot absorb a foreign ingress");
    return owner->forPreSum(rows);
}

std::unique_ptr<PreSumIngressOwner> makePreSumIngress(ComputeGraph &graph,
    const ExactDecodeRow &row, const GraphNodeRef &role)
{
    GraphComposer(graph).requireMember(role, "DeepSeek-V4 pre-sum ingress");
    const auto *node = graph.getNode(role.name());
    const auto *owner = dynamic_cast<const RetainedAttentionIngress *>(node->stage.get());
    require(owner && node->device == row.device(), "DeepSeek-V4 pre-sum cannot absorb a foreign ingress");
    return owner->forPreSum(row);
}

std::unique_ptr<PreSumIngressOwner> makePreSumIngress(ComputeGraph &graph, DeviceId device, int width, const GraphNodeRef &role)
{
    GraphComposer(graph).requireMember(role, "DeepSeek-V4 verifier pre-sum ingress");
    const auto *node = graph.getNode(role.name());
    const auto *owner = dynamic_cast<const RetainedAttentionIngress *>(node->stage.get());
    require(owner && node->device == device, "DeepSeek-V4 verifier pre-sum cannot absorb a foreign ingress");
    return owner->forPreSum(width);
}

void lowerPriorFFNIntoIngress(ComputeGraph &graph, const GraphNodeRef &prior, const GraphNodeRef &ingress,
    const GraphNodeRef &mappedCombine, std::optional<DSparkPrefillHCTapeBinding> tape)
{
    const GraphComposer composer(graph);
    composer.requireMember(prior, "DeepSeek-V4 preceding FFN write");
    composer.requireMember(ingress, "DeepSeek-V4 original ingress");
    const auto *node = graph.getNode(ingress.name());
    const auto *run = dynamic_cast<const RetainedAttentionIngress *>(node->stage.get());
    if (!run || !graph.hasDependency(ingress.name(), prior.name()))
        throw std::invalid_argument("DeepSeek-V4 ingress needs one preceding reduced FFN publication");
    std::vector<GraphNodeRef> members;
    PriorFFN::appendCombine(graph, mappedCombine, members);
    members.insert(members.end(), {prior, ingress});
    (void)lowerLocalMegakernelRegion(graph, {.members = std::move(members), .terminal = ingress,
        .replacement = run->withPriorFFN(graph, prior, mappedCombine, std::move(tape))});
}

#include "DeepSeekV4HeadIngressLowering.inc"

std::shared_ptr<cuda::DenseTPPrefillGridControl> requireDensePrefillLayerGrid(
    ComputeGraph &graph, const GraphNodeRef &ingress, const ExactPrefillIngressRows &rows)
{
    const GraphComposer composer(graph);
    composer.requireMember(ingress, "DeepSeek-V4 counted dense TP ingress");
    const auto *node = graph.getNode(ingress.name());
    const auto *stage = dynamic_cast<const RetainedAttentionIngress *>(node->stage.get());
    if (!stage) throw std::invalid_argument("DeepSeek-V4 dense TP layer needs its native prefill ingress");
    return stage->denseGridFor(rows);
}
} // namespace llaminar2::deepseek4
#endif
