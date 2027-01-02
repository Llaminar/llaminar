/**
 * @file DeepSeekV4PostAttentionLowering.cpp
 * @brief Bind one resident CUDA post phase to the original DeepSeek-V4 layer, arena and CPU collective cut.
 *
 * This stage never executes a retired graph fragment. It cold-binds original
 * prepared projection handles, exact existing workspace names and the two
 * original mapped ticket owners. The CPU stages remain in the graph with
 * their original NUMA participant, completion checks and abort behavior.
 */
#include "DeepSeekV4PostAttentionLowering.h"
#include "DeepSeekV4DecodeFlowWorkspace.h"
#include "DeepSeekV4InlineSum.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillGridControl.h"
#include "execution/local_execution/graph/ICapturedCoResidentStage.h"
#include "models/deepseek4/DeepSeekV4CUDAArrivalWork.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "models/deepseek4/DeepSeekV4OutputSplitPlan.h"
#include "kernels/deepseek4/DeepSeekV4PrefillPostWorkspace.h"
#include "kernels/deepseek4/DeepSeekV4PrefillScratchRegions.h"
#ifdef HAVE_CUDA
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillOutputSplit.h"
#include "DeepSeekV4PostAttentionCut.h"
#include "DeepSeekV4PostRouterLineage.h"
#include "DeepSeekV4ResidentPostBufferContract.h"
#include "DeepSeekV4ResidentPostWorkspace.h"
#include "DeepSeekV4VerifierRowSlices.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/device/WorkspaceBufferLease.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/moe/DeviceMoEExpertDescriptorBuilder.h"
#include "execution/moe/ICUDANativeArrivalCaptureStage.h"
#include "execution/moe/MoERuntimeTable.h"
#include "execution/moe/MoEWorkspaceRequirements.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PackedDecodePostAttention.h"
#include "kernels/cuda/gemm/CUDAQuantisedGemmKernel.h"
#include "kernels/cuda/moe/CUDAMoEBatchInvariantPolicy.h"
#include "kernels/cuda/moe/CUDAMoEKernel.h"
#include "config/DeepSeekV4FastArithmeticAdmission.h"
#include "loaders/PreparedWeightStore.h"
#include "transfer/TransferEngine.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
    using Primitive = DeepSeekV4PrimitiveStage;
    namespace backend = llaminar2::deepseek4::cuda;
    using RoutedOwner = RoutedExpertRowExecutionPolicy;

    /** @brief Reject an incomplete original operand before any graph replacement or launch. */
    void requirePost(bool condition, const char *why)
    {
        if (!condition) throw std::invalid_argument(why);
    }

    /**
     * @brief Authenticate the original whole-expert decode format without sampling a live device bank.
     * The grouped CUDA arithmetic is uniform in physical format per layer; NativeQuantised
     * admits different codebooks within that single family. The device validates the exact
     * current local route descriptors again after acquiring their published generation.
     * @param p The strong original stage declaration and prepared weight engine references.
     * @return Original layer format, not a conversion or a placement choice.
     */
    DeviceMoEWeightFormat originalPostRoutedFormat(const MoEExpertComputeStage::Params &p)
    {
        const auto count = static_cast<std::size_t>(p.num_experts);
        requirePost(p.num_experts > 0 && p.prepared_gate_gemm.size() == count &&
            p.prepared_up_gemm.size() == count && p.prepared_down_gemm.size() == count,
            "DeepSeek-V4 routed post lost its original prepared expert inventory");
        std::optional<DeviceMoEWeightFormat> format;
        for (std::size_t i = 0; i < count; ++i)
        {
            auto *const gate = p.prepared_gate_gemm[i];
            auto *const up = p.prepared_up_gemm[i];
            auto *const down = p.prepared_down_gemm[i];
            if (!gate && !up && !down) continue; // This original participant has no prepared ownership here.
            DeviceMoEExpertDescriptor desc;
            requirePost(exportDeviceMoEExpertWeightDescriptors(gate, up, down, p.d_model, p.expert_intermediate, desc) &&
                (!format || *format == desc.weight_format),
                "DeepSeek-V4 routed post requires the original uniform expert weight family");
            format = desc.weight_format;
        }
        requirePost(format.has_value(), "DeepSeek-V4 routed post has no original prepared local expert family");
        return *format;
    }

    /** @return True when a NativeQuantised matrix descriptor matches its physical arithmetic policy and Tier-1/2 alignment. */
    bool postRoutedDescriptorAdmitsFastPath(const DeviceNativeQuantisedMatrixDesc &d)
    {
        namespace nqf = ::llaminar2::native_quantised_formats;
        if (d.codebook_id >= 32u || d.codebook_id != d.arithmeticPolicyCodebookId())
            return false;
        const bool needsAlign16 = (d.codebook_id == nqf::Q8_0.codebook_id ||
                                   d.codebook_id == nqf::IQ1_S.codebook_id ||
                                   d.codebook_id == nqf::MXFP4.codebook_id);
        return !needsAlign16 || (reinterpret_cast<std::uintptr_t>(d.payload) & 15u) == 0u;
    }

    /** @return Bitmask of all physical NativeQuantised codebooks present in local routed experts (0 if non-quantised/invalid). */
    std::uint32_t postRoutedCodebookMask(const MoEExpertComputeStage::Params &p)
    {
        const auto count = static_cast<std::size_t>(p.num_experts);
        if (p.num_experts <= 0 || p.prepared_gate_gemm.size() != count ||
            p.prepared_up_gemm.size() != count || p.prepared_down_gemm.size() != count)
            return 0u;
        std::uint32_t mask = 0u;
        for (std::size_t i = 0; i < count; ++i)
        {
            auto *const gate = p.prepared_gate_gemm[i];
            auto *const up = p.prepared_up_gemm[i];
            auto *const down = p.prepared_down_gemm[i];
            if (!gate && !up && !down) continue;
            DeviceMoEExpertDescriptor desc;
            if (!exportDeviceMoEExpertWeightDescriptors(gate, up, down, p.d_model, p.expert_intermediate, desc) ||
                desc.weight_format != DeviceMoEWeightFormat::NativeQuantised ||
                !postRoutedDescriptorAdmitsFastPath(desc.gate) ||
                !postRoutedDescriptorAdmitsFastPath(desc.up) ||
                !postRoutedDescriptorAdmitsFastPath(desc.down))
                return 0u;
            mask |= (std::uint32_t{1} << desc.gate.codebook_id) |
                    (std::uint32_t{1} << desc.up.codebook_id) |
                    (std::uint32_t{1} << desc.down.codebook_id);
        }
        return mask;
    }

    /** @return Cold uniform (gate/up, down) NativeQuantised codebook pair when every local expert shares it, else nullopt. */
    std::optional<std::pair<std::uint8_t, std::uint8_t>> uniformPostRoutedCodebooks(const MoEExpertComputeStage::Params &p)
    {
        const auto count = static_cast<std::size_t>(p.num_experts);
        if (p.num_experts <= 0 || p.prepared_gate_gemm.size() != count ||
            p.prepared_up_gemm.size() != count || p.prepared_down_gemm.size() != count)
            return std::nullopt;
        std::optional<std::pair<std::uint8_t, std::uint8_t>> pair;
        for (std::size_t i = 0; i < count; ++i)
        {
            auto *const gate = p.prepared_gate_gemm[i];
            auto *const up = p.prepared_up_gemm[i];
            auto *const down = p.prepared_down_gemm[i];
            if (!gate && !up && !down) continue;
            DeviceMoEExpertDescriptor desc;
            if (!exportDeviceMoEExpertWeightDescriptors(gate, up, down, p.d_model, p.expert_intermediate, desc) ||
                desc.weight_format != DeviceMoEWeightFormat::NativeQuantised ||
                desc.gate.codebook_id != desc.up.codebook_id ||
                !postRoutedDescriptorAdmitsFastPath(desc.gate) ||
                !postRoutedDescriptorAdmitsFastPath(desc.up) ||
                !postRoutedDescriptorAdmitsFastPath(desc.down))
                return std::nullopt;
            const auto current = std::pair<std::uint8_t, std::uint8_t>{desc.gate.codebook_id, desc.down.codebook_id};
            if (!pair) pair = current;
            else if (*pair != current) return std::nullopt;
        }
        return pair;
    }

    /** @return True only for the exact originally prepared floating encodings. */
    bool isPostFloating(TensorType t)
    {
        return t == TensorType::FP32 || t == TensorType::FP16 || t == TensorType::BF16;
    }

    /** @brief Original attention grouped archive encoding; no representation conversion. */
    WeightFormat postGroupedFormat(TensorType type)
    {
        switch (type)
        {
            case TensorType::FP32: return WeightFormat::FP32;
            case TensorType::BF16: return WeightFormat::BF16;
            case TensorType::Q8_0: return WeightFormat::Q8_0;
            default: throw std::invalid_argument("DeepSeek-V4 post requires original FP32/BF16/Q8_0 wo_a");
        }
    }

    /** @brief Track prepared projection identity without resolving or copying weight bytes again. */
    struct PreparedPostProjection
    {
        const ITensor *tensor;
        PreparedWeightStore *store;
        std::optional<PreparedWeightRef> ref;
        int n, k;
        ITensorGemm *engine = nullptr;
        std::shared_ptr<const deepseek4::SharedFP8PreparedOwner> fp8Owner{};

        /** @return Immutable original source and prepared effective kernel pair. */
        bool valid() const
        {
            if (!tensor || !store || !ref || n <= 0 || k <= 0) return false;
            const auto view = store->binding(*ref);
            return view && view->immutable && view->tensor == tensor && store->gemmKernel(*ref);
        }

        /** @return Native weight view directly from the original prepared operation. */
        backend::DecodeProjectionWeights bind()
        {
            requirePost(valid(), "DeepSeek-V4 post lost original prepared projection");
            engine = store->gemmKernel(*ref);
            if (isPostFloating(tensor->native_type()))
            {
                ContiguousFloatingPointWeightDescriptor d;
                requirePost(engine->exportContiguousFloatingPointWeights(d) && d.valid() && d.type == tensor->native_type() &&
                    d.n == n && d.k == k, "DeepSeek-V4 post requires its original exact floating matrix");
                using E = backend::FloatingDecodeProjection::Encoding;
                return backend::FloatingDecodeProjection{d.type == TensorType::FP32 ? E::FP32 : d.type == TensorType::FP16
                    ? E::FP16 : E::BF16, d.data, d.n, d.k};
            }
            DeviceNativeQuantisedMatrixDesc d;
            requirePost(engine->inspectPreparedNativeQuantisedMatrixDesc(d) && d.valid() && d.n == n && d.k == k,
                "DeepSeek-V4 post requires original native-density prepared weights");
            return backend::NativeDecodeProjection{d};
        }
    };

    /** @return Authenticated original plain projection, with no discarded GEMM epilogue or collective. */
    PreparedPostProjection originalPlainPostProjection(const GEMMStage::Params &p, RowExtent extent)
    {
        requirePost(p.m == extent.rows && p.A && p.B && p.C && p.alpha == 1.f && p.beta == 0.f && !p.bias &&
            !p.bias_tensor && !p.bias_required && !p.needs_allreduce && !p.gate_input && !p.do_swiglu && !p.hc_down_output &&
            !p.hc_prepublished_down && !p.hc_branch_norm_input && !p.hc_residual_down && !p.hc_short_k_read && !p.gated_norm &&
            !p.projection_row_work && !p.force_decode_equivalent_verifier_prefill && !p.verifier_row_range && !p.request_rows &&
            (!p.prefill_live_rows || p.prefill_live_rows->captureIdentity().count == extent.liveRows) &&
            p.quantized_operand_precision == QuantizedActivationOperandPrecision::SingleQ8,
            "DeepSeek-V4 post cannot absorb non-original projection semantics");
        return {p.B, p.prepared_store, p.prepared_ref, p.n, p.k};
    }

    /** @brief One physical original tensor lease with any exact view contained inside it. */
    struct PostTensorLease
    {
        const TensorBase *source;
        std::shared_ptr<const CapturedDeviceStorageLease> lease;
    };

    /** @brief One exact present workspace root; names identify the original PMA-backed allocation. */
    struct PostWorkspaceLease
    {
        const char *name;
        std::shared_ptr<const WorkspaceBufferLease> lease;
    };

    /** @brief Quote the same original operands in workspace declaration and cold capture. */
    std::size_t countedOutputSplitBytes(DeviceId device, int capacity,
        const Primitive::GroupedProjection &grouped, const PreparedPostProjection &full)
    {
        const auto &hw = cudaHardwareMetadata().at(device.ordinal);
        const auto member = deepSeekV4OutputArithmetic(true, PrefillWoPlacement::LocalTensorParallel,
            hw.sm_major, hw.sm_minor);
        if (!usesOutputSplitBank(grouped.weight.tensor->native_type(), full.tensor->native_type(), member))
            return 0u;
        return prefillOutputSplitBytes(capacity, grouped.groups, grouped.groupWidth, full.k);
    }

    /** @return The two ordered projections' participant-local prefill bank. */
    WorkspaceDescriptor countedOutputSplitBank(std::size_t bytes)
    {
        WorkspaceDescriptor descriptor{kPrefillOutputSplitBank, bytes, kSplitOutputAlignment, true,
            WorkspaceExecutionRegime::PrefillOnly};
        descriptor.alias_with = deepseek4::prefillLaunchScratchAliases();
        return descriptor;
    }

    /** @return The ordinary local-TP arithmetic selected for both declaration and capture. */
    bool selectsRoundedPost(DeviceId device)
    {
        const auto &h = cudaHardwareMetadata().at(device.ordinal);
        return deepSeekV4CountedPostArithmetic({.cuda = true, .sm_major = h.sm_major, .sm_minor = h.sm_minor,
            .boundary = PostAttentionBoundary::LocalIntermediateShard}) == kCountedPostInlineArithmetic;
    }

    /** @return The exact prefill-only plane, borrowed by one serial post phase at a time. */
    WorkspaceDescriptor countedRoundedPostBank(int rows, int hidden)
    {
        requirePost(rows > 0 && hidden > 0, "DeepSeek-V4 rounded router requires positive geometry");
        WorkspaceDescriptor descriptor{kPrefillPostRoundedBank, countedPrefillPostRoundedBytes(rows, hidden),
            kPrefillPostRoundedAlignment, true, WorkspaceExecutionRegime::PrefillOnly};
        descriptor.alias_with = deepseek4::prefillLaunchScratchAliases();
        return descriptor;
    }

    WorkspaceDescriptor countedGroupedPostBank(const char *name, int rows, int routes, int width)
    {
        requirePost(rows > 0 && routes > 0 && width > 0, "DeepSeek-V4 grouped BF16 post requires positive geometry");
        WorkspaceDescriptor descriptor{name, countedPrefillRoutedBytes(rows, routes, width),
            kPrefillPostRoundedAlignment, true, WorkspaceExecutionRegime::PrefillOnly};
        deepseek4::describeGroupedPostScratchLifetime(descriptor);
        return descriptor;
    }

    /** @brief Byte quote only: declaration graphs cannot manufacture a live row owner. */
    class CountedPostWorkspaceDeclaration final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        CountedPostWorkspaceDeclaration(DeviceId device, WorkspaceDescriptor bank)
            : IComputeStage(device), bank_(std::move(bank)) {}
        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            WorkspaceRequirements requirements;
            requirements.buffers.push_back(bank_);
            return requirements;
        }
        void bindWorkspace(DeviceWorkspaceManager *workspace) override { workspace_ = workspace; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        ComputeStageType type() const override { return ComputeStageType::GEMM; }
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }
        bool execute(IDeviceContext *) override
        {
            throw std::logic_error("DeepSeek-V4 counted workspace declaration is not executable");
        }
    private:
        const WorkspaceDescriptor bank_;
        DeviceWorkspaceManager *workspace_ = nullptr;
    };

    /** @brief Capture local output arithmetic before the original FP32 sum or HC consumer. */
    class RetainedOutputProjection final : public FusedWoProjectionOwner,
        public ICUDANativeArrivalCaptureStage, public ICapturedCoResidentStage
    {
        using Program = backend::PrefillAttentionPartialProgram;
    public:
        /** Only whole local and verifier outputs own an executable. A TP owner
         * lends either a split BF16 cut or the original operands to the pre-sum. */
        enum class Capture { Whole, Fused, PreSum };
        /** @brief Adapt only ordinary decode and prefill row authorities. */
        RetainedOutputProjection(DeviceId device, const AttentionIngressRows &rows, const OriginalAttentionProjectionCut &cut,
            Capture capture = Capture::Whole)
            : RetainedOutputProjection(device, std::visit([](const auto &row) -> std::variant<ExactDecodeRow, ExactPrefillIngressRows, int> {
                  return row;
              }, rows), cut, capture) {}
        /** @brief Authenticate the original stripe, prepared wo_b bank and adjacent native sum before contraction. */
        RetainedOutputProjection(DeviceId device, std::variant<ExactDecodeRow, ExactPrefillIngressRows, int> rows,
            const OriginalAttentionProjectionCut &cut, Capture capture = Capture::Whole)
            : FusedWoProjectionOwner(device), rows_(std::move(rows)), capture_(capture),
              grouped_(std::get<Primitive::GroupedProjection>(cut.grouped->getParams().operation)),
              raw_(cut.raw ? std::optional{std::get<Primitive::RawStore>(cut.raw->getParams().operation)} : std::nullopt),
              sumSource_(InlineSum::of(cut.sum)), bankSource_(InlineSum::ofBank(cut.sum)),
              output_(cut.sum ? cut.sum->params().tensor : dynamic_cast<TensorBase *>(cut.output->getParams().C)), prepared_(originalPlainPostProjection(cut.output->getParams(), extent()))
        {
            const auto &b = cut.output->getParams();
            const auto *sum = cut.sum ? &cut.sum->params() : nullptr;
            requirePost(grouped_.weight.tensor && grouped_.input.tensor && grouped_.output.tensor &&
                b.A == grouped_.output.tensor && b.a_buffer_id == grouped_.output.buffer && !grouped_.output.byteOffset &&
                grouped_.groups > 0 && grouped_.rank > 0 && grouped_.groupWidth > 0 &&
                static_cast<std::int64_t>(grouped_.groups) * grouped_.rank == b.k && output_ && (!sum || !sum->request_rows) &&
                grouped_.input.tensor != grouped_.output.tensor && grouped_.input.tensor != output_ && b.A != output_,
                "DeepSeek-V4 output partial must retain the exact disjoint local operands and native sum");
            requirePost(std::holds_alternative<int>(rows_) ? capture_ == Capture::PreSum : (capture_ == Capture::Whole) == !sum,
                "DeepSeek-V4 verifier and TP outputs must be owned by their cooperative pre-sum");
            if (prefill() && !sum)
                requirePost(!prefill()->denseGrid && raw_, "DeepSeek-V4 whole output requires locally counted raw publication");
            else if (const auto *p = prefill())
                requirePost(raw_ && sum->live_rows && sum->live_rows->rows().captureIdentity() ==
                        (p->denseGrid ? p->denseGrid->rowsBehindAttention() : p->rows).captureIdentity() &&
                    sum->live_rows->elementsPerRow() == static_cast<std::size_t>(b.n) &&
                    sum->live_rows->payload() == (capture_ == Capture::Fused && p->bf16AttentionBlock
                        ? NativeRowPayload::PackedBF16Sum : NativeRowPayload::Tensor),
                    "DeepSeek-V4 prefill output sum must consume its producer's physical image and exact live prefix");
            else if (std::holds_alternative<ExactDecodeRow>(rows_))
                requirePost(capture_ == Capture::PreSum && sum && !sum->live_rows && raw_,
                    "DeepSeek-V4 fixed TP output belongs to the pre-sum and its raw writer");
            else requirePost(!sum && !raw_,
                "DeepSeek-V4 verifier output cannot borrow a TP publication");
            if (capture_ == Capture::Fused)
                requirePost(prefill() && raw_ && grouped_.weight.tensor->native_type()==TensorType::BF16 &&
                    prepared_.tensor->native_type()==TensorType::BF16 && !grouped_.input.byteOffset && splitBankBytes(),
                    "DeepSeek-V4 fused Wo must own the original whole BF16 pair and native sum cut");
            GraphArenaDependencyTracker external;
            for (const auto *s : std::array<const IComputeStage *, 3>{cut.raw, cut.grouped, cut.output})
            {
                if (!s) continue;
                const auto original = s->bufferContract();
                for (const auto &view : external.observeStage(original)) contract_.inputs.push_back(view);
                appendResidentPostWrites(contract_, original);
                contract_.weight_tensors.insert(contract_.weight_tensors.end(), original.weight_tensors.begin(), original.weight_tensors.end());
                contract_.prepared_weights.insert(contract_.prepared_weights.end(), original.prepared_weights.begin(), original.prepared_weights.end());
                signature_ = (signature_ ^ s->graphCaptureVariantSignature()) * 1099511628211ull;
            }
        }

        /** @return Actual local projection role recorded before the original consumer. */
        ComputeStageType type() const override { return ComputeStageType::GEMM; }
        /** @return Distinct attribution for whole output and a collective partial. */
        std::string name() const override
        {
            return capture_ == Capture::Whole ? "deepseek4_resident_output_whole" : "deepseek4_resident_output_partial";
        }
        /** @return Diagnostic exports distinguish whole wo_b from a rank-local partial. */
        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo out;
            const auto m = static_cast<std::size_t>(extent().rows);
            out.outputs.push_back({.name = "wo_a", .data = grouped_.output.tensor->raw_data(),
                .rows = m, .cols = static_cast<std::size_t>(prepared_.k), .dtype = "FP32",
                .element_size = sizeof(float), .tensor = grouped_.output.tensor});
            out.outputs.push_back({.name = capture_ == Capture::Whole ? "wo_b" : "wo_b_partial", .data = output_->raw_data(),
                .rows = m, .cols = static_cast<std::size_t>(prepared_.n), .dtype = "FP32",
                .element_size = sizeof(float), .tensor = output_});
            return out;
        }
        /** @return The original arena and exact prepared source contracts. */
        StageBufferContract bufferContract() const override { return contract_; }
        /** @return TP uses the parent's work handle; only a counted whole output has its own. */
        std::size_t cudaLiveArrivalSites() const noexcept override { return prefill() && capture_ == Capture::Whole ? 1u : 0u; }
        /** @return Only an exact loaded CUDA program can record this stage. */
        bool isGraphCapturable() const override { return program_.has_value(); }
        /** @return Binding occurs cold on the participating CUDA worker. */
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        /** @return Counted prefill records without executing model work. */
        bool supportsLazyPrefillGraphCapturePreflight() const override { return prefill() != nullptr; }
        /** @return Counted prefill always borrows the exact live prefix. */
        bool supportsPaddedPrefillRealLengthContract() const override { return prefill() != nullptr; }
        /** @return No padded compute is needed during graph preparation. */
        bool supportsPaddedPrefillGraphCapturePreflight() const override { return prefill() != nullptr; }
        /** @return Native backend owns all operands. */
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
        /** @return Same immutable native program for the life of the graph. */
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
        /** @return Prepared artifact must match the admitted original wo_b window. */
        bool validatePreparedWeights(std::string *error) const override
        {
            const bool valid = prepared_.valid();
            if (!valid && error) *error = "DeepSeek-V4 partial lost its original prepared wo_b";
            return valid;
        }
        /** @return Existing original named K32 workspace, not a second reservation. */
        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
        {
            WorkspaceRequirements requirements;
            if (const auto bytes = splitBankBytes())
                requirements.buffers.push_back(countedOutputSplitBank(bytes));
            if (!isPostFloating(prepared_.tensor->native_type()))
            {
                const auto k = static_cast<std::size_t>(prepared_.k);
                requirePost(k % 32u == 0u, "DeepSeek-V4 packed partial must own complete K32 blocks");
                const auto cells = static_cast<std::size_t>(extent().rows) * k;
                requirements.buffers = {{GemmWorkspaceBuffers::QUANT_A, cells, 256u, true},
                    {GemmWorkspaceBuffers::SCALES_A_BLOCKWISE, (cells / 32u) * sizeof(float), 256u, true}};
            }
            return requirements;
        }
        /** @brief Never rebind while the recorded graph owns addresses. */
        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            requirePost((!program_ && !preSum_ && !fusedCut_) || workspace == workspace_, "DeepSeek-V4 partial cannot change captured workspace");
            workspace_ = workspace;
        }
        /** @brief Unbind only after graph retirement. */
        void unbindWorkspace() override { bindWorkspace(nullptr); }
        /** @return Original participant's workspace. */
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        /** @return Whether the admitted workspace was installed. */
        bool hasWorkspace() const override { return workspace_ != nullptr; }

        /** @brief Retain exact physical roots and prepare one resident entry; perform no GPU compute or transfer. */
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            requirePost(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                reinterpret_cast<std::uintptr_t>(stream) > 2u && !isGraphCaptureActive(),
                "DeepSeek-V4 partial needs the original cold CUDA worker and stream");
            if (!program_ && !fusedCut_ && !preSum_)
            {
                generation_ = workspace_->id();
                recordingStream_ = stream;
                const auto e = extent();
                const auto m = static_cast<std::size_t>(e.rows);
                const auto low = m * prepared_.k, out = m * prepared_.n;
                const auto weight = retain(*grouped_.weight.tensor, grouped_.weight.tensor->size_bytes());
                const auto a = GroupedProjectionArgs{e, grouped_.groups, grouped_.rank, grouped_.groupWidth,
                    postGroupedFormat(grouped_.weight.tensor->native_type()), weight,
                    fp32(grouped_.input.tensor, grouped_.input.byteOffset, m * grouped_.groups * grouped_.groupWidth),
                    fp32(grouped_.output.tensor, 0u, low)};
                auto *const output = fp32(output_, 0u, out);
                const auto w = prepared_.bind();
                backend::AttentionOutputPartialBinding binding{a, w, {output, out}, prepared_.n, {}, {}};
                if (sumSource_)
                {
                    requirePost(capture_ == Capture::PreSum && std::holds_alternative<ExactDecodeRow>(rows_),
                        "DeepSeek-V4 only a decode pre-sum pushes its partial inline");
                    binding.sum = sum_ = sumSource_->bind(device());
                }
                if (const auto bytes = splitBankBytes())
                {
                    const auto &lease = workLeases_.emplace_back(PostWorkspaceLease{kPrefillOutputSplitBank,
                        workspace_->retainBuffer(kPrefillOutputSplitBank, 0u, bytes)}).lease;
                    binding.splitPlanes = {static_cast<std::uint16_t *>(lease->data()), bytes / sizeof(std::uint16_t)};
                }
                if (std::holds_alternative<backend::NativeDecodeProjection>(w))
                {
                    requirePost(::llaminar2::cuda::prepareNativeIQGridTablesCUDA(device().ordinal),
                        "DeepSeek-V4 partial lost its original CUDA IQ tables");
                    auto &codes = workLeases_.emplace_back(PostWorkspaceLease{GemmWorkspaceBuffers::QUANT_A,
                        workspace_->retainBuffer(GemmWorkspaceBuffers::QUANT_A, 0u, low)});
                    binding.codes = {static_cast<std::int8_t *>(codes.lease->data()), low};
                    auto &scales = workLeases_.emplace_back(PostWorkspaceLease{GemmWorkspaceBuffers::SCALES_A_BLOCKWISE,
                        workspace_->retainBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE, 0u, (low / 32u) * sizeof(float))});
                    binding.scales = {static_cast<float *>(scales.lease->data()), low / 32u};
                }
                const auto reserve = sealCoResidentProcessors();
                const auto *const p = prefill();
                if (raw_)
                {
                    const auto *const pos = std::get_if<NativeIntInput>(&raw_->positions.value);
                    const auto *const originalPos = p ? p->positions : std::get<ExactDecodeRow>(rows_).snapshot().position;
                    const auto bytes = static_cast<std::size_t>(raw_->window) * raw_->format.entryBytes();
                    requirePost(pos && pos->owner == device() && pos->data == originalPos && pos->capacity == m &&
                        raw_->window > 0 && raw_->format.valid() && raw_->ring.tensor->native_type() == TensorType::INT32 &&
                        raw_->ring.byteOffset <= raw_->ring.tensor->size_bytes() &&
                        bytes <= raw_->ring.tensor->size_bytes() - raw_->ring.byteOffset,
                        "DeepSeek-V4 output partial raw publication needs its original position and ring views");
                    binding.raw = RawStoreArgs{e, raw_->format, raw_->window, pos->data,
                        fp32(raw_->kv.tensor, raw_->kv.byteOffset, m * raw_->format.headDim),
                        static_cast<std::uint8_t *>(retain(*raw_->ring.tensor, raw_->ring.tensor->size_bytes())) + raw_->ring.byteOffset};
                    if (p && p->seats)
                    {
                        requirePost(p->seats->seat && p->seats->ring, "DeepSeek-V4 prompt piece lacks the raw window of its request");
                        binding.raw->ring = p->seats->ring;
                        binding.raw->paged = p->seats->pieceRing();
                    }
                }
                if (capture_ == Capture::Fused)
                {
                    const auto *b = std::get_if<backend::FloatingDecodeProjection>(&w);
                    requirePost(p && binding.raw && b && b->encoding == backend::FloatingDecodeProjection::Encoding::BF16 &&
                        b->reduction == prepared_.k && b->columns == prepared_.n && binding.splitPlanes.data(),
                        "DeepSeek-V4 fused Wo lost its exact original BF16 weight bank");
                    const auto hd = binding.raw->format.headDim;
                    requirePost(hd > 0 && a.groupWidth >= hd && a.groupWidth % hd == 0 && a.groups <= INT_MAX/(a.groupWidth/hd),
                        "DeepSeek-V4 fused Wo lost exact head alignment");
                    const auto layout = FusedWoAOperandLayout::bind(e.rows, a.groups*(a.groupWidth/hd), hd,
                        a.groups, a.groupWidth, grouped_.input.tensor->size_bytes());
                    auto *stripe = reinterpret_cast<std::uint16_t *>(const_cast<float *>(a.input));
                    using namespace backend::split_output;
                    const Arguments args{p->rows,*binding.raw,
                        {a.input,static_cast<const std::uint16_t *>(a.weight),a.output,unsigned(a.groups),unsigned(a.rank),unsigned(a.groupWidth)},
                        {a.output,static_cast<const std::uint16_t *>(b->weights),output,1u,unsigned(prepared_.n),unsigned(prepared_.k)},binding.splitPlanes.data(),p->bf16AttentionBlock,
                        bankSource_ ? bankSource_->bindBank(device(), *output_) : PeerPushBankBinding{}};
                    fusedCut_ = std::make_shared<const FusedWoOutputCut>(FusedWoOutputCut{args,layout,stripe});
                }
                else if (capture_ == Capture::PreSum)
                    preSum_.emplace(binding); // The parent admits the complete cooperative grid.
                else if (p)
                {
                    program_.emplace(backend::PrefillAttentionPartialProgram::prepare(
                        device(), p->rows, binding, PrefillWoPlacement::WholeProjection, generation_, reserve));
                }
                else if (std::holds_alternative<int>(rows_))
                    program_.emplace(backend::PrefillAttentionPartialProgram::prepareExact(device(), e.rows, binding, generation_));
                else throw std::logic_error("DeepSeek-V4 fixed projection must be owned by its pre-sum");
            }
            verify(stream);
            return true;
        }

        std::shared_ptr<const backend::split_output::FusedWoOutputCut> fusedCut(void *stream) const override
        {
            verify(stream);
            requirePost(fusedCut_ != nullptr, "DeepSeek-V4 fused Wo cannot borrow a standalone projection cut");
            return fusedCut_;
        }
        const backend::AttentionOutputPartialBinding &preSumCut(void *stream) const override
        {
            verify(stream);
            requirePost(preSum_.has_value(), "DeepSeek-V4 pre-sum lost its original projection image");
            return *preSum_;
        }
        std::array<TensorBase *, 3> fusedOutputRoots() const noexcept override
        { return {grouped_.output.tensor, output_, raw_ ? raw_->ring.tensor : nullptr}; }
        std::array<std::shared_ptr<const deepseek4::ProjectionFP8PreparedOwner>, 2> exactPlanes() const override
        {
            using Role = deepseek4::ProjectionFP8Role;
            requirePost(prepared_.valid(), "DeepSeek-V4 output projection lost its prepared weight");
            const auto high = prepared_.store->projectionFP8Lifetime(*prepared_.ref), low = prepared_.store->lowRankFP8Lifetime(*prepared_.ref);
            const auto binding = prepared_.store->binding(*prepared_.ref);
            requirePost(high && low && binding, "DeepSeek-V4 decode dataflow requires the FP8 planes of both output projections");
            high->requireBinding({binding->identity.layer, Role::OutputB}, device().ordinal, prepared_.n, prepared_.k);
            low->requireBinding({binding->identity.layer, Role::OutputA}, device().ordinal,
                static_cast<std::size_t>(grouped_.groups) * grouped_.rank, grouped_.groupWidth);
            return {low, high};
        }

        /** @brief Publish both stage-owned arena writes on the same captured stream. */
        bool execute(IDeviceContext *ctx) override
        {
            requirePost(program_ && ctx && ctx->deviceId() == device() && isGraphCaptureActive(),
                "DeepSeek-V4 only a prepared whole output may record its own native graph node");
            const auto execution = gpuExecution();
            verify(execution.nativeStream());
            program_->record(execution.nativeStream(), generation_);
            execution.publish(grouped_.output.tensor);
            execution.publish(output_);
            if (raw_) execution.publish(raw_->ring.tensor);
            return true;
        }
        /** @return Original prepared, arena and exact live-count identity without reading the prefix. */
        std::uint64_t graphCaptureVariantSignature() const override
        {
            if (program_ || fusedCut_ || preSum_) verify(recordingStream_);
            auto h = (signature_ ^ reinterpret_cast<std::uintptr_t>(extent().liveRows)) * 1099511628211ull;
            if (const auto bytes = splitBankBytes())
            {
                h = ((h ^ 0x44535634574f0003ull) * 1099511628211ull ^ bytes) * 1099511628211ull;
                // Workspace layout identity: an aliased split bank changes its
                // physical offset with the family plan (rule 13).
                for (const auto &lease : workLeases_)
                    if (lease.name && std::string(lease.name) == kPrefillOutputSplitBank)
                        h = mixPrefillScratchAddress(h, lease.lease ? lease.lease->data() : nullptr);
            }
            if (const auto *p = prefill())
            {
                h = (h ^ p->bf16Trunk) * 1099511628211ull;
                h = (h ^ p->bf16AttentionBlock) * 1099511628211ull;
                if (p->seats) p->seats->identify([&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; });
            }
            if (fusedCut_) h = mixPrefillScratchAddress(mixPrefillScratchAddress(h, fusedCut_->stripeActivation), fusedCut_->projection.sum.receive);
            if (sumSource_) h = mixPrefillScratchAddress(h, sum_.endpoints);
            return h;
        }
        /** @brief Destroy only the cold native image and release the original physical leases. */
        void invalidateKernelDynamicState() override
        {
            preSum_.reset(); fusedCut_.reset(); program_.reset(); tensorLeases_.clear(); workLeases_.clear(); recordingStream_ = nullptr; generation_ = 0u;
        }
        /** @brief Reset changes no retained binding. */
        void resetSessionStatePreservingCapturedReplay() override {}
        /** @brief Native preparation retains no request state. */
        void resetSessionStatePreservingLazyInitialization() override {}

    private:
        /** @return Typed device-counted prefill; never infer phase from capacity. */
        const ExactPrefillIngressRows *prefill() const { return std::get_if<ExactPrefillIngressRows>(&rows_); }
        /** @return Same immutable row owner used by the collective. */
        RowExtent extent() const
        {
            const auto *p = prefill();
            return p ? RowExtent{p->rows.physicalRows(), p->rows.countOwner()} :
                RowExtent{std::holds_alternative<int>(rows_) ? std::get<int>(rows_) : 1, nullptr};
        }
        /** @brief One typed contract for both workspace collection and cold binding. */
        std::size_t splitBankBytes() const
        {
            return prefill() && capture_ != Capture::Whole
                ? countedOutputSplitBytes(device(), extent().rows, grouped_, prepared_) : 0u;
        }
        /** @brief Acquire the original arena or frozen-source storage without changing coherence. */
        void *retain(const TensorBase &tensor, std::size_t bytes)
        {
            tensorLeases_.push_back({&tensor, TransferEngine::instance().retainCapturedDeviceStorage(tensor, device(), bytes)});
            return const_cast<void *>(tensor.gpu_data_ptr());
        }
        /** @brief Retain the checked FP32 subview without borrowing activity outside this stage. */
        float *fp32(const TensorBase *tensor, std::size_t offset, std::size_t cells)
        {
            requirePost(tensor && tensor->native_type() == TensorType::FP32 && cells && offset % sizeof(float) == 0u &&
                offset <= tensor->size_bytes() && cells <= (tensor->size_bytes() - offset) / sizeof(float),
                "DeepSeek-V4 partial FP32 view is outside its original arena");
            return reinterpret_cast<float *>(static_cast<std::byte *>(retain(*tensor, tensor->size_bytes())) + offset);
        }
        /** @brief Detect stale leases, stream, workspace or prepared artifacts before graph recording. */
        void verify(void *stream) const
        {
            requirePost((program_ || fusedCut_ || preSum_) && stream && stream == recordingStream_ && workspace_ && workspace_->id() == generation_ &&
                prepared_.store->gemmKernel(*prepared_.ref) == prepared_.engine, "DeepSeek-V4 partial capture identity changed");
            if (sumSource_) sumSource_->verify(device(), sum_);
            if (bankSource_ && fusedCut_) bankSource_->verify(device(), fusedCut_->projection.sum.peer);
            for (const auto &l : tensorLeases_)
                TransferEngine::instance().requireCapturedDeviceStorage(*l.lease, *l.source, device(), l.source->size_bytes());
            for (const auto &l : workLeases_)
                requirePost(l.lease->data() == workspace_->getBuffer(l.name), "DeepSeek-V4 partial workspace root changed");
        }
        const std::variant<ExactDecodeRow, ExactPrefillIngressRows, int> rows_;
        const Capture capture_;
        const Primitive::GroupedProjection grouped_;
        const std::optional<Primitive::RawStore> raw_;
        const std::optional<InlineSum> bankSource_; ///< Present when the finished prefill tiles also go to the peer.
        const std::optional<InlineSum> sumSource_; ///< Present when this partial pushes its own columns to the peers.
        PeerPushBinding sum_{};
        TensorBase *const output_;
        PreparedPostProjection prepared_;
        StageBufferContract contract_;
        std::uint64_t signature_ = 14695981039346656037ull, generation_ = 0u;
        void *recordingStream_ = nullptr;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::vector<PostTensorLease> tensorLeases_;
        std::vector<PostWorkspaceLease> workLeases_;
        std::optional<Program> program_;
        std::optional<backend::AttentionOutputPartialBinding> preSum_;
        std::shared_ptr<const backend::split_output::FusedWoOutputCut> fusedCut_;
    };

    /** @brief Copy only original declarations; reusable preparation never runs any retired model arithmetic. */
    struct ExactVerifierPostWidth { int rows; std::optional<VerifierPostDecodeRows> decodeRows; };
    using PostRows = std::variant<AttentionIngressRows, ExactVerifierPostWidth>;

    class RetainedPackedPost final : public IComputeStage, public IWorkspaceConsumer, public ICUDANativeArrivalCaptureStage, public ICapturedCoResidentStage
    {
        using Program = std::variant<backend::PackedDecodePostAttentionProgram, backend::PackedPrefillPostAttentionProgram,
            backend::PackedDecodePostAttentionRowsProgram>;
        /** @brief Exists only if this region produces wo_b before its own HC write. */
        struct LocalAttentionProjection
        {
            Primitive::GroupedProjection grouped;
            PreparedPostProjection woB;
        };
        /** @brief Hosted-only canonical fold and CPU ticket declarations, admitted together. */
        struct OriginalHostedPublication
        {
            MoECanonicalRouteReduceStage::Params fold;
            MoEOverlayTicketPublishStage::Params dispatch;
            MoEOverlayTicketConsumeStage::Params acquire;
        };
    public:
        /** @brief Seal the original cut and preserve its external arena and prepared-weight contracts. */
        RetainedPackedPost(DeviceId device, PostRows rows, const ComputeGraph &graph,
            const OriginalPostAttentionCut &cut, std::optional<DSparkPrefillHCTapeBinding> tape,
            std::optional<GridVisitBinding> visit = {})
            : IComputeStage(device), rows_(std::move(rows)), visit_(std::move(visit)),
              localAttention_((cut.sum || verifier()) ? std::nullopt : std::optional{LocalAttentionProjection{
                  std::get<Primitive::GroupedProjection>(cut.grouped->getParams().operation),
                  originalPlainPostProjection(cut.output->getParams(), extent())}}),
              attention_(std::get<Primitive::HCWrite>(cut.attentionWrite->getParams().operation)),
              read_(std::get<Primitive::HCRead>(cut.ffnRead->getParams().operation)),
              terminal_(std::get<Primitive::HCWrite>(cut.ffnWrite->getParams().operation)),
              mix_(originalPlainPostProjection(cut.mix->getParams(), extent())),
              router_(cut.router->declaration()), shard_(cut.shard), mapped_(cut.mappedReduction != nullptr),
              expert_(cut.routed ? cut.routed->declaration() : MoEExpertComputeStage::Params{}),
              decodeRoutedFormat_((prefill() || groupedVerifier()) ? std::nullopt : std::optional{shard_ ? shard_->weightFormat() : originalPostRoutedFormat(expert_)}),
              shared_(cut.shared ? std::optional{cut.shared->declaration()} : std::nullopt),
              bankSource_(prefill() ? InlineSum::ofBank(cut.sum) : std::nullopt),
              ffnBankSource_(prefill() ? InlineSum::ofBank(cut.ffnSum) : std::nullopt),
              attentionSum_(prefill() || groupedVerifier() ? std::nullopt : InlineSum::of(cut.sum)),
              ffnSum_(prefill() || groupedVerifier() ? std::nullopt : InlineSum::of(cut.ffnSum)),
              hosted_(cut.service ? std::optional{OriginalHostedPublication{cut.fold->params(), cut.dispatch->params(), cut.acquire->params()}}
                                  : std::nullopt), tape_(std::move(tape))
        {
            const auto e = extent();
            verifyTapeDeclaration(cut, e);
            requirePost(!read_.head && read_.post && read_.comb && read_.gain && e.rows > 0 && read_.hidden > 0 &&
                read_.hc > 0 && read_.hc <= 4 && read_.hidden % 32 == 0 &&
                attention_.hidden == read_.hidden && terminal_.hidden == read_.hidden &&
                attention_.hc == read_.hc && terminal_.hc == read_.hc &&
                (shard_ || verifier() || (std::get<Primitive::GroupedProjection>(cut.grouped->getParams().operation).output.tensor == cut.output->getParams().A &&
                    attention_.block.tensor == cut.output->getParams().C &&
                    (!cut.sum || (!attention_.block.byteOffset && cut.output->getParams().c_buffer_id == attention_.block.buffer)))) &&
                cut.mix->getParams().A == read_.trunk.tensor && cut.mix->getParams().C == read_.mixes.tensor &&
                router_.device_id == device && router_.input == read_.output.tensor && router_.seq_len == e.rows &&
                router_.active_row_count_device == e.liveRows && router_.d_model == read_.hidden,
                "DeepSeek-V4 hosted post lost the original HC/router tensor and live-row lineage");
            const bool groupedVerifier = verifier() && e.rows > 1;
            if (mapped_)
                requirePost(shard_ && matchesMappedPostRouter(
                    verifier() ? MoEOverlayServicePhaseHint::GroupedVerifier
                        : prefill() ? MoEOverlayServicePhaseHint::Prefill : MoEOverlayServicePhaseHint::Decode,
                    e.rows, shard_->declaration(), router_),
                    "DeepSeek-V4 mapped post requires the original phase, row mode and grouped router publication");
            else
                // The F-shard service names one-row verification explicitly; the
                // whole-expert service treats that width as ordinary decode.
                requirePost(router_.force_decode_equivalent_verifier_prefill == (shard_ ? verifier() != nullptr : groupedVerifier) &&
                    router_.force_grouped_verifier_prefill_for_decode ==
                        (shard_ ? verifier() && e.rows == 1 : groupedVerifier),
                    "DeepSeek-V4 local post requires the original verifier router mode");
            requirePost(router_.scoring_function == MoERouterScoringPolicy::Function::SqrtSoftplus && router_.norm_topk_prob &&
                !router_.device_rebalance_route_apply && !router_.owned_rows,
                "DeepSeek-V4 hosted post requires the original ordinary sqrt-softplus router");
            // Static hosted serving also publishes a complete placement bank:
            // the former standalone GEMM descriptor mode says how that GEMM
            // read weights, not whether the original owner ledger has them.
            if (shard_)
            {
                const auto &p = shard_->declaration();
                const auto &attn = cut.sum->params();
                const auto &ffn = cut.ffnSum->params();
                const auto originalSum = [&](const auto &sum, FloatBinding block, NativeRowPayload payload) {
                    const bool packed = payload == NativeRowPayload::PackedBF16Sum;
                    return sum.tp_ctx && sum.tp_ctx->isLocal() && sum.tp_ctx->degree() > 1 &&
                        sum.tp_ctx->backend() == CollectiveBackendType::NCCL && sum.tensor == block.tensor &&
                        !block.byteOffset && sum.tensor_buffer_id == block.buffer && sum.precision == (packed ? "bf16" : "fp32") &&
                        (!packed || sum.arithmetic_policy == TPAllreduceArithmeticPolicy::NativeCollective) &&
                        sum.count == static_cast<std::size_t>(e.rows) * read_.hidden && !sum.request_rows &&
                        ((prefill() || e.liveRows) ? (sum.live_rows && sum.live_rows->payload() == payload && p.live_rows &&
                            sum.live_rows->rows().captureIdentity() == p.live_rows->captureIdentity() &&
                            sum.live_rows->elementsPerRow() == static_cast<std::size_t>(read_.hidden)) : !sum.live_rows);
                };
                const bool originalRows = prefill()
                    ? p.phase == MoEOverlayServicePhaseHint::Prefill && p.live_rows &&
                        p.live_rows->captureIdentity() == prefill()->rows.captureIdentity()
                    : verifier() ? (p.phase == MoEOverlayServicePhaseHint::GroupedVerifier &&
                        (e.liveRows ? (p.live_rows && p.live_rows->captureIdentity() == DeviceRowRange::deviceCounted(e.rows, e.liveRows).captureIdentity())
                                    : !p.live_rows))
                    : p.phase == MoEOverlayServicePhaseHint::Decode && !p.live_rows && e.rows == 1;
                requirePost(originalRows && !hosted_ &&
                    p.hidden.tensor == router_.input && p.routing_indices.tensor == router_.output_indices &&
                    p.routing_weights.tensor == router_.output_weights && p.runtime == router_.moe_runtime_table &&
                    p.rows == e.rows && p.top_k == router_.top_k &&
                    (mapped_ ? (!p.ungated_shared_fold && shared_ && p.route_partials.tensor &&
                        cut.mappedReduction->params().route_participant_id == attn.sideband_device_index &&
                        (!prefill() || !prefill()->bf16Trunk)) :
                        (p.ungated_shared_fold && p.ungated_shared_fold->combined.tensor == terminal_.block.tensor)) &&
                    attn.tp_ctx == ffn.tp_ctx && attn.sideband_device_index == ffn.sideband_device_index &&
                    originalSum(attn, attention_.block, prefill() && prefill()->bf16AttentionBlock
                        ? NativeRowPayload::PackedBF16Sum : NativeRowPayload::Tensor) &&
                    originalSum(ffn, mapped_ ? FloatBinding{*shared_->output, shared_->output_buffer_id} : terminal_.block,
                        prefill() && prefill()->bf16Trunk && !prefill()->terminalTrunk
                        ? NativeRowPayload::PackedBF16Sum : NativeRowPayload::Tensor),
                    "DeepSeek-V4 resident F shard requires both original counted sum payloads");
            }
            else requirePost(expert_.input == router_.input && expert_.routing_indices == router_.output_indices &&
                expert_.routing_weights == router_.output_weights && expert_.seq_len == e.rows &&
                expert_.active_row_count_device == e.liveRows &&
                expert_.moe_runtime_table && expert_.runtime_decode_has_explicit_owner_metadata &&
                expert_.weight_descriptor_source != MoEDecodeDescriptorSource::IntermediateShardRuntimePlacementTable &&
                expert_.routed_assignment_policy == RoutedExpertAssignmentPolicy::StaticOwner &&
                !expert_.prefill_llep_tp_ctx && expert_.participant_count == 1 &&
                expert_.routed_row_execution_policy == (hosted_ ? RoutedOwner::ParticipantAssigned : RoutedOwner::FullyReplicatedLocal),
                "DeepSeek-V4 post requires one original complete-expert CUDA owner ledger");
            if (hosted_)
            {
                const auto &[fold, dispatch, acquire] = *hosted_;
                requirePost(fold.canonical_route_arithmetic == MoECanonicalRouteArithmeticPolicy::PreweightedContributionThenOrderedAdd &&
                    fold.canonical_route_layout == MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots &&
                    fold.reduction_role == MoECanonicalRouteReductionRole::RootOwner && !fold.node_local_route_exchange &&
                    !fold.gated_shared_residual && fold.canonical_route_contributions == expert_.canonical_route_contributions &&
                    fold.canonical_route_contributions == acquire.output && fold.seq_len == e.rows && fold.d_model == read_.hidden &&
                    fold.top_k == router_.top_k && dispatch.hidden == router_.input && dispatch.routing_indices == router_.output_indices &&
                    dispatch.routing_weights == router_.output_weights && dispatch.active_row_count_device == e.liveRows &&
                    dispatch.retained_hosted_dispatch && !acquire.output_fixed_point_int32_bits,
                    "DeepSeek-V4 hosted post requires one original FP32 canonical bank and complete resident endpoints");
            }
            else requirePost(!cut.fold && !cut.dispatch && !cut.acquire && !expert_.canonical_route_contributions,
                "DeepSeek-V4 local post requires the original direct ordered fold without ticket or canonical mirror");
            if (shared_)
            {
                requirePost(shared_->output_role == (shard_ ? SharedExpertOutputRole::ParticipantLocalPartial
                                                            : SharedExpertOutputRole::CompleteContribution) &&
                    shared_->input == router_.input && shared_->seq_len == e.rows && shared_->d_model == read_.hidden &&
                    shared_->active_row_count_device == e.liveRows && (shard_ || cut.combine) &&
                    !shared_->force_decode_equivalent_verifier_prefill &&
                    shared_->force_grouped_verifier_prefill_for_decode == (verifier() && (shard_ || e.rows > 1)),
                    "DeepSeek-V4 post requires the original shared expert and publication scope");
                if (shard_)
                    requirePost(mapped_ ? cut.ffnSum->params().tensor == shared_->output :
                            shard_->declaration().ungated_shared_fold->shared.tensor == shared_->output,
                        "DeepSeek-V4 resident F shard lost its original shared partial");
                else
                {
                    const auto &c = cut.combine->declaration();
                    requirePost(c.input == shared_->output && c.residual == routedTensor() && c.output == terminal_.block.tensor,
                        "DeepSeek-V4 post cannot reorder the shared/routed FP32 sum");
                }
                sharedProjections_ = std::array{
                    PreparedPostProjection{shared_->gate_w, shared_->prepared_store, shared_->prepared_ref_gate, shared_->intermediate, shared_->d_model},
                    PreparedPostProjection{shared_->up_w, shared_->prepared_store, shared_->prepared_ref_up, shared_->intermediate, shared_->d_model},
                    PreparedPostProjection{shared_->down_w, shared_->prepared_store, shared_->prepared_ref_down, shared_->d_model, shared_->intermediate}};
            }
            else if (cut.combine)
            {
                const auto &c = cut.combine->declaration();
                requirePost(c.input == routedTensor() && !c.residual && c.output == terminal_.block.tensor,
                    "DeepSeek-V4 post requires the original plain routed-result publication");
            }
            else requirePost(routedTensor() == terminal_.block.tensor, "DeepSeek-V4 post lost its original FFN write input");

            const auto densePack = [&](const PreparedPostProjection &p) {
                requirePost(p.tensor, "DeepSeek-V4 post projection has no original weight encoding");
                return isPostFloating(p.tensor->native_type()) ? 0 : p.k;
            };
            auto packWidth = std::max(localAttention_ ? densePack(localAttention_->woB) : 0, densePack(mix_));
            // Decode shares its routed and shared packed operands through the
            // MoE banks below; only dense-shared prefill uses the dense bank.
            if ((prefill() || verifier()) && shared_)
                for (const auto &p : sharedProjections_) packWidth = std::max(packWidth, densePack(p));
            requirements_ = ResidentPostWorkspaceGeometry{e.rows, read_.hidden, routedIntermediate(),
                router_.num_experts, router_.top_k, packWidth}.declare();
            if (prefill() && shard_ && selectsRoundedPost(device))
            {
                requirePost(shared_.has_value(), "DeepSeek-V4 counted Hopper TP post requires shared geometry");
                auto bank = countedRoundedPostBank(e.rows, read_.hidden);
                postRoundedBytes_ = bank.size_bytes;
                if (requiresGroupedRoutedPrefillWorkspace(prefill()->routedArithmetic))
                {
                    requirements_.buffers.push_back(countedGroupedPostBank(kPrefillRoutedActivationBank,
                        e.rows, router_.top_k, read_.hidden));
                    auto middle = countedGroupedPostBank(kPrefillRoutedMiddleBank, e.rows, router_.top_k, routedIntermediate());
                    const auto *const up = requirements_.find(MoEWorkspaceBuffers::PREFILL_UP);
                    requirePost(up && up->size_bytes >= middle.size_bytes,
                        "DeepSeek-V4 grouped BF16 middle requires its admitted canonical Up plane");
                    requirements_.buffers.push_back(std::move(middle));
                }
                requirements_.buffers.push_back(std::move(bank));
            }

            if (declaresFlow()) requirements_.buffers.push_back(decodeFlowDescriptor<decode_flow::PostAttentionBank>(kPostAttentionFlowBank));
            if (const auto *rows = decodeRows())
            {
                requirePost(flowShape() && rows->root && rows->root->home_device() == device && static_cast<unsigned>(e.rows) <= serving_step::kMaxBodyRows &&
                    rows->scratchOffset + rows->scratchBytes <= rows->root->size_bytes() &&
                    rows->banksOffset + rows->banksBytes <= rows->root->size_bytes() &&
                    rows->scratchBytes >= static_cast<std::size_t>(e.rows) * decode_flow::kPostRowScratchBytes &&
                    rows->banksBytes >= (static_cast<std::size_t>(e.rows) + 1u) * sizeof(decode_flow::PostAttentionBank),
                    "DeepSeek-V4 verifier rows as decode rows need the dataflow shape of the layer and their admitted memory");
                if (static_cast<unsigned>(e.rows) >= backend::PackedDecodePostAttentionRowsProgram::kGroupedMinRows || rows->liveRows != nullptr)
                {
                    servingWideTableName_ = "dsv4_post_wide_table_" + std::to_string(e.rows) + "_" + cut.terminal.name();
                    requirements_.buffers.push_back({servingWideTableName_,
                        static_cast<std::size_t>(e.rows) * 2048u, 256u, true, WorkspaceExecutionRegime::Any,
                        WorkspaceContentLifetime::SerialGraphFamily});
                    requirements_.buffers.push_back({"dsv4_post_grouped_scratch",
                        backend::PackedDecodePostAttentionRowsProgram::groupedScratchBytes(static_cast<unsigned>(e.rows)), 256u, true,
                        WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily});
                }
            }

            GraphArenaDependencyTracker external;
            for (const auto &name : cut.local)
            {
                const auto &stage = *graph.getNode(name.name())->stage;
                const auto original = stage.bufferContract();
                for (const auto &view : external.observeStage(original)) contract_.inputs.push_back(view);
                appendResidentPostWrites(contract_, original);
                contract_.weight_tensors.insert(contract_.weight_tensors.end(), original.weight_tensors.begin(), original.weight_tensors.end());
                contract_.prepared_weights.insert(contract_.prepared_weights.end(), original.prepared_weights.begin(), original.prepared_weights.end());
                // Keep original arena and prepared-weight roots, not workspaces
                // of retired launchers. In particular no resident tensor is fed
                // through a standalone cuBLAS/mapped-output redirect.
                signatures_.push_back(stage.graphCaptureVariantSignature());
                flops_ += stage.estimatedFlops();
            }
            if (visit_)
            {
                requirePost(cut.shard && !verifier(), "DeepSeek-V4 grid observation requires a dense TP post region");
                contract_.addPreallocatedInOut(BufferId::MTP_GENERATION_CONTROL, "INT32");
            }
            if (tape_) contract_.addPreallocatedOutput(tape_->root.buffer, "FP32");
            // The rows keep their argument images, scratch and banks in the verifier's root.
            if (decodeRows()) contract_.addPreallocatedInOut(BufferId::DSPARK_VERIFY_DECODE_ROWS, "INT32");
            // Needed by the original dense and grouped operators. Construct
            // no extra descriptor arrays, named scratch or private memory pool.
            if (shard_)
            {
                const auto &route = shard_->declaration().route_partials;
                if (route.tensor && !mapped_)
                    std::erase_if(contract_.outputs, [&](const auto &output) { return output.id == route.id; });
            }
            else if (prefill() || verifier()) preparation_ = std::make_unique<MoEExpertComputeStage>(expert_);
            requirePost(!router_.decode_histogram,
                "DeepSeek-V4 native CUDA post cannot replace a host router histogram publisher");
            if (hosted_)
            {
                canonicalIn_ = std::make_unique<MoEOverlayTicketConsumeStage>(hosted_->acquire);
                outbound_ = std::make_unique<MoEOverlayTicketPublishStage>(hosted_->dispatch);
            }
        }

        /** @return Attribute this entire compute region to the actual CUDA post phase, not packet transport. */
        ComputeStageType type() const override { return ComputeStageType::MOE_EXPERT_FFN; }
        /** @return Stable native role name for profile attribution. */
        std::string name() const override { return "deepseek4_resident_post_attention"; }
        /** @return Same original local phase estimates, distinct from measured useful work. */
        size_t estimatedFlops() const override { return flops_; }
        /** @return Surviving original observation banks; no aliased attn_proj is mislabeled as wo_b after FFN. */
        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo out;
            const auto m = static_cast<std::size_t>(extent().rows);
            const auto append = [&](const char *name, FloatBinding v, std::size_t columns) {
                const auto *const base = static_cast<const std::byte *>(v.tensor->raw_data());
                out.outputs.push_back({.name = name, .data = base ? base + v.byteOffset : nullptr,
                    .rows = m, .cols = columns, .dtype = "FP32", .element_size = sizeof(float),
                    .tensor = v.tensor, .tensor_byte_offset = v.byteOffset});
            };
            if (localAttention_)
            {
                const auto &grouped = localAttention_->grouped;
                append("wo_a", grouped.output, static_cast<std::size_t>(grouped.groups) * grouped.rank);
            }
            append("ffn_normalized", read_.output, read_.hidden);
            append("ffn_route_ids", {*router_.output_indices, router_.output_indices_buffer_id}, router_.top_k);
            append("ffn_route_weights", {*router_.output_weights, router_.output_weights_buffer_id}, router_.top_k);
            if (mapped_)
            {
                append("ffn_raw_fragments", mappedSlots(), static_cast<std::size_t>(router_.top_k) * read_.hidden);
                append("ffn_shared_partial", {*shared_->output, shared_->output_buffer_id}, read_.hidden);
            }
            else append(shard_ ? "ffn_local_partial" : "ffn_output", terminal_.block, terminal_.hidden);
            if (!shard_) append("output", terminal_.output, static_cast<std::size_t>(terminal_.hc) * terminal_.hidden);
            return out;
        }
        /** @return Exact original capture/replay preparation, including arming each outbound ticket sequence. */
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        { return hosted_ ? GraphLaunchPreparationPolicy::CaptureAndReplay : GraphLaunchPreparationPolicy::CaptureOnly; }
        /** @return Exactly one mutable compute handle on a counted prefill parent, no decode handle. */
        std::size_t cudaLiveArrivalSites() const noexcept override
        { return postCUDAArrivalSites(prefill() ? CUDAArrivalPhase::CountedPrefill : CUDAArrivalPhase::FixedDecodePosition); }
        /** @return Only this participant's native backend can record the program. */
        bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
        /** @return All native operands can be bound cold from the admitted arena. */
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        /** @return No temporary model computation is needed to bind this stage. */
        bool supportsLazyPrefillGraphCapturePreflight() const override { return prefill() != nullptr; }
        /** @return Captured prefill consumes the only original live prefix. */
        bool supportsPaddedPrefillRealLengthContract() const override { return prefill() != nullptr; }
        /** @return All counted publications use the original device frontier. */
        bool supportsPaddedPrefillGraphCapturePreflight() const override { return prefill() != nullptr; }
        /** @return Capture is only legal after exact native binding. */
        bool isGraphCapturable() const override { return program_.has_value(); }
        /** @return Original physical access frontier, without converting internal reads to false producer dependencies. */
        StageBufferContract bufferContract() const override { return contract_; }
        /** @return Existing original workspace requirements; no new GPU allocator. */
        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override { return requirements_; }
        /** @return The original workspace owner, never a private shadow. */
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        /** @return All cold preparation uses the authoritative manager. */
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        /** @brief Bind before capture; rebinding an executable's storage is fatal. */
        void bindWorkspace(DeviceWorkspaceManager *w) override
        {
            requirePost(!program_ || w == workspace_, "DeepSeek-V4 native post cannot rebind captured workspace");
            workspace_ = w;
            if (preparation_) preparation_->bindWorkspace(w);
        }
        /** @brief Workspaces may retire only after the native program has been invalidated. */
        void unbindWorkspace() override { bindWorkspace(nullptr); }
        /** @return Original prepared source identity remains authoritative before graph construction proceeds. */
        bool validatePreparedWeights(std::string *error) const override
        {
            const bool valid = (!localAttention_ || localAttention_->woB.valid()) && mix_.valid() && (!shared_ || std::all_of(sharedProjections_.begin(),
                sharedProjections_.end(), [&](const auto &p) {
                    if (p.valid()) return true;
                    if (groupedVerifier() || !p.store || !p.ref || !p.tensor || p.n <= 0 || p.k <= 0) return false;
                    const auto view = p.store->binding(*p.ref);
                    return view && view->immutable && view->tensor == p.tensor && p.store->sharedFP8Lifetime(*p.ref);
                }));
            if (!valid && error) *error = "DeepSeek-V4 post lost an original prepared projection";
            return valid;
        }

        /** @brief Before capture bind original operands; before every replay arm only the existing mapped ticket. */
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            requirePost(ctx && ctx->deviceId() == device() && workspace_ && workspace_->device() == device() &&
                reinterpret_cast<std::uintptr_t>(stream) > 2u && !isGraphCaptureActive(),
                "DeepSeek-V4 native post needs its original CUDA context, workspace and explicit cold stream");
            if (!program_)
            {
                generation_ = workspace_->id();
                recordingStream_ = stream;
                bindNativeProgram(*ctx, stream);
            }
            verify(stream);
            if (outbound_)
                requirePost(outbound_->prepareGraphLaunch(ctx, stream), "DeepSeek-V4 post cannot arm the original CUDA-to-CPU ticket");
            return true;
        }

        /** @brief Record one post compute node and, for counted prefill, its bounded device selector. */
        bool execute(IDeviceContext *ctx) override
        {
            requirePost(ctx && ctx->deviceId() == device() && isGraphCaptureActive(),
                "DeepSeek-V4 native packed post cannot execute outside its retained capture");
            const auto execution = gpuExecution();
            verify(execution.nativeStream());
            if (visit_)
            {
                execution.requirePreparedInput(visit_->owner());
                execution.requirePreparedOutput(visit_->owner());
            }
            if (localDemand()) expert_.moe_runtime_table->recordDecodeHistogramProducerStream(execution.nativeStream());
            if (const auto *p = prefill(); p && p->denseGrid)
                p->denseGrid->record(backend::DenseTPPrefillGridControl::Role::Post, execution.nativeStream(), generation_);
            else
                std::visit([&](const auto &p) { p.record(execution.nativeStream(), generation_); }, *program_);
            if (visit_) execution.publish(visit_->owner());
            for (auto *p : outputs_) execution.publish(p);
            return true;
        }

        /** @brief Preserve original boundary addresses and arithmetic policy identity. */
        std::uint64_t graphCaptureVariantSignature() const override
        {
            if (program_) verify(recordingStream_);
            std::uint64_t h = 14695981039346656037ull;
            if (visit_) h = (h ^ visit_->captureIdentity()) * 1099511628211ull;
            if (attentionSum_) h = (h ^ 1u ^ reinterpret_cast<std::uintptr_t>(boundAttentionSum_.endpoints)) * 1099511628211ull;
            if (ffnSum_) h = (h ^ 2u ^ reinterpret_cast<std::uintptr_t>(boundFFNSum_.endpoints)) * 1099511628211ull;
            for (const auto sig : signatures_) h = (h ^ sig) * 1099511628211ull;
            if (mapped_) h = (h ^ 0x4d41505045444631ull) * 1099511628211ull; // MAPPEDF1: canonical raw fragments
            for (const void *ptr : {static_cast<const void *>(router_.input), static_cast<const void *>(extent().liveRows),
                static_cast<const void *>(routedRuntime()),
                decodeRows() ? static_cast<const void *>(decodeRows()->liveRows) : nullptr,
                hosted_ ? static_cast<const void *>(hosted_->dispatch.ticket_storage.get()) : nullptr,
                hosted_ ? static_cast<const void *>(hosted_->acquire.canonical_route_ticket_storage.get()) : nullptr})
                h = (h ^ reinterpret_cast<std::uintptr_t>(ptr)) * 1099511628211ull;
            if (const auto fp8 = admittedSharedFP8Owner()) h = fp8->captureSignature(h);
            if (prefill() && !verifier())
                h = mixPrefillHCMixerIdentity(h, prefillHCMixerArithmetic(prefill()->routedArithmetic));
            if (decodeRoutedFormat_) h = (h ^ static_cast<std::uint64_t>(*decodeRoutedFormat_)) * 1099511628211ull;
            if (declaresFlow() && workspace_)
            {
                h = (h ^ workspace_->id()) * 1099511628211ull;
                h = (h ^ reinterpret_cast<std::uintptr_t>(workspace_->getBuffer(kPostAttentionFlowBank))) * 1099511628211ull;
            }
            h = (h ^ static_cast<std::uint64_t>(localAttention_.has_value())) * 1099511628211ull;
            if (postRoundedBytes_)
            {
                h = (h ^ postRoundedBytes_) * 1099511628211ull;
                h = (h ^ static_cast<uint8_t>(kCountedPostInlineArithmetic)) * 1099511628211ull;
                const auto family = prefill()->routedArithmetic;
                h = mixCountedRoutedPrefillArithmetic(h, family);
                if (workspace_)
                {
                    h = (h ^ workspace_->id()) * 1099511628211ull;
                    h = mixPrefillScratchAddress(h, workspace_->getBuffer(kPrefillPostRoundedBank));
                    if (requiresGroupedRoutedPrefillWorkspace(family))
                    {
                        h = (h ^ kGroupedBF16PostThreads) * 1099511628211ull;
                        h = (h ^ kGroupedBF16PostDynamicBytes) * 1099511628211ull;
                        h = mixPrefillScratchAddress(h, workspace_->getBuffer(kPrefillRoutedActivationBank));
                        h = mixPrefillScratchAddress(h, workspace_->getBuffer(kPrefillRoutedMiddleBank));
                    }
                }
            }
            if (const auto *p = prefill())
            {
                h = (h ^ p->bf16Trunk) * 1099511628211ull;
                h = (h ^ p->terminalTrunk) * 1099511628211ull;
                h = (h ^ p->bf16AttentionBlock) * 1099511628211ull;
                h = (h ^ reinterpret_cast<std::uintptr_t>(bankSum_.receive)) * 1099511628211ull;
                h = (h ^ reinterpret_cast<std::uintptr_t>(bankSum_.peer.endpoints)) * 1099511628211ull;
                h = (h ^ reinterpret_cast<std::uintptr_t>(ffnBankSum_.receive)) * 1099511628211ull;
                h = (h ^ reinterpret_cast<std::uintptr_t>(ffnBankSum_.peer.endpoints)) * 1099511628211ull;
                if (p->denseGrid)
                    h = (h ^ p->denseGrid->captureSignature(backend::DenseTPPrefillGridControl::Role::Post)) * 1099511628211ull;
            }
            if (tape_)
            {
                const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
                mix(static_cast<std::uint64_t>(tape_->root.buffer));
                mix(reinterpret_cast<std::uintptr_t>(tape_->root.tensor));
                mix(reinterpret_cast<std::uintptr_t>(tape_->root.tensor->gpu_data_ptr()));
                mix(tape_->window); mix(tape_->layers); mix(tape_->ordinal);
            }
            return (h ^ static_cast<std::uint64_t>(localDemand())) * 1099511628211ull;
        }
        /** @brief Retire every borrowed original physical range only after native execution retirement. */
        void invalidateKernelDynamicState() override
        {
            if (const auto *p = prefill(); p && p->denseGrid) p->denseGrid->retire(backend::DenseTPPrefillGridControl::Role::Post);
            program_.reset(); tensorLeases_.clear(); workLeases_.clear(); outputs_.clear();
            prefillWorkspace_.reset(); recordingStream_ = nullptr; generation_ = 0u;
            if (preparation_) preparation_->invalidateKernelDynamicState();
            if (shard_) shard_->invalidate();
        }
        /** @brief Request reset changes no original prepared address or live row source. */
        void resetSessionStatePreservingCapturedReplay() override {}
        /** @brief Cold preparation retains only immutable launch operands. */
        void resetSessionStatePreservingLazyInitialization() override {}

    private:
        /**
         * @return Whether the shape and the device of this layer admit the post-attention dataflow. Known before any storage exists, so it also
         *         decides about the workspace. The codebooks of the routed experts are checked when their descriptors are bound.
         */
        bool declaresFlow() const
        {
            using S = decode_flow::PostAttentionSchedule;
            return !prefill() && !verifier() && flowShape();
        }
        /** @return The same for the layer alone, whoever runs its rows: ordinary decode, or a verifier whose rows are decode rows. */
        bool flowShape() const
        {
            using S = decode_flow::PostAttentionSchedule;
            if (prefill() || groupedVerifier() || !shard_ || mapped_ || hosted_ || decodeRoutedFormat_ != DeviceMoEWeightFormat::NativeQuantised ||
                router_.num_experts != static_cast<int>(S::kExperts) || router_.top_k != static_cast<int>(S::kRoutes) || read_.hidden != 4096 ||
                read_.hc != 4 || routedIntermediate() != 1024 || !admittedSharedFP8Owner()) return false;
            const auto &hardware = cudaHardwareMetadata().at(device().ordinal);
            return hardware.sm_major == 9 && hardware.sm_minor == 0 && S::admits(decode_flow::kResidents * static_cast<unsigned>(hardware.sm_count));
        }
        /** @return Whether the dataflow can multiply every matrix of a published layer. */
        static bool admitsPostAttentionFlow(const DeviceMoELayerRuntime &layer)
        {
            const auto usable = [](const DeviceNativeQuantisedMatrixDesc &m) {
                return !m.valid() || backend::postAttentionFlowTakes(m);
            };
            for (const auto &bank : layer.banks)
                for (std::uint32_t e = 0; e < layer.expert_count; ++e)
                    if (!usable(bank.experts[e].gate) || !usable(bank.experts[e].up) || !usable(bank.experts[e].down)) return false;
            return layer.expert_count == decode_flow::PostAttentionSchedule::kExperts;
        }

        /** @return The immutable triplet selected by the same participant policy as the quote. */
        std::shared_ptr<const deepseek4::SharedFP8PreparedOwner> admittedSharedFP8Owner() const
        {
            if (!shared_ || groupedVerifier()) return {};
            const auto owner = [](const PreparedPostProjection &p) {
                return p.store && p.ref ? p.store->sharedFP8Lifetime(*p.ref) : nullptr;
            };
            const auto fp8 = owner(sharedProjections_[0]);
            requirePost(fp8 == owner(sharedProjections_[1]) && fp8 == owner(sharedProjections_[2]),
                "DeepSeek-V4 shared FP8 capture requires one immutable triplet owner");
            // Decode shares the immutable prepared triplet. Only counted prefill
            // also has a routed workspace decision to cross-check against it.
            if (const auto *p = prefill())
                requirePost(static_cast<bool>(fp8) == requiresGroupedRoutedPrefillWorkspace(p->routedArithmetic),
                    "DeepSeek-V4 shared FP8 prepared owner disagrees with participant admission");
            return fp8;
        }

        /** @return The original ordered routed result; never the canonical route scratch. */
        FloatBinding mappedSlots() const
        {
            const auto &slots = shard_->declaration().route_partials;
            return {dynamic_cast<TensorBase &>(*slots.tensor), slots.id};
        }
        TensorBase *routedTensor() const noexcept
        {
            if (shard_) return dynamic_cast<TensorBase *>(shard_->declaration().output.tensor);
            return hosted_ ? hosted_->fold.output : expert_.output;
        }
        /** @return Its original arena role, independent of the scheduling policy. */
        BufferId routedBuffer() const noexcept
        {
            if (shard_) return shard_->declaration().output.id;
            return hosted_ ? hosted_->fold.output_buffer_id : expert_.output_buffer_id;
        }
        /** @return Original routing bank and original local F, not a whole-expert reconstruction. */
        IMoERuntimeTable *routedRuntime() const noexcept
        { return shard_ ? shard_->declaration().runtime : expert_.moe_runtime_table; }
        int routedIntermediate() const noexcept
        { return shard_ ? shard_->localIntermediate() : expert_.expert_intermediate; }
        /** @return A device-only original demand writer, never an unused hosted duplicate. */
        bool localDemand() const noexcept { return !verifier() && !hosted_ && !shard_ && router_.collect_device_runtime_histogram; }
        /** @return The original device-counted prefix, never inferred from rows=1. */
        const ExactVerifierPostWidth *verifier() const { return std::get_if<ExactVerifierPostWidth>(&rows_); }
        /** @return The memory of a verifier whose rows run as decode rows, else null. */
        const VerifierPostDecodeRows *decodeRows() const
        {
            const auto *v = verifier();
            return v && v->decodeRows ? &*v->decodeRows : nullptr;
        }
        /** @return Whether this is a verifier that runs all rows through the grouped program with pending banks. */
        bool groupedVerifier() const { return verifier() && !decodeRows(); }
        const ExactPrefillIngressRows *prefill() const
        {
            const auto *ordinary = std::get_if<AttentionIngressRows>(&rows_);
            return ordinary ? std::get_if<ExactPrefillIngressRows>(ordinary) : nullptr;
        }
        /** @return Exact original CUDA row authority. */
        RowExtent extent() const
        {
            if (const auto *const p = prefill())
                return RowExtent{p->rows.physicalRows(), p->rows.captureIdentity().count};
            if (const auto *const v = verifier())
                return RowExtent{v->rows, v->decodeRows ? reinterpret_cast<const std::int32_t *>(v->decodeRows->liveRows) : nullptr};
            return RowExtent{1, nullptr};
        }

        /** @brief Authenticate local edge, lineage and root before replacing any original graph stage. */
        void verifyTapeDeclaration(const OriginalPostAttentionCut &cut, RowExtent e) const
        {
            if (!tape_) return;
            const auto &tape = *tape_;
            const auto &root = tape.root;
            const bool exactTape = verifier() && !e.liveRows && !tape.rows && e.rows <= tape.window;
            const bool countedTape = prefill() && !prefill()->denseGrid && e.liveRows && tape.rows &&
                *tape.rows == prefill()->rows.captureIdentity();
            requirePost((exactTape || countedTape) && e.rows > 0 && !cut.sum && !cut.shard && !cut.service &&
                tape.window > 0 && tape.ordinal >= 0 && tape.ordinal < tape.layers &&
                root.buffer == BufferId::DSPARK_CONTEXT_CAPTURE && root.tensor && root.byteOffset == 0 &&
                root.tensor->home_device() == device() && root.tensor->native_type() == TensorType::FP32 &&
                root.tensor->transferStorageOwner() == root.tensor && read_.hidden > 0 &&
                static_cast<std::size_t>(tape.layers) <= std::numeric_limits<std::size_t>::max() / read_.hidden / tape.window / sizeof(float),
                "DeepSeek-V4 native post tape requires an exact local row policy and dedicated arena root");
            const auto width = static_cast<std::size_t>(tape.layers) * read_.hidden;
            const auto sameHC = [](const auto &a, const auto &b) {
                return a.tensor == b.tensor && a.buffer == b.buffer && a.byteOffset == b.byteOffset;
            };
            requirePost(root.tensor->shape() == std::vector<std::size_t>{static_cast<std::size_t>(tape.window), width} &&
                root.tensor->size_bytes() == static_cast<std::size_t>(tape.window) * width * sizeof(float) &&
                sameHC(terminal_.trunk, terminal_.output) && root.tensor != terminal_.trunk.tensor,
                "DeepSeek-V4 native post tape must observe the original in-place HC write with exact retained stride");
        }

        /** @brief Bind only the physical prefix of the preallocated tape touched by this site's admitted geometry. */
        std::optional<backend::DSparkHCTape> bindTape()
        {
            if (!tape_) return std::nullopt;
            const int retained = std::min(extent().rows, tape_->window);
            const auto cells = static_cast<std::size_t>(retained) * tape_->layers * read_.hidden;
            return backend::DSparkHCTape{{f32(tape_->root, cells, true), cells}, retained, tape_->layers, tape_->ordinal};
        }

        /** @brief Retain original tensor storage once. No H2D, D2H or allocation is permitted here. */
        void *storage(const TensorBase *t, const char *role)
        {
            if (!t || !t->gpu_data_ptr())
                throw std::invalid_argument(std::string("DeepSeek-V4 post requires original CUDA storage for ") + role);
            if (std::none_of(tensorLeases_.begin(), tensorLeases_.end(), [&](const auto &l) { return l.source == t; }))
                tensorLeases_.push_back({t, TransferEngine::instance().retainCapturedDeviceStorage(*t, device(), t->size_bytes())});
            return const_cast<void *>(t->gpu_data_ptr());
        }
        /** @brief Typed original arena view, including legal subview offsets. */
        float *f32(FloatBinding v, std::size_t cells, bool output = false)
        {
            if (!v.tensor || v.tensor->native_type() != TensorType::FP32 || v.byteOffset > v.tensor->size_bytes() ||
                !cells || cells > (v.tensor->size_bytes() - v.byteOffset) / sizeof(float))
                throw std::invalid_argument(std::string("DeepSeek-V4 post has an invalid FP32 interval: ") + bufferIdName(v.buffer));
            if (output && std::find(outputs_.begin(), outputs_.end(), v.tensor) == outputs_.end()) outputs_.push_back(v.tensor);
            return reinterpret_cast<float *>(static_cast<std::byte *>(storage(v.tensor, bufferIdName(v.buffer))) + v.byteOffset);
        }
        /** @brief Identical original immutable FP32 accessory to the HC/router. */
        const float *frozenFP32(const TensorBase *t)
        {
            if (!t) return nullptr;
            requirePost(t->native_type() == TensorType::FP32, "DeepSeek-V4 post original accessory needs physical FP32");
            return static_cast<const float *>(storage(t, "FP32 weight accessory"));
        }
        /** @brief Borrow the original PMA-backed named scratch, with its exact generation. */
        template<class T> std::span<T> scratch(const char *name, std::size_t cells)
        {
            auto l = workspace_->retainBuffer(name, 0u, cells * sizeof(T));
            const auto v = std::span{static_cast<T *>(l->data()), cells};
            workLeases_.push_back({name, std::move(l)});
            return v;
        }
        /** @brief Materialize a native HC write from the same paired original reader. */
        HCWriteArgs writeArgs(const Primitive::HCWrite &w)
        {
            const auto m = static_cast<std::size_t>(extent().rows);
            return {extent(), w.hc, w.hidden, f32(w.block, m * w.hidden), f32(w.post, m * w.hc),
                f32(w.comb, m * w.hc * w.hc), f32(w.trunk, m * w.hc * w.hidden), f32(w.output, m * w.hc * w.hidden, true)};
        }
        /** @brief Check existing arena, workspace and prepared weights before each capture or replay. */
        void verify(void *stream) const
        {
            if (visit_) (void)visit_->native(device(), prefill() ? GridPhase::Prefill : GridPhase::Decode);
            if (attentionSum_) attentionSum_->verify(device(), boundAttentionSum_);
            if (bankSource_ && bankSum_.active()) bankSource_->verify(device(), bankSum_.peer);
            if (ffnBankSource_ && ffnBankSum_.active()) ffnBankSource_->verify(device(), ffnBankSum_.peer);
            if (ffnSum_) ffnSum_->verify(device(), boundFFNSum_);
            requirePost(program_ && stream && stream == recordingStream_ && workspace_ && workspace_->id() == generation_ &&
                mix_.store->gemmKernel(*mix_.ref) == mix_.engine,
                "DeepSeek-V4 native post capture identity changed");
            if (localAttention_)
            {
                const auto &p = localAttention_->woB;
                requirePost(p.store->gemmKernel(*p.ref) == p.engine, "DeepSeek-V4 wo_b identity changed");
            }
            if (shared_)
                for (const auto &p : sharedProjections_)
                    requirePost(p.fp8Owner ? p.store->sharedFP8Lifetime(*p.ref) == p.fp8Owner :
                        p.store->gemmKernel(*p.ref) == p.engine, "DeepSeek-V4 native shared expert identity changed");
            if (shard_) shard_->validatePreparedStorage();
            for (const auto &l : tensorLeases_)
                TransferEngine::instance().requireCapturedDeviceStorage(*l.lease, *l.source, device(), l.source->size_bytes());
            for (const auto &l : workLeases_)
                requirePost(l.lease->data() == workspace_->getBuffer(l.name), "DeepSeek-V4 native post lost an original named workspace root");
        }
        /** @brief Resolve typed physical bindings and seal exactly one native program for the original phase. */
        void bindNativeProgram(IDeviceContext &ctx, void *stream);

        const PostRows rows_;
        const std::optional<GridVisitBinding> visit_;
        std::optional<LocalAttentionProjection> localAttention_;
        const Primitive::HCWrite attention_;
        const Primitive::HCRead read_;
        const Primitive::HCWrite terminal_;
        PreparedPostProjection mix_;
        const MoERoutingStage::Params router_;
        const std::shared_ptr<ICUDAMoEResidentShardSource> shard_;
        const bool mapped_; ///< External shared sum and route-slot fold, never a local combined publication.
        const MoEExpertComputeStage::Params expert_;
        const std::optional<DeviceMoEWeightFormat> decodeRoutedFormat_; ///< Original immutable compute format, not a live residency mirror.
        const std::optional<SharedExpertFFNStage::Params> shared_;
        const std::optional<InlineSum> bankSource_; ///< Present when this prefill kernel adds the peer's attention partial.
        const std::optional<InlineSum> ffnBankSource_; ///< Present when its packed FFN partial also goes to the peer.
        PeerPushBankBinding bankSum_{}, ffnBankSum_{};
        const std::optional<InlineSum> attentionSum_, ffnSum_; ///< Present when this kernel transports the adjacent sums.
        PeerPushBinding boundAttentionSum_{}, boundFFNSum_{};
        const std::optional<OriginalHostedPublication> hosted_;
        const std::optional<DSparkPrefillHCTapeBinding> tape_; ///< Same retained arena/window across every replay.
        std::array<PreparedPostProjection, 3> sharedProjections_{};
        WorkspaceRequirements requirements_;
        std::size_t postRoundedBytes_ = 0;
        StageBufferContract contract_;
        std::vector<std::uint64_t> signatures_;
        size_t flops_ = 0u;
        std::unique_ptr<MoEExpertComputeStage> preparation_;
        std::unique_ptr<MoEOverlayTicketPublishStage> outbound_;
        std::unique_ptr<MoEOverlayTicketConsumeStage> canonicalIn_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::uint64_t generation_ = 0u;
        void *recordingStream_ = nullptr;
        std::vector<PostTensorLease> tensorLeases_;
        std::vector<PostWorkspaceLease> workLeases_;
        std::vector<TensorBase *> outputs_;
        std::optional<ResidentExpertPrefillWorkspace> prefillWorkspace_;
        std::optional<Program> program_;
        std::string servingWideTableName_; ///< Per-(rows, layer) immutable table name for 9..32-row wide RowsFlow.
    };

    void RetainedPackedPost::bindNativeProgram(IDeviceContext &ctx, void *stream)
    {
        constexpr auto Quant = GemmWorkspaceBuffers::QUANT_A;
        constexpr auto Scales = GemmWorkspaceBuffers::SCALES_A_BLOCKWISE;
        const auto e = extent();
        const auto m = static_cast<std::size_t>(e.rows);
        const auto width = static_cast<std::size_t>(read_.hidden);
        const auto routeCells = m * router_.top_k;
        requirePost(::llaminar2::cuda::prepareNativeIQGridTablesCUDA(device().ordinal),
            "DeepSeek-V4 native post lost its original device IQ grid tables");
        const auto mix = mix_.bind();
        auto *const mixOutput = f32(read_.mixes, m * mix_.n, true);
        const auto aHC = writeArgs(attention_);
        const auto finalHC = shard_ ? HCWriteArgs{.hidden = read_.hidden} : writeArgs(terminal_);
        auto localOutput = [&]() -> std::optional<backend::DecodeOutputBinding> {
            if (!localAttention_) return std::nullopt;
            const auto &a = localAttention_->grouped;
            const auto low = f32(a.output, m * a.groups * a.rank, true);
            auto *const output = f32(attention_.block, m * width, true);
            const auto grouped = GroupedProjectionArgs{e, a.groups, a.rank, a.groupWidth,
                postGroupedFormat(a.weight.tensor->native_type()), storage(a.weight.tensor, "wo_a weights"),
                f32(a.input, m * a.groups * a.groupWidth), low};
            return backend::DecodeOutputBinding{grouped, localAttention_->woB.bind(), output, aHC, {}, {}};
        }();
        const HCReadArgs read{.extent = e, .hc = read_.hc, .hidden = read_.hidden, .head = false,
            .normEps = read_.normEps, .hcEps = read_.hcEps, .sinkhornIters = read_.sinkhornIters,
            .trunk = f32(read_.trunk, m * width * read_.hc), .mixes = mixOutput, .scale = frozenFP32(read_.scale.tensor),
            .base = frozenFP32(read_.base.tensor), .gain = frozenFP32(read_.gain->tensor), .outputEps = read_.outputEps,
            .mixed = read_.mixed ? f32(*read_.mixed, m * width, true) : nullptr,
            .output = f32(read_.output, m * width, true), .post = f32(*read_.post, m * read_.hc, true),
            .comb = f32(*read_.comb, m * read_.hc * read_.hc, true)};
        requirePost(router_.gate_weights && router_.gate_weights->numel() == width * router_.num_experts,
            "DeepSeek-V4 retained post router has missing or incompatible gate geometry");
        if (router_.gate_weights->native_type() != TensorType::BF16)
            throw std::invalid_argument("DeepSeek-V4 retained post requires a native BF16 router gate; observed type " +
                std::to_string(static_cast<int>(router_.gate_weights->native_type())));
        requirePost(router_.output_indices && router_.output_weights,
            "DeepSeek-V4 retained post router lost its output roots");
        requirePost(!router_.scoring_hash_table || router_.scoring_hash_table->native_type() == TensorType::INT32,
            "DeepSeek-V4 retained post router requires a native INT32 hash table");
        const auto route = backend::PrefillBF16RouterBinding{
            .gate = {static_cast<const std::uint16_t *>(storage(router_.gate_weights, "router BF16 gate")), width * router_.num_experts},
            .experts = router_.num_experts, .topK = router_.top_k, .selectionBias = frozenFP32(router_.scoring_selection_bias),
            .hashTable = router_.scoring_hash_table ? static_cast<const std::int32_t *>(storage(router_.scoring_hash_table, "router token hash table")) : nullptr,
            .tokenIDs = router_.scoring_token_ids,
            .hashVocabulary = router_.scoring_hash_table ? static_cast<int>(router_.scoring_hash_table->shape().at(0)) : 0,
            .imageBias = frozenFP32(router_.scoring_image_bias), .imageBase = router_.scoring_image_sentinel_base,
            .imageCount = router_.scoring_image_sentinel_count, .routeScale = router_.scoring_route_scale,
            .logits = scratch<float>(MoEWorkspaceBuffers::ROUTE_LOGITS, m * router_.num_experts),
            .ids = {f32({*router_.output_indices, router_.output_indices_buffer_id}, routeCells, true), routeCells},
            .weights = {f32({*router_.output_weights, router_.output_weights_buffer_id}, routeCells, true), routeCells}};
        const auto canonical = [&]() -> std::span<float> {
            if (mapped_) return {f32(mappedSlots(), routeCells * width, true), routeCells * width};
            if (!hosted_) return {};
            return {f32({*hosted_->fold.canonical_route_contributions,
                hosted_->fold.canonical_route_contributions_buffer_id}, routeCells * width, true), routeCells * width};
        }();
        const auto routed = mapped_ ? std::span<float>{} : std::span{f32({*routedTensor(), routedBuffer()}, m * width, true), m * width};
        const auto combined = mapped_ ? std::span<float>{} : std::span{f32(terminal_.block, m * width, true), m * width};
        backend::PrefillPostAttentionBoundary endpoints = hosted_
            ? backend::PrefillPostAttentionBoundary{backend::ColocatedCPUPostAttention{
                outbound_->boundNativeHostedDispatch(), canonicalIn_->boundCanonicalRouteTicket()}}
            : backend::PrefillPostAttentionBoundary{backend::DeviceOnlyPostAttention{mapped_
                ? backend::NativePrefillLocalOwnership::MappedIntermediateShard
                : shard_ ? backend::NativePrefillLocalOwnership::LocalIntermediateShard
                : backend::NativePrefillLocalOwnership::CompleteReplica}};
        auto *const table = dynamic_cast<DeviceMoERuntimeTable *>(routedRuntime());
        const auto layer = shard_ ? shard_->layerIndex() : expert_.layer_idx;
        requirePost(table && table->deviceId() == device() && table->containsModelLayer(layer) &&
            table->movableProjections() == (shard_ ? DeviceMoEProjectionSet::IntermediateShard : DeviceMoEProjectionSet::CompleteExpert),
            "DeepSeek-V4 native post lost its original runtime authority");
        auto *const runtime = table->deviceLayerState(layer);
        const auto &published = table->hostLayerState(layer);
        requirePost(runtime && !table->decodeRuntimePublicationRequired(layer) &&
            (shard_ || (published.participant_id == static_cast<unsigned>(expert_.my_socket_id) &&
                        published.participant_count == static_cast<unsigned>(expert_.participant_count))) &&
            published.expert_count == static_cast<unsigned>(router_.num_experts) &&
            published.top_k == static_cast<unsigned>(router_.top_k) && published.intermediate_shard.enabled() == bool(shard_),
            "DeepSeek-V4 native post requires the published expert bank of its original owner");
        // For HostResident ExpertOverlay the original CPU dispatch ticket
        // alone publishes the executed-route history for Off/Observe/Dynamic.
        // Its CPU service is retained by the graph cut; a second device
        // histogram would have no consumer and must not be added here.
        if (localDemand()) table->prepareDecodeHistogramProducerStream(stream);
        const auto usesPack = [](const backend::DecodeProjectionWeights &w) {
            return std::holds_alternative<backend::NativeDecodeProjection>(w);
        };
        const auto code = [&](std::size_t cells) { return scratch<std::int8_t>(Quant, cells); };
        const auto scale = [&](std::size_t cells) { return scratch<float>(Scales, cells / 32u); };
        const auto sharedOutput = [&] {
            requirePost(shared_ && shared_->output, "DeepSeek-V4 post lost original complete shared output");
            return f32({*shared_->output, shared_->output_buffer_id}, m * width, true);
        };
        const auto outputPack = localOutput && usesPack(localOutput->outputWeights) ? m * localAttention_->woB.k : 0u;
        const auto mixCells = m * mix_.k;
        const auto source = [&](std::size_t packed) -> backend::AttentionHCSource {
            const auto codes = packed ? code(packed) : std::span<std::int8_t>{};
            const auto scales = packed ? scale(packed) : std::span<float>{};
            if (!localOutput)
            {
                if (attentionSum_) boundAttentionSum_ = attentionSum_->bind(device());
                return backend::ReducedAttentionHCBinding{aHC, codes, scales, boundAttentionSum_};
            }
            localOutput->codes = codes;
            localOutput->scales = scales;
            return *localOutput;
        };
        if (prefill() || groupedVerifier())
        {
            const auto *p = prefill();
            prefillWorkspace_ = verifier() && shard_ ? shard_->prepareResidentVerifier(*workspace_, stream)
                : verifier() ? preparation_->prepareOriginalResidentVerifierOperands(e.rows, ctx, stream)
                : shard_ ? shard_->prepareResident(*workspace_, stream)
                                       : preparation_->prepareOriginalResidentPrefillOperands(p->rows, ctx, stream);
            const auto &w = *prefillWorkspace_;
            std::optional<backend::DenseSharedPrefillBinding> shared;
            std::optional<std::variant<backend::GroupedVerifierSharedBinding, backend::FloatingVerifierSharedBinding>> exactShared;
            if (shared_ && verifier())
            {
                using Policy = CUDAMoEBatchInvariantPolicy;
                const auto k32 = m * shared_->intermediate;
                const std::array weights{sharedProjections_[0].bind(), sharedProjections_[1].bind(), sharedProjections_[2].bind()};
                if (const auto *gate = std::get_if<backend::FloatingDecodeProjection>(&weights[0]))
                {
                    // Serial decode evaluates a floating shared expert on FP32 activations; every verifier row must too.
                    requirePost(shared_->gate_scratch != nullptr, "DeepSeek-V4 verifier post lost its shared SwiGLU rows");
                    const auto matrix = [&](const backend::DecodeProjectionWeights &w) {
                        const auto *p = std::get_if<backend::FloatingDecodeProjection>(&w);
                        requirePost(p && p->encoding == gate->encoding, "DeepSeek-V4 verifier shared expert mixes weight formats");
                        return DeviceMoEFloatingMatrixDesc{p->weights, p->columns, p->reduction};
                    };
                    using E = backend::FloatingDecodeProjection::Encoding;
                    exactShared.emplace(backend::FloatingVerifierSharedBinding{matrix(weights[0]), matrix(weights[1]), matrix(weights[2]),
                        gate->encoding == E::FP32 ? DeviceMoEWeightFormat::FP32 : gate->encoding == E::FP16 ? DeviceMoEWeightFormat::FP16
                            : DeviceMoEWeightFormat::BF16, shared_->swiglu_activation,
                        std::span<float>{f32({*shared_->gate_scratch, shared_->gate_scratch_buffer_id}, k32, true), k32},
                        std::span<float>{sharedOutput(), m * width}});
                }
                else
                {
                    const auto native = [&](const backend::DecodeProjectionWeights &w) {
                        const auto *descriptor = std::get_if<backend::NativeDecodeProjection>(&w);
                        requirePost(descriptor, "DeepSeek-V4 verifier shared expert mixes weight formats");
                        return descriptor->weights;
                    };
                    exactShared.emplace(backend::GroupedVerifierSharedBinding{native(weights[0]), native(weights[1]), native(weights[2]),
                        Policy::gate_up_k_partitions, Policy::down_k_partitions, shared_->swiglu_activation, code(k32), scale(k32),
                        std::span<float>{sharedOutput(), m * width}});
                }
            }
            else if (shared_)
            {
                requirePost(shared_->gate_scratch && shared_->up_scratch, "DeepSeek-V4 prefill post lost dense shared Gate/Up scratch");
                const auto f = static_cast<std::size_t>(shared_->intermediate);
                auto fp8 = admittedSharedFP8Owner();
                if (fp8) for (auto &p : sharedProjections_) p.fp8Owner = fp8;
                backend::DecodeProjectionWeights g{}, u{}, d{};
                if (!fp8)
                {
                    g = sharedProjections_[0].bind();
                    u = sharedProjections_[1].bind();
                    d = sharedProjections_[2].bind();
                }
                const auto k32 = fp8 ? 0u : m * std::max(usesPack(g) || usesPack(u) ? width : 0u, usesPack(d) ? f : 0u);
                shared.emplace(backend::DenseSharedPrefillBinding{
                    {g, f32({*shared_->gate_scratch, shared_->gate_scratch_buffer_id}, m * f, true), shared_->intermediate},
                    {u, f32({*shared_->up_scratch, shared_->up_scratch_buffer_id}, m * f, true), shared_->intermediate},
                    {d, sharedOutput(), read_.hidden}, shared_->swiglu_activation, k32 ? code(k32) : std::span<std::int8_t>{},
                    k32 ? scale(k32) : std::span<float>{}, std::move(fp8)});
            }
            const auto packed = std::max(outputPack, usesPack(mix) ? mixCells : 0u);
            using Policy = CUDAMoEBatchInvariantPolicy;
            const auto projection = std::visit([&](const auto &original) -> backend::RoutedExpertPrefillProjection {
                if constexpr (std::is_same_v<std::decay_t<decltype(original)>, ResidentPackedPrefillProjection>)
                    return backend::PackedExpertPrefillBinding{routedIntermediate(),
                        Policy::gate_up_k_partitions, Policy::down_k_partitions, w.activation,
                        original.directory, original.swigluCodes, original.swigluScales, w.compactDown,
                        original.gate, original.up, original.down, original.hiddenCodes, original.hiddenScales};
                else
                    return backend::FloatingExpertPrefillBinding{routedIntermediate(), original.format,
                        w.activation, original.gate, original.up, original.down, original.swiglu, w.compactDown};
            }, w.projection);
            std::optional<backend::GroupedBF16PostBinding> groupedBF16;
            if (p && requiresGroupedRoutedPrefillWorkspace(p->routedArithmetic))
            {
                requirePost(postRoundedBytes_ != 0, "DeepSeek-V4 grouped admission lost its rounded TP member");
                const auto cells = m * static_cast<std::size_t>(router_.top_k);
                const auto activation = scratch<std::uint16_t>(kPrefillRoutedActivationBank, cells * width);
                const auto middle = scratch<std::uint16_t>(kPrefillRoutedMiddleBank, cells * routedIntermediate());
                const auto disjoint = [](auto a, auto b) {
                    const auto lhs = reinterpret_cast<std::uintptr_t>(a.data());
                    const auto rhs = reinterpret_cast<std::uintptr_t>(b.data());
                    return lhs <= rhs ? rhs - lhs >= a.size_bytes() : lhs - rhs >= b.size_bytes();
                };
                requirePost(static_cast<const void *>(activation.data()) == static_cast<const void *>(w.compactDown.data()) &&
                    static_cast<const void *>(middle.data()) == workspace_->getBuffer(MoEWorkspaceBuffers::PREFILL_UP) &&
                    disjoint(activation, middle) && disjoint(w.compactDown, middle),
                    "DeepSeek-V4 grouped GateUp/Down require disjoint original Gate and Up intervals");
                if (bankSource_) bankSum_ = bankSource_->bindBank(device(), *attention_.block.tensor);
                if (ffnBankSource_) ffnBankSum_ = ffnBankSource_->bindBank(device(), *terminal_.block.tensor);
                groupedBF16 = backend::GroupedBF16PostBinding{activation, middle, bankSum_, ffnBankSum_};
            }
            const backend::PackedPrefillPostAttentionBinding binding{
                .rows = p ? p->rows : DeviceRowRange::fullyActive(e.rows),
                .attention = source(packed),
                .ffnMix = {mix, mixOutput, mix_.n}, .ffnRead = read, .router = route,
                .routed = {.runtime = w.runtime, .expertCounts = w.counts, .expertOffsets = w.offsets,
                    .groupedSlots = w.slots, .originalToGrouped = w.inverse, .groupedWeights = w.weights,
                    .projection = projection, .canonical = canonical, .routed = routed,
                    .demand = localDemand() ? MoEGroupedPlanDemand::OrdinaryPrefill : MoEGroupedPlanDemand::None},
                .shared = shared,
                .combined = combined, .terminal = finalHC, .boundary = endpoints,
                .dsparkTape = bindTape(), .verifierShared = exactShared, .groupedBF16 = groupedBF16,
                .routedArithmetic = p ? p->routedArithmetic : CountedRoutedArithmetic::ExactQ8,
                .bf16AttentionBlock = p && p->bf16AttentionBlock,
                .bf16Trunk = p && p->bf16Trunk, .terminalTrunk = p && p->terminalTrunk,
                .visit = visit_ ? visit_->native(device(), GridPhase::Prefill) : GridVisit{},
                .uniformRoutedCodebooks = (!shard_ && !hosted_) ? uniformPostRoutedCodebooks(expert_) : std::nullopt,
                .routedCodebookMask = (!shard_ && !hosted_) ? postRoutedCodebookMask(expert_) : 0u};
            if (verifier())
                program_ = backend::PackedPrefillPostAttentionProgram::prepareExactVerifier(device(), binding, generation_);
            else if (postRoundedBytes_)
                program_ = backend::PackedPrefillPostAttentionProgram::prepareWithRoundedInput(device(), binding,
                    scratch<std::uint16_t>(kPrefillPostRoundedBank, postRoundedBytes_ / sizeof(std::uint16_t)), generation_,
                    sealCoResidentProcessors());
            else
                program_ = backend::PackedPrefillPostAttentionProgram::prepare(device(), binding, generation_, sealCoResidentProcessors());
            if (p && p->denseGrid) p->denseGrid->bind(std::get<backend::PackedPrefillPostAttentionProgram>(*program_), stream, generation_);
        }
        else
        {
            std::optional<backend::DecodeSharedExpertBinding> shared;
            if (shared_)
            {
                auto fp8 = admittedSharedFP8Owner();
                const auto f = static_cast<std::size_t>(shared_->intermediate);
                if (fp8)
                {
                    requirePost(shared_->gate_scratch && shared_->up_scratch,
                        "DeepSeek-V4 decode shared FP8 requires original FP32 scratch");
                    for (auto &p : sharedProjections_) p.fp8Owner = fp8;
                    const auto shape = [](const PreparedPostProjection &p) {
                        return DeviceMoEFloatingMatrixDesc{nullptr, p.n, p.k};
                    };
                    shared.emplace(backend::FloatingDecodeSharedExpertBinding{
                        shape(sharedProjections_[0]), shape(sharedProjections_[1]), shape(sharedProjections_[2]),
                        DeviceMoEWeightFormat::BF16, shared_->swiglu_activation,
                        {f32({*shared_->gate_scratch, shared_->gate_scratch_buffer_id}, f, true), f},
                        {f32({*shared_->up_scratch, shared_->up_scratch_buffer_id}, f, true), f},
                        {sharedOutput(), width}, std::move(fp8)});
                }
                else
                {
                const auto g = sharedProjections_[0].bind(), u = sharedProjections_[1].bind(), d = sharedProjections_[2].bind();
                if (const auto *native = std::get_if<backend::NativeDecodeProjection>(&g))
                {
                    const auto *up = std::get_if<backend::NativeDecodeProjection>(&u);
                    const auto *down = std::get_if<backend::NativeDecodeProjection>(&d);
                    requirePost(up && down, "DeepSeek-V4 packed decode shared expert requires one original weight family");
                    // The original grouped prefill bank is inactive in this
                    // decode parent; keep routed and shared live writes disjoint.
                    shared.emplace(backend::PackedDecodeSharedExpertBinding{native->weights, up->weights, down->weights,
                        {scratch<std::int8_t>(MoEWorkspaceBuffers::PREFILL_SWIGLU_INT8, f),
                         scratch<float>(MoEWorkspaceBuffers::PREFILL_SWIGLU_SCALES, f / 32u),
                         shared_->intermediate, shared_->swiglu_activation}, {sharedOutput(), width}});
                }
                else
                {
                    using Floating = backend::FloatingDecodeProjection;
                    using Format = DeviceMoEWeightFormat;
                    const auto &gate = std::get<Floating>(g);
                    const auto *up = std::get_if<Floating>(&u);
                    const auto *down = std::get_if<Floating>(&d);
                    requirePost(up && down && gate.encoding == up->encoding && gate.encoding == down->encoding &&
                        shared_->gate_scratch && shared_->up_scratch,
                        "DeepSeek-V4 floating decode shared expert requires its original exact triplet and FP32 scratch");
                    const auto describe = [](const Floating &w) {
                        return DeviceMoEFloatingMatrixDesc{w.weights, w.columns, w.reduction};
                    };
                    const auto format = gate.encoding == Floating::Encoding::FP32 ? Format::FP32 :
                        gate.encoding == Floating::Encoding::FP16 ? Format::FP16 : Format::BF16;
                    shared.emplace(backend::FloatingDecodeSharedExpertBinding{describe(gate), describe(*up), describe(*down),
                        format, shared_->swiglu_activation,
                        {f32({*shared_->gate_scratch, shared_->gate_scratch_buffer_id}, f, true), f},
                        {f32({*shared_->up_scratch, shared_->up_scratch_buffer_id}, f, true), f}, {sharedOutput(), width}});
                }
            }
            }
            const auto f = static_cast<std::size_t>(routedIntermediate()) * router_.top_k;
            const auto format = decodeRoutedFormat_.value();
            const bool packedRoutes = format == DeviceMoEWeightFormat::NativeQuantised;
            const bool packsHidden = packedRoutes || (shared && std::holds_alternative<backend::PackedDecodeSharedExpertBinding>(*shared));
            const auto activation = shard_ ? shard_->declaration().swiglu_activation : expert_.swiglu_activation;
            backend::DecodeRoutedExpertWorkspace routedScratch = packedRoutes
                ? backend::DecodeRoutedExpertWorkspace{backend::PackedDecodeExpertWorkspace{
                    scratch<std::int8_t>(MoEWorkspaceBuffers::DECODE_SWIGLU_INT8, f),
                    scratch<float>(MoEWorkspaceBuffers::DECODE_SWIGLU_SCALES, f / 32u), routedIntermediate(), activation}}
                : backend::DecodeRoutedExpertWorkspace{backend::FloatingDecodeRoutedExpertWorkspace{
                    scratch<float>(MoEWorkspaceBuffers::PREFILL_GATE, f), scratch<float>(MoEWorkspaceBuffers::PREFILL_UP, f),
                    routedIntermediate(), format, activation}};
            if (ffnSum_) boundFFNSum_ = ffnSum_->bind(device());
            if (const auto *memory = decodeRows())
            {
                // Every row is the one-row dataflow of ordinary decode on its slice of the verifier's rows. Scratch and bank of a row are its own.
                using namespace verifier_rows;
                requirePost(admitsPostAttentionFlow(published) && shared && std::holds_alternative<backend::FloatingDecodeSharedExpertBinding>(*shared) &&
                    std::get<backend::FloatingDecodeSharedExpertBinding>(*shared).preparedFP8 && packedRoutes && !localOutput && canonical.empty() &&
                    static_cast<std::size_t>(routedIntermediate()) * router_.top_k == decode_flow::kPostRowMiddle && width == decode_flow::kPostRowHidden &&
                    static_cast<std::size_t>(shared_->intermediate) == decode_flow::kPostRowShared,
                    "DeepSeek-V4 verifier rows as decode rows need MXFP4 routed experts, the FP8 shared expert and the F shard of the dataflow");
                auto *const base = static_cast<std::byte *>(storage(memory->root, "verifier decode rows"));
                if (std::find(outputs_.begin(), outputs_.end(), memory->root) == outputs_.end()) outputs_.push_back(memory->root);
                auto *const bankBytes = base + memory->banksOffset;
                auto *const banks = reinterpret_cast<decode_flow::PostAttentionBank *>(
                    bankBytes + (256u - reinterpret_cast<std::uintptr_t>(bankBytes) % 256u) % 256u);
                // The launch number of the first bank serves all rows, so the banks of every width are cleared together (armDecodeFlowBank()).
                auto *const native = getBackendFor(device());
                requirePost(native && native->memset(banks, 0, (memory->banksBytes / sizeof(decode_flow::PostAttentionBank) - 1u) *
                    sizeof(decode_flow::PostAttentionBank), device().ordinal, stream), "DeepSeek-V4 verifier rows could not clear their dataflow banks");
                const auto attentionAll = std::get<backend::ReducedAttentionHCBinding>(source(0u));
                const auto &sharedAll = std::get<backend::FloatingDecodeSharedExpertBinding>(*shared);
                const auto experts = static_cast<std::size_t>(router_.num_experts), routes = static_cast<std::size_t>(router_.top_k);
                std::vector<backend::PackedDecodePostAttentionBinding> rows;
                rows.reserve(m);
                for (std::size_t r = 0; r < m; ++r)
                {
                    auto *const bytes = reinterpret_cast<std::int8_t *>(base + memory->scratchOffset + r * decode_flow::kPostRowScratchBytes);
                    auto *const words = reinterpret_cast<float *>(bytes + decode_flow::kPostRowHidden + decode_flow::kPostRowMiddle);
                    const std::span hiddenCodes{bytes, decode_flow::kPostRowHidden};
                    const std::span middleCodes{bytes + decode_flow::kPostRowHidden, decode_flow::kPostRowMiddle};
                    const std::span hiddenScales{words, decode_flow::kPostRowHidden / 32u};
                    const std::span middleScales{hiddenScales.data() + hiddenScales.size(), decode_flow::kPostRowMiddle / 32u};
                    const std::span gate{middleScales.data() + middleScales.size(), decode_flow::kPostRowShared};
                    const std::span up{gate.data() + gate.size(), decode_flow::kPostRowShared};
                    auto rowRoute = route;
                    rowRoute.tokenIDs = at(route.tokenIDs, r, 1u);
                    rowRoute.logits = route.logits.subspan(r * experts, experts);
                    rowRoute.ids = route.ids.subspan(r * routes, routes);
                    rowRoute.weights = route.weights.subspan(r * routes, routes);
                    auto rowShared = sharedAll;
                    rowShared.gateScratch = gate;
                    rowShared.upScratch = up;
                    rowShared.output = std::span{sharedOutput() + r * width, width};
                    const auto channel = [&](const PeerPushBinding &sum) { return sum.endpoints ? sum.channel(r) : PeerPushBinding{}; };
                    rows.push_back({
                        .attention = backend::ReducedAttentionHCBinding{slice(attentionAll.trunk, r), {}, {}, channel(boundAttentionSum_)},
                        .ffnMix = {mix, mixOutput + r * mix_.n, mix_.n}, .ffnRead = slice(read, r, static_cast<std::size_t>(mix_.n)),
                        .mixCodes = usesPack(mix) ? code(mixCells).subspan(r * mix_.k, mix_.k) : std::span<std::int8_t>{},
                        .mixScales = usesPack(mix) ? scale(mixCells).subspan(r * mix_.k / 32u, mix_.k / 32u) : std::span<float>{}, .router = rowRoute,
                        .runtime = runtime, .localOwnership = RoutedExpertRowExecutionPolicy::IntermediateShardLocal,
                        .demand = backend::DecodeDemandPublication::None, .hiddenCodes = hiddenCodes, .hiddenScales = hiddenScales,
                        .routedScratch = backend::PackedDecodeExpertWorkspace{middleCodes, middleScales, routedIntermediate(), activation},
                        .shared = rowShared, .canonical = {}, .routed = routed.subspan(r * width, width), .combined = combined.subspan(r * width, width),
                        .terminal = slice(finalHC, r), .boundary = endpoints, .visit = GridVisit{}, .flow = banks + r, .ffnSum = channel(boundFFNSum_)});
                }
                void *wideTable = nullptr;
                std::size_t wideTableBytes = 0u;
                void *groupedScratch = nullptr;
                std::size_t groupedScratchBytes = 0u;
                if (!servingWideTableName_.empty())
                {
                    wideTable = workspace_->getBuffer(servingWideTableName_);
                    wideTableBytes = m * 2048u;
                    groupedScratch = workspace_->getBuffer("dsv4_post_grouped_scratch");
                    groupedScratchBytes = backend::PackedDecodePostAttentionRowsProgram::groupedScratchBytes(static_cast<unsigned>(m));
                }
                program_ = backend::PackedDecodePostAttentionRowsProgram::prepare(device(), rows, generation_, sealCoResidentProcessors(),
                    wideTable, wideTableBytes, stream, groupedScratch, groupedScratchBytes, memory->liveRows);
                return;
            }
            auto *const flow = declaresFlow() && admitsPostAttentionFlow(published)
                ? armDecodeFlowBank<decode_flow::PostAttentionBank>(*workspace_, kPostAttentionFlowBank, device(), stream) : nullptr;
            program_ = backend::PackedDecodePostAttentionProgram::prepare(device(), {
                .attention = source(outputPack),
                .ffnMix = {mix, mixOutput, mix_.n}, .ffnRead = read,
                .mixCodes = usesPack(mix) ? code(mixCells) : std::span<std::int8_t>{},
                .mixScales = usesPack(mix) ? scale(mixCells) : std::span<float>{}, .router = route,
                .runtime = runtime, .localOwnership = shard_ ? RoutedExpertRowExecutionPolicy::IntermediateShardLocal
                                                             : expert_.routed_row_execution_policy,
                .demand = localDemand() ? backend::DecodeDemandPublication::OriginalDeviceLedger
                                        : backend::DecodeDemandPublication::None,
                .hiddenCodes = packsHidden ? scratch<std::int8_t>(MoEWorkspaceBuffers::DECODE_HIDDEN_INT8, width) : std::span<std::int8_t>{},
                .hiddenScales = packsHidden ? scratch<float>(MoEWorkspaceBuffers::DECODE_HIDDEN_SCALES, width / 32u) : std::span<float>{},
                .routedScratch = routedScratch,
                .shared = shared, .canonical = canonical, .routed = routed, .combined = combined,
                .terminal = finalHC, .boundary = endpoints,
                .visit = visit_ ? visit_->native(device(), GridPhase::Decode) : GridVisit{}, .flow = flow, .ffnSum = boundFFNSum_}, generation_, sealCoResidentProcessors());
        }
    }
}

void declareCountedAttentionOutputWorkspace(ComputeGraph &graph, DeviceId device, int capacity,
    GraphNodeRef grouped, GraphNodeRef projection)
{
    GraphComposer composer(graph);
    composer.requireMember(grouped, "declared Wo stripe");
    composer.requireMember(projection, "declared Wo full output");
    const auto *a = graph.getNode(grouped.name());
    const auto *b = graph.getNode(projection.name());
    const auto *primitive = dynamic_cast<const Primitive *>(a->stage.get());
    const auto *gemm = dynamic_cast<const GEMMStage *>(b->stage.get());
    requirePost(graph.isWorkspaceDeclaration() && device.is_cuda() && capacity > 0 && a->device == device &&
        b->device == device && primitive && gemm && primitive->getParams().rows.capacity == capacity,
        "DeepSeek-V4 Wo scratch declaration needs its original non-executable CUDA projection cut");
    const auto &stripe = std::get<Primitive::GroupedProjection>(primitive->getParams().operation);
    const auto full = originalPlainPostProjection(gemm->getParams(), {capacity, nullptr});
    requirePost(stripe.weight.tensor && stripe.groups > 0 && stripe.rank > 0 && stripe.groupWidth > 0 &&
        static_cast<std::int64_t>(stripe.groups) * stripe.rank == full.k,
        "DeepSeek-V4 Wo scratch declaration has a foreign stripe geometry");
    if (const auto bytes = countedOutputSplitBytes(device, capacity, stripe, full))
    {
        const auto quote = composer.add({.name = projection.name() + "_split_workspace",
            .stage = std::make_unique<CountedPostWorkspaceDeclaration>(device, countedOutputSplitBank(bytes)), .device = device});
        graph.addDependency(projection.name(), quote.name());
    }
}

void declareDecodeFlowWorkspace(ComputeGraph &graph, const ForwardInput &input, const GraphNodeRef &after, int major, int minor)
{
    GraphComposer composer(graph);
    composer.requireMember(after, "decode dataflow workspace anchor");
    requirePost(graph.isWorkspaceDeclaration() && input.device.is_cuda() &&
        input.graph_submission_intent == ForwardGraphSubmissionIntent::WorkspaceDeclaration &&
        input.execution_role == ForwardExecutionRole::MainInference && input.execution_phase == ForwardExecutionPhase::Decode,
        "DeepSeek-V4 decode dataflow banks require an ordinary non-executable CUDA decode graph");
    if (!reservesDecodeFlowBanks(major, minor)) return;
    for (auto &bank : decodeFlowBanks())
    {
        const auto name = after.name() + "_" + bank.name;
        const auto quote = composer.add({.name = name,
            .stage = std::make_unique<CountedPostWorkspaceDeclaration>(input.device, std::move(bank)), .device = input.device});
        graph.addDependency(after.name(), quote.name());
    }
}

void declareCountedRoundedPostWorkspace(ComputeGraph &graph, const ForwardInput &input,
    const PostAttentionFrontier &frontiers, CountedRoutedArithmetic routedArithmetic)
{
    const auto device = input.device;
    requirePost(graph.isWorkspaceDeclaration() && device.is_cuda() && input.seq_len > 0 && input.batch_size == 1 &&
        input.graph_submission_intent == ForwardGraphSubmissionIntent::WorkspaceDeclaration &&
        input.execution_role == ForwardExecutionRole::MainInference && input.execution_phase == ForwardExecutionPhase::Prefill &&
        !input.device_prefill_chunk, "DeepSeek-V4 rounded post quote requires an ordinary non-executable CUDA prefill graph");
    if (!selectsRoundedPost(device)) return;

    // Reserve the normalized-hidden plane before the graph seals its addresses.
    // No counted kernel is constructed here.
    const auto cut = originalPostAttentionCut(graph, device, frontiers);
    requirePost(cut.shard && cut.sum && cut.ffnSum && cut.shared,
        "DeepSeek-V4 rounded post declaration lost its local shared FFN cut");
    const auto &read = std::get<Primitive::HCRead>(cut.ffnRead->getParams().operation);
    const auto &shared = cut.shared->declaration();
    requirePost(cut.ffnRead->getParams().rows.capacity == input.seq_len && shared.seq_len == input.seq_len &&
        shared.d_model == read.hidden, "DeepSeek-V4 rounded post declaration has foreign shared geometry");
    GraphComposer composer(graph);
    const auto quote = composer.add({.name = cut.terminal.name() + "_rounded_post_workspace",
        .stage = std::make_unique<CountedPostWorkspaceDeclaration>(device,
            countedRoundedPostBank(input.seq_len, read.hidden)), .device = device});
    graph.addDependency(cut.terminal.name(), quote.name());
    if (!requiresGroupedRoutedPrefillWorkspace(routedArithmetic)) return;
    const auto &router = cut.router->declaration();
    const auto intermediate = cut.shard->localIntermediate();
    // The original routed owner in the declaration graph contributes the
    // canonical MoE Gate/Up roots; these stages add the two typed aliases only.
    for (auto bank : {countedGroupedPostBank(kPrefillRoutedActivationBank, input.seq_len, router.top_k, read.hidden),
                      countedGroupedPostBank(kPrefillRoutedMiddleBank, input.seq_len, router.top_k, intermediate)})
    {
        const auto name = cut.terminal.name() + "_" + bank.name;
        const auto root = composer.add({.name = name,
            .stage = std::make_unique<CountedPostWorkspaceDeclaration>(device, std::move(bank)), .device = device});
        graph.addDependency(cut.terminal.name(), root.name());
    }
}

std::unique_ptr<FusedWoProjectionOwner> makePreSumProjection(ComputeGraph &graph, DeviceId device, int width,
    const GraphNodeRef &grouped, const GraphNodeRef &projection)
{
    const GraphComposer composer(graph);
    composer.requireMember(grouped, "verifier wo_a");
    composer.requireMember(projection, "verifier wo_b");
    const auto *a = graph.getNode(grouped.name());
    const auto *b = graph.getNode(projection.name());
    OriginalAttentionProjectionCut cut{.grouped = dynamic_cast<const Primitive *>(a->stage.get()),
        .output = dynamic_cast<const GEMMStage *>(b->stage.get())};
    const auto *live = cut.grouped && cut.grouped->getParams().rows.liveRows
        ? std::get_if<NativeIntInput>(&cut.grouped->getParams().rows.liveRows->value)
        : nullptr;
    const bool validLive = !cut.grouped || !cut.grouped->getParams().rows.liveRows ||
        (live && live->owner == device && live->data && live->capacity == 1);
    requirePost(device.is_cuda() && width > 0 && a->device == device && b->device == device && cut.grouped && cut.output &&
        cut.grouped->getParams().rows.capacity == width && validLive &&
        std::holds_alternative<Primitive::GroupedProjection>(cut.grouped->getParams().operation),
        "DeepSeek-V4 verifier output requires the original fixed-width Wo region");
    return std::make_unique<RetainedOutputProjection>(device,
        std::variant<ExactDecodeRow, ExactPrefillIngressRows, int>{width}, cut, RetainedOutputProjection::Capture::PreSum);
}

std::unique_ptr<FusedWoProjectionOwner> makeFusedWoProjectionOwner(ComputeGraph &graph,
    const ExactPrefillIngressRows &rows, const AttentionProjectionFrontier &frontier)
{
    rows.requireOwnState();
    const auto cut = originalAttentionProjectionCut(graph, rows.device, frontier,
        rows.bf16AttentionBlock ? NativeRowPayload::PackedBF16Sum : NativeRowPayload::Tensor);
    requirePost(cut.sum && cut.raw && rows.denseGrid,
        "DeepSeek-V4 fused Wo requires the joined pre-sum, rank-local partial and raw-ring roles");
    const bool original = rows.denseGrid->usesOriginalWo();
    return std::make_unique<RetainedOutputProjection>(rows.device, AttentionIngressRows{rows}, cut,
        original ? RetainedOutputProjection::Capture::PreSum : RetainedOutputProjection::Capture::Fused);
}

std::unique_ptr<FusedWoProjectionOwner> makePreSumProjection(ComputeGraph &graph,
    const ExactDecodeRow &row, const AttentionProjectionFrontier &frontier)
{
    const auto cut = originalAttentionProjectionCut(graph, row.device(), frontier);
    requirePost(cut.sum && cut.raw, "DeepSeek-V4 pre-sum requires the original FP32 collective and raw writer");
    return std::make_unique<RetainedOutputProjection>(row.device(), AttentionIngressRows{row}, cut,
        RetainedOutputProjection::Capture::PreSum);
}

void lowerCountedLocalAttentionOutput(ComputeGraph &graph, ExactPrefillIngressRows rows,
    const AttentionProjectionFrontier &frontier)
{
    rows.requireOwnState();
    const auto device = rows.device;
    const auto cut = originalAttentionProjectionCut(graph, device, frontier);
    requirePost(!cut.sum && cut.raw, "DeepSeek-V4 whole local output cannot consume a collective or lose raw publication");
    auto projection = std::make_unique<RetainedOutputProjection>(device, AttentionIngressRows{std::move(rows)}, cut);
    (void)lowerLocalMegakernelRegion(graph, {.members = {frontier.raw, frontier.grouped, frontier.projection},
        .terminal = frontier.projection, .replacement = std::move(projection)});
}

void lowerExactVerifierPostAttention(ComputeGraph &graph, DeviceId device, int width, const PostAttentionFrontier &frontiers,
    std::optional<DSparkPrefillHCTapeBinding> tape, std::optional<VerifierPostDecodeRows> decodeRows)
{
    requirePost(device.is_cuda() && width > 0, "DeepSeek-V4 verifier FFN needs exact positive local CUDA rows");
    const auto cut = originalPostAttentionCut(graph, device, frontiers, true);
    requirePost(!cut.service && !cut.dispatch && !cut.acquire && !cut.fold &&
        static_cast<bool>(cut.shard) == (cut.sum && cut.ffnSum) && !(cut.shard && tape),
        "DeepSeek-V4 verifier FFN needs one local expert owner, or an F shard between its two original sums");
    requirePost(!decodeRows || (cut.shard && !tape), "DeepSeek-V4 verifier rows as decode rows belong to an F shard between its two sums");
    auto replacement = std::make_unique<RetainedPackedPost>(device, ExactVerifierPostWidth{width, std::move(decodeRows)}, graph, cut, std::move(tape));
    (void)lowerLocalMegakernelRegion(graph, {.members = cut.local, .terminal = cut.terminal,
        .replacement = std::move(replacement)});
}

void lowerPackedPostAttention(ComputeGraph &graph, AttentionIngressRows rows, const PostAttentionFrontier &frontiers,
    PostAttentionBoundary boundary, std::optional<DSparkPrefillHCTapeBinding> tape)
{
    const auto device = std::visit([](const auto &row) {
        if constexpr (std::is_same_v<std::decay_t<decltype(row)>, ExactDecodeRow>) return row.device();
        else return row.device;
    }, rows);
    auto cut = originalPostAttentionCut(graph, device, frontiers);
    switch (boundary)
    {
    case PostAttentionBoundary::ColocatedCPU:
        requirePost(!cut.sum && cut.service && cut.dispatch && cut.acquire && cut.fold,
            "DeepSeek-V4 hosted post requires the original concurrently serviced CUDA authority cut");
        break;
    case PostAttentionBoundary::DeviceOnly:
        requirePost(!cut.shard && !cut.service && !cut.dispatch && !cut.acquire && !cut.fold,
            "DeepSeek-V4 device-only post cannot retire a collective or hosted ticket");
        break;
    case PostAttentionBoundary::LocalIntermediateShard:
        requirePost(cut.shard && cut.sum && cut.ffnSum && !cut.service && !cut.dispatch && !cut.acquire && !cut.fold,
            "DeepSeek-V4 F-shard post must leave both original NCCL sums outside its local region");
        break;
    default: throw std::invalid_argument("DeepSeek-V4 post has an unknown original execution boundary");
    }
    auto partial = cut.sum && !cut.shard ? std::make_unique<RetainedOutputProjection>(device, rows, cut) : nullptr;
    auto replacement = std::make_unique<RetainedPackedPost>(device, std::move(rows), graph, cut, std::move(tape), frontiers.visit);
    if (partial)
        (void)lowerLocalMegakernelRegion(graph, {.members = {frontiers.grouped, frontiers.projection},
            .terminal = frontiers.projection, .replacement = std::move(partial)});
    LocalMegakernelRegionSpec spec{.members = std::move(cut.local), .terminal = cut.terminal,
        .replacement = std::move(replacement)};
    if (cut.service)
        (void)lowerHostedMegakernelRegion(graph, std::move(spec), std::move(*cut.service));
    else
        (void)lowerLocalMegakernelRegion(graph, std::move(spec));
}
} // namespace llaminar2::deepseek4
#endif
