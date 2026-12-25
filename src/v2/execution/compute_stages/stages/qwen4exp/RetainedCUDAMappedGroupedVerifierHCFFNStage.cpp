/**
 * @file RetainedCUDAMappedGroupedVerifierHCFFNStage.cpp
 * @brief Persistent cooperative CUDA M = 1..16 TieredOverlay Continuation Grouped Verifier
 *        HC+MoE FFN stage & graph lowerer (Region 1 megakernel).
 *
 * Contracts `{prev_write, branch_norm, [injection], hc_down, hc_up, hc_read, moe_routing,
 * [moe_overlay_activation_dispatch_pack(_batch)], shared_expert_ffn,
 * moe_expert_ffn_overlay_continuation_local, [non_root_sparse_publish]}` into ONE
 * resident cooperative kernel per layer (`O(1)` in remote follower lanes), keeping
 * 48-layer `GroupedMTPVerifier` within both the 416-node Layer-2 ceiling and the
 * 1,024-node backend graph capture ceiling while preserving 0-ULP serial-row parity
 * across all 19 NativeQuantised codebooks + Q8_0.
 */
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAMappedGroupedVerifierHCFFNStage.h"

#ifdef HAVE_CUDA
#include "backends/IBackend.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "execution/compute_stages/stages/MoEIntermediateShardPipeline.h"
#include "execution/compute_stages/stages/MoEOverlayActivationPacketStages.h"
#include "execution/compute_stages/stages/MoEOverlayTicketPublishStage.h"
#include "execution/compute_stages/stages/MoERoutingStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "execution/config/RoutedExpertPolicy.h"
#include "execution/moe/DeviceMoEExpertDescriptorBuilder.h"
#include "execution/moe/IMoEGroupedVerifierHistogramPublisher.h"
#include "execution/moe/MoEOverlayNodeLocalRankBatchTransport.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchange.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/KernelFactory.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillHostPolicy.h"
#include "kernels/cuda/moe/CUDAMoEBatchInvariantPolicy.h"
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.h"
#include "loaders/PreparedWeightStore.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>
#endif // HAVE_CUDA

namespace llaminar2
{
#ifdef HAVE_CUDA
namespace
{
    namespace mapped_gv = cuda::mapped_grouped_verifier_hc_ffn;

    constexpr const char *kScratchBank = "qfn_cuda_megakernel_scratch";
    constexpr std::uint64_t kFNV1a64OffsetBasis = 14695981039346656037ULL;
    constexpr std::uint64_t kFNV1a64Prime = 1099511628211ULL;

    static_assert(
        sizeof(mapped_gv::MappedDispatchLaneDescriptor) % sizeof(std::int32_t) == 0u,
        "MappedDispatchLaneDescriptor must align to 32-bit storage words");

    bool isSupportedNativeCodebook(int cb) noexcept
    {
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 || cb == 24 || cb == 25 || cb == 26;
    }

    bool bindMappedVerifierProjection(
        ITensorGemm *engine,
        float *output,
        int n,
        int k,
        int sm_count,
        mapped_gv::VerifierProjection &proj)
    {
        if (!engine) return false;
        DeviceNativeQuantisedMatrixDesc desc{};
        if (engine->exportNativeQuantisedMatrixDesc(desc) &&
            desc.valid() && desc.n == n && desc.k == k &&
            desc.source_identity_present &&
            isSupportedNativeCodebook(desc.codebook_id))
        {
            int ordered = 0, partitions = 0;
            if (!cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                    desc.source_codebook_id, n, k, sm_count, &ordered, &partitions) ||
                partitions <= 0 || partitions > k / 32 || (!ordered && partitions != 1))
                return false;
            proj.encoding = mapped_gv::WeightEncoding::NativeQuantised;
            proj.weights = desc;
            proj.floating_weights = nullptr;
            proj.float_n = 0;
            proj.float_k = 0;
            proj.output = output;
            proj.k_partitions = partitions;
            proj.blocks_per_partition = (k / 32 + partitions - 1) / partitions;
            proj.ordered_kpar = (ordered != 0);
            return true;
        }
        ContiguousFloatingPointWeightDescriptor fdesc{};
        if (engine->exportContiguousFloatingPointWeights(fdesc) &&
            fdesc.valid() && fdesc.n == n && fdesc.k == k)
        {
            if (fdesc.type == TensorType::FP16) proj.encoding = mapped_gv::WeightEncoding::FP16;
            else if (fdesc.type == TensorType::BF16) proj.encoding = mapped_gv::WeightEncoding::BF16;
            else if (fdesc.type == TensorType::FP32) proj.encoding = mapped_gv::WeightEncoding::FP32;
            else return false;
            proj.weights = {};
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

    bool exportMappedVerifierFloatOperand(
        ITensorGemm *engine,
        int n,
        int k,
        mapped_gv::PrefillMatrixOperand &out)
    {
        if (!engine) return false;
        ContiguousFloatingPointWeightDescriptor fdesc{};
        if (!engine->exportContiguousFloatingPointWeights(fdesc) ||
            !fdesc.valid() || fdesc.n != n || fdesc.k != k)
            return false;
        if (fdesc.type == TensorType::FP16) out.encoding = mapped_gv::WeightEncoding::FP16;
        else if (fdesc.type == TensorType::BF16) out.encoding = mapped_gv::WeightEncoding::BF16;
        else if (fdesc.type == TensorType::FP32) out.encoding = mapped_gv::WeightEncoding::FP32;
        else return false;
        out.quantised = {};
        out.floating_weights = fdesc.data;
        out.n = n;
        out.k = k;
        return true;
    }

    bool checkNativeEngineSupported(ITensorGemm *engine, int n, int k, bool allow_floating)
    {
        if (!engine) return false;
        DeviceNativeQuantisedMatrixDesc qdesc{};
        if (engine->exportNativeQuantisedMatrixDesc(qdesc) &&
            qdesc.valid() && qdesc.n == n && qdesc.k == k &&
            qdesc.source_identity_present && isSupportedNativeCodebook(qdesc.codebook_id))
            return true;
        if (allow_floating)
        {
            mapped_gv::PrefillMatrixOperand fop{};
            return exportMappedVerifierFloatOperand(engine, n, k, fop);
        }
        return false;
    }

    const std::int32_t *resolveLiveRowsPtr(
        const std::optional<Qwen4ExpIntInput> &hc_live,
        const std::int32_t *router_live,
        DeviceId device)
    {
        const std::int32_t *hc_ptr = nullptr;
        if (hc_live.has_value())
        {
            if (const auto *native_in = std::get_if<Qwen4ExpNativeIntInput>(&hc_live->value))
            {
                if (native_in->owner != device || !native_in->data || native_in->capacity < 1)
                    throw std::logic_error("RetainedCUDAMappedGroupedVerifierHCFFN invalid native live_rows");
                hc_ptr = native_in->data;
            }
            else if (const auto *arena_in = std::get_if<Qwen4ExpIntBinding>(&hc_live->value))
            {
                if (!arena_in->tensor || !arena_in->tensor->gpu_data_ptr())
                    throw std::logic_error("RetainedCUDAMappedGroupedVerifierHCFFN arena live_rows not resident");
                hc_ptr = reinterpret_cast<const std::int32_t *>(
                    static_cast<const std::uint8_t *>(arena_in->tensor->gpu_data_ptr()) + arena_in->byteOffset);
            }
        }
        if (hc_ptr && router_live && hc_ptr != router_live)
            throw std::logic_error("RetainedCUDAMappedGroupedVerifierHCFFN mismatched HC vs router live_rows");
        return hc_ptr ? hc_ptr : router_live;
    }

    MoEOverlayActivationPrefillWirePolicy lanePrefillWirePolicy(
        const MoEOverlayMappedActivationDeviceLane &lane) noexcept
    {
        if (!lane.control_host)
            return MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
        const auto raw_policy = lane.control_host->channel.prefill_wire_policy;
        return moeOverlayActivationPrefillWirePolicyValid(raw_policy)
                   ? static_cast<MoEOverlayActivationPrefillWirePolicy>(raw_policy)
                   : MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
    }

    /** @brief Frozen multi-lane or single-lane dispatch pack specification absorbed into Region 1. */
    struct AbsorbedDispatchSpec
    {
        std::shared_ptr<MoEOverlayActivationLaneBatchState> batch_transaction;
        std::vector<MoEOverlayMappedActivationDeviceLane> lanes;
        MoEOverlayRoutePlacementDeviceBinding placement{};
        std::vector<MoEOverlayJointRouteTarget> joint_route_targets;
        const std::int32_t *active_row_count_device = nullptr;
        std::int32_t physical_rows = 0;
        std::uint32_t stage_ordinal = 0u;
        std::int32_t model_layer_index = -1;
    };

    /** @brief Frozen non-root peer sparse publish specification absorbed into Region 1. */
    struct AbsorbedNodeLocalPublishSpec
    {
        MoECanonicalRouteReduceStage::Params reduce_params;
    };

    /** @brief Complete immutable Region-1 declaration gathered from cold graph inspection. */
    struct MappedGroupedVerifierDeclaration
    {
        DeviceId device = DeviceId::invalid();
        int layer = -1;
        int rows = 0;
        int hidden = 0;
        int low_rank = 0;
        int routed_intermediate = 0;
        int top_k = 0;
        float hc_eps = 1e-6f;
        Qwen4ExpStageRows hc_rows{};
        mapped_gv::MappedRoutePublicationMode route_publication =
            mapped_gv::MappedRoutePublicationMode::Preweighted;
        mapped_gv::MappedRuntimeProjectionKind runtime_projection =
            mapped_gv::MappedRuntimeProjectionKind::WholeExpert;
        bool publish_runtime_route_ledger = false;
        bool filter_to_local_runtime_experts = true;
        bool retain_routes_for_deferred_commit = false;
        bool collect_decode_histogram = false;

        std::uint64_t routed_gate_up_codebook_mask = 0u;
        std::uint64_t routed_down_codebook_mask = 0u;
        bool routed_has_floating = false;

        MoEExpertComputeStage::Params compute;
        MoERoutingStage::Params router;
        std::optional<SharedExpertFFNStage::Params> shared;
        std::optional<Qwen4ExpPrimitiveStage::ResidualWrite> prev_write;
        Qwen4ExpPrimitiveStage::BranchRMSNorm branch_norm;
        std::optional<GEMMStage::Params> injection;
        GEMMStage::Params hc_down;
        std::optional<Qwen4ExpPrimitiveStage::ResidualDown> hc_activation;
        GEMMStage::Params hc_up;
        Qwen4ExpPrimitiveStage::ResidualRead read;
        std::optional<MoEOverlayTicketPublishStage::Params> ticket_publish;
        std::optional<AbsorbedDispatchSpec> dispatch;
        std::optional<AbsorbedNodeLocalPublishSpec> node_local_publish;
        std::string terminal_name;
    };

    class RetainedCUDAMappedGroupedVerifierHCFFNStage final
        : public IComputeStage,
          public IWorkspaceConsumer,
          public IMoEGroupedVerifierHistogramPublisher
    {
    public:
        explicit RetainedCUDAMappedGroupedVerifierHCFFNStage(MappedGroupedVerifierDeclaration decl)
            : IComputeStage(decl.device), decl_(std::move(decl))
        {
            const std::size_t uM = static_cast<std::size_t>(decl_.rows);
            const std::size_t uH = static_cast<std::size_t>(decl_.hidden);
            const std::size_t uR = static_cast<std::size_t>(decl_.low_rank);
            const std::size_t uK = static_cast<std::size_t>(decl_.top_k);

            auto addInput = [&](TensorBase *t, BufferId id, std::size_t elems) {
                if (!t || t->native_type() != TensorType::FP32)
                    throw std::invalid_argument("RetainedCUDAMappedGroupedVerifierHCFFN input must be FP32");
                if (std::none_of(inputs_.begin(), inputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                    inputs_.push_back({t, id, elems * sizeof(float), {}});
            };
            auto addOutput = [&](TensorBase *t, BufferId id, std::size_t elems) {
                if (!t || t->native_type() != TensorType::FP32)
                    throw std::invalid_argument("RetainedCUDAMappedGroupedVerifierHCFFN output must be FP32");
                if (std::none_of(outputs_.begin(), outputs_.end(), [&](const Port &port) { return port.tensor == t; }))
                    outputs_.push_back({t, id, elems * sizeof(float), {}});
            };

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
            addOutput(decl_.compute.canonical_route_contributions,
                      decl_.compute.canonical_route_contributions_buffer_id, uM * uK * uH);
            if (decl_.shared)
                addOutput(decl_.shared->output, decl_.shared->output_buffer_id, uM * uH);

            weights_.push_back(const_cast<TensorBase *>(decl_.branch_norm.gain.tensor));
            weights_.push_back(decl_.router.gate_weights);
        }

        ComputeStageType type() const override { return ComputeStageType::MOE_EXPERT_FFN; }
        std::string name() const override { return decl_.terminal_name; }
        bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }
        bool isGraphCapturable() const override { return admission_.has_value(); }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
        bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        {
            return decl_.ticket_publish.has_value()
                       ? GraphLaunchPreparationPolicy::CaptureAndReplay
                       : GraphLaunchPreparationPolicy::CaptureOnly;
        }
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }
        bool isCollectiveStage() const override { return decl_.dispatch.has_value(); }
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        {
            return decl_.dispatch.has_value()
                       ? CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer
                       : CollectiveGraphCaptureAuthority::RuntimeBackend;
        }
        StageOwnedActivationPacketRole stageOwnedActivationPacketRole() const noexcept override
        {
            return decl_.dispatch.has_value()
                       ? StageOwnedActivationPacketRole::Dispatch
                       : StageOwnedActivationPacketRole::None;
        }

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
            if (decl_.shared)
            {
                contract.addPreparedWeight(decl_.shared->gate_w, decl_.shared->prepared_store, *decl_.shared->prepared_ref_gate);
                contract.addPreparedWeight(decl_.shared->up_w, decl_.shared->prepared_store, *decl_.shared->prepared_ref_up);
                contract.addPreparedWeight(decl_.shared->down_w, decl_.shared->prepared_store, *decl_.shared->prepared_ref_down);
            }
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
            const int Fs = decl_.shared ? decl_.shared->intermediate : 0;
            const std::size_t bytes = mapped_gv::mappedGroupedVerifierHCFFNScratchBytes(
                decl_.rows, decl_.hidden, decl_.low_rank, decl_.router.num_experts,
                decl_.top_k, decl_.routed_intermediate, Fs);
            req.buffers.emplace_back(kScratchBank, bytes, 64, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return req;
        }

        void bindWorkspace(DeviceWorkspaceManager *workspace) override
        {
            if (admission_ && workspace_ != workspace)
                throw std::logic_error("RetainedCUDAMappedGroupedVerifierHCFFN workspace changed while captured");
            workspace_ = workspace;
        }

        void unbindWorkspace() override
        {
            if (admission_)
                throw std::logic_error("RetainedCUDAMappedGroupedVerifierHCFFN must retire before workspace unbind");
            workspace_ = nullptr;
        }

        bool hasWorkspace() const override { return workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }

        [[nodiscard]] MoEGroupedVerifierHistogramRole
        groupedVerifierHistogramRole() const noexcept override
        {
            if (decl_.compute.grouped_verifier_histogram_role !=
                MoEGroupedVerifierHistogramRole::NotOwner)
                return decl_.compute.grouped_verifier_histogram_role;
            return decl_.router.grouped_verifier_histogram_role;
        }

        [[nodiscard]] int
        groupedVerifierHistogramLayerIndex() const noexcept override
        {
            return decl_.layer;
        }

        [[nodiscard]] std::string_view
        groupedVerifierHistogramPublisherName() const noexcept override
        {
            return "cuda_mapped_grouped_verifier_hc_ffn";
        }

        [[nodiscard]] void *
        groupedVerifierHistogramPublicationStream() const override
        {
            return decl_.compute.moe_runtime_table
                       ? decl_.compute.moe_runtime_table
                             ->groupedVerifierHistogramPublicationStream()
                       : nullptr;
        }

        bool prepareGroupedVerifierHistogramProducer(
            void *producer_stream) override
        {
            void *const publication_stream =
                groupedVerifierHistogramPublicationStream();
            if (groupedVerifierHistogramRole() !=
                    MoEGroupedVerifierHistogramRole::DeferredAcceptedRows ||
                !decl_.compute.moe_runtime_table || !producer_stream ||
                !publication_stream || producer_stream != publication_stream)
            {
                LOG_ERROR(
                    "[RetainedCUDAMappedGroupedVerifierHCFFNStage] Deferred verifier "
                    "histogram producer preparation requires the table-owned publication stream"
                    << " layer=" << decl_.layer
                    << " stream=" << producer_stream
                    << " expected=" << publication_stream);
                return false;
            }
            if (isGraphCaptureActive())
            {
                LOG_ERROR(
                    "[RetainedCUDAMappedGroupedVerifierHCFFNStage] Histogram kernel "
                    "preparation must precede native capture");
                return false;
            }
            if (!histogram_kernel_)
            {
                histogram_kernel_ =
                    ::llaminar::v2::kernels::KernelFactory::createMoEKernel(device());
                if (!histogram_kernel_)
                {
                    LOG_ERROR(
                        "[RetainedCUDAMappedGroupedVerifierHCFFNStage] Histogram publication "
                        "could not create its graph-owned MoE kernel");
                    return false;
                }
            }
            try
            {
                decl_.compute.moe_runtime_table
                    ->prepareDecodeHistogramProducerStream(producer_stream);
            }
            catch (const std::exception &error)
            {
                LOG_ERROR(
                    "[RetainedCUDAMappedGroupedVerifierHCFFNStage] Deferred verifier "
                    "histogram producer preparation failed"
                    << " layer=" << decl_.layer
                    << " reason=" << error.what());
                return false;
            }
            return true;
        }

        bool transitionGroupedVerifierHistogramProducerCapture(
            void *producer_stream,
            RuntimeHistogramProducerCaptureTransition transition) override
        {
            void *const publication_stream =
                groupedVerifierHistogramPublicationStream();
            if (groupedVerifierHistogramRole() !=
                    MoEGroupedVerifierHistogramRole::DeferredAcceptedRows ||
                !decl_.compute.moe_runtime_table || !producer_stream ||
                !publication_stream || producer_stream != publication_stream)
            {
                LOG_ERROR(
                    "[RetainedCUDAMappedGroupedVerifierHCFFNStage] Deferred verifier "
                    "histogram capture transition requires the table-owned publication stream"
                    << " layer=" << decl_.layer
                    << " stream=" << producer_stream
                    << " expected=" << publication_stream);
                return false;
            }
            try
            {
                decl_.compute.moe_runtime_table
                    ->transitionDecodeHistogramProducerCapture(
                        producer_stream, transition);
            }
            catch (const std::exception &error)
            {
                LOG_ERROR(
                    "[RetainedCUDAMappedGroupedVerifierHCFFNStage] Deferred verifier "
                    "histogram capture transition failed"
                    << " layer=" << decl_.layer
                    << " reason=" << error.what());
                return false;
            }
            return true;
        }

        bool enqueueCommittedGroupedVerifierHistograms(
            const int32_t *accepted_state_counts_device,
            const int32_t *publication_ok_flags_device,
            int request_count,
            int rows_per_request,
            void *producer_stream) override
        {
            if (groupedVerifierHistogramRole() !=
                MoEGroupedVerifierHistogramRole::DeferredAcceptedRows)
            {
                LOG_ERROR(
                    "[RetainedCUDAMappedGroupedVerifierHCFFNStage] Committed grouped-verifier "
                    "histogram publication was requested from a non-deferred stage");
                return false;
            }
            void *const publication_stream =
                groupedVerifierHistogramPublicationStream();
            if (!producer_stream || !publication_stream ||
                producer_stream != publication_stream ||
                !accepted_state_counts_device || !publication_ok_flags_device ||
                request_count <= 0 || rows_per_request <= 0 ||
                decl_.rows != request_count * rows_per_request)
            {
                LOG_ERROR(
                    "[RetainedCUDAMappedGroupedVerifierHCFFNStage] Invalid committed "
                    "grouped-verifier histogram publication shape"
                    << " layer=" << decl_.layer
                    << " request_count=" << request_count
                    << " rows_per_request=" << rows_per_request
                    << " stage_rows=" << decl_.rows
                    << " stream=" << producer_stream);
                return false;
            }
            auto *runtime_layer = runtimeLayerForHistogram();
            if (!runtime_layer || !decl_.compute.moe_runtime_table || !histogram_kernel_)
            {
                LOG_ERROR(
                    "[RetainedCUDAMappedGroupedVerifierHCFFNStage] Committed grouped-verifier "
                    "histogram publication requires prepared runtime layer and kernel"
                    << " layer=" << decl_.layer);
                return false;
            }
            try
            {
                decl_.compute.moe_runtime_table
                    ->recordDecodeHistogramProducerStream(producer_stream);
            }
            catch (const std::exception &error)
            {
                LOG_ERROR(
                    "[RetainedCUDAMappedGroupedVerifierHCFFNStage] Deferred verifier "
                    "histogram producer was not prepared before enqueue"
                    << " layer=" << decl_.layer
                    << " reason=" << error.what());
                return false;
            }
            const MoEKernelLaunchContext launch{
                .stream = producer_stream,
                .workspace = workspace_,
            };
            if (!histogram_kernel_->commitGroupedVerifierHistograms(
                    launch,
                    runtime_layer,
                    accepted_state_counts_device,
                    publication_ok_flags_device,
                    request_count,
                    rows_per_request,
                    decl_.rows,
                    decl_.router.num_experts,
                    decl_.top_k))
            {
                LOG_ERROR(
                    "[RetainedCUDAMappedGroupedVerifierHCFFNStage] Backend rejected "
                    "committed grouped-verifier histogram publication"
                    << " layer=" << decl_.layer);
                return false;
            }
            return true;
        }

        [[nodiscard]] std::optional<MoEGroupedVerifierHistogramBatchBinding>
        groupedVerifierHistogramBatchBinding() const noexcept override
        {
            auto *runtime_layer = runtimeLayerForHistogram();
            if (groupedVerifierHistogramRole() !=
                    MoEGroupedVerifierHistogramRole::DeferredAcceptedRows ||
                !histogram_kernel_ ||
                !decl_.compute.moe_runtime_table ||
                !runtime_layer)
            {
                return std::nullopt;
            }
            return MoEGroupedVerifierHistogramBatchBinding{
                .kernel = histogram_kernel_.get(),
                .runtime_table = decl_.compute.moe_runtime_table,
                .runtime_layer = runtime_layer,
                .workspace = workspace_,
                .seq_len = decl_.rows,
                .num_experts = decl_.router.num_experts,
                .top_k = decl_.top_k,
            };
        }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            if (!ctx || ctx->deviceId() != device() || !workspace_ ||
                workspace_->device() != device() || reinterpret_cast<std::uintptr_t>(stream) <= 2 ||
                isGraphCaptureActive())
                throw std::logic_error("RetainedCUDAMappedGroupedVerifierHCFFN requires valid participant, workspace, and cold stream");
            if (decl_.ticket_publish && decl_.ticket_publish->ticket_storage)
            {
                std::string publication_error;
                if (!decl_.ticket_publish->ticket_storage->armCapturedPublication(&publication_error))
                    throw std::runtime_error(
                        "RetainedCUDAMappedGroupedVerifierHCFFN failed to arm captured ticket publication: " +
                        publication_error);
            }
            if (admission_)
            {
                validateStorage(stream);
                return true;
            }
            setGPUStream(stream);
            const auto &hw = cudaHardwareMetadata().at(device().ordinal);

            for (auto &in : inputs_)
                in.lease = TransferEngine::instance().retainCapturedDeviceStorage(*in.tensor, device(), in.bytes);
            for (auto &out : outputs_)
                out.lease = TransferEngine::instance().retainCapturedDeviceStorage(*out.tensor, device(), out.bytes);

            const int Fs = decl_.shared ? decl_.shared->intermediate : 0;
            const std::size_t scratch_bytes = mapped_gv::mappedGroupedVerifierHCFFNScratchBytes(
                decl_.rows, decl_.hidden, decl_.low_rank, decl_.router.num_experts,
                decl_.top_k, decl_.routed_intermediate, Fs);
            scratch_ = workspace_->retainBuffer(kScratchBank, 0, scratch_bytes);
            if (!scratch_ || !scratch_->data())
                throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN failed to retain scratch bank");

            auto requireWeightPtr = [&](const TensorBase *t) -> const void * {
                if (!t || !t->gpu_data_ptr())
                    throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN weight not device-resident");
                return t->gpu_data_ptr();
            };

            mapped_gv::MappedGroupedVerifierHCFFNInvocation inv{};
            inv.row_capacity = decl_.rows;
            inv.live_rows = resolveLiveRowsPtr(decl_.hc_rows.liveRows, decl_.router.active_row_count_device, device());
            inv.hidden = decl_.hidden;
            inv.low_rank = decl_.low_rank;
            inv.num_experts = decl_.router.num_experts;
            inv.top_k = decl_.top_k;
            inv.routed_intermediate = decl_.routed_intermediate;
            inv.shared_intermediate = Fs;
            inv.hc_eps = decl_.hc_eps;
            inv.norm_topk_prob = decl_.router.norm_topk_prob;
            inv.route_publication = decl_.route_publication;
            inv.runtime_projection = decl_.runtime_projection;
            inv.publish_runtime_route_ledger = decl_.publish_runtime_route_ledger;
            inv.filter_to_local_runtime_experts = decl_.filter_to_local_runtime_experts;
            inv.retain_routes_for_deferred_commit = decl_.retain_routes_for_deferred_commit;
            inv.collect_decode_histogram = decl_.collect_decode_histogram;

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
                if (!exportMappedVerifierFloatOperand(eng, 4, 4 * decl_.hidden, inv.hc_injection))
                {
                    inv.hc_injection.encoding = mapped_gv::WeightEncoding::NativeQuantised;
                    if (!bindMappedVerifierProjection(eng, inv.hc_injection_out, 4, 4 * decl_.hidden, hw.sm_count, inv.hc_injection_quant))
                        throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN failed to bind hc_injection");
                }
            }

            if (!bindMappedVerifierProjection(
                    decl_.hc_down.prepared_store->gemmKernel(*decl_.hc_down.prepared_ref),
                    static_cast<float *>(decl_.hc_down.C->gpu_data_ptr()),
                    decl_.low_rank, 4 * decl_.hidden, hw.sm_count, inv.hc_down))
                throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN failed to bind hc_down");
            inv.hc_activated_down_out = static_cast<float *>(
                decl_.hc_activation ? decl_.hc_activation->output.tensor->gpu_data_ptr()
                : (decl_.hc_up.hc_residual_down ? decl_.hc_up.hc_residual_down->activated->gpu_data_ptr()
                                                : decl_.hc_down.C->gpu_data_ptr()));
            {
                auto *up_eng = decl_.hc_up.prepared_store->gemmKernel(*decl_.hc_up.prepared_ref);
                if (!up_eng)
                    throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN missing hc_up engine");
                if (exportMappedVerifierFloatOperand(up_eng, 4 * decl_.hidden, decl_.low_rank, inv.hc_up_float))
                {
                    inv.hc_up_weights = {};
                }
                else if (up_eng->exportNativeQuantisedMatrixDesc(inv.hc_up_weights) &&
                         inv.hc_up_weights.valid() && inv.hc_up_weights.n == 4 * decl_.hidden &&
                         inv.hc_up_weights.k == decl_.low_rank)
                {
                    inv.hc_up_float = {};
                }
                else
                {
                    throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN failed to bind hc_up");
                }
            }
            inv.hc_read_logits_out = static_cast<float *>(decl_.hc_up.C->gpu_data_ptr());
            inv.hc_mixed_out = static_cast<float *>(decl_.read.output.tensor->gpu_data_ptr());

            const auto rtype = decl_.router.gate_weights->native_type();
            const void *router_src_ptr = requireWeightPtr(decl_.router.gate_weights);
            if (rtype == TensorType::FP16 || rtype == TensorType::FP32 || rtype == TensorType::BF16)
            {
                inv.router_weights_alt.encoding = (rtype == TensorType::FP32)
                    ? mapped_gv::WeightEncoding::FP32
                    : (rtype == TensorType::FP16 ? mapped_gv::WeightEncoding::FP16 : mapped_gv::WeightEncoding::BF16);
                inv.router_weights_alt.floating_weights = router_src_ptr;
                inv.router_weights_alt.n = decl_.router.num_experts;
                inv.router_weights_alt.k = decl_.hidden;
            }
            else
            {
                throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN unsupported router weight dtype");
            }
            inv.routing_indices_out = static_cast<float *>(decl_.router.output_indices->gpu_data_ptr());
            inv.routing_weights_out = static_cast<float *>(decl_.router.output_weights->gpu_data_ptr());

            if (decl_.shared)
            {
                if (!bindMappedVerifierProjection(
                        decl_.shared->prepared_store->gemmKernel(*decl_.shared->prepared_ref_gate),
                        nullptr, decl_.shared->intermediate, decl_.hidden, hw.sm_count, inv.shared_gate) ||
                    !bindMappedVerifierProjection(
                        decl_.shared->prepared_store->gemmKernel(*decl_.shared->prepared_ref_up),
                        nullptr, decl_.shared->intermediate, decl_.hidden, hw.sm_count, inv.shared_up) ||
                    !bindMappedVerifierProjection(
                        decl_.shared->prepared_store->gemmKernel(*decl_.shared->prepared_ref_down),
                        static_cast<float *>(decl_.shared->output->gpu_data_ptr()),
                        decl_.hidden, decl_.shared->intermediate, hw.sm_count, inv.shared_down))
                    throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN failed to bind shared expert");
                inv.shared_output = static_cast<float *>(decl_.shared->output->gpu_data_ptr());
            }

            auto *runtime_table = dynamic_cast<DeviceMoERuntimeTable *>(decl_.compute.moe_runtime_table);
            if (!runtime_table)
                throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN requires DeviceMoERuntimeTable");
            if (decl_.collect_decode_histogram)
                runtime_table->prepareDecodeHistogramProducerStream(stream);
            inv.runtime_layer = runtime_table->deviceLayerState(decl_.layer);
            if (!inv.runtime_layer)
                throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN missing device runtime layer state");
            inv.routed_gate_up_codebook_mask = decl_.routed_gate_up_codebook_mask;
            inv.routed_down_codebook_mask = decl_.routed_down_codebook_mask;
            inv.routed_has_floating = decl_.routed_has_floating;
            inv.routed_gate_up_k_partitions = std::min(CUDAMoEBatchInvariantPolicy::gate_up_k_partitions, decl_.hidden / 32);
            inv.routed_down_k_partitions = std::min(CUDAMoEBatchInvariantPolicy::down_k_partitions, decl_.routed_intermediate / 32);
            inv.route_partials = static_cast<float *>(decl_.compute.canonical_route_contributions->gpu_data_ptr());

            if (decl_.ticket_publish && decl_.ticket_publish->ticket_storage)
            {
                const auto &tp = *decl_.ticket_publish;
                const auto aliases = tp.ticket_storage->capturedDeviceAliases();
                if (!aliases.valid())
                    throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN ticket device aliases unavailable");
                const bool allow_ticket_exact_q8 =
                    (!inv.routed_has_floating &&
                     inv.routed_gate_up_codebook_mask != 0u &&
                     inv.routed_down_codebook_mask != 0u &&
                     (tp.d_model & 31) == 0);
                const cuda::mapped_overlay::MappedTicketPublishBinding host_tp{
                    .logical_row_count_dst = aliases.logical_row_count,
                    .logical_row_count_src = tp.active_row_count_device ? tp.active_row_count_device : inv.live_rows,
                    .residency_epoch_dst = aliases.residency_epoch,
                    .residency_epoch_src = aliases.captured_request_epoch,
                    .routing_indices_dst = aliases.routing_indices,
                    .routing_indices_src = inv.routing_indices_out,
                    .routing_weights_dst = aliases.routing_weights,
                    .routing_weights_src = inv.routing_weights_out,
                    .hidden_rows_dst = aliases.hidden_rows,
                    .hidden_rows_src = inv.hc_mixed_out,
                    .hidden_wire_encoding_dst = allow_ticket_exact_q8 ? aliases.hidden_wire_encoding : nullptr,
                    .publication_signal_dst = aliases.publication_signal,
                    .bucket_rows = tp.bucket_rows,
                    .top_k = tp.top_k,
                    .d_model = tp.d_model,
                };
                static_assert(sizeof(host_tp) % sizeof(std::int32_t) == 0u);
                ticket_publish_storage_ = std::make_shared<MoEOverlayPersistentGraphStorage>(
                    MoEOverlayPersistentGraphStorage::Config{
                        .device = device(),
                        .type = MoEOverlayGraphStorageType::Int32,
                        .shape = {sizeof(host_tp) / sizeof(std::int32_t)},
                        .immutable_input = true,
                        .identity = "cuda_mapped_gv_hcffn_ticket_pub_l" + std::to_string(decl_.layer),
                    });
                if (!ticket_publish_storage_->publishImmutableBytes(&host_tp, sizeof(host_tp), stream) ||
                    !ticket_publish_storage_->deviceData())
                    throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN failed to publish ticket descriptor");
                inv.ticket_publish = static_cast<const cuda::mapped_overlay::MappedTicketPublishBinding *>(
                    ticket_publish_storage_->deviceData());
            }
            if (decl_.dispatch)
            {
                prepareInlineDispatchDescriptors(inv, stream);
            }
            if (decl_.node_local_publish)
            {
                const auto &rp = decl_.node_local_publish->reduce_params;
                if (!rp.node_local_route_exchange || !rp.node_local_route_exchange->materialized())
                    throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN node-local exchange not materialized");
                if (rp.node_local_shared_expert_output != nullptr &&
                    (!inv.shared_output ||
                     rp.node_local_shared_expert_output->gpu_data_ptr() != inv.shared_output))
                    throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN peer shared output mismatch");
                inv.has_node_local_publish = true;
                inv.node_local_publish_shared = (rp.node_local_shared_expert_output != nullptr);
                inv.node_local_publish = MoENodeLocalRoutePublishLaunch{
                    .lane = rp.node_local_route_exchange->producerBinding(device()),
                    .canonical_route_contributions = inv.route_partials,
                    .domain_assignment = rp.domain_route_assignment,
                    .live_route_slots = static_cast<std::uint32_t>(decl_.rows * decl_.top_k),
                    .ownership = rp.node_local_route_ownership,
                    .payload_precision = rp.node_local_route_precision,
                };
            }

            inv.scratch = scratch_->data();
            inv.scratch_bytes = scratch_bytes;

            workspace_id_ = workspace_->id();
            admission_ = mapped_gv::prepareCUDAMappedGroupedVerifierHCFFN(device(), inv, workspace_id_);
            prepared_stream_ = stream;
            validateStorage(stream);
            return true;
        }

        bool execute(IDeviceContext *ctx) override
        {
            if (!ctx || ctx->deviceId() != device() || !admission_)
                throw std::logic_error("RetainedCUDAMappedGroupedVerifierHCFFN executed without valid admission");
            const auto execution = gpuExecution();
            validateStorage(execution.nativeStream());
            if (dispatch_storage_ && !dispatch_storage_->requireInput(execution.nativeStream()))
                throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN dispatch descriptor join failed");
            if (ticket_publish_storage_ && !ticket_publish_storage_->requireInput(execution.nativeStream()))
                throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN ticket descriptor join failed");
            for (const auto &in : inputs_) execution.requirePreparedInput(in.tensor);
            for (const auto &out : outputs_) execution.requirePreparedOutput(out.tensor);
            mapped_gv::launchCUDAMappedGroupedVerifierHCFFN(*admission_, execution.nativeStream(), workspace_id_);
            for (const auto &out : outputs_) execution.publish(out.tensor);
            PerfStatsCollector::addCounter("qfn_cuda_megakernel",
                "cuda_mapped_grouped_verifier_hc_ffn_launched", 1.0,
                "graph_capture", device().toString(),
                {{"layer", std::to_string(decl_.layer)},
                 {"rows", std::to_string(decl_.rows)},
                 {"dispatch_lanes", std::to_string(admission_->invocation.dispatch_lane_count)},
                 {"compat", admission_->shard == mapped_gv::PrefillHCFFNCodebookShard::GeneralCompat ? "1" : "0"},
                 {"grid", std::to_string(admission_->grid)}});
            return true;
        }

        std::uint64_t graphCaptureVariantSignature() const override
        {
            std::uint64_t h = kFNV1a64OffsetBasis ^ 0x4d4756484346464eULL;
            auto mix = [&](std::uint64_t v) { h = (h ^ v) * kFNV1a64Prime; };
            mix(static_cast<std::uint64_t>(decl_.layer));
            mix(static_cast<std::uint64_t>(decl_.rows));
            mix(static_cast<std::uint64_t>(decl_.hidden));
            mix(static_cast<std::uint64_t>(decl_.low_rank));
            mix(static_cast<std::uint64_t>(decl_.routed_intermediate));
            mix(static_cast<std::uint64_t>(decl_.top_k));
            mix(static_cast<std::uint64_t>(decl_.route_publication));
            mix(static_cast<std::uint64_t>(decl_.runtime_projection));
            mix(static_cast<std::uint64_t>(decl_.ticket_publish.has_value()));
            mix(decl_.routed_gate_up_codebook_mask);
            mix(decl_.routed_down_codebook_mask);
            mix(static_cast<std::uint64_t>(decl_.routed_has_floating));
            mix(static_cast<std::uint64_t>(decl_.hc_activation.has_value()));
            mix(static_cast<std::uint64_t>(decl_.prev_write.has_value()));
            mix(static_cast<std::uint64_t>(decl_.injection.has_value()));
            mix(static_cast<std::uint64_t>(decl_.shared.has_value()));
            mix(static_cast<std::uint64_t>(decl_.dispatch.has_value()));
            mix(static_cast<std::uint64_t>(decl_.node_local_publish.has_value()));
            mix(static_cast<std::uint64_t>(
                decl_.node_local_publish &&
                decl_.node_local_publish->reduce_params.node_local_shared_expert_output != nullptr));
            mix(static_cast<std::uint64_t>(decl_.collect_decode_histogram));
            if (decl_.dispatch)
            {
                mix(decl_.dispatch->lanes.size());
                mix(decl_.dispatch->stage_ordinal);
                for (const auto &lane : decl_.dispatch->lanes)
                {
                    mix(static_cast<std::uint64_t>(lane.target_participant_id));
                    mix(reinterpret_cast<std::uintptr_t>(lane.control_device));
                    mix(reinterpret_cast<std::uintptr_t>(lane.grant_device));
                    mix(reinterpret_cast<std::uintptr_t>(lane.shared_dispatch_hidden_rows_fp32));
                    mix(static_cast<std::uint64_t>(lanePrefillWirePolicy(lane)));
                }
            }
            if (admission_)
            {
                mix(static_cast<std::uint64_t>(admission_->shard));
                mix(admission_->grid);
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.scratch));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.live_rows));
                mix(reinterpret_cast<std::uintptr_t>(admission_->invocation.dispatch_lanes));
                mix(static_cast<std::uint64_t>(admission_->invocation.hc_down.encoding));
                mix(static_cast<std::uint64_t>(admission_->invocation.hc_up_float.encoding));
                mix(static_cast<std::uint64_t>(admission_->invocation.shared_gate.encoding));
                mix(workspace_id_);
            }
            return h ? h : 1u;
        }

        void invalidateKernelDynamicState() override
        {
            admission_.reset();
            scratch_.reset();
            dispatch_storage_.reset();
            ticket_publish_storage_.reset();
            for (auto &in : inputs_) in.lease.reset();
            for (auto &out : outputs_) out.lease.reset();
            prepared_stream_ = nullptr;
            workspace_id_ = 0;
        }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addScalarInt("cuda_mapped_grouped_verifier_hc_ffn", 1);
            info.addScalarInt("layer", decl_.layer);
            info.addOutput("route_partials", decl_.compute.canonical_route_contributions,
                decl_.rows * decl_.top_k, decl_.hidden);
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

        void prepareInlineDispatchDescriptors(
            mapped_gv::MappedGroupedVerifierHCFFNInvocation &inv,
            void *stream)
        {
            const auto &ds = *decl_.dispatch;
            const auto &lanes = ds.lanes;
            if (lanes.empty()) return;

            if (ds.stage_ordinal == 0u)
            {
                IBackend *backend = getBackendFor(device());
                for (const auto &lane : lanes)
                {
                    if (lane.grant_initialization_event)
                    {
                        if (!backend || !backend->streamWaitEvent(stream, lane.grant_initialization_event, device().gpu_ordinal()))
                            throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN failed to join grant initialization");
                    }
                }
            }

            const std::uint32_t bank = moeOverlayActivationBufferIndex(ds.stage_ordinal);
            const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
                moeOverlayActivationBufferVisit(ds.stage_ordinal));
            std::vector<mapped_gv::MappedDispatchLaneDescriptor> host_descs;
            host_descs.reserve(lanes.size());
            bool any_begin_original = false;
            bool any_shared_hidden = false;

            const bool single_row_shared_fp32 =
                ds.physical_rows == 1 && lanes.size() > 1u && lanes.size() <= 32u &&
                lanes.front().shared_dispatch_hidden_rows_fp32 != nullptr &&
                lanes.front().shared_dispatch_controls_device != nullptr &&
                moeOverlayWirePolicyUsesSharedSingleRowHidden(lanePrefillWirePolicy(lanes.front())) &&
                std::all_of(lanes.begin(), lanes.end(), [&](const auto &lane) {
                    return lane.shared_dispatch_hidden_rows_fp32 ==
                               lanes.front().shared_dispatch_hidden_rows_fp32 &&
                           lane.shared_dispatch_controls_device != nullptr &&
                           lane.shared_dispatch_consumer_count == lanes.size() &&
                           lanePrefillWirePolicy(lane) == lanePrefillWirePolicy(lanes.front());
                });

            for (std::size_t li = 0u; li < lanes.size(); ++li)
            {
                const auto &lane = lanes[li];
                const auto payload = lane.dispatchPayload(ds.physical_rows);
                if (!payload.valid())
                    throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN invalid dispatch payload view");

                auto pkt_view = payload.packet;
                auto hidden_layout = payload.selection.layout;
                bool uses_shared = payload.selection.usesSharedPhysicalRows();
                bool publishes_shared = false;
                std::uint32_t shared_target_count = 0u;
                if (uses_shared)
                {
                    any_shared_hidden = true;
                    if (ds.batch_transaction)
                    {
                        publishes_shared = ds.batch_transaction->lanePublishesSharedDispatchPayload(li);
                        if (publishes_shared)
                            shared_target_count = static_cast<std::uint32_t>(
                                ds.batch_transaction->sharedDispatchPayloadLaneCount(li));
                    }
                    else
                    {
                        publishes_shared = true;
                        shared_target_count = lane.shared_dispatch_consumer_count;
                    }
                }
                else if (single_row_shared_fp32)
                {
                    // Paired GPU followers (e.g. ROCm/CUDA mapped followers) read the shared
                    // 10 KB single-row FP32 vector when `shared_dispatch_consumer_count > 1`
                    // under `FixedPoint32Adaptive16`; write it ONCE via lane 0 instead of N
                    // redundant per-lane PCIe copies.
                    pkt_view.hidden_rows_fp32 = lane.shared_dispatch_hidden_rows_fp32;
                    hidden_layout = MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows;
                    uses_shared = true;
                    any_shared_hidden = true;
                    publishes_shared = (li == 0u);
                    shared_target_count = publishes_shared ? lane.shared_dispatch_consumer_count : 0u;
                }

                const auto pub_resolved = TransferEngine::instance().bindMappedTimelineKernelPublish64(
                    *lane.mapped_region, lane.dispatch_signal_offsets[bank], timeline, lane.device);
                MoEOverlayActivationTimelinePublishDeviceBinding publication{
                    .signal = pub_resolved.deviceSignal(),
                    .value = pub_resolved.value(),
                };
                if (!publication.valid())
                    throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN failed to bind dispatch timeline publish");

                MoEOverlayActivationTimelineWaitDeviceBinding admission_wait{};
                bool has_adm_wait = false;
                if (ds.stage_ordinal == 0u)
                {
                    const auto wait_resolved = TransferEngine::instance().bindMappedTimelineKernelWait64(
                        *lane.mapped_region, lane.admission_signal_offset,
                        kMoEOverlayActivationAdmissionTimeline, lane.device);
                    admission_wait = {
                        .signal = wait_resolved.deviceSignal(),
                        .value = wait_resolved.value(),
                    };
                    if (!admission_wait.valid())
                        throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN failed to bind stage-0 admission wait");
                    has_adm_wait = true;
                }

                MoEOverlayOriginalNativeBeginLaunch begin_orig{};
                bool has_begin_orig = false;
                if (ds.stage_ordinal == 0u && lane.original_invocations.deviceOwned())
                {
                    begin_orig = {
                        .original_invocations = lane.original_invocations,
                        .control = lane.control_device,
                        .grant = lane.grant_device,
                        .physical_rows = ds.physical_rows,
                        .retained_stage_count = lane.retained_stage_count,
                    };
                    has_begin_orig = true;
                    any_begin_original = true;
                }

                const MoEOverlayJointRouteTarget joint_target =
                    li < ds.joint_route_targets.size() ? ds.joint_route_targets[li] : MoEOverlayJointRouteTarget{};

                MoEOverlayActivationDispatchPackLaunch pkt{
                    .hidden_rows_fp32 = inv.hc_mixed_out,
                    .route_expert_ids_fp32 = inv.routing_indices_out,
                    .route_weights = inv.routing_weights_out,
                    .placement = ds.placement,
                    .joint_route_target = joint_target,
                    .active_row_count_device = ds.active_row_count_device ? ds.active_row_count_device : inv.live_rows,
                    .packet = pkt_view,
                    .hidden_payload_layout = hidden_layout,
                    .control = lane.control_device,
                    .grant = lane.grant_device,
                    .target_participant_id = lane.target_participant_id,
                    .original_invocations = lane.original_invocations,
                    .retained_stage_count = lane.retained_stage_count,
                    .physical_rows = ds.physical_rows,
                    .stage_ordinal = ds.stage_ordinal,
                    .model_layer_index = ds.model_layer_index,
                    .shared_row_controls = publishes_shared ? lane.shared_dispatch_controls_device : nullptr,
                    .shared_row_target_count = shared_target_count,
                    .shared_row_writer = publishes_shared,
                    .prefill_wire_policy = lanePrefillWirePolicy(lane),
                };

                mapped_gv::MappedDispatchLaneDescriptor desc{};
                std::memset(&desc, 0, sizeof(desc));
                desc.packet = pkt;
                desc.publication = publication;
                desc.admission_wait = admission_wait;
                desc.begin_original = begin_orig;
                desc.has_begin_original = has_begin_orig ? 1u : 0u;
                desc.has_admission_wait = has_adm_wait ? 1u : 0u;
                desc.publishes_shared_hidden = publishes_shared ? 1u : 0u;
                desc.uses_shared_physical_hidden = uses_shared ? 1u : 0u;
                host_descs.push_back(desc);
            }

            const std::size_t bytes = host_descs.size() * sizeof(mapped_gv::MappedDispatchLaneDescriptor);
            const std::size_t words = bytes / sizeof(std::int32_t);
            dispatch_storage_ = std::make_shared<MoEOverlayPersistentGraphStorage>(
                MoEOverlayPersistentGraphStorage::Config{
                    .device = device(),
                    .type = MoEOverlayGraphStorageType::Int32,
                    .shape = {words},
                    .immutable_input = true,
                    .identity = "cuda_mapped_gv_hcffn_dispatch_lanes_l" + std::to_string(decl_.layer),
                });
            if (!dispatch_storage_->publishImmutableBytes(host_descs.data(), bytes, stream) ||
                !dispatch_storage_->deviceData())
                throw std::runtime_error("RetainedCUDAMappedGroupedVerifierHCFFN failed to publish dispatch descriptors");

            inv.dispatch_lanes = static_cast<const mapped_gv::MappedDispatchLaneDescriptor *>(dispatch_storage_->deviceData());
            inv.dispatch_lane_count = static_cast<std::uint32_t>(host_descs.size());
            inv.dispatch_has_begin_original = any_begin_original;
            inv.dispatch_uses_shared_physical_hidden = any_shared_hidden;
        }

        void validateStorage(void *stream) const
        {
            if (!admission_ || !workspace_ || workspace_->id() != workspace_id_ ||
                prepared_stream_ != stream || !scratch_ ||
                scratch_->data() != admission_->invocation.scratch)
                throw std::logic_error("RetainedCUDAMappedGroupedVerifierHCFFN workspace/stream identity changed");
            auto *runtime_table = dynamic_cast<DeviceMoERuntimeTable *>(decl_.compute.moe_runtime_table);
            if (!runtime_table || runtime_table->deviceLayerState(decl_.layer) != admission_->invocation.runtime_layer)
                throw std::logic_error("RetainedCUDAMappedGroupedVerifierHCFFN runtime layer storage changed");
            for (const auto &in : inputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*in.lease, *in.tensor, device(), in.bytes);
            for (const auto &out : outputs_)
                TransferEngine::instance().requireCapturedDeviceStorage(*out.lease, *out.tensor, device(), out.bytes);
        }

        DeviceMoELayerRuntime *runtimeLayerForHistogram() const noexcept
        {
            auto *runtime_table =
                dynamic_cast<DeviceMoERuntimeTable *>(decl_.compute.moe_runtime_table);
            return runtime_table ? runtime_table->deviceLayerState(decl_.layer) : nullptr;
        }

        MappedGroupedVerifierDeclaration decl_;
        std::vector<Port> inputs_;
        std::vector<Port> outputs_;
        std::vector<TensorBase *> weights_;
        DeviceWorkspaceManager *workspace_ = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> scratch_;
        std::shared_ptr<MoEOverlayPersistentGraphStorage> dispatch_storage_;
        std::shared_ptr<MoEOverlayPersistentGraphStorage> ticket_publish_storage_;
        std::unique_ptr<IMoEKernel> histogram_kernel_;
        void *prepared_stream_ = nullptr;
        std::uint64_t workspace_id_ = 0;
        std::optional<mapped_gv::MappedGroupedVerifierHCFFNAdmission> admission_;
    };
} // namespace
#endif // HAVE_CUDA

bool lowerCUDAMappedGroupedVerifierHCFFN(ComputeGraph &graph, const std::string &previous_write_node)
{
#ifdef HAVE_CUDA
    using HC = Qwen4ExpPrimitiveStage;
    const auto reject = [&](const char *reason) -> bool {
        LOG_DEBUG("[lowerCUDAMappedGroupedVerifierHCFFN] Skip at " << previous_write_node << ": " << reason);
        return false;
    };

    const auto *boundary = graph.getNode(previous_write_node);
    const auto *boundary_prim = boundary ? dynamic_cast<const HC *>(boundary->stage.get()) : nullptr;
    if (!boundary || !boundary->device.is_cuda() || !boundary_prim ||
        !std::holds_alternative<HC::ResidualWrite>(boundary_prim->getParams().operation))
        return false;

    const auto waveAbsorbable = [](const ComputeNode *n) -> bool {
        if (!n || n->heterogeneous_ticket_unit_contract)
            return false;
        if (!n->graph_capture_wave)
            return true;
        return n->graph_capture_wave->participation == GraphCaptureWaveParticipation::Active;
    };

    const auto order = graph.getExecutionOrder();
    const auto depends = [](const ComputeNode &node, const std::string &producer) {
        return std::find(node.dependencies.begin(), node.dependencies.end(), producer) != node.dependencies.end();
    };

    const ComputeNode *norm_node = nullptr;
    const ComputeNode *read_node = nullptr;
    for (const auto &name : order)
    {
        const auto *node = graph.getNode(name);
        const auto *prim = node ? dynamic_cast<const HC *>(node->stage.get()) : nullptr;
        if (!prim || node->device != boundary->device) continue;
        if (depends(*node, previous_write_node) && std::holds_alternative<HC::BranchRMSNorm>(prim->getParams().operation))
        {
            if (norm_node) return reject("multiple_branch_norm");
            norm_node = node;
        }
        if (norm_node && depends(*node, norm_node->name) && std::holds_alternative<HC::ResidualRead>(prim->getParams().operation))
        {
            if (read_node) return reject("multiple_hc_read");
            read_node = node;
        }
    }
    if (!norm_node || !read_node) return false;

    const auto &mixed = std::get<HC::ResidualRead>(static_cast<const HC &>(*read_node->stage).getParams().operation).output;
    const MoERoutingStage *router_stage = nullptr;
    const SharedExpertFFNStage *shared_stage = nullptr;
    std::string router_name, shared_name;
    for (const auto &name : order)
    {
        const auto *node = graph.getNode(name);
        if (!node || node->device != read_node->device) continue;
        if (depends(*node, read_node->name))
        {
            if (const auto *r = dynamic_cast<const MoERoutingStage *>(node->stage.get());
                r && r->declaration().input == mixed.tensor)
            {
                if (router_stage) return reject("multiple_routers");
                router_stage = r;
                router_name = name;
            }
            if (const auto *s = dynamic_cast<const SharedExpertFFNStage *>(node->stage.get());
                s && s->declaration().input == mixed.tensor)
            {
                if (shared_stage) return reject("multiple_shared");
                shared_stage = s;
                shared_name = name;
            }
        }
    }
    if (!router_stage) return reject("missing_router");

    // Discover optional colocated CPU ticket publish + mapped dispatch pack (batch or 1..N chained single-lane).
    std::optional<MoEOverlayTicketPublishStage::Params> absorbed_ticket;
    std::string ticket_publish_name;
    std::vector<const ComputeNode *> dispatch_nodes;
    for (const auto &name : order)
    {
        const auto *node = graph.getNode(name);
        if (!node || node->device != read_node->device || !waveAbsorbable(node)) continue;
        if (node->stage->type() == ComputeStageType::MOE_OVERLAY_TICKET_PUBLISH &&
            depends(*node, router_name))
        {
            const auto *tp = dynamic_cast<const MoEOverlayTicketPublishStage *>(node->stage.get());
            if (!tp || absorbed_ticket || tp->params().retained_hosted_dispatch.has_value() ||
                !tp->params().ticket_storage ||
                tp->params().hidden != mixed.tensor ||
                tp->params().routing_indices != router_stage->declaration().output_indices ||
                tp->params().routing_weights != router_stage->declaration().output_weights)
                return reject("unsupported_cpu_ticket_publish");
            absorbed_ticket = tp->params();
            ticket_publish_name = name;
        }
        else if (node->stage->type() == ComputeStageType::MOE_OVERLAY_ACTIVATION_DISPATCH_PACK)
        {
            const bool follows_router = depends(*node, router_name) ||
                (!ticket_publish_name.empty() && depends(*node, ticket_publish_name));
            const bool follows_prev_dispatch = !dispatch_nodes.empty() &&
                depends(*node, dispatch_nodes.back()->name);
            if (follows_router || follows_prev_dispatch)
            {
                const bool is_batch =
                    dynamic_cast<const MoEOverlayActivationDispatchPackBatchStage *>(node->stage.get()) != nullptr;
                if (is_batch && !dispatch_nodes.empty())
                    return reject("multiple_dispatch_pack_stages");
                if (!dispatch_nodes.empty() &&
                    dynamic_cast<const MoEOverlayActivationDispatchPackBatchStage *>(
                        dispatch_nodes.front()->stage.get()) != nullptr)
                    return reject("multiple_dispatch_pack_stages");
                dispatch_nodes.push_back(node);
            }
        }
    }
    const ComputeNode *const dispatch_terminal =
        dispatch_nodes.empty() ? nullptr : dispatch_nodes.back();

    // Discover continuation-local MoEExpertComputeStage (Apportioned) OR MoEIntermediateShardStage (TensorSharded RouteSlots).
    const MoEExpertComputeStage *compute_stage = nullptr;
    std::optional<MoEIntermediateShardRouteSlotStageInfo> shard_info;
    std::string compute_name;
    for (const auto &name : order)
    {
        const auto *node = graph.getNode(name);
        if (!node || node->device != read_node->device) continue;
        const bool feeds_compute = depends(*node, router_name) ||
            (!ticket_publish_name.empty() && depends(*node, ticket_publish_name)) ||
            (dispatch_terminal && depends(*node, dispatch_terminal->name));
        if (!feeds_compute) continue;
        if (const auto info = inspectMoEIntermediateShardRouteSlotStage(node->stage.get());
            info && info->params &&
            (info->weight_format == DeviceMoEWeightFormat::NativeQuantised ||
             deviceMoEWeightFormatIsFloating(info->weight_format)) &&
            info->params->router_node == router_name &&
            info->params->rows >= 1 && info->params->rows <= mapped_gv::kMaxVerifierRows)
        {
            if (compute_stage || shard_info) return reject("multiple_local_compute");
            shard_info = *info;
            compute_name = name;
        }
        else if (const auto *comp = dynamic_cast<const MoEExpertComputeStage *>(node->stage.get());
            comp && comp->declaration().input == mixed.tensor &&
            comp->declaration().moe_runtime_table != nullptr &&
            comp->declaration().canonical_route_contributions != nullptr &&
            comp->declaration().canonical_route_layout == MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots &&
            (comp->declaration().weight_descriptor_source == MoEDecodeDescriptorSource::RuntimePlacementTable ||
             comp->declaration().weight_descriptor_source == MoEDecodeDescriptorSource::StaticDescriptorTable))
        {
            if (compute_stage || shard_info) return reject("multiple_local_compute");
            compute_stage = comp;
            compute_name = name;
        }
    }
    if (!compute_stage && !shard_info) return reject("no_mapped_continuation_compute");

    // Also detect shared_stage if it depended on ticket_publish or dispatch_terminal rather than read_node directly.
    if (!shared_stage && (dispatch_terminal || !ticket_publish_name.empty()))
    {
        for (const auto &name : order)
        {
            const auto *node = graph.getNode(name);
            if (!node || node->device != read_node->device) continue;
            if ((dispatch_terminal && depends(*node, dispatch_terminal->name)) ||
                (!ticket_publish_name.empty() && depends(*node, ticket_publish_name)))
            {
                if (const auto *s = dynamic_cast<const SharedExpertFFNStage *>(node->stage.get());
                    s && s->declaration().input == mixed.tensor)
                {
                    if (shared_stage) return reject("multiple_shared_after_dispatch");
                    shared_stage = s;
                    shared_name = name;
                }
            }
        }
    }

    const auto &rp = router_stage->declaration();
    MoEExpertComputeStage::Params synthetic_cp{};
    if (shard_info)
    {
        const auto &sp = *shard_info->params;
        synthetic_cp.device_id = read_node->device;
        synthetic_cp.layer_idx = shard_info->layer;
        synthetic_cp.seq_len = sp.rows;
        synthetic_cp.d_model = shard_info->d_model;
        synthetic_cp.expert_intermediate = shard_info->local_intermediate;
        synthetic_cp.num_experts = rp.num_experts;
        synthetic_cp.top_k = sp.top_k;
        synthetic_cp.input = dynamic_cast<TensorBase *>(sp.hidden.tensor);
        synthetic_cp.input_buffer_id = sp.hidden.id;
        synthetic_cp.moe_runtime_table = sp.runtime;
        synthetic_cp.canonical_route_contributions = dynamic_cast<TensorBase *>(sp.route_partials.tensor);
        synthetic_cp.canonical_route_contributions_buffer_id = sp.route_partials.id;
        synthetic_cp.canonical_route_layout = MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots;
        synthetic_cp.canonical_route_arithmetic = MoECanonicalRouteArithmeticPolicy::UnweightedExpertRowThenOrderedFMA;
        synthetic_cp.routed_row_execution_policy = sp.row_policy;
        synthetic_cp.use_runtime_row_grouping = (sp.rows > 1);
        synthetic_cp.grouped_verifier_histogram_role = rp.grouped_verifier_histogram_role;
        if (!synthetic_cp.input || !synthetic_cp.canonical_route_contributions || !synthetic_cp.moe_runtime_table)
            return reject("shard_binding_incomplete");
    }
    const auto &cp = compute_stage ? compute_stage->declaration() : synthetic_cp;
    const int M = cp.seq_len;
    const int H = cp.d_model;
    const int Fr = cp.expert_intermediate;
    if (M < 1 || M > mapped_gv::kMaxVerifierRows ||
        H <= 0 || (H % 64) != 0 || Fr <= 0 || (Fr % 32) != 0 ||
        rp.num_experts <= 0 || rp.num_experts > static_cast<int>(kDeviceMoEMaxExperts) ||
        rp.top_k <= 0 || rp.top_k > static_cast<int>(kDeviceMoEMaxTopK) ||
        rp.top_k != cp.top_k || rp.num_experts != cp.num_experts ||
        rp.owned_rows.has_value() || rp.device_rebalance_route_apply ||
        !rp.gate_weights ||
        (rp.gate_weights->native_type() != TensorType::FP32 &&
         rp.gate_weights->native_type() != TensorType::FP16 &&
         rp.gate_weights->native_type() != TensorType::BF16) ||
        mixed.byteOffset != 0 || cp.input_buffer_id != mixed.buffer)
        return reject("params_or_geometry_mismatch");

    if (cp.canonical_route_arithmetic != MoECanonicalRouteArithmeticPolicy::PreweightedContributionThenOrderedAdd &&
        cp.canonical_route_arithmetic != MoECanonicalRouteArithmeticPolicy::UnweightedExpertRowThenOrderedFMA)
        return reject("unsupported_canonical_route_arithmetic");

    if (shared_stage)
    {
        const auto &sh = shared_stage->declaration();
        if (sh.input != mixed.tensor || !sh.output || (sh.intermediate % 32) != 0 ||
            !sh.prepared_store || !sh.prepared_ref_gate || !sh.prepared_ref_up || !sh.prepared_ref_down)
            return reject("shared_params_mismatch");
    }

    // Resolve all prepared routed expert codebooks (complete 19-codebook + Q8_0 + FP16/BF16/FP32 coverage).
    std::uint64_t gu_mask = 0u, dn_mask = 0u;
    bool routed_has_floating = false;
    if (shard_info)
    {
        if (deviceMoEWeightFormatIsFloating(shard_info->weight_format))
        {
            routed_has_floating = true;
        }
        else
        {
            gu_mask = shard_info->routed_gate_up_codebook_mask;
            dn_mask = shard_info->routed_down_codebook_mask;
        }
    }
    else
    {
        for (std::size_t e = 0; e < cp.prepared_gate_gemm.size(); ++e)
        {
            if (!cp.prepared_gate_gemm[e] || !cp.prepared_up_gemm[e] || !cp.prepared_down_gemm[e])
                continue;
            DeviceMoEExpertDescriptor desc{};
            if (!exportDeviceMoEExpertWeightDescriptors(
                    cp.prepared_gate_gemm[e], cp.prepared_up_gemm[e], cp.prepared_down_gemm[e],
                    H, Fr, desc))
                return reject("unsupported_routed_expert_format");
            if (deviceMoEWeightFormatIsFloating(desc.weight_format))
            {
                routed_has_floating = true;
                continue;
            }
            if (desc.weight_format != DeviceMoEWeightFormat::NativeQuantised ||
                !isSupportedNativeCodebook(desc.gate.codebook_id) ||
                !isSupportedNativeCodebook(desc.up.codebook_id) ||
                !isSupportedNativeCodebook(desc.down.codebook_id))
                return reject("unsupported_routed_expert_format");
            gu_mask |= (1ULL << desc.gate.codebook_id);
            gu_mask |= (1ULL << desc.up.codebook_id);
            dn_mask |= (1ULL << desc.down.codebook_id);
        }
    }
    if (!routed_has_floating && (gu_mask == 0u || dn_mask == 0u))
    {
        if (cp.gate_exps &&
            (cp.gate_exps->native_type() == TensorType::FP16 ||
             cp.gate_exps->native_type() == TensorType::BF16 ||
             cp.gate_exps->native_type() == TensorType::FP32))
        {
            routed_has_floating = true;
        }
    }

    // Validate HC region (Write -> BranchRMSNorm -> [Inj] -> HCDown -> [ResidualDown] -> HCUp -> HCRead).
    Qwen4ExpFullNativeHCRegion region;
    try
    {
        region = Qwen4ExpHyperconnectionBuilder::describeFullNativeReadRegion(
            graph, previous_write_node, read_node->name,
            Qwen4ExpHCInjectionOwnership::DiscoverInRegion,
            Qwen4ExpProjectionArithmetic::DecodeEquivalentVerifier);
    }
    catch (const std::exception &e)
    {
        return reject(e.what());
    }
    if (region.injection == graph.terminalNode())
        region.injection.clear();

    const auto *down_node = graph.getNode(region.down);
    const auto *up_node = graph.getNode(region.up);
    if (!down_node || !up_node) return reject("missing_hc_down_up");
    const auto *norm_prim = dynamic_cast<const HC *>(norm_node->stage.get());
    const auto *read_prim = dynamic_cast<const HC *>(read_node->stage.get());
    const auto *down_stage = dynamic_cast<const GEMMStage *>(down_node->stage.get());
    const auto *up_stage = dynamic_cast<const GEMMStage *>(up_node->stage.get());
    if (!norm_prim || !read_prim || !down_stage || !up_stage) return reject("hc_stage_cast_failed");
    const auto *norm_op = std::get_if<HC::BranchRMSNorm>(&norm_prim->getParams().operation);
    const auto *read_op = std::get_if<HC::ResidualRead>(&read_prim->getParams().operation);
    const auto *prev_write_op = std::get_if<HC::ResidualWrite>(&boundary_prim->getParams().operation);
    if (!norm_op || !read_op || !prev_write_op) return reject("hc_op_variant_mismatch");

    const auto &dp = down_stage->getParams();
    const auto &up = up_stage->getParams();
    const bool hc_up_two_term =
        (up.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8) &&
        up.hc_residual_down.has_value() && region.activation.empty();
    std::optional<HC::ResidualDown> hc_act_op;
    if (!hc_up_two_term)
    {
        if (region.activation.empty()) return reject("hc_missing_activation");
        const auto *act_node = graph.getNode(region.activation);
        const auto *act_prim = act_node ? dynamic_cast<const HC *>(act_node->stage.get()) : nullptr;
        const auto *act = act_prim ? std::get_if<HC::ResidualDown>(&act_prim->getParams().operation) : nullptr;
        if (!act || act_prim->getParams().rows.capacity != M || act->lowRank != dp.n ||
            act->input.byteOffset != 0 || act->output.byteOffset != 0 ||
            !up.B || (up.B->native_type() != TensorType::FP16 &&
                      up.B->native_type() != TensorType::BF16 &&
                      up.B->native_type() != TensorType::FP32))
            return reject("hc_invalid_floating_activation");
        hc_act_op = *act;
    }
    if (norm_prim->getParams().rows.capacity != M ||
        boundary_prim->getParams().rows.capacity != M ||
        dp.m != M || up.m != M || dp.n <= 0 || (dp.n % 32) != 0 ||
        dp.k != 4 * H || up.n != 4 * H || up.k != dp.n ||
        !dp.C || !dp.c_buffer_id || !up.C || !up.c_buffer_id ||
        !dp.prepared_store || !dp.prepared_ref || !up.prepared_store || !up.prepared_ref ||
        norm_op->input.byteOffset != 0 || norm_op->output.byteOffset != 0 ||
        read_op->gateLogits.byteOffset != 0 ||
        prev_write_op->output.tensor != norm_op->input.tensor ||
        prev_write_op->output.buffer != norm_op->input.buffer ||
        prev_write_op->output.byteOffset != 0 || prev_write_op->residual.byteOffset != 0 ||
        prev_write_op->block.byteOffset != 0 || prev_write_op->gateLogits.byteOffset != 0)
        return reject("hc_shape_mismatch");

    if (!checkNativeEngineSupported(dp.prepared_store->gemmKernel(*dp.prepared_ref), dp.n, 4 * H, true) ||
        !checkNativeEngineSupported(up.prepared_store->gemmKernel(*up.prepared_ref), 4 * H, dp.n, true))
        return reject("hc_engine_unsupported");

    if (shared_stage)
    {
        const auto &sh = shared_stage->declaration();
        if (!checkNativeEngineSupported(sh.prepared_store->gemmKernel(*sh.prepared_ref_gate), sh.intermediate, H, true) ||
            !checkNativeEngineSupported(sh.prepared_store->gemmKernel(*sh.prepared_ref_up), sh.intermediate, H, true) ||
            !checkNativeEngineSupported(sh.prepared_store->gemmKernel(*sh.prepared_ref_down), H, sh.intermediate, true))
            return reject("shared_engine_unsupported");
    }

    auto engineIsFloating = [&](ITensorGemm *eng, int n, int k) -> bool {
        mapped_gv::PrefillMatrixOperand fop{};
        return exportMappedVerifierFloatOperand(eng, n, k, fop);
    };
    const bool any_hc_or_shared_floating =
        engineIsFloating(dp.prepared_store->gemmKernel(*dp.prepared_ref), dp.n, 4 * H) ||
        engineIsFloating(up.prepared_store->gemmKernel(*up.prepared_ref), 4 * H, dp.n) ||
        (shared_stage &&
         (engineIsFloating(shared_stage->declaration().prepared_store->gemmKernel(*shared_stage->declaration().prepared_ref_gate),
                           shared_stage->declaration().intermediate, H) ||
          engineIsFloating(shared_stage->declaration().prepared_store->gemmKernel(*shared_stage->declaration().prepared_ref_up),
                           shared_stage->declaration().intermediate, H) ||
          engineIsFloating(shared_stage->declaration().prepared_store->gemmKernel(*shared_stage->declaration().prepared_ref_down),
                           H, shared_stage->declaration().intermediate)));
    if (!routed_has_floating && (gu_mask == 0u || dn_mask == 0u))
    {
        if (any_hc_or_shared_floating)
        {
            // Dynamic movement with 0 initially resident experts on a FloatMixed layer (UD-Q8_K_XL / BF16):
            // route through FloatMixed dynamic per-expert dispatch (supports both floating & Q8_0 experts).
            routed_has_floating = true;
        }
        else
        {
            // Dynamic movement with 0 initially resident experts on a pure quantized layer:
            // dispatch GeneralCompat covering all 19 codebooks cleanly.
            gu_mask = ~std::uint64_t{0};
            dn_mask = ~std::uint64_t{0};
        }
    }
    if (routed_has_floating || any_hc_or_shared_floating)
    {
        const std::uint64_t non_q8_mask = ~(std::uint64_t{1} << 19);
        if ((gu_mask & non_q8_mask) != 0u || (dn_mask & non_q8_mask) != 0u)
            return reject("unsupported_exotic_float_non_q8_mapped_mix");
    }

    std::optional<GEMMStage::Params> inj_params;
    if (!region.injection.empty())
    {
        const auto *inj_node = graph.getNode(region.injection);
        const auto *inj_stage = inj_node ? dynamic_cast<const GEMMStage *>(inj_node->stage.get()) : nullptr;
        if (!inj_stage) return reject("hc_injection_cast_failed");
        const auto &ip = inj_stage->getParams();
        if (ip.m != M || ip.n != 4 || ip.k != 4 * H || !ip.C || !ip.c_buffer_id ||
            !ip.prepared_store || !ip.prepared_ref ||
            !checkNativeEngineSupported(ip.prepared_store->gemmKernel(*ip.prepared_ref), 4, 4 * H, true))
            return reject("hc_injection_unsupported");
        inj_params = ip;
    }

    // Extract optional absorbed dispatch pack (batch or 1..N single-lane).
    std::optional<AbsorbedDispatchSpec> absorbed_dispatch;
    if (!dispatch_nodes.empty())
    {
        if (const auto *batch = dynamic_cast<const MoEOverlayActivationDispatchPackBatchStage *>(
                dispatch_nodes.front()->stage.get()))
        {
            const auto &bp = batch->getParams();
            if (!bp.transaction || bp.hidden != mixed.tensor ||
                bp.routing_indices != rp.output_indices || bp.routing_weights != rp.output_weights ||
                bp.transaction->physicalRows() != M)
                return reject("dispatch_batch_binding_mismatch");
            absorbed_dispatch = AbsorbedDispatchSpec{
                .batch_transaction = bp.transaction,
                .lanes = bp.transaction->lanes(),
                .placement = bp.placement,
                .joint_route_targets = bp.joint_route_targets,
                .active_row_count_device = bp.active_row_count_device,
                .physical_rows = bp.transaction->physicalRows(),
                .stage_ordinal = bp.transaction->stageOrdinal(),
                .model_layer_index = bp.transaction->modelLayerIndex(),
            };
        }
        else
        {
            for (const auto *dn : dispatch_nodes)
            {
                const auto *single = dynamic_cast<const MoEOverlayActivationDispatchPackStage *>(dn->stage.get());
                if (!single)
                    return reject("unknown_dispatch_pack_stage");
                const auto &sp = single->getParams();
                if (sp.hidden != mixed.tensor ||
                    sp.routing_indices != rp.output_indices || sp.routing_weights != rp.output_weights ||
                    sp.physical_rows != M)
                    return reject("dispatch_single_binding_mismatch");
                if (!absorbed_dispatch)
                {
                    absorbed_dispatch = AbsorbedDispatchSpec{
                        .batch_transaction = nullptr,
                        .lanes = {sp.lane},
                        .placement = sp.placement,
                        .joint_route_targets = {sp.joint_route_target},
                        .active_row_count_device = sp.active_row_count_device,
                        .physical_rows = sp.physical_rows,
                        .stage_ordinal = sp.stage_ordinal,
                        .model_layer_index = sp.model_layer_index,
                    };
                }
                else
                {
                    if (sp.stage_ordinal != absorbed_dispatch->stage_ordinal ||
                        sp.model_layer_index != absorbed_dispatch->model_layer_index ||
                        sp.active_row_count_device != absorbed_dispatch->active_row_count_device ||
                        std::memcmp(&sp.placement, &absorbed_dispatch->placement, sizeof(sp.placement)) != 0)
                        return reject("dispatch_single_chain_mismatch");
                    absorbed_dispatch->lanes.push_back(sp.lane);
                    absorbed_dispatch->joint_route_targets.push_back(sp.joint_route_target);
                }
            }
        }
    }

    // Optionally absorb non-root MappedSparse peer publish if directly chained after local compute.
    // Preserve BeforeManualBoundary on compute_node when heterogeneous ticket segmentation is active.
    const ComputeNode *compute_node = graph.getNode(compute_name);
    std::optional<AbsorbedNodeLocalPublishSpec> absorbed_nl_pub;
    std::string nl_pub_name;
    if (!absorbed_dispatch && !absorbed_ticket &&
        compute_node && !compute_node->heterogeneous_ticket_unit_contract)
    {
        for (const auto &name : order)
        {
            const auto *node = graph.getNode(name);
            if (!node || node->device != read_node->device || !waveAbsorbable(node)) continue;
            const auto *red = dynamic_cast<const MoECanonicalRouteReduceStage *>(node->stage.get());
            if (!red || !depends(*node, compute_name)) continue;
            const auto &rrp = red->params();
            if (rrp.node_local_route_exchange &&
                rrp.reduction_role == MoECanonicalRouteReductionRole::NonRootParticipant &&
                rrp.node_local_sparse_phase == MoENodeLocalSparsePhase::Complete &&
                rrp.canonical_route_contributions == cp.canonical_route_contributions &&
                std::all_of(node->dependencies.begin(), node->dependencies.end(), [&](const std::string &d) {
                    return d == compute_name || d == router_name || d == shared_name;
                }))
            {
                absorbed_nl_pub = AbsorbedNodeLocalPublishSpec{.reduce_params = rrp};
                nl_pub_name = name;
                break;
            }
        }
    }

    const bool retain_deferred =
        cp.grouped_verifier_histogram_role == MoEGroupedVerifierHistogramRole::DeferredAcceptedRows ||
        rp.grouped_verifier_histogram_role == MoEGroupedVerifierHistogramRole::DeferredAcceptedRows;
    const bool publish_ledger = cp.use_runtime_row_grouping || retain_deferred || M == 1;
    const bool collect_decode_histogram = (M == 1) && rp.collect_device_runtime_histogram;

    std::string terminal_name = !nl_pub_name.empty() ? nl_pub_name : compute_name;
    MappedGroupedVerifierDeclaration decl{
        .device = read_node->device,
        .layer = cp.layer_idx,
        .rows = M,
        .hidden = H,
        .low_rank = dp.n,
        .routed_intermediate = Fr,
        .top_k = cp.top_k,
        .hc_eps = norm_op->epsilon,
        .hc_rows = norm_prim->getParams().rows,
        .route_publication =
            (cp.canonical_route_arithmetic ==
             MoECanonicalRouteArithmeticPolicy::PreweightedContributionThenOrderedAdd)
                ? mapped_gv::MappedRoutePublicationMode::Preweighted
                : mapped_gv::MappedRoutePublicationMode::Raw,
        .runtime_projection = shard_info
            ? mapped_gv::MappedRuntimeProjectionKind::IntermediateShard
            : mapped_gv::MappedRuntimeProjectionKind::WholeExpert,
        .publish_runtime_route_ledger = publish_ledger,
        .filter_to_local_runtime_experts =
            (cp.routed_row_execution_policy == RoutedExpertRowExecutionPolicy::FullyReplicatedLocal) ||
            (resolveRoutedExpertAssignmentPolicy(cp.routed_assignment_policy) ==
             RoutedExpertAssignmentPolicy::StaticOwner),
        .retain_routes_for_deferred_commit = retain_deferred,
        .collect_decode_histogram = collect_decode_histogram,
        .routed_gate_up_codebook_mask = gu_mask,
        .routed_down_codebook_mask = dn_mask,
        .routed_has_floating = routed_has_floating,
        .compute = cp,
        .router = rp,
        .shared = shared_stage ? std::optional<SharedExpertFFNStage::Params>(shared_stage->declaration()) : std::nullopt,
        .prev_write = *prev_write_op,
        .branch_norm = *norm_op,
        .injection = inj_params,
        .hc_down = dp,
        .hc_activation = std::move(hc_act_op),
        .hc_up = up,
        .read = *read_op,
        .ticket_publish = std::move(absorbed_ticket),
        .dispatch = std::move(absorbed_dispatch),
        .node_local_publish = std::move(absorbed_nl_pub),
        .terminal_name = terminal_name,
    };

    std::vector<std::string> member_names{
        region.previous_write, region.branch_norm, region.down};
    if (!region.activation.empty()) member_names.push_back(region.activation);
    member_names.push_back(region.up);
    member_names.push_back(region.read);
    member_names.push_back(router_name);
    member_names.push_back(compute_name);
    if (!region.injection.empty()) member_names.push_back(region.injection);
    if (!shared_name.empty()) member_names.push_back(shared_name);
    if (!ticket_publish_name.empty()) member_names.push_back(ticket_publish_name);
    for (const auto *dn : dispatch_nodes) member_names.push_back(dn->name);
    if (!nl_pub_name.empty()) member_names.push_back(nl_pub_name);

    GraphComposer composer(graph);
    std::vector<GraphNodeRef> member_refs;
    member_refs.reserve(member_names.size());
    for (const auto &n : member_names)
        member_refs.push_back(composer.ref(n));

    const std::string device_label = read_node->device.toString();
    const int layer_idx = cp.layer_idx;
    const std::size_t absorbed_lanes = decl.dispatch ? decl.dispatch->lanes.size() : 0u;
    try
    {
        auto replacement = std::make_unique<RetainedCUDAMappedGroupedVerifierHCFFNStage>(std::move(decl));
        (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
            .members = std::move(member_refs),
            .terminal = composer.ref(terminal_name),
            .replacement = std::move(replacement),
            .capture_policy = graph.defaultLocalRegionCapturePolicy(),
        });
    }
    catch (const std::exception &e)
    {
        return reject(e.what());
    }

    PerfStatsCollector::addCounter("forward_graph",
        "qfn_cuda_mapped_grouped_verifier_hc_ffn_lowered", 1.0,
        "setup", device_label,
        {{"layer", std::to_string(layer_idx)},
         {"rows", std::to_string(M)},
         {"dispatch_lanes", std::to_string(absorbed_lanes)},
         {"terminal", terminal_name}});
    return true;
#else
    (void)graph;
    (void)previous_write_node;
    return false;
#endif
}

} // namespace llaminar2
