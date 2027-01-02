/**
 * @file MoEIntermediateShardPipeline.cpp
 * @brief Captured source-authenticated local-F math and ordered local routed folding.
 *
 * Setup snapshots only original descriptor metadata. Every invocation resolves
 * descriptors through the acquired runtime bank, including after migration or
 * a zero-local-work replay. The graph exposes two local nodes and no transport.
 * The reduction order is local router slots first; the later explicit FFN sum
 * therefore has its own numerical policy, distinct from whole-expert routing.
 * Declaration identity precedes physical arena allocation. Launch preparation
 * seals the actual addresses; retained identity checks reject later rebinding
 * without changing the graph variant merely because initial storage appeared.
 * Mixed decode can place independent shared work inside the existing CPU ticket
 * producer segment, with all packet publication and ingress owned by the graph.
 */
#include "kernels/common/NativeLayoutBarrierLayout.h"
#include "MoEIntermediateShardPipeline.h"
#include "kernels/rocm/gemm/ROCmFullNativeHCFFN.h"
#include "MoERoutingStage.h"
#include "kernels/KernelFactory.h"
#include "qwen4exp/PrefillSPHCContract.h"
#include "qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "kernels/common/FullNativeHCFFNBarrierLayout.h"
#include "kernels/common/FullNativeHCFFNOutputDemand.h"
#include "FullNativeHCFFNOutputDemandResolver.h"
#include "execution/compute_stages/IGraphOutputDemand.h"
#include "MoEExpertComputeStage.h"
#include "loaders/PreparedWeightStore.h"
#include "config/TensorParallelConfig.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/HeterogeneousOverlaySection.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "execution/moe/DeviceMoEExpertDescriptorBuilder.h"
#include "execution/moe/MoEIntermediateShardDescriptorDeclaration.h"
#include "execution/moe/MoEGroupedVerifierHistogramBoundarySet.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchange.h"
#include "execution/moe/MoEOverlayParticipantResidency.h"
#include "execution/moe/MoEWorkspaceRequirements.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/KernelFactory.h"
#include "kernels/common/ResidentMoEFFN.h"
#include "backends/IEarlyPacketPublication.h"
#include "MoEOverlayActivationPacketStages.h"
#include "MoEOverlayTicketPublishStage.h"
#include "transfer/TransferEngine.h"
#ifdef HAVE_CUDA
#include "kernels/cuda/moe/CUDAMoEKernel.h"
#include "kernels/cuda/moe/CUDAPrefillCpuHandover.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillGridControl.h"
#include "execution/moe/ICUDANativeArrivalCaptureStage.h"
#include "execution/moe/MoEOverlaySharedDispatchSelection.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillHostPolicy.h"
#include "kernels/cuda/moe/CUDAMoEBatchInvariantPolicy.h"
#include "kernels/cuda/moe/CUDARetainedHCFFN.h"
#include "kernels/cuda/moe/CUDAShardedFFNFold.h"
#include "kernels/cuda/qwen4exp/CUDAMappedOverlayDeviceHelpers.cuh"
#include "kernels/cuda/qwen4exp/CUDAMappedOverlayReturnFoldGate.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.h"
#endif
#ifdef HAVE_ROCM
#include "backends/GPUDeviceContextPool.h"
#include "collective/ILocalTPContext.h"
#include "collective/PeerPushReduction.h"
#include "kernels/rocm/moe/ROCmMoEKernel.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"
#include "collective/AllreducePrecisionPolicy.h"
#include "utils/DebugEnv.h"
#include "kernels/rocm/gemm/ROCmGroupedFFNFormatSelection.h"
#include "kernels/rocm/gemm/ROCmMappedRetainedHCFFN.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedArchitecture.h"
#endif
#ifdef HAVE_ROCM
#include "kernels/rocm/gemm/ROCmResidentMoEFFN.h"
#include "kernels/rocm/gemm/ROCmFullNativeHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN.h"
#include "MoEOverlayTicketConsumeStage.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchange.h"
#include "execution/moe/MoEOverlaySparseCollective.h"
#include "kernels/rocm/moe/ROCmMappedOverlayReturnFoldGate.h"
#include "kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFN.h"

extern "C" bool rocmGemv_native_quantised_query_serial_m1_config(
    std::uint8_t codebook_id,
    int N,
    int K,
    int *kb,
    int *target_waves_per_cu);
#endif
#include "tensors/TensorClasses.h"
#include "tensors/GpuTensorView.h"
#include "utils/FNV1a.h"
#include "utils/PerfStatsCollector.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <unordered_set>
#include <vector>
#include "utils/Logger.h"

namespace llaminar2
{
    /** @copydoc orderMappedDecodeSharedFFN */
    void orderMappedDecodeSharedFFN(ComputeGraph &graph, const std::string &shared,
        const std::optional<std::string> &packet, const std::optional<std::string> &cutpoint)
    {
        const auto *shared_node = graph.getNode(shared);
        if (!shared_node || !shared_node->stage || !shared_node->device.is_gpu() ||
            shared_node->stage->type() != ComputeStageType::MOE_SHARED_EXPERT_FFN ||
            (!packet && !cutpoint) ||
            cutpoint.has_value() != requiresHeterogeneousTicketSegmentation(graph.nativeCaptureEnvelope()))
            throw std::invalid_argument("Mapped decode overlap requires original shared math and its capture envelope");

        if (packet)
        {
            const auto *node = graph.getNode(*packet);
            if (!node || !node->stage || node->device != shared_node->device ||
                node->stage->type() != ComputeStageType::MOE_OVERLAY_ACTIVATION_DISPATCH_PACK)
                throw std::invalid_argument("Mapped decode overlap requires the original participant's CPU packet producer");
        }
        if (cutpoint)
        {
            const auto *node = graph.getNode(*cutpoint);
            if (!node || node == shared_node || node->device != shared_node->device ||
                !node->heterogeneous_ticket_unit_contract ||
                node->heterogeneous_ticket_unit_contract->disposition !=
                    GraphHeterogeneousTicketUnitDisposition::BeforeManualBoundary)
                throw std::invalid_argument("Mapped decode overlap requires the original pre-CPU ticket cutpoint");
        }

        GraphComposer composer(graph);
        const auto shared_ref = composer.ref(shared);
        if (cutpoint)
        {
            const auto trigger_ref = packet ? std::optional<GraphNodeRef>{composer.ref(*packet)} : std::nullopt;
            attachPreCPUOverlapBranch(graph, shared_ref, trigger_ref, composer.ref(*cutpoint));
        }
        else if (packet)
        {
            composer.connect(shared_ref, composer.ref(*packet), GraphDependencyKind::ScratchOrder);
        }
        PerfStatsCollector::addCounter("forward_graph", "qfn_mapped_decode_shared_ffn_order",
            1., "setup", shared_node->device.toString(),
            {{"shared_node", shared}, {"packet_node", packet.value_or("")}, {"ticket_cutpoint", cutpoint.value_or("")}});
    }

namespace
{
    /** @brief Two sequential local phases sharing the original router's kernel/workspace. */
    enum class Phase { Compute, Fold };
    /** @brief Immutable publication owned by the participant-local pipeline. */
    // ResidentFold is a declaration-only edge. It cannot be prepared or
    // enqueued as standalone stages; the original local post owner consumes it.
    enum class LocalResult { FoldedPartial, RouteSlots, ResidentFold };
    /** @brief Distinct original route authorities; cold service cannot enter through a serving flag. */
    enum class RouteAuthority {OriginalRouter,OriginalRouterWithRebalance,PreparedService};

    /** @brief Frozen graph binding; source engines and placement readers are never retained. */
    class Binding final
#ifdef HAVE_CUDA
        : public ICUDAMoEResidentShardSource
#endif
    {
    public:
        /** @brief Validate original family, runtime geometry and every external tensor before graph mutation. */
        Binding(MoEIntermediateShardPipelineParams declaration, const MoEOverlayParticipantLayerBank &source,
            RouteAuthority original_route=RouteAuthority::OriginalRouter,
            LocalResult result=LocalResult::FoldedPartial)
            : params(std::move(declaration)),route_authority(original_route),local_result(result)
        {
            if (!params.family || !params.runtime || !params.kernel_owner || params.rows <= 0 ||
                params.top_k <= 0 || params.rows > std::numeric_limits<int>::max() / params.top_k ||
                params.prefix.empty() || (route_authority!=RouteAuthority::PreparedService && params.router_node.empty()) ||
                params.row_policy != RoutedExpertRowExecutionPolicy::IntermediateShardLocal ||
                !validMoEGroupedPlanDemand(params.demand) ||
                (params.row_mode != MoEIntermediateShardRowMode::Decode && params.row_mode != MoEIntermediateShardRowMode::Grouped) ||
                (params.phase != MoEOverlayServicePhaseHint::Decode && params.phase != MoEOverlayServicePhaseHint::Prefill &&
                 params.phase != MoEOverlayServicePhaseHint::GroupedVerifier) ||
                (params.row_mode == MoEIntermediateShardRowMode::Decode &&
                 (params.rows != 1 || params.demand != MoEGroupedPlanDemand::None || params.phase != MoEOverlayServicePhaseHint::Decode)) ||
                (params.demand == MoEGroupedPlanDemand::OrdinaryPrefill && params.phase != MoEOverlayServicePhaseHint::Prefill) ||
                (params.demand == MoEGroupedPlanDemand::DeferredAcceptedRows && params.phase != MoEOverlayServicePhaseHint::GroupedVerifier))
                throw std::invalid_argument("Intermediate-shard graph requires explicit family, row, phase and demand policy");
            descriptor_declaration=MoEIntermediateShardDescriptorDeclaration::fromOriginalFamily(params.family);
            original = descriptor_declaration.originalBinding();
            const auto &cohort = *params.family->cohort();
            const auto &geometry = cohort.ownership(params.family->participantIndex()).geometry();
            layer = cohort.source().layer_idx;
            device_id = cohort.participants()[params.family->participantIndex()].address.toLocalDeviceId();
            if (params.runtime->deviceId() != device_id || params.runtime->fragmentFamily(layer) != params.family.get() ||
                source.fragment_family != params.family || !source.valid(geometry.experts))
                throw std::logic_error("Intermediate-shard graph changed its original runtime/source family");
            const auto &runtime = params.runtime->hostLayerState(layer);
            if (!runtime.intermediate_shard.sameIdentity(original) || runtime.expert_count != std::uint32_t(geometry.experts) ||
                runtime.participant_id != params.family->participantIndex() ||
                runtime.participant_count != cohort.participants().size() || runtime.top_k != std::uint32_t(params.top_k) ||
                params.top_k > geometry.experts || runtime.prefill_token_capacity < std::uint32_t(params.rows) ||
                runtime.prefill_route_capacity < std::uint32_t(params.rows * params.top_k))
                throw std::logic_error("Intermediate-shard graph runtime capacity or immutable geometry disagrees");
            if (params.live_rows)
            {
                const auto rows = params.live_rows->captureIdentity();
                if (rows.count_capacity != params.rows || rows.first_physical_row != 0 ||
                    rows.physical_rows != params.rows || rows.repeats_per_row != 1)
                    throw std::invalid_argument("Intermediate-shard graph requires the router's exact live row prefix");
            }
            const auto h_bytes = std::size_t(params.rows) * original.modelColumns() * sizeof(float);
            const auto route_bytes = std::size_t(params.rows) * params.top_k * sizeof(float);
            requireBuffer(params.hidden, h_bytes);
            if (!dynamic_cast<TensorBase *>(params.hidden.tensor))
                throw std::invalid_argument("Intermediate-shard hidden input requires the production TensorBase interface");
            requireBuffer(params.routing_indices, route_bytes);
            requireBuffer(params.routing_weights, route_bytes);
            if (local_result == LocalResult::ResidentFold)
            {
                if (!device_id.is_cuda() || params.route_partials.tensor || !params.ungated_shared_fold ||
                    route_authority != RouteAuthority::OriginalRouter || params.demand != MoEGroupedPlanDemand::None ||
                    (params.phase == MoEOverlayServicePhaseHint::GroupedVerifier && params.live_rows))
                    throw std::invalid_argument("Resident route fold requires the ungated native CUDA shard of one request");
            }
            else requireBuffer(params.route_partials, h_bytes * params.top_k);
            if (local_result != LocalResult::RouteSlots)
                requireBuffer(params.output, h_bytes);
            else if (params.output.tensor || params.down_publication != MoEDownPublicationPolicy::Staged)
                throw std::invalid_argument("Intermediate-shard route slots require a staged producer and no local fold output");
            const auto tensors = bindings();
            for (std::size_t i = 0; i < tensors.size(); ++i)
                for (std::size_t j = 0; j < i; ++j)
                    if (tensors[i].tensor && tensors[j].tensor &&
                        (tensors[i].tensor == tensors[j].tensor || tensors[i].id == tensors[j].id ||
                         (tensors[i].tensor->gpu_data_ptr() && tensors[i].tensor->gpu_data_ptr() == tensors[j].tensor->gpu_data_ptr())))
                        throw std::invalid_argument("Intermediate-shard graph requires distinct arena identities and storage");

            // Export original prepared descriptors while the caller's exact
            // construction borrow is alive. These metadata values carry no
            // ownership, and runtime-source tables never dereference an old
            // source pointer to choose a live expert after a bank replacement.
            format=descriptor_declaration.weightFormat();
            if(params.gate_up_publication!=MoEGateUpPublicationPolicy::Staged&&
                (params.gate_up_publication!=MoEGateUpPublicationPolicy::LastProducer||!device_id.is_rocm()||
                 params.row_mode!=MoEIntermediateShardRowMode::Decode||params.rows!=1||
                 format!=DeviceMoEWeightFormat::NativeQuantised))
                throw std::invalid_argument("Last-producer publication requires explicit original ROCm native M1 decode");
            if(params.down_publication!=MoEDownPublicationPolicy::Staged&&
                (params.down_publication!=MoEDownPublicationPolicy::LastProducerRouteFold||!device_id.is_rocm()||
                 params.row_mode!=MoEIntermediateShardRowMode::Decode||params.rows!=1||
                 format!=DeviceMoEWeightFormat::NativeQuantised))
                throw std::invalid_argument("Down/route completion requires explicit original ROCm native M1 decode");
            descriptors.resize(geometry.experts);
            for (int expert : source.fragment_expert_ids)
            {
                const auto &payload = source.fragments[expert];
                auto &descriptor = descriptors[expert];
                if (!params.family->accepts(payload, expert) ||
                    !exportDeviceMoEFragmentWeightDescriptors(payload, descriptor) || descriptor.weight_format != format ||
                    (deviceMoEWeightFormatIsFloating(format)
                        ? (!descriptor_declaration.matchesFloatingGateUp(descriptor.floating_gate,descriptor.floating_up) ||
                           !descriptor_declaration.matchesFloatingDown(descriptor.floating_down))
                        : (!descriptor_declaration.matchesNativeGateUp(descriptor.gate,descriptor.up) ||
                           !descriptor_declaration.matchesNativeDown(descriptor.down))))
                    throw std::invalid_argument("Intermediate-shard graph source has a foreign fragment/precision contract");
            }
            // Empty initial residency still declares every decoder/precision
            // reachable from the original source; no fake matrix is exported.
            auto mix = [&](std::uint64_t value) { signature = (signature ^ value) * kFNV1a64Prime; };
            mix(reinterpret_cast<std::uintptr_t>(params.family.get()));
            mix(reinterpret_cast<std::uintptr_t>(params.runtime));
            mix(reinterpret_cast<std::uintptr_t>(params.runtime->deviceLayerState(layer)));
            mix(reinterpret_cast<std::uintptr_t>(params.kernel_owner.get()));
            mix(static_cast<uint64_t>(route_authority));
            mix(static_cast<unsigned>(local_result));
            mix(params.swiglu_activation.captureWord());
            mix(params.rows); mix(params.top_k); mix(original.modelColumns()); mix(original.localIntermediateColumns());
            mix(original.firstIntermediateColumn()); mix(static_cast<unsigned>(params.row_mode));
            mix(static_cast<unsigned>(params.row_policy)); mix(static_cast<unsigned>(params.demand));
            mix(static_cast<unsigned>(params.phase)); mix(static_cast<unsigned>(format));
            mix(static_cast<unsigned>(params.gate_up_publication));
            mix(static_cast<unsigned>(params.down_publication));
            for(const auto& source:descriptor_declaration.sourceFormats()) {
                mix(static_cast<unsigned>(source.kind));mix(source.native_quantised.codebook_id);
                mix(source.native_quantised.is_superblock);mix(source.native_quantised.present);
            }
            const auto gate_up_envelope=descriptor_declaration.nativeGateUpEnvelope();
            const auto down_envelope=descriptor_declaration.nativeDownEnvelope();
            mix(gate_up_envelope.execution_codebook_mask);mix(gate_up_envelope.policy_codebook_mask);
            mix(down_envelope.execution_codebook_mask);mix(down_envelope.policy_codebook_mask);
            for (const auto &tensor : tensors)
            {
                mix(reinterpret_cast<std::uintptr_t>(tensor.tensor)); mix(static_cast<unsigned>(tensor.id));
            }
            if (params.live_rows)
            {
                const auto rows = params.live_rows->captureIdentity();
                mix(reinterpret_cast<std::uintptr_t>(rows.count)); mix(rows.count_capacity); mix(rows.first_physical_row);
                mix(rows.physical_rows); mix(rows.repeats_per_row); mix(rows.schema_version);
            }
            // Hash semantic descriptor fields rather than struct padding.
            // Runtime still owns live membership; this is setup-table identity.
            for (const auto &descriptor : descriptors)
            {
                for (const auto &matrix : {descriptor.gate, descriptor.up, descriptor.down})
                {
                    mix(reinterpret_cast<std::uintptr_t>(matrix.payload));
                    mix(reinterpret_cast<std::uintptr_t>(matrix.scales));
                    mix(reinterpret_cast<std::uintptr_t>(matrix.mins));
                    mix(reinterpret_cast<std::uintptr_t>(matrix.emins));
                    mix(matrix.n); mix(matrix.k); mix(matrix.blocks_per_row); mix(matrix.codebook_id);
                    mix(matrix.allocation_payload_bytes_per_block); mix(matrix.allocation_has_mins);
                    mix(matrix.allocation_has_emins); mix(matrix.source_codebook_id);
                    mix(matrix.source_is_superblock); mix(matrix.source_identity_present);
                }
                for (const auto &matrix : {descriptor.floating_gate, descriptor.floating_up, descriptor.floating_down})
                { mix(reinterpret_cast<std::uintptr_t>(matrix.data)); mix(matrix.n); mix(matrix.k); }
                mix(descriptor.logical_expert_id); mix(static_cast<unsigned>(descriptor.weight_format));
                mix(static_cast<unsigned>(descriptor.floating_allocation_format));
                mix(static_cast<unsigned>(descriptor.projection_set));
            }
            if (!signature) signature = 1;
        }

        /** @return Fixed participant endpoint, never inferred from a local/global member number. */
        DeviceId device() const noexcept { return device_id; }
        /** @return Exact borrowed external tensor identities in stable order. */
        std::array<MoEIntermediateShardTensorBinding, 5> bindings() const
        { return {params.hidden, params.routing_indices, params.routing_weights, params.route_partials, params.output}; }

        /** @return Required storage for ordinary phases of this exact local result. */
        FullNativeHCFFNOutputDemand stageOutputDemand() const noexcept
        {
            const auto demand = FullNativeHCFFNOutputDemand::all();
            return local_result == LocalResult::RouteSlots
                ? demand.without(FullNativeHCFFNOutputRole::Routed)
                : demand;
        }

        /** @brief Materialize original runtime tables and seal only consumed tensor addresses.
         * @param workspace Existing admitted workspace. @param stream Exact cold stream.
         * @param output_demand Complete local fusion's sealed demand; standalone phases use stageOutputDemand().
         */
        void prepare(DeviceWorkspaceManager *workspace, void *stream,
            FullNativeHCFFNOutputDemand output_demand=FullNativeHCFFNOutputDemand::all())
        {
            if (!workspace || !stream || isGraphCaptureActive())
                throw std::logic_error("Intermediate-shard preparation requires admitted workspace outside capture");
            const auto addresses = materializedTensorAddresses(output_demand);
            if (prepared)
            {
                requireTensorAddresses();
                if (prepared->output_demand!=output_demand || prepared->workspace != workspace || prepared->workspace_id != workspace->id() || prepared->stream != stream ||
                    !params.kernel_owner->kernel)
                    throw std::logic_error("Intermediate-shard prepared stream/workspace identity changed");
                return;
            }
            auto &kernel = params.kernel_owner->kernel;
            if (!kernel) kernel = llaminar::v2::kernels::KernelFactory::createMoEKernel(device());
            if (!kernel) throw std::runtime_error("Intermediate-shard graph has no production GPU kernel");
            kernel->setGPUStream(stream);
            auto *consumer = dynamic_cast<IWorkspaceConsumer *>(kernel.get());
            if (!consumer) throw std::logic_error("Intermediate-shard kernel lost its admitted workspace interface");
            consumer->bindWorkspace(workspace);
            const auto n = descriptors.size();
            std::vector<DeviceNativeQuantisedMatrixDesc> gates(n), ups(n), downs(n);
            std::vector<DeviceMoEFloatingMatrixDesc> fgates(n), fups(n), fdowns(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                gates[i] = descriptors[i].gate; ups[i] = descriptors[i].up; downs[i] = descriptors[i].down;
                fgates[i] = descriptors[i].floating_gate; fups[i] = descriptors[i].floating_up; fdowns[i] = descriptors[i].floating_down;
            }
            const auto source = MoEDecodeDescriptorSource::IntermediateShardRuntimePlacementTable;
            const int h = original.modelColumns(), f = original.localIntermediateColumns();
            const int gate = deviceMoEWeightFormatIsFloating(format)
                ? kernel->uploadGroupedExpertFloatingGateUpDescriptorTables(fgates.data(), fups.data(), format, int(n), h, f, source, &descriptor_declaration)
                : kernel->uploadGroupedExpertGateUpDescriptorTables(gates.data(), ups.data(), int(n), h, f, source, &descriptor_declaration);
            const int down = deviceMoEWeightFormatIsFloating(format)
                ? kernel->uploadGroupedExpertFloatingDownDescriptorTable(fdowns.data(), format, int(n), h, f, source, &descriptor_declaration)
                : kernel->uploadGroupedExpertDownDescriptorTable(downs.data(), int(n), h, f, source, &descriptor_declaration);
            if (gate < 0 || down < 0 || (params.row_mode == MoEIntermediateShardRowMode::Decode &&
                !kernel->prepareGroupedRuntimeDecodeLaunchState(gate, down, params.top_k, h, f, source)))
                throw std::runtime_error("Intermediate-shard preparation rejected the original descriptor family");
            if (params.row_mode == MoEIntermediateShardRowMode::Decode &&
                route_authority == RouteAuthority::OriginalRouter)
                kernel->preparePairedRouterDecodeDescriptors(
                    params.runtime->deviceLayerState(layer), gate, down, params.top_k);
            const auto gate_up_signature=params.row_mode==MoEIntermediateShardRowMode::Decode
                ? kernel->prepareGateUpPublication(gate,params.top_k,params.gate_up_publication):0;
            const auto down_signature=params.row_mode==MoEIntermediateShardRowMode::Decode
                ? kernel->prepareDownPublication(down,params.top_k,params.down_publication):0;
            prepared = Prepared{workspace, workspace->id(), stream, gate, down, addresses,
                params.runtime->deviceLayerState(layer),gate_up_signature,down_signature,output_demand};
        }

#ifdef HAVE_CUDA
        const MoEIntermediateShardPipelineParams &declaration() const noexcept override { return params; }
        int localIntermediate() const noexcept override { return static_cast<int>(original.localIntermediateColumns()); }
        int layerIndex() const noexcept override { return layer; }
        DeviceMoEWeightFormat weightFormat() const noexcept override { return format; }

        /** @brief Borrow the original graph workspace and acquired fragment-bank ABI. */
        ResidentExpertPrefillWorkspace prepareResident(DeviceWorkspaceManager &workspace, void *stream) override
        {
            if (params.phase != MoEOverlayServicePhaseHint::Prefill || !params.live_rows)
                throw std::invalid_argument("DeepSeek-V4 resident prefill requires the original counted CUDA F-shard source");
            return bindResident(workspace, stream);
        }
        ResidentExpertPrefillWorkspace prepareResidentVerifier(DeviceWorkspaceManager &workspace, void *stream) override
        {
            if (params.phase != MoEOverlayServicePhaseHint::GroupedVerifier || params.live_rows ||
                params.row_mode != MoEIntermediateShardRowMode::Grouped)
                throw std::invalid_argument("DeepSeek-V4 resident verifier requires a fixed-width CUDA F-shard source");
            return bindResident(workspace, stream);
        }
        /** @brief Materialize the original fragment descriptors for one resident grouped program. */
        ResidentExpertPrefillWorkspace bindResident(DeviceWorkspaceManager &workspace, void *stream)
        {
            if (!device().is_cuda() || route_authority != RouteAuthority::OriginalRouter ||
                (local_result == LocalResult::RouteSlots ? !params.route_partials.tensor : !params.ungated_shared_fold) ||
                params.demand != MoEGroupedPlanDemand::None)
                throw std::invalid_argument("DeepSeek-V4 resident F shard requires its original router and local fold");
            prepare(&workspace, stream, local_result == LocalResult::RouteSlots ? stageOutputDemand() :
                stageOutputDemand().without(FullNativeHCFFNOutputRole::RouteContributions));
            auto *kernel = dynamic_cast<CUDAMoEKernel *>(params.kernel_owner->kernel.get());
            if (!kernel) throw std::logic_error("CUDA resident F-shard lost its original kernel owner");
            kernel->setExpertSwiGLUActivationPolicy(params.swiglu_activation);
            return kernel->bindResidentExpertPrefillWorkspace(*params.runtime, layer, prepared->gate, prepared->down,
                params.rows, params.top_k, workspace.id(), DeviceMoEProjectionSet::IntermediateShard);
        }
#endif
        /** @brief Authenticate the physical seal when querying an already prepared graph identity. */
        void validatePreparedStorage() const
        {
            if (!prepared) return;
            if (prepared->workspace->id() != prepared->workspace_id)
                throw std::logic_error("Intermediate-shard prepared workspace generation changed");
            if(params.runtime->deviceLayerState(layer)!=prepared->runtime)
                throw std::logic_error("Intermediate-shard original runtime storage changed after preparation");
            if(params.row_mode==MoEIntermediateShardRowMode::Decode&&
                (!params.kernel_owner->kernel||params.kernel_owner->kernel->gateUpPublicationSignature(
                    prepared->gate,params.top_k)!=prepared->gate_up_signature))
                throw std::logic_error("Intermediate-shard gate/up publication program/storage changed after preparation");
            if(params.row_mode==MoEIntermediateShardRowMode::Decode&&
                (!params.kernel_owner->kernel||params.kernel_owner->kernel->downPublicationSignature(
                    prepared->down,params.top_k)!=prepared->down_signature))
                throw std::logic_error("Intermediate-shard down/route program/storage changed after preparation");
            requireTensorAddresses();
        }

        /** @brief Retire descriptor state only after the executor retires its native graphs. */
        void invalidate()
        {
            if (!prepared) return;
            params.kernel_owner->kernel->resetDynamicState();
            params.kernel_owner->kernel->clearGPUStreamBinding();
            prepared.reset();
        }

        /** @return True when Compute publishes folded routed output directly and Fold is a publication-only no-op. */
        bool directRoutedPublish() const noexcept
        {
            return params.down_publication == MoEDownPublicationPolicy::LastProducerRouteFold ||
                (local_result == LocalResult::FoldedPartial &&
                 params.row_mode == MoEIntermediateShardRowMode::Grouped &&
                 params.phase == MoEOverlayServicePhaseHint::Prefill &&
                 device_id.is_rocm() &&
                 !deviceMoEWeightFormatIsFloating(format));
        }

        /** @brief Enqueue actual production fragment math or its deterministic local slot fold. */
        bool execute(Phase phase, void *stream)
        {
            if (!prepared || prepared->output_demand != stageOutputDemand() ||
                !stream || prepared->stream != stream || !params.kernel_owner->kernel)
                throw std::logic_error("Intermediate-shard execution lacks its exact prepared stream/kernel");
            requireTensorAddresses();
            auto &kernel = *params.kernel_owner->kernel;
            kernel.setGPUStream(stream);
            kernel.setExpertSwiGLUActivationPolicy(params.swiglu_activation);
            const int h = original.modelColumns(), f = original.localIntermediateColumns();
            // The candidate computed routed bytes under the compute leaf's
            // exact original stream. This unchanged terminal stage remains the
            // sole coherence/publication authority and dependency seen by shared
            // FFN and the explicit collective; no consumer can observe an early
            // value, and no native clearing/fold node is submitted here.
            if (phase == Phase::Fold && directRoutedPublish())
                return true;
            if (phase == Phase::Fold)
                return requireOperation(kernel.reduceCanonicalRouteContributions(params.route_partials.tensor, params.output.tensor,
                    params.rows, params.top_k, h), "ordered local router-slot fold");
            auto *runtime = params.runtime->deviceLayerState(layer);
            // Mixed-tier continuations retain the original router factors at
            // the cohort root. All local participants publish raw Down rows.
            const auto weighting = local_result == LocalResult::RouteSlots
                ? MoEExpertRouteWeighting::CompletedCohort : MoEExpertRouteWeighting::LocalProjection;
            if (params.row_mode == MoEIntermediateShardRowMode::Decode)
            {
                // PreparedService's closed cold token authenticates the one
                // fixed top-k input already published in its private runtime.
                // It needs no duplicate selector or grouped-plan launch.
                // The authenticated router already published placement-filtered
                // device top-k state and demand. Consume that publication
                // directly: an explicit-packet selector would count it twice.
                // Canonical route slots are the sole write target here.
                // Only a local folded-partial pipeline can own routed storage.
                return requireOperation(kernel.groupedExpertDecodeFromRuntime(runtime,
                    dynamic_cast<TensorBase *>(params.hidden.tensor), prepared->gate, prepared->down,
                    params.top_k, params.output.tensor, h, f,
                    MoEDecodeDescriptorSource::IntermediateShardRuntimePlacementTable, params.route_partials.tensor,
                    weighting),
                    "runtime-published local fragment decode");
            }
            requireOperation(kernel.publishCompleteGroupedPrefillPlanFromRouter(runtime, params.routing_indices.tensor,
                params.routing_weights.tensor, params.rows, params.rows, int(descriptors.size()), params.top_k,
                prepared->gate, prepared->down, true, params.demand, DeviceMoEProjectionSet::IntermediateShard),
                "complete local fragment grouped-plan publication");
            const bool direct = directRoutedPublish();
            return requireOperation(kernel.executeGroupedPrefillProjectionFromPublishedRuntimePlan(runtime, params.runtime->hostLayerState(layer),
                params.hidden.tensor, direct ? params.output.tensor : nullptr, prepared->gate, prepared->down, params.rows, h, f,
                int(descriptors.size()), params.top_k, MoEPrefillProjectionExecution::intermediateShard(h, weighting),
                direct ? nullptr : params.route_partials.tensor),
                "runtime-published local fragment grouped projection");
        }

#ifdef HAVE_ROCM
        /** @brief Use the same original runtime route publisher, then consume its exact grouped frontier. */
        bool executeFrontier(const rocm::grouped_ffn::LocalPublication& publication,bool direct_bank,void* stream)
        {
            if(!prepared || prepared->stream!=stream || !params.kernel_owner->kernel ||
                params.row_mode!=MoEIntermediateShardRowMode::Grouped ||
                params.phase!=MoEOverlayServicePhaseHint::GroupedVerifier || !params.live_rows ||
                publication.rows.captureIdentity()!=params.live_rows->captureIdentity())
                throw std::logic_error("Grouped FFN frontier lost the original verifier publication binding");
            requireTensorAddresses();
            auto* kernel=dynamic_cast<ROCmMoEKernel*>(params.kernel_owner->kernel.get());
            if(!kernel)throw std::logic_error("Grouped FFN frontier requires the original ROCm runtime owner");
            kernel->setGPUStream(stream);
            auto* runtime=params.runtime->deviceLayerState(layer);
            if(direct_bank) {
                auto direct=publication;
                direct.directRouter={params.routing_indices.tensor,params.routing_weights.tensor,params.demand};
                return requireOperation(kernel->executeGroupedFFNFrontierFromPublishedRuntimePlan(runtime,
                    params.runtime->hostLayerState(layer),params.hidden.tensor,prepared->gate,prepared->down,
                    params.route_partials.tensor,direct),"two-node grouped local FFN with acquired bank");
            }
            requireOperation(kernel->publishCompleteGroupedPrefillPlanFromRouter(runtime,params.routing_indices.tensor,
                params.routing_weights.tensor,params.rows,params.rows,int(descriptors.size()),params.top_k,
                prepared->gate,prepared->down,true,params.demand,DeviceMoEProjectionSet::IntermediateShard),
                "complete local fragment grouped-plan publication");
            return requireOperation(kernel->executeGroupedFFNFrontierFromPublishedRuntimePlan(runtime,
                params.runtime->hostLayerState(layer),params.hidden.tensor,prepared->gate,prepared->down,
                params.route_partials.tensor,publication),"two-node grouped local FFN");
        }
#endif

        /** @brief Capture-stable descriptor and workspace publication, containing no live placement. */
        struct Prepared
        {
            DeviceWorkspaceManager *workspace;
            std::uint64_t workspace_id;
            void *stream;
            int gate;
            int down;
            std::array<const void *, 5> tensor_addresses;
            const DeviceMoELayerRuntime *runtime;
            std::uint64_t gate_up_signature; ///< Separately sealed prepared native arguments; declaration policy stays stable.
            std::uint64_t down_signature; ///< Exact two-level completion lease/source seal.
            FullNativeHCFFNOutputDemand output_demand; ///< Materialization contract of this exact prepared caller.
        };
        const MoEIntermediateShardPipelineParams params;
        const RouteAuthority route_authority;
        const LocalResult local_result;
        DeviceMoEIntermediateShardBinding original;
        int layer = -1;
        DeviceId device_id = DeviceId::invalid();
        DeviceMoEWeightFormat format = DeviceMoEWeightFormat::NativeQuantised;
        MoEIntermediateShardDescriptorDeclaration descriptor_declaration;
        std::vector<DeviceMoEExpertDescriptor> descriptors;
        std::optional<Prepared> prepared;
        std::uint64_t signature = kFNV1a64OffsetBasis;
    private:
        /** @brief Preserve exact immutable phase/geometry when a backend rejects an operation. */
        bool requireOperation(bool success, const char *operation) const
        {
            if (!success)
                throw std::runtime_error(std::string("Intermediate-shard ") + operation + " failed on " + device().toString() +
                    " layer=" + std::to_string(layer) + " global_member=" + std::to_string(original.target().participantId()) +
                    " cohort_member=" + std::to_string(params.family->participantIndex()) +
                    " rows=" + std::to_string(params.rows) + " local_F=" + std::to_string(original.localIntermediateColumns()) +
                    " top_k=" + std::to_string(params.top_k) + " phase=" + std::to_string(static_cast<unsigned>(params.phase)) +
                    " row_mode=" + (params.row_mode == MoEIntermediateShardRowMode::Decode ? "decode" : "grouped"));
            return true;
        }
        /** @brief Resolve only the original tensor values consumed by this prepared operation.
         * @param demand Immutable fusion output demand. @return Exact addresses; omitted roles are explicitly null.
         */
        std::array<const void *, 5> materializedTensorAddresses(FullNativeHCFFNOutputDemand demand) const
        {
            const auto tensors = bindings();
            std::array<const void *, 5> addresses{};
            for (std::size_t i = 0; i < tensors.size(); ++i)
            {
                if((i==3&&!demand.contains(FullNativeHCFFNOutputRole::RouteContributions))||
                   (i==4&&!demand.contains(FullNativeHCFFNOutputRole::Routed)))continue;
                if (!tensors[i].tensor)
                    throw std::logic_error("Intermediate-shard requested a publication outside its storage contract");
                addresses[i] = tensors[i].tensor->gpu_data_ptr();
                if (!addresses[i])
                    throw std::logic_error("Intermediate-shard graph requires materialized arena buffer " +
                        std::string(bufferIdName(tensors[i].id)));
                for (std::size_t j = 0; j < i; ++j)
                    if (addresses[i] == addresses[j])
                        throw std::logic_error("Intermediate-shard graph arena buffers alias after materialization");
            }
            return addresses;
        }

        /** @brief Reject absent or rebound physical storage before recording, replay or enqueue. */
        void requireTensorAddresses() const
        {
            if (!prepared || prepared->tensor_addresses != materializedTensorAddresses(prepared->output_demand))
                throw std::logic_error("Intermediate-shard graph arena addresses changed after launch preparation");
        }

        /** @brief Validate required live geometry, without creating another capacity ledger. */
        static void requireBuffer(MoEIntermediateShardTensorBinding binding, std::size_t bytes)
        {
            if (!binding.tensor || binding.tensor->native_type() != TensorType::FP32 || binding.tensor->size_bytes() < bytes)
                throw std::invalid_argument("Intermediate-shard graph requires sufficient FP32 arena binding " + std::string(bufferIdName(binding.id)));
        }
    };

    /** @brief Thin production compute leaf, with no private scratch or collective authority. */
    class Stage final : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        /** @brief Freeze one phase of the source-authenticated local transaction. */
        Stage(std::shared_ptr<Binding> binding, Phase phase, std::string name)
            : IComputeStage(binding->device()), binding_(std::move(binding)), phase_(phase), name_(std::move(name)),
              ungated_(phase_ == Phase::Fold ? binding_->params.ungated_shared_fold : std::nullopt)
        {
            if (ungated_ && (!device().is_cuda() || binding_->directRoutedPublish() ||
                !ungated_->shared.tensor || !ungated_->combined.tensor))
                throw std::invalid_argument("Ungated shared fold requires original CUDA route slots and distinct shared/combined roles");
        }
        /** @return Exact original cold binding, for lossless final FFN lowering only. */
        const std::shared_ptr<Binding> &binding() const noexcept { return binding_; }
        /** @return The immutable local phase authenticated by the finalizer. */
        Phase phase() const noexcept { return phase_; }
        /** @return Existing local MoE phase classification; never a collective. */
        ComputeStageType type() const override { return ComputeStageType::MOE_PROJECTION_PHASE; }
        /** @return Unique model/layer/local-phase graph identity. */
        std::string name() const override { return name_; }
        /** @return Frozen full declaration identity, independent of live rows or placement epoch. */
        std::uint64_t graphCaptureVariantSignature() const override
        {
            binding_->validatePreparedStorage();
            auto value = (binding_->signature ^ std::uint64_t(phase_)) * kFNV1a64Prime;
            if (ungated_)
            {
                value = (value ^ reinterpret_cast<std::uintptr_t>(ungated_->shared.tensor->gpu_data_ptr())) * kFNV1a64Prime;
                value = (value ^ reinterpret_cast<std::uintptr_t>(ungated_->combined.tensor->gpu_data_ptr())) * kFNV1a64Prime;
            }
            return value ? value : 1;
        }
        /** @return Only the original GPU backend can execute this participant. */
        bool supportsBackend(ComputeBackendType backend) const override
        { return (binding_->device().is_cuda() && backend == ComputeBackendType::GPU_CUDA) ||
                 (binding_->device().is_rocm() && backend == ComputeBackendType::GPU_ROCM); }
        /** @return Whether persistent tables and the arena workspace have been published. */
        bool isGraphCapturable() const override { return workspace_ && binding_->prepared.has_value(); }
        /** @return Setup creates metadata without an eager forward. */
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        /** @return Router invalid slots exclude inactive physical rows without a count readback. */
        bool supportsPaddedPrefillGraphCapturePreflight() const override { return true; }
        /** @return Cold exact buckets require preparation only. */
        bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
        /** @return Metadata materialization is a pre-capture operation. */
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
        /** @brief Prepare all tables on the executor's exact stream and workspace. */
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            if (!ctx || ctx->deviceId() != binding_->device() || !stream) return false;
            requireExecutable();
            binding_->prepare(workspace_, stream, binding_->stageOutputDemand());
            setGPUStream(stream);
            return true;
        }
        /** @brief Retire shared dynamic state after native executable invalidation. */
        void invalidateKernelDynamicState() override { binding_->invalidate(); }
        /** @brief Enqueue real local kernels and publish the exact producer stream. */
        bool execute(IDeviceContext *ctx) override
        {
            requireExecutable();
            if (!ctx || ctx->deviceId() != binding_->device() || !workspace_) return false;
            if (!binding_->prepared || binding_->prepared->workspace != workspace_ ||
                binding_->prepared->workspace_id != workspace_->id())
                throw std::logic_error("Intermediate-shard stage workspace changed after capture preparation");
            const auto execution = gpuExecution();
            for (const auto &input : inputs()) execution.requirePreparedInput(input.tensor);
            execution.requirePreparedOutput(output().tensor);
            if (phase_ == Phase::Compute && binding_->directRoutedPublish())
                execution.requirePreparedOutput(binding_->params.output.tensor);
            if (ungated_)
            {
#ifdef HAVE_CUDA
                binding_->validatePreparedStorage();
                const auto &p = binding_->params;
                execution.requirePreparedInput(ungated_->shared.tensor);
                execution.requirePreparedOutput(ungated_->combined.tensor);
                if (!cuda::moe::launchUngatedShardFold({
                        p.live_rows.value_or(DeviceRowRange::fullyActive(p.rows)),
                        static_cast<int>(binding_->original.modelColumns()), p.top_k,
                        static_cast<const float *>(p.route_partials.tensor->gpu_data_ptr()),
                        static_cast<const float *>(ungated_->shared.tensor->gpu_data_ptr()),
                        static_cast<float *>(p.output.tensor->gpu_data_ptr()),
                        static_cast<float *>(ungated_->combined.tensor->gpu_data_ptr())}, execution.nativeStream()))
                    throw std::runtime_error("CUDA original ungated shared/routed FFN fold could not record live work");
                execution.publish(ungated_->combined.tensor);
#else
                throw std::logic_error("CUDA ungated shared/routed FFN fold was not compiled");
#endif
            }
            else if (!binding_->execute(phase_, execution.nativeStream())) return false;
            if (phase_ == Phase::Fold)
                PerfStatsCollector::addCounter("moe_intermediate_shard",
                    binding_->directRoutedPublish() ? "local_route_fold_published" : "local_route_fold_enqueued", 1.0,
                    "graph_capture", binding_->device().toString(),
                    {{"publication", binding_->directRoutedPublish() ? "last_producer_route_fold" : "local_partial"}, {"layer", std::to_string(binding_->layer)},
                     {"physical_rows", std::to_string(binding_->params.rows)},
                     {"local_f", std::to_string(binding_->original.localIntermediateColumns())}});
            execution.publish(output().tensor);
            return true;
        }
        /** @return Exact arena dependency roles for this phase. */
        StageBufferContract bufferContract() const override
        {
            auto contract = StageBufferContract::build();
            for (const auto &input : inputs()) contract.addInput(input.id);
            // Declare the physical early write at Compute so arena liveness
            // cannot recycle an input interval before the terminal Fold stage
            // publishes routed coherence. Both stages keep their original DAG.
            if (phase_ == Phase::Compute && binding_->directRoutedPublish())
                contract.addOutput(binding_->params.output.id);
            if (ungated_) contract.addInput(ungated_->shared.id).addOutput(ungated_->combined.id);
            if (output().tensor) contract.addOutput(output().id);
            return contract;
        }
        /** @return External tensor shape/type declarations; no storage is allocated here. */
        StageBufferRequirements getBufferRequirements() const override
        {
            StageBufferRequirements requirements;
            std::size_t index = 0;
            for (const auto &input : inputs()) requirements.addInput("fragment_input_" + std::to_string(index++),
                input.tensor->shape(), toBufferTensorType(input.tensor->native_type()));
            if (output().tensor)
                requirements.addOutput("fragment_local_partial", output().tensor->shape(), BufferTensorType::FP32);
            if (ungated_)
            {
                requirements.addInput("ungated_shared", ungated_->shared.tensor->shape(), BufferTensorType::FP32);
                requirements.addOutput("local_combined", ungated_->combined.tensor->shape(), BufferTensorType::FP32);
            }
            if (phase_ == Phase::Compute && binding_->directRoutedPublish())
                requirements.addOutput("fragment_early_routed", binding_->params.output.tensor->shape(), BufferTensorType::FP32);
            return requirements;
        }
        /** @return Existing backend MoE workspace with actual local F and physical rows. */
        WorkspaceRequirements getWorkspaceRequirements(int m, int = 0, int = 0) const override
        {
            const auto &p = binding_->params;
            const int rows = std::max(m, p.rows), h = binding_->original.modelColumns(), f = binding_->original.localIntermediateColumns();
            // This stage consumes routes, never the router gate. Only the routing
            // stage can establish that a prepared FP32 gate needs a Q8 cache.
            return binding_->device().is_cuda()
                ? MoEWorkspaceBuffers::cudaMoE(rows, h, f, int(binding_->descriptors.size()), p.top_k,
                    MoEWorkspaceBuffers::CUDARouterGateCache::None)
                : MoEWorkspaceBuffers::rocmMoE(rows, h, f, int(binding_->descriptors.size()), p.top_k,p.gate_up_publication,p.down_publication);
        }
        /** @brief Borrow the executor's admitted workspace. */
        void bindWorkspace(DeviceWorkspaceManager *workspace) override { workspace_ = workspace; }
        /** @brief Release this stage's borrow; shared metadata retires through graph invalidation. */
        void unbindWorkspace() override { workspace_ = nullptr; }
        /** @return Whether the executor has supplied its workspace. */
        bool hasWorkspace() const override { return workspace_ != nullptr; }
        /** @return The exact executor-owned workspace. */
        DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
        /** @return Inputs are already prepared; only this phase's output is published. */
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }
        /** @return Explicit local-partial diagnostics, without complete-expert timing/publication claims. */
        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.addScalarInt("intermediate_shard_local_partial", 1);
            info.addScalarInt("first_intermediate_column", binding_->original.firstIntermediateColumn());
            info.addScalarInt("local_intermediate_columns", binding_->original.localIntermediateColumns());
            if (output().tensor) info.addOutput(phase_ == Phase::Compute ? "local_route_partials" : "local_routed_partial", output().tensor,
                binding_->params.rows * (phase_ == Phase::Compute ? binding_->params.top_k : 1), binding_->original.modelColumns());
            return info;
        }
    private:
        /** @brief A resident internal edge has no external route-slot ABI. */
        void requireExecutable() const
        {
            if (binding_->local_result == LocalResult::ResidentFold)
                throw std::logic_error("CUDA resident route fold escaped mandatory post-attention lowering");
        }
        /** @return Only physical inputs. An internal route edge retains its DAG ordering, not a tensor. */
        std::span<const MoEIntermediateShardTensorBinding> inputs() const
        {
            if (phase_ == Phase::Compute) return compute_inputs_;
            if (binding_->local_result == LocalResult::ResidentFold) return {};
            return fold_inputs_;
        }
        /** @return Sole publication owned by this local phase. */
        MoEIntermediateShardTensorBinding output() const
        { return phase_ == Phase::Compute ? binding_->params.route_partials : binding_->params.output; }
        const std::shared_ptr<Binding> binding_;
        const Phase phase_;
        const std::string name_;
        const std::optional<MoEIntermediateShardUngatedSharedFold> ungated_;
        const std::array<MoEIntermediateShardTensorBinding, 3> compute_inputs_{
            binding_->params.hidden, binding_->params.routing_indices, binding_->params.routing_weights};
        const std::array<MoEIntermediateShardTensorBinding, 1> fold_inputs_{binding_->params.route_partials};
        DeviceWorkspaceManager *workspace_ = nullptr;
    };
#ifdef HAVE_ROCM
#include "MoEIntermediateShardGroupedFFNStage.inc"
#endif
#include "MoEIntermediateShardResidentStage.inc"
/** @brief Independent readers of one original resident router publication. */
struct CUDARetainedEarlyRouteReaders
{
    std::shared_ptr<IEarlyPacketPublication> mapped_dispatch; ///< Original activation lanes and their ordering.
    std::shared_ptr<IEarlyPacketPublication> cpu_ticket; ///< Original host dispatch ticket's separate transport.
};

/** @brief Populate and flip the active DeviceMoELayerRuntime bank for single-GPU local MoE. */
void ensureSingleGPULocalMoERuntimeBankPrepared(
    const MoEExpertComputeStage::Params &c,
    int H,
    int Fr,
    void *stream,
    bool allow_floating = false)
{
    IMoERuntimeTable *const rt = c.moe_runtime_table;
    if (!rt || c.layer_idx < 0 || c.num_experts <= 0)
        throw std::runtime_error("SingleGPU MoE HCFFN requires a valid runtime table and layer geometry");
    const bool pub_req = rt->decodeRuntimePublicationRequired(c.layer_idx);
    const auto &state = rt->hostLayerState(c.layer_idx);
    if (!pub_req && state.active_epoch > 0u)
    {
        const auto &bank = state.banks[state.active_bank & 1u];
        bool all_ready = (bank.expert_count == static_cast<uint32_t>(c.num_experts));
        const uint32_t kReady = toMoEExpertFlags(
            DeviceMoEExpertFlags::Valid | DeviceMoEExpertFlags::Resident | DeviceMoEExpertFlags::LocalCompute);
        for (int e = 0; all_ready && e < c.num_experts; ++e)
        {
            if (bank.local_compute_mask[static_cast<std::size_t>(e)] == 0u ||
                (bank.experts[static_cast<std::size_t>(e)].flags & kReady) != kReady)
                all_ready = false;
        }
        if (all_ready)
            return;
    }

    const int participant_count = std::max(1, c.participant_count);
    const int participant_id = std::clamp(c.my_socket_id, 0, participant_count - 1);
    MoEPlacementUpdate update{};
    update.epoch = pub_req ? 1u : (state.active_epoch + 1u);
    update.expert_count = static_cast<uint32_t>(c.num_experts);
    update.participant_id = static_cast<uint32_t>(participant_id);
    update.participant_count = static_cast<uint32_t>(participant_count);
    update.experts.resize(static_cast<std::size_t>(c.num_experts));
    update.local_compute_mask.assign(static_cast<std::size_t>(c.num_experts), 1u);
    update.replica_role.assign(static_cast<std::size_t>(c.num_experts),
                               static_cast<uint8_t>(DeviceMoEReplicaRole::Primary));
    update.resident_participant_mask.assign(static_cast<std::size_t>(c.num_experts),
                                            1u << static_cast<uint32_t>(participant_id));

    const uint32_t flags = toMoEExpertFlags(
        DeviceMoEExpertFlags::Valid | DeviceMoEExpertFlags::Resident |
        DeviceMoEExpertFlags::LocalCompute | DeviceMoEExpertFlags::PreferredOwner);
    for (int e = 0; e < c.num_experts; ++e)
    {
        const std::size_t idx = static_cast<std::size_t>(e);
        if (idx >= c.prepared_gate_gemm.size() || idx >= c.prepared_up_gemm.size() ||
            idx >= c.prepared_down_gemm.size() ||
            !c.prepared_gate_gemm[idx] || !c.prepared_up_gemm[idx] || !c.prepared_down_gemm[idx])
            throw std::runtime_error("SingleGPU MoE HCFFN missing prepared expert GEMM at layer " +
                                     std::to_string(c.layer_idx) + " expert " + std::to_string(e));
        DeviceMoEExpertDescriptor desc{};
        if (!exportDeviceMoEExpertWeightDescriptors(
                c.prepared_gate_gemm[idx], c.prepared_up_gemm[idx], c.prepared_down_gemm[idx],
                H, Fr, desc) ||
            (desc.weight_format != DeviceMoEWeightFormat::NativeQuantised &&
             !(allow_floating && deviceMoEWeightFormatIsFloating(desc.weight_format))))
            throw std::runtime_error("SingleGPU MoE HCFFN requires supported expert descriptors");
        desc.logical_expert_id = e;
        desc.owner_participant = participant_id;
        desc.local_slot = e;
        desc.flags = flags;
        update.experts[idx] = desc;
    }
    if (!rt->prepareInactiveBank(c.layer_idx, update) ||
        !rt->flipActiveBank(c.layer_idx, update.epoch, stream))
        throw std::runtime_error("SingleGPU MoE HCFFN failed to publish runtime placement bank for layer " +
                                 std::to_string(c.layer_idx));
}

#ifdef HAVE_CUDA
#include "MoEIntermediateShardCUDARetainedStage.inc"
#include "MoEIntermediateShardCUDAMappedOverlayStage.inc"
#include "MoEIntermediateShardCUDAPrefillCpuHandoverStage.inc"
#include "MoEIntermediateShardCUDAPrefillHCFFNStage.inc"
#include "MoEIntermediateShardCUDAGroupedVerifierHCFFNStage.inc"
#endif
#ifdef HAVE_ROCM
#include "MoEIntermediateShardROCmMappedRetainedStage.inc"
#include "MoEIntermediateShardROCmPrefillHCFFNStage.inc"
#include "MoEIntermediateShardROCmGroupedVerifierHCFFNStage.inc"
#include "MoEIntermediateShardROCmMappedReturnFoldGateStage.inc"
#include "MoEIntermediateShardROCmMappedPrefillStage.inc"
#include "MoEIntermediateShardROCmMappedGroupedStage.inc"
#endif

    /** @brief Append only after the selected original route authority has fully validated. */
    MoEIntermediateShardLocalPartial appendLocalPhases(ComputeGraph& graph,const std::shared_ptr<Binding>& binding)
    {
        const auto& p=binding->params;
        const std::array names{p.prefix + "local_fragment_compute", p.prefix + "local_route_fold"};
        for (const auto &name : names)
            if (graph.getNode(name)) throw std::logic_error("Intermediate-shard node identity already exists");
        auto compute = std::make_unique<Stage>(binding, Phase::Compute, names[0]);
        auto fold = std::make_unique<Stage>(binding, Phase::Fold, names[1]);
        graph.addNode(names[0], std::move(compute), binding->device());
        if(binding->route_authority!=RouteAuthority::PreparedService)
            graph.addDependency(names[0], p.router_node);
        graph.addNode(names[1], std::move(fold), binding->device());
        graph.addDependency(names[1], names[0]);
        return {names[1], p.output, p.family, p.live_rows, p.rows, int(binding->original.modelColumns()), p.phase};
    }


/** @brief Seal both local-fold and mixed-tier route-slot graphs against the same router. */
std::shared_ptr<Binding> bindOriginalRouter(ComputeGraph &graph,
    MoEIntermediateShardPipelineParams params, const MoEOverlayParticipantLayerBank &source,
    LocalResult result=LocalResult::FoldedPartial)
{
    // Validate every declaration before mutating topology. No device interaction
    // occurs here, and the caller's source borrow ends at this function boundary.
    const auto *original_router = graph.getNode(params.router_node);
    const auto *original_router_stage = original_router
        ? dynamic_cast<const MoERoutingStage *>(original_router->stage.get()) : nullptr;
    const auto authority = original_router_stage && original_router_stage->declaration().device_rebalance_route_apply
        ? RouteAuthority::OriginalRouterWithRebalance : RouteAuthority::OriginalRouter;
    auto binding = std::make_shared<Binding>(std::move(params), source, authority, result);
    const auto &p = binding->params;
    const auto *router = graph.getNode(p.router_node);
    const auto *router_stage = router ? dynamic_cast<const MoERoutingStage *>(router->stage.get()) : nullptr;
    if (!router_stage || router_stage->layerIndex() != binding->layer || router_stage->device() != binding->device())
        throw std::invalid_argument("Intermediate-shard pipeline requires its original graph-owned router");
    const auto &r = router_stage->declaration();
    // Decode can contain several verifier/request rows. Its arithmetic role
    // must not silently become ordinary prefill merely because M is larger
    // than one: those router policies may use different activation precision.
    // The original router owns that policy, and the consumer authenticates it
    // before any stage is appended or any capture can retain the wrong math.
    const bool grouped_decode_arithmetic =
        p.row_mode == MoEIntermediateShardRowMode::Grouped &&
        p.phase != MoEOverlayServicePhaseHint::Prefill;
    if (r.force_decode_equivalent_verifier_prefill != grouped_decode_arithmetic)
        throw std::invalid_argument("Intermediate-shard router arithmetic disagrees with its explicit execution phase");
    if (r.routed_pipeline_kernel_owner != p.kernel_owner || r.moe_runtime_table != p.runtime ||
        r.routed_row_execution_policy != p.row_policy || r.seq_len != p.rows || r.top_k != p.top_k ||
        r.d_model != int(binding->original.modelColumns()) || r.num_experts != int(binding->descriptors.size()) ||
        r.input != p.hidden.tensor || r.input_buffer_id != p.hidden.id ||
        r.output_indices != p.routing_indices.tensor || r.output_indices_buffer_id != p.routing_indices.id ||
        r.output_weights != p.routing_weights.tensor || r.output_weights_buffer_id != p.routing_weights.id ||
        r.active_row_count_device != (p.live_rows ? p.live_rows->countOwner() : nullptr) ||
        r.decode_route_publication != MoEDecodeRoutePublicationPolicy::DeviceRuntimeTable || r.owned_rows ||
        (p.row_mode == MoEIntermediateShardRowMode::Decode &&
         (r.force_grouped_verifier_prefill_for_decode || r.force_decode_equivalent_verifier_prefill)) ||
        (p.row_mode == MoEIntermediateShardRowMode::Grouped && p.rows == 1 &&
         !r.force_grouped_verifier_prefill_for_decode && !r.force_decode_equivalent_verifier_prefill))
        throw std::invalid_argument("Intermediate-shard router changed its original owner, arena, live rows or execution policy");
    return binding;
}
}

#ifdef HAVE_CUDA
std::shared_ptr<ICUDAMoEResidentShardSource> originalCUDAUngatedShardSource(const IComputeStage &fold)
{
    const auto *stage = dynamic_cast<const Stage *>(&fold);
    if (!stage || stage->phase() != Phase::Fold || !stage->device().is_cuda() || !stage->binding()->params.ungated_shared_fold)
        return {};
    return stage->binding();
}

std::shared_ptr<ICUDAMoEResidentShardSource> originalCUDAMappedShardSource(const IComputeStage &compute)
{
    const auto *stage = dynamic_cast<const Stage *>(&compute);
    if (!stage || stage->phase() != Phase::Compute || !stage->device().is_cuda() ||
        stage->binding()->local_result != LocalResult::RouteSlots ||
        stage->binding()->route_authority != RouteAuthority::OriginalRouter || stage->binding()->params.ungated_shared_fold)
        return {};
    return stage->binding();
}

bool isOriginalCUDAIntermediateShardCompute(const IComputeStage &compute, const ICUDAMoEResidentShardSource &source)
{
    const auto *stage = dynamic_cast<const Stage *>(&compute);
    return stage && stage->phase() == Phase::Compute && stage->binding().get() == &source;
}
#endif

MoEIntermediateShardLocalPartial appendMoEIntermediateShardPipeline(ComputeGraph &graph,
    MoEIntermediateShardPipelineParams params, const MoEOverlayParticipantLayerBank &source,
    RoutedProjectionWorkspaceOwnership ownership)
{
    if (ownership != RoutedProjectionWorkspaceOwnership::IncludesGenericProjections &&
        ownership != RoutedProjectionWorkspaceOwnership::NativeDeepSeekV4CUDAIntermediateShard)
        throw std::invalid_argument("Unknown intermediate-shard projection ownership");
    const auto result = ownership == RoutedProjectionWorkspaceOwnership::NativeDeepSeekV4CUDAIntermediateShard
        ? LocalResult::ResidentFold : LocalResult::FoldedPartial;
    return appendLocalPhases(graph, bindOriginalRouter(graph, std::move(params), source, result));
}

MoEIntermediateShardRouteSlots appendMoEIntermediateShardRouteSlots(
    ComputeGraph &graph, MoEIntermediateShardPipelineParams params,
    const MoEOverlayParticipantLayerBank &source)
{
    auto binding = bindOriginalRouter(graph, std::move(params), source, LocalResult::RouteSlots);
    const auto &p = binding->params;
    const std::string name = p.prefix + "local_fragment_compute";
    if (graph.getNode(name))
        throw std::logic_error("Intermediate-shard node identity already exists");
    auto stage = std::make_unique<Stage>(binding, Phase::Compute, name);
    graph.addNode(name, std::move(stage), binding->device());
    graph.addDependency(name, p.router_node);
    return {name, p.route_partials, p.family, p.live_rows, p.rows, p.top_k,
        static_cast<int>(binding->original.modelColumns())};
}

bool MoEIntermediateShardPreparedServiceRoute::authenticates(
    const MoEIntermediateShardPipelineParams& p,const MoEOverlayParticipantLayerBank& source) const
{
    if(!family_ || !runtime_ || p.family!=family_ || p.runtime!=runtime_ || source.fragment_family!=family_ ||
       p.top_k!=1 || p.rows!=rows_ || p.phase!=phase_ || p.demand!=MoEGroupedPlanDemand::None ||
       p.live_rows || !p.router_node.empty() || p.routing_indices.tensor!=indices_ || p.routing_weights.tensor!=weights_ ||
       runtime_->usesOverlayEpochTicket() || !runtime_->isMirroredToDevice())return false;
    const auto layer=family_->cohort()->source().layer_idx;
    const auto& state=runtime_->hostLayerState(layer);
    return epoch_ && state.active_epoch==epoch_ && state.topk_expert_ids[0]==expert_ &&
        state.topk_weights[0]==1.f && runtime_->fragmentFamily(layer)==family_.get() &&
        expert_>=0 && size_t(expert_)<source.fragments.size() && source.resident_mask.at(size_t(expert_)) &&
        family_->accepts(source.fragments[size_t(expert_)],expert_);
}

MoEIntermediateShardLocalPartial appendPreparedMoEIntermediateShardPipeline(ComputeGraph& graph,
    MoEIntermediateShardPipelineParams params,const MoEOverlayParticipantLayerBank& source,
    const MoEIntermediateShardPreparedServiceRoute& route)
{
    if(!route.authenticates(params,source))
        throw std::invalid_argument("Prepared intermediate-shard service lost its original source/epoch/fixed route provenance");
    auto binding=std::make_shared<Binding>(std::move(params),source,RouteAuthority::PreparedService);
    return appendLocalPhases(graph,binding);
}

MoEIntermediateShardFFNOutput finalizeMoEIntermediateShardFFN(ComputeGraph &graph,
    const MoEIntermediateShardLocalPartial &routed, MoEIntermediateShardFFNFinalization finalization)
{
    if(finalization.execution!=MoEIntermediateShardFFNExecution::Staged &&
       finalization.execution!=MoEIntermediateShardFFNExecution::ResidentCandidate)
        throw std::invalid_argument("Unknown intermediate-shard FFN execution policy");
    const auto *routed_node = graph.getNode(routed.producer);
    const auto *fold = routed_node ? dynamic_cast<const Stage *>(routed_node->stage.get()) : nullptr;
    if (!fold || fold->phase() != Phase::Fold)
        throw std::invalid_argument("Final FFN requires this graph's original intermediate-shard local fold");
    const auto binding = fold->binding();
    const auto &p = binding->params;
    const auto &ungated = p.ungated_shared_fold;
    const auto same_rows = [](const std::optional<DeviceRowRange> &a, const std::optional<DeviceRowRange> &b) {
        return a.has_value() == b.has_value() && (!a || a->captureIdentity() == b->captureIdentity());
    };
    if (routed.output.tensor != p.output.tensor || routed.output.id != p.output.id || routed.family != p.family ||
        routed.rows != p.rows || routed.model_columns != int(binding->original.modelColumns()) ||
        routed.phase != p.phase || !same_rows(routed.live_rows, p.live_rows))
        throw std::logic_error("Final FFN cannot replace the original local-partial publication contract");
    if (finalization.prefix.empty() || finalization.shared_ffn_node.empty())
        throw std::invalid_argument("Final FFN requires explicit local producer and graph identities");
    const auto *shared_node = graph.getNode(finalization.shared_ffn_node);
    const auto *shared = shared_node ? dynamic_cast<const SharedExpertFFNStage *>(shared_node->stage.get()) : nullptr;
    if (!shared || shared->device() != binding->device())
        throw std::invalid_argument("Final FFN requires a real shared-FFN producer on the original participant");
    const auto &s = shared->declaration();
    const auto *count = p.live_rows ? p.live_rows->countOwner() : nullptr;
    const bool decode_equivalent = p.row_mode == MoEIntermediateShardRowMode::Grouped && p.phase != MoEOverlayServicePhaseHint::Prefill;
    // Finalizing a complete verifier FFN must also close its history lifecycle.
    // Local projection stages own no history boundary, so the original router
    // must declare StaticNoPublication or the admitted accepted-row publisher.
    const auto *router_node = graph.getNode(p.router_node);
    const auto *router = router_node ? dynamic_cast<const MoERoutingStage *>(router_node->stage.get()) : nullptr;
    if (!router || router->groupedVerifierHistogramRole() !=
            selectMoEGroupedVerifierHistogramRole(decode_equivalent,
                p.demand == MoEGroupedPlanDemand::DeferredAcceptedRows))
        throw std::invalid_argument("Final FFN router has no matching explicit verifier-history boundary");
    if (s.output_role != SharedExpertOutputRole::ParticipantLocalPartial || s.phase != p.phase ||
        s.input != p.hidden.tensor || s.input_buffer_id != p.hidden.id || s.seq_len != p.rows ||
        s.d_model != routed.model_columns || s.intermediate <= 0 || !s.output ||
        s.active_row_count_device != count || s.force_decode_equivalent_verifier_prefill ||
        s.force_grouped_verifier_prefill_for_decode != decode_equivalent || s.disable_grouped_decode_shortcut ||
        (decode_equivalent && s.required_router_q8_publication != p.kernel_owner->router_q8_publication) ||
        (s.required_router_q8_publication && s.required_router_q8_publication != p.kernel_owner->router_q8_publication) ||
        !s.gate_w || !s.up_w || !s.down_w || !s.prepared_store ||
        !s.prepared_ref_gate || !s.prepared_ref_up || !s.prepared_ref_down ||
        s.prepared_store->modelId() != p.family->model())
        throw std::invalid_argument("Final FFN shared producer changed its original source, numerical phase, rows or local-partial role");

    // Shared F is its own original source axis. Authenticate committed Store
    // rectangles rather than deriving it from the unrelated routed F cuts or
    // rebuilding a participant/source map on the host.
    const auto &cohort = *p.family->cohort();
    const auto member = p.family->participantIndex();
    if (!finalization.shared_weights || finalization.shared_weights->strategy().model_id != p.family->model() ||
        finalization.shared_weights->strategy().tp_degree != int(cohort.participants().size()) ||
        finalization.shared_weights->strategy().devices.size() != cohort.participants().size())
        throw std::invalid_argument("Final FFN requires its original frozen shared plan and native TP degree");
    finalization.shared_weights->validateForGraph();
    const auto *gate_input = finalization.shared_weights->optionalLayerForDevice(
        binding->layer, "ffn_gate_inp_shexp.weight", binding->device());
    if (ungated)
    {
        if (gate_input || !binding->device().is_cuda() || binding->directRoutedPublish() ||
            finalization.execution != MoEIntermediateShardFFNExecution::Staged)
            throw std::invalid_argument("Ungated FFN requires an original CUDA route-slot source with no shared input gate");
    }
    else if (!gate_input || !gate_input->immutable || !gate_input->tensor_owner ||
        gate_input->tensor_owner.get() != gate_input->tensor || gate_input->identity.model_id != p.family->model() ||
        gate_input->identity.role != WeightRole::SharedExpertInputGate ||
        gate_input->identity.tp_rank_or_device_index != int(member) ||
        gate_input->slice.source_rows != std::size_t(routed.model_columns) || gate_input->slice.source_cols != 1 ||
        gate_input->slice.row_start || gate_input->slice.col_start ||
        gate_input->slice.row_count != std::size_t(routed.model_columns) || gate_input->slice.col_count != 1 ||
        gate_input->slice.expert_start || gate_input->slice.expert_count || !gate_input->slice.expert_ids.empty())
        throw std::invalid_argument("Final FFN requires the original replicated shared input-gate binding");
    auto *shared_gate = gate_input ? gate_input->tensor : nullptr;
    const auto scope = "Final FFN layer=" + std::to_string(binding->layer) +
        " device=" + binding->device().toString() + " member=" + std::to_string(member) +
        " original_participant=" + std::to_string(cohort.participants()[member].participant_id);
    const auto source_binding = [&](const PreparedWeightRef &ref, TensorBase *tensor, WeightRole role) {
        const auto source_scope = scope + " role=" + toString(role) + " binding=" + std::to_string(ref.binding_id);
        const auto original = s.prepared_store->binding(ref);
        if (!original)
            throw std::invalid_argument(source_scope + " has no original prepared-store binding");
        if (!original->immutable || ref.model_id != p.family->model() || ref.device != binding->device() ||
            original->identity.model_id != p.family->model() || original->identity.layer != binding->layer ||
            original->identity.role != role || original->identity.tp_rank_or_device_index != int(member))
            throw std::invalid_argument(source_scope + " changed immutable original identity: immutable=" +
                std::to_string(original->immutable) + " source_model=" + std::to_string(original->identity.model_id.value) +
                " source_layer=" + std::to_string(original->identity.layer) + " source_role=" + toString(original->identity.role) +
                " source_member=" + std::to_string(original->identity.tp_rank_or_device_index));
        if (original->tensor != tensor || !original->tensor_owner || original->tensor_owner.get() != tensor)
            throw std::invalid_argument(source_scope + " changed original tensor ownership: tensor_match=" +
                std::to_string(original->tensor == tensor) + " owner_present=" + std::to_string(bool(original->tensor_owner)) +
                " owner_match=" + std::to_string(original->tensor_owner.get() == tensor));
        const auto &cut = original->slice;
        if (!cut.source_rows || !cut.source_cols || !cut.row_count || !cut.col_count ||
            cut.source_rows > std::size_t(std::numeric_limits<int>::max()) ||
            cut.source_cols > std::size_t(std::numeric_limits<int>::max()) ||
            cut.expert_start || cut.expert_count || !cut.expert_ids.empty() || tensor->shape().size() != 2)
            throw std::invalid_argument(source_scope + " has incomplete original matrix/cut metadata: source_N=" +
                std::to_string(cut.source_rows) + " source_K=" + std::to_string(cut.source_cols) +
                " first_N=" + std::to_string(cut.row_start) + " local_N=" + std::to_string(cut.row_count) +
                " first_K=" + std::to_string(cut.col_start) + " local_K=" + std::to_string(cut.col_count));
        const auto &declared = finalization.shared_weights->bindings();
        const auto source = std::find_if(declared.begin(), declared.end(), [&](const auto &entry) {
            return entry.binding_id == ref.binding_id && entry.identity.sameSourceDefinition(original->identity) &&
                entry.slice == original->slice && entry.tensor_owner == original->tensor_owner;
        });
        if (source == declared.end())
            throw std::invalid_argument(source_scope + " prepared source is absent or changed in its original participant-local frozen set");
        return *original;
    };
    const auto gate = source_binding(*s.prepared_ref_gate, s.gate_w, WeightRole::SharedExpertGate);
    const auto up = source_binding(*s.prepared_ref_up, s.up_w, WeightRole::SharedExpertUp);
    const auto down = source_binding(*s.prepared_ref_down, s.down_w, WeightRole::SharedExpertDown);
    // GPU preparation retains the original WeightBinding slice/identity and
    // actual tensor owner. native_source is a CPU final-consumer field and is
    // deliberately neither required nor fabricated for GPU shared operands.
    const auto &g = gate.slice, &u = up.slice, &d = down.slice;
    const auto h = std::size_t(routed.model_columns), local_f = std::size_t(s.intermediate);
    const auto shared_f = g.source_rows;
    if (g.source_cols != h || u.source_rows != shared_f || u.source_cols != h ||
        d.source_rows != h || d.source_cols != shared_f ||
        g.row_start != u.row_start || g.row_count != local_f || u.row_count != local_f ||
        g.col_start || u.col_start || g.col_count != h || u.col_count != h ||
        d.row_start || d.row_count != h || d.col_start != g.row_start || d.col_count != local_f ||
        !shared_f || local_f > shared_f || g.row_start > shared_f || local_f > shared_f - g.row_start)
        throw std::invalid_argument(scope + " shared triplet source/cuts disagree: H=" + std::to_string(h) +
            " source_F=" + std::to_string(shared_f) + " declared_local_F=" + std::to_string(local_f) +
            " gate=[" + std::to_string(g.row_start) + "," + std::to_string(g.row_count) +
            "] up=[" + std::to_string(u.row_start) + "," + std::to_string(u.row_count) +
            "] down_K=[" + std::to_string(d.col_start) + "," + std::to_string(d.col_count) + "]");
    // Production freezes sources per participant. Their original retained
    // dense/shared assignment proves complete F ownership without inventing
    // peer bindings or reconstructing another sharding formula. These are the
    // SAME d_ff_start/count fields consumed by WeightManager's FFN slicer.
    const auto *partition = finalization.shared_partition;
    const bool original_singleton = cohort.participants().size() == 1 &&
        finalization.shared_weights->strategy().mode == WeightInferenceMode::SingleDevice &&
        member == 0 && g.row_start == 0 && local_f == shared_f;
    if (!partition && !original_singleton)
        throw std::invalid_argument(scope + " requires its original shared TP partition; only an original SingleDevice full source is an identity");
    if (partition && (!partition->validate() || partition->worldSize() != int(cohort.participants().size()) ||
        partition->totalDFF() != int(shared_f)))
        throw std::invalid_argument(scope + " has no valid original shared TP partition matching source_F=" + std::to_string(shared_f));
    if (partition)
    {
        const auto &local_shared = partition->forRank(int(member));
        if (local_shared.d_ff_start != int(g.row_start) || local_shared.d_ff_count != int(local_f))
            throw std::invalid_argument(scope + " prepared shared cut differs from original TP assignment: first_F=" +
                std::to_string(g.row_start) + " local_F=" + std::to_string(local_f) + " assignment=[" +
                std::to_string(local_shared.d_ff_start) + "," + std::to_string(local_shared.d_ff_count) + "]");
    }
    std::size_t shared_cursor = 0;
    for (std::size_t index = 0; index < cohort.participants().size(); ++index)
    {
        const auto device = cohort.participants()[index].address.toLocalDeviceId();
        if (finalization.shared_weights->strategy().devices[index] != device)
            throw std::invalid_argument("Final FFN shared plan changed original native participant order");
        if (partition)
        {
            const auto &original = partition->forRank(int(index));
            if (original.device != device || original.d_ff_start != int(shared_cursor) || original.d_ff_count <= 0 ||
                shared_cursor > shared_f || std::size_t(original.d_ff_count) > shared_f - shared_cursor)
                throw std::invalid_argument("Final FFN original shared assignment must cover F exactly once in native member order");
            shared_cursor += std::size_t(original.d_ff_count);
        }
        else
            shared_cursor += local_f; // Original full SingleDevice cut, already authenticated above.
    }
    if (shared_cursor != shared_f)
        throw std::invalid_argument("Final FFN original shared assignment omits source F columns");
    DeviceMoEExpertDescriptor prepared{};
    // The ungated native fold consumes the already-published shared result,
    // not GEMM descriptors. Its producer owns the prepared triplet contract.
    if (!ungated && !exportDeviceMoEExpertWeightDescriptors(s.prepared_store->gemmKernel(*s.prepared_ref_gate),
            s.prepared_store->gemmKernel(*s.prepared_ref_up), s.prepared_store->gemmKernel(*s.prepared_ref_down),
            routed.model_columns, s.intermediate, prepared))
        throw std::invalid_argument(scope + " prepared GEMM descriptor triple cannot export original H=" +
            std::to_string(h) + " local_F=" + std::to_string(local_f));

    auto *combined = dynamic_cast<TensorBase *>(finalization.local_combined.tensor);
    const auto elements = std::size_t(p.rows) * h;
    if ((!ungated && (!shared_gate || shared_gate->native_type() != TensorType::FP32 || shared_gate->numel() != h)) ||
        !combined || combined->native_type() != TensorType::FP32 || combined->numel() < elements ||
        s.output->native_type() != TensorType::FP32 || s.output->numel() < elements)
        throw std::invalid_argument("Final FFN requires admitted FP32 shared/combined banks and the declared gate policy");
    const std::array arenas{p.hidden, p.routing_indices, p.routing_weights, p.route_partials, p.output,
        MoEIntermediateShardTensorBinding{s.output, s.output_buffer_id}, finalization.local_combined};
    for (std::size_t i = 0; i < arenas.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (arenas[i].tensor && arenas[j].tensor &&
                (arenas[i].tensor == arenas[j].tensor || arenas[i].id == arenas[j].id ||
                 (arenas[i].tensor->gpu_data_ptr() && arenas[i].tensor->gpu_data_ptr() == arenas[j].tensor->gpu_data_ptr())))
                throw std::invalid_argument("Final FFN requires distinct original routed, shared and combined arena roles");

    if (shared_gate)
        for (const auto &arena : arenas)
            if (shared_gate == arena.tensor || (shared_gate->gpu_data_ptr() &&
                shared_gate->gpu_data_ptr() == arena.tensor->gpu_data_ptr()))
                throw std::invalid_argument("Final FFN gate weight cannot alias mutable activation storage");
    auto sum = std::move(finalization.final_sum);
    auto *tp = dynamic_cast<ILocalTPContext *>(sum.tp_ctx);
    if (!tp || sum.device_id != binding->device() || tp->degree() != int(cohort.participants().size()) ||
        sum.sideband_device_index != int(member) ||
        tp->devices().size() != cohort.participants().size())
        throw std::logic_error("Final FFN sum requires the original native cohort and local coordinate");
    for (std::size_t index = 0; index < cohort.participants().size(); ++index)
        if (tp->devices()[index] != cohort.participants()[index].address)
            throw std::logic_error("Final FFN sum changed the original participant reduction order");
    const bool singleton_identity = tp->degree() == 1 && tp->backend() == CollectiveBackendType::HOST;
    const bool prefill_native_sum_allowed =
        p.phase == MoEOverlayServicePhaseHint::Prefill &&
        sum.arithmetic_policy == TPAllreduceArithmeticPolicy::NativeCollective &&
        (sum.precision == "fp16" || sum.precision == "fp32");
    const bool canonical_fp32_sum =
        sum.arithmetic_policy == TPAllreduceArithmeticPolicy::CanonicalRankOrder &&
        sum.precision == "fp32";
    if ((!singleton_identity && binding->device().is_cuda() && tp->backend() != CollectiveBackendType::NCCL) ||
        (!singleton_identity && binding->device().is_rocm() && tp->backend() != CollectiveBackendType::RCCL) ||
        (!canonical_fp32_sum && !prefill_native_sum_allowed) ||
        sum.tensor != combined || sum.count != elements || sum.tensor_buffer_id != finalization.local_combined.id || sum.request_rows)
        throw std::invalid_argument("Final FFN requires one native CanonicalRankOrder FP32 whole-prefix sum (or NativeCollective FP16/FP32 on Prefill); request-row layout is unsupported");
    const auto expected_rows = p.live_rows.value_or(DeviceRowRange::fullyActive(p.rows));
    if (sum.live_rows && (sum.live_rows->rows().captureIdentity() != expected_rows.captureIdentity() ||
        sum.live_rows->elementsPerRow() != h))
        throw std::invalid_argument("Final FFN collective cannot substitute another live-row authority or row width");
    // Preserve an original native payload receipt as well as all sidebands.
    // Only construct the missing row descriptor from the sole routed owner.
    if (p.live_rows && !sum.live_rows) sum.live_rows = NativeCollectiveRows(*p.live_rows, h);
    const auto gate_name = finalization.prefix + "local_shared_gate_add", sum_name = finalization.prefix + "ffn_sum";
    if ((!sum.stage_name.empty() && sum.stage_name != sum_name) || graph.getNode(gate_name) || graph.getNode(sum_name))
        throw std::logic_error("Final FFN node identity already exists or differs from the declared sum");
    sum.stage_name = sum_name;
    if (ungated)
    {
        const auto compute_name = p.prefix + "local_fragment_compute";
        const auto *node = graph.getNode(compute_name);
        const auto *compute = node ? dynamic_cast<const Stage *>(node->stage.get()) : nullptr;
        if (!compute || compute->binding() != binding || compute->phase() != Phase::Compute ||
            !graph.hasDependency(routed.producer, compute_name) ||
            graph.hasPath(routed.producer, finalization.shared_ffn_node) ||
            graph.hasPath(finalization.shared_ffn_node, compute_name) ||
            ungated->shared.tensor != s.output || ungated->shared.id != s.output_buffer_id ||
            ungated->combined.tensor != combined || ungated->combined.id != finalization.local_combined.id)
            throw std::logic_error("Ungated FFN requires ordered original routed scratch, shared scratch, and fold roles");
        auto sum_stage = std::make_unique<TPAllreduceStage>(std::move(sum));
        // Compute and shared may reuse scratch. Delay the original ordered
        // fold, not the routed projection, and consume shared in that same pass.
        graph.addTypedDependency(finalization.shared_ffn_node, compute_name, GraphDependencyKind::ScratchOrder);
        graph.addTypedDependency(routed.producer, finalization.shared_ffn_node);
        graph.addNode(sum_name, std::move(sum_stage), binding->device());
        graph.addTypedDependency(sum_name, routed.producer);
        return {sum_name, finalization.local_combined, p.family, p.live_rows, p.rows, routed.model_columns, p.phase};
    }
    SharedExpertGateStage::Params epilogue;
    epilogue.device_id = binding->device(); epilogue.input = s.input; epilogue.gate_inp = shared_gate;
    epilogue.shared_output = s.output; epilogue.routed_residual = dynamic_cast<TensorBase *>(p.output.tensor);
    epilogue.combined_output = combined; epilogue.seq_len = p.rows; epilogue.d_model = routed.model_columns;
    epilogue.active_row_count_device = count; epilogue.output_role = SharedExpertOutputRole::ParticipantLocalPartial;
    epilogue.phase = p.phase; epilogue.input_buffer_id = p.hidden.id; epilogue.output_buffer_id = s.output_buffer_id;
    epilogue.residual_buffer_id = p.output.id; epilogue.combined_output_buffer_id = finalization.local_combined.id;
    // Both constructors validate before any topology mutation. The original
    // sum owns its existing sideband metadata/workspace publication unchanged.
    auto gate_stage = std::make_unique<SharedExpertGateStage>(epilogue);
    auto sum_stage = std::make_unique<TPAllreduceStage>(std::move(sum));
    if(finalization.execution==MoEIntermediateShardFFNExecution::ResidentCandidate)
    {
        const auto compute_name=p.prefix+"local_fragment_compute";
        const auto *compute_node=graph.getNode(compute_name);
        const auto *compute=compute_node ? dynamic_cast<const Stage *>(compute_node->stage.get()) : nullptr;
        if(!compute || compute->binding()!=binding || compute->phase()!=Phase::Compute)
            throw std::logic_error("Resident FFN must consume this graph's original routed compute and fold");
        auto resident=std::make_unique<ResidentStage>(binding,s,prepared,shared_gate,
            finalization.local_combined,finalization.shared_ffn_node,unsigned(g.row_start));
        // The original shared branch follows the routed fold because they
        // reuse scratch. Keep that sink's public graph identity and preserve
        // every external input; only the explicit final sum consumes its new
        // combined publication. The generic graph API rejects hidden interior
        // consumers or any communication/capture boundary before mutation.
        graph.replaceClosedLocalRegion({compute_name,routed.producer,finalization.shared_ffn_node},
            finalization.shared_ffn_node,std::move(resident));
        graph.addNode(sum_name,std::move(sum_stage),binding->device());
        graph.addDependency(sum_name,finalization.shared_ffn_node);
        return {sum_name,finalization.local_combined,p.family,p.live_rows,p.rows,routed.model_columns,p.phase};
    }
#ifdef HAVE_ROCM
    const bool original_fp16_router=router &&
        router->declaration().routed_pipeline_kernel_owner==p.kernel_owner &&
        router->declaration().input==p.hidden.tensor && p.live_rows &&
        router->declaration().active_row_count_device==p.live_rows->countOwner() &&
        router->declaration().gate_weights && router->declaration().gate_weights->native_type()==TensorType::FP16;
    if(auto selection=groupedFFNFrontierProgram(*binding,s,prepared,original_fp16_router))
    {
        const auto compute_name=p.prefix+"local_fragment_compute";
        const auto* node=graph.getNode(compute_name);
        const auto* compute=node?dynamic_cast<const Stage*>(node->stage.get()):nullptr;
        if(!compute || compute->binding()!=binding || compute->phase()!=Phase::Compute)
            throw std::logic_error("Grouped FFN frontier lost the original local compute producer");
        if(frontier::usesExactK32Sums(selection->program)) {
            auto& owner=*p.kernel_owner;
            if(!original_fp16_router)
                throw std::logic_error("Exact K32 sums need the original shared counted FP16 router owner");
            if(!owner.kernel)owner.kernel=llaminar::v2::kernels::KernelFactory::createMoEKernel(binding->device());
            if(!owner.kernel || !owner.kernel->bindRouterQ8HiddenPublication(owner.router_q8_publication,
                    MoERouterQ8PublicationAccess::ProducerAndConsumerWithExactK32Sums))
                throw std::logic_error("Exact K32 sum publication failed cold binding");
        }
        auto frontier=std::make_unique<GroupedFFNFrontierStage>(binding,s,prepared,std::move(*selection),shared_gate,
            finalization.local_combined,finalization.shared_ffn_node);
        graph.replaceClosedLocalRegion({compute_name,routed.producer,finalization.shared_ffn_node},
            finalization.shared_ffn_node,std::move(frontier));
        graph.addNode(sum_name,std::move(sum_stage),binding->device());
        graph.addDependency(sum_name,finalization.shared_ffn_node);
        return {sum_name,finalization.local_combined,p.family,p.live_rows,p.rows,routed.model_columns,p.phase};
    }
#endif
    // The shared grouped kernel borrows only immutable original router Q8
    // addresses, never its mutable grouping state. Make its producer edge
    // explicit before the existing shared stage can be scheduled.
    if (s.required_router_q8_publication && std::find(shared_node->dependencies.begin(),
            shared_node->dependencies.end(), p.router_node) == shared_node->dependencies.end())
        graph.addDependency(finalization.shared_ffn_node, p.router_node);
    graph.addNode(gate_name, std::move(gate_stage), binding->device());
    graph.addDependency(gate_name, routed.producer);
    graph.addDependency(gate_name, finalization.shared_ffn_node);
    graph.addNode(sum_name, std::move(sum_stage), binding->device());
    graph.addDependency(sum_name, gate_name);
    return {sum_name, finalization.local_combined, p.family, p.live_rows, p.rows, routed.model_columns, p.phase};
}

/** @brief Borrow the original router under the caller's closed M1 graph role. */
static void lowerNativeLayoutRouterFFNForRole(ComputeGraph& graph,const std::string& resident_node,
    ResidentFFNGraphRole role)
{
    auto* node=graph.getNode(resident_node);
    const auto* resident=node?dynamic_cast<const ResidentStage*>(node->stage.get()):nullptr;
    if(!resident)throw std::invalid_argument("Native-layout router FFN requires its original resident stage");
    const auto router_name=resident->routerName();
    const auto* router_node=graph.getNode(router_name);
    const auto* router=router_node?dynamic_cast<const MoERoutingStage*>(router_node->stage.get()):nullptr;
    if(!router)throw std::invalid_argument("Native-layout router FFN requires its original graph router");
    auto replacement=resident->withNativeRouter(router->declaration(),role);
    graph.replaceClosedLocalRegion({router_name,resident_node},resident_node,std::move(replacement));
}

/** @copydoc lowerNativeLayoutRouterFFN */
void lowerNativeLayoutRouterFFN(ComputeGraph& graph,const std::string& resident_node)
{
    lowerNativeLayoutRouterFFNForRole(graph,resident_node,ResidentFFNGraphRole::LocalRegion);
}

/** @brief Close a matched original HC/FFN region while preserving declared outside edges. */
static void lowerFullNativeHCFFNRegion(ComputeGraph& graph,const std::string& resident_node,
    const std::string& previous_write_node,const std::string& hc_read_node,
    ResidentFFNGraphRole role=ResidentFFNGraphRole::LocalRegion)
{
    auto* node=graph.getNode(resident_node);
    const auto* resident=node?dynamic_cast<const ResidentStage*>(node->stage.get()):nullptr;
    if(!resident)throw std::invalid_argument("Full native HC/FFN requires its original resident FFN sink");
    auto region=Qwen4ExpHyperconnectionBuilder::describeFullNativeReadRegion(graph,previous_write_node,hc_read_node);
    const auto* read=dynamic_cast<const Qwen4ExpPrimitiveStage*>(graph.getNode(region.read)->stage.get());
    const auto& operation=std::get<Qwen4ExpPrimitiveStage::ResidualRead>(read->getParams().operation);
    auto prefix=Qwen4ExpHyperconnectionBuilder::retainFullNativeReadPhase(graph,region);
    auto replacement=resident->withFullNativePrefix(std::move(prefix),operation.output,
        rocm::FullNativeHCFFNImplementation::Canonical,role);
    GraphComposer composer(graph);
    std::vector<GraphNodeRef> members{
        composer.ref(region.previous_write), composer.ref(region.branch_norm),
        composer.ref(region.down), composer.ref(region.up), composer.ref(region.read),
        composer.ref(resident_node)};
    if(!region.injection.empty())members.push_back(composer.ref(region.injection));
    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = std::move(members),
        .terminal = composer.ref(resident_node),
        .replacement = std::move(replacement),
        .capture_policy = LocalRegionCapturePolicy::Unannotated,
    });
}

/** @copydoc lowerFullNativeHCFFN */
void lowerFullNativeHCFFN(ComputeGraph& graph,const std::string& resident_node,
    const std::string& previous_write_node,const std::string& hc_read_node)
{
    lowerFullNativeHCFFNRegion(graph,resident_node,previous_write_node,hc_read_node);
}

/** @brief Match the staged residual reader to its original attention write. */
static const ComputeNode& originalM1HCRead(const ComputeGraph& graph,const std::string& previous_write_node)
{
    using HC=Qwen4ExpPrimitiveStage;
    const auto* boundary=graph.getNode(previous_write_node);
    const auto* write=boundary?dynamic_cast<const HC*>(boundary->stage.get()):nullptr;
    if(!write||!std::holds_alternative<HC::ResidualWrite>(write->getParams().operation)||!boundary->device.is_gpu())
        throw std::invalid_argument("Retained M1 HC/FFN requires the original GPU attention write boundary");
    const auto order=graph.getExecutionOrder();
    const ComputeNode* norm=nullptr;
    const ComputeNode* read=nullptr;
    const auto depends=[](const ComputeNode& node,const std::string& producer) {
        return std::find(node.dependencies.begin(),node.dependencies.end(),producer)!=node.dependencies.end();
    };
    for(const auto& name:order) {
        const auto* node=graph.getNode(name);
        const auto* primitive=dynamic_cast<const HC*>(node->stage.get());
        if(!primitive||node->device!=boundary->device)continue;
        if(depends(*node,previous_write_node)&&std::holds_alternative<HC::BranchRMSNorm>(primitive->getParams().operation)) {
            if(norm)throw std::invalid_argument("Retained M1 HC/FFN has multiple original normalization edges");
            norm=node;
        }
        if(norm&&depends(*node,norm->name)&&std::holds_alternative<HC::ResidualRead>(primitive->getParams().operation)) {
            if(read)throw std::invalid_argument("Retained M1 HC/FFN has multiple original residual-read edges");
            read=node;
        }
    }
    if(!read)throw std::invalid_argument("Retained M1 HC/FFN requires its original staged HC read");
    return *read;
}

/** @brief Lower one exact retained ROCm local region with its original invocation role. */
static void lowerRetainedM1HCFFNForRole(ComputeGraph& graph,const std::string& previous_write_node,
    ResidentFFNGraphRole role)
{
    const auto& read=originalM1HCRead(graph,previous_write_node);
    const ComputeNode* sink=nullptr;
    const auto order=graph.getExecutionOrder();
    const auto depends=[](const ComputeNode& node,const std::string& producer) {
        return std::find(node.dependencies.begin(),node.dependencies.end(),producer)!=node.dependencies.end();
    };
    for(const auto& name:order) {
        const auto* node=graph.getNode(name);
        const auto* resident=dynamic_cast<const ResidentStage*>(node->stage.get());
        if(!resident||node->device!=read.device)continue;
        const auto* router=graph.getNode(resident->routerName());
        if(!router||(!depends(*node,read.name)&&!depends(*router,read.name)))continue;
        if(sink)throw std::invalid_argument("Retained M1 HC/FFN has multiple original local FFN sinks");
        sink=node;
    }
    if(!sink)throw std::invalid_argument("Retained M1 HC/FFN requires its original resident local FFN sink");
    const auto sink_name=sink->name,read_name=read.name;
    lowerNativeLayoutRouterFFNForRole(graph,sink_name,role);
    lowerFullNativeHCFFNRegion(graph,sink_name,previous_write_node,read_name,role);
}

/** @copydoc lowerRetainedM1HCFFN */
void lowerRetainedM1HCFFN(ComputeGraph& graph,const std::string& previous_write_node)
{
    lowerRetainedM1HCFFNForRole(graph,previous_write_node,ResidentFFNGraphRole::LocalRegion);
}

/** @copydoc lowerRetainedM1HCFFNMainInference */
void lowerRetainedM1HCFFNMainInference(ComputeGraph& graph,const std::string& previous_write_node)
{
    lowerRetainedM1HCFFNForRole(graph,previous_write_node,ResidentFFNGraphRole::MainInference);
}

/** @copydoc lowerCUDAMappedRetainedM1HCFFN */
void lowerCUDAMappedRetainedM1HCFFN(ComputeGraph& graph,const std::string& previous_write_node)
{
#ifdef HAVE_CUDA
    const auto& read=originalM1HCRead(graph,previous_write_node);
    if(!read.device.is_cuda())
        throw std::invalid_argument("CUDA retained QFN requires a CUDA participant");
    using HC=Qwen4ExpPrimitiveStage;
    const auto& mixed=std::get<HC::ResidualRead>(static_cast<const HC&>(*read.stage).getParams().operation).output;
    const auto order=graph.getExecutionOrder();
    const MoERoutingStage* router=nullptr;
    const SharedExpertFFNStage* shared=nullptr;
    std::string router_name,shared_name;
    const auto depends=[](const ComputeNode& node,const std::string& producer) {
        return std::find(node.dependencies.begin(),node.dependencies.end(),producer)!=node.dependencies.end();
    };
    for(const auto& name:order)
    {
        const auto& node=*graph.getNode(name);
        if(node.device!=read.device || !depends(node,read.name))continue;
        if(const auto* stage=dynamic_cast<const MoERoutingStage*>(node.stage.get());
            stage && stage->declaration().input==mixed.tensor)
        {
            if(router)throw std::invalid_argument("CUDA retained QFN has multiple router readers");
            router=stage;
            router_name=name;
        }
        if(const auto* stage=dynamic_cast<const SharedExpertFFNStage*>(node.stage.get());
            stage && stage->declaration().input==mixed.tensor)
        {
            if(shared)throw std::invalid_argument("CUDA retained QFN has multiple shared readers");
            shared=stage;
            shared_name=name;
        }
    }
    std::shared_ptr<Binding> binding;
    const MoEExpertComputeStage* compute_stage=nullptr;
    std::string terminal;
    for(const auto& name:order)
    {
        const auto& node=*graph.getNode(name);
        if(node.device!=read.device || !depends(node,router_name))continue;
        if(const auto* stage=dynamic_cast<const Stage*>(node.stage.get());
            stage && stage->phase()==Phase::Compute &&
            stage->binding()->local_result==LocalResult::RouteSlots &&
            stage->binding()->params.router_node==router_name)
        {
            if(binding || compute_stage)throw std::invalid_argument("CUDA retained QFN has multiple route-slot publishers");
            binding=stage->binding();
            terminal=name;
        }
        else if(const auto* comp=dynamic_cast<const MoEExpertComputeStage*>(node.stage.get());
            comp && comp->declaration().input==mixed.tensor &&
            comp->declaration().moe_runtime_table!=nullptr &&
            comp->declaration().canonical_route_contributions!=nullptr &&
            comp->declaration().canonical_route_layout==MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots &&
            (comp->declaration().weight_descriptor_source==MoEDecodeDescriptorSource::RuntimePlacementTable ||
             comp->declaration().weight_descriptor_source==MoEDecodeDescriptorSource::StaticDescriptorTable))
        {
            if(binding || compute_stage)throw std::invalid_argument("CUDA retained QFN has multiple route-slot publishers");
            compute_stage=comp;
            terminal=name;
        }
    }
    const bool valid_hidden = !mixed.byteOffset && (binding ? (binding->params.hidden.id==mixed.buffer)
        : (compute_stage && compute_stage->declaration().input_buffer_id==mixed.buffer));
    if(!router || !shared || (!binding && !compute_stage) || !valid_hidden)
        throw std::invalid_argument("CUDA retained QFN requires the original router and local routed/shared publishers");
    auto region=Qwen4ExpHyperconnectionBuilder::describeFullNativeReadRegion(graph,previous_write_node,
        read.name,Qwen4ExpHCInjectionOwnership::DiscoverInRegion);
    if(region.injection==graph.terminalNode())
        region.injection.clear();
    auto prefix=Qwen4ExpHyperconnectionBuilder::retainFullNativeReadPhase(graph,region);
    std::vector<std::string> members{region.previous_write,region.branch_norm,region.down,region.up,region.read,
        router_name,shared_name,terminal};
    if(!region.injection.empty())
        members.push_back(region.injection);
    std::unordered_set<std::string> packet_nodes;
    for (const auto& name : order)
    {
        const auto& node = *graph.getNode(name);
        const auto type = node.stage->type();
        if ((type == ComputeStageType::MOE_OVERLAY_ACTIVATION_DISPATCH_PACK ||
                type == ComputeStageType::MOE_OVERLAY_TICKET_PUBLISH) &&
            std::any_of(node.dependencies.begin(), node.dependencies.end(), [&](const auto& dependency) {
                return dependency == router_name || packet_nodes.contains(dependency);
            }))
            packet_nodes.insert(name);
    }
    CUDARetainedEarlyRouteReaders early_readers;
    if(!packet_nodes.empty())
    {
        const auto& route=router->declaration();
        for(const auto& name:packet_nodes)
        {
            auto& reader=*graph.getNode(name);
            const bool is_ticket = reader.stage->type() == ComputeStageType::MOE_OVERLAY_TICKET_PUBLISH;
            if(reader.device!=read.device ||
                (is_ticket && !ownsHeterogeneousTicketBoundary(graph.nativeCaptureEnvelope())) ||
                std::any_of(reader.dependencies.begin(),reader.dependencies.end(),[&](const auto& dependency) {
                    return dependency!=router_name && dependency!=terminal && dependency!=read.name &&
                        !packet_nodes.contains(dependency);
                }))
                throw std::invalid_argument("CUDA retained QFN packet has a dependency outside its early router publication: " + name);
            const auto bind=[&](auto& stage,const auto& declaration, auto& publication) {
                if(declaration.hidden!=mixed.tensor || declaration.routing_indices!=route.output_indices ||
                    declaration.routing_weights!=route.output_weights)
                    throw std::invalid_argument("CUDA retained QFN packet changed its early arena source: " + name);
                if (!publication)
                    publication=makeCUDAEarlyPacketPublication();
                stage.bindEarlyRoutePublication(publication,route.active_row_count_device);
            };
            if(auto* dispatch=dynamic_cast<MoEOverlayActivationDispatchPackStage*>(reader.stage.get()))
                bind(*dispatch,dispatch->getParams(),early_readers.mapped_dispatch);
            else if(auto* batch=dynamic_cast<MoEOverlayActivationDispatchPackBatchStage*>(reader.stage.get()))
                bind(*batch,batch->getParams(),early_readers.mapped_dispatch);
            else if(auto* ticket=dynamic_cast<MoEOverlayTicketPublishStage*>(reader.stage.get()))
                bind(*ticket,ticket->params(),early_readers.cpu_ticket);
            else
                throw std::invalid_argument("CUDA retained QFN has an unknown early packet stage: " + name);
        }
    }
    std::unique_ptr<IComputeStage> replacement = binding
        ? std::make_unique<CUDARetainedStage>(binding,router->declaration(),shared->declaration(),
              std::move(prefix),std::move(early_readers),terminal)
        : std::make_unique<CUDARetainedStage>(compute_stage->declaration(),router->declaration(),shared->declaration(),
              std::move(prefix),std::move(early_readers),terminal);
    GraphComposer composer(graph);
    std::vector<GraphNodeRef> member_refs;
    member_refs.reserve(members.size());
    for (const auto& name : members) member_refs.push_back(composer.ref(name));
    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = std::move(member_refs),
        .terminal = composer.ref(terminal),
        .replacement = std::move(replacement),
        .capture_policy = graph.defaultLocalRegionCapturePolicy(),
    });
#else
    (void)graph;
    (void)previous_write_node;
    throw std::invalid_argument("CUDA retained QFN requires a compiled CUDA backend");
#endif
}

/** @copydoc lowerROCmMappedRetainedM1HCFFN */
void lowerROCmMappedRetainedM1HCFFN(ComputeGraph& graph,const std::string& previous_write_node)
{
#ifdef HAVE_ROCM
    const auto& read=originalM1HCRead(graph,previous_write_node);
    if(!read.device.is_rocm() || !requiresHeterogeneousTicketSegmentation(graph.nativeCaptureEnvelope()))
        throw std::invalid_argument("ROCm mapped retained QFN requires the original mapped ticket capture envelope");
    using HC=Qwen4ExpPrimitiveStage;
    const auto& mixed=std::get<HC::ResidualRead>(static_cast<const HC&>(*read.stage).getParams().operation).output;
    const auto order=graph.getExecutionOrder();
    const MoERoutingStage* router=nullptr;
    const SharedExpertFFNStage* shared=nullptr;
    std::string router_name,shared_name;
    const auto depends=[](const ComputeNode& node,const std::string& producer) {
        return std::find(node.dependencies.begin(),node.dependencies.end(),producer)!=node.dependencies.end();
    };
    for(const auto& name:order)
    {
        const auto& node=*graph.getNode(name);
        if(node.device!=read.device || !depends(node,read.name))continue;
        if(const auto* stage=dynamic_cast<const MoERoutingStage*>(node.stage.get());
            stage && stage->declaration().input==mixed.tensor)
        {
            if(router)throw std::invalid_argument("ROCm mapped retained QFN has multiple router readers");
            router=stage;
            router_name=name;
        }
        if(const auto* stage=dynamic_cast<const SharedExpertFFNStage*>(node.stage.get());
            stage && stage->declaration().input==mixed.tensor)
        {
            if(shared)throw std::invalid_argument("ROCm mapped retained QFN has multiple shared readers");
            shared=stage;
            shared_name=name;
        }
    }
    std::shared_ptr<Binding> binding;
    std::string terminal;
    for(const auto& name:order)
    {
        const auto& node=*graph.getNode(name);
        const auto* stage=dynamic_cast<const Stage*>(node.stage.get());
        if(!stage || node.device!=read.device || stage->phase()!=Phase::Compute ||
            stage->binding()->local_result!=LocalResult::RouteSlots ||
            stage->binding()->params.router_node!=router_name || !depends(node,router_name))continue;
        if(binding)throw std::invalid_argument("ROCm mapped retained QFN has multiple route-slot publishers");
        binding=stage->binding();
        terminal=name;
    }
    if(!router || !shared || !binding || mixed.byteOffset || binding->params.hidden.id!=mixed.buffer)
        throw std::invalid_argument("ROCm mapped retained QFN requires the original router and local routed/shared publishers");
    const auto region=Qwen4ExpHyperconnectionBuilder::describeFullNativeReadRegion(graph,previous_write_node,
        read.name,Qwen4ExpHCInjectionOwnership::DiscoverInRegion);
    auto prefix=Qwen4ExpHyperconnectionBuilder::retainFullNativeReadPhase(graph,region);
    std::vector<std::string> members{region.previous_write,region.branch_norm,region.down,region.up,region.read,
        router_name,shared_name,terminal};
    if(!region.injection.empty())members.push_back(region.injection);
    std::unordered_set<std::string> packet_nodes;
    for (const auto& name : order)
    {
        const auto& node = *graph.getNode(name);
        const auto type = node.stage->type();
        if ((type == ComputeStageType::MOE_OVERLAY_ACTIVATION_DISPATCH_PACK ||
                type == ComputeStageType::MOE_OVERLAY_TICKET_PUBLISH) &&
            std::any_of(node.dependencies.begin(), node.dependencies.end(), [&](const auto& dependency) {
                return dependency == router_name || packet_nodes.contains(dependency);
            }))
            packet_nodes.insert(name);
    }
    CUDARetainedEarlyRouteReaders early_readers;
    if(!packet_nodes.empty())
    {
        const auto& route=router->declaration();
        for(const auto& name:packet_nodes)
        {
            auto& reader=*graph.getNode(name);
            if(reader.device!=read.device || !ownsHeterogeneousTicketBoundary(graph.nativeCaptureEnvelope()) ||
                std::any_of(reader.dependencies.begin(),reader.dependencies.end(),[&](const auto& dependency) {
                    return dependency!=router_name && dependency!=terminal && dependency!=read.name &&
                        !packet_nodes.contains(dependency);
                }))
                throw std::invalid_argument("ROCm mapped retained QFN packet has a dependency outside its early router publication: " + name);
            const auto bind=[&](auto& stage,const auto& declaration, auto& publication) {
                if(declaration.hidden!=mixed.tensor || declaration.routing_indices!=route.output_indices ||
                    declaration.routing_weights!=route.output_weights)
                    throw std::invalid_argument("ROCm mapped retained QFN packet changed its early arena source: " + name);
                if (!publication)
                    publication=makeHIPEarlyPacketPublication();
                stage.bindEarlyRoutePublication(publication,route.active_row_count_device);
            };
            if(auto* dispatch=dynamic_cast<MoEOverlayActivationDispatchPackStage*>(reader.stage.get()))
                bind(*dispatch,dispatch->getParams(),early_readers.mapped_dispatch);
            else if(auto* batch=dynamic_cast<MoEOverlayActivationDispatchPackBatchStage*>(reader.stage.get()))
                bind(*batch,batch->getParams(),early_readers.mapped_dispatch);
            else if(auto* ticket=dynamic_cast<MoEOverlayTicketPublishStage*>(reader.stage.get()))
                bind(*ticket,ticket->params(),early_readers.cpu_ticket);
            else
                throw std::invalid_argument("ROCm mapped retained QFN has an unknown early packet stage: " + name);
        }
    }
    auto replacement=std::make_unique<ROCmMappedRetainedStage>(binding,router->declaration(),shared->declaration(),
        std::move(prefix),std::move(early_readers),terminal);
    GraphComposer composer(graph);
    std::vector<GraphNodeRef> member_refs;
    member_refs.reserve(members.size());
    for (const auto& name : members) member_refs.push_back(composer.ref(name));
    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = std::move(member_refs),
        .terminal = composer.ref(terminal),
        .replacement = std::move(replacement),
        .capture_policy = LocalRegionCapturePolicy::HeterogeneousTicketLocal,
    });
#else
    (void)graph;
    (void)previous_write_node;
    throw std::invalid_argument("ROCm mapped retained QFN requires a compiled ROCm backend");
#endif
}

namespace
{
    struct SingleGPULocalMoEFFNMatch
    {
        MoEExpertComputeStage::Params compute;
        const SharedExpertGateStage *gate_stage = nullptr;
        std::string compute_name;
        std::string reduce_name;
        std::string gate_name;
        TensorBase *routed_out = nullptr;
        BufferId routed_out_buffer_id = BufferId::MOE_COMBINED_OUTPUT;
        bool has_floating_experts = false;
    };

    bool discoverSingleGPULocalMoEFFN(
        const ComputeGraph &graph,
        const std::vector<std::string> &order,
        DeviceId device,
        const TensorBase *mixed_tensor,
        const std::string &router_name,
        const std::string &shared_name,
        const MoERoutingStage::Params &r,
        const SharedExpertFFNStage::Params &sh,
        int min_rows,
        int max_rows,
        SingleGPULocalMoEFFNMatch &out,
        bool allow_floating = false)
    {
        const auto depends = [](const ComputeNode &node, const std::string &producer) {
            return std::find(node.dependencies.begin(), node.dependencies.end(), producer) != node.dependencies.end();
        };

        const MoEExpertComputeStage *compute_stage = nullptr;
        std::string compute_name;
        for (const auto &name : order)
        {
            const auto &node = *graph.getNode(name);
            if (node.device != device || !depends(node, router_name)) continue;
            if (const auto *comp = dynamic_cast<const MoEExpertComputeStage *>(node.stage.get()))
            {
                const auto &c = comp->declaration();
                const bool all_enabled = c.expert_mask.empty() ||
                    std::all_of(c.expert_mask.begin(), c.expert_mask.end(), [](auto v) { return v != 0; });
                if (!comp->isCollectiveStage() &&
                    c.input == mixed_tensor &&
                    c.moe_runtime_table != nullptr &&
                    c.local_expert_start == 0 &&
                    (c.local_expert_count < 0 || c.local_expert_count == r.num_experts) &&
                    c.replica_set.num_replicated == 0 &&
                    all_enabled &&
                    (c.weight_descriptor_source == MoEDecodeDescriptorSource::RuntimePlacementTable ||
                     c.weight_descriptor_source == MoEDecodeDescriptorSource::StaticDescriptorTable) &&
                    c.seq_len >= min_rows && c.seq_len <= max_rows &&
                    c.top_k == r.top_k && c.d_model > 0 && c.expert_intermediate > 0)
                {
                    if (compute_stage) return false;
                    compute_stage = comp;
                    compute_name = name;
                }
            }
        }
        if (!compute_stage) return false;

        const auto &c = compute_stage->declaration();
        const int H = c.d_model;
        const int Fr = c.expert_intermediate;
        if (c.prepared_gate_gemm.size() != static_cast<std::size_t>(r.num_experts) ||
            c.prepared_up_gemm.size() != static_cast<std::size_t>(r.num_experts) ||
            c.prepared_down_gemm.size() != static_cast<std::size_t>(r.num_experts))
            return false;
        bool saw_floating = false;
        for (std::size_t e = 0u; e < c.prepared_gate_gemm.size(); ++e)
        {
            if (!c.prepared_gate_gemm[e] || !c.prepared_up_gemm[e] || !c.prepared_down_gemm[e])
                return false;
            DeviceMoEExpertDescriptor desc{};
            if (!exportDeviceMoEExpertWeightDescriptors(
                    c.prepared_gate_gemm[e], c.prepared_up_gemm[e], c.prepared_down_gemm[e],
                    H, Fr, desc))
                return false;
            if (desc.weight_format != DeviceMoEWeightFormat::NativeQuantised)
            {
                if (!allow_floating || !deviceMoEWeightFormatIsFloating(desc.weight_format))
                    return false;
                saw_floating = true;
            }
        }
        out.has_floating_experts = saw_floating;

        std::string reduce_name;
        TensorBase *routed_out = c.output;
        BufferId routed_out_id = c.output_buffer_id;
        std::string routed_terminal = compute_name;
        if (c.canonical_route_contributions != nullptr)
        {
            const MoECanonicalRouteReduceStage *reduce_stage = nullptr;
            for (const auto &name : order)
            {
                const auto &node = *graph.getNode(name);
                if (node.device != device || !depends(node, compute_name)) continue;
                if (const auto *rr = dynamic_cast<const MoECanonicalRouteReduceStage *>(node.stage.get());
                    rr && rr->params().reduction_role == MoECanonicalRouteReductionRole::RootOwner &&
                    rr->params().canonical_route_layout == MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots &&
                    rr->params().canonical_route_contributions == c.canonical_route_contributions &&
                    rr->params().output != nullptr)
                {
                    if (reduce_stage) return false;
                    reduce_stage = rr;
                    reduce_name = name;
                }
            }
            if (!reduce_stage) return false;
            routed_out = reduce_stage->params().output;
            routed_out_id = reduce_stage->params().output_buffer_id;
            routed_terminal = reduce_name;
        }
        if (!routed_out) return false;

        const SharedExpertGateStage *gate_stage = nullptr;
        std::string gate_name;
        for (const auto &name : order)
        {
            const auto &node = *graph.getNode(name);
            if (node.device != device || !depends(node, routed_terminal) || !depends(node, shared_name)) continue;
            if (const auto *g = dynamic_cast<const SharedExpertGateStage *>(node.stage.get()))
            {
                if (gate_stage) return false;
                gate_stage = g;
                gate_name = name;
            }
        }
        if (!gate_stage) return false;
        const auto &gt = gate_stage->declaration();
        if (gt.execution_role != SharedExpertGateStage::ExecutionRole::ReplicatedOwner ||
            gt.input != mixed_tensor || gt.shared_output != sh.output ||
            gt.routed_residual != routed_out || !gt.combined_output || !gt.gate_inp ||
            gt.gate_inp->native_type() != TensorType::FP32)
            return false;

        out.compute = c;
        out.gate_stage = gate_stage;
        out.compute_name = std::move(compute_name);
        out.reduce_name = std::move(reduce_name);
        out.gate_name = std::move(gate_name);
        out.routed_out = routed_out;
        out.routed_out_buffer_id = routed_out_id;
        return true;
    }
} // namespace

/** @copydoc lowerROCmRetainedPrefillHCFFN */
bool lowerROCmRetainedPrefillHCFFN(ComputeGraph &graph, const std::string &previous_write_node)
{
#ifdef HAVE_ROCM
    using HC = Qwen4ExpPrimitiveStage;
    const auto *boundary = graph.getNode(previous_write_node);
    const auto *boundary_prim = boundary ? dynamic_cast<const HC *>(boundary->stage.get()) : nullptr;
    if (!boundary || !boundary->device.is_rocm() || !boundary_prim ||
        !std::holds_alternative<HC::ResidualWrite>(boundary_prim->getParams().operation))
        return false;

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
            if (norm_node) return false;
            norm_node = node;
        }
        if (norm_node && depends(*node, norm_node->name) && std::holds_alternative<HC::ResidualRead>(prim->getParams().operation))
        {
            if (read_node) return false;
            read_node = node;
        }
    }
    if (!norm_node || !read_node) return false;

    const auto &mixed = std::get<HC::ResidualRead>(static_cast<const HC &>(*read_node->stage).getParams().operation).output;
    if (mixed.byteOffset != 0) return false;

    const MoERoutingStage *router_stage = nullptr;
    const SharedExpertFFNStage *shared_stage = nullptr;
    std::string router_name, shared_name;
    for (const auto &name : order)
    {
        const auto &node = *graph.getNode(name);
        if (node.device != read_node->device || !depends(node, read_node->name)) continue;
        if (const auto *s = dynamic_cast<const MoERoutingStage *>(node.stage.get());
            s && s->declaration().input == mixed.tensor)
        {
            if (router_stage) return false;
            router_stage = s;
            router_name = name;
        }
        if (const auto *s = dynamic_cast<const SharedExpertFFNStage *>(node.stage.get());
            s && s->declaration().input == mixed.tensor)
        {
            if (shared_stage) return false;
            shared_stage = s;
            shared_name = name;
        }
    }
    if (!router_stage || !shared_stage) return false;

    std::shared_ptr<Binding> binding;
    std::optional<ROCmSingleGPULocalMoEFFNMatch> single_gpu;
    std::string compute_name, fold_name, gate_name;
    const SharedExpertGateStage *gate_stage = nullptr;
    for (const auto &name : order)
    {
        const auto &node = *graph.getNode(name);
        if (node.device != read_node->device) continue;
        if (const auto *s = dynamic_cast<const Stage *>(node.stage.get()))
        {
            if (s->phase() == Phase::Compute &&
                s->binding()->local_result == LocalResult::FoldedPartial &&
                s->binding()->route_authority == RouteAuthority::OriginalRouter &&
                s->binding()->params.row_mode == MoEIntermediateShardRowMode::Grouped &&
                s->binding()->params.phase == MoEOverlayServicePhaseHint::Prefill &&
                s->binding()->params.rows > 1 &&
                (s->binding()->format == DeviceMoEWeightFormat::NativeQuantised ||
                 deviceMoEWeightFormatIsFloating(s->binding()->format)) &&
                s->binding()->params.router_node == router_name &&
                depends(node, router_name))
            {
                if (binding) return false;
                binding = s->binding();
                compute_name = name;
            }
            else if (binding && s->phase() == Phase::Fold &&
                     s->binding() == binding && depends(node, compute_name))
            {
                if (!fold_name.empty()) return false;
                fold_name = name;
            }
        }
        else if (!fold_name.empty())
        {
            if (const auto *g = dynamic_cast<const SharedExpertGateStage *>(node.stage.get());
                g && depends(node, fold_name) && depends(node, shared_name))
            {
                if (gate_stage) return false;
                gate_stage = g;
                gate_name = name;
            }
        }
    }
    if (!binding || compute_name.empty() || fold_name.empty() || !gate_stage || gate_name.empty())
    {
        ROCmSingleGPULocalMoEFFNMatch sg{};
        if (!discoverROCmSingleGPULocalMoEFFN(
                graph, order, read_node->device, mixed.tensor, router_name, shared_name,
                router_stage->declaration(), shared_stage->declaration(),
                2, std::numeric_limits<int>::max(), sg))
            return false;
        binding.reset();
        gate_stage = sg.gate_stage;
        gate_name = sg.gate_name;
        single_gpu = std::move(sg);
    }
    const DeviceMoEWeightFormat routed_weight_format =
        binding ? binding->format : single_gpu->routed_weight_format;

    const auto &r = router_stage->declaration();
    const auto &sh = shared_stage->declaration();
    const auto &gt = gate_stage->declaration();
    const int M = binding ? binding->params.rows : single_gpu->compute.seq_len;
    const int H = binding ? static_cast<int>(binding->original.modelColumns()) : single_gpu->compute.d_model;
    const int Fr = binding ? static_cast<int>(binding->original.localIntermediateColumns()) : single_gpu->compute.expert_intermediate;
    const ITensor *hidden_in = binding ? binding->params.hidden.tensor : static_cast<const ITensor *>(single_gpu->compute.input);
    const ITensor *routed_out = binding ? binding->params.output.tensor : static_cast<const ITensor *>(single_gpu->routed_out);
    const int layer_idx = binding ? binding->layer : single_gpu->compute.layer_idx;
    if ((H % 64) != 0 || (Fr % 32) != 0 || (sh.intermediate % 32) != 0 ||
        r.num_experts <= 0 || r.num_experts > kDeviceMoEMaxExperts ||
        r.top_k <= 0 || r.top_k > kDeviceMoEMaxTopK ||
        r.owned_rows.has_value() || r.force_decode_equivalent_verifier_prefill ||
        r.device_rebalance_route_apply ||
        !r.gate_weights ||
        (r.gate_weights->native_type() != TensorType::FP32 &&
         r.gate_weights->native_type() != TensorType::FP16 &&
         r.gate_weights->native_type() != TensorType::BF16) ||
        sh.input != hidden_in || sh.output == nullptr ||
        !sh.prepared_store || !sh.prepared_ref_gate || !sh.prepared_ref_up || !sh.prepared_ref_down ||
        gt.execution_role != SharedExpertGateStage::ExecutionRole::ReplicatedOwner ||
        gt.input != hidden_in || gt.shared_output != sh.output ||
        gt.routed_residual != routed_out || !gt.combined_output || !gt.gate_inp ||
        gt.gate_inp->native_type() != TensorType::FP32)
        return false;

    VerifierHCFFNRegion region;
    if (!discoverVerifierHCFFNReadRegion(graph, previous_write_node, read_node->name, region))
        return false;

    const auto *down_node = graph.getNode(region.down);
    const auto *up_node = graph.getNode(region.up);
    if (!down_node || !up_node) return false;
    const auto *norm_prim = dynamic_cast<const HC *>(norm_node->stage.get());
    const auto *read_prim = dynamic_cast<const HC *>(read_node->stage.get());
    const auto *down_stage = dynamic_cast<const GEMMStage *>(down_node->stage.get());
    const auto *up_stage = dynamic_cast<const GEMMStage *>(up_node->stage.get());
    if (!norm_prim || !read_prim || !down_stage || !up_stage) return false;
    const auto *norm_op = std::get_if<HC::BranchRMSNorm>(&norm_prim->getParams().operation);
    const auto *read_op = std::get_if<HC::ResidualRead>(&read_prim->getParams().operation);
    const auto *prev_write_op = std::get_if<HC::ResidualWrite>(&boundary_prim->getParams().operation);
    if (!norm_op || !read_op || !prev_write_op) return false;

    const auto &dp = down_stage->getParams();
    const auto &up = up_stage->getParams();
    std::optional<HC::ResidualDown> hc_act_op;
    if (!region.activation.empty())
    {
        const auto *act_node = graph.getNode(region.activation);
        const auto *act_prim = act_node ? dynamic_cast<const HC *>(act_node->stage.get()) : nullptr;
        const auto *rd = act_prim ? std::get_if<HC::ResidualDown>(&act_prim->getParams().operation) : nullptr;
        if (!rd || rd->lowRank != dp.n || rd->input.byteOffset != 0 || rd->output.byteOffset != 0)
            return false;
        hc_act_op = *rd;
    }

    const bool two_term_up =
        (up.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8 &&
         up.hc_residual_down.has_value());
    const bool activation_up = (!up.hc_residual_down.has_value() && hc_act_op.has_value());
    if (norm_prim->getParams().rows.capacity != M ||
        boundary_prim->getParams().rows.capacity != M ||
        dp.force_decode_equivalent_verifier_prefill || up.force_decode_equivalent_verifier_prefill ||
        dp.request_rows || up.request_rows ||
        dp.hc_short_k_read || up.hc_short_k_read ||
        dp.gated_norm || up.gated_norm ||
        (!two_term_up && !activation_up) ||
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
        return false;

    auto checkEngine = [&](PreparedWeightStore *store, const std::optional<PreparedWeightRef> &ref,
                           int n, int k, bool allow_floating) -> bool {
        if (!store || !ref) return false;
        prefill_hc_ffn::MatrixOperand tmp{};
        return exportPrefillHCFFNMatrixOperand(store->gemmKernel(*ref), n, k, allow_floating, tmp);
    };
    if (!checkEngine(dp.prepared_store, dp.prepared_ref, dp.n, 4 * H, true) ||
        !checkEngine(up.prepared_store, up.prepared_ref, 4 * H, dp.n, true) ||
        !checkEngine(sh.prepared_store, sh.prepared_ref_gate, sh.intermediate, H, true) ||
        !checkEngine(sh.prepared_store, sh.prepared_ref_up, sh.intermediate, H, true) ||
        !checkEngine(sh.prepared_store, sh.prepared_ref_down, H, sh.intermediate, true))
        return false;

    std::optional<GEMMStage::Params> inj_params;
    if (!region.injection.empty() && region.injection != graph.terminalNode())
    {
        const auto *inj_node = graph.getNode(region.injection);
        const auto *inj_stage = inj_node ? dynamic_cast<const GEMMStage *>(inj_node->stage.get()) : nullptr;
        if (inj_stage)
        {
            const auto &ip = inj_stage->getParams();
            if (ip.device_id == read_node->device && ip.m == M && ip.n == 4 && ip.k == 4 * H &&
                ip.A == norm_op->output.tensor && ip.C && ip.c_buffer_id &&
                !ip.bias && !ip.bias_tensor && ip.alpha == 1.0f && ip.beta == 0.0f &&
                checkEngine(ip.prepared_store, ip.prepared_ref, 4, 4 * H, true))
            {
                inj_params = ip;
            }
            else
            {
                region.injection.clear();
            }
        }
        else
        {
            region.injection.clear();
        }
    }
    else
    {
        region.injection.clear();
    }

    ROCmPrefillHCFFNDeclaration decl{
        .binding = binding,
        .router = r,
        .shared = sh,
        .gate = gt,
        .hc_rows = norm_prim->getParams().rows,
        .hc_eps = norm_op->epsilon,
        .low_rank = dp.n,
        .prev_write = *prev_write_op,
        .branch_norm = *norm_op,
        .injection = inj_params,
        .hc_down = dp,
        .hc_activation = std::move(hc_act_op),
        .hc_up = up,
        .read = *read_op,
        .terminal_name = gate_name,
        .routed_weight_format = routed_weight_format,
        .single_gpu_compute = single_gpu ? std::optional<MoEExpertComputeStage::Params>(single_gpu->compute) : std::nullopt,
        .single_gpu_routed_out = single_gpu ? single_gpu->routed_out : nullptr,
        .single_gpu_routed_out_buffer_id = single_gpu ? single_gpu->routed_out_buffer_id : BufferId::MOE_COMBINED_OUTPUT,
    };

    std::vector<std::string> member_names{
        region.previous_write, region.branch_norm, region.down};
    if (!region.activation.empty())
        member_names.push_back(region.activation);
    member_names.push_back(region.up);
    member_names.push_back(region.read);
    member_names.push_back(router_name);
    member_names.push_back(shared_name);
    if (binding)
    {
        member_names.push_back(compute_name);
        member_names.push_back(fold_name);
        member_names.push_back(gate_name);
    }
    else
    {
        member_names.push_back(single_gpu->compute_name);
        if (!single_gpu->reduce_name.empty())
            member_names.push_back(single_gpu->reduce_name);
        member_names.push_back(gate_name);
    }
    if (!region.injection.empty())
        member_names.push_back(region.injection);

    GraphComposer composer(graph);
    std::vector<GraphNodeRef> member_refs;
    member_refs.reserve(member_names.size());
    for (const auto &name : member_names)
        member_refs.push_back(composer.ref(name));

    const std::string device_label = read_node->device.toString();
    try
    {
        auto replacement = std::make_unique<ROCmRetainedPrefillHCFFNStage>(std::move(decl));
        (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
            .members = std::move(member_refs),
            .terminal = composer.ref(gate_name),
            .replacement = std::move(replacement),
            .capture_policy = LocalRegionCapturePolicy::Unannotated,
        });
    }
    catch (...)
    {
        return false;
    }

    PerfStatsCollector::addCounter("forward_graph",
        "qfn_rocm_retained_prefill_hc_ffn_lowered", 1.0,
        "setup", device_label,
        {{"layer", std::to_string(layer_idx)},
         {"terminal", gate_name},
         {"absorbed_injection", inj_params.has_value() ? "1" : "0"}});
    return true;
#else
    (void)graph;
    (void)previous_write_node;
    return false;
#endif
}

/** @copydoc lowerROCmGroupedVerifierHCFFN */
bool lowerROCmGroupedVerifierHCFFN(ComputeGraph &graph, const std::string &previous_write_node)
{
#ifdef HAVE_ROCM
    auto reject = [&](const char *reason) -> bool {
        LOG_DEBUG("[lowerROCmGroupedVerifierHCFFN] reject boundary=" << previous_write_node
                  << " reason=" << reason);
        return false;
    };
    using HC = Qwen4ExpPrimitiveStage;
    const auto *boundary = graph.getNode(previous_write_node);
    const auto *boundary_prim = boundary ? dynamic_cast<const HC *>(boundary->stage.get()) : nullptr;
    if (!boundary || !boundary->device.is_rocm() || !boundary_prim ||
        !std::holds_alternative<HC::ResidualWrite>(boundary_prim->getParams().operation))
        return reject("boundary_not_hc_write");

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
            if (norm_node) return reject("multiple_norm_nodes");
            norm_node = node;
        }
        if (norm_node && depends(*node, norm_node->name) && std::holds_alternative<HC::ResidualRead>(prim->getParams().operation))
        {
            if (read_node) return reject("multiple_read_nodes");
            read_node = node;
        }
    }
    if (!norm_node || !read_node) return reject("missing_norm_or_read");

    const auto &mixed = std::get<HC::ResidualRead>(static_cast<const HC &>(*read_node->stage).getParams().operation).output;
    if (mixed.byteOffset != 0) return reject("mixed_byte_offset");

    const MoERoutingStage *router_stage = nullptr;
    const SharedExpertFFNStage *shared_stage = nullptr;
    std::string router_name, shared_name;
    for (const auto &name : order)
    {
        const auto &node = *graph.getNode(name);
        if (node.device != read_node->device || !depends(node, read_node->name)) continue;
        if (const auto *s = dynamic_cast<const MoERoutingStage *>(node.stage.get());
            s && s->declaration().input == mixed.tensor)
        {
            if (router_stage) return reject("multiple_router_stages");
            router_stage = s;
            router_name = name;
        }
        if (const auto *s = dynamic_cast<const SharedExpertFFNStage *>(node.stage.get());
            s && s->declaration().input == mixed.tensor)
        {
            if (shared_stage) return reject("multiple_shared_stages");
            shared_stage = s;
            shared_name = name;
        }
    }
    if (!router_stage) return reject("missing_router_stage");

    // Shape B: GroupedFFNFrontierStage already replaced (compute + fold + shared + gate).
    // Shape A: Separate compute + fold + shared + gate stages (standard for M=8 and general M).
    std::shared_ptr<Binding> binding;
    std::optional<ROCmSingleGPULocalMoEFFNMatch> single_gpu;
    SharedExpertFFNStage::Params shared_params{};
    TensorBase *shared_gate_inp = nullptr;
    TensorBase *combined_output = nullptr;
    BufferId combined_output_buffer_id = BufferId::FFN_OUTPUT;
    std::string terminal_name;
    std::vector<std::string> ffn_members;

    const GroupedFFNFrontierStage *frontier_stage = nullptr;
    std::string frontier_name;
    for (const auto &name : order)
    {
        const auto &node = *graph.getNode(name);
        if (node.device != read_node->device) continue;
        if (const auto *f = dynamic_cast<const GroupedFFNFrontierStage *>(node.stage.get());
            f && f->binding()->params.router_node == router_name && depends(node, router_name))
        {
            if (frontier_stage) return reject("multiple_frontier_stages");
            frontier_stage = f;
            frontier_name = name;
        }
    }

    if (frontier_stage)
    {
        binding = frontier_stage->binding();
        shared_params = frontier_stage->sharedParams();
        shared_gate_inp = frontier_stage->sharedInputGate();
        combined_output = frontier_stage->combinedOutput();
        combined_output_buffer_id = frontier_stage->combinedBufferId();
        terminal_name = frontier_name;
        ffn_members = {router_name, frontier_name};
    }
    else
    {
        if (!shared_stage) return reject("missing_shared_stage");
        std::string compute_name, fold_name, gate_name;
        const SharedExpertGateStage *gate_stage = nullptr;
        for (const auto &name : order)
        {
            const auto &node = *graph.getNode(name);
            if (node.device != read_node->device) continue;
            if (const auto *s = dynamic_cast<const Stage *>(node.stage.get()))
            {
                const bool phase_and_mode_ok =
                    (s->binding()->params.row_mode == MoEIntermediateShardRowMode::Grouped &&
                     s->binding()->params.phase == MoEOverlayServicePhaseHint::GroupedVerifier &&
                     s->binding()->params.rows >= 1 &&
                     s->binding()->params.rows <= rocm::grouped_verifier::kMaxRows) ||
                    ((s->binding()->params.row_mode == MoEIntermediateShardRowMode::Decode ||
                      s->binding()->params.row_mode == MoEIntermediateShardRowMode::Grouped) &&
                     (s->binding()->params.phase == MoEOverlayServicePhaseHint::Decode ||
                      s->binding()->params.phase == MoEOverlayServicePhaseHint::Prefill) &&
                     s->binding()->params.rows == 1);
                if (s->phase() == Phase::Compute &&
                    s->binding()->local_result == LocalResult::FoldedPartial &&
                    s->binding()->route_authority == RouteAuthority::OriginalRouter &&
                    phase_and_mode_ok &&
                    (s->binding()->format == DeviceMoEWeightFormat::NativeQuantised ||
                     deviceMoEWeightFormatIsFloating(s->binding()->format)) &&
                    s->binding()->params.router_node == router_name &&
                    depends(node, router_name))
                {
                    if (binding) return reject("multiple_compute_bindings");
                    binding = s->binding();
                    compute_name = name;
                }
                else if (binding && s->phase() == Phase::Fold &&
                         s->binding() == binding && depends(node, compute_name))
                {
                    if (!fold_name.empty()) return reject("multiple_fold_stages");
                    fold_name = name;
                }
            }
            else if (!fold_name.empty())
            {
                if (const auto *g = dynamic_cast<const SharedExpertGateStage *>(node.stage.get());
                    g && depends(node, fold_name) && depends(node, shared_name))
                {
                    if (gate_stage) return reject("multiple_gate_stages");
                    gate_stage = g;
                    gate_name = name;
                }
            }
        }
        if (!binding || compute_name.empty() || fold_name.empty() || !gate_stage || gate_name.empty())
        {
            ROCmSingleGPULocalMoEFFNMatch sg{};
            if (!discoverROCmSingleGPULocalMoEFFN(
                    graph, order, read_node->device, mixed.tensor, router_name, shared_name,
                    router_stage->declaration(), shared_stage->declaration(),
                    1, rocm::grouped_verifier::kMaxRows, sg))
                return reject("missing_binding_compute_fold_gate");
            binding.reset();
            const auto &gt = sg.gate_stage->declaration();
            shared_params = shared_stage->declaration();
            shared_gate_inp = gt.gate_inp;
            combined_output = gt.combined_output;
            combined_output_buffer_id = gt.combined_output_buffer_id;
            terminal_name = sg.gate_name;
            ffn_members = {router_name, shared_name, sg.compute_name};
            if (!sg.reduce_name.empty())
                ffn_members.push_back(sg.reduce_name);
            ffn_members.push_back(sg.gate_name);
            single_gpu = std::move(sg);
        }
        else
        {
            const auto &gt = gate_stage->declaration();
            if (gt.execution_role != SharedExpertGateStage::ExecutionRole::ReplicatedOwner ||
                gt.input != binding->params.hidden.tensor || gt.shared_output != shared_stage->declaration().output ||
                gt.routed_residual != binding->params.output.tensor || !gt.combined_output || !gt.gate_inp)
                return reject("gate_contract_mismatch");
            shared_params = shared_stage->declaration();
            shared_gate_inp = gt.gate_inp;
            combined_output = gt.combined_output;
            combined_output_buffer_id = gt.combined_output_buffer_id;
            terminal_name = gate_name;
            ffn_members = {router_name, shared_name, compute_name, fold_name, gate_name};
        }
    }

    const auto &r = router_stage->declaration();
    const int M = binding ? binding->params.rows : single_gpu->compute.seq_len;
    const int H = binding ? static_cast<int>(binding->original.modelColumns()) : single_gpu->compute.d_model;
    const int Fr = binding ? static_cast<int>(binding->original.localIntermediateColumns()) : single_gpu->compute.expert_intermediate;
    const ITensor *hidden_in = binding ? binding->params.hidden.tensor : static_cast<const ITensor *>(single_gpu->compute.input);
    const int layer_idx = binding ? binding->layer : single_gpu->compute.layer_idx;
    const bool valid_phase_and_mode = binding
        ? ((binding->params.phase == MoEOverlayServicePhaseHint::GroupedVerifier &&
            binding->params.row_mode == MoEIntermediateShardRowMode::Grouped &&
            binding->params.rows >= 1 && binding->params.rows <= rocm::grouped_verifier::kMaxRows) ||
           ((binding->params.phase == MoEOverlayServicePhaseHint::Decode ||
             binding->params.phase == MoEOverlayServicePhaseHint::Prefill) &&
            (binding->params.row_mode == MoEIntermediateShardRowMode::Decode ||
             binding->params.row_mode == MoEIntermediateShardRowMode::Grouped) &&
            binding->params.rows == 1))
        : (M >= 1 && M <= rocm::grouped_verifier::kMaxRows);
    const DeviceMoEWeightFormat routed_weight_format =
        binding ? binding->format : single_gpu->routed_weight_format;
    const bool floating_routed = deviceMoEWeightFormatIsFloating(routed_weight_format);
    if (!valid_phase_and_mode ||
        (binding && binding->format != DeviceMoEWeightFormat::NativeQuantised &&
         !deviceMoEWeightFormatIsFloating(binding->format)) ||
        (H % 64) != 0 || (Fr % 32) != 0 || (shared_params.intermediate % 32) != 0 ||
        r.num_experts <= 0 || r.num_experts > kDeviceMoEMaxExperts ||
        r.top_k <= 0 || r.top_k > kDeviceMoEMaxTopK ||
        r.owned_rows.has_value() || r.device_rebalance_route_apply ||
        !r.gate_weights ||
        (r.gate_weights->native_type() != TensorType::FP32 &&
         r.gate_weights->native_type() != TensorType::FP16 &&
         r.gate_weights->native_type() != TensorType::BF16) ||
        shared_params.input != hidden_in || !shared_params.output ||
        !shared_params.prepared_store || !shared_params.prepared_ref_gate ||
        !shared_params.prepared_ref_up || !shared_params.prepared_ref_down ||
        !shared_gate_inp || shared_gate_inp->native_type() != TensorType::FP32 ||
        !combined_output)
    {
        return reject("params_mismatch");
    }

    int routed_gate_kb = 0, routed_up_kb = 0, routed_down_kb = 0;
    if (floating_routed)
    {
        routed_gate_kb = 1;
        routed_up_kb = 1;
        routed_down_kb = 1;
    }
    else if (binding)
    {
        const auto &routed_sources = binding->descriptor_declaration.sourceFormats();
        routed_gate_kb = resolveRoutedSerialM1Partitions(routed_sources[0].native_quantised.codebook_id, Fr, H);
        routed_up_kb = resolveRoutedSerialM1Partitions(routed_sources[1].native_quantised.codebook_id, Fr, H);
        routed_down_kb = resolveRoutedSerialM1Partitions(routed_sources[2].native_quantised.codebook_id, H, Fr);
    }
    else
    {
        const auto &c = single_gpu->compute;
        for (std::size_t e = 0u; e < c.prepared_gate_gemm.size(); ++e)
        {
            if (!c.prepared_gate_gemm[e] || !c.prepared_up_gemm[e] || !c.prepared_down_gemm[e])
                continue;
            DeviceMoEExpertDescriptor desc{};
            if (!exportDeviceMoEExpertWeightDescriptors(
                    c.prepared_gate_gemm[e], c.prepared_up_gemm[e], c.prepared_down_gemm[e],
                    H, Fr, desc) ||
                desc.weight_format != DeviceMoEWeightFormat::NativeQuantised ||
                !desc.gate.source_identity_present || !desc.up.source_identity_present ||
                !desc.down.source_identity_present)
                return reject("single_gpu_missing_source_identity");
            const int g_kb = resolveRoutedSerialM1Partitions(desc.gate.source_codebook_id, Fr, H);
            const int u_kb = resolveRoutedSerialM1Partitions(desc.up.source_codebook_id, Fr, H);
            const int d_kb = resolveRoutedSerialM1Partitions(desc.down.source_codebook_id, H, Fr);
            if (g_kb <= 0 || u_kb <= 0 || d_kb <= 0)
                return reject("routed_serial_m1_partitions");
            if (routed_gate_kb == 0) { routed_gate_kb = g_kb; routed_up_kb = u_kb; routed_down_kb = d_kb; }
            else if (routed_gate_kb != g_kb || routed_up_kb != u_kb || routed_down_kb != d_kb)
                return reject("inconsistent_routed_k_partitions");
        }
    }
    if (routed_gate_kb <= 0 || routed_up_kb <= 0 || routed_down_kb <= 0)
        return reject("routed_serial_m1_partitions");

    VerifierHCFFNRegion region;
    if (!discoverVerifierHCFFNReadRegion(graph, previous_write_node, read_node->name, region))
        return reject("discover_read_region");

    const auto *down_node = graph.getNode(region.down);
    const auto *up_node = graph.getNode(region.up);
    if (!down_node || !up_node) return reject("missing_down_or_up_node");
    const auto *norm_prim = dynamic_cast<const HC *>(norm_node->stage.get());
    const auto *read_prim = dynamic_cast<const HC *>(read_node->stage.get());
    const auto *down_stage = dynamic_cast<const GEMMStage *>(down_node->stage.get());
    const auto *up_stage = dynamic_cast<const GEMMStage *>(up_node->stage.get());
    if (!norm_prim || !read_prim || !down_stage || !up_stage) return reject("missing_prim_or_gemm_stage");
    const auto *norm_op = std::get_if<HC::BranchRMSNorm>(&norm_prim->getParams().operation);
    const auto *read_op = std::get_if<HC::ResidualRead>(&read_prim->getParams().operation);
    const auto *prev_write_op = std::get_if<HC::ResidualWrite>(&boundary_prim->getParams().operation);
    if (!norm_op || !read_op || !prev_write_op) return reject("missing_hc_ops");

    const auto &dp = down_stage->getParams();
    const auto &up = up_stage->getParams();
    std::optional<HC::ResidualDown> hc_act_op;
    if (!region.activation.empty())
    {
        const auto *act_node = graph.getNode(region.activation);
        const auto *act_prim = act_node ? dynamic_cast<const HC *>(act_node->stage.get()) : nullptr;
        const auto *rd = act_prim ? std::get_if<HC::ResidualDown>(&act_prim->getParams().operation) : nullptr;
        if (!rd || rd->lowRank != dp.n || rd->input.byteOffset != 0 || rd->output.byteOffset != 0)
            return reject("hc_activation_mismatch");
        hc_act_op = *rd;
    }

    const bool two_term_up =
        (up.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8 &&
         up.hc_residual_down.has_value());
    const bool activation_up = (!up.hc_residual_down.has_value() && hc_act_op.has_value());
    if (norm_prim->getParams().rows.capacity != M ||
        boundary_prim->getParams().rows.capacity != M ||
        (!two_term_up && !activation_up) ||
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

    auto checkEngine = [&](PreparedWeightStore *store, const std::optional<PreparedWeightRef> &ref,
                           int n, int k, bool allow_floating, bool two_term_kb1,
                           bool moe_ordered_partitions = false,
                           verifier_hc_ffn::VerifierMatrixOperand *out_op = nullptr) -> bool {
        if (!store || !ref) return false;
        verifier_hc_ffn::VerifierMatrixOperand tmp{};
        const bool ok = exportVerifierHCFFNMatrixOperand(
            store->gemmKernel(*ref), n, k, allow_floating, two_term_kb1, tmp, moe_ordered_partitions);
        if (ok && out_op) *out_op = tmp;
        return ok;
    };
    verifier_hc_ffn::VerifierMatrixOperand shg_chk{}, shu_chk{}, shd_chk{};
    if (!checkEngine(dp.prepared_store, dp.prepared_ref, dp.n, 4 * H, true, false) ||
        !checkEngine(up.prepared_store, up.prepared_ref, 4 * H, dp.n, true, two_term_up) ||
        !checkEngine(shared_params.prepared_store, shared_params.prepared_ref_gate, shared_params.intermediate, H, true, false, true, &shg_chk) ||
        !checkEngine(shared_params.prepared_store, shared_params.prepared_ref_up, shared_params.intermediate, H, true, false, true, &shu_chk) ||
        !checkEngine(shared_params.prepared_store, shared_params.prepared_ref_down, H, shared_params.intermediate, true, false, true, &shd_chk))
        return reject("check_engine_failed");
    const bool floating_shared =
        (shg_chk.encoding != verifier_hc_ffn::WeightEncoding::NativeQuantised) ||
        (shu_chk.encoding != verifier_hc_ffn::WeightEncoding::NativeQuantised) ||
        (shd_chk.encoding != verifier_hc_ffn::WeightEncoding::NativeQuantised);

    std::optional<GEMMStage::Params> inj_params;
    if (!region.injection.empty() && region.injection != graph.terminalNode())
    {
        const auto *inj_node = graph.getNode(region.injection);
        const auto *inj_stage = inj_node ? dynamic_cast<const GEMMStage *>(inj_node->stage.get()) : nullptr;
        if (inj_stage)
        {
            const auto &ip = inj_stage->getParams();
            if (ip.device_id == read_node->device && ip.m == M && ip.n == 4 && ip.k == 4 * H &&
                ip.A == norm_op->output.tensor && ip.C && ip.c_buffer_id &&
                !ip.bias && !ip.bias_tensor && ip.alpha == 1.0f && ip.beta == 0.0f &&
                checkEngine(ip.prepared_store, ip.prepared_ref, 4, 4 * H, true, false))
            {
                inj_params = ip;
            }
            else
            {
                region.injection.clear();
            }
        }
        else
        {
            region.injection.clear();
        }
    }
    else
    {
        region.injection.clear();
    }

    ROCmGroupedVerifierHCFFNDeclaration decl{
        .binding = binding,
        .router = r,
        .shared = shared_params,
        .shared_gate_inp = shared_gate_inp,
        .combined_output = combined_output,
        .combined_output_buffer_id = combined_output_buffer_id,
        .hc_rows = norm_prim->getParams().rows,
        .hc_eps = norm_op->epsilon,
        .low_rank = dp.n,
        .routed_gate_kb = routed_gate_kb,
        .routed_up_kb = routed_up_kb,
        .routed_down_kb = routed_down_kb,
        .prev_write = *prev_write_op,
        .branch_norm = *norm_op,
        .injection = inj_params,
        .hc_down = dp,
        .hc_activation = std::move(hc_act_op),
        .hc_up = up,
        .read = *read_op,
        .terminal_name = terminal_name,
        .routed_weight_format = routed_weight_format,
        .floating_shared = floating_shared,
        .single_gpu_compute = single_gpu ? std::optional<MoEExpertComputeStage::Params>(single_gpu->compute) : std::nullopt,
        .single_gpu_routed_out = single_gpu ? single_gpu->routed_out : nullptr,
        .single_gpu_routed_out_buffer_id = single_gpu ? single_gpu->routed_out_buffer_id : BufferId::MOE_COMBINED_OUTPUT,
    };

    std::vector<std::string> member_names{
        region.previous_write, region.branch_norm, region.down};
    if (!region.activation.empty())
        member_names.push_back(region.activation);
    member_names.push_back(region.up);
    member_names.push_back(region.read);
    if (!region.injection.empty())
        member_names.push_back(region.injection);
    for (const auto &n : ffn_members)
        member_names.push_back(n);

    GraphComposer composer(graph);
    std::vector<GraphNodeRef> member_refs;
    member_refs.reserve(member_names.size());
    for (const auto &name : member_names)
        member_refs.push_back(composer.ref(name));

    const std::string device_label = read_node->device.toString();
    std::optional<PeerPushBinding> inline_ar_pp;
    std::string inline_ar_name;
    const bool is_qfn_m1_tp4 =
        (H == 2560 && dp.n == 320 && Fr == 160 && shared_params.intermediate == 160 &&
         r.num_experts == 512 && r.top_k == 10 &&
         (routed_down_kb == 1 || routed_down_kb >= 5));
    const bool is_qwen4_m1_tp4 =
        (H == 2048 && dp.n == 256 && Fr == 128 && shared_params.intermediate == 128 &&
         r.num_experts == 256 && r.top_k == 8 &&
         (routed_down_kb == 1 || routed_down_kb >= 4));
    if (binding && M == 1 && (is_qfn_m1_tp4 || is_qwen4_m1_tp4) &&
        !norm_prim->getParams().rows.liveRows.has_value() && r.active_row_count_device == nullptr &&
        (r.gate_weights->native_type() == TensorType::FP16 || r.gate_weights->native_type() == TensorType::FP32 ||
         r.gate_weights->native_type() == TensorType::BF16) &&
        rocm::grouped_verifier_qsa::supportsROCm60CUWave64GFX9InlinePeerPush(read_node->device.ordinal))
    {
        auto checkOp = [&](PreparedWeightStore *store, const std::optional<PreparedWeightRef> &ref,
                           int n, int k, bool allow_floating, bool two_term_kb1,
                           bool moe_ordered, verifier_hc_ffn::VerifierMatrixOperand &out_op) -> bool {
            return store && ref && exportVerifierHCFFNMatrixOperand(
                store->gemmKernel(*ref), n, k, allow_floating, two_term_kb1, out_op, moe_ordered);
        };
        auto isFloatEnc = [](verifier_hc_ffn::WeightEncoding e) noexcept {
            return e == verifier_hc_ffn::WeightEncoding::BF16 ||
                   e == verifier_hc_ffn::WeightEncoding::FP16 ||
                   e == verifier_hc_ffn::WeightEncoding::FP32;
        };
        auto isQ8OrFloat = [&](const verifier_hc_ffn::VerifierMatrixOperand &o) noexcept {
            return isFloatEnc(o.encoding) ||
                   (o.encoding == verifier_hc_ffn::WeightEncoding::NativeQuantised &&
                    o.quantised.codebook_id == 19);
        };
        verifier_hc_ffn::VerifierMatrixOperand op_hcd{}, op_hcu{}, op_shg{}, op_shu{}, op_shd{}, op_inj{};
        bool inj_ok = !inj_params.has_value();
        if (inj_params && checkOp(inj_params->prepared_store, inj_params->prepared_ref, 4, 4 * H, true, false, false, op_inj))
        {
            inj_ok = isFloatEnc(op_inj.encoding) ||
                     (op_inj.encoding == verifier_hc_ffn::WeightEncoding::NativeQuantised &&
                      op_inj.quantised.codebook_id == 19 && op_inj.k_partitions == 16);
        }
        std::uint64_t gu_mask = 0u, dn_mask = 0u;
        for (const auto &desc : binding->descriptors)
        {
            if (desc.gate.valid()) gu_mask |= (1ull << desc.gate.codebook_id);
            if (desc.up.valid())   gu_mask |= (1ull << desc.up.codebook_id);
            if (desc.down.valid()) dn_mask |= (1ull << desc.down.codebook_id);
        }
        if (gu_mask == 0u || dn_mask == 0u)
        {
            gu_mask |= binding->descriptor_declaration.nativeGateUpEnvelope().execution_codebook_mask;
            dn_mask |= binding->descriptor_declaration.nativeDownEnvelope().execution_codebook_mask;
        }
        const auto isQ4568 = [](int cb) noexcept {
            return cb == 5 || cb == 7 || cb == 8 || cb == 19;
        };
        const bool ops_exported =
            inj_ok &&
            checkOp(dp.prepared_store, dp.prepared_ref, dp.n, 4 * H, true, false, false, op_hcd) &&
            checkOp(up.prepared_store, up.prepared_ref, 4 * H, dp.n, true, two_term_up, false, op_hcu) &&
            checkOp(shared_params.prepared_store, shared_params.prepared_ref_gate, shared_params.intermediate, H, true, false, true, op_shg) &&
            checkOp(shared_params.prepared_store, shared_params.prepared_ref_up, shared_params.intermediate, H, true, false, true, op_shu) &&
            checkOp(shared_params.prepared_store, shared_params.prepared_ref_down, H, shared_params.intermediate, true, false, true, op_shd);
        const bool any_float_hcffn =
            floating_routed || floating_shared ||
            isFloatEnc(op_hcd.encoding) || isFloatEnc(op_hcu.encoding) ||
            isFloatEnc(op_shg.encoding) || isFloatEnc(op_shu.encoding) || isFloatEnc(op_shd.encoding);
        const bool float_shard_pp_ok =
            is_qwen4_m1_tp4 && ops_exported && any_float_hcffn &&
            (floating_routed || (gu_mask == (1ull << 19) && dn_mask == (1ull << 19))) &&
            isQ8OrFloat(op_hcd) && isQ8OrFloat(op_hcu) &&
            isQ8OrFloat(op_shg) && isQ8OrFloat(op_shu) && isQ8OrFloat(op_shd);
        const bool qwen4_flex_routed_ok =
            (gu_mask == (1ull << 16) && dn_mask == (1ull << 15)) ||
            (gu_mask == (1ull << 17) && dn_mask == (1ull << 15)) ||
            (gu_mask == (1ull << 15) && (dn_mask == (1ull << 14) || dn_mask == (1ull << 13))) ||
            (gu_mask == (1ull << 14) && dn_mask == (1ull << 13)) ||
            (gu_mask == (1ull << 13) && (dn_mask == (1ull << 12) || dn_mask == (1ull << 11))) ||
            (gu_mask == (1ull << 12) && (dn_mask == (1ull << 11) || dn_mask == (1ull << 24))) ||
            (gu_mask == (1ull << 11) && (dn_mask == (1ull << 24) || dn_mask == (1ull << 5))) ||
            (gu_mask == (1ull << 24) && (dn_mask == (1ull << 5) || dn_mask == (1ull << 7))) ||
            (gu_mask == (1ull << 5) && (dn_mask == (1ull << 5) || dn_mask == (1ull << 7) || dn_mask == (1ull << 8))) ||
            (gu_mask == (1ull << 7) && (dn_mask == (1ull << 7) || dn_mask == (1ull << 8))) ||
            (gu_mask == (1ull << 8) && dn_mask == (1ull << 8)) ||
            (gu_mask == (1ull << 19) && dn_mask == (1ull << 19));
        const bool routed_cb_ok = is_qfn_m1_tp4
            ? (gu_mask == (1ull << 19) && dn_mask == (1ull << 19))
            : qwen4_flex_routed_ok;
        const int min_sh_dn_kp = is_qfn_m1_tp4 ? 5 : 4;
        const bool quant_shard_pp_ok =
            ops_exported && !any_float_hcffn && two_term_up &&
            (r.gate_weights->native_type() == TensorType::FP16 || r.gate_weights->native_type() == TensorType::FP32) &&
            routed_gate_kb == 16 && routed_up_kb == 16 && routed_cb_ok &&
            op_hcd.quantised.codebook_id == 19 && op_hcd.k_partitions == 16 &&
            (is_qfn_m1_tp4 ? op_hcu.quantised.codebook_id == 19 : isQ4568(op_hcu.quantised.codebook_id)) &&
            op_hcu.k_partitions == 1 &&
            (is_qfn_m1_tp4 ? op_shg.quantised.codebook_id == 19 : isQ4568(op_shg.quantised.codebook_id)) &&
            op_shg.k_partitions == 16 &&
            (is_qfn_m1_tp4 ? op_shu.quantised.codebook_id == 19 : isQ4568(op_shu.quantised.codebook_id)) &&
            op_shu.k_partitions == 16 &&
            (is_qfn_m1_tp4 ? op_shd.quantised.codebook_id == 19 : isQ4568(op_shd.quantised.codebook_id)) &&
            (op_shd.k_partitions == 1 || op_shd.k_partitions >= min_sh_dn_kp);
        if (float_shard_pp_ok || quant_shard_pp_ok)
        {
            const auto consumers = graph.directConsumersOf(terminal_name);
            if (consumers.size() == 1u && consumers.front() != graph.terminalNode())
            {
                const auto *ar_node = graph.getNode(consumers.front());
                const auto *ar = ar_node ? dynamic_cast<const TPAllreduceStage *>(ar_node->stage.get()) : nullptr;
                if (ar_node && ar && ar_node->dependencies.size() == 1u &&
                    ar_node->dependencies.front() == terminal_name)
                {
                    const auto &ap = ar->params();
                    const std::size_t h_u = static_cast<std::size_t>(H);
                    const std::size_t eff_cnt = (ap.count > 0u) ? ap.count : combined_output->numel();
                    const std::string req_prec = ap.precision.empty() ? debugEnv().allreduce_precision : ap.precision;
                    const auto *local_tp = dynamic_cast<const ILocalTPContext *>(ap.tp_ctx);
                    if (ap.device_id == read_node->device && ap.tensor == combined_output &&
                        combined_output->native_type() == TensorType::FP32 && eff_cnt == h_u &&
                        ap.sidebands.empty() && ap.sideband_workspace_bindings.empty() &&
                        !ap.live_rows.has_value() && !ap.request_rows.has_value() &&
                        req_prec != "fp16" && req_prec != "bf16" &&
                        local_tp && local_tp->isLocal() && local_tp->degree() == 4)
                    {
                        int tp_idx = -1;
                        const auto &devs = local_tp->devices();
                        for (std::size_t i = 0; i < devs.size(); ++i)
                        {
                            if (devs[i].device_type == read_node->device.type &&
                                devs[i].device_ordinal == read_node->device.ordinal)
                            {
                                tp_idx = static_cast<int>(i);
                                break;
                            }
                        }
                        const std::size_t min_blocks = (h_u + 1023u) >> 10u;
                        PeerPushBinding pp{};
                        if (tp_idx >= 0 && tp_idx < 4 &&
                            local_tp->exportPeerPushBinding(tp_idx, pp) &&
                            pp.endpoints != nullptr && pp.abort != nullptr &&
                            pp.layout.participants == 4 && pp.layout.blocks >= min_blocks &&
                            pp.layout.bank_elements >= h_u && pp.rank == tp_idx)
                        {
                            inline_ar_pp = pp;
                            inline_ar_name = consumers.front();
                        }
                    }
                }
            }
        }
    }

    try
    {
        auto replacement = std::make_unique<ROCmRetainedGroupedVerifierHCFFNStage>(std::move(decl));
        auto *replacement_raw = replacement.get();
        (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
            .members = std::move(member_refs),
            .terminal = composer.ref(terminal_name),
            .replacement = std::move(replacement),
            .capture_policy = LocalRegionCapturePolicy::Unannotated,
        });
        if (inline_ar_pp && !inline_ar_name.empty())
        {
            replacement_raw->attachInlineOutPeerPush(*inline_ar_pp);
            graph.removeNodeAndBypass(inline_ar_name);
        }
    }
    catch (const std::exception &e)
    {
        return reject(e.what());
    }
    catch (...)
    {
        return reject("unknown_exception");
    }

    PerfStatsCollector::addCounter("forward_graph",
        "qfn_rocm_grouped_verifier_hc_ffn_lowered", 1.0,
        "setup", device_label,
        {{"layer", std::to_string(layer_idx)},
         {"terminal", terminal_name},
         {"absorbed_injection", inj_params.has_value() ? "1" : "0"}});
    return true;
#else
    (void)graph;
    (void)previous_write_node;
    return false;
#endif
}

namespace
{
#ifdef HAVE_ROCM
bool lowerROCmMappedContinuationRegion1Impl(
    ComputeGraph &graph, const std::string &previous_write_node, bool prefill)
{
    using HC = Qwen4ExpPrimitiveStage;
    const auto *boundary = graph.getNode(previous_write_node);
    const auto *boundary_prim = boundary ? dynamic_cast<const HC *>(boundary->stage.get()) : nullptr;
    if (!boundary || !boundary->device.is_rocm() || !boundary_prim ||
        !std::holds_alternative<HC::ResidualWrite>(boundary_prim->getParams().operation))
        return false;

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
            if (norm_node) return false;
            norm_node = node;
        }
        if (norm_node && depends(*node, norm_node->name) && std::holds_alternative<HC::ResidualRead>(prim->getParams().operation))
        {
            if (read_node) return false;
            read_node = node;
        }
    }
    if (!norm_node || !read_node) return false;

    const auto &mixed = std::get<HC::ResidualRead>(static_cast<const HC &>(*read_node->stage).getParams().operation).output;
    if (mixed.byteOffset != 0) return false;

    const MoERoutingStage *router_stage = nullptr;
    const SharedExpertFFNStage *shared_stage = nullptr;
    std::string router_name, shared_name;
    for (const auto &name : order)
    {
        const auto &node = *graph.getNode(name);
        if (node.device != read_node->device || !depends(node, read_node->name)) continue;
        if (const auto *s = dynamic_cast<const MoERoutingStage *>(node.stage.get());
            s && s->declaration().input == mixed.tensor)
        {
            if (router_stage) return false;
            router_stage = s;
            router_name = name;
        }
        if (const auto *s = dynamic_cast<const SharedExpertFFNStage *>(node.stage.get());
            s && s->declaration().input == mixed.tensor)
        {
            if (shared_stage) return false;
            shared_stage = s;
            shared_name = name;
        }
    }
    if (!router_stage || !shared_stage) return false;

    // Discover local routed producer: EITHER IntermediateShard RouteSlots Stage OR CompleteExpert MoEExpertComputeStage.
    std::shared_ptr<Binding> binding;
    const MoEExpertComputeStage *expert_stage = nullptr;
    std::string compute_name;
    for (const auto &name : order)
    {
        const auto &node = *graph.getNode(name);
        if (node.device != read_node->device || !depends(node, router_name)) continue;
        if (const auto *s = dynamic_cast<const Stage *>(node.stage.get()))
        {
            const bool rows_ok = prefill
                ? (s->binding()->params.row_mode == MoEIntermediateShardRowMode::Grouped &&
                   s->binding()->params.phase == MoEOverlayServicePhaseHint::Prefill &&
                   s->binding()->params.rows > 1)
                : ((s->binding()->params.row_mode == MoEIntermediateShardRowMode::Grouped &&
                    (s->binding()->params.phase == MoEOverlayServicePhaseHint::GroupedVerifier ||
                     (s->binding()->params.phase == MoEOverlayServicePhaseHint::Prefill &&
                      s->binding()->params.rows == 1)) &&
                    s->binding()->params.rows >= 1 &&
                    s->binding()->params.rows <= rocm::grouped_verifier::kMaxRows) ||
                   (s->binding()->params.row_mode == MoEIntermediateShardRowMode::Decode &&
                    s->binding()->params.phase == MoEOverlayServicePhaseHint::Decode &&
                    s->binding()->params.rows == 1));
            if (s->phase() == Phase::Compute &&
                s->binding()->local_result == LocalResult::RouteSlots &&
                s->binding()->route_authority == RouteAuthority::OriginalRouter &&
                (s->binding()->format == DeviceMoEWeightFormat::NativeQuantised ||
                 deviceMoEWeightFormatIsFloating(s->binding()->format)) &&
                rows_ok &&
                s->binding()->params.router_node == router_name)
            {
                if (binding || expert_stage) return false;
                binding = s->binding();
                compute_name = name;
            }
        }
        else if (const auto *e = dynamic_cast<const MoEExpertComputeStage *>(node.stage.get()))
        {
            const auto &ep = e->declaration();
            const bool rows_ok = prefill
                ? (ep.seq_len > 1)
                : (ep.seq_len >= 1 && ep.seq_len <= rocm::grouped_verifier::kMaxRows);
            if (rows_ok &&
                ep.input == mixed.tensor &&
                ep.canonical_route_contributions != nullptr &&
                ep.canonical_route_layout == MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots &&
                ep.canonical_route_arithmetic == MoECanonicalRouteArithmeticPolicy::PreweightedContributionThenOrderedAdd &&
                !ep.combine_shared_expert_in_verifier &&
                dynamic_cast<DeviceMoERuntimeTable *>(ep.moe_runtime_table) != nullptr)
            {
                if (binding || expert_stage) return false;
                expert_stage = e;
                compute_name = name;
            }
        }
    }
    if ((!binding && !expert_stage) || compute_name.empty())
        return false;

    const auto &r = router_stage->declaration();
    const auto &sh = shared_stage->declaration();
    const bool intermediate_shard_runtime = (binding != nullptr);
    const int layer = intermediate_shard_runtime ? binding->layer : expert_stage->layerIndex();
    const int rows = intermediate_shard_runtime ? binding->params.rows : expert_stage->declaration().seq_len;
    const int H = intermediate_shard_runtime
        ? static_cast<int>(binding->original.modelColumns())
        : expert_stage->declaration().d_model;
    const int Fr = intermediate_shard_runtime
        ? static_cast<int>(binding->original.localIntermediateColumns())
        : expert_stage->declaration().expert_intermediate;
    const int top_k = intermediate_shard_runtime ? binding->params.top_k : expert_stage->declaration().top_k;
    DeviceMoERuntimeTable *runtime = intermediate_shard_runtime
        ? binding->params.runtime
        : dynamic_cast<DeviceMoERuntimeTable *>(expert_stage->declaration().moe_runtime_table);
    TensorBase *route_partials_tensor = intermediate_shard_runtime
        ? dynamic_cast<TensorBase *>(binding->params.route_partials.tensor)
        : expert_stage->declaration().canonical_route_contributions;
    const BufferId route_partials_buffer_id = intermediate_shard_runtime
        ? binding->params.route_partials.id
        : expert_stage->declaration().canonical_route_contributions_buffer_id;
    const bool record_prefill_demand = prefill && intermediate_shard_runtime &&
        (binding->params.demand != MoEGroupedPlanDemand::None);

    if (!runtime || !route_partials_tensor || layer < 0 ||
        (H % 64) != 0 || (Fr % 32) != 0 || (sh.intermediate % 32) != 0 ||
        r.num_experts <= 0 || r.num_experts > kDeviceMoEMaxExperts ||
        top_k <= 0 || top_k > kDeviceMoEMaxTopK || r.top_k != top_k ||
        r.owned_rows.has_value() || r.device_rebalance_route_apply ||
        !r.gate_weights || !r.output_indices || !r.output_weights ||
        (r.gate_weights->native_type() != TensorType::FP32 &&
         r.gate_weights->native_type() != TensorType::FP16 &&
         r.gate_weights->native_type() != TensorType::BF16) ||
        sh.input != mixed.tensor || !sh.output || sh.seq_len != rows || sh.d_model != H ||
        !sh.prepared_store || !sh.prepared_ref_gate || !sh.prepared_ref_up || !sh.prepared_ref_down)
    {
        return false;
    }

    // Export shared expert operands & resolve routed/shared weight formats and codebook masks.
    bool floating_shared = false;
    bool shared_gu_same_enc = true;
    bool shared_all_q8_or_float = true;
    rocm::ResidentMoEFFNExecutionMasks gv_exec_masks{};
    if (prefill)
    {
        prefill_hc_ffn::MatrixOperand shg{}, shu{}, shd{};
        if (!exportPrefillHCFFNMatrixOperand(
                sh.prepared_store->gemmKernel(*sh.prepared_ref_gate), sh.intermediate, H, true, shg) ||
            !exportPrefillHCFFNMatrixOperand(
                sh.prepared_store->gemmKernel(*sh.prepared_ref_up), sh.intermediate, H, true, shu) ||
            !exportPrefillHCFFNMatrixOperand(
                sh.prepared_store->gemmKernel(*sh.prepared_ref_down), H, sh.intermediate, true, shd))
        {
            return false;
        }
        floating_shared =
            (shg.encoding != prefill_hc_ffn::WeightEncoding::NativeQuantised) ||
            (shu.encoding != prefill_hc_ffn::WeightEncoding::NativeQuantised) ||
            (shd.encoding != prefill_hc_ffn::WeightEncoding::NativeQuantised);
        const auto isQ8OrFloatPF = [](const prefill_hc_ffn::MatrixOperand &op) noexcept {
            return op.encoding != prefill_hc_ffn::WeightEncoding::NativeQuantised ||
                   op.quantised.codebook_id == 19;
        };
        shared_all_q8_or_float = isQ8OrFloatPF(shg) && isQ8OrFloatPF(shu) && isQ8OrFloatPF(shd);
    }
    else
    {
        verifier_hc_ffn::VerifierMatrixOperand shg{}, shu{}, shd{};
        if (!exportVerifierHCFFNMatrixOperand(
                sh.prepared_store->gemmKernel(*sh.prepared_ref_gate), sh.intermediate, H, true, false, shg, true) ||
            !exportVerifierHCFFNMatrixOperand(
                sh.prepared_store->gemmKernel(*sh.prepared_ref_up), sh.intermediate, H, true, false, shu, true) ||
            !exportVerifierHCFFNMatrixOperand(
                sh.prepared_store->gemmKernel(*sh.prepared_ref_down), H, sh.intermediate, true, false, shd, true))
        {
            return false;
        }
        floating_shared =
            (shg.encoding != verifier_hc_ffn::WeightEncoding::NativeQuantised) ||
            (shu.encoding != verifier_hc_ffn::WeightEncoding::NativeQuantised) ||
            (shd.encoding != verifier_hc_ffn::WeightEncoding::NativeQuantised);
        shared_gu_same_enc = (shg.encoding == shu.encoding);
        const auto isQ8OrFloatGV = [](const verifier_hc_ffn::VerifierMatrixOperand &op) noexcept {
            return op.encoding != verifier_hc_ffn::WeightEncoding::NativeQuantised ||
                   op.quantised.codebook_id == 19;
        };
        shared_all_q8_or_float = isQ8OrFloatGV(shg) && isQ8OrFloatGV(shu) && isQ8OrFloatGV(shd);
        if (!floating_shared)
        {
            gv_exec_masks.shared_gate = nativeQuantisedCodebookMaskBit(shg.quantised.codebook_id) |
                                        nativeQuantisedCodebookMaskBit(shu.quantised.codebook_id);
            gv_exec_masks.shared_down = nativeQuantisedCodebookMaskBit(shd.quantised.codebook_id);
        }
    }

    DeviceMoEWeightFormat routed_weight_format = DeviceMoEWeightFormat::NativeQuantised;
    std::uint64_t routed_gu_mask64 = 0u;
    std::uint64_t routed_dn_mask64 = 0u;
    DeviceMoEIntermediateShardBinding original_shard{};
    std::uint64_t base_signature = 0u;
    if (intermediate_shard_runtime)
    {
        routed_weight_format = binding->format;
        if (!deviceMoEWeightFormatIsFloating(routed_weight_format))
        {
            const auto gate_env = binding->descriptor_declaration.nativeGateUpEnvelope();
            const auto down_env = binding->descriptor_declaration.nativeDownEnvelope();
            routed_gu_mask64 = gate_env.execution_codebook_mask;
            routed_dn_mask64 = down_env.execution_codebook_mask;
            gv_exec_masks.routed_gate = gate_env.execution_codebook_mask;
            gv_exec_masks.routed_down = down_env.execution_codebook_mask;
        }
        original_shard = binding->original;
        base_signature = binding->signature;
    }
    else
    {
        const auto &ep = expert_stage->declaration();
        bool saw_native = false;
        bool saw_float = false;
        DeviceMoEWeightFormat detected_float = DeviceMoEWeightFormat::NativeQuantised;
        auto scanMask = [&](const std::vector<ITensorGemm *> &engines, std::uint64_t &m64, std::uint32_t &m32) -> bool {
            for (auto *eng : engines)
            {
                if (!eng) continue;
                DeviceNativeQuantisedMatrixDesc qd{};
                if (eng->exportNativeQuantisedMatrixDesc(qd) && qd.valid())
                {
                    if (saw_float || !rocm::grouped_verifier::isSupportedNativeCodebook(qd.codebook_id))
                        return false;
                    const std::uint32_t bit = nativeQuantisedCodebookMaskBit(qd.codebook_id);
                    if (bit == 0u) return false;
                    saw_native = true;
                    m32 |= bit;
                    m64 |= (std::uint64_t{1} << qd.codebook_id);
                    continue;
                }
                ContiguousFloatingPointWeightDescriptor fd{};
                if (eng->exportContiguousFloatingPointWeights(fd) && fd.valid())
                {
                    DeviceMoEWeightFormat fmt = DeviceMoEWeightFormat::NativeQuantised;
                    if (fd.type == TensorType::FP16) fmt = DeviceMoEWeightFormat::FP16;
                    else if (fd.type == TensorType::BF16) fmt = DeviceMoEWeightFormat::BF16;
                    else if (fd.type == TensorType::FP32) fmt = DeviceMoEWeightFormat::FP32;
                    else return false;
                    if (saw_native || (saw_float && detected_float != fmt))
                        return false;
                    saw_float = true;
                    detected_float = fmt;
                    continue;
                }
                return false;
            }
            return true;
        };
        std::uint32_t gu32 = 0u, dn32 = 0u;
        if (!scanMask(ep.prepared_gate_gemm, routed_gu_mask64, gu32) ||
            !scanMask(ep.prepared_up_gemm, routed_gu_mask64, gu32) ||
            !scanMask(ep.prepared_down_gemm, routed_dn_mask64, dn32))
            return false;
        if (saw_float)
        {
            routed_weight_format = detected_float;
            routed_gu_mask64 = 0u;
            routed_dn_mask64 = 0u;
            gu32 = 0u;
            dn32 = 0u;
        }
        else if (gu32 == 0u || dn32 == 0u)
        {
            // Dynamic residency can initialize a participant with zero initially resident experts;
            // advertise the complete codebook mask so the dynamic general entry covers all arrivals.
            gu32 = ~std::uint32_t{0};
            dn32 = ~std::uint32_t{0};
            routed_gu_mask64 = ~std::uint64_t{0};
            routed_dn_mask64 = ~std::uint64_t{0};
        }
        gv_exec_masks.routed_gate = gu32;
        gv_exec_masks.routed_down = dn32;
        base_signature = expert_stage->graphCaptureVariantSignature();
    }
    const bool floating_routed = deviceMoEWeightFormatIsFloating(routed_weight_format);

    // Authenticate HC prefix subgraph (supports both TwoTermQ8 and explicit floating ResidualDown).
    VerifierHCFFNRegion region;
    if (!discoverVerifierHCFFNReadRegion(graph, previous_write_node, read_node->name, region))
        return false;

    const auto *down_node = graph.getNode(region.down);
    const auto *up_node = graph.getNode(region.up);
    if (!down_node || !up_node) return false;
    const auto *norm_prim = dynamic_cast<const HC *>(norm_node->stage.get());
    const auto *read_prim = dynamic_cast<const HC *>(read_node->stage.get());
    const auto *down_stage = dynamic_cast<const GEMMStage *>(down_node->stage.get());
    const auto *up_stage = dynamic_cast<const GEMMStage *>(up_node->stage.get());
    if (!norm_prim || !read_prim || !down_stage || !up_stage) return false;
    const auto *norm_op = std::get_if<HC::BranchRMSNorm>(&norm_prim->getParams().operation);
    const auto *read_op = std::get_if<HC::ResidualRead>(&read_prim->getParams().operation);
    const auto *prev_write_op = std::get_if<HC::ResidualWrite>(&boundary_prim->getParams().operation);
    if (!norm_op || !read_op || !prev_write_op) return false;

    const auto &dp = down_stage->getParams();
    const auto &up = up_stage->getParams();
    std::optional<HC::ResidualDown> hc_act_op;
    if (!region.activation.empty())
    {
        const auto *act_node = graph.getNode(region.activation);
        const auto *act_prim = act_node ? dynamic_cast<const HC *>(act_node->stage.get()) : nullptr;
        const auto *rd = act_prim ? std::get_if<HC::ResidualDown>(&act_prim->getParams().operation) : nullptr;
        if (!rd || rd->lowRank != dp.n || rd->input.byteOffset != 0 || rd->output.byteOffset != 0)
            return false;
        hc_act_op = *rd;
    }
    const bool two_term_up =
        (up.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8 &&
         up.hc_residual_down.has_value());
    const bool activation_up = (!up.hc_residual_down.has_value() && hc_act_op.has_value());
    if (norm_prim->getParams().rows.capacity != rows ||
        boundary_prim->getParams().rows.capacity != rows ||
        (!two_term_up && !activation_up) ||
        dp.m != rows || up.m != rows || dp.n <= 0 || (dp.n % 32) != 0 ||
        dp.k != 4 * H || up.n != 4 * H || up.k != dp.n ||
        !dp.C || !dp.c_buffer_id || !up.C || !up.c_buffer_id ||
        !dp.prepared_store || !dp.prepared_ref || !up.prepared_store || !up.prepared_ref ||
        norm_op->input.byteOffset != 0 || norm_op->output.byteOffset != 0 ||
        read_op->gateLogits.byteOffset != 0 ||
        prev_write_op->output.tensor != norm_op->input.tensor ||
        prev_write_op->output.buffer != norm_op->input.buffer ||
        prev_write_op->output.byteOffset != 0 || prev_write_op->residual.byteOffset != 0 ||
        prev_write_op->block.byteOffset != 0 || prev_write_op->gateLogits.byteOffset != 0)
        return false;

    bool hc_down_float = false;
    bool hc_up_float = false;
    bool hc_q8_or_float = true;
    auto checkHC = [&](PreparedWeightStore *store, const std::optional<PreparedWeightRef> &ref,
                       int n, int k, bool allow_floating, bool two_term_kb1,
                       bool *is_float_out = nullptr, bool *is_q8_or_float_out = nullptr) -> bool {
        if (!store || !ref) return false;
        if (prefill)
        {
            prefill_hc_ffn::MatrixOperand tmp{};
            if (!exportPrefillHCFFNMatrixOperand(store->gemmKernel(*ref), n, k, allow_floating, tmp))
                return false;
            const bool flt = (tmp.encoding != prefill_hc_ffn::WeightEncoding::NativeQuantised);
            if (is_float_out) *is_float_out = flt;
            if (is_q8_or_float_out) *is_q8_or_float_out = flt || (tmp.quantised.codebook_id == 19);
            return true;
        }
        verifier_hc_ffn::VerifierMatrixOperand tmp{};
        if (!exportVerifierHCFFNMatrixOperand(store->gemmKernel(*ref), n, k, allow_floating, two_term_kb1, tmp, false))
            return false;
        const bool flt = (tmp.encoding != verifier_hc_ffn::WeightEncoding::NativeQuantised);
        if (is_float_out) *is_float_out = flt;
        if (is_q8_or_float_out) *is_q8_or_float_out = flt || (tmp.quantised.codebook_id == 19);
        return true;
    };
    bool hc_dn_q8f = true, hc_up_q8f = true;
    if (!checkHC(dp.prepared_store, dp.prepared_ref, dp.n, 4 * H, true, false, &hc_down_float, &hc_dn_q8f) ||
        !checkHC(up.prepared_store, up.prepared_ref, 4 * H, dp.n, true, two_term_up, &hc_up_float, &hc_up_q8f))
        return false;
    hc_q8_or_float = hc_dn_q8f && hc_up_q8f;

    const bool has_floating_main =
        floating_routed || floating_shared || hc_down_float || hc_up_float || !two_term_up;
    if (has_floating_main)
    {
        const bool routed_float_shard_ok =
            floating_routed ||
            (routed_gu_mask64 == (std::uint64_t{1} << 19) &&
             routed_dn_mask64 == (std::uint64_t{1} << 19));
        if (!hc_q8_or_float || !shared_all_q8_or_float || !shared_gu_same_enc || !routed_float_shard_ok)
            return false;
        if (!prefill && !rocm::fastMappedGroupedVerifierHCFFNShardFloatFunction(floating_routed))
            return false;
    }
    else if (!prefill && !rocm::fastMappedGroupedVerifierHCFFNKernelFunction(gv_exec_masks))
    {
        return false;
    }

    std::optional<GEMMStage::Params> inj_params;
    if (!region.injection.empty() && region.injection != graph.terminalNode())
    {
        const auto *inj_node = graph.getNode(region.injection);
        const auto *inj_stage = inj_node ? dynamic_cast<const GEMMStage *>(inj_node->stage.get()) : nullptr;
        if (inj_stage)
        {
            const auto &ip = inj_stage->getParams();
            bool inj_q8f = true;
            if (ip.device_id == read_node->device && ip.m == rows && ip.n == 4 && ip.k == 4 * H &&
                ip.A == norm_op->output.tensor && ip.C && ip.c_buffer_id &&
                !ip.bias && !ip.bias_tensor && ip.alpha == 1.0f && ip.beta == 0.0f &&
                checkHC(ip.prepared_store, ip.prepared_ref, 4, 4 * H, true, false, nullptr, &inj_q8f) &&
                (!has_floating_main || inj_q8f))
            {
                inj_params = ip;
            }
            else
            {
                region.injection.clear();
            }
        }
        else
        {
            region.injection.clear();
        }
    }
    else
    {
        region.injection.clear();
    }

    std::vector<std::string> member_names{
        region.previous_write, region.branch_norm, region.down, region.up, region.read,
        router_name, shared_name, compute_name};
    if (!region.activation.empty())
        member_names.push_back(region.activation);
    if (!region.injection.empty())
        member_names.push_back(region.injection);

    // Discover optional outbound mapped dispatch directly fed by `router_name` (and `read_node`):
    //   - `MoEOverlayTicketPublishStage` (colocated CPU): absorb into Region 1 for zero-node inline publish!
    //   - `MoEOverlayActivationDispatchPackBatchStage` OR chained `MoEOverlayActivationDispatchPackStage`
    //     (remote CPU NUMA / CUDA): absorb independently alongside `ticket_publish` when present!
    std::optional<MoEOverlayTicketPublishStage::Params> absorbed_ticket;
    std::optional<ROCmMappedAbsorbedDispatchLanes> absorbed_dispatch_batch;
    bool absorbed_dispatch_was_batch = false;
    std::string last_single_dispatch_name;
    const auto in_members = [&](const std::string &n) {
        return std::find(member_names.begin(), member_names.end(), n) != member_names.end();
    };
    for (const auto &name : order)
    {
        const auto *node = graph.getNode(name);
        if (!node || node->device != read_node->device || in_members(name)) continue;
        const bool feeds_from_router_or_chain =
            depends(*node, router_name) ||
            (!last_single_dispatch_name.empty() && depends(*node, last_single_dispatch_name));
        if (!feeds_from_router_or_chain) continue;
        const bool all_deps_inside = std::all_of(
            node->dependencies.begin(), node->dependencies.end(),
            [&](const std::string &dep) { return in_members(dep); });
        if (!all_deps_inside) continue;
        const bool wave_absorbable = !node->graph_capture_wave ||
            (node->graph_capture_wave->participation == GraphCaptureWaveParticipation::Active);
        if (!wave_absorbable || node->heterogeneous_ticket_unit_contract) continue;

        if (const auto *tp = dynamic_cast<const MoEOverlayTicketPublishStage *>(node->stage.get()))
        {
            const auto &tpp = tp->params();
            if (!absorbed_ticket &&
                tpp.ticket_storage != nullptr &&
                tpp.hidden == mixed.tensor &&
                tpp.routing_indices == r.output_indices &&
                tpp.routing_weights == r.output_weights)
            {
                absorbed_ticket = tpp;
                member_names.push_back(name);
            }
        }
        else if (const auto *db = dynamic_cast<const MoEOverlayActivationDispatchPackBatchStage *>(node->stage.get()))
        {
            const auto &dbp = db->getParams();
            if (!absorbed_dispatch_batch &&
                dbp.transaction != nullptr &&
                !dbp.transaction->lanes().empty() &&
                dbp.hidden == mixed.tensor &&
                dbp.routing_indices == r.output_indices &&
                dbp.routing_weights == r.output_weights)
            {
                absorbed_dispatch_batch = ROCmMappedAbsorbedDispatchLanes{
                    .lanes = dbp.transaction->lanes(),
                    .hidden = dbp.hidden,
                    .routing_indices = dbp.routing_indices,
                    .routing_weights = dbp.routing_weights,
                    .placement = dbp.placement,
                    .joint_route_targets = dbp.joint_route_targets,
                    .active_row_count_device = dbp.active_row_count_device,
                    .physical_rows = dbp.transaction->physicalRows(),
                    .stage_ordinal = dbp.transaction->stageOrdinal(),
                    .model_layer_index = dbp.transaction->modelLayerIndex(),
                    .transaction = dbp.transaction,
                };
                absorbed_dispatch_was_batch = true;
                member_names.push_back(name);
            }
        }
        else if (const auto *ds = dynamic_cast<const MoEOverlayActivationDispatchPackStage *>(node->stage.get()))
        {
            const auto &dsp = ds->getParams();
            if (!absorbed_dispatch_was_batch &&
                dsp.lane.valid() &&
                dsp.physical_rows == rows &&
                dsp.hidden == mixed.tensor &&
                dsp.routing_indices == r.output_indices &&
                dsp.routing_weights == r.output_weights)
            {
                if (!absorbed_dispatch_batch)
                {
                    absorbed_dispatch_batch = ROCmMappedAbsorbedDispatchLanes{
                        .lanes = {dsp.lane},
                        .hidden = dsp.hidden,
                        .routing_indices = dsp.routing_indices,
                        .routing_weights = dsp.routing_weights,
                        .placement = dsp.placement,
                        .joint_route_targets = {dsp.joint_route_target},
                        .active_row_count_device = dsp.active_row_count_device,
                        .physical_rows = dsp.physical_rows,
                        .stage_ordinal = dsp.stage_ordinal,
                        .model_layer_index = dsp.model_layer_index,
                        .transaction = nullptr,
                    };
                    last_single_dispatch_name = name;
                    member_names.push_back(name);
                }
                else if (dsp.stage_ordinal == absorbed_dispatch_batch->stage_ordinal &&
                         dsp.model_layer_index == absorbed_dispatch_batch->model_layer_index &&
                         dsp.active_row_count_device == absorbed_dispatch_batch->active_row_count_device)
                {
                    absorbed_dispatch_batch->lanes.push_back(dsp.lane);
                    absorbed_dispatch_batch->joint_route_targets.push_back(dsp.joint_route_target);
                    last_single_dispatch_name = name;
                    member_names.push_back(name);
                }
            }
        }
    }

    const auto capture_policy = requiresHeterogeneousTicketSegmentation(graph.nativeCaptureEnvelope())
        ? LocalRegionCapturePolicy::HeterogeneousTicketLocal
        : (requiresSingleNativeExecutable(graph.nativeCaptureEnvelope())
               ? LocalRegionCapturePolicy::WaveAnnotatedLocal
               : LocalRegionCapturePolicy::Unannotated);

    GraphComposer composer(graph);
    std::vector<GraphNodeRef> member_refs;
    member_refs.reserve(member_names.size());
    for (const auto &name : member_names)
        member_refs.push_back(composer.ref(name));

    const std::string device_label = read_node->device.toString();
    try
    {
        std::unique_ptr<IComputeStage> replacement;
        if (prefill)
        {
            ROCmMappedPrefillHCFFNDeclaration decl{
                .device = read_node->device,
                .layer = layer,
                .rows = rows,
                .hidden = H,
                .routed_intermediate = Fr,
                .top_k = top_k,
                .intermediate_shard_runtime = intermediate_shard_runtime,
                .route_partials_unweighted = intermediate_shard_runtime,
                .record_prefill_demand = record_prefill_demand,
                .runtime = runtime,
                .route_partials_tensor = route_partials_tensor,
                .route_partials_buffer_id = route_partials_buffer_id,
                .routed_gate_up_codebook_mask = routed_gu_mask64,
                .routed_down_codebook_mask = routed_dn_mask64,
                .base_signature = base_signature,
                .router = r,
                .shared = sh,
                .hc_rows = norm_prim->getParams().rows,
                .hc_eps = norm_op->epsilon,
                .low_rank = dp.n,
                .prev_write = *prev_write_op,
                .branch_norm = *norm_op,
                .injection = inj_params,
                .hc_down = dp,
                .hc_activation = hc_act_op,
                .hc_up = up,
                .read = *read_op,
                .routed_weight_format = routed_weight_format,
                .ticket_publish = absorbed_ticket,
                .dispatch_pack_batch = absorbed_dispatch_batch,
                .terminal_name = compute_name,
            };
            replacement = std::make_unique<ROCmMappedRetainedPrefillHCFFNStage>(std::move(decl));
        }
        else
        {
            ROCmMappedGroupedVerifierHCFFNDeclaration decl{
                .device = read_node->device,
                .layer = layer,
                .rows = rows,
                .hidden = H,
                .routed_intermediate = Fr,
                .top_k = top_k,
                .intermediate_shard_runtime = intermediate_shard_runtime,
                .route_partials_unweighted = intermediate_shard_runtime,
                .original = original_shard,
                .runtime = runtime,
                .route_partials_tensor = route_partials_tensor,
                .route_partials_buffer_id = route_partials_buffer_id,
                .execution = gv_exec_masks,
                .base_signature = base_signature,
                .router = r,
                .shared = sh,
                .hc_rows = norm_prim->getParams().rows,
                .hc_eps = norm_op->epsilon,
                .low_rank = dp.n,
                .prev_write = *prev_write_op,
                .branch_norm = *norm_op,
                .injection = inj_params,
                .hc_down = dp,
                .hc_activation = hc_act_op,
                .hc_up = up,
                .read = *read_op,
                .routed_weight_format = routed_weight_format,
                .has_floating_main = has_floating_main,
                .floating_shared = floating_shared,
                .ticket_publish = absorbed_ticket,
                .dispatch_pack_batch = absorbed_dispatch_batch,
                .terminal_name = compute_name,
            };
            replacement = std::make_unique<ROCmMappedRetainedGroupedVerifierHCFFNStage>(std::move(decl));
        }

        (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
            .members = std::move(member_refs),
            .terminal = composer.ref(compute_name),
            .replacement = std::move(replacement),
            .capture_policy = capture_policy,
        });
    }
    catch (const std::exception &e)
    {
        LOG_DEBUG("[lowerROCmMappedContinuationRegion1Impl] lower failed on "
                  << device_label << " (layer=" << layer << ", prefill=" << (prefill ? 1 : 0)
                  << ", terminal=" << compute_name << "): " << e.what());
        return false;
    }
    catch (...)
    {
        return false;
    }

    PerfStatsCollector::addCounter("forward_graph",
        prefill ? "qfn_rocm_mapped_retained_prefill_hc_ffn_lowered"
                : "qfn_rocm_mapped_retained_grouped_verifier_hc_ffn_lowered",
        1.0, "setup", device_label,
        {{"layer", std::to_string(layer)},
         {"terminal", compute_name},
         {"intermediate_shard", intermediate_shard_runtime ? "1" : "0"},
         {"absorbed_ticket", absorbed_ticket.has_value() ? "1" : "0"},
         {"absorbed_dispatch_batch", absorbed_dispatch_batch.has_value() ? "1" : "0"}});
    return true;
}
#endif // HAVE_ROCM
} // namespace

/** @copydoc lowerROCmMappedRetainedPrefillHCFFN */
bool lowerROCmMappedRetainedPrefillHCFFN(ComputeGraph &graph, const std::string &previous_write_node)
{
#ifdef HAVE_ROCM
    return lowerROCmMappedContinuationRegion1Impl(graph, previous_write_node, true);
#else
    (void)graph; (void)previous_write_node;
    return false;
#endif
}

/** @copydoc lowerROCmMappedRetainedGroupedVerifierHCFFN */
bool lowerROCmMappedRetainedGroupedVerifierHCFFN(ComputeGraph &graph, const std::string &previous_write_node)
{
#ifdef HAVE_ROCM
    return lowerROCmMappedContinuationRegion1Impl(graph, previous_write_node, false);
#else
    (void)graph; (void)previous_write_node;
    return false;
#endif
}

/** @copydoc lowerROCmMappedOverlayReturnFoldGate */
bool lowerROCmMappedOverlayReturnFoldGate(ComputeGraph &graph, const std::string &layer_prefix)
{
#ifdef HAVE_ROCM
    const auto order = graph.getExecutionOrder();
    const auto depends = [](const ComputeNode &node, const std::string &producer) {
        return std::find(node.dependencies.begin(), node.dependencies.end(), producer) != node.dependencies.end();
    };

    const std::string ordered_reduce_name = layer_prefix + "moe_overlay_continuation_routes_ordered_reduce";
    auto *reduce_node = graph.getNode(ordered_reduce_name);
    const auto *reduce_stage = reduce_node ? dynamic_cast<const MoECanonicalRouteReduceStage *>(reduce_node->stage.get()) : nullptr;
    if (!reduce_node || !reduce_node->device.is_rocm() || !reduce_stage)
        return false;

    const auto &rp = reduce_stage->params();
    auto waveAbsorbable = [](const ComputeNode *n) -> bool {
        if (!n || n->heterogeneous_ticket_unit_contract) return false;
        if (!n->graph_capture_wave) return true;
        return n->graph_capture_wave->participation == GraphCaptureWaveParticipation::Active;
    };
    const auto capture_policy = requiresHeterogeneousTicketSegmentation(graph.nativeCaptureEnvelope())
        ? LocalRegionCapturePolicy::HeterogeneousTicketLocal
        : (requiresSingleNativeExecutable(graph.nativeCaptureEnvelope())
               ? LocalRegionCapturePolicy::WaveAnnotatedLocal
               : LocalRegionCapturePolicy::Unannotated);

    // Case 1: NonRootParticipant peer sparse publish (3 kernels/layer -> 1 kernel/layer),
    // plus optional mapped dense combined broadcast receiver ({SharedExpertGate, combined_broadcast} -> 1 kernel).
    if (rp.reduction_role == MoECanonicalRouteReductionRole::NonRootParticipant)
    {
        if (!rp.node_local_route_exchange || !rp.canonical_route_contributions ||
            rp.canonical_route_layout != MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots ||
            !waveAbsorbable(reduce_node))
            return false;
        const DeviceId peer_dev = reduce_node->device;
        const std::string bcast_name = layer_prefix + "moe_overlay_combined_broadcast";
        const std::string gate_name = layer_prefix + "shared_expert_gate";
        const auto *b_node = graph.getNode(bcast_name);
        const auto *g_node = graph.getNode(gate_name);
        const auto *b_stage = b_node ? dynamic_cast<const TPLocalRootedCollectiveStage *>(b_node->stage.get()) : nullptr;
        const auto *g_stage = g_node ? dynamic_cast<const SharedExpertGateStage *>(g_node->stage.get()) : nullptr;
        const bool root_fuses_dense_pub_for_peer =
            (graph.getNode(layer_prefix + "shared_expert_reduce_to_overlay_root") == nullptr);
        const bool peer_prefill_fp16 =
            (rp.seq_len > 16) && root_fuses_dense_pub_for_peer &&
            b_stage != nullptr && b_stage->params().tensor != nullptr &&
            ((rp.d_model & 3) == 0) &&
            fp32SumUsesFP16Transport(
                b_stage->params().precision.empty() ? debugEnv().allreduce_precision : b_stage->params().precision,
                b_stage->params().count,
                b_stage->params().tensor->cols(),
                debugEnv().allreduce_fp16_min_elements);
        const std::int32_t *peer_live_rows =
            (g_stage != nullptr) ? g_stage->declaration().active_row_count_device : nullptr;
        TensorBase *peer_gate_in =
            (peer_prefill_fp16 && ((rp.d_model & 7) == 0) && g_stage != nullptr &&
             g_stage->declaration().input != nullptr &&
             g_stage->declaration().gate_inp != nullptr &&
             g_stage->declaration().gate_inp->native_type() == TensorType::FP32)
                ? g_stage->declaration().input
                : nullptr;
        const BufferId peer_gate_in_buf =
            (peer_gate_in != nullptr) ? g_stage->declaration().input_buffer_id : BufferId::_COUNT;
        TensorBase *peer_gate_w =
            (peer_gate_in != nullptr) ? g_stage->declaration().gate_inp : nullptr;
        // For decode & MTP verifier graphs (seq_len <= 16), collapse all 3 peer stages
        // `{ordered_reduce, shared_expert_gate (NonRootObserver), moe_overlay_combined_broadcast}`
        // into ONE fused cooperative `ROCmMappedOverlayPeerExchange` kernel! This eliminates 40
        // cooperative launches/forward AND drops ROCm:1..3 verifier graphs from 357 -> 317 nodes (<= 352),
        // while keeping Prefill (seq_len > 16) split so RetainedPrefillSPHC absorbs PeerReceiveCombined.
        bool fused_peer_exchange_done = false;
        if (rp.seq_len <= 16 &&
            b_node && b_node->device == peer_dev && waveAbsorbable(b_node) &&
            b_stage && g_node && g_node->device == peer_dev && waveAbsorbable(g_node) &&
            g_stage && depends(*b_node, gate_name))
        {
            const auto &bp = b_stage->params();
            const auto &gp = g_stage->declaration();
            const auto reduce_consumers = graph.directConsumersOf(ordered_reduce_name);
            const bool reduce_closed_into_gate_or_bcast =
                !reduce_consumers.empty() &&
                std::all_of(reduce_consumers.begin(), reduce_consumers.end(), [&](const std::string &c) {
                    return c == gate_name || c == bcast_name;
                });
            if (reduce_closed_into_gate_or_bcast &&
                bp.mapped_dense_publication_exchange != nullptr &&
                bp.mapped_dense_publication_exchange == rp.node_local_route_exchange &&
                bp.sideband_workspace_bindings.empty() &&
                bp.operation == TPLocalRootedCollectiveOperation::Broadcast &&
                bp.participant_device_index != bp.root_device_index &&
                bp.dtype == CollectiveDataType::FLOAT32 &&
                bp.tensor != nullptr && bp.tensor->native_type() == TensorType::FP32 &&
                bp.tensor_buffer_id.has_value() &&
                gp.execution_role == SharedExpertGateStage::ExecutionRole::NonRootObserver &&
                gp.seq_len == rp.seq_len && gp.d_model == rp.d_model &&
                static_cast<std::size_t>(gp.seq_len) * static_cast<std::size_t>(gp.d_model) == bp.count)
            {
                // Decode & MTP verifier graphs (seq_len <= 16) MUST use lossless FP32 dense broadcast
                // to preserve 0-ULP serial-vs-grouped M=1 vs MTP byte equivalence!
                const bool dense_pub_fp16 = false;
                ROCmMappedOverlayPeerReceiveCombinedDeclaration pdecl{
                    .device = peer_dev,
                    .row_capacity = gp.seq_len,
                    .d_model = gp.d_model,
                    .live_rows = gp.active_row_count_device,
                    .combined_output = bp.tensor,
                    .combined_output_buffer_id = *bp.tensor_buffer_id,
                    .exchange = bp.mapped_dense_publication_exchange,
                    .dense_pub_fp16 = dense_pub_fp16,
                    .terminal_name = bcast_name,
                };
                try
                {
                    GraphComposer composer(graph);
                    fused_peer_exchange_done = static_cast<bool>(lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                        .members = {composer.ref(ordered_reduce_name), composer.ref(gate_name), composer.ref(bcast_name)},
                        .terminal = composer.ref(bcast_name),
                        .replacement = std::make_unique<ROCmMappedOverlayPeerPublishStage>(
                            rp, ordered_reduce_name, false, peer_live_rows,
                            nullptr, BufferId::_COUNT, nullptr, std::move(pdecl)),
                        .capture_policy = capture_policy,
                    }));
                }
                catch (const std::exception &e)
                {
                    LOG_DEBUG("[lowerROCmMappedOverlayReturnFoldGate] fused peer exchange lower failed on "
                              << peer_dev.toString() << " (" << bcast_name << "): " << e.what());
                }
            }
        }
        if (fused_peer_exchange_done)
        {
            PerfStatsCollector::addCounter("forward_graph",
                "qfn_rocm_mapped_overlay_peer_exchange_lowered", 1.0,
                "setup", peer_dev.toString(),
                {{"node", bcast_name}});
            return true;
        }
        try
        {
            reduce_node->stage = std::make_unique<ROCmMappedOverlayPeerPublishStage>(
                rp, ordered_reduce_name, peer_prefill_fp16, peer_live_rows,
                peer_gate_in, peer_gate_in_buf, peer_gate_w);
        }
        catch (...)
        {
            return false;
        }
        // Also collapse {shared_expert_gate (NonRootObserver), moe_overlay_combined_broadcast (mapped dense)} -> 1 kernel.
        if (b_node && b_node->device == peer_dev && waveAbsorbable(b_node) &&
            b_stage && g_node && g_node->device == peer_dev && waveAbsorbable(g_node) &&
            g_stage && depends(*b_node, gate_name))
        {
            const auto &bp = b_stage->params();
            const auto &gp = g_stage->declaration();
            if (bp.mapped_dense_publication_exchange != nullptr &&
                bp.mapped_dense_publication_exchange == rp.node_local_route_exchange &&
                bp.sideband_workspace_bindings.empty() &&
                bp.operation == TPLocalRootedCollectiveOperation::Broadcast &&
                bp.participant_device_index != bp.root_device_index &&
                bp.dtype == CollectiveDataType::FLOAT32 &&
                bp.tensor != nullptr && bp.tensor->native_type() == TensorType::FP32 &&
                bp.tensor_buffer_id.has_value() &&
                gp.execution_role == SharedExpertGateStage::ExecutionRole::NonRootObserver &&
                gp.seq_len > 0 && gp.d_model > 0 &&
                static_cast<std::size_t>(gp.seq_len) * static_cast<std::size_t>(gp.d_model) == bp.count)
            {
                const std::string requested_precision =
                    bp.precision.empty() ? debugEnv().allreduce_precision : bp.precision;
                // Only enable FP16 mapped dense publication when Root also fuses
                // `moe_overlay_combined_broadcast` into `ROCmMappedOverlayReturnFoldGateStage`
                // (when an intervening `shared_expert_reduce_to_overlay_root` collective sits
                // between `ordered_reduce` and `shared_expert_gate`, Root keeps the standalone
                // FP32 `TPLocalRootedCollectiveStage` broadcast).
                const bool root_fuses_dense_pub =
                    (graph.getNode(layer_prefix + "shared_expert_reduce_to_overlay_root") == nullptr);
                const bool dense_pub_fp16 =
                    (gp.seq_len > 16) &&
                    root_fuses_dense_pub &&
                    ((gp.d_model & 7) == 0) &&
                    fp32SumUsesFP16Transport(
                        requested_precision,
                        bp.count,
                        bp.tensor->cols(),
                        debugEnv().allreduce_fp16_min_elements);
                ROCmMappedOverlayPeerReceiveCombinedDeclaration pdecl{
                    .device = peer_dev,
                    .row_capacity = gp.seq_len,
                    .d_model = gp.d_model,
                    .live_rows = gp.active_row_count_device,
                    .combined_output = bp.tensor,
                    .combined_output_buffer_id = *bp.tensor_buffer_id,
                    .exchange = bp.mapped_dense_publication_exchange,
                    .dense_pub_fp16 = dense_pub_fp16,
                    .terminal_name = bcast_name,
                };
                try
                {
                    GraphComposer composer(graph);
                    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                        .members = {composer.ref(gate_name), composer.ref(bcast_name)},
                        .terminal = composer.ref(bcast_name),
                        .replacement = std::make_unique<ROCmMappedOverlayPeerReceiveCombinedStage>(std::move(pdecl)),
                        .capture_policy = capture_policy,
                    });
                }
                catch (const std::exception &e)
                {
                    LOG_DEBUG("[lowerROCmMappedOverlayReturnFoldGate] peer receive lower failed on "
                              << peer_dev.toString() << " (" << bcast_name << "): " << e.what());
                }
            }
        }
        PerfStatsCollector::addCounter("forward_graph",
            "qfn_rocm_mapped_overlay_peer_publish_lowered", 1.0,
            "setup", peer_dev.toString(),
            {{"node", ordered_reduce_name}});
        return true;
    }

    // Case 2: RootOwner Region-2 ReturnFoldGate megakernel.
    if (rp.reduction_role != MoECanonicalRouteReductionRole::RootOwner ||
        !rp.canonical_route_contributions || !rp.output ||
        rp.canonical_route_layout != MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots)
    {
        return false;
    }

    const DeviceId dev = reduce_node->device;
    if (!waveAbsorbable(reduce_node))
        return false;

    std::vector<std::string> members;
    std::optional<ROCmMappedAbsorbedReturnLanes> remote_return;
    bool saw_remote_return_batch = false;
    std::unordered_set<std::string> single_return_names;
    std::vector<MoEOverlayTicketConsumeStage::Params> canonical_tickets;

    // Walk direct upstream Region-2 ingress chain (`stage_sparse`, `return_consume[_batch]`, `canonical_ticket_consume_*`).
    std::unordered_set<std::string> visited;
    std::vector<std::string> worklist;
    for (const auto &dep : reduce_node->dependencies)
        worklist.push_back(dep);
    while (!worklist.empty())
    {
        const std::string cur = std::move(worklist.back());
        worklist.pop_back();
        if (!visited.insert(cur).second) continue;
        const auto *n = graph.getNode(cur);
        if (!n || n->device != dev || !waveAbsorbable(n)) continue;
        if (cur.rfind(layer_prefix, 0u) != 0u) continue;

        if (const auto *ss = dynamic_cast<const MoECanonicalRouteReduceStage *>(n->stage.get()))
        {
            if (ss->params().node_local_sparse_phase == MoENodeLocalSparsePhase::StageOnly &&
                ss->params().canonical_route_contributions == rp.canonical_route_contributions)
            {
                members.push_back(cur);
                for (const auto &d : n->dependencies) worklist.push_back(d);
            }
        }
        else if (const auto *rb = dynamic_cast<const MoEOverlayActivationReturnConsumeBatchStage *>(n->stage.get()))
        {
            const auto &rbp = rb->getParams();
            if (!remote_return && single_return_names.empty() && rbp.transaction != nullptr &&
                !rbp.transaction->lanes().empty() &&
                rbp.canonical_route_contributions == rp.canonical_route_contributions)
            {
                remote_return = ROCmMappedAbsorbedReturnLanes{
                    .lanes = rbp.transaction->lanes(),
                    .canonical_route_contributions = rbp.canonical_route_contributions,
                    .canonical_route_contributions_buffer_id = rbp.canonical_route_contributions_buffer_id,
                    .physical_rows = rbp.transaction->physicalRows(),
                    .stage_ordinal = rbp.transaction->stageOrdinal(),
                    .model_layer_index = rbp.transaction->modelLayerIndex(),
                    .transaction = rbp.transaction,
                };
                saw_remote_return_batch = true;
                members.push_back(cur);
                for (const auto &d : n->dependencies) worklist.push_back(d);
            }
        }
        else if (const auto *rs = dynamic_cast<const MoEOverlayActivationReturnConsumeStage *>(n->stage.get()))
        {
            const auto &rsp = rs->getParams();
            if (!saw_remote_return_batch && rsp.lane.valid() &&
                rsp.physical_rows == rp.seq_len &&
                rsp.canonical_route_contributions == rp.canonical_route_contributions)
            {
                single_return_names.insert(cur);
                members.push_back(cur);
                for (const auto &d : n->dependencies) worklist.push_back(d);
            }
        }
        else if (const auto *tc = dynamic_cast<const MoEOverlayTicketConsumeStage *>(n->stage.get()))
        {
            if (tc->params().canonical_route_ticket_storage != nullptr &&
                canonical_tickets.size() < rocm_rfg::kMaxInlineCanonicalTickets &&
                (!tc->params().output || tc->params().output == rp.canonical_route_contributions))
            {
                canonical_tickets.push_back(tc->params());
                members.push_back(cur);
                for (const auto &d : n->dependencies) worklist.push_back(d);
            }
        }
    }

    // Reorder members in topological order (so region validation and single-lane return fold preserve canonical order).
    std::unordered_set<std::string> member_set(members.begin(), members.end());
    members.clear();
    for (const auto &name : order)
    {
        if (!member_set.contains(name))
            continue;
        members.push_back(name);
        if (single_return_names.contains(name))
        {
            const auto *rs = dynamic_cast<const MoEOverlayActivationReturnConsumeStage *>(
                graph.getNode(name)->stage.get());
            const auto &rsp = rs->getParams();
            if (!remote_return)
            {
                remote_return = ROCmMappedAbsorbedReturnLanes{
                    .lanes = {rsp.lane},
                    .canonical_route_contributions = rsp.canonical_route_contributions,
                    .canonical_route_contributions_buffer_id = rsp.canonical_route_contributions_buffer_id,
                    .physical_rows = rsp.physical_rows,
                    .stage_ordinal = rsp.stage_ordinal,
                    .model_layer_index = rsp.model_layer_index,
                    .transaction = nullptr,
                };
            }
            else if (rsp.stage_ordinal == remote_return->stage_ordinal &&
                     rsp.model_layer_index == remote_return->model_layer_index)
            {
                remote_return->lanes.push_back(rsp.lane);
            }
            else
            {
                return false;
            }
        }
    }
    members.push_back(ordered_reduce_name);
    member_set.insert(ordered_reduce_name);

    // Optional direct downstream SharedExpertGateStage consumer (when directly fed by ordered_reduce with no collective in between).
    std::optional<SharedExpertGateStage::Params> fused_shared_gate;
    std::string terminal_name = ordered_reduce_name;
    const std::string *gate_candidate = nullptr;
    for (const auto &name : order)
    {
        const auto *n = graph.getNode(name);
        if (!n || n->device != dev || !depends(*n, ordered_reduce_name) || !waveAbsorbable(n)) continue;
        if (const auto *g = dynamic_cast<const SharedExpertGateStage *>(n->stage.get()))
        {
            const auto &gp = g->declaration();
            if ((gp.execution_role == SharedExpertGateStage::ExecutionRole::ReplicatedOwner ||
                 gp.execution_role == SharedExpertGateStage::ExecutionRole::RootOwner) &&
                gp.routed_residual == rp.output &&
                gp.seq_len == rp.seq_len && gp.d_model == rp.d_model &&
                gp.input != nullptr && gp.shared_output != nullptr &&
                gp.combined_output != nullptr && gp.gate_inp != nullptr &&
                gp.gate_inp->native_type() == TensorType::FP32)
            {
                if (gate_candidate) { gate_candidate = nullptr; break; }
                gate_candidate = &name;
            }
        }
    }
    bool fuse_mapped_dense_broadcast = false;
    bool dense_pub_fp16 = false;
    // Closed-region convexity check: adding a single downstream sink node `candidate`
    // to convex region `region` creates a cycle iff some non-member dependency `dep`
    // of `candidate` is reachable from any node in `region` (e.g., an intervening
    // `shared_expert_reduce_to_overlay_root` collective between `ordered_reduce` and
    // `shared_expert_gate`).
    auto preservesClosedRegionConvexity = [&](const ComputeNode &candidate,
                                              const std::vector<std::string> &region,
                                              const std::unordered_set<std::string> &region_set) -> bool {
        for (const auto &dep : candidate.dependencies)
        {
            if (region_set.contains(dep))
                continue;
            for (const auto &m : region)
            {
                if (graph.hasPath(m, dep))
                    return false;
            }
        }
        return true;
    };
    if (gate_candidate)
    {
        const auto *g_node = graph.getNode(*gate_candidate);
        if (g_node && preservesClosedRegionConvexity(*g_node, members, member_set))
        {
            const auto *g_stage = dynamic_cast<const SharedExpertGateStage *>(g_node->stage.get());
            fused_shared_gate = g_stage->declaration();
            members.push_back(*gate_candidate);
            member_set.insert(*gate_candidate);
            terminal_name = *gate_candidate;

            // Also absorb RootOwner mapped dense combined broadcast right into ReturnFoldGate (0 extra kernels!).
            const std::string candidate_bcast = layer_prefix + "moe_overlay_combined_broadcast";
            if (const auto *b_node = graph.getNode(candidate_bcast))
            {
                const auto *b_stage = dynamic_cast<const TPLocalRootedCollectiveStage *>(b_node->stage.get());
                if (b_stage && b_node->device == dev && waveAbsorbable(b_node) &&
                    depends(*b_node, *gate_candidate) &&
                    preservesClosedRegionConvexity(*b_node, members, member_set))
                {
                    const auto &bp = b_stage->params();
                    if (bp.mapped_dense_publication_exchange != nullptr &&
                        bp.mapped_dense_publication_exchange == rp.node_local_route_exchange &&
                        bp.sideband_workspace_bindings.empty() &&
                        bp.operation == TPLocalRootedCollectiveOperation::Broadcast &&
                        bp.participant_device_index == bp.root_device_index &&
                        bp.dtype == CollectiveDataType::FLOAT32 &&
                        bp.tensor == fused_shared_gate->combined_output &&
                        bp.count == static_cast<std::size_t>(rp.seq_len) * static_cast<std::size_t>(rp.d_model))
                    {
                        fuse_mapped_dense_broadcast = true;
                        const std::string requested_precision =
                            bp.precision.empty() ? debugEnv().allreduce_precision : bp.precision;
                        dense_pub_fp16 =
                            (rp.seq_len > 16) &&
                            ((rp.d_model & 7) == 0) &&
                            fp32SumUsesFP16Transport(
                                requested_precision,
                                bp.count,
                                bp.tensor->cols(),
                                debugEnv().allreduce_fp16_min_elements);
                        members.push_back(candidate_bcast);
                        member_set.insert(candidate_bcast);
                        terminal_name = candidate_bcast;
                    }
                }
            }
        }
    }

    ROCmMappedOverlayReturnFoldGateDeclaration decl{
        .reduce = rp,
        .remote_return = remote_return,
        .canonical_tickets = std::move(canonical_tickets),
        .shared_gate = fused_shared_gate,
        .fuse_mapped_dense_broadcast = fuse_mapped_dense_broadcast,
        .dense_pub_fp16 = dense_pub_fp16,
        .terminal_name = terminal_name,
    };

    const std::string device_label = dev.toString();
    try
    {
        auto replacement = std::make_unique<ROCmMappedOverlayReturnFoldGateStage>(std::move(decl));
        if (members.size() == 1u)
        {
            reduce_node->stage = std::move(replacement);
        }
        else
        {
            GraphComposer composer(graph);
            std::vector<GraphNodeRef> member_refs;
            member_refs.reserve(members.size());
            for (const auto &name : members)
                member_refs.push_back(composer.ref(name));
            (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                .members = std::move(member_refs),
                .terminal = composer.ref(terminal_name),
                .replacement = std::move(replacement),
                .capture_policy = capture_policy,
            });
        }
    }
    catch (const std::exception &e)
    {
        LOG_WARN("[lowerROCmMappedOverlayReturnFoldGate] RootOwner lower failed on "
                 << device_label << " (" << terminal_name << "): " << e.what());
        return false;
    }

    PerfStatsCollector::addCounter("forward_graph",
        "qfn_rocm_mapped_overlay_return_fold_gate_lowered", 1.0,
        "setup", device_label,
        {{"terminal", terminal_name},
         {"members", std::to_string(members.size())},
         {"fused_shared_gate", fused_shared_gate.has_value() ? "1" : "0"}});
    return true;
#else
    (void)graph; (void)layer_prefix;
    return false;
#endif
}

namespace
{
#ifdef HAVE_CUDA
bool lowerCUDAIntermediateShardHCFFNImpl(
    ComputeGraph &graph, const std::string &previous_write_node, bool prefill)
{
    auto reject = [&](const char *reason) -> bool {
        LOG_DEBUG("[lowerCUDAHCFFN] reject prefill=" << prefill << " boundary=" << previous_write_node << " reason=" << reason);
        return false;
    };
    using HC = Qwen4ExpPrimitiveStage;
    const auto *boundary = graph.getNode(previous_write_node);
    const auto *boundary_prim = boundary ? dynamic_cast<const HC *>(boundary->stage.get()) : nullptr;
    if (!boundary || !boundary->device.is_cuda() || !boundary_prim ||
        !std::holds_alternative<HC::ResidualWrite>(boundary_prim->getParams().operation))
        return reject("boundary_not_hc_write");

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
            if (norm_node) return false;
            norm_node = node;
        }
        if (norm_node && depends(*node, norm_node->name) && std::holds_alternative<HC::ResidualRead>(prim->getParams().operation))
        {
            if (read_node) return false;
            read_node = node;
        }
    }
    if (!norm_node || !read_node) return reject("missing_norm_or_read");

    const auto &mixed = std::get<HC::ResidualRead>(static_cast<const HC &>(*read_node->stage).getParams().operation).output;
    if (mixed.byteOffset != 0) return reject("mixed_byte_offset");

    const MoERoutingStage *router_stage = nullptr;
    const SharedExpertFFNStage *shared_stage = nullptr;
    std::string router_name, shared_name;
    for (const auto &name : order)
    {
        const auto &node = *graph.getNode(name);
        if (node.device != read_node->device || !depends(node, read_node->name)) continue;
        if (const auto *s = dynamic_cast<const MoERoutingStage *>(node.stage.get());
            s && s->declaration().input == mixed.tensor)
        {
            if (router_stage) return false;
            router_stage = s;
            router_name = name;
        }
        if (const auto *s = dynamic_cast<const SharedExpertFFNStage *>(node.stage.get());
            s && s->declaration().input == mixed.tensor)
        {
            if (shared_stage) return false;
            shared_stage = s;
            shared_name = name;
        }
    }
    if (!router_stage || !shared_stage) return reject("missing_router_or_shared");

    std::shared_ptr<Binding> binding;
    std::optional<SingleGPULocalMoEFFNMatch> single_gpu;
    std::string compute_name, fold_name, gate_name;
    const SharedExpertGateStage *gate_stage = nullptr;
    for (const auto &name : order)
    {
        const auto &node = *graph.getNode(name);
        if (node.device != read_node->device) continue;
        if (const auto *s = dynamic_cast<const Stage *>(node.stage.get()))
        {
            const bool phase_ok = prefill
                ? (s->binding()->params.row_mode == MoEIntermediateShardRowMode::Grouped &&
                   s->binding()->params.phase == MoEOverlayServicePhaseHint::Prefill &&
                   s->binding()->params.rows > 1)
                : ((s->binding()->params.phase == MoEOverlayServicePhaseHint::Decode ||
                    s->binding()->params.phase == MoEOverlayServicePhaseHint::GroupedVerifier) &&
                   s->binding()->params.rows >= 1 &&
                   s->binding()->params.rows <= cuda_verifier_hc_ffn::kMaxVerifierRows);
            if (s->phase() == Phase::Compute &&
                s->binding()->local_result == LocalResult::FoldedPartial &&
                s->binding()->route_authority == RouteAuthority::OriginalRouter &&
                phase_ok &&
                (s->binding()->format == DeviceMoEWeightFormat::NativeQuantised ||
                 deviceMoEWeightFormatIsFloating(s->binding()->format)) &&
                s->binding()->params.router_node == router_name &&
                depends(node, router_name))
            {
                if (binding) return false;
                binding = s->binding();
                compute_name = name;
            }
            else if (binding && s->phase() == Phase::Fold &&
                     s->binding() == binding && depends(node, compute_name))
            {
                if (!fold_name.empty()) return false;
                fold_name = name;
            }
        }
        else if (!fold_name.empty())
        {
            if (const auto *g = dynamic_cast<const SharedExpertGateStage *>(node.stage.get());
                g && depends(node, fold_name) && depends(node, shared_name))
            {
                if (gate_stage) return false;
                gate_stage = g;
                gate_name = name;
            }
        }
    }
    if (!binding || compute_name.empty() || fold_name.empty() || !gate_stage || gate_name.empty())
    {
        SingleGPULocalMoEFFNMatch sg{};
        const int min_rows = prefill ? 2 : 1;
        const int max_rows = prefill ? std::numeric_limits<int>::max() : cuda_verifier_hc_ffn::kMaxVerifierRows;
        if (!discoverSingleGPULocalMoEFFN(
                graph, order, read_node->device, mixed.tensor, router_name, shared_name,
                router_stage->declaration(), shared_stage->declaration(),
                min_rows, max_rows, sg, true))
            return reject("missing_binding_compute_fold_gate");
        binding.reset();
        gate_stage = sg.gate_stage;
        gate_name = sg.gate_name;
        single_gpu = std::move(sg);
    }

    const auto &r = router_stage->declaration();
    const auto &sh = shared_stage->declaration();
    const auto &gt = gate_stage->declaration();
    const int M = binding ? binding->params.rows : single_gpu->compute.seq_len;
    const int H = binding ? static_cast<int>(binding->original.modelColumns()) : single_gpu->compute.d_model;
    const int Fr = binding ? static_cast<int>(binding->original.localIntermediateColumns()) : single_gpu->compute.expert_intermediate;
    const ITensor *hidden_in = binding ? binding->params.hidden.tensor : static_cast<const ITensor *>(single_gpu->compute.input);
    const ITensor *routed_out = binding ? binding->params.output.tensor : static_cast<const ITensor *>(single_gpu->routed_out);
    const int layer_idx = binding ? binding->layer : single_gpu->compute.layer_idx;
    if ((H % 64) != 0 || (Fr % 32) != 0 || (sh.intermediate % 32) != 0 ||
        r.num_experts <= 0 || r.num_experts > kDeviceMoEMaxExperts ||
        r.top_k <= 0 || r.top_k > kDeviceMoEMaxTopK ||
        r.owned_rows.has_value() ||
        (prefill && r.force_decode_equivalent_verifier_prefill) ||
        r.device_rebalance_route_apply ||
        !r.gate_weights ||
        (r.gate_weights->native_type() != TensorType::FP32 &&
         r.gate_weights->native_type() != TensorType::FP16 &&
         r.gate_weights->native_type() != TensorType::BF16) ||
        sh.input != hidden_in || sh.output == nullptr ||
        !sh.prepared_store || !sh.prepared_ref_gate || !sh.prepared_ref_up || !sh.prepared_ref_down ||
        gt.execution_role != SharedExpertGateStage::ExecutionRole::ReplicatedOwner ||
        gt.input != hidden_in || gt.shared_output != sh.output ||
        gt.routed_residual != routed_out || !gt.combined_output || !gt.gate_inp ||
        gt.gate_inp->native_type() != TensorType::FP32)
        return reject("params_mismatch");

    Qwen4ExpFullNativeHCRegion region;
    try
    {
        region = Qwen4ExpHyperconnectionBuilder::describeFullNativeReadRegion(
            graph, previous_write_node, read_node->name, Qwen4ExpHCInjectionOwnership::DiscoverInRegion,
            prefill ? Qwen4ExpProjectionArithmetic::Ordinary
                    : Qwen4ExpProjectionArithmetic::DecodeEquivalentVerifier);
    }
    catch (const std::exception &e)
    {
        return reject(e.what());
    }

    const auto *down_node = graph.getNode(region.down);
    const auto *up_node = graph.getNode(region.up);
    if (!down_node || !up_node) return false;
    const auto *norm_prim = dynamic_cast<const HC *>(norm_node->stage.get());
    const auto *read_prim = dynamic_cast<const HC *>(read_node->stage.get());
    const auto *down_stage = dynamic_cast<const GEMMStage *>(down_node->stage.get());
    const auto *up_stage = dynamic_cast<const GEMMStage *>(up_node->stage.get());
    if (!norm_prim || !read_prim || !down_stage || !up_stage) return false;
    const auto *norm_op = std::get_if<HC::BranchRMSNorm>(&norm_prim->getParams().operation);
    const auto *read_op = std::get_if<HC::ResidualRead>(&read_prim->getParams().operation);
    const auto *prev_write_op = std::get_if<HC::ResidualWrite>(&boundary_prim->getParams().operation);
    if (!norm_op || !read_op || !prev_write_op) return false;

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

    auto checkEngine = [&](PreparedWeightStore *store, const std::optional<PreparedWeightRef> &ref,
                           int n, int k, bool allow_floating) -> bool {
        if (!store || !ref) return false;
        cuda_prefill_hc_ffn::PrefillMatrixOperand tmp{};
        return exportCUDAPrefillHCFFNMatrixOperand(store->gemmKernel(*ref), n, k, allow_floating, tmp);
    };
    if (!checkEngine(dp.prepared_store, dp.prepared_ref, dp.n, 4 * H, true) ||
        !checkEngine(up.prepared_store, up.prepared_ref, 4 * H, dp.n, true) ||
        !checkEngine(sh.prepared_store, sh.prepared_ref_gate, sh.intermediate, H, true) ||
        !checkEngine(sh.prepared_store, sh.prepared_ref_up, sh.intermediate, H, true) ||
        !checkEngine(sh.prepared_store, sh.prepared_ref_down, H, sh.intermediate, true))
        return reject("check_engine_failed");

    std::optional<GEMMStage::Params> inj_params;
    if (!region.injection.empty() && region.injection != graph.terminalNode())
    {
        const auto *inj_node = graph.getNode(region.injection);
        const auto *inj_stage = inj_node ? dynamic_cast<const GEMMStage *>(inj_node->stage.get()) : nullptr;
        if (inj_stage)
        {
            const auto &ip = inj_stage->getParams();
            if (ip.device_id == read_node->device && ip.m == M && ip.n == 4 && ip.k == 4 * H &&
                ip.A == norm_op->output.tensor && ip.C && ip.c_buffer_id &&
                !ip.bias && !ip.bias_tensor && ip.alpha == 1.0f && ip.beta == 0.0f &&
                checkEngine(ip.prepared_store, ip.prepared_ref, 4, 4 * H, true))
            {
                inj_params = ip;
            }
            else
            {
                region.injection.clear();
            }
        }
        else
        {
            region.injection.clear();
        }
    }
    else
    {
        region.injection.clear();
    }

    CUDAPrefillHCFFNDeclaration decl{
        .binding = binding,
        .router = r,
        .shared = sh,
        .gate = gt,
        .hc_rows = norm_prim->getParams().rows,
        .hc_eps = norm_op->epsilon,
        .low_rank = dp.n,
        .prev_write = *prev_write_op,
        .branch_norm = *norm_op,
        .injection = inj_params,
        .hc_down = dp,
        .hc_activation = std::move(hc_act_op),
        .hc_up = up,
        .read = *read_op,
        .terminal_name = gate_name,
        .single_gpu_compute = single_gpu ? std::optional<MoEExpertComputeStage::Params>(single_gpu->compute) : std::nullopt,
        .single_gpu_routed_out = single_gpu ? single_gpu->routed_out : nullptr,
        .single_gpu_routed_out_buffer_id = single_gpu ? single_gpu->routed_out_buffer_id : BufferId::MOE_COMBINED_OUTPUT,
        .single_gpu_routed_floating = single_gpu ? single_gpu->has_floating_experts : false,
    };

    std::vector<std::string> member_names{
        region.previous_write, region.branch_norm, region.down};
    if (!region.activation.empty())
        member_names.push_back(region.activation);
    member_names.push_back(region.up);
    member_names.push_back(region.read);
    member_names.push_back(router_name);
    member_names.push_back(shared_name);
    if (binding)
    {
        member_names.push_back(compute_name);
        member_names.push_back(fold_name);
        member_names.push_back(gate_name);
    }
    else
    {
        member_names.push_back(single_gpu->compute_name);
        if (!single_gpu->reduce_name.empty())
            member_names.push_back(single_gpu->reduce_name);
        member_names.push_back(gate_name);
    }
    if (!region.injection.empty())
        member_names.push_back(region.injection);

    GraphComposer composer(graph);
    std::vector<GraphNodeRef> member_refs;
    member_refs.reserve(member_names.size());
    for (const auto &name : member_names)
        member_refs.push_back(composer.ref(name));

    const std::string device_label = read_node->device.toString();
    try
    {
        std::unique_ptr<IComputeStage> replacement;
        if (prefill)
            replacement = std::make_unique<CUDARetainedPrefillHCFFNStage>(std::move(decl));
        else
            replacement = std::make_unique<CUDARetainedGroupedVerifierHCFFNStage>(std::move(decl));
        (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
            .members = std::move(member_refs),
            .terminal = composer.ref(gate_name),
            .replacement = std::move(replacement),
            .capture_policy = LocalRegionCapturePolicy::Unannotated,
        });
    }
    catch (const std::exception &e)
    {
        return reject(e.what());
    }

    PerfStatsCollector::addCounter("forward_graph",
        prefill ? "qfn_cuda_retained_prefill_hc_ffn_lowered" : "qfn_cuda_grouped_verifier_hc_ffn_lowered", 1.0,
        "setup", device_label,
        {{"layer", std::to_string(layer_idx)},
         {"rows", std::to_string(M)},
         {"terminal", gate_name}});
    return true;
}

enum class ReturnRegion { DeviceTimeline, TicketCohort };

bool lowerCUDAMappedOverlayReturnFoldGateImpl(
    ComputeGraph &graph, const std::string &layer_prefix, ReturnRegion region = ReturnRegion::DeviceTimeline,
    const DeviceRowRange &cohort_rows = DeviceRowRange::fullyActive(1))
{
    const bool cohort = region == ReturnRegion::TicketCohort;
    auto reject = [&](const char *reason) -> bool {
        if (cohort)
            throw std::logic_error(layer_prefix + "mapped cohort return contraction failed: " + reason);
        LOG_DEBUG("[lowerCUDAMappedOverlayReturnFoldGate] reject prefix=" << layer_prefix << " reason=" << reason);
        return false;
    };
    // Counted prefill has a control node that can await the CPU, so its tickets join the transfer launch.
    // Fixed decode and verifier widths have none: their ticket ingress stays an outside dependency.
    const bool inline_tickets = !cohort || cohort_rows.countOwner();
    // A ticket cohort needs an envelope that owns its heterogeneous boundary. On the device timeline the
    // envelope no longer decides: every candidate member is admitted or left outside by its own contracts.
    if (cohort && !ownsHeterogeneousTicketBoundary(graph.nativeCaptureEnvelope()))
        return reject("heterogeneous_ticket_envelope");
    const auto waveAbsorbable = [cohort](const ComputeNode *n) -> bool {
        if (!n)
            return false;
        // The members of a cohort lie behind the host-service boundary that its envelope owns.
        // Their ticket contracts are part of that boundary and do not exclude them.
        if (cohort)
            return true;
        if (n->heterogeneous_ticket_unit_contract)
            return false;
        if (!n->graph_capture_wave)
            return true;
        return n->graph_capture_wave->participation == GraphCaptureWaveParticipation::Active;
    };

    auto parseLayerIdx = [](const std::string &prefix) -> int {
        if (prefix.rfind("layer", 0) == 0 && prefix.size() > 6 && prefix.back() == '_')
        {
            try
            {
                return std::stoi(prefix.substr(5, prefix.size() - 6));
            }
            catch (...) {}
        }
        return -1;
    };
    const auto depends = [](const ComputeNode &node, const std::string &producer) {
        return std::find(node.dependencies.begin(), node.dependencies.end(), producer) != node.dependencies.end();
    };

    const std::string ordered_name = layer_prefix + "moe_overlay_continuation_routes_ordered_reduce";
    auto *ordered_node = graph.getNode(ordered_name);
    const auto *ordered_stage = ordered_node
        ? dynamic_cast<const MoECanonicalRouteReduceStage *>(ordered_node->stage.get())
        : nullptr;
    if (!ordered_node || !ordered_node->device.is_cuda() || !ordered_stage ||
        ordered_stage->params().reduction_role != MoECanonicalRouteReductionRole::RootOwner)
    {
        if (cohort) return reject("missing_cohort_root");
        const bool can_lower_peer_pub =
            ordered_node && ordered_node->device.is_cuda() && ordered_stage &&
            ordered_stage->params().reduction_role == MoECanonicalRouteReductionRole::NonRootParticipant &&
            ordered_stage->params().node_local_route_exchange != nullptr &&
            ordered_stage->params().canonical_route_contributions != nullptr &&
            ordered_stage->params().canonical_route_layout ==
                MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots &&
            waveAbsorbable(ordered_node);

        const std::string bcast_name = layer_prefix + "moe_overlay_combined_broadcast";
        const std::string gate_name = layer_prefix + "shared_expert_gate";
        const auto *b_node = graph.getNode(bcast_name);
        const auto *g_node = graph.getNode(gate_name);
        const auto *b_stage = b_node
            ? dynamic_cast<const TPLocalRootedCollectiveStage *>(b_node->stage.get())
            : nullptr;
        const auto *g_stage = g_node
            ? dynamic_cast<const SharedExpertGateStage *>(g_node->stage.get())
            : nullptr;
        const bool can_lower_peer_recv =
            b_node && b_node->device.is_cuda() && waveAbsorbable(b_node) &&
            b_stage && g_node && g_node->device == b_node->device && g_stage &&
            waveAbsorbable(g_node) && depends(*b_node, gate_name) &&
            b_stage->params().direct_p2p_overlapped_exchange != nullptr &&
            b_stage->params().mapped_dense_publication_exchange == nullptr &&
            b_stage->params().sideband_workspace_bindings.empty() &&
            b_stage->params().operation == TPLocalRootedCollectiveOperation::Broadcast &&
            b_stage->params().participant_device_index != b_stage->params().root_device_index &&
            b_stage->params().dtype == CollectiveDataType::FLOAT32 &&
            b_stage->params().tensor != nullptr &&
            b_stage->params().tensor->native_type() == TensorType::FP32 &&
            b_stage->params().tensor_buffer_id.has_value() &&
            g_stage->declaration().execution_role == SharedExpertGateStage::ExecutionRole::NonRootObserver &&
            g_stage->declaration().seq_len > 0 && g_stage->declaration().d_model > 0 &&
            static_cast<std::size_t>(g_stage->declaration().seq_len) *
                static_cast<std::size_t>(g_stage->declaration().d_model) == b_stage->params().count;

        if (can_lower_peer_recv)
        {
            const auto &bp = b_stage->params();
            const auto &gp = g_stage->declaration();
            const DeviceId peer_dev = b_node->device;
            const int peer_layer_idx = parseLayerIdx(layer_prefix);
            const bool fuse_pub_into_recv =
                can_lower_peer_pub && ordered_node->device == peer_dev &&
                (depends(*g_node, ordered_name) || depends(*b_node, ordered_name));

            GraphComposer composer(graph);
            bool fused_ok = false;
            if (fuse_pub_into_recv)
            {
                CUDAMappedOverlayPeerReceiveCombinedDeclaration pdecl{
                    .device = peer_dev,
                    .layer_idx = peer_layer_idx,
                    .row_capacity = gp.seq_len,
                    .d_model = gp.d_model,
                    .live_rows = gp.active_row_count_device,
                    .combined_output = bp.tensor,
                    .combined_output_buffer_id = *bp.tensor_buffer_id,
                    .exchange = bp.direct_p2p_overlapped_exchange,
                    .use_fp16 = b_stage->usesFP16BroadcastTransport(),
                    .peer_publish = ordered_stage->params(),
                    .terminal_name = bcast_name,
                };
                try
                {
                    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                        .members = {composer.ref(ordered_name), composer.ref(gate_name), composer.ref(bcast_name)},
                        .terminal = composer.ref(bcast_name),
                        .replacement = std::make_unique<CUDAMappedOverlayPeerReceiveCombinedStage>(std::move(pdecl)),
                        .capture_policy = graph.defaultLocalRegionCapturePolicy(),
                    });
                    fused_ok = true;
                }
                catch (const std::exception &e)
                {
                    LOG_DEBUG("[lowerCUDAMappedOverlayReturnFoldGate] fused peer pub+recv failed: " << e.what());
                }
            }
            if (fused_ok)
            {
                PerfStatsCollector::addCounter("forward_graph",
                    "qfn_cuda_mapped_overlay_peer_publish_and_receive_lowered", 1.0,
                    "setup", peer_dev.toString(),
                    {{"prefix", layer_prefix},
                     {"rows", std::to_string(gp.seq_len)},
                     {"terminal", bcast_name}});
                return true;
            }
            if (can_lower_peer_pub)
            {
                try
                {
                    ordered_node->stage = std::make_unique<CUDAMappedOverlayPeerPublishStage>(
                        ordered_stage->params(), ordered_name);
                    PerfStatsCollector::addCounter("forward_graph",
                        "qfn_cuda_mapped_overlay_peer_publish_lowered", 1.0,
                        "setup", ordered_node->device.toString(),
                        {{"prefix", layer_prefix}, {"node", ordered_name}});
                }
                catch (const std::exception &e)
                {
                    LOG_DEBUG("[lowerCUDAMappedOverlayReturnFoldGate] peer publish lower failed: " << e.what());
                }
            }
            CUDAMappedOverlayPeerReceiveCombinedDeclaration pdecl{
                .device = peer_dev,
                .layer_idx = peer_layer_idx,
                .row_capacity = gp.seq_len,
                .d_model = gp.d_model,
                .live_rows = gp.active_row_count_device,
                .combined_output = bp.tensor,
                .combined_output_buffer_id = *bp.tensor_buffer_id,
                .exchange = bp.direct_p2p_overlapped_exchange,
                .use_fp16 = b_stage->usesFP16BroadcastTransport(),
                .terminal_name = bcast_name,
            };
            try
            {
                (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
                    .members = {composer.ref(gate_name), composer.ref(bcast_name)},
                    .terminal = composer.ref(bcast_name),
                    .replacement = std::make_unique<CUDAMappedOverlayPeerReceiveCombinedStage>(std::move(pdecl)),
                    .capture_policy = graph.defaultLocalRegionCapturePolicy(),
                });
            }
            catch (const std::exception &e)
            {
                return reject(e.what());
            }
            PerfStatsCollector::addCounter("forward_graph",
                "qfn_cuda_mapped_overlay_peer_receive_combined_lowered", 1.0,
                "setup", peer_dev.toString(),
                {{"prefix", layer_prefix},
                 {"rows", std::to_string(gp.seq_len)},
                 {"terminal", bcast_name}});
            return true;
        }
        if (can_lower_peer_pub)
        {
            const DeviceId peer_dev = ordered_node->device;
            try
            {
                ordered_node->stage = std::make_unique<CUDAMappedOverlayPeerPublishStage>(
                    ordered_stage->params(), ordered_name);
                PerfStatsCollector::addCounter("forward_graph",
                    "qfn_cuda_mapped_overlay_peer_publish_lowered", 1.0,
                    "setup", peer_dev.toString(),
                    {{"prefix", layer_prefix}, {"node", ordered_name}});
                return true;
            }
            catch (const std::exception &e)
            {
                LOG_DEBUG("[lowerCUDAMappedOverlayReturnFoldGate] peer publish lower failed: " << e.what());
            }
        }
        return reject("missing_ordered_reduce");
    }

    // Copy before contraction: the old reduction stage is destroyed at replacement.
    const auto rr = ordered_stage->params();
    if (cohort && (!rr.node_local_route_exchange || !rr.output || rr.gated_shared_residual ||
        rr.node_local_route_ownership != MoENodeLocalRouteOwnership::ContinuationCohort ||
        rr.external_route_source != MoEExternalCanonicalRouteSource::RootCanonicalRouteBank ||
        rr.node_local_route_precision != MoENodeLocalRoutePayloadPrecision::FP32 ||
        rr.node_local_sparse_phase != MoENodeLocalSparsePhase::Complete ||
        !rr.runtime_route_weights.weights || rr.node_local_shared_expert_output))
        return reject("expected_complete_raw_cohort");
    if (rr.canonical_route_layout != MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots ||
        !rr.canonical_route_contributions || rr.seq_len <= 0 || rr.top_k <= 0 || rr.d_model <= 0)
        return reject("ordered_reduce_not_root_dense");

    const DeviceId dev = ordered_node->device;
    if (!waveAbsorbable(ordered_node))
        return reject("ordered_reduce_not_wave_absorbable");
    const auto order = graph.getExecutionOrder();

    std::vector<std::string> upstream_members;
    std::optional<CUDAMappedOverlayAbsorbedReturnLanes> absorbed_return;
    bool saw_return_batch = false;
    std::unordered_set<std::string> single_return_names;
    std::vector<MoEOverlayTicketConsumeStage::Params> canonical_tickets;

    // Walk direct upstream Region-2 ingress chain (`stage_sparse`, `return_consume[_batch]`, `canonical_ticket_consume_*`).
    std::unordered_set<std::string> visited;
    std::vector<std::string> worklist(ordered_node->dependencies.begin(), ordered_node->dependencies.end());
    while (!worklist.empty())
    {
        const std::string cur = std::move(worklist.back());
        worklist.pop_back();
        if (!visited.insert(cur).second) continue;
        const auto *n = graph.getNode(cur);
        if (!n || n->device != dev || !waveAbsorbable(n)) continue;
        if (cur.rfind(layer_prefix, 0u) != 0u) continue;

        if (const auto *ss = dynamic_cast<const MoECanonicalRouteReduceStage *>(n->stage.get()))
        {
            if (ss->params().node_local_sparse_phase == MoENodeLocalSparsePhase::StageOnly &&
                ss->params().canonical_route_contributions == rr.canonical_route_contributions)
            {
                upstream_members.push_back(cur);
                for (const auto &d : n->dependencies) worklist.push_back(d);
            }
        }
        else if (const auto *rb = dynamic_cast<const MoEOverlayActivationReturnConsumeBatchStage *>(n->stage.get()))
        {
            const auto &rbp = rb->getParams();
            if (!absorbed_return && single_return_names.empty() && rbp.transaction != nullptr &&
                !rbp.transaction->lanes().empty() &&
                rbp.canonical_route_contributions == rr.canonical_route_contributions &&
                rbp.transaction->physicalRows() == rr.seq_len)
            {
                absorbed_return = CUDAMappedOverlayAbsorbedReturnLanes{
                    .lanes = rbp.transaction->lanes(),
                    .canonical_route_contributions = rbp.canonical_route_contributions,
                    .canonical_route_contributions_buffer_id = rbp.canonical_route_contributions_buffer_id,
                    .physical_rows = rbp.transaction->physicalRows(),
                    .stage_ordinal = rbp.transaction->stageOrdinal(),
                    .model_layer_index = rbp.transaction->modelLayerIndex(),
                };
                saw_return_batch = true;
                upstream_members.push_back(cur);
                for (const auto &d : n->dependencies) worklist.push_back(d);
            }
        }
        else if (const auto *rs = dynamic_cast<const MoEOverlayActivationReturnConsumeStage *>(n->stage.get()))
        {
            const auto &rsp = rs->getParams();
            if (!saw_return_batch && rsp.lane.valid() &&
                rsp.physical_rows == rr.seq_len &&
                rsp.canonical_route_contributions == rr.canonical_route_contributions)
            {
                single_return_names.insert(cur);
                upstream_members.push_back(cur);
                for (const auto &d : n->dependencies) worklist.push_back(d);
            }
        }
        else if (const auto *tc = dynamic_cast<const MoEOverlayTicketConsumeStage *>(n->stage.get()))
        {
            if (inline_tickets && tc->params().canonical_route_ticket_storage != nullptr &&
                canonical_tickets.size() < cuda_return_fold_gate::kMaxInlineCanonicalTickets &&
                (!tc->params().output || tc->params().output == rr.canonical_route_contributions))
            {
                canonical_tickets.push_back(tc->params());
                upstream_members.push_back(cur);
                for (const auto &d : n->dependencies) worklist.push_back(d);
            }
            else if (cohort && inline_tickets)
                return reject("unabsorbed_cohort_ticket"); // Left outside it would add three kernels per layer.
        }
    }

    // Reorder absorbed upstream members in topological order.
    std::unordered_set<std::string> upstream_set(upstream_members.begin(), upstream_members.end());
    upstream_members.clear();
    for (const auto &name : order)
    {
        if (!upstream_set.contains(name))
            continue;
        upstream_members.push_back(name);
        if (single_return_names.contains(name))
        {
            const auto *rs = dynamic_cast<const MoEOverlayActivationReturnConsumeStage *>(
                graph.getNode(name)->stage.get());
            const auto &rsp = rs->getParams();
            if (!absorbed_return)
            {
                absorbed_return = CUDAMappedOverlayAbsorbedReturnLanes{
                    .lanes = {rsp.lane},
                    .canonical_route_contributions = rsp.canonical_route_contributions,
                    .canonical_route_contributions_buffer_id = rsp.canonical_route_contributions_buffer_id,
                    .physical_rows = rsp.physical_rows,
                    .stage_ordinal = rsp.stage_ordinal,
                    .model_layer_index = rsp.model_layer_index,
                };
            }
            else if (rsp.stage_ordinal == absorbed_return->stage_ordinal &&
                     rsp.model_layer_index == absorbed_return->model_layer_index &&
                     rsp.canonical_route_contributions_buffer_id ==
                         absorbed_return->canonical_route_contributions_buffer_id)
            {
                absorbed_return->lanes.push_back(rsp.lane);
            }
            else
            {
                return reject("return_single_chain_mismatch");
            }
        }
    }

    const SharedExpertGateStage *gate_stage = nullptr;
    const SharedExpertGateStage *peeked_gate_stage = nullptr;
    std::string gate_name;
    const std::string candidate_gate = layer_prefix + "shared_expert_gate";
    if (const auto *g_node = graph.getNode(candidate_gate))
    {
        const auto *g = dynamic_cast<const SharedExpertGateStage *>(g_node->stage.get());
        if (g && g_node->device == dev)
            peeked_gate_stage = g;
        if (g && g_node->device == dev && depends(*g_node, ordered_name) &&
            g->declaration().execution_role == SharedExpertGateStage::ExecutionRole::RootOwner &&
            g->declaration().routed_residual == rr.output &&
            g->declaration().input != nullptr &&
            g->declaration().shared_output != nullptr &&
            g->declaration().combined_output != nullptr &&
            g->declaration().gate_inp != nullptr &&
            g->declaration().gate_inp->native_type() == TensorType::FP32 &&
            g->declaration().seq_len == rr.seq_len &&
            g->declaration().d_model == rr.d_model)
        {
            gate_stage = g;
            gate_name = candidate_gate;
        }
    }

    // The remote return materialization and the ordered peer reduction share a
    // cooperative transfer launch behind the original host-service boundary.
    // In counted prefill that launch also materializes the local CPU rows.
    if (cohort && (!absorbed_return || absorbed_return->lanes.empty() ||
        graph.getNode(layer_prefix + "moe_overlay_continuation_routes_stage_sparse") ||
        peeked_gate_stage || absorbed_return->model_layer_index != parseLayerIdx(layer_prefix)))
        return reject("expected_ungated_post_ticket_return");

    if (rr.node_local_shared_expert_output != nullptr &&
        (!gate_stage || rr.node_local_shared_expert_output != gate_stage->declaration().shared_output))
        return reject("fused_peer_shared_reduce_requires_matching_shared_gate");

    std::optional<CUDAMappedOverlayDirectP2PBroadcast> direct_p2p_broadcast;
    std::string bcast_name;
    if (gate_stage != nullptr)
    {
        const std::string candidate_bcast = layer_prefix + "moe_overlay_combined_broadcast";
        if (const auto *b_node = graph.getNode(candidate_bcast))
        {
            const auto *b_stage = dynamic_cast<const TPLocalRootedCollectiveStage *>(b_node->stage.get());
            if (b_stage && b_node->device == dev && waveAbsorbable(b_node) &&
                depends(*b_node, gate_name))
            {
                const auto &bp = b_stage->params();
                if (bp.direct_p2p_overlapped_exchange != nullptr &&
                    bp.mapped_dense_publication_exchange == nullptr &&
                    bp.sideband_workspace_bindings.empty() &&
                    bp.operation == TPLocalRootedCollectiveOperation::Broadcast &&
                    bp.participant_device_index == bp.root_device_index &&
                    bp.dtype == CollectiveDataType::FLOAT32 &&
                    bp.tensor == gate_stage->declaration().combined_output &&
                    bp.count == static_cast<std::size_t>(rr.seq_len) * static_cast<std::size_t>(rr.d_model))
                {
                    direct_p2p_broadcast = CUDAMappedOverlayDirectP2PBroadcast{
                        .exchange = bp.direct_p2p_overlapped_exchange,
                        .use_fp16 = b_stage->usesFP16BroadcastTransport(),
                    };
                    bcast_name = candidate_bcast;
                }
            }
        }
    }

    std::vector<std::string> member_names = std::move(upstream_members);
    member_names.push_back(ordered_name);
    if (!gate_name.empty())
        member_names.push_back(gate_name);
    if (!bcast_name.empty())
        member_names.push_back(bcast_name);
    if (member_names.size() < 2u)
        return reject("fewer_than_two_region2_members");

    auto route_params = rr;
    route_params.node_local_sparse_phase = MoENodeLocalSparsePhase::Complete;
    route_params.node_local_sparse_shared_state.reset();
    if (cohort)
    {
        // The paired rooted publication, not this transport, owns the factors
        // and the logical dense edge. Only the original slot bank is writable.
        // Without a device count every captured row is live: one decode row, or one fixed verifier width.
        if (cohort_rows.physicalRows() != rr.seq_len) return reject("cohort_row_extent_mismatch");
        route_params.output = nullptr;
        route_params.runtime_route_weights = {};
        route_params.routing_weights = nullptr;
    }

    int layer_idx = -1;
    if (absorbed_return)
        layer_idx = absorbed_return->model_layer_index;
    if (layer_idx < 0)
        layer_idx = parseLayerIdx(layer_prefix);

    const std::int32_t *live_rows = gate_stage
        ? gate_stage->declaration().active_row_count_device
        : (peeked_gate_stage ? peeked_gate_stage->declaration().active_row_count_device : nullptr);

    const std::string terminal_name = !bcast_name.empty()
        ? bcast_name
        : (!gate_name.empty() ? gate_name : ordered_name);
    CUDAMappedOverlayReturnFoldGateDeclaration decl{
        .device = dev,
        .layer_idx = layer_idx,
        .row_capacity = rr.seq_len,
        .top_k = rr.top_k,
        .d_model = rr.d_model,
        .live_rows = cohort ? cohort_rows.countOwner() : live_rows,
        .slot_publication = cohort,
        .return_lanes = std::move(absorbed_return),
        .canonical_tickets = std::move(canonical_tickets),
        .route_reduce = std::move(route_params),
        .shared_gate = gate_stage
            ? std::optional<SharedExpertGateStage::Params>(gate_stage->declaration())
            : std::nullopt,
        .direct_p2p_broadcast = std::move(direct_p2p_broadcast),
        .fuse_peer_shared_reduce = (rr.node_local_shared_expert_output != nullptr),
        .terminal_name = terminal_name,
    };

    GraphComposer composer(graph);
    std::vector<GraphNodeRef> member_refs;
    member_refs.reserve(member_names.size());
    for (const auto &name : member_names)
        member_refs.push_back(composer.ref(name));

    try
    {
        (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
            .members = std::move(member_refs),
            .terminal = composer.ref(terminal_name),
            .replacement = std::make_unique<CUDAMappedOverlayReturnFoldGateStage>(std::move(decl)),
            .capture_policy = graph.defaultLocalRegionCapturePolicy(),
        });
    }
    catch (const std::exception &e)
    {
        return reject(e.what());
    }

    PerfStatsCollector::addCounter("forward_graph",
        "qfn_cuda_mapped_overlay_return_fold_gate_lowered", 1.0,
        "setup", dev.toString(),
        {{"prefix", layer_prefix},
         {"rows", std::to_string(rr.seq_len)},
         {"terminal", terminal_name}});
    return true;
}

bool lowerCUDAMappedOverlayPrefillHCFFNImpl(
    ComputeGraph &graph, const std::string &previous_write_node)
{
    auto reject = [&](const char *reason) -> bool {
        LOG_DEBUG("[lowerCUDAMappedOverlayPrefillHCFFN] reject boundary=" << previous_write_node << " reason=" << reason);
        return false;
    };
    const auto waveAbsorbable = [](const ComputeNode *n) -> bool {
        if (!n || n->heterogeneous_ticket_unit_contract)
            return false;
        if (!n->graph_capture_wave)
            return true;
        return n->graph_capture_wave->participation == GraphCaptureWaveParticipation::Active;
    };

    using HC = Qwen4ExpPrimitiveStage;
    const auto *boundary = graph.getNode(previous_write_node);
    const auto *boundary_prim = boundary ? dynamic_cast<const HC *>(boundary->stage.get()) : nullptr;
    if (!boundary || !boundary->device.is_cuda() || !boundary_prim ||
        !std::holds_alternative<HC::ResidualWrite>(boundary_prim->getParams().operation))
        return reject("boundary_not_hc_write");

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
            if (norm_node) return false;
            norm_node = node;
        }
        if (norm_node && depends(*node, norm_node->name) && std::holds_alternative<HC::ResidualRead>(prim->getParams().operation))
        {
            if (read_node) return false;
            read_node = node;
        }
    }
    if (!norm_node || !read_node) return reject("missing_norm_or_read");

    const auto &mixed = std::get<HC::ResidualRead>(static_cast<const HC &>(*read_node->stage).getParams().operation).output;
    if (mixed.byteOffset != 0) return reject("mixed_byte_offset");

    const MoERoutingStage *router_stage = nullptr;
    const SharedExpertFFNStage *shared_stage = nullptr;
    std::string router_name, shared_name;
    for (const auto &name : order)
    {
        const auto &node = *graph.getNode(name);
        if (node.device != read_node->device || !depends(node, read_node->name)) continue;
        if (const auto *s = dynamic_cast<const MoERoutingStage *>(node.stage.get());
            s && s->declaration().input == mixed.tensor)
        {
            if (router_stage) return false;
            router_stage = s;
            router_name = name;
        }
        if (const auto *s = dynamic_cast<const SharedExpertFFNStage *>(node.stage.get());
            s && s->declaration().input == mixed.tensor)
        {
            if (shared_stage) return false;
            shared_stage = s;
            shared_name = name;
        }
    }
    if (!router_stage || !shared_stage) return reject("missing_router_or_shared");

    std::shared_ptr<Binding> shard_binding;
    const MoEExpertComputeStage *compute_stage = nullptr;
    std::string compute_name;
    for (const auto &name : order)
    {
        const auto &node = *graph.getNode(name);
        if (node.device != read_node->device || !depends(node, router_name)) continue;
        if (const auto *s = dynamic_cast<const Stage *>(node.stage.get()))
        {
            if (s->phase() == Phase::Compute &&
                s->binding()->local_result == LocalResult::RouteSlots &&
                s->binding()->route_authority == RouteAuthority::OriginalRouter &&
                (s->binding()->format == DeviceMoEWeightFormat::NativeQuantised ||
                 deviceMoEWeightFormatIsFloating(s->binding()->format)) &&
                s->binding()->params.row_mode == MoEIntermediateShardRowMode::Grouped &&
                s->binding()->params.phase == MoEOverlayServicePhaseHint::Prefill &&
                s->binding()->params.rows > 1 &&
                s->binding()->params.router_node == router_name)
            {
                if (shard_binding || compute_stage) return reject("multiple_compute_stages");
                shard_binding = s->binding();
                compute_name = name;
            }
        }
        else if (const auto *comp = dynamic_cast<const MoEExpertComputeStage *>(node.stage.get());
            comp && !comp->isCollectiveStage() &&
            comp->declaration().input == mixed.tensor &&
            comp->declaration().input_buffer_id == mixed.buffer &&
            comp->declaration().moe_runtime_table != nullptr &&
            comp->declaration().canonical_route_contributions != nullptr &&
            comp->declaration().canonical_route_layout == MoECanonicalRoutePublicationLayout::DenseOriginalRouteSlots &&
            (comp->declaration().weight_descriptor_source == MoEDecodeDescriptorSource::RuntimePlacementTable ||
             comp->declaration().weight_descriptor_source == MoEDecodeDescriptorSource::StaticDescriptorTable))
        {
            if (shard_binding || compute_stage) return reject("multiple_compute_stages");
            compute_stage = comp;
            compute_name = name;
        }
    }
    if (!shard_binding && !compute_stage) return reject("missing_overlay_compute");

    const auto &r = router_stage->declaration();
    const auto &sh = shared_stage->declaration();
    const int seq_len = shard_binding ? shard_binding->params.rows : compute_stage->declaration().seq_len;
    const int layer_idx = shard_binding ? shard_binding->layer : compute_stage->declaration().layer_idx;
    const int H = shard_binding
        ? static_cast<int>(shard_binding->original.modelColumns())
        : compute_stage->declaration().d_model;
    const int Fr = shard_binding
        ? static_cast<int>(shard_binding->original.localIntermediateColumns())
        : compute_stage->declaration().expert_intermediate;
    const int comp_top_k = shard_binding ? shard_binding->params.top_k : compute_stage->declaration().top_k;
    const TensorBase *comp_input = shard_binding
        ? dynamic_cast<const TensorBase *>(shard_binding->params.hidden.tensor)
        : compute_stage->declaration().input;
    const TensorBase *comp_partials = shard_binding
        ? dynamic_cast<const TensorBase *>(shard_binding->params.route_partials.tensor)
        : compute_stage->declaration().canonical_route_contributions;
    if (seq_len <= 0 || layer_idx < 0 || !comp_input || !comp_partials ||
        (H % 64) != 0 || Fr <= 0 || (Fr % 32) != 0 ||
        sh.intermediate <= 0 || (sh.intermediate % 32) != 0 ||
        r.num_experts <= 0 || r.num_experts > kDeviceMoEMaxExperts ||
        r.top_k <= 0 || r.top_k > kDeviceMoEMaxTopK || r.top_k != comp_top_k ||
        r.owned_rows.has_value() || r.force_decode_equivalent_verifier_prefill ||
        r.device_rebalance_route_apply || !r.gate_weights ||
        (r.gate_weights->native_type() != TensorType::FP32 &&
         r.gate_weights->native_type() != TensorType::FP16 &&
         r.gate_weights->native_type() != TensorType::BF16) ||
        sh.input != comp_input || sh.output == nullptr ||
        !sh.prepared_store || !sh.prepared_ref_gate || !sh.prepared_ref_up || !sh.prepared_ref_down)
        return reject("params_mismatch");

    bool apportioned_routed_floating = false;
    if (compute_stage)
    {
        // Verify all prepared routed experts are NativeQuantised or contiguous floating (FP16/BF16/FP32).
        const auto &c = compute_stage->declaration();
        for (std::size_t e = 0u; e < c.prepared_gate_gemm.size(); ++e)
        {
            if (!c.prepared_gate_gemm[e] || !c.prepared_up_gemm[e] || !c.prepared_down_gemm[e])
                continue;
            DeviceMoEExpertDescriptor desc{};
            if (!exportDeviceMoEExpertWeightDescriptors(
                    c.prepared_gate_gemm[e], c.prepared_up_gemm[e], c.prepared_down_gemm[e],
                    H, Fr, desc))
                return reject("unsupported_expert_descriptor");
            if (deviceMoEWeightFormatIsFloating(desc.weight_format))
            {
                apportioned_routed_floating = true;
                continue;
            }
            if (desc.weight_format != DeviceMoEWeightFormat::NativeQuantised)
                return reject("non_native_quantised_expert");
        }
    }

    // Optional colocated CPU ticket publish + mapped remote dispatch pack (batch OR chained single-lane) on CUDA:0 root.
    std::optional<MoEOverlayTicketPublishStage::Params> absorbed_ticket;
    std::string ticket_publish_name;
    std::optional<CUDAMappedAbsorbedDispatchLanes> absorbed_dispatch;
    std::vector<std::string> dispatch_names;
    bool absorbed_dispatch_was_batch = false;
    std::string last_single_dispatch_name;
    for (const auto &name : order)
    {
        const auto &node = *graph.getNode(name);
        if (!node.stage || node.device != read_node->device) continue;
        const bool feeds_from_router_or_chain =
            depends(node, router_name) ||
            (!ticket_publish_name.empty() && depends(node, ticket_publish_name)) ||
            (!last_single_dispatch_name.empty() && depends(node, last_single_dispatch_name));
        if (!feeds_from_router_or_chain) continue;
        if (!waveAbsorbable(&node))
            continue;
        if (node.stage->type() == ComputeStageType::MOE_OVERLAY_TICKET_PUBLISH)
        {
            const auto *tp = dynamic_cast<const MoEOverlayTicketPublishStage *>(node.stage.get());
            if (!tp || absorbed_ticket || tp->params().retained_hosted_dispatch.has_value() ||
                !tp->params().ticket_storage ||
                tp->params().hidden != mixed.tensor ||
                tp->params().routing_indices != r.output_indices ||
                tp->params().routing_weights != r.output_weights)
                return reject("unsupported_ticket_publish");
            absorbed_ticket = tp->params();
            ticket_publish_name = name;
            continue;
        }
        if (node.stage->type() != ComputeStageType::MOE_OVERLAY_ACTIVATION_DISPATCH_PACK)
            continue;
        if (const auto *batch = dynamic_cast<const MoEOverlayActivationDispatchPackBatchStage *>(node.stage.get()))
        {
            if (absorbed_dispatch || !batch->getParams().transaction ||
                batch->getParams().transaction->lanes().empty() ||
                batch->getParams().hidden != mixed.tensor ||
                batch->getParams().routing_indices != r.output_indices ||
                batch->getParams().routing_weights != r.output_weights)
                return reject("unsupported_dispatch_pack");
            const auto &bp = batch->getParams();
            absorbed_dispatch = CUDAMappedAbsorbedDispatchLanes{
                .lanes = bp.transaction->lanes(),
                .hidden = bp.hidden,
                .routing_indices = bp.routing_indices,
                .routing_weights = bp.routing_weights,
                .placement = bp.placement,
                .joint_route_targets = bp.joint_route_targets,
                .active_row_count_device = bp.active_row_count_device,
                .physical_rows = bp.transaction->physicalRows(),
                .stage_ordinal = bp.transaction->stageOrdinal(),
                .model_layer_index = bp.transaction->modelLayerIndex(),
                .transaction = bp.transaction,
            };
            dispatch_names.push_back(name);
            absorbed_dispatch_was_batch = true;
        }
        else if (const auto *single = dynamic_cast<const MoEOverlayActivationDispatchPackStage *>(node.stage.get()))
        {
            if (absorbed_dispatch_was_batch)
                return reject("mixed_batch_and_single_dispatch_pack");
            const auto &sp = single->getParams();
            if (!sp.lane.valid() || sp.physical_rows != seq_len ||
                sp.hidden != mixed.tensor ||
                sp.routing_indices != r.output_indices ||
                sp.routing_weights != r.output_weights)
                return reject("unsupported_single_dispatch_pack");
            if (!absorbed_dispatch)
            {
                absorbed_dispatch = CUDAMappedAbsorbedDispatchLanes{
                    .lanes = {sp.lane},
                    .hidden = sp.hidden,
                    .routing_indices = sp.routing_indices,
                    .routing_weights = sp.routing_weights,
                    .placement = sp.placement,
                    .joint_route_targets = {sp.joint_route_target},
                    .active_row_count_device = sp.active_row_count_device,
                    .physical_rows = sp.physical_rows,
                    .stage_ordinal = sp.stage_ordinal,
                    .model_layer_index = sp.model_layer_index,
                    .transaction = nullptr,
                };
            }
            else
            {
                if (sp.stage_ordinal != absorbed_dispatch->stage_ordinal ||
                    sp.model_layer_index != absorbed_dispatch->model_layer_index ||
                    sp.active_row_count_device != absorbed_dispatch->active_row_count_device)
                    return reject("single_dispatch_chain_mismatch");
                absorbed_dispatch->lanes.push_back(sp.lane);
                absorbed_dispatch->joint_route_targets.push_back(sp.joint_route_target);
            }
            dispatch_names.push_back(name);
            last_single_dispatch_name = name;
        }
        else
        {
            return reject("unknown_dispatch_pack_stage");
        }
    }

    // Optional non-root peer sparse publish (CUDA:1 peer) depending on compute_name.
    // When compute_name carries a BeforeManualBoundary ticket cutpoint (heterogeneous GPU+CPU),
    // keep compute_name as the retained Region-1 sink so the ticket-unit cutpoint stays intact.
    const ComputeNode *compute_node = graph.getNode(compute_name);
    const MoECanonicalRouteReduceStage *peer_publish_stage = nullptr;
    std::string peer_publish_name;
    if (compute_node && !compute_node->heterogeneous_ticket_unit_contract)
    {
        for (const auto &name : order)
        {
            const auto &node = *graph.getNode(name);
            if (node.device != read_node->device || !depends(node, compute_name)) continue;
            if (const auto *rr = dynamic_cast<const MoECanonicalRouteReduceStage *>(node.stage.get());
                rr && rr->params().reduction_role == MoECanonicalRouteReductionRole::NonRootParticipant &&
                rr->params().node_local_route_exchange != nullptr &&
                rr->params().canonical_route_contributions == comp_partials &&
                waveAbsorbable(&node))
            {
                if (peer_publish_stage) return reject("multiple_peer_publish");
                peer_publish_stage = rr;
                peer_publish_name = name;
            }
        }
    }

    Qwen4ExpFullNativeHCRegion region;
    try
    {
        region = Qwen4ExpHyperconnectionBuilder::describeFullNativeReadRegion(
            graph, previous_write_node, read_node->name, Qwen4ExpHCInjectionOwnership::DiscoverInRegion,
            Qwen4ExpProjectionArithmetic::Ordinary);
    }
    catch (const std::exception &e)
    {
        return reject(e.what());
    }

    const auto *down_node = graph.getNode(region.down);
    const auto *up_node = graph.getNode(region.up);
    if (!down_node || !up_node) return false;
    const auto *norm_prim = dynamic_cast<const HC *>(norm_node->stage.get());
    const auto *read_prim = dynamic_cast<const HC *>(read_node->stage.get());
    const auto *down_stage = dynamic_cast<const GEMMStage *>(down_node->stage.get());
    const auto *up_stage = dynamic_cast<const GEMMStage *>(up_node->stage.get());
    if (!norm_prim || !read_prim || !down_stage || !up_stage) return false;
    const auto *norm_op = std::get_if<HC::BranchRMSNorm>(&norm_prim->getParams().operation);
    const auto *read_op = std::get_if<HC::ResidualRead>(&read_prim->getParams().operation);
    const auto *prev_write_op = std::get_if<HC::ResidualWrite>(&boundary_prim->getParams().operation);
    if (!norm_op || !read_op || !prev_write_op) return false;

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
        if (!act || act_prim->getParams().rows.capacity != seq_len || act->lowRank != dp.n ||
            act->input.byteOffset != 0 || act->output.byteOffset != 0 ||
            !up.B || (up.B->native_type() != TensorType::FP16 &&
                      up.B->native_type() != TensorType::BF16 &&
                      up.B->native_type() != TensorType::FP32))
            return reject("hc_invalid_floating_activation");
        hc_act_op = *act;
    }
    if (norm_prim->getParams().rows.capacity != seq_len ||
        boundary_prim->getParams().rows.capacity != seq_len ||
        dp.m != seq_len || up.m != seq_len || dp.n <= 0 || (dp.n % 32) != 0 ||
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

    auto checkEngine = [&](PreparedWeightStore *store, const std::optional<PreparedWeightRef> &ref,
                           int n, int k, bool allow_floating) -> bool {
        if (!store || !ref) return false;
        cuda_prefill_hc_ffn::PrefillMatrixOperand tmp{};
        return exportCUDAPrefillHCFFNMatrixOperand(store->gemmKernel(*ref), n, k, allow_floating, tmp);
    };
    if (!checkEngine(dp.prepared_store, dp.prepared_ref, dp.n, 4 * H, true) ||
        !checkEngine(up.prepared_store, up.prepared_ref, 4 * H, dp.n, true) ||
        !checkEngine(sh.prepared_store, sh.prepared_ref_gate, sh.intermediate, H, true) ||
        !checkEngine(sh.prepared_store, sh.prepared_ref_up, sh.intermediate, H, true) ||
        !checkEngine(sh.prepared_store, sh.prepared_ref_down, H, sh.intermediate, true))
        return reject("check_engine_failed");

    std::optional<GEMMStage::Params> inj_params;
    if (!region.injection.empty() && region.injection != graph.terminalNode())
    {
        const auto *inj_node = graph.getNode(region.injection);
        const auto *inj_stage = inj_node ? dynamic_cast<const GEMMStage *>(inj_node->stage.get()) : nullptr;
        if (inj_stage)
        {
            const auto &ip = inj_stage->getParams();
            if (ip.device_id == read_node->device && ip.m == seq_len && ip.n == 4 && ip.k == 4 * H &&
                ip.A == norm_op->output.tensor && ip.C && ip.c_buffer_id &&
                !ip.bias && !ip.bias_tensor && ip.alpha == 1.0f && ip.beta == 0.0f &&
                checkEngine(ip.prepared_store, ip.prepared_ref, 4, 4 * H, true))
            {
                inj_params = ip;
            }
            else
            {
                region.injection.clear();
            }
        }
        else
        {
            region.injection.clear();
        }
    }
    else
    {
        region.injection.clear();
    }

    const std::string terminal_name = !peer_publish_name.empty() ? peer_publish_name : compute_name;
    CUDAPrefillHCFFNDeclaration decl{
        .binding = shard_binding,
        .router = r,
        .shared = sh,
        .gate = {},
        .hc_rows = norm_prim->getParams().rows,
        .hc_eps = norm_op->epsilon,
        .low_rank = dp.n,
        .prev_write = *prev_write_op,
        .branch_norm = *norm_op,
        .injection = inj_params,
        .hc_down = dp,
        .hc_activation = std::move(hc_act_op),
        .hc_up = up,
        .read = *read_op,
        .terminal_name = terminal_name,
        .apportioned_compute = compute_stage
            ? std::optional<MoEExpertComputeStage::Params>(compute_stage->declaration())
            : std::nullopt,
        .apportioned_routed_floating = apportioned_routed_floating,
        .ticket_publish = std::move(absorbed_ticket),
        .mapped_dispatch = std::move(absorbed_dispatch),
        .peer_route_publish = peer_publish_stage
            ? std::optional<MoECanonicalRouteReduceStage::Params>(peer_publish_stage->params())
            : std::nullopt,
    };

    std::vector<std::string> member_names{
        region.previous_write, region.branch_norm, region.down};
    if (!region.activation.empty())
        member_names.push_back(region.activation);
    member_names.push_back(region.up);
    member_names.push_back(region.read);
    member_names.push_back(router_name);
    member_names.push_back(shared_name);
    member_names.push_back(compute_name);
    if (!region.injection.empty())
        member_names.push_back(region.injection);
    if (!ticket_publish_name.empty())
        member_names.push_back(ticket_publish_name);
    for (const auto &dn : dispatch_names)
        member_names.push_back(dn);
    if (!peer_publish_name.empty())
        member_names.push_back(peer_publish_name);

    GraphComposer composer(graph);
    std::vector<GraphNodeRef> member_refs;
    member_refs.reserve(member_names.size());
    for (const auto &name : member_names)
        member_refs.push_back(composer.ref(name));

    const std::string device_label = read_node->device.toString();
    try
    {
        (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
            .members = std::move(member_refs),
            .terminal = composer.ref(terminal_name),
            .replacement = std::make_unique<CUDARetainedPrefillHCFFNStage>(std::move(decl)),
            .capture_policy = graph.defaultLocalRegionCapturePolicy(),
        });
    }
    catch (const std::exception &e)
    {
        return reject(e.what());
    }

    PerfStatsCollector::addCounter("forward_graph",
        "qfn_cuda_mapped_overlay_prefill_hc_ffn_lowered", 1.0,
        "setup", device_label,
        {{"layer", std::to_string(layer_idx)},
         {"rows", std::to_string(seq_len)},
         {"intermediate_shard", shard_binding ? "1" : "0"},
         {"terminal", terminal_name}});

    const std::string layer_prefix = "layer" + std::to_string(layer_idx) + "_";
    (void)lowerCUDAMappedOverlayReturnFoldGateImpl(graph, layer_prefix);
    return true;
}
#endif
} // namespace

bool lowerCUDARetainedPrefillHCFFN(ComputeGraph &graph, const std::string &previous_write_node)
{
#ifdef HAVE_CUDA
    if (lowerCUDAIntermediateShardHCFFNImpl(graph, previous_write_node, /*prefill=*/true))
        return true;
    return lowerCUDAMappedOverlayPrefillHCFFNImpl(graph, previous_write_node);
#else
    (void)graph; (void)previous_write_node; return false;
#endif
}

bool lowerCUDARetainedGroupedVerifierHCFFN(ComputeGraph &graph, const std::string &previous_write_node)
{
#ifdef HAVE_CUDA
    return lowerCUDAIntermediateShardHCFFNImpl(graph, previous_write_node, /*prefill=*/false);
#else
    (void)graph; (void)previous_write_node; return false;
#endif
}

void lowerCUDAPrefillCpuHandover(ComputeGraph &graph, const std::string &layer_prefix, const DeviceRowRange &rows,
    std::shared_ptr<deepseek4::cuda::DenseTPPrefillGridControl> grid)
{
#ifdef HAVE_CUDA
    const auto require = [&](bool condition, const char *reason) {
        if (!condition) throw std::logic_error(layer_prefix + "prefill CPU hand-over contraction failed: " + reason);
    };
    require(ownsHeterogeneousTicketBoundary(graph.nativeCaptureEnvelope()) && (rows.countOwner() != nullptr) == (grid != nullptr), "authority_or_count");
    const auto ticket_name = layer_prefix + "moe_overlay_ticket_publish";
    // One row with one remote lane has a scalar publisher, named after its lane. All other shapes have one batch.
    std::string packets_name;
    for (const auto &name : graph.getExecutionOrder())
        if (name.starts_with(layer_prefix + "moe_overlay_activation_dispatch_pack_"))
        {
            require(packets_name.empty(), "several_packet_publishers");
            packets_name = name;
        }
    const auto *ticket_node = graph.getNode(ticket_name);
    const auto *packets_node = packets_name.empty() ? nullptr : graph.getNode(packets_name);
    const auto *ordered_node = graph.getNode(layer_prefix + "moe_overlay_continuation_routes_ordered_reduce");
    const auto *ticket = ticket_node ? dynamic_cast<const MoEOverlayTicketPublishStage *>(ticket_node->stage.get()) : nullptr;
    const auto *batch = packets_node
        ? dynamic_cast<const MoEOverlayActivationDispatchPackBatchStage *>(packets_node->stage.get()) : nullptr;
    const auto *scalar = packets_node
        ? dynamic_cast<const MoEOverlayActivationDispatchPackStage *>(packets_node->stage.get()) : nullptr;
    const auto *ordered = ordered_node
        ? dynamic_cast<const MoECanonicalRouteReduceStage *>(ordered_node->stage.get()) : nullptr;
    require(ticket && (batch || scalar) && ordered, "missing_ticket_packets_or_ledger");
    require(ordered->params().node_local_route_ownership == MoENodeLocalRouteOwnership::ContinuationCohort,
        "ledger_names_no_cohort");
    // Decode shares the one-row graph shape but has no chunk count, so a one-row bucket arrives without one.
    const auto counted = [&](auto params) {
        require(params.active_row_count_device == rows.countOwner() ||
            (!params.active_row_count_device && rows.physicalRows() == 1), "foreign_row_count");
        params.active_row_count_device = rows.countOwner();
        return params;
    };
    // The unit before the CPU boundary ends at one of the two publishers. The launch takes over that cut.
    const auto terminal = ticket_node->heterogeneous_ticket_unit_contract ? ticket_name : packets_name;
    if (grid) grid->declareCpuHandover();
    auto replacement = std::make_unique<CUDAPrefillCpuHandoverStage>(CUDAPrefillCpuHandoverStage::Declaration{
        .ticket = counted(ticket->params()),
        .packets = batch ? CUDAPrefillCpuHandoverStage::Packets::of(counted(batch->getParams()))
                         : CUDAPrefillCpuHandoverStage::Packets::of(counted(scalar->getParams())),
        .assignment = ordered->params().domain_route_assignment, .rows = rows, .grid = std::move(grid)});
    GraphComposer composer(graph);
    (void)lowerLocalMegakernelRegion(graph, LocalMegakernelRegionSpec{
        .members = {composer.ref(ticket_name), composer.ref(packets_name)},
        .terminal = composer.ref(terminal),
        .replacement = std::move(replacement),
        .capture_policy = graph.defaultLocalRegionCapturePolicy(),
    });
#else
    (void)graph; (void)layer_prefix; (void)rows; (void)grid;
    throw std::logic_error("CUDA prefill CPU hand-over requires the CUDA backend");
#endif
}

void lowerCUDATicketCohortReturn(ComputeGraph &graph, const std::string &layer_prefix,
    const DeviceRowRange &rows)
{
#ifdef HAVE_CUDA
    (void)lowerCUDAMappedOverlayReturnFoldGateImpl(graph, layer_prefix, ReturnRegion::TicketCohort, rows);
#else
    (void)graph; (void)layer_prefix; (void)rows;
    throw std::logic_error("CUDA ticket cohort return requires the CUDA backend");
#endif
}

bool lowerCUDAMappedOverlayReturnFoldGate(ComputeGraph &graph, const std::string &layer_prefix)
{
#ifdef HAVE_CUDA
    return lowerCUDAMappedOverlayReturnFoldGateImpl(graph, layer_prefix);
#else
    (void)graph; (void)layer_prefix; return false;
#endif
}

#ifdef HAVE_CUDA
std::optional<MoEIntermediateShardRouteSlotStageInfo>
inspectMoEIntermediateShardRouteSlotStage(const IComputeStage *stage)
{
    const auto *s = dynamic_cast<const Stage *>(stage);
    if (!s || s->phase() != Phase::Compute ||
        !s->binding() ||
        s->binding()->local_result != LocalResult::RouteSlots ||
        s->binding()->route_authority != RouteAuthority::OriginalRouter)
        return std::nullopt;
    const auto &b = *s->binding();
    std::uint64_t gu_mask = 0u, dn_mask = 0u;
    for (const auto &desc : b.descriptors)
    {
        if (desc.gate.valid()) gu_mask |= (1ULL << desc.gate.codebook_id);
        if (desc.up.valid()) gu_mask |= (1ULL << desc.up.codebook_id);
        if (desc.down.valid()) dn_mask |= (1ULL << desc.down.codebook_id);
    }
    return MoEIntermediateShardRouteSlotStageInfo{
        .params = &b.params,
        .layer = b.layer,
        .d_model = static_cast<int>(b.original.modelColumns()),
        .local_intermediate = static_cast<int>(b.original.localIntermediateColumns()),
        .weight_format = b.format,
        .signature = b.signature,
        .routed_gate_up_codebook_mask = gu_mask,
        .routed_down_codebook_mask = dn_mask,
    };
}
#endif

}
