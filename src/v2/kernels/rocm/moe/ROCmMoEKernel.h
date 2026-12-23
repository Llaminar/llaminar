/**
 * @file ROCmMoEKernel.h
 * @details Prepared model weight types own router operand precision. FP16 gates
 * consume half-RNE hidden values while expert Q8 still reads original hidden;
 * no graph-local half-weight cache may duplicate the prepared-weight authority.
 * @brief ROCm/HIP implementation of MoE kernel operations
 *
 * Implements IMoEKernel for ROCm GPU execution using HIP kernels.
 * Follows the three-file pattern: .h (class), .cpp (bridge), .hip (kernels).
 *
 * Operations:
 * - Router: gate logits (GEMV) → softmax → top-k selection
 * - Token gather: parallel row copy to expert batch buffer
 * - Scatter-add: weighted accumulation of expert outputs
 * - Shared expert gate: sigmoid dot + elementwise scale
 * - SwiGLU: silu(gate) * up activation
 *
 * All operations are dispatched on the kernel's bound HIP stream.
 * Complete local HC/router/FFN preparation extends the same retained source,
 * table and workspace authority; the original HC stage keeps its physical
 * leases and no parallel weight owner or default execution policy is added.
 */

#pragma once
#include "execution/moe/GPUExpertIntermediateTiling.h"
#include "kernels/common/OriginalM1HiddenQ8Publication.h"
#include "execution/moe/MoEIntermediateShardDescriptorDeclaration.h"

#include "../../IMoEKernel.h"
#include "../../../config/MoERouterArithmeticPolicy.h"
#include "../../common/DeviceResidentRouterGateCache.h"
#include "../../common/MoEDecodeDescriptorPublication.h"
#include "../../common/ResidentMoEFFN.h"
#include "../ROCmKernelBase.h"
#include "../gemm/ROCmMoERouteOwnedTuning.h"
#include "../gemm/ROCmGateUpLastProducer.h"
#include "../gemm/ROCmDownLastProducer.h"
#include "../../../tensors/TensorType.h"
#include "../../../execution/moe/MoERuntimePointerWorkspaceOwners.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace llaminar2
{
    class PersistentWorkspaceSlotLease;
    namespace rocm::grouped_ffn { struct LocalPublication; }

    namespace rocm
    {
        class HipBLASGemmKernel;
        struct MoEGroupedPopulationKey;
        enum class MoEGroupedDirectorySource;
        struct FullNativeHCFFNPrefixArgs;
    }

    /**
     * @brief ROCm GPU implementation of MoE kernel operations
     *
     * Uses HIP kernels for device-native MoE operations. All methods
     * expect device pointers and dispatch work on the bound GPU stream.
     *
     * Constructor requires a device ordinal. The kernel obtains its
     * HIP stream from GPUDeviceContextPool.
     */
    class ROCmMoEKernel : public IMoEKernel, public ROCmKernelBase, public IResidentMoEFFNPreparation
    {
    public:
        void setExpertSwiGLUActivationPolicy(ExpertSwiGLUActivationPolicy policy) override
        {
            swiglu_limit_ = policy.operandLimit();
        }
        bool clampSwiGLUOperands(ITensor *gate, ITensor *up, int count, float limit) override;
        /** @copydoc IMoEKernel::setRouterScoringPolicy */
        void setRouterScoringPolicy(const MoERouterScoringPolicy &policy) override { router_scoring_ = policy; }

        /** @copydoc IResidentMoEFFNPreparation::prepareResidentMoEFFN */
        std::unique_ptr<PreparedResidentMoEFFN> prepareResidentMoEFFN(
            const ResidentMoEFFNRequest& request,void* stream) override;

        /** @brief Prepare one explicit original-router/native-layout FFN program.
         * @param request Existing original source and output declaration.
         * @param router_weights Original prepared FP16 router matrix.
         * @param indices Original public routing IDs. @param weights Original public probabilities.
         * @param normalize Original topK normalization policy. @param stream Exact preparation stream.
         * @return Existing sealed local program owner with router incorporated.
         */
        std::unique_ptr<PreparedResidentMoEFFN> prepareNativeLayoutRouterFFN(
            const ResidentMoEFFNRequest& request,TensorBase* router_weights,TensorBase* indices,
            TensorBase* weights,bool normalize,void* stream);

        /**
         * @brief Prepare the complete original HC prefix and router/FFN in the existing resident owner.
         * @param request Original source/table/output declaration resolved by the same FFN preparation authority.
         * @param router_weights Original prepared FP16 router matrix.
         * @param indices Original public routing IDs. @param weights Original public probabilities.
         * @param normalize Original topK normalization policy.
         * @param prefix Borrowed original HC binding; its stage retains and validates all tensor/source/count leases.
         * Its barrier_state must be null because this owner binds the complete instance-owned barrier slot.
         * @param stream Exact original non-default preparation stream.
         * @return The existing prepared resident interface, admitted once for the actual complete function.
         */
        std::unique_ptr<PreparedResidentMoEFFN> prepareFullNativeHCFFN(
            const ResidentMoEFFNRequest& request,TensorBase* router_weights,TensorBase* indices,
            TensorBase* weights,bool normalize,const rocm::FullNativeHCFFNPrefixArgs& prefix,void* stream);

        /**
         * @brief Construct a ROCm MoE kernel for the given device
         * @param device_ordinal ROCm GPU ordinal (0-based)
         */
        explicit ROCmMoEKernel(int device_ordinal);
        ~ROCmMoEKernel() override;

        void bindWorkspace(DeviceWorkspaceManager *workspace) override;
        void unbindWorkspace() override { bindWorkspace(nullptr); }

        /**
         * @brief Reset request-shaped host metadata while preserving device buffers.
         *
         * Session resets clear histogram counts and CPU-side grouping metadata.
         * Device scratch, runtime pointer arrays, descriptor tables, and router
         * weight conversion caches stay resident because captured prefill graphs
         * can reference those stable device addresses across requests.
         */
        void resetDynamicState() override;

        /** @copydoc IMoEKernel::packMoEOverlayActivationDispatch */
        /** @copydoc IMoEKernel::beginOriginalMoEOverlayInvocation */
        bool beginOriginalMoEOverlayInvocation(const MoEKernelLaunchContext&,const MoEOverlayOriginalNativeBeginLaunch&) override;
        /** @copydoc IMoEKernel::retireOriginalMoEOverlayInvocation */
        bool retireOriginalMoEOverlayInvocation(const MoEKernelLaunchContext&,const MoEOverlayOriginalNativeRetireLaunch&) override;
        /** @copydoc IMoEKernel::retireOriginalMoEOverlayInvocationBatch */
        bool retireOriginalMoEOverlayInvocationBatch(const MoEKernelLaunchContext&,const MoEOverlayActivationSingleRowReturnBatchLaunch&) override;
        /** @copydoc IMoEKernel::retireOriginalMoEOverlayInvocationBatch */
        bool retireOriginalMoEOverlayInvocationBatch(const MoEKernelLaunchContext&,const MoEOverlayActivationMultiRowReturnBatchLaunch&) override;

        bool packMoEOverlayActivationDispatch(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayActivationDispatchPackLaunch &packet) override;

        /** @copydoc IMoEKernel::consumeMoEOverlayActivationDispatch */
        bool consumeMoEOverlayActivationDispatch(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayActivationDispatchConsumeLaunch &packet) override;

        /** @copydoc IMoEKernel::packMoEOverlayActivationReturn */
        bool packMoEOverlayActivationReturn(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayActivationReturnPackLaunch &packet) override;

        /** @copydoc IMoEKernel::consumeMoEOverlayActivationReturn */
        bool consumeMoEOverlayActivationReturn(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayActivationReturnConsumeLaunch &packet) override;

        /** @copydoc IMoEKernel::consumeMoEOverlayCanonicalRouteTicket */
        bool consumeMoEOverlayCanonicalRouteTicket(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayCanonicalRouteTicketConsumeLaunch &ticket) override;

        /** @copydoc IMoEKernel::packSingleRowMoEOverlayActivationDispatch */
        bool packSingleRowMoEOverlayActivationDispatch(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayActivationSingleRowDispatchPackLaunch &packet) override;

        /** @copydoc IMoEKernel::consumeSingleRowMoEOverlayActivationDispatch */
        bool consumeSingleRowMoEOverlayActivationDispatch(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayActivationSingleRowDispatchConsumeLaunch &packet) override;

        /** @copydoc IMoEKernel::packSingleRowMoEOverlayActivationReturn */
        bool packSingleRowMoEOverlayActivationReturn(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayActivationSingleRowReturnPackLaunch &packet) override;

        /** @copydoc IMoEKernel::consumeSingleRowMoEOverlayActivationReturn */
        bool consumeSingleRowMoEOverlayActivationReturn(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayActivationSingleRowReturnConsumeLaunch &packet) override;

        /** @copydoc IMoEKernel::packSingleRowMoEOverlayActivationDispatchBatch */
        bool packSingleRowMoEOverlayActivationDispatchBatch(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayActivationSingleRowDispatchBatchLaunch &packet) override;

        /** @copydoc IMoEKernel::consumeSingleRowMoEOverlayActivationReturnBatch */
        bool consumeSingleRowMoEOverlayActivationReturnBatch(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayActivationSingleRowReturnBatchLaunch &packet) override;
        /** @copydoc IMoEKernel::consumeMultiRowMoEOverlayActivationReturnBatch */
        bool consumeMultiRowMoEOverlayActivationReturnBatch(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayActivationMultiRowReturnBatchLaunch &packet) override;

        /** @copydoc IMoEKernel::publishNodeLocalCanonicalRoutes */
        bool publishNodeLocalCanonicalRoutes(
            const MoEKernelLaunchContext &launch,
            const MoENodeLocalRoutePublishLaunch &publication) override;

        /** @copydoc IMoEKernel::acquireNodeLocalCanonicalRoutes */
        bool acquireNodeLocalCanonicalRoutes(
            const MoEKernelLaunchContext &launch,
            const MoENodeLocalRouteConsumeLaunch &consumption) override;

        /** @copydoc IMoEKernel::stageNodeLocalCanonicalRoutes */
        bool stageNodeLocalCanonicalRoutes(
            const MoEKernelLaunchContext &launch,
            const MoENodeLocalRouteConsumeLaunch &consumption) override;

        /** @copydoc IMoEKernel::foldNodeLocalCanonicalRoutes */
        bool foldNodeLocalCanonicalRoutes(
            const MoEKernelLaunchContext &launch,
            const MoENodeLocalRouteConsumeLaunch &consumption) override;

        /** @copydoc IMoEKernel::consumeSingleRowNodeLocalCanonicalRoutes */
        bool consumeSingleRowNodeLocalCanonicalRoutes(
            const MoEKernelLaunchContext &launch,
            const MoENodeLocalRouteConsumeLaunch &consumption) override;

        /** @copydoc IMoEKernel::beginNodeLocalDensePublication */
        bool beginNodeLocalDensePublication(
            const MoEKernelLaunchContext &launch,
            const MoENodeLocalDensePublicationLaunch &publication) override;

        /** @copydoc IMoEKernel::finishNodeLocalDensePublication */
        bool finishNodeLocalDensePublication(
            const MoEKernelLaunchContext &launch,
            const MoENodeLocalDensePublicationLaunch &publication) override;

        /** @copydoc IMoEKernel::beginNodeLocalDensePublicationConsume */
        bool beginNodeLocalDensePublicationConsume(
            const MoEKernelLaunchContext &launch,
            const MoENodeLocalDensePublicationLaunch &publication) override;

        /** @copydoc IMoEKernel::finishNodeLocalDensePublicationConsume */
        bool finishNodeLocalDensePublicationConsume(
            const MoEKernelLaunchContext &launch,
            const MoENodeLocalDensePublicationLaunch &publication) override;

        /** @copydoc IMoEKernel::runMoEOverlayDeviceControllerAction */
        bool runMoEOverlayDeviceControllerAction(
            const MoEKernelLaunchContext &launch,
            const MoEOverlayDeviceControllerActionLaunch &action) override;

        /** @copydoc IMoEKernel::beginMoEOverlayServiceTelemetry */
        bool beginMoEOverlayServiceTelemetry(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayServiceTelemetrySample *sample) override;

        /** @copydoc IMoEKernel::finishMoEOverlayServiceTelemetry */
        bool finishMoEOverlayServiceTelemetry(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layer,
            DeviceMoEOverlayServiceTelemetryCell *layer_telemetry,
            DeviceMoEOverlayServiceTelemetrySample *sample,
            std::uint32_t num_experts,
            MoEOverlayServicePhaseHint hint,
            const MoEOverlayInferenceGraphRole *runtime_graph_role = nullptr)
            override;

        /** @copydoc IMoEKernel::publishMoEOverlayServiceTelemetry */
        bool publishMoEOverlayServiceTelemetry(
            const MoEKernelLaunchContext &launch,
            const DeviceMoEOverlayServiceTelemetryCell *telemetry,
            const DeviceMoEOverlayServiceTelemetrySample *samples,
            std::uint32_t layer_count,
            std::int32_t participant_id,
            MoEOverlayDeviceServiceTelemetryPublicationHeader *publication)
            override;

        /** @copydoc IMoEKernel::acquireMoEOverlayEpoch */
        /** @brief Execute the original arena's captured finite parent Arm/Close action. */
        bool runMoEOverlayEpochParentAction(const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control, DeviceMoEOverlayEpochStatus *status,
            DeviceMoEOverlayEpochParentAction action) override;

        bool acquireMoEOverlayEpoch(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            DeviceMoEOverlayEpochTicket *ticket,
            DeviceMoEOverlayEpochStatus *status,
            const std::uint64_t *external_admission_epoch = nullptr,
            DeviceMoEOverlayEpochAdmissionBarrierBinding admission_barrier = {},
            MoEOverlayPeerPlacementEpochBinding peer_placement_epoch = {}) override;

        /** @copydoc IMoEKernel::releaseMoEOverlayEpoch */
        bool releaseMoEOverlayEpoch(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            DeviceMoEOverlayEpochTicket *ticket,
            DeviceMoEOverlayEpochStatus *status) override;

        /** @copydoc IMoEKernel::reserveMoEOverlayEpochCandidate */
        bool reserveMoEOverlayEpochCandidate(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            const std::uint64_t *candidate_epoch,
            DeviceMoEOverlayEpochStatus *status) override;

        /** @copydoc IMoEKernel::finalizeMoEOverlayRebalancePublication */
        bool finalizeMoEOverlayRebalancePublication(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layers,
            std::uint32_t layer_count,
            std::uint32_t expert_count,
            DeviceMoEOverlayEpochControl *control,
            std::uint64_t *candidate_epoch,
            DeviceMoEOverlayEpochStatus *reservation_and_publication_status,
            const DeviceMoERebalanceApplyStatus *apply_status,
            DeviceMoERebalanceGraphControllerState *controller_state,
            DeviceMoERebalanceCommandBufferHeader *command_headers,
            std::uint32_t command_buffer_count,
            const DeviceMoERebalancePlanEntry *plan_entries,
            std::uint32_t plan_capacity,
            std::uint64_t estimated_expert_bytes,
            DeviceMoERebalanceMovementJournalView journal) override;

        /** @copydoc IMoEKernel::markMoEOverlayEpochCandidateReady */
        bool markMoEOverlayEpochCandidateReady(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            const std::uint64_t *candidate_epoch,
            DeviceMoEOverlayEpochStatus *status) override;

        /** @copydoc IMoEKernel::publishMoEOverlayEpochCandidate */
        bool publishMoEOverlayEpochCandidate(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            const std::uint64_t *candidate_epoch,
            DeviceMoEOverlayEpochStatus *status) override;

        /** @copydoc IMoEKernel::abortMoEOverlayEpochCandidate */
        bool abortMoEOverlayEpochCandidate(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            const std::uint64_t *candidate_epoch,
            DeviceMoEOverlayEpochStatus *status) override;

        /** @copydoc IMoEKernel::retireMoEOverlayEpoch */
        bool retireMoEOverlayEpoch(
            const MoEKernelLaunchContext &launch,
            DeviceMoEOverlayEpochControl *control,
            const std::uint64_t *retiring_epoch,
            DeviceMoEOverlayEpochStatus *status) override;

        // =================================================================
        // IMoEKernel interface
        // =================================================================

        void gatherTokenBatch(
            const float *hidden,
            float *batch_buffer,
            const int *token_indices,
            int num_tokens, int d_model) override;

        void scatterAddWeighted(
            float *output,
            const float *expert_output,
            const int *token_indices,
            const float *weights,
            int num_tokens, int d_model) override;

        void sharedExpertGate(
            const float *input,
            const float *gate_inp,
            float *shared_output,
            int seq_len, int d_model) override;

        void swiGLU(float *gate, const float *up, int count) override;

        void weightedAdd(float *output, const float *input,
                         float weight, int count) override;

        // =================================================================
        // Tensor-aware API overrides (GPU implementations)
        // =================================================================

        bool routeWithTensors(
            ITensor *hidden, ITensor *gate_weights,
            int seq_len, int d_model, int num_experts, int top_k,
            bool normalize_weights,
            ITensor *output_indices, ITensor *output_weights,
            MoERoutingResult &host_result) override;

        bool routeWithTensorsEffectiveSeqLen(
            ITensor *hidden, ITensor *gate_weights,
            int seq_len, int d_model, int num_experts, int top_k,
            bool normalize_weights,
            ITensor *output_indices, ITensor *output_weights,
            MoERoutingResult &host_result,
            const int *device_effective_seq_len) override;

        /** @copydoc IMoEKernel::publishOwnedRouteRows */
        bool publishOwnedRouteRows(const MoERouterRowPublication &publication) override;

        /** @copydoc IMoEKernel::routeOwnedRowsWithTensors */
        bool routeOwnedRowsWithTensors(
            ITensor *hidden, ITensor *gate_weights,
            const MoERouterRowPacketLayout &layout, int d_model, int num_experts,
            bool normalize_weights, ITensor *packet, std::uint64_t *selected_bytes,
            const std::int32_t *live_rows) override;

        bool routeVerifierRowsDecodeEquivalent(
            ITensor *hidden, ITensor *gate_weights,
            int seq_len, int d_model, int num_experts, int top_k,
            bool normalize_weights,
            ITensor *output_indices, ITensor *output_weights,
            const int *device_effective_seq_len = nullptr,
            DeviceMoELayerRuntime *deferred_selected_route_ledger = nullptr) override;

        /** @brief Route counted verifier rows with the original graph's immutable topology policy. */
        bool routeGroupedVerifierWithPolicy(LocalGPUExpertKernelPolicy policy,
            ITensor *hidden, ITensor *gate_weights,
            int seq_len, int d_model, int num_experts, int top_k, bool normalize_weights,
            ITensor *output_indices, ITensor *output_weights,
            const int *device_effective_seq_len, DeviceMoELayerRuntime *deferred_selected_route_ledger);

        /**
         * @brief Bind HIP router scratch and immutable gate caches before capture.
         *
         * The selected route kind determines whether Q8 hidden rows, k-part
         * partials, or a persistent Q8/FP16 gate publication is required.  No
         * routing output is produced by this setup operation.
         */
        bool prepareRouteLaunch(
            ITensor *gate_weights,
            const MoERouteLaunchPlan &plan) override;

        /** @copydoc IMoEKernel::decodeRouteSelect */
        bool decodeRouteSelect(
            DeviceMoELayerRuntime *runtime_layer,
            ITensor *hidden, ITensor *gate_weights,
            int d_model, int num_experts, int top_k,
            bool normalize_weights,
            ITensor *output_indices, ITensor *output_weights,
            bool write_legacy_outputs,
            bool update_runtime_histogram,
            const int32_t *absolute_position_ids_device,
            RoutedExpertRowExecutionPolicy row_execution_policy,
            const int32_t *active_row_count_device = nullptr) override;

        /** @copydoc IMoEKernel::decodeRouteSelectWithReadyRebalanceApply */
        bool decodeRouteSelectWithReadyRebalanceApply(
            DeviceMoELayerRuntime *runtime_layers,
            DeviceMoELayerRuntime *runtime_layer,
            ITensor *hidden, ITensor *gate_weights,
            int d_model, int num_experts, int top_k,
            bool normalize_weights,
            ITensor *output_indices, ITensor *output_weights,
            bool write_legacy_outputs,
            bool update_runtime_histogram,
            const DeviceMoERebalancePlanEntry *rebalance_plan_entries,
            uint32_t rebalance_plan_capacity,
            DeviceMoERebalanceCommandBufferHeader *rebalance_command_header,
            const DeviceMoEExpertDirectoryEntry *rebalance_local_transfer_slots,
            uint32_t rebalance_local_transfer_slot_count,
            const DeviceMoERebalanceConfig &rebalance_config,
            DeviceMoERebalanceApplyStatus *rebalance_apply_status,
            DeviceMoERebalanceGraphControllerState *rebalance_controller_state,
            int rebalance_target_layer,
            uint32_t rebalance_command_buffer_count,
            const int32_t *absolute_position_ids_device,
            RoutedExpertRowExecutionPolicy row_execution_policy,
            const int32_t *active_row_count_device = nullptr) override;

        void zeroBuffer(ITensor *tensor, size_t bytes) override;

        void gatherTokenBatchFromTensors(
            ITensor *hidden, ITensor *batch_buffer,
            const int *host_token_indices, int num_tokens, int d_model) override;

        bool copyTokenRowFromTensor(
            ITensor *source, ITensor *row_buffer,
            int row_index, int row_width) override;

        void scatterAddWeightedFromTensors(
            ITensor *output, ITensor *expert_output,
            const int *host_token_indices, const float *host_weights,
            int num_tokens, int d_model) override;

        bool writeTokenRowToTensor(
            ITensor *destination, ITensor *row_buffer,
            int row_index, int row_width) override;

        void sharedExpertGateFromTensors(
            ITensor *input, ITensor *gate_inp, ITensor *shared_output,
            int seq_len, int d_model) override;

        bool sharedExpertGateFromTensorsEffectiveSeqLen(
            ITensor *input, ITensor *gate_inp, ITensor *shared_output,
            int seq_len, int d_model,
            const int *device_effective_seq_len) override;

        void sharedExpertGateAddFromTensors(
            ITensor *input, ITensor *gate_inp, ITensor *shared_output,
            ITensor *routed_residual, ITensor *combined_output,
            int seq_len, int d_model) override;

        bool sharedExpertGateAddFromTensorsEffectiveSeqLen(
            ITensor *input, ITensor *gate_inp, ITensor *shared_output,
            ITensor *routed_residual, ITensor *combined_output,
            int seq_len, int d_model,
            const int *device_effective_seq_len) override;

        void swiGLUFromTensors(ITensor *gate, ITensor *up, int count) override;

        void weightedAddFromTensors(
            ITensor *output, ITensor *input, float weight, int count) override;

        bool groupedExpertDownDecode(
            ITensor *const *gate_tensors,
            ITensor *const *up_tensors,
            const int *expert_ids,
            const float *expert_weights,
            const DeviceNativeQuantisedMatrixDesc *down_descs,
            int num_active,
            ITensor *output,
            int d_model,
            int intermediate) override;

        int uploadGroupedExpertDownDescriptorTable(
            const DeviceNativeQuantisedMatrixDesc *down_descs,
            int num_experts,
            int d_model,
            int intermediate,
            MoEDecodeDescriptorSource descriptor_source =
                MoEDecodeDescriptorSource::StaticDescriptorTable,
            const MoEIntermediateShardDescriptorDeclaration *original_family = nullptr) override;

        int uploadGroupedExpertGateUpDescriptorTables(
            const DeviceNativeQuantisedMatrixDesc *gate_descs,
            const DeviceNativeQuantisedMatrixDesc *up_descs,
            int num_experts,
            int d_model,
            int intermediate,
            MoEDecodeDescriptorSource descriptor_source =
                MoEDecodeDescriptorSource::StaticDescriptorTable,
            const MoEIntermediateShardDescriptorDeclaration *original_family = nullptr) override;

        /** @copydoc IMoEKernel::uploadGroupedExpertFloatingDownDescriptorTable */
        int uploadGroupedExpertFloatingDownDescriptorTable(
            const DeviceMoEFloatingMatrixDesc *down_descs,
            DeviceMoEWeightFormat weight_format,
            int num_experts,
            int d_model,
            int intermediate,
            MoEDecodeDescriptorSource descriptor_source = MoEDecodeDescriptorSource::StaticDescriptorTable,
            const MoEIntermediateShardDescriptorDeclaration *original_family = nullptr) override;

        /** @copydoc IMoEKernel::uploadGroupedExpertFloatingGateUpDescriptorTables */
        int uploadGroupedExpertFloatingGateUpDescriptorTables(
            const DeviceMoEFloatingMatrixDesc *gate_descs,
            const DeviceMoEFloatingMatrixDesc *up_descs,
            DeviceMoEWeightFormat weight_format,
            int num_experts,
            int d_model,
            int intermediate,
            MoEDecodeDescriptorSource descriptor_source = MoEDecodeDescriptorSource::StaticDescriptorTable,
            const MoEIntermediateShardDescriptorDeclaration *original_family = nullptr) override;

        bool updateGroupedExpertDownDescriptorTable(
            int descriptor_table_id,
            const DeviceNativeQuantisedMatrixDesc *down_descs,
            int num_experts,
            int d_model,
            int intermediate) override;

        bool updateGroupedExpertGateUpDescriptorTables(
            int descriptor_table_id,
            const DeviceNativeQuantisedMatrixDesc *gate_descs,
            const DeviceNativeQuantisedMatrixDesc *up_descs,
            int num_experts,
            int d_model,
            int intermediate) override;

        /** @copydoc IMoEKernel::updateGroupedExpertFloatingDownDescriptorTable */
        bool updateGroupedExpertFloatingDownDescriptorTable(
            int descriptor_table_id,
            const DeviceMoEFloatingMatrixDesc *down_descs,
            DeviceMoEWeightFormat weight_format,
            int num_experts,
            int d_model,
            int intermediate) override;

        /** @copydoc IMoEKernel::updateGroupedExpertFloatingGateUpDescriptorTables */
        bool updateGroupedExpertFloatingGateUpDescriptorTables(
            int descriptor_table_id,
            const DeviceMoEFloatingMatrixDesc *gate_descs,
            const DeviceMoEFloatingMatrixDesc *up_descs,
            DeviceMoEWeightFormat weight_format,
            int num_experts,
            int d_model,
            int intermediate) override;

        bool groupedExpertGateUpDecodeFromTable(
            const TensorBase *input,
            const int *expert_ids,
            int descriptor_table_id,
            int num_active,
            ITensor *const *gate_outputs,
            ITensor *const *up_outputs,
            int d_model,
            int intermediate) override;

        bool groupedExpertGateUpDecodeFromRouting(
            const TensorBase *input,
            ITensor *routing_indices,
            int descriptor_table_id,
            int top_k,
            ITensor *const *gate_outputs,
            ITensor *const *up_outputs,
            int d_model,
            int intermediate,
            const uint8_t *expert_mask = nullptr) override;

        bool groupedExpertGateUpDecodeFromRuntime(
            DeviceMoELayerRuntime *runtime_layer,
            const TensorBase *input,
            int descriptor_table_id,
            int top_k,
            ITensor *const *gate_outputs,
            ITensor *const *up_outputs,
            int d_model,
            int intermediate) override;

        /** @copydoc IMoEKernel::preparePairedRouterDecodeDescriptors */
        MoEDecodeDescriptorPublisher preparePairedRouterDecodeDescriptors(
            DeviceMoELayerRuntime *runtime_layer, int gateup_table, int down_table, int top_k) override;

        /** @copydoc IMoEKernel::prepareGroupedRuntimeDecodeLaunchState */
        bool prepareGroupedRuntimeDecodeLaunchState(
            int gateup_descriptor_table_id,
            int down_descriptor_table_id,
            int top_k,
            int d_model,
            int intermediate,
            MoEDecodeDescriptorSource descriptor_source) override;

        /** @copydoc IMoEKernel::prepareGateUpPublication */
        std::uint64_t prepareGateUpPublication(int table,int top_k,MoEGateUpPublicationPolicy policy) override;
        /** @copydoc IMoEKernel::gateUpPublicationSignature */
        std::uint64_t gateUpPublicationSignature(int table,int top_k) const override;

        /** @copydoc IMoEKernel::prepareDownPublication */
        std::uint64_t prepareDownPublication(int table,int top_k,MoEDownPublicationPolicy policy) override;
        /** @copydoc IMoEKernel::downPublicationSignature */
        std::uint64_t downPublicationSignature(int table,int top_k) const override;

        /** @copydoc IMoEKernel::prepareGroupedTableDecodeLaunchState */
        bool prepareGroupedTableDecodeLaunchState(
            const int *expert_ids,
            const float *expert_weights,
            int gateup_descriptor_table_id,
            int down_descriptor_table_id,
            int num_active,
            ITensor *const *gate_outputs,
            ITensor *const *up_outputs,
            ITensor *output,
            int d_model,
            int intermediate) override;

        /**
         * @brief Fused runtime-table single-token expert decode.
         *
         * ROCm mirrors CUDA's graph-capturable runtime path: route ids and
         * weights are read from the device-resident runtime table, temporary
         * gate/up activations live in declared MoE workspace buffers, and no
         * host routing or tensor scratch ownership is involved on replay.
         */
        bool groupedExpertDecodeFromRuntime(
            DeviceMoELayerRuntime *runtime_layer,
            const TensorBase *input,
            int gateup_descriptor_table_id,
            int down_descriptor_table_id,
            int top_k,
            ITensor *output,
            int d_model,
            int intermediate,
            MoEDecodeDescriptorSource descriptor_source =
                MoEDecodeDescriptorSource::RuntimePlacementTable,
            ITensor *canonical_route_contributions = nullptr,
            MoEExpertRouteWeighting weighting = MoEExpertRouteWeighting::LocalProjection) override;

        /**
         * @brief Execute fused workspace-native decode from device routing tensors.
         *
         * Explicit verifier routing and runtime-table routing share the same
         * ordered gate/up and down implementation after route normalization.
         */
        bool groupedExpertDecodeFromRouting(
            const TensorBase *input,
            ITensor *routing_indices,
            ITensor *routing_weights,
            int gateup_descriptor_table_id,
            int down_descriptor_table_id,
            int top_k,
            ITensor *output,
            int d_model,
            int intermediate,
            const uint8_t *expert_mask = nullptr,
            ITensor *canonical_route_contributions = nullptr,
            DeviceMoELayerRuntime *runtime_layer = nullptr,
            MoEDecodeDescriptorSource descriptor_source =
                MoEDecodeDescriptorSource::StaticDescriptorTable,
            MoEExplicitRouteDemand demand = MoEExplicitRouteDemand::PublishDecode) override;

        bool reduceCanonicalRouteContributions(
            ITensor *canonical_route_contributions,
            ITensor *output,
            int seq_len,
            int top_k,
            int d_model) override;

        bool publishSharedExpertRankBank(
            ITensor *shared_output,
            ITensor *canonical_publication,
            int seq_len,
            int top_k,
            int d_model,
            int participant_index,
            int participant_count,
            const int *device_effective_seq_len = nullptr) override;

        bool finalizeCanonicalMoEPublication(
            ITensor *input,
            ITensor *gate_inp,
            ITensor *canonical_publication,
            ITensor *routed_output,
            ITensor *shared_output,
            ITensor *combined_output,
            int seq_len,
            int top_k,
            int d_model,
            int participant_count,
            const int *device_effective_seq_len = nullptr) override;

        bool groupedExpertDownDecodeFromTable(
            ITensor *const *gate_tensors,
            ITensor *const *up_tensors,
            const int *expert_ids,
            const float *expert_weights,
            int descriptor_table_id,
            int num_active,
            ITensor *output,
            int d_model,
            int intermediate) override;

        bool groupedExpertDownDecodeFromRouting(
            ITensor *const *gate_tensors,
            ITensor *const *up_tensors,
            ITensor *routing_indices,
            ITensor *routing_weights,
            int descriptor_table_id,
            int top_k,
            ITensor *output,
            int d_model,
            int intermediate,
            const uint8_t *expert_mask = nullptr) override;

        bool groupedExpertDownDecodeFromRuntime(
            ITensor *const *gate_tensors,
            ITensor *const *up_tensors,
            DeviceMoELayerRuntime *runtime_layer,
            int descriptor_table_id,
            int top_k,
            ITensor *output,
            int d_model,
            int intermediate) override;

        bool runDeviceRebalanceController(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layers,
            const uint64_t *gathered_histograms,
            DeviceMoERebalanceStatus *status,
            const DeviceMoERebalanceConfig &config,
            DeviceMoERebalancePlanEntry *plan_entries = nullptr,
            uint32_t *plan_count = nullptr,
            uint32_t plan_capacity = 0,
            uint32_t payload_slot_capacity = 0,
            DeviceMoERebalanceCommandBufferHeader *command_header = nullptr,
            DeviceMoERebalanceWaveState *wave_state = nullptr,
            DeviceMoERebalanceGraphControllerState *controller_state = nullptr,
            uint32_t command_buffer_count = 1,
            const DeviceMoEExpertDirectoryEntry *local_transfer_slots = nullptr,
            uint32_t local_transfer_slot_count = 0,
            DeviceMoELLEPLayerPlanScratch *llep_layer_plans = nullptr,
            DeviceMoEPlacementBank *placement_plan_scratch = nullptr) override;

        bool packDeviceRebalanceHistograms(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layers,
            uint64_t *local_histograms,
            const DeviceMoERebalanceConfig &config,
            const DeviceMoERebalanceWaveState *wave_state = nullptr,
            const DeviceMoERebalanceGraphControllerState *controller_state = nullptr,
            uint32_t command_buffer_count = 1,
            uint32_t histogram_source_mask =
                moe_runtime_abi::kAllHistogramSourcesMask,
            uint64_t *previous_activation_counts = nullptr) override;

        bool packDeviceRebalanceDirectory(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layers,
            DeviceMoEExpertDirectoryEntry *local_directory,
            const DeviceMoERebalanceConfig &config) override;

        bool packDeviceRebalanceSourceDescriptors(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layers,
            const DeviceMoERebalancePlanEntry *plan_entries,
            const DeviceMoERebalanceCommandBufferHeader *command_headers,
            uint32_t plan_capacity,
            DeviceMoEExpertDirectoryEntry *local_source_descriptors,
            const DeviceMoERebalanceConfig &config,
            DeviceMoERebalanceGraphControllerState *controller_state = nullptr,
            uint32_t command_buffer_count = 1) override;

        bool projectDeviceRebalanceDomainCommands(
            const MoEKernelLaunchContext &launch,
            const DeviceMoERebalancePlanEntry *gathered_plan_entries,
            const DeviceMoERebalanceCommandBufferHeader *gathered_command_headers,
            uint32_t plan_capacity,
            DeviceMoERebalancePlanEntry *local_plan_entries,
            DeviceMoERebalanceCommandBufferHeader *local_command_headers,
            const DeviceMoERebalanceConfig &config,
            DeviceMoERebalanceStatus *status = nullptr,
            uint32_t payload_slot_capacity = 0,
            uint32_t command_buffer_count = 1,
            const DeviceMoERebalanceWaveState *gathered_wave_states = nullptr,
            DeviceMoERebalanceWaveState *local_wave_states = nullptr,
            DeviceMoELayerRuntime *runtime_layers = nullptr,
            const DeviceMoEExpertDirectoryEntry *local_transfer_slots = nullptr,
            uint32_t local_transfer_slot_count = 0,
            DeviceMoETransferSlotClaimIndex *transfer_slot_claim_index = nullptr) override;

        bool projectPrefillLeastLoadedDomainCommands(
            const MoEKernelLaunchContext &launch,
            const DeviceMoERebalancePlanEntry *gathered_plan_entries,
            const DeviceMoERebalanceCommandBufferHeader *gathered_command_headers,
            uint32_t plan_capacity,
            DeviceMoERebalancePlanEntry *local_plan_entries,
            uint32_t *local_plan_count,
            DeviceMoERebalanceCommandBufferHeader *local_command_header,
            const DeviceMoERebalanceConfig &config,
            DeviceMoERebalanceStatus *status,
            uint32_t payload_slot_capacity,
            DeviceMoELayerRuntime *runtime_layers,
            const DeviceMoEExpertDirectoryEntry *local_transfer_slots,
            uint32_t local_transfer_slot_count,
            DeviceMoETransferSlotClaimIndex *transfer_slot_claim_index,
            uint32_t command_buffer_count = 1) override;

        bool materializePrefillLeastLoadedTransferCommands(
            const MoEKernelLaunchContext &launch,
            const DeviceMoELayerRuntime *runtime_layer,
            DeviceMoERebalancePlanEntry *plan_entries,
            uint32_t *plan_count,
            uint32_t plan_capacity,
            DeviceMoERebalanceCommandBufferHeader *command_header,
            DeviceMoERebalanceStatus *status,
            const DeviceMoERebalanceConfig &config,
            uint32_t payload_slot_capacity,
            uint32_t layer_idx,
            uint32_t command_buffer_count = 1) override;

        bool materializePrefillLeastLoadedMirroredDomainCommands(
            const MoEKernelLaunchContext &launch,
            const DeviceMoELayerRuntime *runtime_layer,
            DeviceMoERebalancePlanEntry *mirrored_plan_entries,
            DeviceMoERebalanceCommandBufferHeader *mirrored_command_headers,
            uint32_t plan_capacity,
            DeviceMoERebalanceStatus *status,
            const DeviceMoERebalanceConfig &config,
            uint32_t payload_slot_capacity,
            uint32_t layer_idx) override;

        bool packDeviceRebalanceCompactPayloads(
            const MoEKernelLaunchContext &launch,
            const DeviceMoERebalancePlanEntry *plan_entries,
            const DeviceMoERebalanceCommandBufferHeader *command_headers,
            uint32_t plan_capacity,
            const DeviceMoEExpertDirectoryEntry *local_source_descriptors,
            uint8_t *local_payload,
            uint32_t local_payload_slot_count,
            uint64_t payload_slot_bytes,
            const DeviceMoERebalanceConfig &config,
            DeviceMoERebalanceApplyStatus *status,
            DeviceMoERebalanceGraphControllerState *controller_state = nullptr,
            uint32_t command_buffer_count = 1) override;

        bool packDeviceRebalanceCollectivePayloads(
            const MoEKernelLaunchContext &launch,
            const DeviceMoERebalancePlanEntry *gathered_plan_entries,
            const DeviceMoERebalanceCommandBufferHeader *gathered_command_headers,
            uint32_t plan_capacity,
            const DeviceMoEExpertDirectoryEntry *local_directory,
            uint8_t *local_payload,
            uint32_t local_payload_slot_count,
            uint64_t payload_slot_bytes,
            const DeviceMoERebalanceConfig &config,
            DeviceMoERebalanceApplyStatus *status,
            DeviceMoERebalanceGraphControllerState *controller_state = nullptr,
            uint32_t command_buffer_count = 1) override;

        bool unpackDeviceRebalanceCollectivePayloads(
            const MoEKernelLaunchContext &launch,
            const DeviceMoERebalancePlanEntry *plan_entries,
            const uint32_t *plan_count,
            uint32_t plan_capacity,
            const DeviceMoERebalanceCommandBufferHeader *command_header,
            const uint8_t *gathered_payload,
            uint32_t local_payload_slot_count,
            uint64_t payload_slot_bytes,
            DeviceMoEExpertDirectoryEntry *local_transfer_slots,
            uint32_t local_transfer_slot_count,
            const DeviceMoERebalanceConfig &config,
            DeviceMoERebalanceApplyStatus *status,
            DeviceMoERebalanceArrivalScratch *arrival_scratch,
            uint32_t command_buffer_count = 1) override;

        bool initializeDeviceRebalanceGraphController(
            const MoEKernelLaunchContext &launch,
            DeviceMoERebalanceGraphControllerState *controller_state,
            const DeviceMoERebalanceConfig &config) override;

        bool resetDeviceRebalanceGraphTransactionForRequest(
            const MoEKernelLaunchContext &launch,
            DeviceMoERebalanceGraphControllerState *controller_state,
            DeviceMoERebalanceCommandBufferHeader *command_headers,
            DeviceMoERebalanceWaveState *wave_states,
            uint32_t *plan_counts,
            uint32_t command_buffer_count,
            const DeviceMoERebalanceConfig &config) override;

        bool publishDeviceRebalanceTransferComplete(
            const MoEKernelLaunchContext &launch,
            DeviceMoERebalanceGraphControllerState *controller_state,
            const DeviceMoERebalanceCommandBufferHeader *command_header,
            const DeviceMoERebalanceWaveState *wave_state,
            const DeviceMoERebalanceApplyStatus *copy_status,
            const DeviceMoERebalancePlanEntry *plan_entries,
            uint32_t plan_capacity,
            const DeviceMoERebalanceApplyStatus *gathered_copy_status,
            const DeviceMoERebalanceConfig &config,
            uint32_t command_buffer_count = 1) override;

        bool applyReadyDeviceRebalanceWave(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layers,
            const DeviceMoERebalancePlanEntry *plan_entries,
            const uint32_t *plan_count,
            uint32_t plan_capacity,
            const DeviceMoEExpertDirectoryEntry *local_transfer_slots,
            uint32_t local_transfer_slot_count,
            const DeviceMoERebalanceConfig &config,
            DeviceMoERebalanceApplyStatus *status,
            DeviceMoERebalanceGraphControllerState *controller_state,
            DeviceMoERebalanceCommandBufferHeader *command_header = nullptr,
            int target_layer = -1,
            uint32_t command_buffer_count = 1,
            const DeviceMoEOverlayEpochStatus *overlay_reservation_status = nullptr) override;

        bool applyDeviceRebalanceArrivals(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layers,
            const DeviceMoERebalancePlanEntry *plan_entries,
            const uint32_t *plan_count,
            uint32_t plan_capacity,
            const DeviceMoEExpertDirectoryEntry *local_transfer_slots,
            uint32_t local_transfer_slot_count,
            const DeviceMoERebalanceConfig &config,
            DeviceMoERebalanceApplyStatus *status,
            const DeviceMoERebalanceCommandBufferHeader *command_header = nullptr,
            int target_layer = -1) override;

        // =================================================================
        // Phase 3: Device-side token grouping (prefill optimization)
        // =================================================================

        bool groupTokensByExpertDevice(
            const int *d_routing_indices,
            const float *d_routing_weights,
            int seq_len, int num_experts, int top_k,
            int *d_expert_offsets,
            int *d_expert_counts,
            int *d_grouped_token_indices,
            float *d_grouped_weights) override;

        bool groupPrefillRoutes(
            DeviceMoELayerRuntime *runtime_layer,
            ITensor *routing_indices, ITensor *routing_weights,
            int current_tokens, int max_tokens,
            int num_experts, int top_k,
            bool filter_to_local_runtime_experts = false,
            bool retain_routes_for_deferred_commit = false) override;

        /**
         * @brief Rebuild grouped rows for focused assignment diagnostics.
         *
         * Production execution publishes descriptors, active ids, and inverse
         * mapping through publishCompleteGroupedPrefillPlanFromRuntimeAssignments().
         * This concrete-only entrypoint exists so integration tests can isolate
         * the stable grouping algorithm without manufacturing descriptor tables;
         * it is intentionally absent from IMoEKernel and execution-stage code.
         */
        bool regroupPrefillRoutesForDiagnostics(
            DeviceMoELayerRuntime *runtime_layer,
            int current_tokens,
            int max_tokens,
            int num_experts,
            int top_k,
            bool retain_routes_for_deferred_commit = false);

        /** @copydoc IMoEKernel::publishCompleteGroupedPrefillPlanFromRouter */
        bool publishCompleteGroupedPrefillPlanFromRouter(
            DeviceMoELayerRuntime *runtime_layer,
            ITensor *routing_indices,
            ITensor *routing_weights,
            int current_tokens,
            int max_tokens,
            int num_experts,
            int top_k,
            int gateup_desc_table_id,
            int down_desc_table_id,
            bool filter_to_local_runtime_experts,
            MoEGroupedPlanDemand demand = MoEGroupedPlanDemand::OrdinaryPrefill,
            DeviceMoEProjectionSet expected_projections = DeviceMoEProjectionSet::CompleteExpert) override;

        /** @copydoc IMoEKernel::publishCompleteGroupedPrefillPlanFromRuntimeAssignments */
        bool publishCompleteGroupedPrefillPlanFromRuntimeAssignments(
            DeviceMoELayerRuntime *runtime_layer,
            int current_tokens,
            int max_tokens,
            int num_experts,
            int top_k,
            int gateup_desc_table_id,
            int down_desc_table_id,
            MoEGroupedPlanDemand demand = MoEGroupedPlanDemand::OrdinaryPrefill,
            DeviceMoEProjectionSet expected_projections = DeviceMoEProjectionSet::CompleteExpert) override;

        bool commitGroupedVerifierHistograms(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layer,
            const int32_t *accepted_state_counts_device,
            const int32_t *publication_ok_flags_device,
            int request_count,
            int rows_per_request,
            int total_rows,
            int num_experts,
            int top_k) override;

        bool commitGroupedVerifierHistogramsBatch(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layers,
            int layer_count,
            size_t layer_stride_bytes,
            const int32_t *accepted_state_counts_device,
            const int32_t *publication_ok_flags_device,
            int request_count,
            int rows_per_request,
            int total_rows,
            int num_experts,
            int top_k) override;

        bool assignPrefillRoutesLeastLoadedResident(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layer,
            int current_tokens, int max_tokens,
            int num_experts, int top_k,
            const int32_t *absolute_position_ids_device,
            const int32_t *active_row_count_device) override;

        bool planPrefillRoutesLeastLoadedCurrentBatch(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layer,
            int current_tokens, int max_tokens,
            int num_experts, int top_k,
            const least_loaded_ep::LeastLoadedExpertAssignmentConfig &config) override;

        bool assignPrefillRoutesFromLeastLoadedCurrentBatchPlanNoTransfers(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layer,
            int current_tokens, int max_tokens,
            int num_experts, int top_k) override;

        bool assignPrefillRoutesFromLeastLoadedCurrentBatchPlanAfterTransfers(
            const MoEKernelLaunchContext &launch,
            DeviceMoELayerRuntime *runtime_layer,
            int current_tokens, int max_tokens,
            int num_experts, int top_k,
            const DeviceMoERebalanceStatus *transfer_status,
            const DeviceMoERebalanceApplyStatus *apply_status) override;

        bool gatherPrefillExpertBatchFromRuntime(
            DeviceMoELayerRuntime *runtime_layer,
            ITensor *hidden, ITensor *batch_buffer,
            int expert_id, int max_tokens, int d_model) override;

        bool scatterPrefillExpertResultsFromRuntime(
            ITensor *output, ITensor *expert_results,
            DeviceMoELayerRuntime *runtime_layer,
            int expert_id, int max_tokens, int d_model) override;

        // =================================================================
        // Phase 5: Fully-grouped MoE prefill pipeline (graph-capturable)
        // =================================================================

        bool prepareExpertGroupsAsync(
            ITensor *routing_indices, ITensor *routing_weights,
            int seq_len, int num_experts, int top_k) override;

        bool prepareExpertGroupsAsyncUsingPublishedMask(
            ITensor *routing_indices, ITensor *routing_weights,
            int seq_len, int num_experts, int top_k) override;

        bool updateGroupedPrefillExpertMask(
            const uint8_t *expert_mask,
            int num_experts) override;

        /** @copydoc IMoEKernel::prepareSharedExpertPrefillGroup */
        bool prepareSharedExpertPrefillGroup(DeviceRowRange rows,
            MoESharedExpertGroupKind kind = MoESharedExpertGroupKind::Ordinary) override;

        /** @copydoc IMoEKernel::prepareOriginalM1HiddenQ8Publication */
        bool prepareOriginalM1HiddenQ8Publication(const TensorBase*,DeviceRowRange) override;
        /** @copydoc IMoEKernel::originalM1HiddenQ8BindingSignature */
        std::uint64_t originalM1HiddenQ8BindingSignature() const override;
        /** @copydoc IMoEKernel::bindRouterQ8HiddenPublication */
        bool bindRouterQ8HiddenPublication(
            std::shared_ptr<MoERouterQ8HiddenPublication> publication,
            MoERouterQ8PublicationAccess access) override;

        /** @copydoc IMoEKernel::exportGroupedPrefillIntermediates */
        bool exportGroupedPrefillIntermediates(
            const MoEGroupedIntermediateLayout &layout,
            const std::int32_t *route_participants, ITensor *packet, int participant) override;

        /** @copydoc IMoEKernel::importGroupedPrefillIntermediates */
        bool importGroupedPrefillIntermediates(
            const MoEGroupedIntermediateLayout &layout,
            const std::int32_t *route_participants, ITensor *packets) override;

        /** @copydoc IMoEKernel::exportCompactGroupedPrefillIntermediates */
        bool exportCompactGroupedPrefillIntermediates(
            const MoEGroupedIntermediateLayout &layout,
            const DeviceMoELayerRuntime &runtime, ITensor *packet,
            std::uint64_t *packet_bytes) override;

        /** @copydoc IMoEKernel::importCompactGroupedPrefillIntermediates */
        bool importCompactGroupedPrefillIntermediates(
            const MoEGroupedIntermediateLayout &layout,
            const std::int32_t *route_participants, ITensor *packet,
            std::size_t packet_byte_offset, const std::uint64_t *packet_bytes, int participant) override;

        /** @copydoc IMoEKernel::prepareOwnerGateUpCaptureBinding */
        std::uint64_t prepareOwnerGateUpCaptureBinding(int table, int rows, std::uint64_t expected_intent) override;
        /** @copydoc IMoEKernel::ownerGateUpCaptureBindingSignature */
        [[nodiscard]] std::uint64_t ownerGateUpCaptureBindingSignature(int table, int rows) const override;

        /** @copydoc IMoEKernel::executeGroupedPrefillProjection */
        bool executeGroupedPrefillProjection(
            ITensor *hidden, ITensor *output,
            int gateup_desc_table_id,
            int down_desc_table_id,
            int seq_len, int d_model, int intermediate,
            int num_experts, int top_k,
            const MoEPrefillProjectionExecution &execution,
            ITensor *canonical_route_contributions = nullptr) override;

        /** @copydoc IMoEKernel::executeGroupedPrefillProjectionFromPublishedRuntimePlan */
        bool executeGroupedPrefillProjectionFromPublishedRuntimePlan(
            DeviceMoELayerRuntime *device_runtime_layer,
            const DeviceMoELayerRuntime &runtime_host_layer,
            ITensor *hidden, ITensor *output,
            int gateup_desc_table_id,
            int down_desc_table_id,
            int seq_len, int d_model, int intermediate,
            int num_experts, int top_k,
            const MoEPrefillProjectionExecution &execution,
            ITensor *canonical_route_contributions = nullptr) override;

        /**
         * @brief Consume the already published grouped IntermediateShard plan and shared model source in two native nodes.
         * The original routed count/descriptor owner remains this kernel instance.
         * @param device_runtime_layer Original captured runtime layer record.
         * @param runtime_host_layer Immutable metadata for its original workspace addresses.
         * @param hidden Exact original mixed input and router Q8 source.
         * @param gate_id Original grouped gate/up descriptor slot.
         * @param down_id Original grouped down descriptor slot.
         * @param route_partials Exact original canonical router-slot accumulator bank.
         * @param publication Original shared prepared roles and participant-local accumulator destinations.
         * @return Whether the exact two native nodes were submitted.
         */
        bool executeGroupedFFNFrontierFromPublishedRuntimePlan(DeviceMoELayerRuntime* device_runtime_layer,
            const DeviceMoELayerRuntime& runtime_host_layer,ITensor* hidden,int gate_id,int down_id,
            ITensor* route_partials,const rocm::grouped_ffn::LocalPublication& publication);

        bool hasGroupedPrefillScratchCapacity(int total_slots, int d_model, int intermediate) const
        {
            return total_slots <= prefill_slots_cap_ &&
                   d_model <= prefill_d_model_cap_ &&
                   intermediate <= prefill_intermediate_cap_;
        }

        bool hasGroupingBufferCapacity(int total_slots, int num_experts) const
        {
            return total_slots <= group_slots_cap_ &&
                   num_experts <= group_experts_cap_ &&
                   d_write_heads_ != nullptr &&
                   num_experts <= max_write_heads_experts_;
        }

        // =================================================================
        // ITensorKernel interface
        // =================================================================

        bool supports_device(int device_idx) const override
        {
            return device_idx >= 0; // GPU only
        }

        KernelSnapshotInfo getKernelSnapshotInfo() const override
        {
            return KernelSnapshotInfo::passthrough();
        }

        /// Propagate a validated stream binding to the child hipBLAS kernel.
        void bindGPUStream(ExplicitGPUStream stream) override
        {
            ROCmKernelBase::bindGPUStream(stream);
            syncBlasStream();
        }

        /// Explicitly end both parent and child borrowed-stream lifetimes.
        void clearGPUStreamBinding() override;

    private:
        float swiglu_limit_ = 0.0f;
        MoERouterScoringPolicy router_scoring_; ///< Installed router scoring (Softmax by default).
        /**
         * @brief Shared fused decode implementation after route metadata is resolved.
         *
         * @param runtime_layer Device runtime placement table when runtime
         *        descriptors are selected; null for static descriptor tables.
         * @param device_expert_ids Device-owned normalized expert ids.
         * @param device_weights Device-owned route weights.
         * @param use_runtime_descriptors Select mutable placement descriptors
         *        instead of immutable descriptor tables.
         * @param allow_router_q8_reuse True only when this route source owns
         *        the matching router quantization publication.
         * @param counter_source Stable perfstats source label.
         */
        bool groupedExpertDecodeResolved(
            DeviceMoELayerRuntime *runtime_layer,
            const TensorBase *input,
            int gateup_descriptor_table_id,
            int down_descriptor_table_id,
            int top_k,
            ITensor *output,
            int d_model,
            int intermediate,
            const int *device_expert_ids,
            const float *device_weights,
            MoEDecodeDescriptorSource descriptor_source,
            bool allow_router_q8_reuse,
            const char *counter_source,
            ITensor *canonical_route_contributions,
            MoEExpertRouteWeighting weighting = MoEExpertRouteWeighting::LocalProjection);

        static constexpr std::size_t kRuntimePointerArrayMaxTopK = 16;
        static constexpr std::size_t kRuntimePointerArrayTableSlots = 1024;
        static constexpr std::size_t kRuntimePointerArrayWorkspaceScopes = 3;
        static constexpr std::size_t kRuntimePointerArrayWorkspaceEntries =
            kRuntimePointerArrayTableSlots * kRuntimePointerArrayWorkspaceScopes;

        /**
         * @brief Stable graph-capture slot bands for grouped decode pointer arrays.
         *
         * Table decode, two-step runtime decode, and fused runtime decode can
         * target different scratch/output buffers while sharing immutable
         * descriptor tables. HIP graphs capture the pointer-array address, so
         * each graph-local kernel owns an exclusive role-and-scope lease.
         */
        enum class RuntimePointerArrayScope : std::size_t
        {
            TableDecode = 0,
            RuntimeTwoStep = 1,
            RuntimeFused = 2,
        };

        /** @brief Share the original descriptor/count/scratch binding with the qualified local FFN publication. */
        bool executeGroupedRuntimeProjection(DeviceMoELayerRuntime *device_runtime_layer,
            const DeviceMoELayerRuntime &runtime_host_layer, ITensor *hidden, ITensor *output,
            int gateup_desc_table_id,int down_desc_table_id,int seq_len,int d_model,int intermediate,
            int num_experts,int top_k,const MoEPrefillProjectionExecution &execution,
            ITensor *canonical_route_contributions,const rocm::grouped_ffn::LocalPublication* frontier);

        void syncBlasStream();
        bool ensureStagingCapacity(int count);
        /**
         * @brief Bind persistent scratch for one ordered grouped-decode transaction.
         *
         * The down projection computes every route independently and then folds
         * route rows in router order.  Supplying both projection dimensions here
         * makes the route-contribution arena part of the capture-time workspace
         * contract instead of a dynamic launch-time allocation.
         */
        bool ensureGroupedDecodeCapacity(
            int num_active,
            int intermediate,
            int d_model);
        /**
         * @brief Bind persistent input and ordered gate/up split-K scratch.
         * @param num_active Maximum route rows launched together.
         * @param d_model Input width used by hidden-row Q8 quantization.
         * @param intermediate Gate/up output width stored in every partial row.
         * @return Whether all graph-stable workspace buffers satisfy the shape.
         *
         * Input and output widths are deliberately separate.  Using `d_model`
         * for the split-K output capacity over-reserves ordinary Qwen decode and
         * breaks the workspace BOM even though the planner correctly sizes the
         * partials from the gate/up output width.
         */
        bool ensureGroupedGateUpCapacity(
            int num_active,
            int d_model,
            int intermediate);
        /**
         * @brief Publish or resolve immutable gate/up expert ids for one graph owner.
         *
         * Warmup publishes on the exact HIP stream into an exclusive persistent
         * slot. Capture is lookup-only so it cannot allocate or stage host data.
         */
        bool resolveFixedTableGateUpMetadata(
            std::size_t persistent_descriptor_slot,
            RuntimePointerArrayScope scope,
            const int *expert_ids,
            int num_active,
            const int **device_expert_ids);
        /**
         * @brief Publish or resolve immutable down expert ids and weights.
         *
         * The metadata shares the down pointer-table owner's physical slot and
         * remains immutable for the captured graph lifetime. Dynamic routes
         * must use the device-routed interface instead.
         */
        bool resolveFixedTableDownMetadata(
            std::size_t persistent_descriptor_slot,
            RuntimePointerArrayScope scope,
            const int *expert_ids,
            const float *expert_weights,
            int num_active,
            const int **device_expert_ids,
            const float **device_expert_weights);
        bool isDecodeGraphCaptureActive() const;
        bool rejectDecodeStagingDuringCapture(const char *context) const;
        bool stageRuntimeGateUpPointerArrays(
            std::size_t persistent_descriptor_slot,
            RuntimePointerArrayScope scope,
            int top_k,
            const std::array<float *, kRuntimePointerArrayMaxTopK> &gate_ptrs,
            const std::array<float *, kRuntimePointerArrayMaxTopK> &up_ptrs,
            float ***d_gate_ptrs,
            float ***d_up_ptrs);
        bool stageRuntimeDownPointerArrays(
            std::size_t persistent_descriptor_slot,
            RuntimePointerArrayScope scope,
            int top_k,
            const std::array<const float *, kRuntimePointerArrayMaxTopK> &gate_ptrs,
            const std::array<const float *, kRuntimePointerArrayMaxTopK> &up_ptrs,
            const float ***d_gate_ptrs,
            const float ***d_up_ptrs);
        bool runtimePointerWorkspaceSlot(
            std::size_t persistent_descriptor_slot,
            RuntimePointerArrayScope scope,
            MoERuntimePointerArrayRole role,
            MoERuntimePointerWorkspaceAccess access,
            std::size_t *workspace_slot,
            const char *context);
        bool ensureSharedGateScratchCapacity(int seq_len);
        bool ensureRouteBufferCapacity(size_t logits_count);
        bool ensureRouteLogitsPartialsCapacity(size_t partial_count);
        /**
         * @brief Bind row-major Q8 router publication scratch for a prefill bucket.
         *
         * The same graph-stable workspace is shared by serial decode, grouped
         * MTP verification, and ordinary prefill.  Sizing by the declared row
         * bucket lets production prefill use the batch-invariant grouped router
         * without a verifier-only four-row ceiling or a hot-path allocation.
         */
        bool ensureRouterQ8HiddenScratchCapacity(int rows, int d_model);
        /**
         * @brief Invalidate the router-to-expert Q8 hidden publication.
         *
         * The ROCm MoE kernel is shared by router and expert stages.  Any route
         * that does not produce Q8 hidden rows must revoke the previous
         * publication before an expert stage can inspect it; matching only the
         * arena pointer is insufficient because graph buffers are deliberately
         * reused across layers and decode steps.
         */
        void invalidateRouterQ8HiddenPublication() noexcept;

        /**
         * @brief Bind required original-Q8 scratch before capture, rejecting geometry drift.
         * @param rows Immutable physical rows. @param width Original hidden width.
         * @param top_k Admitted route width used by the existing CUDA scratch owner.
         * @return Whether the explicit grouped-consumer contract is satisfied.
         */
        bool prepareRequiredRouterQ8Hidden(int rows, int width, int top_k);

        /**
         * @brief Record original-FP32 quantization only for a declared consumer.
         * @param source Original FP32 hidden. @param rows Physical row capacity.
         * @param width Hidden width. @param top_k Admitted route width.
         * @param live_rows Device-owned live prefix, never downloaded.
         * @return Whether preparation and publication succeeded.
         */
        bool publishRequiredRouterQ8Hidden(const float *source, int rows,
            int width, int top_k, const int *live_rows);


        /**
         * @brief Publish Q8 hidden rows produced by the immediately preceding router.
         *
         * @param source FP32 device row base that was quantized by the router.
         * @param rows Number of contiguous source rows in the Q8 scratch.
         * @param recorded_during_capture True when the producer launch was
         *        recorded into the currently active HIP graph rather than run
         *        eagerly.
         * @param router_basis Actual router transformation; Original for hidden-only publication.
         */
        void publishRouterQ8Hidden(
            const float *source,
            int rows,
            bool recorded_during_capture,
            RouterQ8Basis router_basis) noexcept;

        /**
         * @brief Test whether grouped gate/up may consume the router Q8 rows.
         *
         * A capture-recorded publication is valid only while that same capture
         * is active.  Once capture ends, its kernels have not executed yet and
         * host-side eager code must not mistake old scratch bytes for the
         * recorded producer's output.
         */
        bool canReuseRouterQ8Hidden(
            const float *source,
            int rows,
            int d_model) const;
        bool bindWorkspaceBuffer(void **ptr, const char *name, size_t bytes, const char *context);

        /**
         * @brief Resolve one fixed-stride grouped descriptor-table slot.
         *
         * The graph stores routed tables with one descriptor per model expert
         * beside singleton shared-expert tables.  Slot addresses therefore
         * cannot use the current table's width: doing so places a one-expert
         * table inside a previously published routed table.  This helper
         * derives the maximum-expert stride from the graph-owned workspace and
         * validates the requested table width before returning its device
         * address.
         *
         * @param buffer_name Workspace buffer containing one descriptor role.
         * @param slot Stable descriptor-table slot selected by the registry.
         * @param num_experts Number of live descriptors in this table.
         * @param device_descs Receives the beginning of the isolated slot.
         * @param context Diagnostic operation name used on validation failure.
         * @return True when the complete table fits in an isolated slot.
         */
        bool bindGroupedDescriptorTableSlot(
            const char *buffer_name,
            std::size_t slot,
            int num_experts,
            DeviceNativeQuantisedMatrixDesc **device_descs,
            const char *context);

        void clearWorkspaceScratchBindings() noexcept;
        bool rebindGroupedDescriptorTablesToWorkspace(const char *context);
        struct RouterQ8GateCacheEntry;
        const RouterQ8GateCacheEntry *getOrCreateQ8RouterGateCache(
            const float *gate_device_ptr,
            int d_model,
            int num_experts);

        /**
         * @brief Produce router logits and publish final FP32 route tensors.
         *
         * The intermediate logits remain in graph-stable workspace. The final
         * expert IDs and weights are written directly into caller-owned tensors
         * by the production decode-equivalent softmax/top-k kernel. This makes
         * the producer/output relationship explicit and excludes post-router
         * conversion kernels and device-to-device copies from captured replay.
         *
         * @param hidden Device FP32 hidden rows.
         * @param gate_weights Device gate matrix in @p gate_type.
         * @param gate_type Native gate tensor type.
         * @param seq_len Number of physical rows in the launch.
         * @param d_model Hidden width.
         * @param num_experts Router output width.
         * @param top_k Number of routes published per row.
         * @param normalize_weights Whether selected weights are renormalized.
         * @param output_indices Caller-owned FP32 expert IDs.
         * @param output_weights Caller-owned FP32 selected weights.
         * @param device_effective_seq_len Optional device scalar masking padded rows.
         * @param owned Optional compact row destination; complete outputs are then unused.
         * @return True when both router kernels were enqueued successfully.
         */
        bool routeCore(const float *hidden, const void *gate_weights, TensorType gate_type,
                       int seq_len, int d_model, int num_experts, int top_k,
                       bool normalize_weights,
                       float *output_indices, float *output_weights,
                       const int *device_effective_seq_len = nullptr,
                       const MoERouterOwnedRowOutputs *owned = nullptr);
        bool routeWithTensorsImpl(
            ITensor *hidden, ITensor *gate_weights,
            int seq_len, int d_model, int num_experts, int top_k,
            bool normalize_weights,
            ITensor *output_indices, ITensor *output_weights,
            MoERoutingResult &host_result,
            const int *device_effective_seq_len,
            const char *context);

        /**
         * @brief Workspace-owned grouped descriptor bytes and readiness edge.
         *
         * Every graph-local HIP kernel adopts this exact publication on its
         * explicit stream. Descriptor capacity therefore scales with unique
         * prepared weights rather than prefill-bucket or MTP-depth graph count.
         */
        struct GroupedDescriptorWorkspacePublication
        {
            void *ready_event = nullptr;
            void *primary_descs = nullptr;
            void *secondary_descs = nullptr;
            std::size_t workspace_slot = 0;
        };

        struct GateUpLastProducerBinding;
        std::unordered_map<int,std::shared_ptr<GateUpLastProducerBinding>> gate_up_last_producer_;
        /** @brief Borrow only a fully validated prepared M1 counter view for this original table. */
        const NativeTileCompletionView* gateUpCompletionForCall(int table,int top_k) const;
        /** @brief Immutable original down/route counter lease and source/table seals. */
        struct DownLastProducerBinding;
        std::unordered_map<int,std::shared_ptr<DownLastProducerBinding>> down_last_producer_;
        /** @return Validated original two-level publication view, or null for explicit Staged. */
        const NativeDownCompletionView* downCompletionForCall(int table,int top_k) const;

        struct GroupedDownDescriptorTable
        {
            DeviceNativeQuantisedMatrixDesc *device_descs = nullptr;
            DeviceMoEFloatingMatrixDesc *device_floating_descs = nullptr;
            std::shared_ptr<GroupedDescriptorWorkspacePublication>
                workspace_publication;
            std::vector<DeviceNativeQuantisedMatrixDesc> host_descs;
            std::vector<DeviceMoEFloatingMatrixDesc> host_floating_descs;
            int num_experts = 0;
            int d_model = 0;
            int intermediate = 0;
            uint8_t codebook_id = 0;
            uint32_t codebook_mask = 0;
            uint32_t policy_codebook_mask = 0;
            MoEDecodeDescriptorSource descriptor_source =
                MoEDecodeDescriptorSource::StaticDescriptorTable;
            DeviceMoEWeightFormat weight_format = DeviceMoEWeightFormat::NativeQuantised;
            std::size_t workspace_slot = 0;
            /** Original source authority is metadata only; no engines or placement reader is retained. */
            MoEIntermediateShardDescriptorDeclaration original_family;
            bool valid = false;

            /** @return Whether the selected descriptor family has device storage. */
            [[nodiscard]] bool deviceReady() const noexcept
            {
                return weight_format == DeviceMoEWeightFormat::NativeQuantised
                           ? device_descs != nullptr
                           : deviceMoEWeightFormatIsFloating(weight_format) &&
                                 device_floating_descs != nullptr;
            }
        };

        struct GroupedGateUpDescriptorTable
        {
            DeviceNativeQuantisedMatrixDesc *device_gate_descs = nullptr;
            DeviceNativeQuantisedMatrixDesc *device_up_descs = nullptr;
            DeviceMoEFloatingMatrixDesc *device_floating_gate_descs = nullptr;
            DeviceMoEFloatingMatrixDesc *device_floating_up_descs = nullptr;
            std::shared_ptr<GroupedDescriptorWorkspacePublication>
                workspace_publication;
            std::vector<DeviceNativeQuantisedMatrixDesc> host_gate_descs;
            std::vector<DeviceNativeQuantisedMatrixDesc> host_up_descs;
            std::vector<DeviceMoEFloatingMatrixDesc> host_floating_gate_descs;
            std::vector<DeviceMoEFloatingMatrixDesc> host_floating_up_descs;
            int num_experts = 0;
            int d_model = 0;
            int intermediate = 0;
            uint8_t codebook_id = 0;
            uint32_t codebook_mask = 0;
            uint32_t policy_codebook_mask = 0;
            MoEDecodeDescriptorSource descriptor_source =
                MoEDecodeDescriptorSource::StaticDescriptorTable;
            DeviceMoEWeightFormat weight_format = DeviceMoEWeightFormat::NativeQuantised;
            std::size_t workspace_slot = 0;
            /** Original source authority is metadata only; no engines or placement reader is retained. */
            MoEIntermediateShardDescriptorDeclaration original_family;
            bool valid = false;

            std::optional<rocm::MoERouteOwnedGateUpAdmission> owner_m1_admission;
                ///< Cold graph-local capability; no device state or separate allocation ownership.
            std::uint64_t owner_m1_intent = 0; ///< Exact immutable declaration signature; zero retains ordinary dispatch.

            /** @return Whether both selected descriptor tables are resident. */
            [[nodiscard]] bool deviceReady() const noexcept
            {
                return weight_format == DeviceMoEWeightFormat::NativeQuantised
                           ? device_gate_descs != nullptr && device_up_descs != nullptr
                           : deviceMoEWeightFormatIsFloating(weight_format) &&
                                 device_floating_gate_descs != nullptr &&
                                 device_floating_up_descs != nullptr;
            }
        };

        /**
         * @brief Borrow the already-prepared owner-only M1 capability before any public GPU work.
         * @param table Original table handle; no representative/foreign table is substituted.
         * @param rows Physical row count for this invocation.
         * @param execution Actual projection phase; complete/down operations retain their own policy.
         * @param shape Actual named gate/up axes checked against frozen table/capability identity.
         * @return Explicit immutable capability for the declared model operation, otherwise null.
         * @throws std::logic_error For a missing/stale/mismatched required model binding.
         */
        [[nodiscard]] const rocm::MoERouteOwnedGateUpAdmission *ownerGateUpAdmissionForCall(
            int table, int rows, const MoEPrefillProjectionExecution &execution,
            rocm::MoERouteOwnedProjectionShape shape) const;
        /**
         * @brief Publish accepted model host-submission evidence after the complete raw call succeeds.
         * @param completed Caller-owned completed launch set, never a live device/replay ledger.
         * @param intent Exact immutable table intent included in model capture identity.
         */
        void recordOwnerGateUpCaptureSubmissions(const rocm::MoERouteOwnedGateUpLaunchSet &completed,
                                               std::uint64_t intent) const;

        /**
         * @brief Publish or adopt one exact down-descriptor table.
         */
        bool publishGroupedDownDescriptorTable(
            GroupedDownDescriptorTable &table,
            const char *context);

        /**
         * @brief Publish or adopt one exact paired gate/up descriptor table.
         */
        bool publishGroupedGateUpDescriptorTable(
            GroupedGateUpDescriptorTable &table,
            const char *context);

        /**
         * @brief Workspace-owned immutable HIP router-weight publication.
         *
         * A model gate conversion belongs to the workspace allocation rather
         * than any graph-local kernel object. The readiness event provides the
         * only setup-time ordering edge needed when another graph first adopts
         * the immutable bytes on a different explicit stream.
         */
        struct RouterGateWorkspacePublication
        {
            void *ready_event = nullptr;
            void *primary_weights = nullptr;
            void *scales = nullptr;
            std::size_t workspace_slot = 0;
        };

        struct RouterQ8GateCacheEntry
        {
            DeviceResidentRouterGateCacheKey key{};
            int blocks_per_row = 0;
            size_t element_count = 0;
            size_t scale_count = 0;
            int8_t *d_gate_weights_q8 = nullptr;
            float *d_gate_scales = nullptr;
            std::shared_ptr<RouterGateWorkspacePublication> workspace_publication;
            std::size_t workspace_slot = 0;
        };

        /**
         * @brief Warmup readiness for graph-owned grouped-decode pointer slots.
         *
         * HIP graph replay captures the device address of the pointer-array slot,
         * not the host pointer values.  ROCm therefore uses deterministic scoped
         * slots and refuses capture until warmup has staged the requested slot
         * through the declared MoE workspace.  The booleans are intentionally
         * just readiness markers; pointer values are not cached on the kernel
         * object.
         */
        std::array<bool, kRuntimePointerArrayWorkspaceEntries> gateup_pointer_slot_ready_{};
        std::array<bool, kRuntimePointerArrayWorkspaceEntries> down_pointer_slot_ready_{};
        /** Exclusive mutable pointer slots, independent of shared weight descriptors. */
        MoERuntimePointerWorkspaceOwners runtime_pointer_workspace_owners_;

        /** Host identity retained for one immutable fixed-table gate/up slot. */
        struct FixedGateUpMetadataState
        {
            std::array<int, kRuntimePointerArrayMaxTopK> expert_ids{};
            int num_active = 0;
        };
        /** Host identity retained for one immutable fixed-table down slot. */
        struct FixedDownMetadataState
        {
            std::array<int, kRuntimePointerArrayMaxTopK> expert_ids{};
            std::array<float, kRuntimePointerArrayMaxTopK> expert_weights{};
            int num_active = 0;
        };
        std::unordered_map<std::size_t, FixedGateUpMetadataState>
            fixed_gateup_metadata_states_;
        std::unordered_map<std::size_t, FixedDownMetadataState>
            fixed_down_metadata_states_;

        int device_ordinal_;
        std::unique_ptr<rocm::HipBLASGemmKernel> blas_gemm_;

        // Device-resident expert mask used by asynchronous grouped routing.
        uint8_t *d_group_expert_mask_ = nullptr; ///< [max_experts_] for masked async grouping
        std::shared_ptr<PersistentWorkspaceSlotLease> group_expert_mask_workspace_lease_;
        int group_expert_mask_cap_ = 0;
        uint64_t group_expert_mask_hash_ = 0;
        int group_expert_mask_num_experts_ = 0;
        int group_expert_mask_active_experts_ = 0;
        bool group_expert_mask_published_ = false;

        // Phase 3: write_heads scratch buffer for token grouping
        int *d_write_heads_ = nullptr; ///< [max_write_heads_experts_] on device
        int max_write_heads_experts_ = 0;

        // Staging buffers for tensor-aware gather/scatter (H2D of small host arrays)
        int *d_staging_indices_ = nullptr;   ///< [staging_capacity_] ints on device
        float *d_staging_weights_ = nullptr; ///< [staging_capacity_] floats on device
        int staging_capacity_ = 0;

        // Grouped decode staging for ROCm native-quantised MoE down path.
        const float **d_grouped_gate_ptrs_ = nullptr;
        const float **d_grouped_up_ptrs_ = nullptr;
        int *d_grouped_expert_ids_ = nullptr;
        float *d_grouped_decode_weights_ = nullptr;
        DeviceNativeQuantisedMatrixDesc *d_grouped_down_descs_ = nullptr;
        int8_t *d_grouped_swiglu_int8_ = nullptr;
        float *d_grouped_swiglu_scales_ = nullptr;
        /** `[KB][route][N]` ordered split-K scratch; KB plane zero is reusable route output. */
        float *d_grouped_down_partials_ = nullptr;
        int grouped_decode_active_cap_ = 0;
        int grouped_decode_intermediate_cap_ = 0;
        int grouped_decode_d_model_cap_ = 0;
        std::vector<GroupedDownDescriptorTable> grouped_down_desc_tables_;

        // Grouped decode staging for ROCm native-quantised MoE gate/up path.
        float **d_grouped_gate_output_ptrs_ = nullptr;
        float **d_grouped_up_output_ptrs_ = nullptr;
        int *d_grouped_gateup_expert_ids_ = nullptr;
        int8_t *d_grouped_hidden_int8_ = nullptr;
        float *d_grouped_hidden_scales_ = nullptr;
        /** `[KB][route][N]` gate partials using the serial-M1 partition topology. */
        float *d_grouped_gateup_gate_partials_ = nullptr;
        /** `[KB][route][N]` up partials using the serial-M1 partition topology. */
        float *d_grouped_gateup_up_partials_ = nullptr;
        int grouped_gateup_active_cap_ = 0;
        int grouped_gateup_d_model_cap_ = 0;
        int grouped_gateup_intermediate_cap_ = 0;
        std::vector<GroupedGateUpDescriptorTable> grouped_gateup_desc_tables_;
        std::vector<float *> host_grouped_gate_output_ptrs_;
        std::vector<float *> host_grouped_up_output_ptrs_;
        std::vector<int> host_grouped_gateup_expert_ids_;

        // Reusable scratch for sharedExpertGate() gate values.
        float *d_shared_gate_scratch_ = nullptr; ///< [shared_gate_scratch_capacity_] floats on device
        int shared_gate_scratch_capacity_ = 0;

        /**
         * @brief Cold paired-stage identity; descriptor values remain in the arena on device.
         *
         * The original graph edge owns producer ordering. This record never
         * tracks whether a replay ran or which experts/epoch it selected.
         */
        /** @brief Backend-private sealed resident program with original table owner access. */
        class PreparedResidentFFN;
        /**
         * @brief Resolve original sources/tables once for either the standalone or complete local program.
         * @param request Original source/output declaration. @param stream Exact prepared stream.
         * @param router Original FP16 router, absent for the existing router-external program.
         * @param indices Original selected-ID tensor. @param weights Original selected-weight tensor.
         * @param normalize Original router normalization policy.
         * @param prefix Optional original HC phase binding, never an alternate descriptor owner.
         * @return Existing prepared owner with one actual-function admission.
         */
        std::unique_ptr<PreparedResidentMoEFFN> prepareResidentMoEFFNImpl(
            const ResidentMoEFFNRequest& request,void* stream,TensorBase* router,TensorBase* indices,
            TensorBase* weights,bool normalize,const rocm::FullNativeHCFFNPrefixArgs* prefix=nullptr);

        struct PairedRouterDescriptors
        {
            DeviceMoELayerRuntime *runtime;
            DeviceWorkspaceManager *workspace;
            uint64_t workspace_id;
            void *stream;
            int gateup_table;
            int down_table;
            int top_k;
            MoEDecodeDescriptorPublication outputs;
        };
        std::optional<PairedRouterDescriptors> paired_router_descriptors_;

        /** @brief Reject a foreign arena/stream/runtime before either paired stage records work. */
        const PairedRouterDescriptors &requirePairedRouterDescriptors(
            DeviceMoELayerRuntime *runtime, int num_experts, int top_k) const;

        // Reusable private logits scratch for routeCore().
        float *d_route_logits_ = nullptr;            ///< [route_logits_capacity_] floats on device
        float *d_route_logits_partials_ = nullptr;   ///< [route_logits_partials_capacity_] floats on device
        int8_t *d_router_q8_hidden_ = nullptr;       ///< [router_q8_hidden_rows_cap_, router_q8_hidden_d_model_cap_] device rows
        float *d_router_q8_hidden_scales_ = nullptr; ///< [router_q8_hidden_rows_cap_, router_q8_hidden_blocks_cap_] device scales
        /** Capture-time publication metadata; payload remains entirely on device. */
        /** Consumer-only original M1 checked view; separate mutable scratch remains private. */
        std::shared_ptr<const OriginalM1HiddenQ8ReadView> original_m1_hidden_q8_read_;
        OriginalM1HiddenQ8ReadLifecycle original_m1_hidden_q8_read_lifecycle_=OriginalM1HiddenQ8ReadLifecycle::Cold;
        std::shared_ptr<MoERouterQ8HiddenPublication>
            router_q8_hidden_publication_ =
                std::make_shared<MoERouterQ8HiddenPublication>();
        /** Typed authority prevents a sibling consumer from clearing producer state. */
        MoERouterQ8PublicationAccess router_q8_publication_access_ =
            MoERouterQ8PublicationAccess::ProducerAndConsumer;
        size_t route_logits_capacity_ = 0;
        size_t route_logits_partials_capacity_ = 0;
        int router_q8_hidden_rows_cap_ = 0;
        int router_q8_hidden_d_model_cap_ = 0;
        int router_q8_hidden_blocks_cap_ = 0;
        std::vector<RouterQ8GateCacheEntry> router_q8_gate_cache_;
        /** Capture-time resident-set contract for one-token routing. */
        RoutedExpertResidentSetPolicy prepared_decode_resident_set_policy_ =
            RoutedExpertResidentSetPolicy::ReplicaAware;
        // Phase 4: GPU-side expert grouping state (for prepareExpertGroups)
        int *d_group_int_indices_ = nullptr;   ///< float→int converted routing indices
        int *d_group_offsets_ = nullptr;       ///< [num_experts] exclusive prefix sums
        int *d_group_counts_ = nullptr;        ///< [num_experts] per-expert token counts
        int *d_group_max_tokens_ = nullptr;    ///< [1] device-side max(d_group_counts_) (async reduction)
        int *d_group_token_indices_ = nullptr; ///< [total_slots] grouped token indices
        int *d_group_original_to_grouped_ = nullptr; ///< [total_slots] original route slot to grouped slot
        float *d_group_weights_ = nullptr;     ///< [total_slots] grouped routing weights
        int *d_group_active_expert_ids_ = nullptr; ///< [min(total_slots,num_experts)] compact active expert ids
        int group_active_expert_slots_ = 0;    ///< Fixed active-expert launch slots from the last small grouping pass
        MoEPrefillGroupingProvenance grouped_prefill_grouping_;
            ///< Instance-owned static producer origin; no host copy of live route counts.
        int group_slots_cap_ = 0;              ///< capacity for total_slots buffers
        int group_experts_cap_ = 0;            ///< capacity for num_experts buffers

        // Phase 5: Grouped prefill pipeline scratch buffers.
        //
        // The fused ROCm verifier path must not write SwiGLU activations into
        // the same buffers that hold gathered hidden activations: independent
        // output-column blocks can finish the fused gate/up epilogue while
        // other blocks are still reading A/scales.  Keep the handoff explicit
        // and workspace-owned so graph replay cannot observe an in-place race.
        int8_t *d_prefill_A_int8_ = nullptr;       ///< [prefill_slots_cap_, max(d_model,intermediate)]
        float *d_prefill_A_scales_ = nullptr;      ///< [prefill_slots_cap_, max_blocks_per_row]
        int8_t *d_prefill_swiglu_int8_ = nullptr;  ///< [prefill_slots_cap_, intermediate]
        float *d_prefill_swiglu_scales_ = nullptr; ///< [prefill_slots_cap_, intermediate / 32]
        float *d_prefill_gate_ = nullptr;          ///< [prefill_slots_cap_, max(d_model,intermediate)]
        float *d_prefill_up_ = nullptr;            ///< [prefill_slots_cap_, intermediate]
        uint32_t *d_grouped_population_selection_ = nullptr; ///< Arena-owned replay decision; no host mirror.
        uint32_t *d_prefill_work_directory_ = nullptr; ///< Device-authored adaptive TM12/TM16 spans.
        int prefill_slots_cap_ = 0;           ///< Current capacity (total_slots)
        int prefill_d_model_cap_ = 0;         ///< Current d_model capacity
        int prefill_intermediate_cap_ = 0;    ///< Current intermediate capacity

        bool scratch_workspace_bound_ = false;
        uint64_t bound_workspace_id_ = 0;

        bool ensureGroupedPrefillScratchCapacity(int total_slots, int d_model, int intermediate);
        /** @brief Enqueue original count/scan/scatter under the caller's grouping preparation.
         * @param d_routing_indices Original route IDs. @param d_routing_weights Original probabilities.
         * @param seq_len Physical token rows. @param num_experts Expert extent. @param top_k Route multiplicity.
         * @param d_expert_offsets Exclusive offsets. @param d_expert_counts Counts.
         * @param d_grouped_token_indices Grouped row map. @param d_grouped_weights Grouped probabilities.
         * @param packed Optional unpublished original binding for combined directory publication.
         * @return Whether every grouping launch succeeded; only the outer preparation may publish. */
        bool enqueueExpertGrouping(const int *d_routing_indices, const float *d_routing_weights,
            int seq_len, int num_experts, int top_k, int *d_expert_offsets, int *d_expert_counts,
            int *d_grouped_token_indices, float *d_grouped_weights,
            const MoEGroupingPackedDirectory *packed);
        /** @brief Authenticate the currently bound named work bank without reading device counts.
         * @param rows Original physical token rows. @param top_k Original route multiplicity.
         * @param experts Original expert extent. @param source Resolved producer layout.
         * @return Immutable current workspace binding. */
        MoEGroupingPackedDirectory groupingDirectoryBinding(int rows, int top_k, int experts,
            rocm::MoEGroupedDirectorySource source) const;
        /** @return Pure original-operation key after authenticating scope, static descriptors and Q8 publication.
         * @throws std::logic_error If an enclosing operation names another owner, stream or workspace. */
        rocm::MoEGroupedPopulationKey originalRoutedPopulationKey() const;
        /**
         * @brief Bind and validate the persistent adaptive prefill directory.
         * @param total_slots Number of routed rows that bound directory work.
         * @param num_experts Number of live descriptor/count-table entries.
         * @return true when the dedicated workspace region satisfies the full
         *         device-authored TM12/TM16 span contract.
         */
        bool ensureGroupedPrefillWorkDirectoryCapacity(
            int total_slots,
            int num_experts);
    };

} // namespace llaminar2
