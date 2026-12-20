/**
 * @file Qwen35MoEGraph.h
 * @brief Qwen 3.5 MoE compute graph builder (hybrid GDN + FA + MoE FFN).
 *
 * Inherits hybrid GDN+FA attention from `Qwen35Graph` and composes the
 * model-neutral `MoERoutedFFNService` for MoE routing, ExpertOverlay,
 * IntermediateShard, rebalance, runtime tables, prefix state, and diagnostics.
 */

#pragma once

#include "../qwen35/Qwen35Graph.h"
#include "../common/MoERoutedFFNService.h"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
    struct PrefixFingerprintMaterial;
    struct Qwen35MoEPrefixRuntimeTestPeer;

    using QwenRoutedContinuationTopology = MoERoutedContinuationTopology;

    /**
     * @brief Qwen 3.5 MoE graph builder composing neutral `MoERoutedFFNService`.
     */
    class Qwen35MoEGraph : public Qwen35Graph
    {
    public:
        Qwen35MoEGraph(std::shared_ptr<ModelContext> model_ctx,
                       std::shared_ptr<IMPIContext> mpi_ctx,
                       const GraphConfig &config);

        Qwen35MoEGraph(const GraphConfig &config,
                       std::shared_ptr<IMPIContext> mpi_ctx = nullptr);

        ~Qwen35MoEGraph() override = default;

        std::string architectureName() const override { return "qwen35moe"; }

        void prepareForwardGraphTemplate(DeviceId device) override { moe_.prepareForwardGraphTemplate(device); }
        [[nodiscard]] PreparedGraphTemplateStats forwardGraphTemplateStats() const override { return moe_.forwardGraphTemplateStats(); }

        void setModelContext(std::shared_ptr<IModelContext> model_ctx) override;
        GraphSchema getSchema() const override;
        GraphResolverConfig getResolverConfig(int seq_len) const override;

        ComputeGraph buildFFNGraph(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            DeviceId device,
            void *device_state_publication_stream,
            const int32_t *sequence_lengths_device = nullptr,
            const int32_t *absolute_position_ids_device = nullptr) override;

        ComputeGraph buildFFNGraphForLayer(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            const LayerGraphSourceIdentity &identity,
            int seq_len,
            int batch_size,
            DeviceId device,
            void *device_state_publication_stream,
            const int32_t *sequence_lengths_device,
            const int32_t *absolute_position_ids_device,
            const Qwen4ExpPredictorResidualBinding *predictor);

        ComputeGraph buildDeviceMoERebalanceMaintenanceGraph(DeviceId device) override
        {
            return moe_.buildDeviceMoERebalanceMaintenanceGraph(device);
        }

        DeviceMoEOverlayEpochExecutionBinding deviceMoEOverlayEpochExecutionBinding(DeviceId device) override
        {
            return moe_.deviceMoEOverlayEpochExecutionBinding(device);
        }

        [[nodiscard]] MTPSidecarStateContract mtpSidecarStateContract() const noexcept override
        {
            return {
                .main_state = MTPSidecarMainStatePolicy::Preserved,
                .shifted_row = MTPShiftedRowPublicationPolicy::TargetVerifierAuthoritative,
            };
        }

        void resetState(void *execution_stream = nullptr) override
        {
            moe_.resetState(execution_stream);
        }

        void resetPrefixCacheRuntimeStateWithoutSnapshot(void *execution_stream = nullptr) override
        {
            moe_.resetPrefixCacheRuntimeStateWithoutSnapshot(execution_stream);
        }

        void appendPrefixCacheFingerprintMaterial(PrefixFingerprintMaterial &material) const override
        {
            moe_.appendPrefixCacheFingerprintMaterial(material);
        }

        size_t prefixCacheRuntimeStateCapacity() const override
        {
            return moe_.prefixCacheRuntimeStateCapacity();
        }

        bool capturePrefixCacheRuntimeState(std::vector<uint8_t> &state, void *stream) override
        {
            return moe_.capturePrefixCacheRuntimeState(state, stream);
        }

        PrefixCacheRuntimeRestoreResult restorePrefixCacheRuntimeState(
            std::span<const uint8_t> state,
            void *stream) override
        {
            return moe_.restorePrefixCacheRuntimeState(state, stream);
        }

        bool prefixCacheRuntimeStateRequiresDeviceRehydration() const override
        {
            return moe_.prefixCacheRuntimeStateRequiresDeviceRehydration();
        }

        void completePrefixCacheRuntimeStateDeviceRehydration() override
        {
            moe_.completePrefixCacheRuntimeStateDeviceRehydration();
        }

        DeviceMoECurrentBatchLLEPEvidenceSource
        deviceMoECurrentBatchLLEPEvidenceSource(DeviceId device) const override
        {
            return moe_.deviceMoECurrentBatchLLEPEvidenceSource(device);
        }

        MoEOverlayDeviceControllerRuntimeBinding
        deviceMoEOverlayControllerRuntimeBinding(DeviceId device) const override
        {
            return moe_.deviceMoEOverlayControllerRuntimeBinding(device);
        }

        bool finalizeMoEOverlayDeviceControllerRuntime(
            DeviceId device,
            void *publication_stream) override
        {
            return moe_.finalizeMoEOverlayDeviceControllerRuntime(device, publication_stream);
        }

        void retireBorrowedExecutionStreams(DeviceId device) override
        {
            moe_.retireBorrowedExecutionStreams(device);
        }

        using MirroredLayerCheckpoint = IGraphBuilder::MirroredLayerCheckpoint;

        std::vector<MirroredLayerCheckpoint> mirroredLayerCheckpoints() const override
        {
            return moe_.mirroredLayerCheckpoints();
        }

    protected:
        DeviceMoEOverlayEpochArena::Config moeOverlayEpochArenaConfig(DeviceId device) const
        {
            return moe_.moeOverlayEpochArenaConfig(device);
        }

        std::shared_ptr<PhysicalMemoryAuthority> moeActivationBatchMemoryAuthority(DeviceId device) const
        {
            return moe_.moeActivationBatchMemoryAuthority(device);
        }

        std::string maybeAddEmbeddingDiagnosticCheckpoints(
            ComputeGraph &graph,
            TensorBase *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int total_tokens,
            DeviceId device) override
        {
            return moe_.maybeAddEmbeddingDiagnosticCheckpoints(
                graph, source, source_buffer_id, dependency, total_tokens, device);
        }

        std::string maybeAddFinalNormDiagnosticCheckpoint(
            ComputeGraph &graph,
            const std::string &boundary,
            TensorBase *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int total_tokens,
            DeviceId device,
            const int32_t *sequence_lengths_device) override
        {
            return moe_.maybeAddFinalNormDiagnosticCheckpoint(
                graph, boundary, source, source_buffer_id, dependency, total_tokens, device, sequence_lengths_device);
        }

        std::string maybeAddGDNDiagnosticCheckpoint(
            ComputeGraph &graph,
            const std::string &boundary,
            const ITensor *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int layer_idx,
            int total_tokens,
            int feature_dim,
            DeviceId device,
            const int32_t *sequence_lengths_device) override
        {
            return moe_.maybeAddGDNDiagnosticCheckpoint(
                graph, boundary, source, source_buffer_id, dependency,
                layer_idx, total_tokens, feature_dim, device, sequence_lengths_device);
        }

        void configureMirroredCheckpointRowOwnership(
            HiddenStateRowSelectStage::Params &params,
            int total_tokens,
            DeviceId device,
            const int32_t *sequence_lengths_device) const
        {
            moe_.configureMirroredCheckpointRowOwnership(
                params, total_tokens, device, sequence_lengths_device);
        }

        void registerRuntimeTableHistogramSyncIfNeeded(
            const std::string &key,
            IMoERuntimeTable *table,
            MoERuntimeHistogramProducerRole histogram_producer_role)
        {
            moe_.registerRuntimeTableHistogramSyncIfNeeded(key, table, histogram_producer_role);
        }

        MoERoutedFFNService moe_;

    private:
        friend struct Qwen35MoEPrefixRuntimeTestPeer;
        using MoERuntimeTableRole = MoERoutedFFNService::MoERuntimeTableRole;

        MoERoutedModelPolicy makeQwen35MoEPolicy();
    };

} // namespace llaminar2
