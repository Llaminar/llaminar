/**
 * @file NemoChonkGraph.h
 * @brief Persistent cooperative per-layer megakernel graph builder for NemoChonk.
 *
 * Wires the entire 40-layer NemoChonk trunk (32 GDP + 8 NoPE Sparse MQA+DSA,
 * 4 DenseFFN + 28 Latent Shortcut MoE + 8 mixer-only layers, 3-stream constant
 * Wide Residual) and blk.40 MTP sidecar using ONLY persistent cooperative
 * megakernels + canonical PeerPush AllReduces (73 megakernels + 72 AllReduces
 * for the full 40L trunk; zero fragmented per-op chains, zero fallbacks).
 */
#pragma once

#include "../qwen/QwenGraphBase.h"

#include <memory>
#include <optional>
#include <string>

namespace llaminar2
{
    class NemoChonkStageResidency;

    class NemoChonkGraph final : public QwenGraphBase
    {
    public:
        explicit NemoChonkGraph(const GraphConfig &config, std::shared_ptr<IMPIContext> mpi = nullptr);

        std::string architectureName() const override { return "nemochonk"; }
        GraphSchema getSchema() const override;
        GraphResolverConfig getResolverConfig(int seq_len) const override;
        void setArena(BufferArena *arena) override;
        void initializeCacheAuxiliaryState(IKVCache &cache, void *publicationStream) override;

        ComputeGraph buildAttentionGraph(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            IKVCache *kv_cache,
            const int *position_ids,
            DeviceId device,
            const std::vector<int> *sequence_lengths = nullptr,
            const void *position_ids_device = nullptr,
            const int32_t *sequence_lengths_device = nullptr) override;

        ComputeGraph buildMTPGraph(
            int depth,
            const MTPDepthWeightBindings &weights,
            const MTPForwardInput &input,
            MTPForwardOutput &output) override;

        [[nodiscard]] MTPSidecarStateContract mtpSidecarStateContract() const noexcept override
        {
            return {
                .main_state = MTPSidecarMainStatePolicy::Preserved,
                .shifted_row = MTPShiftedRowPublicationPolicy::TargetVerifierAuthoritative,
            };
        }

        bool validateCoreActivationRoots(
            const std::function<bool(BufferId)> &has_root) const override;
        bool validateMTPSidecarBuffers(
            bool kv_cache_only,
            const std::function<bool(BufferId)> &has_root) const override;
        bool usesFragmentedMTPSidecarDiagnosticBuffers() const noexcept override
        {
            return false;
        }

    protected:
        std::optional<std::string> buildCustomMegakernelTrunkAndFinalNorm(
            ComputeGraph &graph,
            const ForwardInput &input,
            TensorBase *embed_output,
            const std::string &prev_node,
            int total_tokens,
            DeviceId device) override;

    private:
        PreparedWeightRef findPreparedRef(const std::string &name, DeviceId device) const;
        /** @brief Participant-local graph-build residency binder shared by every NemoChonk stage. */
        NemoChonkStageResidency &stageResidency(DeviceId device);
        std::shared_ptr<NemoChonkStageResidency> stage_residency_;
    };

} // namespace llaminar2
