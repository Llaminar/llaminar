/**
 * @file Qwen35MoEGraph.cpp
 * @brief Qwen3.5 MoE graph builder thin adapter over neutral MoERoutedFFNService.
 *
 * All model-neutral routed MoE / ExpertOverlay / IntermediateShard / rebalance /
 * runtime-table / prefix-state / checkpoint machinery lives in
 * `src/v2/models/common/MoERoutedFFNService*.cpp`.
 */

#include "Qwen35MoEGraph.h"
#include "Qwen35MoESchema.h"

#include <memory>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
    MoERoutedModelPolicy Qwen35MoEGraph::makeQwen35MoEPolicy()
    {
        MoERoutedModelPolicy policy;
        policy.architecture_name = "qwen35moe";
        policy.ffn_stage_prefix = [this](int layer_idx)
        {
            return ffnGraphStagePrefix(layer_idx);
        };
        policy.resolve_layer_source_identity = [this](int layer_idx)
        {
            return mtpGraphContextActive()
                       ? LayerGraphSourceIdentity::inlinePredictor(layer_idx, mtpGraphDepthIndex())
                       : mainAttentionIdentity(layer_idx, nullptr).source();
        };
        policy.is_mtp_graph_context_active = [this]()
        {
            return mtpGraphContextActive();
        };
        policy.on_reset_state = [this](void *execution_stream)
        {
            Qwen35Graph::resetState(execution_stream);
        };
        policy.build_dense_ffn = [this](
                                     const LayerWeights &layer,
                                     ActivationBuffers &buffers,
                                     int layer_idx,
                                     int seq_len,
                                     int batch_size,
                                     DeviceId device,
                                     void *device_state_publication_stream,
                                     const int32_t *sequence_lengths_device,
                                     const int32_t *absolute_position_ids_device)
        {
            return Qwen35Graph::buildFFNGraph(
                layer, buffers, layer_idx, seq_len, batch_size, device,
                device_state_publication_stream, sequence_lengths_device,
                absolute_position_ids_device);
        };
        policy.add_ffn_residual_block_read = [this](
                                                 ComputeGraph &graph,
                                                 const std::string &prefix,
                                                 ActivationBuffers &buffers,
                                                 int layer_idx,
                                                 int rows,
                                                 DeviceId device) -> ResidualBlockReadHandle
        {
            auto read = std::make_shared<ResidualBlockRead>(
                addBranchBlockRead(graph, prefix, buffers, layer_idx, rows, device,
                                   ResidualBlock::FeedForward, nullptr));
            std::string terminal = read->terminal();
            return ResidualBlockReadHandle{
                .terminal_node = std::move(terminal),
                .write_block = [this, read = std::move(read)](
                                   ComputeGraph &g,
                                   ActivationBuffers &bufs,
                                   const std::string &dependency) mutable
                {
                    return addBranchBlockWrite(g, std::move(*read), bufs, dependency, nullptr);
                },
            };
        };
        policy.add_predictor_ffn_residual_block_read = [this](
                                                           ComputeGraph &graph,
                                                           const std::string &prefix,
                                                           ActivationBuffers &buffers,
                                                           int layer_idx,
                                                           int rows,
                                                           DeviceId device,
                                                           const Qwen4ExpPredictorResidualBinding *predictor) -> ResidualBlockReadHandle
        {
            auto read = std::make_shared<ResidualBlockRead>(
                addBranchBlockRead(graph, prefix, buffers, layer_idx, rows, device,
                                   ResidualBlock::FeedForward, predictor));
            std::string terminal = read->terminal();
            const Qwen4ExpPredictorTrunkTarget *target = predictor ? &predictor->ffnOutput() : nullptr;
            return ResidualBlockReadHandle{
                .terminal_node = std::move(terminal),
                .write_block = [this, read = std::move(read), target](
                                   ComputeGraph &g,
                                   ActivationBuffers &bufs,
                                   const std::string &dependency) mutable
                {
                    return addBranchBlockWrite(g, std::move(*read), bufs, dependency, target);
                },
            };
        };
        return policy;
    }

    Qwen35MoEGraph::Qwen35MoEGraph(
        std::shared_ptr<ModelContext> model_ctx,
        std::shared_ptr<IMPIContext> mpi_ctx,
        const GraphConfig &config)
        : Qwen35Graph(std::move(model_ctx), std::move(mpi_ctx), config),
          moe_(static_cast<ParticipantGraphCore &>(*this), makeQwen35MoEPolicy())
    {
    }

    Qwen35MoEGraph::Qwen35MoEGraph(
        const GraphConfig &config,
        std::shared_ptr<IMPIContext> mpi_ctx)
        : Qwen35Graph(config, std::move(mpi_ctx)),
          moe_(static_cast<ParticipantGraphCore &>(*this), makeQwen35MoEPolicy())
    {
    }

    void Qwen35MoEGraph::setModelContext(std::shared_ptr<IModelContext> model_ctx)
    {
        if (moe_.hasBoundProjectionArena() && model_ctx_ != model_ctx)
            throw std::logic_error("Cannot replace the source identity of a bound projection graph");
        Qwen35Graph::setModelContext(std::move(model_ctx));
        moe_.bindProjectionArena();
    }

    GraphSchema Qwen35MoEGraph::getSchema() const
    {
        Qwen35MoESchemaFactory factory;
        GraphSchema schema = factory.createSchema();
        if (const auto *projection = moe_.projectionArena())
            projection->replaceWholeExpertSchema(schema);
        if (const auto *fragments = moe_.intermediateShardArena())
            fragments->bindSchema(schema);
        completeHybridSchema(schema);
        return schema;
    }

    GraphResolverConfig Qwen35MoEGraph::getResolverConfig(int seq_len) const
    {
        GraphResolverConfig config = Qwen35Graph::getResolverConfig(seq_len);
        moe_.applyMoEResolverConfig(config, seq_len);
        return config;
    }

    ComputeGraph Qwen35MoEGraph::buildFFNGraph(
        const LayerWeights &layer,
        ActivationBuffers &buffers,
        int layer_idx,
        int seq_len,
        int batch_size,
        DeviceId device,
        void *device_state_publication_stream,
        const int32_t *sequence_lengths_device,
        const int32_t *absolute_position_ids_device)
    {
        return moe_.buildFFNGraph(
            layer, buffers, layer_idx, seq_len, batch_size, device,
            device_state_publication_stream, sequence_lengths_device,
            absolute_position_ids_device);
    }

    ComputeGraph Qwen35MoEGraph::buildFFNGraphForLayer(
        const LayerWeights &layer,
        ActivationBuffers &buffers,
        const LayerGraphSourceIdentity &identity,
        int seq_len,
        int batch_size,
        DeviceId device,
        void *device_state_publication_stream,
        const int32_t *sequence_lengths_device,
        const int32_t *absolute_position_ids_device,
        const Qwen4ExpPredictorResidualBinding *predictor)
    {
        return moe_.buildFFNGraphForLayer(
            layer, buffers, identity, seq_len, batch_size, device,
            device_state_publication_stream, sequence_lengths_device,
            absolute_position_ids_device, predictor);
    }

} // namespace llaminar2
