/**
 * @file IGraphConfigBuilder.h
 * @brief Interface for building graph configuration from execution plans
 *
 * IGraphConfigBuilder bridges the gap between cluster orchestration (Layer 2)
 * and graph building (Layer 3). It takes a RankExecutionPlan and produces
 * model-specific graph configuration. ModelGenerationPolicy separately owns
 * revision-specific prompt and sampling defaults; a tensor layout is not a
 * generation-policy identity.
 *
 * Key Design:
 * - Interface enables mocking for unit tests
 * - Factory function returns model-specific implementation
 * - Works with any model architecture (Qwen2, Llama, etc.)
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#pragma once

#include "../execution/mpi_orchestration/RankExecutionPlan.h"
#include "../execution/local_execution/device/LayerDevicePlacement.h"
#include "../execution/mpi_orchestration/IExecutionPlanBuilder.h" // For ModelConfig
#include "../loaders/IWeightManager.h"                            // For IWeightManager interface
#include "../kernels/common/ExpertSwiGLUActivationPolicy.h"
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{

    // Forward declarations
    struct GraphConfig;
    struct ModelWeights;
    class IModelContext;
    class IKVCache;
    class TensorBase;
    struct GGUFModel;
    /**
     * @brief Result of building graph configuration
     *
     * Contains the built configuration along with any derived information
     * that may be needed during graph building.
     */
    struct GraphConfigBuildResult
    {
        /// Successfully built configuration
        bool success = false;

        /// Error message if failed
        std::string error;

        /// Layer device placement (owned by result)
        std::shared_ptr<LayerDevicePlacement> placement;

        /// Model configuration extracted/validated
        struct ModelInfo
        {
            int n_layers = 0;
            int n_heads = 0;
            int n_kv_heads = 0;
            int d_model = 0;
            int d_ff = 0;
            int vocab_size = 0;
            int head_dim = 0;
        };
        ModelInfo model_info;

        /// Execution info for this rank
        struct ExecutionInfo
        {
            int first_layer = 0;
            int last_layer = -1;
            bool has_embedding = true;
            bool has_lm_head = true;
            int local_heads = 0;
            int local_kv_heads = 0;
            int shard_index = 0;
            int total_shards = 1;
        };
        ExecutionInfo execution_info;
    };

    /**
     * @brief Interface for building graph configuration from execution plan
     *
     * Model-specific implementations translate RankExecutionPlan into
     * the configuration structure needed by the model's graph builder.
     */
    class IGraphConfigBuilder
    {
    public:
        virtual ~IGraphConfigBuilder() = default;

        /// Weight accessor: maps GGUF tensor name to tensor pointer
        using WeightAccessor = std::function<std::shared_ptr<TensorBase>(const std::string &)>;

        /**
         * @brief Build graph configuration from execution plan
         *
         * Takes the rank-specific execution plan and model configuration,
         * producing a fully populated graph configuration.
         *
         * @param plan Execution plan for this rank
         * @param model_config Model architecture parameters
         * @param weight_manager Weight manager for accessing model weights
         * @return Build result with configuration or error
         */
        virtual GraphConfigBuildResult buildConfig(
            const RankExecutionPlan &plan,
            const ModelConfig &model_config,
            IWeightManager &weight_manager) = 0;

        /**
         * @brief Build Qwen2-specific graph configuration
         *
         * Convenience method that returns the GraphConfig directly.
         * Only valid for Qwen2-based models.
         *
         * @param plan Execution plan for this rank
         * @param model_config Model architecture parameters
         * @param weight_manager Weight manager for accessing model weights
         * @param[out] config Output configuration to populate
         * @return true if successful
         */
        virtual bool buildGraphConfig(
            const RankExecutionPlan &plan,
            const ModelConfig &model_config,
            IWeightManager &weight_manager,
            GraphConfig &config) = 0;

        /**
         * @brief Populate architecture fields of GraphConfig from IModelContext
         *
         * Fills: n_layers, d_model, n_heads, n_kv_heads, head_dim, d_ff,
         *        vocab_size, rope_theta, rms_norm_eps.
         *
         * Caller sets execution-specific fields (device, TP, PP, precision, etc.)
         * after this returns.
         *
         * @param ctx Model context with loader and hyperparameters
         * @param[out] config Configuration to populate
         * @return true if successful
         */
        virtual bool populateFromModelContext(
            IModelContext &ctx,
            GraphConfig &config) = 0;

        /**
         * @brief Refuse a file whose tensors no kernel of the participant's backend can read, before weights are loaded.
         * @param ctx Model context with the exact directory.
         * @param device Compute device of the participant; its configuration is already populated.
         * @throws std::invalid_argument naming the tensor. The default accepts every file.
         */
        virtual void admitTensorFormats(IModelContext &ctx, DeviceId device) const
        {
            (void)ctx;
            (void)device;
        }

        /**
         * @brief Experts that a layer gets on a preferred tier of automatic size, relative to the other layers.
         * @param model Exact directory of the model.
         * @param layers Model layers with routed experts.
         * @return One positive share per entry of @p layers, or nothing for an even split, which is the default.
         */
        [[nodiscard]] virtual std::vector<int> automaticExpertFillShares(const GGUFModel &model, std::span<const int> layers) const
        {
            (void)model;
            (void)layers;
            return {};
        }

        /**
         * @brief Operand limit of the routed experts of a layer, for a runner that holds only the file of the model.
         * @return The policy that the model's own graph uses; the default is ordinary SwiGLU.
         * @throws std::invalid_argument when the metadata of the model is invalid.
         */
        [[nodiscard]] virtual ExpertSwiGLUActivationPolicy routedExpertSwiGLU(const GGUFModel &model, int layer) const
        {
            (void)model;
            (void)layer;
            return {};
        }

        /**
         * @brief Build model weights from a generic weight accessor
         *
         * Centralizes architecture-specific weight name knowledge so callers
         * don't hardcode GGUF names like "blk.N.attn_q.weight".
         *
         * Architecture specializations override this to handle differences
         * (e.g., Qwen2 has QKV biases, Qwen3 has QK norms instead).
         *
         * @param get_weight Accessor mapping GGUF name to tensor
         * @return Populated weights struct (embedding, norms, lm_head, layer accessor)
         */
        virtual ModelWeights buildWeights(WeightAccessor get_weight) = 0;

    };

    // =========================================================================
    // Factory Functions
    // =========================================================================

    /**
     * @brief Create Qwen2-specific graph config builder
     * @return Unique pointer to builder instance
     */
    std::unique_ptr<IGraphConfigBuilder> createQwenStandardGraphConfigBuilder();

    /**
     * @brief Create graph config builder for a model type
     *
     * Factory that returns the appropriate builder based on model type.
     *
     * @param model_type Model type string (e.g., "qwen2", "llama")
     * @return Unique pointer to builder instance, or nullptr if unsupported
     */
    std::unique_ptr<IGraphConfigBuilder> createGraphConfigBuilder(
        const std::string &model_type);

} // namespace llaminar2
