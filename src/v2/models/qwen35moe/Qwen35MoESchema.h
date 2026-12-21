/**
 * @file Qwen35MoESchema.h
 * @brief Declarative schema definition for Qwen3.5 MoE architecture
 *
 * Qwen3.5 MoE extends Qwen3.5 Dense with Mixture-of-Experts FFN:
 *   - Attention: identical to dense Qwen3.5 (GDN + FA hybrid)
 *   - FFN: SparseMoeBlock (router → top-K experts + shared expert + sigmoid gate)
 *
 * This schema factory reuses the Qwen3.5 attention templates and adds
 * MoE-specific FFN stages and weight sharding annotations.
 */

#pragma once

#include "../../execution/local_execution/graph/GraphSchema.h"
#include "../common/ModelSchemaServices.h"
#include "../qwen35/Qwen35Schema.h"
#include "../qwen/QwenThinkingPolicy.h"
#include <string>

namespace llaminar2
{

    /**
     * @brief Schema factory for Qwen3.5 MoE architecture
     *
     * Extends Qwen35SchemaFactory with MoE-specific:
     * - Expert weight sharding (replicated per expert)
     * - Router stage specs
     * - MoE FFN template replacing dense SwiGLU
     */
    class Qwen35MoESchemaFactory : public ISchemaFactory
    {
    public:
        Qwen35MoESchemaFactory() = default;

        std::string architectureName() const override { return "qwen35moe"; }

        /** @brief Return the shared Qwen continuation with its paragraph boundary. */
        std::string getStopThinkingPrompt() const override
        {
            return qwenStopThinkingPrompt();
        }

        /** @brief Use the same native tool-call grammar as dense Qwen 3.5. */
        ToolCallFormat getToolCallFormat() const override
        {
            return ToolCallFormat::QWEN_3_XML;
        }

        WeightShardingConfig getWeightShardingConfig() const override
        {
            // Start with dense Qwen3.5 sharding config (attention weights)
            Qwen35SchemaFactory dense_factory;
            auto config = dense_factory.getWeightShardingConfig();
            model_schema::appendSharedMoEWeightShardingPatterns(config, /*include_shared_expert_gate=*/true);
            return config;
        }

        GraphSchema createSchema() const override
        {
            // Start with dense Qwen3.5 schema (has GDN + FA attention templates)
            Qwen35SchemaFactory dense_factory;
            GraphSchema schema = dense_factory.createSchema();

            // Override schema name
            schema.name = "qwen35moe";
            model_schema::appendSharedMoELayerBuffers(schema);
            return schema;
        }

        bool isWeightOptional(const std::string &gguf_weight_name) const override
        {
            // Dense Qwen3.5 optional weights are also optional here
            Qwen35SchemaFactory dense_factory;
            if (dense_factory.isWeightOptional(gguf_weight_name))
                return true;

            // Dense FFN weights do NOT exist in MoE models (replaced by expert weights).
            // Mark them optional so the validator doesn't fail on missing ffn_gate/up/down.
            if (gguf_weight_name.find("ffn_gate.weight") != std::string::npos ||
                gguf_weight_name.find("ffn_up.weight") != std::string::npos ||
                gguf_weight_name.find("ffn_down.weight") != std::string::npos)
            {
                return true;
            }

            // MoE-specific weights are optional (not all layers are MoE in some configs)
            if (gguf_weight_name.find("ffn_gate_exps") != std::string::npos ||
                gguf_weight_name.find("ffn_up_exps") != std::string::npos ||
                gguf_weight_name.find("ffn_down_exps") != std::string::npos ||
                gguf_weight_name.find("ffn_gate_inp") != std::string::npos ||
                gguf_weight_name.find("ffn_gate_shexp") != std::string::npos ||
                gguf_weight_name.find("ffn_up_shexp") != std::string::npos ||
                gguf_weight_name.find("ffn_down_shexp") != std::string::npos ||
                gguf_weight_name.find("ffn_gate_inp_shexp") != std::string::npos)
            {
                return true;
            }

            return false;
        }

        std::vector<std::string> layerWeightSuffixes() const override
        {
            // Start with dense Qwen3.5 suffixes
            Qwen35SchemaFactory dense_factory;
            auto suffixes = dense_factory.layerWeightSuffixes();
            model_schema::appendSharedMoELayerWeightSuffixes(suffixes, /*include_shared_expert_gate=*/true);
            return suffixes;
        }

        StageShardingConfig getStageShardingConfig() const override
        {
            // Start with dense Qwen3.5 sharding config
            Qwen35SchemaFactory dense_factory;
            auto config = dense_factory.getStageShardingConfig();
            model_schema::appendSharedMoEStageShardingConfig(config);
            return config;
        }
    };

} // namespace llaminar2
