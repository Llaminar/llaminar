/**
 * @file ModelRegistrations.cpp
 * @brief Registers all built-in model architectures
 *
 * This is the SINGLE place to add a new model architecture.
 * Adding support for a new model requires:
 *   1. Creating files under models/<arch>/
 *   2. Adding registration calls here
 *
 * No edits to execution/, config/, loaders/, or kernels/ needed.
 */

#include "ModelRegistrations.h"
#include "GraphConfigBuilderRegistry.h"
#include "qwen4exp/Qwen4ExpGraph.h"
#include "qwen4exp/Qwen4ExpGraphConfigBuilder.h"
#include "qwen4exp/Qwen4ExpSchema.h"
#include "deepseek4/DeepSeekV4Graph.h"
#include "deepseek4/DeepSeekV4GraphConfigBuilder.h"
#include "deepseek4/DeepSeekV4Schema.h"
#include "deepseek41/DeepSeekV41Graph.h"
#include "deepseek41/DeepSeekV41GraphConfigBuilder.h"
#include "deepseek41/DeepSeekV41Schema.h"
#include "nemochonk/NemoChonkGraph.h"
#include "nemochonk/NemoChonkGraphConfigBuilder.h"
#include "nemochonk/NemoChonkSchema.h"
#include "../execution/local_execution/graph/GraphBuilderRegistry.h"
#include "../execution/local_execution/graph/SchemaFactoryRegistry.h"

#include <mutex>
#include "ModelCapabilities.h"

namespace llaminar2
{

    static void doRegisterBuiltinModels()
    {
        // =================================================================
        // DeepSeek-V4 (Sinkhorn hyper-connections + compressed sparse MQA + sqrt-softplus MoE)
        // =================================================================
        GraphBuilderRegistry::registerFactory(std::string(kDeepSeekV4Architecture),
                                              [](const GraphConfig &cfg, std::shared_ptr<IMPIContext> mpi)
                                              {
                                                  return std::make_shared<DeepSeekV4Graph>(cfg, std::move(mpi));
                                              }, &DeviceMoEArrivalForwardDeclaration::declare);
        SchemaFactoryRegistry::registerFactory(std::string(kDeepSeekV4Architecture),
                                               []()
                                               { return std::make_unique<DeepSeekV4SchemaFactory>(); });
        GraphConfigBuilderRegistry::registerFactory(std::string(kDeepSeekV4Architecture),
                                                    []()
                                                    { return std::make_unique<DeepSeekV4GraphConfigBuilder>(); });

        // DeepSeek-V4.1 (single-pass hyper-connections, compressed KV and shortlists shared between layers, Engram)
        GraphBuilderRegistry::registerFactory(std::string(kDeepSeekV41Architecture),
                                              [](const GraphConfig &cfg, std::shared_ptr<IMPIContext> mpi)
                                              { return std::make_shared<DeepSeekV41Graph>(cfg, std::move(mpi)); },
                                              &DeviceMoEArrivalForwardDeclaration::declare);
        SchemaFactoryRegistry::registerFactory(std::string(kDeepSeekV41Architecture),
                                               [] { return std::make_unique<DeepSeekV41SchemaFactory>(); });
        GraphConfigBuilderRegistry::registerFactory(std::string(kDeepSeekV41Architecture),
                                                    [] { return std::make_unique<DeepSeekV41GraphConfigBuilder>(); });

        // =================================================================
        // Qwen4Exp / Flash Next (persistent GDN + QSA + PLE + routed MoE megakernels)
        // =================================================================
        GraphBuilderRegistry::registerFactory("qwen4exp",
            [](const GraphConfig &config,std::shared_ptr<IMPIContext> mpi)
            { return std::make_shared<Qwen4ExpGraph>(config,std::move(mpi)); },
            &DeviceMoEArrivalForwardDeclaration::declare);
        SchemaFactoryRegistry::registerFactory("qwen4exp",
            [](){return std::make_unique<Qwen4ExpSchemaFactory>();});
        GraphConfigBuilderRegistry::registerFactory("qwen4exp",
            [](){return std::make_unique<Qwen4ExpGraphConfigBuilder>();});

        // NemoChonk (Mistral 5 Nano/Flash: GDP + NoPE Sparse MQA+DSA + Wide-Res + Latent Shortcut MoE)
        GraphBuilderRegistry::registerFactory("nemochonk",
            [](const GraphConfig &config, std::shared_ptr<IMPIContext> mpi)
            { return std::make_shared<NemoChonkGraph>(config, std::move(mpi)); });
        SchemaFactoryRegistry::registerFactory("nemochonk",
            []() { return std::make_unique<NemoChonkSchemaFactory>(); });
        GraphConfigBuilderRegistry::registerFactory("nemochonk",
            []() { return std::make_unique<NemoChonkGraphConfigBuilder>(); });

        // =================================================================
        // Future models: add registration calls here
        // =================================================================
        // GraphBuilderRegistry::registerFactory("llama", ...);
        // SchemaFactoryRegistry::registerFactory("llama", ...);
    }

    void registerBuiltinModels()
    {
        static std::once_flag s_flag;
        std::call_once(s_flag, doRegisterBuiltinModels);
    }

} // namespace llaminar2
