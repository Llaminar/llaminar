/**
 * @file InferenceRunnerFactory.cpp
 * @brief Factory implementation for creating IInferenceRunner instances
 *
 * The factory constructs participant-local full-model or PP-shard graphs.
 * Rank/global orchestrators own multi-device composition and inject contexts;
 * a DeviceGraphOrchestrator cannot own an embedded multi-stage pipeline.
 * PP expert sources and prepared banks use the same participant-local overlay
 * plan as the graph. Generic primary-weight preparation never owns those banks.
 * @author David Sanftenberg
 * @date December 2025
 *
 * QFN graph construction revalidates original-source TP intent against retained
 * weight slicing. Cold initial declaration is explicit; absent prepared authority
 * cannot silently change query-local KV coverage into another execution family.
 * Expert source loading and preparation share exact logical endpoint scopes;
 * CPU storage identity alone never selects a sibling NUMA participant.
 * CPU serial storage declarations survive admission and runtime projection.
 * CPU setup materializes only after the frozen plan binds its original source
 * and physical authority; no eager CPU payload cache precedes bounded loading.
 * An explicit singleton PP stage publishes full dense source geometry instead
 * of inheriting another stage's retained tensor-parallel assignment.
 */

#include "execution/moe/MoEIntermediateShardStaticGraphAdmission.h"
#include "execution/moe/MoEGraphOwnerProjection.h"
#include "execution/moe/MoERoutedExpertStartupSeeding.h"
#include "InferenceRunnerFactory.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUColdExecutionRequirements.h"
#include "execution/serving/GPUServingGeometry.h"
#include "models/deepseek4/DeepSeekV4ServingRows.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAColdRequirements.h"
#include "models/deepseek4/DeepSeekV4MappedShardDomain.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "models/deepseek4/DeepSeekV4Config.h"
#include "models/deepseek4/DeepSeekV4GraphExtension.h"
#include "models/deepseek4/DeepSeekV4TensorParallelGeometry.h"
#include "models/nemochonk/NemoChonkGraphExtension.h"
#include "GraphWeightBindingPreparation.h"
#include "GraphExpertSourceAdmission.h"
#include "ImmutableRowTableParticipantRole.h"
#include "execution/moe/MoEOverlayRankBatchTransport.h"
#include "DenseDecodeWeightSelection.h"
#include "planning/TensorParallelSourceDeclaration.h"
#include "backends/HostMemoryCapacity.h"
#include "backends/GPUDeviceContextPool.h"
#include "loaders/ResidentImmutableRowTable.h"
#include "models/qwen4exp/Qwen4ExpConfig.h"
#include "models/qwen4exp/Qwen4ExpGraphExtension.h"
#include "models/qwen4exp/Qwen4ExpReplicatedPLECohort.h"
#include "transfer/TransferEngine.h"
#include "loaders/GPUHostLoadPreflight.h"
#include "loaders/GPUVramPreflight.h"
#include "EagerWeightValidator.h"
#include "../../backends/DeviceId.h"
#include "../../backends/BackendManager.h"
#include "../../collective/LocalTPCollectiveInventory.h"
#include "../local_execution/collective/CollectiveContext.h"
#include "../mpi_orchestration/DeviceInventory.h"
#include "../mpi_orchestration/RankExecutionPlan.h"
#include "../local_execution/graph/GraphBuilderRegistry.h"
#include "../../models/IGraphConfigBuilder.h"
#include "../../models/TerminalInputWeights.h"
#include "../local_execution/graph/SchemaFactoryRegistry.h" // Model-agnostic sharding config
#include "../local_execution/orchestrators/DeviceGraphOrchestrator.h"
#include "../../loaders/ModelContext.h"
#include "../../loaders/ModelLoader.h"
#include "../../loaders/PreparedWeightStore.h"
#include "../../loaders/WeightManager.h"
#include "../../loaders/WeightStreamerFactory.h"
#include "../../collective/ILocalTPContext.h"
#include "../../collective/ITPContext.h"
#include "../../collective/TPContextFactory.h"
#include "../../collective/GlobalTPContext.h"
#include "../local_execution/orchestrators/IRankOrchestrator.h"
#include "../local_execution/orchestrators/RankOrchestrator.h"
#include "../../config/TensorParallelConfig.h"
#include "../../utils/DebugEnv.h"
#include "../../utils/Logger.h"
#include "../../utils/WeightLoadingProfiler.h"
#include "../../kernels/cpu/turboquant/TurboQuantContext.h"
#include "../../kernels/cpu/rotation/ActivationRotation.h"
#include "../../execution/moe/CpuRoutedExpertStorageCache.h"
#include "../../execution/moe/DecodeExpertHistogram.h"
#include "../../execution/moe/MoEExpertOverlayExecutionPlan.h"
#include "../../execution/moe/MoEExpertOverlayRuntimePlan.h"
#include "../../execution/moe/MoEExpertOverlayPreparationPlan.h"
#include "../../execution/moe/MoEExpertOwnerMap.h"
#include "../../execution/moe/MoEOverlayParticipantGraphRunner.h"
#include "../../execution/moe/MoEOverlayParticipantResidency.h"
#include "../../execution/moe/MoEOverlayResidencyAuthority.h"
#include "../../execution/moe/MoERoutedExpertPlacementPlanner.h"
#include "../../execution/moe/RoutedExpertOwnerAssignment.h"
#include "../../execution/mtp/MTPWeightManifest.h"
#include "../../planning/ActivationBufferSizing.h"
#include "../../planning/PhysicalMemoryAuthority.h"
#include "../../loaders/WeightLoadProgress.h"
#include "../../loaders/WeightLoadProgressAggregator.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <functional>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <thread>
#include <unordered_set>

namespace llaminar2
{
    /**
     * @brief Declare independently owned workspace families before returning a runner.
     * @param orchestrator Fully allocated participant with prepared weight bindings.
     * @param config Typed placement and request-capacity policy for this participant.
     * @param graph_config Resolved graph families that require stable workspace.
     * @param architecture Registered model family owning CPU expert preparation.
     * @return False if an independently owned family cannot be prepared.
     *
     * A pipeline stage is not an independently executable graph. Its composer
     * must first bind the stable ingress and freeze transport edges, then call
     * the ordinary serving-family materializer. Both concrete and injected
     * factories use this boundary, including TP participants inside PP stages.
     * Deferring to that setup owner does not defer preparation to inference.
     */
    static bool materializeIndependentFactoryGraphFamily(
        DeviceGraphOrchestrator &orchestrator,
        const InferenceRunnerConfig &config,
        const GraphConfig &graph_config,
        const std::string &architecture)
    {
        // A serving stage that is the whole model has nothing to wait for.
        const auto &stage = config.pp_stage_config;
        if (stage && !(config.packed_cpu_serving_kv && stage->has_embedding && stage->has_lm_head))
            return true;
        const auto &ple_cohort = qwen4exp::graphExtensionOrDefault(graph_config).replicated_ple_cohort;
        if (ple_cohort && graph_config.tp_ctx &&
            ple_cohort->requiresParentOwnedNativeMaterialization(
                *graph_config.tp_ctx, graph_config.default_device, graph_config.tp_device_idx))
        {
            // The original Rank must own ALL child arenas before a native
            // capture can fail. Its existing concurrent serving-family
            // materializer seals these exact children before readiness.
            return true;
        }

        const bool cpu_expert_family = graph_config.default_device.is_cpu() &&
            architecture != kDeepSeekV4Architecture &&
            architecture != kNemoChonkArchitecture && graph_config.moe.num_experts > 0;
        if (orchestrator.hasPreparedDSparkCPUProgram()) return true;
        // Its state lies in the serving seats, so opening the first session declares its graphs.
        if (qwen4exp::config(graph_config) && graph_config.paged_serving_state && !config.gpu_serving) return true;
        // The bodies of several cards read the expert services, which their rank installs later. It declares them with the window.
        if (config.gpu_serving && config.gpu_serving->cards > 1) return true;
        if (!cpu_expert_family && !graph_config.requiresEagerWorkspaceFamilyManifest() && !config.gpu_serving)
            return true;

        ScopedWeightLoadDetailTimer timer("graph.build.eager_graph_family_materialization");
        if (orchestrator.materializeForwardGraphForShape(/*seq_len=*/1, config.batch_size))
            return true;
        LOG_ERROR("[InferenceRunner] Failed eager graph-family materialization on "
                  << graph_config.default_device.to_string());
        return false;
    }

    void FactoryPPStageConfig::requireValidForModel(IModelContext &model) const
    {
        const auto loader = model.loader();
        if (!loader)
            throw std::invalid_argument("Pipeline stage validation requires complete model metadata");

        // blockCount() can be a PP-local override. Only the total model count
        // plus the canonical next-N manifest identifies the global main range.
        const int main_layer_count = mainLayerCountExcludingMTP(
            *loader, model.architecture(), model.totalBlockCount());
        if (!isValid() || main_layer_count <= 0 || last_layer > main_layer_count)
            throw std::invalid_argument("Pipeline stage layer range is outside the main model");
        if (has_embedding && first_layer != 0)
            throw std::invalid_argument("Pipeline embedding owner must begin at model layer zero");
        if (has_lm_head && last_layer != main_layer_count)
            throw std::invalid_argument("Pipeline vocabulary owner must end at the last main model layer");
    }

    // Forward declarations of factory helpers
    static std::unique_ptr<IInferenceRunner> createDeviceGraphOrchestratorImpl(
        std::shared_ptr<ModelContext> model_ctx,
        std::shared_ptr<IMPIContext> mpi_ctx,
        DeviceId device,
        const InferenceRunnerConfig &config,
        const std::string &architecture);

    /**
     * @brief Populate graph-local bindings through their original admitted source contract.
     * @param orchestrator Participant receiving the frozen prepared weight owners.
     * @param model_ctx Original source directory, loader and weight manager.
     * @param device Actual final consumer, never a proxy CPU preparation device.
     * @param config Validated admission and optional PP placement.
     * @param graph_config Exact graph-owned TP assignment and execution policies.
     * @return True after all required bindings and prepared owners are installed.
     */
    static bool configureOrchestratorWeightsImpl(
        DeviceGraphOrchestrator *orchestrator,
        std::shared_ptr<ModelContext> model_ctx,
        DeviceId device,
        const InferenceRunnerConfig &config,
        const GraphConfig &graph_config);

    static std::shared_ptr<PreparedWeightStore> installPreparedWeightStoreForPlan(
        WeightManager &weight_mgr,
        const InferenceRunnerConfig &config,
        const WeightPlan &weight_plan,
        const char *context)
    {
        if (config.prepared_weight_admission ==
                PreparedWeightAdmission::ReuseCertifiedCompleteSet &&
            !config.prepared_weight_store)
        {
            LOG_ERROR(
                context
                << " certified prepared-weight reuse has no exact "
                   "model-owned PreparedWeightStore");
            return nullptr;
        }
        const ModelContextId model_id = weight_plan.strategy().model_id;
        const auto installed_store =
            weight_mgr.preparedWeightStoreIfInitialized();

        /*
         * One model owns one additive prepared binding namespace. A TP runner
         * can materialize a primary sharded plan, a mirrored MTP terminal-head
         * plan, and an expert-residency plan in succession. Replacing the store
         * between those plans discards already-packed handles after their raw
         * tensors have been released, making later graph construction observe
         * an impossible half-prepared model. Reuse the installed authority and
         * reject any attempt to substitute a second explicit authority.
         */
        if (config.prepared_weight_store &&
            installed_store &&
            installed_store != config.prepared_weight_store)
        {
            LOG_ERROR(context
                      << " attempted to replace the model-owned prepared "
                         "weight store while composing weight plans");
            return nullptr;
        }

        auto store = config.prepared_weight_store
                         ? config.prepared_weight_store
                     : installed_store
                         ? installed_store
                         : std::make_shared<PreparedWeightStore>(model_id);

        if (!store->bindModelIdIfUnset(model_id))
        {
            LOG_ERROR(context << " prepared store model id mismatch: store="
                              << store->modelId().value
                              << " plan=" << model_id.value);
            return nullptr;
        }

        if (!installed_store)
            weight_mgr.setPreparedWeightStore(store);
        return store;
    }

    namespace
    {
        /** @brief Give the graph of a GPU serving session the same row memory that the planner has priced. */
        void bindServingRows(GraphConfig &graph, const InferenceRunnerConfig &config, DeviceId device)
        {
            if (!config.gpu_serving || !deepseek4::config(graph)) return;
            const auto &session = *config.gpu_serving;
            deepseek4::updateGraphExtension(graph, [&](deepseek4::DeepSeekV4GraphExtension &ext) {
                ext.serving_rows = deepseek4::DeepSeekV4ServingRows::declare(DeepSeekV4MemoryGeometry::fromConfig(*ext.config),
                    {.device = device, .rows = static_cast<int>(session.mostRows()), .context = graph.max_seq_len, .cards = static_cast<int>(session.cards),
                        .vocabulary = graph.vocab_size, .arithmetic = ext.routed_prefill_arithmetic});
            });
        }

        /**
         * @brief Resolve the model-setup memory authority at the factory edge.
         *
         * ModelContext and WeightManager own preparation lifetime, but child
         * graph orchestrators receive the authority as an explicit peer
         * dependency. Keeping this lookup here prevents caches and arenas from
         * downcasting an unrelated allocation owner later in setup.
         */
        std::shared_ptr<PhysicalMemoryAuthority>
        physicalMemoryAuthorityForModel(
            const std::shared_ptr<IModelContext> &model_ctx)
        {
            const auto concrete_model =
                std::dynamic_pointer_cast<ModelContext>(model_ctx);
            const auto weight_manager = concrete_model
                                            ? concrete_model
                                                  ->concreteWeightManager()
                                            : nullptr;
            return weight_manager
                       ? weight_manager->physicalMemoryAuthority()
                       : nullptr;
        }

        /**
         * @brief Materialize a participant's lowest-priority table after ordinary weight preparation.
         * @param context Model lifetime owner shared across graph families and TP participants.
         * @param graph Exact final participant geometry and concrete placement from admission.
         *
         * A fresh whole-source or fixed-range VRAM owner borrows the released ordinary-loader slot on an
         * explicit setup stream. Each consumer has its own immutable bank;
         * ModelContext joins duplicate setup calls and authenticates one source
         * generation across copies. Reuse requires the same placement/PMA and
         * performs no new allocation or payload transfer.
         */
        void prepareParticipantImmutableRowTableOriginal(
            const std::shared_ptr<IModelContext> &context, const GraphConfig &graph)
        {
            const auto &qfn_cfg = qwen4exp::config(graph);
            if (!qfn_cfg) return;
            const int ple = static_cast<int>(qfn_cfg->ngrams().decoder_layer);
            const auto& placement = graph.ngram_table_placement;
            const auto role = immutableRowTableParticipantRole(ple, graph.pp_layer_offset, graph.n_layers,
                graph.default_device, placement ? placement->fixedHeadPipeline() : nullptr);
            const bool pipeline_storage = role == ImmutableRowTableParticipantRole::FixedPipelineStorage;
            if (role == ImmutableRowTableParticipantRole::None) return;
            if (!placement)
                throw std::logic_error("PLE participant reached weight completion without admitted ngram placement");
            const auto model = std::dynamic_pointer_cast<ModelContext>(context);
            const auto memory = physicalMemoryAuthorityForModel(context);
            if (!model || !memory || memory->worldRank() != placement->worldRank())
                throw std::logic_error("PLE materialization requires its exact model and rank memory authority");
            const DeviceId device = graph.default_device;
            const auto execution = pipeline_storage ? ImmutableRowLookupExecution::FixedHeadShardGPU :
                placement->lookupForConsumer({memory->worldRank(), device});
            auto &transfers = TransferEngine::instance();
            const auto prepareNative = [&](const std::optional<ImmutableRowTableDevicePreparation>& upload) {
                if (pipeline_storage)
                    model->prepareImmutableRowTableForFixedPipelineOwner(*placement, memory, device, upload, transfers);
                else
                    model->prepareImmutableRowTableForConsumer(*placement, memory, device, upload, transfers);
            };
            if(execution==ImmutableRowLookupExecution::AdaptiveGPUCache)
            {
                if(const auto source=model->nativeContextPreparation()){
                    if(source->memory()!=memory)throw std::logic_error("PLE factory lost its original prepared source PMA");
                    auto permit=source->acquire(device);
                    if(permit.worker()->ownsCurrentThread())
                        throw std::logic_error("Prepared participant source must be materialized outside its original workers");
                    model->prepareImmutableRowTableForConsumer(*placement,memory,device,std::nullopt,transfers,
                        AdaptiveImmutableLookupDevicePreparation{device,permit.worker()->defaultStream()});
                    model->prepareAdaptiveImmutableLookupParticipants(graph);
                    return;
                }
                if(model->adaptiveImmutableLookupBoundary(device))
                {
                    model->prepareImmutableRowTableForConsumer(*placement,memory,device,std::nullopt,transfers);
                    model->prepareAdaptiveImmutableLookupParticipants(graph);
                    return;
                }
                auto &worker=GPUDeviceContextPool::instance().getContext(device);
                worker.submitAndWait([&] {
                    void *stream=worker.getOrCreateAuxiliaryStream("immutable_adaptive_lookup_metadata");
                    if(!stream)throw std::runtime_error("Adaptive ngram setup has no exact worker-owned stream");
                    model->prepareImmutableRowTableForConsumer(*placement,memory,device,std::nullopt,transfers,
                        AdaptiveImmutableLookupDevicePreparation{device,stream});
                });
                model->prepareAdaptiveImmutableLookupParticipants(graph);
                return;
            }
            if (!immutableRowLookupUsesNativeDeviceStorage(execution) || model->residentImmutableRowTable(device))
            {
                prepareNative(std::nullopt);
                return;
            }
            const auto weights = model->concreteWeightManager();
            if (!weights)
                throw std::logic_error("Resident ngram materialization lost its ordinary weight-loader authority");
            const auto staging = weights->releasedWeightLoadStaging(device);
            auto &worker = GPUDeviceContextPool::instance().getContext(device);
            worker.submitAndWait([&] {
                void *stream = worker.getOrCreateAuxiliaryStream("immutable_native_table_upload");
                if (!stream)
                    throw std::runtime_error("Resident ngram setup could not create its explicit upload stream");
                prepareNative(ImmutableRowTableDevicePreparation{device, stream, staging});
            });
        }

        /**
         * @brief Prepare one original shared source before any query-only peer captures.
         * @param context Original shared model lifetime, not a replacement source registry.
         * @param graph Genuine participant graph policy produced by this factory.
         * @throws std::exception On foreign membership, source failure, or original LocalTP abort.
         *
         * Every member of the replicated query cohort takes both cold boundaries.
         * Constructors remain concurrent: only this source-owned materialization
         * phase is ordered, before the ordinary graph family is captured. The
         * second boundary prevents source capture racing a peer's cold setup.
         */
        void prepareParticipantImmutableRowTable(
            const std::shared_ptr<IModelContext>& context, const GraphConfig& graph)
        {
            // Predictor/no-PLE graphs own no reader role and must not enter
            // a main-model cohort generation merely because policy is retained.
            const auto &qfn_cfg = qwen4exp::config(graph);
            if (!qfn_cfg) return;
            const int ple = static_cast<int>(qfn_cfg->ngrams().decoder_layer);
            const auto& placement = graph.ngram_table_placement;
            // Storage-only PP owners must finish the same drained-loader
            // materialization as PLE readers before serving ports are bound.
            if (immutableRowTableParticipantRole(ple, graph.pp_layer_offset, graph.n_layers,
                    graph.default_device, placement ? placement->fixedHeadPipeline() : nullptr) ==
                ImmutableRowTableParticipantRole::None) return;
            if (!placement || !placement->isGPUAdaptive() ||
                placement->gpuAdaptiveRequest().placement.mode != AdaptiveGPUCachePlacementMode::DeclaredRankLocal ||
                placement->gpuAdaptiveLayout().consumers().size() <= 1)
            {
                prepareParticipantImmutableRowTableOriginal(context, graph);
                return;
            }
            const auto& cohort = qwen4exp::graphExtensionOrDefault(graph).replicated_ple_cohort;
            if (!cohort)
                throw std::logic_error("Shared source materialization requires its original replicated LocalTP cohort");
            cohort->prepareSharedSource(graph.default_device, [&] {
                prepareParticipantImmutableRowTableOriginal(context, graph);
            });
        }


        /**
         * @brief Resolve the immutable flattened-row envelope for one graph family.
         *
         * `max_seq_len` remains the full KV context horizon.  Captured graph
         * allocations instead use the resident activation capacity selected by
         * MemoryPlanner, multiplied by the configured admission batch.  The
         * model graph receives this exact value so its private graph-stable
         * scratch cannot disagree with the arena and planner contracts.
         *
         * @return A positive flattened row capacity, or `std::nullopt` with a
         *         diagnostic in @p error when the request cannot be represented
         *         by the graph ABI.
         */
        std::optional<int> resolveMaximumGraphActivationRows(
            const InferenceRunnerConfig &config,
            DeviceId device,
            std::string &error)
        {
            const int sequence_rows = config.activation_seq_len > 0
                                          ? config.activation_seq_len
                                          : resolveActivationBufferSeqLen(
                                                config.max_seq_len,
                                                device);
            try
            {
                return OrdinaryTerminalProjectionCapacity::checkedFlattenedRows(config.batch_size, sequence_rows);
            }
            catch (const std::exception &failure)
            {
                error = failure.what();
                return std::nullopt;
            }
        }

        void installTPExecutorCancellation(
            GraphConfig &graph_config,
            ITPContext *tp_ctx,
            const std::string &log_prefix)
        {
            if (!tp_ctx || tp_ctx->degree() <= 1)
                return;

            if (!graph_config.executor_config.cancellation_requested)
            {
                graph_config.executor_config.cancellation_requested = [tp_ctx]()
                {
                    return tp_ctx->isAbortRequested();
                };
            }

            if (!graph_config.executor_config.stage_failure_callback)
            {
                graph_config.executor_config.stage_failure_callback = [tp_ctx, log_prefix](const std::string &stage_name, const std::string &reason)
                {
                    LOG_WARN(log_prefix << " stage failure triggers TP abort"
                                        << " stage='" << stage_name << "' reason='" << reason << "'");
                    tp_ctx->requestAbort();
                };
            }
        }

        int stableContinuationDomainId(const std::string &domain_name)
        {
            const size_t hashed = std::hash<std::string>{}(domain_name);
            return static_cast<int>(hashed & 0x3fffffffU);
        }

        std::vector<DeviceId> resolvedMoEAuthorityParticipants(
            const ILocalTPContext *local_tp_ctx,
            const ITPContext *tp_ctx,
            int fallback_world_size)
        {
            std::vector<DeviceId> participants;
            if (local_tp_ctx && local_tp_ctx->degree() > 1)
            {
                for (const auto &device : local_tp_ctx->devices())
                    participants.push_back(device.toLocalDeviceId());
                return participants;
            }

            if (const auto *global_tp_ctx = dynamic_cast<const IGlobalTPContext *>(tp_ctx))
            {
                if (global_tp_ctx->degree() > 1)
                {
                    for (int participant = 0; participant < global_tp_ctx->degree(); ++participant)
                        participants.push_back(DeviceId(DeviceType::CPU, participant));
                    return participants;
                }
            }

            for (int participant = 0; participant < std::max(1, fallback_world_size); ++participant)
                participants.push_back(DeviceId(DeviceType::CPU, participant));
            return participants;
        }

        std::vector<std::string> denseMoEDomainNames(const MoERoutedExpertPlacementPlan &plan)
        {
            std::vector<std::string> names;
            std::unordered_set<std::string> seen;
            auto add = [&](const std::string &name)
            {
                if (!name.empty() && seen.insert(name).second)
                    names.push_back(name);
            };

            add(plan.continuation_domain);
            add(plan.effectiveBaseModelDomain());
            add(plan.shared_expert_domain);
            for (const auto &domain : plan.dense_domains)
                add(domain.name);
            return names;
        }

        const ExecutionDomainDefinition *findDenseMoEDomain(
            const MoERoutedExpertPlacementPlan &plan,
            const std::string &name)
        {
            auto it = std::find_if(plan.dense_domains.begin(), plan.dense_domains.end(),
                                   [&](const auto &domain)
                                   {
                                       return domain.name == name;
                                   });
            return it == plan.dense_domains.end() ? nullptr : &*it;
        }

        const RoutedExpertDomain *findMoEExpertDomain(
            const MoERoutedExpertPlacementPlan &plan,
            const std::string &name)
        {
            auto it = std::find_if(plan.domains.begin(), plan.domains.end(),
                                   [&](const auto &domain)
                                   {
                                       return domain.name == name;
                                   });
            return it == plan.domains.end() ? nullptr : &*it;
        }

        /**
         * @brief Resolve one workload-specific assignment axis across routed tiers.
         * @param plan Graph-native routed-expert placement plan.
         * @param member Decode or prefill assignment member to inspect.
         * @param workload_name Stable workload name used in diagnostics.
         * @param error Optional actionable failure text.
         * @return Uniform assignment policy, or no value when routed tiers disagree.
         */
        std::optional<RoutedExpertAssignmentPolicy> routedOverlayAssignmentPolicy(
            const MoERoutedExpertPlacementPlan &plan,
            RoutedExpertAssignmentPolicy RoutedExpertDomain::*member,
            const char *workload_name,
            std::string *error)
        {
            RoutedExpertAssignmentPolicy policy = RoutedExpertAssignmentPolicy::StaticOwner;
            bool saw_policy = false;

            for (const auto &tier : plan.routed_tiers)
            {
                const auto *domain = findMoEExpertDomain(plan, tier.domain);
                if (!domain)
                    continue;

                if (!saw_policy)
                {
                    policy = domain->*member;
                    saw_policy = true;
                    continue;
                }

                if (domain->*member != policy)
                {
                    if (error)
                    {
                        *error = "mixed routed expert " +
                                 std::string(workload_name) +
                                 " assignment policies are not supported in one graph-native overlay: " +
                                 std::string(routedExpertAssignmentPolicyToString(policy)) +
                                 " and " +
                                 routedExpertAssignmentPolicyToString(domain->*member);
                    }
                    return std::nullopt;
                }
            }

            return saw_policy ? std::optional<RoutedExpertAssignmentPolicy>(policy)
                              : std::optional<RoutedExpertAssignmentPolicy>(RoutedExpertAssignmentPolicy::StaticOwner);
        }

        std::optional<RoutedExpertPhasePolicy> routedOverlayPhasePolicy(
            const MoERoutedExpertPlacementPlan &plan,
            std::string *error)
        {
            RoutedExpertPhasePolicy policy = RoutedExpertPhasePolicy::Uniform;
            bool saw_policy = false;

            for (const auto &tier : plan.routed_tiers)
            {
                const auto *domain = findMoEExpertDomain(plan, tier.domain);
                if (!domain)
                    continue;

                if (!saw_policy)
                {
                    policy = domain->routed_phase_policy;
                    saw_policy = true;
                    continue;
                }

                if (domain->routed_phase_policy != policy)
                {
                    if (error)
                    {
                        *error =
                            "mixed routed expert phase policies are not supported in one graph-native overlay: " +
                            std::string(routedExpertPhasePolicyToString(policy)) +
                            " and " +
                            routedExpertPhasePolicyToString(
                                domain->routed_phase_policy);
                    }
                    return std::nullopt;
                }
            }

            return saw_policy
                       ? std::optional<RoutedExpertPhasePolicy>(policy)
                       : std::optional<RoutedExpertPhasePolicy>(
                             RoutedExpertPhasePolicy::Uniform);
        }

        bool usesCurrentBatchLLEP(
            const MoERoutedExpertPlacementPlan &plan)
        {
            return std::any_of(
                plan.routed_tiers.begin(),
                plan.routed_tiers.end(),
                [&](const RoutedExpertTier &tier)
                {
                    const auto *domain =
                        findMoEExpertDomain(plan, tier.domain);
                    return domain &&
                           domain->routed_prefill_assignment_policy ==
                               RoutedExpertAssignmentPolicy::LeastLoadedResident;
                });
        }

        bool validateCurrentBatchLLEPOverlayPolicy(
            const MoERoutedExpertPlacementPlan &plan,
            std::string *error)
        {
            if (!plan.usesExpertOverlayAuthority() ||
                plan.routed_tiers.empty())
            {
                if (error)
                    *error =
                        "LLEP requires an enabled graph-native ExpertOverlay plan";
                return false;
            }

            for (const auto &tier : plan.routed_tiers)
            {
                const auto *domain = findMoEExpertDomain(plan, tier.domain);
                if (!domain)
                {
                    if (error)
                        *error = "routed tier '" + tier.name + "' references missing domain '" + tier.domain + "'";
                    return false;
                }

                if (domain->routed_prefill_assignment_policy !=
                    RoutedExpertAssignmentPolicy::LeastLoadedResident)
                {
                    if (error)
                    {
                        *error =
                            "domain '" + domain->name +
                            "' must explicitly declare "
                            "expert_prefill_assignment=least-loaded-resident "
                            "for current-batch LLEP";
                    }
                    return false;
                }

                if (domain->routed_decode_assignment_policy !=
                    RoutedExpertAssignmentPolicy::StaticOwner)
                {
                    if (error)
                    {
                        *error =
                            "domain '" + domain->name +
                            "' must explicitly declare "
                            "expert_decode_assignment=static-owner for the "
                            "economical LLEP target; verifier-sized work must "
                            "not run current-batch least-loaded planning";
                    }
                    return false;
                }

                if (!domain->supportsLeastLoadedResidentAssignment())
                {
                    if (error)
                    {
                        *error = "domain '" + domain->name +
                                 "' must be a multi-participant LocalTP/NodeTP expert-ID-apportioned domain for LLEP";
                    }
                    return false;
                }

            }

            return true;
        }

        bool overlayPlanDisablesDenseTP(const MoERoutedExpertPlacementPlan &plan)
        {
            return plan.usesExpertOverlayAuthority() &&
                   !plan.continuation_domain_spec.dense_tp_enabled;
        }

        int participantIndexForDenseDomain(
            const ExecutionDomainDefinition &domain,
            const std::shared_ptr<IMPIContext> &runner_mpi_ctx)
        {
            const int rank = runner_mpi_ctx ? runner_mpi_ctx->rank() : 0;
            for (size_t index = 0; index < domain.ranks.size(); ++index)
            {
                if (domain.ranks[index] == rank)
                    return static_cast<int>(index);
            }

            if (domain.owner_rank.has_value() && *domain.owner_rank == rank)
                return 0;

            return 0;
        }

        TPDomainParticipation denseDomainParticipation(
            const ExecutionDomainDefinition &domain,
            const std::shared_ptr<IMPIContext> &runner_mpi_ctx)
        {
            TPDomainParticipation participation;
            participation.domain_id = stableContinuationDomainId(domain.name);
            participation.domain_name = domain.name;
            participation.devices = domain.participants;
            participation.weights = domain.weights;
            participation.backend = domain.backend;
            participation.my_index_in_domain = participantIndexForDenseDomain(domain, runner_mpi_ctx);

            if ((domain.scope == ExecutionDomainScope::NODE_LOCAL ||
                 domain.scope == ExecutionDomainScope::GLOBAL) &&
                participation.backend == CollectiveBackendType::AUTO)
            {
                participation.backend = CollectiveBackendType::UPI;
            }

            return participation;
        }

        int overlayRankFor(
            const std::shared_ptr<IMPIContext> &overlay_mpi_ctx,
            const std::shared_ptr<IMPIContext> &runner_mpi_ctx)
        {
            if (overlay_mpi_ctx)
                return overlay_mpi_ctx->rank();
            if (runner_mpi_ctx)
                return runner_mpi_ctx->rank();
            return 0;
        }

        /**
         * @brief Bind dense continuation contexts from the resolved overlay domains.
         * @param graph_config Participant graph whose borrowed context map is populated.
         * @param owned_domain_tp_contexts Rank-local owners retaining created contexts.
         * @param runner_mpi_ctx Admitted execution membership, never discovery WORLD.
         * @param log_prefix Existing runner diagnostic identity.
         * @param runner_config Optional injected context with its established ownership.
         * @return Whether all required contexts are bound and retained.
         *
         * Domain scope is already resolved before graph construction. Forward it
         * unchanged to the context factory; a transport name or hostname cannot
         * reconstruct rank/node membership here. Graph stages borrow the owners
         * in owned_domain_tp_contexts and never initiate their own discovery.
         */
        bool populateMoEContinuationDomainTPContextsForGraph(
            GraphConfig &graph_config,
            DomainTPContextMap &owned_domain_tp_contexts,
            const std::shared_ptr<IMPIContext> &runner_mpi_ctx,
            const std::string &log_prefix,
            const InferenceRunnerConfig *runner_config)
        {
            const auto &plan = graph_config.moe.routed_expert_plan;
            if (!plan || !plan->usesExpertOverlayAuthority())
                return true;

            ITPContext *injected_tp_context = runner_config ? runner_config->tp_ctx : nullptr;
            // Local TP needs no MPI base; cross-rank creation must receive its
            // exact admitted namespace, never a guessed launcher-wide world.
            MPI_Comm base_comm = runner_mpi_ctx ? runner_mpi_ctx->communicator() : MPI_COMM_NULL;

            for (const auto &domain_name : denseMoEDomainNames(*plan))
            {
                const auto *domain = findDenseMoEDomain(*plan, domain_name);
                if (!domain || domain->participants.size() <= 1)
                    continue;

                if (graph_config.domain_tp_contexts.find(domain_name) != graph_config.domain_tp_contexts.end())
                    continue;

                if (injected_tp_context && domain_name == plan->continuation_domain &&
                    injected_tp_context->degree() == static_cast<int>(domain->participants.size()))
                {
                    graph_config.domain_tp_contexts[domain_name] = injected_tp_context;
                    LOG_DEBUG(log_prefix << " using injected "
                                         << tpScopeToString(injected_tp_context->scope())
                                         << " TP context for MoE continuation dense domain '"
                                         << domain_name << "'");
                    continue;
                }

                if (owned_domain_tp_contexts.find(domain_name) == owned_domain_tp_contexts.end())
                {
                    auto participation = denseDomainParticipation(*domain, runner_mpi_ctx);
                    auto ctx = TPContextFactory::createFromDomain(participation, domain->scope, base_comm);
                    if (!ctx)
                    {
                        LOG_WARN(log_prefix << " failed to create TP context for MoE continuation dense domain '"
                                            << domain_name << "'");
                        return false;
                    }
                    owned_domain_tp_contexts.emplace(domain_name, std::shared_ptr<ITPContext>(std::move(ctx)));
                }

                graph_config.domain_tp_contexts[domain_name] = owned_domain_tp_contexts.at(domain_name).get();
            }

            return true;
        }

        bool applyMoEExpertOverlayConfigToGraph(
            IModelContext &model_ctx,
            const InferenceRunnerConfig &config,
            const std::shared_ptr<IMPIContext> &runner_mpi_ctx,
            GraphConfig &graph_config,
            DomainTPContextMap &owned_domain_tp_contexts,
            const std::string &log_prefix)
        {
            auto plan = resolveMoERoutedExpertPlacementPlanForModel(model_ctx, config);
            if (!plan)
            {
                return true;
            }

            if (usesCurrentBatchLLEP(*plan))
            {
                std::string llep_error;
                if (!validateCurrentBatchLLEPOverlayPolicy(*plan, &llep_error))
                {
                    LOG_ERROR(log_prefix
                              << " invalid current-batch LLEP overlay: "
                              << llep_error);
                    return false;
                }
            }

            graph_config.moe.routed_expert_plan = plan;
            graph_config.moe.authority_execution =
                plan->authority_execution;
            if (config.moe_expert_overlay_decode_histogram &&
                !config.moe_expert_overlay_residency_authority)
            {
                LOG_ERROR(log_prefix
                          << " received an ExpertOverlay histogram without its "
                             "single residency authority");
                return false;
            }
            if (config.moe_expert_overlay_participant_residency &&
                !config.moe_expert_overlay_residency_authority)
            {
                LOG_ERROR(log_prefix
                          << " received participant prepared banks without "
                             "their global ExpertOverlay residency authority");
                return false;
            }
            if (config.moe_expert_overlay_residency_authority)
            {
                const auto published =
                    config.moe_expert_overlay_residency_authority->snapshot();
                if (!published || !published->valid() ||
                    !published->placement_plan)
                {
                    LOG_ERROR(log_prefix
                              << " received an invalid ExpertOverlay residency authority");
                    return false;
                }
                if (!config.moe_expert_overlay_participant_residency)
                {
                    LOG_ERROR(log_prefix
                              << " received an ExpertOverlay residency authority "
                                 "without process-local epoch-indexed prepared banks");
                    return false;
                }
                if (config.moe_expert_overlay_participant_residency
                        ->initialEpoch() != published->epoch)
                {
                    LOG_ERROR(log_prefix
                              << " ExpertOverlay prepared-bank initial epoch "
                              << config.moe_expert_overlay_participant_residency
                                     ->initialEpoch()
                              << " differs from published owner-map epoch "
                              << published->epoch);
                    return false;
                }
                if (config.moe_expert_overlay_residency_authority
                        ->maintenanceMode() !=
                    graph_config.moe.rebalance_config.mode)
                {
                    LOG_ERROR(log_prefix
                              << " ExpertOverlay authority maintenance mode '"
                              << moeRebalanceRuntimeModeToString(
                                     config.moe_expert_overlay_residency_authority
                                         ->maintenanceMode())
                              << "' differs from graph runtime mode '"
                              << moeRebalanceRuntimeModeToString(
                                     graph_config.moe.rebalance_config.mode)
                              << "'");
                    return false;
                }
                if (config.moe_expert_overlay_residency_authority
                        ->observesHistogram() &&
                    !config.moe_expert_overlay_decode_histogram)
                {
                    LOG_ERROR(log_prefix
                              << " observing ExpertOverlay maintenance has no shared histogram lifetime");
                    return false;
                }

                graph_config.moe.expert_overlay_residency_authority =
                    config.moe_expert_overlay_residency_authority;
                graph_config.moe.expert_overlay_participant_residency =
                    config.moe_expert_overlay_participant_residency;
                graph_config.moe.expert_overlay_cpu_joint_context=config.moe_expert_overlay_cpu_joint_context;
                graph_config.moe.decode_histogram =
                    config.moe_expert_overlay_decode_histogram.get();
                graph_config.moe.durable_residency_authority =
                    MoEDurableResidencyAuthorityKind::ExpertOverlayRCU;
            }
            graph_config.moe.overlay_mpi_ctx = config.moe_expert_overlay_mpi_ctx
                                                   ? config.moe_expert_overlay_mpi_ctx
                                                   : runner_mpi_ctx;
            graph_config.moe.rank_batch_transport_registry =
                config.moe_rank_batch_transport_registry;
            graph_config.moe.activation_batch_inventory=config.moe_rank_batch_transport_registry
                ? config.moe_rank_batch_transport_registry->activationBatchInventory() : nullptr;
            graph_config.moe.device_controller_fabric =
                config.moe_device_controller_fabric;
            graph_config.moe.node_local_route_exchange =
                config.moe_node_local_route_exchange;
            graph_config.moe.node_local_route_transport_policy =
                config.moe_node_local_route_transport_policy;
            graph_config.dense_tp_enabled = !overlayPlanDisablesDenseTP(*plan);
            graph_config.dense_tp_decode_replicated =
                graph_config.dense_tp_enabled &&
                plan->continuation_domain_spec.dense_decode_replicated;
            graph_config.dense_tp_decode_mirrored_embedding =
                graph_config.dense_tp_enabled &&
                plan->continuation_domain_spec.dense_decode_mirrored_embedding;

            std::string assignment_error;
            std::string compute_error;
            std::string phase_error;
            auto compute_policy =
                routedOverlayComputePolicy(*plan, &compute_error);
            if (!compute_policy)
            {
                LOG_ERROR(log_prefix
                          << " invalid MoE overlay routed compute policy: "
                          << compute_error);
                return false;
            }
            auto decode_assignment_policy = routedOverlayAssignmentPolicy(
                *plan,
                &RoutedExpertDomain::routed_decode_assignment_policy,
                "decode",
                &assignment_error);
            if (!decode_assignment_policy)
            {
                LOG_ERROR(log_prefix << " invalid MoE overlay routed decode assignment policy: "
                                     << assignment_error);
                return false;
            }
            auto prefill_assignment_policy = routedOverlayAssignmentPolicy(
                *plan,
                &RoutedExpertDomain::routed_prefill_assignment_policy,
                "prefill",
                &assignment_error);
            if (!prefill_assignment_policy)
            {
                LOG_ERROR(log_prefix << " invalid MoE overlay routed prefill assignment policy: "
                                     << assignment_error);
                return false;
            }
            auto phase_policy = routedOverlayPhasePolicy(*plan, &phase_error);
            if (!phase_policy)
            {
                LOG_ERROR(log_prefix << " invalid MoE overlay routed phase policy: "
                                     << phase_error);
                return false;
            }

            graph_config.moe.routed_compute_policy = *compute_policy;
            graph_config.moe.routed_phase_policy = *phase_policy;
            graph_config.moe.routed_decode_assignment_policy =
                *decode_assignment_policy;
            graph_config.moe.routed_prefill_assignment_policy =
                *prefill_assignment_policy;
            graph_config.refreshMoEExecutionPolicy();

            if (plan->usesExpertOverlayAuthority())
            {
                graph_config.moe.expert_overlay_runtime_plan.reset();
                graph_config.moe.expert_overlay_execution_plan.reset();
                LOG_DEBUG(log_prefix << " using graph-native MoE ExpertOverlay lowering");

                if (!populateMoEContinuationDomainTPContextsForGraph(
                        graph_config,
                        owned_domain_tp_contexts,
                        runner_mpi_ctx,
                        log_prefix,
                        &config))
                {
                    return false;
                }
            }

            return true;
        }

        std::shared_ptr<MoEExpertOverlayRuntimePlan> ensureMoEExpertOverlayRuntimePlanForGraph(
            GraphConfig &graph_config,
            const std::shared_ptr<IMPIContext> &runner_mpi_ctx,
            const std::string &log_prefix)
        {
            auto plan = graph_config.moe.routed_expert_plan;
            if (!plan || !plan->usesExpertOverlayAuthority())
                return nullptr;

            auto runtime_plan =
                graph_config.moe.expert_overlay_runtime_plan;
            const auto &overlay_ctx = graph_config.moe.overlay_mpi_ctx;
            if (!runtime_plan)
            {
                MoEExpertOverlayRuntimeResolverOptions options;
                options.current_world_rank = overlayRankFor(
                    overlay_ctx,
                    runner_mpi_ctx);
                /*
                 * A distributed graph-native overlay deliberately resolves
                 * the same immutable topology on every rank. Only the
                 * continuation rank owns the dense graph; auxiliary ranks own
                 * their exact participant graph.
                 */
                options.validate_mvp_root_reachability =
                    !overlay_ctx || overlay_ctx->world_size() <= 1;
                runtime_plan =
                    resolveMoEExpertOverlayRuntimePlan(plan, options);
                graph_config.moe.expert_overlay_runtime_plan = runtime_plan;
                LOG_DEBUG(log_prefix
                          << " resolved MoE overlay runtime plan: "
                          << runtime_plan->diagnostics());
            }

            if (!graph_config.moe.expert_overlay_execution_plan)
            {
                const int world_size =
                    overlay_ctx ? overlay_ctx->world_size() : 1;
                graph_config.moe.expert_overlay_execution_plan =
                    std::make_shared<MoEExpertOverlayExecutionPlan>(
                        buildMoEExpertOverlayExecutionPlan(
                            *runtime_plan, world_size));
            }
            return runtime_plan;
        }

        // =====================================================================
        // Host RAM preflight check
        // =====================================================================
        // Uses the canonical system observation to determine if the system has
        // enough allocatable RAM to hold model weights during loading.
        // For GPU: weights are staged in host RAM temporarily before H2D transfer.
        // For CPU: weights remain in host RAM for the entire inference session.
        /** @brief Source payload geometry needed by the canonical load BOM. */
        struct EagerLoadSourceGeometry
        {
            size_t total_bytes = 0;
            size_t maximum_tensor_bytes = 0;
        };

        /// Compute source geometry for all weights loaded by this rank.
        EagerLoadSourceGeometry computeEagerLoadSourceGeometry(
            const GGUFModel &model,
            const std::vector<std::pair<std::string, bool>> &weights_to_load,
            const std::vector<const char *> &global_weights)
        {
            EagerLoadSourceGeometry result;
            const auto add = [&](std::uint64_t bytes)
            {
                if (bytes > std::numeric_limits<size_t>::max() ||
                    static_cast<size_t>(bytes) >
                        std::numeric_limits<size_t>::max() -
                            result.total_bytes)
                {
                    throw std::overflow_error(
                        "Host model-load source geometry exceeds size_t");
                }
                const size_t local_bytes = static_cast<size_t>(bytes);
                result.total_bytes += local_bytes;
                result.maximum_tensor_bytes = std::max(
                    result.maximum_tensor_bytes, local_bytes);
            };
            for (const auto &[name, is_optional] : weights_to_load)
            {
                (void)is_optional;
                if (auto *info = model.findTensor(name))
                    add(info->size_bytes);
            }
            // Use the same scoped globals as actual eager materialization.
            // A middle PP stage does not stage the vocabulary head or table.
            for (const char *global_name : global_weights)
            {
                if (auto *info = model.findTensor(global_name))
                    add(info->size_bytes);
            }
            return result;
        }

        bool hostRamPreflight(
            const GGUFModel &model,
            const std::vector<std::pair<std::string, bool>> &weights_to_load,
            const std::vector<const char *> &global_weights,
            DeviceId device,
            bool use_mmap,
            int world_rank)
        {
            const EagerLoadSourceGeometry source =
                computeEagerLoadSourceGeometry(model, weights_to_load, global_weights);
            const size_t eager_weight_bytes = source.total_bytes;
            /**
             * Native GPU weights remain file-backed and are read directly into
             * the pinned upload ring. They therefore consume the configured
             * bounded staging budget, not one anonymous-RAM copy of every model
             * tensor. CPU and explicit --no-mmap paths retain the historical
             * full eager-footprint requirement.
             */
            const auto &load_config = debugEnv().rocm;
            const bool bounded_gpu_load =
                device.is_gpu() && use_mmap &&
                load_config.repack_budget_mb > 0;
            const GPUWeightLoadMemoryGeometry upload_geometry =
                device.is_gpu()
                    ? resolveGPUWeightLoadMemoryGeometry(
                          source.maximum_tensor_bytes,
                          configuredGPUWeightLoadMemoryPolicy())
                    : GPUWeightLoadMemoryGeometry{};
            const auto observation = observeSystemMemoryCapacity();
            if (!observation.valid() ||
                observation.admission_available_bytes == 0)
            {
                LOG_ERROR(
                    "[HostRAM] Canonical host-memory observation is unavailable; model loading cannot be admitted safely");
                return false;
            }
            const auto memory_bom = hostWeightLoadMemoryBOM(
                PhysicalMemoryResource{
                    .world_rank = world_rank,
                    .device = DeviceId::cpu(),
                    .total_bytes = observation.total_bytes,
                    .admission_available_bytes =
                        observation.admission_available_bytes,
                },
                eager_weight_bytes,
                device.is_gpu(),
                use_mmap,
                upload_geometry.host_staging_bytes);
            const size_t required_bytes = memory_bom.incrementalBytes();
            if (required_bytes == 0)
                return true;

            const size_t available_bytes =
                memory_bom.resource().admission_available_bytes;

            const double required_gb = static_cast<double>(required_bytes) / (1024.0 * 1024.0 * 1024.0);
            const double available_gb = static_cast<double>(available_bytes) / (1024.0 * 1024.0 * 1024.0);

            if (memory_bom.fits())
            {
                const PhysicalMemoryAdmissionCertificate admission(
                    memory_bom);
                LOG_DEBUG("[HostRAM] Preflight passed: need "
                          << std::fixed << std::setprecision(1) << required_gb
                          << " GB, available " << available_gb << " GB"
                          << (bounded_gpu_load
                                  ? " (bounded mmap-to-GPU staging)"
                                  : device.is_gpu()
                                        ? " (temporary staging for GPU transfer)"
                                        : " (retained for CPU inference)"));
                LOG_DEBUG(
                    "[HostRAM] Certified physical BOM: "
                    << admission.bom().summary());
                return true;
            }

            // Failure — construct helpful error message
            LOG_ERROR("[HostRAM] Insufficient host memory for weight loading.\n"
                      << "  Required:  " << std::fixed << std::setprecision(1) << required_gb << " GB (model weights)\n"
                      << "  Available: " << available_gb << " GB (canonical host-memory observation)\n"
                      << "  Device:    " << device.to_string()
                      << (bounded_gpu_load
                              ? " (bounded mmap-to-GPU staging)"
                              : device.is_gpu()
                                    ? " (host RAM needed temporarily for GPU transfer)"
                                    : " (host RAM retained for CPU inference)")
                      << "\n"
                      << "  Mitigations:\n"
                      << "    - Free system memory (close other applications)\n"
                      << "    - Use a smaller or more quantized model\n"
                      << "    - Set LLAMINAR_WEIGHT_STREAMING=1 for GPU (streams weights on demand)\n"
                      << "    - Use tensor parallelism across machines (-tp with MPI sharding)");
            return false;
        }

        void appendRequiredWeightsUnique(
            std::vector<std::pair<std::string, bool>> &weights_to_load,
            const std::vector<std::string> &names)
        {
            std::unordered_set<std::string> seen;
            seen.reserve(weights_to_load.size() + names.size());
            for (const auto &[name, _] : weights_to_load)
                seen.insert(name);

            for (const auto &name : names)
            {
                if (seen.insert(name).second)
                    weights_to_load.emplace_back(name, false);
            }
        }

        bool appendMTPWeightsIfRequested(
            const InferenceRunnerConfig &config,
            ModelContext &model_ctx,
            const std::string &architecture,
            WeightValidationResult &validation,
            const std::string &log_prefix)
        {
            if (!retainsMTPGraphCapacity(config.mtp))
                return true;

            auto loader = model_ctx.loader();
            if (!loader)
            {
                LOG_ERROR(log_prefix << " retained MTP capacity was requested, but model loader is unavailable");
                return false;
            }

            MTPWeightManifest mtp_manifest = discoverMTPWeightManifest(
                *loader,
                architecture,
                model_ctx.totalBlockCount(),
                /*explicit_mtp=*/true);

            if (!mtp_manifest.available)
            {
                LOG_ERROR(log_prefix << " " << mtp_manifest.diagnostic);
                if (!mtp_manifest.missing_required.empty())
                {
                    LOG_ERROR(log_prefix << " Missing MTP weight examples: "
                                         << mtp_manifest.missing_required.front()
                                         << (mtp_manifest.missing_required.size() > 1 ? " ..." : ""));
                }
                return false;
            }

            appendRequiredWeightsUnique(validation.weights_to_load, mtp_manifest.requiredNames());
            LOG_DEBUG(log_prefix << " MTP weight manifest resolved: depth="
                                 << mtp_manifest.depth << " " << mtp_manifest.diagnostic);
            return true;
        }

    } // namespace

    bool applyMoEExpertOverlayConfigToGraphForTesting(
        IModelContext &model_ctx,
        const InferenceRunnerConfig &config,
        const std::shared_ptr<IMPIContext> &runner_mpi_ctx,
        GraphConfig &graph_config,
        DomainTPContextMap &owned_domain_tp_contexts,
        const std::string &log_prefix)
    {
        return applyMoEExpertOverlayConfigToGraph(
            model_ctx,
            config,
            runner_mpi_ctx,
            graph_config,
            owned_domain_tp_contexts,
            log_prefix);
    }

    /**
     * @brief Validate graph ownership without redirecting a participant's device.
     * @param graph_config Admitted graph policy and retained overlay descriptors.
     * @param runner_mpi_ctx Exact communicator owning this participant.
     * @param requested_device Device whose local graph is being constructed.
     * @param log_prefix Diagnostic context used while resolving descriptors.
     * @return The unchanged requested device after continuation/ownership checks.
     * @throws std::runtime_error for an unavailable continuation collective or
     *         a request naming a device not owned by this graph participant.
     */
    DeviceId resolveMoEExpertOverlayExecutionDeviceForGraph(
        GraphConfig &graph_config,
        const std::shared_ptr<IMPIContext> &runner_mpi_ctx,
        DeviceId requested_device,
        const std::string &log_prefix)
    {
        auto runtime_plan = ensureMoEExpertOverlayRuntimePlanForGraph(
            graph_config,
            runner_mpi_ctx,
            log_prefix);
        if (!runtime_plan)
            return requested_device;

        const DeviceId continuation_device = runtime_plan->continuationDevice();
        if (!continuation_device.is_valid())
            return requested_device;

        const auto &continuation_domain = runtime_plan->continuationDomain();
        continuation_domain.validateContinuationCollectiveRuntime();

        const bool requested_is_continuation_participant =
            std::any_of(
                continuation_domain.participants.begin(),
                continuation_domain.participants.end(),
                [&](const MoEOverlayDomainParticipant &participant)
                {
                    return participant.locally_addressable &&
                           participant.local_device == requested_device;
                });
        if (requested_is_continuation_participant)
        {
            return requested_device;
        }

        /*
         * Distributed graph-native overlays build one participant-local graph
         * per MPI rank.  A non-root graph must therefore retain its explicitly
         * requested local expert device instead of being rewritten to the
         * continuation device.  The runtime descriptor records both rank and
         * device ownership, so this admission check cannot accidentally allow
         * a rank to execute another participant's graph.
         */
        const auto &overlay_ctx = graph_config.moe.overlay_mpi_ctx;
        if (overlay_ctx && overlay_ctx->world_size() > 1)
        {
            const int current_rank = overlay_ctx->rank();
            const bool requested_is_owned_overlay_participant =
                std::any_of(
                    runtime_plan->domains().begin(),
                    runtime_plan->domains().end(),
                    [&](const MoEOverlayRuntimeDomain &domain)
                    {
                        return std::any_of(
                            domain.participants.begin(),
                            domain.participants.end(),
                            [&](const MoEOverlayDomainParticipant &participant)
                            {
                                return participant.world_rank_known &&
                                       participant.world_rank == current_rank &&
                                       participant.locally_addressable &&
                                       participant.local_device == requested_device;
                            });
                    });
            if (requested_is_owned_overlay_participant)
                return requested_device;
        }

        throw std::runtime_error(
            "MoE expert overlay graph runner requested device " +
            requested_device.to_string() +
            " is not a participant of continuation domain '" +
            continuation_domain.name +
            "'; expected one of the explicit continuation participants, root=" +
            continuation_device.to_string() +
            ". Refusing to rewrite the graph to a different device.");
    }

    void validateMoEDurableResidencyAuthorityForGraph(
        const GraphConfig &graph_config,
        const ILocalTPContext *local_tp_ctx,
        const ITPContext *tp_ctx)
    {
        const auto rebalance_config = graph_config.moe.rebalance_config;
        if (graph_config.moe.expert_overlay_residency_authority)
        {
            /*
             * ExpertOverlay has one RCU owner map and histogram regardless of
             * whether its topology has one or several priority tiers. The
             * shared authority was installed before any child graph was built.
             */
            if (!graph_config.moe.usesExpertOverlayDurableResidencyAuthority())
            {
                throw std::logic_error(
                    "ExpertOverlay residency authority is bound without the "
                    "typed ExpertOverlayRCU durable authority");
            }
            if (!graph_config.moe.routed_expert_plan)
            {
                throw std::logic_error(
                    "ExpertOverlay residency authority is bound without its "
                    "frozen routed-expert plan");
            }
            const auto required_execution =
                resolveMoEOverlayAuthorityExecutionKind(
                    *graph_config.moe.routed_expert_plan);
            if (graph_config.moe.authority_execution != required_execution ||
                graph_config.moe.routed_expert_plan->authority_execution !=
                    required_execution)
            {
                throw std::logic_error(
                    "ExpertOverlay graph authority execution is unresolved or "
                    "does not match the frozen topology");
            }
            return;
        }
        if (graph_config.moe.usesExpertOverlayDurableResidencyAuthority())
        {
            throw std::logic_error(
                "Typed ExpertOverlayRCU durable authority has no residency "
                "authority object");
        }
        if (graph_config.moe.expert_overlay_runtime_plan ||
            (graph_config.moe.routed_expert_plan &&
             graph_config.moe.routed_expert_plan
                 ->usesExpertOverlayAuthority()))
        {
            throw std::logic_error(
                "Routed ExpertOverlay topology reached graph construction "
                "without its ExpertOverlayRCU residency authority");
        }
        if (rebalance_config.mode == MoERebalanceRuntimeMode::Off ||
            !graph_config.moe.enabled() ||
            nemochonk::config(graph_config) != nullptr)
        {
            return;
        }

        int fallback_world_size = 1;
        if (local_tp_ctx && local_tp_ctx->degree() > 1)
            fallback_world_size = local_tp_ctx->degree();
        else if (const auto *global_tp_ctx = dynamic_cast<const IGlobalTPContext *>(tp_ctx))
            fallback_world_size = std::max(1, global_tp_ctx->degree());

        const auto participants = resolvedMoEAuthorityParticipants(
            local_tp_ctx, tp_ctx, fallback_world_size);
        if (participants.size() > 1u)
        {
            throw std::logic_error(
                "Multi-participant MoE reached graph construction without "
                "universal ExpertOverlay authority normalization");
        }

        /* A single participant cannot improve placement through movement. It
         * therefore needs neither a durable writer nor a shadow histogram;
         * the ordinary static graph remains authoritative. */
    }

    std::shared_ptr<MoERoutedExpertPlacementPlan> resolveMoERoutedExpertPlacementPlanForModel(
        IModelContext &model_ctx,
        const InferenceRunnerConfig &config)
    {
        auto plan = config.moe_routed_expert_plan;
        if (!plan)
            return nullptr;
        if (!plan->usesExpertOverlayAuthority())
            return plan;

        const auto required_authority_execution =
            resolveMoEOverlayAuthorityExecutionKind(*plan);
        if (plan->authority_execution !=
                MoEOverlayAuthorityExecutionKind::Unresolved &&
            plan->authority_execution != required_authority_execution)
        {
            throw std::invalid_argument(
                "ExpertOverlay plan authority execution '" +
                std::string(toString(plan->authority_execution)) +
                "' conflicts with topology-required '" +
                std::string(toString(required_authority_execution)) + "'");
        }
        const bool needs_frozen_clone =
            plan->authority_execution != required_authority_execution ||
            plan->continuation_domain_spec.domain.empty();
        if (needs_frozen_clone)
        {
            plan = std::make_shared<MoERoutedExpertPlacementPlan>(*plan);
            plan->authority_execution = required_authority_execution;

            /*
             * The declarative CLI has one canonical continuation-domain
             * selector.  The nested specification may override it for typed
             * programmatic plans, but an omitted override must be resolved
             * while freezing—not independently by graph, capacity, and
             * orchestration consumers.  A frozen plan is therefore complete
             * and never asks a downstream caller to reconstruct topology.
             */
            if (plan->continuation_domain_spec.domain.empty())
            {
                plan->continuation_domain_spec.domain =
                    plan->continuation_domain;
            }
        }

        const auto metadata =
            resolveMoERoutedExpertModelMetadataForModel(
                model_ctx,
                config.mtp,
                config.pp_stage_config);
        if (plan->first_model_layer != metadata.first_model_layer)
            throw std::invalid_argument(
                "ExpertOverlay placement plan does not own this runner's pipeline stage");

        if (plan->placements.empty())
        {
            MoERoutedExpertPlacementPlan planning_input = *plan;
            (void)applyMoERoutedExpertStartupSeeding(
                planning_input,
                metadata,
                model_ctx.path(),
                config.moe_startup_seeding);
            auto planner_result = MoERoutedExpertPlacementPlanner::plan(
                planning_input,
                metadata);
            auto resolved = std::make_shared<MoERoutedExpertPlacementPlan>(
                std::move(planner_result.planned_plan));
            validateMoERoutedExpertPlacementPlanOrThrow(
                *resolved,
                MoERoutedExpertPlacementValidationOptions{
                    .layer_count = metadata.num_layers,
                    .routed_expert_count = metadata.num_experts,
                });
            return resolved;
        }

        const int raw_layer_count =
            std::max(model_ctx.totalBlockCount(), model_ctx.blockCount());
        const int end_model_layer = metadata.first_model_layer + metadata.num_layers;
        const bool has_inactive_trailing_sidecar =
            !retainsMTPGraphCapacity(config.mtp) &&
            (!config.pp_stage_config || config.pp_stage_config->has_lm_head) &&
            end_model_layer < raw_layer_count;
        bool needs_runtime_view = false;
        for (const auto &placement : plan->placements)
        {
            if (metadata.containsModelLayer(placement.layer))
                continue;

            if (!has_inactive_trailing_sidecar ||
                placement.layer < end_model_layer ||
                placement.layer >= raw_layer_count)
            {
                /*
                 * Do not discard a malformed or unknown layer merely because
                 * this runner has MTP disabled. Only the tensor-authenticated
                 * trailing NextN interval is eligible for projection out of
                 * the runtime view; every other mismatch must fail validation.
                 */
                validateMoERoutedExpertPlacementPlanOrThrow(
                    *plan,
                    MoERoutedExpertPlacementValidationOptions{
                        .layer_count = metadata.num_layers,
                        .routed_expert_count = metadata.num_experts,
                    });
            }
            needs_runtime_view = true;
        }

        if (!needs_runtime_view)
        {
            validateMoERoutedExpertPlacementPlanOrThrow(
                *plan,
                MoERoutedExpertPlacementValidationOptions{
                    .layer_count = metadata.num_layers,
                    .routed_expert_count = metadata.num_experts,
                });
            return plan;
        }

        /*
         * The caller's declarative all-feature plan remains immutable and can
         * be reused by an MTP-enabled runner. This clone is the exact graph
         * family's placement authority, containing only banks that can be
         * constructed and published during this runner's initialization.
         */
        auto runtime_plan =
            std::make_shared<MoERoutedExpertPlacementPlan>(*plan);
        std::erase_if(
            runtime_plan->placements,
            [&](const RoutedExpertLayerPlacement &placement)
            {
                return placement.layer >= end_model_layer;
            });
        validateMoERoutedExpertPlacementPlanOrThrow(
            *runtime_plan,
            MoERoutedExpertPlacementValidationOptions{
                .layer_count = metadata.num_layers,
                .routed_expert_count = metadata.num_experts,
            });
        return runtime_plan;
    }

    MoERoutedExpertModelMetadata resolveMoERoutedExpertModelMetadataForModel(
        IModelContext &model_ctx,
        const MTPRuntimeConfig &mtp,
        const std::optional<FactoryPPStageConfig> &pp_stage)
    {
        if (pp_stage)
            pp_stage->requireValidForModel(model_ctx);
        auto loader = model_ctx.loader();
        const std::string &arch = model_ctx.architecture();

        MoERoutedExpertModelMetadata metadata;
        const int raw_layer_count =
            std::max(model_ctx.totalBlockCount(), model_ctx.blockCount());
        metadata.num_layers = raw_layer_count;
        metadata.main_inference_layer_count = raw_layer_count;
        if (loader)
        {
            const int main_layer_count = mainLayerCountExcludingMTP(
                *loader,
                arch,
                raw_layer_count);
            metadata.num_layers = main_layer_count;
            metadata.main_inference_layer_count = main_layer_count;

            if (retainsMTPGraphCapacity(mtp) &&
                (!pp_stage || pp_stage->has_lm_head))
            {
                const MTPWeightManifest manifest = discoverMTPWeightManifest(
                    *loader,
                    arch,
                    raw_layer_count,
                    /*explicit_mtp=*/true);
                if (!manifest.available)
                {
                    throw std::invalid_argument(
                        "MTP-capable routed-expert placement could not resolve "
                        "the model's NextN weight manifest: " +
                        manifest.diagnostic);
                }

                int next_routed_layer = main_layer_count;
                for (const auto &depth : manifest.depths)
                {
                    if (!depth.moe_ffn_layout)
                        continue;
                    if (depth.source_layer_index != next_routed_layer)
                    {
                        throw std::invalid_argument(
                            "MTP routed-expert source layer " +
                            std::to_string(depth.source_layer_index) +
                            " is not the next contiguous layer after runtime "
                            "layer " + std::to_string(next_routed_layer - 1));
                    }
                    ++next_routed_layer;
                }
                metadata.num_layers = next_routed_layer;
            }
        }
        if (pp_stage)
        {
            // A stage owns compact storage for its main interval. Only the
            // terminal stage builds routed NextN graphs and retains their
            // banks, including when an MTP-off control retains graph capacity.
            const int retained_sidecar_count =
                metadata.num_layers - metadata.main_inference_layer_count;
            metadata.first_model_layer = pp_stage->first_layer;
            metadata.num_layers = pp_stage->layerCount() + retained_sidecar_count;
            metadata.main_inference_layer_count = pp_stage->last_layer;
        }
        metadata.num_experts =
            loader ? loader->getInt(arch + ".expert_count", 0) : 0;
        metadata.d_model = model_ctx.embeddingLength();
        metadata.routed_intermediate_size =
            loader
                ? loader->getInt(
                      arch + ".expert_feed_forward_length", 0)
                : 0;
        if (metadata.routed_intermediate_size <= 0)
            metadata.routed_intermediate_size = model_ctx.feedForwardLength();
        metadata.shared_intermediate_size =
            metadata.routed_intermediate_size;
        metadata.has_shared_expert =
            loader &&
            loader->getInt(arch + ".expert_shared_count", 0) > 0;
        return metadata;
    }

    static PreparedWeightKind expectedGemmPreparedKind(DeviceId device)
    {
        if (device.is_cuda())
            return PreparedWeightKind::CudaInt8PackedGemm;
        if (device.is_rocm())
            return PreparedWeightKind::RocmInt8PackedGemm;
        return PreparedWeightKind::CpuPackedGemm;
    }

    static bool isMoEExpertTensorName(const std::string &name)
    {
        return name.find("_exps.weight") != std::string::npos;
    }

    static PreparedWeightKind expectedPreparedKindForWeight(
        const WeightManager &weight_mgr,
        const std::string &name,
        DeviceId device)
    {
        if (isMoEExpertTensorName(name))
            return PreparedWeightKind::None;
        try
        {
            if (weight_mgr.isGemmWeight(name))
                return expectedGemmPreparedKind(device);
        }
        catch (const std::exception &e)
        {
            LOG_WARN("[InferenceRunner] Could not classify prepared kind for " << name << ": " << e.what());
        }
        return PreparedWeightKind::None;
    }

    static WeightManagerConfig makeWeightManagerConfigForGraph(
        const std::string &architecture,
        const GraphConfig &graph_config,
        bool include_tp_config)
    {
        const WeightShardingMode expert_mode =
            graph_config.moe.routed_compute_policy == RoutedExpertComputePolicy::Replicated
                ? WeightShardingMode::Replicate
                : WeightShardingMode::ExpertIdApportioned;

        if(graph_config.tp_source_declaration && graph_config.tp_source_declaration->coverage()==KVHeadCoveragePolicy::QueryInterval)
        {
            if(!include_tp_config || !graph_config.tp_config)
                throw std::invalid_argument("declared query TP graph lost its physical weight assignment");
            std::vector<DeviceId> members;
            for(const auto &assignment:graph_config.tp_config->assignments())members.push_back(assignment.device);
            graph_config.tp_source_declaration->validate(*graph_config.tp_config,members);
        }
        WeightManagerConfig wm_config;
        wm_config.sharding = SchemaFactoryRegistry::getWeightShardingConfig(architecture);
        if (graph_config.moe.num_experts > 0 && architecture != kDeepSeekV4Architecture)
        {
            for (auto &pattern : wm_config.sharding.patterns)
            {
                if (pattern.pattern == "ffn_gate_exps.weight" ||
                    pattern.pattern == "ffn_up_exps.weight" ||
                    pattern.pattern == "ffn_down_exps.weight")
                {
                    pattern.mode = expert_mode;
                    pattern.description = graph_config.moe.routed_compute_policy == RoutedExpertComputePolicy::Replicated
                                              ? "MoE routed expert weights - replicated"
                                              : "MoE routed expert weights - expert-id parallel";
                }
            }
        }
        if (graph_config.n_heads > 0 && graph_config.head_dim > 0)
        {
            wm_config.dimensions.n_heads = graph_config.n_heads;
            wm_config.dimensions.n_kv_heads = graph_config.n_kv_heads;
            wm_config.dimensions.head_dim = graph_config.head_dim;
        }
        if (graph_config.gdn.enabled())
        {
            wm_config.dimensions.gdn_n_k_heads = graph_config.gdn.group_count;
            wm_config.dimensions.gdn_n_v_heads = graph_config.gdn.time_step_rank;
            wm_config.dimensions.gdn_d_state = graph_config.gdn.state_size;
        }
        if (include_tp_config)
        {
            wm_config.tp_config = graph_config.tp_config;
            wm_config.deepseek_v4_family =
                deepseek4::graphExtensionOrDefault(graph_config).routed_prefill_arithmetic;
        }
        wm_config.routed_expert_assignment = {
            .owner_order = graph_config.moe.owner_order,
            .participant_index = graph_config.moe.owner_participant_index,
            .participant_count = graph_config.moe.owner_participant_count,
        };
        return wm_config;
    }

    static void configureWeightManagerForGraph(
        WeightManager &weight_mgr,
        const std::string &architecture,
        const GraphConfig &graph_config,
        bool include_tp_config)
    {
        weight_mgr.configure(makeWeightManagerConfigForGraph(
            architecture, graph_config, include_tp_config));
    }

    static WeightRequirement makeSingleDeviceRequirement(
        const WeightManager &weight_mgr,
        const std::string &canonical_name,
        DeviceId device,
        bool required = true,
        WeightRole role = WeightRole::Other,
        std::string source_name = {},
        WeightDerivationKind derivation = WeightDerivationKind::Source,
        std::optional<DeviceId> lookup_device = DeviceId::cpu(),
        int tp_rank_or_device_index = 0,
        int tp_domain = -1,
        int pp_stage = -1,
        WeightSliceSpec slice = {},
        bool bypass_tensor_parallel = false)
    {
        WeightRequirement requirement;
        requirement.canonical_name = canonical_name;
        requirement.source_name = std::move(source_name);
        requirement.required = required;
        requirement.role = role;
        requirement.derivation = derivation;
        requirement.tp_domain = tp_domain;
        requirement.tp_rank_or_device_index = tp_rank_or_device_index;
        requirement.pp_stage = pp_stage;
        requirement.target_device = device;
        requirement.lookup_device = lookup_device;
        requirement.bypass_tensor_parallel = bypass_tensor_parallel;
        requirement.host_policy = device.is_cpu()
                                      ? WeightHostPolicy::RequiredForCPUExecution
                                      : WeightHostPolicy::RequiredUntilGraphMaterialized;
        requirement.expected_prepared_kind =
            role == WeightRole::Embedding && device.is_gpu()
                ? PreparedWeightKind::PreparedEmbedding
                : (role == WeightRole::Embedding
                       ? PreparedWeightKind::None
                       : expectedPreparedKindForWeight(weight_mgr, canonical_name, device));
        requirement.slice = slice;
        return requirement;
    }

    struct SingleDeviceWeightPlanOptions
    {
        /** Persistent BOM owner inherited by the complete frozen set. */
        PhysicalMemoryOwner physical_memory_owner =
            PhysicalMemoryOwner::PrimaryModelWeights;
        bool include_terminal_mtp_embedding = false;
        int tp_rank_override = -1;
        bool bypass_tensor_parallel = false;
        /**
         * Keep routed-expert tensors complete while ordinary dense weights
         * continue to follow the enclosing tensor-parallel plan. This is the
         * physical weight-residency counterpart of
         * RoutedExpertComputePolicy::Replicated: every graph participant must
         * be able to execute every selected expert without consulting another
         * participant or reconstructing a full tensor from TP slices.
         */
        bool replicate_routed_experts = false;
        bool dense_decode_replicated_subset = false;
        /**
         * Materialize only the learned MTP predictor replica. Its typed
         * routed-parent authority determines whether the replica owns complete
         * parents or borrows prepared expert residency from ExpertOverlay.
         */
        bool replicated_mtp_sidecar_subset = false;
        /** Typed physical owner of routed parents in an MTP replica. */
        MTPRoutedExpertWeightAuthority mtp_routed_expert_weight_authority =
            MTPRoutedExpertWeightAuthority::SidecarParticipant;
        /** Include a complete token embedding in the auxiliary frozen set. */
        bool include_replicated_embedding = false;
        /** Include output norm and full-vocabulary head in the auxiliary set. */
        bool include_replicated_terminal_head = false;
        bool dense_decode_mirrored_embedding_only = false;
        bool replicated_terminal_lm_head_only = false;
        bool replicated_terminal_bindings_only = false;
        /** Skip eager CPU loading/packing of main-layer routed experts managed by Issue #76 SSD cache. */
        bool exclude_cpu_storage_backed_routed_experts = false;
        const CpuRoutedExpertStorageCache *cpu_expert_storage_cache = nullptr;
    };

    /**
     * @brief Return whether a graph needs complete routed-expert tensors on each TP participant.
     *
     * The graph compute policy and the weight materialization policy are one
     * contract. A replicated graph with expert-ID-apportioned source tensors is
     * invalid: it advertises full local execution but physically owns only a
     * subset of experts. Keeping this predicate beside weight-plan creation
     * makes that mismatch structurally difficult to introduce.
     *
     * @param graph_config Fully resolved per-participant graph configuration.
     * @return true when routed-expert requirements must bypass TP slicing.
     */
    bool needsReplicatedRoutedExpertWeights(const GraphConfig &graph_config)
    {
        return graph_config.moe.enabled() &&
               graph_config.moe.routed_compute_policy ==
                   RoutedExpertComputePolicy::Replicated;
    }

    /**
     * @brief Return true when TP MTP needs a replicated terminal head.
     *
     * This is narrower than dense decode replication. It materializes
     * output_norm/output.weight without cloning the whole dense transformer
     * stack, allowing every TP participant to evaluate verifier logits locally
     * while ordinary TP prefill/decode transformer work remains sharded. The
     * ownership rule is identical for local, node-local, and global TP scopes.
     */
    bool needsMirroredMTPHeadWeights(const GraphConfig &graph_config)
    {
        return graph_config.mtpUsesMirroredTerminalHeadBinding();
    }

    /**
     * @brief Return true when TP MTP binds a complete predictor block locally.
     *
     * This decision is narrower than replicated dense decode and wider than
     * terminal-head mirroring. The resulting frozen plan owns the sidecar's
     * attention, router, and shared-expert weights. The frozen routed-parent
     * authority decides whether ExpertOverlay supplies prepared expert triplets
     * or the replica owns complete local expert parents.
     */
    bool needsReplicatedMTPSidecarWeights(const GraphConfig &graph_config)
    {
        return graph_config.mtpUsesReplicatedDenseSidecarBinding();
    }

    /**
     * @brief Resolve routed-parent ownership for the replicated MTP block.
     *
     * A plain TP MoE sidecar must carry its complete routed parents.  Only a
     * frozen ExpertOverlay plan may omit them, because that plan has already
     * installed the sole prepared per-expert residency authority.
     */
    MTPRoutedExpertWeightAuthority mtpRoutedExpertWeightAuthority(
        const GraphConfig &graph_config)
    {
        const bool overlay_owned =
            graph_config.moe.routed_expert_plan &&
            graph_config.moe.routed_expert_plan->usesExpertOverlayAuthority();
        return overlay_owned
                   ? MTPRoutedExpertWeightAuthority::ExpertOverlay
                   : MTPRoutedExpertWeightAuthority::SidecarParticipant;
    }

    /**
     * @brief Return true when a terminal PP decode sidecar needs an embedding table.
     *
     * Main terminal PP stages do not own token_embd.weight, but the MTP decode
     * sidecar can still embed shifted draft rows locally before LM-head
     * verification. Weight plans for decode-replicated dense sidecars must carry
     * that explicit owner boundary; otherwise the orchestrator either fails
     * fast for a missing mirrored embedding or, worse, silently builds a sidecar
     * without the table it semantically owns.
     */
    bool requiresTerminalMTPSidecarEmbedding(
        const GraphConfig &graph_config,
        const FactoryPPStageConfig *pp_config)
    {
        return retainsMTPGraphCapacity(graph_config.mtp) &&
               pp_config != nullptr &&
               pp_config->has_lm_head;
    }

    /**
     * @brief Locate trailing nextn/MTP source layers in a planned weight list.
     *
     * Qwen3.6 marks a sidecar layer with blk.N.nextn.eh_proj.weight, but most
     * of that same sidecar layer's weights keep normal transformer names such
     * as blk.N.attn_q.weight or blk.N.ffn_gate_exps.weight.  Dense decode
     * filtering therefore needs the source layer index, not only a string
     * match on ".nextn.", to keep the complete verifier block.
     */
    static std::unordered_set<int> discoverDenseDecodeMTPSourceLayers(
        const WeightValidationResult &validation)
    {
        std::unordered_set<int> source_layers;
        for (const auto &[weight_name, _] : validation.weights_to_load)
        {
            if (weight_name.find(".nextn.eh_proj.weight") == std::string::npos)
                continue;

            const int layer = inferWeightLayer(weight_name);
            if (layer >= 0)
                source_layers.insert(layer);
        }
        return source_layers;
    }

    static WeightSliceSpec vocabSliceSpecForAssignment(
        const TensorParallelConfig *tp_config,
        DeviceId device,
        int tp_rank_override = -1)
    {
        WeightSliceSpec slice;
        if (!tp_config)
            return slice;
        try
        {
            const auto &assignment = tp_rank_override >= 0
                                         ? tp_config->forRank(tp_rank_override)
                                         : tp_config->forDevice(device);
            slice.source_rows = static_cast<size_t>(tp_config->totalVocab());
            slice.row_start = static_cast<size_t>(assignment.vocab_start);
            slice.row_count = static_cast<size_t>(assignment.vocab_count);
        }
        catch (const std::out_of_range &)
        {
        }
        return slice;
    }

    static WeightPlan buildSingleDeviceWeightPlan(
        const WeightManager &weight_mgr,
        const ModelContext &model_ctx,
        const WeightValidationResult &validation,
        DeviceId device,
        const TensorParallelConfig *tp_config = nullptr,
        const FactoryPPStageConfig *pp_config = nullptr,
        SingleDeviceWeightPlanOptions options = {})
    {
        InferenceStrategy strategy;
        const bool has_tp = tp_config && tp_config->worldSize() > 1;
        const bool has_pp = pp_config != nullptr;
        strategy.mode = has_pp && has_tp ? WeightInferenceMode::HybridPPTP
                        : has_pp         ? WeightInferenceMode::LocalPP
                        : has_tp         ? WeightInferenceMode::LocalTP
                                         : WeightInferenceMode::SingleDevice;
        strategy.model_id = ModelContextId{reinterpret_cast<uint64_t>(&model_ctx)};
        strategy.pp_stages = has_pp ? 2 : 1;
        strategy.tp_degree = tp_config ? tp_config->worldSize() : 1;
        if (tp_config)
        {
            for (const auto &assignment : tp_config->assignments())
                strategy.devices.push_back(assignment.device);
        }
        else
        {
            strategy.devices = {device};
        }

        WeightPlan plan(strategy, options.physical_memory_owner);

        int tp_rank_or_device_index = 0;
        int tp_domain = -1;
        /*
         * A frozen binding that targets a GPU must resolve through that
         * device's cache identity even when dense tensor parallelism is off.
         * Replicated-dense ExpertOverlay creates one graph per participant;
         * resolving every graph through the CPU cache aliases raw router,
         * norm, bias, and recurrent operands to one mutable TensorBase.  The
         * concurrent graph preparations then migrate that single allocation
         * between devices.  WeightManager still shares immutable
         * preparation-only sources, but raw graph operands receive an exact
         * device-qualified owner.
         */
        std::optional<DeviceId> lookup_device = device;
        if (tp_config)
        {
            const auto &assignment = options.tp_rank_override >= 0
                                         ? tp_config->forRank(options.tp_rank_override)
                                         : tp_config->forDevice(device);
            tp_rank_or_device_index = assignment.local_rank;
            tp_domain = 0;
            lookup_device = device;
        }

        const WeightSliceSpec vocab_slice = options.bypass_tensor_parallel
                                                ? WeightSliceSpec{}
                                                : vocabSliceSpecForAssignment(tp_config, device, options.tp_rank_override);
        const int pp_stage = pp_config ? pp_config->first_layer : -1;
        const std::unordered_set<int> dense_decode_mtp_source_layers =
            options.dense_decode_replicated_subset
                ? discoverDenseDecodeMTPSourceLayers(validation)
                : std::unordered_set<int>{};

        const bool sidecar_subset_only =
            options.replicated_mtp_sidecar_subset &&
            !options.dense_decode_replicated_subset;
        std::unordered_set<std::string> replicated_mtp_sidecar_names;
        if (sidecar_subset_only)
        {
            const MTPWeightManifest manifest = discoverMTPWeightManifest(
                model_ctx.concreteLoader(),
                model_ctx.architecture(),
                model_ctx.totalBlockCount(),
                /*explicit_mtp=*/true);
            if (!manifest.available)
            {
                throw std::invalid_argument(
                    "Replicated MTP sidecar weight planning could not resolve "
                    "the model manifest: " +
                    manifest.diagnostic);
            }
            const auto names = manifest.participantReplicaNames(
                options.mtp_routed_expert_weight_authority);
            replicated_mtp_sidecar_names.insert(names.begin(), names.end());
        }
        if ((!sidecar_subset_only || options.include_replicated_embedding) &&
            !options.replicated_terminal_lm_head_only &&
            (!pp_config || pp_config->has_embedding || options.include_terminal_mtp_embedding))
        {
            /**
             * Terminal PP stages normally do not own the main embedding stage,
             * but the MTP sidecar still embeds shifted draft token ids. Binding
             * token_embd.weight here gives the sidecar a graph-local embedding
             * table without changing the main PP stage execution path.
             */
            plan.add(makeSingleDeviceRequirement(
                weight_mgr,
                "token_embd.weight",
                device,
                true,
                WeightRole::Embedding,
                {},
                WeightDerivationKind::Source,
                lookup_device,
                tp_rank_or_device_index,
                tp_domain,
                pp_stage,
                vocab_slice,
                options.bypass_tensor_parallel));
        }

        if (options.dense_decode_mirrored_embedding_only)
            return plan;

        if ((!sidecar_subset_only || options.include_replicated_terminal_head) &&
            (!pp_config || pp_config->has_lm_head))
        {
            const auto schema = SchemaFactoryRegistry::getFactory(model_ctx.architecture());
            for (const char *name : schema->terminalInputWeightNames())
                plan.add(makeSingleDeviceRequirement(
                    weight_mgr,
                    name,
                    device,
                    true,
                    inferWeightRole(name),
                    {},
                    WeightDerivationKind::Source,
                    lookup_device,
                    tp_rank_or_device_index,
                    tp_domain,
                    pp_stage));

            if (model_ctx.hasTensor("output.weight"))
            {
                plan.add(makeSingleDeviceRequirement(
                    weight_mgr,
                    "output.weight",
                    device,
                    true,
                    WeightRole::LMHead,
                    {},
                    WeightDerivationKind::Source,
                    lookup_device,
                    tp_rank_or_device_index,
                    tp_domain,
                    pp_stage,
                    vocab_slice,
                    options.bypass_tensor_parallel));
            }
            else
            {
                const std::string tied_lm_head_source = tp_config && !device.is_cpu() ? "output.weight" : "token_embd.weight";
                plan.add(makeSingleDeviceRequirement(
                    weight_mgr,
                    "output.weight",
                    device,
                    true,
                    WeightRole::LMHead,
                    tied_lm_head_source,
                    WeightDerivationKind::TiedAlias,
                    lookup_device,
                    tp_rank_or_device_index,
                    tp_domain,
                    pp_stage,
                    vocab_slice,
                    options.bypass_tensor_parallel));
            }
        }

        if (options.replicated_terminal_lm_head_only ||
            options.replicated_terminal_bindings_only)
            return plan;

        for (const auto &[weight_name, is_optional] : validation.weights_to_load)
        {
            if (options.exclude_cpu_storage_backed_routed_experts &&
                device.is_cpu() &&
                isRoutedExpertRole(inferWeightRole(weight_name)))
            {
                const int weight_layer = inferWeightLayer(weight_name);
                if (weight_layer >= 0 &&
                    options.cpu_expert_storage_cache &&
                    options.cpu_expert_storage_cache->managesLayer(weight_layer))
                {
                    continue;
                }
            }
            if (sidecar_subset_only &&
                !replicated_mtp_sidecar_names.contains(weight_name))
            {
                continue;
            }
            if (!sidecar_subset_only &&
                options.dense_decode_replicated_subset &&
                !includeWeightInDenseDecodeReplicatedPlan(
                    weight_name,
                    dense_decode_mtp_source_layers,
                    options.mtp_routed_expert_weight_authority))
            {
                continue;
            }

            const bool replicate_routed_weight =
                options.replicate_routed_experts &&
                isRoutedExpertRole(inferWeightRole(weight_name));

            plan.add(makeSingleDeviceRequirement(
                weight_mgr,
                weight_name,
                device,
                !is_optional,
                WeightRole::Other,
                {},
                WeightDerivationKind::Source,
                lookup_device,
                tp_rank_or_device_index,
                tp_domain,
                pp_stage,
                {},
                options.bypass_tensor_parallel || replicate_routed_weight));
        }

        return plan;
    }

    /**
     * @brief Resolve the graph's declared logical endpoint once for every setup consumer.
     * @param runtime Original retained ExpertOverlay source.
     * @param config Existing graph TP and rank ownership, never a hardware-derived ordinal.
     * @param device Exact graph execution device.
     * @return Source-bound view shared by source materialization and engine preparation.
     * @throws std::invalid_argument For stale, missing or ambiguous participant ownership.
     */
    static MoEExpertOverlayGraphScope graphOverlayPreparationScope(
        const MoEExpertOverlayRuntimePlan &runtime, const GraphConfig &config, DeviceId device)
    {
        const auto &execution = config.moe.expert_overlay_execution_plan;
        const bool owns_cpu = execution && device.is_gpu() &&
            execution->currentRankPlan().hasRole(OverlayRankRole::ContinuationRoot) &&
            device == runtime.continuationDevice();
        return MoEExpertOverlayGraphScope::resolveForTPParticipant(
            runtime, device, config.tp_ctx, config.tp_device_idx,
            owns_cpu ? MoEOverlayColocatedCPUOwnership::CurrentRank : MoEOverlayColocatedCPUOwnership::None);
    }

    /**
     * @brief Replace generic routed parents with exact graph-local ExpertOverlay slices.
     *
     * A generic dense continuation plan normally includes every routed-expert
     * parent for its graph device. That is not valid for an overlay: a
     * participant-local graph may prepare only the expert IDs owned by logical
     * participants mapped to its explicit execution devices. Ordinarily that
     * is one exact physical device. A heterogeneous continuation-root graph is
     * also the execution owner of colocated CPU sparse endpoints, so their
     * exact slices join the same frozen plan. LocalTP sibling GPU graphs remain
     * device-specific and cannot materialize each other's experts.
     *
     * Replace every generic parent with the exact expert-axis requirements
     * declared by the canonical preparation requests for this graph. This makes source
     * page faults, packed GEMM registration, and the graph participant mask
     * describe the same ownership without causing one graph to materialize a
     * sibling device's experts.
     *
     * A certified reusable context removes every routed parent without adding
     * source slices. Its terminal seal has already rebound the exact
     * participant/domain engines, and setup validates that registry through
     * `prepareMoEExpertOverlayWeights`. Re-reading GGUF selections would create
     * a second physical authority and can misinterpret migrated slot identity.
     */
    static WeightPlan includeGraphLocalOverlayParticipantWeights(
        WeightPlan base_plan,
        const ModelContext &model_ctx,
        const GraphConfig &graph_config,
        DeviceId graph_device,
        PreparedWeightAdmission admission)
    {
        const auto &placement = graph_config.moe.routed_expert_plan;
        const auto &execution =
            graph_config.moe.expert_overlay_execution_plan;
        if (!placement || !placement->usesExpertOverlayAuthority() || !execution)
            return base_plan;
        const auto &runtime = graph_config.moe.expert_overlay_runtime_plan;
        if (!runtime)
            throw std::logic_error("ExpertOverlay source loading requires its frozen runtime plan");

        const auto scope = graphOverlayPreparationScope(*runtime, graph_config, graph_device);

        InferenceStrategy combined_strategy = base_plan.strategy();
        WeightPlan combined(
            std::move(combined_strategy),
            base_plan.physicalMemoryOwner());
        for (const auto &requirement : base_plan.requirements())
        {
            const WeightRole role =
                requirement.role == WeightRole::Other
                    ? inferWeightRole(requirement.canonical_name)
                    : requirement.role;
            if (!isRoutedExpertRole(role))
                combined.add(requirement);
        }

        if (admission ==
            PreparedWeightAdmission::ReuseCertifiedCompleteSet)
        {
            LOG_DEBUG(
                "[InferenceRunner] Removed generic routed parents for "
                "certified ExpertOverlay registry reuse on "
                << graph_device.to_string() << ": requirements="
                << combined.size());
            return combined;
        }

        if (!scope.participants().empty())
        {
            const auto original_preparation=graph_config.moe.expert_overlay_participant_residency
                ?graph_config.moe.expert_overlay_participant_residency->projectionPreparation():nullptr;
            const auto preparation = MoEExpertOverlayPreparationPlan::forOriginalSource(
                *runtime, model_ctx.concreteLoader(), original_preparation)
                .filteredForRank(execution->currentRankPlan()).filteredForGraphScope(*runtime, scope);
            const auto sources = preparation.sourceWeightPlan(
                model_ctx.concreteLoader(), base_plan.strategy().model_id);
            for (const auto &requirement : sources.requirements())
                combined.add(requirement);
        }

        LOG_DEBUG(
            "[InferenceRunner] Replaced generic routed parents with exact "
            << scope.participants().size()
            << " graph-local ExpertOverlay participant slice(s) on "
            << graph_device.to_string() << ": requirements="
            << combined.size());
        return combined;
    }

    // =========================================================================
    // Helper: Resolve effective fused attention backend
    // =========================================================================

    /**
     * @brief Resolve the effective fused attention backend
     *
     * HybridQ16 mode is incompatible with JIT backend (JIT doesn't support Q16_1),
     * so we auto-select Q16_INTEGER in that case.
     *
     * @param precision Activation precision mode
     * @param requested Requested backend
     * @return Effective backend to use
     */
    static FusedAttentionBackend resolveEffectiveAttentionBackend(
        ActivationPrecision precision,
        FusedAttentionBackend requested)
    {
        if (precision == ActivationPrecision::HybridQ16 &&
            requested == FusedAttentionBackend::JIT)
        {
            LOG_DEBUG("[InferenceRunner] HybridQ16 mode: auto-selecting Q16_INTEGER backend (JIT doesn't support Q16_1)");
            return FusedAttentionBackend::Q16_INTEGER;
        }
        return requested;
    }

    static MoERebalanceRuntimeConfig effectiveMoERebalanceConfig(
        const InferenceRunnerConfig &config)
    {
        MoERebalanceRuntimeConfig result = config.moe_rebalance;
        const auto &env = debugEnv();

        if (env.presence.has("LLAMINAR_MOE_REBALANCE"))
        {
            if (auto parsed = parseMoERebalanceRuntimeMode(env.moe_rebalance.mode))
                result.mode = *parsed;
            else
                LOG_WARN("[InferenceRunner] Ignoring invalid LLAMINAR_MOE_REBALANCE='"
                         << env.moe_rebalance.mode << "'");
        }
        if (env.presence.has("LLAMINAR_MOE_REBALANCE_WINDOW"))
            result.window_size = env.moe_rebalance.window_size;
        if (env.presence.has("LLAMINAR_MOE_REBALANCE_MAX_WINDOW"))
            result.max_window_size = env.moe_rebalance.max_window_size;
        if (env.presence.has("LLAMINAR_MOE_REBALANCE_WINDOW_GROWTH"))
            result.window_growth_factor = env.moe_rebalance.window_growth_factor;
        if (env.presence.has("LLAMINAR_MOE_DYNAMIC_IMBALANCE_THRESHOLD_PERMILLE"))
            result.dynamic_imbalance_threshold_per_mille =
                static_cast<uint32_t>(
                    std::max(0, env.moe_rebalance.dynamic_imbalance_threshold_per_mille));
        if (env.presence.has("LLAMINAR_MOE_DYNAMIC_MIN_IMPROVEMENT_PERMILLE"))
            result.dynamic_min_improvement_per_mille =
                static_cast<uint32_t>(
                    std::max(0, env.moe_rebalance.dynamic_min_improvement_per_mille));
        if (env.presence.has("LLAMINAR_MOE_DYNAMIC_MAX_SWAPS_PER_LAYER"))
            result.dynamic_max_swaps_per_layer =
                static_cast<uint32_t>(
                    std::max(0, env.moe_rebalance.dynamic_max_swaps_per_layer));
        if (env.presence.has("LLAMINAR_MOE_DYNAMIC_MAX_PLAN_ENTRIES_PER_WAVE"))
            result.dynamic_max_plan_entries_per_wave =
                static_cast<uint32_t>(
                    std::max(0, env.moe_rebalance.dynamic_max_plan_entries_per_wave));
        if (env.presence.has("LLAMINAR_MOE_DYNAMIC_MIN_WINDOW_ACTIVATIONS"))
            result.dynamic_min_window_activations =
                env.moe_rebalance.dynamic_min_window_activations;
        if (result.device_maintenance_slack_tokens < 0 &&
            env.presence.has("LLAMINAR_MOE_DEVICE_REBALANCE_MAINTENANCE_SLACK_TOKENS"))
            result.device_maintenance_slack_tokens =
                env.moe_rebalance.device_rebalance_maintenance_slack_tokens;
        if (result.device_min_maintenance_period_tokens < 0 &&
            env.presence.has("LLAMINAR_MOE_DEVICE_REBALANCE_MIN_MAINTENANCE_PERIOD_TOKENS"))
            result.device_min_maintenance_period_tokens =
                env.moe_rebalance.device_rebalance_min_maintenance_period_tokens;
        if (result.device_initial_maintenance_period_tokens < 0 &&
            env.presence.has("LLAMINAR_MOE_DEVICE_REBALANCE_INITIAL_MAINTENANCE_PERIOD_TOKENS"))
            result.device_initial_maintenance_period_tokens =
                env.moe_rebalance.device_rebalance_initial_maintenance_period_tokens;
        result.release_raw_expert_weights = result.release_raw_expert_weights ||
                                            env.moe_rebalance.release_raw_weights;

        return result;
    }

    // =========================================================================
    // Helper: Set full (non-TP) dimensions on graph config
    // =========================================================================

    /**
     * @brief Configure graph config for single-device (no tensor parallelism)
     *
     * Sets all TP-related fields to use the full model dimensions,
     * disabling column-parallel sharding.
     */
    static void setFullDimensions(GraphConfig &graph_config)
    {
        graph_config.head_start = 0;
        graph_config.local_n_heads = graph_config.n_heads;
        graph_config.local_n_kv_heads = graph_config.n_kv_heads;
        graph_config.qkv_column_parallel = false;
        graph_config.local_rank = 0;

        graph_config.d_ff_local = graph_config.d_ff;
        graph_config.ffn_column_parallel = false;

        graph_config.vocab_local = graph_config.vocab_size;
        graph_config.lm_head_column_parallel = false;
    }

    /**
     * @brief Bind the declared singleton pipeline stage's complete dense source geometry.
     * @param graph_config Actual stage graph, after its original device and model dimensions are known.
     *
     * The shared weight manager can still retain the preceding TP stage's
     * immutable assignment. A singleton is an explicit placement too: publish
     * its one-participant source windows before any of this stage's weights
     * materialize. Clearing a nullable graph field would leave the prior source
     * assignment installed and silently load only part of the dense weights.
     */
    static void bindSingletonPipelineDenseAssignment(GraphConfig &graph_config)
    {
        setFullDimensions(graph_config);
        graph_config.tp_config = std::make_shared<TensorParallelConfig>(
            TensorParallelConfig::equalSplit(1, graph_config.n_heads, graph_config.n_kv_heads,
                graph_config.d_ff, graph_config.vocab_size,
                std::vector<DeviceId>{graph_config.default_device}));
    }

    /**
     * @brief Configure static expert IDs or authenticate original CPU/GPU source-fragment ownership.
     * @param graph_config Graph after its exact dense TP assignment and overlay binding.
     * @param config Original runner policy, including the immutable pipeline scope.
     * @param device Execution device selected for this graph.
     * @return True for a supported assignment. False for incomplete or unsupported tensor sharding.
     */
    bool configureStaticMoEExpertRange(GraphConfig &graph_config,
        const InferenceRunnerConfig &config, DeviceId device)
    {
        graph_config.moe.local_expert_start = 0;
        graph_config.moe.local_expert_count = -1;
        graph_config.moe.owner_participant_index = 0;
        graph_config.moe.owner_participant_count = 1;

        if (!graph_config.moe.enabled())
            return true;

        if (graph_config.moe.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded)
        {
            if (device.is_gpu())
            {
                try
                {
                    const auto &authority = graph_config.moe.expert_overlay_residency_authority;
                    const auto &residency = graph_config.moe.expert_overlay_participant_residency;
                    const auto snapshot = authority ? authority->snapshot() : nullptr;
                    const auto &plan = graph_config.moe.routed_expert_plan;
                    const auto *local = dynamic_cast<const ILocalTPContext *>(graph_config.tp_ctx);
                    const auto &world = graph_config.moe.overlay_mpi_ctx;
                    const auto mode = graph_config.moe.rebalance_config.mode;
                    const bool mapped_ticket = plan &&
                        plan->authority_execution == MoEOverlayAuthorityExecutionKind::HostResident &&
                        hasMappedGPUCPUIntermediateShardTopology(*plan);
                    if (!snapshot || !snapshot->valid() || !residency || !plan || !local || !world ||
                        !supportsGPUIntermediateShardMaintenance(mode, mapped_ticket) ||
                        (mode == MoERebalanceRuntimeMode::Dynamic &&
                         !authority->stationaryTensorShardResidency() && !authority->noPeerResidency() &&
                         !mapped_ticket) ||
                        snapshot->ownershipKind() != MoEOverlayResidencyOwnershipKind::JointFragments ||
                        snapshot->originalProjectionPreparation() != residency->projectionPreparation() ||
                        &snapshot->originalOwnerMap() != &residency->initialOwnerMap() ||
                        snapshot->firstModelLayer() != graph_config.pp_layer_offset)
                        throw std::invalid_argument("GPU F-shard factory requires original source preparation, registry, stage scope and authenticated routed cohort ownership");
                    // Residency freezes a value copy of the authored plan.
                    // Source identity is the shared preparation and owner map
                    // above; validate the graph declaration against those exact
                    // owners below instead of comparing unrelated plan addresses.
                    const auto &participant = requireOriginalGPUIntermediateShardGraph(*plan,
                        residency->initialOwnerMap(), *local, device, graph_config.tp_device_idx, world->rank(),
                        graph_config.pp_layer_offset, plan->placementLayerCapacity(graph_config.n_layers),
                        graph_config.moe.num_experts);
                    graph_config.moe.owner_participant_index = participant.domain_participant_index;
                    graph_config.moe.owner_participant_count = local->degree();
                    // Full expert IDs are family-owned fragments. A whole-expert
                    // ordinal range would erase the remaining F intervals.
                    return true;
                }
                catch (const std::exception &error)
                {
                    LOG_ERROR("[InferenceRunner] Static GPU tensor-sharded graph admission failed: " << error.what());
                    return false;
                }
            }
            const auto& original = graph_config.moe.expert_overlay_cpu_joint_context;
            const auto& parent = graph_config.moe.overlay_mpi_ctx;
            const auto& authority = graph_config.moe.expert_overlay_residency_authority;
            const auto& residency = graph_config.moe.expert_overlay_participant_residency;
            const auto& plan = graph_config.moe.routed_expert_plan;
            const auto snapshot = authority ? authority->snapshot() : nullptr;

            // Single-stage homogeneous stationary CPU TP (PP=1, NODE_LOCAL CPU
            // cohort): authenticates against the frozen JointFragments residency
            // and global TP context directly without requiring a PP stage program.
            const bool stationary_cpu_single_stage =
                device.is_cpu() && !config.pp_stage_config &&
                plan && hasStationaryTensorShardTopology(*plan) &&
                authority && authority->stationaryTensorShardResidency();
            if (stationary_cpu_single_stage)
            {
                const auto *gtp = dynamic_cast<const IGlobalTPContext *>(graph_config.tp_ctx);
                const auto &domain = plan->domains.front();
                const int degree = gtp
                    ? gtp->degree()
                    : (graph_config.tp_config ? graph_config.tp_config->worldSize() : 0);
                const int index = gtp
                    ? gtp->myIndex()
                    : (graph_config.tp_config ? graph_config.local_rank : -1);
                if (!snapshot || !snapshot->valid() || !residency || !parent ||
                    snapshot->ownershipKind() != MoEOverlayResidencyOwnershipKind::JointFragments ||
                    snapshot->originalProjectionPreparation() != residency->projectionPreparation() ||
                    &snapshot->originalOwnerMap() != &residency->initialOwnerMap() ||
                    snapshot->firstModelLayer() != graph_config.pp_layer_offset ||
                    degree != static_cast<int>(domain.participants.size()) ||
                    domain.world_ranks.size() != domain.participants.size() ||
                    index < 0 || static_cast<std::size_t>(index) >= domain.world_ranks.size() ||
                    domain.world_ranks[static_cast<std::size_t>(index)] != parent->rank())
                {
                    LOG_ERROR("[InferenceRunner] Stationary CPU tensor-sharded graph lost its prepared fragment or rank authority"
                              << " (degree=" << degree << " index=" << index
                              << " participants=" << domain.participants.size()
                              << " rank=" << (parent ? parent->rank() : -1) << ").");
                    return false;
                }
                graph_config.moe.owner_participant_index = index;
                graph_config.moe.owner_participant_count = degree;
                return true;
            }

            const auto* native = dynamic_cast<const GlobalTPContext*>(original.get());
            if (!device.is_cpu() || !config.pp_stage_config ||
                config.pp_stage_config->generation_domain != DeviceGenerationExecutionDomain::HostedBoundary ||
                !native || graph_config.tp_ctx != original.get() || !parent ||
                !native->authenticatesOriginalCPUExpertBorrow(original, parent->communicator()))
            {
                LOG_ERROR("[InferenceRunner] Not Implemented: MoE tensor-sharded mode is not implemented for the standard Qwen3.5 MoE path. An authored CPU pipeline stage requires its original joint fragment domain.");
                return false;
            }

            const int index = original->myIndex();
            const auto& ranks = original->worldRanks();
            if (!snapshot || !snapshot->valid() || !residency ||
                snapshot->ownershipKind() != MoEOverlayResidencyOwnershipKind::JointFragments ||
                snapshot->originalProjectionPreparation() != residency->projectionPreparation() ||
                &snapshot->originalOwnerMap() != &residency->initialOwnerMap() ||
                snapshot->firstModelLayer() != config.pp_stage_config->first_layer ||
                index < 0 || static_cast<std::size_t>(index) >= ranks.size() ||
                graph_config.tp_device_idx != index || ranks[index] != parent->rank())
            {
                LOG_ERROR("[InferenceRunner] Original CPU pipeline tensor-sharded graph lost its prepared fragment or rank authority.");
                return false;
            }
            // The original preparation map selects the Gate/Up N and Down K
            // fragments for every expert. A whole-expert static ID range would
            // discard part of the joint source, so leave that range unset.
            return true;
        }

        if (graph_config.moe.routed_compute_policy != RoutedExpertComputePolicy::Apportioned &&
            graph_config.moe.routed_compute_policy != RoutedExpertComputePolicy::GateUpOwnedDownColumns)
            return true;

        int participants = 1;
        int participant_index = 0;
        if (graph_config.tp_config && graph_config.tp_config->worldSize() > 1)
        {
            participants = graph_config.tp_config->worldSize();
            participant_index = graph_config.local_rank;
        }
        else if (graph_config.tp_ctx && graph_config.tp_ctx->degree() > 1)
        {
            participants = graph_config.tp_ctx->degree();
            participant_index = graph_config.tp_ctx->isLocal()
                                    ? graph_config.tp_device_idx
                                    : graph_config.tp_ctx->myIndex();
        }

        if (participants <= 1)
            return true;

        if (graph_config.moe.num_experts < participants)
        {
            LOG_ERROR("[InferenceRunner] Cannot expert-shard " << graph_config.moe.num_experts
                                                               << " routed experts across " << participants << " TP participants");
            return false;
        }
        if (participant_index < 0 || participant_index >= participants)
        {
            LOG_ERROR("[InferenceRunner] Invalid MoE expert participant index " << participant_index
                                                                                << " for " << participants << " participants");
            return false;
        }

        const auto [owner_begin, owner_count] =
            routed_expert_ownership::balancedOwnerSpan(
                static_cast<size_t>(graph_config.moe.num_experts),
                participants,
                participant_index);
        const int start = static_cast<int>(owner_begin);
        const int count = static_cast<int>(owner_count);

        graph_config.moe.owner_participant_index = participant_index;
        graph_config.moe.owner_participant_count = participants;
        graph_config.moe.local_expert_start =
            graph_config.moe.owner_order == RoutedExpertOwnerOrder::Ordinal
                ? start
                : 0;
        graph_config.moe.local_expert_count = count;

        LOG_DEBUG("[InferenceRunner] MoE expert mode="
                  << routedExpertComputePolicyToString(graph_config.moe.routed_compute_policy)
                  << " participant=" << participant_index << "/" << participants
                  << " owner_order="
                  << routedExpertOwnerOrderToString(graph_config.moe.owner_order)
                  << " ordinal_range=[" << start << ", " << (start + count) << ")"
                  << " count=" << count << "/" << graph_config.moe.num_experts);
        return true;
    }

    // =========================================================================
    // Helper: Apply GLOBAL TP context assignment to graph config
    // =========================================================================

    /**
     * @brief Apply equal-split global TP assignment from an injected IGlobalTPContext.
     *
     * Used when a pre-created IGlobalTPContext (from DomainCommunicatorRegistry or
     * createTestableInferenceRunner) is provided directly instead of being
     * created from the exact admitted runner communicator.
     *
     * @param graph_config    Config to modify with TP dimensions
     * @param global_tp_ctx   The pre-created global TP context
     * @param device_idx      This rank's index within the TP domain
     * @param retained_assignment Existing weight slicing; QueryInterval cannot enter this unbound-global family.
     * @return true if assignment succeeded, false on invalid input
     */
    static bool applyGlobalTPContextAssignment(
        GraphConfig &graph_config,
        IGlobalTPContext *global_tp_ctx,
        int device_idx,
        const TensorParallelConfig *retained_assignment)
    {
        const int degree = global_tp_ctx->degree();
        if (device_idx < 0 || device_idx >= degree)
        {
            LOG_ERROR("[InferenceRunner] Invalid device_idx " << device_idx
                                                              << " for global TP context (degree=" << degree << ")");
            return false;
        }

        // This unchanged GlobalTP family has no complete local endpoint vector.
        // QueryInterval is only admitted by the exact local-owner construction,
        // except for DeepSeek-V4 CPU Global TP whose retained assignment is
        // already bound by DeepSeekV4TensorParallelGeometry::bindParticipants
        // over CPU endpoints (replicated single MQA latent + whole-group Q).
        const auto &ds_cfg = deepseek4::config(graph_config);
        const bool deepseek_v4_cpu_global_tp =
            ds_cfg && graph_config.default_device.is_cpu() &&
            retained_assignment && retained_assignment->worldSize() == degree &&
            retained_assignment->validate() &&
            retained_assignment->forRank(device_idx).device.is_cpu();
        if(!deepseek_v4_cpu_global_tp &&
           ((retained_assignment && retained_assignment->kvHeadCoveragePolicy()==KVHeadCoveragePolicy::QueryInterval) ||
            (graph_config.tp_source_declaration &&
             graph_config.tp_source_declaration->coverage()==KVHeadCoveragePolicy::QueryInterval)))
            throw std::invalid_argument("QueryInterval cannot be rebound through GlobalTP placeholder membership");
        // Equal split: build a TensorParallelConfig based on domain degree
        std::vector<DeviceId> dummy_devices(degree, DeviceId::cpu());
        auto tp_config = [&]() {
            if (ds_cfg)
            {
                if (retained_assignment && retained_assignment->worldSize() == degree && retained_assignment->validate())
                    return *retained_assignment;
                const auto geom = DeepSeekV4MemoryGeometry::fromConfig(*ds_cfg);
                return DeepSeekV4TensorParallelGeometry::partition(geom, degree)
                    .bindParticipants(dummy_devices, graph_config.d_ff, graph_config.vocab_size);
            }
            return TensorParallelConfig::equalSplit(
                degree,
                graph_config.n_heads,
                graph_config.n_kv_heads,
                graph_config.d_ff,
                graph_config.vocab_size,
                dummy_devices);
        }();
        const auto &assignment = tp_config.forRank(device_idx);

        graph_config.tp_config = std::make_shared<TensorParallelConfig>(tp_config);
        graph_config.local_rank = device_idx;

        graph_config.head_start = assignment.head_start;
        graph_config.local_n_heads = assignment.head_count;
        graph_config.local_n_kv_heads = assignment.kv_head_count;
        graph_config.qkv_column_parallel = true;

        graph_config.d_ff_local = assignment.d_ff_count;
        graph_config.ffn_column_parallel = true;

        graph_config.vocab_local = assignment.vocab_count;
        graph_config.lm_head_column_parallel = true;

        // Store context so graph builders use TPAllreduceStage
        graph_config.tp_ctx = global_tp_ctx;
        graph_config.tp_device_idx = device_idx;

        LOG_DEBUG("[InferenceRunner] Injected GlobalTPContext: degree=" << degree
                                                                        << " device_idx=" << device_idx
                                                                        << " domainId=" << global_tp_ctx->domainId());
        LOG_DEBUG("[InferenceRunner] Global TP QKV: head_start=" << assignment.head_start
                                                                 << " local_n_heads=" << assignment.head_count << "/" << graph_config.n_heads);
        LOG_DEBUG("[InferenceRunner] Global TP FFN: d_ff_local=" << assignment.d_ff_count << "/" << graph_config.d_ff);
        LOG_DEBUG("[InferenceRunner] Global TP LMHead: vocab_local=" << assignment.vocab_count << "/" << graph_config.vocab_size);

        return true;
    }

    // =========================================================================
    // Helper: Apply LOCAL TP assignment to graph config
    // =========================================================================

    /** @brief Existing cold owner either reuses prepared slicing or declares it before first materialization. */
    enum class TPAssignmentConstruction { RetainedWeightOwner, InitialDeclarationBeforeMaterialization };

    /** @brief Classify the original main-model owner, not the number of routed services.
     * A mapped CPU tier supplies only F-shard fragments. It cannot change which
     * rank owns the full CUDA layer interval or the prepared head assignment.
     */
    [[nodiscard]] static TensorParallelMainPlacement mainTPPlacement(
        const GraphConfig &graph, const MoERoutedExpertPlacementPlan *plan)
    {
        if (!plan || plan->domains.size() == 1) return TensorParallelMainPlacement::FullMainRankLocal;
        if (const auto &ds_cfg = deepseek4::config(graph); ds_cfg && graph.pp_layer_offset == 0 && graph.n_layers == ds_cfg->layers() &&
            deepseek4::MappedShardDomain::bind(*plan))
            return TensorParallelMainPlacement::FullMainRankLocal;
        return TensorParallelMainPlacement::OtherDeclared;
    }

    /**
     * @brief Apply LOCAL TP head/FFN/vocab assignment based on device weights
     *
     * Uses proportional assignment from ILocalTPContext to compute which heads,
     * FFN dimensions, and vocab slices this device is responsible for.
     * The last device in the TP group gets remainder to handle rounding.
     *
     * @param graph_config Config to modify with TP dimensions
     * @param local_tp_ctx LOCAL TP context with device list and weights
     * @param device_idx Index of this device within the TP group
     * @param retained_assignment Original weight-construction authority, required after materialization.
     * @param construction Explicit existing cold publication role; no missing binding selects another policy.
     * @param declared_placement Original complete local authority or an explicitly retained multi-domain family.
     * @param source_context Sealed source authority, including a selected paired predictor.
     * @return true if assignment succeeded, false on invalid input
     */
    static bool applyLocalTPAssignment(
        GraphConfig &graph_config,
        ILocalTPContext *local_tp_ctx,
        int device_idx,
        const TensorParallelConfig *retained_assignment,
        TPAssignmentConstruction construction,
        TensorParallelMainPlacement declared_placement,
        IModelContext &source_context)
    {
        const int tp_degree = local_tp_ctx->degree();

        if (device_idx < 0 || device_idx >= tp_degree)
        {
            LOG_ERROR("[InferenceRunner] Invalid local_tp_device_index: " << device_idx
                                                                          << " (degree=" << tp_degree << ")");
            return false;
        }

        // Use TensorParallelConfig for consistent head/FFN/vocab distribution.
        // This ensures the graph config matches the weight slicing exactly
        // (both use distributeProportionally instead of independent std::round).
        const bool native_shared = usesNativeSharedExpertTP(graph_config.moe.routed_expert_plan.get());
        const auto bindShared = [&](TensorParallelConfig expected) {
            if (!native_shared) return expected;
            if (retained_assignment)
            {
                // The prepared WeightManager already owns the exact
                // materialized shared intervals. Authenticate the unchanged
                // native TP membership and all independent axis assignments.
                if (retained_assignment->worldSize() != expected.worldSize() || !retained_assignment->validate())
                    throw std::invalid_argument("Shared expert TP graph has a foreign prepared assignment");
                for (int rank = 0; rank < expected.worldSize(); ++rank)
                {
                    auto original = expected.forRank(rank);
                    const auto &prepared = retained_assignment->forRank(rank);
                    original.d_ff_start = prepared.d_ff_start;
                    original.d_ff_count = prepared.d_ff_count;
                    original.native_shared_ffn_width = prepared.native_shared_ffn_width;
                    if (original != prepared)
                        throw std::invalid_argument("Shared expert TP graph and prepared weight assignments differ");
                }
                return *retained_assignment;
            }
            if (construction != TPAssignmentConstruction::InitialDeclarationBeforeMaterialization)
                throw std::invalid_argument("Shared expert TP graph lacks its prepared weight assignment");
            return bindOriginalSharedExpertTP(ModelMemoryProfile::fromOriginalModelContext(source_context),
                graph_config.mtp, expected);
        };
        auto tp_config = [&]
        {
            if (deepseek4::config(graph_config))
            {
                // The prepared store already owns the source-coordinate windows.
                // Do not infer the graph's query or shared-expert intervals from
                // local device weights (generic GQA splitting can cut a group).
                if (!retained_assignment || !retained_assignment->validate() ||
                    declared_placement != TensorParallelMainPlacement::FullMainRankLocal ||
                    local_tp_ctx->backend() != CollectiveBackendType::NCCL ||
                    retained_assignment->worldSize() != tp_degree ||
                    retained_assignment->totalHeads() != graph_config.n_heads || retained_assignment->totalKVHeads() != 1 ||
                    !std::equal(local_tp_ctx->devices().begin(), local_tp_ctx->devices().end(),
                        retained_assignment->assignments().begin(), [](const auto &device, const auto &member) {
                            return device.toLocalDeviceId() == member.device;
                        }))
                    throw std::invalid_argument("DeepSeek-V4 graph requires its prepared continuation TP assignment");
                return *retained_assignment;
            }
            const auto &qfn_cfg = qwen4exp::config(graph_config);
            if(!qfn_cfg)
                return bindShared(TensorParallelConfig::fromLocalTPContext(
                    *local_tp_ctx, graph_config.n_heads, graph_config.n_kv_heads, graph_config.d_ff, graph_config.vocab_size));
            std::vector<DeviceId> members;
            for(const auto &address:local_tp_ctx->devices())members.push_back(address.toLocalDeviceId());
            const bool complete_main=declared_placement==TensorParallelMainPlacement::FullMainRankLocal &&
                graph_config.pp_layer_offset==0 &&
                graph_config.n_layers==int(qfn_cfg->mainLayers());
            const auto dense=graph_config.dense_tp_decode_replicated?DenseParallelPolicy::PrefillTensorParallelDecodeReplicated:
                graph_config.dense_tp_decode_mirrored_embedding?DenseParallelPolicy::TensorParallelDecodeMirroredEmbedding:
                graph_config.dense_tp_enabled?DenseParallelPolicy::TensorParallel:DenseParallelPolicy::Replicated;
            const auto *directory = source_context.ggufDirectory();
            if (!directory) throw std::invalid_argument("QFN TP graph lacks original source-format directory");
            auto source=resolveQfnTPDeclaration(*directory,
                complete_main?TensorParallelMainPlacement::FullMainRankLocal:TensorParallelMainPlacement::OtherDeclared,
                graph_config.mtp,dense,members);
            auto expected=source.partition(members,local_tp_ctx->weights(),graph_config.d_ff,graph_config.vocab_size);
            if(source.coverage()==KVHeadCoveragePolicy::QueryInterval && !retained_assignment &&
                construction!=TPAssignmentConstruction::InitialDeclarationBeforeMaterialization)
                throw std::invalid_argument("declared QFN query TP graph lacks its prepared weight assignment");
            if (retained_assignment)
                source.validate(*retained_assignment, members);
            if (retained_assignment && !native_shared)
            {
                for(int rank=0;rank<expected.worldSize();++rank)
                {
                    const auto &a=expected.forRank(rank),&b=retained_assignment->forRank(rank);
                    if(std::tie(a.head_start,a.head_count,a.kv_head_start,a.kv_head_count,a.d_ff_start,a.d_ff_count,a.vocab_start,a.vocab_count,a.work_fraction)!=
                       std::tie(b.head_start,b.head_count,b.kv_head_start,b.kv_head_count,b.d_ff_start,b.d_ff_count,b.vocab_start,b.vocab_count,b.work_fraction))
                        throw std::invalid_argument("QFN graph and prepared weight assignments differ");
                }
            }
            graph_config.tp_source_declaration=std::move(source);
            return native_shared ? bindShared(std::move(expected)) :
                (retained_assignment ? *retained_assignment : std::move(expected));
        }();

        const auto &assignment = tp_config.forRank(device_idx);

        graph_config.head_start = assignment.head_start;
        graph_config.local_n_heads = assignment.head_count;
        graph_config.local_n_kv_heads = assignment.kv_head_count;
        graph_config.qkv_column_parallel = true;
        graph_config.local_rank = device_idx;

        graph_config.d_ff_local = assignment.d_ff_count;
        graph_config.ffn_column_parallel = true;

        graph_config.vocab_local = assignment.vocab_count;
        graph_config.lm_head_column_parallel = true;

        // Store TP context for collective operations (polymorphic via ITPContext)
        graph_config.tp_ctx = local_tp_ctx;
        graph_config.tp_device_idx = device_idx;

        // Store the TensorParallelConfig so downstream code can access it
        graph_config.tp_config = std::make_shared<TensorParallelConfig>(tp_config);

        const auto &devices = local_tp_ctx->devices();
        const auto &weights = local_tp_ctx->weights();
        const float my_weight = weights.empty() ? (1.0f / tp_degree) : weights[device_idx];
        LOG_DEBUG("[InferenceRunner] LOCAL TP enabled: degree=" << tp_degree
                                                                << " device_idx=" << device_idx
                                                                << " device=" << devices[device_idx].toString()
                                                                << " weight=" << (my_weight * 100.0f) << "%"
                                                                << " backend=" << static_cast<int>(local_tp_ctx->backend()));
        LOG_DEBUG("[InferenceRunner] LOCAL TP QKV: head_start=" << assignment.head_start
                                                                << " local_n_heads=" << assignment.head_count << "/" << graph_config.n_heads
                                                                << " local_n_kv_heads=" << assignment.kv_head_count << "/" << graph_config.n_kv_heads);
        LOG_DEBUG("[InferenceRunner] LOCAL TP FFN: d_ff_local=" << assignment.d_ff_count << "/" << graph_config.d_ff);
        LOG_DEBUG("[InferenceRunner] LOCAL TP LMHead: vocab_local=" << assignment.vocab_count << "/" << graph_config.vocab_size);

        return true;
    }

    static bool bindLocalTPContextWithoutDenseSharding(
        GraphConfig &graph_config,
        ILocalTPContext *local_tp_ctx,
        int device_idx)
    {
        if (!local_tp_ctx || local_tp_ctx->degree() <= 1)
            return false;

        const int tp_degree = local_tp_ctx->degree();
        if (device_idx < 0 || device_idx >= tp_degree)
        {
            LOG_ERROR("[InferenceRunner] Invalid local_tp_device_index: " << device_idx
                                                                          << " (degree=" << tp_degree << ")");
            return false;
        }

        setFullDimensions(graph_config);
        graph_config.dense_tp_enabled = false;
        graph_config.tp_ctx = local_tp_ctx;
        graph_config.tp_device_idx = device_idx;
        graph_config.local_rank = device_idx;
        graph_config.tp_config.reset();

        const auto &devices = local_tp_ctx->devices();
        LOG_DEBUG("[InferenceRunner] LOCAL TP context bound for MoE expert participants only: degree="
                  << tp_degree
                  << " device_idx=" << device_idx
                  << " device=" << devices[device_idx].toString()
                  << " backend=" << static_cast<int>(local_tp_ctx->backend())
                  << " dense_tp=false");
        return true;
    }

    // =========================================================================
    // Helper: Apply PROPORTIONAL GLOBAL TP assignment to graph config
    // =========================================================================

    /**
     * @brief Apply proportional TP assignment from TensorParallelConfig
     *
     * Used for heterogeneous GLOBAL TP (e.g., NVIDIA 73% + AMD 27%).
     * Gets per-rank DeviceShardingAssignment from the TensorParallelConfig.
     *
     * @param graph_config Config to modify with TP dimensions
     * @param tp_config Tensor parallel configuration with per-device assignments
     * @param current_rank MPI rank index for assignment lookup
     */
    static void applyProportionalGlobalTPAssignment(
        GraphConfig &graph_config,
        const TensorParallelConfig *tp_config,
        int current_rank)
    {
        const bool deepseek_v4_cpu_global_tp =
            deepseek4::config(graph_config) && graph_config.default_device.is_cpu() &&
            tp_config->validate() &&
            current_rank >= 0 && current_rank < tp_config->worldSize() &&
            tp_config->forRank(current_rank).device.is_cpu();
        if(!deepseek_v4_cpu_global_tp &&
           tp_config->kvHeadCoveragePolicy()==KVHeadCoveragePolicy::QueryInterval)
            throw std::invalid_argument("QueryInterval requires an authenticated rank-local GPU participant context");
        const DeviceShardingAssignment &assignment = tp_config->forRank(current_rank);

        // Store config and rank in graph_config for downstream use
        graph_config.tp_config = std::make_shared<TensorParallelConfig>(*tp_config);
        graph_config.local_rank = current_rank;

        // QKV head assignment
        graph_config.head_start = assignment.head_start;
        graph_config.local_n_heads = assignment.head_count;
        graph_config.local_n_kv_heads = assignment.kv_head_count;
        graph_config.qkv_column_parallel = true;

        // FFN dimension assignment
        graph_config.d_ff_local = assignment.d_ff_count;
        graph_config.ffn_column_parallel = true;

        // Vocab/LM head assignment
        graph_config.vocab_local = assignment.vocab_count;
        graph_config.lm_head_column_parallel = true;

        LOG_DEBUG("[InferenceRunner] Using TensorParallelConfig (proportional split): "
                  << "rank=" << current_rank << "/" << tp_config->worldSize()
                  << " device=" << assignment.device.to_string()
                  << " work_fraction=" << (assignment.work_fraction * 100.0f) << "%");
        LOG_DEBUG("[InferenceRunner] QKV: head_start=" << graph_config.head_start
                                                       << " local_n_heads=" << graph_config.local_n_heads << "/" << graph_config.n_heads
                                                       << " local_n_kv_heads=" << graph_config.local_n_kv_heads << "/" << graph_config.n_kv_heads);
        LOG_DEBUG("[InferenceRunner] FFN: d_ff_local=" << graph_config.d_ff_local << "/" << graph_config.d_ff);
        LOG_DEBUG("[InferenceRunner] LMHead: vocab_local=" << graph_config.vocab_local << "/" << graph_config.vocab_size);
    }

    // =========================================================================
    // Helper: Apply EQUAL-SPLIT GLOBAL TP assignment to graph config
    // =========================================================================

    /**
     * @brief Apply equal 1/world_size TP split via MPI context
     *
     * Used for homogeneous GLOBAL TP where all ranks get equal work.
     * Validates that FFN and vocab dimensions are evenly divisible.
     *
     * @param graph_config Config to modify with TP dimensions
     * @param mpi_ctx MPI context with rank/world_size info
     * @return true if assignment succeeded, false if dimensions not divisible
     */
    static bool applyEqualSplitGlobalTPAssignment(
        GraphConfig &graph_config,
        const std::shared_ptr<IMPIContext> &mpi_ctx)
    {
        const int current_rank = mpi_ctx->rank();
        const int world_size = mpi_ctx->world_size();

        const auto &ds_cfg = deepseek4::config(graph_config);
        std::vector<DeviceId> devices(world_size, graph_config.default_device);
        auto tp_config = [&]() {
            if (ds_cfg)
            {
                const auto geom = DeepSeekV4MemoryGeometry::fromConfig(*ds_cfg);
                return DeepSeekV4TensorParallelGeometry::partition(geom, world_size)
                    .bindParticipants(devices, graph_config.d_ff, graph_config.vocab_size);
            }
            return TensorParallelConfig::equalSplit(
                world_size,
                graph_config.n_heads,
                graph_config.n_kv_heads,
                graph_config.d_ff,
                graph_config.vocab_size,
                devices);
        }();
        const auto &assignment = tp_config.forRank(current_rank);

        graph_config.tp_config = std::make_shared<TensorParallelConfig>(tp_config);
        graph_config.head_start = assignment.head_start;
        graph_config.local_n_heads = assignment.head_count;
        graph_config.local_n_kv_heads = assignment.kv_head_count;
        graph_config.qkv_column_parallel = true;
        graph_config.local_rank = current_rank;

        LOG_DEBUG("[InferenceRunner] QKV Column-Parallel enabled (equal split): "
                  << "head_start=" << graph_config.head_start
                  << ", local_n_heads=" << graph_config.local_n_heads << "/" << graph_config.n_heads
                  << ", local_n_kv_heads=" << graph_config.local_n_kv_heads << "/" << graph_config.n_kv_heads
                  << " (rank " << current_rank << "/" << world_size << ")");

        // FFN dimension (equal split; DeepSeek-V4 uses whole-group/block-aligned assignments)
        if (!ds_cfg && graph_config.d_ff % world_size != 0)
        {
            LOG_ERROR("[InferenceRunner] d_ff (" << graph_config.d_ff
                                                 << ") not divisible by world_size (" << world_size << ")");
            return false;
        }
        graph_config.d_ff_local = assignment.d_ff_count;
        graph_config.ffn_column_parallel = true;

        LOG_DEBUG("[InferenceRunner] FFN Column-Parallel enabled (equal split): "
                  << "d_ff_local=" << graph_config.d_ff_local << "/" << graph_config.d_ff
                  << " (rank " << current_rank << "/" << world_size << ")");

        // Vocab/LM head (equal split; DeepSeek-V4 allows remainder vocab shards)
        if (!ds_cfg && graph_config.vocab_size % world_size != 0)
        {
            LOG_ERROR("[InferenceRunner] vocab_size (" << graph_config.vocab_size
                                                       << ") not divisible by world_size (" << world_size << ")");
            return false;
        }
        graph_config.vocab_local = assignment.vocab_count;
        graph_config.lm_head_column_parallel = true;

        LOG_DEBUG("[InferenceRunner] LM Head Column-Parallel enabled (equal split): "
                  << "vocab_local=" << graph_config.vocab_local << "/" << graph_config.vocab_size
                  << " (rank " << current_rank << "/" << world_size << ")");

        return true;
    }

    // =========================================================================
    // Helper: Select and apply TP assignment strategy
    // =========================================================================

    /**
     * @brief Select and apply the appropriate TP assignment to GraphConfig
     *
     * Precedence (highest to lowest):
     *   1. LOCAL TP — single rank, multiple devices via ILocalTPContext
     *   2. Proportional GLOBAL TP — heterogeneous multi-rank via TensorParallelConfig
     *   3. Equal-split GLOBAL TP — homogeneous multi-rank via MPI equal slicing
     *   4. No TP — single rank or replicated weights, use full dimensions
     *
     * @return true if assignment succeeded, false on error
     */
    static bool applyTPAssignment(
        GraphConfig &graph_config,
        ILocalTPContext *local_tp_ctx,
        int tp_device_idx,
        const TensorParallelConfig *tp_config,
        const std::shared_ptr<IMPIContext> &mpi_ctx,
        bool weights_sharded,
        TensorParallelMainPlacement declared_placement,
        IModelContext &source_context)
    {
        // LOCAL TP activation: also activate if tp_config is set on WeightManager,
        // which indicates MDO configured it for TP weight slicing within a PP stage
        const bool local_tp_weights_configured = tp_config != nullptr;

        if (local_tp_ctx && local_tp_ctx->degree() > 1 && !graph_config.dense_tp_enabled)
        {
            return bindLocalTPContextWithoutDenseSharding(graph_config, local_tp_ctx, tp_device_idx);
        }

        if (local_tp_ctx && local_tp_ctx->degree() > 1 && (weights_sharded || local_tp_weights_configured))
        {
            return applyLocalTPAssignment(graph_config, local_tp_ctx, tp_device_idx, tp_config,TPAssignmentConstruction::RetainedWeightOwner,declared_placement,source_context);
        }

        if (tp_config && weights_sharded)
        {
            const int current_rank = mpi_ctx ? mpi_ctx->rank() : 0;
            applyProportionalGlobalTPAssignment(graph_config, tp_config, current_rank);
            return true;
        }

        if (mpi_ctx && mpi_ctx->world_size() > 1 && weights_sharded)
        {
            return applyEqualSplitGlobalTPAssignment(graph_config, mpi_ctx);
        }

        // No TP — use full dimensions
        setFullDimensions(graph_config);

        if (mpi_ctx && mpi_ctx->world_size() > 1 && !weights_sharded)
        {
            LOG_WARN("[InferenceRunner] MPI world_size > 1 but weights are REPLICATED, "
                     << "not SHARDED. Using full buffer sizes (no tensor parallelism). "
                     << "Pass WeightDistributionStrategy::SHARDED to ModelContext::create() "
                     << "to enable tensor parallelism.");
        }

        return true;
    }

    // =========================================================================
    // Factory Function
    // =========================================================================

    /**
     * @brief Reject a CUDA drafter whose declaration does not describe this exact continuation.
     * @param worldSize Execution ranks. Beside a tensor-parallel target, other ranks may only serve its experts.
     * @throws std::invalid_argument For another device, domain, model or execution shape.
     */
    static void requireDSparkCUDAContinuation(const InferenceRunnerConfig &config, const ModelContext &model,
        DeviceId device, int worldSize)
    {
        const auto &paired = config.dspark_cuda;
        if (!paired) return;
        const auto &loader = model.concreteLoader();
        // One whole continuation, or one equal member of a local tensor-parallel domain.
        const bool sharded = paired->members() > 1;
        if (!device.is_gpu() || !config.gpu_serving || paired->participant().device != device || worldSize < 1 || (worldSize != 1 && !sharded) ||
            config.batch_size != 1 || config.pp_stage_config || static_cast<bool>(config.tp_ctx) != sharded ||
            (sharded && (!config.tp_ctx->isLocal() || config.tp_ctx->degree() != paired->members())) ||
            static_cast<bool>(config.moe_routed_expert_plan) != sharded || config.moe_rebalance.mode != MoERebalanceRuntimeMode::Off ||
            retainsMTPGraphCapacity(config.mtp) || loader.drafterManifest() != &paired->weights().manifest() ||
            loader.predictorMaterialization() != SharedPredictorMaterialization::Active)
            throw std::invalid_argument("DeepSeek-V4 DSpark CUDA factory requires the original single continuation and active pair");
    }

    static bool initializeCpuExpertStorageCacheIfEnabled(
        const DeviceId &device,
        const InferenceRunnerConfig &config,
        const std::shared_ptr<IModelContext> &model_ctx,
        GraphConfig &graph_config)
    {
        if (!device.is_cpu() || graph_config.moe.num_experts <= 0 ||
            (!config.cpu_expert_storage_cache && !config.moe_expert_storage_policy.enabled()))
        {
            return true;
        }
        if (config.cpu_expert_storage_cache)
        {
            graph_config.moe.cpu_expert_storage_cache = config.cpu_expert_storage_cache;
            return true;
        }
        auto concrete_model_ctx = std::dynamic_pointer_cast<ModelContext>(model_ctx);
        auto loader = concrete_model_ctx ? concrete_model_ctx->loader() : nullptr;
        if (!loader)
        {
            LOG_ERROR("[InferenceRunner] CPU MoE storage cache requires an open model loader");
            return false;
        }
        const int storage_first_layer =
            config.pp_stage_config ? config.pp_stage_config->first_layer : 0;
        const int storage_num_layers =
            config.pp_stage_config
                ? (config.pp_stage_config->last_layer - config.pp_stage_config->first_layer)
                : (graph_config.n_layers > 0 ? graph_config.n_layers : concrete_model_ctx->blockCount());
        const int storage_last_layer = storage_first_layer + storage_num_layers - 1;
        auto pma = physicalMemoryAuthorityForModel(model_ctx);

        // Prefer the exact planner-admitted geometry so per-owner PMA budgets
        // (RoutedExpertWeights, ExpertMigrationStaging, RetainedHostServiceStorage)
        // and exact CPUStoragePlacement (including NUMA node binding) match 1:1.
        std::shared_ptr<const CpuRoutedExpertStorageCacheGeometry> admitted_geom;
        const int expected_rank = pma ? pma->worldRank() : 0;
        for (const auto &entry : config.cpu_expert_storage_geometries)
        {
            if (entry.geometry &&
                entry.device == device &&
                entry.first_layer == storage_first_layer &&
                entry.last_layer == storage_last_layer &&
                (!pma || entry.world_rank == expected_rank))
            {
                admitted_geom = entry.geometry;
                break;
            }
        }

        std::optional<CpuRoutedExpertStorageCacheGeometry> geometry;
        if (admitted_geom)
        {
            geometry = admitted_geom->bindLoaderFileLocations(*loader);
        }
        else
        {
            const int storage_expert_inter =
                graph_config.moe.intermediate_size > 0
                    ? graph_config.moe.intermediate_size
                    : graph_config.d_ff;
            auto specs = CpuRoutedExpertStorageCacheGeometry::discoverLayerSpecs(
                *loader,
                storage_first_layer,
                storage_num_layers,
                graph_config.moe.num_experts,
                graph_config.d_model,
                storage_expert_inter,
                std::max(1, graph_config.moe.top_k),
                CPUProjectionNumericalPolicy::GPUAlignedExpert);
            if (specs.empty())
                return true;

            const CPUStoragePlacement storage_placement = loader->nativeWeightSourcePlacement();
            if (pma && pma->contains(device))
            {
                const std::size_t routed_cap = pma->remainingAdmittedNewAllocationBytes(
                    device, PhysicalMemoryOwner::RoutedExpertWeights);
                const std::size_t staging_cap = pma->remainingAdmittedNewAllocationBytes(
                    device, PhysicalMemoryOwner::ExpertMigrationStaging);
                const std::size_t metadata_cap = pma->remainingAdmittedNewAllocationBytes(
                    device, PhysicalMemoryOwner::RetainedHostServiceStorage);
                geometry = CpuRoutedExpertStorageCacheGeometry::resolveWithinOwnerBudgets(
                    std::move(specs),
                    config.moe_expert_storage_policy,
                    routed_cap,
                    staging_cap,
                    metadata_cap,
                    storage_placement);
            }
            else
            {
                std::size_t admitted_budget = config.moe_expert_storage_policy.cache_budget_bytes;
                if (admitted_budget == 0u)
                {
                    const auto host_cap = observeSystemMemoryCapacity();
                    admitted_budget = host_cap.admission_available_bytes / 2u;
                }
                geometry = CpuRoutedExpertStorageCacheGeometry::resolve(
                    std::move(specs),
                    config.moe_expert_storage_policy,
                    admitted_budget,
                    storage_placement);
            }
        }

        LOG_INFO("[InferenceRunner] Initialized CPU SSD MoE routed-expert storage cache: "
                 << "layers=" << geometry->layers().size()
                 << " classes=" << geometry->classes().size()
                 << " slots=" << geometry->totalSlots()
                 << " pool_mb=" << (geometry->slotPoolBytes() / (1024.0 * 1024.0))
                 << " staging_mb=" << (geometry->stagingBytes() / (1024.0 * 1024.0))
                 << " io_threads=" << geometry->policy().io_threads
                 << " direct_io=" << (geometry->policy().use_direct_io ? "on" : "off")
                 << " prefetch=" << toString(geometry->policy().prefetch_mode));
        graph_config.moe.cpu_expert_storage_cache =
            CpuRoutedExpertStorageCache::create(
                *loader,
                std::move(*geometry),
                pma,
                device);
        return true;
    }

    std::unique_ptr<IInferenceRunner> createInferenceRunner(
        std::shared_ptr<ModelContext> model_ctx,
        std::shared_ptr<IMPIContext> mpi_ctx,
        DeviceId device,
        const InferenceRunnerConfig &config)
    {
        LOG_DEBUG("[InferenceRunner] createInferenceRunner called with mpi_ctx="
                  << (mpi_ctx ? "valid" : "nullptr")
                  << " world_size=" << (mpi_ctx ? mpi_ctx->world_size() : -1));

        if (!model_ctx)
        {
            LOG_ERROR("[InferenceRunner] model_ctx is null");
            return nullptr;
        }

        // Validate device
        if (!device.is_valid())
        {
            LOG_ERROR("[InferenceRunner] Invalid device " << device
                                                          << ". Use DeviceId::cpu() for CPU.");
            return nullptr;
        }
        LOG_DEBUG("[InferenceRunner] Using device " << device);

        if (const auto &paired = config.dspark_cpu)
        {
            const auto &loader = model_ctx->concreteLoader();
            if (!device.is_cpu() || paired->participant().device != device || !mpi_ctx || mpi_ctx->world_size() != 1 ||
                config.batch_size != 1 || config.pp_stage_config || config.tp_ctx ||
                config.moe_routed_expert_plan || config.moe_rebalance.mode != MoERebalanceRuntimeMode::Off ||
                retainsMTPGraphCapacity(config.mtp) || loader.drafterManifest() != &paired->weights().manifest() ||
                loader.predictorMaterialization() != SharedPredictorMaterialization::Active)
                throw std::invalid_argument("DeepSeek-V4 DSpark CPU factory requires the original single continuation and active pair");
        }
        requireDSparkCUDAContinuation(config, *model_ctx, device, mpi_ctx ? mpi_ctx->world_size() : 0);
        if (config.pp_stage_config)
            config.pp_stage_config->requireValidForModel(*model_ctx);

        // Apply mode may bypass automatic discovery. A terminal graph must
        // authenticate its learned predictor before allocating even main state.
        if (retainsMTPGraphCapacity(config.mtp) &&
            (!config.pp_stage_config || config.pp_stage_config->has_lm_head))
        {
            (void)requireMTPWeightManifest(model_ctx->concreteLoader(),
                model_ctx->architecture(), model_ctx->totalBlockCount());
        }

        // Graph is the only execution path (as of January 2025 cleanup)
        std::string architecture = model_ctx->architecture();
        LOG_DEBUG("[InferenceRunner] Using GRAPH path");
        return createDeviceGraphOrchestratorImpl(model_ctx, mpi_ctx, device, config, architecture);
    }

    // =========================================================================
    // Factory Helper Implementations
    // =========================================================================

    static std::unique_ptr<IInferenceRunner> createDeviceGraphOrchestratorImpl(
        std::shared_ptr<ModelContext> model_ctx,
        std::shared_ptr<IMPIContext> mpi_ctx,
        DeviceId device,
        const InferenceRunnerConfig &config,
        const std::string &architecture)
    {
        // Currently only Qwen2 is supported
        if (!SchemaFactoryRegistry::isSupported(architecture))
        {
            LOG_ERROR("[InferenceRunner] Unsupported architecture: " << architecture
                                                                     << ". Supported: " << [&]()
                      {
                          std::string s;
                          for (const auto& a : SchemaFactoryRegistry::supportedArchitectures()) {
                              if (!s.empty()) s += ", ";
                              s += a;
                          }
                          return s; }());
            return nullptr;
        }

        // Configure weight manager from architecture-specific schema
        auto weight_mgr = model_ctx->concreteWeightManager();

        // Get model metadata
        ModelLoader &loader = model_ctx->concreteLoader();
        const auto &model = loader.getModel();

        // Build GraphConfig via polymorphic builder
        auto config_builder = createGraphConfigBuilder(architecture);
        GraphConfig graph_config;
        config_builder->populateFromModelContext(*model_ctx, graph_config);
        graph_config.moe.routed_compute_policy = config.routed_expert_compute_policy;
        graph_config.moe.owner_order = config.routed_expert_owner_order;
        graph_config.moe.hot_expert_cache = config.moe_hot_expert_cache;
        graph_config.moe.routed_prefill_config = config.moe_routed_prefill;
        graph_config.moe.rebalance_config = effectiveMoERebalanceConfig(config);
        DomainTPContextMap owned_domain_tp_contexts;
        if (!applyMoEExpertOverlayConfigToGraph(
                *model_ctx,
                config,
                mpi_ctx,
                graph_config,
                owned_domain_tp_contexts,
                "[InferenceRunner]"))
        {
            return nullptr;
        }
        if (graph_config.moe.routed_expert_plan &&
            graph_config.moe.routed_expert_plan
                ->usesExpertOverlayAuthority() &&
            mpi_ctx &&
            mpi_ctx->world_size() > 1)
        {
            const auto &overlay_plan =
                *graph_config.moe.routed_expert_plan;
            const auto *dense_domain = findDenseMoEDomain(
                overlay_plan,
                overlay_plan.effectiveBaseModelDomain());
            const bool cross_rank_dense_tp =
                dense_domain &&
                (dense_domain->scope == ExecutionDomainScope::NODE_LOCAL ||
                 dense_domain->scope == ExecutionDomainScope::GLOBAL) &&
                overlay_plan.continuation_domain_spec
                        .effectiveDensePolicy() ==
                    DenseParallelPolicy::TensorParallel &&
                static_cast<int>(dense_domain->ranks.size()) ==
                    mpi_ctx->world_size();
            if (!cross_rank_dense_tp)
            {
                LOG_ERROR(
                    "[InferenceRunner] A participant-local ExpertOverlay dense "
                    "graph requires a rank-local graph MPI context. Publish "
                    "cross-rank sparse collectives through "
                    "moe_expert_overlay_mpi_ctx. The only multi-rank dense "
                    "exception is an explicit NodeTP or GlobalTP continuation "
                    "domain covering this communicator.");
                return nullptr;
            }

            /*
             * In a NodeTP continuation this communicator is not an
             * accidental overlay-world leak: it is the ordinary dense shard
             * collective and every rank builds the same graph. Sparse overlay
             * stages use the same ordered world through overlay_mpi_ctx.
             */
            PerfStatsCollector::addCounter(
                "moe_overlay",
                "node_local_dense_continuation_graphs",
                1.0,
                "graph_build",
                device.to_string(),
                {{"world_size", std::to_string(mpi_ctx->world_size())},
                 {"domain", dense_domain->name}});
        }
        graph_config.refreshMoEExecutionPolicy();
        LOG_DEBUG("[InferenceRunner] MoE semantic policy="
                  << describeMoEExecutionPolicy(graph_config.moe.execution_policy)
                  << " dense=" << denseParallelPolicyToString(graph_config.dense_parallel_policy)
                  << " routed=" << routedExpertComputePolicyToString(graph_config.moe.routed_compute_policy)
                  << " decode_assignment="
                  << routedExpertAssignmentPolicyToString(
                         graph_config.moe.routed_decode_assignment_policy)
                  << " prefill_assignment="
                  << routedExpertAssignmentPolicyToString(
                         graph_config.moe.routed_prefill_assignment_policy)
                  << " replicas=" << expertReplicaPolicyToString(graph_config.moe.expert_replica_policy));

        try
        {
            device = resolveMoEExpertOverlayExecutionDeviceForGraph(
                graph_config,
                mpi_ctx,
                device,
                "[InferenceRunner]");
        }
        catch (const std::exception &e)
        {
            LOG_ERROR("[InferenceRunner] Failed to resolve MoE overlay execution device: "
                      << e.what());
            return nullptr;
        }

        // Apply sharding config + model dimensions in a single call
        // (must be after populateFromModelContext which sets n_heads/n_kv_heads/head_dim)
        if (weight_mgr)
        {
            configureWeightManagerForGraph(*weight_mgr, architecture, graph_config, false);
            LOG_DEBUG("[InferenceRunner] Applied " << architecture << " weight config to WeightManager");
        }

        // Execution-specific settings
        graph_config.max_seq_len = config.max_seq_len;
        graph_config.paged_serving_state = config.packed_cpu_serving_kv != nullptr || (config.gpu_serving && (deepseek4::config(graph_config) || qwen4exp::config(graph_config)));
        std::string graph_row_capacity_error;
        const auto graph_row_capacity = resolveMaximumGraphActivationRows(
            config,
            device,
            graph_row_capacity_error);
        if (!graph_row_capacity)
        {
            LOG_ERROR("[InferenceRunner] Invalid graph activation envelope for "
                      << device.to_string() << ": "
                      << graph_row_capacity_error);
            return nullptr;
        }
        graph_config.max_activation_rows = *graph_row_capacity;
        graph_config.ordinary_terminal_projection = config.ordinary_terminal_projection;
        (void)graph_config.ordinary_terminal_projection.resolve(
            config.batch_size, *graph_row_capacity);
        graph_config.max_request_count = std::max(1, config.batch_size);
        graph_config.executor_config.cancellation_requested = config.cancellation_requested;
        graph_config.executor_config.stage_failure_callback = config.stage_failure_callback;

        // CRITICAL: Set default device for kernel dispatch
        // This determines which kernels (CPU vs CUDA) are selected for execution
        graph_config.default_device = device;
        LOG_DEBUG("[InferenceRunner] Default device: " << graph_config.default_device.to_string());

        // Propagate activation precision from runtime config
        // This determines buffer types (FP32/Q8_1) and kernel selection
        graph_config.activation_precision = config.activation_precision;
        if (deepseek4::config(graph_config))
            deepseek4::updateGraphExtension(graph_config, [&](deepseek4::DeepSeekV4GraphExtension &ext) {
                ext.routed_prefill_arithmetic = config.deepseek_v4_routed_prefill_arithmetic;
            });
        bindServingRows(graph_config, config, device);
        LOG_DEBUG("[InferenceRunner] Activation precision: " << activationPrecisionToString(config.activation_precision));

        // Propagate fused attention backend selection
        // This determines which kernel implementation to use for fused attention
        FusedAttentionBackend effective_backend = resolveEffectiveAttentionBackend(
            config.activation_precision, config.fused_attention_backend);
        graph_config.fused_attention_backend = effective_backend;
        LOG_DEBUG("[InferenceRunner] Fused attention backend: " << fusedAttentionBackendToString(effective_backend));

        // Propagate kv_cache_precision for Q16_1 / TQ KV cache selection.
        // kv_cache_scale_k/v are set by the model config builder (e.g. QwenStandardGraphConfigBuilder)
        // which is the sole authority on K/V scale values for each model architecture.
        graph_config.kv_cache_precision = config.kv_cache_precision;
        graph_config.tp_allreduce_precision_override =
            config.tp_allreduce_precision_override;
        graph_config.prefix_cache = config.prefix_cache;
        graph_config.ngram_table_policy = config.ngram_table_policy;
        graph_config.ngram_lookup_schedule = config.ngram_lookup_schedule;
        graph_config.ngram_table_placement = config.ngram_table_placement;
        graph_config.retained_host_services = config.retained_host_services;
        if (qwen4exp::config(graph_config))
            qwen4exp::updateGraphExtension(graph_config, [&](qwen4exp::Qwen4ExpGraphExtension &ext) {
                ext.replicated_ple_cohort = config.ngram_replicated_ple_cohort;
            });
        graph_config.lm_head_shadow_screen_policy = config.lm_head_shadow_screen_policy;
        graph_config.mtp = config.mtp;
        graph_config.mtp_draft_diet = config.mtp_draft_diet;
        graph_config.cpu_serial_expert_storage = config.cpu_serial_expert_storage;

        LOG_DEBUG("[InferenceRunner] KV cache scale: K=" << graph_config.kv_cache_scale_k
                                                         << ", V=" << graph_config.kv_cache_scale_v);
        LOG_DEBUG("[InferenceRunner] KV cache precision mode: "
                  << kvCachePrecisionToString(config.kv_cache_precision));

        // Partial pipeline stages, including global/NodeTP stages built
        // through the concrete inference path, execute only their assigned layer
        // range and consume external hidden state when they do not own embedding.
        if (config.pp_stage_config.has_value())
        {
            graph_config.n_layers = config.pp_stage_config->layerCount();
            graph_config.pp_layer_offset = config.pp_stage_config->first_layer;
            if (graph_config.moe.num_experts > 0)
            {
                graph_config.moe.decode_histogram_token_boundary_layer =
                    graph_config.pp_layer_offset + graph_config.n_layers - 1;
            }
            LOG_DEBUG("[InferenceRunner] PP stage graph config: layers=["
                      << config.pp_stage_config->first_layer << ", "
                      << config.pp_stage_config->last_layer << ")"
                      << " has_embedding=" << (config.pp_stage_config->has_embedding ? "yes" : "no")
                      << " has_lm_head=" << (config.pp_stage_config->has_lm_head ? "yes" : "no"));
        }

        // =====================================================================
        // TurboQuant Context (TQ4 / TQ KV Cache)
        // =====================================================================
        // If TQ4 or TQ (split TQ8/TQ4) KV cache precision is requested,
        // create the shared rotation matrix that all layers use for
        // quantize/dequantize.
        std::shared_ptr<TurboQuantContext> turboquant_ctx;
        if (config.kv_cache_precision == KVCachePrecision::TQ4 ||
            config.kv_cache_precision == KVCachePrecision::TQ)
        {
            turboquant_ctx = std::make_shared<TurboQuantContext>(graph_config.head_dim);
            graph_config.turboquant_ctx = turboquant_ctx.get();
            LOG_DEBUG("[InferenceRunner] TurboQuant context created for "
                      << kvCachePrecisionToString(config.kv_cache_precision)
                      << " KV cache (head_dim=" << graph_config.head_dim << ")");
        }

        // =====================================================================
        // KV Rotation Context (Q16_1 kurtosis reduction)
        // =====================================================================
        // When Q16_1 KV cache precision is active, create a block-diagonal
        // orthogonal rotation that is applied to K/V before quantization and
        // correspondingly to Q before the attention dot product. This spreads
        // outlier energy (from low-frequency RoPE dimensions) across all dims,
        // dramatically reducing clipping at the fixed Q16_1 scale.
        // =====================================================================
        std::shared_ptr<ActivationRotation> kv_rotation;
        if (config.kv_cache_precision == KVCachePrecision::Q16_1 && debugEnv().kv_rotation)
        {
            kv_rotation = std::make_shared<ActivationRotation>(
                graph_config.head_dim, graph_config.head_dim, /*seed=*/42);
            graph_config.kv_rotation = kv_rotation.get();
            LOG_DEBUG("[InferenceRunner] KV rotation created for Q16_1 cache"
                      << " (block_dim=" << graph_config.head_dim
                      << ", kv_cache_scale_k=" << graph_config.kv_cache_scale_k
                      << ", kv_cache_scale_v=" << graph_config.kv_cache_scale_v << ")");
        }

        // =====================================================================
        // Phase 3+: Tensor-Parallel Configuration
        // =====================================================================
        // Three modes are supported (in order of precedence):
        //
        // A) LOCAL TP (config.tp_ctx->isLocal()): Single MPI rank, multiple devices
        //    - Configured via ITPContext (polymorphic) in InferenceRunnerConfig
        //    - Collectives via NCCL/RCCL/HOST (high bandwidth for same-vendor)
        //    - Uses ILocalTPContext for proportional head/FFN/vocab assignment
        //
        // B) TensorParallelConfig (Phase 1c): Proportional GLOBAL TP
        //    - Used for heterogeneous GLOBAL TP (e.g., NVIDIA 73% + AMD 27%)
        //    - Assignment comes from DeviceShardingAssignment per MPI rank
        //
        // C) Equal split (legacy): 1/world_size equal GLOBAL TP
        //    - Used for homogeneous GLOBAL setups
        //
        // IMPORTANT: Only enable tensor parallelism if weights are actually sharded.
        // If weights are REPLICATED, each rank has the full weight and should use
        // the full head counts to avoid buffer/weight dimension mismatch.
        // =====================================================================
        const bool weights_sharded = weight_mgr &&
                                     (weight_mgr->strategy() == WeightDistributionStrategy::SHARDED);

        // Check if TP context is provided (LOCAL or GLOBAL)
        ITPContext *tp_ctx = config.tp_ctx;
        ILocalTPContext *local_tp_ctx = tp_ctx && tp_ctx->isLocal()
                                            ? static_cast<ILocalTPContext *>(tp_ctx)
                                            : nullptr;
        IGlobalTPContext *injected_global_tp_ctx = (tp_ctx && !tp_ctx->isLocal())
                                                       ? dynamic_cast<IGlobalTPContext *>(tp_ctx)
                                                       : nullptr;
        const int tp_device_idx = config.tp_device_index;

        // Check if TensorParallelConfig is available from WeightManager (for GLOBAL TP)
        // Another participant may republish the same logical assignment while
        // this builder validates it. Keep its physical owner through construction.
        const auto tp_config_owner = weight_mgr ? weight_mgr->tensorParallelConfig() : nullptr;
        const TensorParallelConfig *tp_config = tp_config_owner
                                                    ? tp_config_owner.get()
                                                    : config.retained_tp_assignment.get();

        if (config.pp_stage_config && (!tp_ctx || tp_ctx->degree()==1) &&
            (!mpi_ctx || mpi_ctx->world_size()==1))
        {
            bindSingletonPipelineDenseAssignment(graph_config);
        }
        else if (injected_global_tp_ctx && injected_global_tp_ctx->degree() > 1)
        {
            if (!applyGlobalTPContextAssignment(graph_config, injected_global_tp_ctx, tp_device_idx,tp_config))
            {
                return nullptr;
            }
        }
        else if (!applyTPAssignment(graph_config, local_tp_ctx, tp_device_idx,
                                    tp_config, mpi_ctx, weights_sharded,
                                    mainTPPlacement(graph_config, config.moe_routed_expert_plan.get()),
                                    *model_ctx))
        {
            return nullptr;
        }
        if (!configureStaticMoEExpertRange(graph_config, config, device))
        {
            return nullptr;
        }
        if (weight_mgr)
        {
            /*
             * TP assignment finalizes the routed-expert participant coordinate.
             * Publish that exact coordinate to physical weight slicing before
             * any eager source materialization can observe the old contiguous
             * rank convention.
             */
            configureWeightManagerForGraph(
                *weight_mgr,
                architecture,
                graph_config,
                graph_config.tp_config != nullptr);
        }

        // =====================================================================
        // Create GlobalTPContext for cross-MPI-rank tensor parallelism
        // =====================================================================
        // When GLOBAL TP is active (multi-rank with sharded weights, no LOCAL TP),
        // either use a pre-created context injected via config.tp_ctx, or
        // create one over the exact admitted runner communicator.
        // The injected path is used by StageRunnerFactory (Phase 3) so each global
        // TP stage gets a domain-scoped communicator, not a world-wide one.
        // =====================================================================
        std::shared_ptr<IGlobalTPContext> global_tp_ctx;

        if (injected_global_tp_ctx && injected_global_tp_ctx->degree() > 1)
        {
            // Use the provided domain-scoped context; the caller owns its lifetime.
            graph_config.tp_ctx = injected_global_tp_ctx;
            graph_config.tp_device_idx = config.tp_device_index;
            LOG_DEBUG("[InferenceRunner] Using injected GlobalTPContext: degree="
                      << injected_global_tp_ctx->degree()
                      << " myIndex=" << config.tp_device_index
                      << " domainId=" << injected_global_tp_ctx->domainId());
        }
        else if (mpi_ctx && mpi_ctx->world_size() > 1 && weights_sharded && !local_tp_ctx)
        {
            const auto inventory = mpi_ctx->clusterInventory();
            const auto &observed = inventory->ranks.at(mpi_ctx->rank());
            auto ctx = GlobalTPContext::createWithSplit(
                mpi_ctx->communicator(),
                /*domain_id=*/0,
                /*color=*/0, // All ranks in same domain
                /*key=*/mpi_ctx->rank(),
                GlobalDeviceAddress::fromLocalDeviceId(device, observed.hostname, observed.cpu.numa_node),
                config.hostfile);
            if (ctx && ctx->isValid())
            {
                graph_config.tp_ctx = ctx.get();
                graph_config.tp_device_idx = ctx->myIndex();
                global_tp_ctx = std::move(ctx);
                LOG_DEBUG("[InferenceRunner] GlobalTPContext created: degree="
                          << global_tp_ctx->degree()
                          << " myIndex=" << global_tp_ctx->myIndex()
                          << " backend=" << static_cast<int>(global_tp_ctx->backend()));
            }
            else
            {
                LOG_ERROR("[InferenceRunner] Failed to create admitted GlobalTPContext");
                return nullptr;
            }
        }

        installTPExecutorCancellation(graph_config, graph_config.tp_ctx, "[InferenceRunner]");

        LOG_DEBUG("[InferenceRunner] GraphConfig: "
                  << "vocab=" << graph_config.vocab_size
                  << ", d_model=" << graph_config.d_model
                  << ", n_layers=" << graph_config.n_layers
                  << ", n_heads=" << graph_config.n_heads
                  << ", n_kv_heads=" << graph_config.n_kv_heads
                  << ", d_ff=" << graph_config.d_ff);

        /* Reject any caller that bypassed universal ExpertOverlay authority
         * normalization before graph construction. */
        validateMoEDurableResidencyAuthorityForGraph(
            graph_config,
            local_tp_ctx,
            graph_config.tp_ctx);

        if (!initializeCpuExpertStorageCacheIfEnabled(device, config, model_ctx, graph_config))
        {
            return nullptr;
        }

        // Create DeviceGraphOrchestrator with config
        LOG_DEBUG("[InferenceRunner] About to create DeviceGraphOrchestrator with mpi_ctx="
                  << (mpi_ctx ? "valid" : "nullptr")
                  << " world_size=" << (mpi_ctx ? mpi_ctx->world_size() : -1));

        std::unique_ptr<DeviceGraphOrchestrator> orchestrator;
        {
            ScopedWeightLoadDetailTimer timer("graph.build.create_orchestrator");
            DeviceGraphOrchestrator::Dependencies deps;
            deps.model_ctx = model_ctx;
            if (qwen4exp::config(graph_config))
                qwen4exp::bindAdmittedQwenSparseAttentionProgram(graph_config, config.attention_participants);
            if(config.retained_host_services){
                const auto selected=config.retained_host_services->selectedForLookup(config.ngram_table_placement.get());
                if(!selected.empty())model_ctx->bindRetainedHostServices(config.retained_host_services,physicalMemoryAuthorityForModel(model_ctx),selected);
            }
            deps.graph_builder =
                GraphBuilderRegistry::create(architecture, graph_config, mpi_ctx);
            deps.graph_builder->setModelContext(model_ctx);
            deps.mpi_ctx = mpi_ctx;
            deps.domain_tp_contexts = std::move(owned_domain_tp_contexts);
            deps.turboquant_ctx = std::move(turboquant_ctx);
            deps.kv_rotation = std::move(kv_rotation);
            deps.pp_stage_config = config.pp_stage_config;
            deps.reusable_execution_workspaces =
                config.reusable_execution_workspaces;
            deps.physical_memory_authority =
                physicalMemoryAuthorityForModel(model_ctx);
            deps.weight_manager = weight_mgr;
            deps.packed_cpu_serving_kv = config.packed_cpu_serving_kv;
            deps.gpu_serving = config.gpu_serving;
            deps.dspark_cpu = config.dspark_cpu;
            deps.dspark_cuda = config.dspark_cuda;
            orchestrator = std::make_unique<DeviceGraphOrchestrator>(
                std::move(deps));
        }

        // Transfer GlobalTPContext ownership to orchestrator
        if (global_tp_ctx)
        {
            orchestrator->setGlobalTPContext(std::move(global_tp_ctx));
        }

        // Initialize graph cache
        {
            ScopedWeightLoadDetailTimer timer("graph.build.initialize_graph_cache");
            orchestrator->initializeGraphCache(graph_config.n_layers);
        }

        // Initialize inference state via schema-driven BufferArena path
        InferenceStateInitConfig init_config;
        init_config.activation_seq_len =
            config.activation_seq_len > 0
                ? config.activation_seq_len
                : resolveActivationBufferSeqLen(config.max_seq_len, device);

        {
            ScopedWeightLoadDetailTimer timer("graph.build.initialize_inference_state");
            if (!orchestrator->initializeInferenceStateFromArena(
                    config.batch_size, config.max_seq_len, device, init_config))
            {
                LOG_ERROR("[InferenceRunner] Failed to initialize inference state (arena path)");
                return nullptr;
            }
        }

        // Load weights and configure orchestrator
        {
            ScopedWeightLoadDetailTimer timer("graph.build.configure_weights");

            // Set up cross-rank progress aggregation. MPI_Win_allocate is collective, so this
            // MUST NOT depend on the log level, and its communicator must contain exactly the
            // ranks that build this runner. Ranks that share a pipeline stage are only some of
            // all ranks; the others build a runner without this window.
            std::shared_ptr<WeightLoadProgressAggregator> aggregator;
            const auto *stage = injected_global_tp_ctx && injected_global_tp_ctx->degree() > 1 ? injected_global_tp_ctx : nullptr;
            const int rank = !mpi_ctx ? 0 : stage ? stage->myIndex() : mpi_ctx->rank();
            const int world_size = !mpi_ctx ? 1 : stage ? stage->degree() : mpi_ctx->world_size();
            if (mpi_ctx && world_size > 1)
            {
                aggregator = WeightLoadProgressAggregator::create(
                    stage ? stage->communicator() : mpi_ctx->communicator(), rank, world_size);
            }

            // Set up progress renderer (rank 0 only, gated on log level)
            std::shared_ptr<WeightLoadProgress> progress_tracker;
            if (Logger::getInstance().shouldLog(LogLevel::WARN))
            {
                auto weight_mgr = model_ctx->concreteWeightManager();
                if (weight_mgr && !weight_mgr->weightLoadProgress())
                {
                    progress_tracker = std::make_shared<WeightLoadProgress>(rank, world_size);
                    if (aggregator)
                    {
                        progress_tracker->setAggregator(aggregator);
                        aggregator->startPolling(progress_tracker);
                    }
                    weight_mgr->setWeightLoadProgress(progress_tracker);
                }
            }
            else if (aggregator)
            {
                // Non-rendering ranks still need a progress tracker to publish to aggregator
                auto weight_mgr = model_ctx->concreteWeightManager();
                if (weight_mgr && !weight_mgr->weightLoadProgress())
                {
                    progress_tracker = std::make_shared<WeightLoadProgress>(rank, world_size);
                    progress_tracker->setAggregator(aggregator);
                    weight_mgr->setWeightLoadProgress(progress_tracker);
                }
            }

            bool weights_configured = false;
            std::exception_ptr weight_configuration_error;
            try
            {
                weights_configured = configureOrchestratorWeightsImpl(
                    orchestrator.get(), model_ctx, device, config, graph_config);
            }
            catch (...)
            {
                /*
                 * Every rank must leave the progress RMA epoch before an
                 * initialization error escapes. Capturing the exception here
                 * keeps successful and failed setup under the same collective
                 * teardown protocol; it also prevents rank 0's poll thread from
                 * surviving into MPI/process destruction.
                 */
                weight_configuration_error = std::current_exception();
            }

            // Finalize progress display
            {
                // Stop aggregator polling and synchronize all ranks
                if (aggregator)
                {
                    aggregator->stopPolling();
                    aggregator->barrier();    // Ensures all ranks are done before summary
                    aggregator->freeWindow(); // Collective — must be called while synchronized
                }

                auto weight_mgr = model_ctx->concreteWeightManager();
                if (weight_mgr)
                {
                    auto progress = weight_mgr->weightLoadProgress();
                    if (progress)
                    {
                        progress->finalize();
                        weight_mgr->setWeightLoadProgress(nullptr);
                    }
                }
            }

            if (weight_configuration_error)
                std::rethrow_exception(weight_configuration_error);
            if (!weights_configured)
            {
                LOG_ERROR("[InferenceRunner] Failed to configure orchestrator weights");
                return nullptr;
            }
        }

        // =====================================================================
        // Weight Streaming (Option B) - Create streamer from environment
        // =====================================================================
        // If LLAMINAR_WEIGHT_STREAMING=1, create a LayerWeightStreamer.
        // The streamer manages GPU-side weight caching and on-demand transfers.
        // Note: weight_mgr is already declared above (line 91)
        // =====================================================================
        if (weight_mgr)
        {
            auto weight_streamer = WeightStreamerFactory::createFromEnv(
                weight_mgr, graph_config.n_layers);
            if (weight_streamer)
            {
                orchestrator->setWeightStreamer(std::move(weight_streamer));
            }
        }

        // =====================================================================
        // GPU-Native Collectives (NCCL/RCCL/HOST)
        // =====================================================================
        // Create CollectiveContext for GPU-native collective operations.
        // This eliminates GPU→CPU→GPU transfers during tensor-parallel inference:
        // - NCCL for CUDA devices
        // - RCCL for ROCm devices
        // - MPI fallback for CPU-only or heterogeneous setups
        // =====================================================================
        const auto &env = debugEnv();
        const bool local_tp_collectives_enabled =
            (local_tp_ctx != nullptr && local_tp_ctx->degree() > 1);

        {
            ScopedWeightLoadDetailTimer timer("graph.build.collective_setup");
            if (local_tp_collectives_enabled)
            {
                /*
                 * LocalTP already owns the exact participant topology.  Project
                 * that authority without touching an unselected backend: a
                 * CPU+ROCm runner compiled with CUDA support must not create a
                 * CUDA primary context and consume another campaign's VRAM.
                 */
                ClusterInventory cluster_inventory =
                    buildLocalTPCollectiveInventory(
                        local_tp_ctx->devices(),
                        mpi_ctx ? mpi_ctx->rank() : 0,
                        mpi_ctx ? mpi_ctx->world_size() : 1);

                // Only enable GPU collectives if we have GPUs
                if (cluster_inventory.hasAnyGPU())
                {
                    // Create intra-node context which automatically selects:
                    // - NCCL for all-CUDA groups
                    // - RCCL for all-ROCm groups
                    // - MPI fallback for mixed or CPU-only groups
                    auto collective_ctx = CollectiveContextFactory::createIntraNode(
                        cluster_inventory, mpi_ctx);
                    if (collective_ctx)
                    {
                        orchestrator->setCollectiveContext(std::move(collective_ctx));
                        LOG_DEBUG("[InferenceRunner] GPU-native collectives enabled (NCCL/RCCL)");
                    }
                    else
                    {
                        LOG_WARN("[InferenceRunner] Failed to create CollectiveContext - using CPU MPI fallback");
                    }
                }
                else
                {
                    LOG_DEBUG("[InferenceRunner] No GPUs detected - using CPU MPI for collectives");
                }
            }
            else if (mpi_ctx && mpi_ctx->world_size() > 1)
            {
                // GLOBAL TP path: use MPI-based collectives from compute stages.
                // Optional experiment path: route collective stages through
                // DeviceGraphExecutor intercept + MPI-backed CollectiveContext.
                if (env.execution.force_mpi_collective_context)
                {
                    // Build CPU-only world inventory to force MPI backend selection
                    // without triggering NCCL/RCCL pre-initialization in BackendRouter.
                    ClusterInventory cluster_inventory;
                    cluster_inventory.world_size = mpi_ctx ? mpi_ctx->world_size() : 1;
                    cluster_inventory.ranks.resize(cluster_inventory.world_size);
                    for (int r = 0; r < cluster_inventory.world_size; ++r)
                    {
                        auto &rank_inv = cluster_inventory.ranks[r];
                        rank_inv.rank = r;
                        rank_inv.node_id = 0;
                        rank_inv.local_rank = r;
                        rank_inv.hostname = "localhost";
                    }
                    cluster_inventory.buildNodeAggregations();

                    auto collective_ctx = CollectiveContextFactory::createIntraNode(cluster_inventory, mpi_ctx);
                    if (collective_ctx)
                    {
                        orchestrator->setCollectiveContext(std::move(collective_ctx));
                        LOG_DEBUG("[InferenceRunner] GLOBAL TP mode: forcing MPI-backed CollectiveContext via LLAMINAR_FORCE_MPI_COLLECTIVE_CONTEXT=1");
                    }
                    else
                    {
                        LOG_WARN("[InferenceRunner] GLOBAL TP mode: failed to create MPI-backed CollectiveContext, using stage MPI path");
                    }
                }
                else
                {
                    // Default GLOBAL TP behavior: use MPI-based collectives from compute stages.
                    LOG_DEBUG("[InferenceRunner] GLOBAL TP mode: using stage MPI collectives (CollectiveContext disabled)");
                }
            }
        }

        LOG_DEBUG("[InferenceRunner] DeviceGraphOrchestrator created successfully");

        // All local weight work, including the authored CPU preparation join,
        // precedes this cold graph boundary. Later lazy families only borrow
        // the sealed source declaration; they must not re-admit bootstrap banks.
        const bool original_cpu_joint_stage = config.pp_stage_config && device.is_cpu() &&
            config.moe_expert_overlay_cpu_joint_context;
        if (original_cpu_joint_stage)
        {
            const auto &original = config.moe_expert_overlay_cpu_joint_context;
            const auto *native = dynamic_cast<const GlobalTPContext *>(original.get());
            if (!config.moe_overlay_cpu_preparation || !native ||
                !native->authenticatesOriginalCPUExpertBorrow(original) ||
                !graph_config.moe.expert_overlay_participant_residency)
                throw std::logic_error("CPU pipeline source preparation lost its original publication/native owner");
            // All local stage weights are now complete. Publish this actual
            // process-owned bank before admitting its original CPU graph source;
            // remote members prepare their own banks under the original domain.
            config.moe_overlay_cpu_preparation->afterLocalPreparation();
        }
        if (const auto &residency = graph_config.moe.expert_overlay_participant_residency;
            residency && (!config.pp_stage_config || original_cpu_joint_stage ||
                (device.is_gpu() && graph_config.moe.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded)))
        {
            std::string error;
            const auto runtime = graph_config.moe.expert_overlay_runtime_plan;
            if (!runtime)
                throw std::logic_error("Original joint cold graph admission requires its preparation runtime");
            if (!admitGraphLocalJointSources(*residency,
                    std::dynamic_pointer_cast<ModelContext>(model_ctx), *runtime,
                    graphOverlayPreparationScope(*runtime, graph_config, device), &error))
                throw std::runtime_error("Original CPU/GPU joint cold graph admission failed: " + error);
        }

        prepareParticipantImmutableRowTable(model_ctx, graph_config);

        if (config.dspark_cpu) orchestrator->prepareDSparkCPUProgram();
        if (config.dspark_cuda) orchestrator->prepareDSparkCUDAProgram();
        if (!materializeIndependentFactoryGraphFamily(
                *orchestrator, config, graph_config, architecture))
            return nullptr;

        // DeviceGraphOrchestrator implements IInferenceRunner directly
        return orchestrator;
    }

    static bool configureOrchestratorWeightsImpl(
        DeviceGraphOrchestrator *orchestrator,
        std::shared_ptr<ModelContext> model_ctx,
        DeviceId device,
        const InferenceRunnerConfig &config,
        const GraphConfig &graph_config)
    {
        if (!orchestrator || !model_ctx)
        {
            return false;
        }

        auto weight_mgr = model_ctx->concreteWeightManager();
        if (!weight_mgr)
        {
            LOG_ERROR("[InferenceRunner] No weight manager in model context");
            return false;
        }

        // =====================================================================
        // Set WeightManager and PlacementMap for phase-aware weight access
        // (Gap 3: CPU Decode Participation)
        // =====================================================================
        orchestrator->setWeightManager(weight_mgr);
        if (auto placement_map = model_ctx->placementMap())
        {
            orchestrator->setWeightPlacementMap(placement_map);
            LOG_DEBUG("[InferenceRunner] Phase-aware weight access configured with placement map");
        }

        // =====================================================================
        // Validate original source declarations before allocating final weights
        // =====================================================================
        // Use schema factory to determine which weights are required vs optional.
        // This ensures consistent handling: required weights fail if missing,
        // optional weights (like QKV biases) silently skip.
        const std::string arch = model_ctx->architecture();
        auto schema_factory = SchemaFactoryRegistry::getFactory(arch);

        const FactoryPPStageConfig *pp_scope = config.pp_stage_config
                                                   ? &*config.pp_stage_config
                                                   : nullptr;
        const int n_layers = graph_config.n_layers > 0
                                 ? graph_config.n_layers
                                 : model_ctx->blockCount();

        // Validate all layer weights against schema before loading.
        // Missing required weights are fatal; missing optional weights are skipped.
        auto validation = validateLayerWeights(
            *schema_factory, model_ctx->totalBlockCount(),
            [&](const std::string &name)
            { return model_ctx->hasTensor(name); },
            pp_scope ? pp_scope->first_layer : 0,
            pp_scope ? pp_scope->last_layer : n_layers);

        if (!validation.success)
        {
            LOG_ERROR("[InferenceRunner] " << validation.error_message());
            return false;
        }
        if (!validation.missing_optional.empty())
        {
            LOG_DEBUG("[InferenceRunner] Skipping " << validation.missing_optional.size()
                                                    << " optional weights not present in model");
        }

        if ((!pp_scope || pp_scope->has_lm_head) && !appendMTPWeightsIfRequested(
                config,
                *model_ctx,
                arch,
                validation,
                "[InferenceRunner]"))
        {
            return false;
        }

        // CPU consumers read original windows directly into their admitted final
        // owners below. Eager CPU getters would allocate a second whole source
        // before the plan has installed its original model/PMA authority.
        if (device.is_gpu())
        {
            ScopedWeightLoadTimer load_timer(WeightLoadPhase::TENSOR_LOAD);
            ScopedWeightLoadDetailTimer source_timer("weights.gpu_source_preparation");
            const auto &weights_to_load = validation.weights_to_load;
            std::vector<const char *> global_weights;
            if (!pp_scope || pp_scope->has_embedding ||
                (pp_scope->has_lm_head &&
                 (retainsMTPGraphCapacity(config.mtp) || !model_ctx->hasTensor("output.weight"))))
                global_weights.push_back("token_embd.weight");
            if (!pp_scope || pp_scope->has_lm_head)
            {
                const auto terminal_weights = schema_factory->terminalInputWeightNames();
                global_weights.insert(global_weights.end(), terminal_weights.begin(), terminal_weights.end());
                global_weights.push_back("output.weight");
            }
            if (!hostRamPreflight(model_ctx->model(), weights_to_load, global_weights,
                    device, model_ctx->usesMmap(), graph_config.local_rank))
                return false;

            const auto load_graph_participant_weight = [&](const std::string &name)
            {
                // Preserve the actual GPU preparation-source path. A CPU lookup
                // now means a final CPU consumer, not a generic host mirror.
                // Explicit rank distinguishes participants sharing a local device ID.
                return graph_config.tp_config
                    ? weight_mgr->getShardedWeightForAssignment(name, device,
                          graph_config.tp_config->forRank(graph_config.local_rank), inferWeightLayer(name))
                    : weight_mgr->getWeightForDevice(name, device, inferWeightLayer(name));
            };
            const unsigned workers = std::min<unsigned>(
                std::min<unsigned>(8u, std::max(1u, std::thread::hardware_concurrency())),
                std::max<unsigned>(1u, static_cast<unsigned>(weights_to_load.size())));
            std::atomic<size_t> next_index{0};
            std::atomic<bool> failed{false};
            std::string first_error;
            std::mutex error_mutex;
            const auto load_worker = [&]()
            {
                while (!failed.load(std::memory_order_relaxed))
                {
                    const size_t index = next_index.fetch_add(1, std::memory_order_relaxed);
                    if (index >= weights_to_load.size()) return;
                    const auto &[name, optional] = weights_to_load[index];
                    if (!load_graph_participant_weight(name) && !optional)
                    {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        if (!failed.exchange(true, std::memory_order_relaxed)) first_error = name;
                        return;
                    }
                }
            };
            if (workers == 1) load_worker();
            else
            {
                std::vector<std::future<void>> tasks;
                tasks.reserve(workers);
                for (unsigned index = 0; index < workers; ++index)
                    tasks.emplace_back(std::async(std::launch::async, load_worker));
                for (auto &task : tasks) task.get();
            }
            if (failed.load(std::memory_order_relaxed))
            {
                LOG_ERROR("[InferenceRunner] Failed to load required weight: " << first_error);
                return false;
            }
            for (const char *name : global_weights)
                if (model_ctx->hasTensor(name) && !load_graph_participant_weight(name))
                {
                    LOG_ERROR("[InferenceRunner] Failed to load global weight: " << name);
                    return false;
                }
        }

        configureWeightManagerForGraph(
            *weight_mgr,
            arch,
            graph_config,
            graph_config.tp_config != nullptr);

        const bool exclude_cpu_storage_routed =
            device.is_cpu() && graph_config.moe.cpu_expert_storage_cache != nullptr;
        auto weight_plan = buildSingleDeviceWeightPlan(
            *weight_mgr,
            *model_ctx,
            validation,
            device,
            graph_config.tp_config.get(),
            pp_scope,
            SingleDeviceWeightPlanOptions{
                .include_terminal_mtp_embedding =
                    retainsMTPGraphCapacity(config.mtp) &&
                    (!pp_scope || pp_scope->has_lm_head),
                .tp_rank_override = graph_config.tp_config ? graph_config.local_rank : -1,
                .replicate_routed_experts =
                    needsReplicatedRoutedExpertWeights(graph_config),
                .exclude_cpu_storage_backed_routed_experts = exclude_cpu_storage_routed,
                .cpu_expert_storage_cache = graph_config.moe.cpu_expert_storage_cache.get(),
            });
        weight_plan = includeGraphLocalOverlayParticipantWeights(
            std::move(weight_plan),
            *model_ctx,
            graph_config,
            device,
            config.prepared_weight_admission);
        if (!installPreparedWeightStoreForPlan(*weight_mgr, config, weight_plan, "[InferenceRunner]"))
            return false;
        LOG_DEBUG("[InferenceRunner] SingleDevice WeightPlan built with "
                  << weight_plan.size() << " requirements");

        const auto &env = debugEnv();

        FrozenModelWeightSet frozen_weights = [&]()
        {
            ScopedWeightLoadTimer load_timer(WeightLoadPhase::TENSOR_LOAD);
            ScopedWeightLoadDetailTimer materialize_timer("weights.binding_materialization");
            return projectGraphExpertSourceBindings(weight_mgr->materialize(weight_plan));
        }();
        auto weight_bindings = makeModelWeightBindings(frozen_weights, device, arch);
        auto legacy_weights = toLegacyModelWeights(weight_bindings);

        if (((!pp_scope || pp_scope->has_embedding) && !legacy_weights.embedding_table) ||
            ((!pp_scope || pp_scope->has_lm_head) &&
             (!hasRequiredTerminalInputWeights(graph_config, legacy_weights) || !legacy_weights.lm_head)))
        {
            LOG_ERROR("[InferenceRunner] Missing global weights");
            return false;
        }

        const bool has_expert_overlay_plan =
            graph_config.moe.routed_expert_plan &&
            graph_config.moe.routed_expert_plan
                ->usesExpertOverlayAuthority();
        auto overlay_runtime_plan_for_weight_prep = graph_config.moe.expert_overlay_runtime_plan;
        const MoEExpertOverlayExecutionPlan *overlay_execution_plan_for_weight_prep =
            graph_config.moe.expert_overlay_execution_plan.get();
        if (has_expert_overlay_plan && !overlay_runtime_plan_for_weight_prep)
        {
            overlay_runtime_plan_for_weight_prep = resolveMoEExpertOverlayRuntimePlan(
                graph_config.moe.routed_expert_plan,
                MoEExpertOverlayRuntimeResolverOptions{
                    .current_world_rank = overlayRankFor(graph_config.moe.overlay_mpi_ctx, nullptr),
                });
            overlay_execution_plan_for_weight_prep = nullptr;
        }

        if (!weight_mgr->prepareWeightsForDevice(
                frozen_weights,
                device,
                /*include_expert_jobs=*/!overlay_runtime_plan_for_weight_prep && !exclude_cpu_storage_routed))
        {
            LOG_ERROR("[InferenceRunner] Binding-driven weight preparation failed for device "
                     << device.to_string());
            return false;
        }

        if (overlay_runtime_plan_for_weight_prep)
        {
            if (!weight_mgr->prepareMoEExpertOverlayWeightsForGraph(
                    *overlay_runtime_plan_for_weight_prep,
                    graphOverlayPreparationScope(*overlay_runtime_plan_for_weight_prep, graph_config, device),
                    &frozen_weights,
                    overlay_execution_plan_for_weight_prep,
                    config.prepared_weight_admission,
                    graph_config.moe.expert_overlay_participant_residency
                        ?graph_config.moe.expert_overlay_participant_residency->projectionPreparation():nullptr))
            {
                LOG_ERROR(
                    "[InferenceRunner] Failed to prepare MoE expert "
                    "overlay weights on graph device "
                    << device.to_string());
                return false;
            }
        }

        std::unique_ptr<FrozenModelWeightSet> decode_replicated_dense_weights;
        const bool needs_mirrored_mtp_head =
            needsMirroredMTPHeadWeights(graph_config);
        const bool needs_replicated_mtp_sidecar =
            needsReplicatedMTPSidecarWeights(graph_config);
        if ((graph_config.dense_tp_decode_replicated ||
             graph_config.dense_tp_decode_mirrored_embedding ||
             needs_mirrored_mtp_head ||
             needs_replicated_mtp_sidecar) &&
            graph_config.tp_config)
        {
            // A DeepSeek-V4 drafter reads the target's whole vocabulary tables on every member.
            const bool drafter_tables = static_cast<bool>(config.dspark_cuda);
            if (drafter_tables && !needs_mirrored_mtp_head && !graph_config.dense_tp_decode_replicated)
                throw std::invalid_argument("DeepSeek-V4 speculation requires the mirrored full-vocabulary head on every member");
            const bool replicated_terminal_lm_head_only =
                needs_mirrored_mtp_head &&
                !graph_config.dense_tp_decode_replicated &&
                !graph_config.dense_tp_decode_mirrored_embedding &&
                !needs_replicated_mtp_sidecar && !drafter_tables;
            const bool replicated_terminal_bindings_only =
                needs_mirrored_mtp_head &&
                !graph_config.dense_tp_decode_replicated &&
                (graph_config.dense_tp_decode_mirrored_embedding || drafter_tables) &&
                !needs_replicated_mtp_sidecar;
            const FactoryPPStageConfig *decode_pp_config =
                config.pp_stage_config.has_value()
                    ? &config.pp_stage_config.value()
                    : nullptr;
            auto decode_weight_plan = buildSingleDeviceWeightPlan(
                *weight_mgr,
                *model_ctx,
                validation,
                device,
                graph_config.tp_config.get(),
                decode_pp_config,
                SingleDeviceWeightPlanOptions{
                    .physical_memory_owner =
                        PhysicalMemoryOwner::AdditionalModelWeights,
                    .include_terminal_mtp_embedding =
                        requiresTerminalMTPSidecarEmbedding(graph_config, decode_pp_config),
                    .tp_rank_override = graph_config.local_rank,
                    .bypass_tensor_parallel = true,
                    .dense_decode_replicated_subset = graph_config.dense_tp_decode_replicated,
                    .replicated_mtp_sidecar_subset =
                        needs_replicated_mtp_sidecar &&
                        !graph_config.dense_tp_decode_replicated,
                    .mtp_routed_expert_weight_authority =
                        mtpRoutedExpertWeightAuthority(graph_config),
                    .include_replicated_embedding =
                        graph_config.dense_tp_decode_replicated ||
                        graph_config.dense_tp_decode_mirrored_embedding || drafter_tables,
                    .include_replicated_terminal_head =
                        graph_config.dense_tp_decode_replicated ||
                        needs_mirrored_mtp_head,
                    .dense_decode_mirrored_embedding_only =
                        graph_config.dense_tp_decode_mirrored_embedding &&
                        !graph_config.dense_tp_decode_replicated &&
                        !needs_mirrored_mtp_head &&
                        !needs_replicated_mtp_sidecar,
                    .replicated_terminal_lm_head_only =
                        replicated_terminal_lm_head_only,
                    .replicated_terminal_bindings_only =
                        replicated_terminal_bindings_only,
                });
            if (!installPreparedWeightStoreForPlan(*weight_mgr, config, decode_weight_plan, "[InferenceRunner] decode replicated dense"))
                return false;
            auto decode_frozen_weights = projectGraphExpertSourceBindings(weight_mgr->materialize(decode_weight_plan));
            if (!weight_mgr->prepareWeightsForDevice(
                    decode_frozen_weights,
                    device,
                    /*include_expert_jobs=*/false))
            {
                LOG_ERROR("[InferenceRunner] Replicated dense decode weight preparation failed for device "
                          << device.to_string());
                return false;
            }
            decode_replicated_dense_weights =
                std::make_unique<FrozenModelWeightSet>(std::move(decode_frozen_weights));
        }

        orchestrator->setFrozenWeightSet(
            std::make_unique<FrozenModelWeightSet>(std::move(frozen_weights)));
        if (decode_replicated_dense_weights)
            orchestrator->setDecodeReplicatedDenseWeightSet(std::move(decode_replicated_dense_weights));
        LOG_DEBUG("[InferenceRunner] Frozen weight bindings configured on orchestrator");

        // Phase 4-5: Populate prepared weight store from frozen bindings
        orchestrator->initializePreparedWeightStore(device);

        // Phase 9: Mark graph materialization complete — all weight bindings resolved
        // A scoped stage cannot close preparation for sibling stages that
        // share this manager. The pipeline owner seals the complete family.
        if (!pp_scope)
            weight_mgr->markGraphMaterializationComplete();

        return true;
    }

    // =========================================================================
    // Pipeline Parallelism Stage Runner Factory
    // =========================================================================

    std::unique_ptr<IInferenceRunner> createPPStageRunner(
        std::shared_ptr<ModelContext> model_ctx,
        DeviceId device,
        const FactoryPPStageConfig &pp_config,
        const InferenceRunnerConfig &config)
    {
        // Pipeline geometry is a scoped input to the ordinary factory, not a
        // second graph/weight policy implementation. This preserves expert
        // authority, cancellation, memory admission, and future runtime fields.
        auto scoped_config = config;
        scoped_config.pp_stage_config = pp_config;
        return createInferenceRunner(std::move(model_ctx), nullptr, device, scoped_config);
    }

    // =========================================================================
    // Testable Factory Function (Interface-Based)
    // =========================================================================

    std::unique_ptr<IInferenceRunner> createTestableInferenceRunner(
        std::shared_ptr<IModelContext> model_ctx,
        DeviceId device,
        const InferenceRunnerConfig &config,
        const TestableInferenceRunnerOverrides &test_overrides)
    {
        LOG_DEBUG("[InferenceRunner] createTestableInferenceRunner called");
        if (config.dspark_cpu)
            throw std::invalid_argument("DSpark CPU can only bind its original concrete continuation factory");

        if (!model_ctx)
        {
            LOG_ERROR("[InferenceRunner] model_ctx is null");
            return nullptr;
        }
        if (config.dspark_cuda)
        {
            // RankOrchestrator builds every tensor-parallel member here; a whole continuation uses createInferenceRunner().
            const auto concrete = std::dynamic_pointer_cast<ModelContext>(model_ctx);
            if (!concrete || config.dspark_cuda->members() < 2)
                throw std::invalid_argument("DeepSeek-V4 DSpark CUDA member requires its concrete model and tensor-parallel domain");
            requireDSparkCUDAContinuation(config, *concrete, device, 1);
        }

        if (test_overrides.test_graph_allocation_admission &&
            std::dynamic_pointer_cast<ModelContext>(model_ctx))
            throw std::invalid_argument("Concrete model cannot accept test graph allocation admission");

        // Injected TP contexts use this factory in production too. Reject an
        // invalid PP scope before schema, arena, or weight preparation here as
        // well as in the concrete factory; neither entrypoint owns a different
        // definition of the model's main-forward layer range.
        if (config.pp_stage_config)
            config.pp_stage_config->requireValidForModel(*model_ctx);

        // Injected participant factories are also production entrypoints. They
        // cannot synthesize a predictor after admission has priced no sidecar.
        if (retainsMTPGraphCapacity(config.mtp) &&
            (!config.pp_stage_config || config.pp_stage_config->has_lm_head))
        {
            auto loader = model_ctx->loader();
            if (!loader)
                throw std::invalid_argument("Retained MTP capacity requires a model source directory");
            (void)requireMTPWeightManifest(*loader,
                model_ctx->architecture(), model_ctx->totalBlockCount());
        }

        // Validate device
        if (!device.is_valid())
        {
            LOG_ERROR("[InferenceRunner] Invalid device " << device
                                                          << ". Use DeviceId::cpu() for CPU.");
            return nullptr;
        }
        LOG_DEBUG("[InferenceRunner] Using device " << device);

        std::string architecture = model_ctx->architecture();
        if (!SchemaFactoryRegistry::isSupported(architecture))
        {
            LOG_ERROR("[InferenceRunner] Unsupported architecture: " << architecture);
            return nullptr;
        }

        // Build GraphConfig via polymorphic builder
        auto config_builder = createGraphConfigBuilder(architecture);
        GraphConfig graph_config;
        config_builder->populateFromModelContext(*model_ctx, graph_config);
        graph_config.moe.routed_compute_policy = config.routed_expert_compute_policy;
        graph_config.moe.owner_order = config.routed_expert_owner_order;
        graph_config.moe.hot_expert_cache = config.moe_hot_expert_cache;
        graph_config.moe.routed_prefill_config = config.moe_routed_prefill;
        graph_config.moe.rebalance_config = effectiveMoERebalanceConfig(config);
        DomainTPContextMap owned_domain_tp_contexts;
        const auto overlay_runner_mpi_ctx = config.moe_expert_overlay_mpi_ctx;
        if (!applyMoEExpertOverlayConfigToGraph(
                *model_ctx,
                config,
                overlay_runner_mpi_ctx,
                graph_config,
                owned_domain_tp_contexts,
                "[InferenceRunner]"))
        {
            return nullptr;
        }
        graph_config.refreshMoEExecutionPolicy();
        LOG_DEBUG("[InferenceRunner] MoE semantic policy="
                  << describeMoEExecutionPolicy(graph_config.moe.execution_policy)
                  << " dense=" << denseParallelPolicyToString(graph_config.dense_parallel_policy)
                  << " routed=" << routedExpertComputePolicyToString(graph_config.moe.routed_compute_policy)
                  << " decode_assignment="
                  << routedExpertAssignmentPolicyToString(
                         graph_config.moe.routed_decode_assignment_policy)
                  << " prefill_assignment="
                  << routedExpertAssignmentPolicyToString(
                         graph_config.moe.routed_prefill_assignment_policy)
                  << " replicas=" << expertReplicaPolicyToString(graph_config.moe.expert_replica_policy));

        try
        {
            device = resolveMoEExpertOverlayExecutionDeviceForGraph(
                graph_config,
                overlay_runner_mpi_ctx,
                device,
                "[InferenceRunner] Testable");
        }
        catch (const std::exception &e)
        {
            LOG_ERROR("[InferenceRunner] Testable failed to resolve MoE overlay execution device: "
                      << e.what());
            return nullptr;
        }

        // Execution-specific settings
        graph_config.max_seq_len = config.max_seq_len;
        graph_config.paged_serving_state = config.packed_cpu_serving_kv != nullptr || (config.gpu_serving && (deepseek4::config(graph_config) || qwen4exp::config(graph_config)));
        graph_config.default_device = device;
        std::string graph_row_capacity_error;
        const auto graph_row_capacity = resolveMaximumGraphActivationRows(
            config,
            device,
            graph_row_capacity_error);
        if (!graph_row_capacity)
        {
            LOG_ERROR("[InferenceRunner] Testable invalid graph activation envelope for "
                      << device.to_string() << ": "
                      << graph_row_capacity_error);
            return nullptr;
        }
        graph_config.max_activation_rows = *graph_row_capacity;
        graph_config.ordinary_terminal_projection = config.ordinary_terminal_projection;
        (void)graph_config.ordinary_terminal_projection.resolve(
            config.batch_size, *graph_row_capacity);
        graph_config.max_request_count = std::max(1, config.batch_size);
        graph_config.activation_precision = config.activation_precision;
        if (deepseek4::config(graph_config))
            deepseek4::updateGraphExtension(graph_config, [&](deepseek4::DeepSeekV4GraphExtension &ext) {
                ext.routed_prefill_arithmetic = config.deepseek_v4_routed_prefill_arithmetic;
            });
        bindServingRows(graph_config, config, device);
        graph_config.fused_attention_backend = config.fused_attention_backend;
        // kv_cache_scale_k/v set by config builder — don't overwrite
        graph_config.kv_cache_precision = config.kv_cache_precision;
        graph_config.tp_allreduce_precision_override =
            config.tp_allreduce_precision_override;
        graph_config.prefix_cache = config.prefix_cache;
        graph_config.ngram_table_policy = config.ngram_table_policy;
        graph_config.ngram_lookup_schedule = config.ngram_lookup_schedule;
        graph_config.ngram_table_placement = config.ngram_table_placement;
        graph_config.retained_host_services = config.retained_host_services;
        if (qwen4exp::config(graph_config))
            qwen4exp::updateGraphExtension(graph_config, [&](qwen4exp::Qwen4ExpGraphExtension &ext) {
                ext.replicated_ple_cohort = config.ngram_replicated_ple_cohort;
            });
        graph_config.lm_head_shadow_screen_policy = config.lm_head_shadow_screen_policy;
        graph_config.mtp = config.mtp;
        graph_config.mtp_draft_diet = config.mtp_draft_diet;
        graph_config.cpu_serial_expert_storage = config.cpu_serial_expert_storage;

        // TurboQuant context for TQ4/TQ KV cache
        std::shared_ptr<TurboQuantContext> turboquant_ctx;
        if (config.kv_cache_precision == KVCachePrecision::TQ4 ||
            config.kv_cache_precision == KVCachePrecision::TQ)
        {
            turboquant_ctx = std::make_shared<TurboQuantContext>(graph_config.head_dim);
            graph_config.turboquant_ctx = turboquant_ctx.get();
        }

        // KV rotation for Q16_1 kurtosis reduction
        std::shared_ptr<ActivationRotation> kv_rotation;
        if (config.kv_cache_precision == KVCachePrecision::Q16_1 && debugEnv().kv_rotation)
        {
            kv_rotation = std::make_shared<ActivationRotation>(
                graph_config.head_dim, graph_config.head_dim, /*seed=*/42);
            graph_config.kv_rotation = kv_rotation.get();
        }

        // PP layer range for nested TP-in-PP (partial graph with layer offset)
        if (config.pp_stage_config.has_value())
        {
            graph_config.n_layers = config.pp_stage_config->layerCount();
            graph_config.pp_layer_offset = config.pp_stage_config->first_layer;
            if (graph_config.moe.num_experts > 0)
            {
                graph_config.moe.decode_histogram_token_boundary_layer =
                    graph_config.pp_layer_offset + graph_config.n_layers - 1;
            }
        }

        // Check for TP configuration (LOCAL or GLOBAL)
        ITPContext *tp_ctx = config.tp_ctx;
        ILocalTPContext *local_tp_ctx = tp_ctx && tp_ctx->isLocal()
                                            ? static_cast<ILocalTPContext *>(tp_ctx)
                                            : nullptr;
        IGlobalTPContext *injected_global_tp_ctx = (tp_ctx && !tp_ctx->isLocal())
                                                       ? dynamic_cast<IGlobalTPContext *>(tp_ctx)
                                                       : nullptr;
        const int tp_device_idx = config.tp_device_index;

        const auto prepared_owner=std::dynamic_pointer_cast<ModelContext>(model_ctx);
        const auto prepared_assignment=prepared_owner && prepared_owner->concreteWeightManager()
            ?prepared_owner->concreteWeightManager()->tensorParallelConfig():nullptr;
        const TensorParallelConfig *effective_tp_assignment =
            prepared_assignment ? prepared_assignment.get() : config.retained_tp_assignment.get();
        if (local_tp_ctx && local_tp_ctx->degree() > 1 && !graph_config.dense_tp_enabled)
        {
            if (!bindLocalTPContextWithoutDenseSharding(graph_config, local_tp_ctx, tp_device_idx))
            {
                return nullptr;
            }
        }
        else if (local_tp_ctx && local_tp_ctx->degree() > 1)
        {
            if (!applyLocalTPAssignment(graph_config, local_tp_ctx, tp_device_idx,effective_tp_assignment,
                    TPAssignmentConstruction::InitialDeclarationBeforeMaterialization,
                    mainTPPlacement(graph_config, config.moe_routed_expert_plan.get()),
                    *model_ctx))
            {
                return nullptr;
            }
        }
        else if (injected_global_tp_ctx && injected_global_tp_ctx->degree() > 1)
        {
            // Injected global TP context (from DomainCommunicatorRegistry or test)
            // — apply equal-split assignment without auto-creating a world context.
            if (!applyGlobalTPContextAssignment(graph_config, injected_global_tp_ctx, tp_device_idx,effective_tp_assignment))
            {
                return nullptr;
            }
        }
        else
        {
            // Single rank configuration (testable runner doesn't use MPI by default)
            if(config.pp_stage_config)
                bindSingletonPipelineDenseAssignment(graph_config);
            else
                setFullDimensions(graph_config);
        }
        if (!configureStaticMoEExpertRange(graph_config, config, device))
        {
            return nullptr;
        }

        installTPExecutorCancellation(graph_config, graph_config.tp_ctx, "[InferenceRunner] Testable");

        if (auto concrete_model_ctx = std::dynamic_pointer_cast<ModelContext>(model_ctx))
        {
            if (auto concrete_weight_mgr = concrete_model_ctx->concreteWeightManager())
            {
                configureWeightManagerForGraph(
                    *concrete_weight_mgr,
                    architecture,
                    graph_config,
                    graph_config.tp_config != nullptr);
            }
        }

        LOG_DEBUG("[InferenceRunner] TestableGraphConfig: "
                  << "vocab=" << graph_config.vocab_size
                  << ", d_model=" << graph_config.d_model
                  << ", n_layers=" << graph_config.n_layers
                  << ", n_heads=" << graph_config.n_heads
                  << ", n_kv_heads=" << graph_config.n_kv_heads
                  << ", d_ff=" << graph_config.d_ff);

        validateMoEDurableResidencyAuthorityForGraph(
            graph_config,
            local_tp_ctx,
            graph_config.tp_ctx);

        if (!initializeCpuExpertStorageCacheIfEnabled(device, config, model_ctx, graph_config))
        {
            return nullptr;
        }

        // Create Dependencies struct
        DeviceGraphOrchestrator::Dependencies deps;
        deps.model_ctx = model_ctx;
        if (qwen4exp::config(graph_config))
            qwen4exp::bindAdmittedQwenSparseAttentionProgram(graph_config, config.attention_participants);
        if(config.retained_host_services){
            const auto selected=config.retained_host_services->selectedForLookup(config.ngram_table_placement.get());
            if(!selected.empty())model_ctx->bindRetainedHostServices(config.retained_host_services,physicalMemoryAuthorityForModel(model_ctx),selected);
        }
        deps.graph_builder = GraphBuilderRegistry::create(architecture, graph_config, nullptr);
        deps.graph_builder->setModelContext(model_ctx);
        deps.turboquant_ctx = std::move(turboquant_ctx);
        deps.kv_rotation = std::move(kv_rotation);
        deps.domain_tp_contexts = std::move(owned_domain_tp_contexts);
        deps.reusable_execution_workspaces =
            config.reusable_execution_workspaces;
        deps.physical_memory_authority =
            physicalMemoryAuthorityForModel(model_ctx);
        if (test_overrides.test_graph_allocation_admission)
        {
            deps.physical_memory_authority =
                test_overrides.test_graph_allocation_admission(deps.graph_builder);
            if (!deps.physical_memory_authority)
                throw std::invalid_argument("Test graph allocation admission returned no authority");
        }
        if (config.pp_stage_config.has_value())
            deps.pp_stage_config = config.pp_stage_config.value();
        deps.gpu_serving = config.gpu_serving;
        deps.dspark_cuda = config.dspark_cuda;
        if (auto concrete_model_ctx = std::dynamic_pointer_cast<ModelContext>(model_ctx))
            deps.weight_manager = concrete_model_ctx->concreteWeightManager();
        // topology and collective_ctx left as nullptr for single-rank testing

        // RankOrchestrator also uses this interface-injected factory in
        // production. A concrete model must retain mandatory physical-memory
        // admission; only a mock context can use the isolated unit-test owner.
        auto orchestrator = std::dynamic_pointer_cast<ModelContext>(model_ctx)
            ? std::make_unique<DeviceGraphOrchestrator>(std::move(deps))
            : DeviceGraphOrchestrator::createForTest(std::move(deps));

        // Initialize graph cache
        orchestrator->initializeGraphCache(graph_config.n_layers);

        // Initialize inference state via schema-driven BufferArena path
        InferenceStateInitConfig init_config;
        init_config.activation_seq_len =
            config.activation_seq_len > 0
                ? config.activation_seq_len
                : resolveActivationBufferSeqLen(config.max_seq_len, device);

        if (!orchestrator->initializeInferenceStateFromArena(
                config.batch_size, config.max_seq_len, device, init_config))
        {
            LOG_ERROR("[InferenceRunner] Failed to initialize inference state (arena path)");
            return nullptr;
        }

        auto load_weight_for_runner = [model_ctx, device, tp_config = graph_config.tp_config, tp_rank = graph_config.local_rank](const std::string &name)
            -> std::shared_ptr<TensorBase>
        {
            if (tp_config)
            {
                auto weight_mgr = model_ctx->weightManager();
                auto concrete_mgr = std::dynamic_pointer_cast<WeightManager>(weight_mgr);
                if (concrete_mgr)
                {
                    try
                    {
                        const auto &assignment = tp_config->forRank(tp_rank);
                        return concrete_mgr->getShardedWeightForAssignment(name, device, assignment, /*layer_idx=*/-1);
                    }
                    catch (const std::out_of_range &)
                    {
                        LOG_TRACE("[InferenceRunner] Device " << device.to_string()
                                                              << " not in runner TensorParallelConfig, using standard loader for " << name);
                    }
                }
            }

            return model_ctx->getWeightForDevice(name, device);
        };

            // Configure weights: PP-aware vs full.
            // When pp_stage_config is present but model context is non-concrete (e.g. MockModelContext
            // in unit tests), skip PP weight materialization and fall through to the full model path.
        auto pp_concrete_ctx = config.pp_stage_config.has_value()
                                   ? std::dynamic_pointer_cast<ModelContext>(model_ctx)
                                   : nullptr;
        auto pp_concrete_mgr = pp_concrete_ctx ? pp_concrete_ctx->concreteWeightManager() : nullptr;
        if (config.pp_stage_config.has_value() && pp_concrete_ctx && pp_concrete_mgr)
        {
            const auto &pp_cfg = config.pp_stage_config.value();
            auto &concrete_model_ctx = pp_concrete_ctx;
            auto &concrete_weight_mgr = pp_concrete_mgr;

            concrete_weight_mgr->setWeightShardingConfig(
                SchemaFactoryRegistry::getWeightShardingConfig(architecture));

            auto schema_factory = SchemaFactoryRegistry::getFactory(architecture);
            auto validation = validateLayerWeights(
                *schema_factory,
                concrete_model_ctx->totalBlockCount(),
                [concrete_model_ctx](const std::string &name)
                { return concrete_model_ctx->hasTensor(name); },
                pp_cfg.first_layer,
                pp_cfg.last_layer);

            if (!validation.success)
            {
                LOG_ERROR("[InferenceRunner] " << validation.error_message());
                return nullptr;
            }

            if (pp_cfg.has_lm_head && !appendMTPWeightsIfRequested(
                                          config,
                                          *concrete_model_ctx,
                                          architecture,
                                          validation,
                                          "[InferenceRunner] PP stage"))
            {
                return nullptr;
            }
            else if (retainsMTPGraphCapacity(config.mtp) &&
                     !pp_cfg.has_lm_head)
            {
                LOG_DEBUG("[InferenceRunner] PP stage skips retained MTP sidecar weights because it is non-terminal");
            }

            const bool exclude_cpu_storage_routed =
                device.is_cpu() && graph_config.moe.cpu_expert_storage_cache != nullptr;
            auto weight_plan = buildSingleDeviceWeightPlan(
                *concrete_weight_mgr,
                *concrete_model_ctx,
                validation,
                device,
                graph_config.tp_config.get(),
                &pp_cfg,
                SingleDeviceWeightPlanOptions{
                    .include_terminal_mtp_embedding =
                        retainsMTPGraphCapacity(config.mtp) &&
                        pp_cfg.has_lm_head,
                    .tp_rank_override = graph_config.tp_config ? graph_config.local_rank : -1,
                    .replicate_routed_experts =
                        needsReplicatedRoutedExpertWeights(graph_config),
                    .exclude_cpu_storage_backed_routed_experts = exclude_cpu_storage_routed,
                    .cpu_expert_storage_cache = graph_config.moe.cpu_expert_storage_cache.get(),
                });
            weight_plan = includeGraphLocalOverlayParticipantWeights(
                std::move(weight_plan),
                *concrete_model_ctx,
                graph_config,
                device,
                config.prepared_weight_admission);
            if (!installPreparedWeightStoreForPlan(*concrete_weight_mgr, config, weight_plan, "[InferenceRunner] PP stage"))
                return nullptr;
            auto frozen_weights = projectGraphExpertSourceBindings(concrete_weight_mgr->materialize(weight_plan));
            auto weight_bindings = makeModelWeightBindings(frozen_weights, device, architecture);
            auto legacy_weights = toLegacyModelWeights(weight_bindings);

            if (pp_cfg.has_embedding && !legacy_weights.embedding_table)
            {
                LOG_ERROR("[InferenceRunner] Frozen PP stage has_embedding=true but embedding missing");
                return nullptr;
            }
            if (pp_cfg.has_lm_head &&
                (!hasRequiredTerminalInputWeights(graph_config, legacy_weights) || !legacy_weights.lm_head))
            {
                LOG_ERROR("[InferenceRunner] Frozen PP stage has_lm_head=true but terminal input or vocabulary head weights are missing");
                return nullptr;
            }

            // Nested TP-in-PP RankOrchestrators may have run broad device
            // finalization before this runner materialized its PP-stage frozen
            // bindings. Re-run the stage-filtered preparation here, after
            // materialization, so GPU pipeline handles are registered under the
            // graph binding ids instead of pipeline-local ids.
            // Routed banks belong to this stage's overlay admission, with
            // exact expert/projection ownership on each TP participant. The
            // generic path would pack full parents into PrimaryModelWeights
            // and duplicate both sibling experts and their physical ownership.
            const auto &overlay_runtime = graph_config.moe.expert_overlay_runtime_plan;
            const bool prepare_ok = concrete_weight_mgr->prepareWeightsForDevice(
                frozen_weights,
                device,
                /*include_expert_jobs=*/!overlay_runtime && !exclude_cpu_storage_routed);

            if (!prepare_ok)
            {
                LOG_ERROR("[InferenceRunner] PP stage weight preparation failed for device "
                          << device.to_string() << " layers [" << pp_cfg.first_layer << ", " << pp_cfg.last_layer << ")");
                return nullptr;
            }

            if (overlay_runtime &&
                !concrete_weight_mgr->prepareMoEExpertOverlayWeightsForGraph(
                    *overlay_runtime,
                    graphOverlayPreparationScope(*overlay_runtime, graph_config, device),
                    &frozen_weights,
                    graph_config.moe.expert_overlay_execution_plan.get(),
                    config.prepared_weight_admission,
                    graph_config.moe.expert_overlay_participant_residency
                        ?graph_config.moe.expert_overlay_participant_residency->projectionPreparation():nullptr))
            {
                LOG_ERROR("[InferenceRunner] PP stage expert overlay preparation failed for device "
                          << device.to_string() << " layers [" << pp_cfg.first_layer << ", " << pp_cfg.last_layer << ")");
                return nullptr;
            }

            std::unique_ptr<FrozenModelWeightSet> decode_replicated_dense_weights;
            const bool needs_mirrored_mtp_head =
                needsMirroredMTPHeadWeights(graph_config);
            const bool needs_replicated_mtp_sidecar =
                needsReplicatedMTPSidecarWeights(graph_config);
            if ((graph_config.dense_tp_decode_replicated ||
                 graph_config.dense_tp_decode_mirrored_embedding ||
                 needs_mirrored_mtp_head ||
                 needs_replicated_mtp_sidecar) &&
                graph_config.tp_config)
            {
                const bool replicated_terminal_lm_head_only =
                    needs_mirrored_mtp_head &&
                    !graph_config.dense_tp_decode_replicated &&
                    !graph_config.dense_tp_decode_mirrored_embedding &&
                    !needs_replicated_mtp_sidecar;
                const bool replicated_terminal_bindings_only =
                    needs_mirrored_mtp_head &&
                    !graph_config.dense_tp_decode_replicated &&
                    graph_config.dense_tp_decode_mirrored_embedding &&
                    !needs_replicated_mtp_sidecar;
                /*
                 * The decode-replicated dense sidecar is an alternate weight
                 * source for this runner, not a full-model escape hatch. In
                 * nested TP-in-PP it must obey the same PP stage ownership as
                 * the primary frozen set so terminal stages do not demand an
                 * embedding table they do not own, and non-terminal stages do
                 * not accidentally materialize LM-head bindings.
                 */
                auto decode_weight_plan = buildSingleDeviceWeightPlan(
                    *concrete_weight_mgr,
                    *concrete_model_ctx,
                    validation,
                    device,
                    graph_config.tp_config.get(),
                    &pp_cfg,
                    SingleDeviceWeightPlanOptions{
                        .physical_memory_owner =
                            PhysicalMemoryOwner::AdditionalModelWeights,
                        .include_terminal_mtp_embedding =
                            requiresTerminalMTPSidecarEmbedding(graph_config, &pp_cfg),
                        .tp_rank_override = graph_config.local_rank,
                        .bypass_tensor_parallel = true,
                        .dense_decode_replicated_subset = graph_config.dense_tp_decode_replicated,
                        .replicated_mtp_sidecar_subset =
                            needs_replicated_mtp_sidecar &&
                            !graph_config.dense_tp_decode_replicated,
                        .mtp_routed_expert_weight_authority =
                            mtpRoutedExpertWeightAuthority(graph_config),
                        .include_replicated_embedding =
                            graph_config.dense_tp_decode_replicated ||
                            graph_config.dense_tp_decode_mirrored_embedding,
                        .include_replicated_terminal_head =
                            graph_config.dense_tp_decode_replicated ||
                            needs_mirrored_mtp_head,
                        .dense_decode_mirrored_embedding_only =
                            graph_config.dense_tp_decode_mirrored_embedding &&
                            !graph_config.dense_tp_decode_replicated &&
                            !needs_mirrored_mtp_head &&
                            !needs_replicated_mtp_sidecar,
                        .replicated_terminal_lm_head_only =
                            replicated_terminal_lm_head_only,
                        .replicated_terminal_bindings_only =
                            replicated_terminal_bindings_only,
                    });
                if (!installPreparedWeightStoreForPlan(
                        *concrete_weight_mgr,
                        config,
                        decode_weight_plan,
                        "[InferenceRunner] PP stage decode replicated dense"))
                {
                    return nullptr;
                }

                auto decode_frozen_weights = projectGraphExpertSourceBindings(concrete_weight_mgr->materialize(decode_weight_plan));
                if (!concrete_weight_mgr->prepareWeightsForDevice(
                        decode_frozen_weights,
                        device,
                        /*include_expert_jobs=*/false))
                {
                    LOG_ERROR("[InferenceRunner] PP stage replicated dense decode weight preparation failed for device "
                              << device.to_string()
                              << " layers [" << pp_cfg.first_layer << ", " << pp_cfg.last_layer << ")");
                    return nullptr;
                }
                decode_replicated_dense_weights =
                    std::make_unique<FrozenModelWeightSet>(std::move(decode_frozen_weights));
            }

            orchestrator->setFrozenWeightSet(
                std::make_unique<FrozenModelWeightSet>(std::move(frozen_weights)));
            if (decode_replicated_dense_weights)
                orchestrator->setDecodeReplicatedDenseWeightSet(std::move(decode_replicated_dense_weights));
            orchestrator->initializePreparedWeightStore(device);
        }
        else
        {
            if (config.pp_stage_config.has_value())
            {
                // pp_stage_config is set but model context is non-concrete (e.g. MockModelContext):
                // skip PP weight filtering and use the interface/mock weight provider.
                LOG_DEBUG("[InferenceRunner] pp_stage_config present but non-concrete model ctx; "
                          "using interface weight path (test/mock)");
            }
            bool configured_from_frozen = false;
            auto concrete_model_ctx =
                std::dynamic_pointer_cast<ModelContext>(model_ctx);
            auto concrete_weight_mgr = concrete_model_ctx
                                           ? concrete_model_ctx->concreteWeightManager()
                                           : nullptr;
            if (concrete_model_ctx && concrete_weight_mgr)
            {
                /*
                 * A concrete production model always materializes one frozen
                 * weight authority, independently of dense tensor sharding.
                 * Replicated-dense ExpertOverlay graphs deliberately retain a
                 * LocalTP context for sparse publication while clearing
                 * tp_config.  Using tp_config as the gate here sent those
                 * graphs through the legacy pointer-derived setWeights() path
                 * after preparation, assigning new binding ids to already
                 * prepared handles.  The graph then named a different source
                 * tensor than PreparedWeightStore.  A null TP config simply
                 * asks buildSingleDeviceWeightPlan() for full dense tensors;
                 * it never means that a concrete model may abandon its frozen
                 * ownership contract.
                 */
                auto schema_factory = SchemaFactoryRegistry::getFactory(architecture);
                auto validation = validateLayerWeights(
                    *schema_factory,
                    graph_config.n_layers > 0
                        ? graph_config.n_layers
                        : concrete_model_ctx->totalBlockCount(),
                    [concrete_model_ctx](const std::string &name)
                    { return concrete_model_ctx->hasTensor(name); });

                if (!validation.success)
                {
                    LOG_ERROR("[InferenceRunner] " << validation.error_message());
                    return nullptr;
                }

                if (!appendMTPWeightsIfRequested(
                        config,
                        *concrete_model_ctx,
                        architecture,
                        validation,
                        "[InferenceRunner] LocalTP"))
                {
                    return nullptr;
                }

                const bool exclude_cpu_storage_routed =
                    device.is_cpu() && graph_config.moe.cpu_expert_storage_cache != nullptr;
                auto weight_plan = buildSingleDeviceWeightPlan(
                    *concrete_weight_mgr,
                    *concrete_model_ctx,
                    validation,
                    device,
                    graph_config.tp_config.get(),
                    nullptr,
                    SingleDeviceWeightPlanOptions{
                        .tp_rank_override = graph_config.tp_config ? graph_config.local_rank : -1,
                        .replicate_routed_experts =
                            needsReplicatedRoutedExpertWeights(graph_config),
                        .exclude_cpu_storage_backed_routed_experts = exclude_cpu_storage_routed,
                        .cpu_expert_storage_cache = graph_config.moe.cpu_expert_storage_cache.get(),
                    });
                weight_plan = includeGraphLocalOverlayParticipantWeights(
                    std::move(weight_plan),
                    *concrete_model_ctx,
                    graph_config,
                    device,
                    config.prepared_weight_admission);
                if (!installPreparedWeightStoreForPlan(*concrete_weight_mgr, config, weight_plan, "[InferenceRunner] LocalTP"))
                    return nullptr;
                auto frozen_weights = projectGraphExpertSourceBindings(concrete_weight_mgr->materialize(weight_plan));
                auto weight_bindings = makeModelWeightBindings(frozen_weights, device, architecture);
                auto legacy_weights = toLegacyModelWeights(weight_bindings);

                if (!legacy_weights.embedding_table ||
                    !hasRequiredTerminalInputWeights(graph_config, legacy_weights) || !legacy_weights.lm_head)
                {
                    LOG_ERROR("[InferenceRunner] Missing global weights from materialized LocalTP bindings");
                    return nullptr;
                }

                    // LocalTP dense weights are tensor-sharded through the
                    // weight plan, but ordinary MoE routed experts still need
                    // resident per-device GEMM engines before the graph is
                    // materialized. ExpertOverlay has its own filtered
                    // placement-plan preparation path below, so keep that path
                    // separate and prepare full local expert jobs only for
                    // non-overlay MoE LocalTP.
                    const bool include_local_tp_expert_jobs =
                        graph_config.moe.num_experts > 0 &&
                        !graph_config.moe.expert_overlay_runtime_plan &&
                        !exclude_cpu_storage_routed;
                    if (!concrete_weight_mgr->prepareWeightsForDevice(
                            frozen_weights,
                            device,
                            include_local_tp_expert_jobs))
                    {
                        LOG_ERROR("[InferenceRunner] LocalTP binding-driven weight preparation failed for device "
                                  << device.to_string());
                        return nullptr;
                    }

                    if (graph_config.moe.expert_overlay_runtime_plan)
                    {
                        const auto *execution_plan = graph_config.moe.expert_overlay_execution_plan.get();
                        if (!concrete_weight_mgr->prepareMoEExpertOverlayWeightsForGraph(
                                *graph_config.moe.expert_overlay_runtime_plan,
                                graphOverlayPreparationScope(*graph_config.moe.expert_overlay_runtime_plan, graph_config, device),
                                &frozen_weights,
                                execution_plan,
                                config.prepared_weight_admission,
                                graph_config.moe.expert_overlay_participant_residency
                                    ? graph_config.moe.expert_overlay_participant_residency->projectionPreparation() : nullptr))
                        {
                            LOG_ERROR("[InferenceRunner] LocalTP failed to prepare MoE expert overlay weights for device "
                                      << device.to_string());
                            return nullptr;
                        }
                    }

                    if (config.moe_overlay_cpu_preparation)
                    {
                        if (!graph_config.moe.expert_overlay_runtime_plan)
                        {
                            throw std::logic_error(
                                "LocalTP CPU expert preparation dependency lacks an ExpertOverlay runtime plan");
                        }
                        // Own-GPU preparation may overlap on all children. A
                        // dependent graph now joins the root's completed CPU
                        // registry before any stage resolves CPU engines.
                        config.moe_overlay_cpu_preparation->afterLocalPreparation();
                    }

                    std::unique_ptr<FrozenModelWeightSet> decode_replicated_dense_weights;
                    const bool needs_mirrored_mtp_head =
                        needsMirroredMTPHeadWeights(graph_config);
                    const bool needs_replicated_mtp_sidecar =
                        needsReplicatedMTPSidecarWeights(graph_config);
                    if ((graph_config.dense_tp_decode_replicated ||
                         graph_config.dense_tp_decode_mirrored_embedding ||
                         needs_mirrored_mtp_head ||
                         needs_replicated_mtp_sidecar) &&
                        graph_config.tp_config)
                    {
                        // A DeepSeek-V4 drafter reads the target's whole vocabulary tables on every member.
                        const bool drafter_tables = static_cast<bool>(config.dspark_cuda);
                        if (drafter_tables && !needs_mirrored_mtp_head && !graph_config.dense_tp_decode_replicated)
                            throw std::invalid_argument("DeepSeek-V4 speculation requires the mirrored full-vocabulary head on every member");
                        const bool replicated_terminal_lm_head_only =
                            needs_mirrored_mtp_head &&
                            !graph_config.dense_tp_decode_replicated &&
                            !graph_config.dense_tp_decode_mirrored_embedding &&
                            !needs_replicated_mtp_sidecar && !drafter_tables;
                        const bool replicated_terminal_bindings_only =
                            needs_mirrored_mtp_head &&
                            !graph_config.dense_tp_decode_replicated &&
                            (graph_config.dense_tp_decode_mirrored_embedding || drafter_tables) &&
                            !needs_replicated_mtp_sidecar;
                        const FactoryPPStageConfig *decode_pp_config =
                            config.pp_stage_config.has_value()
                                ? &config.pp_stage_config.value()
                                : nullptr;
                        auto decode_weight_plan = buildSingleDeviceWeightPlan(
                            *concrete_weight_mgr,
                            *concrete_model_ctx,
                            validation,
                            device,
                            graph_config.tp_config.get(),
                            decode_pp_config,
                            SingleDeviceWeightPlanOptions{
                                .physical_memory_owner =
                                    PhysicalMemoryOwner::AdditionalModelWeights,
                                .include_terminal_mtp_embedding =
                                    requiresTerminalMTPSidecarEmbedding(graph_config, decode_pp_config),
                                .tp_rank_override = graph_config.local_rank,
                                .bypass_tensor_parallel = true,
                                .dense_decode_replicated_subset = graph_config.dense_tp_decode_replicated,
                                .replicated_mtp_sidecar_subset =
                                    needs_replicated_mtp_sidecar &&
                                    !graph_config.dense_tp_decode_replicated,
                                .mtp_routed_expert_weight_authority =
                                    mtpRoutedExpertWeightAuthority(graph_config),
                                .include_replicated_embedding =
                                    graph_config.dense_tp_decode_replicated ||
                                    graph_config.dense_tp_decode_mirrored_embedding || drafter_tables,
                                .include_replicated_terminal_head =
                                    graph_config.dense_tp_decode_replicated ||
                                    needs_mirrored_mtp_head,
                                .dense_decode_mirrored_embedding_only =
                                    graph_config.dense_tp_decode_mirrored_embedding &&
                                    !graph_config.dense_tp_decode_replicated &&
                                    !needs_mirrored_mtp_head &&
                                    !needs_replicated_mtp_sidecar,
                                .replicated_terminal_lm_head_only =
                                    replicated_terminal_lm_head_only,
                                .replicated_terminal_bindings_only =
                                    replicated_terminal_bindings_only,
                            });
                        if (!installPreparedWeightStoreForPlan(
                                *concrete_weight_mgr,
                                config,
                                decode_weight_plan,
                                "[InferenceRunner] LocalTP decode replicated dense"))
                        {
                            return nullptr;
                        }

                        auto decode_frozen_weights = projectGraphExpertSourceBindings(concrete_weight_mgr->materialize(decode_weight_plan));
                        if (!concrete_weight_mgr->prepareWeightsForDevice(
                                decode_frozen_weights,
                                device,
                                /*include_expert_jobs=*/false))
                        {
                            LOG_ERROR("[InferenceRunner] LocalTP replicated dense decode weight preparation failed for device "
                                      << device.to_string());
                            return nullptr;
                        }
                        decode_replicated_dense_weights =
                            std::make_unique<FrozenModelWeightSet>(std::move(decode_frozen_weights));
                    }

                    orchestrator->setFrozenWeightSet(
                        std::make_unique<FrozenModelWeightSet>(std::move(frozen_weights)));
                    if (decode_replicated_dense_weights)
                        orchestrator->setDecodeReplicatedDenseWeightSet(std::move(decode_replicated_dense_weights));
                    orchestrator->initializePreparedWeightStore(device);
                    configured_from_frozen = true;
            }

            if (!configured_from_frozen)
            {
                if (config.prepared_weight_store)
                {
                    if (auto concrete_model_ctx = std::dynamic_pointer_cast<ModelContext>(model_ctx))
                    {
                        if (auto concrete_weight_mgr = concrete_model_ctx->concreteWeightManager())
                        {
                            concrete_weight_mgr->setPreparedWeightStore(config.prepared_weight_store);
                        }
                    }
                }

                // Full model: load all global weights
                auto weights = config_builder->buildWeights(load_weight_for_runner);

                if (!weights.embedding_table ||
                    !hasRequiredTerminalInputWeights(graph_config, weights) || !weights.lm_head)
                {
                    LOG_ERROR("[InferenceRunner] Missing global weights from IModelContext");
                    return nullptr;
                }

                orchestrator->setWeights(weights);
                auto concrete_model_ctx = std::dynamic_pointer_cast<ModelContext>(model_ctx);
                auto concrete_weight_mgr = concrete_model_ctx ? concrete_model_ctx->concreteWeightManager() : nullptr;
                if (concrete_weight_mgr && orchestrator->frozenWeightSet())
                {
                    const bool include_expert_jobs = !graph_config.moe.expert_overlay_runtime_plan;
                    if (!concrete_weight_mgr->prepareWeightsForDevice(
                            *orchestrator->frozenWeightSet(),
                            device,
                            include_expert_jobs))
                    {
                        LOG_ERROR("[InferenceRunner] Full-weight binding-driven weight preparation failed for device "
                                  << device.to_string());
                        return nullptr;
                    }
                }
                if (graph_config.moe.expert_overlay_runtime_plan)
                {
                    if (concrete_weight_mgr)
                    {
                        const auto *execution_plan = graph_config.moe.expert_overlay_execution_plan.get();
                        if (!concrete_weight_mgr->prepareMoEExpertOverlayWeightsForGraph(
                                *graph_config.moe.expert_overlay_runtime_plan,
                                graphOverlayPreparationScope(*graph_config.moe.expert_overlay_runtime_plan, graph_config, device),
                                orchestrator->frozenWeightSet(),
                                execution_plan,
                                config.prepared_weight_admission,
                                graph_config.moe.expert_overlay_participant_residency
                                    ? graph_config.moe.expert_overlay_participant_residency->projectionPreparation() : nullptr))
                        {
                            LOG_ERROR("[InferenceRunner] Full-weight path failed to prepare MoE expert overlay weights for device "
                                      << device.to_string());
                            return nullptr;
                        }
                    }
                }
                orchestrator->initializePreparedWeightStore(device);
            }
        }

        // All local weight work, including the authored CPU preparation join,
        // precedes this cold graph boundary. Later lazy families only borrow
        // the sealed source declaration; they must not re-admit bootstrap banks.
        const bool original_cpu_joint_stage = config.pp_stage_config && device.is_cpu() &&
            config.moe_expert_overlay_cpu_joint_context;
        if (original_cpu_joint_stage)
        {
            const auto &original = config.moe_expert_overlay_cpu_joint_context;
            const auto *native = dynamic_cast<const GlobalTPContext *>(original.get());
            if (!config.moe_overlay_cpu_preparation || !native ||
                !native->authenticatesOriginalCPUExpertBorrow(original) ||
                !graph_config.moe.expert_overlay_participant_residency)
                throw std::logic_error("CPU pipeline source preparation lost its original publication/native owner");
            // All local stage weights are now complete. Publish this actual
            // process-owned bank before admitting its original CPU graph source;
            // remote members prepare their own banks under the original domain.
            config.moe_overlay_cpu_preparation->afterLocalPreparation();
        }
        if (const auto &residency = graph_config.moe.expert_overlay_participant_residency;
            residency && (!config.pp_stage_config || original_cpu_joint_stage ||
                (device.is_gpu() && graph_config.moe.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded)))
        {
            std::string error;
            const auto runtime = graph_config.moe.expert_overlay_runtime_plan;
            if (!runtime)
                throw std::logic_error("Original joint cold graph admission requires its preparation runtime");
            if (!admitGraphLocalJointSources(*residency,
                    std::dynamic_pointer_cast<ModelContext>(model_ctx), *runtime,
                    graphOverlayPreparationScope(*runtime, graph_config, device), &error))
                throw std::runtime_error("Original CPU/GPU joint cold graph admission failed: " + error);
        }

        prepareParticipantImmutableRowTable(model_ctx, graph_config);

        if (config.dspark_cuda) orchestrator->prepareDSparkCUDAProgram();
        if (!materializeIndependentFactoryGraphFamily(
                *orchestrator, config, graph_config, architecture))
            return nullptr;

        LOG_DEBUG("[InferenceRunner] Testable DeviceGraphOrchestrator created successfully");

        return orchestrator;
    }

    // =========================================================================
    // Multi-Device Orchestrator Factory Functions
    // =========================================================================

    std::unique_ptr<IRankOrchestrator> createRankOrchestrator(
        std::shared_ptr<IModelContext> model_ctx,
        std::unique_ptr<ILocalTPContext> tp_ctx,
        const RankOrchestrator::Config &config)
    {
        if (config.test_runner_overrides.test_graph_allocation_admission &&
            std::dynamic_pointer_cast<ModelContext>(model_ctx))
            throw std::invalid_argument("Concrete rank model cannot accept test graph allocation admission");

        if (!model_ctx)
        {
            LOG_ERROR("[InferenceRunner] model_ctx is null for createRankOrchestrator");
            return nullptr;
        }

        if (!tp_ctx)
        {
            LOG_ERROR("[InferenceRunner] tp_ctx is null for createRankOrchestrator");
            return nullptr;
        }

        if (!config.validate())
        {
            LOG_ERROR("[InferenceRunner] Invalid RankOrchestrator config");
            return nullptr;
        }

        LOG_DEBUG("[InferenceRunner] Creating RankOrchestrator with "
                  << config.devices.size() << " devices, backend="
                  << static_cast<int>(config.backend));

        try
        {
            return std::make_unique<RankOrchestrator>(
                model_ctx, config, std::move(tp_ctx));
        }
        catch (const std::exception &e)
        {
            LOG_ERROR("[InferenceRunner] Failed to create RankOrchestrator: " << e.what());
            return nullptr;
        }
    }

    std::unique_ptr<IRankOrchestrator> createTestableRankOrchestrator(
        std::shared_ptr<IModelContext> model_ctx,
        std::vector<std::unique_ptr<IInferenceRunner>> device_runners,
        std::unique_ptr<ILocalTPContext> tp_ctx,
        const RankOrchestrator::Config &config)
    {
        if (!model_ctx)
        {
            LOG_ERROR("[InferenceRunner] model_ctx is null for createTestableRankOrchestrator");
            return nullptr;
        }

        if (device_runners.empty())
        {
            LOG_ERROR("[InferenceRunner] device_runners is empty");
            return nullptr;
        }

        LOG_DEBUG("[InferenceRunner] Creating testable RankOrchestrator with "
                  << device_runners.size() << " injected runners");

        try
        {
            return RankOrchestrator::createForTest(
                model_ctx, std::move(device_runners), std::move(tp_ctx), config);
        }
        catch (const std::exception &e)
        {
            LOG_ERROR("[InferenceRunner] Failed to create testable RankOrchestrator: " << e.what());
            return nullptr;
        }
    }

} // namespace llaminar2
