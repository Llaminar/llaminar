/**
 * @file Qwen4ExpParityTestBase.h
 * @brief Exact Flash Next model binding and native row-storage path evidence.
 *
 * The canonical production campaign owns runner setup, complete checkpoint
 * CSVs, prefix restoration, capture certification, and expert movement. This
 * specialization supplies only the independent model schema/reference and
 * verifies authority-authored native row extents for the selected hosted or
 * fixed-head native cell. Missing terminal evidence never becomes zero traffic.
 * An explicit frozen-history descriptor may project only prompt/token/reference
 * fields before admission, retaining the canonical topology, prefix/path policy,
 * all48 numerical stages and every original CSV writer. History publication
 * follows the original artifact-directory reset and precedes model admission.
 * Noncertifying observation shards retain the original history and complete
 * reference inventory before selecting bounded diagnostic snapshot storage.
 */
#pragma once
#include "utils/ScopedMoEParityCoordinatedSession.h"
#include "app/RuntimeInitPhase.h"
#include "utils/MPIContext.h"
#include "execution/runner/IOrchestrationRunnerFactory.h"
#include "Qwen4ExpCPUJointSocketEvidence.h"
#include "../ModelParityRuntimeExport.h"
#include "Qwen4ExpCrossRankPipelineCases.h"
#include "config/OrchestrationConfigParser.h"
#include "tools/ModelKLDQFNOwner.h"
#include "Qwen4ExpProductionParityCases.h"
#include "Qwen4ExpSourceAdmission.h"
#include "Qwen4ExpPrefillAcceptance.h"
#include "Qwen4ExpMTPExpertReference.h"
#include "Qwen4ExpLookupRecordEvidence.h"
#include "Qwen4ExpGPUAdaptiveLookupEvidence.h"
#include "Qwen4ExpLocalHotTerminalEvidence.h"
#include "Qwen4ExpOrdinaryGenerationWorkload.h"
#include "Qwen4ExpGDNProjectionEvidence.h"
#include "loaders/AdaptiveImmutableLookupGeometry.h"
#include "execution/qwen4exp/ImmutableLookupExecutionBoundary.h"
#include "execution/qwen4exp/FixedHeadPipelineTerminalEvidence.h"
#include "../ConfigDrivenParityTestBase.h"
#include "models/qwen4exp/Qwen4ExpSchema.h"
#include "loaders/ImmutableRowTable.h"
#include "loaders/ResidentImmutableRowTable.h"
#include <array>
#include <limits>

namespace llaminar2::test::parity::qwen4exp
{
/** @return Concrete execution-tier label, never inferred from the requested preference. */
inline const char *ngramStorageLabel(ImmutableRowStorage storage)
{
    switch(storage)
    {
    case ImmutableRowStorage::RAM: return "ram";
    case ImmutableRowStorage::MemoryMapped: return "mmap";
    case ImmutableRowStorage::VRAM: return "vram";
    }
    throw std::invalid_argument("Unknown concrete ngram storage in parity evidence");
}
/** @return Whether a concrete admission honors this lossless user preference. */
inline bool ngramStorageHonors(ImmutableRowStoragePreference requested, ImmutableRowStorage actual)
{
    switch(requested)
    {
    case ImmutableRowStoragePreference::Automatic: return true;
    case ImmutableRowStoragePreference::RAM: return actual==ImmutableRowStorage::RAM;
    case ImmutableRowStoragePreference::MemoryMapped: return actual==ImmutableRowStorage::MemoryMapped;
    case ImmutableRowStoragePreference::VRAM: return actual==ImmutableRowStorage::VRAM;
    case ImmutableRowStoragePreference::HostAdaptiveRAMSSD:
    case ImmutableRowStoragePreference::AdaptiveVRAMRAMSSD:
        throw std::invalid_argument("Adaptive parity evidence requires the resolved layout, not a whole concrete tier");
    }
    throw std::invalid_argument("Unknown requested ngram storage in parity evidence");
}
/** @brief Bind Flash Next without substituting an ordinary Qwen graph. */
template<class Derived>
class Qwen4ExpConfigDrivenParityTest : public qwen2::ConfigDrivenParityTest<Derived>
{
protected:
    using Base = qwen2::ConfigDrivenParityTest<Derived>;
    std::shared_ptr<IMPIContext> original_pipeline_mpi_; ///< Original process MPI retained across base fixture setup.
    /** @return Whether this case is a real cross-rank GPU pipeline surface. */
    bool isCrossRankGPUPipelineSurface() const
    {
        const auto& topology=static_cast<const Derived*>(this)->modelParityCase().topology;
        return topology.kind==ModelParityTopologyKind::NodePipelineParallel &&
            std::all_of(topology.participants.begin(),topology.participants.end(),
                [](const auto& participant){return participant.address.device_type!=DeviceType::CPU;});
    }
    /** @return Actual original local primary GPU, never the head rank's GPU. */
    DeviceId originalPipelineDevice() const
    {
        int rank=-1;
        if(MPI_Comm_rank(MPI_COMM_WORLD,&rank)!=MPI_SUCCESS)
            throw std::runtime_error("QFN pipeline lost original MPI rank");
        const auto& participants=static_cast<const Derived*>(this)->modelParityCase().topology.participants;
        const auto local=std::find_if(participants.begin(),participants.end(),
            [&](const auto& participant){return participant.world_rank==rank;});
        if(local==participants.end())throw std::invalid_argument("QFN pipeline original rank owns no participant");
        return {local->address.device_type,local->address.device_ordinal};
    }
    /** @return Existing short reuse input unless a source-owned ordinary fixture declares sustained work. */
    virtual Qwen4ExpNativeGenerationRequest qwen4ExpLookupReuseRequest() const
    {
        return {std::vector<int32_t>(Base::config_.token_ids.begin(),Base::config_.token_ids.end()),
            Base::productionParitySamplingParams(),2,2};
    }

    /** @brief Retain the original published MPI inventory for the exact CPU socket domain. */
    void SetUp() override
    {
        if(isCrossRankGPUPipelineSurface()) {
            int rank=-1,world_size=0;
            ASSERT_EQ(MPI_Comm_rank(MPI_COMM_WORLD,&rank),MPI_SUCCESS);
            ASSERT_EQ(MPI_Comm_size(MPI_COMM_WORLD,&world_size),MPI_SUCCESS);
            const auto& cell=static_cast<const Derived*>(this)->modelParityCase();
            ASSERT_EQ(world_size,cell.topology.mpi_ranks);
            const auto startup=cell.makeOrchestrationConfig(cell.model.model_path,rank);
            publishOrchestrationStartupPolicy(startup);
            if(!DeviceManager::instance().hardware())
                ASSERT_NO_THROW(RuntimeInitPhase::initializeDiscoveryRuntime(startup,rank,world_size));
            original_pipeline_mpi_=MPIContextFactory::global();
            ASSERT_TRUE(original_pipeline_mpi_);
            const auto inventory=original_pipeline_mpi_->clusterInventory();
            ASSERT_TRUE(inventory);
            ASSERT_NO_THROW(requireQwen4ExpCrossRankPipelineOwners(cell,*inventory));
        }
        if(isCPUJointNumericalSurface()) {
            // Inventory gathering may initialize a CPU-socket-filtered device
            // view. Publish the ordinary frontend's explicit-overlay startup
            // first: GPU visibility is host-wide, CPU allocation/affinity stays
            // on this rank's original socket even when its GPU is on another.
            int rank=-1, world_size=0;
            ASSERT_EQ(MPI_Comm_rank(MPI_COMM_WORLD,&rank),MPI_SUCCESS);
            ASSERT_EQ(MPI_Comm_size(MPI_COMM_WORLD,&world_size),MPI_SUCCESS);
            const auto& cell=static_cast<const Derived*>(this)->modelParityCase();
            ASSERT_EQ(world_size,cell.topology.mpi_ranks);
            const auto startup=cell.makeOrchestrationConfig(cell.model.model_path,rank);
            publishOrchestrationStartupPolicy(startup);
            auto& devices=DeviceManager::instance();
            if(!devices.hardware())
                ASSERT_NO_THROW(RuntimeInitPhase::initializeDiscoveryRuntime(startup,rank,world_size));
            ASSERT_FALSE(RuntimeInitPhase::requiresHostWideAcceleratorVisibility(startup,rank) &&
                         devices.local_numa_node()>=0)
                << "CPU joint parity requires its original host-wide accelerator startup view before MPI inventory";
            Base::mpi_ctx_=MPIContextFactory::global();
            ASSERT_TRUE(Base::mpi_ctx_);
            const auto inventory=Base::mpi_ctx_->clusterInventory();ASSERT_TRUE(inventory);
            ASSERT_NO_THROW(requireOriginalCPUJointSocketRanks(
                static_cast<const Derived*>(this)->modelParityCase(),*inventory));
        }
        Base::SetUp();
    }

    /** @return The same original published MPI owner, without constructing another discovery context. */
    std::shared_ptr<IMPIContext> freshParityMPIContext() const override
    {
        if(isCrossRankGPUPipelineSurface()) {
            if(!original_pipeline_mpi_)throw std::invalid_argument("QFN pipeline lost original MPI owner");
            return original_pipeline_mpi_;
        }
        if(!isCPUJointNumericalSurface())return {};
        if(!Base::mpi_ctx_)throw std::invalid_argument("CPU joint numerical factory lost original MPI owner");
        return Base::mpi_ctx_;
    }

    /** @return Participant-local backend for base fixture setup; follower never claims the continuation GPU. */
    DeviceId getDevice() override
    {
        if(isCrossRankGPUPipelineSurface())return originalPipelineDevice();
        return isCPUJointNumericalSurface()?getDeviceForRank():Base::getDevice();
    }

    /** @return The original rank's actual continuation or CPU-only follower backend. */
    DeviceId getDeviceForRank() override
    {
        if(isCrossRankGPUPipelineSurface())return originalPipelineDevice();
        if(!isCPUJointNumericalSurface())return Base::getDeviceForRank();
        const auto& cell=static_cast<const Derived*>(this)->modelParityCase();
        const auto& plan=*cell.topology.expert_overlay_plan;
        const auto domain=std::find_if(plan.domains.begin(),plan.domains.end(),
            [&](const auto& value){return value.name==plan.continuation_domain;});
        if(domain==plan.domains.end() || !Base::mpi_ctx_)
            throw std::invalid_argument("CPU joint numerical fixture lost original rank/domain");
        const auto rank=Base::mpi_ctx_->rank();
        if(rank==domain->owner_rank)return domain->participants.front().toLocalDeviceId();
        const auto members=qwen4ExpCPUJointSocketMembers(cell);
        const auto member=std::find_if(members.begin(),members.end(),
            [&](const auto& value){return value.world_rank==rank;});
        if(member==members.end())throw std::invalid_argument("CPU joint numerical follower is not an original member");
        return member->address.toLocalDeviceId();
    }

    /**
     * @brief Preserve the typed observed pipeline's public serving capacity for parity setup.
     * @return Its original public cap for exact graph admission and snapshot pricing.
     */
    std::optional<int> productionParityRetainedPrefillCap() const override
    {
        const auto &cell = static_cast<const Derived *>(this)->modelParityCase();
        if (!cell.topology.observed_native_pipeline || !cell.ngram_table_policy ||
            !cell.ngram_table_policy->isFixedHeadSharded())
            return std::nullopt;
        const auto config = modelParityServerConfiguration(cell);
        accuracy::requireQFN(isObservedFixedNativePipeline(config),
                             "QFN parity lost its bound fixed native pipeline configuration");
        return config.prefill_max_bucket_size.value_or(kDefaultPrefillGraphMaxBucketSize);
    }

    /**
     * @brief Apply only an explicit exact-cell frozen history before base admission.
     * @throws std::invalid_argument For foreign source/cell, invalid diagnostic
     *         depth, LM-only reference, missing stages or mismatched teachers.
     *
     * The canonical case still owns topology, arithmetic, every threshold and
     * the full stage list. Throwing here aborts SetUp before ParityTestBase can
     * admit a model or regenerate a different greedy trajectory implicitly.
     */
    void applyModelOverrides() override
    {
        Base::applyModelOverrides();
        const auto *info = ::testing::UnitTest::GetInstance()->current_test_info();
        const std::string cell = info ? std::string(info->test_suite_name()) + "." + info->name() : std::string{};
        auto replay = FrozenParityHistoryReplay::fromDriver(cell);
        if (!replay) return;
        // Read the same setup selectors that base SetUp will reload before
        // runner admission; no arithmetic environment or policy is changed.
        mutableDebugEnv().reload();
        const auto &original = static_cast<const Derived *>(this)->modelParityCase();
        accuracy::requireQFN(original.model.transformer_layers == 48 &&
                             Base::config_.mtp_expectation == ParityMTPExpectation::Disabled,
                             "Frozen history replay requires the original QFN main48 MTP-off cell");
        if (original.topology.observed_native_pipeline)
        {
            const auto canonical = modelParityServerConfiguration(original);
            const auto *selected = dynamic_cast<const MPIContext *>(Base::mpi_ctx_.get());
            const auto *membership = selected ? selected->executionMembership() : nullptr;
            const auto *discovery = selected ? selected->originalDiscoveryContext() : nullptr;
            accuracy::requireQFN(isObservedFixedNativePipeline(canonical) && membership && discovery &&
                                 membership->selection() == *canonical.execution_rank_selection &&
                                 membership->discoverySize() == discovery->world_size() &&
                                 membership->discoverySize() == canonical.mpi_procs &&
                                 membership->discoveryRanks().front() == discovery->rank() &&
                                 selected->rank() == 0 && selected->world_size() == 1,
                                 "Frozen history lost its authenticated selected original pipeline owner");
            replay->requireCanonicalConfiguration(canonical);
        }
        else
        {
            auto arguments = modelParityDiagnosticBenchmarkArguments(original);
            arguments.insert(arguments.begin(), "canonical-history-replay");
            std::vector<char *> argv;
            for (auto &argument : arguments) argv.push_back(argument.data());
            replay->requireCanonicalConfiguration(OrchestrationConfigParser{}.parseArgs(
                static_cast<int>(argv.size()), argv.data()));
        }
        replay->configureCPUExecution();
        replay->requireCanonicalSource(Base::config_.model_path, Base::config_.shared_predictor,
                                       Base::config_.decode_steps);
        replay->applyObservationDepth(Base::config_.decode_steps, Base::config_.final_logit_mean_kl);
        (void)replay->servingPrefillCapture(); // Validate the declared family before any model admission.
        Base::config_.prompt = replay->prompt();
        Base::config_.token_ids = replay->promptIds();
        Base::config_.snapshot_dir = replay->referenceDirectory();
        Base::frozen_history_replay_ = std::move(replay);
        const auto metadata = std::filesystem::path(Base::config_.snapshot_dir) / "metadata.txt";
        const auto validation = Base::validateReferenceSnapshotMetadata(metadata, true);
        if (!validation.usable)
            throw std::invalid_argument("Frozen full-stage reference failed before model admission: " + validation.reason);
        Base::frozen_history_replay_->requireSnapshotInventory(
            Base::config_.graph_snapshot_policy.requiredSnapshotKeys(ParityForwardPhase::Prefill), -1);
        for (int step = 0; step < Base::config_.decode_steps; ++step)
            Base::frozen_history_replay_->requireSnapshotInventory(
                Base::config_.graph_snapshot_policy.requiredSnapshotKeys(ParityForwardPhase::Decode), step);
        Base::frozen_history_replay_->requireObservationInventory();
        if(Base::frozen_history_replay_->hasObservationShard()) {
            // Complete canonical gold was checked above. Runtime storage and
            // comparisons now use one explicitly incomplete diagnostic scope.
            const auto keys=Base::frozen_history_replay_->observationKeys();
            Base::config_.graph_snapshot_policy.required_prefill_snapshot_keys=keys;
            Base::config_.graph_snapshot_policy.required_decode_snapshot_keys=keys;
        }
    }
    /**
     * @brief Publish the retained original history only after its output directory is fresh.
     * @throws std::exception For mismatched installed history or failed output close.
     *
     * All descriptor/config/reference checks remain in applyModelOverrides.
     * The base calls this once on the artifact owner before model admission and
     * shares failure with peers; no rank races to recreate or overwrite metadata.
     */
    void onParityArtifactDirectoryReady() override
    {
        Base::onParityArtifactDirectoryReady();
        if (!Base::frozen_history_replay_) return;
        Base::frozen_history_replay_->publishBinding(Base::getResultsDir() / "history_replay_binding.json",
            Base::config_.prompt, Base::config_.token_ids, Base::config_.snapshot_dir, Base::config_.decode_steps);
    }
    /**
     * @brief Retain actual production-bucket evidence at the original compared checkpoint.
     * @param phase Original published phase; decode leaves the prefill proof unchanged.
     * @param step Original diagnostic decode offset, negative for prefill.
     * @param layers Original all-layer comparison records, left untouched.
     * @details Missing/wrong native geometry fails the test without suppressing raw CSVs.
     */
    void observeComparedParityCheckpoint(ParityForwardPhase phase, int step,
                                        const std::vector<LayerStats> &layers) override
    {
        Base::observeComparedParityCheckpoint(phase, step, layers);
        if (!Base::frozen_history_replay_ || phase != ParityForwardPhase::Prefill) return;
        const bool native = Base::productionParityExecutionTopology() != ProductionParityExecutionTopology::CPUOnly;
        nlohmann::json evidence;
        try
        {
            evidence = Base::frozen_history_replay_->servingPrefillEvidence(
                PerfStatsCollector::snapshot({"forward_graph"}), native,
                Base::orch_runner_ ? &Base::orch_runner_->executionPlan() : nullptr);
            evidence["cpu_execution"] = Base::frozen_history_replay_->cpuExecutionEvidence(
                PerfStatsCollector::snapshot({"kernel.cpu_moe_router_q8_worker_rows"}),
                FrozenParityHistoryReplay::observeCPUExecution());
        }
        catch (const std::exception &error)
        {
            // Retain the existing raw comparisons/CSVs even when geometry is
            // structurally wrong. The driver rejects this incomplete handoff.
            evidence = {{"schema", "llaminar.model-kld-history-prefill-geometry.v1"},
                        {"error", error.what()}};
            ADD_FAILURE() << "Frozen history physical prefill proof failed: " << error.what();
        }
        std::ofstream output(Base::ensureResultsDir() / "history_replay_prefill_geometry.json", std::ios::trunc);
        output << evidence.dump(2) << '\n';
        output.close();
        if (!output) throw std::runtime_error("Cannot close frozen-history physical prefill geometry");
    }

    /** @brief Require every original main decoder and embedding before prefix certification. */
    ::testing::AssertionResult acceptsAdditionalPrefillEvidence(const ParityTestSummary &summary) const override
    {
        const int layers = static_cast<const Derived *>(this)->modelParityCase().model.transformer_layers;
        if (layers != 48 && layers != 40)
            return Base::acceptsAdditionalPrefillEvidence(summary);
        const bool final_logits = Base::config_.final_logit_mean_kl.has_value();
        if(final_logits && Base::config_.uses_cross_rank_pipeline)
            return Base::acceptsFinalLogitSummaryRawEvidence(summary,Base::config_,ParityForwardPhase::Prefill);
        if(Base::frozen_history_replay_ && Base::frozen_history_replay_->hasObservationShard())
            return Base::acceptsRequiredRawParityStages(summary.layer_stats,
                Base::parityGraphSnapshotPolicy(ParityForwardPhase::Prefill).requiredSnapshotKeys(ParityForwardPhase::Prefill),
                ParityForwardPhase::Prefill);
        const auto complete = acceptsQwen4ExpCompletePrefill(summary.layer_stats,
            final_logits ? summary.embedding_evidence_valid : summary.embedding_passed,
            final_logits ? summary.lm_head_evidence_valid : summary.lm_head_passed,
            final_logits ? Qwen4ExpMainEvidencePolicy::FiniteExactObservations : Qwen4ExpMainEvidencePolicy::StrictLayerNumerics,
            Qwen4ExpMainEvidencePhase::Prefill, layers);
        if (!complete || !final_logits) return complete;
        return Base::acceptsRequiredRawParityStages(summary.layer_stats,
            Base::parityGraphSnapshotPolicy(ParityForwardPhase::Prefill).requiredSnapshotKeys(ParityForwardPhase::Prefill),
            ParityForwardPhase::Prefill);
    }

    /** @brief Apply the identical complete-decoder contract to combined TP evidence. */
    ::testing::AssertionResult acceptsAdditionalPrefillEvidence(const TPParityTestSummary &summary) const override
    {
        const int layers = static_cast<const Derived *>(this)->modelParityCase().model.transformer_layers;
        if (layers != 48 && layers != 40)
            return Base::acceptsAdditionalPrefillEvidence(summary);
        const bool final_logits = Base::config_.final_logit_mean_kl.has_value();
        if(Base::frozen_history_replay_ && Base::frozen_history_replay_->hasObservationShard())
            return Base::acceptsRequiredRawParityStages(summary.layer_stats,
                Base::parityGraphSnapshotPolicy(ParityForwardPhase::Prefill).requiredSnapshotKeys(ParityForwardPhase::Prefill),
                ParityForwardPhase::Prefill);
        const auto complete = acceptsQwen4ExpCompletePrefill(summary.layer_stats,
            final_logits ? summary.embedding_evidence_valid : summary.embedding_result.passed,
            final_logits ? summary.lm_head_evidence_valid : summary.lm_head_passed,
            final_logits ? Qwen4ExpMainEvidencePolicy::FiniteExactObservations : Qwen4ExpMainEvidencePolicy::StrictLayerNumerics,
            Qwen4ExpMainEvidencePhase::Prefill, layers);
        if (!complete || !final_logits) return complete;
        return Base::acceptsRequiredRawParityStages(summary.layer_stats,
            Base::parityGraphSnapshotPolicy(ParityForwardPhase::Prefill).requiredSnapshotKeys(ParityForwardPhase::Prefill),
            ParityForwardPhase::Prefill);
    }

    /** @brief Every requested main decode step retains all original finite/exact decoder observations. */
    ::testing::AssertionResult acceptsAdditionalDecodeEvidence(const DecodeParitySummary &summary) const override
    {
        if(!Base::hasCompleteObservationTerminals())
            return ::testing::AssertionFailure()<<"Observation shard omitted an original terminal LM row";
        const int layers = static_cast<const Derived *>(this)->modelParityCase().model.transformer_layers;
        if (!Base::config_.final_logit_mean_kl || (layers != 48 && layers != 40))
            return Base::acceptsAdditionalDecodeEvidence(summary);
        for (const auto &step : summary.step_stats)
        {
            if(Base::config_.uses_cross_rank_pipeline)
            {
                if(const auto complete=Base::acceptsFinalLogitSummaryRawEvidence(step,Base::config_,ParityForwardPhase::Decode,step.step_idx);!complete)
                    return complete;
                continue;
            }
            if ((!Base::frozen_history_replay_ || !Base::frozen_history_replay_->hasObservationShard()))
            if (const auto evidence = acceptsQwen4ExpCompletePrefill(step.layer_stats, true, true,
                    Qwen4ExpMainEvidencePolicy::FiniteExactObservations, Qwen4ExpMainEvidencePhase::Decode, layers); !evidence)
                return ::testing::AssertionFailure() << "Qwen4Exp decode step " << step.step_idx << ": " << evidence.message();
            if (const auto required = Base::acceptsRequiredRawParityStages(step.layer_stats,
                    Base::parityGraphSnapshotPolicy(ParityForwardPhase::Decode).requiredSnapshotKeys(ParityForwardPhase::Decode),
                    ParityForwardPhase::Decode); !required)
                return required;
        }
        return ::testing::AssertionSuccess();
    }

    /** @brief Bind only exact main-QSA producers from the frozen canonical capture selection. */
    std::vector<GraphSnapshotSourceOutput> nativeSnapshotSourceOutputs(
        const std::vector<std::string> &keys) const override
    {
        std::vector<GraphSnapshotSourceOutput> selected;
        for (const auto &key : keys)
            if (auto source = GraphSnapshotSourceOutput::fromQwenSparseSemanticKey(key))
                selected.push_back(*source);
        return selected;
    }

    /** @return Main phase payloads follow actual retained serving lanes, independent of decode observation count. */
    ParitySnapshotPayloadProjection referenceSnapshotPayloadProjection() const override
    {
        return ParitySnapshotPayloadProjection::RetainedMainServingPhases;
    }

    /**
     * @brief Bind the canonical HF-input selected-expert equation to the original source48 pair.
     * @param prefix Exact independently authenticated canonical or consumed-input-qualified checkpoint.
     * @param expert_ids Validated sorted union of native/HF routed experts.
     * @param rows Scalar predictor row count, independent of retained graph depth/capacity.
     * @param hidden Original compute-width expert input/output extent.
     * @return Expert-only authority; canonical combined/HC/final/logit verdicts remain untouched.
     */
    MoEIndependentReference independentMoEMTPExpertReference(
        const std::string &prefix, const std::vector<int> &expert_ids,
        std::size_t rows, std::size_t hidden) override
    {
        if (!Base::config_.shared_predictor)
            throw std::runtime_error("QFN independent MTP expert reference requires its explicit original predictor");
        return loadQwen4ExpMTPExpertReference({
            .main = Base::config_.model_path,
            .predictor = Base::config_.shared_predictor->path(),
            .snapshots = Base::config_.snapshot_dir,
            .artifacts = Base::ensureResultsDir(),
            .checkpoint_prefix = prefix}, expert_ids, rows, hidden);
    }

    /** @return All routed multi-device modes use the canonical ExpertOverlay authority. */
    bool requiresUniversalMoEAuthority() const override { return true; }

    /** @brief Install the exact architecture's immutable sharding policy before preparation. */
    void configureModel(std::shared_ptr<ModelContext> context) override
    {
        Qwen4ExpSchemaFactory schema;
        context->weightManager()->setWeightShardingConfig(schema.getWeightShardingConfig());
    }

    /**
     * @brief Schema1 consumes original GGUF rows and captures their native tiled value-head order.
     * @return Native ordering authenticated by the schema/converter pins below.
     */
    ParityGDNReferenceLayout referenceGDNSnapshotLayout() const override
    {
        return ParityGDNReferenceLayout::NativeGGUF;
    }

    /** @brief Authenticate pinned equations and integer/fusion contracts in the canonical pack. */
    typename Base::ReferenceSnapshotValidation validateModelSpecificReferenceSnapshotMetadata(
        const std::filesystem::path &path) const override
    {
        const int layers = static_cast<const Derived *>(this)->modelParityCase().model.transformer_layers;
        const bool is_35b = (layers == 40);
        const std::array<std::pair<const char *, const char *>, 8> fields{{
            {"qwen4exp_reference_schema", "1"},
            {"qwen4exp_checkpoint_revision", "de4b8e4d43b917e7706784d8bb445c9af86a3540"},
            {"qwen4exp_transformers_revision", "28034545c35acac05793695bd5c878f66e6b544e"},
            {"qwen4exp_converter_revision", "1b70350c92563449576bcbbf552994b1d1ed847d"},
            {"qwen4exp_integer_checkpoint_dtype", "int64"},
            {"qwen4exp_gdn_output_gate", "sigmoid"},
            {"qwen4exp_residual_width", is_35b ? "8192" : "10240"},
            {"qwen4exp_terminal_head_width", is_35b ? "2048" : "2560"},
        }};
        for (const auto &[name, expected] : fields)
            if (Base::readSnapshotMetadataValue(path, name) != std::optional<std::string>(expected))
                return {false, std::string("Flash Next reference contract mismatch: ") + name};
        if (Base::config_.mtp_expectation == ParityMTPExpectation::Disabled)
            return {true, {}};
        if (!Base::config_.shared_predictor || Base::config_.mtp_expected_graph_capacity <= 0)
            return {false, "QFN MTP reference requires its explicit original predictor and retained depth"};
        const std::filesystem::path predictor(Base::config_.shared_predictor->path());
        std::error_code error;
        const auto bytes = std::filesystem::file_size(predictor, error);
        if (error || bytes == 0)
            return {false, "QFN MTP reference predictor source is unavailable"};
        const std::array<std::pair<std::string, std::string>, 9> mtp_fields{{
            {"qwen4exp_mtp_reference_schema", "1"},
            {"qwen4exp_mtp_source_layer", "48"},
            {"qwen4exp_mtp_cache_layer", "0"},
            {"qwen4exp_mtp_attention", "dense0"},
            {"qwen4exp_mtp_hidden_norm", "per_branch"},
            {"qwen4exp_mtp_shifted_origin", "visible_zero_hidden_token_zero"},
            {"qwen4exp_mtp_recursive_width", "10240"},
            {"qwen4exp_mtp_predictor_filename", predictor.filename().string()},
            {"qwen4exp_mtp_predictor_size_bytes", std::to_string(bytes)},
        }};
        for (const auto &[name, expected] : mtp_fields)
            if (Base::readSnapshotMetadataValue(path, name) != std::optional<std::string>(expected))
                return {false, "QFN paired MTP reference mismatch: " + name};
        const auto steps_text = Base::readSnapshotMetadataValue(path, "qwen4exp_mtp_decode_steps");
        try
        {
            std::size_t consumed = 0;
            const int steps = steps_text ? std::stoi(*steps_text, &consumed) : 0;
            if (!steps_text || consumed != steps_text->size() || steps < Base::config_.decode_steps)
                return {false, "QFN paired MTP reference has insufficient canonical trajectory"};
        }
        catch (const std::exception &)
        {
            return {false, "QFN paired MTP reference has invalid canonical trajectory"};
        }
        const auto depth_text = Base::readSnapshotMetadataValue(path, "mtp_sidecar_max_draft_depth");
        int depth = 0;
        try
        {
            std::size_t consumed = 0;
            depth = depth_text ? std::stoi(*depth_text, &consumed) : 0;
            if (!depth_text || consumed != depth_text->size()) depth = 0;
        }
        catch (const std::exception &) { depth = 0; }
        if (depth < Base::config_.mtp_expected_graph_capacity || depth > 15)
            return {false, "QFN paired MTP reference has insufficient original depth capacity"};
        for (const auto &name : {std::string("decode_step0_MTP0_EMBEDDING.npy"),
                 "decode_step0_MTP" + std::to_string(depth - 1) + "_LM_HEAD.npy"})
            if (!std::filesystem::is_regular_file(path.parent_path() / name))
                return {false, "QFN paired MTP reference is missing " + name};
        return {true, {}};
    }

    /** @brief Regenerate through the shared exact-GGUF CPU/FP32 reference entrypoint. */
    bool regeneratePyTorchSnapshots() override
    {
        if (Base::frozen_history_replay_)
        {
            LOG_ERROR("[Parity] Frozen full-stage history must be regenerated explicitly before admission; refusing implicit alternate trajectory");
            return false;
        }
        // The test process intentionally limits its own OpenMP team. Reference
        // generation has a separate CPU workload and must not inherit that limit.
        std::ostringstream script;
        script << "unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS OMP_PROC_BIND OMP_PLACES KMP_AFFINITY; "
               << "if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi; "
               << "python3 python/reference/generate_qwen4exp_pipeline_snapshots.py --model "
               << Base::parityShellQuote(Base::config_.model_path)
               << " --prompt " << Base::parityShellQuote(Base::config_.prompt)
               << " --output " << Base::parityShellQuote(Base::config_.snapshot_dir)
               << " --decode-steps " << Base::config_.decode_steps;
        if (Base::config_.mtp_expectation != ParityMTPExpectation::Disabled)
        {
            if (!Base::config_.shared_predictor || Base::config_.mtp_expected_graph_capacity <= 0)
                return false;
            script << " --shared-predictor " << Base::parityShellQuote(Base::config_.shared_predictor->path())
                   << " --mtp-sidecar-snapshots --mtp-max-draft-depth " << Base::config_.mtp_expected_graph_capacity;
            const auto metadata = std::filesystem::path(Base::config_.snapshot_dir) / "metadata.txt";
            if (std::filesystem::is_regular_file(metadata) &&
                Base::validateReferenceSnapshotMetadata(metadata, Base::productionParityCampaignEnabled(), false).usable)
                script << " --mtp-sidecar-only";
        }
        const auto command = "bash -c " + Base::parityShellQuote(script.str()) + " 2>&1";
        FILE *pipe = popen(command.c_str(), "r");
        if (!pipe) return false;
        char buffer[512];
        std::string output;
        while (fgets(buffer, sizeof(buffer), pipe)) output += buffer;
        const int status = pclose(pipe);
        if (status != 0) LOG_ERROR("[Parity] Flash Next reference generation failed:\n" << output);
        return status == 0;
    }

    /**
     * @brief Extend the authenticated QFN pack for one actual recursive branch.
     * @param reference_step Original canonical main decode step.
     * @param condition_tokens Exact recursive draft inputs consumed after MTP0.
     * @param condition_token_override Actual noncanonical MTP0 input, when present.
     * @return True only after the existing generator atomically publishes the additive branch.
     *
     * The shared framework owns generation leasing, freshness validation and
     * numerical comparison. This hook supplies only model-specific native
     * source/shape/origin binding; it does not execute another main trajectory.
     */
    bool regeneratePyTorchMTPBranchSnapshots(int reference_step,
        const std::vector<int32_t> &condition_tokens,
        std::optional<int32_t> condition_token_override) override
    {
        if (!Base::config_.shared_predictor || reference_step < 0 ||
            reference_step >= Base::config_.decode_steps ||
            (condition_tokens.empty() && !condition_token_override) || condition_tokens.size() >= 15 ||
            (condition_token_override && *condition_token_override < 0) ||
            std::any_of(condition_tokens.begin(), condition_tokens.end(), [](int32_t token) { return token < 0; }))
            return false;
        const auto directory = Base::ensureResultsDir();
        const auto request_path = directory / "mtp_hf_branch_request.json";
        std::ofstream request(request_path, std::ios::trunc);
        if (!request) return false;
        request << "{\"" << reference_step << "\": {\"condition_token\": ";
        if (condition_token_override) request << *condition_token_override;
        else request << "null";
        request << ", \"draft_tokens\": [";
        for (std::size_t index = 0; index < condition_tokens.size(); ++index)
        {
            if (index) request << ", ";
            request << condition_tokens[index];
        }
        request << "]}}\n";
        request.flush();
        if (!request.good()) return false;
        request.close();
        std::ostringstream script;
        script << "unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS OMP_PROC_BIND OMP_PLACES KMP_AFFINITY; "
               << "if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi; "
               << "python3 python/reference/generate_qwen4exp_pipeline_snapshots.py --model "
               << Base::parityShellQuote(Base::config_.model_path)
               << " --shared-predictor " << Base::parityShellQuote(Base::config_.shared_predictor->path())
               << " --prompt " << Base::parityShellQuote(Base::config_.prompt)
               << " --output " << Base::parityShellQuote(Base::config_.snapshot_dir)
               << " --decode-steps " << Base::config_.decode_steps
               << " --mtp-sidecar-snapshots --mtp-sidecar-only --mtp-max-draft-depth "
               << condition_tokens.size() + 1 << " --mtp-branch-overrides "
               << Base::parityShellQuote(request_path.string());
        const auto command = "bash -c " + Base::parityShellQuote(script.str()) + " 2>&1";
        FILE *pipe = popen(command.c_str(), "r");
        if (!pipe) return false;
        std::string output;
        std::array<char, 512> buffer{};
        while (fgets(buffer.data(), buffer.size(), pipe)) output += buffer.data();
        const int status = pclose(pipe);
        std::ofstream log(directory / "mtp_hf_branch_generation.log", std::ios::trunc);
        log << output;
        log.flush();
        if (status != 0) LOG_ERROR("[Parity] QFN additive MTP reference failed:\n" << output);
        return status == 0 && log.good();
    }

    /** @brief Retain one original observation export until the existing fixture retirement edge. */
    const ModelContextReuseContract &qfnObservationOwner()
    {
        if (!qfn_observation_owner_)
            qfn_observation_owner_ = Base::orch_runner_->modelContextReuseContract();
        if (!qfn_observation_owner_)
            throw std::logic_error("QFN observation requires its initialized original model export");
        return *qfn_observation_owner_;
    }

    /** @brief Retire the runner before its same exported source/model authority, including failed proofs. */
    void retireOwnedParityRunners() override
    {
        if (qfn_observation_owner_)
            accuracy::retireQFNFinalOwner(Base::orch_runner_, qfn_observation_owner_);
        Base::retireOwnedParityRunners();
    }

    /** Sole original export; observations borrow it and teardown consumes it. */
    std::optional<ModelContextReuseContract> qfn_observation_owner_;

    /**
     * @brief Prove the one actual mixed source/root/PMA owner after complete runner initialization.
     *
     * Observations come from retained live leases. Geometry is used only as an
     * independent expected extent, never as live accounting or allocation
     * authority. No gather, policy touch, payload read or GPU state probe occurs.
     */
    void assertGPUAdaptiveNativeOwners()
    {
        // The setup-only and numerical fixtures consume the same retained
        // native owners/PMA attestation; neither reconstructs a live ledger.
        ASSERT_NO_FATAL_FAILURE(expectQwen4ExpSourceGPUAdaptiveOwners(
            static_cast<const Derived *>(this)->modelParityCase(), *Base::orch_runner_, qfnObservationOwner()));
    }

    /**
     * @brief Retain exact native submission/capture routes at the completed cell boundary.
     * @details Raw records are exported before selected-policy validation, including
     * numerical-red cells. No global /tmp export or fabricated replay count is used.
     * Existing adaptive reporting-window reset preserves this unrelated domain.
     */
    void exportGDNProjectionRouteEvidence()
    {
        if (!Base::productionParityCampaignEnabled() || !Base::isRank0()) return;
        const auto records = PerfStatsCollector::snapshot({kGDNProjectionRouteFilter});
        EXPECT_TRUE(PerfStatsCollector::writeCsv(
            (Base::ensureResultsDir() / "gdn_projection_routes.csv").string(), {kGDNProjectionRouteFilter}))
            << "Cannot retain original GDN projection route evidence";
        const auto &test_case = static_cast<const Derived *>(this)->modelParityCase();
        if (test_case.model.transformer_layers != 48 ||
            debugEnv().gemm.qfn_gdn_qkv_activation != QuantizedActivationOperandPrecision::TwoTermQ8)
            return; // Default arithmetic has no new acceptance requirement.
        const auto *context = Base::activeModelContextForDiagnostics();
        ASSERT_NE(context, nullptr);
        ASSERT_NO_THROW(requireQwen4ExpGDNQKVRouteEvidence(records, context->model()));
    }

    /**
     * @brief Retain all canonical numerical gates and prove exact native storage traffic.
     *
     * CPU completion records describe synchronous native lookup. GPU records
     * are published only after the captured terminal event and mapped-worker
     * join. Neither path infers an executed mode from the requested CLI policy.
     */
    void runQwen4ExpProductionParityCampaign()
    {
        if(!isCPUJointNumericalSurface()) {
            Base::runProductionParityCampaign();
            assertLookupReuseAfterProductionProof();
            return;
        }
        accuracy::requireQFN(bool(Base::frozen_history_replay_),
            "CPU joint stage diagnosis requires an explicit original frozen full-stage history");
        accuracy::requireQFN(Base::config_.allreduce_stages.empty() &&
            Base::config_.collective_evidence_source==ParityCollectiveEvidenceSource::PostCollectiveSnapshot,
            "CPU joint full-stage comparison requires original completed continuation snapshots");
        Base::beginProductionParityEvidence();
        ASSERT_TRUE(Base::setupProductionParityPipeline());
        ASSERT_TRUE(Base::hasOrchestrationRunner());
        ScopedMoEParityCoordinatedSession session(*Base::orch_runner_,
            Base::bindCoordinatedProductionParityMoEEvidence());
        if(!session.isAuthority()) {
            session.serveFollowerAndFinish();
            publishCPUJointHistoryResources();
            return;
        }
        Base::runProductionParityCampaignOnInitializedRunner();
        assertLookupReuseAfterProductionProof();
        session.finishAuthority();
        publishCPUJointHistoryResources();
    }

    /**
     * @brief Publish actual per-rank CPU resources after the original worker/runner retirement.
     * @note The same original inventory supplies rank/socket identity; this does no discovery.
     */
    void publishCPUJointHistoryResources()
    {
        const auto& cell=static_cast<const Derived*>(this)->modelParityCase();
        const auto inventory=Base::mpi_ctx_->clusterInventory();
        accuracy::requireQFN(bool(inventory),"CPU joint history lost original rank inventory");
        const auto endpoints=requireOriginalCPUJointSocketRanks(cell,*inventory);
        const int rank=Base::mpi_ctx_->rank();
        const auto endpoint=std::find_if(endpoints.begin(),endpoints.end(),[&](const auto& value){return value.rank==rank;});
        const auto original=std::find_if(inventory->ranks.begin(),inventory->ranks.end(),[&](const auto& value){return value.rank==rank;});
        accuracy::requireQFN(endpoint!=endpoints.end() && original!=inventory->ranks.end(),
            "CPU joint history omitted its original bound rank");
        std::string affinity_details;
        accuracy::requireQFN(MPIBootstrapPhase::verifyStartupThreadAffinity(endpoint->numa_node,false,affinity_details),
            "CPU joint history affinity differs from original bound NUMA endpoint");
        const auto cpu=Base::frozen_history_replay_->cpuExecutionEvidence(
            PerfStatsCollector::snapshot({"kernel.cpu_moe_router_q8_worker_rows"}),
            FrozenParityHistoryReplay::observeCPUExecution());
        accuracy::requireQFN(original->cpu_worker_threads==cpu.at("requested_workers").template get<int>(),
            "CPU joint history worker request differs from original rank inventory");
        nlohmann::json record={{"schema","llaminar.model-kld-history-cpu-rank.v1"},
            {"descriptor_sha256",Base::frozen_history_replay_->identity()},
            {"world_rank",rank},{"world_size",Base::mpi_ctx_->world_size()},
            {"original_node_id",original->node_id},{"numa_node",endpoint->numa_node},{"socket_id",endpoint->socket},
            {"cpu_execution",cpu},{"runner_retired",true}};
        std::ofstream output(Base::ensureResultsDir()/("history_replay_cpu_rank_"+std::to_string(rank)+".json"),std::ios::trunc);
        output<<record.dump(2)<<'\n';output.close();
        accuracy::requireQFN(bool(output),"Cannot publish original CPU joint history rank resources");
    }

    /**
     * @brief Publish exact-proof rank retirement facts after the original session closes.
     * @note No frozen-history descriptor exists in this native functional proof.
     * Original socket membership and passive process observations are retained;
     * executed worker/GPU/capture evidence remains owned by the exact proof CSVs.
     */
    void publishCPUJointExactResources()
    {
        const auto& cell=static_cast<const Derived*>(this)->modelParityCase();
        const auto inventory=Base::mpi_ctx_->clusterInventory();
        accuracy::requireQFN(bool(inventory),"CPU joint exact proof lost original MPI inventory");
        const auto original=qwen4ExpCPUJointExactRankResources(cell,*inventory,Base::mpi_ctx_->rank());
        std::string affinity_details;
        accuracy::requireQFN(MPIBootstrapPhase::verifyStartupThreadAffinity(original.numa,false,affinity_details),
            "CPU joint exact proof affinity differs from original bound NUMA endpoint");
        const auto observed=FrozenParityHistoryReplay::observeCPUExecution();
        nlohmann::json record={{"schema","llaminar.qfn-mtp-exact-cpu-rank.v1"},
            {"scope","native_serial_grouped_exact_functional"},{"cell",cell.testName()},
            {"world_rank",original.rank},{"world_size",original.world_size},
            {"original_node_id",original.node},{"numa_node",original.numa},{"socket_id",original.socket},
            {"requested_workers",original.workers},{"observed_max_workers",observed.max_workers},
            {"allowed_cpus",observed.allowed_cpus},{"physical_cores",observed.physical_cores},
            {"dynamic",observed.dynamic},{"unbound",observed.unbound},{"places",observed.places},
            {"runner_retired",true}};
        std::ofstream output(Base::ensureResultsDir()/("mtp_exact_cpu_rank_"+std::to_string(original.rank)+".json"),std::ios::trunc);
        output<<record.dump(2)<<'\n';output.close();
        accuracy::requireQFN(bool(output),"Cannot publish original CPU joint exact rank resources");
    }

    /** @return Whether the exact authored expert domain has real multi-member CPU fragments. */
    bool isCPUJointNumericalSurface() const
    {
        const auto& cell=static_cast<const Derived*>(this)->modelParityCase();
        return cell.topology.expert_overlay_plan &&
            MoEExpertOwnerMap::usesCPUJointFragments(*cell.topology.expert_overlay_plan);
    }

    /** @return Only the real continuation owns reference generation/comparison while peers serve commands. */
    ParityReferenceGenerationCoordination parityReferenceGenerationCoordination() const override
    {
        return isCPUJointNumericalSurface()?ParityReferenceGenerationCoordination::ArtifactAuthorityOnly:
            Base::parityReferenceGenerationCoordination();
    }


    /** @brief Exact functional MTP replay, separate from frozen-history numerical acceptance.
     * Uses the same admitted runner, captured source/remote graphs, prefix
     * restore and native serial/grouped proof. The original native prompt is
     * the checkpoint. Authenticated reference metadata/NPY headers price the
     * snapshot BOM only; no HF numerical payload or score enters this proof.
     */
    void runQwen4ExpMTPExactReplay()
    {
        ASSERT_NE(Base::config_.mtp_expectation, ParityMTPExpectation::Disabled);
        ASSERT_NO_FATAL_FAILURE(Base::beginProductionParitySnapshotAdmission());
        ASSERT_TRUE(Base::setupProductionParityPipeline());
        // Reuse the original coordinated request lifecycle: expert-only ranks
        // serve the same authority's commands and never run an independent oracle.
        std::unique_ptr<ScopedMoEParityCoordinatedSession> session;
        if(isCPUJointNumericalSurface()) {
            ASSERT_TRUE(Base::hasOrchestrationRunner());
            session=std::make_unique<ScopedMoEParityCoordinatedSession>(*Base::orch_runner_,
                Base::bindCoordinatedProductionParityMoEEvidence());
            if(!session->isAuthority()) {
                session->serveFollowerAndFinish();
                publishCPUJointExactResources();
                return;
            }
        }
        ASSERT_NO_FATAL_FAILURE(Base::prepareProductionParityNativeExactCheckpoint());
        DecodeParitySummary unused_numerical_summary;
        ASSERT_NO_FATAL_FAILURE(Base::runProductionParityMTPProof(
            unused_numerical_summary, MTPParityProofPurpose::NativeExactReplay));
        ASSERT_NO_FATAL_FAILURE(Base::finishProductionParityEvidence());
        // Lookup/source evidence consumes the emitted forward-path record and
        // the same live runner. Adaptive lookup may execute a terminal witness
        // and refresh that record before coordinated retirement destroys owners.
        ASSERT_NO_FATAL_FAILURE(assertLookupReuseAfterProductionProof());
        if(session) {
            session->finishAuthority();
            publishCPUJointExactResources();
        }
        std::ofstream scope(Base::ensureResultsDir() / "mtp_exact_replay_scope.txt");
        ASSERT_TRUE(scope.is_open());
        scope << "scope=native_serial_grouped_exact_functional\n"
                 "snapshot_capacity_source=authenticated_same_model_reference_headers\n"
                 "hf_scoring_executed=false\n"
              << "frozen_history_numerical_acceptance=false\n";
        scope.flush();
        ASSERT_TRUE(scope.good());
    }

    /** @brief Keep original immutable owners and real repeated-request traffic after either proof.
     * Numerical and exact-only tests share this same lifetime/lookup check;
     * active MTP is authenticated by actual controller evidence, never relabeled
     * as an ordinary request or inferred from retained predictor capacity.
     */
    void assertLookupReuseAfterProductionProof()
    {
        exportGDNProjectionRouteEvidence();
        if (::testing::Test::HasFatalFailure()) return;
        const auto &test_case = static_cast<const Derived *>(this)->modelParityCase();
        ASSERT_TRUE(test_case.ngram_table_policy.has_value());
        const bool cpu = test_case.topology.kind == ModelParityTopologyKind::SingleDevice;
        const std::string transport = cpu ? "cpu_direct" : "mapped_channel";
        const auto *context = Base::activeModelContextForDiagnostics();
        ASSERT_NE(context, nullptr);
        const auto placement = context->resolvedImmutableRowTablePlacement();
        ASSERT_NE(placement, nullptr);
        placement->requireRequestedPolicy(*test_case.ngram_table_policy);
        if(placement->isGPUAdaptive())
        {
            if (test_case.mtp == ModelParityMTP::Off)
            {
                ASSERT_FALSE(Base::orch_runner_->config().mtp.enabled);
            }
            else
            {
                ASSERT_TRUE(Base::orch_runner_->config().mtp.enabled);
                ASSERT_EQ(resolveMTPMaximumExecutionDraftDepth(Base::orch_runner_->config().mtp),
                          test_case.requestedMTPDraftDepth());
                ASSERT_NO_FATAL_FAILURE(Base::assertProductionParityMTPEvidence());
            }
            // The partial-prefix proof intentionally ends at a standalone
            // suffix-prefill boundary. Retire it through the actual public
            // request reset before asking for idle retained-source credit.
            // Nonfatal HF numerical failures do not waive this lifecycle duty.
            ASSERT_NO_THROW(Base::activeClearCache());
            ASSERT_NO_FATAL_FAILURE(assertGPUAdaptiveNativeOwners());
            const auto provider_before=context->hostImmutableRowProvider();
            struct ConsumerWitness final {
                std::shared_ptr<::llaminar2::qwen4exp::ImmutableLookupExecutionBoundary> boundary;
                HostImmutableRowOwnerObservation source;
                std::vector<::llaminar2::qwen4exp::PooledImmutableNativeRoots> roots;
                std::uint64_t identity;
            };
            const auto retainedRoots=[](const auto& boundary) {
                std::vector<::llaminar2::qwen4exp::PooledImmutableNativeRoots> roots;
                for(const auto& owner:boundary->pooledStorage()->originalOwners())roots.push_back(owner->roots());
                roots.push_back(boundary->pooledStorage()->coordinator()->roots());
                roots.push_back(boundary->pooledStorage()->roots());
                return roots;
            };
            struct ReaderWitness final {
                PhysicalMemoryAllocatorIdentity consumer;
                std::shared_ptr<::llaminar2::qwen4exp::PooledImmutableRetainedParticipants> participants;
                std::shared_ptr<const ::llaminar2::qwen4exp::PooledImmutableReplicatedReaderTransport> reader;
            };
            struct LocalHotWitness final {
                std::shared_ptr<::llaminar2::qwen4exp::PooledImmutableLocalHotPreparedStorage> local;
                ::llaminar2::qwen4exp::PooledImmutableLocalHotGeometry geometry;
                ::llaminar2::qwen4exp::PooledImmutableNativeRoots roots;
                std::shared_ptr<MappedHostTransferRegion> ready;
                ImmutableLookupNativeOwnerObservation native_owner;
                ImmutableLookupNativeOwnerObservation ready_owner;
                std::uint64_t identity;
                std::uint64_t storage_identity;
            };
            std::vector<LocalHotWitness> local_witnesses;
            if(placement->gpuAdaptiveRequest().local_hot_cache) {
                ASSERT_EQ(placement->gpuAdaptiveLocalHotCaches().size(),placement->gpuAdaptiveLayout().consumers().size());
                for(const auto& geometry:placement->gpuAdaptiveLocalHotCaches()) {
                    const auto local=context->adaptiveImmutableLookupLocalHot(geometry.allocator().device);
                    ASSERT_TRUE(local);
                    ASSERT_NO_THROW(local->requireFor(geometry,local->originalSource(),qfnObservationOwner().physical_memory_authority));
                    local_witnesses.push_back({local,geometry,local->roots(),local->readyRegion(),
                        local->retainedOwnerObservation(),local->retainedReadyObservation(),
                        local->captureIdentity(),local->consumerStorageIdentity()});
                }
            }
            std::vector<ReaderWitness> reader_witnesses;
            std::vector<ConsumerWitness> witnesses;
            for (const auto consumer : placement->gpuAdaptiveLayout().consumers()) {
                const auto boundary=context->adaptiveImmutableLookupBoundary(consumer.device);
                const auto role=qwen4ExpAdaptiveExecutionRole(placement->gpuAdaptiveLayout(),placement->gpuAdaptiveRequest(),consumer);
                if(role==Qwen4ExpAdaptiveExecutionRole::QueryReader){
                    // The shared source identity proof authenticates this reader's
                    // original holder and SAME PMA. Combined mode validates its
                    // native compact request/result metadata and local roots;
                    // shared-only keeps the original expanded FP32 contract.
                    // Keep that actual typed transport as the stability witness;
                    // a null boundary alone is never accepted as reader proof.
                    ASSERT_FALSE(boundary);
                    const auto participants=context->adaptiveImmutableLookupParticipants(consumer.device);
                    ASSERT_TRUE(participants);ASSERT_NO_THROW(participants->requireCurrent());
                    ASSERT_TRUE(participants->transport());
                    const auto readers=participants->transport()->readers();
                    const auto reader=std::find_if(readers.begin(),readers.end(),[&](const auto& value){
                        return value->originalReader().device()==consumer.device;});
                    ASSERT_NE(reader,readers.end());ASSERT_NO_THROW((*reader)->requireCurrent());
                    reader_witnesses.push_back({consumer,participants,*reader});
                    continue;
                }
                ASSERT_TRUE(boundary) << "Original coordinator/independent consumer has no source boundary";
                witnesses.push_back({boundary,boundary->retainedSourceOwnerObservation(),
                    retainedRoots(boundary),boundary->captureIdentity()});
            }
            const auto original_path=Base::ensureResultsDir()/"production_path.csv";
            ASSERT_TRUE(std::filesystem::copy_file(original_path,
                Base::ensureResultsDir()/"production_path_forward.csv",
                std::filesystem::copy_options::overwrite_existing));
            const auto forward=PerfStatsCollector::snapshot({"immutable_lookup"});
            std::ofstream forward_csv(Base::ensureResultsDir()/"ngram_storage_forward.csv");
            ASSERT_TRUE(forward_csv.is_open());
            writeQwen4ExpLookupCounterCSV(forward_csv,forward);forward_csv.flush();ASSERT_TRUE(forward_csv.good());
            (void)beginQwen4ExpGPUAdaptiveGenerationEvidenceWindow();

            // Forced numerical rows never certify the captured generation
            // controller. Use the existing public request path on
            // this same runner, original prompt and installed sampling law.
            // The default short witness requires one real model forward after
            // the initial sample. Ordinary Dynamic cells instead retain their
            // source-declared sustained request. An early stop below either
            // original horizon remains a failure, never a suppressed EOS.
            const auto request=qwen4ExpLookupReuseRequest();
            ASSERT_FALSE(request.tokens.empty());
            ASSERT_GT(request.minimum_tokens,0);
            ASSERT_GE(request.maximum_tokens,request.minimum_tokens);
            ASSERT_LE(request.tokens.size()+static_cast<std::size_t>(request.maximum_tokens),
                static_cast<std::size_t>(Base::orch_runner_->config().max_seq_len));
            const auto generation=Base::orch_runner_->generate(
                request.tokens,request.maximum_tokens,request.sampling);
            std::ofstream generation_record(Base::ensureResultsDir()/"ngram_generation.txt");
            ASSERT_TRUE(generation_record.is_open());
            generation_record<<"response_budget="<<request.maximum_tokens<<"\nminimum_tokens="<<request.minimum_tokens<<"\nreturned_tokens="<<generation.tokens.size()
                <<"\ncomplete="<<generation.is_complete<<"\nerror="<<generation.error<<"\ntoken_ids=";
            for(const auto token:generation.tokens)generation_record<<token<<' ';
            generation_record<<'\n';generation_record.flush();ASSERT_TRUE(generation_record.good());
            const auto records=PerfStatsCollector::snapshot({"immutable_lookup"});
            const auto native_submissions=PerfStatsCollector::snapshot({"ngram_lookup"});
            EXPECT_TRUE(PerfStatsCollector::writeCsv(
                (Base::ensureResultsDir()/"ngram_expert_runtime.csv").string(),
                {"ngram_lookup","immutable_lookup","moe_overlay","forward_graph"}))
                << "Cannot retain original source/reader/expert terminal evidence";
            if(!local_witnesses.empty()) {
                // Original retained caches define this roster. Successful
                // tokens cannot substitute for a missing consumer's report.
                namespace h=::llaminar2::qwen4exp::local_hot;
                std::vector<Qwen4ExpLocalHotTerminalOwner> local_owners;
                for(const auto& witness:local_witnesses) {
                    const auto allocator=witness.geometry.allocator();
                    const auto source=witness.local->originalSource()->geometry().allocator();
                    local_owners.push_back({allocator.device,witness.storage_identity,
                        witness.geometry.slots(),witness.geometry.rowBytes(),
                        allocator==source?h::TerminalReceiveRole::Coordinator:h::TerminalReceiveRole::Reader});
                }
                ASSERT_NO_THROW(requireQwen4ExpLocalHotTerminalEvidence(native_submissions,local_owners));
            }
            for(const auto& record:native_submissions){
                if(record.name!="retained_source_native_invocations" && record.name!="retained_remote_native_enqueues")continue;
                ASSERT_TRUE(std::any_of(witnesses.begin(),witnesses.end(),[&](const auto& witness){
                    return witness.boundary->device().toString()==record.device;}))
                    << "Native source observation names a foreign or query-only reader";
            }
            for (const auto& witness : witnesses) {
                const auto& boundary = witness.boundary;
                if (boundary->retainedParticipantSource())
                {
                    const auto participants=context->adaptiveImmutableLookupParticipants(boundary->device());
                    ASSERT_TRUE(participants);ASSERT_NO_THROW(participants->requireCurrent());
                    std::vector<Qwen4ExpAdaptiveOwnerExecution> owners;
                    for(const auto& owner:boundary->pooledStorage()->geometry().originalOwners())
                        owners.push_back({owner.allocator(),participants->hasEmbeddedParticipant(owner.allocator().device)});
                    std::vector<PerfStatRecord> source_submissions;
                    for(const auto& record:native_submissions)
                        if(record.device==boundary->device().toString())source_submissions.push_back(record);
                    ASSERT_NO_THROW(requireQwen4ExpAdaptiveNativeSubmissions(source_submissions,
                        {placement->worldRank(),boundary->device()},owners));
                    const auto expert_owners=qwen4ExpSourceExpertLookupOwners(test_case,placement.get());
                    if(!expert_owners.empty()){
                        ASSERT_TRUE(test_case.topology.expert_overlay_plan);
                        const auto observed=participants->expertOwnerParentObservations();
                        ASSERT_EQ(observed.size(),expert_owners.size());
                        for(const auto& expert:expert_owners){
                            EXPECT_TRUE(participants->hasEmbeddedParticipant(expert.device));
                            const auto actual=std::find_if(observed.begin(),observed.end(),[&](const auto& value){return value.allocator==expert;});
                            ASSERT_NE(actual,observed.end());
                            ASSERT_FALSE(actual->parent_lifetimes.empty());
                            for(const auto& parent:actual->parent_lifetimes)EXPECT_FALSE(parent.expired());
                        }
                        // Actual completed model packets, retained from the SAME
                        // frozen campaign across the lookup-only reporting reset,
                        // prove useful work. Attachment/submission alone cannot.
                        ASSERT_NO_THROW(requireQwen4ExpEmbeddedExpertWork(
                            PerfStatsCollector::snapshot({"forward_graph","moe_overlay"}),
                            *test_case.topology.expert_overlay_plan,expert_owners));
                    }
                }
            }
            std::ofstream csv(Base::ensureResultsDir()/"ngram_storage.csv");ASSERT_TRUE(csv.is_open());
            writeQwen4ExpLookupCounterCSV(csv,records);csv.flush();ASSERT_TRUE(csv.good());
            ASSERT_TRUE(generation.success())<<generation.error;
            EXPECT_GE(generation.tokens.size(),static_cast<std::size_t>(request.minimum_tokens))
                <<"Adaptive terminal witness ended before its original declared generation horizon";
            EXPECT_LE(generation.tokens.size(),static_cast<std::size_t>(request.maximum_tokens));
            for (const auto& witness : witnesses) {
                const auto& boundary = witness.boundary;
                ASSERT_FALSE(boundary->hasActiveInterval());
                const auto source_after=boundary->retainedSourceOwnerObservation();
                EXPECT_EQ(source_after.authority().get(),witness.source.authority().get());
                EXPECT_EQ(source_after.allocator(),witness.source.allocator());
                EXPECT_EQ(source_after.hostPlacement(),witness.source.hostPlacement());
                EXPECT_EQ(source_after.tableStorageBytes(),witness.source.tableStorageBytes());
                EXPECT_EQ(source_after.lookupStagingBytes(),witness.source.lookupStagingBytes());
                const auto roots_after=retainedRoots(boundary);
                ASSERT_EQ(roots_after.size(),witness.roots.size());
                for(std::size_t group=0;group<witness.roots.size();++group){
                    EXPECT_EQ(roots_after[group].cache.get(),witness.roots[group].cache.get());
                    EXPECT_EQ(roots_after[group].frame.get(),witness.roots[group].frame.get());
                    EXPECT_EQ(roots_after[group].native.get(),witness.roots[group].native.get());
                }
                EXPECT_EQ(boundary->captureIdentity(),witness.identity);
                EXPECT_EQ(context->adaptiveImmutableLookupBoundary(boundary->device()).get(),boundary.get());
            }
            for(const auto& witness:local_witnesses) {
                const auto current=context->adaptiveImmutableLookupLocalHot(witness.geometry.allocator().device);
                ASSERT_EQ(current,witness.local);
                EXPECT_FALSE(current.owner_before(witness.local));EXPECT_FALSE(witness.local.owner_before(current));
                ASSERT_NO_THROW(current->requireFor(witness.geometry,current->originalSource(),
                    qfnObservationOwner().physical_memory_authority));
                EXPECT_EQ(current->captureIdentity(),witness.identity);
                EXPECT_EQ(current->consumerStorageIdentity(),witness.storage_identity);
                const auto roots=current->roots();
                EXPECT_EQ(roots.cache,witness.roots.cache);EXPECT_EQ(roots.frame,witness.roots.frame);
                EXPECT_EQ(roots.native,witness.roots.native);EXPECT_EQ(current->readyRegion(),witness.ready);
                const auto native=current->retainedOwnerObservation();const auto ready=current->retainedReadyObservation();
                EXPECT_EQ(native.authority(),witness.native_owner.authority());
                EXPECT_EQ(native.allocator(),witness.native_owner.allocator());
                EXPECT_EQ(native.tableStorageBytes(),witness.native_owner.tableStorageBytes());
                EXPECT_EQ(native.lookupStagingBytes(),witness.native_owner.lookupStagingBytes());
                EXPECT_EQ(ready.authority(),witness.ready_owner.authority());
                EXPECT_EQ(ready.allocator(),witness.ready_owner.allocator());
                EXPECT_EQ(ready.tableStorageBytes(),witness.ready_owner.tableStorageBytes());
                EXPECT_EQ(ready.lookupStagingBytes(),witness.ready_owner.lookupStagingBytes());
            }
            for(const auto& witness:reader_witnesses){
                EXPECT_FALSE(context->adaptiveImmutableLookupBoundary(witness.consumer.device));
                const auto current=context->adaptiveImmutableLookupParticipants(witness.consumer.device);
                ASSERT_EQ(current,witness.participants);ASSERT_NO_THROW(current->requireCurrent());
                const auto readers=current->transport()->readers();
                const auto reader=std::find_if(readers.begin(),readers.end(),[&](const auto& value){
                    return value->originalReader().device()==witness.consumer.device;});
                ASSERT_NE(reader,readers.end());EXPECT_EQ(*reader,witness.reader);
                ASSERT_NO_THROW(witness.reader->requireCurrent());
            }
            ASSERT_EQ(Base::activeModelContextForDiagnostics(),context);
            EXPECT_EQ(context->hostImmutableRowProvider().get(),provider_before.get());
            ASSERT_NO_FATAL_FAILURE(assertGPUAdaptiveNativeOwners());
            const auto &layout=placement->gpuAdaptiveLayout();
            const auto provider=context->hostImmutableRowProvider();ASSERT_TRUE(provider);
            ASSERT_NO_THROW((void)requireQwen4ExpGPUAdaptiveCohortEvidence(
                records,layout,provider->source(),placement->gpuAdaptiveRequest(),placement->gpuAdaptiveLocalHotCaches()));
            // Refresh from actual work while preserving every inherited raw
            // numerical/prefix result. No ModelContext reuse claim is inferred.
            Base::finishProductionParityEvidence();
            exportGDNProjectionRouteEvidence();
            return; // Every inherited numerical/prefix/capture gate already ran above.
        }
        if(placement->isHostAdaptive())
        {
            EXPECT_TRUE(test_case.ngram_table_policy->isHostAdaptive());
            const auto &request=placement->hostAdaptiveRequest();const auto slots=placement->hostAdaptiveLayout().owners().front().cache_rows;
            EXPECT_LE(slots,request.maximum_cache_rows);
            if(!request.maximum_cache_rows)EXPECT_EQ(slots,0u);
            else if(request.cache_physical_byte_limit)EXPECT_GT(slots,0u)
                << "Positive-cache model qualification requires actual admitted RAM slots";
        }
        else if (!placement->isFixedHeadShards())
            EXPECT_TRUE(ngramStorageHonors(test_case.ngram_table_policy->storage,placement->storage()));
        std::vector<DeviceId> lookup_consumers;
        for (const auto &consumer : placement->consumers()) lookup_consumers.push_back(consumer.device);
        if (placement->isFixedHeadShards())
        {
            ASSERT_TRUE(test_case.ngram_table_policy->isFixedHeadSharded());
            ASSERT_EQ(context->hostImmutableRowProvider(), nullptr);
            const bool observed_pipeline=test_case.topology.observed_native_pipeline.has_value();
            if(observed_pipeline) {
                ASSERT_TRUE(Base::orch_runner_);
                ASSERT_NO_FATAL_FAILURE(expectQwen4ExpSourceLookup(test_case,*Base::orch_runner_,qfnObservationOwner()));
            }
            std::vector<DeviceId> owners;
            std::vector<std::shared_ptr<const ResidentImmutableRowTable>> native_owners;
            for (const auto &owner : placement->allocators())
            {
                const auto native = context->residentImmutableRowTable(owner.device);
                ASSERT_NE(native, nullptr);
                EXPECT_EQ(native->sourceRange(), placement->fixedHeadSourceRangeFor(owner));
                EXPECT_EQ(native->nativeBytes(), native->sourceRange().nativeBytes());
                owners.push_back(owner.device);
                if(observed_pipeline)native_owners.push_back(native);
            }
            if(observed_pipeline) {
                // The original request and reset preserve every fixed native
                // range and the same participant family across real generation.
                ASSERT_NO_THROW(Base::activeClearCache());
                const auto request=qwen4ExpLookupReuseRequest();
                ASSERT_FALSE(request.tokens.empty());
                ASSERT_GT(request.minimum_tokens,0);
                ASSERT_GE(request.maximum_tokens,request.minimum_tokens);
                ASSERT_LE(request.tokens.size()+static_cast<size_t>(request.maximum_tokens),
                    static_cast<size_t>(Base::orch_runner_->config().max_seq_len));
                const auto generation=Base::orch_runner_->generate(request.tokens,request.maximum_tokens,request.sampling);
                ASSERT_TRUE(generation.success())<<generation.error;
                ASSERT_GE(generation.tokens.size(),static_cast<size_t>(request.minimum_tokens));
                ASSERT_LE(generation.tokens.size(),static_cast<size_t>(request.maximum_tokens));
                ASSERT_EQ(Base::activeModelContextForDiagnostics(),context);
                ASSERT_EQ(context->resolvedImmutableRowTablePlacement(),placement);
                for(size_t owner=0;owner<owners.size();++owner)
                    EXPECT_EQ(context->residentImmutableRowTable(owners[owner]),native_owners[owner]);
                ASSERT_NO_FATAL_FAILURE(expectQwen4ExpSourceLookup(test_case,*Base::orch_runner_,qfnObservationOwner()));
                EXPECT_TRUE(PerfStatsCollector::writeCsv(
                    (Base::ensureResultsDir()/"ngram_expert_runtime.csv").string(),
                    {"ngram_lookup","immutable_lookup","moe_overlay","forward_graph","generation"}));
            }
            const auto records = PerfStatsCollector::snapshot({"immutable_lookup"});
            std::ofstream csv(Base::ensureResultsDir() / "ngram_storage.csv");
            ASSERT_TRUE(csv.is_open());
            writeQwen4ExpLookupCounterCSV(csv, records);
            csv.flush();
            ASSERT_TRUE(csv.good());
            if(observed_pipeline) {
                const auto* pipeline=placement->fixedHeadPipeline();
                ASSERT_TRUE(pipeline);
                for(const auto& owner:pipeline->owners()) {
                    const auto role=owner.stage_index==pipeline->consumerStage()?"ple_consumer":"storage_only";
                    ASSERT_TRUE(std::any_of(records.begin(),records.end(),[&](const auto& record){
                        return record.kind==PerfStatRecord::Kind::Counter &&
                            record.name=="fixed_head_pipeline_storage_ranges" && record.phase=="graph_setup" &&
                            record.device==owner.allocator.device.toString() && record.value>0 &&
                            record.tags.contains("role") && record.tags.at("role")==role &&
                            record.tags.contains("stage") && record.tags.at("stage")==std::to_string(owner.stage_index) &&
                            record.tags.contains("first_head") && record.tags.at("first_head")==std::to_string(owner.first_head) &&
                            record.tags.contains("heads") && record.tags.at("heads")==std::to_string(owner.head_count) &&
                            record.tags.contains("row_bytes") && record.tags.at("row_bytes")==std::to_string(placement->extent().rowBytes());
                    }))<<"Missing original native fixed range declaration for "<<owner.allocator.device.toString();
                }
                ASSERT_NO_THROW((void)::llaminar2::qwen4exp::requireFixedHeadPipelineTerminalEvidence(
                    records,*pipeline,placement->extent().rowBytes()));
                ASSERT_NO_FATAL_FAILURE(Base::finishProductionParityEvidence());
                return;
            }
            for (const auto &record : records)
            {
                if (record.kind == PerfStatRecord::Kind::Counter)
                {
                    ASSERT_NO_THROW(classifyQwen4ExpLookupCounter(record, lookup_consumers, std::nullopt));
                }
            }
            ASSERT_NO_THROW(requireQwen4ExpFixedHeadLookupEvidence(records, owners, placement->extent().rowBytes()));
            return;
        }
        const auto storage = placement->isHostAdaptive()?std::string(hostImmutableRowModeName(HostImmutableRowMode::AdaptiveRAMSSD)):
            ngramStorageLabel(placement->storage());
        const auto table = context->hostImmutableRowProvider();
        ASSERT_NE(table, nullptr) << "Hosted numerical cell requires its concrete native table owner";
        if(placement->isHostAdaptive())EXPECT_EQ(table->mode(),HostImmutableRowMode::AdaptiveRAMSSD);
        else EXPECT_EQ(table->wholeStorage(),placement->storage());
        const auto records = PerfStatsCollector::snapshot({"immutable_lookup"});
        std::ofstream csv(Base::ensureResultsDir() / "ngram_storage.csv");
        ASSERT_TRUE(csv.is_open());
        writeQwen4ExpLookupCounterCSV(csv, records);
        csv.flush();
        ASSERT_TRUE(csv.good());
        std::map<std::string, double> totals;
        bool observed = false;
        for (const auto &record : records)
        {
            if (record.kind != PerfStatRecord::Kind::Counter) continue;
            std::optional<Qwen4ExpLookupCounterRole> role;
            ASSERT_NO_THROW(role = classifyQwen4ExpLookupCounter(record, lookup_consumers, table->mode()));
            ASSERT_TRUE(role.has_value());
            if (*role == Qwen4ExpLookupCounterRole::RequestResetLifecycle) continue;
            const auto mode = record.tags.find("storage");
            const auto wire = record.tags.find("transport");
            EXPECT_EQ(mode->second, storage);
            if (wire->second != transport) continue;
            EXPECT_EQ(record.phase, cpu ? "lookup_completion" : "generation_terminal");
            observed = true;
            totals[record.name] += record.value;
        }
        ASSERT_TRUE(observed) << "No native immutable row lookup evidence for " << transport;
        EXPECT_GT(totals["requests"], 0);
        EXPECT_GT(totals["ids"], 0);
        EXPECT_EQ(totals["native_bytes"], totals["ids"] * table->source().rowBytes());
        EXPECT_EQ(totals["failures"], 0);
        if (!cpu) EXPECT_EQ(totals["id_bytes"], totals["ids"] * sizeof(std::int64_t));
        if(placement->isHostAdaptive())
        {
            EXPECT_GT(totals["adaptive_batches"],0);
            EXPECT_EQ(totals["ram_rows"]+totals["source_rows"]+totals["duplicate_rows"],totals["ids"]);
            if(!placement->hostAdaptiveLayout().owners().front().cache_rows)
            {
                EXPECT_EQ(totals["ram_rows"],0);EXPECT_EQ(totals["cache_admissions"],0);
            }
        }
    }
};
} // namespace llaminar2::test::parity::qwen4exp
